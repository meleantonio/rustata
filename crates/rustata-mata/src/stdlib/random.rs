//! The random numbers of Stata's distributions, for Mata and for expressions.
//!
//! The generators and the points where one takes over from another were found by lining up draws
//! of StataNow/SE 19.5 with its `runiform()` after the same seed. They give the same draws, and
//! they use as many uniforms as Stata does, so that what is drawn behind them agrees as well.

use std::f64::consts::{PI, TAU};

use super::dist::{deviance, stirling};
use statrs::function::gamma::ln_gamma;

/// Where the uniform and the normal random numbers come from.
pub trait Source {
    type Error;
    fn uniform(&mut self) -> Result<f64, Self::Error>;
    fn normal(&mut self) -> Result<f64, Self::Error>;
}

/// What is missing where a number would come from a generator that cannot be reproduced.
pub const NO_DRAWS: &str = "random numbers of the stream generator that set rngstream turns on \
    (set rng default goes back to the normal generator), or of version 3 and older";

/// A draw from a uniform and three parameters.
type Inverse = fn(f64, f64, f64, f64) -> f64;

/// The least and the largest number of parameters of the random function `name`.
#[must_use]
pub fn parameters(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "rchi2" | "rexponential" | "rgeometric" | "rpoisson" | "rt" => (1, 1),
        "rbeta" | "rbinomial" | "rcauchy" | "rgamma" => (2, 2),
        "rigaussian" | "rlaplace" | "rnbinomial" | "rpareto" => (2, 2),
        "rweibull" | "rweibullph" => (2, 3),
        "rhypergeometric" => (3, 3),
        "rlogistic" => (0, 2),
        _ => return None,
    })
}

/// Whether `a` counts as `b`, so that `sum(0.1)` is 1 in the tenth row. The width was measured on
/// both sides: 2^-42 is no longer equal.
fn like(a: f64, b: f64) -> bool {
    (a - b).abs() < b / 4_398_046_511_104.0
}

/// Whether `rbeta(a, b)` uses the second normal of a pair for the next number, see
/// [`symmetric_beta`].
fn uses_pairs(a: f64, b: f64) -> bool {
    a > 1.0 && b > 1.0 && !like(a, 1.0) && !like(b, 1.0) && like(b, a)
}

/// Whether `rnbinomial(a, b)` counts up from zero. Otherwise it draws means first.
fn counts_up(a: f64, b: f64) -> bool {
    // Black-box: by the logarithm, for which 0.1^4 is not above the limit.
    a * b.ln() > 1e-4_f64.ln() && a * (1.0 - b) / b < 100.0
}

/// Whether one call of [`fill`] for many numbers gives those of one call for each of them, and uses
/// the same random numbers. `false` is right for every function, only slower.
#[must_use]
pub fn draws_one_by_one(name: &str, parameters: &[f64]) -> bool {
    match (name, parameters) {
        ("rbeta", &[a, b]) => !uses_pairs(a, b),
        ("rnbinomial", &[a, b]) => like(a, 1.0) || counts_up(a, b),
        ("rbinomial" | "rcauchy" | "rchi2" | "rexponential" | "rgamma" | "rgeometric", _) => true,
        ("rhypergeometric" | "rigaussian" | "rlaplace" | "rlogistic" | "rpareto", _) => true,
        ("rpoisson" | "rt" | "rweibull" | "rweibullph", _) => true,
        _ => false,
    }
}

/// Fills `row` with draws of the function `name`, NaN for missing. Parameters outside of the
/// domain, or NaN, give missing and use no random numbers.
///
/// Mata draws a matrix row by row, and two functions depend on it: `rnbinomial()` draws the means
/// of the whole row first, and `rbeta(a, a)` uses the second normal of a pair within the row, see
/// [`draws_one_by_one`].
pub fn fill<S: Source>(
    name: &str,
    parameters: &[f64],
    row: &mut [f64],
    s: &mut S,
) -> Result<(), S::Error> {
    row.fill(f64::NAN);
    let (a, b, c) = match (name, parameters) {
        ("rlogistic", []) => (0.0, 1.0, 0.0),
        ("rlogistic", &[scale]) => (0.0, scale, 0.0),
        (_, &[a]) => (a, 0.0, 0.0),
        (_, &[a, b]) => (a, b, 0.0),
        (_, &[a, b, c]) => (a, b, c),
        _ => return Ok(()),
    };
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return Ok(());
    }
    // Black-box: a scale below the normal numbers counts as zero.
    if name == "rlogistic" && b > 0.0 && b < f64::MIN_POSITIVE {
        row.fill(a);
        return Ok(());
    }
    // Functions of one uniform, in the arithmetic of Stata: `y^(1/a)` by logarithms, but not for 1.
    let far = |least: f64| a.abs() <= 1e300 && (least..=1e300).contains(&b);
    let inverse: Option<Inverse> = match name {
        "rexponential" if a > 0.0 => Some(|u, a, _, _| -a * u.ln()),
        "rlogistic" if b > 0.0 => Some(|u, a, b, _| a + b * (u / (1.0 - u)).ln()),
        "rcauchy" if far(1e-100) => Some(|u, a, b, _| {
            let angle = PI * (u - 0.5);
            a + b * (angle.sin() / angle.cos())
        }),
        "rlaplace" if far(1e-300) => Some(|u, a, b, _| {
            if u < 0.5 {
                a + b * (2.0 * u - 1.0).ln_1p()
            } else {
                a - b * (1.0 - 2.0 * u).ln_1p()
            }
        }),
        "rpareto" if a > 0.0 && b > 0.0 => Some(|u, a, b, _| {
            b / if a == 1.0 {
                1.0 - u
            } else {
                (1.0 / a * (1.0 - u).ln()).exp()
            }
        }),
        "rgeometric" if a > 0.0 && a < 1.0 => Some(|u, a, _, _| (u.ln() / (1.0 - a).ln()).floor()),
        "rweibull" if (0.01..=1e6).contains(&a) && b > 0.0 => {
            Some(|u, a, b, c| c + b * root(a, -u.ln()))
        }
        "rweibullph" if (0.01..=1e6).contains(&a) && b > 0.0 => Some(|u, a, b, c| {
            let y = -u.ln() / b;
            let far = || (((-u.ln()).ln() - b.ln()) / a).exp();
            c + if y.is_finite() { root(a, y) } else { far() }
        }),
        _ => None,
    };
    if let Some(inverse) = inverse {
        for x in row.iter_mut() {
            *x = inverse(s.uniform()?, a, b, c);
        }
    }
    match name {
        "rgamma" if (1e-4..=1e8).contains(&a) && b >= f64::MIN_POSITIVE => {
            gammas(a, b, row, s)?;
        }
        "rchi2" if (2e-4..=2e8).contains(&a) => gammas(0.5 * a, 2.0, row, s)?,
        "rbeta" if (0.05..=1e5).contains(&a) && (0.15..=1e5).contains(&b) => betas(a, b, row, s)?,
        "rt" if (1.0..9_007_199_254_740_992.0).contains(&a) => {
            for x in row.iter_mut() {
                *x = student(a, s)?;
            }
        }
        "rigaussian" if a > 0.0 && b > 0.0 => {
            for x in row.iter_mut() {
                *x = inverse_gaussian(a, b, s)?;
            }
        }
        "rpoisson" if (1e-6..=1e11).contains(&a) => {
            let poisson = Poisson::new(a);
            for x in row.iter_mut() {
                *x = poisson.draw(s)?;
            }
        }
        "rbinomial" if (1.0..=1e11).contains(&a.floor()) && (1e-8..=1.0 - 1e-8).contains(&b) => {
            let binomial = Binomial::new(a.floor(), b.min(1.0 - b));
            for x in row.iter_mut() {
                let k = binomial.draw(s)?;
                *x = if b > 0.5 { a.floor() - k } else { k };
            }
        }
        "rnbinomial" if (1e-4..=1e5).contains(&a) && (1e-4..=1.0 - 1e-4).contains(&b) => {
            if like(a, 1.0) {
                return fill("rgeometric", &[b], row, s);
            } else if counts_up(a, b) {
                let none = b.powf(a);
                for x in row.iter_mut() {
                    *x = upwards(s.uniform()?, none, |k| (1.0 - b) * (a + k - 1.0) / k);
                }
            } else {
                gammas(a, (1.0 - b) / b, row, s)?;
                for x in row.iter_mut() {
                    // A mean below 2^-31 gives zero without a draw.
                    *x = if *x * 2_147_483_648.0 < 1.0 {
                        0.0
                    } else {
                        Poisson::new(*x).draw(s)?
                    };
                }
            }
        }
        "rhypergeometric" => {
            let (all, marked, drawn) = (a.floor(), b.floor(), c.floor());
            let inside = 1.0..=all - 1.0;
            if all <= 1e6 && inside.contains(&marked) && inside.contains(&drawn) {
                for x in row.iter_mut() {
                    *x = hypergeometric(all, marked, drawn, s)?;
                }
            }
        }
        _ => {}
    }
    for x in row.iter_mut().filter(|x| x.is_infinite()) {
        *x = f64::NAN;
    }
    Ok(())
}

/// `scale` times gamma variates of shape `a`.
fn gammas<S: Source>(a: f64, scale: f64, row: &mut [f64], s: &mut S) -> Result<(), S::Error> {
    if like(a, 1.0) {
        for x in row {
            *x = scale * -s.uniform()?.ln();
        }
        return Ok(());
    }
    if a > 1.0 {
        let mode = a - 1.0;
        let reach = mode.sqrt();
        let ln = |x: f64| mode * (x / mode).ln() + mode - x;
        let near = (if reach < mode { mode - reach } else { 0.0 }, mode + reach);
        let regions = Regions::new(mode, near, f64::INFINITY, ln, |x| mode / x - 1.0);
        for x in row {
            *x = scale * regions.draw(s)?;
        }
        return Ok(());
    }
    // Best (1983).
    let t = 0.07 + 0.75 * (1.0 - a).sqrt();
    let b = 1.0 + (-t).exp() * a / t;
    for x in row {
        *x = scale
            * loop {
                let (u, v) = (b * s.uniform()?, s.uniform()?);
                if u <= 1.0 {
                    let x = t * u.powf(1.0 / a);
                    if v <= (-x).exp() {
                        break x;
                    }
                } else {
                    let x = -(t * (b - u) / a).ln();
                    if v <= (x / t).powf(a - 1.0) {
                        break x;
                    }
                }
            };
    }
    Ok(())
}

fn betas<S: Source>(a: f64, b: f64, row: &mut [f64], s: &mut S) -> Result<(), S::Error> {
    let [a_is_1, b_is_1] = [a, b].map(|x| like(x, 1.0));
    let pairs = uses_pairs(a, b);
    if a > 1.0 && b > 1.0 && !(a_is_1 || b_is_1 || pairs) {
        let (p, q) = (a - 1.0, b - 1.0);
        let sum = p + q;
        let mode = p / sum;
        let above = if mode < 1.0 { 1.0 - mode } else { q / sum };
        let ln = |x: f64| p * (x / mode).ln() + q * ((1.0 - x) / above).ln();
        let reach = if sum > 1.0 {
            (p * q / (sum - 1.0)).sqrt() / sum
        } else {
            1.0
        };
        let near = ((mode - reach).max(0.0), (mode + reach).min(1.0));
        let regions = Regions::new(mode, near, 1.0, ln, |x| p / x - q / (1.0 - x));
        for x in row {
            *x = regions.draw(s)?;
        }
        return Ok(());
    }
    let mut spare = None;
    for x in row {
        *x = if a_is_1 && b_is_1 {
            s.uniform()?
        } else if a_is_1 && like(b, 2.0) {
            s.uniform()?.min(s.uniform()?)
        } else if like(a, 2.0) && b_is_1 {
            s.uniform()?.max(s.uniform()?)
        } else if a_is_1 {
            1.0 - s.uniform()?.powf(1.0 / b)
        } else if b_is_1 {
            s.uniform()?.powf(1.0 / a)
        } else if pairs {
            symmetric_beta(a, &mut spare, s)?
        } else if a + b <= 1.0 {
            // Joehnk (1964).
            loop {
                let (x, y) = (s.uniform()?.powf(1.0 / a), s.uniform()?.powf(1.0 / b));
                if x + y <= 1.0 && x + y > 0.0 {
                    break x / (x + y);
                }
            }
        } else if a > 1.0 {
            1.0 - switching_beta(b, a, s)?
        } else {
            switching_beta(a, b, s)?
        };
    }
    Ok(())
}

/// Beta variates of equal shapes above 1, by rejection from the normal distribution. `spare` is
/// the second normal of the last pair.
fn symmetric_beta<S: Source>(a: f64, spare: &mut Option<f64>, s: &mut S) -> Result<f64, S::Error> {
    let width = 2.0 * a - 1.0;
    loop {
        let z = match spare.take() {
            Some(z) => z,
            None => loop {
                let (u, v) = (2.0 * s.uniform()? - 1.0, 2.0 * s.uniform()? - 1.0);
                let square = u * u + v * v;
                if square > 0.0 && square < 1.0 {
                    let f = (-2.0 * square.ln() / square).sqrt();
                    *spare = Some(v * f);
                    break u * f;
                }
            },
        };
        let square = z * z;
        if square < width {
            let ln = (a - 1.0) * ((width - square) / (width - 1.0)).ln() + 0.5 * (square - 1.0);
            if s.uniform()?.ln() <= ln {
                return Ok(0.5 + 0.5 * z / width.sqrt());
            }
        }
    }
}

/// Beta variates for `a < 1` (Atkinson and Whittaker, 1976).
fn switching_beta<S: Source>(a: f64, b: f64, s: &mut S) -> Result<f64, S::Error> {
    let below = b < 1.0;
    let t = if below {
        0.5
    } else {
        (1.0 - a) / (b + 1.0 - a)
    };
    let r = b * t / (b * t + a * (1.0 - t).powf(if below { 1.0 } else { b }));
    loop {
        let (u, v) = (s.uniform()?, s.uniform()?);
        let (x, ln) = if u <= r {
            let x = t * (u / r).powf(1.0 / a);
            let top = if below { 1.0 - t } else { 1.0 };
            (x, (b - 1.0) * ((1.0 - x) / top).ln())
        } else {
            let x = 1.0 - (1.0 - t) * ((1.0 - u) / (1.0 - r)).powf(1.0 / b);
            (x, (a - 1.0) * (x / t).ln())
        };
        if v.ln() <= ln {
            return Ok(x);
        }
    }
}

/// A density in ten regions: four rectangles below it, two triangles between their upper corners
/// and the mode, two triangles further out, and two exponential tails. This is G4PE of Schmeiser
/// and Lal (1980) for the gamma and B4PE of Schmeiser and Babu (1980) for the beta distribution,
/// which `end`, that of the support, tells apart.
struct Regions<L> {
    mode: f64,
    end: f64,
    /// Where the rectangles begin and how high they are.
    flat: [(f64, f64); 4],
    /// Below and above the mode: the outer point, the inner point, the density at both, and how
    /// fast its logarithm falls at the outer one.
    sides: [[f64; 5]; 2],
    sums: [f64; 10],
    ln: L,
}

impl<L: Fn(f64) -> f64> Regions<L> {
    fn new(mode: f64, (x2, x4): (f64, f64), end: f64, ln: L, slope: impl Fn(f64) -> f64) -> Self {
        let f = |x: f64| {
            if x > 0.0 && x < end { ln(x).exp() } else { 0.0 }
        };
        let x1 = (x2 - 1.0 / slope(x2)).max(0.0);
        let x5 = (x4 - 1.0 / slope(x4)).min(end);
        let [f1, f2, f4, f5] = [x1, x2, x4, x5].map(f);
        let mut flat = [
            (x1, f1, x2 - x1),
            (x2, f2, mode - x2),
            (mode, f4, x4 - mode),
            (x4, f5, x5 - x4),
        ];
        if end == 1.0 {
            flat = [flat[1], flat[2], flat[0], flat[3]];
        }
        let areas = [
            (1.0 - f2) * (mode - x2),
            (1.0 - f4) * (x4 - mode),
            0.5 * (f2 - f1) * (x2 - x1),
            0.5 * (f4 - f5) * (x5 - x4),
            f1 / slope(x1),
            f5 / -slope(x5),
        ];
        let mut sum = 0.0;
        let mut areas = (flat.iter().map(|(_, height, width)| height * width)).chain(areas);
        let sums = std::array::from_fn(|_| {
            sum += areas.next().unwrap_or(0.0);
            sum
        });
        Self {
            mode,
            end,
            flat: flat.map(|(low, height, _)| (low, height)),
            sides: [[x1, x2, f1, f2, slope(x1)], [x5, x4, f5, f4, -slope(x5)]],
            sums,
            ln,
        }
    }

    fn draw<S: Source>(&self, s: &mut S) -> Result<f64, S::Error> {
        loop {
            let u = s.uniform()? * self.sums[9];
            let region = self.sums.iter().position(|&sum| u <= sum).unwrap_or(9);
            let start = if region == 0 {
                0.0
            } else {
                self.sums[region - 1]
            };
            if let Some((low, height)) = self.flat.get(region) {
                return Ok(low + (u - start) / height);
            }
            let share = (u - start) / (self.sums[region] - start);
            let [outer, inner, f_outer, f_inner, slope] = self.sides[region % 2];
            let step = (1.0 - share).ln() / slope;
            let tail = if region == 8 {
                outer + step
            } else {
                outer - step
            };
            // For the gamma distribution Stata gives up a point below 0 before it draws again.
            if region == 8 && tail <= 0.0 && self.end > 1.0 {
                continue;
            }
            let v = s.uniform()?;
            if region >= 8 && !(tail > 0.0 && tail < self.end) {
                continue;
            }
            let (x, height, sure) = match region {
                4 | 5 => {
                    let far = if region == 4 { v } else { 1.0 - v };
                    let x = inner + (self.mode - inner) * far;
                    (x, f_inner + (1.0 - f_inner) * share, share <= far)
                }
                6 | 7 => {
                    let far = v.max(s.uniform()?);
                    let x = outer + (inner - outer) * far;
                    let height = f_outer + (f_inner - f_outer) * far * share;
                    (x, height, height <= f_inner * far)
                }
                _ => {
                    let rest = 1.0 - share;
                    (tail, v * f_outer * rest, v * rest <= 1.0 + rest.ln())
                }
            };
            if sure || height.ln() <= (self.ln)(x) {
                return Ok(x);
            }
        }
    }
}

/// `y^(1/a)`
fn root(a: f64, y: f64) -> f64 {
    if a == 1.0 { y } else { (y.ln() / a).exp() }
}

/// Student's t by the ratio of uniforms.
fn student<S: Source>(df: f64, s: &mut S) -> Result<f64, S::Error> {
    let power = 0.25 * (df + 1.0);
    let bound = if df > 1.0 {
        (2.0 * df / (df - 1.0)).sqrt() * ((df - 1.0) / (df + 1.0)).powf(power)
    } else {
        1.0
    };
    loop {
        let (u, v) = (s.uniform()?, s.uniform()?);
        let x = 2.0 * bound * (v - 0.5) / u;
        if u.ln() <= -power * (1.0 + x * x / df).ln() {
            return Ok(x);
        }
    }
}

/// Michael, Schucany and Haas (1976).
fn inverse_gaussian<S: Source>(m: f64, a: f64, s: &mut S) -> Result<f64, S::Error> {
    let z = s.normal()?;
    // This loses digits for a small `a`, and Stata loses the same ones, up to a missing result.
    let (y, w) = (z * z, m * (z * z));
    let x = m + m * m * (y / (2.0 * a)) - m / (2.0 * a) * (4.0 * a * w + w * w).sqrt();
    if !x.is_finite() || x <= 0.0 {
        return Ok(f64::NAN);
    }
    let below = s.uniform()? <= m / (m + x);
    Ok(if below { x } else { m * (m / x) })
}

/// The number where the sum of the probabilities reaches `u`: that of zero is `none`, and that of
/// `k` is `ratio(k)` times the one before.
fn upwards(u: f64, none: f64, ratio: impl Fn(f64) -> f64) -> f64 {
    let (mut u, mut p, mut k) = (u, none, 0.0);
    while u > p {
        u -= p;
        k += 1.0;
        p *= ratio(k);
        if p <= 0.0 {
            break;
        }
    }
    k
}

/// A triangle below the probabilities, two parallelograms beside it and two exponential tails:
/// PTPE of Schmeiser and Kachitvichyanukul (1981) for the Poisson and BTPE of Kachitvichyanukul
/// and Schmeiser (1988) for the binomial distribution. `ln` is the logarithm of a probability,
/// and `tails` are the areas and the slopes of the left and of the right tail.
fn patches<S: Source>(
    (mode, half): (f64, f64),
    share: f64,
    tails: [f64; 4],
    most: f64,
    ln: impl Fn(f64) -> f64,
    s: &mut S,
) -> Result<f64, S::Error> {
    let middle = mode + 0.5;
    let (left, right) = (middle - half, middle + half);
    let [area_left, area_right, slope_left, slope_right] = tails;
    let second = half * (1.0 + 2.0 * share);
    let third = second + area_left;
    let all = third + area_right;
    let top = ln(mode);
    loop {
        let (u, mut v) = (s.uniform()? * all, s.uniform()?);
        if u <= half {
            return Ok((middle - half * v + u).floor());
        }
        let y = if u <= second {
            let x = left + (u - half) / share;
            v = v * share + 1.0 - (middle - x).abs() / half;
            if v > 1.0 {
                continue;
            }
            x.floor()
        } else if u <= third {
            let y = (left + v.ln() / slope_left).floor();
            v *= (u - second) * slope_left;
            y
        } else {
            let y = (right - v.ln() / slope_right).floor();
            v *= (u - third) * slope_right;
            y
        };
        if y >= 0.0 && y <= most && v.ln() <= ln(y) - top {
            return Ok(y);
        }
    }
}

/// The slope of an exponential tail.
fn slope(a: f64) -> f64 {
    a * (1.0 + 0.5 * a)
}

struct Poisson {
    mean: f64,
    mode: f64,
    /// The probability of the mode, and for a mean above 15 that of no more than the mode.
    top: f64,
    up_to: f64,
}

impl Poisson {
    fn new(mean: f64) -> Self {
        let mode = if mean <= 15.0 {
            // As from the count above it, which rounds a mean one bit below 1, 2, 4 or 8.
            (mean + 1.0).floor() - 1.0
        } else {
            (mean + 0.5).floor()
        };
        let (mut top, mut up_to) = (0.0, 0.0);
        if mean <= 125.0 {
            top = (1..=mode as u32).fold((-mean).exp(), |p, k| p * mean / f64::from(k));
            let (mut p, mut k) = (top, mode);
            while k > 0.0 && p > up_to * f64::EPSILON {
                up_to += p;
                p *= k / mean;
                k -= 1.0;
            }
            up_to += p;
        }
        Self {
            mean,
            mode,
            top,
            up_to,
        }
    }

    fn draw<S: Source>(&self, s: &mut S) -> Result<f64, S::Error> {
        let &Self { mean, mode, .. } = self;
        if mean > 125.0 {
            let mode = mean.floor();
            let half = (2.195 * mode.sqrt() - 2.2).floor() + 0.5;
            let (left, right) = (mode + 0.5 - half, mode + 0.5 + half);
            let slopes = [slope((mean - left) / mean), slope((right - mean) / right)];
            let share = 0.133 + 8.56 / (6.83 + mean);
            let area_left = (0.109 + 8.25 / (10.86 + mean)) / slopes[0];
            let tails = [area_left, share / slopes[1], slopes[0], slopes[1]];
            let ln = |k| ln_poisson(mean, k);
            return patches((mode, half), share, tails, f64::INFINITY, ln, s);
        }
        let mut u = s.uniform()?;
        if mean > 15.0 {
            // From the mode down to zero, or from the end of the distribution towards it.
            let (mut k, mut p) = (mode, self.top);
            if u <= self.up_to {
                while u > p && k > 0.0 {
                    u -= p;
                    p *= k / mean;
                    k -= 1.0;
                }
                return Ok(k);
            }
            u = 1.0 - u;
            k += 1.0;
            p *= mean / k;
            while u > p && p > 0.0 {
                u -= p;
                k += 1.0;
                p *= mean / k;
            }
            return Ok(k);
        }
        // Kemp and Kemp (1990): the probabilities up to `2 * mode + 1` in two parts, each of them
        // from the mode outwards, and then the others.
        let next = mode + 1.0;
        let part = (next / mean).powf(mode) * (mean - next).exp() * 2.0 * next / (mean + next);
        let mut last = 0.0;
        for part in [part, 1.0 - part] {
            let (mut up, mut down) = (self.top, self.top);
            u -= part * up;
            if u <= 0.0 {
                return Ok(mode);
            }
            for d in 1..=next as u32 {
                let d = f64::from(d);
                up *= mean / (mode + d);
                u -= part * up;
                if u <= 0.0 {
                    return Ok(mode + d);
                }
                if d <= mode {
                    down *= (mode - d + 1.0) / mean;
                    u -= part * down;
                    if u <= 0.0 {
                        return Ok(mode - d);
                    }
                }
            }
            last = up;
        }
        let k = 2.0 * mode + 2.0;
        Ok(k + upwards(u, last * mean / k, |step| mean / (k + step)))
    }
}

/// The logarithm of the probability of `k` (Loader, 2000).
fn ln_poisson(mean: f64, k: f64) -> f64 {
    if k == 0.0 {
        return -mean;
    }
    -0.5 * (TAU * k).ln() - stirling(k) - deviance(k, mean)
}

/// The binomial distribution for `p <= 1 / 2`.
struct Binomial {
    n: f64,
    p: f64,
    mode: f64,
    /// The probability of the mode, or of zero for a mean up to 15.
    top: f64,
}

impl Binomial {
    fn new(n: f64, p: f64) -> Self {
        let mode = ((n + 1.0) * p).floor();
        let top = match n * p {
            mean if mean <= 15.0 => (1.0 - p).powf(n),
            mean if mean <= 125.0 => ln_binomial(n, p, mode).exp(),
            _ => 0.0,
        };
        Self { n, p, mode, top }
    }

    fn draw<S: Source>(&self, s: &mut S) -> Result<f64, S::Error> {
        let &Self { n, p, mode, top } = self;
        let (q, odds) = (1.0 - p, p / (1.0 - p));
        let ratio = |k: f64| (n + 1.0) * odds / k - odds;
        if n * p <= 15.0 {
            return Ok(upwards(s.uniform()?, top, ratio).min(n));
        }
        if n * p > 125.0 || n > 2_147_483_620.0 {
            let mean = n * p + p;
            let half = (2.195 * (n * p * q).sqrt() - 4.6 * q).floor() + 0.5;
            let (left, right) = (mode + 0.5 - half, mode + 0.5 + half);
            let share = 0.134 + 20.5 / (15.3 + mode);
            let slopes = [
                slope((mean - left) / (mean - left * p)),
                slope((right - mean) / (right * q)),
            ];
            // In Stata each tail has the area that belongs to the slope of the other one.
            let tails = [share / slopes[1], share / slopes[0], slopes[0], slopes[1]];
            return patches((mode, half), share, tails, n, |k| ln_binomial(n, p, k), s);
        }
        // From the mode to both sides in turn, the lower one first.
        let mut u = s.uniform()? - top;
        let (mut up, mut down) = (top, top);
        let (mut high, mut low) = (mode, mode);
        while u > 0.0 && up + down > 0.0 {
            down /= ratio(low);
            low -= 1.0;
            if low < 0.0 {
                down = 0.0;
            }
            u -= down;
            if u <= 0.0 {
                return Ok(low);
            }
            high += 1.0;
            up = if high > n { 0.0 } else { up * ratio(high) };
            u -= up;
        }
        Ok(high.min(n))
    }
}

/// The logarithm of the probability of `k` (Loader, 2000).
fn ln_binomial(n: f64, p: f64, k: f64) -> f64 {
    if k == 0.0 || k == n {
        return n * if k == 0.0 { (-p).ln_1p() } else { p.ln() };
    }
    let rest = n - k;
    let digits = stirling(n) - stirling(k) - stirling(rest);
    let root = 0.5 * (n / (TAU * k * rest)).ln();
    digits + root - deviance(k, n * p) - deviance(rest, n * (1.0 - p))
}

/// Kachitvichyanukul and Schmeiser (1985): HIN next to the lower end, otherwise H2PE.
fn hypergeometric<S: Source>(
    all: f64,
    marked: f64,
    drawn: f64,
    s: &mut S,
) -> Result<f64, S::Error> {
    let (n1, n2) = (marked.min(all - marked), marked.max(all - marked));
    let k = drawn.min(all - drawn);
    let mode = ((k + 1.0) * (n1 + 1.0) / (all + 2.0)).floor();
    let most = n1.min(k);
    let ln_factorial = |x: f64| ln_gamma(x + 1.0);
    let ways = |i: f64| {
        let parts = [i, n1 - i, k - i, n2 - k + i];
        -parts.map(ln_factorial).iter().sum::<f64>()
    };
    let found = if mode <= 10.0 {
        let every = [n1, n2, k, all - k].map(ln_factorial).iter().sum::<f64>();
        let none = (ways(0.0) + every - ln_factorial(all)).exp();
        let ratio = |i: f64| (n1 - i + 1.0) * (k - i + 1.0) / (i * (n2 - k + i));
        upwards(s.uniform()?, none, ratio).min(most)
    } else {
        let variance = (all - k) * k * n1 * n2 / (all - 1.0) / all / all;
        let half = (1.5 * variance.sqrt()).floor() + 0.5;
        let (left, right) = (mode - half + 0.5, mode + half + 0.5);
        let top = ways(mode);
        let ends = [ways(left), ways(right - 1.0)].map(|end| (end - top).exp());
        let slope_left = -(left * (n2 - k + left) / (n1 - left + 1.0) / (k - left + 1.0)).ln();
        let slope_right = -((n1 - right + 1.0) * (k - right + 1.0) / right / (n2 - k + right)).ln();
        let first = 2.0 * half;
        let second = first + ends[0] / slope_left;
        let third = second + ends[1] / slope_right;
        loop {
            let (u, mut v) = (s.uniform()? * third, s.uniform()?);
            let i = if u < first {
                (left + u).floor()
            } else if u <= second {
                let i = (left + v.ln() / slope_left).floor();
                v *= (u - first) * slope_left;
                i
            } else {
                let i = (right - v.ln() / slope_right).floor();
                v *= (u - second) * slope_right;
                i
            };
            if i >= 0.0 && i <= most && v.ln() <= ways(i) - top {
                break i;
            }
        }
    };
    // `found` counts the smaller group in the smaller of the sample and of what is left.
    Ok(match (2.0 * drawn > all, 2.0 * marked > all) {
        (false, false) => found,
        (false, true) => drawn - found,
        (true, false) => marked - found,
        (true, true) => drawn - (all - marked) + found,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    /// SplitMix64, whose state is one number.
    #[derive(Clone, Debug, PartialEq)]
    struct Numbers(u64);

    impl Source for Numbers {
        type Error = Infallible;

        fn uniform(&mut self) -> Result<f64, Infallible> {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            Ok((((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4_503_599_627_370_496.0)
        }

        fn normal(&mut self) -> Result<f64, Infallible> {
            let (u, v) = (self.uniform()?, self.uniform()?);
            Ok((-2.0 * u.ln()).sqrt() * (TAU * v).cos())
        }
    }

    /// 40 draws in calls for `at_once` numbers, bit by bit, and the state behind them.
    fn forty(name: &str, parameters: &[f64], at_once: usize) -> (Vec<u64>, Numbers) {
        let (mut x, mut s) = ([0.0; 40], Numbers(7));
        for row in x.chunks_mut(at_once) {
            let Ok(()) = fill(name, parameters, row, &mut s);
        }
        (x.iter().map(|x| x.to_bits()).collect(), s)
    }

    /// Each limit and numbers on both sides of it: next to it, within and beyond the width of
    /// [`like`], and further away.
    fn around(limits: &[f64]) -> Vec<f64> {
        let steps = [0.0, 1e-13, 4e-13, 5e-10, 1e-6, 0.01];
        let both = |&limit: &f64| {
            let beside = steps.map(|step| [limit * (1.0 - step), limit * (1.0 + step)]);
            let next = [limit.next_down(), limit.next_up()];
            beside.into_iter().flatten().chain(next)
        };
        limits.iter().flat_map(both).collect()
    }

    /// Every function with parameters around the points where [`fill`] changes its way.
    fn grid() -> Vec<(&'static str, Vec<f64>)> {
        let mut grid = Vec::new();
        for (name, limits) in [
            ("rchi2", &[2e-4, 1.0, 2.0, 9.0, 2e8][..]),
            ("rexponential", &[0.0, f64::MIN_POSITIVE, 1.0, 1e300]),
            ("rgeometric", &[0.0, 1e-9, 0.5, 1.0]),
            ("rpoisson", &[1e-6, 1.0, 2.0, 4.0, 8.0, 15.0, 125.0, 1e11]),
            ("rt", &[1.0, 3.0, 9_007_199_254_740_992.0]),
            ("rlogistic", &[0.0, f64::MIN_POSITIVE, 1.0]),
        ] {
            grid.extend(around(limits).into_iter().map(|a| (name, vec![a])));
        }
        for (name, a, b) in [
            ("rbeta", &[0.05, 0.15, 0.5, 1.0, 2.0, 3.5, 1e5][..], &[][..]),
            (
                "rgamma",
                &[1e-4, 0.5, 1.0, 2.0, 1e8],
                &[f64::MIN_POSITIVE, 3.0],
            ),
            ("rcauchy", &[0.0, 1e300], &[1e-100, 1.0, 1e300]),
            ("rlaplace", &[0.0, 1e300], &[1e-300, 1.0, 1e300]),
            ("rlogistic", &[0.0, 5.0], &[0.0, f64::MIN_POSITIVE, 1.0]),
            ("rpareto", &[0.0, 1.0, 3.0], &[0.0, 1.0]),
            ("rigaussian", &[0.0, 1.0, 1e9], &[0.0, 1e-9, 1.0]),
            ("rweibull", &[0.01, 1.0, 1e6], &[0.0, 1.0]),
            ("rweibullph", &[0.01, 1.0, 1e6], &[0.0, 1e-300, 1.0]),
        ] {
            let b = around(if b.is_empty() { a } else { b });
            let pairs = |a| b.iter().map(move |&b| (name, vec![a, b]));
            grid.extend(around(a).into_iter().flat_map(pairs));
        }
        for n in [1.0, 2.5, 40.0, 1000.0, 2_147_483_620.0, 1e11, 1e11 + 1.0] {
            let limits = [1e-8, 15.0 / n, 125.0 / n, 0.5, 1.0 - 1e-8];
            grid.extend(
                around(&limits)
                    .into_iter()
                    .map(|p| ("rbinomial", vec![n, p])),
            );
        }
        for b in around(&[1e-4, 0.01, 0.1, 0.5, 0.95, 1.0 - 1e-4]) {
            // Where the logarithm and where the mean reaches its limit.
            let limits = [
                1e-4,
                1.0,
                1e-4_f64.ln() / b.ln(),
                100.0 * b / (1.0 - b),
                1e5,
            ];
            let pairs = around(&limits).into_iter().map(|a| vec![a, b]);
            grid.extend(pairs.map(|pair| ("rnbinomial", pair)));
        }
        for all in [2.0, 50.0, 1e6, 1e6 + 1.0] {
            for marked in [0.0, 1.0, 0.3 * all, 0.5 * all, all - 1.0, all] {
                for drawn in [0.0, 1.0, 20.0, 0.5 * all, 0.7 * all, all] {
                    grid.push(("rhypergeometric", vec![all, marked, drawn]));
                }
            }
        }
        for name in ["rweibull", "rweibullph"] {
            grid.push((name, vec![2.0, 3.0, 10.0]));
        }
        grid.push(("rlogistic", Vec::new()));
        grid
    }

    #[test]
    fn many_draws_at_once_are_those_of_single_calls() {
        let mut kinds = std::collections::BTreeMap::new();
        for (name, parameters) in grid() {
            let (least, most) = super::parameters(name).expect("a function of `fill`");
            assert!((least..=most).contains(&parameters.len()), "{name}");
            let (at_once, single) = (forty(name, &parameters, 40), forty(name, &parameters, 1));
            let answer = draws_one_by_one(name, &parameters);
            if answer {
                assert!(at_once == single, "{name}{parameters:?}");
            } else if at_once.1 != Numbers(7) {
                // The answer is not more careful than it has to be.
                assert!(at_once != single, "{name}{parameters:?}");
            }
            let counts: &mut [usize; 2] = kinds.entry(name).or_default();
            counts[usize::from(answer)] += usize::from(at_once.1 != Numbers(7));
        }
        // Each function draws in many cases, and the two that look beside them do so in some.
        assert_eq!(kinds.len(), 17);
        for (name, [no, yes]) in kinds {
            assert!(yes >= 15, "{name}: {yes}");
            assert_eq!(
                no >= 15,
                ["rbeta", "rnbinomial"].contains(&name),
                "{name}: {no}"
            );
        }
    }

    #[test]
    fn the_limits_of_draws_that_look_beside_them() {
        // Within and beyond 2^-42, the width of `like`.
        let (near, far) = (1.0 + 2e-13, 1.0 + 3e-13);
        for (name, a, b, expected) in [
            ("rbeta", 2.0, 2.0, false),
            ("rbeta", 2.0, 2.0 * near, false),
            ("rbeta", 2.0, 2.0 * far, true),
            ("rbeta", far, far, false),
            ("rbeta", near, near, true),
            ("rbeta", 1.0, 1.0, true),
            ("rbeta", 0.7, 0.7, true),
            // The probability of zero at 1e-4.
            ("rnbinomial", 4.0, 0.1, false),
            ("rnbinomial", 4.0 * (1.0 - 1e-12), 0.1, true),
            ("rnbinomial", 4.0, 0.1 * (1.0 + 1e-12), true),
            // The mean at 100.
            ("rnbinomial", 1.0101, 0.01, true),
            ("rnbinomial", 1.0102, 0.01, false),
            // A geometric distribution, whatever the mean.
            ("rnbinomial", near, 0.001, true),
            ("rnbinomial", far, 0.001, false),
        ] {
            assert_eq!(
                draws_one_by_one(name, &[a, b]),
                expected,
                "{name}({a}, {b})"
            );
            let same = forty(name, &[a, b], 40) == forty(name, &[a, b], 1);
            assert_eq!(same, expected, "{name}({a}, {b})");
        }
        assert!(!draws_one_by_one("a function that is not named", &[1.0]));
    }
}
