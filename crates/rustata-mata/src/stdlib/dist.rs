//! Distribution functions and other functions of a fixed number of reals.
//!
//! Each is NaN, which stands for missing, only where the function itself is undefined: a
//! distribution function is 0 or 1 beyond the support, and a density is 0 there.

use super::elementary::{
    exp, hazard_of_share, ln_normal, normal, normal_den, share_of_hazard, tan,
};
use super::*;

/// A function of one to four reals.
pub enum Numeric {
    One(fn(f64) -> f64),
    Two(fn(f64, f64) -> f64),
    Three(fn(f64, f64, f64) -> f64),
    Four(fn(f64, f64, f64, f64) -> f64),
}

use Numeric::{Four, One, Three, Two};

/// The least mean, number of successes or probability that some of the distributions accept.
const LEAST: f64 = 1e-10;

/// Stata's functions of a number of events are missing from here on.
const MOST: f64 = 9_007_199_254_740_992.0;

/// The built-in `c.name`, cell by cell.
pub(super) fn call(c: &mut Call<'_>) -> MataResult<MataValue> {
    // Another number of arguments is an error of the function with the fewest.
    let mut counts = std::iter::once(c.n()).chain(1..=4);
    let function = counts.find_map(|count| Some((count, numeric_function(c.name, count)?)));
    let (count, function) = function.expect("a function of this module");
    c.builtin_arity(count, count)?;
    match function {
        One(f) => map1(c, f),
        Two(f) => map2(c, 0, 1, f),
        // Missing degrees of freedom are infinite ones.
        Three(f) if c.name.ends_with("tukeyprob") || c.name.ends_with("dunnettprob") => {
            map3_or(c, Some(f64::INFINITY), f)
        }
        Three(f) => map3(c, f),
        Four(f) => ext::map4(c, f),
    }
}

/// The function `name` of `args` reals, for Mata and for expressions.
#[must_use]
pub fn numeric_function(name: &str, args: usize) -> Option<Numeric> {
    let function = match name {
        "expm1" => One(f64::exp_m1),
        "ln1m" | "log1m" => One(|x| (-x).ln_1p()),
        "ln1p" | "log1p" => One(f64::ln_1p),
        "cloglog" => One(|p| (-(-p).ln_1p()).ln()),
        "invcloglog" => One(|x| if x > 709.0 { 1.0 } else { -(-exp(x)).exp_m1() }),
        "lngamma" => One(lngamma),
        "gamma" => One(|x| match gamma(x) {
            _ if pole(x) => f64::NAN,
            // The library's overflows from about 143 on.
            g if g.is_infinite() => ln_gamma(x).exp(),
            g => g,
        }),
        "digamma" => One(|x| if x <= -1e7 { f64::NAN } else { digamma(x) }),
        "trigamma" => One(trigamma),
        "factorial" => One(factorial),
        "lnfactorial" => One(|x| if whole(x) { lngamma(x + 1.0) } else { f64::NAN }),
        "comb" => Two(comb),
        "t" => Two(|df, t| ttail(df, -t)),
        "ttail" => Two(ttail),
        "invttail" => Two(invttail),
        "invt" => Two(|df, p| -invttail(df, p)),
        "tden" => Two(t_den),
        "chi2" => Two(|df, x| gamma_p(df / 2.0, x / 2.0)),
        "chi2tail" => Two(|df, x| gamma_q(df / 2.0, x / 2.0)),
        // Only in expressions, and without a least number of degrees of freedom.
        "chiprob" => Two(|df, x| {
            let inside = df / 2.0 <= *SHAPES.end();
            gamma_integral(if inside { df / 2.0 } else { f64::NAN }, x / 2.0, false)
        }),
        "invchi2" => Two(|df, p| 2.0 * inv_gamma(df / 2.0, p, true)),
        "invchi2tail" => Two(|df, p| 2.0 * inv_gamma(df / 2.0, p, false)),
        "chi2den" => Two(|df, x| {
            let inside = SHAPES.contains(&(df / 2.0));
            gamma_den(if inside { df / 2.0 } else { f64::NAN }, 2.0, x)
        }),
        "gammap" => Two(gamma_p),
        "gammaptail" => Two(gamma_q),
        "invgammap" => Two(|a, p| inv_gamma(a, p, true)),
        "invgammaptail" => Two(|a, p| inv_gamma(a, p, false)),
        "gammaden" => Four(|a, b, g, x| gamma_den(a, b, x - g)),
        "F" => Three(|d1, d2, f| f_part(d1, d2, f, true)),
        "Ftail" => Three(|d1, d2, f| f_part(d1, d2, f, false)),
        "invF" => Three(|d1, d2, p| inv_f(d1, d2, p, true)),
        "invFtail" => Three(|d1, d2, p| inv_f(d1, d2, p, false)),
        "Fden" => Three(f_den),
        "ibeta" => Three(beta_i),
        "ibetatail" => Three(|a, b, x| {
            let x = x.clamp(0.0, 1.0);
            beta_part(b, a, 1.0 - x, x)
        }),
        "invibeta" => Three(|a, b, p| inv_beta(a, b, p, true)),
        "invibetatail" => Three(|a, b, p| inv_beta(a, b, p, false)),
        "betaden" => Three(beta_den),
        "binomial" => Three(|n, k, p| {
            if !(0.0..=1e17).contains(&n) || !(0.0..=1.0).contains(&p) {
                f64::NAN
            } else if k < 0.0 {
                0.0
            } else if k >= n {
                1.0
            } else {
                beta_part(n - k, k + 1.0, 1.0 - p, p)
            }
        }),
        "binomialtail" => Three(|n, k, p| {
            if !(0.0..=1e17).contains(&n) || !(0.0..=1.0).contains(&p) {
                f64::NAN
            } else if k <= 0.0 {
                1.0
            } else if k > n {
                0.0
            } else {
                beta_i(k, n - k + 1.0, p)
            }
        }),
        "binomialp" => Three(|n, k, p| {
            let (n, k) = (n.floor(), k.floor());
            if !(1.0..=1e6).contains(&n) || k < 0.0 || k > n || !(0.0..=1.0).contains(&p) {
                return f64::NAN;
            }
            if k == 0.0 || k == n {
                return if k == 0.0 { 1.0 - p } else { p }.powf(n);
            }
            beta_power(k, n - k, p, 1.0 - p) * n / (k * (n - k))
        }),
        "poisson" => Two(|m, k| {
            if m < LEAST || k < 0.0 || m.max(k) >= MOST {
                return f64::NAN;
            }
            gamma_q(k.floor() + 1.0, m)
        }),
        "poissontail" => Two(|m, k| {
            if m < LEAST || k < 0.0 || m.max(k) >= MOST {
                f64::NAN
            } else if k < 1.0 {
                1.0
            } else {
                gamma_p(k.floor(), m)
            }
        }),
        "poissonp" => Two(|m, k| {
            if !(LEAST..=1e8).contains(&m) || !(0.0..=1e9).contains(&k) {
                return f64::NAN;
            }
            events(m, k.floor())
        }),
        // The probability of a success, or the mean, that gives the probability `p`.
        "invbinomial" => Three(|n, k, p| {
            let (n, k) = (n.floor(), k.floor());
            inner(k >= 0.0 && k < n, p, |p| inv_beta(k + 1.0, n - k, p, false))
        }),
        "invbinomialtail" => Three(|n, k, p| {
            let (n, k) = (n.floor(), k.floor());
            inner(k >= 1.0 && k <= n, p, |p| inv_beta(k, n - k + 1.0, p, true))
        }),
        "invnbinomial" => Three(|n, k, p| {
            let k = k.floor();
            inner(n >= LEAST && (0.0..MOST).contains(&k), p, |p| {
                inv_beta(n, k + 1.0, p, true)
            })
        }),
        "invnbinomialtail" => Three(|n, k, p| {
            let k = k.floor();
            inner(n >= LEAST && (1.0..MOST).contains(&k), p, |p| {
                inv_beta(n, k, p, false)
            })
        }),
        "invpoisson" => Two(|k, p| {
            let k = k.floor();
            inner((0.0..MOST).contains(&k), p, |p| {
                inv_gamma(k + 1.0, p, false)
            })
        }),
        "invpoissontail" => Two(|k, p| {
            let k = k.floor();
            inner((1.0..MOST).contains(&k), p, |p| inv_gamma(k, p, true))
        }),
        "nbinomial" => Three(|n, k, p| failures(n, k, p, |k| beta_i(n, k + 1.0, p))),
        "nbinomialtail" => Three(|n, k, p| {
            failures(n, k, p, |k| match k {
                0.0 => 1.0,
                _ => beta_part(k, n, 1.0 - p, p),
            })
        }),
        "nbinomialp" => Three(|n, k, p| {
            failures(n, k, p, |k| match k {
                _ if n > 1e6 || k > 1e10 => f64::NAN,
                0.0 => p.powf(n),
                _ => beta_power(n, k, p, 1.0 - p) / k,
            })
        }),
        "exponential" => Two(|b, x| exponential(b, x, share_of_hazard)),
        "exponentialtail" => Two(|b, x| exponential(b, x, |z| exp(-z))),
        "exponentialden" => Two(|b, x| exponential(b, x, |z| exp(-z) / b)),
        "invexponential" => Two(|b, p| inv_exponential(b, hazard_of_share(p))),
        "invexponentialtail" => Two(|b, p| inv_exponential(b, -p.ln())),
        "hypergeometric" => Four(|m, s, n, k| hypergeometric([m, s, n, k], true)),
        "hypergeometricp" => Four(|m, s, n, k| hypergeometric([m, s, n, k], false)),
        "nchi2" => Three(|df, np, x| noncentral_chi2(df, np, x, true)),
        "nchi2tail" => Three(|df, np, x| noncentral_chi2(df, np, x, false)),
        "invnchi2" => Three(|df, np, p| inv_noncentral_chi2(df, np, p, true)),
        "invnchi2tail" => Three(|df, np, p| inv_noncentral_chi2(df, np, p, false)),
        "nchi2den" => Three(|df, np, x| {
            let (a, y) = (df / 2.0, x / 2.0);
            if !(CHI2.contains(&df) && (0.0..=1e4).contains(&np)) {
                f64::NAN
            } else if x <= 0.0 {
                (-np / 2.0).exp() * gamma_den(a, 2.0, x)
            } else {
                let density = |j| [0.0, gamma_den(a + j, 2.0, x)];
                over_events(np, 0.0, density, |j| y / (a + j))
            }
        }),
        "npnchi2" => Three(|df, x, p| {
            let inner = 2_f64.powi(-30)..=1.0 - 2_f64.powi(-20);
            let valid = CHI2.contains(&df) && x > 0.0 && inner.contains(&p);
            let (a, y) = (df / 2.0, x / 2.0);
            let change = |j| gamma_power(a + j, y) / (a + j);
            let below = |j| [gamma_p(a + j, y), change(j)];
            let part = |np| over_events(np, -1.0, below, |j| y / (a + j + 1.0));
            centre(valid, 0.0..=1e4, 1.0, p, part)
        }),
        "nibeta" => Four(|a, b, np, x| noncentral_beta(1e4, a, b, np, (x, 1.0 - x), true)),
        "nbetaden" => {
            Four(|a, b, np, x| noncentral_beta_den(a, b, np, (x, 1.0 - x), x * (1.0 - x)))
        }
        "invnibeta" => Four(|a, b, np, p| {
            let part = |x| noncentral_beta(1e3, a, b, np, (x, 1.0 - x), true);
            // Stata does not look at the shapes for the ends.
            let end = np <= 1e3 && (p == 0.0 || p == 1.0);
            match np {
                _ if end => p,
                0.0 => inv_beta(a, b, p, true),
                _ => quantile(1.0, p, true, part),
            }
        }),
        "nF" => Four(|d1, d2, np, f| noncentral_f(d1, d2, np, f, true)),
        "nFtail" => Four(|d1, d2, np, f| noncentral_f(d1, d2, np, f, false)),
        "nFden" => Four(|d1, d2, np, f| {
            if f < 0.0 && np > 1e3 && d1 > 0.0 && d2 > 0.0 {
                return 0.0;
            }
            let (a, b) = (d1 / 2.0, d2 / 2.0);
            let density = noncentral_beta_den(a, b, np, shares(d1, f.max(0.0), d2), f);
            // Stata's numbers vanish for so many degrees of freedom.
            density * f64::from(u8::from(a.max(b) <= *SHAPES.end()))
        }),
        "invnF" => Four(|d1, d2, np, p| {
            let valid = [d1, d2].iter().all(|d| (1e-6..=1e6).contains(d));
            let most = 1.0 - 2_f64.powi(-12);
            if !valid || p > most {
                f64::NAN
            } else if np == 0.0 {
                inv_f(d1, d2, p, true)
            } else if p == 0.0 || p >= 1e-8 {
                quantile(f64::MAX, p, true, |f| noncentral_f(d1, d2, np, f, true))
            } else {
                f64::NAN
            }
        }),
        "invnFtail" => Four(|d1, d2, np, p| {
            let p = if p < 1e-14 { f64::NAN } else { p };
            let part = |f| noncentral_f(d1, d2, np, f, false);
            let end = np <= 1e3 && p == 1.0;
            match np {
                _ if end => 0.0,
                0.0 => inv_f(d1, d2, p, false),
                _ => quantile(f64::MAX, p, false, part),
            }
        }),
        "npnF" => Four(|d1, d2, f, p| {
            let part = |np| noncentral_f(d1, d2, np, f, true);
            centre(
                f > 0.0 && (1e-8..=0.9995).contains(&p),
                0.0..=1e4,
                1.0,
                p,
                part,
            )
        }),
        "nt" => Three(|df, np, t| match ttail(df, -t) {
            // Every bit of `t()`, as in Stata, which takes fewer degrees of freedom here.
            central if np == 0.0 && df <= 1e10 && !central.is_nan() => central,
            _ => noncentral_t(df, np, t, normal),
        }),
        "nttail" => Three(|df, np, t| noncentral_t(df, np, t, |z| normal(-z))),
        "ntden" => Three(noncentral_t_den),
        "invnt" => Three(|df, np, p| inv_noncentral_t(df, np, p, true)),
        "invnttail" => Three(|df, np, p| inv_noncentral_t(df, np, p, false)),
        "npnt" => Three(|df, t, p| {
            let valid = df <= 1e8 && !not_beyond(1e-8, p).is_nan();
            centre(valid, -1e3..=1e3, t, p, |np| {
                noncentral_t(df, np, t, normal)
            })
        }),
        "tukeyprob" => Three(tukey),
        "invtukeyprob" => Three(|k, df, p| quantile(f64::MAX, p, true, |q| tukey(k, df, q))),
        "dunnettprob" => Three(|k, df, d| dunnett(k, df)(d)),
        "invdunnettprob" => Three(|k, df, p| quantile(f64::MAX, p, true, dunnett(k, df))),
        "lnigammaden" => Three(|a, b, x| {
            if a > 0.0 && b > 0.0 && x > 0.0 {
                times_ln(a, b) - ln_gamma(a) - (a + 1.0) * x.ln() - b / x
            } else {
                f64::NAN
            }
        }),
        _ => return located(name, args),
    };
    let count = match function {
        One(_) => 1,
        Two(_) => 2,
        Three(_) => 3,
        Four(_) => 4,
    };
    (count == args).then_some(function)
}

/// The distributions with a location, which may be left out, and a scale.
fn located(name: &str, args: usize) -> Option<Numeric> {
    use std::f64::consts::{LN_2, PI};
    /// The function of `(m, s, x)`, of `(s, x)` and of `x`.
    macro_rules! scaled {
        ($least:literal, $f:expr) => {
            match args {
                1 if $least == 1 => One(|x| $f(0.0, 1.0, x)),
                2 if $least == 1 => Two(|s, x| $f(0.0, s, x)),
                3 => Three($f),
                _ => return None,
            }
        };
    }
    /// The function of `(a, b, g, x)` and of `(a, b, x)`.
    macro_rules! shaped {
        ($f:expr) => {
            match args {
                3 => Three(|a, b, x| $f(a, b, 0.0, x)),
                4 => Four($f),
                _ => return None,
            }
        };
    }
    Some(match name {
        "weibull" => shaped!(|a, s, g, x| weibull(a, 1.0, s, g, x, share_of_hazard)),
        "weibulltail" => shaped!(|a, s, g, x| weibull(a, 1.0, s, g, x, |h| exp(-h))),
        "weibullden" => shaped!(|a, s, g, x| weibull_den(a, 1.0, s, g, x)),
        "invweibull" => shaped!(|a, s, g, p| inv_weibull(a, 1.0, s, g, hazard_of_share(p))),
        "invweibulltail" => shaped!(|a, s, g, p: f64| inv_weibull(a, 1.0, s, g, -p.ln())),
        "weibullph" => shaped!(|a, b, g, x| weibull(a, b, 1.0, g, x, share_of_hazard)),
        "weibullphtail" => shaped!(|a, b, g, x| weibull(a, b, 1.0, g, x, |h| exp(-h))),
        "weibullphden" => shaped!(|a, b, g, x| weibull_den(a, b, 1.0, g, x)),
        "invweibullph" => shaped!(|a, b, g, p| inv_weibull(a, b, 1.0, g, hazard_of_share(p))),
        "invweibullphtail" => shaped!(|a, b, g, p: f64| inv_weibull(a, b, 1.0, g, -p.ln())),
        "logistic" => scaled!(1, |m, s, x| at(m, s, x, logistic)),
        "logistictail" => scaled!(1, |m, s, x| at(m, s, x, |z| logistic(-z))),
        "logisticden" => scaled!(1, |m, s, x| at(m, s, x, |z| {
            let e = exp(-z.abs());
            e / (s * (1.0 + e) * (1.0 + e))
        })),
        "invlogistic" => scaled!(1, |m, s, p| back(m, s, p, |p| (p / (1.0 - p)).ln())),
        "invlogistictail" => scaled!(1, |m, s, p| back(m, s, p, |p| -(p / (1.0 - p)).ln())),
        "cauchy" => scaled!(3, |m, s, x| at(m, s, x, |z| 0.5 + z.atan() / PI)),
        "cauchytail" => scaled!(3, |m, s, x| at(m, s, x, |z| 0.5 - z.atan() / PI)),
        "cauchyden" => scaled!(3, |m, s, x| at(0.0, s, 0.0, |_| {
            s / PI / (s * s + (x - m) * (x - m))
        })),
        "lncauchyden" => scaled!(3, |m, s: f64, x| at(m, s, x, |z| {
            let square = match z.abs() {
                far if far > 1e150 => 2.0 * far.ln(),
                near => (near * near).ln_1p(),
            };
            -PI.ln() - s.ln() - square
        })),
        "invcauchy" => scaled!(3, |m, s, p| back(m, s, not_beyond(1e-8, p), |p| {
            tan(PI * (p - 0.5))
        })),
        "invcauchytail" => scaled!(3, |m, s, p| back(m, s, not_beyond(1e-8, p), |p| {
            tan(PI * (0.5 - p))
        })),
        "laplace" => scaled!(3, |m, s, x| at(m, s, x, laplace)),
        "laplacetail" => scaled!(3, |m, s, x| at(m, s, x, |z| laplace(-z))),
        "laplaceden" => scaled!(3, |m, s, x| at(m, s, x, |z| 0.5 / s * exp(-z.abs()))),
        "lnlaplaceden" => scaled!(3, |m, s: f64, x| at(m, s, x, |z| -z.abs() - LN_2) - s.ln()),
        "invlaplace" => scaled!(3, |m, s, p| back(m, s, not_beyond(1e-8, p), inv_laplace)),
        "invlaplacetail" => scaled!(3, |m, s, p| back(m, s, not_beyond(1e-8, p), |p| {
            -inv_laplace(p)
        })),
        "igaussian" => scaled!(3, |m, a, x| igaussian(m, a, x, true)),
        "igaussiantail" => scaled!(3, |m, a, x| igaussian(m, a, x, false)),
        "igaussianden" => scaled!(3, |m, a, x| {
            if x <= 0.0 {
                0.0
            } else {
                exp(ln_igaussian_den(m, a, x))
            }
        }),
        "lnigaussianden" => scaled!(3, ln_igaussian_den),
        "invigaussian" => scaled!(3, |m, a, p| inv_igaussian(m, a, p, true)),
        "invigaussiantail" => scaled!(3, |m, a, p| inv_igaussian(m, a, p, false)),
        _ => return None,
    })
}

/// The degrees of freedom that the noncentral chi-squared functions accept.
const CHI2: std::ops::RangeInclusive<f64> = 2e-10..=1e6;

/// The Poisson probability of `k` events for the mean `m`.
fn events(m: f64, k: f64) -> f64 {
    if k == 0.0 {
        (-m).exp()
    } else {
        gamma_power(k, m) / k
    }
}

/// The mean of a value over the number of events `j` of a Poisson distribution of mean `np / 2`,
/// which is what makes a distribution noncentral. `at(j)` is the value and its change from `j` to
/// `j + 1`, whose sign is `sign`, and `ratio(j)` takes the change to the next one. With a `sign`
/// of zero the mean is that of the second number itself, a density.
fn over_events(
    np: f64,
    sign: f64,
    at: impl Fn(f64) -> [f64; 2],
    ratio: impl Fn(f64) -> f64,
) -> f64 {
    let mean = np / 2.0;
    let mut mode = mean.floor();
    if sign == 0.0 {
        // The largest term of a density can be far from there.
        let (mut low, mut high) = (0.0, mean.max(1e4));
        while high - low > 1.0 {
            let middle = (0.5 * (low + high)).floor();
            if mean / (middle + 1.0) * ratio(middle) > 1.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        mode = low;
    }
    let (start, top) = (at(mode), events(mean, mode));
    let mut sum = 0.0;
    for up in [true, false] {
        let (mut j, mut weight, [mut value, mut change]) = (mode, top, start);
        let mut last = 0.0;
        while weight > 0.0 {
            let term = weight * if sign == 0.0 { change } else { value };
            if up || j < mode {
                sum += term;
            }
            if term < last && term <= 1e-17 * sum || !(up || j > 0.0) {
                break;
            }
            last = term;
            if up {
                value += sign * change;
                change *= ratio(j);
                j += 1.0;
                weight *= mean / j;
            } else {
                weight *= j / mean;
                j -= 1.0;
                change /= ratio(j);
                value -= sign * change;
            }
        }
    }
    sum
}

/// The noncentral beta distribution below `x`, or above it, where `y = 1 - x`.
fn noncentral_beta(most: f64, a: f64, b: f64, np: f64, (x, y): (f64, f64), below: bool) -> f64 {
    if !(a > 0.0 && b > 0.0 && (0.0..=most).contains(&np)) {
        return f64::NAN;
    }
    if x <= 0.0 || y <= 0.0 {
        return f64::from(u8::from((x > 0.0) == below));
    }
    let at = |j: f64| {
        let part = if !(SHAPES.contains(&(a + j)) && SHAPES.contains(&b)) {
            f64::MAX
        } else if below {
            beta_part(a + j, b, x, y)
        } else {
            beta_part(b, a + j, y, x)
        };
        [part, beta_power(a + j, b, x, y) / (a + j)]
    };
    let ratio = |j: f64| x * (a + b + j) / (a + j + 1.0);
    let sum = over_events(np, if below { -1.0 } else { 1.0 }, at, ratio);
    match sum {
        // Shapes out of range. Stata's missing value counts as more than 1 here.
        _ if sum > 2.0 && np == 0.0 => f64::NAN,
        _ if sum > 2.0 => f64::from(u8::from(below)),
        _ if sum > 1.0 => 1.0,
        _ => sum,
    }
}

/// `x * y / unit` times the density of the noncentral beta distribution.
fn noncentral_beta_den(a: f64, b: f64, np: f64, (x, y): (f64, f64), unit: f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && (0.0..=1e3).contains(&np)) {
        return f64::NAN;
    }
    if x <= 0.0 || y <= 0.0 {
        return 0.0;
    }
    if np > 0.0 && 1.0 + a == 1.0 {
        // As in Stata, which ends its sum once the events have a probability of 1 - 1e-10.
        let central = (-np / 2.0).exp();
        let is_all = central >= 1.0 - 1e-10;
        return if is_all {
            central * beta_power(a, b, x, y) / unit
        } else {
            f64::NAN
        };
    }
    // The terms are too small for a number without a very small unit.
    let (each, unit) = if unit < 1e-30 {
        (unit, 1.0)
    } else {
        (1.0, unit)
    };
    let at = |j: f64| [0.0, beta_per(a + j, b, x, y, each)];
    over_events(np, 0.0, at, |j| x * (a + b + j) / (a + j)) / unit
}

fn noncentral_chi2(df: f64, np: f64, x: f64, below: bool) -> f64 {
    if !(CHI2.contains(&df) && (0.0..=1e4).contains(&np)) {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::from(u8::from(!below));
    }
    let (a, mean, y) = (df / 2.0, np / 2.0, x / 2.0);
    if y < mean && gamma_power(a + mean, y) == 0.0 {
        // The terms around the mean are 0, those of the first few events need not be so.
        let term = |j| events(mean, j) * gamma_p(a + j, y);
        let sum: f64 = (0..40).map(f64::from).map(term).sum();
        return if below { sum } else { 1.0 - sum };
    }
    let at = |j| {
        let part = if below { gamma_p } else { gamma_q };
        [part(a + j, y), gamma_power(a + j, y) / (a + j)]
    };
    let sign = if below { -1.0 } else { 1.0 };
    over_events(np, sign, at, |j| y / (a + j + 1.0)).clamp(0.0, 1.0)
}

fn inv_noncentral_chi2(df: f64, np: f64, p: f64, below: bool) -> f64 {
    // Black-box Stata 19.5: missing for shares beyond these.
    let most = 1.0 - 0.5_f64.powi(30);
    let too_far = if below {
        p > most
    } else {
        np > 0.0 && (p < 1e-100 || (p > most && p < 1.0))
    };
    if too_far {
        return f64::NAN;
    }
    quantile(f64::MAX, p, below, |x| noncentral_chi2(df, np, x, below))
}

fn noncentral_f(d1: f64, d2: f64, np: f64, f: f64, below: bool) -> f64 {
    let limits = 2e-10..=1e8;
    if below && !(limits.contains(&d1) && limits.contains(&d2)) {
        return f64::NAN;
    }
    let part = shares(d1, f.max(0.0), d2);
    noncentral_beta(
        if below { 1e4 } else { 1e3 },
        d1 / 2.0,
        d2 / 2.0,
        np,
        part,
        below,
    )
}

/// Where the rising function `f` is 0. `next(x, by)` is the point that lies `by` steps from `x`.
fn root(
    f: impl Fn(f64) -> f64,
    start: f64,
    limits: std::ops::RangeInclusive<f64>,
    next: impl Fn(f64, f64) -> f64,
) -> f64 {
    let (least, most) = limits.into_inner();
    let mut near = [start, f(start)];
    if near[1].is_nan() || near[1] == 0.0 {
        return start + near[1];
    }
    let rises = near[1] < 0.0;
    let mut by = if rises { 1.0 } else { -1.0 };
    let far = loop {
        let x = next(near[0], by).clamp(least, most);
        let far = [x, f(x)];
        if far[1] == 0.0 || far[1].is_nan() {
            return x + far[1];
        } else if (far[1] < 0.0) != rises {
            break far;
        } else if x == near[0] {
            return f64::NAN;
        }
        near = far;
        by *= 2.0;
    };
    // Regula falsi, where the value of an end that stays is halved, with bisections in between.
    let [mut low, mut high] = if rises { [near, far] } else { [far, near] };
    let mut last = 0.0;
    for step in 0..400 {
        let width = high[0] - low[0];
        let bit = (f64::EPSILON * low[0].abs().max(high[0].abs())).max(f64::from_bits(1));
        let x = if width <= 2.0 * bit {
            // The last few numbers in between, one by one.
            low[0].next_up()
        } else if step % 4 < 3 {
            let x = low[0] + width * low[1] / (low[1] - high[1]);
            x.clamp(low[0] + bit, high[0] - bit)
        } else if low[0] > 0.0 && high[0] / low[0] > 4.0 {
            low[0].sqrt() * high[0].sqrt()
        } else {
            low[0] + 0.5 * width
        };
        if x >= high[0] {
            break;
        }
        let value = f(x);
        if value == 0.0 || value.is_nan() {
            return x + value;
        } else if value < 0.0 {
            low = [x, value];
            high[1] *= if last < 0.0 { 0.5 } else { 1.0 };
        } else {
            high = [x, value];
            low[1] *= if last > 0.0 { 0.5 } else { 1.0 };
        }
        last = value;
    }
    high[0]
}

/// The point from 0 to `most` below which, or above which, the probability `part` is `p`.
pub(super) fn quantile(most: f64, p: f64, below: bool, part: impl Fn(f64) -> f64) -> f64 {
    let start = most.min(2.0) / 2.0;
    let least = if below { 0.0 } else { 1.0 };
    let sign = 1.0 - 2.0 * least;
    // A missing value is larger than every probability.
    let from_p = |x: f64| sign * (Some(part(x)).filter(|v| !v.is_nan()).unwrap_or(2.0) - p);
    match p {
        _ if part(start).is_nan() => f64::NAN,
        _ if p == least => 0.0,
        _ if p == 1.0 - least && most == 1.0 => 1.0,
        _ => inner(true, p, |_| {
            root(from_p, start, 0.0..=most, |x, by| x * by.exp2())
        }),
    }
}

/// `quantile` by the smaller one of the two tails. Next to 1 a probability is too coarse, while
/// `1 - p` is exact.
fn quantile_by_tail(most: f64, p: f64, below: bool, part: impl Fn(f64, bool) -> f64) -> f64 {
    let (p, below) = if p > 0.5 {
        (1.0 - p, !below)
    } else {
        (p, below)
    };
    quantile(most, p, below, |x| part(x, below))
}

fn inv_gamma(a: f64, p: f64, below: bool) -> f64 {
    let part = |x, below| if below { gamma_p(a, x) } else { gamma_q(a, x) };
    quantile_by_tail(f64::MAX, p, below, part)
}

fn inv_beta(a: f64, b: f64, p: f64, below: bool) -> f64 {
    quantile_by_tail(1.0, p, below, |x, below| match below {
        true => beta_i(a, b, x),
        false => beta_part(b, a, 1.0 - x, x),
    })
}

fn inv_f(d1: f64, d2: f64, p: f64, below: bool) -> f64 {
    quantile_by_tail(f64::MAX, p, below, |x, below| f_part(d1, d2, x, below))
}

/// The noncentrality in `limits` at which `part`, which falls with it, is `p`.
fn centre(
    valid: bool,
    limits: std::ops::RangeInclusive<f64>,
    start: f64,
    p: f64,
    part: impl Fn(f64) -> f64,
) -> f64 {
    if !valid {
        return f64::NAN;
    }
    let start = start.clamp(*limits.start(), *limits.end());
    root(|np| p - part(np), start, limits, |np, by| np + by)
}

/// The mean of `f(s)` for an estimate `s` of a standard deviation of 1 with `df` degrees of
/// freedom. `f` is a function of `t * s - np`, which hardly changes for very small `s`.
fn over_scale(df: f64, np: f64, t: f64, f: impl Fn(f64) -> f64) -> f64 {
    let flat = 1e-17 / t.abs().max(1.0);
    let step = 0.4 / (2.0 * df + np * np + 9.0).sqrt();
    let a = 0.5 * df;
    let top = 2.0 * step * gamma_power(a, a);
    // `deviance(a, a * s * s)`, whose second number may be too small for a `double`.
    let distance = |s: f64, ln: f64| match s {
        _ if s < 0.5 => a * (s * s - 1.0 - 2.0 * ln),
        _ => deviance(a, a * s * s),
    };
    let mut sum = 0.0;
    for (start, side) in [(0.0, step), (-step, -step)] {
        let (mut at, mut last) = (start, 0.0);
        loop {
            let s = f64::exp(at);
            let mass = top * (-distance(s, at)).exp();
            if s < flat {
                // The weights of the rest are a geometric series.
                sum += mass / -(-df * step).exp_m1() * f(0.0);
                break;
            }
            let term = mass * f(s);
            sum += term;
            if mass == 0.0 || term < last && term <= 1e-17 * sum {
                break;
            }
            last = term;
            at += side;
        }
    }
    sum
}

/// The noncentral t distribution, where `part` is that of the standard normal one.
fn noncentral_t(df: f64, np: f64, t: f64, part: impl Fn(f64) -> f64) -> f64 {
    if !((1e-100..=1e10).contains(&df) && np.abs() <= 1e3) {
        return f64::NAN;
    }
    if t == 0.0 || df / (t * t) == 0.0 {
        // Stata takes such a `t` as infinite.
        return part(t - np);
    }
    over_scale(df, np, t, |s| part(t * s - np)).min(1.0)
}

fn noncentral_t_den(df: f64, np: f64, t: f64) -> f64 {
    if !((1e-100..=1e10).contains(&df) && np.abs() <= 1e3) {
        return f64::NAN;
    }
    if np == 0.0 {
        return t_den(df, t);
    } else if df / (t * t) == 0.0 {
        return 0.0;
    }
    over_scale(df, np, t, |s| s * normal_den(t * s - np))
}

fn inv_noncentral_t(df: f64, np: f64, p: f64, below: bool) -> f64 {
    if !(1.0..=1e6).contains(&df) {
        return f64::NAN;
    }
    if np == 0.0 && below {
        return -invttail(df, p);
    }
    if not_beyond(1e-8, p).is_nan() {
        return f64::NAN;
    }
    let sign = if below { 1.0 } else { -1.0 };
    let part = |t: f64| noncentral_t(df, np, t, |z| normal(sign * z));
    let middle = part(0.0);
    if p == middle {
        0.0
    } else if (p > middle) == below {
        quantile(f64::MAX, p, below, part)
    } else {
        -quantile(f64::MAX, p, !below, |t| part(-t))
    }
}

/// The nodes and weights of the Gauss rule with `n` nodes for a distribution. Its orthogonal
/// polynomials have the coefficients `(centre, square)` of a step from `k` to `k + 1`.
fn gauss_rule(n: u32, step: impl Fn(f64) -> (f64, f64)) -> Vec<(f64, f64)> {
    let far = step(f64::from(n));
    let far = far.0 + 2.0 * far.1.sqrt() + 1.0;
    let node = |i: u32| {
        let (mut low, mut high) = (-far, far);
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                return middle;
            }
            // The number of nodes below the middle (Sturm).
            let (mut below, mut last) = (0, 1.0);
            for (centre, square) in (0..n).map(|k| step(f64::from(k))) {
                last = centre - middle - square / last;
                below += u32::from(last < 0.0);
            }
            if below > i {
                high = middle;
            } else {
                low = middle;
            }
        }
    };
    let weight = |x: f64| {
        let (mut value, mut before, mut sum) = (1.0, 0.0, 0.0);
        for k in (0..n).map(f64::from) {
            sum += value * value;
            let ((centre, square), next) = (step(k), step(k + 1.0).1.sqrt());
            (value, before) = (
                ((x - centre) * value - square.sqrt() * before) / next,
                value,
            );
        }
        1.0 / sum
    };
    (0..n).map(node).map(|x| (x, weight(x))).collect()
}

/// The largest difference between `k` means in units of their standard error (Copenhaver and
/// Holland, 1988). As in Stata the integrals are sums over few nodes.
fn tukey(k: f64, df: f64, q: f64) -> f64 {
    static RULES: std::sync::LazyLock<[Vec<(f64, f64)>; 2]> = std::sync::LazyLock::new(|| {
        [12, 16].map(|n| gauss_rule(n, |k| (0.0, k * k / (4.0 * k * k - 1.0))))
    });
    if !(k == k.trunc() && (2.0..=1e6).contains(&k) && df >= 2.0) {
        return f64::NAN;
    }
    if q <= 0.0 {
        return 0.0;
    }
    let [inner, outer] = &*RULES;
    let known = |q: f64| {
        let half = 0.5 * q;
        if half >= 8.0 {
            return 1.0;
        }
        let mut sum = (1.0 - 2.0 * normal(-half)).powf(k);
        let parts = if q < 3.0 { 3 } else { 2 };
        let width = (8.0 - half) / f64::from(parts);
        for middle in (0..parts).map(|i| half + (f64::from(i) + 0.5) * width) {
            for &(x, weight) in inner {
                let z = middle + 0.5 * width * x;
                let share = normal(q - z) - normal(-z);
                sum += 2.0 * k * width * weight * normal_den(z) * share.powf(k - 1.0);
            }
        }
        sum.min(1.0)
    };
    let width = match df {
        _ if df > 25_000.0 => return known(q),
        _ if df > 5000.0 => 0.25,
        _ if df > 800.0 => 0.5,
        _ if df > 100.0 => 1.0,
        _ => 2.0,
    };
    let mut sum = 0.0;
    for i in (0..50).map(f64::from) {
        let part = |&(x, weight): &(f64, f64)| {
            // Twice the square of the estimated standard deviation.
            let y = width * (i + 0.5 + 0.5 * x);
            let mass = width * weight * gamma_den(0.5 * df, 4.0 / df, y);
            if mass < 1e-25 {
                return 0.0;
            }
            mass * known(q * (0.5 * y).sqrt())
        };
        let part = outer.iter().map(part).sum::<f64>();
        sum += part;
        if (i + 1.0) * width >= 2.0 && part < 1e-14 * sum {
            break;
        }
    }
    sum
}

/// The largest absolute difference between `k` means and that of a control group, as a function
/// of its size. As in Stata the integrals are sums over few nodes.
fn dunnett(k: f64, df: f64) -> impl Fn(f64) -> f64 {
    static NORMAL: std::sync::LazyLock<Vec<(f64, f64)>> =
        std::sync::LazyLock::new(|| gauss_rule(12, |k| (0.0, k)));
    let valid = k == k.trunc() && k >= 1.0 && df >= 2.0;
    let scales = match df {
        _ if !valid => Vec::new(),
        _ if df > 322.0 => vec![(1.0, 1.0)],
        _ => {
            let half = 0.5 * df;
            let rule = gauss_rule(18, |k| (2.0 * k + half, k * (k + half - 1.0)));
            rule.iter()
                .map(|&(y, weight)| ((y / half).sqrt(), weight))
                .collect()
        }
    };
    move |d| {
        if !valid || d <= 0.0 {
            return if valid { 0.0 } else { f64::NAN };
        }
        let known = |far: f64| {
            let inside = |z: f64| normal(z + far) - normal(z - far);
            let part = |&(z, weight): &(f64, f64)| weight * inside(z).powf(k);
            NORMAL.iter().map(part).sum::<f64>()
        };
        let part = |&(s, weight): &(f64, f64)| weight * known(std::f64::consts::SQRT_2 * d * s);
        scales.iter().map(part).sum()
    }
}

/// `f(p)` for a probability between 0 and 1 and parameters that are `valid`.
fn inner(valid: bool, p: f64, f: impl Fn(f64) -> f64) -> f64 {
    if valid && p > 0.0 && p < 1.0 {
        f(p)
    } else {
        f64::NAN
    }
}

/// `p`, or missing for a probability closer to 0 or 1 than `least`.
fn not_beyond(least: f64, p: f64) -> f64 {
    if p < least || p > 1.0 - least {
        f64::NAN
    } else {
        p
    }
}

/// `f` of the number of failures `k` before the `n`th success.
fn failures(n: f64, k: f64, p: f64, f: impl Fn(f64) -> f64) -> f64 {
    if (LEAST..=1e17).contains(&n) && (0.0..MOST).contains(&k) && p > 0.0 && p <= 1.0 {
        f(k.floor())
    } else {
        f64::NAN
    }
}

fn exponential(b: f64, x: f64, f: impl Fn(f64) -> f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    at(0.0, b, x, f)
}

/// `f` of `x` in units of the scale `s` from the location `m`.
fn at(m: f64, s: f64, x: f64, f: impl Fn(f64) -> f64) -> f64 {
    if s > 0.0 { f((x - m) / s) } else { f64::NAN }
}

/// The value at the location `m` and scale `s` whose standard quantile is `f(p)`.
fn back(m: f64, s: f64, p: f64, f: impl Fn(f64) -> f64) -> f64 {
    inner(s > 0.0, p, |p| m + s * f(p))
}

/// The cumulative hazard `b * ((x - g) / s)^a`.
fn weibull_hazard(a: f64, b: f64, s: f64, g: f64, x: f64) -> f64 {
    let z = (x - g) / s;
    // The quotient may be too large or too small for a number although its power is not.
    let ln = if z.is_normal() {
        z.ln()
    } else {
        (x - g).ln() - s.ln()
    };
    (b.ln() + a * ln).exp()
}

/// `f` of the cumulative hazard at `x`.
fn weibull(a: f64, b: f64, s: f64, g: f64, x: f64, f: impl Fn(f64) -> f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && s > 0.0) {
        f64::NAN
    } else if x < g {
        // Stata's tail is zero there too.
        0.0
    } else {
        f(weibull_hazard(a, b, s, g, x))
    }
}

fn weibull_den(a: f64, b: f64, s: f64, g: f64, x: f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && s > 0.0) {
        return f64::NAN;
    }
    if x < g || x == g && a > 1.0 {
        return 0.0;
    }
    if x == g {
        return if a == 1.0 { b / s } else { f64::NAN };
    }
    if a == 1.0 {
        // Stata's density of shape 1 is that of the exponential distribution, to the last digit.
        return b * exp(-b * ((x - g) / s)) / s;
    }
    let h = weibull_hazard(a, b, s, g, x);
    match exp(-h) {
        0.0 => 0.0,
        tail => tail * h * a / (x - g),
    }
}

/// Where the cumulative hazard is `h`.
fn inv_weibull(a: f64, b: f64, s: f64, g: f64, h: f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && s > 0.0 && h > 0.0 && h < f64::INFINITY) {
        f64::NAN
    } else if a == 1.0 {
        g + s * (h / b)
    } else {
        g + s * ((h / b).ln() / a).exp()
    }
}

fn inv_exponential(b: f64, h: f64) -> f64 {
    if b > 0.0 && h > 0.0 && h < f64::INFINITY {
        b * h
    } else {
        f64::NAN
    }
}

/// The part of the standard logistic distribution below `z`: 0 where Stata's `exp(-z)` is missing.
fn logistic(z: f64) -> f64 {
    if z < -709.0 {
        0.0
    } else {
        1.0 / (1.0 + (-z).exp())
    }
}

fn laplace(z: f64) -> f64 {
    if z <= 0.0 {
        0.5 * exp(z)
    } else {
        1.0 - 0.5 * exp(-z)
    }
}

fn inv_laplace(p: f64) -> f64 {
    let from_the_middle = p - 0.5;
    (-2.0 * from_the_middle.abs())
        .ln_1p()
        .copysign(from_the_middle)
}

/// The inverse Gaussian distribution of mean `m` and shape `a` below `x`, or above it.
fn igaussian(m: f64, a: f64, x: f64, below: bool) -> f64 {
    if !(m > 0.0 && a > 0.0) {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::from(u8::from(!below));
    }
    let root = (a / x).sqrt();
    let far = -root * (x / m + 1.0);
    let second = (2.0 * a / m + ln_normal(far)).exp();
    if below {
        normal(root * (x / m - 1.0)) + second
    } else {
        normal(-root * (x / m - 1.0)) - second
    }
}

fn inv_igaussian(m: f64, a: f64, p: f64, below: bool) -> f64 {
    if p <= LEAST || p > 1.0 - LEAST {
        return f64::NAN;
    }
    quantile_by_tail(f64::MAX, p, below, |x, below| igaussian(m, a, x, below))
}

fn ln_igaussian_den(m: f64, a: f64, x: f64) -> f64 {
    if !(m > 0.0 && a > 0.0 && x > 0.0) {
        return f64::NAN;
    }
    let z = (x - m) / m;
    0.5 * (a / std::f64::consts::TAU).ln() - 1.5 * x.ln() - 0.5 * a * z * (z / x)
}

/// The whole number `x` stands for, if `x` is as close to it as Stata asks for counts up to `n`.
#[must_use]
pub fn count(x: f64, n: f64) -> Option<f64> {
    let near = x.round();
    let limit = 1e-5 * if near == 0.0 { 1.0 } else { n.max(1.0) };
    ((x - near).abs() < limit).then_some(near)
}

fn whole(x: f64) -> bool {
    x >= 0.0 && x == x.trunc()
}

/// Where the gamma function has a pole.
fn pole(x: f64) -> bool {
    x <= 0.0 && x == x.trunc()
}

/// `x * ln(y)`, zero for `x == 0` even where `y` is zero too.
fn times_ln(x: f64, y: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x * y.ln() }
}

/// The logarithm of the absolute value of the gamma function.
fn lngamma(x: f64) -> f64 {
    if pole(x) || x <= -2_147_483_648.0 {
        f64::NAN
    } else if x == 1.0 || x == 2.0 {
        0.0
    } else if x < 0.0 {
        let sine = (std::f64::consts::PI * x).sin().abs();
        (std::f64::consts::PI / sine).ln() - ln_gamma(1.0 - x)
    } else {
        ln_gamma(x)
    }
}

/// The derivative of `digamma()`.
fn trigamma(x: f64) -> f64 {
    if pole(x) || x <= -1e7 {
        return f64::NAN;
    }
    if x < 0.0 {
        let ratio = std::f64::consts::PI / (std::f64::consts::PI * x).sin();
        return ratio * ratio - trigamma(1.0 - x);
    }
    let (mut x, mut sum) = (x, 0.0);
    while x < 20.0 {
        sum += 1.0 / (x * x);
        x += 1.0;
    }
    let y = 1.0 / (x * x);
    let series =
        1.0 / 6.0 - y * (1.0 / 30.0 - y * (1.0 / 42.0 - y * (1.0 / 30.0 - y * 5.0 / 66.0)));
    sum + (1.0 + 0.5 / x + y * series) / x
}

/// Missing from 168 on, although 168! is only 2.5e302.
fn factorial(x: f64) -> f64 {
    if !whole(x) || x > 167.0 {
        return f64::NAN;
    }
    (2..=x as u32).map(f64::from).product()
}

fn comb(n: f64, k: f64) -> f64 {
    let (Some(n), Some(k)) = (count(n, n), count(k, n)) else {
        return f64::NAN;
    };
    if k < 0.0 || k > n {
        return f64::NAN;
    }
    // The largest number of combinations that Stata gives is about there.
    match ways(n, k) {
        ways if ways > 2.71e299 => f64::NAN,
        ways => ways.round(),
    }
}

/// The probability of `x` successes among `n`, each of probability `p = 1 - q` (Loader, 2000).
fn successes(x: f64, n: f64, p: f64, q: f64) -> f64 {
    // `ln(1 - a)`, where `b = 1 - a`.
    let ln_rest = |a: f64, b: f64| if a < 0.5 { (-a).ln_1p() } else { b.ln() };
    if x == 0.0 {
        return (n * ln_rest(p, q)).exp();
    } else if x == n {
        return (n * ln_rest(q, p)).exp();
    }
    beta_power(x, n - x, p, q) * n / (x * (n - x))
}

/// The probability of `k` special ones among `n` of all `m`, of which `s` are special, or that of
/// up to `k`.
fn hypergeometric(args: [f64; 4], below: bool) -> f64 {
    let [m, s, n, k] = args.map(f64::floor);
    let (part, most) = (1.0..=m - 1.0, s.min(n));
    let least = (n + s - m).max(0.0);
    let valid = part.contains(&s) && part.contains(&n) && (least..=most).contains(&k);
    if !valid || m >= if below { 100_001.0 } else { MOST } {
        return f64::NAN;
    }
    let (p, q) = (n / m, (m - n) / m);
    let of_all = successes(n, m, p, q);
    let at = |k| {
        if m <= 50.0 {
            // Exact numbers of ways.
            return ways(s, k) * ways(m - s, n - k) / ways(m, n);
        }
        successes(k, s, p, q) * successes(n - k, m - s, p, q) / of_all
    };
    if !below {
        return at(k).min(1.0);
    } else if k == most {
        return 1.0;
    }
    // From `k` away from the mean.
    let left = k * m <= n * s;
    let (mut j, end, step) = if left {
        (k, least, -1.0)
    } else {
        (k + 1.0, most, 1.0)
    };
    let mut sum = 0.0;
    loop {
        let term = at(j);
        sum += term;
        if j == end || term <= 1e-17 * sum {
            break;
        }
        j += step;
    }
    if left { sum.min(1.0) } else { 1.0 - sum }
}

fn ways(n: f64, k: f64) -> f64 {
    let k = k.min(n - k);
    if k <= 1000.0 {
        let step = |acc: f64, i: u32| acc * (n - k + f64::from(i)) / f64::from(i);
        return (1..=k as u32).fold(1.0, step);
    }
    (ln_gamma(n + 1.0) - ln_gamma(k + 1.0) - ln_gamma(n - k + 1.0)).exp()
}

/// The density of Student's t (Loader, 2000).
fn t_den(df: f64, t: f64) -> f64 {
    if df <= 0.0 {
        return f64::NAN;
    }
    let (half, ratio) = (df / 2.0, t / df * t);
    let ln = ratio.ln_1p();
    let power = if ratio > 0.2 {
        half * ln
    } else {
        0.5 * t * t - deviance(half, half + 0.5 * t * t)
    };
    let top = stirling(half + 0.5) - stirling(half) - deviance(half, half + 0.5);
    (top - power - 0.5 * ln).exp() / std::f64::consts::TAU.sqrt()
}

/// The shares of `u * v` and of `w` in their sum.
fn shares(u: f64, v: f64, w: f64) -> (f64, f64) {
    let part = u * v;
    if part.is_infinite() {
        return (1.0, 0.0);
    }
    (part / (part + w), w / (part + w))
}

fn f_den(d1: f64, d2: f64, f: f64) -> f64 {
    if d1 <= 0.0 || d2 <= 0.0 {
        return f64::NAN;
    }
    if f < 0.0 || (f == 0.0 && d1 > 2.0) {
        return 0.0;
    }
    if f == 0.0 {
        let at_zero = 0.5 * d1 * (d1 / d2).ln() - ln_beta(0.5 * d1, 0.5 * d2);
        return (at_zero + times_ln(0.5 * d1 - 1.0, f)).exp();
    }
    let (x, y) = shares(d1, f, d2);
    beta_per(0.5 * d1, 0.5 * d2, x, y, f)
}

fn beta_den(a: f64, b: f64, x: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if !(0.0..=1.0).contains(&x) {
        return 0.0;
    }
    if x == 0.0 || x == 1.0 {
        return (times_ln(a - 1.0, x) + times_ln(b - 1.0, 1.0 - x) - ln_beta(a, b)).exp();
    }
    beta_per(a, b, x, 1.0 - x, x * (1.0 - x))
}

fn gamma_den(a: f64, b: f64, x: f64) -> f64 {
    if !(a > 0.0 && b > 0.0) {
        return f64::NAN;
    }
    if x < 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        return match a {
            _ if a < 1.0 => f64::NAN,
            1.0 => 1.0 / b,
            _ => 0.0,
        };
    }
    per(
        (a / std::f64::consts::TAU).sqrt(),
        -stirling(a) - deviance(a, x / b),
        x,
    )
}

pub(super) fn ttail(df: f64, t: f64) -> f64 {
    if df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    let (y, x) = shares(t, t, df);
    let tail = 0.5 * beta_part(df / 2.0, 0.5, x, y);
    if t < 0.0 { 1.0 - tail } else { tail }
}

/// The F distribution below `f`, or above it.
fn f_part(d1: f64, d2: f64, f: f64, below: bool) -> f64 {
    if !(SHAPES.contains(&(d1 / 2.0)) && SHAPES.contains(&(d2 / 2.0))) {
        return f64::NAN;
    }
    if f <= 0.0 {
        return f64::from(u8::from(!below));
    }
    let (x, y) = shares(d1, f, d2);
    if below {
        beta_part(d1 / 2.0, d2 / 2.0, x, y)
    } else {
        beta_part(d2 / 2.0, d1 / 2.0, y, x)
    }
}

/// The integrals are missing in Stata with other parameters.
const SHAPES: std::ops::RangeInclusive<f64> = 1e-10..=1e17;

/// From here on the integrals are sums over the density, whose shape is close to a normal one.
const LARGE_SHAPE: f64 = 500.0;

pub(super) fn beta_i(a: f64, b: f64, x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    beta_part(a, b, x, 1.0 - x)
}

/// The incomplete beta integral from 0 to `x`, where `y = 1 - x`.
fn beta_part(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if !(SHAPES.contains(&a) && SHAPES.contains(&b)) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 || y <= 0.0 {
        return f64::from(u8::from(x > 0.0));
    }
    let slow = |a: f64, b: f64, y: f64| b < 0.01 && y < 0.5 && a * y < 1.0;
    if slow(a, b, y) {
        return beside_one(a, b, y);
    }
    // The side of the mean that is the smaller one has all digits.
    if a * y < b * x {
        let other = if slow(b, a, x) {
            beside_one(b, a, x)
        } else {
            lower_beta(b, a, y, x)
        };
        return 1.0 - other;
    }
    lower_beta(a, b, x, y)
}

/// `beta_part` for a small `b` and `y`, where the fraction of `lower_beta` is slow.
fn beside_one(a: f64, b: f64, y: f64) -> f64 {
    // The slope of `ln_gamma` from `a` to `a + b` (Gauss).
    let nodes = [(-(0.6_f64.sqrt()), 5.0), (0.0, 8.0), (0.6_f64.sqrt(), 5.0)];
    let node = |a: f64, (at, w): (f64, f64)| w / 18.0 * digamma(a + 0.5 * b * (1.0 + at));
    let rise = |a: f64| nodes.map(|at| node(a, at)).iter().sum::<f64>();
    let ln = b * (y.ln() + rise(a + 1.0) - rise(1.0)) - (b / a).ln_1p();
    let (mut term, mut sum) = (1.0, 0.0);
    for n in (1..60).map(f64::from) {
        term *= (n - a) / n * y;
        sum += term / (b + n);
    }
    -ln.exp_m1() - ln.exp() * b * sum
}

fn lower_beta(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let power = beta_power(a, b, x, y);
    if a.min(b) > LARGE_SHAPE {
        let slope = (a - 1.0) / x - (b - 1.0) / y;
        let ln = |d: f64| (a - 1.0) * (-d / x).ln_1p() + (b - 1.0) * (d / y).ln_1p();
        return power / (x * y) * beyond(slope, (a / x / y + b / x / y).sqrt(), x, ln);
    }
    // The continued fraction of Didonato and Morris (1992), whose terms do not cancel.
    let excess = if a > b {
        (a + b) * y - b
    } else {
        a - (a + b) * x
    };
    let (mut above, mut below) = ((0.0, 1.0), (1.0, (1.0 + excess) / (1.0 + 1.0 / a)));
    let mut value = above.1 / below.1;
    for i in 1..100_000 {
        let n = f64::from(i);
        let (m, s) = (a + n - 1.0, a + 2.0 * n - 1.0);
        let w = n * (b - n) * x;
        let left = m * (m + b) / (s * s) * w * x;
        let right = n + w / s + (a + n) / (s + 2.0) * (1.0 + excess + n * (1.0 + y));
        above = (above.1, left * above.0 + right * above.1);
        below = (below.1, left * below.0 + right * below.1);
        let last = value;
        value = above.1 / below.1;
        if (value - last).abs() <= f64::EPSILON * value {
            break;
        }
        above = (above.0 / below.1, value);
        below = (below.0 / below.1, 1.0);
    }
    power * value
}

fn gamma_p(a: f64, x: f64) -> f64 {
    gamma_part(a, x, true)
}

fn gamma_q(a: f64, x: f64) -> f64 {
    gamma_part(a, x, false)
}

fn gamma_part(a: f64, x: f64, below: bool) -> f64 {
    gamma_integral(if SHAPES.contains(&a) { a } else { f64::NAN }, x, below)
}

/// The incomplete gamma integral from 0 to `x`, or from `x` on.
fn gamma_integral(a: f64, x: f64, below: bool) -> f64 {
    if a.is_nan() || a <= 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::from(u8::from(!below));
    }
    if a < 0.01 && (1e-290..1.0).contains(&x) && !below {
        // The beta integral with a very large first shape.
        return beside_one(1e17, a, x / 1e17);
    }
    if a <= LARGE_SHAPE {
        let part = if below {
            checked_gamma_lr
        } else {
            checked_gamma_ur
        };
        return part(a, x).unwrap_or(f64::NAN);
    }
    let sign = if x < a { -1.0 } else { 1.0 };
    let ln = |d: f64| (a - 1.0) * (sign * d / x).ln_1p() - sign * d;
    let tail = gamma_power(a, x) / x * beyond((a - 1.0) / x - 1.0, 1.0 / a.sqrt(), x, ln);
    if below == (x < a) { tail } else { 1.0 - tail }
}

/// The integral of `exp(ln(d))` over the distances `d` from 0 to `end`, by the double
/// exponential rule. `slope` is that of `ln` at 0, and `root` that of its curvature.
fn beyond(slope: f64, root: f64, end: f64, ln: impl Fn(f64) -> f64) -> f64 {
    const STEP: f64 = 0.125;
    let scale = 1.0 / (slope.abs() + root);
    let cell = |i: i32| {
        let t = f64::from(i) * STEP;
        let d = scale * (t - (-t).exp()).exp();
        let height = if d < end { ln(d).exp() } else { 0.0 };
        height * d * (1.0 + (-t).exp())
    };
    (-36..=36).map(cell).sum::<f64>() * STEP
}

/// `x^a * y^b / beta(a, b)` for `x + y = 1`.
fn beta_power(a: f64, b: f64, x: f64, y: f64) -> f64 {
    beta_per(a, b, x, y, 1.0)
}

fn beta_per(a: f64, b: f64, x: f64, y: f64, unit: f64) -> f64 {
    let n = a + b;
    let ln = stirling(n) - stirling(a) - stirling(b) - deviance(a, n * x) - deviance(b, n * y);
    per((a / std::f64::consts::TAU * (b / n)).sqrt(), ln, unit)
}

/// `x^a * exp(-x) / gamma(a)`.
fn gamma_power(a: f64, x: f64) -> f64 {
    (a / std::f64::consts::TAU).sqrt() * (-stirling(a) - deviance(a, x)).exp()
}

/// Powers below this lose digits, down to 0.
const SMALL: f64 = 1e-290;

/// `root * exp(ln) / unit`, also where only the division brings it back into range.
fn per(root: f64, ln: f64, unit: f64) -> f64 {
    let power = root * ln.exp();
    if power < SMALL && unit < 1.0 {
        root * (ln - unit.ln()).exp()
    } else {
        power / unit
    }
}

/// `x * ln(x / y) + y - x`, which keeps its digits for `x` close to `y` (Loader, 2000).
pub(super) fn deviance(x: f64, y: f64) -> f64 {
    let d = x - y;
    if d.abs() >= 0.1 * (x + y) {
        let ratio = x / y;
        let ln = if ratio.is_normal() {
            ratio.ln()
        } else {
            x.ln() - y.ln()
        };
        return x * ln - d;
    }
    let v = d / (x + y);
    let (mut sum, mut power) = (d * v, 2.0 * x * v);
    for i in 1..100 {
        power *= v * v;
        let next = sum + power / f64::from(2 * i + 1);
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

/// What Stirling's formula leaves out of `ln_gamma(x)`.
pub(super) fn stirling(x: f64) -> f64 {
    if x < 16.0 {
        return ln_gamma(x) - (x - 0.5) * x.ln() + x - 0.5 * std::f64::consts::TAU.ln();
    }
    let y = 1.0 / (x * x);
    (1.0 / 12.0 - y * (1.0 / 360.0 - y * (1.0 / 1260.0 - y * (1.0 / 1680.0 - y / 1188.0)))) / x
}
