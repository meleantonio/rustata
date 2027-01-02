//! The probability that a count is above a limit, with exact derivatives.
//!
//! With `r` as the shape and `P(Y = y)` in proportion to `Gamma(y + r) / y! * x^y`, the sums over the
//! counts above or up to the limit are written as the probability at the limit times a continued
//! fraction or a sum of positive terms. So no digits cancel, whatever the limit is.

use std::ops::{Add, Div, Mul, Sub};

use statrs::function::gamma::ln_gamma;

use crate::estimation::count_rows::{NbDispersion, stirling_error};
use crate::estimation::heavy_math::{digamma_diff, ln_gamma_diff, ln_reg_gamma_p, trigamma_diff};

/// A number with its first and second derivative by `ln(r)`.
#[derive(Clone, Copy)]
struct Jet([f64; 3]);

impl Jet {
    /// The logarithm and its derivatives.
    fn ln(self) -> [f64; 3] {
        let Self([v, first, second]) = self;
        let first = first / v;
        [v.ln(), first, second / v - first * first]
    }
}

impl Add for Jet {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        let (Self([a, a1, a2]), Self([b, b1, b2])) = (self, other);
        Self([a + b, a1 + b1, a2 + b2])
    }
}

impl Add<f64> for Jet {
    type Output = Self;
    #[inline]
    fn add(self, other: f64) -> Self {
        let Self([a, a1, a2]) = self;
        Self([a + other, a1, a2])
    }
}

impl Sub for Jet {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        self + other * -1.0
    }
}

impl Mul for Jet {
    type Output = Self;
    #[inline]
    fn mul(self, other: Self) -> Self {
        let (Self([a, a1, a2]), Self([b, b1, b2])) = (self, other);
        Self([a * b, a1 * b + a * b1, a2 * b + 2.0 * a1 * b1 + a * b2])
    }
}

impl Mul<f64> for Jet {
    type Output = Self;
    #[inline]
    fn mul(self, by: f64) -> Self {
        Self(self.0.map(|v| v * by))
    }
}

impl Div for Jet {
    type Output = Self;
    #[inline]
    fn div(self, other: Self) -> Self {
        let Self([b, b1, b2]) = other;
        let (by, first) = (1.0 / b, b1 / b);
        self * Self([by, -first * by, (2.0 * first * first - b2 / b) * by])
    }
}

/// `F` in `I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) F` for `x` up to `a / (a + b)`, by Lentz's
/// method for the even part of the continued fraction of the incomplete beta function (Didonato and
/// Morris 1992). Its terms are positive, so nothing cancels. `rest` is `1 - x`.
fn fraction(x: f64, rest: f64, a: Jet, b: Jet) -> Jet {
    let one = Jet([1.0, 0.0, 0.0]);
    let sum = a + b;
    let below = a * rest - b * x + 1.0;
    let mut value = a * below / (a + 1.0);
    let mut c = value;
    let mut d = Jet([0.0; 3]);
    for n in 1..100_000 {
        let n = f64::from(n);
        let at = a + (2.0 * n - 1.0);
        let share = (b + -n) * (n * x) / at;
        let top = (a + (n - 1.0)) * (sum + (n - 1.0)) * share * x / at;
        let bottom = share + (a + n) * (below + n * (1.0 + rest)) / (at + 2.0) + n;
        d = one / (bottom + top * d);
        c = bottom + top / c;
        let by = c * d;
        value = value * by;
        let Jet([by, first, second]) = by;
        if (by - 1.0).abs().max(first.abs()).max(second.abs()) <= 1e-15 {
            break;
        }
    }
    a / value
}

/// A negative binomial distribution.
#[derive(Clone, Copy)]
pub(crate) struct Shape {
    r: f64,
    x: f64,
    /// `1 - x`.
    rest: f64,
    ln_x: f64,
    ln_rest: f64,
}

/// Up to this limit, the counts up to it are added one by one.
const ONE_BY_ONE: usize = 2_000;

/// Below this `r`, the probability above a limit is divided by `r`, so that no digits cancel.
const SMALL_R: f64 = 0.1;

impl Shape {
    /// With the mean `mu` and the dispersion `par`, `alpha` or `delta`.
    pub(crate) fn new(mu: f64, par: f64, disp: NbDispersion) -> Self {
        let (r, odds) = match disp {
            NbDispersion::Mean => (1.0 / par, par * mu),
            NbDispersion::Constant => (mu / par, par),
        };
        let (x, rest) = (odds / (1.0 + odds), 1.0 / (1.0 + odds));
        Self {
            r,
            x,
            rest,
            ln_x: if x < 0.5 { x.ln() } else { (-rest).ln_1p() },
            ln_rest: -odds.ln_1p(),
        }
    }

    /// The distribution of one more success, which has the means above a limit.
    pub(crate) fn one_more(self) -> Self {
        let r = self.r + 1.0;
        Self { r, ..self }
    }

    /// The logarithm of the probability of `y`.
    fn ln_at(self, y: f64) -> f64 {
        let Self { r, .. } = self;
        if r > 1e3 {
            // `Gamma(y + r) / Gamma(r)`, without the large terms that cancel.
            let rising = (y + r - 0.5) * (y / r).ln_1p() - y + stirling_error(y + r);
            let by_y = y * (r.ln() + self.ln_x);
            return rising - stirling_error(r) - ln_gamma(y + 1.0) + by_y + r * self.ln_rest;
        }
        ln_gamma_diff(y, r) - ln_gamma(y + 1.0) + y * self.ln_x + r * self.ln_rest
    }

    /// The derivatives of [`Self::ln_at`] by `ln(r)`.
    fn slopes_at(self, y: f64) -> [f64; 2] {
        let Self { r, ln_rest, .. } = self;
        let first = r * (digamma_diff(y, r) + ln_rest);
        [first, first + r * r * trigamma_diff(y, r)]
    }

    /// Whether the counts above `limit` are the smaller part, roughly.
    fn is_low(self, limit: usize) -> bool {
        let a = (limit + 1) as f64;
        // [`fraction`] is slow near 1, and `above_by_r` takes a small `r` from there.
        let largest = match self.r < SMALL_R {
            true => (a + 1.0) / (a + self.r + 2.0),
            false => a / (a + self.r),
        };
        self.x < largest
    }

    /// The sum of the probabilities up to `limit` as a share of the one at `limit`.
    fn up_to(self, limit: usize) -> Jet {
        let Self { r, x, rest, .. } = self;
        if limit > ONE_BY_ONE && r < 1e4 {
            let above = Jet([(limit + 1) as f64, 0.0, 0.0]);
            // `I_rest(r, above)` has the probability of `above`, times `above / r`, as its factor.
            let y = limit as f64;
            let by = Jet([(y + r) / r, -y / r, y / r]) * x;
            return fraction(rest, x, Jet([r; 3]), above) * by;
        }
        let (mut term, mut first, mut second) = (1.0, 0.0, 0.0);
        let mut sums = [1.0, 0.0, 0.0];
        for y in (1..=limit).rev() {
            let before = (y - 1) as f64 + r;
            term *= y as f64 / (before * x);
            let share = r / before;
            first -= share;
            second -= share * (1.0 - share);
            let squared = second + first * first;
            sums[0] += term;
            sums[1] += term * first;
            sums[2] += term * squared;
            if term * (1.0 + squared.abs()) * y as f64 <= 1e-17 * sums[0] {
                break;
            }
        }
        Jet(sums)
    }

    /// The probability above `limit` by that of `0` and by `r`, for a small `r`.
    fn above_by_r(self, limit: usize) -> Jet {
        let Self { r, x, ln_rest, .. } = self;
        let long = -ln_rest;
        let (all, part) = ((r * long).exp(), (r * long).exp_m1() / r);
        let slope = long * all - part;
        let mut left = [part, slope, r * long * long * all - slope];
        let (mut power, mut by_r, mut first, mut second) = (1.0, 1.0, 0.0, 0.0);
        for y in 1..=limit {
            let y = y as f64;
            power *= x;
            let term = power * by_r / y;
            left[0] -= term;
            left[1] -= term * first;
            left[2] -= term * (second + first * first);
            let share = r / (y + r);
            by_r *= 1.0 + r / y;
            first += share;
            second += share * (1.0 - share);
        }
        Jet(left)
    }

    /// `ln P(Y > limit)` with its derivatives by `z = ln(x / (1 - x))` and `l = ln(r)`, and the
    /// second ones by `z`, by both and by `l`.
    pub(crate) fn above(self, limit: usize) -> [f64; 6] {
        if limit == 0 {
            return self.above_zero();
        }
        let Self {
            r,
            x,
            rest,
            ln_rest,
            ..
        } = self;
        let a = (limit + 1) as f64;
        let ln_at = self.ln_at(a);
        let [at, at_twice] = self.slopes_at(a);
        // `by_z` is `a P(Y = a) / P(Y > limit)`.
        let ([ln_s, by_l, by_ll], by_z) = if self.is_low(limit) {
            let shape = Jet([r; 3]);
            let share = fraction(x, rest, Jet([a, 0.0, 0.0]), shape);
            let [ln_f, first, second] = share.ln();
            let ln_s = ln_at + ln_f;
            ([ln_s, at + first, at_twice + second], a / share.0[0])
        } else if r < SMALL_R {
            let [ln_d, first, second] = self.above_by_r(limit).ln();
            let none = r * ln_rest;
            let ln_s = none + r.ln() + ln_d;
            let by_z = (a.ln() + ln_at - ln_s).exp();
            ([ln_s, none + 1.0 + first, none + second], by_z)
        } else {
            let y = limit as f64;
            let [ln_f, first, second] = self.up_to(limit).ln();
            let up_to = (self.ln_at(y) + ln_f).exp();
            if up_to == 0.0 {
                return [0.0; 6];
            }
            let [below, below_twice] = self.slopes_at(y);
            let ln_s = (-up_to).ln_1p();
            let [by_l, by_ll] = without(up_to, below + first, below_twice + second);
            ([ln_s, by_l, by_ll], (a.ln() + ln_at - ln_s).exp())
        };
        let by_zz = by_z * (a * rest - r * x - by_z);
        [ln_s, by_z, by_l, by_zz, by_z * (at - by_l), by_ll]
    }

    /// [`Self::above`] for the limit 0.
    fn above_zero(self) -> [f64; 6] {
        let Self {
            r,
            x,
            rest,
            ln_rest,
            ..
        } = self;
        let ln_zero = r * ln_rest;
        if ln_zero < -50.0 {
            return [0.0; 6];
        }
        let ln_s = if ln_zero > -1e-12 {
            (-ln_zero).ln() + 0.5 * ln_zero
        } else {
            (-ln_zero.exp_m1()).ln()
        };
        let odds = 1.0 / (-ln_zero).exp_m1();
        let (by_z, by_l) = (-r * x, ln_zero);
        // `odds` goes to each factor, so that no product of two tiny ones becomes 0.
        let second =
            |of_both: f64, a: f64, b: f64| -odds * of_both - odds * a * b - (odds * a) * (odds * b);
        [
            ln_s,
            -odds * by_z,
            -odds * by_l,
            second(by_z * rest, by_z, by_z),
            second(by_z, by_z, by_l),
            second(by_l, by_l, by_l),
        ]
    }
}

/// The derivatives of `ln(1 - q)` from those of `ln(q)`.
fn without(q: f64, first: f64, second: f64) -> [f64; 2] {
    let odds = q / (1.0 - q);
    let twice = second + first * first * (1.0 + odds);
    [-odds * first, -odds * twice]
}

/// `ln P(Y > limit)` of a count with the index `eta` and the dispersion `exp(theta)`, its
/// derivatives by both, and the second ones by `eta`, by both and by `theta`.
pub(crate) fn above_limit(limit: usize, eta: f64, theta: f64, disp: NbDispersion) -> [f64; 6] {
    let par = theta.clamp(-35.0, 35.0).exp();
    if par < 1e-12 {
        let [ln_s, first, second] = poisson_above_limit(limit, eta);
        return [ln_s, first, 0.0, second, 0.0, 0.0];
    }
    let [ln_s, z, l, zz, zl, ll] = Shape::new(eta.exp(), par, disp).above(limit);
    let (by_theta, by_theta_twice) = (z - l, zz - 2.0 * zl + ll);
    match disp {
        // `z = eta + theta` and `l = -theta`
        NbDispersion::Mean => [ln_s, z, by_theta, zz, zz - zl, by_theta_twice],
        // `z = theta` and `l = eta - theta`
        NbDispersion::Constant => [ln_s, l, by_theta, ll, zl - ll, by_theta_twice],
    }
}

/// `ln P(Y > limit)` of a Poisson count with the index `eta` and its two derivatives.
pub(crate) fn poisson_above_limit(limit: usize, eta: f64) -> [f64; 3] {
    let mu = eta.exp();
    let a = (limit + 1) as f64;
    let (ln_s, first) = if limit > 0 {
        let ln_s = ln_reg_gamma_p(a, mu);
        let ln_first = a * eta - mu - ln_gamma(a) - ln_s;
        (ln_s, ln_first.exp())
    } else if mu > 50.0 {
        // A zero is nearly impossible.
        (0.0, 0.0)
    } else if mu < 1e-12 {
        return [mu.ln() - 0.5 * mu, 1.0 - 0.5 * mu, -0.5 * mu];
    } else {
        ((-(-mu).exp_m1()).ln(), mu / mu.exp_m1())
    };
    [ln_s, first, first * (a - mu - first)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference values are sums over the counts with 90 digits.
    #[test]
    fn probabilities_above_a_limit_and_their_derivatives_are_exact() {
        use NbDispersion::{Constant, Mean};
        let cases = [
            (
                1,
                -6.0,
                0.5,
                Mean,
                [
                    -11.726157728631486,
                    1.9929264280735168,
                    0.6170342729270503,
                    -0.0070457259670230424,
                    -0.005401188516646711,
                    0.22959888764340286,
                ],
            ),
            (
                2,
                0.75,
                -23.0,
                Mean,
                [
                    -1.0357586953434545,
                    1.6089977957465948,
                    -9.659136274075332e-12,
                    -1.1681288801115628,
                    -1.6776004150332024e-10,
                    -9.659136276695074e-12,
                ],
            ),
            (
                10,
                2.0,
                -std::f64::consts::LN_2,
                Mean,
                [
                    -1.4280778943809482,
                    1.7915697971960938,
                    0.0979504315681593,
                    -1.8316800804391709,
                    -0.7925818156211036,
                    -0.13657202676521688,
                ],
            ),
            (
                200,
                5.25,
                1.5,
                Mean,
                [
                    -1.4327238886010305,
                    0.5861055180312942,
                    -0.3685223892525519,
                    -0.33636780999982174,
                    -0.20744900011454637,
                    -0.16273109201618813,
                ],
            ),
            (
                201,
                4.0,
                3.0,
                Mean,
                [
                    -2.7513308595602424,
                    0.6123646802924656,
                    -0.3779972789151434,
                    -0.2927556620638028,
                    -0.2621727753227917,
                    -0.24379776472970918,
                ],
            ),
            (
                250,
                7.0,
                14.0,
                Mean,
                [
                    -11.298690242867357,
                    0.06711670315672506,
                    -0.9328771480375017,
                    -0.004504694878291041,
                    -0.004504276042425539,
                    -0.004510006000148906,
                ],
            ),
            (
                250,
                5.5,
                -9.0,
                Mean,
                [
                    -1.0393955469324183,
                    16.270620522134614,
                    0.005160763378939697,
                    -165.10541110332417,
                    -0.29078233168241135,
                    0.004905128530265297,
                ],
            ),
            (
                3000,
                6.0,
                0.25,
                Mean,
                [
                    -6.381641108156682,
                    5.974385425107569,
                    3.7037001105429113,
                    -5.792494908761573,
                    -5.113287872481571,
                    -3.6067789751274795,
                ],
            ),
            (
                3000,
                9.0,
                0.5,
                Mean,
                [
                    -0.5381949230266079,
                    0.3751259009233435,
                    -0.365085350867569,
                    -0.28396941995559016,
                    -0.011699401777908422,
                    -0.11914967450408748,
                ],
            ),
            (
                1,
                1.0,
                -2.0,
                Constant,
                [
                    -0.30813454050293354,
                    0.6654820415086952,
                    -0.025651158214246166,
                    -0.8249908617545083,
                    0.017316235099037285,
                    -0.02382091702505229,
                ],
            ),
            (
                50,
                3.5,
                2.0,
                Constant,
                [
                    -1.936204986436351,
                    3.0513664666680382,
                    0.5189834155550201,
                    -1.155931844650431,
                    -1.805443492676604,
                    -0.36898486445847634,
                ],
            ),
            (
                250,
                5.0,
                4.0,
                Constant,
                [
                    -2.050155267595038,
                    2.5704769339869546,
                    0.5928143765465524,
                    -0.41280315225948816,
                    -1.6031599229796525,
                    -0.5505468277737972,
                ],
            ),
            (
                250,
                2.0,
                9.0,
                Constant,
                [
                    -5.926066783218434,
                    0.998909658566992,
                    -0.668542883733857,
                    -0.0010906722823757972,
                    0.0005769596690789074,
                    -0.09927453880690403,
                ],
            ),
            // Means next to the limit, and nearly a Poisson distribution.
            (
                1,
                1.0986122886571097,
                -25.328436022934504,
                Mean,
                [
                    -0.22207945951183736,
                    0.5595088335028495,
                    -5.595088334852242e-12,
                    -0.8725589682353199,
                    3.329571798237462e-13,
                    -5.595088334771645e-12,
                ],
            ),
            (
                50,
                3.9512437185704274,
                -25.328436022934504,
                Mean,
                [
                    -0.5556874480477852,
                    4.910374165497081,
                    -4.910374162013993e-11,
                    -29.022148605316126,
                    -9.864757965125265e-10,
                    -4.9103741589487916e-11,
                ],
            ),
            (
                3,
                1.6094379114331006,
                -19.11382792551331,
                Constant,
                [
                    -0.30792004120975647,
                    0.954958134405772,
                    -9.549581280369988e-10,
                    -1.8669031604542952,
                    4.344659535571361e-10,
                    -9.549581244924726e-10,
                ],
            ),
        ];
        for (limit, eta, theta, disp, expected) in cases {
            let got = above_limit(limit, eta, theta, disp);
            for (term, (got, expected)) in got.iter().zip(expected).enumerate() {
                let same = (got - expected).abs() <= 1e-11 * expected.abs().max(1.0);
                assert!(
                    same,
                    "{limit} {eta} {theta} {disp:?}: term {term} {got} not {expected}"
                );
            }
        }
        // A mean so small that its square is 0.
        for disp in [Mean, Constant] {
            let [ln_s, by_eta, by_theta, seconds @ ..] = above_limit(0, -400.0, 0.5, disp);
            assert!(ln_s < -390.0 && (by_eta - 1.0).abs() < 1e-12 && by_theta < 1e-12);
            assert!(seconds[0].abs() < 1e-12 && seconds[1].abs() < 1e-12);
        }
        // Every count above 0 is as likely as all those after it.
        let halves = above_limit(55, 0.0, 0.0, Mean)[0];
        assert!((halves - 56.0 * 0.5_f64.ln()).abs() < 1e-12);
    }
}
