//! Shared numerical routines, special functions, optimization, and multi-equation helpers
//! for heavy estimators.
//!
//! All algorithms are clean-room implementations of standard numerical analysis / econometrics
//! methods (Genz 2004 bivariate normal quadrature, Golub-Welsch Gauss-Hermite nodes/weights,
//! modified Lentz continued fraction for extreme normal tails, Bernoulli asymptotic series for
//! polygamma, damped Newton-Raphson with Hessian regularization).

use std::collections::{HashMap, HashSet};
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::ops::{Add, Div, Mul, Sub};

use rustata_mata::vmath;
use statrs::function::gamma::ln_gamma;

use crate::dataset::{StataDataset, StataNum};
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedColumnSpec, FittedComponent, FittedDesignSpec, LevelTag,
    UnseenLevelPolicy,
};
use crate::estimation::ml_common::{
    InverseInformation, MlDerivs, MlFit, MlProblem, invert_sym, mat_vec, matmul, sym_eigen,
    sym_invsym_pivoted, symmetrize,
};
use crate::estimation::product_factor::{Decisions, Drift, doubt, settled, small_model};
use crate::session::{CancelToken, SessionError, StataSession};

pub(crate) const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
pub(crate) const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
pub(crate) const SQRT_PI_2: f64 = 1.253_314_137_315_500_3;

/// Beyond this `|z|` the normal CDF is computed with the Mills ratio.
pub(crate) const MILLS_FROM: f64 = 0.662_912_6;

// ---------------------------------------------------------------------------------------------
// Polygamma functions (digamma, trigamma) & log-gamma differences
// ---------------------------------------------------------------------------------------------

/// Digamma function `psi(x) = d/dx ln Gamma(x)` for `x > 0` to ~1e-15 accuracy.
#[must_use]
pub(crate) fn digamma(mut x: f64) -> f64 {
    if !(x > 0.0 && x.is_finite()) {
        return f64::NAN;
    }
    let mut acc = 0.0;
    while x < 12.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // Asymptotic expansion: ln(x) - 1/(2x) - sum_{k>=1} B_{2k} / (2k * x^{2k})
    acc + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0))))))
}

/// Trigamma function `psi_1(x) = d^2/dx^2 ln Gamma(x)` for `x > 0` to ~1e-15 accuracy.
#[must_use]
pub(crate) fn trigamma(mut x: f64) -> f64 {
    if !(x > 0.0 && x.is_finite()) {
        return f64::NAN;
    }
    let mut acc = 0.0;
    while x < 12.0 {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    acc + inv
        + 0.5 * inv2
        + inv2
            * inv
            * (1.0 / 6.0
                - inv2
                    * (1.0 / 30.0
                        - inv2
                            * (1.0 / 42.0
                                - inv2
                                    * (1.0 / 30.0
                                        - inv2 * (5.0 / 66.0 - inv2 * (691.0 / 2730.0))))))
}

/// Accurate `ln Gamma(y + m) - ln Gamma(m)` even when `m` is huge (`m >> y`).
#[must_use]
pub(crate) fn ln_gamma_diff(y: f64, m: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if y > 0.0 && y.fract() == 0.0 && y <= 64.0 && m > 1e5 {
        let n = y as usize;
        let mut s = 0.0;
        for j in 0..n {
            s += (m + j as f64).ln();
        }
        return s;
    }
    if m > 1e7 {
        // Asymptotic expansion of ln Gamma(m+y) - ln Gamma(m) around m -> inf:
        // y * ln(m) + y*(y-1)/(2m) - y*(y-1)*(2y-1)/(12 m^2) + y^2*(y-1)^2/(12 m^3)
        let inv = 1.0 / m;
        let ym1 = y - 1.0;
        return y * m.ln() + (0.5 * y * ym1) * inv - (y * ym1 * (2.0 * y - 1.0) / 12.0) * inv * inv
            + (y * y * ym1 * ym1 / 12.0) * inv * inv * inv;
    }
    ln_gamma(y + m) - ln_gamma(m)
}

/// Accurate `digamma(y + m) - digamma(m)` even when `m` is huge (`m >> y`).
#[must_use]
pub(crate) fn digamma_diff(y: f64, m: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if y > 0.0 && y.fract() == 0.0 && y <= 64.0 {
        let n = y as usize;
        let mut s = 0.0;
        for j in 0..n {
            s += 1.0 / (m + j as f64);
        }
        return s;
    }
    if m > 1e3 {
        let inv = 1.0 / m;
        let t = y * inv;
        let mp = m + y;
        let inv2_diff = y * (m + mp) / (m * m * mp * mp);
        return t.ln_1p() + 0.5 * y / (m * mp) + (1.0 / 12.0) * inv2_diff;
    }
    digamma(y + m) - digamma(m)
}

/// Accurate `trigamma(y + m) - trigamma(m)` (always negative for `y > 0`), stable for large `m`.
#[must_use]
pub(crate) fn trigamma_diff(y: f64, m: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if y > 0.0 && y.fract() == 0.0 && y <= 64.0 {
        let n = y as usize;
        let mut s = 0.0;
        for j in 0..n {
            let d = m + j as f64;
            s -= 1.0 / (d * d);
        }
        return s;
    }
    if m > 1e6 {
        let mp = m + y;
        let d1 = -y / (m * mp);
        let d2 = 0.5 * (1.0 / (mp * mp) - 1.0 / (m * m));
        let d3 = (1.0 / 6.0) * (1.0 / (mp * mp * mp) - 1.0 / (m * m * m));
        return d1 + d2 + d3;
    }
    trigamma(y + m) - trigamma(m)
}

/// Accurate `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)` without catastrophic
/// cancellation when one argument is much smaller than the other.
#[must_use]
pub(crate) fn ln_beta(a: f64, b: f64) -> f64 {
    if a <= 64.0 && b > 1e5 {
        ln_gamma(a) - ln_gamma_diff(a, b)
    } else if b <= 64.0 && a > 1e5 {
        ln_gamma(b) - ln_gamma_diff(b, a)
    } else {
        ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
    }
}

/// Log of the lower regularized incomplete gamma function `ln P(a, x)` for `a > 0, x >= 0`,
/// where `P(a, x) = (1 / Gamma(a)) * int_0^x t^{a-1} e^{-t} dt = Pr(Poisson(x) >= a)` (for integer `a`).
///
/// Evaluated entirely in log-space using the lower series for `x < a + 1` and modified Lentz
/// continued fraction for `Q(a, x) = 1 - P(a, x)` when `x >= a + 1`, avoiding underflow at
/// arbitrarily large `(a, x)` (e.g. `a = 1000, x = 1010`).
#[must_use]
pub(crate) fn ln_reg_gamma_p(a: f64, x: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && x >= 0.0 && x.is_finite()) {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    let ln_pref = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        // Lower-tail series: P(a, x) = exp(ln_pref) * sum_{n>=0} x^n / (a*(a+1)*...*(a+n))
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..200_000usize {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        (ln_pref + sum.ln()).min(0.0)
    } else {
        // Upper-tail modified Lentz continued fraction for Q(a, x) = exp(ln_pref) * f
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = if b.abs() < TINY { 1.0 / TINY } else { 1.0 / b };
        let mut h = d;
        for i in 1..=200_000usize {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let ln_q = ln_pref + h.abs().ln();
        if ln_q < -700.0 {
            0.0
        } else if ln_q < -40.0 {
            -ln_q.exp()
        } else {
            let q = ln_q.exp().min(1.0 - 1e-16);
            (-q).ln_1p()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tail-safe standard normal PDF, CDF, log-CDF, Mills ratio, and interval log-probability
// ---------------------------------------------------------------------------------------------

/// Standard normal density `phi(z)`.
#[must_use]
pub(crate) fn norm_pdf(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Mills ratio `R(a) = (1 - Phi(a)) / phi(a) = sqrt(pi/2) * erfcx(a / sqrt(2))` for `a > 0.66`,
/// evaluated via Cody (1969) Chebyshev rational approximations (`Math. Comp.` 23:631–637).
/// Loop-free with `< 7e-16` max relative error across `[0.66, 1e100]`.
#[inline]
#[must_use]
fn mills_ratio_fast(a: f64) -> f64 {
    let x = a * FRAC_1_SQRT_2;
    let erfcx = if x <= 4.0 {
        let (num, den) = erfcx_mid(x);
        num / den
    } else {
        erfcx_far(x)
    };
    SQRT_PI_2 * erfcx
}

/// A number, or those in the lanes of a vector.
pub(crate) trait Real:
    Copy
    + Add<Output = Self>
    + Add<f64, Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + Div<Output = Self>
{
    /// `value` in as many lanes as `self` has.
    fn like(self, value: f64) -> Self;
}

impl Real for f64 {
    #[inline(always)]
    fn like(self, value: f64) -> Self {
        value
    }
}

const P2: [f64; 9] = [
    5.641_884_969_886_701e-1,
    8.883_149_794_388_376,
    6.611_919_063_714_163e1,
    2.986_351_381_974_001e2,
    8.819_522_212_417_69e2,
    1.712_047_612_634_070_6e3,
    2.051_078_377_826_071_5e3,
    1.230_339_354_797_997_2e3,
    2.153_115_354_744_038_5e-8,
];
const Q2: [f64; 8] = [
    1.574_492_611_070_983_5e1,
    1.176_939_508_913_125e2,
    5.371_811_018_620_099e2,
    1.621_389_574_566_690_2e3,
    3.290_799_235_733_459_6e3,
    4.362_619_090_143_247e3,
    3.439_367_674_143_721_6e3,
    1.230_339_354_803_749_4e3,
];

/// Numerator and denominator of `exp(x^2) erfc(x)` for `x <= 4`.
#[inline(always)]
pub(crate) fn erfcx_mid<T: Real>(x: T) -> (T, T) {
    let mut num = x * P2[8];
    let mut den = x;
    for i in 0..7 {
        num = (num + P2[i]) * x;
        den = (den + Q2[i]) * x;
    }
    (num + P2[7], den + Q2[7])
}

/// `erfcx` of each argument, which is from 0.46875 to 4 (Cody 1969): [`erfcx_mid`] on arrays.
#[inline(always)]
fn erfcx_up_to_4<const L: usize>(x: &[f64; L]) -> [f64; L] {
    let mut num = x.map(|x| P2[8] * x);
    let mut den = *x;
    for i in 0..7 {
        for e in 0..L {
            num[e] = (num[e] + P2[i]) * x[e];
            den[e] = (den[e] + Q2[i]) * x[e];
        }
    }
    for e in 0..L {
        num[e] = (num[e] + P2[7]) / (den[e] + Q2[7]);
    }
    num
}

/// `exp(x^2) erfc(x)` for `x > 4`.
#[inline(always)]
pub(crate) fn erfcx_far<T: Real>(x: T) -> T {
    const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
    const P3: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_228e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q3: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_5,
        5.279_051_029_514_284e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_8e-3,
    ];
    let y = x.like(1.0) / (x * x);
    let mut num = y * P3[5];
    let mut den = y;
    for i in 0..4 {
        num = (num + P3[i]) * y;
        den = (den + Q3[i]) * y;
    }
    let res = y * (num + P3[4]) / (den + Q3[4]);
    (x.like(INV_SQRT_PI) - res) / x
}

const P1: [f64; 5] = [
    3.161_123_743_870_565_6,
    1.138_641_541_510_501_6e2,
    3.774_852_376_853_02e2,
    3.209_377_589_138_469_5e3,
    1.857_777_061_846_031_5e-1,
];
const Q1: [f64; 4] = [
    2.360_129_095_234_412e1,
    2.440_246_379_344_441_7e2,
    1.282_616_526_077_372_3e3,
    2.844_236_833_439_171e3,
];

/// Error function `erf(x)` for `|x| <= 0.46875` via Cody (1969) rational Chebyshev approximation
/// (`< 5e-16` max relative error, loop-free).
#[inline]
#[must_use]
fn erf_small(x: f64) -> f64 {
    let (num, den) = erf_small_parts(x);
    num / den
}

/// Numerator and denominator of [`erf_small`].
#[inline(always)]
pub(crate) fn erf_small_parts<T: Real>(x: T) -> (T, T) {
    let y = x * x;
    let mut num = y * P1[4];
    let mut den = y;
    for i in 0..3 {
        num = (num + P1[i]) * y;
        den = (den + Q1[i]) * y;
    }
    (x * (num + P1[3]), den + Q1[3])
}

/// [`erf_small`] of each argument.
#[inline(always)]
fn erf_small_each<const L: usize>(x: &[f64; L]) -> [f64; L] {
    let y = x.map(|x| x * x);
    let mut num = y.map(|y| P1[4] * y);
    let mut den = y;
    for i in 0..3 {
        for e in 0..L {
            num[e] = (num[e] + P1[i]) * y[e];
            den[e] = (den[e] + Q1[i]) * y[e];
        }
    }
    for e in 0..L {
        num[e] = x[e] * (num[e] + P1[3]) / (den[e] + Q1[3]);
    }
    num
}

#[inline]
#[must_use]
fn norm_density_pos(a: f64) -> f64 {
    if a <= 6.0 {
        (-0.5 * a * a).exp() * INV_SQRT_2PI
    } else {
        let hs = (a * 16.0).trunc() * (1.0 / 16.0);
        (-0.5 * hs * hs).exp() * (-0.5 * (a - hs) * (a + hs)).exp() * INV_SQRT_2PI
    }
}

/// Standard normal CDF `Phi(z)` to full double precision across all `z`.
#[inline]
#[must_use]
pub(crate) fn norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::INFINITY || z > 38.5 {
        return 1.0;
    }
    if z == f64::NEG_INFINITY || z < -38.5 {
        return 0.0;
    }
    let a = z.abs();
    if a <= MILLS_FROM {
        return 0.5 * (1.0 + erf_small(z * FRAC_1_SQRT_2));
    }
    let tail = norm_density_pos(a) * mills_ratio_fast(a);
    if z > 0.0 { 1.0 - tail } else { tail }
}

/// Fused `(phi(z), Phi(z))` computing the normal density and CDF with a single `exp()`.
#[inline]
#[must_use]
pub(crate) fn norm_pdf_and_cdf(z: f64) -> (f64, f64) {
    if z.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if z == f64::INFINITY || z > 38.5 {
        return (0.0, 1.0);
    }
    if z == f64::NEG_INFINITY || z < -38.5 {
        return (0.0, 0.0);
    }
    let a = z.abs();
    let pdf = norm_density_pos(a);
    if a <= MILLS_FROM {
        return (pdf, 0.5 * (1.0 + erf_small(z * FRAC_1_SQRT_2)));
    }
    let tail = pdf * mills_ratio_fast(a);
    (pdf, if z > 0.0 { 1.0 - tail } else { tail })
}

/// Fused `(phi(z), Phi(-z))` for upper-tail interval probabilities (`z > 0`) using a single `exp()`.
#[inline]
#[must_use]
pub(crate) fn norm_pdf_and_upper_tail(z: f64) -> (f64, f64) {
    let (pdf, cdf) = norm_pdf_and_cdf(-z);
    (pdf, cdf)
}

/// Fused `(ln Phi(z), phi(z) / Phi(z))` evaluating log-CDF and inverse Mills ratio in one pass
/// (zero `exp()` calls for `z < -0.6629`, one `exp()` call for `z >= -0.6629`).
#[inline]
#[must_use]
pub(crate) fn ln_norm_cdf_and_inv_mills(z: f64) -> (f64, f64) {
    if z.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if z == f64::INFINITY || z > 38.5 {
        return (0.0, 0.0);
    }
    if z == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    if z < -MILLS_FROM {
        let a = -z;
        let r = mills_ratio_fast(a);
        (-0.5 * a * a - LN_SQRT_2PI + r.ln(), 1.0 / r)
    } else if z > MILLS_FROM {
        let pdf = norm_density_pos(z);
        let tail = pdf * mills_ratio_fast(z);
        let p = 1.0 - tail;
        let ll = if z > 1.5 { (-tail).ln_1p() } else { p.ln() };
        (ll, pdf / p)
    } else {
        let p = 0.5 * (1.0 + erf_small(z * FRAC_1_SQRT_2));
        let pdf = (-0.5 * z * z).exp() * INV_SQRT_2PI;
        (p.ln(), pdf / p)
    }
}

/// Fused `(ln Phi(z), lambda(z), lambda'(z))` where `lambda(z) = phi(z) / Phi(z)` and
/// `lambda'(z) = -lambda(z) * (z + lambda(z))` (with 6-term asymptotic expansion for `z < -20`).
#[inline]
#[must_use]
pub(crate) fn ln_norm_cdf_inv_mills_and_deriv(z: f64) -> (f64, f64, f64) {
    let (ll, lam) = ln_norm_cdf_and_inv_mills(z);
    let dlam = if z < -20.0 {
        let u = 1.0 / (z * z);
        -(1.0 - u * (1.0 - u * (6.0 - u * (50.0 - u * (518.0 - u * 6354.0)))))
    } else {
        -lam * (z + lam)
    };
    (ll, lam, dlam)
}

/// Log standard normal CDF `ln Phi(z)` without underflow even for `z = -1000`.
#[inline]
#[must_use]
pub(crate) fn ln_norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::INFINITY || z > 38.5 {
        return 0.0;
    }
    if z == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if z < -MILLS_FROM {
        // Phi(z) = phi(z) * R(-z) => ln Phi(z) = -0.5*z^2 - LN_SQRT_2PI + ln(R(-z))
        let a = -z;
        -0.5 * a * a - LN_SQRT_2PI + mills_ratio_fast(a).ln()
    } else if z > 1.5 {
        (-norm_cdf(-z)).ln_1p()
    } else {
        norm_cdf(z).ln()
    }
}

/// Inverse Mills ratio `lambda(z) = phi(z) / Phi(z)`, accurate and overflow-free for all `z`.
/// For `z << 0`, `lambda(z) = 1 / R(-z) ~ -z - 1/z + 2/z^3`.
#[inline]
#[must_use]
pub(crate) fn inv_mills(z: f64) -> f64 {
    if !z.is_finite() {
        return if z == f64::INFINITY { 0.0 } else { f64::NAN };
    }
    if z < -MILLS_FROM {
        1.0 / mills_ratio_fast(-z)
    } else {
        let p = norm_cdf(z);
        if p > 0.0 { norm_pdf(z) / p } else { -z }
    }
}

/// [`inv_mills`] of each argument, bit for bit. Arguments that are close to each other take the same
/// branch, and then all of it but the exponentials is computed for all of them at once.
#[inline(always)]
#[must_use]
pub(crate) fn inv_mills_each<const L: usize>(z: &[f64; L]) -> [f64; L] {
    const MIDDLE: f64 = 0.662_912_6;
    let (mut above, mut below, mut middle) = (true, true, true);
    let (mut a, mut x) = ([0.0; L], [0.0; L]);
    for e in 0..L {
        above &= z[e] > MIDDLE && z[e] <= 5.6;
        below &= z[e] < -MIDDLE && z[e] >= -5.6;
        middle &= z[e].abs() <= MIDDLE;
        a[e] = z[e].abs();
        x[e] = a[e] * FRAC_1_SQRT_2;
    }
    let mut lam = [0.0; L];
    if below {
        let erfcx = erfcx_up_to_4(&x);
        for e in 0..L {
            lam[e] = 1.0 / (SQRT_PI_2 * erfcx[e]);
        }
        return lam;
    }
    if !above && !middle {
        for e in 0..L {
            lam[e] = inv_mills(z[e]);
        }
        return lam;
    }
    let mut pdf = [0.0; L];
    for e in 0..L {
        pdf[e] = -0.5 * a[e] * a[e];
    }
    vmath::exp(&mut pdf);
    if above {
        let erfcx = erfcx_up_to_4(&x);
        for e in 0..L {
            let pdf = pdf[e] * INV_SQRT_2PI;
            lam[e] = pdf / (1.0 - pdf * (SQRT_PI_2 * erfcx[e]));
        }
    } else {
        for e in 0..L {
            x[e] = z[e] * FRAC_1_SQRT_2;
        }
        let erf = erf_small_each(&x);
        for e in 0..L {
            lam[e] = pdf[e] * INV_SQRT_2PI / (0.5 * (1.0 + erf[e]));
        }
    }
    lam
}

/// Derivative of inverse Mills ratio `d/dz [phi(z)/Phi(z)] = -lambda(z) * (z + lambda(z))`.
/// Notice `lambda(z) * (z + lambda(z)) in (0, 1)` for all real `z`!
#[must_use]
pub(crate) fn inv_mills_deriv(z: f64) -> f64 {
    let lam = inv_mills(z);
    if z < -20.0 {
        // Asymptotic: lam*(z + lam) ~ 1 - u + 6*u^2 - 50*u^3 + 518*u^4 - 6354*u^5, u = 1/z^2.
        let u = 1.0 / (z * z);
        return -(1.0 - u * (1.0 - u * (6.0 - u * (50.0 - u * (518.0 - u * 6354.0)))));
    }
    -lam * (z + lam)
}

/// Log of interval probability `ln(Phi(b) - Phi(a))` for `a < b`, tail-safe in both tails.
#[must_use]
pub(crate) fn ln_norm_interval(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() || a >= b {
        return f64::NEG_INFINITY;
    }
    if a == f64::NEG_INFINITY {
        return ln_norm_cdf(b);
    }
    if b == f64::INFINITY {
        return ln_norm_cdf(-a);
    }
    if a > 0.0 {
        // Use upper tail: Phi(b) - Phi(a) = Phi(-a) - Phi(-b)
        let la = ln_norm_cdf(-a);
        let lb = ln_norm_cdf(-b);
        let diff = lb - la;
        if diff >= 0.0 {
            f64::NEG_INFINITY
        } else {
            la + (-diff.exp()).ln_1p()
        }
    } else if b < 0.0 {
        // Use lower tail: Phi(b) - Phi(a)
        let lb = ln_norm_cdf(b);
        let la = ln_norm_cdf(a);
        let diff = la - lb;
        if diff >= 0.0 {
            f64::NEG_INFINITY
        } else {
            lb + (-diff.exp()).ln_1p()
        }
    } else {
        let p = (norm_cdf(b) - norm_cdf(a)).max(0.0);
        if p > 0.0 { p.ln() } else { f64::NEG_INFINITY }
    }
}

// ---------------------------------------------------------------------------------------------
// Bivariate normal PDF and CDF (Genz 2004 / Drezner-Wesolowsky 1990)
// ---------------------------------------------------------------------------------------------

/// Standard bivariate normal density `phi_2(h, k; rho)`.
#[must_use]
pub(crate) fn bvn_pdf(h: f64, k: f64, rho: f64) -> f64 {
    let omr2 = 1.0 - rho * rho;
    if !(omr2 > 0.0 && h.is_finite() && k.is_finite()) {
        return 0.0;
    }
    let d = h - rho * k;
    let q = 0.5 * (d * d / omr2 + k * k);
    if !q.is_finite() || q > 700.0 {
        0.0
    } else {
        (-q).exp() / (2.0 * PI * omr2.sqrt())
    }
}

// 20-point Gauss-Legendre abscissas and weights on [0, 1] (symmetric pairs mapped to [-1, 1]
// half-nodes on (0, 1) so integrating over [0, 1] uses 10 positive + 10 negative points).
const GL10_X: [f64; 10] = [
    0.076_526_521_133_497_33,
    0.227_785_851_141_645_08,
    0.373_706_088_715_419_56,
    0.510_867_001_950_827_1,
    0.636_053_680_726_515,
    0.746_331_906_460_150_8,
    0.839_116_971_822_218_8,
    0.912_234_428_251_326,
    0.963_971_927_277_913_8,
    0.993_128_599_185_094_9,
];

pub(crate) const GL10_W: [f64; 10] = [
    0.152_753_387_130_725_85,
    0.149_172_986_472_603_75,
    0.142_096_109_318_382_05,
    0.131_688_638_449_176_63,
    0.118_194_531_961_518_42,
    0.101_930_119_817_240_44,
    0.083_276_741_576_704_75,
    0.062_672_048_334_109_06,
    0.040_601_429_800_386_94,
    0.017_614_007_139_152_12,
];

/// Standard bivariate normal lower-tail CDF `Phi_2(a, b; rho) = P(X <= a, Y <= b)`
/// where `(X, Y) ~ N(0, [1, rho; rho, 1])`.
///
/// Implements Genz (2004) / Drezner-Wesolowsky (1990) quadrature using 20-point Gauss-Legendre
/// integration over `theta = asin(r)` with analytical singularity removal near `|rho| -> 1`.
/// Accurate to ~1e-14 across the full `(a, b, rho)` domain.
#[must_use]
pub(crate) fn bvn_cdf(a: f64, b: f64, rho: f64) -> f64 {
    BvnAtRho::new(rho).cdf(a, b)
}

/// [`bvn_cdf`] at one correlation, for many limits. The quadrature nodes depend on `rho` alone and
/// are formed once.
pub(crate) struct BvnAtRho {
    pub(crate) r: f64,
    pub(crate) asin_r: f64,
    /// At each of the 20 nodes: `sin(theta)` and `1 - sin(theta)^2` below `|r| = 0.925`, and
    /// `x^2` and `sqrt(1 - x^2)` from there on.
    pub(crate) nodes: ([f64; 20], [f64; 20]),
}

impl BvnAtRho {
    #[must_use]
    pub(crate) fn new(rho: f64) -> Self {
        let r = rho.clamp(-1.0, 1.0);
        let asin_r = r.asin();
        let half_a = 0.5 * ((1.0 - r.abs()) * (1.0 + r.abs())).sqrt();
        let mut nodes = ([0.0; 20], [0.0; 20]);
        for (i, (u, v)) in nodes.0.iter_mut().zip(&mut nodes.1).enumerate() {
            let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
            let t = sign * GL10_X[i / 2] + 1.0;
            if r.abs() < 0.925 {
                let sn = (0.5 * asin_r * t).sin();
                (*u, *v) = (sn, 1.0 - sn * sn);
            } else {
                let xs = half_a * t;
                let xs2 = xs * xs;
                (*u, *v) = (xs2, (1.0 - xs2).sqrt());
            }
        }
        Self { r, asin_r, nodes }
    }

    /// `Phi_2(a, b; rho)`.
    #[must_use]
    pub(crate) fn cdf(&self, a: f64, b: f64) -> f64 {
        let r = self.r;
        if a.is_nan() || b.is_nan() || r.is_nan() {
            return f64::NAN;
        }
        if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
            return 0.0;
        }
        if a == f64::INFINITY {
            return norm_cdf(b);
        }
        if b == f64::INFINITY {
            return norm_cdf(a);
        }
        if r == 0.0 {
            return norm_cdf(a) * norm_cdf(b);
        }
        if r >= 1.0 - 1e-15 {
            return norm_cdf(a.min(b));
        }
        if r <= -1.0 + 1e-15 {
            return (norm_cdf(a) + norm_cdf(b) - 1.0).max(0.0);
        }

        // Genz (2004) works with upper tail BVN(dh, dk; r) = P(X >= dh, Y >= dk) = Phi_2(-dh, -dk; r).
        let dh = -a;
        let dk = -b;
        let hk = dh * dk;

        let bvn = if r.abs() < 0.925 {
            let hs = 0.5 * (dh * dh + dk * dk);
            // Apart from the sum, so that divisions and exponentials run in vector registers.
            let mut arg = [0.0; 20];
            for (arg, (sn, cos_sq)) in arg.iter_mut().zip(self.nodes.0.iter().zip(&self.nodes.1)) {
                *arg = (sn * hk - hs) / cos_sq;
            }
            vmath::exp(&mut arg);
            let mut sum = 0.0;
            for (i, exp) in arg.iter().enumerate() {
                sum += GL10_W[i / 2] * exp;
            }
            sum * self.asin_r / (4.0 * PI) + norm_cdf(-dh) * norm_cdf(-dk)
        } else {
            let (r_use, dk_use, hk_use) = if r < 0.0 { (-r, -dk, -hk) } else { (r, dk, hk) };
            let as_sq = (1.0 - r_use) * (1.0 + r_use);
            let a_s = as_sq.sqrt();
            let bs = (dh - dk_use) * (dh - dk_use);
            let c = (4.0 - hk_use) / 8.0;
            let d = (12.0 - hk_use) / 16.0;
            let asr = -(bs / as_sq + hk_use) * 0.5;
            let mut bvn_acc = 0.0;
            if asr > -100.0 {
                bvn_acc = a_s
                    * asr.exp()
                    * (1.0 - c * (bs - as_sq) * (1.0 - d * bs / 5.0) / 3.0
                        + c * d * as_sq * as_sq / 5.0);
            }
            if -hk_use < 100.0 {
                let b_s = bs.sqrt();
                bvn_acc -= (-0.5 * hk_use).exp()
                    * (2.0 * PI).sqrt()
                    * norm_cdf(-b_s / a_s)
                    * b_s
                    * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
            }
            let half_a = 0.5 * a_s;
            for (i, (&xs2, &rs)) in self.nodes.0.iter().zip(&self.nodes.1).enumerate() {
                let asr_i = -(bs / xs2 + hk_use) * 0.5;
                if asr_i > -100.0 {
                    bvn_acc += half_a
                        * GL10_W[i / 2]
                        * asr_i.exp()
                        * ((-hk_use * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
                            - (1.0 + c * xs2 * (1.0 + d * xs2)));
                }
            }
            bvn_acc = -bvn_acc / (2.0 * PI);
            if r > 0.0 {
                bvn_acc += norm_cdf(-dh.max(dk_use));
            } else {
                bvn_acc = -bvn_acc;
                if dk_use > dh {
                    bvn_acc += norm_cdf(dk_use) - norm_cdf(dh);
                }
            }
            bvn_acc
        };
        bvn.clamp(0.0, 1.0)
    }
}

/// Partial derivatives of `Phi_2(a, b; rho)` w.r.t. `(a, b, rho)`:
/// `(dPhi2/da, dPhi2/db, dPhi2/drho)`.
#[must_use]
pub(crate) fn bvn_cdf_derivs(a: f64, b: f64, rho: f64) -> (f64, f64, f64) {
    let r = rho.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
    let s = (1.0 - r * r).sqrt();
    let da = norm_pdf(a) * norm_cdf((b - r * a) / s);
    let db = norm_pdf(b) * norm_cdf((a - r * b) / s);
    let dr = bvn_pdf(a, b, r);
    (da, db, dr)
}

/// First and second partial derivatives of `Phi_2(a, b; rho)` w.r.t. `(a, b, rho)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BvnDerivs12 {
    pub(crate) da: f64,
    pub(crate) db: f64,
    pub(crate) dr: f64,
    pub(crate) daa: f64,
    pub(crate) dbb: f64,
    pub(crate) dab: f64,
    pub(crate) dar: f64,
    pub(crate) dbr: f64,
    pub(crate) drr: f64,
}

/// Compute exact 1st and 2nd partial derivatives of `Phi_2(a, b; rho)` w.r.t. `(a, b, rho)`
/// from a single evaluation of `phi(a)`, `phi(b)`, `Phi((b-r*a)/s)`, `Phi((a-r*b)/s)`, `phi_2`.
#[inline]
#[must_use]
pub(crate) fn bvn_cdf_derivs12(a: f64, b: f64, rho: f64) -> BvnDerivs12 {
    let r = rho.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
    let omr2 = 1.0 - r * r;
    let s = omr2.sqrt();
    let inv_s = 1.0 / s;
    let u = (b - r * a) * inv_s;
    let v = (a - r * b) * inv_s;
    let da = norm_pdf(a) * norm_cdf(u);
    let db = norm_pdf(b) * norm_cdf(v);
    let dr = bvn_pdf(a, b, r);
    let (dar, dbr, drr) = if dr == 0.0 {
        (0.0, 0.0, 0.0)
    } else {
        (
            -(v * inv_s) * dr,
            -(u * inv_s) * dr,
            ((r + u * v) / omr2) * dr,
        )
    };
    BvnDerivs12 {
        da,
        db,
        dr,
        daa: if da == 0.0 { -r * dr } else { -a * da - r * dr },
        dbb: if db == 0.0 { -r * dr } else { -b * db - r * dr },
        dab: dr,
        dar,
        dbr,
        drr,
    }
}

// ---------------------------------------------------------------------------------------------
// Gauss-Hermite quadrature nodes & weights (Golub-Welsch)
// ---------------------------------------------------------------------------------------------

/// Compute `n`-point standard-normal Gauss-Hermite quadrature nodes `z_k` and **log probability
/// weights** `ln(p_k)` such that `E[g(Z)] = integral phi(z) g(z) dz ≈ sum_k exp(ln(p_k)) g(z_k)`.
///
/// Uses Sturm-sequence bisection on the symmetric tridiagonal probabilist's Hermite Jacobi matrix
/// (`J_{k-1,k} = sqrt(k)`) followed by Newton polishing on the dynamically rescaled orthonormal
/// probabilist's Hermite recurrence `sqrt(k) h_k(z) = z h_{k-1}(z) - sqrt(k-1) h_{k-2}(z)` to
/// evaluate `ln(p_k) = -ln(n) - 2 * ln|h_{n-1}(z_k)|` directly in log space.
///
/// Unlike Golub-Welsch (`v_0^2`), which hits an `f64` eigenvector floor around `1e-32` for
/// `n >= 58` (corrupting adaptive quadrature terms `ln(p_k) + z_k^2/2`), this remains accurate
/// to machine precision (`~1e-15`) across the full Stata `intpoints(4..195)` range and beyond.
#[must_use]
pub(crate) fn gauss_hermite_normal_log(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n <= 1 {
        return (vec![0.0], vec![0.0]);
    }
    // Sturm count of eigenvalues of the probabilist's Hermite Jacobi matrix strictly < x.
    let count_lt = |x: f64| -> usize {
        let mut c = 0usize;
        let mut d = -x;
        if d < 0.0 {
            c += 1;
        }
        for k in 1..n {
            if d.abs() < 1e-300 {
                d = if d < 0.0 { -1e-300 } else { 1e-300 };
            }
            d = -x - (k as f64) / d;
            if d < 0.0 {
                c += 1;
            }
        }
        c
    };
    // Dynamically rescaled orthonormal probabilist's Hermite evaluation:
    // returns `(h_n_scaled, h_{n-1}_scaled, log_scale)` where `h_k(z) = h_k_scaled * exp(log_scale)`.
    let eval_h_scaled = |z: f64| -> (f64, f64, f64) {
        let mut h0 = 1.0_f64;
        let mut h1 = z;
        let mut log_scale = 0.0_f64;
        const LN_1E100: f64 = 230.258_509_299_404_58;
        for k in 2..=n {
            let kf = k as f64;
            let h2 = (z * h1 - (kf - 1.0).sqrt() * h0) / kf.sqrt();
            h0 = h1;
            h1 = h2;
            let m = h0.abs().max(h1.abs());
            if m > 1e100 {
                h0 *= 1e-100;
                h1 *= 1e-100;
                log_scale += LN_1E100;
            } else if m > 0.0 && m < 1e-100 {
                h0 *= 1e100;
                h1 *= 1e100;
                log_scale -= LN_1E100;
            }
        }
        (h1, h0, log_scale)
    };

    let nf = n as f64;
    let sqrt_n = nf.sqrt();
    let ln_n = nf.ln();
    let bound = (4.0 * nf + 4.0).sqrt();
    let half = n / 2;
    let mut pos: Vec<(f64, f64)> = Vec::with_capacity(half);
    for idx in (n - half)..n {
        let mut lo = 0.0_f64;
        let mut hi = bound;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if count_lt(mid) <= idx {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut z = 0.5 * (lo + hi);
        for _ in 0..6 {
            let (hn, hn1, _) = eval_h_scaled(z);
            if hn1 == 0.0 || !hn1.is_finite() {
                break;
            }
            let step = hn / (sqrt_n * hn1);
            z -= step;
            if step.abs() <= 1e-15 * z.abs().max(1.0) {
                break;
            }
        }
        let (_, hn1, log_scale) = eval_h_scaled(z);
        let lnw = -ln_n - 2.0 * (hn1.abs().ln() + log_scale);
        pos.push((z, lnw));
    }

    let mut z_out = Vec::with_capacity(n);
    let mut lnw_out = Vec::with_capacity(n);
    for &(z, lnw) in pos.iter().rev() {
        z_out.push(-z);
        lnw_out.push(lnw);
    }
    if n % 2 == 1 {
        let (_, hn1, log_scale) = eval_h_scaled(0.0);
        z_out.push(0.0);
        lnw_out.push(-ln_n - 2.0 * (hn1.abs().ln() + log_scale));
    }
    for &(z, lnw) in &pos {
        z_out.push(z);
        lnw_out.push(lnw);
    }
    (z_out, lnw_out)
}

/// Compute `n`-point standard-normal Gauss-Hermite quadrature nodes `z_k` and normalized
/// probability weights `p_k` such that `E[g(Z)] = integral phi(z) g(z) dz ≈ sum_k p_k g(z_k)`.
#[must_use]
pub(crate) fn gauss_hermite_normal(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (z, lnw) = gauss_hermite_normal_log(n);
    let w = lnw.into_iter().map(f64::exp).collect();
    (z, w)
}

// ---------------------------------------------------------------------------------------------
// Damped Newton-Raphson / BFGS hybrid maximizer & numerical Hessian of analytic gradient
// ---------------------------------------------------------------------------------------------

/// Exact SPD Cholesky inverse `(L^{-1})' L^{-1}` of an `m x m` symmetric matrix with diagonal
/// pivot floor `pivot_tol`. Returns `None` if `m == 0` or any pivot is non-finite / `<= pivot_tol`.
fn chol_invert_spd(a: &[f64], m: usize, pivot_tol: f64) -> Option<Vec<f64>> {
    if m == 0 {
        return None;
    }
    let mut l_mat = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j {
                sum -= l_mat[i * m + k] * l_mat[j * m + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= pivot_tol {
                    return None;
                }
                l_mat[i * m + j] = sum.sqrt();
            } else {
                l_mat[i * m + j] = sum / l_mat[j * m + j];
            }
        }
    }
    let mut linv = vec![0.0; m * m];
    for i in 0..m {
        linv[i * m + i] = 1.0 / l_mat[i * m + i];
        for j in (i + 1)..m {
            let mut s = 0.0;
            for k in i..j {
                s += l_mat[j * m + k] * linv[k * m + i];
            }
            linv[j * m + i] = -s / l_mat[j * m + j];
        }
    }
    let mut inv = vec![0.0; m * m];
    for i in 0..m {
        for j in i..m {
            let mut acc = 0.0;
            for k in j..m {
                acc += linv[k * m + i] * linv[k * m + j];
            }
            inv[i * m + j] = acc;
            inv[j * m + i] = acc;
        }
    }
    Some(inv)
}

/// Complete-pivot symmetric generalized inverse identical to [`sym_invsym_pivoted`], except the
/// relative tolerance check `m[k, k] > 1e-9 * orig[k]` uses caller-supplied pre-Schur reference
/// diagonals `orig` (so a Schur complement whose diagonal already dropped below `1e-9` relative
/// to its original `1.0` normalized diagonal is properly dropped instead of inverted to `1e10`).
fn sym_invsym_pivoted_with_orig(a: &[f64], orig: &[f64], n: usize) -> (Vec<f64>, usize) {
    const ABS_TOL: f64 = 1e-19;
    const REL_TOL: f64 = 1e-9;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut m = a.to_vec();
    symmetrize(&mut m, n);
    let mut swept = vec![false; n];
    let mut rank = 0usize;
    for _ in 0..n {
        let mut best_k: Option<usize> = None;
        let mut best_d = 0.0_f64;
        for k in 0..n {
            if swept[k] {
                continue;
            }
            let o = orig[k];
            let d = m[k * n + k];
            if o.is_finite()
                && d.is_finite()
                && o > ABS_TOL
                && d > ABS_TOL
                && d > REL_TOL * o
                && d > best_d
            {
                best_d = d;
                best_k = Some(k);
            }
        }
        let Some(k) = best_k else {
            break;
        };
        let d = m[k * n + k];
        swept[k] = true;
        rank += 1;
        for i in 0..n {
            if i == k {
                continue;
            }
            let aik = m[i * n + k];
            if aik == 0.0 {
                continue;
            }
            let f = aik / d;
            for j in 0..n {
                if j != k {
                    m[i * n + j] -= f * m[k * n + j];
                }
            }
        }
        for i in 0..n {
            if i != k {
                m[i * n + k] /= d;
                m[k * n + i] /= d;
            }
        }
        m[k * n + k] = -1.0 / d;
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        if !swept[i] {
            continue;
        }
        for j in 0..n {
            if swept[j] {
                out[i * n + j] = -m[i * n + j];
            }
        }
    }
    symmetrize(&mut out, n);
    (out, rank)
}

/// Invert a symmetric PSD observed-information (`-H`) matrix with zero-variance boundary masking
/// and block-aware separation handling:
/// - Indices `0..fe_end` are fixed effects and cutpoints (already screened for exact collinearity,
///   so a near-null direction inside this block reflects separation rather than a variance
///   boundary).
/// - Indices `fe_end..p` are variance/ancillary parameters (e.g. RE log-SDs, correlations,
///   `lnsig_e`, `ln_r`, `ln_s`), whose flat directions reflect unmasked boundary parameters and
///   must be dropped via Stata's pivoted generalized inverse instead of eigenvalue-floored.
///
/// Pass `fe_end = 0` for linear Gaussian models (`mixed`) where separation cannot occur.
#[must_use]
pub(crate) fn invert_oim_psd(
    neg_h: &[f64],
    p: usize,
    boundary_mask: &[bool],
    fe_end: usize,
) -> (Vec<f64>, usize) {
    if p == 0 {
        return (Vec::new(), 0);
    }
    let fe_end = fe_end.min(p);
    let mut h = neg_h.to_vec();
    symmetrize(&mut h, p);
    let max_diag = (0..p)
        .map(|i| h[i * p + i].max(0.0))
        .fold(0.0_f64, f64::max);
    for (k, &is_bnd) in boundary_mask.iter().enumerate().take(p) {
        let d = h[k * p + k];
        if !d.is_finite() || d <= 0.0 || (is_bnd && d <= 1e-6 * max_diag.max(1.0)) {
            for j in 0..p {
                h[k * p + j] = 0.0;
                h[j * p + k] = 0.0;
            }
        }
    }
    // Jacobi diagonal preconditioning `H_norm = D^{-1/2} H D^{-1/2}` makes the positive-pivot
    // sweep invariant to arbitrary outcome/covariate units (e.g. dollars vs 1e-6 vs 1e9).
    let mut inv_sqrt = vec![0.0; p];
    for k in 0..p {
        let d = h[k * p + k];
        if d.is_finite() && d > 0.0 {
            inv_sqrt[k] = 1.0 / d.sqrt();
        }
    }
    let mut h_norm = vec![0.0; p * p];
    for i in 0..p {
        let si = inv_sqrt[i];
        if si == 0.0 {
            continue;
        }
        for j in 0..p {
            let sj = inv_sqrt[j];
            if sj != 0.0 {
                let v = h[i * p + j] * si * sj;
                h_norm[i * p + j] = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
    let act: Vec<usize> = (0..p).filter(|&k| inv_sqrt[k] > 0.0).collect();
    let m = act.len();
    let mut h_sub = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            h_sub[i * m + j] = h_norm[act[i] * p + act[j]];
        }
    }
    let (v_norm, rank) = if let Some(v_act) = chol_invert_spd(&h_sub, m, 1e-9) {
        // Fast path: full active normalized Hessian has all pivots > 1e-9 (Stata's `invsym`
        // relative tolerance). Any variance/ancillary pivot <= 1e-9 must NOT pass through here,
        // or noisy 1e-11..1e-13 ancillary curvature (e.g. `xtnbreg, re` `ln_r -> inf` or near-zero
        // `cov(un)` slope variance) would invert to 1e11 and contaminate fixed-effect SEs.
        let mut vn = vec![0.0; p * p];
        for i in 0..m {
            for j in i..m {
                let val = v_act[i * m + j];
                vn[act[i] * p + act[j]] = val;
                vn[act[j] * p + act[i]] = val;
            }
        }
        (vn, m)
    } else if m > 0 {
        let act_f: Vec<usize> = act.iter().copied().filter(|&k| k < fe_end).collect();
        let act_a: Vec<usize> = act.iter().copied().filter(|&k| k >= fe_end).collect();
        let mf = act_f.len();
        let ma = act_a.len();
        if mf == 0 {
            // No separation-eligible fixed-effect/cutpoint block (e.g. linear `mixed`): use
            // Stata-style pivoted generalized inverse so collapsed variance components are zeroed.
            sym_invsym_pivoted(&h_norm, p)
        } else {
            let mut h_ff = vec![0.0; mf * mf];
            for i in 0..mf {
                for j in 0..mf {
                    h_ff[i * mf + j] = h_norm[act_f[i] * p + act_f[j]];
                }
            }
            let mut h_aa = vec![0.0; ma * ma];
            for i in 0..ma {
                for j in 0..ma {
                    h_aa[i * ma + j] = h_norm[act_a[i] * p + act_a[j]];
                }
            }
            let mut h_fa = vec![0.0; mf * ma];
            for i in 0..mf {
                for j in 0..ma {
                    h_fa[i * ma + j] = h_norm[act_f[i] * p + act_a[j]];
                }
            }
            if let Some(h_ff_inv) = chol_invert_spd(&h_ff, mf, 1e-9) {
                // Branch A: Fixed-effect/cutpoint block `H_FF` is strictly well-conditioned SPD
                // (no separation in `F`). The Cholesky failure arose from a collapsed variance or
                // ancillary direction in `A` (e.g. `cov(un)` zero slope variance / `|rho|=1` or
                // `xtnbreg, re` without overdispersion). Profile out `F` and drop only collapsed
                // `A` pivots via pivoted generalized inverse relative to their original `1.0`
                // normalized diagonals — never flooring `A` directions to `1e10`.
                let mut vn = vec![0.0; p * p];
                if ma == 0 {
                    for i in 0..mf {
                        for j in i..mf {
                            let val = h_ff_inv[i * mf + j];
                            vn[act_f[i] * p + act_f[j]] = val;
                            vn[act_f[j] * p + act_f[i]] = val;
                        }
                    }
                    (vn, mf)
                } else {
                    let k_fa = matmul(&h_ff_inv, &h_fa, mf, mf, ma);
                    let mut s_aa = h_aa;
                    for i in 0..ma {
                        for j in 0..ma {
                            let mut acc = 0.0;
                            for r in 0..mf {
                                acc += h_fa[r * ma + i] * k_fa[r * ma + j];
                            }
                            s_aa[i * ma + j] -= acc;
                        }
                    }
                    symmetrize(&mut s_aa, ma);
                    let orig_ones = vec![1.0; ma];
                    let (v_aa, rk_a) = sym_invsym_pivoted_with_orig(&s_aa, &orig_ones, ma);
                    let k_vaa = matmul(&k_fa, &v_aa, mf, ma, ma);
                    // `V_FF = H_FF^{-1} + K_FA * V_AA * K_FA'`, `V_FA = -K_FA * V_AA`
                    for i in 0..mf {
                        for j in i..mf {
                            let mut add = 0.0;
                            for c in 0..ma {
                                add += k_vaa[i * ma + c] * k_fa[j * ma + c];
                            }
                            let val = h_ff_inv[i * mf + j] + add;
                            vn[act_f[i] * p + act_f[j]] = val;
                            vn[act_f[j] * p + act_f[i]] = val;
                        }
                    }
                    for i in 0..mf {
                        for j in 0..ma {
                            let val = -k_vaa[i * ma + j];
                            vn[act_f[i] * p + act_a[j]] = val;
                            vn[act_a[j] * p + act_f[i]] = val;
                        }
                    }
                    for i in 0..ma {
                        for j in i..ma {
                            let val = v_aa[i * ma + j];
                            vn[act_a[i] * p + act_a[j]] = val;
                            vn[act_a[j] * p + act_a[i]] = val;
                        }
                    }
                    (vn, mf + rk_a)
                }
            } else {
                // Branch B: Fixed-effect/cutpoint block `H_FF` itself is nearly singular
                // (separation in `F`). First invert `H_AA` safely via Cholesky / pivoted sweep
                // (dropping any collapsed variance/ancillary pivots without flooring them), form
                // the Schur complement `S_FF = H_FF - H_FA H_AA^- H_AF`, and apply the spectral
                // floor ONLY to the separated flat directions inside `S_FF` (decoupled from `A`
                // so separated directions never leak numerical noise into variance SEs).
                let (h_aa_inv, rk_a) = if ma == 0 {
                    (Vec::new(), 0)
                } else if let Some(inv_a) = chol_invert_spd(&h_aa, ma, 1e-9) {
                    (inv_a, ma)
                } else {
                    sym_invsym_pivoted(&h_aa, ma)
                };
                let k_fa = if ma > 0 {
                    matmul(&h_fa, &h_aa_inv, mf, ma, ma)
                } else {
                    Vec::new()
                };
                let mut s_ff = h_ff;
                if ma > 0 {
                    for i in 0..mf {
                        for j in 0..mf {
                            let mut acc = 0.0;
                            for c in 0..ma {
                                acc += k_fa[i * ma + c] * h_fa[j * ma + c];
                            }
                            s_ff[i * mf + j] -= acc;
                        }
                    }
                    symmetrize(&mut s_ff, mf);
                }
                let (evals, evecs) = sym_eigen(&s_ff, mf);
                let max_ev = evals.iter().copied().fold(0.0_f64, f64::max).max(1.0);
                let floor = 1e-10 * max_ev;
                let well_cut = 1e-9 * max_ev;
                let mut v_ff_well = vec![0.0; mf * mf];
                let mut v_ff_full = vec![0.0; mf * mf];
                for k in 0..mf {
                    let lam = evals[k];
                    let is_well = lam > well_cut;
                    let inv_lam = 1.0 / lam.max(floor);
                    for i in 0..mf {
                        let ui = evecs[i * mf + k];
                        for j in i..mf {
                            let term = inv_lam * ui * evecs[j * mf + k];
                            v_ff_full[i * mf + j] += term;
                            if is_well {
                                v_ff_well[i * mf + j] += term;
                            }
                        }
                    }
                }
                for i in 0..mf {
                    for j in (i + 1)..mf {
                        v_ff_full[j * mf + i] = v_ff_full[i * mf + j];
                        v_ff_well[j * mf + i] = v_ff_well[i * mf + j];
                    }
                }
                let mut vn = vec![0.0; p * p];
                for i in 0..mf {
                    for j in i..mf {
                        let val = v_ff_full[i * mf + j];
                        vn[act_f[i] * p + act_f[j]] = val;
                        vn[act_f[j] * p + act_f[i]] = val;
                    }
                }
                if ma > 0 {
                    let vk = matmul(&v_ff_well, &k_fa, mf, mf, ma);
                    for i in 0..mf {
                        for j in 0..ma {
                            let val = -vk[i * ma + j];
                            vn[act_f[i] * p + act_a[j]] = val;
                            vn[act_a[j] * p + act_f[i]] = val;
                        }
                    }
                    for i in 0..ma {
                        for j in i..ma {
                            let mut add = 0.0;
                            for r in 0..mf {
                                add += k_fa[r * ma + i] * vk[r * ma + j];
                            }
                            let val = h_aa_inv[i * ma + j] + add;
                            vn[act_a[i] * p + act_a[j]] = val;
                            vn[act_a[j] * p + act_a[i]] = val;
                        }
                    }
                }
                (vn, mf + rk_a)
            }
        }
    } else {
        (vec![0.0; p * p], 0)
    };
    let mut v = vec![0.0; p * p];
    for i in 0..p {
        let si = inv_sqrt[i];
        if si == 0.0 {
            continue;
        }
        for j in 0..p {
            let sj = inv_sqrt[j];
            if sj != 0.0 {
                let val = v_norm[i * p + j] * si * sj;
                v[i * p + j] = if val.is_finite() { val } else { 0.0 };
            }
        }
    }
    (v, rank)
}

/// Invert a symmetric PSD outer-product-of-gradients (`VceSpec::Opg`) matrix with optional
/// zero-variance boundary masking. Because unit scores sum to zero at the optimum, `rank(OPG)`
/// is at most `n_units - 1`; when `n_units <= active_count` (genuinely sample-size rank-deficient
/// OPG), falls back to Stata-style pivoted generalized inverse (`sym_invsym_pivoted`); otherwise
/// uses [`invert_oim_psd`] with `fe_end`.
#[must_use]
pub(crate) fn invert_opg_psd(
    opg: &[f64],
    p: usize,
    boundary_mask: &[bool],
    n_units: usize,
    fe_end: usize,
) -> (Vec<f64>, usize) {
    if p == 0 {
        return (Vec::new(), 0);
    }
    let active_count = (0..p)
        .filter(|&k| {
            !boundary_mask.get(k).copied().unwrap_or(false)
                && opg[k * p + k].is_finite()
                && opg[k * p + k] > 0.0
        })
        .count();
    if n_units > active_count {
        return invert_oim_psd(opg, p, boundary_mask, fe_end);
    }
    let mut h = opg.to_vec();
    symmetrize(&mut h, p);
    for (i, &masked) in boundary_mask.iter().enumerate().take(p) {
        if masked {
            for j in 0..p {
                h[i * p + j] = 0.0;
                h[j * p + i] = 0.0;
            }
        }
    }
    let mut inv_sqrt = vec![0.0; p];
    for k in 0..p {
        let d = h[k * p + k];
        if d.is_finite() && d > 0.0 {
            inv_sqrt[k] = 1.0 / d.sqrt();
        }
    }
    let mut h_norm = vec![0.0; p * p];
    for i in 0..p {
        let si = inv_sqrt[i];
        if si == 0.0 {
            continue;
        }
        for j in 0..p {
            let sj = inv_sqrt[j];
            if sj != 0.0 {
                let v = h[i * p + j] * si * sj;
                h_norm[i * p + j] = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
    let (v_norm, rank) = sym_invsym_pivoted(&h_norm, p);
    let mut v = vec![0.0; p * p];
    for i in 0..p {
        let si = inv_sqrt[i];
        if si == 0.0 {
            continue;
        }
        for j in 0..p {
            let sj = inv_sqrt[j];
            if sj != 0.0 {
                let val = v_norm[i * p + j] * si * sj;
                v[i * p + j] = if val.is_finite() { val } else { 0.0 };
            }
        }
    }
    (v, rank)
}

/// Compute the symmetric negative Hessian `-H` from an analytic gradient callback using
/// centered finite differences `-(g(b + h e_j) - g(b - h e_j)) / (2 h)`.
#[must_use]
pub(crate) fn neg_hessian_from_grad(b: &[f64], grad_fn: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    let p = b.len();
    let mut neg_h = vec![0.0; p * p];
    let mut bp = b.to_vec();
    let mut bm = b.to_vec();
    for j in 0..p {
        let h = 1e-6 * b[j].abs().max(1.0);
        bp[j] = b[j] + h;
        bm[j] = b[j] - h;
        let gp = grad_fn(&bp);
        let gm = grad_fn(&bm);
        bp[j] = b[j];
        bm[j] = b[j];
        let inv2h = 0.5 / h;
        for i in 0..p {
            neg_h[i * p + j] = -(gp[i] - gm[i]) * inv2h;
        }
    }
    symmetrize(&mut neg_h, p);
    neg_h
}

/// Damped Newton-Raphson maximizer with modified-Hessian eigenvalue shifting (Levenberg-Marquardt
/// regularization when `-H` is indefinite), backtracking + forward stepping, and polishing.
///
/// Unlike bare Newton (`ml_common::maximize`), handles non-globally-concave likelihoods
/// (`heckman`, `heckprobit`, `etregress`, `biprobit`, `mprobit`, `truncreg`, `nbreg`) reliably
/// without stalling in non-concave regions.
pub(crate) fn maximize_damped(
    problem: &dyn MlProblem,
    b0: Vec<f64>,
    max_iter: usize,
    cancel: &CancelToken,
) -> Result<MlFit, SessionError> {
    maximize_damped_inner(problem, b0, max_iter, cancel, false)
}

/// Variant of [`maximize_damped`] that requires strict positive definiteness (`Cholesky`) before
/// accepting an unregularized Newton step, falling back to spectral Greenstadt regularization on
/// indefinite (`not concave`) Hessians. Used by non-concave likelihoods such as full-ML `heckman`
/// without altering convergence paths of existing estimators.
pub(crate) fn maximize_damped_spd(
    problem: &dyn MlProblem,
    b0: Vec<f64>,
    max_iter: usize,
    cancel: &CancelToken,
) -> Result<MlFit, SessionError> {
    maximize_damped_inner(problem, b0, max_iter, cancel, true)
}

fn maximize_damped_inner(
    problem: &dyn MlProblem,
    b0: Vec<f64>,
    max_iter: usize,
    cancel: &CancelToken,
    spd_only: bool,
) -> Result<MlFit, SessionError> {
    let p = problem.dim();
    if p == 0 {
        let cur = problem.derivs(&b0);
        return Ok(MlFit {
            b: b0,
            derivs: cur,
            converged: true,
            iterations: 0,
        });
    }
    let _cells = small_model(p);
    let mut b = b0;
    let mut cur = problem.derivs(&b);
    if !cur.ll.is_finite() {
        return Err(SessionError::runtime(1400, "initial values not feasible"));
    }
    let mut converged = false;
    let mut iterations = 0usize;
    let mut stall_iters = 0usize;
    let mut flat_ll_iters = 0usize;
    // That of `cur`, if a decision needed it.
    let mut inverse = None;
    let mut decisions = Decisions::default();
    let mut drift = Drift::new(problem.has_probabilities());

    // If the starting point (e.g. from BFGS warm-start) is already at a strict local maximum
    // with tiny gradient and tiny Newton decrement, do not step further along a flat asymptote.
    let g0_inf = cur.grad.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
    if g0_inf < 1e-6 {
        doubt();
    }
    if g0_inf < 1e-7 && max_iter > 0 {
        let mut spd = true;
        let mut l0 = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..=i {
                let mut sum = cur.neg_h[i * p + j];
                for k in 0..j {
                    sum -= l0[i * p + k] * l0[j * p + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        spd = false;
                        break;
                    }
                    l0[i * p + j] = sum.sqrt();
                } else {
                    l0[i * p + j] = sum / l0[j * p + j];
                }
            }
            if !spd {
                break;
            }
        }
        if spd && let Some(inv) = invert_sym(&cur.neg_h, p) {
            let v = mat_vec(&inv, &cur.grad, p);
            let q: f64 = cur.grad.iter().zip(&v).map(|(a, c)| a * c).sum();
            if q.is_finite() && q.abs() < 1e-6 {
                return Ok(MlFit {
                    b,
                    derivs: cur,
                    converged: true,
                    iterations: 0,
                });
            }
        }
    }

    for it in 1..=max_iter {
        cancel.check()?;
        if it == 1 && !spd_only {
            inverse = InverseInformation::of(&cur.neg_h, p);
        }
        let mut step = damped_ascent_step(&cur, p, spd_only, inverse.take().as_ref());
        let mut scale = 1.0;
        let mut b_new: Vec<f64>;
        let mut ll_new;
        let mut halvings = 0usize;
        loop {
            b_new = b.iter().zip(&step).map(|(x, s)| x + scale * s).collect();
            ll_new = problem.loglik(&b_new);
            if ll_new.is_finite()
                && decisions.is_no_loss(ll_new, cur.ll, 1e-12 * cur.ll.abs().max(1.0))
            {
                break;
            }
            halvings += 1;
            if halvings > 60 {
                break;
            }
            scale *= 0.5;
        }
        // If the Newton/Greenstadt direction failed to improve `ll`, fall back to normalized
        // steepest ascent so noisy numerical Hessians on curved ridges cannot prematurely stall.
        if halvings > 60 {
            doubt();
            let gnorm: f64 = cur.grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if gnorm > 1e-12 && gnorm.is_finite() {
                let inv_g = (1.0 / gnorm).min(1.0);
                let g_dir: Vec<f64> = cur.grad.iter().map(|&g| g * inv_g).collect();
                let mut g_scale = 1.0;
                for gh in 0..=45 {
                    let trial: Vec<f64> =
                        b.iter().zip(&g_dir).map(|(x, s)| x + g_scale * s).collect();
                    let ll_t = problem.loglik(&trial);
                    if ll_t.is_finite() && ll_t > cur.ll + 1e-13 * cur.ll.abs().max(1.0) {
                        step = g_dir;
                        b_new = trial;
                        ll_new = ll_t;
                        halvings = gh;
                        break;
                    }
                    g_scale *= 0.5;
                }
            }
        }
        if halvings == 0
            && ll_new.is_finite()
            && decisions.is_large_gain(ll_new, cur.ll, 1e-4 * cur.ll.abs().max(1.0))
        {
            let mut inc = 0.25;
            let mut best_scale = 1.0;
            for _ in 0..8 {
                let trial_scale = best_scale + inc;
                if trial_scale > 8.0 {
                    break;
                }
                let trial: Vec<f64> = b
                    .iter()
                    .zip(&step)
                    .map(|(x, s)| x + trial_scale * s)
                    .collect();
                let ll_trial = problem.loglik(&trial);
                if !(ll_trial.is_finite() && decisions.is_gain(ll_trial, ll_new)) {
                    break;
                }
                best_scale = trial_scale;
                b_new = trial;
                ll_new = ll_trial;
                inc *= 2.0;
            }
            scale = best_scale;
        }
        if !ll_new.is_finite() {
            break;
        }
        let next = problem.derivs(&b_new);
        drift.step((&b, &cur.neg_h), (&b_new, &next.neg_h), scale);
        iterations = it;
        let ltol = decisions.is_below((next.ll - cur.ll).abs() / (cur.ll.abs() + 1.0), 1e-7);
        let change = b_new
            .iter()
            .zip(&b)
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0, f64::max);
        let tol = decisions.is_below(change, 1e-6);
        let g_inf = next.grad.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
        inverse = InverseInformation::of(&next.neg_h, p);
        let nrtol_q = inverse.as_ref().and_then(|inv| {
            let v = inv.times(&next.grad);
            let q = next.grad.iter().zip(&v).map(|(a, c)| a * c).sum::<f64>();
            q.is_finite().then_some(q.abs())
        });
        let nrtol = match nrtol_q {
            Some(q) => decisions.is_below(q, 1e-5),
            None => g_inf < 1e-6,
        };
        let last_ll = cur.ll;
        b = b_new;
        cur = next;
        if (ltol || tol) && (nrtol || decisions.is_below(g_inf, 1e-8)) {
            converged = true;
            break;
        }
        let gained = decisions.is_large_gain(cur.ll, last_ll, 1e-11 * last_ll.abs().max(1.0));
        // Without a gain the last digits decide when to stop.
        if !gained {
            doubt();
        }
        settled()?;
        if ltol && tol && !gained {
            stall_iters += 1;
        } else {
            stall_iters = 0;
        }
        if !gained && g_inf < 1e-4 {
            flat_ll_iters += 1;
        } else {
            flat_ll_iters = 0;
        }
        // If line search stalls at a plateau (`halvings > 60`, 3 consecutive no-gain tiny steps,
        // or 3 consecutive no-gain steps with tiny gradient along a flat separated asymptote),
        // stop cleanly instead of marching separated parameters toward infinity.
        if halvings > 60 || stall_iters >= 3 || flat_ll_iters >= 3 {
            if (nrtol_q.is_some_and(|q| q < 1e-5) && g_inf < 1e-3)
                || g_inf < 1e-6
                || (flat_ll_iters >= 3 && g_inf < 1e-4)
            {
                converged = true;
            }
            break;
        }
    }

    if converged {
        for _ in 0..5 {
            let g_cur = cur.grad.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
            let inv = inverse.take();
            let inv = inv.or_else(|| InverseInformation::of(&cur.neg_h, p));
            let Some(inv) = inv else {
                break;
            };
            let step = inv.times(&cur.grad);
            if !step.iter().all(|s| s.is_finite()) {
                break;
            }
            let b_new: Vec<f64> = b.iter().zip(&step).map(|(x, s)| x + s).collect();
            let next = problem.derivs(&b_new);
            if !(next.ll.is_finite() && next.ll >= cur.ll - 1e-10 * cur.ll.abs().max(1.0)) {
                break;
            }
            let dll = (next.ll - cur.ll).abs() / cur.ll.abs().max(1.0);
            let rel = b_new
                .iter()
                .zip(&b)
                .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
                .fold(0.0, f64::max);
            if decisions.is_below(g_cur, 1e-6) && decisions.is_below(dll, 1e-12) {
                // Already converged on a flat asymptote (e.g. separated dummy); do not march
                // parameters further toward infinity where the Hessian would underflow.
                break;
            }
            b = b_new;
            cur = next;
            if rel < 1e-14 {
                break;
            }
        }
    }

    Ok(MlFit {
        b,
        derivs: cur,
        converged,
        iterations,
    })
}

/// Fast BFGS quasi-Newton maximizer using `ll_and_grad(b) -> Option<(ll, grad)>`, followed by
/// damped Newton polish via `problem.derivs(&b)` so the returned `MlFit` has the exact converged
/// optimum and exact OIM Hessian `neg_h` at a fraction of the Hessian-evaluation cost.
pub(crate) fn maximize_bfgs_then_newton<P, F>(
    problem: &P,
    ll_and_grad: F,
    b0: Vec<f64>,
    max_iter: usize,
    cancel: &CancelToken,
) -> Result<MlFit, SessionError>
where
    P: MlProblem,
    F: Fn(&[f64]) -> Option<(f64, Vec<f64>)>,
{
    let p = problem.dim();
    if p == 0 {
        return maximize_damped(problem, b0, max_iter, cancel);
    }
    let Some((mut cur_ll, mut cur_g)) = ll_and_grad(&b0) else {
        return maximize_damped(problem, b0, max_iter, cancel);
    };
    if !cur_ll.is_finite() || !cur_g.iter().all(|v| v.is_finite()) {
        return maximize_damped(problem, b0, max_iter, cancel);
    }

    let mut b = b0;
    // Inverse negative-Hessian approximation `H_inv` (symmetric positive definite), starts as I.
    let mut h_inv = vec![0.0; p * p];
    for i in 0..p {
        h_inv[i * p + i] = 1.0;
    }

    let bfgs_budget = max_iter.min(80);
    let mut bfgs_iters = 0usize;
    let mut bfgs_done = false;
    let mut fresh_h = true;
    let mut flat_ll_iters = 0usize;
    for it in 1..=bfgs_budget {
        cancel.check()?;
        let g_inf = cur_g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf < 1e-7 {
            bfgs_done = true;
            break;
        }
        let mut dir = mat_vec(&h_inv, &cur_g, p);
        let slope: f64 = dir.iter().zip(&cur_g).map(|(a, c)| a * c).sum();
        if !(slope > 0.0 && dir.iter().all(|v| v.is_finite())) {
            h_inv.fill(0.0);
            for i in 0..p {
                h_inv[i * p + i] = 1.0;
            }
            dir = cur_g.clone();
            fresh_h = true;
        }
        // Keep the initial unscaled steepest-ascent step short (<= 0.5) so BFGS gathers real
        // curvature before taking larger steps and never catapults a log-SD onto a flat boundary.
        let step_cap = if fresh_h { 0.5 } else { 2.0 };
        let max_d = dir.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_d > step_cap {
            let s = step_cap / max_d;
            for v in &mut dir {
                *v *= s;
            }
        }
        let mut scale = 1.0;
        let mut accepted = None;
        for _ in 0..35 {
            let trial: Vec<f64> = b.iter().zip(&dir).map(|(x, d)| x + scale * d).collect();
            if let Some((t_ll, t_g)) = ll_and_grad(&trial)
                && t_ll.is_finite()
                && t_g.iter().all(|v| v.is_finite())
                && t_ll >= cur_ll - 1e-12 * cur_ll.abs().max(1.0)
            {
                accepted = Some((trial, t_ll, t_g));
                break;
            }
            scale *= 0.5;
        }
        let Some((b_new, ll_new, g_new)) = accepted else {
            break;
        };
        let s_vec: Vec<f64> = b_new.iter().zip(&b).map(|(n, o)| n - o).collect();
        // Maximizing f => minimizing -f, so y_k = -(g_new - cur_g) = cur_g - g_new
        let y_vec: Vec<f64> = cur_g.iter().zip(&g_new).map(|(o, n)| o - n).collect();
        let sy: f64 = s_vec.iter().zip(&y_vec).map(|(a, c)| a * c).sum();
        let sn2: f64 = s_vec.iter().map(|v| v * v).sum();
        let yn2: f64 = y_vec.iter().map(|v| v * v).sum();
        if sy > 1e-12 * (sn2 * yn2).sqrt().max(1e-18) {
            let rho = 1.0 / sy;
            let hy = mat_vec(&h_inv, &y_vec, p);
            let yhy: f64 = y_vec.iter().zip(&hy).map(|(a, c)| a * c).sum();
            let c1 = rho * (1.0 + rho * yhy);
            for i in 0..p {
                for j in 0..p {
                    h_inv[i * p + j] +=
                        c1 * s_vec[i] * s_vec[j] - rho * (s_vec[i] * hy[j] + hy[i] * s_vec[j]);
                }
            }
            symmetrize(&mut h_inv, p);
            fresh_h = false;
        }
        let ltol = (ll_new - cur_ll).abs() / (cur_ll.abs() + 1.0) < 1e-8;
        let flat_ll = (ll_new - cur_ll).abs() <= 1e-12 * cur_ll.abs().max(1.0);
        if flat_ll {
            flat_ll_iters += 1;
        } else {
            flat_ll_iters = 0;
        }
        let btol = s_vec
            .iter()
            .zip(&b)
            .map(|(d, o)| d.abs() / (o.abs() + 1.0))
            .fold(0.0_f64, f64::max)
            < 1e-7;
        b = b_new;
        cur_ll = ll_new;
        cur_g = g_new;
        bfgs_iters = it;
        let g_new_inf = cur_g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_new_inf < 1e-6
            || (ltol && btol && g_new_inf < 1e-3)
            || (flat_ll_iters >= 3 && g_new_inf < 1e-2)
        {
            bfgs_done = true;
            break;
        }
    }

    let rem = max_iter.saturating_sub(bfgs_iters);
    if rem == 0 {
        let derivs = problem.derivs(&b);
        return Ok(MlFit {
            b,
            derivs,
            converged: bfgs_done,
            iterations: bfgs_iters,
        });
    }
    let polish_budget = if bfgs_done { rem.clamp(5, 30) } else { rem };
    let mut fit = maximize_damped(problem, b, polish_budget, cancel)?;
    if !fit.converged && bfgs_done {
        let g_end = fit
            .derivs
            .grad
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if g_end < 1e-6 {
            fit.converged = true;
        }
    }
    fit.iterations = (bfgs_iters + fit.iterations).min(max_iter);
    Ok(fit)
}

/// Solve `A * x = rhs` via Cholesky factorization, returning `None` unless `A` is strictly
/// symmetric positive definite (every diagonal pivot `> 0` and finite).
fn cholesky_solve_spd(a: &[f64], rhs: &[f64], p: usize) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = a[i * p + j];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * p + j] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    let mut y = vec![0.0; p];
    for i in 0..p {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i * p + k] * y[k];
        }
        y[i] = sum / l[i * p + i];
    }
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut sum = y[i];
        for k in (i + 1)..p {
            sum -= l[k * p + i] * x[k];
        }
        let xi = sum / l[i * p + i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

/// Compute a guaranteed ascent direction from `(grad, neg_h)`:
/// tries plain Newton `neg_h^{-1} grad` (optionally gated on Cholesky SPD); if indefinite or
/// non-ascent, performs eigenvalue-clipped spectral inverse of `neg_h` (Greenstadt step).
///
/// `inverse` is that of `neg_h`, which is not needed with `spd_only`.
pub(crate) fn damped_ascent_step(
    d: &MlDerivs,
    p: usize,
    spd_only: bool,
    inverse: Option<&InverseInformation>,
) -> Vec<f64> {
    if !d.grad.iter().all(|v| v.is_finite()) {
        return vec![0.0; p];
    }
    if !d.neg_h.iter().all(|v| v.is_finite()) {
        let gnorm = d.grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if gnorm > 0.0 && gnorm.is_finite() {
            let scale = (1.0 / gnorm).min(1.0);
            return d.grad.iter().map(|&g| g * scale).collect();
        }
        return vec![0.0; p];
    }
    let newton_step = if spd_only {
        cholesky_solve_spd(&d.neg_h, &d.grad, p)
    } else {
        inverse.map(|inv| inv.times(&d.grad))
    };
    if let Some(step) = newton_step {
        let slope: f64 = step.iter().zip(&d.grad).map(|(a, b)| a * b).sum();
        let gnorm: f64 = d.grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        let snorm: f64 = step.iter().map(|s| s * s).sum::<f64>().sqrt();
        if slope > 0.0
            && step.iter().all(|s| s.is_finite())
            && (gnorm == 0.0 || slope >= 1e-12 * gnorm * snorm)
        {
            return step;
        }
    }
    // Spectral Greenstadt regularization: flip/floor negative or tiny eigenvalues of neg_h.
    let (evals, evecs) = sym_eigen(&d.neg_h, p);
    let max_abs = evals
        .iter()
        .map(|e| e.abs())
        .fold(0.0f64, f64::max)
        .max(1.0);
    let floor = 1e-6 * max_abs;
    let mut step = vec![0.0; p];
    for k in 0..p {
        let lam = evals[k].abs().max(floor);
        let proj: f64 = (0..p).map(|i| evecs[i * p + k] * d.grad[i]).sum();
        let coeff = proj / lam;
        for i in 0..p {
            step[i] += coeff * evecs[i * p + k];
        }
    }
    // Cap absurd step norm so we don't jump straight to overflow.
    let max_step = step.iter().map(|s| s.abs()).fold(0.0f64, f64::max);
    if max_step > 5.0 {
        let s = 5.0 / max_step;
        for v in &mut step {
            *v *= s;
        }
    }
    step
}

// ---------------------------------------------------------------------------------------------
// Multi-equation parsing & FittedDesignSpec composition helpers
// ---------------------------------------------------------------------------------------------

/// One parenthesized or bare equation parsed from `biprobit`, `sureg`, or `reg3`:
/// `([eqname:] depvar [=] [indepvars] [, noconstant offset(var)])`.
#[derive(Debug, Clone)]
pub(crate) struct ParsedParenEq {
    pub eq_name: String,
    pub has_explicit_name: bool,
    pub depvar: String,
    pub rhs_raw: String,
    pub noconstant: bool,
    pub offset_var: Option<String>,
}

/// Partition a `sureg` / `reg3` command body (`main_raw`) into ordered equation chunks
/// `(is_paren, text)` plus the trailing `[if] [in] [weight]` clause substring.
///
/// Supports pure parenthesized equations `(eq1) (eq2)`, pure bare equations (`y1 y2 = x1 x2`,
/// `y1 x1 x2`, `eq1: y1 = x1`), and mixed bare + parenthesized equations (`y1 x1 (y2 x2)`,
/// `(y1 x1) (y2 x2) y3`), while keeping factor/TS variable parentheses (`c.(x1 x2)`, `L(1/2).x`)
/// inside their bare equation and parenthesized `if (...)` expressions inside `clause_tail`.
pub(crate) fn extract_system_eq_chunks(
    main_raw: &str,
    allow_attached_if: bool,
) -> Result<(Vec<(bool, String)>, String), SessionError> {
    let stripped = crate::estimation::sample::strip_empty_weight_clauses(main_raw);
    let src = stripped.as_deref().unwrap_or(main_raw);
    let bytes = src.as_bytes();

    // 1. Find the start of any top-level `if`, `in`, or `[weight]` clause.
    let mut clause_pos = bytes.len();
    let mut depth = 0usize;
    let mut in_q = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_q = !in_q;
            i += 1;
            continue;
        }
        if !in_q {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth = depth.saturating_sub(1);
            } else if depth == 0 {
                let before_ok =
                    i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b')';
                if before_ok && bytes[i..].starts_with(b"if") {
                    let next_byte = bytes.get(i + 2).copied();
                    let next_ws_or_end = next_byte.is_none_or(|b| b.is_ascii_whitespace());
                    let next_attached = next_byte
                        .is_some_and(|b| matches!(b, b'(' | b'[' | b'"' | b'`' | b'!' | b'-'));
                    if next_ws_or_end {
                        clause_pos = i;
                        break;
                    }
                    if next_attached {
                        if allow_attached_if {
                            clause_pos = i;
                            break;
                        }
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid '{}'", src[i..].trim()),
                        ));
                    }
                    if next_byte == Some(b'+') {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid '{}'", src[i..].trim()),
                        ));
                    }
                }
                if before_ok
                    && bytes[i..].starts_with(b"in")
                    && (i + 2 == bytes.len() || bytes[i + 2].is_ascii_whitespace())
                {
                    clause_pos = i;
                    break;
                }
                if b == b'[' {
                    let is_wt = before_ok || {
                        let mut j = i + 1;
                        let mut bdepth = 1usize;
                        let mut bq = false;
                        while j < bytes.len() && bdepth > 0 {
                            match bytes[j] {
                                b'"' => bq = !bq,
                                b'[' if !bq => bdepth += 1,
                                b']' if !bq => bdepth -= 1,
                                _ => {}
                            }
                            j += 1;
                        }
                        bdepth == 0 && src[i + 1..j - 1].contains('=')
                    };
                    if is_wt {
                        clause_pos = i;
                        break;
                    }
                }
            }
        }
        i += 1;
    }

    let eq_prefix = src[..clause_pos].trim();
    let clause_tail = src[clause_pos..].trim().to_string();

    // 2. Partition `eq_prefix` into ordered `(is_paren, text)` chunks.
    let pbytes = eq_prefix.as_bytes();
    let mut chunks = Vec::new();
    let mut bare_start = 0usize;
    let mut pdepth = 0usize;
    let mut pin_q = false;
    let mut k = 0usize;
    while k < pbytes.len() {
        let b = pbytes[k];
        if b == b'"' {
            pin_q = !pin_q;
            k += 1;
            continue;
        }
        if !pin_q {
            if b == b'(' && pdepth == 0 {
                let starts_eq =
                    k == 0 || pbytes[k - 1].is_ascii_whitespace() || pbytes[k - 1] == b')';
                if starts_eq {
                    let bare = eq_prefix[bare_start..k].trim();
                    if !bare.is_empty() {
                        chunks.push((false, bare.to_string()));
                    }
                    let open = k;
                    let mut gd = 1usize;
                    let mut gq = false;
                    k += 1;
                    while k < pbytes.len() && gd > 0 {
                        match pbytes[k] {
                            b'"' => gq = !gq,
                            b'(' if !gq => gd += 1,
                            b')' if !gq => gd -= 1,
                            _ => {}
                        }
                        k += 1;
                    }
                    if gd != 0 {
                        return Err(SessionError::runtime(132, "too few ')' or ']'"));
                    }
                    chunks.push((true, eq_prefix[open + 1..k - 1].trim().to_string()));
                    bare_start = k;
                    continue;
                }
                pdepth += 1;
            } else if b == b'(' {
                pdepth += 1;
            } else if b == b')' {
                if pdepth == 0 {
                    return Err(SessionError::runtime(
                        198,
                        "unexpected ')' in equation list",
                    ));
                }
                pdepth -= 1;
            }
        }
        k += 1;
    }
    if pdepth != 0 {
        return Err(SessionError::runtime(132, "too few ')' or ']'"));
    }
    let trailing_bare = eq_prefix[bare_start..].trim();
    if !trailing_bare.is_empty() {
        chunks.push((false, trailing_bare.to_string()));
    }

    Ok((chunks, clause_tail))
}

/// Extract leading parenthesized `(...)` blocks from a command's main text, returning
/// `(equations_inner_texts, trailing_rest)` where `trailing_rest` contains `[if] [in] [weight]`.
pub(crate) fn extract_paren_groups(main_raw: &str) -> Result<(Vec<String>, String), SessionError> {
    let bytes = main_raw.as_bytes();
    let mut i = 0usize;
    let mut groups = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'(' {
            break;
        }
        let start = i + 1;
        let mut depth = 1usize;
        let mut in_q = false;
        i += 1;
        while i < bytes.len() && depth > 0 {
            match bytes[i] {
                b'"' => in_q = !in_q,
                b'(' if !in_q => depth += 1,
                b')' if !in_q => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        if depth != 0 {
            return Err(SessionError::syntax("unmatched '(' in equation list"));
        }
        groups.push(main_raw[start..i - 1].trim().to_string());
    }
    Ok((groups, main_raw[i..].trim().to_string()))
}

/// Split the first `k` whitespace-delimited tokens from `s`, collapsing arbitrary runs of
/// whitespace, and return `(tokens, remaining_tail)`.
pub(crate) fn split_leading_tokens(s: &str, k: usize) -> (Vec<&str>, &str) {
    let mut tokens = Vec::with_capacity(k);
    let mut rest = s.trim_start();
    for _ in 0..k {
        if rest.is_empty() {
            break;
        }
        match rest.find(char::is_whitespace) {
            Some(pos) => {
                tokens.push(&rest[..pos]);
                rest = rest[pos..].trim_start();
            }
            None => {
                tokens.push(rest);
                rest = "";
            }
        }
    }
    (tokens, rest.trim())
}

/// Parse one equation body `[eqname:] depvar(s) [=] [indepvars] [, noconstant offset(var)]`
/// expanding multiple dependent variables before `=` (e.g. `(y1 y2 = x1 x2)`) into separate
/// `ParsedParenEq` entries.
pub(crate) fn parse_paren_eqs(
    session: &StataSession,
    raw: &str,
) -> Result<Vec<ParsedParenEq>, SessionError> {
    let (body, opts_raw) = crate::commands::split_options(raw);
    let mut noconstant = false;
    let mut offset_var = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if crate::estimation::ml_common::abbrev(&lower, "noconstant", 3) && opt.arg.is_none() {
            noconstant = true;
        } else if crate::estimation::ml_common::abbrev(&lower, "offset", 3) {
            let v = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("offset() requires a variable"))?;
            offset_var = Some(v.to_string());
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed in equation specification",
                opt.name
            )));
        }
    }

    let trimmed = body.trim();
    let (explicit_eq, rest) = if let Some(colon) = trimmed.find(':') {
        let lhs = trimmed[..colon].trim();
        // Ensure the colon is not part of something else; Stata eqname is a single identifier.
        if !lhs.is_empty() && !lhs.contains(char::is_whitespace) && !lhs.contains('=') {
            (Some(lhs.to_string()), trimmed[colon + 1..].trim())
        } else {
            (None, trimmed)
        }
    } else {
        (None, trimmed)
    };

    let (dep_raw, rhs_raw) = if let Some(eq_pos) = rest.find('=') {
        (rest[..eq_pos].trim(), rest[eq_pos + 1..].trim())
    } else {
        let (toks, tail) = split_leading_tokens(rest, 1);
        let d = toks.first().copied().unwrap_or("");
        (d, tail)
    };
    if dep_raw.is_empty() {
        return Err(SessionError::runtime(100, "varlist required in equation"));
    }

    let depvars: Vec<String> = {
        let expanded =
            crate::estimation::factor::expand_plain_wildcards(session.dataset(), dep_raw)?;
        let list: Vec<String> = expanded
            .split_whitespace()
            .map(|tok| resolve_single_var(session, tok))
            .collect();
        if list.is_empty() {
            return Err(SessionError::runtime(100, "varlist required in equation"));
        }
        list
    };

    if depvars.len() > 1 && explicit_eq.is_some() {
        return Err(SessionError::runtime(
            198,
            "equation name not allowed with multiple dependent variables",
        ));
    }

    let has_explicit_name = explicit_eq.is_some();
    Ok(depvars
        .into_iter()
        .map(|depvar| {
            let eq_name = explicit_eq
                .clone()
                .unwrap_or_else(|| depvar.replace('.', "_"));
            ParsedParenEq {
                eq_name,
                has_explicit_name,
                depvar,
                rhs_raw: rhs_raw.to_string(),
                noconstant,
                offset_var: offset_var.clone(),
            }
        })
        .collect())
}

/// Parse one single-depvar equation body `[eqname:] depvar [=] [indepvars] [, noconstant offset(var)]`.
pub(crate) fn parse_single_paren_eq(
    session: &StataSession,
    raw: &str,
) -> Result<ParsedParenEq, SessionError> {
    let mut eqs = parse_paren_eqs(session, raw)?;
    if eqs.len() != 1 {
        return Err(SessionError::runtime(
            103,
            "too many dependent variables in equation",
        ));
    }
    Ok(eqs.remove(0))
}

/// Resolve an unambiguous variable abbreviation against the session dataset, keeping TS names.
pub(crate) fn resolve_single_var(session: &StataSession, raw: &str) -> String {
    let canon = crate::dataset::ts_ops::canonical_term(raw.trim());
    if crate::dataset::ts_ops::is_ts_column_name(&canon) {
        return canon;
    }
    crate::commands::resolve_varlist(session.dataset(), &canon, false)
        .ok()
        .and_then(|v| v.into_iter().next())
        .unwrap_or(canon)
}

/// Build an auxiliary scalar parameter column spec (e.g. `("/", "lnalpha")`, `("/", "athrho")`,
/// `("/", "var(e.y)")`, `("/mills", "lambda")`, `("lnsigma", "_cons")`) so `design.columns`
/// stays aligned 1-to-1 with `est.stripes` and `est.b`.
#[must_use]
pub(crate) fn aux_column_spec(eq: &str, term: &str) -> FittedColumnSpec {
    FittedColumnSpec {
        stripe: (eq.to_string(), term.to_string()),
        components: vec![FittedComponent::Constant],
        is_base: false,
        is_empty: false,
        is_duplicate: false,
        is_omitted: false,
        drops_predicted_obs: false,
        perfect_pred_kept_value: 0.0,
    }
}

/// Build a single continuous variable column spec tagged with `(eq, term)`.
#[must_use]
pub(crate) fn continuous_column_spec(eq: &str, term: &str, var: &str) -> FittedColumnSpec {
    FittedColumnSpec {
        stripe: (eq.to_string(), term.to_string()),
        components: vec![FittedComponent::Continuous {
            var: var.to_string(),
            omitted_tag: false,
        }],
        is_base: false,
        is_empty: false,
        is_duplicate: false,
        is_omitted: false,
        drops_predicted_obs: false,
        perfect_pred_kept_value: 0.0,
    }
}

/// Build a single-level factor indicator column spec (e.g. `1.treat` in `etregress` ML).
#[must_use]
pub(crate) fn single_level_column_spec(
    eq: &str,
    term: &str,
    var: &str,
    level: i64,
) -> FittedColumnSpec {
    FittedColumnSpec {
        stripe: (eq.to_string(), term.to_string()),
        components: vec![FittedComponent::FactorLevel {
            var: var.to_string(),
            level,
            tag: LevelTag::Normal,
        }],
        is_base: false,
        is_empty: false,
        is_duplicate: false,
        is_omitted: false,
        drops_predicted_obs: false,
        perfect_pred_kept_value: 0.0,
    }
}

/// Concatenate multiple equation [`ExpandedDesignMatrix`] specs + optional auxiliary columns into
/// a unified [`FittedDesignSpec`] aligned 1-to-1 with `e(b)`.
#[must_use]
pub(crate) fn combine_designs(
    primary_eq: &str,
    eq_designs: &[&FittedDesignSpec],
    extra_cols: Vec<FittedColumnSpec>,
) -> FittedDesignSpec {
    let mut columns = Vec::new();
    let mut factor_levels = std::collections::BTreeMap::new();
    let include_constant = eq_designs.first().is_some_and(|d| d.include_constant);
    for d in eq_designs {
        columns.extend(d.columns.iter().cloned());
        for (k, v) in &d.factor_levels {
            factor_levels.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    columns.extend(extra_cols);
    FittedDesignSpec {
        equation: primary_eq.to_string(),
        columns,
        factor_levels,
        include_constant,
        aliases: None,
        alias_snapshot: None,
    }
}

/// Extract a sub-design and corresponding parameter indices for a single named equation from a
/// combined [`FittedDesignSpec`].
#[must_use]
pub(crate) fn equation_subdesign(
    design: &FittedDesignSpec,
    eq_name: &str,
) -> (FittedDesignSpec, Vec<usize>) {
    let mut cols = Vec::new();
    let mut indices = Vec::new();
    for (idx, col) in design.columns.iter().enumerate() {
        if col.stripe.0 == eq_name {
            cols.push(col.clone());
            indices.push(idx);
        }
    }
    let sub = FittedDesignSpec {
        equation: eq_name.to_string(),
        columns: cols,
        factor_levels: design.factor_levels.clone(),
        include_constant: design.include_constant,
        aliases: None,
        alias_snapshot: None,
    };
    (sub, indices)
}

/// Evaluate `x_i' b_eq` for equation `eq_name` on row `row`. For a loop over rows there is
/// [`crate::estimation::xb_rows::EquationRows`].
pub(crate) fn eval_equation_xb(
    design: &FittedDesignSpec,
    b: &[f64],
    eq_name: &str,
    session: &StataSession,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    equation_xb(design, b, eq_name, session.dataset(), row)
}

/// [`eval_equation_xb`] with the data alone.
pub(crate) fn equation_xb(
    design: &FittedDesignSpec,
    b: &[f64],
    eq_name: &str,
    dataset: &StataDataset,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let mut xb = 0.0;
    let add = |column: usize, x: f64| xb += x * b[column];
    if let Some(found) = design.for_each_equation_value(dataset, row, eq_name, add)? {
        return Ok(found.then_some(xb));
    }
    let (sub, idx) = equation_subdesign(design, eq_name);
    let b_sub: Vec<f64> = idx.iter().map(|&i| b[i]).collect();
    sub.evaluate_xb(dataset, row, &b_sub, UnseenLevelPolicy::Zero)
}

/// The columns of equation `eq_name` with their values on row `row`, omitted ones as 0. False when
/// the row evaluates to missing.
pub(crate) fn equation_values(
    design: &FittedDesignSpec,
    eq_name: &str,
    dataset: &StataDataset,
    row: usize,
    values: &mut Vec<(usize, f64)>,
) -> Result<bool, SessionError> {
    values.clear();
    let push = |column: usize, x: f64| values.push((column, x));
    if let Some(found) = design.for_each_equation_value(dataset, row, eq_name, push)? {
        return Ok(found);
    }
    let (sub, idx) = equation_subdesign(design, eq_name);
    // Omitted columns are 0.
    let Some(x) = sub.evaluate_row(dataset, row, UnseenLevelPolicy::Zero)? else {
        return Ok(false);
    };
    values.clear();
    values.extend(idx.into_iter().zip(x));
    Ok(true)
}

/// Evaluate `sqrt(x_i' V_{eq,eq} x_i)` for equation `eq_name` on row `row`.
pub(crate) fn eval_equation_stdp(
    design: &FittedDesignSpec,
    v: &[f64],
    k_total: usize,
    eq_name: &str,
    session: &StataSession,
    row: usize,
) -> Result<Option<f64>, SessionError> {
    let mut x = Vec::new();
    if !equation_values(design, eq_name, session.dataset(), row, &mut x)? {
        return Ok(None);
    }
    x.retain(|&(_, x)| x != 0.0);
    let mut q = 0.0f64;
    for &(a, xa) in &x {
        for &(b, xb) in &x {
            q += xa * v[a * k_total + b] * xb;
        }
    }
    Ok((q.is_finite() && q >= 0.0).then(|| q.sqrt()))
}

/// Fast OLS `beta = (X' W X)^{-1} X' W y` via `invert_sym`, returning `None` if singular.
#[must_use]
pub(crate) fn weighted_ols(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    n: usize,
    p: usize,
) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    let xtx = crate::estimation::ml_common::cross(x, x, w, n, p, p);
    let xty = crate::estimation::ml_common::cross_vec(x, y, w, n, p);
    Some(InverseInformation::of(&xtx, p)?.times(&xty))
}

/// Centering and RMS-scaling transform for an `n x px` active design matrix `X` so numerical
/// optimizers, finite-difference Hessians, and matrix inversions remain scale-invariant across
/// covariates such as `year = 1995..2002` or `x1k = 1000 * x1`.
///
/// With an intercept in the last column (`has_const == true`), non-constant columns are mapped
/// to `x_std[i, j] = (x_orig[i, j] - mean[j]) / scale[j]`, so `X_std = X_orig * T` where `T`
/// has `T[j, j] = 1 / scale[j]` and `T[px-1, j] = -mean[j] / scale[j]`. Without an intercept,
/// columns are RMS-scaled (`mean[j] = 0`).
#[derive(Debug, Clone)]
pub(crate) struct DesignScale {
    pub(crate) px: usize,
    pub(crate) has_const: bool,
    pub(crate) mean: Vec<f64>,
    pub(crate) scale: Vec<f64>,
}

impl DesignScale {
    /// Fit scaling factors on row-major `x_orig` (`n x px`) with weights `w` and return
    /// `(DesignScale, x_std)`.
    #[must_use]
    pub(crate) fn fit(
        x_orig: &[f64],
        w: &[f64],
        n: usize,
        px: usize,
        has_const: bool,
    ) -> (Self, Vec<f64>) {
        if px == 0 || n == 0 {
            return (
                Self {
                    px,
                    has_const,
                    mean: vec![0.0; px],
                    scale: vec![1.0; px],
                },
                x_orig.to_vec(),
            );
        }
        let w_sum: f64 = w.iter().copied().sum::<f64>().max(1e-30);
        // The columns go through the rows side by side, each with sums of its own.
        let rows = || x_orig[..n * px].chunks_exact(px).zip(&w[..n]);
        let mut mean = vec![0.0; px];
        if has_const {
            for (x, w) in rows() {
                for (sum, x) in mean.iter_mut().zip(x) {
                    *sum += w * x;
                }
            }
            mean.iter_mut().for_each(|sum| *sum /= w_sum);
        }
        let mut scale = vec![0.0; px];
        for (x, w) in rows() {
            for ((sum, x), mean) in scale.iter_mut().zip(x).zip(&mean) {
                let d = x - mean;
                *sum += w * d * d;
            }
        }
        for (j, (mean, scale)) in mean.iter_mut().zip(&mut scale).enumerate() {
            let s = (*scale / w_sum).sqrt();
            if s.is_finite() && s > 1e-12 && !(has_const && j == px - 1) {
                *scale = s;
            } else {
                (*mean, *scale) = (0.0, 1.0);
            }
        }
        let mut x_std = Vec::with_capacity(n * px);
        for (x, _) in rows() {
            let x = x.iter().zip(&mean).zip(&scale);
            x_std.extend(x.map(|((x, mean), scale)| (x - mean) / scale));
        }
        (
            Self {
                px,
                has_const,
                mean,
                scale,
            },
            x_std,
        )
    }

    /// `sum_j ln(scale[j])` — the exact REML log-likelihood adjustment
    /// `ll_reml(X_orig) = ll_reml(X_std) - log_det_scale()`.
    #[must_use]
    pub(crate) fn log_det_scale(&self) -> f64 {
        self.scale.iter().map(|s| s.ln()).sum()
    }

    /// Map standardized fixed coefficients `b_std` back to original scale `b_orig = T * b_std`.
    #[must_use]
    pub(crate) fn beta_to_orig(&self, b_std: &[f64]) -> Vec<f64> {
        let mut b_orig = vec![0.0; self.px];
        let mut cons_adj = 0.0;
        for j in 0..self.px {
            if self.has_const && j == self.px - 1 {
                continue;
            }
            let bj = b_std[j] / self.scale[j];
            b_orig[j] = bj;
            cons_adj += self.mean[j] * bj;
        }
        if self.has_const && self.px > 0 {
            b_orig[self.px - 1] = b_std[self.px - 1] - cons_adj;
        }
        b_orig
    }

    /// Transform a `p_total x p_total` covariance matrix whose leading `px x px` block is in
    /// standardized `X` coordinates back to original coordinates: `V_orig = T_full * V_std * T_full'`.
    #[must_use]
    pub(crate) fn unscale_vce(&self, v_std: &[f64], p_total: usize) -> Vec<f64> {
        if self.px == 0 || p_total == 0 {
            return v_std.to_vec();
        }
        let mut t_full = vec![0.0; p_total * p_total];
        for i in 0..p_total {
            t_full[i * p_total + i] = 1.0;
        }
        for j in 0..self.px {
            if self.has_const && j == self.px - 1 {
                continue;
            }
            t_full[j * p_total + j] = 1.0 / self.scale[j];
            if self.has_const {
                t_full[(self.px - 1) * p_total + j] = -self.mean[j] / self.scale[j];
            }
        }
        let tv = matmul(&t_full, v_std, p_total, p_total, p_total);
        let mut v_orig = vec![0.0; p_total * p_total];
        for r in 0..p_total {
            for c in r..p_total {
                let mut acc = 0.0;
                for k in 0..p_total {
                    acc += tv[r * p_total + k] * t_full[c * p_total + k];
                }
                v_orig[r * p_total + c] = acc;
                v_orig[c * p_total + r] = acc;
            }
        }
        symmetrize(&mut v_orig, p_total);
        v_orig
    }
}

/// Takes the part along `q` out of each of `cols` and returns how much of it there was.
fn take_out<const K: usize>(
    w: &[f64],
    w_sum: f64,
    q: &[f64],
    mut cols: [&mut [f64]; K],
) -> [f64; K] {
    let n = q.len();
    let w = &w[..n];
    let mut dots = [0.0; K];
    for i in 0..n {
        let wq = w[i] * q[i];
        for (dot, col) in dots.iter_mut().zip(&cols) {
            *dot += wq * col[i];
        }
    }
    let dots = dots.map(|dot| dot / w_sum);
    for (dot, col) in dots.iter().zip(&mut cols) {
        for (v, q) in col.iter_mut().zip(q) {
            *v -= dot * q;
        }
    }
    dots
}

/// Full weighted QR design orthogonalizer for `me*` models (`X_orig = Q R + 1 * cut_mean'`),
/// reducing the fixed-effect design condition number to `1.0` even under raw-year interactions
/// (`i.treat##c.year`, `c.year##c.year`) so finite-difference Hessians stay full-precision.
pub(crate) struct QrDesignScale {
    pub(crate) px: usize,
    pub(crate) r_inv: Vec<f64>,
    pub(crate) cut_mean: Vec<f64>,
}

impl QrDesignScale {
    /// Fit a 2-pass reorthogonalized weighted Gram-Schmidt factorization `Q` (`n x px`) such that
    /// `Q' W Q = W_sum * I_px` (and `Q' W 1 = 0` for non-constant / ordered columns).
    #[must_use]
    pub(crate) fn fit(
        x_orig: &[f64],
        w: &[f64],
        n: usize,
        px: usize,
        has_const: bool,
        implicit_const: bool,
    ) -> (Self, Vec<f64>) {
        if px == 0 || n == 0 {
            return (
                Self {
                    px,
                    r_inv: (0..px * px)
                        .map(|idx| if idx / px == idx % px { 1.0 } else { 0.0 })
                        .collect(),
                    cut_mean: vec![0.0; px],
                },
                x_orig.to_vec(),
            );
        }
        let w_sum: f64 = w.iter().copied().sum::<f64>().max(1e-30);
        let c_slot = if has_const { px - 1 } else { px };
        let mut r_mat = vec![0.0; px * px];
        let mut cut_mean = vec![0.0; px];
        if has_const {
            r_mat[c_slot * px + c_slot] = 1.0;
        }

        // One column after the other, since the loops below go down the columns.
        let mut cols = vec![0.0; n * px];
        for (row, x) in x_orig.chunks_exact(px).enumerate().take(n) {
            for (j, &x) in x[..c_slot].iter().enumerate() {
                cols[j * n + row] = x;
            }
        }
        if has_const {
            cols[c_slot * n..].fill(1.0);
        }

        // Two-pass modified Gram-Schmidt against constant (explicit or implicit) & `Q[:, 0..j]`. Each
        // column takes the first pass as soon as the column to its left is finished, together with
        // all others on the right: these sums do not wait for each other.
        let mut center = |j: usize, col: &mut [f64], r_mat: &mut [f64]| {
            if has_const || implicit_const {
                let mut m_acc = 0.0;
                for (w, v) in w.iter().zip(&*col) {
                    m_acc += w * v;
                }
                let mu = m_acc / w_sum;
                if has_const {
                    r_mat[c_slot * px + j] += mu;
                } else {
                    cut_mean[j] += mu;
                }
                col.iter_mut().for_each(|v| *v -= mu);
            }
        };
        for (j, col) in cols.chunks_exact_mut(n).take(c_slot).enumerate() {
            center(j, col, &mut r_mat);
        }
        for j in 0..c_slot {
            let (left, right) = cols.split_at_mut(j * n);
            let (col, right) = right.split_at_mut(n);
            center(j, col, &mut r_mat);
            for (k, q) in left.chunks_exact(n).enumerate() {
                let [dot] = take_out(w, w_sum, q, [&mut *col]);
                r_mat[k * px + j] += dot;
            }
            let mut ss = 0.0;
            for (w, v) in w.iter().zip(&*col) {
                ss += w * v * v;
            }
            let s = (ss / w_sum).sqrt();
            if s.is_finite() && s > 1e-14 {
                r_mat[j * px + j] = s;
                let inv_s = 1.0 / s;
                col.iter_mut().for_each(|v| *v *= inv_s);
            } else {
                r_mat[j * px + j] = 1.0;
                col.fill(0.0);
            }
            let dots = &mut r_mat[j * px..][j + 1..c_slot];
            let (dots, last_dots) = dots.as_chunks_mut::<8>();
            let mut right = right.chunks_exact_mut(n);
            for dots in dots {
                let cols = [(); 8].map(|()| right.next().expect("one for each number"));
                let found = take_out(w, w_sum, col, cols);
                dots.iter_mut().zip(found).for_each(|(r, dot)| *r += dot);
            }
            for (r, other) in last_dots.iter_mut().zip(right) {
                let [dot] = take_out(w, w_sum, col, [other]);
                *r += dot;
            }
        }
        let mut q_mat = vec![0.0; n * px];
        for (rows, out) in q_mat.chunks_mut(64 * px).enumerate() {
            for (j, col) in cols.chunks_exact(n).enumerate() {
                let col = &col[64 * rows..];
                for (out, v) in out[j..].iter_mut().step_by(px).zip(col) {
                    *out = *v;
                }
            }
        }
        drop(cols);

        // Exact closed-form inverse `R^{-1}` of the block-triangular factor `R`:
        // top-left `c_slot x c_slot` is upper-triangular; if `has_const`, last row holds means
        // and last column is `e_{c_slot}`.
        let mut r_inv = vec![0.0; px * px];
        for col_rhs in 0..px {
            let mut y = vec![0.0; px];
            for r in (0..c_slot).rev() {
                let mut rhs = if r == col_rhs { 1.0 } else { 0.0 };
                for k in (r + 1)..c_slot {
                    rhs -= r_mat[r * px + k] * y[k];
                }
                y[r] = rhs / r_mat[r * px + r];
            }
            if has_const {
                let mut rhs = if c_slot == col_rhs { 1.0 } else { 0.0 };
                for k in 0..c_slot {
                    rhs -= r_mat[c_slot * px + k] * y[k];
                }
                y[c_slot] = rhs;
            }
            for r in 0..px {
                r_inv[r * px + col_rhs] = y[r];
            }
        }

        (
            Self {
                px,
                r_inv,
                cut_mean,
            },
            q_mat,
        )
    }

    /// Map orthogonal-design coefficients `b_q` back to original `X` coordinates `R^{-1} b_q`.
    #[must_use]
    pub(crate) fn beta_to_orig(&self, b_q: &[f64]) -> Vec<f64> {
        if self.px == 0 {
            return Vec::new();
        }
        mat_vec(&self.r_inv, b_q, self.px)
    }

    /// Exact ordered cutpoint shift `sum_j cut_mean[j] * b_orig[j]`.
    #[must_use]
    pub(crate) fn cut_shift_from_orig(&self, b_orig: &[f64]) -> f64 {
        (0..self.px).map(|j| self.cut_mean[j] * b_orig[j]).sum()
    }

    /// Transform a `p_total x p_total` covariance matrix from orthogonal `Q` coordinates back to
    /// original `(X, cuts)` coordinates via `V_orig = T V_q T'`.
    #[must_use]
    pub(crate) fn unscale_vce(&self, v_q: &[f64], p_total: usize, n_cuts: usize) -> Vec<f64> {
        if self.px == 0 || p_total == 0 {
            return v_q.to_vec();
        }
        let px = self.px;
        let mut t_full = vec![0.0; p_total * p_total];
        for i in 0..p_total {
            t_full[i * p_total + i] = 1.0;
        }
        for r in 0..px {
            for c in 0..px {
                t_full[r * p_total + c] = self.r_inv[r * px + c];
            }
        }
        if n_cuts > 0 {
            let mut m_rinv = vec![0.0; px];
            for (j, slot) in m_rinv.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (k, &mk) in self.cut_mean.iter().enumerate() {
                    acc += mk * self.r_inv[k * px + j];
                }
                *slot = acc;
            }
            for c in 0..n_cuts {
                let row = px + c;
                if row < p_total {
                    t_full[row * p_total..row * p_total + px].copy_from_slice(&m_rinv);
                }
            }
        }
        let tv = matmul(&t_full, v_q, p_total, p_total, p_total);
        let mut v_orig = vec![0.0; p_total * p_total];
        for r in 0..p_total {
            for c in r..p_total {
                let mut acc = 0.0;
                for k in 0..p_total {
                    acc += tv[r * p_total + k] * t_full[c * p_total + k];
                }
                v_orig[r * p_total + c] = acc;
                v_orig[c * p_total + r] = acc;
            }
        }
        symmetrize(&mut v_orig, p_total);
        v_orig
    }
}

/// Screen a binary outcome `y` (`0.0` vs nonzero) and expanded design matrix `exp` for perfect
/// predictors and complete separation, mutating `exp` (marking omitted/perfect-predictor columns)
/// and `rows` (retaining only non-perfectly-predicted row indices).
///
/// - Preserves rare but non-separating binary dummies (where both levels contain both `0` and `1`
///   outcomes).
/// - Drops perfectly predicted rows for binary indicators and marks the column omitted (`o.`).
/// - Returns `r(2000)` when the outcome does not vary or a predictor completely separates `0`
///   from `1`.
pub(crate) fn screen_binary_separation(
    dataset: &StataDataset,
    sample_kept_rows: &[usize],
    y: &[f64],
    exp: &mut ExpandedDesignMatrix,
    rows: &mut Vec<usize>,
) -> Result<usize, SessionError> {
    // Build explicit indicator/value vectors for factor base-level columns (`1b.g`, etc.) whose
    // `full_columns` entries are zero in `ExpandedDesignMatrix`, so perfectly predicted base
    // levels drop their rows identically to Stata `melogit` / `xtlogit` / `xtprobit`.
    let n_init = sample_kept_rows.len();
    let mut base_cols: HashMap<usize, Vec<f64>> = HashMap::new();
    for (j, c) in exp.spec.columns.iter().enumerate() {
        if !c.is_base || c.is_empty || c.is_duplicate {
            continue;
        }
        if c.components.is_empty() || matches!(c.components.as_slice(), [FittedComponent::Constant])
        {
            continue;
        }
        let mut vals = Vec::with_capacity(n_init);
        for &orig_row in sample_kept_rows {
            let mut prod = 1.0_f64;
            let mut ok = true;
            for comp in &c.components {
                match comp {
                    FittedComponent::FactorLevel { var, level, .. } => {
                        let matched = dataset
                            .variable(var)
                            .and_then(|v| v.data().get_num(orig_row))
                            .is_some_and(|n| {
                                matches!(n, StataNum::Finite(f) if (f - (*level as f64)).abs() == 0.0)
                            });
                        if !matched {
                            prod = 0.0;
                            break;
                        }
                    }
                    FittedComponent::Continuous { var, .. } => {
                        if let Some(StataNum::Finite(f)) = dataset
                            .variable(var)
                            .and_then(|v| v.data().get_num(orig_row))
                        {
                            prod *= f;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    FittedComponent::Constant => {}
                }
            }
            vals.push(if ok { prod } else { 0.0 });
        }
        base_cols.insert(j, vals);
    }

    let mut dropped_screen_cols: HashSet<usize> = HashSet::new();
    let mut total_dropped = 0usize;
    loop {
        let mut n_pos = 0usize;
        let mut n_neg = 0usize;
        for &r in rows.iter() {
            if y[r] != 0.0 {
                n_pos += 1;
            } else {
                n_neg += 1;
            }
        }
        if rows.is_empty() || n_pos == 0 || n_neg == 0 {
            return Err(SessionError::runtime(
                2000,
                "outcome does not vary; remember: 0 = negative outcome, all other nonmissing values = positive outcome",
            ));
        }
        let mut changed = false;
        let n_cols = exp.spec.columns.len();
        for j in 0..n_cols {
            if dropped_screen_cols.contains(&j) {
                continue;
            }
            let col_spec = &exp.spec.columns[j];
            if col_spec.is_empty
                || col_spec.is_duplicate
                || (col_spec.is_omitted && !col_spec.is_base)
                || matches!(col_spec.components.as_slice(), [FittedComponent::Constant])
            {
                continue;
            }
            let is_base = col_spec.is_base;
            let col: &[f64] = if is_base {
                let Some(v) = base_cols.get(&j) else {
                    continue;
                };
                v.as_slice()
            } else {
                exp.full_columns[j].as_slice()
            };
            let mut distinct: Vec<(f64, usize, usize)> = Vec::new();
            let mut more_than_two = false;
            let mut min_y0 = f64::INFINITY;
            let mut max_y0 = f64::NEG_INFINITY;
            let mut min_y1 = f64::INFINITY;
            let mut max_y1 = f64::NEG_INFINITY;
            for &r in rows.iter() {
                let x = col[r];
                let pos = y[r] != 0.0;
                if pos {
                    if x < min_y1 {
                        min_y1 = x;
                    }
                    if x > max_y1 {
                        max_y1 = x;
                    }
                } else {
                    if x < min_y0 {
                        min_y0 = x;
                    }
                    if x > max_y0 {
                        max_y0 = x;
                    }
                }
                if !more_than_two {
                    if let Some(entry) = distinct.iter_mut().find(|e| (e.0 - x).abs() <= 1e-12) {
                        if pos {
                            entry.2 += 1;
                        } else {
                            entry.1 += 1;
                        }
                    } else if distinct.len() < 2 {
                        distinct.push((x, usize::from(!pos), usize::from(pos)));
                    } else {
                        more_than_two = true;
                    }
                }
            }
            if !more_than_two && distinct.len() <= 1 {
                if !is_base {
                    exp.spec.mark_collinear_omitted(j);
                }
                dropped_screen_cols.insert(j);
                changed = true;
                continue;
            }
            if !more_than_two && distinct.len() == 2 {
                let (v0, n00, n01) = distinct[0];
                let (v1, n10, n11) = distinct[1];
                let sep0 = (n00 == 0 && n01 > 0) || (n01 == 0 && n00 > 0);
                let sep1 = (n10 == 0 && n11 > 0) || (n11 == 0 && n10 > 0);
                if sep0 && sep1 {
                    return Err(SessionError::runtime(
                        2000,
                        "outcome does not vary; complete separation detected",
                    ));
                }
                if sep0 || sep1 {
                    let drop_val = if sep0 { v0 } else { v1 };
                    let before = rows.len();
                    rows.retain(|&r| (col[r] - drop_val).abs() > 1e-12);
                    total_dropped += before.saturating_sub(rows.len());
                    if !is_base {
                        exp.spec.mark_collinear_omitted(j);
                    }
                    dropped_screen_cols.insert(j);
                    changed = true;
                    break;
                }
            } else if max_y0 < min_y1 || max_y1 < min_y0 {
                return Err(SessionError::runtime(
                    2000,
                    "outcome does not vary; complete separation detected",
                ));
            }
        }
        if !changed {
            break;
        }
    }
    Ok(total_dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn design_scale_has_the_bits_of_one_column_after_the_other() {
        let (n, px) = (211, 7);
        let x: Vec<f64> = (0..n * px)
            .map(|at| {
                let (i, j) = (at / px, at % px);
                match j {
                    0 => ((i * 7919) as f64).sin(),
                    1 => 1e8 + ((i * 31) as f64).cos(),
                    2 => 0.1,
                    3 => f64::from(u8::from(i % 50 == 3)),
                    4 => 1e-14 * ((i * 17) as f64).sin(),
                    5 => 1e200 * ((i * 13) as f64).sin(),
                    _ => 1.0,
                }
            })
            .collect();
        let uneven: Vec<f64> = (0..n).map(|i| 0.3 + (i % 5) as f64 / 3.0).collect();
        for w in [vec![1.0; n], uneven, vec![0.0; n]] {
            for has_const in [false, true] {
                let (found, x_std) = DesignScale::fit(&x, &w, n, px, has_const);
                let total = w.iter().sum::<f64>().max(1e-30);
                for j in 0..px {
                    let (mut mean, mut scale) = (0.0, 1.0);
                    if !(has_const && j == px - 1) {
                        let column = || (0..n).map(|i| (w[i], x[i * px + j]));
                        if has_const {
                            mean = column().fold(0.0, |sum, (w, x)| sum + w * x) / total;
                        }
                        let ss =
                            column().fold(0.0, |sum, (w, x)| sum + w * (x - mean) * (x - mean));
                        let size = (ss / total).sqrt();
                        if size.is_finite() && size > 1e-12 {
                            scale = size;
                        } else {
                            mean = 0.0;
                        }
                    }
                    assert_eq!((found.mean[j], found.scale[j]), (mean, scale), "column {j}");
                    for i in 0..n {
                        let wanted = (x[i * px + j] - mean) / scale;
                        assert_eq!(x_std[i * px + j].to_bits(), wanted.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn polygamma_matches_exact_identities() {
        // psi(1) = -gamma = -0.5772156649015329
        assert!((digamma(1.0) + 0.577_215_664_901_532_9).abs() < 1e-14);
        // psi(2) = 1 - gamma
        assert!((digamma(2.0) - (1.0 - 0.577_215_664_901_532_9)).abs() < 1e-14);
        // psi_1(1) = pi^2 / 6
        assert!((trigamma(1.0) - PI * PI / 6.0).abs() < 1e-14);
        // psi_1(2) = pi^2 / 6 - 1
        assert!((trigamma(2.0) - (PI * PI / 6.0 - 1.0)).abs() < 1e-14);
        // Large-m differences match finite differences
        let m = 1e8;
        assert!(
            (digamma_diff(3.0, m) - (1.0 / m + 1.0 / (m + 1.0) + 1.0 / (m + 2.0))).abs() < 1e-22
        );
    }

    #[test]
    fn normal_tail_and_mills_stay_finite_and_accurate() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((norm_cdf(1.959_963_984_540_054) - 0.975).abs() < 1e-14);
        assert!((norm_cdf(-1.959_963_984_540_054) - 0.025).abs() < 1e-14);
        // Extreme left tail z = -50: ln Phi(-50) ~ -1250 - LN_SQRT_2PI - ln(50)
        let l50 = ln_norm_cdf(-50.0);
        assert!(l50.is_finite());
        assert!((l50 - (-1250.0 - LN_SQRT_2PI - 50.0f64.ln())).abs() < 1e-3);
        let m50 = inv_mills(-50.0);
        let asymp = 50.0 + 1.0 / 50.0 - 2.0 / 125_000.0 + 10.0 / 50.0_f64.powi(5);
        assert!((m50 - asymp).abs() < 1e-9);
        // Continuity across Cody (1969) erf/erfcx branch boundaries (|z| = 0.6629126 and 4*sqrt(2))
        for bnd in [0.662_912_6_f64, 1.5, 4.0 * std::f64::consts::SQRT_2] {
            for sign in [-1.0_f64, 1.0] {
                let z = sign * bnd;
                assert!((norm_cdf(z + 1e-9) - norm_cdf(z - 1e-9)).abs() < 1e-8);
                assert!((ln_norm_cdf(z + 1e-9) - ln_norm_cdf(z - 1e-9)).abs() < 2e-8);
                assert!((inv_mills(z + 1e-9) - inv_mills(z - 1e-9)).abs() < 2e-8);
            }
        }
        // Symmetry: Phi(z) + Phi(-z) == 1 across all regions
        for z in [0.2_f64, 0.66, 0.67, 2.5, 5.65, 5.67, 8.0] {
            assert!((norm_cdf(z) + norm_cdf(-z) - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn bivariate_normal_cdf_matches_known_values() {
        // Phi_2(0, 0; rho) = 1/4 + asin(rho)/(2*pi)
        for rho in [-0.99_f64, -0.8, -0.5, 0.0, 0.3, 0.7, 0.95, 0.995] {
            let exact = 0.25 + rho.asin() / (2.0 * PI);
            let got = bvn_cdf(0.0, 0.0, rho);
            assert!(
                (got - exact).abs() < 1e-13,
                "rho={rho}: got={got}, exact={exact}"
            );
        }
        // Independence check
        let ind = bvn_cdf(0.7, -0.4, 0.0);
        assert!((ind - norm_cdf(0.7) * norm_cdf(-0.4)).abs() < 1e-15);
        // Symmetry: Phi_2(a, b; rho) == Phi_2(b, a; rho)
        assert!((bvn_cdf(1.2, -0.7, 0.65) - bvn_cdf(-0.7, 1.2, 0.65)).abs() < 1e-14);
        // Inclusion-exclusion: Phi_2(a,b;r) + Phi_2(a,-b;-r) = Phi(a)
        let sum = bvn_cdf(0.8, 0.5, 0.94) + bvn_cdf(0.8, -0.5, -0.94);
        assert!((sum - norm_cdf(0.8)).abs() < 1e-13);
    }

    #[test]
    fn gauss_hermite_integrates_polynomials_exactly() {
        let (z, w) = gauss_hermite_normal(15);
        let m0: f64 = w.iter().sum();
        let m2: f64 = z.iter().zip(&w).map(|(x, p)| p * x * x).sum();
        let m4: f64 = z.iter().zip(&w).map(|(x, p)| p * x.powi(4)).sum();
        assert!((m0 - 1.0).abs() < 1e-14);
        assert!((m2 - 1.0).abs() < 1e-14);
        assert!((m4 - 3.0).abs() < 1e-13);

        // High-order log-weight accuracy up to Stata's max intpoints(195):
        // verify exact moments and shifted-Gaussian adaptive integral E[exp(5*Z - 12.5)] = 1
        // without the Golub-Welsch ~1e-32 tail-weight floor explosion that broke n >= 58.
        for n in [1usize, 2, 3, 4, 12, 58, 60, 64, 80, 120, 195] {
            let (zn, lnw) = gauss_hermite_normal_log(n);
            assert_eq!(zn.len(), n);
            assert_eq!(lnw.len(), n);
            for k in 1..n {
                assert!(zn[k] > zn[k - 1], "n={n}: non-monotonic nodes at {k}");
            }
            for (&zk, &lw) in zn.iter().zip(&lnw) {
                assert!(lw.is_finite(), "n={n}: non-finite lnw at z={zk}");
                // Adaptive quadrature factor lnw + 0.5*z^2 = ln(w_k * exp(z_k^2/2)) must stay
                // bounded (specifically <= 0.1) even at the extreme tails of n = 195.
                assert!(
                    lw + 0.5 * zk * zk < 0.1,
                    "n={n}: tail weight floor overflow at z={zk}, lnw={lw}"
                );
            }
            let s0: f64 = lnw.iter().map(|&l| l.exp()).sum();
            assert!((s0 - 1.0).abs() < 1e-13, "n={n}: s0={s0}");
            if n >= 2 {
                let s2: f64 = zn.iter().zip(&lnw).map(|(&x, &l)| x * x * l.exp()).sum();
                assert!((s2 - 1.0).abs() < 1e-12, "n={n}: s2={s2}");
            }
            if n >= 12 {
                let shift1: f64 = zn
                    .iter()
                    .zip(&lnw)
                    .map(|(&x, &l)| (l + 0.5 * x * x - 0.5 * (x - 1.0).powi(2)).exp())
                    .sum();
                assert!(
                    (shift1 - 1.0).abs() < 1e-12,
                    "n={n}: shifted Gaussian(1) integral={shift1}"
                );
            }
            if n >= 58 {
                // Integral of N(mu=5, sd=1) written with adaptive weight exp(lnw + 0.5*z^2):
                // sum_k exp(lnw_k + 0.5*z_k^2 - 0.5*(z_k - 5)^2) == 1.0
                let shift5: f64 = zn
                    .iter()
                    .zip(&lnw)
                    .map(|(&x, &l)| (l + 0.5 * x * x - 0.5 * (x - 5.0).powi(2)).exp())
                    .sum();
                assert!(
                    (shift5 - 1.0).abs() < 1e-12,
                    "n={n}: shifted Gaussian(5) integral={shift5}"
                );
            }
        }
    }

    #[test]
    fn regularized_gamma_stays_exact_in_extreme_tails() {
        // P(1, x) = 1 - exp(-x)
        for x in [1e-8_f64, 0.5, 5.0, 50.0, 1000.0] {
            let got = ln_reg_gamma_p(1.0, x);
            let exact = if x > 50.0 { 0.0 } else { (-(-x).exp_m1()).ln() };
            assert!(
                (got - exact).abs() < 1e-12,
                "x={x}: got={got}, exact={exact}"
            );
        }
        // Large Poisson near truncation: mu=1000, a=1000 => P(1000, 1000) ~ 0.504205
        let lg1000 = ln_reg_gamma_p(1000.0, 1000.0);
        assert!(lg1000.is_finite() && lg1000 < -0.6 && lg1000 > -0.75);
    }

    #[test]
    fn fused_normal_and_bvn_derivs2_match_reference() {
        for &z in &[
            -35.0, -22.0, -10.0, -6.01, -5.99, -2.5, -0.663, -0.662, 0.0, 0.662, 0.663, 1.5, 5.99,
            6.01, 12.0, 35.0,
        ] {
            let (pdf, cdf) = norm_pdf_and_cdf(z);
            assert!((pdf - norm_pdf(z)).abs() <= 1e-14, "pdf z={z}");
            assert!((cdf - norm_cdf(z)).abs() <= 1e-14, "cdf z={z}");
            let (pdf_u, tail_u) = norm_pdf_and_upper_tail(z);
            assert!((pdf_u - norm_pdf(z)).abs() <= 1e-14, "pdf_u z={z}");
            assert!((tail_u - norm_cdf(-z)).abs() <= 1e-14, "tail_u z={z}");

            let (ll, lam, dlam) = ln_norm_cdf_inv_mills_and_deriv(z);
            let ll_ref = ln_norm_cdf(z);
            let lam_ref = inv_mills(z);
            let dlam_ref = inv_mills_deriv(z);
            assert!(
                (ll - ll_ref).abs() <= 1e-13 * ll_ref.abs().max(1.0),
                "ll z={z}: {ll} vs {ll_ref}"
            );
            assert!(
                (lam - lam_ref).abs() <= 1e-13 * lam_ref.abs().max(1.0),
                "lam z={z}: {lam} vs {lam_ref}"
            );
            assert!(
                (dlam - dlam_ref).abs() <= 1e-13 * dlam_ref.abs().max(1.0),
                "dlam z={z}: {dlam} vs {dlam_ref}"
            );
        }

        let h = 1e-6;
        for &a in &[-2.4, -0.3, 0.0, 1.2, 2.8] {
            for &b in &[-1.7, 0.1, 1.9] {
                for &r in &[-0.85, -0.25, 0.0, 0.4, 0.9] {
                    let d = bvn_cdf_derivs12(a, b, r);
                    let (da, db, dr) = bvn_cdf_derivs(a, b, r);
                    assert!((d.da - da).abs() < 1e-15);
                    assert!((d.db - db).abs() < 1e-15);
                    assert!((d.dr - dr).abs() < 1e-15);
                    let fd_aa =
                        (bvn_cdf_derivs(a + h, b, r).0 - bvn_cdf_derivs(a - h, b, r).0) / (2.0 * h);
                    let fd_bb =
                        (bvn_cdf_derivs(a, b + h, r).1 - bvn_cdf_derivs(a, b - h, r).1) / (2.0 * h);
                    let fd_ab =
                        (bvn_cdf_derivs(a, b + h, r).0 - bvn_cdf_derivs(a, b - h, r).0) / (2.0 * h);
                    let fd_ar =
                        (bvn_cdf_derivs(a, b, r + h).0 - bvn_cdf_derivs(a, b, r - h).0) / (2.0 * h);
                    let fd_br =
                        (bvn_cdf_derivs(a, b, r + h).1 - bvn_cdf_derivs(a, b, r - h).1) / (2.0 * h);
                    let fd_rr =
                        (bvn_cdf_derivs(a, b, r + h).2 - bvn_cdf_derivs(a, b, r - h).2) / (2.0 * h);
                    assert!((d.daa - fd_aa).abs() < 1e-8, "daa a={a} b={b} r={r}");
                    assert!((d.dbb - fd_bb).abs() < 1e-8, "dbb a={a} b={b} r={r}");
                    assert!((d.dab - fd_ab).abs() < 1e-8, "dab a={a} b={b} r={r}");
                    assert!((d.dar - fd_ar).abs() < 1e-8, "dar a={a} b={b} r={r}");
                    assert!((d.dbr - fd_br).abs() < 1e-8, "dbr a={a} b={b} r={r}");
                    assert!((d.drr - fd_rr).abs() < 1e-8, "drr a={a} b={b} r={r}");
                }
            }
        }
        // Continuity across z = -20.0 (6-term asymptotic tail) and dr == 0.0 zero-NaN guard.
        let (_, _, dlam_lo) = ln_norm_cdf_inv_mills_and_deriv(-20.000_001);
        let (_, _, dlam_hi) = ln_norm_cdf_inv_mills_and_deriv(-19.999_999);
        assert!(
            (dlam_lo - dlam_hi).abs() < 1e-9,
            "inv_mills_deriv step at -20: {dlam_lo} vs {dlam_hi}"
        );
        let ext = bvn_cdf_derivs12(1e160, 1e160, 0.5);
        assert!(
            ext.daa.is_finite()
                && ext.dbb.is_finite()
                && ext.dar == 0.0
                && ext.dbr == 0.0
                && ext.drr == 0.0,
            "extreme bvn_cdf_derivs12 must remain finite"
        );
    }
}
