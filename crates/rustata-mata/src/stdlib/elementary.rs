//! Elementary functions and the standard normal distribution with the last digits of Stata 19.5.
//!
//! All formulas are published ones. Which of them Stata uses, and where one ends and the next
//! begins, was found from values alone. Each is NaN, which stands for missing, where the function is
//! undefined.

use std::f64::consts::{FRAC_PI_2, LN_2};
use std::sync::LazyLock;

use crate::vmath;
use crate::wide::wide;

/// Values that are computed together.
const BLOCK: usize = 64;

/// `sqrt(2 * pi)`.
pub const ROOT_TAU: f64 = 2.506_628_274_631_000_5;

/// `ln(sqrt(2 * pi))`.
const LN_ROOT_TAU: f64 = 0.918_938_533_204_672_7;

/// The same with the last digit that Stata takes for `lnnormalden()`, one unit higher.
const LN_ROOT_TAU_OF_DENSITY: f64 = 0.918_938_533_204_672_8;

/// `y = exp(x)` for `x` from -709 to 709: below it is 0, and above it is missing.
#[inline(always)]
fn limited(y: f64) -> f64 {
    // Between the values at 709 and at the next larger number, and the same at -709.
    const MOST: f64 = 8.218_407_461_555_4e307;
    const LEAST: f64 = 1.216_780_750_623_35e-308;
    let y = if y < LEAST { 0.0 } else { y };
    if y > MOST { f64::NAN } else { y }
}

#[must_use]
pub fn exp(x: f64) -> f64 {
    limited(x.exp())
}

/// Replaces every value by [`exp`] of it, the same bits.
pub fn exps(values: &mut [f64]) {
    vmath::exp(values);
    wide(
        #[inline(always)]
        || values.iter_mut().for_each(|y| *y = limited(*y)),
    );
}

/// `f(x)` of an angle, which is missing for a very large one.
fn of_angle(x: f64, f: impl Fn(f64) -> f64) -> f64 {
    if x.abs() <= 1e18 { f(x) } else { f64::NAN }
}

#[must_use]
pub fn log10(x: f64) -> f64 {
    x.ln() / std::f64::consts::LN_10
}

/// `invlogit()` of Mata. In expressions it is `1 / (1 + exp(-x))`, with other last digits.
#[must_use]
pub fn inv_logit(x: f64) -> f64 {
    if x > 709.0 {
        1.0
    } else {
        let odds = exp(x);
        odds / (1.0 + odds)
    }
}

#[must_use]
pub fn sin(x: f64) -> f64 {
    of_angle(x, f64::sin)
}

#[must_use]
pub fn cos(x: f64) -> f64 {
    of_angle(x, f64::cos)
}

#[must_use]
pub fn tan(x: f64) -> f64 {
    of_angle(x, |x| x.sin() / x.cos())
}

#[must_use]
pub fn asin(x: f64) -> f64 {
    (x / (1.0 - x * x).sqrt()).atan()
}

#[must_use]
pub fn acos(x: f64) -> f64 {
    FRAC_PI_2 - asin(x)
}

/// Missing where `exp(-x)` is, but not where only `exp(x)` is.
#[must_use]
pub fn sinh(x: f64) -> f64 {
    if x >= -709.0 { x.sinh() } else { f64::NAN }
}

/// Missing in the same places as [`sinh`].
#[must_use]
pub fn cosh(x: f64) -> f64 {
    if x >= -709.0 { x.cosh() } else { f64::NAN }
}

/// `size` for positive `x`, and for negative zero, too; `-size` for negative `x`.
#[inline(always)]
fn with_sign_of(x: f64, size: f64) -> f64 {
    if x < 0.0 { -size } else { size }
}

#[must_use]
pub fn tanh(x: f64) -> f64 {
    let e = (-2.0 * x.abs()).exp();
    with_sign_of(x, (1.0 - e) / (1.0 + e))
}

#[must_use]
pub fn atanh(x: f64) -> f64 {
    0.5 * ((1.0 + x) / (1.0 - x)).ln()
}

/// `ln(x + sqrt(x * x + one))`, also where the square is too large for a number.
fn area(x: f64, one: f64) -> f64 {
    let root = (x * x + one).sqrt();
    if root == f64::INFINITY {
        x.ln() + LN_2
    } else {
        (x + root).ln()
    }
}

#[must_use]
pub fn asinh(x: f64) -> f64 {
    with_sign_of(x, area(x.abs(), 1.0))
}

#[must_use]
pub fn acosh(x: f64) -> f64 {
    if x >= 1.0 { area(x, -1.0) } else { f64::NAN }
}

/// `1 - exp(-h)`: the share that fails up to the cumulative hazard `h`.
#[must_use]
pub fn share_of_hazard(h: f64) -> f64 {
    if h <= 0.01 {
        h * (1.0 - h / 2.0 * (1.0 - h / 3.0 * (1.0 - h / 4.0 * (1.0 - h / 5.0 * (1.0 - h / 6.0)))))
    } else {
        1.0 - (-h).exp()
    }
}

/// `-ln(1 - p)`: the cumulative hazard up to which the share `p` fails.
#[must_use]
pub fn hazard_of_share(p: f64) -> f64 {
    if p < 0.0 {
        f64::NAN
    } else if p <= 0.001 {
        let rest = (2..=6).rev().map(f64::from);
        p * rest.fold(1.0, |sum, k| 1.0 + p * (k - 1.0) / k * sum)
    } else {
        -(1.0 - p).ln()
    }
}

// ---------------------------------------------------------------------------------------------
// The standard normal distribution
// ---------------------------------------------------------------------------------------------

/// Two polynomials whose quotient comes close to a function. Each begins with the coefficient of
/// the highest power, and that of the second one is 1.
struct Quotient<const N: usize> {
    first: f64,
    above: [f64; N],
    below: [f64; N],
}

impl<const N: usize> Quotient<N> {
    /// `by` times the first polynomial of `x`, and that divided by the second.
    #[inline(always)]
    fn times(&self, by: f64, x: f64) -> f64 {
        let (mut above, mut below) = (self.first * x, x);
        for k in 0..N - 1 {
            above = (above + self.above[k]) * x;
            below = (below + self.below[k]) * x;
        }
        by * (above + self.above[N - 1]) / (below + self.below[N - 1])
    }
}

/// The normal distribution after W. J. Cody, "Rational Chebyshev approximations for the error
/// function", Mathematics of Computation 23 (1969): from the centre to `CENTRE`, ...
const CENTRE: f64 = 0.674_489_75;
const AT_CENTRE: Quotient<4> = Quotient {
    first: 0.065_682_337_918_207_45,
    above: [
        2.235_252_035_460_683_7,
        161.028_231_068_555_87,
        1_067.689_485_460_370_9,
        18_154.981_253_343_56,
    ],
    below: [
        47.202_581_904_688_245,
        976.098_551_737_776_7,
        10_260.932_208_618_979,
        45_507.789_335_026_73,
    ],
};
/// ... from there to `sqrt(32)`, ...
const SIDE: f64 = 5.656_854_249_492_381;
const AT_SIDE: Quotient<8> = Quotient {
    first: 1.076_557_677_372_019_2e-8,
    above: [
        0.398_941_512_088_134_66,
        8.883_149_794_388_377,
        93.506_656_132_177_85,
        597.270_276_394_800_2,
        2_494.537_585_290_372_6,
        6_848.190_450_536_283,
        11_602.651_437_647_35,
        9_842.714_838_383_978,
    ],
    below: [
        22.266_688_044_328_117,
        235.387_901_782_625,
        1_519.377_599_407_554_7,
        6_485.558_298_266_761,
        18_615.571_640_885_097,
        34_900.952_721_145_98,
        38_912.003_286_093_27,
        19_685.429_676_859_992,
    ],
};
/// ... and beyond, up to where the share is too small for a number.
const END: f64 = 38.0;
const AT_END: Quotient<5> = Quotient {
    first: 0.023_073_441_764_940_174,
    above: [
        0.215_898_534_057_957,
        0.127_401_161_160_247_36,
        0.022_235_277_870_649_807,
        0.001_421_619_193_227_893_4,
        2.911_287_495_116_879_3e-5,
    ],
    below: [
        1.284_260_096_144_911,
        0.468_238_212_480_865_1,
        0.065_988_137_868_928_56,
        0.003_782_396_332_027_582_4,
        7.297_515_550_839_662e-5,
    ],
};

/// `normal(x)` for `x` up to `CENTRE` from 0.
#[inline(always)]
fn normal_at_centre(x: f64) -> f64 {
    let square = if x.abs() > 1.11e-16 { x * x } else { 0.0 };
    0.5 + AT_CENTRE.times(x, square)
}

/// The next multiple of 1/16 below `size`, whose square is exact, and what it leaves of the
/// exponent `-size^2 / 2`.
#[inline(always)]
fn sixteenths(size: f64) -> (f64, f64) {
    let at = (size * 16.0).trunc() / 16.0;
    (at, -(size - at) * (size + at) * 0.5)
}

/// The share beyond `size`, which is more than `CENTRE`.
fn tail_beyond(size: f64) -> f64 {
    if size > END {
        return 0.0;
    }
    let ratio = if size <= SIDE {
        AT_SIDE.times(1.0, size)
    } else {
        let inverse = 1.0 / (size * size);
        (0.398_942_280_401_432_7 - AT_END.times(inverse, inverse)) / size
    };
    let (at, rest) = sixteenths(size);
    exp(-at * at * 0.5) * rest.exp() * ratio
}

/// The share of the standard normal distribution below `x`, 0 in place of a number below the
/// least normal one.
#[must_use]
pub fn normal(x: f64) -> f64 {
    let size = x.abs();
    if size <= CENTRE {
        return normal_at_centre(x);
    }
    let tail = tail_beyond(size);
    if x > 0.0 {
        1.0 - tail
    } else if tail < f64::MIN_POSITIVE {
        0.0
    } else {
        tail
    }
}

/// Replaces every value by [`normal`] of it, the same bits.
pub fn normals(values: &mut [f64]) {
    /// `exp(-at^2 / 2)` at the multiples of 1/16 up to `SIDE`.
    static AT: LazyLock<[f64; 91]> = LazyLock::new(|| {
        std::array::from_fn(|k| {
            let at = k as f64 / 16.0;
            (-at * at * 0.5).exp()
        })
    });
    let at_sixteenth = &*AT;
    for block in values.chunks_mut(BLOCK) {
        let (mut at, mut density, mut ratio) = ([0.0; BLOCK], [0.0; BLOCK], [0.0; BLOCK]);
        let n = block.len();
        let (at, density, ratio) = (&mut at[..n], &mut density[..n], &mut ratio[..n]);
        wide(
            #[inline(always)]
            || {
                let parts = at.iter_mut().zip(&mut *density).zip(&mut *ratio);
                for (x, ((at, rest), ratio)) in block.iter().zip(parts) {
                    let size = if x.abs() < SIDE { x.abs() } else { SIDE };
                    (*at, *rest) = sixteenths(size);
                    *ratio = AT_SIDE.times(1.0, size);
                }
            },
        );
        vmath::exp(density);
        for (at, density) in at.iter().zip(&mut *density) {
            *density *= at_sixteenth[(at * 16.0) as usize];
        }
        wide(
            #[inline(always)]
            || {
                for (x, (density, ratio)) in block.iter().zip(density.iter().zip(&mut *ratio)) {
                    let tail = density * *ratio;
                    let side = if *x > 0.0 { 1.0 - tail } else { tail };
                    let centre = normal_at_centre(*x);
                    *ratio = if x.abs() <= CENTRE { centre } else { side };
                }
            },
        );
        for (x, share) in block.iter_mut().zip(&*ratio) {
            *x = if x.abs() <= SIDE { *share } else { normal(*x) };
        }
    }
}

/// `ln(1 - t)` for `0 <= t <= 0.1`.
fn ln_of_rest(t: f64) -> f64 {
    let (mut sum, mut power, mut k) = (0.0, t, 1.0);
    loop {
        let next = sum - power / k;
        if next == sum {
            return sum;
        }
        (sum, power, k) = (next, power * t, k + 1.0);
    }
}

/// `ln(normal(x))` where `normal(x)` itself is 0, from the asymptotic series.
fn ln_normal_far(x: f64) -> f64 {
    let inverse = 1.0 / (x * x);
    let (mut sum, mut term, mut odd) = (1.0, 1.0, 1.0);
    loop {
        let next: f64 = term * -odd * inverse;
        if sum + next == sum || next.abs() >= f64::abs(term) {
            return (-0.5 * x * x - LN_ROOT_TAU) + (sum / -x).ln();
        }
        (sum, term, odd) = (sum + next, next, odd + 2.0);
    }
}

/// `ln(normal(x))` for the share `p = normal(x)`. `ln` takes the logarithm of most shares.
#[inline(always)]
fn ln_of_share(x: f64, p: f64, ln: impl Fn() -> f64) -> f64 {
    if p >= 0.9 {
        ln_of_rest(tail_beyond(x))
    } else if p == 0.0 {
        ln_normal_far(x)
    } else {
        ln()
    }
}

/// `ln(normal(x))`, also where `normal(x)` is 0 or 1.
#[must_use]
pub fn ln_normal(x: f64) -> f64 {
    let p = normal(x);
    ln_of_share(x, p, || p.ln())
}

/// Replaces every value by [`ln_normal`] of it, the same bits.
pub fn ln_normals(values: &mut [f64]) {
    let (mut shares, mut logs) = ([0.0; BLOCK], [0.0; BLOCK]);
    for block in values.chunks_mut(BLOCK) {
        let (shares, logs) = (&mut shares[..block.len()], &mut logs[..block.len()]);
        shares.copy_from_slice(block);
        normals(shares);
        for (log, &share) in logs.iter_mut().zip(&*shares) {
            // What the others stand for is not used.
            *log = if share > 0.0 { share } else { 1.0 };
        }
        vmath::ln(logs);
        for (x, (&p, &ln)) in block.iter_mut().zip(shares.iter().zip(&*logs)) {
            *x = if p.is_nan() {
                p
            } else {
                ln_of_share(*x, p, || ln)
            };
        }
    }
}

/// The density of the standard normal distribution.
#[must_use]
pub fn normal_den(x: f64) -> f64 {
    exp(-0.5 * x * x) / ROOT_TAU
}

/// `ln(normalden(x))`.
#[inline(always)]
#[must_use]
pub fn ln_normal_den(x: f64) -> f64 {
    -0.5 * x * x - LN_ROOT_TAU_OF_DENSITY
}

/// `by` times the quotient of two polynomials of `x`, which begin with the highest power.
#[inline(always)]
fn by_quotient(by: f64, x: f64, above: [f64; 8], below: [f64; 8]) -> f64 {
    let (mut a, mut b) = (above[0], below[0]);
    for k in 1..8 {
        a = a * x + above[k];
        b = b * x + below[k];
    }
    by * a / b
}

/// The quantile for a probability that is `from_half` more than one half, and up to 0.425 from it.
#[inline(always)]
fn quantile_at_centre(from_half: f64) -> f64 {
    by_quotient(
        from_half,
        0.180_625 - from_half * from_half,
        [
            2_509.080_928_730_122_7,
            33_430.575_583_588_13,
            67_265.770_927_008_7,
            45_921.953_931_549_87,
            13_731.693_765_509_46,
            1_971.590_950_306_551_3,
            133.141_667_891_784_38,
            3.387_132_872_796_366_5,
        ],
        [
            5_226.495_278_852_854,
            28_729.085_735_721_943,
            39_307.895_800_092_71,
            21_213.794_301_586_597,
            5_394.196_021_424_751,
            687.187_007_492_057_9,
            42.313_330_701_600_91,
            1.0,
        ],
    )
}

const QUANTILE_CENTRE: f64 = 0.425;

/// The standard normal quantile of `p` after M. J. Wichura, "Algorithm AS 241: The percentage
/// points of the normal distribution", Applied Statistics 37 (1988).
#[must_use]
pub fn inv_normal(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    let from_half = p - 0.5;
    if from_half.abs() <= QUANTILE_CENTRE {
        return quantile_at_centre(from_half);
    }
    let tail = if from_half < 0.0 { p } else { 1.0 - p };
    let r = (-tail.ln()).sqrt();
    let size = if r <= 5.0 {
        by_quotient(
            1.0,
            r - 1.6,
            [
                0.000_774_545_014_278_341_4,
                0.022_723_844_989_269_184,
                0.241_780_725_177_450_6,
                1.270_458_252_452_368_4,
                3.647_848_324_763_204_5,
                5.769_497_221_460_691,
                4.630_337_846_156_546,
                1.423_437_110_749_683_5,
            ],
            [
                1.050_750_071_644_416_9e-9,
                0.000_547_593_808_499_534_5,
                0.015_198_666_563_616_457,
                0.148_103_976_427_480_08,
                0.689_767_334_985_1,
                1.676_384_830_183_803_8,
                2.053_191_626_637_759,
                1.0,
            ],
        )
    } else {
        by_quotient(
            1.0,
            r - 5.0,
            [
                2.010_334_399_292_288_1e-7,
                2.711_555_568_743_487_6e-5,
                0.001_242_660_947_388_078_4,
                0.026_532_189_526_576_124,
                0.296_560_571_828_504_87,
                1.784_826_539_917_291_3,
                5.463_784_911_164_114,
                6.657_904_643_501_103,
            ],
            [
                2.044_263_103_389_939_7e-15,
                1.421_511_758_316_446e-7,
                1.846_318_317_510_054_8e-5,
                0.000_786_869_131_145_613_3,
                0.014_875_361_290_850_615,
                0.136_929_880_922_735_8,
                0.599_832_206_555_888,
                1.0,
            ],
        )
    };
    size.copysign(from_half)
}

/// Replaces every value by [`inv_normal`] of it, the same bits.
pub fn inv_normals(values: &mut [f64]) {
    let mut quantiles = [0.0; BLOCK];
    for block in values.chunks_mut(BLOCK) {
        wide(
            #[inline(always)]
            || {
                for (quantile, p) in quantiles.iter_mut().zip(&*block) {
                    *quantile = quantile_at_centre(p - 0.5);
                }
            },
        );
        for (p, quantile) in block.iter_mut().zip(&quantiles) {
            *p = if (*p - 0.5).abs() <= QUANTILE_CENTRE {
                *quantile
            } else {
                inv_normal(*p)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A function of one number, and the same for many numbers.
    type Pair = (&'static str, fn(f64) -> f64, fn(&mut [f64]));

    #[test]
    fn blocks_have_the_bits_of_single_numbers() {
        let edges = [
            0.0,
            1e-320,
            1.11e-16,
            0.001,
            0.075,
            0.1,
            0.425,
            0.5,
            CENTRE,
            0.925,
            1.0,
            1.281_551_565_544_600_5,
            SIDE,
            37.5,
            37.519_1,
            END,
            708.3,
            709.0,
            745.2,
            1e160,
            8.9e307,
            f64::INFINITY,
        ];
        let mut numbers: Vec<f64> = (0..30_000).map(|k| f64::from(k) * 0.001_317).collect();
        numbers.extend((0..30_000).map(|k| f64::from(k) / 30_011.0));
        numbers.extend((0..700).map(|k| f64::from(k).mul_add(-1.0, 0.3).exp()));
        numbers.extend(edges);
        numbers.extend(edges.map(f64::next_up));
        numbers.extend(edges.map(f64::next_down));
        numbers.extend(numbers.clone().iter().map(|x| -x));
        numbers.push(f64::NAN);
        let pairs: [Pair; 4] = [
            ("exp", exp, exps),
            ("normal", normal, normals),
            ("lnnormal", ln_normal, ln_normals),
            ("invnormal", inv_normal, inv_normals),
        ];
        for (name, one, many) in pairs {
            for len in [1, 2, 3, 63, 64, 65, numbers.len()] {
                let numbers = &numbers[numbers.len() - len..];
                let mut block = numbers.to_vec();
                many(&mut block);
                for (x, y) in numbers.iter().zip(block) {
                    let single = one(*x);
                    assert!(
                        y.to_bits() == single.to_bits() || y.is_nan() && single.is_nan(),
                        "{name}({x}): {y} {single}"
                    );
                }
            }
        }
    }
}
