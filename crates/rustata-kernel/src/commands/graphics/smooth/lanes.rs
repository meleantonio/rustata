//! The smoothers at many points at once, with the bits of one point after the other.
//!
//! Every sum of a smoother belongs to one point and goes over the rows in their order. Here
//! [`LANES`] points stand side by side and make the same additions in the same order, each in a
//! lane of its own; a row that a lane does not use adds a zero there. Such a zero changes nothing
//! as long as the sums are finite: the other points are made again by the function for one point.
//! Blocks of points are independent of each other, so that they run on all processors.

use super::{
    Kernel, LocalPoint, counted, invsym_stata, lpoly_at_weighted, lpoly_sandwich,
    lpoly_se_at_weighted, mat_mul, pilot_variance,
};
use crate::parallel;
use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;
use std::array::from_fn;

const LANES: usize = 8;

/// A number for each of the points side by side.
type Lane = [f64; LANES];

/// A [`Lane`] in registers, of which the first [`Self::USED`] are in use.
#[derive(Clone, Copy)]
struct Wide<S: Simd>([S::f64s; LANES]);

impl<S: Simd> Wide<S> {
    const USED: usize = LANES / S::F64_LANES;

    #[inline(always)]
    fn of(simd: S, lane: &Lane) -> Self {
        let mut wide = Self([simd.splat_f64s(0.0); LANES]);
        for (register, part) in wide.0.iter_mut().zip(S::as_simd_f64s(lane).0) {
            *register = *part;
        }
        wide
    }

    #[inline(always)]
    fn lane(self) -> Lane {
        let mut lane = [0.0; LANES];
        for (part, register) in S::as_mut_simd_f64s(&mut lane).0.iter_mut().zip(self.0) {
            *part = register;
        }
        lane
    }
}

/// Pairs of a point and a row that are worth more than one thread.
const PAIRS_FOR_THREADS: usize = 1 << 20;

/// Most points in one block of work. The rows near them are looked up once.
const MOST_POINTS: usize = 64;

/// Splits `out`, one value per point, into blocks of whole lanes and fills them with `fill`, which
/// gets the first point of the block. `pairs` says how much work there is.
fn in_blocks<T: Send>(
    threads: usize,
    pairs: usize,
    most: usize,
    out: &mut [T],
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    if out.is_empty() {
        return;
    }
    let shares = if threads > 1 && parallel::is_worth_threads(pairs, PAIRS_FOR_THREADS) {
        threads * 4
    } else {
        1
    };
    let points = out.len().div_ceil(shares).next_multiple_of(LANES).min(most);
    let blocks = out.chunks_mut(points).enumerate();
    if shares == 1 {
        blocks.for_each(|(i, block)| fill(i * points, block));
    } else {
        let blocks: Vec<_> = blocks.collect();
        parallel::for_each_task(threads, blocks, |(i, block)| fill(i * points, block));
    }
}

// =============================================================================================
// lowess
// =============================================================================================

/// The running lines of `lowess` through `points`, which are sorted on `x`.
pub(super) struct RunningLines<'a> {
    pub(super) points: &'a [(f64, f64)],
    /// The window of point `i` is `i - half ..= i + half`, cut at both ends.
    pub(super) half: usize,
    /// The weighted mean of the window in place of the line.
    pub(super) mean: bool,
    /// All weights are 1.
    pub(super) noweight: bool,
}

impl RunningLines<'_> {
    /// The rows of point `i`, from the first one to the one after the last.
    #[inline(always)]
    fn window(&self, i: usize) -> (usize, usize) {
        let end = (i + self.half).min(self.points.len() - 1) + 1;
        (i.saturating_sub(self.half), end)
    }

    /// The distance at which the weights of point `i` end.
    #[inline(always)]
    fn reach(&self, i: usize) -> f64 {
        let (lo, end) = self.window(i);
        let xi = self.points[i].0;
        1.0001 * (self.points[end - 1].0 - xi).max(xi - self.points[lo].0)
    }

    /// The smooth of point `i`.
    pub(super) fn at(&self, i: usize) -> f64 {
        let (lo, end) = self.window(i);
        let xi = self.points[i].0;
        let delta = self.reach(i);
        let (mut sw, mut swx, mut swy) = (0.0, 0.0, 0.0);
        let mut window = Vec::with_capacity(end - lo);
        for &(x, y) in &self.points[lo..end] {
            let w = if self.noweight || delta <= 0.0 {
                1.0
            } else {
                tricube((x - xi).abs() / delta)
            };
            sw += w;
            swx += w * x;
            swy += w * y;
            window.push((w, x, y));
        }
        let (mx, my) = (swx / sw, swy / sw);
        if self.mean {
            return my;
        }
        let (mut sxx, mut sxy) = (0.0, 0.0);
        for &(w, x, y) in &window {
            sxx += w * (x - mx) * (x - mx);
            sxy += w * (x - mx) * (y - my);
        }
        line_at(xi, mx, my, sxx, sxy)
    }

    /// The smooths of all points.
    pub(super) fn all(&self, threads: usize) -> Vec<f64> {
        let n = self.points.len();
        let mut out = vec![0.0; n];
        let pairs = n.saturating_mul((2 * self.half + 1).min(n));
        in_blocks(
            threads,
            pairs,
            n.next_multiple_of(LANES),
            &mut out,
            |first, out| {
                Arch::new().dispatch(LinesFrom {
                    lines: self,
                    first,
                    out,
                });
            },
        );
        out
    }
}

#[inline(always)]
fn tricube(u: f64) -> f64 {
    let t = 1.0 - u * u * u;
    if u < 1.0 { t * t * t } else { 0.0 }
}

#[inline(always)]
fn line_at(xi: f64, mx: f64, my: f64, sxx: f64, sxy: f64) -> f64 {
    if sxx > 0.0 {
        let slope = sxy / sxx;
        my + slope * (xi - mx)
    } else {
        f64::NAN
    }
}

struct LinesFrom<'a> {
    lines: &'a RunningLines<'a>,
    first: usize,
    out: &'a mut [f64],
}

/// [`LANES`] neighbouring points of `lowess`.
struct Neighbours {
    x: Lane,
    reach: Lane,
    /// The first row of each window and the one after the last.
    lo: Lane,
    end: Lane,
}

impl Neighbours {
    /// Adds the rows from `from` on to the sums of the weights, of `x` and of `y`, and keeps the
    /// weights. A row at the `EDGE` is not in all windows.
    #[inline(always)]
    fn add_rows<S: Simd, const EDGE: bool, const EVEN: bool>(
        &self,
        simd: S,
        from: usize,
        rows: &[(f64, f64)],
        weights: &mut [Lane],
        sums: &mut [Lane; 3],
    ) {
        let [xi, reach, lo, end] =
            [&self.x, &self.reach, &self.lo, &self.end].map(|lane| Wide::of(simd, lane).0);
        let [mut sw, mut swx, mut swy] = [0, 1, 2].map(|i| Wide::of(simd, &sums[i]));
        let (zero, one) = (simd.splat_f64s(0.0), simd.splat_f64s(1.0));
        for (i, (&(x, y), kept)) in rows.iter().zip(weights).enumerate() {
            let j = simd.splat_f64s((from + i) as f64);
            let (x, y) = (simd.splat_f64s(x), simd.splat_f64s(y));
            let kept = S::as_mut_simd_f64s(kept).0;
            for r in 0..Wide::<S>::USED {
                // As `tricube`.
                let mut w = one;
                if !EVEN {
                    let u = simd.div_f64s(simd.abs_f64s(simd.sub_f64s(x, xi[r])), reach[r]);
                    let cube = simd.mul_f64s(simd.mul_f64s(u, u), u);
                    let t = simd.sub_f64s(one, cube);
                    let t = simd.mul_f64s(simd.mul_f64s(t, t), t);
                    w = simd.select_f64s(simd.less_than_f64s(u, one), t, zero);
                }
                if EDGE {
                    let after = simd.less_than_or_equal_f64s(lo[r], j);
                    let inside = simd.and_m64s(after, simd.less_than_f64s(j, end[r]));
                    w = simd.select_f64s(inside, w, zero);
                }
                kept[r] = w;
                sw.0[r] = simd.add_f64s(sw.0[r], w);
                swx.0[r] = simd.add_f64s(swx.0[r], simd.mul_f64s(w, x));
                swy.0[r] = simd.add_f64s(swy.0[r], simd.mul_f64s(w, y));
            }
        }
        *sums = [sw, swx, swy].map(Wide::lane);
    }

    /// The weighted squares of `x` and its products with `y`, both around their means.
    #[inline(always)]
    fn products<S: Simd>(
        simd: S,
        rows: &[(f64, f64)],
        weights: &[Lane],
        mx: &Lane,
        my: &Lane,
    ) -> [Lane; 2] {
        let (mx, my) = (Wide::of(simd, mx).0, Wide::of(simd, my).0);
        let mut sxx = Wide::of(simd, &[0.0; LANES]);
        let mut sxy = sxx;
        for (&(x, y), w) in rows.iter().zip(weights) {
            let (x, y) = (simd.splat_f64s(x), simd.splat_f64s(y));
            let w = S::as_simd_f64s(w).0;
            for r in 0..Wide::<S>::USED {
                let dx = simd.sub_f64s(x, mx[r]);
                let wx = simd.mul_f64s(w[r], dx);
                sxx.0[r] = simd.add_f64s(sxx.0[r], simd.mul_f64s(wx, dx));
                let wxy = simd.mul_f64s(wx, simd.sub_f64s(y, my[r]));
                sxy.0[r] = simd.add_f64s(sxy.0[r], wxy);
            }
        }
        [sxx, sxy].map(Wide::lane)
    }
}

impl WithSimd for LinesFrom<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self { lines, first, out } = self;
        let points = lines.points;
        let mut weights: Vec<Lane> = Vec::new();
        for (block, out) in out.chunks_mut(LANES).enumerate() {
            let at: [usize; LANES] = from_fn(|l| first + block * LANES + l.min(out.len() - 1));
            let windows = at.map(|i| lines.window(i));
            let side = Neighbours {
                x: at.map(|i| points[i].0),
                // With a reach of 0 all rows of the window are tied, and each has the weight 1.
                reach: at.map(|i| match lines.reach(i) {
                    reach if reach <= 0.0 => 1.0,
                    reach => reach,
                }),
                lo: windows.map(|w| w.0 as f64),
                end: windows.map(|w| w.1 as f64),
            };
            // Rows from `start` to `end`; those from `lo` to `hi` are in all windows.
            let (start, end) = (windows[0].0, windows[LANES - 1].1);
            let lo = windows[LANES - 1].0;
            let hi = windows[0].1.max(lo);
            weights.resize(end - start, [0.0; LANES]);
            let mut sums = [[0.0; LANES]; 3];
            for (from, to, edge) in [(start, lo, true), (lo, hi, false), (hi, end, true)] {
                let rows = &points[from..to];
                let kept = &mut weights[from - start..to - start];
                let sums = &mut sums;
                match (edge, lines.noweight) {
                    (true, true) => side.add_rows::<S, true, true>(simd, from, rows, kept, sums),
                    (true, false) => side.add_rows::<S, true, false>(simd, from, rows, kept, sums),
                    (false, true) => side.add_rows::<S, false, true>(simd, from, rows, kept, sums),
                    (false, false) => {
                        side.add_rows::<S, false, false>(simd, from, rows, kept, sums);
                    }
                }
            }
            let [sw, swx, swy] = sums;
            let mx: Lane = from_fn(|l| swx[l] / sw[l]);
            let my: Lane = from_fn(|l| swy[l] / sw[l]);
            let [sxx, sxy] = if lines.mean {
                [[0.0; LANES]; 2]
            } else {
                Neighbours::products(simd, &points[start..end], &weights, &mx, &my)
            };
            for (l, out) in out.iter_mut().enumerate() {
                let finite = [mx[l], my[l], sxx[l], sxy[l]].iter().all(|v| v.is_finite());
                *out = if !finite {
                    lines.at(at[l])
                } else if lines.mean {
                    my[l]
                } else {
                    line_at(side.x[l], mx[l], my[l], sxx[l], sxy[l])
                };
            }
        }
    }
}

// =============================================================================================
// Kernel weights
// =============================================================================================

/// Rows whose kernel weights are made in one go.
const ROWS_AT_ONCE: usize = 64;

/// `kernel` of all `values`.
#[inline(always)]
fn weigh(kernel: Kernel, values: &mut [Lane]) {
    /// One loop per kernel, so that the choice is made once.
    macro_rules! each {
        ($($name:ident),*) => {
            match kernel {
                $(Kernel::$name => {
                    for lane in values {
                        *lane = from_fn(|l| Kernel::$name.eval(lane[l]));
                    }
                })*
                Kernel::Gaussian => {
                    let values = values.as_flattened_mut();
                    for z in &mut *values {
                        *z = -0.5 * *z * *z;
                    }
                    vmath::exp(values);
                    let size = (2.0 * std::f64::consts::PI).sqrt();
                    for v in values {
                        *v /= size;
                    }
                }
            }
        };
    }
    each!(
        Epanechnikov,
        Biweight,
        Epan2,
        Cosine,
        Parzen,
        Rectangle,
        Triangle
    );
}

/// The points in the order of `x`, each different one once, and the place of every point there.
fn different_points(xs: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_unstable_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut points: Vec<f64> = Vec::new();
    let mut place = vec![0; xs.len()];
    for i in order {
        if points.last().is_none_or(|p| p.to_bits() != xs[i].to_bits()) {
            points.push(xs[i]);
        }
        place[i] = points.len() - 1;
    }
    (points, place)
}

/// The points of a block, the last one repeated up to a whole lane.
fn lane_of(points: &[f64]) -> Lane {
    from_fn(|l| points[l.min(points.len() - 1)])
}

/// A row that a kernel weighs.
pub(super) trait Row: Copy + Default + Sync {
    /// Where the row stands.
    fn place(self) -> f64;
}

impl Row for f64 {
    #[inline(always)]
    fn place(self) -> f64 {
        self
    }
}

impl<const N: usize> Row for [f64; N]
where
    Self: Default,
{
    #[inline(always)]
    fn place(self) -> f64 {
        self[0]
    }
}

/// The rows that a kernel can reach from any of `points`, which are in order, in the order of the
/// rows. A row too many does no harm.
fn rows_near<R: Row>(rows: &[R], points: &[f64], reach: Option<f64>, near: &mut Vec<R>) -> bool {
    near.clear();
    let (Some(reach), Some(&first), Some(&last)) = (reach, points.first(), points.last()) else {
        return false;
    };
    let margin = |x: f64| reach + (x.abs() + reach) * 1e-9;
    let (lo, hi) = (first - margin(first), last + margin(last));
    near.resize(rows.len(), R::default());
    let mut count = 0;
    for row in rows {
        near[count] = *row;
        let x = row.place();
        count += usize::from(x >= lo && x <= hi);
    }
    near.truncate(count);
    true
}

// =============================================================================================
// lpoly
// =============================================================================================

/// The estimate at a point and, if it is asked for, its standard error.
pub(super) type Local = (Option<f64>, Option<f64>);

/// The local polynomials of `lpoly`.
pub(super) struct LocalPolynomials<'a> {
    /// `(x, y, weight)`.
    pub(super) sample: &'a [(f64, f64, f64)],
    pub(super) h: f64,
    /// The bandwidth of the pilot fits, for standard errors.
    pub(super) pilot: Option<f64>,
    pub(super) degree: usize,
    pub(super) kernel: Kernel,
}

/// Most coefficients of a fit in lanes.
const MOST_TERMS: usize = 6;

const fn is_width(h: f64) -> bool {
    h.is_finite() && h > 0.0
}

impl LocalPolynomials<'_> {
    fn at(&self, x0: f64) -> Local {
        let Self {
            sample,
            h,
            degree,
            kernel,
            ..
        } = *self;
        let estimate = lpoly_at_weighted(sample, x0, h, degree, kernel);
        let error = estimate
            .and(self.pilot)
            .and_then(|pilot| lpoly_se_at_weighted(sample, x0, h, pilot, degree, kernel));
        (estimate, error)
    }

    /// The local fit at one point from the rows that count, with a known `variance` of `y` if there
    /// is one. Black-box Stata 19.5: the window of the pilot fit needs two rows all the same; only
    /// `rectangle` needs a width for it.
    pub(super) fn of_counted(&self, x0: f64, variance: Option<f64>) -> Local {
        let (h, degree, kernel) = (self.h, self.degree, self.kernel);
        let rows = counted(self.sample, x0, h, kernel);
        let estimate = lpoly_at_weighted(&rows, x0, h, degree, kernel);
        let Some(pilot) = self.pilot.filter(|_| estimate.is_some()) else {
            return (estimate, None);
        };
        let variance = if is_width(pilot) {
            let near = counted(self.sample, x0, pilot, kernel);
            match variance {
                Some(_) => variance.filter(|_| near.len() > 1),
                None => pilot_variance(&near, x0, pilot, degree, kernel),
            }
        } else {
            variance.filter(|_| kernel != Kernel::Rectangle)
        };
        // Without a bandwidth the estimate is 0, and so is its error.
        let sandwich = if is_width(h) {
            lpoly_sandwich(&rows, x0, h, degree, kernel)
        } else {
            Some(0.0)
        };
        let error = variance.zip(sandwich).map(|(v, s)| (v * s).sqrt());
        (estimate, error.filter(|e| e.is_finite()))
    }

    /// The local fits at all of `xs`.
    pub(super) fn all(&self, xs: &[f64], threads: usize) -> Vec<Local> {
        let (points, place) = different_points(xs);
        let mut fits: Vec<Local> = vec![(None, None); points.len()];
        let pairs = points.len().saturating_mul(self.sample.len());
        let terms = self.degree + 1 + if self.pilot.is_some() { 2 } else { 0 };
        let in_lanes =
            terms <= MOST_TERMS && is_width(self.h) && points.iter().all(|x| x.is_finite());
        if in_lanes {
            let used = |w: f64| w.is_finite() && w > 0.0;
            let rows = self.sample.iter().filter(|row| used(row.2));
            let rows: Vec<[f64; 3]> = rows.map(|&(x, y, w)| [x, y, w]).collect();
            in_blocks(threads, pairs, MOST_POINTS, &mut fits, |first, out| {
                Arch::new().dispatch(LocalFrom {
                    of: self,
                    rows: &rows,
                    points: &points[first..first + out.len()],
                    out,
                });
            });
        } else {
            in_blocks(threads, pairs, LANES, &mut fits, |first, out| {
                for (fit, &x0) in out.iter_mut().zip(&points[first..]) {
                    *fit = self.at(x0);
                }
            });
        }
        place.into_iter().map(|i| fits[i]).collect()
    }

    /// The local fits at `points`, each with its own bandwidth in place of [`Self::h`].
    pub(super) fn all_with_widths(&self, points: &[LocalPoint], threads: usize) -> Vec<Local> {
        let mut fits: Vec<Local> = vec![(None, None); points.len()];
        let pairs = points.len().saturating_mul(self.sample.len());
        in_blocks(threads, pairs, LANES, &mut fits, |first, out| {
            for (fit, point) in out.iter_mut().zip(&points[first..]) {
                *fit = Self {
                    h: point.h,
                    ..*self
                }
                .of_counted(point.x, point.variance);
            }
        });
        fits
    }
}

struct LocalFrom<'a> {
    of: &'a LocalPolynomials<'a>,
    /// The rows with a weight.
    rows: &'a [[f64; 3]],
    points: &'a [f64],
    out: &'a mut [Local],
}

/// The sums of [`super::LocalSystem`] for each of the points side by side.
struct Moments {
    count: Lane,
    /// Only the lower triangle.
    a: [[Lane; MOST_TERMS]; MOST_TERMS],
    b2: [[Lane; MOST_TERMS]; MOST_TERMS],
    rhs: [Lane; MOST_TERMS],
}

/// The sums of one point.
struct OnePoint {
    a: Vec<f64>,
    b2: Vec<f64>,
    rhs: Vec<f64>,
}

impl Moments {
    /// The sums of lane `l`, if all are finite.
    fn point(&self, l: usize, k: usize) -> Option<OnePoint> {
        let square = |m: &[[Lane; MOST_TERMS]; MOST_TERMS]| -> Vec<f64> {
            (0..k * k).map(|at| m[at / k][at % k][l]).collect()
        };
        let point = OnePoint {
            a: square(&self.a),
            b2: square(&self.b2),
            rhs: (0..k).map(|i| self.rhs[i][l]).collect(),
        };
        let mut sums = point.a.iter().chain(&point.b2).chain(&point.rhs);
        sums.all(|v| v.is_finite()).then_some(point)
    }
}

/// The sums of `k` powers of `x - x0` over `rows`. `kept` gets the weight of each row.
#[inline(always)]
fn moments<const SQUARES: bool>(
    k: usize,
    rows: &[[f64; 3]],
    x0: &Lane,
    h: f64,
    kernel: Kernel,
    kept: &mut Vec<Lane>,
) -> Moments {
    match k {
        1 => moments_of::<1, SQUARES>(rows, x0, h, kernel, kept),
        2 => moments_of::<2, SQUARES>(rows, x0, h, kernel, kept),
        3 => moments_of::<3, SQUARES>(rows, x0, h, kernel, kept),
        4 => moments_of::<4, SQUARES>(rows, x0, h, kernel, kept),
        5 => moments_of::<5, SQUARES>(rows, x0, h, kernel, kept),
        _ => moments_of::<6, SQUARES>(rows, x0, h, kernel, kept),
    }
}

#[inline(always)]
fn moments_of<const K: usize, const SQUARES: bool>(
    rows: &[[f64; 3]],
    x0: &Lane,
    h: f64,
    kernel: Kernel,
    kept: &mut Vec<Lane>,
) -> Moments {
    let mut count = [0.0; LANES];
    let mut a = [[[0.0; LANES]; K]; K];
    let mut b2 = [[[0.0; LANES]; K]; K];
    let mut rhs = [[0.0; LANES]; K];
    let mut values = [[0.0; LANES]; ROWS_AT_ONCE];
    kept.clear();
    for rows in rows.chunks(ROWS_AT_ONCE) {
        let values = &mut values[..rows.len()];
        for (z, &[x, _, _]) in values.iter_mut().zip(rows) {
            *z = from_fn(|l| (x - x0[l]) / h);
        }
        weigh(kernel, values);
        for (kv, &[x, y, wi]) in values.iter().zip(rows) {
            // A row counts unless its kernel weight is 0.
            let w1: Lane = from_fn(|l| if kv[l] <= 0.0 { 0.0 } else { wi * kv[l] });
            for l in 0..LANES {
                count[l] += if kv[l] <= 0.0 { 0.0 } else { 1.0 };
            }
            let mut powers = [[1.0; LANES]; K];
            for i in 1..K {
                powers[i] = from_fn(|l| powers[i - 1][l] * (x - x0[l]));
            }
            for i in 0..K {
                let wp: Lane = from_fn(|l| w1[l] * powers[i][l]);
                for l in 0..LANES {
                    rhs[i][l] += wp[l] * y;
                }
                for j in 0..=i {
                    for l in 0..LANES {
                        a[i][j][l] += wp[l] * powers[j][l];
                    }
                }
                if SQUARES {
                    let wp: Lane = from_fn(|l| w1[l] * kv[l] * powers[i][l]);
                    for j in 0..K {
                        for l in 0..LANES {
                            b2[i][j][l] += wp[l] * powers[j][l];
                        }
                    }
                }
            }
            if SQUARES {
                kept.push(w1);
            }
        }
    }
    let wide = |m: [[Lane; K]; K]| {
        from_fn(|i| {
            from_fn(|j| {
                if i < K && j < K {
                    m[i][j]
                } else {
                    [0.0; LANES]
                }
            })
        })
    };
    Moments {
        count,
        a: wide(a),
        b2: wide(b2),
        rhs: from_fn(|i| if i < K { rhs[i] } else { [0.0; LANES] }),
    }
}

/// The weighted squares of the residuals of `rows` around the polynomial `beta` of `x - x0`, and
/// the sum of their weights.
#[inline(always)]
fn residuals(rows: &[[f64; 3]], weights: &[Lane], x0: &Lane, beta: &[Lane]) -> (Lane, Lane) {
    let (mut squares, mut total) = ([0.0; LANES], [0.0; LANES]);
    for (&[x, y, _], w) in rows.iter().zip(weights) {
        let t: Lane = from_fn(|l| x - x0[l]);
        let (mut fit, mut p) = ([0.0; LANES], [1.0; LANES]);
        for b in beta {
            for l in 0..LANES {
                fit[l] += b[l] * p[l];
                p[l] *= t[l];
            }
        }
        for l in 0..LANES {
            squares[l] += w[l] * (y - fit[l]) * (y - fit[l]);
            total[l] += w[l];
        }
    }
    (squares, total)
}

/// What the standard error of a lane still needs from the residuals of its pilot fit.
struct Pilot {
    /// The first cell of the sandwich of the fit itself.
    sandwich: f64,
    /// The trace of the pilot fit.
    trace: f64,
}

impl WithSimd for LocalFrom<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        let Self {
            of,
            rows,
            points,
            out,
        } = self;
        let radius = of.kernel.support_radius();
        let pilot = of.pilot.filter(|h| is_width(*h));
        let (mut block, mut nearest, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        // The rows of the whole block are looked up once, unless its lanes use other ones.
        let reach = radius.map(|r| r * pilot.map_or(of.h, |h| h.max(of.h)));
        let rows = if rows_near(rows, points, reach, &mut block) {
            &block[..]
        } else {
            rows
        };
        let spread = reach.is_some_and(|reach| points[points.len() - 1] - points[0] > reach);
        let split = |h: f64| spread || radius.is_some() && reach != radius.map(|r| r * h);
        for (points, out) in points.chunks(LANES).zip(out.chunks_mut(LANES)) {
            let x0 = lane_of(points);
            let reach = radius.map(|r| r * of.h);
            let k = of.degree + 1;
            let main = {
                let rows = if split(of.h) && rows_near(rows, points, reach, &mut nearest) {
                    &nearest[..]
                } else {
                    rows
                };
                if pilot.is_some() {
                    moments::<true>(k, rows, &x0, of.h, of.kernel, &mut kept)
                } else {
                    moments::<false>(k, rows, &x0, of.h, of.kernel, &mut kept)
                }
            };
            let mut again = [false; LANES];
            let mut sandwich = [None; LANES];
            for (l, out) in out.iter_mut().enumerate() {
                *out = (None, None);
                let Some(point) = main.point(l, k) else {
                    again[l] = true;
                    continue;
                };
                if main.count[l] < 2.0 {
                    continue;
                }
                let inverse = invsym_stata(&point.a, k, &[0]);
                let v: f64 = (0..k).map(|j| inverse[j] * point.rhs[j]).sum();
                out.0 = v.is_finite().then_some(v);
                if pilot.is_some() && out.0.is_some() {
                    let s = mat_mul(&mat_mul(&inverse, &point.b2, k), &inverse, k)[0];
                    sandwich[l] = (s.is_finite() && s >= 0.0).then_some(s);
                }
            }
            if let Some(h) = pilot
                && sandwich.iter().any(Option::is_some)
            {
                let reach = radius.map(|r| r * h);
                let rows = if split(h) && rows_near(rows, points, reach, &mut nearest) {
                    &nearest[..]
                } else {
                    rows
                };
                let k = k + 2;
                let sums = moments::<true>(k, rows, &x0, h, of.kernel, &mut kept);
                let mut beta = [[0.0; LANES]; MOST_TERMS];
                let mut pilots: [Option<Pilot>; LANES] = from_fn(|_| None);
                for l in 0..out.len() {
                    let Some(sandwich) = sandwich[l] else {
                        continue;
                    };
                    let Some(point) = sums.point(l, k) else {
                        again[l] = true;
                        continue;
                    };
                    if sums.count[l] < 2.0 {
                        continue;
                    }
                    let inverse = invsym_stata(&point.a, k, &[0]);
                    for (i, beta) in beta[..k].iter_mut().enumerate() {
                        beta[l] = (0..k).map(|j| inverse[i * k + j] * point.rhs[j]).sum();
                    }
                    let m = mat_mul(&inverse, &point.b2, k);
                    let trace = (0..k).map(|i| m[i * k + i]).sum();
                    pilots[l] = Some(Pilot { sandwich, trace });
                }
                let (squares, total) = residuals(rows, &kept, &x0, &beta[..k]);
                for (l, out) in out.iter_mut().enumerate() {
                    let Some(Pilot { sandwich, trace }) = pilots[l] else {
                        continue;
                    };
                    if !(squares[l].is_finite() && total[l].is_finite()) {
                        again[l] = true;
                        continue;
                    }
                    let denom = total[l] - trace;
                    if denom > 0.0 && denom.is_finite() {
                        let var = squares[l] / denom * sandwich;
                        out.1 = (var.is_finite() && var >= 0.0).then(|| var.sqrt());
                    }
                }
            }
            for (l, out) in out.iter_mut().enumerate() {
                if again[l] {
                    *out = of.at(x0[l]);
                }
            }
        }
    }
}

// =============================================================================================
// kdensity
// =============================================================================================

/// How the distance of a point to a value is measured in bandwidths.
#[derive(Clone, Copy)]
pub(super) enum Distance {
    /// `(x - v) * (1 / h)`, over the values in their order of size, of each point only those that
    /// its kernel reaches.
    Times(f64),
    /// `(x - v) / h`, over all values as they stand in the data.
    Over(f64),
}

impl Distance {
    #[inline(always)]
    fn of(self, x: f64, v: f64) -> f64 {
        match self {
            Self::Times(inverse) => (x - v) * inverse,
            Self::Over(h) => (x - v) / h,
        }
    }
}

/// A value and its weight, which is 1 for a plain number.
pub(super) trait Weighted: Row {
    fn weight(self) -> f64;
}

impl Weighted for f64 {
    #[inline(always)]
    fn weight(self) -> f64 {
        1.0
    }
}

impl Weighted for [f64; 2] {
    #[inline(always)]
    fn weight(self) -> f64 {
        self[1]
    }
}

/// Sums of kernel weights around points.
pub(super) struct KernelSums<'a, R> {
    /// In the order of the values for [`Distance::Times`] if the kernel ends.
    pub(super) rows: &'a [R],
    pub(super) h: f64,
    pub(super) distance: Distance,
    pub(super) kernel: Kernel,
}

impl<R: Weighted> KernelSums<'_, R> {
    /// The rows that point `x` uses.
    fn window(&self, x: f64) -> (usize, usize) {
        match (self.distance, self.kernel.support_radius()) {
            (Distance::Times(_), Some(radius)) => {
                let half = radius * self.h * (1.0 + 1e-12);
                let lo = self.rows.partition_point(|row| row.place() < x - half);
                let end = self.rows.partition_point(|row| row.place() <= x + half);
                (lo, end.max(lo))
            }
            _ => (0, self.rows.len()),
        }
    }

    fn at(&self, x: f64) -> f64 {
        let (lo, end) = self.window(x);
        self.rows[lo..end]
            .iter()
            .map(|row| row.weight() * self.kernel.eval(self.distance.of(x, row.place())))
            .sum()
    }

    /// The sums around all of `xs`.
    pub(super) fn all(&self, xs: &[f64], threads: usize) -> Vec<f64> {
        let (points, place) = different_points(xs);
        let mut sums = vec![0.0; points.len()];
        let pairs = points.len().saturating_mul(self.rows.len());
        in_blocks(threads, pairs, MOST_POINTS, &mut sums, |first, out| {
            let points = &points[first..first + out.len()];
            if points.iter().all(|x| x.is_finite()) {
                Arch::new().dispatch(SumsFrom {
                    of: self,
                    points,
                    out,
                });
            } else {
                for (sum, &x) in out.iter_mut().zip(points) {
                    *sum = self.at(x);
                }
            }
        });
        place.into_iter().map(|i| sums[i]).collect()
    }
}

struct SumsFrom<'a, R> {
    of: &'a KernelSums<'a, R>,
    points: &'a [f64],
    out: &'a mut [f64],
}

impl<R: Weighted> WithSimd for SumsFrom<'_, R> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self { of, points, out } = self;
        let reach = of.kernel.support_radius().map(|r| r * of.h);
        let windows = matches!(of.distance, Distance::Times(_)) && reach.is_some();
        let mut near = Vec::new();
        for (points, out) in points.chunks(LANES).zip(out.chunks_mut(LANES)) {
            let x = lane_of(points);
            if !windows {
                let rows = if rows_near(of.rows, points, reach, &mut near) {
                    &near[..]
                } else {
                    of.rows
                };
                let sums = of.sums(simd, rows, &x, None);
                out.copy_from_slice(&sums[..out.len()]);
                continue;
            }
            let own = x.map(|x| of.window(x));
            let (start, end) = (own[0].0, own[LANES - 1].1);
            let total: usize = own.iter().map(|(lo, end)| end - lo).sum();
            if end - start > total {
                // The points have few rows in common.
                for (sum, &x) in out.iter_mut().zip(points) {
                    *sum = of.at(x);
                }
                continue;
            }
            let own = own.map(|(lo, end)| (lo - start, end - start));
            let sums = of.sums(simd, &of.rows[start..end], &x, Some(own));
            out.copy_from_slice(&sums[..out.len()]);
        }
    }
}

impl<R: Weighted> KernelSums<'_, R> {
    /// The sums over `rows` around the points `x`, for each only over the rows of its own window.
    #[inline(always)]
    fn sums<S: Simd>(
        &self,
        simd: S,
        rows: &[R],
        x: &Lane,
        own: Option<[(usize, usize); LANES]>,
    ) -> Lane {
        // The sum of no numbers is a negative zero, to which another one adds nothing. Rows out of
        // reach were left out of an addition over all values, whose zeros are positive.
        let nothing = simd.splat_f64s(-0.0);
        let left_out = own.is_none() && self.kernel.support_radius().is_some();
        let mut sums = Wide::<S>([nothing; LANES]);
        if left_out {
            sums = Wide::of(simd, &[0.0; LANES]);
        }
        let own = own.unwrap_or([(0, rows.len()); LANES]);
        // The rows that all points use.
        let (lo, end) = (own[LANES - 1].0, own[0].1);
        let from = Wide::of(simd, &own.map(|w| w.0 as f64)).0;
        let to = Wide::of(simd, &own.map(|w| w.1 as f64)).0;
        let mut values = [[0.0; LANES]; ROWS_AT_ONCE];
        for (chunk, rows) in rows.chunks(ROWS_AT_ONCE).enumerate() {
            let values = &mut values[..rows.len()];
            match self.distance {
                Distance::Times(inverse) => {
                    for (z, row) in values.iter_mut().zip(rows) {
                        *z = from_fn(|l| (x[l] - row.place()) * inverse);
                    }
                }
                Distance::Over(h) => {
                    for (z, row) in values.iter_mut().zip(rows) {
                        *z = from_fn(|l| (x[l] - row.place()) / h);
                    }
                }
            }
            weigh(self.kernel, values);
            let first = chunk * ROWS_AT_ONCE;
            if first >= lo && first + rows.len() <= end {
                for (kv, row) in values.iter().zip(rows) {
                    let w = simd.splat_f64s(row.weight());
                    let kv = &S::as_simd_f64s(kv).0[..Wide::<S>::USED];
                    for (sum, kv) in sums.0.iter_mut().zip(kv) {
                        *sum = simd.add_f64s(*sum, simd.mul_f64s(w, *kv));
                    }
                }
            } else {
                for (i, (kv, row)) in values.iter().zip(rows).enumerate() {
                    let j = simd.splat_f64s((first + i) as f64);
                    let w = simd.splat_f64s(row.weight());
                    let kv = S::as_simd_f64s(kv).0;
                    for r in 0..Wide::<S>::USED {
                        let after = simd.less_than_or_equal_f64s(from[r], j);
                        let inside = simd.and_m64s(after, simd.less_than_f64s(j, to[r]));
                        let term = simd.select_f64s(inside, simd.mul_f64s(w, kv[r]), nothing);
                        sums.0[r] = simd.add_f64s(sums.0[r], term);
                    }
                }
            }
        }
        sums.lane()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KERNELS: [Kernel; 8] = [
        Kernel::Epanechnikov,
        Kernel::Gaussian,
        Kernel::Biweight,
        Kernel::Epan2,
        Kernel::Cosine,
        Kernel::Parzen,
        Kernel::Rectangle,
        Kernel::Triangle,
    ];

    /// `n` numbers without a pattern between -1 and 1.
    fn numbers(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        std::iter::repeat_with(next).take(n).collect()
    }

    /// Places of rows: spread, tied, far from zero, tiny, and with outliers.
    fn places(n: usize) -> [Vec<f64>; 5] {
        let x = numbers(n, 17);
        let outlier = |(i, x): (usize, &f64)| if i % 41 == 7 { x * 1e6 } else { *x };
        [
            x.clone(),
            x.iter().map(|x| (x * 4.0).round()).collect(),
            x.iter().map(|x| 2000.0 + x).collect(),
            x.iter().map(|x| x * 1e-160).collect(),
            x.iter().enumerate().map(outlier).collect(),
        ]
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        let bits = |v: &f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
        values.iter().map(bits).collect()
    }

    #[test]
    fn running_lines_have_the_bits_of_one_point_after_the_other() {
        for n in [3, 7, 8, 9, 40, 203] {
            let y = numbers(n, 5);
            for x in places(n) {
                let mut points: Vec<(f64, f64)> = x.into_iter().zip(y.iter().copied()).collect();
                points.sort_by(|a, b| a.0.total_cmp(&b.0));
                for half in [0, 1, 3, 9, n / 3, n / 2, n] {
                    for (mean, noweight) in [(false, false), (true, false), (false, true)] {
                        let lines = RunningLines {
                            points: &points,
                            half,
                            mean,
                            noweight,
                        };
                        let one: Vec<f64> = (0..n).map(|i| lines.at(i)).collect();
                        assert_eq!(bits(&lines.all(1)), bits(&one), "{n} rows, half {half}");
                    }
                }
            }
        }
    }

    #[test]
    fn local_polynomials_have_the_bits_of_one_point_after_the_other() {
        let n = 150;
        let (y, w) = (numbers(n, 5), numbers(n, 6));
        for (case, x) in places(n).into_iter().enumerate() {
            let mut sample: Vec<(f64, f64, f64)> =
                (0..n).map(|i| (x[i], y[i], w[i] + 0.9)).collect();
            let xs: Vec<f64> = x.iter().step_by(3).copied().chain([x[4], 0.0]).collect();
            for (i, kernel) in KERNELS.into_iter().enumerate() {
                for (h, pilot) in [
                    (0.4, None),
                    (0.02, Some(0.7)),
                    (1.5, Some(0.3)),
                    (0.5, Some(f64::NAN)),
                ] {
                    let h = if case == 3 { h * 1e-160 } else { h };
                    let pilot = pilot.map(|p| if case == 3 { p * 1e-160 } else { p });
                    // One of the rows overflows.
                    sample[n - 1].1 = if i % 3 == 2 { 1e308 } else { y[n - 1] };
                    let fits = LocalPolynomials {
                        sample: &sample,
                        h,
                        pilot,
                        degree: (i + case) % 5,
                        kernel,
                    };
                    let pair = |fit: Local| (fit.0.map(f64::to_bits), fit.1.map(f64::to_bits));
                    let all: Vec<_> = fits.all(&xs, 1).into_iter().map(pair).collect();
                    let one: Vec<_> = xs.iter().map(|&x0| pair(fits.at(x0))).collect();
                    assert_eq!(all, one, "case {case}, {kernel:?}, h {h}, pilot {pilot:?}");
                    assert!(one.iter().any(|fit| fit.0.is_some()));
                }
            }
        }
    }

    #[test]
    fn densities_have_the_bits_of_one_point_after_the_other() {
        let n = 200;
        let w = numbers(n, 6);
        for (case, x) in places(n).into_iter().enumerate() {
            // Points between the rows, on them, out of reach and in any order.
            let xs = [-90.0, 0.3, 1999.4, 3.0, 5e5, -0.7];
            let xs: Vec<f64> = x.iter().step_by(2).copied().chain(xs).collect();
            for kernel in KERNELS {
                for h in [0.3, 0.01, 40.0] {
                    let h = if case == 3 { h * 1e-160 } else { h };
                    let mut rows: Vec<[f64; 2]> = (0..n).map(|i| [x[i], w[i] + 0.9]).collect();
                    check_sums(&rows, h, Distance::Over(h), kernel, &xs);
                    rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    check_sums(&rows, h, Distance::Times(1.0 / h), kernel, &xs);
                    let values: Vec<f64> = rows.iter().map(|row| row[0]).collect();
                    check_sums(&values, h, Distance::Times(1.0 / h), kernel, &xs);
                }
            }
        }
    }

    fn check_sums<R: Weighted>(rows: &[R], h: f64, distance: Distance, kernel: Kernel, xs: &[f64]) {
        let sums = KernelSums {
            rows,
            h,
            distance,
            kernel,
        };
        let one: Vec<f64> = xs.iter().map(|&x| sums.at(x)).collect();
        assert_eq!(bits(&sums.all(xs, 1)), bits(&one), "{kernel:?}, h {h}");
    }

    /// Blocks of points on several threads.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn threads_change_nothing() {
        let n = 3000;
        let (x, y) = (numbers(n, 17), numbers(n, 5));
        let mut points: Vec<(f64, f64)> = x.iter().copied().zip(y).collect();
        let sample: Vec<(f64, f64, f64)> = points.iter().map(|p| (p.0, p.1, 1.0)).collect();
        let fits = LocalPolynomials {
            sample: &sample,
            h: 0.2,
            pilot: Some(0.3),
            degree: 0,
            kernel: Kernel::Epanechnikov,
        };
        let one = fits.all(&x, 1);
        assert_eq!(fits.all(&x, 4), one);
        assert!(one.iter().all(|fit| fit.0.is_some() && fit.1.is_some()));
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let lines = RunningLines {
            points: &points,
            half: 1000,
            mean: false,
            noweight: false,
        };
        assert_eq!(bits(&lines.all(4)), bits(&lines.all(1)));
        let sums = KernelSums {
            rows: &x[..],
            h: 0.2,
            distance: Distance::Over(0.2),
            kernel: Kernel::Gaussian,
        };
        assert_eq!(bits(&sums.all(&x, 4)), bits(&sums.all(&x, 1)));
    }
}
