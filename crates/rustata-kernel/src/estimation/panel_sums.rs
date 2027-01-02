//! Likelihoods that are a sum over panels or clusters, on several threads.
//!
//! A panel stands for itself, so several of them are computed at the same time. Their results are
//! added up in the order of the panels, and a matrix is shared out by its rows, so that each cell is
//! the sum that one loop over the panels gives: the bits do not depend on the number of threads.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) use rustata_mata::outer_sums::{Cells, add_rows_by_node};
use rustata_mata::outer_sums::{Outer, OuterRows};

use crate::estimation::design_rows::balanced_ranges;
use crate::estimation::heavy_math::neg_hessian_from_grad;
use crate::parallel::for_each_task;

/// Evaluations of an observation, one for each quadrature point, that are worth a task: 0.1 to 0.3 ms.
const TASK_POINTS: usize = 3_072;

/// Evaluations that are worth waking up other threads, which takes some time on a busy machine.
const SHARED_POINTS: usize = 8 * TASK_POINTS;

/// Products added to a matrix that are worth a task.
const TASK_PRODUCTS: usize = 1_048_576;

/// Columns that are not worth taking several products at a time.
const NARROW: usize = 6;

/// Products of whole rows that take the time of one product that picks its cell.
const PICKED: f64 = 16.0;

/// Vectors that tell whether it is worth looking for the zeros of all.
const LOOKED_AT: usize = 64;

/// Numbers that the panels of a share keep until they are added up.
const SHARE_NUMBERS: usize = 32_768;

/// Shares that do not depend on the number of threads, and the numbers that they may keep together.
const FIXED_SHARES: usize = 128;
const FIXED_NUMBERS: usize = 8_388_608;

/// Rows that a thread computes before they are added up.
const SHARE_ROWS: usize = 1_024;

/// Rows of a likelihood without panels that are worth waking up other threads.
const SHARED_ROWS: usize = 16 * SHARE_ROWS;

/// Panels (or clusters, or rows) in ranges of neighbours, each a task for a thread.
pub(crate) struct PanelShares {
    /// Of the session.
    threads: usize,
    /// Evaluations of all panels.
    points: usize,
    /// There is enough to compute for more than one.
    shared: bool,
    shares: Vec<Range<usize>>,
}

impl PanelShares {
    /// For panels of these `sizes` with `points` quadrature points, of which each keeps
    /// `numbers(size)` numbers until they are added up.
    pub(crate) fn new(
        threads: usize,
        sizes: impl Iterator<Item = usize>,
        points: usize,
        numbers: impl Fn(usize) -> usize,
    ) -> Self {
        let mut kept = 0;
        let mut look = |size| {
            kept += numbers(size);
            // A panel costs something beside its observations.
            (size + 2) * points
        };
        let costs: Vec<usize> = sizes.map(&mut look).collect();
        let points: usize = costs.iter().sum();
        let shared = threads > 1 && points >= SHARED_POINTS;
        let parts = if shared {
            (points / TASK_POINTS).min(4 * threads)
        } else {
            1
        };
        Self {
            threads,
            points,
            shared,
            shares: balanced_ranges(&costs, parts.max(kept.div_ceil(SHARE_NUMBERS))),
        }
    }

    /// As [`Self::new`], but with the same shares for any number of `threads`: what a share adds up
    /// by itself, `sums` numbers, has the same bits then.
    pub(crate) fn fixed(
        threads: usize,
        sizes: impl Iterator<Item = usize>,
        points: usize,
        sums: usize,
    ) -> Self {
        let costs: Vec<usize> = sizes.map(|size| (size + 2) * points).collect();
        let points: usize = costs.iter().sum();
        let most = (FIXED_NUMBERS / sums.max(1)).clamp(1, FIXED_SHARES);
        Self {
            threads,
            points,
            shared: threads > 1 && points >= SHARED_POINTS,
            shares: balanced_ranges(&costs, (points / TASK_POINTS).clamp(1, most)),
        }
    }

    /// For `n` rows of a likelihood without panels.
    pub(crate) fn rows(threads: usize, n: usize) -> Self {
        let starts = (0..n).step_by(SHARE_ROWS);
        Self {
            threads,
            points: n,
            shared: threads > 1 && n >= SHARED_ROWS,
            shares: starts.map(|i| i..n.min(i + SHARE_ROWS)).collect(),
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// Computes `f` for every share, some shares at a time, and hands these over in order. `None` as
    /// soon as one of them is.
    pub(crate) fn for_each_group<T: Send>(
        &self,
        f: impl Fn(Range<usize>) -> Option<T> + Sync,
        mut take: impl FnMut(Vec<T>),
    ) -> Option<()> {
        if !self.shared {
            let mut shares = self.shares.iter().cloned();
            return shares.try_for_each(|share| f(share).map(|result| take(vec![result])));
        }
        let failed = AtomicBool::new(false);
        for group in self.shares.chunks(4 * self.threads) {
            let mut results: Vec<Option<T>> = group.iter().map(|_| None).collect();
            let tasks = group.iter().zip(&mut results).collect();
            for_each_task(self.threads, tasks, |(share, result)| {
                if !failed.load(Ordering::Relaxed) {
                    *result = f(share.clone());
                    failed.fetch_or(result.is_none(), Ordering::Relaxed);
                }
            });
            take(results.into_iter().collect::<Option<_>>()?);
        }
        Some(())
    }

    /// Computes `f` for every panel and hands the results over in order. `None` as soon as one of
    /// them is.
    pub(crate) fn for_each<T: Send>(
        &self,
        f: impl Fn(usize) -> Option<T> + Sync,
        mut take: impl FnMut(T),
    ) -> Option<()> {
        if !self.shared {
            let mut panels = self.shares.iter().cloned().flatten();
            return panels.try_for_each(|panel| f(panel).map(&mut take));
        }
        self.for_each_group(
            |share| share.map(&f).collect::<Option<Vec<T>>>(),
            |group| group.into_iter().flatten().for_each(&mut take),
        )
    }

    /// The results of all panels.
    pub(crate) fn map<T: Send>(&self, f: impl Fn(usize) -> Option<T> + Sync) -> Option<Vec<T>> {
        let mut all = Vec::with_capacity(self.shares.last().map_or(0, |share| share.end));
        self.for_each(f, |value| all.push(value))?;
        Some(all)
    }

    /// The sum of log likelihoods and gradients of `p` numbers.
    pub(crate) fn sum(
        &self,
        p: usize,
        f: impl Fn(usize) -> Option<(f64, Vec<f64>)> + Sync,
    ) -> Option<(f64, Vec<f64>)> {
        let (mut ll, mut grad) = (0.0, vec![0.0; p]);
        self.for_each(f, |(one, own): (f64, Vec<f64>)| {
            ll += one;
            grad.iter_mut().zip(&own).for_each(|(sum, g)| *sum += g);
        })?;
        Some((ll, grad))
    }

    /// The results of `f` for `0..n`, where each takes a pass over all panels.
    pub(crate) fn side_by_side(
        &self,
        n: usize,
        f: impl Fn(usize) -> Option<f64> + Sync,
    ) -> Option<Vec<f64>> {
        if self.threads == 1 || n * self.points < SHARED_POINTS {
            return (0..n).map(f).collect();
        }
        let mut all = vec![None; n];
        for_each_task(
            self.threads,
            all.iter_mut().enumerate().collect(),
            |(i, own)| {
                *own = f(i);
            },
        );
        all.into_iter().collect()
    }

    /// [`neg_hessian_from_grad`] with the gradients at several points taken at the same time.
    pub(crate) fn neg_hessian(
        &self,
        b: &[f64],
        grad: impl Fn(&[f64]) -> Vec<f64> + Sync,
    ) -> Vec<f64> {
        let p = b.len();
        if self.threads == 1 || 2 * p * self.points < SHARED_POINTS {
            return neg_hessian_from_grad(b, grad);
        }
        let asked = RefCell::new(Vec::with_capacity(2 * p));
        let _ = neg_hessian_from_grad(b, |at| {
            asked.borrow_mut().push((at.to_vec(), Vec::new()));
            vec![0.0; p]
        });
        let mut points = asked.into_inner();
        for_each_task(self.threads, points.iter_mut().collect(), |(at, own)| {
            *own = grad(at);
        });
        let found = RefCell::new(points.into_iter());
        neg_hessian_from_grad(b, |_| {
            let next = found.borrow_mut().next();
            next.expect("asked for before").1
        })
    }
}

/// Whether an optimizer asks for the same parameters again.
pub(crate) fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.iter()
        .map(|v| v.to_bits())
        .eq(b.iter().map(|v| v.to_bits()))
}

/// Matrices `f v v'` that a negative Hessian is the sum of. They go into the first `k` rows and
/// columns of a matrix with rows of `stride` cells, one after the other.
pub(crate) struct Outers<'a> {
    threads: usize,
    k: usize,
    stride: usize,
    cells: Cells,
    terms: Vec<Outer<'a>>,
}

impl<'a> Outers<'a> {
    pub(crate) fn new(threads: usize, k: usize, stride: usize, cells: Cells) -> Self {
        Self {
            threads,
            k,
            stride,
            cells,
            terms: Vec::new(),
        }
    }

    /// Adds `(f * v[a]) * v[c]` to `h[a * stride + c]`, now or in [`Self::finish`].
    pub(crate) fn push(&mut self, h: &mut [f64], f: f64, v: &'a [f64]) {
        if self.k == 0 {
            return;
        }
        if self.k >= NARROW {
            self.terms.push(Outer { f, v });
            return;
        }
        let v = &v[..self.k];
        for (a, (row, va)) in h.chunks_mut(self.stride).zip(v).enumerate() {
            let from = match self.cells {
                Cells::Upper if *va == 0.0 => continue,
                Cells::Upper => a,
                Cells::All => 0,
            };
            let f = f * va;
            let cells = row[from..].iter_mut().zip(&v[from..]);
            cells.for_each(|(out, v)| *out += f * v);
        }
    }

    pub(crate) fn finish(self, h: &mut [f64]) {
        if self.terms.is_empty() {
            return;
        }
        let (k, stride, cells) = (self.k, self.stride, self.cells);
        if let Some(terms) = NonzeroTerms::of(&self.terms, k, cells) {
            return terms.add(h, stride, self.threads);
        }
        let costs: Vec<usize> = (0..k)
            .map(|a| if cells == Cells::All { k } else { k - a })
            .collect();
        let products = costs.iter().sum::<usize>().saturating_mul(self.terms.len());
        let mut left = h;
        let mut tasks = Vec::new();
        for a in balanced_ranges(&costs, (products / TASK_PRODUCTS).clamp(1, self.threads)) {
            let h;
            (h, left) = left.split_at_mut((a.len() * stride).min(left.len()));
            tasks.push(OuterRows {
                terms: &self.terms,
                a,
                k,
                h,
                stride,
                cells,
            });
        }
        for_each_task(self.threads, tasks, OuterRows::add);
    }
}

/// The terms of [`Outers`] without the zeros of their vectors.
///
/// A cell adds the same products in the same order, and a sum that starts at zero does not change by
/// adding zero. Zero times a number that is not finite is not zero: such a vector keeps its zeros.
struct NonzeroTerms {
    cells: Cells,
    /// The factors, and where the numbers of each vector start.
    f: Vec<f64>,
    starts: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
    /// The products in each row of the matrix.
    costs: Vec<f64>,
}

impl NonzeroTerms {
    /// `None` if the products of whole rows take less time.
    fn of(terms: &[Outer<'_>], k: usize, cells: Cells) -> Option<Self> {
        let most = |terms: usize| terms as f64 * (k as f64).powi(2) / PICKED;
        let some = terms.iter().step_by(terms.len().div_ceil(LOOKED_AT));
        let (looked_at, products) = some.fold((0, 0.0), |(looked_at, products), term| {
            let found = term.v[..k].iter().filter(|v| **v != 0.0).count();
            (looked_at + 1, products + (found as f64).powi(2))
        });
        if products > most(looked_at) {
            return None;
        }
        let mut all = Self {
            cells,
            f: Vec::with_capacity(terms.len()),
            starts: Vec::with_capacity(terms.len() + 1),
            columns: Vec::new(),
            values: Vec::new(),
            costs: vec![0.0; k],
        };
        let mut products = 0.0;
        for term in terms {
            let v = &term.v[..k];
            let first = all.columns.len();
            let mut largest = 0.0_f64;
            for (at, some) in (0..).step_by(8).zip(v.chunks(8)) {
                if !some.iter().fold(false, |any, v| any | (*v != 0.0)) {
                    continue;
                }
                for (c, v) in (at..).zip(some).filter(|(_, v)| **v != 0.0) {
                    all.columns.push(c);
                    all.values.push(*v);
                    largest = largest.max(if v.is_nan() { f64::INFINITY } else { v.abs() });
                }
            }
            if !(term.f * largest).is_finite() {
                all.columns.truncate(first);
                all.columns.extend(0..k as u32);
                all.values.truncate(first);
                all.values.extend(v);
            }
            let found = all.columns.len() - first;
            products += (found as f64).powi(2);
            if products > most(terms.len()) {
                return None;
            }
            for (at, a) in all.columns[first..].iter().enumerate() {
                let left_out = if cells == Cells::All { 0 } else { at };
                all.costs[*a as usize] += (found - left_out) as f64;
            }
            all.f.push(term.f);
            all.starts.push(first);
        }
        all.starts.push(all.columns.len());
        Some(all)
    }

    fn add(&self, h: &mut [f64], stride: usize, threads: usize) {
        let products: f64 = self.costs.iter().sum();
        let parts = (products * PICKED / TASK_PRODUCTS as f64).clamp(1.0, threads as f64);
        // In millionths, because the number of products may be too large for a `usize`.
        let cost = |n: &f64| 1 + (1e6 * n / products) as usize;
        let costs: Vec<usize> = self.costs.iter().map(cost).collect();
        let mut left = h;
        let mut tasks = Vec::new();
        for a in balanced_ranges(&costs, parts as usize) {
            let h;
            (h, left) = left.split_at_mut((a.len() * stride).min(left.len()));
            tasks.push((a, h));
        }
        for_each_task(threads, tasks, |(a, h)| self.add_rows(a, h, stride));
    }

    /// The rows `a` of the matrix, which `h` starts at.
    fn add_rows(&self, a: Range<usize>, h: &mut [f64], stride: usize) {
        for (f, at) in self.f.iter().zip(self.starts.windows(2)) {
            let (columns, values) = (&self.columns[at[0]..at[1]], &self.values[at[0]..at[1]]);
            let first = columns.partition_point(|c| (*c as usize) < a.start);
            for (at, (row, v)) in columns.iter().zip(values).enumerate().skip(first) {
                let row = *row as usize;
                if row >= a.end {
                    break;
                }
                let from = match self.cells {
                    Cells::Upper if *v == 0.0 => continue,
                    Cells::Upper => at,
                    Cells::All => 0,
                };
                let f = f * v;
                let out = &mut h[(row - a.start) * stride..];
                for (c, v) in columns[from..].iter().zip(&values[from..]) {
                    out[*c as usize] += f * v;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that lose bits when their sum is taken in another order.
    fn uneven(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            state >> 33
        };
        (0..n)
            .map(|_| match next() % 9 {
                0 => 0.0,
                1 => -0.0,
                k => ((next() as f64) / 2f64.powi(31) - 0.5) * 10f64.powi(k as i32 - 5),
            })
            .collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn panels_come_back_in_order_and_stop_at_a_failure() {
        for threads in [1, 2, 4, 7] {
            for panels in [0, 1, 2, 50, 3_000] {
                for numbers in [0, 40, 100_000] {
                    let sizes = (0..panels).map(|i| if i == 1 { 9_000 } else { i % 5 });
                    let shares = PanelShares::new(threads, sizes, 7, |_| numbers);
                    let all = shares.map(Some).unwrap();
                    assert!(all.into_iter().eq(0..panels));
                    let values = uneven(panels * 3, 5);
                    let (ll, grad) = shares
                        .sum(3, |i| Some((values[i], values[i * 3..][..3].to_vec())))
                        .unwrap();
                    let mut plain = [0.0; 4];
                    for i in 0..panels {
                        plain[3] += values[i];
                        (0..3).for_each(|j| plain[j] += values[i * 3 + j]);
                    }
                    assert_eq!(ll.to_bits(), plain[3].to_bits());
                    assert_eq!(bits(&grad), bits(&plain[..3]));
                    if panels > 0 {
                        let last = panels - 1;
                        assert!(shares.map(|i| (i != last).then_some(i)).is_none());
                        assert!(shares.map(|i| (i != 0).then_some(i)).is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn sums_have_the_bits_of_the_plain_loops() {
        for (n, k, stride) in [
            (1, 1, 1),
            (3, 2, 4),
            (67, 5, 5),
            (130, 9, 11),
            (700, 23, 24),
            // Enough for several threads.
            (9_000, 23, 24),
        ] {
            let (f, x) = (uneven(n, 3), uneven(n * stride, 7));
            let terms: Vec<(f64, &[f64])> = f.iter().copied().zip(x.chunks_exact(stride)).collect();
            for cells in [Cells::Upper, Cells::All] {
                let mut plain = vec![0.0; stride * stride];
                for (f, v) in &terms {
                    for a in 0..k {
                        if cells == Cells::Upper && v[a] == 0.0 {
                            continue;
                        }
                        let from = if cells == Cells::All { 0 } else { a };
                        for c in from..k {
                            plain[a * stride + c] += f * v[a] * v[c];
                        }
                    }
                }
                for threads in [1, 2, 5] {
                    let mut h = vec![0.0; stride * stride];
                    for terms in [&terms[..n / 3], &terms[n / 3..]] {
                        let mut sum = Outers::new(threads, k, stride, cells);
                        terms.iter().for_each(|(f, v)| sum.push(&mut h, *f, v));
                        sum.finish(&mut h);
                    }
                    assert_eq!(bits(&h), bits(&plain), "{n} terms, {k} columns");
                }
            }
            let rows: Vec<usize> = (0..n).rev().collect();
            let factors = uneven(n * 3, 13);
            let mut plain = vec![0.0; 3 * (stride + 2)];
            let mut out = plain.clone();
            for (node, out) in plain.chunks_exact_mut(stride + 2).enumerate() {
                for (i, &row) in rows.iter().enumerate() {
                    for j in 0..stride {
                        out[j] += factors[node * n + i] * x[row * stride + j];
                    }
                }
            }
            add_rows_by_node(&mut out, stride + 2, &factors, (&x, stride), &rows);
            assert_eq!(bits(&out), bits(&plain));
        }
    }

    #[test]
    fn sums_without_zeros_have_the_bits_of_the_plain_loops() {
        // Sums of whole rows and of picked cells.
        let mut found = [0, 0];
        for (n, k, stride) in [
            (1, 9, 9),
            (60, 6, 7),
            (70, 30, 33),
            (3_000, 90, 91),
            // Enough for several threads.
            (30_000, 30, 31),
        ] {
            // Dummies between two dense columns and a sum of several. Every fourth vector has no dummy.
            let (f, dense) = (uneven(n, 3), uneven(n * 2, 7));
            let mut x = vec![0.0; n * stride];
            for (i, row) in x.chunks_exact_mut(stride).enumerate() {
                row[0] = dense[i];
                row[k - 1] = dense[n + i];
                // Not a number of the vector if the rows are longer.
                row[stride - 1] = dense[n + i];
                if i % 4 > 0 {
                    row[1 + i * i % (k - 1)] = if i % 3 == 0 { -0.7 } else { 1.0 };
                }
                row[1 + i % (k - 1)] = if i % 5 == 0 {
                    -0.0
                } else {
                    row[1 + i % (k - 1)]
                };
            }
            for (kind, odd) in [0.0, f64::INFINITY, f64::NAN, 1e200, 0.0]
                .into_iter()
                .enumerate()
            {
                let (mut f, mut x) = (f.clone(), x.clone());
                match kind {
                    1 | 2 => f[n / 2] = odd,
                    3 => (f[n / 3], x[n / 3 * stride]) = (odd, odd),
                    // Too few zeros, but not in the vectors that are looked at first.
                    4 => (x.chunks_exact_mut(stride).enumerate())
                        .filter(|(i, _)| !i.is_multiple_of(n.div_ceil(LOOKED_AT)))
                        .for_each(|(_, row)| row.fill(0.3)),
                    _ => {}
                }
                let terms: Vec<Outer<'_>> = (f.iter().zip(x.chunks_exact(stride)))
                    .map(|(f, v)| Outer { f: *f, v })
                    .collect();
                for cells in [Cells::Upper, Cells::All] {
                    let mut plain = vec![0.0; k * stride];
                    for Outer { f, v } in &terms {
                        for a in (0..k).filter(|&a| cells == Cells::All || v[a] != 0.0) {
                            for c in if cells == Cells::All { 0 } else { a }..k {
                                plain[a * stride + c] += f * v[a] * v[c];
                            }
                        }
                    }
                    found[usize::from(NonzeroTerms::of(&terms, k, cells).is_some())] += 1;
                    for threads in [1, 2, 5] {
                        let mut h = vec![0.0; k * stride];
                        let mut sum = Outers::new(threads, k, stride, cells);
                        (terms.iter()).for_each(|term| sum.push(&mut h, term.f, term.v));
                        sum.finish(&mut h);
                        let same = (h.iter().zip(&plain)).all(|(h, plain)| {
                            h.to_bits() == plain.to_bits() || h.is_nan() && plain.is_nan()
                        });
                        assert!(same, "{n} terms, {k} columns, {kind}, {threads} threads");
                    }
                }
            }
        }
        assert_eq!(found, [22, 28]);
    }

    #[test]
    fn a_model_without_regressors_adds_nothing() {
        let mut sum = Outers::new(1, 0, 0, Cells::All);
        sum.push(&mut [], 2.0, &[]);
        sum.finish(&mut []);
        let mut h = vec![0.5; 4];
        let mut sum = Outers::new(1, 0, 2, Cells::Upper);
        sum.push(&mut h, 2.0, &[1.0, 1.0]);
        sum.finish(&mut h);
        assert_eq!(h, [0.5; 4]);
    }

    #[test]
    fn gradients_taken_at_the_same_time_give_the_same_hessian() {
        let b = [0.3, -2.0, 1e-7, 40.0];
        let grad = |at: &[f64]| -> Vec<f64> {
            let all: f64 = at.iter().map(|v| (v * 1.7).sin()).sum();
            at.iter().map(|v| (v + all).cos() * all).collect()
        };
        for threads in [1, 2, 5] {
            for size in [0, 9_000] {
                let shares = PanelShares::new(threads, [size].into_iter(), 7, |_| 0);
                let neg_h = shares.neg_hessian(&b, grad);
                assert_eq!(bits(&neg_h), bits(&neg_hessian_from_grad(&b, grad)));
            }
        }
    }

    /// Where a term is not a number, a zero in its vector still keeps the row out.
    #[test]
    fn a_zero_keeps_its_row_out_of_the_upper_triangle() {
        for k in [2, NARROW + 1] {
            let mut v = vec![0.0; k];
            v[k - 1] = 2.0;
            let mut h = vec![0.0; k * k];
            let mut sum = Outers::new(1, k, k, Cells::Upper);
            sum.push(&mut h, f64::NAN, &v);
            sum.finish(&mut h);
            let (last, others) = h.split_last().unwrap();
            assert!(others.iter().all(|h| *h == 0.0) && last.is_nan());
        }
    }
}
