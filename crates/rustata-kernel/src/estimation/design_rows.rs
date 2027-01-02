//! Regressor rows of the maximum-likelihood estimators, without their zeros where factor levels
//! make most entries zero.
//!
//! Every method gives the bits of the loop over all columns that it stands for. A sum that starts
//! at 0.0 is never -0.0, so adding a zero product does not change it. Zero times a number that is
//! not finite is not zero: such a row is spelled out.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use faer::traits::pulp::{Arch, Simd, WithSimd};

use crate::estimation::count_censored::{XTX_BLOCK, accumulate_weighted_xtx, add_xtx_block};
use crate::estimation::factor::ExpandedDesignMatrix;
use crate::estimation::ml_common::gather_x;
use crate::estimation::ordered_products::{Cells, FEW_COLS, Products, Table};
use crate::parallel::for_each_task;
use crate::session::StataSession;

/// `n x p` regressor block.
pub(crate) struct DesignRows<'a> {
    n: usize,
    p: usize,
    rows: Rows<'a>,
    /// Threads for [`Self::weighted_xtx`].
    threads: usize,
    /// The last result of [`Self::weighted_xtx_again`].
    last: Mutex<Option<Weighted>>,
}

/// A `p x p` sum over the rows, and the weights that it belongs to.
struct Weighted {
    w: Vec<f64>,
    cells: Vec<f64>,
}

enum Rows<'a> {
    /// All entries, row-major.
    All(Cow<'a, [f64]>),
    Nonzero(NonzeroRows),
}

/// Entries `ptr[i]..ptr[i + 1]` belong to row `i`, in column order. Only `+0.0` is left out.
pub(crate) struct NonzeroRows {
    ptr: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    /// `max |x|`, infinite if an entry is not finite.
    abs_max: f64,
}

/// The threads for the passes over `n` rows, of those that the session may use.
pub(crate) fn likelihood_threads(n: usize, session: &StataSession) -> usize {
    if n < 32_768 { 1 } else { session.processors() }
}

/// Rows that one task takes where the rows of a design are shared out to several threads. In a
/// task, a column is read for all of them before the next one.
pub(crate) const TASK_ROWS: usize = 8_192;

/// Splits `0..cost.len()` into at most `parts` ranges, the most expensive of them as cheap as
/// possible.
pub(crate) fn balanced_ranges(cost: &[usize], parts: usize) -> Vec<Range<usize>> {
    let split = |most: usize| {
        let (mut ranges, mut start, mut sum) = (Vec::new(), 0, 0);
        for (i, &c) in cost.iter().enumerate() {
            if sum + c > most {
                ranges.push(start..i);
                (start, sum) = (i, 0);
            }
            sum += c;
        }
        ranges.push(start..cost.len());
        ranges
    };
    let mut high = cost.iter().sum();
    let mut low = match parts {
        0 | 1 => high,
        _ => cost.iter().copied().max().unwrap_or(0),
    };
    while low < high {
        let middle = low + (high - low) / 2;
        if split(middle).len() <= parts {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    split(high)
}

fn is_stored(v: f64) -> bool {
    v.to_bits() != 0
}

fn max_abs(max: f64, v: f64) -> f64 {
    if v.is_nan() {
        f64::INFINITY
    } else {
        max.max(v.abs())
    }
}

/// Calls `f(k, v)` for each stored `v = col[rows[k]]`, in the order of `k`. `straight` tells that
/// each row is the one after the last.
#[inline]
fn for_each_stored(col: &[f64], rows: &[usize], straight: bool, mut f: impl FnMut(usize, f64)) {
    // A column of a factor is zero in most groups of so few rows.
    const AT_ONCE: usize = 8;
    let mut look = |start: usize, values: &[f64; AT_ONCE]| {
        if values.iter().fold(0, |bits, v| bits | v.to_bits()) != 0 {
            for (k, &v) in values.iter().enumerate() {
                if is_stored(v) {
                    f(start + k, v);
                }
            }
        }
    };
    let (groups, rest) = rows.as_chunks::<AT_ONCE>();
    for (group, rows) in groups.iter().enumerate() {
        let start = group * AT_ONCE;
        match col.get(rows[0]..).and_then(|col| col.first_chunk()) {
            Some(values) if straight => look(start, values),
            _ => look(start, &rows.map(|r| col[r])),
        }
    }
    let mut values = [0.0; AT_ONCE];
    for (v, &r) in values.iter_mut().zip(rest) {
        *v = col[r];
    }
    look(groups.len() * AT_ONCE, &values);
}

/// Ends the places of a column in [`NonzeroRows::gather`]. No place in a task is so large.
const LAST: u16 = u16::MAX;
const _: () = assert!(TASK_ROWS <= LAST as usize);

impl NonzeroRows {
    /// Row `k` holds the entries `columns[c][rows[k]]`. `None` if there are more than `most`.
    pub(crate) fn gather(
        columns: &[&[f64]],
        rows: &[usize],
        most: usize,
        threads: usize,
    ) -> Option<Self> {
        let straight = rows.windows(2).all(|pair| pair[1] == pair[0] + 1);
        let mut ptr = vec![0usize; rows.len() + 1];
        let stored = AtomicUsize::new(0);
        // The places in its task of the entries of each column, one column after the other. The columns
        // are far larger than their entries, so they are read through only once.
        let mut places = vec![Vec::<u16>::new(); rows.len().div_ceil(TASK_ROWS)];
        let tasks = ptr[1..].chunks_mut(TASK_ROWS).zip(rows.chunks(TASK_ROWS));
        let tasks = tasks.zip(&mut places).collect();
        for_each_task(threads, tasks, |((counts, rows), places)| {
            for col in columns {
                let before = places.len();
                for_each_stored(col, rows, straight, |k, _| {
                    counts[k] += 1;
                    places.push(k as u16);
                });
                let here = places.len() - before;
                if stored.fetch_add(here, Ordering::Relaxed) + here > most {
                    return;
                }
                places.push(LAST);
            }
        });
        let stored = stored.into_inner();
        if stored > most {
            return None;
        }
        for i in 0..rows.len() {
            ptr[i + 1] += ptr[i];
        }

        let mut cols = vec![0u32; stored];
        let mut vals = vec![0.0; stored];
        let mut maxima = vec![0.0; rows.len().div_ceil(TASK_ROWS)];
        let (mut cols_left, mut vals_left) = (&mut cols[..], &mut vals[..]);
        let mut tasks = Vec::with_capacity(maxima.len());
        let tasks_of_rows = rows.chunks(TASK_ROWS).zip(&mut maxima).zip(places);
        for (task, ((rows, max), places)) in tasks_of_rows.enumerate() {
            let ptr = &ptr[task * TASK_ROWS..][..=rows.len()];
            let entries = ptr[rows.len()] - ptr[0];
            let (cols, vals);
            (cols, cols_left) = cols_left.split_at_mut(entries);
            (vals, vals_left) = vals_left.split_at_mut(entries);
            tasks.push((rows, ptr, cols, vals, max, places));
        }
        for_each_task(threads, tasks, |(rows, ptr, cols, vals, max, places)| {
            let mut next: Vec<usize> = ptr.iter().map(|start| start - ptr[0]).collect();
            let each_column = places.split(|&place| place == LAST);
            for (c, (col, places)) in columns.iter().zip(each_column).enumerate() {
                for k in places.iter().map(|&place| usize::from(place)) {
                    let v = col[rows[k]];
                    cols[next[k]] = c as u32;
                    vals[next[k]] = v;
                    next[k] += 1;
                    *max = max_abs(*max, v);
                }
            }
        });
        Some(Self {
            ptr,
            cols,
            vals,
            abs_max: maxima.into_iter().fold(0.0, f64::max),
        })
    }

    /// The `p` columns in ranges for so many threads. The entry at place `at` of `len` stored
    /// ones of a row costs `cost(at, len)`; some of the rows stand for all.
    pub(crate) fn shares(
        &self,
        p: usize,
        threads: usize,
        cost: impl Fn(usize, usize) -> usize,
    ) -> Vec<Range<usize>> {
        let mut costs = vec![1; p];
        let n = self.ptr.len() - 1;
        if threads > 1 {
            for i in (0..n).step_by(n / 1_024 + 1) {
                let (cols, _) = self.row(i);
                for (at, &c) in cols.iter().enumerate() {
                    costs[c as usize] += cost(at, cols.len());
                }
            }
        }
        balanced_ranges(&costs, threads)
    }

    /// Whether every entry times `f` is finite.
    pub(crate) fn finite_times(&self, f: f64) -> bool {
        (f * self.abs_max).is_finite()
    }

    /// Rows `(s_1 x_i, ..., s_k x_i)` of `p` columns each, where `s` holds `k` factors per row.
    pub(crate) fn scaled(&self, s: &[f64], k: usize, p: usize) -> Self {
        let n = self.ptr.len() - 1;
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0);
        let mut cols = Vec::with_capacity(self.cols.len() * k);
        let mut vals = Vec::with_capacity(self.vals.len() * k);
        let all_cols: Vec<u32> = (0..p as u32).collect();
        for i in 0..n {
            for (block, &s) in s[i * k..(i + 1) * k].iter().enumerate() {
                let full;
                let (row_cols, row_vals) = if s.is_finite() {
                    self.row(i)
                } else {
                    full = self.full_row(i, p);
                    (&all_cols[..], &full[..])
                };
                cols.extend(row_cols.iter().map(|c| (block * p) as u32 + c));
                vals.extend(row_vals.iter().map(|x| s * x));
            }
            ptr.push(cols.len());
        }
        Self::new(ptr, cols, vals)
    }

    fn new(ptr: Vec<usize>, cols: Vec<u32>, vals: Vec<f64>) -> Self {
        let abs_max = vals.iter().fold(0.0, |max, &v| max_abs(max, v));
        Self {
            ptr,
            cols,
            vals,
            abs_max,
        }
    }

    #[inline]
    pub(crate) fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let r = self.ptr[i]..self.ptr[i + 1];
        (&self.cols[r.clone()], &self.vals[r])
    }

    /// Row `i` with its zeros.
    pub(crate) fn full_row(&self, i: usize, p: usize) -> Vec<f64> {
        let mut row = vec![0.0; p];
        let (cols, vals) = self.row(i);
        for (&c, &v) in cols.iter().zip(vals) {
            row[c as usize] = v;
        }
        row
    }

    /// [`add_dot`] of row `i`. `finite` says that all of `b` is.
    fn add_dot(&self, start: f64, i: usize, b: &[f64], finite: bool) -> f64 {
        if finite {
            let (cols, vals) = self.row(i);
            let products = cols.iter().zip(vals).map(|(&c, x)| x * b[c as usize]);
            let sum = products.fold(start, |sum, product| sum + product);
            // The zeros decide the sign of a zero sum.
            if sum != 0.0 {
                return sum;
            }
        }
        add_dot(start, &self.full_row(i, b.len()), b)
    }

    /// [`dot`] of the full row `i`; `finite` tells that all of `b` is finite.
    fn dot(&self, i: usize, p: usize, start: f64, b: &[f64], finite: bool) -> f64 {
        if finite {
            let (cols, vals) = self.row(i);
            let products = cols.iter().zip(vals).map(|(&c, a)| a * b[c as usize]);
            let sum = products.fold(start, |sum, product| sum + product);
            // The zeros decide the sign of a zero sum.
            if sum != 0.0 {
                return sum;
            }
        }
        dot(start, &self.full_row(i, p), b)
    }

    /// [`add_scaled`] of the full row `i`.
    fn add_row(&self, i: usize, p: usize, f: f64, g: f64, out: &mut [f64]) {
        if !(f * self.abs_max).is_finite() || !g.is_finite() {
            return add_scaled(&self.full_row(i, p), f, g, out);
        }
        let (cols, vals) = self.row(i);
        for (&c, x) in cols.iter().zip(vals) {
            out[c as usize] += f * x * g;
        }
    }
}

/// `start + row b`, summed from left to right.
fn dot(start: f64, row: &[f64], b: &[f64]) -> f64 {
    row.iter().zip(b).fold(start, |sum, (a, c)| sum + a * c)
}

/// Adds `x_ij b_j` for the columns `from..b.len()` of each row `i` of `p` columns to `out[i]`.
#[inline(always)]
pub(crate) fn add_dots(x: &[f64], p: usize, b: &[f64], from: usize, out: &mut [f64]) {
    if from == b.len() {
        return;
    }
    if from == 0 && b.len() == p {
        match p {
            1 => return add_few_dots::<1>(x, b, out),
            2 => return add_few_dots::<2>(x, b, out),
            3 => return add_few_dots::<3>(x, b, out),
            4 => return add_few_dots::<4>(x, b, out),
            5 => return add_few_dots::<5>(x, b, out),
            _ => {}
        }
    }
    // Several rows at a time: the next product of a row has to wait for the sum with this one.
    const ROWS: usize = 8;
    let (groups, rest) = out.as_chunks_mut::<ROWS>();
    let done = groups.len() * ROWS;
    for (sums, x) in groups.iter_mut().zip(x.chunks_exact(ROWS * p)) {
        let mut rows = [&x[..0]; ROWS];
        for (row, x) in rows.iter_mut().zip(x.chunks_exact(p)) {
            *row = &x[..b.len()];
        }
        let mut acc = *sums;
        for j in from..b.len() {
            for (sum, row) in acc.iter_mut().zip(&rows) {
                *sum += row[j] * b[j];
            }
        }
        *sums = acc;
    }
    for (sum, row) in rest.iter_mut().zip(x[done * p..].chunks_exact(p)) {
        for (x, b) in row[from..b.len()].iter().zip(&b[from..]) {
            *sum += x * b;
        }
    }
}

/// [`add_dots`] of all `P` columns. The compiler knows their number, which takes a third of the time.
#[inline(always)]
fn add_few_dots<const P: usize>(x: &[f64], b: &[f64], out: &mut [f64]) {
    let Some(b) = b.first_chunk::<P>() else {
        return;
    };
    for (sum, row) in out.iter_mut().zip(x.as_chunks::<P>().0) {
        *sum = row.iter().zip(b).fold(*sum, |sum, (x, b)| sum + x * b);
    }
}

/// The empty sum, to which [`add_dots`] adds products as `Iterator::sum` does.
pub(crate) fn no_products() -> f64 {
    std::iter::empty::<f64>().sum()
}

struct RowDots<'a> {
    x: &'a [f64],
    b: &'a [f64],
    out: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for RowDots<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        add_dots(self.x, self.b.len(), self.b, 0, self.out);
    }
}

/// `row_i' b` for each of the row-major rows `x`, summed in column order.
pub(crate) fn row_dots(x: &[f64], b: &[f64]) -> Vec<f64> {
    let start = vec![no_products(); x.len() / b.len().max(1)];
    row_dots_from(start, x, b)
}

/// `start_i + row_i' b` for each of the row-major rows `x`, summed from left to right.
pub(crate) fn row_dots_from(mut start: Vec<f64>, x: &[f64], b: &[f64]) -> Vec<f64> {
    if !b.is_empty() {
        let out = &mut start[..];
        Arch::new().dispatch(RowDots { x, b, out });
    }
    start
}

/// See [`add_outer_products`].
struct OuterProducts<'a> {
    x: &'a [f64],
    p: usize,
    w: &'a [f64],
    /// The rows of the result to compute, and their cells.
    a: Range<usize>,
    out: &'a mut [f64],
    stride: usize,
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for OuterProducts<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let p = self.p;
        // Few enough rows to stay in the first-level cache.
        let rows = (2_048 / p).clamp(8, 64);
        let mut wx: Vec<f64> = Vec::with_capacity(rows * p);
        for (x, w) in self.x.chunks(rows * p).zip(self.w.chunks(rows)) {
            wx.clear();
            for (x, w) in x.chunks_exact(p).zip(w) {
                wx.extend(x.iter().map(|x| w * x));
            }
            let groups = self.out.chunks_mut(4 * self.stride);
            for (a, out) in self.a.clone().step_by(4).zip(groups) {
                if a + 4 <= self.a.end {
                    add_outer_rows::<4>(x, &wx, p, a, out, self.stride);
                } else {
                    for (k, out) in out.chunks_mut(self.stride).take(self.a.end - a).enumerate() {
                        add_outer_rows::<1>(x, &wx, p, a + k, out, self.stride);
                    }
                }
            }
        }
    }
}

/// The rows `a..a + A` of [`add_outer_products`], from column `a` on: `A x 8` cells at a time stay
/// in registers.
#[inline(always)]
fn add_outer_rows<const A: usize>(
    x: &[f64],
    wx: &[f64],
    p: usize,
    a: usize,
    out: &mut [f64],
    stride: usize,
) {
    let mut b = a;
    while b + 8 <= p {
        let mut sums: [[f64; 8]; A] =
            std::array::from_fn(|k| *out[k * stride + b..].first_chunk().expect("8 cells"));
        for (x, wx) in x.chunks_exact(p).zip(wx.chunks_exact(p)) {
            for (sums, f) in sums.iter_mut().zip(&wx[a..a + A]) {
                for (sum, x) in sums.iter_mut().zip(&x[b..b + 8]) {
                    *sum += f * x;
                }
            }
        }
        for (k, sums) in sums.iter().enumerate() {
            out[k * stride + b..][..8].copy_from_slice(sums);
        }
        b += 8;
    }
    for (x, wx) in x.chunks_exact(p).zip(wx.chunks_exact(p)) {
        for (k, f) in wx[a..a + A].iter().enumerate() {
            for (cell, x) in out[k * stride + b..k * stride + p].iter_mut().zip(&x[b..]) {
                *cell += f * x;
            }
        }
    }
}

/// Adds `(w_i x_ia) x_ic` over the rows `i` of `p` columns, in order, to the cells `(a, c)` with
/// `a <= c` of `out`, which has `stride` cells per row. Some cells below the diagonal change, too.
/// Each of the `threads` adds up some of the cells over all rows.
pub(crate) fn add_outer_products(
    x: &[f64],
    p: usize,
    w: &[f64],
    out: &mut [f64],
    stride: usize,
    threads: usize,
) {
    if p < 8 {
        // Not one tile of eight columns.
        for (i, w) in w.iter().enumerate() {
            let row = &x[i * p..(i + 1) * p];
            for (a, xa) in row.iter().enumerate() {
                let f = w * xa;
                for (cell, x) in out[a * stride + a..].iter_mut().zip(&row[a..]) {
                    *cell += f * x;
                }
            }
        }
        return;
    }
    // A thread is worth its start from about a millisecond of work on.
    let threads = if w.len() * p * p < 4_000_000 {
        1
    } else {
        threads
    };
    let cost: Vec<usize> = (0..p).step_by(4).map(|a| p - a).collect();
    let mut tasks = Vec::with_capacity(threads);
    let mut left = out;
    for groups in balanced_ranges(&cost, threads) {
        let a = 4 * groups.start..(4 * groups.end).min(p);
        let out;
        (out, left) = left.split_at_mut((a.len() * stride).min(left.len()));
        tasks.push(OuterProducts {
            x,
            p,
            w,
            a,
            out,
            stride,
        });
    }
    for_each_task(threads, tasks, |task| Arch::new().dispatch(task));
}

/// `start + row_1 b_1 + row_2 b_2 + ...`, summed in this order.
#[inline(always)]
fn add_dot(start: f64, row: &[f64], b: &[f64]) -> f64 {
    let products = row.iter().zip(b).map(|(x, b)| x * b);
    products.fold(start, |sum, product| sum + product)
}

/// `out += (f row) g`.
#[inline(always)]
fn add_scaled(row: &[f64], f: f64, g: f64, out: &mut [f64]) {
    for (cell, x) in out.iter_mut().zip(row) {
        *cell += f * x * g;
    }
}

impl<'a> DesignRows<'a> {
    /// All entries of the `n` rows `x`.
    pub(crate) fn all(x: &'a [f64], n: usize, p: usize) -> Self {
        Self::new(Rows::All(Cow::Borrowed(&x[..n * p])), n, p, 1)
    }

    /// The `n` rows `x` of `p` columns, without their zeros.
    pub(crate) fn nonzero_of(x: &[f64], n: usize, p: usize) -> DesignRows<'static> {
        let (mut ptr, mut cols, mut vals) = (Vec::with_capacity(n + 1), Vec::new(), Vec::new());
        ptr.push(0);
        for i in 0..n {
            let row = &x[i * p..(i + 1) * p];
            for (c, &v) in row.iter().enumerate().filter(|(_, v)| is_stored(**v)) {
                cols.push(c as u32);
                vals.push(v);
            }
            ptr.push(cols.len());
        }
        DesignRows::nonzero(NonzeroRows::new(ptr, cols, vals), n, p, 1)
    }

    /// Whether the blocks `x`, with `p` columns in all, hold so many zeros that rows without them
    /// are faster.
    pub(crate) fn mostly_zeros(x: &[&[f64]], p: usize) -> bool {
        let stored = |x: &&[f64]| x.iter().filter(|v| is_stored(**v)).count();
        p >= 8 && 2 * x.iter().map(stored).sum::<usize>() <= x.iter().map(|x| x.len()).sum()
    }

    /// All entries, row-major, unless the rows leave out their zeros.
    pub(crate) fn all_entries(&self) -> Option<&[f64]> {
        match &self.rows {
            Rows::All(x) => Some(x),
            Rows::Nonzero(_) => None,
        }
    }

    /// The columns and values of row `i` if the rows leave out their zeros and no product with
    /// the largest of the factors `f` overflows.
    pub(crate) fn nonzero_row(&self, i: usize, f: f64) -> Option<(&[u32], &[f64])> {
        match &self.rows {
            Rows::Nonzero(x) if x.finite_times(f) => Some(x.row(i)),
            _ => None,
        }
    }

    /// `start_i + x_i b` for all rows, summed from left to right.
    pub(crate) fn all_dots_from(&self, start: &[f64], b: &[f64]) -> Vec<f64> {
        let finite = b.iter().all(|v| v.is_finite());
        match &self.rows {
            Rows::Nonzero(x) if finite && x.abs_max.is_finite() => (start.iter().enumerate())
                .map(|(i, start)| {
                    let (cols, vals) = x.row(i);
                    let products = cols.iter().zip(vals).map(|(&c, a)| a * b[c as usize]);
                    products.fold(*start, |sum, product| sum + product)
                })
                .collect(),
            Rows::Nonzero(_) => (start.iter().enumerate())
                .map(|(i, start)| {
                    (self.row(i).iter().zip(b)).fold(*start, |sum, (x, b)| sum + x * b)
                })
                .collect(),
            Rows::All(x) => row_dots_from(start.to_vec(), x, b),
        }
    }

    /// Adds `x_i b` to the numbers in `out` for each of the `rows`, from left to right. More of `b`
    /// than there are columns is left out.
    pub(crate) fn add_dots(&self, rows: Range<usize>, b: &[f64], out: &mut [f64]) {
        let (p, b) = (self.p, &b[..self.p]);
        match &self.rows {
            Rows::All(_) if p == 0 => {}
            Rows::All(x) => {
                let x = &x[rows.start * p..rows.end * p];
                Arch::new().dispatch(RowDots { x, b, out });
            }
            Rows::Nonzero(x) => {
                let finite = b.iter().all(|v| v.is_finite());
                for (out, i) in out.iter_mut().zip(rows) {
                    *out = x.dot(i, p, *out, b, finite);
                }
            }
        }
    }

    /// `X' diag(w) X`, where each cell adds `(w_i x_ia) x_ic` for `a <= c` over the rows in order.
    pub(crate) fn xtx_by_rows(&self, w: &[f64]) -> Vec<f64> {
        let p = self.p;
        let mut out = vec![0.0; p * p];
        match &self.rows {
            Rows::All(x) => add_outer_products(x, p, w, &mut out, p, self.threads),
            Rows::Nonzero(_) => {
                for (i, &w) in w.iter().enumerate() {
                    self.add_outer(i, w, &mut out, p);
                }
            }
        }
        for a in 0..p {
            for c in a + 1..p {
                out[c * p + a] = out[a * p + c];
            }
        }
        out
    }

    /// All entries of the `n` rows `x`.
    pub(crate) fn owned(x: Vec<f64>, n: usize, p: usize) -> Self {
        Self::new(Rows::All(Cow::Owned(x)), n, p, 1)
    }

    /// The `n` rows `x` of `p` columns.
    pub(crate) fn nonzero(x: NonzeroRows, n: usize, p: usize, threads: usize) -> Self {
        Self::new(Rows::Nonzero(x), n, p, threads)
    }

    fn new(rows: Rows<'a>, n: usize, p: usize, threads: usize) -> Self {
        Self {
            n,
            p,
            rows,
            threads,
            last: Mutex::default(),
        }
    }

    /// The columns `cols` of the design on the rows `rows`.
    pub(crate) fn gather(expanded: &ExpandedDesignMatrix, rows: &[usize], cols: &[usize]) -> Self {
        Self::gather_with_threads(expanded, rows, cols, 1)
    }

    /// [`Self::gather`] for a design that several threads may read and add up.
    pub(crate) fn gather_with_threads(
        expanded: &ExpandedDesignMatrix,
        rows: &[usize],
        cols: &[usize],
        threads: usize,
    ) -> Self {
        let (n, p) = (rows.len(), cols.len());
        if p >= 8 {
            let columns: Vec<&[f64]> = (cols.iter())
                .map(|&c| expanded.full_columns[c].as_slice())
                .collect();
            // With more entries than that, whole rows are faster.
            if let Some(x) = NonzeroRows::gather(&columns, rows, n * p / 2, threads) {
                return Self::nonzero(x, n, p, threads);
            }
        }
        Self::owned(gather_x(expanded, rows, cols), n, p).with_threads(threads)
    }

    /// The same rows, for so many threads.
    pub(crate) fn with_threads(self, threads: usize) -> Self {
        Self { threads, ..self }
    }

    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// The `n` rows `x`, without their zeros if most entries are zero.
    pub(crate) fn of(x: impl Into<Cow<'a, [f64]>>, n: usize, p: usize, threads: usize) -> Self {
        let x = x.into();
        let is_stored = |v: &&f64| is_stored(**v);
        // About 64 rows from all over the data show it.
        let mostly_zero = || {
            let rows = x[..n * p].chunks_exact(p).step_by(n.div_ceil(64));
            4 * rows.clone().flatten().filter(is_stored).count() <= rows.len() * p
        };
        if n == 0 || p < 8 || !mostly_zero() {
            return Self::new(Rows::All(x), n, p, threads);
        }
        let (mut ptr, mut cols, mut vals) = (vec![0], Vec::new(), Vec::new());
        for row in x[..n * p].chunks_exact(p) {
            for (c, &v) in row.iter().enumerate().filter(|(_, v)| is_stored(v)) {
                cols.push(c as u32);
                vals.push(v);
            }
            ptr.push(cols.len());
        }
        Self::nonzero(NonzeroRows::new(ptr, cols, vals), n, p, threads)
    }

    pub(crate) fn leaves_out_zeros(&self) -> bool {
        matches!(self.rows, Rows::Nonzero(_))
    }

    /// Row `i` with its zeros.
    pub(crate) fn row(&self, i: usize) -> Cow<'_, [f64]> {
        match &self.rows {
            Rows::All(x) => Cow::Borrowed(&x[i * self.p..(i + 1) * self.p]),
            Rows::Nonzero(x) => Cow::Owned(x.full_row(i, self.p)),
        }
    }

    /// `x_i b` as a function of the row `i`, summed in column order.
    pub(crate) fn dots<'s>(&'s self, b: &'s [f64]) -> impl Fn(usize) -> f64 + 's {
        let dots = self.dots_from(b);
        // `Iterator::sum` starts there, too.
        move |i| dots(i, -0.0)
    }

    /// `start + x_i b` as a function of the row `i` and `start`, summed from left to right.
    pub(crate) fn dots_from<'s>(&'s self, b: &'s [f64]) -> impl Fn(usize, f64) -> f64 + 's {
        let finite = b.iter().all(|v| v.is_finite());
        move |i, start| match &self.rows {
            Rows::All(x) => dot(start, &x[i * self.p..(i + 1) * self.p], b),
            Rows::Nonzero(x) => x.dot(i, self.p, start, b, finite),
        }
    }

    /// The sums `start + x_i1 b_1 + x_i2 b_2 + ...` of the rows, in this order.
    pub(crate) fn index<'s>(&'s self, b: &'s [f64]) -> Index<'s> {
        let finite = b.iter().all(|v| v.is_finite());
        Index { x: self, b, finite }
    }

    /// `out += (f x_i) g`.
    #[inline(always)]
    pub(crate) fn add_row(&self, i: usize, f: f64, g: f64, out: &mut [f64]) {
        match &self.rows {
            Rows::All(x) => add_scaled(&x[i * self.p..(i + 1) * self.p], f, g, out),
            Rows::Nonzero(x) => x.add_row(i, self.p, f, g, out),
        }
    }

    /// `out += f x_i'` for a column with `stride` cells from one entry to the next.
    pub(crate) fn add_column(&self, i: usize, f: f64, out: &mut [f64], stride: usize) {
        match &self.rows {
            Rows::Nonzero(x) if (f * x.abs_max).is_finite() => {
                let (cols, vals) = x.row(i);
                for (&c, x) in cols.iter().zip(vals) {
                    out[c as usize * stride] += f * x;
                }
            }
            _ => {
                for (cell, x) in out.iter_mut().step_by(stride).zip(&*self.row(i)) {
                    *cell += f * x;
                }
            }
        }
    }

    /// [`Self::add_outer`] without the cells below the diagonal.
    pub(crate) fn add_upper(&self, i: usize, f: f64, out: &mut [f64], stride: usize) {
        match &self.rows {
            Rows::Nonzero(x) if (f * x.abs_max).is_finite() => {
                let (cols, vals) = x.row(i);
                for (k, (&a, xa)) in cols.iter().zip(vals).enumerate() {
                    let fa = f * xa;
                    let row = &mut out[a as usize * stride..][..self.p];
                    for (&c, xc) in cols[k..].iter().zip(&vals[k..]) {
                        row[c as usize] += fa * xc;
                    }
                }
            }
            _ => {
                let xi = self.row(i);
                for (a, xa) in xi.iter().enumerate() {
                    let fa = f * xa;
                    let row = &mut out[a * stride..][..self.p];
                    for (cell, xc) in row[a..].iter_mut().zip(&xi[a..]) {
                        *cell += fa * xc;
                    }
                }
            }
        }
    }

    /// `out += (f x_i') x_i` for a `p x p` block with `stride` cells per row.
    pub(crate) fn add_outer(&self, i: usize, f: f64, out: &mut [f64], stride: usize) {
        match &self.rows {
            Rows::Nonzero(x) if (f * x.abs_max).is_finite() => {
                let (cols, vals) = x.row(i);
                for (&a, xa) in cols.iter().zip(vals) {
                    let fa = f * xa;
                    let row = &mut out[a as usize * stride..][..self.p];
                    for (&c, xc) in cols.iter().zip(vals) {
                        row[c as usize] += fa * xc;
                    }
                }
            }
            _ => {
                let xi = self.row(i);
                for (a, xa) in xi.iter().enumerate() {
                    let fa = f * xa;
                    for (cell, xc) in out[a * stride..][..self.p].iter_mut().zip(&*xi) {
                        *cell += fa * xc;
                    }
                }
            }
        }
    }

    /// The columns and the values of row `i`, the zeros too if they are `spelled_out`. `all` holds
    /// the numbers of all columns.
    fn entries<'s>(
        &'s self,
        i: usize,
        all: &'s [u32],
        spelled_out: bool,
    ) -> (&'s [u32], Cow<'s, [f64]>) {
        match &self.rows {
            Rows::Nonzero(x) if !spelled_out => {
                let (cols, vals) = x.row(i);
                (cols, Cow::Borrowed(vals))
            }
            _ => (&all[..self.p], self.row(i)),
        }
    }

    /// `max |x|`, infinite if an entry is not finite.
    fn abs_max(&self) -> f64 {
        match &self.rows {
            Rows::All(x) => x.iter().fold(0.0, |max, &v| max_abs(max, v)),
            Rows::Nonzero(x) => x.abs_max,
        }
    }

    /// `out[a * stride + c] += (f_i x_ia) z_ic` for the rows `i`, one after the other.
    pub(crate) fn add_products(
        &self,
        f: &[f64],
        z: &DesignRows<'_>,
        cells: Cells,
        out: &mut [f64],
        stride: usize,
    ) {
        self.add_products_from(0, f, z, cells, out, stride);
    }

    /// [`Self::add_products`] for the rows from `first` on, one for each factor.
    pub(crate) fn add_products_from(
        &self,
        first: usize,
        f: &[f64],
        z: &DesignRows<'_>,
        cells: Cells,
        out: &mut [f64],
        stride: usize,
    ) {
        if let (Rows::All(x), Rows::All(y)) = (&self.rows, &z.rows) {
            let x = Table::rows(&x[first * self.p..], self.p);
            let y = Table::rows(&y[first * z.p..], z.p);
            let rows = f.len();
            let f = |i: usize| f[i];
            let products = Products {
                rows,
                x,
                f,
                y,
                cells,
            };
            return products.add_to(out, stride, self.threads);
        }
        let all: Vec<u32> = (0..self.p.max(z.p) as u32).collect();
        let abs_max = self.abs_max().max(z.abs_max());
        for (i, &f) in (first..).zip(f) {
            let spelled_out = !(f * abs_max).is_finite();
            let (x_cols, x_vals) = self.entries(i, &all, spelled_out);
            let (z_cols, z_vals) = z.entries(i, &all, spelled_out);
            for (&a, xa) in x_cols.iter().zip(&*x_vals) {
                let fa = f * xa;
                let columns = cells.columns(a as usize, z.p);
                let row = &mut out[a as usize * stride..][..z.p];
                for (&c, zc) in z_cols.iter().zip(&*z_vals) {
                    if columns.contains(&(c as usize)) {
                        row[c as usize] += fa * zc;
                    }
                }
            }
        }
    }

    /// The products of [`Self::add_products`] where the factors come for a block of rows at a time.
    pub(crate) fn block_products<'s>(
        &'s self,
        z: &'s DesignRows<'_>,
        cells: Cells,
    ) -> BlockProducts<'s> {
        let few = z.p < FEW_COLS && !self.leaves_out_zeros() && !z.leaves_out_zeros();
        BlockProducts {
            x: self,
            z,
            cells,
            factors: Vec::with_capacity(if few { 0 } else { self.n }),
            at_once: few,
        }
    }

    /// The products of [`Self::add_products`] where a loop over the rows computes the factors.
    pub(crate) fn products<'s>(&'s self, z: &'s DesignRows<'_>, cells: Cells) -> RowProducts<'s> {
        RowProducts {
            x: self,
            z,
            cells,
            factors: Vec::with_capacity(self.n),
        }
    }

    /// Rows `(s_1 x_i, ..., s_k x_i)`, where `s` holds `k` factors for each row.
    pub(crate) fn scaled(&self, s: &[f64], k: usize) -> DesignRows<'static> {
        let (n, p) = (self.n, self.p * k);
        let rows = match &self.rows {
            Rows::All(x) => {
                let mut out = Vec::with_capacity(n * p);
                for i in 0..n {
                    let xi = &x[i * self.p..(i + 1) * self.p];
                    for s in &s[i * k..(i + 1) * k] {
                        out.extend(xi.iter().map(|x| s * x));
                    }
                }
                Rows::All(Cow::Owned(out))
            }
            Rows::Nonzero(x) => Rows::Nonzero(x.scaled(s, k, self.p)),
        };
        DesignRows::new(rows, n, p, self.threads)
    }

    /// [`Self::weighted_xtx`], which is not computed again for the weights of the last call. Those of
    /// a linear model never change.
    pub(crate) fn weighted_xtx_again(&self, w: Vec<f64>) -> Vec<f64> {
        // Nobody waits here: the sums are asked for one after the other.
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let bits = |v: &f64| v.to_bits();
        if let Some(last) = &*last
            && last.w.iter().map(bits).eq(w.iter().map(bits))
        {
            return last.cells.clone();
        }
        let cells = self.weighted_xtx(&w);
        // Not if that takes more memory than the rows.
        *last = (self.p * self.p <= self.n).then(|| Weighted {
            w,
            cells: cells.clone(),
        });
        cells
    }

    /// `X' diag(w) X`. If the rows leave out their zeros, each thread adds up some of the cells
    /// over all rows.
    pub(crate) fn weighted_xtx(&self, w: &[f64]) -> Vec<f64> {
        let (n, p) = (self.n, self.p);
        let mut out = vec![0.0; p * p];
        let x = match &self.rows {
            Rows::All(x) => {
                accumulate_weighted_xtx(x, n, p, w, &mut out, p);
                return out;
            }
            Rows::Nonzero(x) => x,
        };
        // For few rows, `faer` rounds differently on some processors: leave them to it.
        let rest = n % XTX_BLOCK;
        let (w, last_w) = w.split_at(if rest <= 64 { n - rest } else { n });
        // Zeroed by the system, which only takes time for the parts of the matrix that are written to.
        let mut cells: Vec<XtxCell> = vec![(0.0, 0.0, 0); p * p];
        let mut tasks = Vec::new();
        let mut cells_left = &mut cells[..];
        for a in x.shares(p, self.threads, |at, len| len - at) {
            let cells;
            (cells, cells_left) = cells_left.split_at_mut(a.len() * p);
            tasks.push(NonzeroXtx { x, w, p, a, cells });
        }
        for_each_task(self.threads, tasks, |task| Arch::new().dispatch(task));
        let total = |a: usize, c: usize| {
            let (done, sum, _) = cells[a * p + c];
            done + sum
        };
        let mut put = |a: usize, c: usize, total: f64| {
            // Most are zero, and `out` is already.
            if total != 0.0 {
                out[a * p + c] = total;
                out[c * p + a] = total;
            }
        };
        if last_w.is_empty() {
            for a in 0..p {
                (a..p).for_each(|c| put(a, c, total(a, c)));
            }
            return out;
        }
        let mut h = faer::Mat::from_fn(p, p, total);
        let last: Vec<f64> = (w.len()..n).flat_map(|i| x.full_row(i, p)).collect();
        add_xtx_block(&mut h, &last, last_w, &mut vec![0.0; last.len()]);
        for a in 0..p {
            (a..p).for_each(|c| put(a, c, h[(a, c)]));
        }
        out
    }
}

/// See [`DesignRows::index`].
pub(crate) struct Index<'s> {
    x: &'s DesignRows<'s>,
    b: &'s [f64],
    finite: bool,
}

impl Index<'_> {
    #[inline(always)]
    pub(crate) fn at(&self, i: usize, start: f64) -> f64 {
        let p = self.x.p;
        match &self.x.rows {
            Rows::All(x) => add_dot(start, &x[i * p..(i + 1) * p], self.b),
            Rows::Nonzero(x) => x.add_dot(start, i, self.b, self.finite),
        }
    }
}

/// See [`DesignRows::products`].
pub(crate) struct RowProducts<'s> {
    x: &'s DesignRows<'s>,
    z: &'s DesignRows<'s>,
    cells: Cells,
    /// The factors of the rows so far, 0 for a row that was left out.
    factors: Vec<f64>,
}

impl RowProducts<'_> {
    /// Adds `(f x_ia) z_ic` to the cells in [`Self::finish`].
    #[inline]
    pub(crate) fn add(&mut self, i: usize, f: f64) {
        self.factors.resize(i, 0.0);
        self.factors.push(f);
    }

    /// `out[a * stride + c] += (f x_ia) z_ic` for all rows, one after the other.
    pub(crate) fn finish(self, out: &mut [f64], stride: usize) {
        (self.x).add_products(&self.factors, self.z, self.cells, out, stride);
    }
}

/// See [`DesignRows::block_products`].
pub(crate) struct BlockProducts<'s> {
    x: &'s DesignRows<'s>,
    z: &'s DesignRows<'s>,
    cells: Cells,
    /// Whether the products are added block by block. More columns take less time together.
    at_once: bool,
    factors: Vec<f64>,
}

impl BlockProducts<'_> {
    /// Takes the factors of the next rows, the first of which is `first`.
    pub(crate) fn add(&mut self, first: usize, f: &[f64], out: &mut [f64], stride: usize) {
        if self.at_once {
            (self.x).add_products_from(first, f, self.z, self.cells, out, stride);
        } else {
            self.factors.extend_from_slice(f);
        }
    }

    /// Adds the products that are left.
    pub(crate) fn finish(self, out: &mut [f64], stride: usize) {
        (self.x).add_products(&self.factors, self.z, self.cells, out, stride);
    }
}

/// The upper triangle that [`accumulate_weighted_xtx`] computes for the first `w.len()` rows, for
/// at least 8 columns and more than 64 rows in the last block.
///
/// The product that `faer` computes there adds `x_ia (w_i x_ic)` for `a <= c` over a block of rows
/// in order, with one rounding per row where the processor has fused instructions, and then adds the
/// sum of the block to the cell.
struct NonzeroXtx<'a> {
    x: &'a NonzeroRows,
    w: &'a [f64],
    p: usize,
    /// The rows of the triangle to compute, and their cells.
    a: Range<usize>,
    cells: &'a mut [XtxCell],
}

/// The sum of the blocks before a block, the sum in it, and which one it is. A tuple, because `vec!` has
/// zeros of a tuple from the system.
type XtxCell = (f64, f64, usize);

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for NonzeroXtx<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let fused = !S::IS_SCALAR && cfg!(not(target_arch = "wasm32"));
        let p = self.p;
        let all_cols: Vec<u32> = (0..p as u32).collect();
        let mut wx: Vec<f64> = Vec::new();
        for (i, &w) in self.w.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let full;
            let (cols, vals) = if (w * self.x.abs_max).is_finite() {
                self.x.row(i)
            } else {
                full = self.x.full_row(i, p);
                (&all_cols[..], &full[..])
            };
            wx.clear();
            wx.extend(vals.iter().map(|x| w * x));
            for (k, (&a, &xa)) in cols.iter().zip(vals).enumerate() {
                // Columns before the range wrap around to large numbers.
                let a = (a as usize).wrapping_sub(self.a.start);
                if a >= self.a.len() {
                    continue;
                }
                let row = &mut self.cells[a * p..][..p];
                for (&c, &wxc) in cols[k..].iter().zip(&wx[k..]) {
                    let (done, sum, block) = &mut row[c as usize];
                    if *block != i / XTX_BLOCK {
                        *done += *sum;
                        *sum = 0.0;
                        *block = i / XTX_BLOCK;
                    }
                    *sum = if fused {
                        xa.mul_add(wxc, *sum)
                    } else {
                        *sum + xa * wxc
                    };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_bits(what: &str, old: &[f64], new: &[f64]) {
        assert_eq!(old.len(), new.len(), "{what}");
        for (i, (x, y)) in old.iter().zip(new).enumerate() {
            assert!(
                x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                "{what} [{i}]: {x:e} vs {y:e}"
            );
        }
    }

    /// The rows of `x` without their zeros.
    fn nonzero(x: &[f64], n: usize, p: usize) -> DesignRows<'static> {
        let (mut ptr, mut cols, mut vals) = (vec![0], Vec::new(), Vec::new());
        for row in x.chunks_exact(p) {
            for (c, &v) in row.iter().enumerate().filter(|(_, v)| is_stored(**v)) {
                cols.push(c as u32);
                vals.push(v);
            }
            ptr.push(cols.len());
        }
        DesignRows::nonzero(NonzeroRows::new(ptr, cols, vals), n, p, 1)
    }

    #[test]
    fn gathered_rows_hold_every_entry_but_plus_zero() {
        let n = 2 * TASK_ROWS + 4_321;
        let (mut x, p) = design(n, 5);
        (x[7 * p + 3], x[(n - 1) * p + 2]) = (-1e300, f64::NAN);
        let columns: Vec<Vec<f64>> = (0..p)
            .map(|c| (0..n).map(|i| x[i * p + c]).collect())
            .collect();
        let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let all: Vec<usize> = (0..n).collect();
        let picked: Vec<usize> = (0..n).filter(|i| i % 5 != 2 && i / 100 != 40).collect();
        let shuffled: Vec<usize> = (0..n).map(|i| i * 7 % n).collect();
        for rows in [&all[..], &all[3..8], &picked, &shuffled, &[]] {
            let whole: Vec<f64> = (rows.iter())
                .flat_map(|&r| x[r * p..(r + 1) * p].iter().copied())
                .collect();
            let old = nonzero(&whole, rows.len(), p);
            let Rows::Nonzero(old) = &old.rows else {
                unreachable!()
            };
            for threads in [1, 3] {
                let what = format!("{} rows, {threads} threads", rows.len());
                let new = NonzeroRows::gather(&columns, rows, old.vals.len(), threads);
                let new = new.expect("as many entries as allowed");
                assert_eq!((&new.ptr, &new.cols), (&old.ptr, &old.cols), "{what}");
                same_bits(&what, &old.vals, &new.vals);
                same_bits(&what, &[old.abs_max], &[new.abs_max]);
                if let Some(most) = old.vals.len().checked_sub(1) {
                    assert!(NonzeroRows::gather(&columns, rows, most, threads).is_none());
                }
            }
        }
    }

    #[test]
    fn balanced_ranges_cover_all_and_split_the_cost() {
        let costs: [&[usize]; 5] = [&[], &[5], &[1, 1, 1, 9, 1, 1], &[4; 10], &[0, 0, 3, 0]];
        for cost in costs {
            for parts in 1..13 {
                let ranges = balanced_ranges(cost, parts);
                assert!((1..=parts).contains(&ranges.len()), "{cost:?} {parts}");
                let covered: Vec<usize> = ranges.iter().cloned().flatten().collect();
                assert_eq!(covered, (0..cost.len()).collect::<Vec<_>>());
            }
        }
        assert_eq!(
            balanced_ranges(&[4; 10], 5),
            [0..2, 2..4, 4..6, 6..8, 8..10]
        );
        assert_eq!(balanced_ranges(&[1, 1, 1, 9, 1, 1], 3), [0..3, 3..4, 4..6]);
    }

    /// Two regressors, the levels of two factors, their products with a regressor, a constant.
    fn design(n: usize, levels: usize) -> (Vec<f64>, usize) {
        let p = 2 * levels + 4;
        let mut x = vec![0.0; n * p];
        for (i, row) in x.chunks_exact_mut(p).enumerate() {
            let z = (i as f64 * 0.77).sin();
            (row[0], row[1], row[p - 1]) = (z, if i % 3 == 0 { -0.0 } else { z * z }, 1.0);
            row[2 + i * i % levels] = 1.0;
            row[2 + levels + i * 7 % levels] = 0.3 - z;
        }
        (x, p)
    }

    /// `add_products` for all rows, rows without zeros and a mix of both.
    fn products_match_the_loops(full: &DesignRows<'_>, few: &DesignRows<'_>, f: &[f64]) {
        let (p, stride) = (full.p, full.p + 2);
        for cells in [Cells::All, Cells::Lower, Cells::Upper] {
            let mut old = vec![0.0; p * stride];
            for (i, f) in f.iter().enumerate() {
                let row = full.row(i);
                for a in 0..p {
                    for c in cells.columns(a, p) {
                        old[a * stride + c] += f * row[a] * row[c];
                    }
                }
            }
            for (x, z) in [(full, full), (few, few), (few, full), (full, few)] {
                let mut new = vec![0.0; p * stride];
                x.add_products(f, z, cells, &mut new, stride);
                same_bits("add_products", &old, &new);
                let (mut products, mut new) = (x.products(z, cells), vec![0.0; p * stride]);
                for (i, &f) in f.iter().enumerate() {
                    products.add(i, f);
                }
                products.finish(&mut new, stride);
                same_bits("products", &old, &new);
            }
        }
    }

    #[test]
    fn rows_without_zeros_match_the_full_rows_bit_for_bit() {
        // More and fewer rows than one block of `XTX_BLOCK`.
        for (n, levels) in [(5, 3), (256, 4), (257, 9), (320, 15), (321, 15), (700, 31)] {
            let (mut x, p) = design(n, levels);
            for odd in [None, Some(1e300), Some(f64::NEG_INFINITY), Some(f64::NAN)] {
                if let Some(v) = odd {
                    x[2 * p] = v;
                }
                let (full, mut few) = (DesignRows::all(&x, n, p), nonzero(&x, n, p));
                let what = |method: &str| format!("{method} n={n} p={p} odd={odd:?}");
                // Two regressors, a constant, a level and its product with a regressor.
                let found = DesignRows::of(&x, n, p, 1);
                assert_eq!(matches!(found.rows, Rows::Nonzero(_)), 4 * 5 <= p);
                for i in 0..n {
                    same_bits(&what("of"), &full.row(i), &found.row(i));
                }
                let beta = |f: fn(usize) -> f64| (0..p).map(f).collect::<Vec<f64>>();
                let mut betas = vec![
                    beta(|c| 0.4 - 0.13 * c as f64),
                    beta(|_| 0.0),
                    beta(|_| -0.0),
                    beta(|c| if c % 2 == 0 { 0.0 } else { -0.0 }),
                ];
                betas.extend(betas.clone().into_iter().zip([1e300, f64::INFINITY]).map(
                    |(mut b, v)| {
                        b[3] = v;
                        b
                    },
                ));
                for b in &betas {
                    let at = |rows: &DesignRows<'_>| (0..n).map(rows.dots(b)).collect::<Vec<_>>();
                    same_bits(&what("dots"), &at(&full), &at(&few));
                    let from = |i: usize| [0.0, -0.0, 0.9, -1e17, f64::NAN][i % 5];
                    let at = |rows: &DesignRows<'_>| {
                        let dots = rows.dots_from(b);
                        (0..n).map(|i| dots(i, from(i))).collect::<Vec<_>>()
                    };
                    let sums = x.chunks_exact(p).enumerate().map(|(i, row)| {
                        let mut sum = from(i);
                        for j in 0..p {
                            sum += row[j] * b[j];
                        }
                        sum
                    });
                    same_bits(
                        &what("dots_from, full"),
                        &sums.collect::<Vec<_>>(),
                        &at(&full),
                    );
                    same_bits(&what("dots_from"), &at(&full), &at(&few));
                    for start in [0.0, -0.0, -0.4, f64::INFINITY] {
                        let at = |rows: &DesignRows<'_>| {
                            let index = rows.index(b);
                            (0..n).map(|i| index.at(i, start)).collect::<Vec<_>>()
                        };
                        same_bits(&what("index"), &at(&full), &at(&few));
                    }
                }

                let factors = [0.7, -1.3, 0.0, -0.0, 1e-3, 1e10, f64::INFINITY, f64::NAN];
                for few_factors in [&factors[..5], &factors[..6], &factors[..]] {
                    let f = |i: usize| few_factors[i * 5 % few_factors.len()];
                    let sums = |rows: &DesignRows<'_>| {
                        let (mut row, mut outer) = (vec![0.0; p], vec![0.0; p * (p + 3)]);
                        for i in 0..n {
                            rows.add_row(i, f(i), f(i + 1), &mut row);
                            rows.add_outer(i, f(i), &mut outer, p + 3);
                        }
                        (row, outer)
                    };
                    let (old, new) = (sums(&full), sums(&few));
                    same_bits(&what("add_row"), &old.0, &new.0);
                    same_bits(&what("add_outer"), &old.1, &new.1);
                    products_match_the_loops(&full, &few, &(0..n).map(f).collect::<Vec<_>>());

                    // The upper triangle, and the column after it.
                    let sums = |rows: &DesignRows<'_>| {
                        let mut out = vec![0.0; p * (p + 1)];
                        for i in 0..n {
                            rows.add_upper(i, f(i), &mut out, p + 1);
                            rows.add_column(i, f(i + 1), &mut out[p..], p + 1);
                        }
                        out
                    };
                    let mut loops = vec![0.0; p * (p + 1)];
                    for (i, row) in x.chunks_exact(p).enumerate() {
                        for a in 0..p {
                            loops[a * (p + 1) + p] += f(i + 1) * row[a];
                            let fa = f(i) * row[a];
                            for c in a..p {
                                loops[a * (p + 1) + c] += fa * row[c];
                            }
                        }
                    }
                    same_bits(&what("add_upper, full"), &loops, &sums(&full));
                    same_bits(&what("add_upper"), &loops, &sums(&few));

                    let w: Vec<f64> = (0..n).map(f).collect();
                    if odd.is_none_or(f64::is_finite) {
                        let old = full.weighted_xtx(&w);
                        for threads in [64, 2, 1] {
                            few.threads = threads;
                            same_bits(&what("weighted_xtx"), &old, &few.weighted_xtx(&w));
                        }
                    }

                    let s: Vec<f64> = (0..3 * n).map(f).collect();
                    let sums = |rows: &DesignRows<'_>| {
                        let rows = rows.scaled(&s, 3);
                        let mut row = vec![0.0; 3 * p];
                        (0..n).for_each(|i| rows.add_row(i, 0.3, 1.0, &mut row));
                        (row, rows.weighted_xtx(&vec![1.0; n]))
                    };
                    let (old, new) = (sums(&full), sums(&few));
                    same_bits(&what("scaled"), &old.0, &new.0);
                    same_bits(&what("scaled, weighted_xtx"), &old.1, &new.1);
                }
            }
        }
    }

    /// An equation may have no regressors and no constant.
    #[test]
    fn rows_without_columns_have_empty_sums() {
        for rows in [
            DesignRows::all(&[], 3, 0),
            DesignRows::nonzero_of(&[], 3, 0),
        ] {
            same_bits(
                "dots",
                &[1.0, -0.0, 2.0],
                &rows.all_dots_from(&[1.0, -0.0, 2.0], &[]),
            );
            assert!(rows.xtx_by_rows(&[1.0; 3]).is_empty());
        }
        assert!(!DesignRows::mostly_zeros(&[&[]], 0));
    }

    /// The sums that the probit and `ivprobit` likelihoods took row by row.
    #[test]
    fn sums_of_all_rows_match_the_row_loops() {
        for (n, levels) in [(0, 3), (1, 1), (7, 2), (64, 5), (2_100, 20)] {
            let (mut x, p) = design(n, levels);
            for odd in [None, Some(1e300), Some(f64::NAN)] {
                if let (Some(v), true) = (odd, n > 2) {
                    x[2 * p] = v;
                }
                let what = |method: &str| format!("{method} n={n} p={p} odd={odd:?}");
                let start: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
                let w: Vec<f64> = (0..n).map(|i| [1.0, 0.0, -2.5, 0.3][i % 4]).collect();
                let b: Vec<f64> = (0..p).map(|c| 0.4 - 0.13 * c as f64).collect();
                let rows: Vec<&[f64]> = x.chunks_exact(p).collect();
                let products = |row: &[f64]| row.iter().zip(&b).map(|(x, b)| x * b).collect();
                let products: Vec<Vec<f64>> = rows.iter().map(|row| products(row)).collect();
                let old: Vec<f64> = products.iter().map(|row| row.iter().sum()).collect();
                same_bits(&what("row_dots"), &old, &row_dots(&x, &b));

                let mut xtx = vec![0.0; p * p];
                for (row, w) in rows.iter().zip(&w) {
                    for a in 0..p {
                        for c in a..p {
                            xtx[a * p + c] += w * row[a] * row[c];
                        }
                    }
                }
                for threads in [1, 3] {
                    // The largest design uses the threads. Two cells more per row stay as they are.
                    let mut out = vec![0.0; p * (p + 2)];
                    add_outer_products(&x, p, &w, &mut out, p + 2, threads);
                    for a in 0..p {
                        let new = &out[a * (p + 2)..][..p + 2];
                        same_bits(&what("outer"), &xtx[a * p + a..(a + 1) * p], &new[a..p]);
                        same_bits(&what("outer"), &[0.0; 2], &new[p..]);
                    }
                }
                for a in 0..p {
                    (0..a).for_each(|c| xtx[a * p + c] = xtx[c * p + a]);
                }
                let old: Vec<f64> = (products.iter().zip(&start))
                    .map(|(row, start)| row.iter().fold(*start, |sum, v| sum + v))
                    .collect();
                for rows in [DesignRows::all(&x, n, p), DesignRows::nonzero_of(&x, n, p)] {
                    same_bits(
                        &what("all_dots_from"),
                        &old,
                        &rows.all_dots_from(&start, &b),
                    );
                    same_bits(&what("xtx_by_rows"), &xtx, &rows.xtx_by_rows(&w));
                }
                assert_eq!(
                    DesignRows::mostly_zeros(&[&x], p),
                    levels != 1 && levels != 2
                );
            }
        }
    }
}
