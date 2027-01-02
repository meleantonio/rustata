//! Sweeps of large matrices, many pivots in one pass.
//!
//! A sweep subtracts `factor * row of the pivot` from every row, one pivot after the other. With
//! thousands of columns each pivot then reads and writes a matrix that no longer fits the cache. Here
//! the pivots wait: only the row and the column of the next pivot and the diagonal are brought up to
//! date. When enough of them wait, one pass over the matrix subtracts them all.
//!
//! Every cell takes the same steps in the same order as with one pass per pivot, and each step rounds
//! as before, so the bits are the same. A step with the factor zero is left out, as `if b != 0.0` in the
//! plain loop does: subtracting `0 * v` can turn `-0.0` into `0.0` and makes a missing value of an
//! infinite one. Subtracting `+0.0` changes no number at all, which is how the loops over columns leave
//! steps out.

use crate::par;

/// Cells that a loop keeps in registers.
const CELLS: usize = 32;

/// The most pivots that wait.
const MOST: usize = 64;

/// Rows that a pass takes together, so that the rows of the pivots come from the nearest cache.
const ROWS: usize = 16;

/// Some cells of the row or of the factors of one pivot.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Cells([f64; CELLS]);

const ZEROS: Cells = Cells([0.0; CELLS]);

/// `f * v`, but `+0.0` where the factor `f` is zero. Subtracting that changes nothing.
#[inline(always)]
fn step(f: f64, v: f64) -> f64 {
    let is_step = u64::from(f != 0.0).wrapping_neg();
    f64::from_bits((f * v).to_bits() & is_step)
}

/// Runs `work` in code for AVX2 where the processor has it. Nothing is fused, so the bits do not depend
/// on it. The closure and all that it calls have to be `#[inline(always)]`.
#[inline(always)]
fn wide<R>(work: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn with_avx2<R>(work: impl FnOnce() -> R) -> R {
            work()
        }
        if par::has_avx2_fma() {
            // SAFETY: the processor has AVX2.
            return unsafe { with_avx2(work) };
        }
    }
    work()
}

/// Whether one of the factors is not zero.
#[inline(always)]
fn is_used(factors: &[f64]) -> bool {
    factors.iter().fold(false, |any, &f| any | (f != 0.0))
}

/// The numbers of the bits that are set, in ascending order.
#[inline(always)]
fn each_bit(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(
        #[inline(always)]
        move || {
            let at = bits.trailing_zeros() as usize;
            bits &= bits.wrapping_sub(1);
            (at < MOST).then_some(at)
        },
    )
}

/// The factors of one row that are not zero, with the numbers of their pivots.
#[derive(Clone, Copy)]
struct Steps {
    count: usize,
    pivots: [u8; MOST],
    factors: [f64; MOST],
}

const NO_STEPS: Steps = Steps { count: 0, pivots: [0; MOST], factors: [0.0; MOST] };

impl Steps {
    #[inline(always)]
    fn add(&mut self, pivot: usize, factor: f64) {
        // Without a jump: which factors are zero is hard to foresee.
        self.pivots[self.count % MOST] = pivot as u8;
        self.factors[self.count % MOST] = factor;
        self.count += usize::from(factor != 0.0);
    }

    /// `cells -= factor * row of the pivot`, one pivot after the other.
    #[inline(always)]
    fn subtract(&self, cells: &mut [f64; CELLS], rows: &[Cells]) {
        // A copy that stays in registers.
        let mut left = *cells;
        for (&k, &f) in self.pivots.iter().zip(&self.factors).take(self.count) {
            for (cell, v) in left.iter_mut().zip(&rows[usize::from(k)].0) {
                *cell -= f * v;
            }
        }
        *cells = left;
    }

    /// The same for up to [`CELLS`] cells.
    #[inline(always)]
    fn subtract_from(&self, cells: &mut [f64], rows: &[Cells]) {
        if let Ok(cells) = <&mut [f64; CELLS]>::try_from(&mut *cells) {
            self.subtract(cells, rows);
        } else {
            let mut padded = ZEROS;
            padded.0[..cells.len()].copy_from_slice(cells);
            self.subtract(&mut padded.0, rows);
            cells.copy_from_slice(&padded.0[..cells.len()]);
        }
    }
}

/// Pivots that still have to be subtracted from an `n x n` matrix: `row i -= factor of row i * row of
/// the pivot`, except where the factor is zero.
pub struct Waiting {
    n: usize,
    most: usize,
    count: usize,
    /// The rows of the pivots: `CELLS` columns of each of them, then the next columns.
    rows: Vec<Cells>,
    /// Their factors in the same order, by the number of the row.
    factors: Vec<Cells>,
    /// For the first `CELLS` rows, the next ones, and so on: a bit for each pivot that has a factor other
    /// than zero there. Dummies often leave most of a matrix empty.
    used: Vec<u64>,
}

impl Waiting {
    /// For an `n x n` matrix.
    pub fn new(n: usize) -> Self {
        // One pivot costs about as much as `n + most` passes over a column.
        let most = (n / 8).clamp(1, MOST);
        let tiles = n.div_ceil(CELLS);
        let cells = vec![ZEROS; tiles * most];
        Self { n, most, count: 0, rows: cells.clone(), factors: cells, used: vec![0; tiles] }
    }

    /// Whether the matrix has to be brought up to date before the next pivot.
    pub fn is_full(&self) -> bool {
        self.count == self.most
    }

    #[inline(always)]
    fn row_cell(&self, k: usize, column: usize) -> f64 {
        self.rows[column / CELLS * self.most + k].0[column % CELLS]
    }

    #[inline(always)]
    fn factor(&self, k: usize, row: usize) -> f64 {
        self.factors[row / CELLS * self.most + k].0[row % CELLS]
    }

    /// The pivots that count for row `i`.
    #[inline(always)]
    fn steps_of(&self, i: usize) -> Steps {
        let mut steps = NO_STEPS;
        for k in each_bit(self.used[i / CELLS]) {
            steps.add(k, self.factor(k, i));
        }
        steps
    }

    /// Another pivot. Its factor for a row is zero where the step is to be left out.
    pub fn push(&mut self, row: &[f64], factors: &[f64]) {
        assert!(self.count < self.most && row.len() == self.n && factors.len() == self.n);
        for (store, list) in [(&mut self.rows, row), (&mut self.factors, factors)] {
            for (cells, list) in store.chunks_exact_mut(self.most).zip(list.chunks(CELLS)) {
                cells[self.count].0[..list.len()].copy_from_slice(list);
            }
        }
        for (used, factors) in self.used.iter_mut().zip(factors.chunks(CELLS)) {
            *used |= u64::from(is_used(factors)) << self.count;
        }
        self.count += 1;
    }

    /// Row `i` is up to date, or was replaced: the pivots so far have nothing to do with it any more.
    pub fn forget_row(&mut self, i: usize) {
        for cells in &mut self.factors[i / CELLS * self.most..][..self.count] {
            cells.0[i % CELLS] = 0.0;
        }
    }

    /// Brings `row`, which is row `i` of the matrix, up to date.
    pub fn subtract_from_row(&self, i: usize, row: &mut [f64]) {
        assert_eq!(row.len(), self.n);
        wide(
            #[inline(always)]
            || {
                let steps = self.steps_of(i);
                if steps.count == 0 {
                    return;
                }
                for (cells, rows) in row.chunks_mut(CELLS).zip(self.rows.chunks_exact(self.most)) {
                    steps.subtract_from(cells, rows);
                }
            },
        );
    }

    /// Brings `column`, which is column `j` of the matrix, up to date. The first `done` pivots were
    /// subtracted from it already.
    pub fn subtract_from_column(&self, j: usize, done: usize, column: &mut [f64]) {
        assert_eq!(column.len(), self.n);
        if done >= self.count {
            return;
        }
        wide(
            #[inline(always)]
            || {
                let mut v = [0.0; MOST];
                for k in done..self.count {
                    v[k] = self.row_cell(k, j);
                }
                let tiles = column.chunks_mut(CELLS).zip(self.factors.chunks_exact(self.most));
                for ((cells, factors), &used) in tiles.zip(&self.used) {
                    let used = used & (u64::MAX << done);
                    if used == 0 {
                        continue;
                    }
                    let mut padded = ZEROS;
                    padded.0[..cells.len()].copy_from_slice(cells);
                    // A copy that stays in registers.
                    let mut left = padded.0;
                    for k in each_bit(used) {
                        let v = v[k];
                        for (cell, &f) in left.iter_mut().zip(&factors[k].0) {
                            *cell -= step(f, v);
                        }
                    }
                    padded.0 = left;
                    cells.copy_from_slice(&padded.0[..cells.len()]);
                }
            },
        );
    }

    /// Cell `j` of the row that `steps` belong to. It is `cell` before the pivots from the number `done` on.
    fn subtract_from_cell(&self, steps: &Steps, j: usize, done: usize, mut cell: f64) -> f64 {
        let rows = &self.rows[j / CELLS * self.most..][..self.most];
        for (&k, f) in steps.pivots.iter().zip(&steps.factors).take(steps.count) {
            if usize::from(k) >= done {
                cell -= f * rows[usize::from(k)].0[j % CELLS];
            }
        }
        cell
    }

    /// Brings the whole matrix up to date. No pivot waits any more. `at_end` gets some rows at a time
    /// with the number of the first, once they are ready.
    pub fn subtract_from_matrix(&mut self, m: &mut [f64], mut at_end: impl FnMut(usize, &mut [f64])) {
        assert_eq!(m.len(), self.n * self.n);
        wide(
            #[inline(always)]
            || {
                for (at, some) in m.chunks_mut(ROWS * self.n.max(1)).enumerate() {
                    self.subtract_from_some_rows(at * ROWS, some);
                    at_end(at * ROWS, some);
                }
            },
        );
        self.count = 0;
        self.used.fill(0);
    }

    /// For at most [`ROWS`] rows from the row `first` on.
    #[inline(always)]
    fn subtract_from_some_rows(&self, first: usize, some: &mut [f64]) {
        let used = self.used[first / CELLS];
        if used == 0 {
            return;
        }
        let mut steps = [NO_STEPS; ROWS];
        let factors = &self.factors[first / CELLS * self.most..][..self.most];
        for k in each_bit(used) {
            for (steps, &f) in steps.iter_mut().zip(&factors[k].0[first % CELLS..]) {
                steps.add(k, f);
            }
        }
        for (at, rows) in self.rows.chunks_exact(self.most).enumerate() {
            for (row, steps) in some.chunks_exact_mut(self.n).zip(&steps) {
                if steps.count > 0 {
                    let end = ((at + 1) * CELLS).min(self.n);
                    steps.subtract_from(&mut row[at * CELLS..end], rows);
                }
            }
        }
    }
}

/// What a sweep leaves in the column of its pivot `d`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Leaves {
    /// `1 / d` on the diagonal and `-f / d` below and above: all pivots together give the inverse.
    Inverse,
    /// `-1 / d` on the diagonal and `f / d` below and above: the inverse with the other sign.
    MinusInverse,
}

impl Leaves {
    /// What becomes of the cell `f` in the column of the pivot `d`. A zero stays, whatever its sign.
    #[inline(always)]
    fn of(self, f: f64, d: f64) -> f64 {
        let part = match self {
            Self::Inverse => -f / d,
            Self::MinusInverse => f / d,
        };
        if f == 0.0 { f } else { part }
    }
}

/// In which order the pivots of a [`Sweep`] will probably come. This only decides which columns are read
/// ahead: any order gives the same numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    Ascending,
    /// The largest cell of the diagonal is the next one.
    LargestFirst,
}

/// Goodnight sweeps of the row-major `n x n` matrix `m`, one pivot at a time in any order:
///
/// ```text
/// row p = row p / d                             d = cell (p, p)
/// row i = row i - b * row p,  cell (i, p) = -b / d       where b = cell (i, p) is not zero
/// cell (p, p) = 1 / d
/// ```
///
/// Both triangles are computed, as they round differently. The matrix is up to date after [`Self::finish`].
pub struct Sweep<'a> {
    m: &'a mut [f64],
    n: usize,
    leaves: Leaves,
    order: Order,
    /// The diagonal as it is now, and which pivots had their turn.
    diagonal: Vec<f64>,
    is_done: Vec<bool>,
    waiting: Waiting,
    /// The waiting pivots, and the column of each as its own sweep left it. `m` has their rows as their
    /// own sweeps left them.
    at: Vec<usize>,
    columns: Vec<f64>,
    row: Vec<f64>,
    column: Vec<f64>,
    /// Columns of `m` that are probably the next ones, and their cells. Each cell of a column is in
    /// another piece of the cache, so they are read while the pass over the matrix has them there.
    ahead: Vec<usize>,
    cells_ahead: Vec<f64>,
}

impl<'a> Sweep<'a> {
    pub fn new(m: &'a mut [f64], n: usize, leaves: Leaves, order: Order) -> Self {
        assert_eq!(m.len(), n * n);
        let waiting = Waiting::new(n);
        Self {
            order,
            ahead: Vec::with_capacity(waiting.most),
            cells_ahead: vec![0.0; waiting.most * n],
            is_done: vec![false; n],
            diagonal: (0..n).map(|i| m[i * n + i]).collect(),
            at: Vec::with_capacity(waiting.most),
            columns: vec![0.0; waiting.most * n],
            row: vec![0.0; n],
            column: vec![0.0; n],
            m,
            n,
            leaves,
            waiting,
        }
    }

    /// The diagonal of the matrix as it is now.
    pub fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    /// Sweeps the pivot `p`.
    pub fn pivot(&mut self, p: usize) {
        self.make_room();
        let n = self.n;
        let d = self.diagonal[p];
        if let Some(at) = self.ahead.iter().position(|&column| column == p) {
            self.column.copy_from_slice(&self.cells_ahead[at * n..(at + 1) * n]);
            // The rows of the waiting pivots were replaced since.
            for &w in &self.at {
                self.column[w] = self.m[w * n + p];
            }
        } else {
            for (cell, row) in self.column.iter_mut().zip(self.m.chunks_exact(n)) {
                *cell = row[p];
            }
        }
        self.waiting.subtract_from_column(p, 0, &mut self.column);
        self.row.copy_from_slice(&self.m[p * n..(p + 1) * n]);
        self.waiting.subtract_from_row(p, &mut self.row);
        let steps = self.waiting.steps_of(p);
        for (k, &w) in self.at.iter().enumerate() {
            self.row[w] = self.waiting.subtract_from_cell(&steps, w, k + 1, self.columns[k * n + p]);
        }
        let left = &mut self.columns[self.at.len() * n..][..n];
        let (row, column, diagonal, leaves) = (&mut self.row, &mut self.column, &mut self.diagonal, self.leaves);
        wide(
            #[inline(always)]
            || {
                for v in row.iter_mut() {
                    *v /= d;
                }
                left.copy_from_slice(column);
                let tiles = left.chunks_mut(CELLS).zip(diagonal.chunks_mut(CELLS)).zip(row.chunks(CELLS));
                for ((left, diagonal), row) in tiles {
                    if !is_used(left) {
                        continue;
                    }
                    for ((left, cell), v) in left.iter_mut().zip(diagonal).zip(row) {
                        *cell -= step(*left, *v);
                        *left = leaves.of(*left, d);
                    }
                }
            },
        );
        let corner = leaves.of(-1.0, d);
        (left[p], self.diagonal[p], self.column[p]) = (corner, corner, 0.0);
        self.replace_row(p);
    }

    /// Sets the row and the column `p` to zero.
    pub fn clear(&mut self, p: usize) {
        self.make_room();
        self.row.fill(0.0);
        self.column.fill(0.0);
        self.columns[self.at.len() * self.n..][..self.n].fill(0.0);
        self.diagonal[p] = 0.0;
        self.replace_row(p);
    }

    /// Row `p` becomes `self.row`, which waits with the factors `self.column`.
    fn replace_row(&mut self, p: usize) {
        let n = self.n;
        self.m[p * n..(p + 1) * n].copy_from_slice(&self.row);
        for (column, &w) in self.columns.chunks_exact_mut(n).zip(&self.at) {
            column[p] = self.row[w];
        }
        self.waiting.forget_row(p);
        self.waiting.push(&self.row, &self.column);
        self.at.push(p);
        self.is_done[p] = true;
    }

    fn make_room(&mut self) {
        if self.waiting.is_full() {
            self.catch_up();
        }
    }

    /// Brings the matrix up to date.
    fn catch_up(&mut self) {
        if self.at.is_empty() {
            return;
        }
        let n = self.n;
        for (k, (&w, column)) in self.at.iter().zip(self.columns.chunks_exact_mut(n)).enumerate() {
            self.waiting.subtract_from_column(w, k + 1, column);
        }
        self.look_ahead();
        let (at, columns) = (&self.at, &self.columns);
        let (ahead, cells_ahead) = (&self.ahead, &mut self.cells_ahead);
        self.waiting.subtract_from_matrix(
            self.m,
            #[inline(always)]
            |first, rows| {
                for (&w, column) in at.iter().zip(columns.chunks_exact(n)) {
                    for (row, cell) in rows.chunks_exact_mut(n).zip(&column[first..]) {
                        row[w] = *cell;
                    }
                }
                for (&p, column) in ahead.iter().zip(cells_ahead.chunks_exact_mut(n)) {
                    for (row, cell) in rows.chunks_exact(n).zip(&mut column[first..]) {
                        *cell = row[p];
                    }
                }
            },
        );
        self.at.clear();
    }

    /// Guesses which pivots come next.
    fn look_ahead(&mut self) {
        let (is_done, diagonal, most) = (&self.is_done, &self.diagonal, self.waiting.most);
        self.ahead.clear();
        let left = (0..self.n).filter(|&p| !is_done[p]);
        match self.order {
            Order::Ascending => self.ahead.extend(left.take(most)),
            Order::LargestFirst => {
                let mut left: Vec<usize> = left.collect();
                if left.len() > most {
                    left.select_nth_unstable_by(most - 1, |&a, &b| diagonal[b].total_cmp(&diagonal[a]).then(a.cmp(&b)));
                    left.truncate(most);
                }
                self.ahead.extend(left);
            }
        }
    }

    /// The matrix has all sweeps now.
    pub fn finish(mut self) {
        self.catch_up();
    }
}

/// Gives both cells `(i, j)` and `(j, i)` of the `n x n` matrix `m` their mean.
pub fn symmetrize(m: &mut [f64], n: usize) {
    /// Rows and columns that are taken together: a column of a large matrix has each cell in another
    /// piece of the cache.
    const SIDE: usize = 32;
    for top in (0..n).step_by(SIDE) {
        for left in (0..=top).step_by(SIDE) {
            for i in top..(top + SIDE).min(n) {
                for j in left..(left + SIDE).min(i) {
                    let v = 0.5 * (m[i * n + j] + m[j * n + i]);
                    m[i * n + j] = v;
                    m[j * n + i] = v;
                }
            }
        }
    }
}

/// Symmetric matrices of cross products for tests, with their sizes: dense ones and such of dummies, with
/// columns that repeat or add up to others, tied, empty, tiny and huge ones, and a few cells that are no
/// numbers.
#[cfg(test)]
pub(crate) fn test_matrices(count: usize, largest: usize) -> Vec<(Vec<f64>, usize)> {
    let mut rng = crate::rng::SplitMix64::new(20261231);
    let mut below = move |n: usize| (rng.next_f64() * n as f64) as usize;
    let matrix = |case: usize| {
        let k = if case < 40 { case } else { 1 + below(largest) };
        let rows = 1 + below(2 * k + 2);
        let mut x = vec![0.0; rows * k];
        let is_dense = case.is_multiple_of(3);
        for j in 0..k {
            let kind = below(12);
            let (one, other) = (below(j + 1), below(j + 1));
            for i in 0..rows {
                let fresh = if is_dense { below(2001) as f64 / 700.0 - 1.4 } else { f64::from(below(9) == 0) };
                x[i * k + j] = match kind {
                    0 => 0.0,
                    1 if j > 0 => x[i * k + one],
                    2 if j > 0 => x[i * k + one] + x[i * k + other],
                    3 => fresh * 1e-80,
                    4 => fresh * 1e75,
                    _ => fresh,
                };
            }
        }
        let mut a = vec![0.0; k * k];
        for row in x.chunks_exact(k.max(1)) {
            for i in (0..k).filter(|&i| row[i] != 0.0) {
                for j in 0..k {
                    a[i * k + j] += row[i] * row[j];
                }
            }
        }
        if k > 0 && case % 7 == 6 {
            let (i, j) = (below(k), below(k));
            let odd = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, -1.0][below(5)];
            (a[i * k + j], a[j * k + i]) = (odd, odd);
        }
        (a, k)
    };
    (0..count).map(matrix).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition of a sweep, one pivot after the other.
    fn sweep(m: &mut [f64], n: usize, p: usize, leaves: Leaves) {
        let d = m[p * n + p];
        let pivot: Vec<f64> = m[p * n..(p + 1) * n].iter().map(|v| v / d).collect();
        for (i, row) in m.chunks_exact_mut(n).enumerate() {
            let b = row[p];
            if i == p {
                row.copy_from_slice(&pivot);
                row[p] = if leaves == Leaves::Inverse { 1.0 / d } else { -1.0 / d };
            } else if b != 0.0 {
                for (x, v) in row.iter_mut().zip(&pivot) {
                    *x -= b * v;
                }
                row[p] = if leaves == Leaves::Inverse { -b / d } else { b / d };
            }
        }
    }

    fn bits(m: &[f64]) -> Vec<u64> {
        m.iter().map(|v| if v.is_nan() { 1 } else { v.to_bits() }).collect()
    }

    #[test]
    fn sweeps_have_the_bits_of_their_definition_in_any_order() {
        for (case, (a, n)) in test_matrices(60, 230).into_iter().enumerate() {
            for leaves in [Leaves::Inverse, Leaves::MinusInverse] {
                for order in [Order::Ascending, Order::LargestFirst] {
                    let (mut m, mut plain) = (a.clone(), a.clone());
                    let mut sweeps = Sweep::new(&mut m, n, leaves, order);
                    // An order that `order` does not foresee, and not all of the pivots.
                    for p in (0..n).rev().filter(|p| p % 5 != 1) {
                        let diagonal: Vec<f64> = (0..n).map(|i| plain[i * n + i]).collect();
                        assert_eq!(bits(sweeps.diagonal()), bits(&diagonal), "case {case}, size {n}, pivot {p}");
                        if diagonal[p] == 0.0 || p % 11 == 3 {
                            sweeps.clear(p);
                            for i in 0..n {
                                (plain[p * n + i], plain[i * n + p]) = (0.0, 0.0);
                            }
                        } else {
                            sweeps.pivot(p);
                            sweep(&mut plain, n, p, leaves);
                        }
                    }
                    sweeps.finish();
                    assert!(bits(&m) == bits(&plain), "case {case}, size {n}, {leaves:?}, {order:?}");
                }
            }
        }
    }

    #[test]
    fn symmetrize_gives_both_cells_their_mean() {
        for n in [0usize, 1, 2, 31, 32, 33, 100] {
            let a: Vec<f64> = (0..n * n).map(|i| ((i * 37 % 101) as f64 - 50.0) / 7.0).collect();
            let mut m = a.clone();
            symmetrize(&mut m, n);
            for i in 0..n {
                for j in 0..n {
                    let mean = if i == j { a[i * n + j] } else { 0.5 * (a[i * n + j] + a[j * n + i]) };
                    assert_eq!(m[i * n + j].to_bits(), mean.to_bits(), "{n} {i} {j}");
                }
            }
        }
    }
}
