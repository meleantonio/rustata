//! The inverse of an information matrix with many dummies, for the cost of its cells that are not zero.
//!
//! The information of a likelihood is `X'WX` with other weights in every step, so two dummies of a
//! factor that never share a row have a zero there as well. The other inverses of the likelihood
//! commands take `p^3` operations in every step of Newton's method: with 1,000 dummies that was most
//! of the time of `poisson` and `logit`. Here the [`Solver`] of `regress` goes through the dummies one
//! by one, and only the constant, the full columns and the levels of small factors form a full matrix.
//!
//! The cells of the information are numbers, not double-double. So the inverse is the exact one of a
//! matrix that is rounded once, which the other ways only approach.

use std::cell::Cell;

use faer::{MatMut, MatRef};

use super::blocks::{BlockFactor, MIN_LISTED, Products, Solver};
use super::{Double, has_fused_instructions};
use crate::runtime::expr_ext::ExpressionState;
use crate::session::{SessionError, StataSession};

/// The largest sum of the diagonal of the inverse, with the matrix scaled to ones on its diagonal.
///
/// No eigenvalue of the scaled matrix is then below 1e-7, and neither is what all other columns leave
/// of any column. The other ways take a matrix for singular if a column has less than 1e-9 of its
/// square left, or less than that, and their rounding is like a change of the scaled matrix by at most
/// `p^2` times the machine precision, 1e-9 for 3,000 columns. So they find the same: all columns count.
const MAX_GROWTH: f64 = 1e7;

/// What is left of a column in its own unit has to be more than ten times the 1e-19 below which a
/// sweep leaves it out.
const LEAST_LEFT: f64 = 1e-18;

/// See [`SparseInverse::may_be_rounding`]. With this share of the information on another dummy, a sum of
/// products with `1 - p` is exact to about 1e-4.
const LEAST_SHARE: f64 = 1e-12;

/// `A^-1` of a positive definite matrix that is mostly zeros.
pub(crate) struct SparseInverse {
    n: usize,
    factor: BlockFactor,
    /// The smallest number on the diagonal for a dummy, as a share of the largest.
    least_share: f64,
}

/// A symmetric matrix, row by row.
struct Matrix<'a> {
    cells: &'a [f64],
    n: usize,
}

impl Products for Matrix<'_> {
    fn at(&self, i: usize, j: usize) -> Double {
        Double(self.cells[i * self.n + j], 0.0)
    }

    #[inline(always)]
    fn is_zero(&self, i: usize, j: usize) -> bool {
        self.cells[i * self.n + j] == 0.0
    }
}

impl Matrix<'_> {
    /// The columns with a few cells that are not zero, and the others. `None` if there are few of the
    /// first, or if the matrix is not symmetric.
    fn columns(&self) -> Option<(Vec<usize>, Vec<usize>)> {
        let n = self.n;
        let most = n / 8;
        let (mut listed, mut full) = (Vec::new(), Vec::new());
        for (i, row) in self.cells.chunks_exact(n).enumerate() {
            let count = row.iter().filter(|&&v| v != 0.0).count();
            if count > most {
                full.push(i);
                if full.len() + MIN_LISTED > n {
                    return None;
                }
            } else {
                listed.push(i);
            }
        }
        let is_same =
            |i: usize, j: usize| self.cells[i * n + j].to_bits() == self.cells[j * n + i].to_bits();
        let is_symmetric = (listed.iter())
            .all(|&i| (0..n).all(|j| self.cells[i * n + j] == 0.0 || is_same(i, j)))
            && (0..n).all(|i| full.iter().all(|&j| is_same(i, j)));
        is_symmetric.then_some((listed, full))
    }
}

/// The other ways may take a matrix for singular, or are far from exact.
struct NearlySingular;

impl SparseInverse {
    /// `None` outside of the commands that [`settle`] runs, if the matrix has fewer than [`MIN_LISTED`]
    /// dummies or takes about as long in the other ways, or if they may take it for singular.
    pub(crate) fn of(cells: &[f64], n: usize) -> Option<Self> {
        let way = WAY.get();
        if !way.may_use_blocks || n < MIN_LISTED {
            return None;
        }
        let found = Self::find(cells, n);
        match &found {
            Ok(Some(_)) => WAY.set(Way {
                has_used_blocks: true,
                ..way
            }),
            Ok(None) => doubt(),
            Err(NearlySingular) => reject_blocks(),
        }
        found.ok().flatten()
    }

    /// `None` if the matrix has few dummies or takes about as long in the other ways.
    fn find(cells: &[f64], n: usize) -> Result<Option<Self>, NearlySingular> {
        if n < MIN_LISTED || !has_fused_instructions() {
            return Ok(None);
        }
        let matrix = Matrix { cells, n };
        let Some((listed, full)) = matrix.columns() else {
            return Ok(None);
        };
        let squares: Vec<f64> = (0..n).map(|i| cells[i * n + i]).collect();
        // Not true for a missing value either.
        if !squares.iter().all(|v| (1e-200..1e200).contains(v)) {
            return Err(NearlySingular);
        }
        let least = listed.iter().map(|&i| squares[i]).fold(f64::MAX, f64::min);
        let largest = listed.iter().map(|&i| squares[i]).fold(0.0, f64::max);
        let solver = Solver {
            products: &matrix,
            listed,
            full,
            regressors: n,
            squares: &squares,
            raw_squares: &squares,
            limit: None,
            may_omit: false,
            error: 0.0,
            max_growth: MAX_GROWTH,
        };
        let Some(order) = solver.order() else {
            return Ok(None);
        };
        // A column with a value in more than a tenth of the rows is no list. There are at most nine blocks
        // with one, as no two blocks share a row.
        let sizes = || order.blocks.iter().map(Vec::len);
        if sizes().sum::<usize>() < MIN_LISTED + 9 * sizes().max().unwrap_or(0) {
            return Ok(None);
        }
        let factor = solver.solve_in(order).ok_or(NearlySingular)?;
        // Not true for a missing value either.
        if !factor.left.iter().all(|&left| left > LEAST_LEFT) {
            return Err(NearlySingular);
        }
        Ok(Some(Self {
            n,
            factor,
            least_share: least / largest,
        }))
    }

    /// Whether the information on a dummy may be nothing but rounding, if it is a sum of products with
    /// `1 - p` for probabilities `p`. A step that goes too far can leave a level with a `p` of one but for
    /// the last digits, and the next step for it is noise.
    pub(crate) fn may_be_rounding(&self) -> bool {
        self.least_share < LEAST_SHARE
    }

    /// `A^-1 v`
    pub(crate) fn times(&self, v: &[f64]) -> Vec<f64> {
        self.factor.inverse_times(v)
    }

    /// All cells.
    pub(crate) fn cells(&self) -> Vec<f64> {
        let mut cells = vec![0.0; self.n * self.n];
        let matrix = MatMut::from_column_major_slice_mut(&mut cells, self.n, self.n);
        self.factor.add_inverse_to(matrix);
        cells
    }

    /// The cells of `factor A^-1 M A^-1` for the symmetric `M` with the cells `meat`.
    pub(crate) fn sandwich(&self, meat: &[f64], factor: f64) -> Vec<f64> {
        let n = self.n;
        let mut cells = vec![0.0; n * n];
        let matrix = MatMut::from_column_major_slice_mut(&mut cells, n, n);
        let meat = MatRef::from_column_major_slice(meat, n, n);
        self.factor.add_sandwich_to(meat, factor, matrix);
        cells
    }
}

/// How a command inverts its matrices.
#[derive(Clone, Copy)]
struct Way {
    may_use_blocks: bool,
    has_used_blocks: bool,
    is_in_doubt: bool,
    /// Not even a command inside this one may use blocks.
    is_closed: bool,
    /// See [`variance_rounding`].
    rounding: f64,
}

const ALL_CELLS: Way = Way {
    may_use_blocks: false,
    has_used_blocks: false,
    is_in_doubt: false,
    is_closed: false,
    rounding: f64::INFINITY,
};

thread_local! {
    static WAY: Cell<Way> = const { Cell::new(ALL_CELLS) };
}

#[cfg(test)]
thread_local! {
    /// How many commands have started again.
    pub(crate) static SECOND_RUNS: Cell<usize> = const { Cell::new(0) };
}

/// The way of the code around, which it gets back at the end.
pub(crate) struct Outer(Way);

impl Drop for Outer {
    fn drop(&mut self) {
        WAY.set(self.0);
    }
}

/// Runs a command that may use [`SparseInverse`], and once more without it if that is not certain to
/// decide everything in the same way.
///
/// The last digits are not those of the inverse of all cells. So where a number is close to its limit,
/// the command starts again: the number of iterations, `e(converged)` and the ranks are what they always
/// were. It also does where a matrix is nearly singular, as for a base level without a single count. Such
/// estimates run to infinity, and rounding decides on more than their last digits.
///
/// Results in doubt cannot be posted, see [`settled`]. Until then the command may not print, nor change
/// more than the active estimates, which it puts back, the sort stream and what expressions change.
pub(crate) fn settle<T>(
    session: &mut StataSession,
    run: impl Fn(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    if WAY.get().is_closed {
        return run(session);
    }
    let _outer = Outer(WAY.replace(Way {
        may_use_blocks: true,
        ..ALL_CELLS
    }));
    // An `if` or a weight can draw random numbers, or look for a text.
    let before = ExpressionState::of(session);
    let result = run(session);
    if is_in_doubt() && result.as_ref().is_err_and(|e| !e.is_interrupted()) {
        WAY.set(ALL_CELLS);
        before.put_back(session);
        #[cfg(test)]
        SECOND_RUNS.set(SECOND_RUNS.get() + 1);
        return run(session);
    }
    result
}

/// No blocks while the result lives.
pub(crate) fn all_cells() -> Outer {
    Outer(WAY.replace(Way {
        is_closed: true,
        ..ALL_CELLS
    }))
}

/// [`all_cells`] for a fit with so few columns that there are no blocks, as the constant-only model of a
/// command. Its last digits are the ones they always were, whatever the command did before.
pub(crate) fn small_model(columns: usize) -> Option<Outer> {
    (columns < MIN_LISTED).then(all_cells)
}

pub(crate) fn is_in_doubt() -> bool {
    WAY.get().is_in_doubt
}

/// Whether the last digits of the command that runs may be others than without blocks.
pub(crate) fn has_used_blocks() -> bool {
    WAY.get().has_used_blocks
}

/// The most by which rounding can have moved an eigenvalue of the correlations of the coefficients.
/// Infinite if nobody has computed that for the variance of the command.
pub(crate) fn variance_rounding() -> f64 {
    WAY.get().rounding
}

pub(crate) fn note_variance_rounding(rounding: f64) {
    WAY.set(Way {
        rounding,
        ..WAY.get()
    });
}

/// An error that only [`settle`] sees, if a decision is in doubt.
pub(crate) fn settled() -> Result<(), SessionError> {
    if is_in_doubt() {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    Ok(())
}

/// The last digits may decide. Without blocks so far they are the ones they always were.
pub(crate) fn doubt() {
    if has_used_blocks() {
        reject_blocks();
    }
}

/// The rest of the command may not use blocks, and it is in doubt if it already has.
pub(crate) fn reject_blocks() {
    let way = WAY.get();
    WAY.set(Way {
        is_in_doubt: way.is_in_doubt || way.has_used_blocks,
        is_closed: way.is_closed,
        ..ALL_CELLS
    });
}

/// The comparisons of a fit. They raise a [`doubt`] if they are close.
#[derive(Default)]
pub(crate) struct Decisions {
    /// Whether two likelihoods were equal up to rounding, so that the last digits decided on the length
    /// of the last step.
    is_tie: bool,
}

impl Decisions {
    /// `value < limit`
    pub(crate) fn is_below(&self, value: f64, limit: f64) -> bool {
        let near = if self.is_tie { 1e3 } else { 1.0 + 1e-3 };
        if limit / near < value && value < limit * near {
            doubt();
        }
        value < limit
    }

    /// `value <= limit`
    pub(crate) fn is_at_most(&self, value: f64, limit: f64) -> bool {
        self.is_below(value, limit) || value == limit
    }

    /// Whether the likelihood `new` is not below `old` by more than the `limit`.
    pub(crate) fn is_no_loss(&self, new: f64, old: f64, limit: f64) -> bool {
        if (0.5 * limit..2.0 * limit).contains(&(old - new)) {
            doubt();
        }
        new >= old - limit
    }

    /// Whether the likelihood `new` is larger than `old` by more than the `limit`.
    pub(crate) fn is_large_gain(&self, new: f64, old: f64, limit: f64) -> bool {
        if (new - old - limit).abs() <= 1e-3 * limit + 1e-12 * new.abs() {
            doubt();
        }
        new > old + limit
    }

    /// Whether the likelihood `new` is larger than `old`.
    pub(crate) fn is_gain(&mut self, new: f64, old: f64) -> bool {
        self.is_tie |= (new - old).abs() <= 1e-12 * old.abs();
        new > old
    }
}

/// How far the last digits can have moved the coefficients of a fit by now.
///
/// Close to the maximum a step of Newton's method makes such errors much smaller. Far from it a step can
/// go too far, and the next ones multiply them: after ten steps a fit is on another path, without one
/// comparison that was close, and takes another number of steps. The step for a dummy is its score divided
/// by its information `h`. So where a step of `times` its length leads changes `1 - times - log(h_new / h)`
/// times as much as where it started, for one that is not too long.
pub(crate) struct Drift {
    /// Empty before the first step.
    coefficients: Vec<Moved>,
    /// See [`SparseInverse::may_be_rounding`].
    has_probabilities: bool,
}

#[derive(Clone, Copy)]
struct Moved {
    /// How far it can have moved, as a change of the linear predictor.
    error: f64,
    /// The largest information on it so far.
    largest: f64,
    /// The size of the regressor, or one.
    size: f64,
}

impl Drift {
    /// More than that could count for a comparison that [`Decisions`] does not find close.
    const LIMIT: f64 = 1e-7;

    pub(crate) fn new(has_probabilities: bool) -> Self {
        Self {
            coefficients: Vec::new(),
            has_probabilities,
        }
    }

    /// After a step of `times` its length from `from` with the information `old` to `to` with `new`.
    /// Raises a [`doubt`] if the errors are too large.
    pub(crate) fn step(
        &mut self,
        (from, old): (&[f64], &[f64]),
        (to, new): (&[f64], &[f64]),
        times: f64,
    ) {
        if !has_used_blocks() {
            return;
        }
        let n = from.len();
        if self.coefficients.is_empty() {
            let of_all = |i: usize| old[i * n + i];
            let mut sorted: Vec<f64> = (0..n).map(of_all).collect();
            // Most are dummies, so this is about the sum for all rows.
            let rows = n as f64 * *sorted.select_nth_unstable_by(n / 2, f64::total_cmp).1;
            let start = |i: usize| Moved {
                error: 0.0,
                largest: 0.0,
                size: (of_all(i) / rows).sqrt().max(1.0),
            };
            self.coefficients = (0..n).map(start).collect();
        }
        let mut most = 0.0_f64;
        for (i, at) in self.coefficients.iter_mut().enumerate() {
            let (h, h_new) = (old[i * n + i], new[i * n + i]);
            at.largest = at.largest.max(h).max(h_new);
            let share = match self.has_probabilities {
                true => at.largest / h,
                false => 0.0,
            };
            // A coefficient far from zero belongs to a regressor in small units.
            let units = 1.0 + 0.02 * from[i].abs().max(to[i].abs());
            let length = (to[i] - from[i]).abs() * at.size / units;
            let growth = (1.0 - times).abs() + (h_new / h).ln().abs();
            at.error = growth * at.error + (1e-13 + 1e-16 * share) * length;
            // Without information on it a coefficient means nothing to the others.
            let counts = at.error * (h_new / at.largest);
            most = match counts.is_nan() {
                true => f64::INFINITY,
                false => most.max(counts),
            };
        }
        if most > Self::LIMIT {
            doubt();
        }
        // The other coefficients follow.
        for at in &mut self.coefficients {
            at.error = at.error.max(most);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::commands::eval_row_mask;
    use crate::estimation::fixreg_bridge::scale_invariant_rank_row_major;
    use crate::estimation::ml::free_beside_others;
    use crate::estimation::ml_common::{
        invert_sym, mat_vec, matmul, rank_of_pivots, sym_invsym_pivoted, wald,
    };

    /// Numbers between -1 and 1.
    fn noise() -> impl FnMut() -> f64 {
        let mut state = 7_u64;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        }
    }

    /// `X'WX` of `n` rows with random weights for the dummies of a factor and of a small one, a regressor,
    /// and a constant.
    fn information(levels: usize, n: usize, mut next: impl FnMut() -> f64) -> (Vec<f64>, usize) {
        const SMALL: usize = 4;
        let p = levels + SMALL + 1;
        let mut cells = vec![0.0; p * p];
        for i in 0..n {
            let mut row = vec![(p - 2, next()), (p - 1, 1.0)];
            row.extend((i % (levels + 1)).checked_sub(1).map(|level| (level, 1.0)));
            row.extend(
                (i % 11 % SMALL)
                    .checked_sub(1)
                    .map(|level| (levels + level, 1.0)),
            );
            let weight = 1.1 + next();
            for &(a, u) in &row {
                for &(b, v) in &row {
                    cells[a * p + b] += weight * (u * v);
                }
            }
        }
        (cells, p)
    }

    fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let size = b.iter().fold(0.0_f64, |size, v| size.max(v.abs()));
        let gaps = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        gaps.fold(0.0, f64::max) / size
    }

    fn blocks(cells: &[f64], p: usize) -> Option<SparseInverse> {
        SparseInverse::find(cells, p).ok().flatten()
    }

    #[test]
    fn the_inverse_and_its_products_are_those_of_all_cells() {
        if !has_fused_instructions() {
            return;
        }
        let (cells, p) = information(300, 2_000, noise());
        let blocks = blocks(&cells, p).unwrap();
        let inverse = blocks.cells();
        assert!(largest_gap(&inverse, &invert_sym(&cells, p).unwrap()) < 1e-11);
        let is_symmetric = |at: usize| inverse[at] == inverse[at % p * p + at / p];
        assert!((0..p * p).all(is_symmetric));

        let v: Vec<f64> = (0..p).map(|i| (i as f64).sin()).collect();
        assert!(largest_gap(&blocks.times(&v), &mat_vec(&inverse, &v, p)) < 1e-12);

        let (meat, _) = information(300, 1_500, noise());
        let left = matmul(&inverse, &meat, p, p, p);
        let all: Vec<f64> = matmul(&left, &inverse, p, p, p)
            .iter()
            .map(|v| 1.5 * v)
            .collect();
        assert!(largest_gap(&blocks.sandwich(&meat, 1.5), &all) < 1e-12);
    }

    #[test]
    fn information_that_is_only_rounding_is_noticed() {
        let (mut cells, p) = information(300, 2_000, noise());
        let may_be_rounding = |cells: &[f64]| {
            let inverse = SparseInverse::find(cells, p).ok().flatten();
            inverse.map(|inverse| inverse.may_be_rounding())
        };
        let found = has_fused_instructions().then_some(false);
        assert_eq!(may_be_rounding(&cells), found);
        // A level with less and less information, and then a regressor in small units.
        for (column, times, is_rounding) in [
            (0, 1e-5, false),
            (0, 1e-2, true),
            (0, 1e7, false),
            (p - 2, 1e-9, false),
        ] {
            for i in 0..p {
                cells[column * p + i] *= times;
                cells[i * p + column] *= times;
            }
            assert_eq!(
                may_be_rounding(&cells),
                found.map(|_| is_rounding),
                "{column} {times:e}"
            );
        }
    }

    #[test]
    fn rounding_that_grows_from_step_to_step_is_noticed() {
        let (cells, p) = information(300, 2_000, noise());
        // Whether steps of a level, each with its length and the information after it, are in doubt.
        let is_in_doubt_after = |has_probabilities: bool, steps: &[(f64, f64)]| {
            let _outer = Outer(WAY.replace(Way {
                may_use_blocks: true,
                has_used_blocks: true,
                ..ALL_CELLS
            }));
            let mut drift = Drift::new(has_probabilities);
            let (mut from, mut old) = (vec![0.0; p], cells.clone());
            for &(move_by, information) in steps {
                let (mut to, mut new) = (from.clone(), old.clone());
                to[0] += move_by;
                new[0] = information * cells[0];
                drift.step((&from, &old), (&to, &new), 1.0);
                (from, old) = (to, new);
            }
            is_in_doubt()
        };
        // Converges, or runs to infinity.
        let steps = [
            (2.0, 0.3),
            (0.5, 0.2),
            (0.1, 0.19),
            (1e-3, 0.19),
            (1e-6, 0.19),
        ];
        assert!(!is_in_doubt_after(true, &steps));
        let steps: Vec<_> = (1..25).map(|i| (1.0, f64::from(-i).exp())).collect();
        assert!(!is_in_doubt_after(true, &steps));
        // Goes too far once, and comes back from where nothing was left but rounding.
        let steps = [(20.0, 1e-9), (-19.0, 0.2)];
        assert!(is_in_doubt_after(true, &steps));
        assert!(!is_in_doubt_after(false, &steps));
        // Goes too far again and again.
        let steps: Vec<_> = (0..12)
            .map(|i| if i % 2 == 0 { (9.0, 1e-4) } else { (-9.0, 0.9) })
            .collect();
        assert!(is_in_doubt_after(false, &steps));
        assert!(!is_in_doubt_after(false, &steps[..4]));
        assert!(is_in_doubt_after(false, &[(1.0, f64::NAN)]));

        // The coefficient of a regressor in small units is large.
        let steps = |units: f64, lengths: &[f64]| {
            let _outer = Outer(WAY.replace(Way {
                has_used_blocks: true,
                ..ALL_CELLS
            }));
            let mut cells = cells.clone();
            (0..p).for_each(|i| {
                cells[(p - 2) * p + i] *= units;
                cells[i * p + p - 2] *= units;
            });
            let mut drift = Drift::new(false);
            let mut from = vec![0.0; p];
            for length in lengths {
                let mut to = from.clone();
                to[p - 2] += length / units;
                drift.step((&from, &cells), (&to, &cells), 1.0);
                from = to;
            }
            is_in_doubt()
        };
        for units in [1e-9, 1.0, 1e9] {
            assert!(!steps(units, &[2.0, 0.5, 0.01]), "{units:e}");
        }
        // One in large units is of the size of the others only with a small coefficient.
        assert!(steps(1e9, &[1e9]));
    }

    #[test]
    fn a_doubtful_matrix_is_left_to_the_other_ways() {
        let (cells, p) = information(300, 2_000, noise());
        assert_eq!(blocks(&cells, p).is_some(), has_fused_instructions());
        let changed = |change: &dyn Fn(&mut Vec<f64>)| {
            let mut cells = cells.clone();
            change(&mut cells);
            blocks(&cells, p).is_none()
        };
        // A regressor that is nearly the constant.
        assert!(changed(&|cells| {
            for i in 0..p {
                let cell = 1e-5 * cells[i * p + p - 2] + cells[i * p + p - 1];
                cells[i * p + p - 2] = cell;
            }
            for i in 0..p {
                let cell = 1e-5 * cells[(p - 2) * p + i] + cells[(p - 1) * p + i];
                cells[(p - 2) * p + i] = cell;
            }
        }));
        assert!(changed(&|cells| cells[5 * p + 5] = 0.0));
        assert!(changed(&|cells| cells[5 * p + 5] *= 0.5));
        assert!(changed(&|cells| cells[5 * p + 5] = f64::NAN));
        assert!(changed(&|cells| cells[5 * p + p - 1] *= 1.0 + 1e-15));
        assert!(changed(&|cells| cells.iter_mut().for_each(|v| *v *= 1e-20)));
        // Few levels.
        let (cells, p) = information(255, 2_000, noise());
        assert!(blocks(&cells, p).is_none());
    }

    /// How often a command runs that inverts a matrix in blocks, if it may, and then does a `step`.
    fn runs(step: &dyn Fn()) -> usize {
        runs_in(&mut StataSession::new("."), &|_| step())
    }

    fn runs_in(session: &mut StataSession, step: &dyn Fn(&mut StataSession)) -> usize {
        let (cells, p) = information(300, 2_000, noise());
        let (runs, drawn) = (Cell::new(0), Cell::new(0.0));
        settle(session, |session| {
            // The random numbers of both runs are the same.
            let random = session.rng_uniform();
            assert!(runs.get() == 0 || random == drawn.get());
            runs.set(runs.get() + 1);
            drawn.set(random);
            let may_use_blocks = has_fused_instructions() && runs.get() == 1;
            assert_eq!(SparseInverse::of(&cells, p).is_some(), may_use_blocks);
            step(session);
            settled()
        })
        .unwrap();
        assert!(!is_in_doubt() && SparseInverse::of(&cells, p).is_none());
        runs.get()
    }

    #[test]
    fn a_second_run_sees_the_matches_of_regexm_from_before_the_first() {
        let session = &mut StataSession::new(".");
        let data = "set obs 3\ngen s = cond(_n == 1, \"cat\", \"dog\")\n";
        session.run_script(data).unwrap();
        session
            .run_script("scalar found = regexm(\"seed\", \"(seed)\")\n")
            .unwrap();
        let seen = RefCell::new(Vec::new());
        let condition = "regexs(1) == \"seed\" & regexm(s, \"(cat)\")";
        let step = |session: &mut StataSession| {
            let rows = eval_row_mask(session, Some(condition), None).unwrap();
            (seen.borrow_mut()).push((rows, session.last_regex_captures()));
            // Close to its limit.
            Decisions::default().is_below(1e-5 * (1.0 - 1e-9), 1e-5);
        };
        let again = if has_fused_instructions() { 2 } else { 1 };
        assert_eq!(runs_in(session, &step), again);
        let seen = seen.take();
        assert_eq!(seen[0].0, [true, false, false]);
        assert!(seen.iter().all(|run| *run == seen[0]), "{seen:?}");
    }

    #[test]
    fn a_number_close_to_its_limit_starts_the_command_again() {
        let all = Decisions::default;
        let again = if has_fused_instructions() { 2 } else { 1 };
        assert_eq!(runs(&|| assert!(all().is_below(0.9e-5, 1e-5))), 1);
        assert_eq!(runs(&|| assert!(!all().is_below(1.1e-5, 1e-5))), 1);
        let close = 1e-5 * (1.0 - 1e-9);
        assert_eq!(runs(&|| assert!(all().is_below(close, 1e-5))), again);
        let close = 1e-5 * (1.0 + 1e-9);
        assert_eq!(runs(&|| assert!(!all().is_below(close, 1e-5))), again);
        // The last digits decided on the length of the step before.
        let after_tie = || {
            let mut decisions = all();
            assert!(decisions.is_gain(-100.0, -100.0 - 1e-13));
            assert!(decisions.is_below(0.9e-5, 1e-5));
        };
        assert_eq!(runs(&after_tie), again);

        let loss = |loss: f64| all().is_no_loss(-1.0 - loss, -1.0, 1e-12);
        assert_eq!(runs(&|| assert!(loss(0.0))), 1);
        assert_eq!(runs(&|| assert!(loss(0.9e-12))), again);
        let gain = |gain: f64| all().is_large_gain(-1.0 + gain, -1.0, 1e-4);
        assert_eq!(runs(&|| assert!(gain(0.1))), 1);
        assert_eq!(runs(&|| assert!(gain(1.1e-4))), 1);
        assert_eq!(runs(&|| assert!(gain(1.0001e-4))), again);
    }

    #[test]
    fn a_rank_that_is_not_clear_starts_the_command_again() {
        type Count = fn(&[f64]) -> usize;
        let again = if has_fused_instructions() { 2 } else { 1 };
        let v = |covariance: f64| [1.0, covariance, covariance, 1.0];
        let runs_with = |rounding: f64, step: &dyn Fn()| {
            runs(&|| {
                note_variance_rounding(rounding);
                step();
            })
        };
        let of_all: Count = |v| scale_invariant_rank_row_major(v, 2);
        let of_pivots: Count = |v| rank_of_pivots(v, 2);
        let of_test: Count = |v| wald(&[1.0, 2.0], v, 2, &[0, 1]).1;
        // With a difference from one that is about as large as the limit.
        for (count, limit) in [(of_all, 2e-11), (of_pivots, 1e-10), (of_test, 2e-12)] {
            assert_eq!(runs(&|| assert_eq!(count(&v(0.5)), 2)), 1);
            let once = || assert_eq!(count(&v(1.0)), 1);
            assert_eq!(runs_with(1e-16, &once), 1);
            // Rounding on both sides of a rank of one.
            for rounding in [limit, -limit] {
                let close = || _ = count(&v(1.0 + rounding));
                assert_eq!(runs_with(1e-16, &close), again, "{rounding:e}");
            }
        }
        for count in [of_all, of_test] {
            for rounding in [1e-10, f64::INFINITY] {
                assert_eq!(runs_with(rounding, &|| _ = count(&v(1.0))), again);
            }
        }
        // One close to the limit is certain if rounding is far smaller.
        for (difference, rank) in [(1.9e-11, 1), (2.1e-11, 2), (-1.9e-11, 1), (-2.1e-11, 2)] {
            let close = || assert_eq!(of_all(&v(1.0 - difference)), rank);
            assert_eq!(runs_with(1e-14, &close), 1);
            assert_eq!(
                runs_with(2e-12, &|| _ = of_all(&v(1.0 - difference))),
                again
            );
        }
    }

    #[test]
    fn a_close_pivot_starts_large_and_small_commands_again() {
        let again = if has_fused_instructions() { 2 } else { 1 };
        // From 81 coefficients on many pivots are swept at a time.
        for p in [2, 40, 80, 81, 100, 300] {
            // All of them are independent but the last two, whose second pivot is `rest`.
            let v = |scale: f64, rest: f64| {
                let mut v = vec![0.0; p * p];
                for i in 0..p {
                    v[i * p + i] = scale;
                }
                let covariance = scale * (1.0 - rest).sqrt();
                v[p * p - 2] = covariance;
                v[(p - 1) * p - 1] = covariance;
                v
            };
            let runs_with = |scale: f64, rest: f64, rank: usize| {
                let v = v(scale, rest);
                let tested: Vec<usize> = (0..p).collect();
                // There are no blocks for fewer coefficients than that.
                let count = || match p < MIN_LISTED {
                    true => sym_invsym_pivoted(&v, p).1,
                    false => rank_of_pivots(&v, p),
                };
                let of_pivots = runs(&|| {
                    note_variance_rounding(1e-16);
                    assert_eq!(count(), rank, "{p}, {scale:e}, {rest:e}");
                });
                let beside = || assert_eq!(free_beside_others(&v, p, &tested).len(), rank);
                assert_eq!(runs(&beside), of_pivots, "{p}, {scale:e}, {rest:e}");
                of_pivots
            };
            // Of its variance.
            assert_eq!(runs_with(1.0, 0.5, p), 1);
            assert_eq!(runs_with(1.0, 1e-6, p), 1);
            assert_eq!(runs_with(1.0, 1.1e-9, p), again);
            assert_eq!(runs_with(1.0, 0.9e-9, p - 1), again);
            assert_eq!(runs_with(1.0, 0.0, p - 1), 1);
            // Of all variances.
            assert_eq!(runs_with(1e-10, 1.1e-9, p), again);
            assert_eq!(runs_with(1e-10, 0.9e-9, p - 1), again);
            assert_eq!(runs_with(1.1e-19, 0.0, p - 1), again);
            assert_eq!(runs_with(0.9e-19, 0.0, 0), again);
            assert_eq!(runs_with(1e-22, 0.0, 0), 1);
        }
    }

    #[test]
    fn a_nearly_singular_matrix_ends_the_use_of_blocks() {
        let (cells, p) = information(300, 2_000, noise());
        let mut singular = cells.clone();
        singular[0] *= 0.5;
        let again = if has_fused_instructions() { 2 } else { 1 };
        // After steps in blocks the command starts again.
        let later = || assert!(SparseInverse::of(&singular, p).is_none());
        assert_eq!(runs(&later), again);
        // Before them it goes on.
        let session = &mut StataSession::new(".");
        let count = Cell::new(0);
        let run = |_: &mut StataSession| {
            count.set(count.get() + 1);
            assert!(SparseInverse::of(&singular, p).is_none());
            if has_fused_instructions() {
                assert!(SparseInverse::of(&cells, p).is_none());
            }
            doubt();
            settled()
        };
        settle(session, run).unwrap();
        assert_eq!(count.get(), 1);

        // Another error does not end the doubt, and one without doubt is that of the command.
        count.set(0);
        let run = |_: &mut StataSession| {
            count.set(count.get() + 1);
            SparseInverse::of(&cells, p);
            if count.get() == 1 {
                doubt();
            }
            Err::<(), _>(SessionError::runtime(498 + count.get(), ""))
        };
        assert_eq!(settle(session, run).unwrap_err().rc() as usize, 498 + again);
        // A part of a command without blocks, also for a command inside it.
        let is_inverted = |_: &mut StataSession| Ok(SparseInverse::of(&cells, p).is_some());
        let run = |session: &mut StataSession| {
            {
                let _outer = all_cells();
                assert!(!is_inverted(session)? && !settle(session, is_inverted)?);
            }
            assert_eq!(settle(session, is_inverted)?, again == 2);
            is_inverted(session)
        };
        assert_eq!(settle(session, run).unwrap(), again == 2);
    }
}
