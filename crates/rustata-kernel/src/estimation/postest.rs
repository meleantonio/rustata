//! Postestimation and matrix commands: `test`, `lincom`, `ttest`, the `matrix` command and its
//! expression evaluator, `ereturn post`/`repost`/`display`, and the statement-level rewrite of
//! `_b[]`, `_se[]`, `el()`, `rowsof()`, `A[i,j]`, ... into numeric literals, or into `el()` calls
//! where a row-wise command needs a value for each observation (`generate z = A[_n, 1]`).
//!
//! Coefficients are read from the live `e(b)`/`e(V)` store, so every command works after any
//! estimator, after `estimates restore`, and after an `eclass` program's `ereturn post`.
//! Inference uses the `t`/`F` distributions when `e(df_r)` is set and `z`/`chi2` otherwise.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::jacobi::jacobi_symmetric;
use rustata_mata::stdlib::{Numeric, numeric_function};
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal, StudentsT};

use crate::commands::inspect::first_columns;
use crate::commands::result_tables::{EsizeMeanForm, TTestForm, esize_f, esize_means, t_test};
use crate::commands::stats::UsedRows;
use crate::commands::vars_egen::lookup_value_label;
use crate::commands::{RowSelection, eval_row_selection};
use crate::dataset::types::stata_f64_sort_key;
use crate::dataset::{
    ColumnData, FxBuildHasher, StataDataset, StataNum, StataValue, StataVariable,
};
use crate::estimation::factor::{FittedColumnSpec, FittedComponent, LevelTag, UnseenLevelPolicy};
use crate::estimation::ml_common::{abbrev, in_key_order};
use crate::estimation::ols_direct::is_exact_fit;
use crate::estimation::pair_sums::{PairSums, WeightOrder};
use crate::estimation::result::{
    AregSampleSignature, EstimationResult, FITTED_DF_R, FeGroupKey, FeKeyAtom, NameNotes,
    POSTED_VARIANCE, UNSCALED_INVERSE,
};
use crate::runtime::ado_support::{
    build_notes, find_notes, fit_notes, settle_result_notes, with_fit_notes,
};
use crate::runtime::expr::{Expr, eval_expr, eval_scalar_expr, parse_expr};
use crate::runtime::source::is_valid_stata_name;
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
    TestConstraints, format_macro_number,
};

mod score_rows;
pub(crate) use score_rows::{read_numbers, score_rows};

// =============================================================================================
// Distribution helpers
// =============================================================================================
//
// Every helper is total: a missing (non-finite) statistic or probability, or an invalid degrees
// of freedom, yields missing (`NaN`) *without* calling into `statrs`, whose CDFs and inverse
// CDFs panic outside their domain (e.g. `StudentsT::sf(NaN)`). This matches Stata, where
// `ttail(df, .)`, `invttail(df, .)`, `Ftail(., ., .)`, ... are all missing.

/// Finite, strictly positive degrees of freedom.
fn valid_df(df: f64) -> bool {
    df.is_finite() && df > 0.0
}

/// Probability strictly inside `(0, 1)` (domain of the inverse CDFs used here).
fn valid_prob(p: f64) -> bool {
    p.is_finite() && p > 0.0 && p < 1.0
}

fn t_dist(df: f64) -> Option<StudentsT> {
    valid_df(df)
        .then(|| StudentsT::new(0.0, 1.0, df).ok())
        .flatten()
}

/// Upper-tail probability of Student's t.
fn ttail(df: f64, t: f64) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    t_dist(df).map_or(f64::NAN, |d| d.sf(t))
}

fn t_cdf(df: f64, t: f64) -> f64 {
    if !t.is_finite() {
        return f64::NAN;
    }
    t_dist(df).map_or(f64::NAN, |d| d.cdf(t))
}

/// Critical value with upper-tail probability `p`.
#[must_use]
pub fn invttail(df: f64, p: f64) -> f64 {
    if !(valid_df(df) && valid_prob(p)) {
        return f64::NAN;
    }
    // Not statrs' `inverse_cdf`: it drifts from about 1e5 degrees of freedom and hangs at 1e8.
    crate::runtime::expr_ext::eval_inv_t_tail_pub(df, p).unwrap_or(f64::NAN)
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

/// Upper-tail probability of the standard normal.
fn normal_tail(z: f64) -> f64 {
    if z.is_finite() {
        std_normal().sf(z)
    } else {
        f64::NAN
    }
}

/// Standard-normal critical value with upper-tail probability `p`.
fn invnormal_tail(p: f64) -> f64 {
    if valid_prob(p) {
        std_normal().inverse_cdf(1.0 - p)
    } else {
        f64::NAN
    }
}

fn ftail(df1: f64, df2: f64, f: f64) -> f64 {
    if !(f.is_finite() && valid_df(df1) && valid_df(df2)) {
        return f64::NAN;
    }
    match numeric_function("Ftail", 3) {
        Some(Numeric::Three(tail)) => tail(df1, df2, f),
        _ => f64::NAN,
    }
}

fn chi2tail(df: f64, x: f64) -> f64 {
    if !(x.is_finite() && valid_df(df)) {
        return f64::NAN;
    }
    ChiSquared::new(df).map_or(f64::NAN, |d| d.sf(x))
}

fn scalar(v: f64) -> StataScalar {
    StataScalar::from_f64(v)
}

// =============================================================================================
// Matrix helpers
// =============================================================================================

/// `get(Rr)`: the constraints `R b = r` of the last `test`, `testparm` or `lincom`, as the matrix
/// `(R, r)` with plain names (black-box Stata 19.5).
fn tested_constraints(session: &StataSession) -> Option<StataMatrix> {
    let tested = session
        .test_constraints()
        .filter(|tested| tested.generation == session.estimation_generation())?;
    let cols = tested.colnames.len() + 1;
    let cells = tested
        .rows
        .iter()
        .flat_map(|(row, r)| row.iter().chain([r]));
    Some(StataMatrix::new(
        tested.rows.len(),
        cols,
        default_stripes(tested.rows.len(), 'r'),
        default_stripes(cols, 'c'),
        cells.map(|&cell| to_cell(cell)).collect(),
    ))
}

fn default_stripes(n: usize, prefix: char) -> Vec<(String, String)> {
    (1..=n)
        .map(|i| (String::new(), format!("{prefix}{i}")))
        .collect()
}

/// A matrix whose stripes are all Stata defaults (`r#` / `c#`, no equations) carries no names
/// (literals, `J()`, `I()`, numbers): results built from unnamed inputs get fresh defaults
/// instead of names moved across axes or concatenated.
fn is_unnamed(m: &StataMatrix) -> bool {
    m.row_stripes == default_stripes(m.rows, 'r') && m.col_stripes == default_stripes(m.cols, 'c')
}

fn with_default_names(mut m: StataMatrix) -> StataMatrix {
    m.row_stripes = default_stripes(m.rows, 'r');
    m.col_stripes = default_stripes(m.cols, 'c');
    m
}

/// `out`, renamed to defaults when its source `src` was unnamed. A stored matrix has names.
fn names_from(src: Cow<'_, StataMatrix>, out: StataMatrix) -> StataMatrix {
    match src {
        Cow::Owned(src) if is_unnamed(&src) => with_default_names(out),
        _ => out,
    }
}

pub(super) fn cell_value(cell: &MatrixCell) -> f64 {
    match cell {
        MatrixCell::Finite(v) => *v,
        MatrixCell::Missing(_) => f64::NAN,
    }
}

fn to_cell(v: f64) -> MatrixCell {
    if v.is_finite() {
        MatrixCell::Finite(if v == 0.0 { 0.0 } else { v })
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

fn mat_from(
    rows: usize,
    cols: usize,
    row_stripes: Vec<(String, String)>,
    col_stripes: Vec<(String, String)>,
    vals: &[f64],
) -> StataMatrix {
    StataMatrix::new(
        rows,
        cols,
        row_stripes,
        col_stripes,
        vals.iter().map(|&v| to_cell(v)).collect(),
    )
}

fn mat_default(rows: usize, cols: usize, vals: &[f64]) -> StataMatrix {
    mat_from(
        rows,
        cols,
        default_stripes(rows, 'r'),
        default_stripes(cols, 'c'),
        vals,
    )
}

/// A scalar operand of a matrix expression (a number, a scalar, `A[i,j]`, a scalar function).
/// Its stripes are left empty while the expression is evaluated: unlike a stored matrix (or
/// `J()`), whose names a row/column join keeps, a literal takes the default name of the position
/// it ends up in (`(C \ 7, 8)` names its new row `r3`, `(1, 0, J(1,2,0))` has columns
/// `c1 c2 c1 c2`; black-box verified against Stata 19.5). [`name_literal_positions`] fills them in.
fn mat_literal_cell(cell: MatrixCell) -> StataMatrix {
    StataMatrix::new(
        1,
        1,
        vec![(String::new(), String::new())],
        vec![(String::new(), String::new())],
        vec![cell],
    )
}

fn compare_matrix_cells(a: MatrixCell, b: MatrixCell) -> std::cmp::Ordering {
    match (a, b) {
        (MatrixCell::Finite(x), MatrixCell::Finite(y)) => {
            let x = if x == 0.0 { 0.0 } else { x };
            let y = if y == 0.0 { 0.0 } else { y };
            x.total_cmp(&y)
        }
        (MatrixCell::Finite(_), MatrixCell::Missing(_)) => std::cmp::Ordering::Less,
        (MatrixCell::Missing(_), MatrixCell::Finite(_)) => std::cmp::Ordering::Greater,
        (MatrixCell::Missing(x), MatrixCell::Missing(y)) => x.cmp(&y),
    }
}

fn cell_is_truthy(cell: MatrixCell) -> bool {
    match cell {
        MatrixCell::Finite(v) => v != 0.0,
        MatrixCell::Missing(_) => true,
    }
}

/// Give every still-empty stripe (from a [`mat_literal`]) the default name of its position,
/// preserving any equation prefix already set (e.g. `Bn # (1, 2)` or `vec((1, 2 \ 3, 4))`).
fn name_literal_positions(mut m: StataMatrix) -> StataMatrix {
    for (prefix, stripes) in [('r', &mut m.row_stripes), ('c', &mut m.col_stripes)] {
        for (i, stripe) in stripes.iter_mut().enumerate() {
            if stripe.1.is_empty() {
                stripe.1 = format!("{prefix}{}", i + 1);
            }
        }
    }
    m
}

fn mat_vals(m: &StataMatrix) -> Vec<f64> {
    m.values.iter().map(cell_value).collect()
}

fn conformability() -> SessionError {
    SessionError::runtime(503, "conformability error")
}

/// `m'`. Cells are moved, not recomputed, so extended missing values (`.a`) keep their code.
/// Stored matrices swap their row/column stripes verbatim (`r1 r2` / `c1 c2` becomes `c1 c2` /
/// `r1 r2`), while literal matrices have empty stripes that [`name_literal_positions`] names by
/// final position (`r1..` / `c1..`).
fn mat_transpose(m: &StataMatrix) -> StataMatrix {
    let mut out = Vec::with_capacity(m.values.len());
    for j in 0..m.cols {
        for i in 0..m.rows {
            out.push(m.values[i * m.cols + j]);
        }
    }
    StataMatrix::new(
        m.cols,
        m.rows,
        m.col_stripes.clone(),
        m.row_stripes.clone(),
        out,
    )
    .with_notes(&m.notes.cols, &m.notes.rows)
}

fn mat_issymmetric(m: &StataMatrix) -> f64 {
    if m.rows != m.cols {
        return 0.0;
    }
    let n = m.rows;
    let sym = (0..n).all(|i| {
        (0..n).all(|j| compare_matrix_cells(m.values[i * n + j], m.values[j * n + i]).is_eq())
    });
    f64::from(u8::from(sym))
}

fn mat_has_missing(m: &StataMatrix) -> f64 {
    let missing = m.values.iter().any(|cell| !cell_value(cell).is_finite());
    f64::from(u8::from(missing))
}

fn mat_mreldif(a: &StataMatrix, b: &StataMatrix) -> f64 {
    if a.rows != b.rows || a.cols != b.cols {
        return f64::NAN;
    }
    let mut max_diff = 0.0f64;
    for (ca, cb) in a.values.iter().zip(&b.values) {
        match (ca, cb) {
            (MatrixCell::Finite(x), MatrixCell::Finite(y)) => {
                let d = (x - y).abs() / (y.abs() + 1.0);
                if d > max_diff {
                    max_diff = d;
                }
            }
            (MatrixCell::Missing(ma), MatrixCell::Missing(mb)) if ma == mb => {}
            _ => return f64::NAN,
        }
    }
    max_diff
}

fn check_no_missing(m: &StataMatrix) -> Result<(), SessionError> {
    if m.values.iter().any(|c| matches!(c, MatrixCell::Missing(_))) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    Ok(())
}

fn check_symmetric(m: &StataMatrix) -> Result<(), SessionError> {
    let symmetric = (0..m.rows).all(|r| {
        (0..r).all(|c| {
            let ca = m.values[r * m.cols + c];
            let cb = m.values[c * m.cols + r];
            match (ca, cb) {
                (MatrixCell::Finite(a), MatrixCell::Finite(b)) => is_approx_symmetric(a, b),
                _ => compare_matrix_cells(ca, cb).is_eq(),
            }
        })
    });
    if !symmetric {
        return Err(SessionError::runtime(505, "matrix not symmetric"));
    }
    Ok(())
}

fn mat_diag0cnt(m: &StataMatrix) -> f64 {
    if m.rows != m.cols {
        return f64::NAN;
    }
    (0..m.rows)
        .filter(|&i| matches!(m.values[i * m.cols + i], MatrixCell::Finite(v) if v == 0.0))
        .count() as f64
}

fn mat_mul(a: &StataMatrix, b: &StataMatrix) -> Result<StataMatrix, SessionError> {
    if a.rows == 1 && a.cols == 1 && !(b.rows == 1 && b.cols == 1) {
        return Ok(mat_scale(b, cell_value(&a.values[0])));
    }
    if b.rows == 1 && b.cols == 1 && !(a.rows == 1 && a.cols == 1) {
        return Ok(mat_scale(a, cell_value(&b.values[0])));
    }
    if a.cols != b.rows {
        return Err(conformability());
    }
    let (av, bv) = (mat_vals(a), mat_vals(b));
    let mut out = vec![0.0; a.rows * b.cols];
    for i in 0..a.rows {
        for j in 0..b.cols {
            let mut s = 0.0;
            for k in 0..a.cols {
                s += av[i * a.cols + k] * bv[k * b.cols + j];
            }
            out[i * b.cols + j] = s;
        }
    }
    Ok(mat_from(
        a.rows,
        b.cols,
        a.row_stripes.clone(),
        b.col_stripes.clone(),
        &out,
    )
    .with_notes(&a.notes.rows, &b.notes.cols))
}

fn mat_scale(m: &StataMatrix, s: f64) -> StataMatrix {
    let cells: Vec<MatrixCell> = if s.is_finite() {
        m.values
            .iter()
            .map(|c| match c {
                MatrixCell::Finite(v) => to_cell(v * s),
                MatrixCell::Missing(code) => MatrixCell::Missing(*code),
            })
            .collect()
    } else {
        vec![MatrixCell::Missing(StataMissing::Dot); m.values.len()]
    };
    StataMatrix::new(
        m.rows,
        m.cols,
        m.row_stripes.clone(),
        m.col_stripes.clone(),
        cells,
    )
    .with_notes(&m.notes.rows, &m.notes.cols)
}

/// `a + sign * b` (Stata labels the result with the right operand's stripes).
fn mat_add(a: &StataMatrix, b: &StataMatrix, sign: f64) -> Result<StataMatrix, SessionError> {
    if a.rows != b.rows || a.cols != b.cols {
        return Err(conformability());
    }
    let (av, bv) = (mat_vals(a), mat_vals(b));
    let vals: Vec<f64> = av.iter().zip(&bv).map(|(x, y)| x + sign * y).collect();
    Ok(mat_from(
        b.rows,
        b.cols,
        b.row_stripes.clone(),
        b.col_stripes.clone(),
        &vals,
    )
    .with_notes(&b.notes.rows, &b.notes.cols))
}

fn mat_kron(a: &StataMatrix, b: &StataMatrix) -> StataMatrix {
    let (av, bv) = (mat_vals(a), mat_vals(b));
    let rows = a.rows * b.rows;
    let cols = a.cols * b.cols;
    let mut vals = vec![0.0; rows * cols];
    for i in 0..a.rows {
        for j in 0..a.cols {
            for k in 0..b.rows {
                for l in 0..b.cols {
                    vals[(i * b.rows + k) * cols + j * b.cols + l] =
                        av[i * a.cols + j] * bv[k * b.cols + l];
                }
            }
        }
    }
    let mut rs = Vec::with_capacity(rows);
    for (i, (_, an)) in a.row_stripes.iter().enumerate() {
        let eq = if an.is_empty() {
            format!("r{}", i + 1)
        } else {
            an.clone()
        };
        for (_, bn) in &b.row_stripes {
            rs.push((eq.clone(), bn.clone()));
        }
    }
    let mut cs = Vec::with_capacity(cols);
    for (j, (_, an)) in a.col_stripes.iter().enumerate() {
        let eq = if an.is_empty() {
            format!("c{}", j + 1)
        } else {
            an.clone()
        };
        for (_, bn) in &b.col_stripes {
            cs.push((eq.clone(), bn.clone()));
        }
    }
    mat_from(rows, cols, rs, cs, &vals).with_notes(&b.notes.rows, &b.notes.cols)
}

fn hjoin(a: &StataMatrix, b: &StataMatrix) -> Result<StataMatrix, SessionError> {
    if a.rows == 0 && a.cols == 0 && b.rows == 0 && b.cols == 0 {
        return Err(SessionError::runtime(111, "matrix not found"));
    }
    if a.rows == 0 && a.cols == 0 {
        return Ok(b.clone());
    }
    if b.rows == 0 && b.cols == 0 {
        return Ok(a.clone());
    }
    if a.rows != b.rows {
        return Err(conformability());
    }
    // Joins move cells, so extended missing values (`.a`, `.b`) keep their code.
    let cols = a.cols + b.cols;
    let mut cells = Vec::with_capacity(a.rows * cols);
    for i in 0..a.rows {
        cells.extend_from_slice(&a.values[i * a.cols..(i + 1) * a.cols]);
        cells.extend_from_slice(&b.values[i * b.cols..(i + 1) * b.cols]);
    }
    let mut cs = a.col_stripes.clone();
    cs.extend(b.col_stripes.iter().cloned());
    let rs = cross_stripes(&a.row_stripes);
    let notes = a.notes.cols.join(&b.notes.cols, &b.col_stripes);
    Ok(StataMatrix::new(a.rows, cols, rs, cs, cells).with_notes(&a.notes.rows, &notes))
}

/// The cross-axis stripes of a join are the first operand's alone: a leading literal (empty
/// stripe, see [`mat_literal`]) stays unnamed and takes its positional default even when a later
/// operand is named (`(7, 8 \ C)` has columns `c1 c2`, `(7, D)` keeps row `r1`; black-box
/// verified against Stata 19.5).
fn cross_stripes(a: &[(String, String)]) -> Vec<(String, String)> {
    a.to_vec()
}

fn vjoin(a: &StataMatrix, b: &StataMatrix) -> Result<StataMatrix, SessionError> {
    if a.rows == 0 && a.cols == 0 && b.rows == 0 && b.cols == 0 {
        return Err(SessionError::runtime(111, "matrix not found"));
    }
    if a.rows == 0 && a.cols == 0 {
        return Ok(b.clone());
    }
    if b.rows == 0 && b.cols == 0 {
        return Ok(a.clone());
    }
    if a.cols != b.cols {
        return Err(conformability());
    }
    let mut cells = a.values.clone();
    cells.extend_from_slice(&b.values);
    let mut rs = a.row_stripes.clone();
    rs.extend(b.row_stripes.iter().cloned());
    let cs = cross_stripes(&a.col_stripes);
    let notes = a.notes.rows.join(&b.notes.rows, &b.row_stripes);
    Ok(StataMatrix::new(a.rows + b.rows, a.cols, rs, cs, cells).with_notes(&notes, &a.notes.cols))
}

/// How many pivots [`select_wald_restrictions`] and [`invert_general`] subtract in one pass over
/// their matrix.
const PIVOT_BLOCK: usize = 32;

/// `row -= factors[0] * pivots[0]`, then `row -= factors[1] * pivots[1]`, ... in `columns`, where
/// `pivots` has the same number of cells per pivot as `row`.
///
/// Each cell takes these steps in this order, as with one pass per pivot: that decides its last
/// bits. `skip_zeros` leaves out the factors that are 0.
#[inline(always)]
fn subtract_pivots(
    row: &mut [f64],
    factors: &[f64],
    pivots: &[f64],
    columns: std::ops::Range<usize>,
    skip_zeros: bool,
) {
    let n = row.len();
    let row = &mut row[columns.clone()];
    for (group, factors) in factors.chunks(4).enumerate() {
        let pivot = |k: usize| &pivots[(4 * group + k) * n..][columns.clone()];
        if let &[f0, f1, f2, f3] = factors
            && !(skip_zeros && factors.contains(&0.0))
        {
            let cells = (pivot(0).iter().zip(pivot(1))).zip(pivot(2).iter().zip(pivot(3)));
            for (cell, ((p0, p1), (p2, p3))) in row.iter_mut().zip(cells) {
                *cell = *cell - f0 * p0 - f1 * p1 - f2 * p2 - f3 * p3;
            }
            continue;
        }
        for (k, &f) in factors.iter().enumerate() {
            if !(skip_zeros && f == 0.0) {
                for (cell, p) in row.iter_mut().zip(pivot(k)) {
                    *cell -= f * p;
                }
            }
        }
    }
}

/// Gauss-Jordan inverse with partial pivoting (`None` when singular).
fn invert_general(vals: &[f64], n: usize) -> Option<Vec<f64>> {
    Arch::new().dispatch(GaussJordan { vals, n })
}

struct GaussJordan<'a> {
    vals: &'a [f64],
    n: usize,
}

impl WithSimd for GaussJordan<'_> {
    type Output = Option<Vec<f64>>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        let Self { vals, n } = self;
        let scale = vals.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
        // Each pivot turns its column of `m` into the column `order[col]` of the inverse.
        let mut m = vals.to_vec();
        let mut order: Vec<usize> = (0..n).collect();
        // The columns of the inverse still to come are columns of the identity, but row `r` can have
        // got `zeros[r]`, -0.0 or NaN, for its zeros.
        let mut zeros = vec![0.0; n];
        // Outside the columns `start..end` row `r` still lacks `-= factors[r] * pivots`.
        let block = PIVOT_BLOCK.min(n).max(1);
        let mut factors = vec![0.0; n * block];
        let mut pivots = vec![0.0; n * block];
        for start in (0..n).step_by(block) {
            let end = (start + block).min(n);
            for col in start..end {
                let pivot = (col..n).max_by(|&x, &y| {
                    m[x * n + col]
                        .abs()
                        .partial_cmp(&m[y * n + col].abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })?;
                if m[pivot * n + col].abs() <= 1e-14 * scale {
                    return None;
                }
                if pivot != col {
                    for j in 0..n {
                        m.swap(pivot * n + j, col * n + j);
                    }
                    order.swap(pivot, col);
                    zeros.swap(pivot, col);
                    for k in 0..block {
                        factors.swap(pivot * block + k, col * block + k);
                    }
                }
                let row = &mut m[col * n..][..n];
                let row_factors = &mut factors[col * block..][..block];
                subtract_pivots(row, row_factors, &pivots, 0..start, true);
                subtract_pivots(row, row_factors, &pivots, end..n, true);
                row_factors.fill(0.0);
                let p = std::mem::replace(&mut row[col], 1.0);
                row.iter_mut().for_each(|cell| *cell /= p);
                zeros[col] /= p;
                let zero = zeros[col];
                let pivot_row = &mut pivots[(col - start) * n..][..n];
                pivot_row.copy_from_slice(row);
                for (r, row) in m.chunks_exact_mut(n).enumerate().filter(|&(r, _)| r != col) {
                    let f = std::mem::replace(&mut row[col], zeros[r]);
                    if f != 0.0 {
                        zeros[r] -= f * zero;
                        factors[r * block + col - start] = f;
                        for (cell, p) in row[start..end].iter_mut().zip(&pivot_row[start..end]) {
                            *cell -= f * p;
                        }
                    }
                }
            }
            for (row, factors) in m.chunks_exact_mut(n).zip(factors.chunks_exact(block)) {
                subtract_pivots(row, factors, &pivots, 0..start, true);
                subtract_pivots(row, factors, &pivots, end..n, true);
            }
            factors.fill(0.0);
        }
        if order.is_sorted() {
            return Some(m);
        }
        let mut unordered = vec![0.0; n];
        for row in m.chunks_exact_mut(n) {
            unordered.copy_from_slice(row);
            for (&col, &cell) in order.iter().zip(&unordered) {
                row[col] = cell;
            }
        }
        Some(m)
    }
}

/// Generalized inverse of a symmetric matrix via sweep: rows/columns whose pivot is (near)
/// zero are set to zero (Stata `invsym()` semantics).
fn invsym_vals(vals: &[f64], n: usize) -> Vec<f64> {
    let mut a = vals.to_vec();
    let orig_diag: Vec<f64> = (0..n).map(|i| vals[i * n + i].abs()).collect();
    let mut swept = vec![false; n];
    for k in 0..n {
        let d = a[k * n + k];
        if orig_diag[k] == 0.0 || d.abs() <= 1e-13 * orig_diag[k].max(1e-300) {
            continue;
        }
        swept[k] = true;
        let (above, rest) = a.split_at_mut(k * n);
        let (pivot, below) = rest.split_at_mut(n);
        let others = above.chunks_exact_mut(n).chain(below.chunks_exact_mut(n));
        Arch::new().dispatch(
            #[inline(always)]
            || {
                for row in others {
                    let of_pivot = row[k];
                    for (cell, p) in row.iter_mut().zip(&*pivot) {
                        *cell -= of_pivot * p / d;
                    }
                    row[k] = of_pivot / d;
                }
            },
        );
        pivot.iter_mut().for_each(|cell| *cell /= d);
        pivot[k] = -1.0 / d;
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if swept[i] && swept[j] {
                out[i * n + j] = -a[i * n + j];
            }
        }
    }
    out
}

fn determinant(vals: &[f64], n: usize) -> f64 {
    if vals.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let mut a = vals.to_vec();
    let mut det = 1.0;
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| {
                a[x * n + col]
                    .abs()
                    .partial_cmp(&a[y * n + col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        if a[pivot * n + col] == 0.0 {
            return 0.0;
        }
        if pivot != col {
            for j in 0..n {
                a.swap(pivot * n + j, col * n + j);
            }
            det = -det;
        }
        let p = a[col * n + col];
        det *= p;
        for r in col + 1..n {
            let f = a[r * n + col] / p;
            for j in col..n {
                a[r * n + j] -= f * a[col * n + j];
            }
        }
    }
    det
}

/// Parsed component of a coefficient stripe or reference (`L.x`, `l1.x`, `1bL.g`, `1.L.g`,
/// `L.1.g`, `c.L.x`, `1.run`, `EC`, `oL.x`, `D.L.w`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedCoefComponent {
    /// Factor level if this component names a specific level (`1.g`, `1L.g`, `L.1.g`, `o2.g`).
    level: Option<i64>,
    /// Optional contrast reference level (`Some(1)` for `2vs1.tri` / `2vs1bn.tri`).
    contrast_base: Option<i64>,
    /// Canonical uppercase time-series operator prefix (`""`, `"L"`, `"L2"`, `"LD"`, `"S2"`).
    ts: String,
    /// Underlying variable name (`"g"`, `"x"`, `"_cons"`).
    var: String,
    /// Explicit base mark (`b` without `bn`).
    has_base: bool,
    /// Explicit omit mark (`o`).
    has_omit: bool,
}

impl ParsedCoefComponent {
    /// Variable name with canonical TS prefix (`"L.g"` or `"g"`).
    fn ts_var(&self) -> String {
        if self.ts.is_empty() {
            self.var.clone()
        } else {
            format!("{}.{}", self.ts, self.var)
        }
    }

    /// Canonical stripe form (`in_interaction`: continuous components always carry `c`).
    fn canonical(&self, in_interaction: bool) -> String {
        match (self.level, self.contrast_base) {
            (Some(lvl), Some(base)) => format!("{lvl}vs{base}{}.{}", self.ts, self.var),
            (Some(lvl), None) => format!("{lvl}{}.{}", self.ts, self.var),
            (None, _) => {
                if in_interaction {
                    if self.ts.is_empty() {
                        format!("c.{}", self.var)
                    } else {
                        format!("c{}.{}", self.ts, self.var)
                    }
                } else if self.ts.is_empty() {
                    self.var.clone()
                } else {
                    format!("{}.{}", self.ts, self.var)
                }
            }
        }
    }
}

/// Parse one `#`-separated component of a coefficient name or reference. Returns `None` when the
/// operator prefix contains unrecognized tokens (so arbitrary custom matrix stripes stay intact).
fn parse_coef_component(part: &str) -> Option<ParsedCoefComponent> {
    use crate::dataset::ts_ops::{MAX_DIFFERENCE_ORDER, TsChain, TsOperator};
    let trimmed = part.trim();
    if trimmed.is_empty() {
        return None;
    }
    let segments: Vec<&str> = trimmed.split('.').collect();
    if segments.len() == 1 {
        return Some(ParsedCoefComponent {
            level: None,
            contrast_base: None,
            ts: String::new(),
            var: trimmed.to_string(),
            has_base: false,
            has_omit: false,
        });
    }
    let var = segments.last()?.trim();
    if var.is_empty() {
        return None;
    }
    let mut level: Option<i64> = None;
    let mut contrast_base: Option<i64> = None;
    let mut ts_ops: Vec<TsOperator> = Vec::new();
    let mut has_base = false;
    let mut has_omit = false;
    for seg in &segments[..segments.len() - 1] {
        let lower = seg.trim().to_ascii_lowercase();
        let bytes = lower.as_bytes();
        if bytes.is_empty() {
            return None;
        }
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_digit() {
                if level.is_some() {
                    return None;
                }
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                level = Some(lower[start..i].parse::<i64>().ok()?);
                if lower[i..].starts_with("vs") {
                    let after_vs = i + 2;
                    let mut j = after_vs;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j == after_vs {
                        return None;
                    }
                    contrast_base = Some(lower[after_vs..j].parse::<i64>().ok()?);
                    i = j;
                }
                if lower[i..].starts_with("bno") {
                    has_omit = true;
                    i += 3;
                } else if lower[i..].starts_with("bn") {
                    i += 2;
                } else if bytes.get(i) == Some(&b'b') {
                    has_base = true;
                    i += 1;
                } else if bytes.get(i) == Some(&b'o') {
                    has_omit = true;
                    i += 1;
                }
                continue;
            }
            if matches!(b, b'l' | b'f' | b'd' | b's') {
                i += 1;
                let dstart = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let order: u32 = if i == dstart {
                    1
                } else {
                    lower[dstart..i].parse().ok()?
                };
                if b == b'd' && order > MAX_DIFFERENCE_ORDER {
                    return None;
                }
                ts_ops.push(match b {
                    b'l' => TsOperator::Lag(order),
                    b'f' => TsOperator::Lead(order),
                    b'd' => TsOperator::Difference(order),
                    _ => TsOperator::SeasonalDifference(order),
                });
                continue;
            }
            if b == b'o' {
                has_omit = true;
                i += 1;
                if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    if level.is_some() {
                        return None;
                    }
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    level = Some(lower[start..i].parse::<i64>().ok()?);
                }
                continue;
            }
            if b == b'c' {
                i += 1;
                continue;
            }
            if b == b'i' {
                i += 1;
                if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    if level.is_some() {
                        return None;
                    }
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    level = Some(lower[start..i].parse::<i64>().ok()?);
                    if lower[i..].starts_with("bno") {
                        has_omit = true;
                        i += 3;
                    } else if lower[i..].starts_with("bn") {
                        i += 2;
                    } else if bytes.get(i) == Some(&b'b') {
                        has_base = true;
                        i += 1;
                    } else if bytes.get(i) == Some(&b'o') {
                        has_omit = true;
                        i += 1;
                    }
                }
                continue;
            }
            if b == b'b' {
                if lower[i..].starts_with("bno") {
                    has_omit = true;
                    i += 3;
                } else if lower[i..].starts_with("bn") {
                    i += 2;
                } else {
                    has_base = true;
                    i += 1;
                }
                continue;
            }
            return None;
        }
    }
    let chain = TsChain::from_ops(&ts_ops);
    Some(ParsedCoefComponent {
        level,
        contrast_base,
        ts: chain.prefix(),
        var: var.to_string(),
        has_base,
        has_omit,
    })
}

/// Whether any `#`-separated component of `name` carries an explicit omit mark (`o.`, `oL.`, `1o.`).
/// True when `name` is an omitted coefficient stripe/query: every `#`-component on a `@`-side
/// carries a base (`b`, not `bn`) or omit (`o`) mark and at least one component has `o`
/// (black-box Stata 19.5: `o.x`, `o.L.x`, `1o.run`, `1o.run#co.x`, `0b.run#co.x` are omitted;
/// partially marked `1o.run#x` and `1.run#co.x` resolve actively to `1.run#c.x`).
fn coef_has_omit_mark(name: &str) -> bool {
    name.split('@').any(|side| {
        let parts: Vec<ParsedCoefComponent> =
            side.split('#').filter_map(parse_coef_component).collect();
        !parts.is_empty()
            && parts.iter().any(|c| c.has_omit)
            && parts.iter().all(|c| c.has_omit || c.has_base)
    })
}

/// True when `query` explicitly marks a factor level as base (`1b.g`, `1b.g#w`) that is NOT
/// marked as base on the candidate `stripe` (`1.g#c.w`). Matches Stata 19.5 (`_b[1b.g#w]` is
/// `r(111)` when `0` is the base level, whereas `_b[0b.g#w]` and `_b[0.g#w]` both succeed).
fn coef_has_base_mismatch(query: &str, stripe: &str) -> bool {
    let q_parts: Vec<ParsedCoefComponent> =
        query.split('#').filter_map(parse_coef_component).collect();
    if !q_parts.iter().any(|c| c.has_base) {
        return false;
    }
    let s_parts: Vec<ParsedCoefComponent> =
        stripe.split('#').filter_map(parse_coef_component).collect();
    let inter = q_parts.len() > 1;
    q_parts.iter().any(|qc| {
        qc.has_base
            && !s_parts
                .iter()
                .any(|sc| sc.has_base && sc.canonical(inter) == qc.canonical(inter))
    })
}

/// Canonical coefficient name: drops base/omitted markers (`1b.g` -> `1.g`, `1bno.g` -> `1.g`,
/// `o.x` -> `x`, `oL.x` -> `L.x`, `c.x` -> `x`), normalizes time-series operators (`l.x` / `l1.x`
/// -> `L.x`, `s2.z` -> `S2.z`, `d.l.w` -> `LD.w`, `1.L.g` / `L.1.g` / `1l.g` -> `1L.g`), and
/// canonicalizes `#`-interaction components factor-before-continuous in sorted order (normalizing
/// bare continuous operands like `1.run#EC` / `1.h#l.x` to `1.run#c.EC` / `1.h#cL.x`) so
/// `_b[...]`, `test`, `lincom`, `nlcom`, and matrix subscripts all match Stata's canonical stripe.
pub(crate) fn canon_coef_name(name: &str) -> String {
    if let Some((lhs, rhs)) = name.split_once('@') {
        return format!("{}@{}", canon_coef_name(lhs), canon_coef_name(rhs));
    }
    let raw_parts: Vec<&str> = name.split('#').collect();
    let in_interaction = raw_parts.len() > 1;
    let mut parts: Vec<(bool, String)> = raw_parts
        .into_iter()
        .map(|part| match parse_coef_component(part) {
            Some(c) => (c.level.is_none(), c.canonical(in_interaction)),
            None => {
                let s = part.trim().to_string();
                let is_cont = s.starts_with("c.") || !s.contains('.');
                (is_cont, s)
            }
        })
        .collect();
    if !in_interaction {
        return parts.pop().map(|(_, s)| s).unwrap_or_default();
    }
    parts.sort_by(|(a_cont, a), (b_cont, b)| a_cont.cmp(b_cont).then_with(|| a.cmp(b)));
    parts
        .into_iter()
        .map(|(_, s)| s)
        .collect::<Vec<_>>()
        .join("#")
}

/// What a lookup needs to know about a name of a stripe.
struct CoefNameFacts {
    /// [`canon_coef_name`].
    canon: String,
    /// [`coef_has_omit_mark`].
    omitted: bool,
}

/// The facts of `name`, kept from one lookup to the next: loops look for one name after the other
/// in the same long stripe (`colnumb(b, "...")`).
fn coef_name_facts(name: &str) -> Rc<CoefNameFacts> {
    const MOST: usize = 1 << 16;
    thread_local! {
        static KNOWN: RefCell<HashMap<Box<str>, Rc<CoefNameFacts>, FxBuildHasher>> =
            RefCell::new(HashMap::default());
    }
    KNOWN.with_borrow_mut(|known| {
        if let Some(facts) = known.get(name) {
            return Rc::clone(facts);
        }
        if known.len() >= MOST {
            known.clear();
        }
        let facts = Rc::new(CoefNameFacts {
            canon: canon_coef_name(name),
            omitted: coef_has_omit_mark(name),
        });
        known.insert(name.into(), Rc::clone(&facts));
        facts
    })
}

/// Lookup options for [`find_coef_in_stripes`].
///
/// Black-box Stata 19.5 semantics across callers:
/// - `_b[]` / `_se[]` / `nlcom _b[]`: `default_first_eq_only = true`, `allow_abbrev = true`,
///   `strict_omit = true` (explicit `o.` must hit an omitted stripe, else `r(111)`).
/// - `lincom x` / `test x = 0`: `default_first_eq_only = false` (first equation containing `x`),
///   `allow_abbrev = true`, `strict_omit = false` (`lincom o.z` resolves to active `z`).
/// - Matrix string subscripts (`M[1, "name"]`, `b[1, "name"]`): `default_first_eq_only = false`,
///   `allow_abbrev = false` (abbreviations are rejected with `r(111)`), `strict_omit = true`.
/// - `colnumb()` / `rownumb()`: `default_first_eq_only = false`, `allow_abbrev = true`,
///   `strict_omit = true`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CoefLookupOpts {
    pub default_first_eq_only: bool,
    pub allow_abbrev: bool,
    pub strict_omit: bool,
}

/// Normalize a matrix stripe `(eq, name)` to its effective `(eq, name)` for lookup and equation
/// slicing: `"_"` is treated as unnamed `""`, and an unnamed free-parameter stripe `("", "/cut1")`
/// / `("_", "/cut1")` (from `matrix colnames M = /cut1`) is normalized to `("/", "cut1")`,
/// matching `ologit`'s `("/", "cut1")` without altering `: colfullnames`.
fn effective_stripe<'a>(se: &'a str, sn: &'a str) -> (&'a str, &'a str) {
    let e = if se == "_" { "" } else { se };
    if e.is_empty()
        && let Some(rest) = sn.strip_prefix('/')
        && !rest.is_empty()
    {
        ("/", rest)
    } else {
        (e, sn)
    }
}

/// Shared coefficient lookup across `e(b)` / matrix stripes (`_b[]`, `_se[]`, `test`, `lincom`,
/// `nlcom`, `colnumb`/`rownumb`, and string matrix subscripts).
pub(crate) fn find_coef_in_stripes(
    stripes: &[(String, String)],
    eq: Option<&str>,
    name: &str,
    opts: CoefLookupOpts,
) -> Option<usize> {
    // `_b["x"]` and `["eq"]_b[x]`. In a matrix subscript a name with quotes finds nothing, and
    // `colnumb()` has its own rules (black-box Stata 19.5).
    let is_quoted = |s: &str| s.contains('"');
    if opts.default_first_eq_only && (is_quoted(name) || eq.is_some_and(is_quoted)) {
        let (eq, name) = quoted_coef_name(eq, name)?;
        if eq.as_deref().is_some_and(|eq| !is_equation_name(eq)) {
            return None;
        }
        return find_coef_in_stripes(stripes, eq.as_deref(), &name, opts);
    }
    let (eq, name) = if eq.is_none()
        && let Some(parm) = name.strip_prefix('/')
    {
        (Some("/"), parm)
    } else {
        (eq, name)
    };
    let eq_list = || {
        let mut v: Vec<&str> = Vec::new();
        for (se, sn) in stripes {
            let (eff_e, _) = effective_stripe(se, sn);
            if !v.contains(&eff_e) {
                v.push(eff_e);
            }
        }
        v
    };
    let eq = match eq {
        Some(e) if e.starts_with('#') => {
            let n: usize = e[1..].parse().ok()?;
            Some(eq_list().get(n.checked_sub(1)?)?.to_string())
        }
        Some(e) => Some(e.to_string()),
        None => None,
    };
    if eq.as_deref() == Some("/")
        && let Some(pos) = stripes.iter().position(|(se, sn)| {
            let (eff_e, eff_n) = effective_stripe(se, sn);
            (eff_e == "/" && eff_n == name) || (eff_e == name && eff_n == "_cons")
        })
    {
        return Some(pos);
    }
    let canon = canon_coef_name(name);
    let query_has_omit = coef_has_omit_mark(name);
    let first_eq = (stripes.first()).map_or("", |(se, sn)| effective_stripe(se, sn).0);
    let canon_eq = eq.as_deref().map(canon_coef_name);
    let is_base_part = |part| parse_coef_component(part).is_some_and(|c| c.has_base);
    let query_has_base = name.split('#').any(is_base_part);
    let is_same_name = |eff_n: &str| {
        coef_name_facts(eff_n).canon == canon
            && !(query_has_base && coef_has_base_mismatch(name, eff_n))
    };

    let search = |restrict_first_eq: bool| -> Option<usize> {
        let eq_matches = |eff_e: &str| -> bool {
            match (&eq, &canon_eq) {
                (Some(e), Some(ce)) => {
                    eff_e == e
                        || (e == "_" && eff_e.is_empty())
                        || (e.is_empty() && eff_e.is_empty())
                        || (coef_name_facts(eff_e).canon == *ce
                            && !coef_has_base_mismatch(e, eff_e)
                            && !(opts.strict_omit
                                && coef_has_omit_mark(e)
                                && !coef_has_omit_mark(eff_e)))
                }
                _ if restrict_first_eq => eff_e == first_eq,
                _ => true,
            }
        };
        // 1. Exact stripe match (skipped when `!strict_omit && query_has_omit`, so `lincom o.z`
        //    on `z o.z` resolves to active `z` per Stata 19.5).
        if (opts.strict_omit || !query_has_omit)
            && let Some(pos) = stripes.iter().position(|(se, sn)| {
                let (eff_e, eff_n) = effective_stripe(se, sn);
                eq_matches(eff_e) && eff_n == name
            })
        {
            return Some(pos);
        }
        // 2. When `strict_omit` is enabled and the query explicitly marks `o.` (`_b[oL.x]`,
        //    `_b[o.l.x]`, `_b[1o.g]`), match ONLY omitted stripes (returning `None` -> `r(111)`
        //    when the term is not omitted, matching Stata 19.5).
        if opts.strict_omit && query_has_omit {
            if let Some(pos) = stripes.iter().position(|(se, sn)| {
                let (eff_e, eff_n) = effective_stripe(se, sn);
                eq_matches(eff_e) && coef_name_facts(eff_n).omitted && is_same_name(eff_n)
            }) {
                return Some(pos);
            }
            // Allow omitted-only abbreviation lookup below when `opts.allow_abbrev` is set.
        } else {
            // 3. Canonical match (preferring non-omitted stripes first).
            if let Some(pos) = stripes.iter().position(|(se, sn)| {
                let (eff_e, eff_n) = effective_stripe(se, sn);
                eq_matches(eff_e) && !coef_name_facts(eff_n).omitted && is_same_name(eff_n)
            }) {
                return Some(pos);
            }
            if let Some(pos) = stripes.iter().position(|(se, sn)| {
                let (eff_e, eff_n) = effective_stripe(se, sn);
                eq_matches(eff_e) && is_same_name(eff_n)
            }) {
                return Some(pos);
            }
        }
        // 4. Unique variable abbreviation within factor/TS/interaction components when allowed
        //    and `varabbrev` is enabled (disabled for matrix string subscripts `M[1, "treat"]`).
        if opts.allow_abbrev && crate::commands::varabbrev_enabled() {
            fn split_comp(s: &str) -> Vec<(&str, &str)> {
                (s.split('#').map(|p| p.rsplit_once('.').unwrap_or(("", p)))).collect()
            }
            let q_parts = split_comp(&canon);
            let mut found: Option<usize> = None;
            for (idx, (se, sn)) in stripes.iter().enumerate() {
                let (eff_e, eff_n) = effective_stripe(se, sn);
                if !eq_matches(eff_e) || (query_has_base && coef_has_base_mismatch(name, eff_n)) {
                    continue;
                }
                let facts = coef_name_facts(eff_n);
                if opts.strict_omit && query_has_omit && !facts.omitted {
                    continue;
                }
                let s_parts = split_comp(&facts.canon);
                if q_parts.len() != s_parts.len() {
                    continue;
                }
                let mut used = vec![false; s_parts.len()];
                let mut all_ok = true;
                for (qop, qvar) in &q_parts {
                    let m = s_parts
                        .iter()
                        .enumerate()
                        .find(|(si, (sop, svar))| !used[*si] && sop == qop && svar == qvar)
                        .or_else(|| {
                            s_parts.iter().enumerate().find(|(si, (sop, svar))| {
                                !used[*si]
                                    && sop == qop
                                    && !qvar.is_empty()
                                    && svar.starts_with(qvar)
                            })
                        });
                    if let Some((si, _)) = m {
                        used[si] = true;
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(idx);
                }
            }
            if found.is_some() {
                return found;
            }
        }
        None
    };

    if eq.is_some() || opts.default_first_eq_only {
        search(true)
    } else {
        search(true).or_else(|| search(false))
    }
}

/// Resolve a matrix string subscript (`M[1, "x1"]`, `b[1, "eq:x1"]`) without abbreviation.
/// Black-box Stata 19.5:
/// - Trailing whitespace (`b[1, "x "]`) is `r(111)`; leading whitespace (`b[1, " x"]`) is trimmed.
/// - `#k:name` shorthand is NOT expanded in element stripe lookups (`r(111)`).
/// - An unqualified `"name"` (without `:` and without leading `/`) matches ONLY unnamed-equation
///   stripes (`""` / `"_"`), rejecting named-equation stripes (`BnEq[1, "c1"]`, `logit`
///   `e(b)[1, "x"]`) with `r(111)`. Ancillary `"/cut1"` resolves to `("/", "cut1")`.
fn stripe_index_exact(stripes: &[(String, String)], name: &str) -> Option<usize> {
    if name.ends_with(char::is_whitespace) {
        return None;
    }
    let had_leading_ws = name.starts_with(char::is_whitespace);
    let name = name.trim_start();
    let (eq, nm) = match name.split_once(':') {
        Some((e, n)) => {
            let e_norm = if !had_leading_ws && e.trim_end() == "/" {
                "/"
            } else {
                e
            };
            if e_norm.starts_with('#') || e_norm.ends_with(char::is_whitespace) {
                return None;
            }
            (
                Some(if e_norm == "_" { "" } else { e_norm }),
                n.trim_start(),
            )
        }
        None if !had_leading_ws && name.starts_with('/') => (None, name),
        None => (Some(""), name),
    };
    find_coef_in_stripes(
        stripes,
        eq,
        nm,
        CoefLookupOpts {
            default_first_eq_only: false,
            allow_abbrev: false,
            strict_omit: true,
        },
    )
}

/// True when `name` is an equation-slice selector (`""`, `" "`, `":"`, `"_:"`, `"eq:"`, `"#1:"`).
/// Black-box Stata 19.5 treats empty/whitespace-only string subscripts identically to `":"`.
fn is_eq_slice_spec(name: &str) -> bool {
    let t = name.trim();
    t.is_empty() || t.ends_with(':')
}

/// Resolve a matrix equation subscript (`""`, `" "`, `"eq:"`, `":"`, `"_:"`, `"#1:"`) to the
/// contiguous run of stripe indices belonging to that equation. Returns `None` when `raw` is
/// neither empty/whitespace nor ending with `:`.
///
/// Black-box Stata 19.5:
/// - Whitespace around the equation name is trimmed (`" eq1:"`, `"eq1: "`).
/// - `"#k:"` (`k >= 1`) selects the `k`-th contiguous equation block (empty equations count as a
///   block); `"#0:"` is `r(111)`, and `k` past the last block is `r(303)`.
/// - `""`, `" "`, `":"`, and `"_:"` select the entire dimension when all stripes share a single
///   equation (even a named equation such as `logit`'s `e(b)`); otherwise they match the first
///   contiguous run with empty equation `""` (or `"_"`). Any other name matches the first
///   contiguous run with that equation name; no match is `r(303)`.
fn equation_slice_indices(
    stripes: &[(String, String)],
    raw: &str,
) -> Option<Result<Vec<usize>, SessionError>> {
    let trimmed_end = raw.trim_end();
    let eq_raw = if trimmed_end.trim_start().is_empty() {
        ""
    } else {
        trimmed_end.strip_suffix(':')?
    };
    // Black-box Stata 19.5: `#k:` mode triggers ONLY when `raw` begins directly with `#` (so
    // `" #1:"` falls through as a named equation -> `r(303)`), accepts optional spaces after `#`
    // (`"# 1:"`) and signed C `strtol` integers (`"#+1:"` -> eq 1, `"#-0:"`/`"#0:"`/`i64::MIN` ->
    // `r(111)`, `"#-1:"`/`i64::MAX` -> `r(303)`), and rejects trailing spaces before `:` (`"#1 :"`
    // -> `r(198)`).
    if let Some(after_hash) = eq_raw.strip_prefix('#') {
        let num_s = after_hash.trim_start();
        let (neg, digits) = if let Some(d) = num_s.strip_prefix('-') {
            (true, d)
        } else if let Some(d) = num_s.strip_prefix('+') {
            (false, d)
        } else {
            (false, num_s)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Some(Err(SessionError::syntax(format!("invalid equation {raw}"))));
        }
        let k_i64: i64 = match num_s.parse::<i64>() {
            Ok(v) => v,
            Err(_) => {
                if digits.bytes().all(|b| b == b'0') {
                    0
                } else if neg {
                    i64::MIN
                } else {
                    i64::MAX
                }
            }
        };
        let k_i32 = k_i64 as i32;
        if k_i32 == 0 {
            return Some(Err(SessionError::runtime(111, format!("{raw} not found"))));
        }
        if k_i32 < 0 {
            return Some(Err(SessionError::runtime(
                303,
                format!("equation {raw} not found"),
            )));
        }
        let k = k_i32 as usize;
        let mut run = 0usize;
        let mut out = Vec::new();
        for (i, (s_eq, s_nm)) in stripes.iter().enumerate() {
            // Black-box Stata 19.5: each `/` free parameter (e.g. `ologit` `/cut1 /cut2` or
            // `matrix colnames M = /cut1 /cut2`) counts as its own `#k:` equation block, whereas
            // `/:` selects the full contiguous run.
            let cur_eq = effective_stripe(s_eq, s_nm).0;
            if i == 0
                || cur_eq == "/"
                || effective_stripe(&stripes[i - 1].0, &stripes[i - 1].1).0 != cur_eq
            {
                run += 1;
            }
            if run == k {
                out.push(i);
            } else if run > k {
                break;
            }
        }
        if out.is_empty() {
            if stripes.is_empty() && k == 1 {
                return Some(Ok(out));
            }
            return Some(Err(SessionError::runtime(
                303,
                format!("equation #{k} not found"),
            )));
        }
        return Some(Ok(out));
    }
    // Trim leading whitespace for named/empty equations (`" eq1:"`, `" :"`), and trailing
    // whitespace after `/` (`"/ :"` -> `"/"`), while preserving trailing whitespace before `:` on
    // regular names (`"_ :"`, `"eq1 :"`) so they fail with r(303) matching StataNow/SE 19.5.
    let eq = eq_raw.trim_start();
    let target_eq = if eq == "_" {
        ""
    } else if eq.trim_end() == "/" {
        "/"
    } else {
        eq
    };
    if target_eq.is_empty() {
        if stripes.is_empty() {
            return Some(Ok(Vec::new()));
        }
        let first_eq = effective_stripe(&stripes[0].0, &stripes[0].1).0;
        if stripes
            .iter()
            .all(|(s_eq, s_nm)| effective_stripe(s_eq, s_nm).0 == first_eq)
        {
            // When every stripe is a `/` free parameter (`/cut1 /cut2`), each `/` parameter is its
            // own block so `:` selects only the first column (`#1:`), whereas `/:` selects all.
            return Some(Ok(if first_eq == "/" {
                vec![0]
            } else {
                (0..stripes.len()).collect()
            }));
        }
    }
    let Some(start) = stripes
        .iter()
        .position(|(s_eq, s_nm)| effective_stripe(s_eq, s_nm).0 == target_eq)
    else {
        return Some(Err(SessionError::runtime(
            303,
            format!("equation {eq} not found"),
        )));
    };
    let mut end = start + 1;
    while end < stripes.len() && effective_stripe(&stripes[end].0, &stripes[end].1).0 == target_eq {
        end += 1;
    }
    Some(Ok((start..end).collect()))
}

/// True when `s` contains a `..` range operator outside double quotes.
fn has_top_range_dots(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
        } else if !in_quote && compound == 0 && bytes[i] == b'.' && bytes.get(i + 1) == Some(&b'.')
        {
            return true;
        }
        i += 1;
    }
    false
}

/// If `s` begins with a `"..."` or balanced `` `"..."' `` string literal token, return
/// `(literal_contents, trailing_after_closing_quote)`.
fn split_leading_quoted_literal(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    if bytes.starts_with(b"`\"") {
        let mut depth = 1usize;
        let mut i = 2usize;
        while i < bytes.len() {
            if bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
                depth += 1;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
                depth -= 1;
                if depth == 0 {
                    return Some((&s[2..i], &s[i + 2..]));
                }
                i += 2;
                continue;
            }
            i += 1;
        }
        return None;
    }
    if bytes.first() == Some(&b'"') {
        let end = bytes[1..].iter().position(|&b| b == b'"')?;
        return Some((&s[1..1 + end], &s[2 + end..]));
    }
    None
}

fn matrix_ops_forbidden() -> SessionError {
    SessionError::runtime(
        509,
        "matrix operators that return matrices not allowed in this context",
    )
}

/// Split `s` at the first top-level `..` (outside quotes, compound quotes, `()`, `[]`),
/// matching Stata 19.5's 2-dot lexer:
/// - Leading `...` (`...`, `...1`, `..."noeq:"`, `....`, `.....`) splits as `(".", &rest[3..])`
/// - Leading `..` (`..2`, `..`) splits as `("", &rest[2..])`
/// - Infix `..` (`1..`, `1...`, `1...6`, `. .. 1`) splits as `(&s[..i], &s[i + 2..])`
fn split_top_two_dots(s: &str) -> Option<(&str, &str)> {
    let t = s.trim_start();
    if let Some(rest) = t.strip_prefix("...") {
        return Some((".", rest));
    }
    if let Some(rest) = t.strip_prefix("..") {
        return Some(("", rest));
    }
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            match bytes[i] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b'.' if depth == 0 && bytes.get(i + 1) == Some(&b'.') => {
                    return Some((&s[..i], &s[i + 2..]));
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// True when `s` contains `..` inside parentheses `( ... )` (outside brackets `[...]` and quotes),
/// such as `(1..2)` in scalar subscripts (`r(198)` in Stata 19.5; `rowsof(Bn[1..2, 1])` has `..`
/// inside `[...]` and stays `false` so inner matrix rewriting yields `r(509)`).
fn has_paren_range_dots(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'.' if paren_depth > 0
                    && bracket_depth == 0
                    && bytes.get(i + 1) == Some(&b'.') =>
                {
                    return true;
                }
                _ => {}
            }
        }
        i += 1;
    }
    false
}

/// Resolve a `colnumb()` / `rownumb()` stripe reference (abbreviations allowed per `varabbrev`).
/// Black-box Stata 19.5:
/// - Exact `""` returns `1` (`Some(0)`) even on a `0x0` matrix; `" "` returns `1` on non-empty and
///   `.` on `0x0`.
/// - `":"` and `"_:"` return the first unnamed stripe if present, else `1` on any non-empty matrix
///   (and `.` on `0x0`).
/// - `":name"` and `"_:name"` are both equation-agnostic (matching the first stripe named `name`
///   across any equation).
/// - `#k:` / `#k:name` return `.`, and trailing whitespace on equation or stripe names returns `.`.
fn stripe_index_colnumb(stripes: &[(String, String)], name: &str) -> Option<usize> {
    if name.is_empty() {
        return Some(0);
    }
    let had_leading_ws = name.starts_with(char::is_whitespace);
    let trimmed = name.trim_start();
    if trimmed.is_empty() {
        if stripes.is_empty() {
            return None;
        }
        return stripes
            .iter()
            .position(|(se, sn)| effective_stripe(se, sn).0.is_empty())
            .or(Some(0));
    }
    let (eq, nm) = match trimmed.split_once(':') {
        Some((e, n)) => {
            let n_trim = n.trim_start();
            let e_norm = if e.trim_end() == "/" && (n_trim.is_empty() || !had_leading_ws) {
                "/"
            } else {
                e
            };
            if e_norm.starts_with('#') || e_norm.ends_with(char::is_whitespace) {
                return None;
            }
            if n_trim.is_empty() {
                if stripes.is_empty() {
                    return None;
                }
                let want_eq = if e_norm == "_" { "" } else { e_norm };
                if want_eq.is_empty() {
                    return stripes
                        .iter()
                        .position(|(se, sn)| effective_stripe(se, sn).0.is_empty())
                        .or(Some(0));
                }
                return stripes
                    .iter()
                    .position(|(se, sn)| effective_stripe(se, sn).0 == want_eq);
            }
            if n_trim.ends_with(char::is_whitespace) {
                return None;
            }
            // Explicit empty/`_` equation before a leading `/` (`":/cut1"`, `"_:/cut1"`) does NOT
            // trigger free-parameter shorthand (`colnumb(e(b), ":/cut1") == .` in Stata 19.5).
            if (e_norm.is_empty() || e_norm == "_") && n_trim.starts_with('/') {
                return None;
            }
            (
                if e_norm.is_empty() || e_norm == "_" {
                    None
                } else {
                    Some(e_norm)
                },
                n_trim,
            )
        }
        None => {
            if trimmed.ends_with(char::is_whitespace)
                || (had_leading_ws && trimmed.starts_with('/'))
            {
                return None;
            }
            (None, trimmed)
        }
    };
    find_coef_in_stripes(
        stripes,
        eq,
        nm,
        CoefLookupOpts {
            default_first_eq_only: false,
            allow_abbrev: true,
            strict_omit: true,
        },
    )
}

// =============================================================================================
// Coefficient access (`e(b)` / `e(V)`)
// =============================================================================================

/// `e(b)` and `e(V)` as they are posted, for a single `_b[]` or `_se[]`.
struct PostedCoefs<'a> {
    b: &'a StataMatrix,
    /// `None` when it is not posted (or not `k x k`).
    v: Option<&'a StataMatrix>,
}

impl PostedCoefs<'_> {
    /// The coefficient `name`, or its standard error.
    fn value(&self, eq: Option<&str>, name: &str, is_se: bool) -> Result<f64, SessionError> {
        if name.is_empty() {
            return Err(SessionError::syntax("coefficient name expected"));
        }
        if name.contains('"') || eq.is_some_and(|eq| eq.contains('"')) {
            let (eq, name) = quoted_coef_name(eq, name)
                .ok_or_else(|| SessionError::runtime(111, format!("[{name}] not found")))?;
            return self.value(eq.as_deref(), &name, is_se);
        }
        // Black-box Stata 19.5: `_b[_:x]` and `[_]_b[x]` look for `x` in all equations, and so
        // does `[#2]_b[x]` if the second one has no name.
        let is_unnamed = |eq: &str| match eq.strip_prefix('#') {
            Some(number) => {
                let number = number.parse::<usize>().ok().and_then(|n| n.checked_sub(1));
                number.and_then(|at| self.equations().get(at).copied()) == Some("")
            }
            None => eq == "_",
        };
        let idx = match eq {
            Some(eq) if is_unnamed(eq) => {
                let stripes = &self.b.col_stripes;
                let equations = CoefView::stripe_equations(stripes);
                let found = CoefView::find_all_eqs(stripes, &equations, name);
                found.first().copied()
            }
            _ => find_coef(&self.b.col_stripes, eq, name),
        };
        let idx = idx.ok_or_else(|| SessionError::runtime(111, format!("[{name}] not found")))?;
        if !is_se {
            return Ok(cell_value(&self.b.values[idx]));
        }
        let Some(v) = self.v else {
            // Stata: `_se[]` without a posted `e(V)` is r(111).
            return Err(SessionError::runtime(111, format!("_se[{name}] not found")));
        };
        let k = self.b.values.len();
        Ok(standard_error(v.values.get(idx * k + idx).map(cell_value)))
    }

    /// The names of the equations of `e(b)`, as [`find_coef_in_stripes`] reads them.
    fn equations(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for (se, sn) in &self.b.col_stripes {
            let (name, _) = effective_stripe(se, sn);
            if !names.contains(&name) {
                names.push(name);
            }
        }
        names
    }

    /// Whether `eq` (a name or `#n`) is an equation of `e(b)`.
    fn has_equation(&self, eq: &str) -> bool {
        let names = self.equations();
        if let Some(number) = eq.strip_prefix('#') {
            return number
                .parse()
                .is_ok_and(|n: usize| (1..=names.len()).contains(&n));
        }
        let canon = canon_coef_name(eq);
        if eq == "_" {
            // `[_]` needs an equation with a name beside the one without.
            return names.len() > 1 && names.contains(&"");
        }
        names
            .iter()
            .any(|name| *name == eq || canon_coef_name(name) == canon)
    }
}

struct CoefView {
    stripes: Vec<(String, String)>,
    b: Vec<f64>,
    /// Row-major `e(V)`; `None` when it is not posted (or not `k x k`).
    v: Option<Vec<f64>>,
    df_r: Option<f64>,
}

impl CoefView {
    fn k(&self) -> usize {
        self.b.len()
    }

    fn find(&self, eq: Option<&str>, name: &str) -> Option<usize> {
        find_coef(&self.stripes, eq, name)
    }

    fn find_lincom(&self, eq: Option<&str>, name: &str) -> Option<usize> {
        find_coef_in_stripes(
            &self.stripes,
            eq,
            name,
            CoefLookupOpts {
                default_first_eq_only: false,
                allow_abbrev: true,
                strict_omit: false,
            },
        )
    }

    /// The distinct equations of `e(b)` as its `stripes` write them, for [`Self::find_all_eqs`].
    fn stripe_equations(stripes: &[(String, String)]) -> Vec<&str> {
        let mut eqs: Vec<&str> = Vec::new();
        for (se, _) in stripes {
            if !eqs.contains(&se.as_str()) {
                eqs.push(se);
            }
        }
        eqs
    }

    /// Find matching column index of an unqualified `name` across every one of the
    /// [`Self::stripe_equations`] (black-box Stata 19.5: `test x` / `test l.x` tests `x` across all
    /// equations).
    fn find_all_eqs(stripes: &[(String, String)], equations: &[&str], name: &str) -> Vec<usize> {
        let mut indices = Vec::new();
        for &eq in equations {
            // A bare name in the ancillary `/` block only names a `/` stripe, never `name:_cons`.
            if eq == "/" && !stripes.iter().any(|(se, sn)| se == "/" && sn == name) {
                continue;
            }
            if let Some(idx) = find_coef_in_stripes(
                stripes,
                Some(eq),
                name,
                CoefLookupOpts {
                    default_first_eq_only: true,
                    allow_abbrev: true,
                    strict_omit: false,
                },
            ) && !indices.contains(&idx)
            {
                indices.push(idx);
            }
        }
        indices
    }

    /// `e(V)`, or Stata's r(321) for commands (`test`, `lincom`) that need it.
    fn require_v(&self) -> Result<&[f64], SessionError> {
        self.v.as_deref().ok_or_else(|| {
            SessionError::runtime(
                321,
                "requested action not valid after most recent estimation command (e(V) not found)",
            )
        })
    }

    /// Coefficient stripes as `eq:name` strings (identity of the coefficient vector).
    fn colnames(&self) -> Vec<String> {
        self.stripes
            .iter()
            .map(|(eq, name)| format!("{eq}:{name}"))
            .collect()
    }
}

fn find_coef(stripes: &[(String, String)], eq: Option<&str>, name: &str) -> Option<usize> {
    find_coef_in_stripes(
        stripes,
        eq,
        name,
        CoefLookupOpts {
            default_first_eq_only: true,
            allow_abbrev: true,
            strict_omit: true,
        },
    )
}

/// The square root of a finite, non-negative variance, and missing for any other or none.
fn standard_error(variance: Option<f64>) -> f64 {
    match variance {
        Some(var) if var.is_finite() && var >= 0.0 => var.sqrt(),
        _ => f64::NAN,
    }
}

fn posted_coefs(session: &StataSession) -> Result<PostedCoefs<'_>, SessionError> {
    let e = session.e_returns();
    let Some(b) = e.get_matrix("b") else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let is_square = |v: &&StataMatrix| v.rows == b.cols && v.cols == b.cols;
    let v = e.get_matrix("V").filter(is_square);
    Ok(PostedCoefs { b, v })
}

fn coef_view(session: &StataSession) -> Result<CoefView, SessionError> {
    let PostedCoefs { b, v } = posted_coefs(session)?;
    let df_r = match session.e_returns().get_scalar("df_r") {
        Some(StataScalar::Float(v)) if v.is_finite() => Some(*v),
        _ => session.e_returns().macro_number("df_r"),
    };
    Ok(CoefView {
        stripes: b.col_stripes.clone(),
        b: mat_vals(b),
        v: v.map(mat_vals),
        df_r,
    })
}

// =============================================================================================
// Statement rewrite: `_b[]`, `_se[]`, matrix functions and subscripts
// =============================================================================================

pub(crate) const MATRIX_SCALAR_FUNCS: &[&str] = &[
    "el",
    "rowsof",
    "colsof",
    "rownumb",
    "colnumb",
    "trace",
    "det",
    "issymmetric",
    "matmissing",
    "mreldif",
    "diag0cnt",
];

const MATRIX_SCALAR_FUNC_CALLS: &[&str] = &[
    "el(",
    "rowsof(",
    "colsof(",
    "rownumb(",
    "colnumb(",
    "trace(",
    "det(",
    "issymmetric(",
    "matmissing(",
    "mreldif(",
    "diag0cnt(",
];

fn literal(v: f64) -> String {
    if v.is_finite() {
        format!("({v:e})")
    } else {
        ".".to_string()
    }
}

/// A matrix cell as a literal. Extended missing values (`.z` in `r(coefs)`) keep their code.
fn cell_literal(cell: MatrixCell) -> String {
    match cell {
        MatrixCell::Finite(v) => literal(v),
        MatrixCell::Missing(code) => code.as_str().to_string(),
    }
}

/// Fast check for whether `text` could contain any estimation or matrix reference that
/// [`rewrite_statement_refs`] / [`rewrite_expr_text`] would rewrite (`OPT-23`).
#[inline]
pub(crate) fn has_matrix_ref_candidate(session: &StataSession, text: &str) -> bool {
    (text.contains('[')
        && (session.may_have_matrix_refs()
            || text.contains("_b[")
            || text.contains("_se[")
            || text.contains("_coef[")
            || text.contains(")[")))
        || contains_matrix_scalar_func(text)
}

/// Whether `text` contains any matrix scalar function call (`el(`, `rowsof(`, ...), matched
/// case-insensitively so uppercase/mixed-case calls (`ROWSOF(`, `DIAG0CNT(`) reach
/// [`rewrite_statement_refs`] for `r(133)` rejection instead of bypassing via `stmt_cache`.
#[inline]
pub(crate) fn contains_matrix_scalar_func(text: &str) -> bool {
    if !text.contains('(') {
        return false;
    }
    if MATRIX_SCALAR_FUNC_CALLS.iter().any(|f| text.contains(f)) {
        return true;
    }
    if !text.bytes().any(|b| b.is_ascii_uppercase()) {
        return false;
    }
    let bytes = text.as_bytes();
    MATRIX_SCALAR_FUNC_CALLS.iter().any(|call| {
        let needle = call.as_bytes();
        bytes
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
    })
}

/// Find the first top-level `:` separator outside quotes, compound quotes, parens, and brackets.
fn find_top_level_colon(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            match bytes[i] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b':' if depth == 0 => return Some(i),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn is_colon_prefix_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "by" | "bys"
            | "byso"
            | "bysor"
            | "bysort"
            | "frame"
            | "frames"
            | "eststo"
            | "svy"
            | "mi"
            | "jackknife"
            | "jknife"
            | "permute"
            | "simulate"
            | "stepwise"
            | "sw"
            | "nestreg"
            | "fp"
            | "mfp"
            | "collect"
            | "fvrevar"
    )
}

/// How references to `r()` and to estimation results begin, `[eq]x` among them.
const RESULTS: [&str; 6] = ["r(", "e(", "_b[", "_se[", "_coef[", "["];

/// Whether a `matrix(...)` or `scalar(...)` in `text` reads `r()` or estimation results.
fn calls_read_results(text: &str) -> bool {
    let bytes = text.as_bytes();
    let (mut at, mut call_end) = (0, 0);
    while at < bytes.len() {
        if bytes[at] == b'"' || bytes[at..].starts_with(b"`\"") {
            at = crate::runtime::ado_loader::quoted_end(bytes, at);
            continue;
        }
        if at == 0 || !is_name_byte(bytes[at - 1]) {
            let is_at = |word: &str| bytes[at..].starts_with(word.as_bytes());
            if at < call_end && RESULTS.into_iter().any(is_at) {
                return true;
            }
            if ["matrix(", "scalar("].into_iter().any(is_at) {
                let end = matching_close(bytes, at + "matrix".len(), b'(', b')');
                call_end = call_end.max(end.unwrap_or(0));
            }
        }
        at += 1;
    }
    false
}

/// How often a statement evaluates an expression.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Evaluated {
    Once,
    EachRow,
    /// For each observation of one `by` group after the other. The command may replace `r()`
    /// between them.
    EachRowByGroup,
}

/// Rewrite estimation/matrix references in an expression-bearing statement into numeric
/// literals, or `el()` calls where they vary over the observations of a row-wise command.
/// Returns `None` when nothing was rewritten.
pub fn rewrite_statement_refs(
    session: &StataSession,
    body: &str,
) -> Result<Option<String>, SessionError> {
    rewrite_statement(session, body, Evaluated::EachRow)
}

/// [`rewrite_statement_refs`], where a command that is not a scalar one is evaluated as `rows`.
fn rewrite_statement(
    session: &StataSession,
    body: &str,
    rows: Evaluated,
) -> Result<Option<String>, SessionError> {
    if !has_matrix_ref_candidate(session, body) {
        return Ok(None);
    }
    // The command word as the dispatcher reads it: `lincom(_b[x])` runs `lincom`.
    let (raw_cmd, _) = crate::runtime::split_command_word(body);
    let word_end = body.len() - body.trim_start().len() + raw_cmd.len();
    // Class-system statements (`.t.row "x" [eq]_b[v] ...`) and `!`/`!!` shell escapes keep their
    // arguments as written.
    if raw_cmd.starts_with('.')
        || raw_cmd.starts_with('*')
        || raw_cmd.starts_with("//")
        || raw_cmd.starts_with('!')
    {
        return Ok(None);
    }
    let mut cmd_buf = [0u8; 24];
    let cmd_owned;
    let cmd: &str = if !raw_cmd.bytes().any(|b| b.is_ascii_uppercase()) {
        raw_cmd
    } else if raw_cmd.len() <= cmd_buf.len() {
        for (dst, &b) in cmd_buf.iter_mut().zip(raw_cmd.as_bytes()) {
            *dst = b.to_ascii_lowercase();
        }
        std::str::from_utf8(&cmd_buf[..raw_cmd.len()]).expect("valid utf8")
    } else {
        cmd_owned = raw_cmd.to_ascii_lowercase();
        cmd_owned.as_str()
    };
    // Programs, and the helpers that split command lines, get the references as typed. That also
    // holds for one that is named like a prefix (`permute x _b[x]: ...`).
    if crate::runtime::ado_loader::keeps_reference_text(session, raw_cmd)
        || (cmd == "estat" && crate::runtime::ado_loader::estat_runs_program(session))
    {
        return Ok(None);
    }
    // Its condition is checked as typed: a number does not show that it was a stored result. The
    // commands behind `mi xeq:` see the results of those before them.
    let args = &body[word_end..];
    let within = |word| args.trim_start().starts_with(word);
    if cmd == "mi" && (within("imp") || within("xeq"))
        || !matches!(
            super::bootstrap::vce_bootstrap(session, cmd, args, args),
            Ok(None)
        )
    {
        return Ok(None);
    }
    // These run the rest of the line as a statement of its own, which is rewritten then. So do
    // `quietly`, `capture` and `break` behind another prefix; behind `by` they are r(190).
    if crate::runtime::classify_prefix_word(raw_cmd).is_some()
        || matches!(
            cmd,
            "ver"
                | "vers"
                | "versi"
                | "versio"
                | "version"
                | "xi"
                | "varabbrev"
                | "novarabbrev"
                | "for"
        )
    {
        return Ok(None);
    }
    // Colon-prefixed commands (`by x, sort: ...`, `frame default: matrix ...`, `svy: ...`): the
    // prefix has no expressions that it wants evaluated (`eststo, title(slope _b[x]): ...`). The
    // command behind it is rewritten like any other, so that `skip` commands (`matrix`, `test`,
    // non-`=` `local`) and the comma rules of each command apply.
    if is_colon_prefix_cmd(cmd)
        && let Some(colon_pos) = find_top_level_colon(body)
    {
        let prefix = &body[..=colon_pos];
        let tail = &body[colon_pos + 1..];
        let tail_trimmed = tail.trim_start();
        let ws = &tail[..tail.len() - tail_trimmed.len()];
        // The command after `frame f:` runs in frame `f`, and that after `eststo:` is a statement
        // of its own. They are rewritten there. `jackknife` shows its command as typed.
        let t_rew = match cmd {
            "frame" | "frames" | "eststo" | "jackknife" | "jknife" => None,
            "by" | "bys" | "byso" | "bysor" | "bysort" => {
                // `by` has errors of its own, and sorts, before the command finds a wrong reference.
                let tail = rewrite_statement(session, tail_trimmed, Evaluated::EachRowByGroup);
                // The groups before may have replaced the results.
                if !matches!(tail, Ok(None)) && calls_read_results(tail_trimmed) {
                    return Err(SessionError::not_implemented(
                        "matrix() or scalar() of r() or e() behind by, next to a matrix",
                    ));
                }
                tail.unwrap_or(None)
            }
            _ => rewrite_statement(session, tail_trimmed, rows)?,
        };
        return Ok(t_rew.map(|tail| format!("{prefix}{ws}{tail}")));
    }
    let skip = matches!(
        cmd,
        "char"
            | "note"
            | "notes"
            | "mat"
            | "matr"
            | "matri"
            | "matrix"
            | "matlist"
            | "test"
            | "testparm"
            | "lincom"
            | "nlcom"
            | "predictnl"
            | "bs"
            | "bstrap"
            | "bootstrap"
            | "rolling"
            | "simulate"
            | "simul"
            | "statsby"
            | "etable"
            | "ml"
            | "mleval"
            | "mlsum"
            | "mlvecsum"
            | "mlmatsum"
            | "mlmatbysum"
            | "gr_edit"
            | "sh"
            | "she"
            | "shel"
            | "shell"
            | "xsh"
            | "xshe"
            | "xshel"
            | "xshell"
            | "pr"
            | "pro"
            | "prog"
            | "progr"
            | "progra"
            | "program"
            | "syntax"
            | "gettoken"
            | "token"
            | "tokeni"
            | "tokeniz"
            | "tokenize"
            | "args"
            | "conf"
            | "confi"
            | "confir"
            | "confirm"
            | "foreach"
            | "forvalues"
            | "forval"
            | "while"
            | "file"
            | "estimates"
            | "est"
            | "estout"
            | "esttab"
            | "coefplot"
    );
    // Without estimates these are r(301), whatever their arguments are.
    let needs_estimates = matches!(cmd, "estat" | "margins");
    if skip || (needs_estimates && session.e_returns().get_matrix("b").is_none()) {
        return Ok(None);
    }
    // Macro assignments, also those of `return local`, rewrite only an `= expression` right-hand
    // side.
    let is_word = |word: &str, full: &str, min: usize| {
        (min..=full.len()).contains(&word.len())
            && full.as_bytes()[..word.len()].eq_ignore_ascii_case(word.as_bytes())
    };
    let is_local = |word: &str| is_word(word, "local", 3);
    let returns = matches!(
        cmd,
        "ret"
            | "retu"
            | "retur"
            | "return"
            | "eret"
            | "eretu"
            | "eretur"
            | "ereturn"
            | "sret"
            | "sretu"
            | "sretur"
            | "sreturn"
    );
    let name_at =
        if is_local(cmd) || matches!(cmd, "gl" | "glo" | "glob" | "globa" | "global" | "c_local") {
            Some(word_end)
        } else {
            let mut rest = body[word_end..].trim_start();
            let mut word = rest.split_whitespace().next().unwrap_or_default();
            // `return hidden local x ...` stores an ordinary result.
            while is_word(word, "hidden", 6) || is_word(word, "historical", 10) {
                rest = rest[word.len()..].trim_start();
                word = rest.split_whitespace().next().unwrap_or_default();
            }
            let defines = is_word(cmd, "macro", 2) && is_word(word, "define", 2);
            (defines || (returns && is_local(word))).then(|| body.len() - rest.len() + word.len())
        };
    let is_scalar_cmd = returns
        || name_at.is_some()
        || matches!(
            cmd,
            "sca"
                | "scal"
                | "scala"
                | "scalar"
                | "di"
                | "dis"
                | "disp"
                | "displ"
                | "displa"
                | "display"
        );
    // `by` refuses these, whatever their arguments are.
    if is_scalar_cmd && rows == Evaluated::EachRowByGroup {
        return Ok(None);
    }
    let (head, expr_part) = if let Some(name_at) = name_at {
        let rest = &body[name_at..];
        let trimmed = rest.trim_start();
        let name_len = trimmed
            .find(|c: char| c.is_ascii() && !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(trimmed.len());
        let after_name = trimmed[name_len..].trim_start();
        // `: display ...` evaluates its expressions as the command does. The other macro
        // functions read names and text.
        if let Some(function) = after_name.strip_prefix(':').map(str::trim_start) {
            let word_len = function
                .find(|c: char| !c.is_ascii_lowercase())
                .unwrap_or(function.len());
            if !(2..="display".len()).contains(&word_len)
                || !"display".starts_with(&function[..word_len])
            {
                return Ok(None);
            }
            let head = &body[..body.len() - function.len()];
            let display = rewrite_statement(session, function, Evaluated::Once)?;
            return Ok(display.map(|text| format!("{head}{text}")));
        }
        if !after_name.starts_with('=') {
            return Ok(None);
        }
        let split_at = body.len() - after_name.len() + 1;
        (&body[..split_at], &body[split_at..])
    } else {
        ("", body)
    };
    // `expression()` is a function of the coefficients that it names.
    if matches!(cmd, "margins" | "estpost")
        && let Some(argument) = expression_argument(body)
    {
        let text = &body[argument.clone()];
        let rest = [&body[..argument.start], &body[argument.end..]].concat();
        let rewritten = rewrite_expr_text_inner(session, &rest, false, rows)?;
        return Ok(rewritten.map(|mut rest| {
            let at = expression_argument(&rest).map_or(rest.len(), |empty| empty.start);
            rest.insert_str(at, text);
            rest
        }));
    }
    let allow_ci_after_comma =
        matches!(cmd, "di" | "dis" | "disp" | "displ" | "displa" | "display");
    let evaluated = if is_scalar_cmd { Evaluated::Once } else { rows };
    let rewritten = rewrite_expr_text_inner(session, expr_part, allow_ci_after_comma, evaluated)?;
    Ok(rewritten.map(|r| format!("{head}{r}")))
}

/// Where the argument of `margins, expression()` is in a command line.
fn expression_argument(body: &str) -> Option<std::ops::Range<usize>> {
    let bytes = body.as_bytes();
    let (mut i, mut in_options) = (0, false);
    while i < bytes.len() {
        let word = bytes[i..].iter().take_while(|b| is_ident_byte(**b)).count();
        let blanks = bytes[i + word..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace());
        let open = i + word + blanks.count();
        if in_options
            && word >= 3
            && "expression".starts_with(&body[i..i + word])
            && bytes.get(open) == Some(&b'(')
        {
            return Some(open + 1..matching_close(bytes, open, b'(', b')')?);
        }
        i += word;
        if i < bytes.len()
            && let Some(end) = string_literal_end(bytes, i)
        {
            i = end.ok()?;
            continue;
        }
        match bytes.get(i) {
            Some(b'(') => i = matching_close(bytes, i, b'(', b')')?,
            Some(b',') => in_options = true,
            _ => {}
        }
        i += 1;
    }
    None
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// A byte of a name, whose letters may be of any script.
fn is_name_byte(b: u8) -> bool {
    is_ident_byte(b) || b >= 0x80
}

/// The length of the coefficient name at the start of `text`, right behind `[eq]`: `x`, `1.g#c.x`.
pub(crate) fn coefficient_name_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    if !bytes.first().is_some_and(|b| is_name_byte(*b)) {
        return 0;
    }
    let in_name = |b: &&u8| is_name_byte(**b) || matches!(**b, b'.' | b'#' | b'@');
    bytes.iter().take_while(in_name).count()
}

/// Index of the bracket that closes the one at `open_idx`, not looking into strings.
pub(crate) fn matching_close(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            if bytes[i] == open {
                depth += 1;
            } else if bytes[i] == close {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

/// Replace the references of an expression that is evaluated once.
pub(crate) fn rewrite_expr_text(
    session: &StataSession,
    text: &str,
) -> Result<Option<String>, SessionError> {
    rewrite_expr_text_inner(session, text, true, Evaluated::Once)
}

/// [`rewrite_statement_refs`] for an expression that is evaluated for each observation, but that
/// its command also keeps as typed.
pub(crate) fn rewrite_row_expression<'a>(
    session: &StataSession,
    text: &'a str,
) -> Result<Cow<'a, str>, SessionError> {
    if !has_matrix_ref_candidate(session, text) {
        return Ok(Cow::Borrowed(text));
    }
    let rewritten = rewrite_expr_text_inner(session, text, true, Evaluated::EachRow)?;
    Ok(rewritten.map_or(Cow::Borrowed(text), Cow::Owned))
}

fn rewrite_expr_text_inner(
    session: &StataSession,
    text: &str,
    allow_ci_after_comma: bool,
    evaluated: Evaluated,
) -> Result<Option<String>, SessionError> {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    // Where the value of the last reference ends, and its name if that is no `e(b)[1,1]`.
    let mut value_end = None;
    let mut i = 0usize;
    let mut compound = 0usize;
    let mut in_quote = false;
    let mut paren_depth = 0usize;
    let mut seen_top_comma = false;
    // Blanks do not count inside the parentheses of an expression. Those of an option may hold
    // text: `title(Panel A [1,2])`.
    let skip_blanks = |at: usize, paren_depth: usize, seen_top_comma: bool| {
        if paren_depth == 0 || (seen_top_comma && !allow_ci_after_comma) {
            return at;
        }
        text.len() - text[at..].trim_ascii_start().len()
    };
    while i < bytes.len() {
        // Text glued to a reference is no argument, and no value of its own in `display`:
        // `_b[x](1)` is not `(4.5)(1)`. A character that no expression has keeps it r(198).
        // `M[1,1]x` and `_b[x][1]` are read as variables (black-box Stata 19.5: r(111)).
        if let Some((end, name)) = value_end
            && end == out.len()
            && (!seen_top_comma || allow_ci_after_comma)
        {
            let at = skip_blanks(i, paren_depth, seen_top_comma);
            let is_text = |b: &u8| is_name_byte(*b) || b".([".contains(b);
            let is_matrix = !matches!(name, Some("_b" | "_coef" | "_se"));
            match (bytes.get(at), name) {
                (Some(b), Some(name))
                    if *b == b'[' || is_matrix && (is_text(b) || b"\"`#@".contains(b)) =>
                {
                    return Err(SessionError::runtime(111, format!("{name} not found")));
                }
                (Some(b), _) if is_text(b) || b"\"`".contains(b) => out.push('@'),
                _ => {}
            }
        }
        // Skip string literals.
        if bytes[i..].starts_with(b"`\"") {
            compound += 1;
            out.push_str("`\"");
            i += 2;
            continue;
        }
        if compound > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound -= 1;
                out.push_str("\"'");
                i += 2;
            } else {
                let ch = text[i..].chars().next().expect("char boundary");
                out.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }
        if bytes[i] == b'"' {
            in_quote = !in_quote;
            out.push('"');
            i += 1;
            continue;
        }
        if in_quote {
            let ch = text[i..].chars().next().expect("char boundary");
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let at_word_start = i == 0 || !is_name_byte(bytes[i - 1]) && bytes[i - 1] != b'.';
        // `[eq]_b[name]` / `[eq]_se[name]` / `[eq]name` shorthand (only where `[` is not a
        // trailing subscript on a variable or matrix identifier).
        if bytes[i] == b'['
            && at_word_start
            && let Some(close) = matching_close(bytes, i, b'[', b']')
        {
            let eq = text[i + 1..close].trim();
            let close = skip_blanks(close + 1, paren_depth, seen_top_comma) - 1;
            let after = &text[close + 1..];
            let name_len = coefficient_name_len(after);
            let name_end = close + 1 + name_len;
            if let name @ ("_b" | "_se" | "_coef") = &after[..name_len] {
                let open = skip_blanks(name_end, paren_depth, seen_top_comma);
                let end = match bytes.get(open) {
                    Some(b'[') => matching_close(bytes, open, b'[', b']'),
                    _ => None,
                };
                let Some(end) = end else {
                    // Black-box Stata 19.5: only an equation that exists misses its coefficient.
                    return Err(match equation_coef_ref(session, eq, "_cons", false) {
                        Err(error) if error.rc() == 303 => error,
                        _ => SessionError::syntax(format!("[{eq}]{name} needs a coefficient")),
                    });
                };
                let coefficient = text[open + 1..end].trim();
                let value = equation_coef_ref(session, eq, coefficient, name == "_se")?;
                out.push_str(&literal(value));
                changed = true;
                value_end = Some((out.len(), None));
                i = end + 1;
                continue;
            }
            // Shorthand `[eq]coefname` (e.g. `[2]x`, `[Approve]_subpop_4`), equivalent to
            // `[eq]_b[coefname]` when an estimation result `e(b)` is active and `eq` is a valid
            // equation specifier.
            if name_len > 0 && is_valid_eq_ref(eq) && session.e_returns().get_matrix("b").is_some()
            {
                let value = equation_coef_ref(session, eq, &after[..name_len], false)?;
                out.push_str(&literal(value));
                changed = true;
                value_end = Some((out.len(), None));
                i = name_end;
                continue;
            }
        }
        if at_word_start && is_name_byte(bytes[i]) {
            let mut j = i;
            while j < bytes.len() && is_name_byte(bytes[j]) {
                j += 1;
            }
            let word = &text[i..j];
            if matches!(word, "matrix" | "scalar")
                && bytes.get(j) == Some(&b'(')
                && (allow_ci_after_comma || !seen_top_comma)
                && let Some(end) = matching_close(bytes, j, b'(', b')')
            {
                // Names in there are no variables, which only the parser knows. What is the same for
                // every observation is evaluated here, and errors are left to the command.
                let exp = &text[i..=end];
                let behind = bytes.get(end + 1);
                let value = parse_expr(exp)
                    .ok()
                    .filter(|exp| !varies_by_observation(session, exp))
                    .filter(|_| !behind.is_some_and(|b| is_name_byte(*b) || b"([.\"`".contains(b)))
                    .and_then(|exp| eval_expr(&exp, session, None).ok());
                match value {
                    Some(StataValue::Numeric(StataNum::Finite(v))) => out.push_str(&literal(v)),
                    Some(StataValue::Numeric(StataNum::Missing(code))) => {
                        out.push_str(code.as_str())
                    }
                    _ => out.push_str(exp),
                }
                changed = true;
                i = end + 1;
                continue;
            }
            // The bracket behind an operand.
            let bracket_at = |end: usize| {
                let at = skip_blanks(end, paren_depth, seen_top_comma);
                (bytes.get(at) == Some(&b'[')).then_some(at)
            };
            // `r(name)[i,j]` / `e(name)[i,j]`: an element of a returned matrix.
            if matches!(word, "r" | "e")
                && j < bytes.len()
                && bytes[j] == b'('
                && let Some(pclose) = matching_close(bytes, j, b'(', b')')
                && let Some(open) = bracket_at(pclose + 1)
                && let Some(end) = matching_close(bytes, open, b'[', b']')
            {
                let name = text[j + 1..pclose].trim();
                let inner = &text[open + 1..end];
                let parts = split_top_commas(inner);
                if parts.len() == 2
                    && !parts[0].is_empty()
                    && !parts[1].is_empty()
                    && let Some(m) =
                        returned_results(session, word).and_then(|store| store.get_matrix(name))
                {
                    let name = returned_matrix_text(session, &text[i..=pclose], evaluated);
                    out.push_str(&element_text(session, m, &name, inner, evaluated)?);
                    changed = true;
                    value_end = Some((out.len(), None));
                    i = end + 1;
                    continue;
                }
            }
            if let Some(open) = bracket_at(j) {
                let Some(end) = matching_close(bytes, open, b'[', b']') else {
                    out.push_str(word);
                    i = j;
                    continue;
                };
                let inner = &text[open + 1..end];
                match word {
                    "_b" | "_coef" | "_se" => {
                        let (eq, name) = match inner.split_once(':') {
                            Some((e, n)) => (Some(e.trim()), n.trim()),
                            None => (None, inner.trim()),
                        };
                        out.push_str(&literal(coef_ref(session, eq, name, word == "_se")?));
                        changed = true;
                        value_end = Some((out.len(), Some(word)));
                        i = end + 1;
                        continue;
                    }
                    _ if session.matrix(word).is_some() && {
                        let parts = split_top_commas(inner);
                        parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty()
                    } =>
                    {
                        let m = session.matrix(word).expect("checked");
                        // Quoted, as a variable hides a matrix of its name from `el()`.
                        let name = format!("\"{word}\"");
                        out.push_str(&element_text(session, m, &name, inner, evaluated)?);
                        changed = true;
                        value_end = Some((out.len(), Some(word)));
                        i = end + 1;
                        continue;
                    }
                    _ => {}
                }
            }
            if j < bytes.len()
                && bytes[j] == b'('
                && (allow_ci_after_comma || !seen_top_comma)
                && MATRIX_SCALAR_FUNCS
                    .iter()
                    .any(|f| word != *f && word.eq_ignore_ascii_case(f))
            {
                return Err(SessionError::runtime(
                    133,
                    format!("unknown function {word}()"),
                ));
            }
            if j < bytes.len()
                && bytes[j] == b'('
                && MATRIX_SCALAR_FUNCS.contains(&word)
                && let Some(end) = matching_close(bytes, j, b'(', b')')
            {
                let args = split_top_commas(&normalize_operands(&text[j + 1..end], true)?);
                if let Some(value) = matrix_function_text(session, word, &args, evaluated)? {
                    out.push_str(&value);
                    changed = true;
                    i = end + 1;
                    continue;
                }
            }
            out.push_str(word);
            i = j;
            continue;
        }
        let ch = text[i..].chars().next().expect("char boundary");
        match ch {
            '(' | '[' => paren_depth += 1,
            ')' | ']' => paren_depth = paren_depth.saturating_sub(1),
            // More qualifiers may follow the options: `, detail, if x`.
            ',' if paren_depth == 0 => {
                let after = text[i + 1..].trim_ascii_start();
                let is_if = after.strip_prefix("if").is_some_and(|after| {
                    !after.starts_with(|c: char| c.is_alphanumeric() || c == '_' || c == '.')
                });
                seen_top_comma = !(seen_top_comma && is_if);
            }
            _ => {}
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(changed.then_some(out))
}

/// The text that replaces the element reference `m[inner]`, where `name` is the first argument by
/// which `el()` finds `m`: the value, or for subscripts that vary over the observations of a
/// row-wise command an `el()` call, which evaluates them for each one.
fn element_text(
    session: &StataSession,
    m: &StataMatrix,
    name: &str,
    inner: &str,
    evaluated: Evaluated,
) -> Result<String, SessionError> {
    let value = || matrix_element(session, m, inner);
    if evaluated != Evaluated::Once {
        let args = split_top_commas(&normalize_operands(inner, true)?);
        if let Some(args) = per_observation_args(session, &args, evaluated) {
            // Errors do not depend on the observation, and `el()` reports other codes.
            without_drawing(session, value)?;
            return Ok(format!("el({name}, {})", args.join(", ")));
        }
    }
    value().map(cell_literal)
}

/// The first argument by which `el()` finds the returned matrix `name`. Stata looks the matrix up
/// for each `by` group, but refuses a missing one only before the first: once the command has
/// replaced `r()`, its elements are missing.
fn returned_matrix_text(session: &StataSession, name: &str, evaluated: Evaluated) -> String {
    let key = name
        .strip_prefix("r(")
        .and_then(|key| key.strip_suffix(')'));
    match key.map(str::trim) {
        Some(key)
            if evaluated == Evaluated::EachRowByGroup
                && session.r_returns().get_matrix(key).is_some() =>
        {
            format!("__stata_r(\"{key}\")")
        }
        _ => name.to_string(),
    }
}

/// The name by which a matrix function finds the matrix `M` of `scalar(M)` or `matrix(M)`, which
/// no variable hides.
fn matrix_in_call(session: &StataSession, func: &str, arg: &str) -> Option<String> {
    let mut name = strip_balanced_parens(arg);
    while let Some(inner) = ["scalar(", "matrix("]
        .iter()
        .find_map(|call| name.strip_prefix(call)?.strip_suffix(')'))
    {
        name = strip_balanced_parens(inner);
    }
    let is_call = name.len() < strip_balanced_parens(arg).len();
    (is_call && find_matrix(session, name, &["e", "r", "return"]).is_ok()).then(|| {
        match matches!(func, "el" | "rownumb" | "colnumb") && !name.ends_with(')') {
            true => format!("\"{name}\""),
            false => name.to_string(),
        }
    })
}

/// The text that replaces a matrix function call, likewise: its value, or for arguments that vary
/// over the observations a call that is evaluated for each one. `None` leaves it as it is.
fn matrix_function_text(
    session: &StataSession,
    func: &str,
    args: &[String],
    evaluated: Evaluated,
) -> Result<Option<String>, SessionError> {
    let once = evaluated == Evaluated::Once;
    let mut args = args.to_vec();
    let n_matrices = if func == "mreldif" { 2 } else { 1 };
    for arg in args.iter_mut().take(n_matrices) {
        *arg = matrix_in_call(session, func, arg).unwrap_or_else(|| std::mem::take(arg));
    }
    let args = &args;
    let value = || matrix_scalar_function(session, func, args, once);
    if !once
        && matches!(func, "el" | "rownumb" | "colnumb")
        && let Some(mut args) = per_observation_args(session, args, evaluated)
    {
        let checked = without_drawing(session, value)?;
        let first = strip_balanced_parens(&args[0]);
        let text = || without_drawing(session, || eval_rewritten_scalar(session, first));
        if expr_mentions_dataset_var(session, first) && matches!(text(), Ok(StataScalar::String(_)))
        {
            // The variable names the matrix, even one that is called like a matrix. Inside a
            // call, `el()` does not take it for that matrix.
            args[0] = format!("cond(1, {first}, \"\")");
        } else if checked.is_none() {
            return Ok(None);
        } else if session.matrix(first).is_some() {
            args[0] = format!("\"{first}\"");
        } else {
            args[0] = returned_matrix_text(session, first, evaluated);
        }
        return Ok(Some(format!("{func}({})", args.join(", "))));
    }
    Ok(value()?.map(cell_literal))
}

/// The arguments of a matrix reference with their own references rewritten, if one of them varies
/// over the observations of a row-wise command.
fn per_observation_args(
    session: &StataSession,
    args: &[String],
    evaluated: Evaluated,
) -> Option<Vec<String>> {
    let named = |arg: &String| arg.contains(|c: char| c.is_alphabetic() || c == '_');
    if !args.iter().any(named) {
        return None;
    }
    let args = args
        .iter()
        .map(|arg| {
            let rewritten = rewrite_expr_text_inner(session, arg, true, evaluated).ok()?;
            Some(rewritten.unwrap_or_else(|| arg.clone()))
        })
        .collect::<Option<Vec<_>>>()?;
    let varies = |arg: &String| parse_expr(arg).is_ok_and(|e| varies_by_observation(session, &e));
    args.iter().any(varies).then_some(args)
}

/// Whether an expression can differ between observations: it reads `_n`, `_N` (the size of the
/// group under `by`), a variable, or `e(sample)`, or its function does without any of them.
fn varies_by_observation(session: &StataSession, expr: &Expr) -> bool {
    let varies = |expr| varies_by_observation(session, expr);
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => false,
        Expr::TsVar { .. } | Expr::Subscript { .. } => true,
        Expr::Ident(name) => match name.as_str() {
            "_n" | "_N" => true,
            "_pi" | "_rc" | "_cons" => false,
            name => resolve_dataset_var_is_string(session, name).is_some(),
        },
        Expr::Unary { expr, .. } => varies(expr),
        Expr::Binary { left, right, .. } => varies(left) || varies(right),
        Expr::Call { name, args } => match name.to_ascii_lowercase().as_str() {
            "e" => matches!(args.as_slice(), [Expr::Ident(name)] if name == "sample"),
            "r" | "return" | "s" | "c" | "scalar" | "has_eprop" => false,
            "sum" | "tin" | "twithin" | "regexs" | "ustrregexs" | "__stata_fv_expr" => true,
            "_by" | "_byindex" | "_byn1" | "_byn2" | "_bylastcall" => true,
            _ => crate::expr::is_random_function(name) || args.iter().any(varies),
        },
    }
}

/// Run `check` without using up random draws, for an expression evaluated again for each
/// observation.
fn without_drawing<T>(session: &StataSession, check: impl FnOnce() -> T) -> T {
    let rng = session.rng_state();
    let checked = check();
    session.set_rng_state(rng);
    checked
}

/// An equation reference `[eq]`: `#k` or an equation name, which may hold `.` (community
/// commands name equations such as `sa_0_1_.0375092`), or `/` for the free parameters.
pub(crate) fn is_valid_eq_ref(eq: &str) -> bool {
    let is_name = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    match eq.strip_prefix('#') {
        Some(k) => !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()),
        None => eq == "/" || (!eq.is_empty() && eq.chars().all(is_name)),
    }
}

/// `[eq]_b[name]` or `[eq]_se[name]`. An equation that does not exist is r(303), also without
/// estimation results (black-box Stata 19.5).
fn equation_coef_ref(
    session: &StataSession,
    eq: &str,
    name: &str,
    is_se: bool,
) -> Result<f64, SessionError> {
    let not_found = || SessionError::runtime(303, "equation not found");
    let view = posted_coefs(session).map_err(|_| not_found())?;
    if eq.is_empty() {
        return Err(not_found());
    }
    if eq.contains('"') {
        let eq = unquoted_name(eq).ok_or_else(not_found)?;
        return equation_coef_ref(session, eq, name, is_se);
    }
    if name.starts_with('/') {
        return Err(SessionError::syntax(format!(
            "[{eq}]_b[{name}] invalid name"
        )));
    }
    match view.value(Some(eq), name, is_se) {
        Ok(_) if eq.trim_ascii() == "_" && !view.has_equation("_") => Err(not_found()),
        Err(_) if !view.has_equation(eq) => Err(not_found()),
        result => result,
    }
}

/// `_b[name]`, `_b[eq:name]` or `_se[...]`: r(111) for one that does not exist, also without
/// estimation results (black-box Stata 19.5).
fn coef_ref(
    session: &StataSession,
    eq: Option<&str>,
    name: &str,
    is_se: bool,
) -> Result<f64, SessionError> {
    posted_coefs(session)
        .map_err(|_| SessionError::runtime(111, "last estimates not found"))?
        .value(eq, name, is_se)
}

/// Split at top-level commas (outside parentheses, brackets, double quotes, and compound quotes).
pub(crate) fn split_top_commas(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            match bytes[i] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => {
                    out.push(text[start..i].trim().to_string());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    out.push(text[start..].trim().to_string());
    out
}

/// Resolve a matrix row or column subscript (`2`, `"x1"`, `"eq:x1"`, expression), with an
/// out-of-range numeric subscript as `None`.
/// Strip balanced outer parentheses from `s` (quote- and compound-quote-aware).
fn strip_balanced_parens(mut s: &str) -> &str {
    loop {
        s = s.trim();
        if s.starts_with('(') && matching_close(s.as_bytes(), 0, b'(', b')') == Some(s.len() - 1) {
            s = &s[1..s.len() - 1];
        } else {
            return s;
        }
    }
}

/// True when `raw` (unwrapping outer parens) is a matrix-valued `e(name)` or `r(name)` return.
fn is_matrix_return_ref(session: &StataSession, raw: &str) -> bool {
    let s = strip_balanced_parens(raw);
    for ns in ["e", "r", "return"] {
        let inner = s.strip_prefix(ns).and_then(|t| t.strip_prefix('('));
        if let Some(inner) = inner.and_then(|t| t.strip_suffix(')'))
            && let Some(store) = returned_results(session, ns)
        {
            let key = inner.trim();
            if is_valid_stata_name(key) {
                if store.get_matrix(key).is_some() {
                    return true;
                }
                if ns == "e" && matches!(key, "b" | "V") && store.get_matrix("b").is_some() {
                    return true;
                }
            }
        }
    }
    false
}

/// If `raw` is a bare/parenthesized matrix-only name, matrix-valued `e()`/`r()`, or a scalar
/// function call passing such a matrix (`abs(S1n)`), return `r(109)` type mismatch; if `raw`
/// applies a matrix operator to a matrix-only name (`S1n + 1`), return `r(509)`.
fn check_scalar_subscript_matrix_err(session: &StataSession, raw: &str) -> Option<SessionError> {
    let unwrapped = strip_balanced_parens(raw);
    if is_matrix_return_ref(session, unwrapped) {
        return Some(SessionError::type_mismatch("type mismatch"));
    }
    if is_valid_stata_name(unwrapped)
        && resolve_dataset_var_is_string(session, unwrapped).is_none()
        && session.scalar(unwrapped).is_none()
        && session.matrix(unwrapped).is_some()
    {
        return Some(SessionError::type_mismatch("type mismatch"));
    }
    // Single function call `fn(arg1, ...)`: check arguments recursively so `abs(S1n)` / `abs(e(b))`
    // return `r(109)` instead of `r(509)`.
    if let Some(open) = unwrapped.find('(')
        && is_valid_stata_name(unwrapped[..open].trim())
        && matching_close(unwrapped.as_bytes(), open, b'(', b')') == Some(unwrapped.len() - 1)
    {
        let inner = &unwrapped[open + 1..unwrapped.len() - 1];
        for arg in split_top_commas(inner) {
            if let Some(err) = check_scalar_subscript_matrix_err(session, &arg) {
                return Some(err);
            }
        }
    }
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &raw[start..i];
            let next_non_ws = raw[i..].trim_start().as_bytes().first().copied();
            if !matches!(next_non_ws, Some(b'[' | b'('))
                && resolve_dataset_var_is_string(session, word).is_none()
                && session.scalar(word).is_none()
                && session.matrix(word).is_some()
            {
                return Some(SessionError::runtime(
                    509,
                    "matrix operators that return matrices not allowed in this context",
                ));
            }
            continue;
        }
        i += 1;
    }
    None
}

/// Return `r(109)` if `expr_text` (already rewritten by `rewrite_statement_refs`) passes a
/// matrix-valued `e()`/`r()` directly or as a scalar-function argument (`e(b)`, `abs(e(b))`),
/// or `r(509)` if it combines one with an operator (`e(b) + e(b)`).
fn check_e_r_matrix_ref_err(session: &StataSession, expr_text: &str) -> Option<SessionError> {
    if !expr_text.contains("e(") && !expr_text.contains("r(") {
        return None;
    }
    let unwrapped = strip_balanced_parens(expr_text);
    if is_matrix_return_ref(session, unwrapped) {
        return Some(SessionError::type_mismatch("type mismatch"));
    }
    if let Some(open) = unwrapped.find('(')
        && is_valid_stata_name(unwrapped[..open].trim())
        && matching_close(unwrapped.as_bytes(), open, b'(', b')') == Some(unwrapped.len() - 1)
    {
        let inner = &unwrapped[open + 1..unwrapped.len() - 1];
        for arg in split_top_commas(inner) {
            if let Some(err) = check_e_r_matrix_ref_err(session, &arg) {
                return Some(err);
            }
        }
    }
    let bytes = expr_text.as_bytes();
    let mut i = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote
            && compound == 0
            && matches!(bytes[i], b'e' | b'r')
            && bytes.get(i + 1) == Some(&b'(')
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && let Some(end) = matching_close(bytes, i + 1, b'(', b')')
            && is_matrix_return_ref(session, &expr_text[i..=end])
        {
            return Some(SessionError::runtime(
                509,
                "matrix operators that return matrices not allowed in this context",
            ));
        }
        i += 1;
    }
    None
}

/// Evaluate a scalar expression argument after running `rewrite_expr_text` (so nested
/// `M[i,j]` / `e(b)[i,j]` / uppercase `ROWSOF(...)` work identically inside `el()`, `rownumb()`,
/// `colnumb()`, and scalar subscripts).
fn eval_rewritten_scalar(session: &StataSession, raw: &str) -> Result<StataScalar, SessionError> {
    let raw = raw.trim();
    if is_matrix_return_ref(session, raw) {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    let rewritten = if has_matrix_ref_candidate(session, raw) {
        rewrite_expr_text(session, raw)?
    } else {
        None
    };
    let expr_text = rewritten.as_deref().unwrap_or(raw);
    if let Some(er_err) = check_e_r_matrix_ref_err(session, expr_text) {
        return Err(er_err);
    }
    match eval_scalar_expr(session, expr_text) {
        Ok(s) => Ok(s),
        Err(err) => {
            if let Some(mat_err) = check_scalar_subscript_matrix_err(session, raw) {
                return Err(mat_err);
            }
            Err(err)
        }
    }
}

enum FastSubAxis {
    InRange(usize),
    OutOfRange,
    QuotedStripe(usize),
    NotFast,
}

enum Stage2Axis {
    Num(f64),
    Missing,
    Deferred509,
}

/// Parse a plain finite numeric literal (`1`, `1.5`, `+1`, `+ 1`, `-1`, `0`, `99`, `1e0`) for
/// Stata 19.5's scalar-subscript literal element fast-path (no binary operators, parens, missing
/// values, or identifiers).
fn parse_fast_path_num_literal(raw: &str, dim: usize) -> Option<FastSubAxis> {
    let mut s = raw.trim();
    let neg = if let Some(rest) = s.strip_prefix('-') {
        s = rest.trim_start();
        true
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest.trim_start();
        false
    } else {
        false
    };
    if s.is_empty() || s.starts_with('-') || s.starts_with('+') || s == "." {
        return None;
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
    {
        return None;
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(b, b'+' | b'-') && !(i > 0 && matches!(bytes[i - 1], b'e' | b'E')) {
            return None;
        }
    }
    let parsed: f64 = s.parse().ok()?;
    let v = if neg { -parsed } else { parsed };
    if !v.is_finite() {
        return None;
    }
    let idx = v.trunc();
    if idx >= 1.0 && idx <= dim as f64 {
        Some(FastSubAxis::InRange(idx as usize - 1))
    } else {
        Some(FastSubAxis::OutOfRange)
    }
}

/// Stage-1 literal element fast-path axis parser (black-box Stata 19.5):
/// - Leading quoted equation slice (`"noeq:"`, `"#0:"`) validates immediately (`r(303)`/`r(111)`/
///   `r(198)`), returning `NotFast` when valid so Stage 2 evaluates the other axis first.
/// - Leading non-equation quoted stripe (`"ra"`, `"ra".."rb"`, `"ra"..`) looks up the stripe
///   immediately (`r(111)` if missing), returning `QuotedStripe(idx)`.
/// - Plain finite numeric literal returns `InRange(idx)` or `OutOfRange`.
/// - Anything else (`1+0`, `(1)`, `sc1`, `.`, `Bn`, `nosuch`, `1..`) returns `NotFast`.
fn parse_fast_path_axis(
    stripes: &[(String, String)],
    raw: &str,
) -> Result<FastSubAxis, SessionError> {
    let raw = raw.trim();
    if let Some((lit, tail)) = split_leading_quoted_literal(raw) {
        let rest = tail.trim_start();
        if is_eq_slice_spec(lit) {
            if rest.is_empty() || rest.starts_with("..") {
                let _ = equation_slice_indices(stripes, lit).expect("eq slice")?;
            }
            return Ok(FastSubAxis::NotFast);
        }
        return stripe_index_exact(stripes, lit)
            .map(FastSubAxis::QuotedStripe)
            .ok_or_else(|| SessionError::runtime(111, format!("{lit} not found")));
    }
    Ok(parse_fast_path_num_literal(raw, stripes.len()).unwrap_or(FastSubAxis::NotFast))
}

fn eval_scalar_axis_expr(
    session: &StataSession,
    raw: &str,
    forbid_dataset_var: bool,
) -> Result<StataScalar, SessionError> {
    if forbid_dataset_var {
        match eval_scalar_matrix_arg(session, raw, "subscript")? {
            MVal::Scalar(MatrixCell::Finite(v)) => Ok(StataScalar::Float(v)),
            MVal::Scalar(MatrixCell::Missing(code)) => Ok(StataScalar::Missing(code)),
            MVal::String(s) => Ok(StataScalar::String(s)),
            MVal::Matrix(_) | MVal::UndefNullmat(_) => {
                Err(SessionError::type_mismatch("type mismatch"))
            }
        }
    } else {
        eval_rewritten_scalar(session, raw)
    }
}

/// Validate parse-time range syntax (`1..`, `..2`, `...`, `1..2..3`, `. .. 1`, `. .. 1.5`,
/// `. .. (1)`, `(1..2)`, `"eq1:"..`) on a Stage-2 scalar-context subscript axis.
fn check_scalar_range_syntax(raw: &str, forbid_dataset_var: bool) -> Result<(), SessionError> {
    let raw = raw.trim();
    if let Some((lhs, rhs)) = split_top_two_dots(raw) {
        let lhs_t = lhs.trim();
        let rhs_t = rhs.trim();
        if lhs_t.is_empty() || rhs_t.is_empty() {
            return Err(SessionError::syntax("invalid syntax"));
        }
        if lhs_t == "." {
            if rhs_t.starts_with('(') {
                return Err(SessionError::runtime(133, "unknown function ..()"));
            }
            let rb = rhs_t.as_bytes();
            let starts_with_missing = (rb.first() == Some(&b'.')
                && !rb
                    .get(1)
                    .copied()
                    .is_some_and(|b| b == b'.' || b.is_ascii_digit() || is_ident_byte(b)))
                || (rb.first() == Some(&b'.')
                    && rb.get(1).is_some_and(u8::is_ascii_lowercase)
                    && !rb.get(2).copied().is_some_and(is_ident_byte));
            let starts_with_dot_frac =
                rb.first() == Some(&b'.') && rb.get(1).is_some_and(u8::is_ascii_digit);
            if !starts_with_missing && !starts_with_dot_frac {
                if forbid_dataset_var {
                    // A sign is a syntax error, but a malformed number (`-1..2`, `-1.5x`) is
                    // reported first.
                    if let Some(end) = rhs_t.strip_prefix(['-', '+']) {
                        let end = end.trim_start();
                        let len = end
                            .bytes()
                            .take_while(|b| *b == b'.' || is_ident_byte(*b))
                            .count();
                        let malformed = end.starts_with(|c: char| c.is_ascii_digit())
                            && end[..len].parse::<f64>().is_err();
                        if !malformed {
                            return Err(SessionError::syntax("invalid syntax"));
                        }
                    }
                    let dig_end = rb.iter().take_while(|b| b.is_ascii_digit()).count();
                    if dig_end > 0
                        && !rb
                            .get(dig_end)
                            .is_some_and(|b| *b == b'.' || is_ident_byte(*b))
                    {
                        return Err(SessionError::syntax("invalid syntax"));
                    }
                    return Err(SessionError::runtime(111, "invalid subscript"));
                }
                return Err(SessionError::syntax("invalid syntax"));
            }
        }
        if let Some((_, rhs2)) = split_top_two_dots(rhs_t) {
            if rhs2.trim().is_empty() || !forbid_dataset_var {
                return Err(SessionError::syntax("invalid syntax"));
            }
            return Err(SessionError::runtime(111, "invalid subscript"));
        }
        return Ok(());
    }
    if has_paren_range_dots(raw) {
        if forbid_dataset_var {
            return Err(SessionError::runtime(111, "invalid subscript"));
        }
        return Err(SessionError::syntax("invalid syntax"));
    }
    Ok(())
}

fn validate_scalar_range_endpoint(
    session: &StataSession,
    ep: &str,
    forbid_dataset_var: bool,
) -> Result<(), SessionError> {
    let ep = ep.trim();
    if ep.is_empty() {
        return Err(SessionError::syntax("invalid syntax"));
    }
    if ep == "." || (ep.len() == 2 && ep.starts_with('.') && ep.as_bytes()[1].is_ascii_lowercase())
    {
        return Ok(());
    }
    if let Some((_, tail)) = split_leading_quoted_literal(ep)
        && tail.trim().is_empty()
    {
        return Ok(());
    }
    let _ = eval_scalar_axis_expr(session, ep, forbid_dataset_var)?;
    Ok(())
}

fn eval_stage2_axis(
    session: &StataSession,
    stripes: &[(String, String)],
    raw: &str,
    forbid_dataset_var: bool,
) -> Result<Stage2Axis, SessionError> {
    let raw = raw.trim();
    check_scalar_range_syntax(raw, forbid_dataset_var)?;
    if let Some((lhs, rhs)) = split_top_two_dots(raw) {
        // Black-box Stata 19.5 evaluates range endpoints right-to-left (`Bn[nosuch..Bn, 1]` ->
        // r(109), `Bn[Bn..nosuch, 1]` -> r(111)).
        validate_scalar_range_endpoint(session, rhs, forbid_dataset_var)?;
        validate_scalar_range_endpoint(session, lhs, forbid_dataset_var)?;
        return Ok(Stage2Axis::Deferred509);
    }
    match eval_scalar_axis_expr(session, raw, forbid_dataset_var) {
        Ok(StataScalar::Float(v)) => Ok(Stage2Axis::Num(v)),
        Ok(StataScalar::Missing(_)) => Ok(Stage2Axis::Missing),
        Ok(StataScalar::String(_)) => Ok(Stage2Axis::Deferred509),
        Err(err) => {
            // Trailing non-expression tokens after a valid non-equation quoted stripe literal
            // (e.g. `Bn["ra" garbage, 1+0]`) fall back to `r(509)` in Stata 19.5.
            if err.rc() == 198
                && let Some((lit, tail)) = split_leading_quoted_literal(raw)
                && !tail.trim().is_empty()
                && !is_eq_slice_spec(lit)
                && stripe_index_exact(stripes, lit).is_some()
            {
                return Ok(Stage2Axis::Deferred509);
            }
            Err(err)
        }
    }
}

/// `A[i,j]` inside a scalar expression (and inside scalar-context `diag0cnt(...)` / `mreldif(...)`).
/// Black-box Stata 19.5 uses a 2-stage flow:
/// - **Stage 1 (literal element fast-path):** checks axis 1 as a plain numeric literal or leading
///   quoted stripe/eq literal (invalid quoted literals raise `r(303)`/`r(111)` immediately). Only
///   when axis 1 is a fast-path literal (`InRange`, `OutOfRange`, or valid `QuotedStripe`) does
///   Stage 1 check axis 2. If BOTH axes resolve in-range (`InRange` or `QuotedStripe`), immediately
///   returns the cell (explaining `Bn["ra".."rb", 1] == 10` and `Bn[1.6, "ca"] == 10`); if both
///   are plain numeric literals with one out of range, returns `.`.
/// - **Stage 2 (full expression path):** reached whenever Stage 1 does not resolve both axes
///   (e.g. `Bn["ra".."rb", 1+0]`, `Bn[99, "ca"..]`, `Bn[1+0, "ca"]`). Evaluates **axis 2 before
///   axis 1** (right-to-left) for range syntax and expression errors; any range or string-valued
///   axis yields `r(509)` once both axes succeed.
fn matrix_element(
    session: &StataSession,
    m: &StataMatrix,
    inner: &str,
) -> Result<MatrixCell, SessionError> {
    matrix_element_inner(session, m, inner, false)
}

/// The value of [`Expr::Call`] for a matrix element: the name of the matrix or its `e(name)` or
/// `r(name)`, then row and column as typed and parsed. A number in their place is the return code
/// for an element that cannot be read: 198, or for a whole matrix 109 or 509.
pub(crate) fn eval_matrix_element(
    session: &StataSession,
    element: &[Expr],
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    let Some((Expr::Coef(name), subscripts)) = element.split_first() else {
        return Err(SessionError::syntax("invalid matrix element"));
    };
    let result = name.strip_suffix(')').and_then(|n| n.split_once('('));
    let matrix = match result {
        Some((store, key)) => {
            returned_results(session, store).and_then(|store| store.get_matrix(key.trim()))
        }
        None => session.matrix(name),
    };
    let not_found = || SessionError::runtime(111, format!("matrix {name} not found"));
    let (row_text, col_text, parsed) = match subscripts {
        [Expr::Str(row), Expr::Str(col), parsed @ ..] => (row, col, parsed),
        [Expr::Num(StataNum::Finite(rc))] => {
            if *rc == 198.0 {
                return Err(SessionError::syntax("invalid matrix subscript"));
            }
            let is_value = result.is_some()
                || resolve_dataset_var_is_string(session, name).is_some()
                || session.scalar(name).is_some();
            return Err(match matrix {
                Some(_) if *rc == 509.0 => matrix_ops_forbidden(),
                Some(_) => SessionError::runtime(109, "type mismatch"),
                None if is_value => SessionError::runtime(101, "weights not allowed"),
                None => not_found(),
            });
        }
        // `M[]`, with the codes for a matrix and for anything else.
        [
            Expr::Num(StataNum::Finite(rc)),
            Expr::Num(StataNum::Finite(no_matrix)),
        ] => {
            return Err(match matrix {
                Some(_) if *rc == 509.0 => matrix_ops_forbidden(),
                Some(_) => SessionError::runtime(109, "type mismatch"),
                None if *no_matrix == 198.0 => SessionError::syntax("no matrix"),
                None => not_found(),
            });
        }
        _ => return Err(SessionError::syntax("invalid matrix element")),
    };
    let matrix = matrix.ok_or_else(|| match result {
        Some(_) => SessionError::syntax(format!("{name} is not a matrix")),
        None => not_found(),
    })?;
    // The subscripts of this observation. Strings stay as they are typed.
    let mut numbers = [None; 2];
    for ((number, text), expr) in numbers.iter_mut().zip([row_text, col_text]).zip(parsed) {
        *number = match expr {
            Expr::Num(value) => Some(*value),
            _ if text.starts_with(['"', '`']) => None,
            _ if row.is_none() && !text.starts_with("scalar(") => None,
            _ => match eval_expr(expr, session, row)? {
                StataValue::Numeric(value) => Some(value),
                _ => None,
            },
        };
    }
    let cell = if let [Some(row), Some(col)] = numbers {
        cell_at(matrix, row, col)
    } else {
        let mut typed = [row_text.clone(), col_text.clone()];
        for ((text, number), expr) in typed.iter_mut().zip(numbers).zip(parsed) {
            // `use ... if` has replaced `_n` and `sum()` by a number.
            let has_name = text.contains(|c: char| c.is_alphabetic() || c == '_');
            match number {
                _ if matches!(expr, Expr::Num(_)) && !has_name => {}
                Some(StataNum::Finite(v)) => *text = literal(v),
                Some(StataNum::Missing(_)) => *text = ".".to_string(),
                None => {}
            }
        }
        matrix_element(session, matrix, &typed.join(","))?
    };
    Ok(StataValue::Numeric(match cell {
        MatrixCell::Finite(v) => StataNum::Finite(v),
        MatrixCell::Missing(code) => StataNum::Missing(code),
    }))
}

/// The cell in row `row` and column `col`, which lose their fraction; `.` outside the matrix.
fn cell_at(m: &StataMatrix, row: StataNum, col: StataNum) -> MatrixCell {
    if let (StataNum::Finite(row), StataNum::Finite(col)) = (row, col) {
        let (row, col) = (row.trunc(), col.trunc());
        if row >= 1.0 && row <= m.rows as f64 && col >= 1.0 && col <= m.cols as f64 {
            return m.values[(row as usize - 1) * m.cols + (col as usize - 1)];
        }
    }
    MatrixCell::Missing(crate::session::StataMissing::Dot)
}

fn matrix_element_inner(
    session: &StataSession,
    m: &StataMatrix,
    inner: &str,
    forbid_dataset_var: bool,
) -> Result<MatrixCell, SessionError> {
    let parts = split_top_commas(&normalize_operands(inner, true)?);
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(SessionError::syntax("invalid matrix subscript"));
    }
    let fast_row = parse_fast_path_axis(&m.row_stripes, &parts[0])?;
    if !matches!(fast_row, FastSubAxis::NotFast) {
        let fast_col = parse_fast_path_axis(&m.col_stripes, &parts[1])?;
        match (fast_row, fast_col) {
            (
                FastSubAxis::InRange(r) | FastSubAxis::QuotedStripe(r),
                FastSubAxis::InRange(c) | FastSubAxis::QuotedStripe(c),
            ) => return Ok(m.values[r * m.cols + c]),
            (FastSubAxis::OutOfRange, FastSubAxis::InRange(_) | FastSubAxis::OutOfRange)
            | (FastSubAxis::InRange(_), FastSubAxis::OutOfRange) => {
                return Ok(MatrixCell::Missing(crate::session::StataMissing::Dot));
            }
            _ => {}
        }
    }
    let col = eval_stage2_axis(session, &m.col_stripes, &parts[1], forbid_dataset_var)?;
    let row = eval_stage2_axis(session, &m.row_stripes, &parts[0], forbid_dataset_var)?;
    match (row, col) {
        (Stage2Axis::Deferred509, _) | (_, Stage2Axis::Deferred509) => Err(matrix_ops_forbidden()),
        (Stage2Axis::Num(row), Stage2Axis::Num(col)) => {
            Ok(cell_at(m, StataNum::Finite(row), StataNum::Finite(col)))
        }
        _ => Ok(MatrixCell::Missing(crate::session::StataMissing::Dot)),
    }
}

/// The results that `e(name)`, `r(name)` and, for what the running r-class program is going to
/// return, `return(name)` read. Only expressions know the last one (black-box Stata 19.5:
/// `matrix list return(M)` and `matrix score y = return(M)` are r(111)).
fn returned_results<'a>(
    session: &'a StataSession,
    namespace: &str,
) -> Option<&'a crate::session::ReturnStore> {
    match namespace {
        "e" => Some(session.e_returns()),
        "r" => Some(session.r_returns()),
        "return" => session.pending_r_returns(),
        _ => None,
    }
}

fn lookup_matrix_by_name<'a>(
    session: &'a StataSession,
    raw: &str,
) -> Result<&'a StataMatrix, SessionError> {
    find_matrix(session, raw, &["e", "r", "return"])
}

/// The matrix that a command names: `M`, `e(M)` or `r(M)`.
fn command_matrix<'a>(
    session: &'a StataSession,
    raw: &str,
) -> Result<&'a StataMatrix, SessionError> {
    find_matrix(session, raw, &["e", "r"])
}

fn find_matrix<'a>(
    session: &'a StataSession,
    raw: &str,
    namespaces: &[&str],
) -> Result<&'a StataMatrix, SessionError> {
    let raw = raw.trim();
    for ns in namespaces {
        let inner = raw.strip_prefix(ns).and_then(|r| r.strip_prefix('('));
        if let Some(inner) = inner.and_then(|r| r.strip_suffix(')')) {
            return returned_results(session, ns)
                .and_then(|store| store.get_matrix(inner.trim()))
                .ok_or_else(|| SessionError::runtime(111, format!("matrix {raw} not found")));
        }
    }
    session
        .matrix(raw)
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {raw} not found")))
}

/// Check for an invalid trailing transpose quote `'` on a scalar matrix function's argument
/// (black-box Stata 19.5):
/// - Unwraps balanced outer parens first (`(Bn')` -> `Bn'`, `((Bn)')` -> `(Bn)'`, `(e(b)')` -> `e(b)'`)
/// - Strips all trailing `'` (`(Bn)''` -> `(Bn)` -> `r(133)`)
/// - `e(b)'` / `r(table)'` -> `r(198)`
/// - `(...)''` (`(Bn)'`, `(e(b))'`, `(Bn[1,1..2])'`) -> `r(133)`
/// - `[...]'` (`Bn[1,1]'`, `Bn[1,1..2]'`) -> `r(111)` across ALL scalar matrix functions
/// - `Bn'` / `nosuch'` / `1'` -> `r(198)` for `el`/`rownumb`/`colnumb`, `r(111)` for 1-arg/mreldif.
fn check_scalar_transpose_quote_err(raw: &str, is_el_or_numb: bool) -> Option<SessionError> {
    let t = strip_balanced_parens(raw);
    if !t.ends_with('\'') || t.ends_with("\"'") {
        return None;
    }
    let before = t.trim_end_matches('\'').trim_end();
    if before.ends_with(')') {
        if (before.starts_with("e(") || before.starts_with("r("))
            && matching_close(before.as_bytes(), 1, b'(', b')') == Some(before.len() - 1)
        {
            return Some(SessionError::syntax("invalid syntax"));
        }
        return Some(SessionError::runtime(133, "unknown function ()"));
    }
    if before.ends_with(']') {
        return Some(SessionError::runtime(111, format!("matrix {t} not found")));
    }
    if is_el_or_numb {
        return Some(SessionError::syntax("invalid syntax"));
    }
    Some(SessionError::runtime(111, format!("matrix {t} not found")))
}

/// Resolve a dataset variable by exact name or unique prefix abbreviation when `varabbrev` is on,
/// returning `Some(is_string)`. Returns `None` when no variable matches or the abbreviation is
/// ambiguous (so an exact-named matrix still wins).
pub(crate) fn resolve_dataset_var_is_string(session: &StataSession, word: &str) -> Option<bool> {
    let ds = session.dataset();
    if let Some(v) = ds.variable(word) {
        return Some(v.storage_type().is_string());
    }
    if crate::commands::varabbrev_enabled() {
        let mut found: Option<bool> = None;
        for v in ds.variables() {
            if v.name.starts_with(word) {
                if found.is_some() {
                    return None;
                }
                found = Some(v.storage_type().is_string());
            }
        }
        return found;
    }
    None
}

/// True when `s` contains an unquoted non-function identifier that resolves to a dataset variable
/// (exact or unique abbreviation when `varabbrev` is on, ignoring `e()`/`r()`/`c()`/`s()`/`scalar()`).
fn expr_mentions_dataset_var(session: &StataSession, s: &str) -> bool {
    if session.dataset().variables().is_empty() {
        return false;
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let prev_is_dot = i > 0 && bytes[i - 1] == b'.';
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let word = &s[start..i];
            if prev_is_dot {
                continue;
            }
            let after = s[i..].trim_start();
            if after.starts_with('(') {
                if matches!(
                    word,
                    "e" | "r" | "return" | "s" | "c" | "scalar" | "has_eprop"
                ) && let Some(open) = s[i..].find('(').map(|off| i + off)
                    && let Some(close) = matching_close(bytes, open, b'(', b')')
                {
                    i = close + 1;
                }
                continue;
            }
            if matches!(word, "_pi" | "_rc" | "_cons" | "_n" | "_N") {
                continue;
            }
            if resolve_dataset_var_is_string(session, word).is_some() {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

fn matrix_scalar_function(
    session: &StataSession,
    func: &str,
    args: &[String],
    is_scalar_cmd: bool,
) -> Result<Option<MatrixCell>, SessionError> {
    let need = |n: usize| -> Result<(), SessionError> {
        if args.len() == n {
            Ok(())
        } else {
            Err(SessionError::syntax(format!(
                "{func}() expects {n} argument(s)"
            )))
        }
    };
    if func == "diag0cnt" {
        if args.len() != 1 || args[0].is_empty() {
            return Err(SessionError::syntax("diag0cnt() expects 1 argument(s)"));
        }
        let val = eval_scalar_matrix_arg(session, &args[0], "diag0cnt")?;
        let cell = match val {
            MVal::Matrix(m) => to_cell(mat_diag0cnt(&m)),
            MVal::String(s) => match session.matrix(&s) {
                Some(m) => to_cell(mat_diag0cnt(m)),
                None => MatrixCell::Missing(StataMissing::Dot),
            },
            _ => return Err(SessionError::type_mismatch("type mismatch")),
        };
        return Ok(Some(cell));
    }
    if func == "mreldif" {
        // Black-box Stata 19.5: the arguments are evaluated right to left before their number
        // and types are checked (`mreldif(Bn + Bn, nosuch)` and `mreldif(, nosuch)` -> r(111),
        // `mreldif(nosuch, I(2))` -> r(133), `mreldif(I(2), Bn + Bn)` -> r(509)).
        let arity = || SessionError::syntax("mreldif() expects 2 argument(s)");
        let vals = args
            .iter()
            .rev()
            .map(|a| {
                if a.is_empty() {
                    return Err(arity());
                }
                eval_scalar_matrix_arg(session, a, "mreldif")
            })
            .collect::<Result<Vec<_>, _>>()?;
        match vals.as_slice() {
            [MVal::Matrix(b), MVal::Matrix(a)] => {
                return Ok(Some(to_cell(mat_mreldif(a, b))));
            }
            [_, _] => return Err(SessionError::type_mismatch("type mismatch")),
            _ => return Err(arity()),
        }
    }
    if matches!(func, "el" | "rownumb" | "colnumb") {
        let expected = if func == "el" { 3 } else { 2 };
        need(expected)?;
        if args.iter().any(|a| a.is_empty()) {
            return Err(SessionError::syntax(format!(
                "{func}() expects {expected} argument(s)"
            )));
        }
        let first = args[0].trim();
        if let Some(err) = check_scalar_transpose_quote_err(first, true) {
            return Err(err);
        }
        let first_inner = strip_balanced_parens(first);
        // Black-box Stata 19.5: unlike 1-arg `rowsof`/`colsof`/`trace`/`det`/`diag0cnt`,
        // `el()`/`rownumb()`/`colnumb()` let dataset variables (exact OR unique abbreviation when
        // `varabbrev` is on) shadow matrices: numeric vars raise `r(109)`, and string vars read
        // their string value (obs 1 in scalar commands; delegated to `expr_ext.rs` for row-wise
        // commands like `generate`/`replace` when no matrix shares the name).
        let var_is_str = resolve_dataset_var_is_string(session, first_inner);
        if let Some(is_str) = var_is_str {
            if !is_str {
                for a in &args[1..] {
                    let _ = eval_rewritten_scalar(session, a)?;
                }
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            if !is_scalar_cmd && session.matrix(first_inner).is_none() {
                return Ok(None);
            }
        } else if !is_scalar_cmd && expr_mentions_dataset_var(session, first) {
            return Ok(None);
        }
        let (mat_opt, arg0_type_err) = if var_is_str.is_none()
            && let Ok(m) = lookup_matrix_by_name(session, first_inner)
        {
            (Some(m), false)
        } else {
            match eval_rewritten_scalar(session, first)? {
                StataScalar::String(s) => (session.matrix(&s), false),
                StataScalar::Float(_) | StataScalar::Missing(_) => (None, true),
            }
        };
        if func == "el" {
            let r = eval_rewritten_scalar(session, &args[1])?;
            let c = eval_rewritten_scalar(session, &args[2])?;
            if arg0_type_err {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            return match (r, c) {
                (StataScalar::String(_), _) | (_, StataScalar::String(_)) => {
                    Err(SessionError::type_mismatch("type mismatch"))
                }
                (StataScalar::Float(r), StataScalar::Float(c)) => {
                    let Some(m) = mat_opt else {
                        return Ok(Some(MatrixCell::Missing(StataMissing::Dot)));
                    };
                    let (r, c) = (r.trunc() as i64, c.trunc() as i64);
                    if r < 1 || c < 1 || r as usize > m.rows || c as usize > m.cols {
                        Ok(Some(MatrixCell::Missing(StataMissing::Dot)))
                    } else {
                        Ok(Some(m.values[(r as usize - 1) * m.cols + c as usize - 1]))
                    }
                }
                _ => Ok(Some(MatrixCell::Missing(StataMissing::Dot))),
            };
        }
        let name = match eval_rewritten_scalar(session, &args[1])? {
            StataScalar::String(s) => s,
            _ => return Err(SessionError::type_mismatch("type mismatch")),
        };
        if arg0_type_err {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
        let Some(m) = mat_opt else {
            return Ok(Some(MatrixCell::Missing(StataMissing::Dot)));
        };
        let stripes = if func == "rownumb" {
            &m.row_stripes
        } else {
            &m.col_stripes
        };
        return Ok(Some(to_cell(
            stripe_index_colnumb(stripes, &name).map_or(f64::NAN, |i| (i + 1) as f64),
        )));
    }
    // Only rewrite when the first argument names a matrix (a variable of the same name keeps
    // its ordinary-expression meaning).
    let Some(first) = args.first() else {
        return Ok(None);
    };
    let m = match lookup_matrix_by_name(session, first) {
        Ok(m) => m,
        Err(_) => {
            // Black-box Stata 19.5: scalar matrix functions (`colsof()`, `rowsof()`, `trace()`, ...)
            // accept a bare matrix name or parenthesized matrix name (`colsof((M))`), NOT computed
            // matrix operators (`colsof((A+A))` -> r(509)), scalar literals (`colsof((999))` ->
            // r(109)), or transpose expressions (`colsof(A')` -> r(111), `colsof((A)')` -> r(133),
            // `colsof(e(b)')` -> r(198)).
            let trimmed = first.trim();
            if session.dataset().variable(trimmed).is_some() {
                return Ok(None);
            }
            if let Some(err) = check_scalar_transpose_quote_err(trimmed, false) {
                return Err(err);
            }
            let inner = strip_balanced_parens(trimmed);
            let had_parens = inner.len() < trimmed.len();
            if had_parens && let Ok(m) = lookup_matrix_by_name(session, inner) {
                m
            } else {
                // Delegate computed / string-expression arguments cleanly to `eval_scalar_expr`
                // (`expr_ext.rs` handles string matrix names, `r(509)` on matrix operators, and
                // `r(109)` on scalar literals).
                return Ok(None);
            }
        }
    };
    let n = m.rows;
    let cell = match func {
        "rowsof" => to_cell(m.rows as f64),
        "colsof" => to_cell(m.cols as f64),
        "trace" => {
            if m.rows != m.cols {
                MatrixCell::Missing(StataMissing::Dot)
            } else {
                to_cell((0..n).map(|i| cell_value(&m.values[i * n + i])).sum())
            }
        }
        "det" => {
            if m.rows != m.cols {
                MatrixCell::Missing(StataMissing::Dot)
            } else {
                to_cell(determinant(&mat_vals(m), n))
            }
        }
        "issymmetric" => to_cell(mat_issymmetric(m)),
        "matmissing" => to_cell(mat_has_missing(m)),
        _ => return Ok(None),
    };
    Ok(Some(cell))
}

/// Split a factor-level stripe piece like `0bno.low_conf`, `0bn.b`, or `1.b` into
/// `(level_digits, flags, varname)`. Plain `0b.a` has `flags == "b"` (never stripped).
fn split_factor_stripe_piece(piece: &str) -> Option<(&str, &str, &str)> {
    let (prefix, var) = piece.split_once('.')?;
    if prefix.is_empty() || var.is_empty() {
        return None;
    }
    let bytes = prefix.as_bytes();
    let mut i = usize::from(bytes.first() == Some(&b'-'));
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    if prefix[i..].starts_with("vs") {
        let mut j = i + 2 + usize::from(bytes.get(i + 2) == Some(&b'-'));
        let vs_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j == vs_start {
            return None;
        }
        i = j;
    }
    let digits = &prefix[..i];
    let flags = &prefix[i..];
    if matches!(flags, "" | "b" | "bn" | "o" | "bo" | "ob" | "bno" | "obn") {
        Some((digits, flags, var))
    } else {
        None
    }
}

/// Black-box Stata 19.5 matrix-slice stripe normalization (`M[r1..r2, c1..c2]`):
/// for every factor variable that carried `bn` in the pre-slice matrix, if `>= 2` distinct
/// levels of that factor appear in the slice, the FIRST appearing level in the slice receives
/// `bn` (and other levels of that variable drop `bn`); if `< 2` distinct levels appear, `bn` is
/// stripped completely (`0bno.b` -> `0o.b`, `0bn.b` -> `0.b`). Plain `0b.a` is preserved.
fn normalize_sliced_bn_stripes(
    stripes: &mut [(String, String)],
    pre_slice_stripes: &[(String, String)],
) {
    let mut pre_bn_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (_, name) in pre_slice_stripes {
        if !name.contains("bn") {
            continue;
        }
        for piece in name.split('#') {
            if let Some((_, flags, var)) = split_factor_stripe_piece(piece)
                && flags.contains("bn")
            {
                pre_bn_vars.insert(var.to_string());
            }
        }
    }
    if pre_bn_vars.is_empty() {
        return;
    }
    let mut levels_by_var: HashMap<String, Vec<String>> = HashMap::new();
    for (_, name) in stripes.iter() {
        for piece in name.split('#') {
            if let Some((digits, _, var)) = split_factor_stripe_piece(piece)
                && pre_bn_vars.contains(var)
            {
                let lvls = levels_by_var.entry(var.to_string()).or_default();
                if !lvls.iter().any(|d| d == digits) {
                    lvls.push(digits.to_string());
                }
            }
        }
    }
    for (_, name) in stripes.iter_mut() {
        let rewritten: Vec<String> = name
            .split('#')
            .map(|piece| {
                if let Some((digits, flags, var)) = split_factor_stripe_piece(piece)
                    && let Some(lvls) = levels_by_var.get(var)
                {
                    let base_flags = flags.replace("bn", "");
                    if lvls.len() >= 2 && lvls[0] == digits {
                        format!("{digits}bn{base_flags}.{var}")
                    } else {
                        format!("{digits}{base_flags}.{var}")
                    }
                } else {
                    piece.to_string()
                }
            })
            .collect();
        *name = rewritten.join("#");
    }
}

// =============================================================================================
// Matrix expression evaluator
// =============================================================================================

#[derive(Debug, Clone, PartialEq)]
enum MTok {
    Num(f64),
    /// An extended missing-value literal (`.a` ... `.z`).
    Miss(StataMissing),
    Ident(String),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Backslash,
    Plus,
    Minus,
    Star,
    Slash,
    Hash,
    Quote,
    DotDot,
    /// A scalar-expression operator character (`=`, `^`, `<`, `>`, `!`, `~`, `&`, `|`). It is
    /// only valid inside a function call evaluated as a scalar expression (`cond(a==b, x, y)`,
    /// `(x/invttail(df, p))^2`); anywhere else the matrix parser rejects it.
    Op(char),
}

#[derive(Debug, Clone)]
struct SpannedTok {
    tok: MTok,
    start: usize,
    end: usize,
}

fn unbalanced() -> SessionError {
    SessionError::runtime(132, "too many or too few '(', '[', or quotes")
}

/// Byte offset just past the string literal that opens at `start` (`"..."` or a nested
/// `` `"..."' ``), or `None` when no literal opens there.
fn string_literal_end(bytes: &[u8], start: usize) -> Option<Result<usize, SessionError>> {
    if bytes[start] == b'"' {
        let close = bytes[start + 1..].iter().position(|&b| b == b'"');
        return Some(close.map(|len| start + len + 2).ok_or_else(unbalanced));
    }
    if !bytes[start..].starts_with(b"`\"") {
        return None;
    }
    let mut depth = 0usize;
    let mut i = start;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            depth += 1;
            i += 2;
        } else if bytes[i..].starts_with(b"\"'") {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return Some(Ok(i));
            }
        } else {
            i += 1;
        }
    }
    Some(Err(unbalanced()))
}

/// End of the ignored text that follows a string literal ending at `from` (black-box Stata 19.5):
/// a string operand swallows everything up to the next operator, `,`, `\`, `..`, or closing
/// bracket, including whole `(...)`/`[...]` groups and further string literals. Returns `from`
/// when an operator follows directly. A plain literal may close with `"'`; any other `'` that
/// ends the text transposes the string (`r(109)`), so it is left in place.
fn string_operand_tail_end(
    bytes: &[u8],
    from: usize,
    plain_literal: bool,
) -> Result<usize, SessionError> {
    let mut tail = from;
    let mut i = from;
    let mut after_plain_literal = plain_literal;
    let mut transpose = None;
    while let Some(&b) = bytes.get(i) {
        let next = bytes[i + 1..]
            .iter()
            .copied()
            .find(|b| !b.is_ascii_whitespace());
        match b {
            b',' | b')' | b']' | b'+' | b'-' | b'*' | b'/' | b'^' | b'&' | b'|' | b'<' | b'>'
            | b'#' | b'\\' | b':' => break,
            b'=' | b'!' | b'~' if next == Some(b'=') => break,
            b'.' if next == Some(b'.') => break,
            b'(' | b'[' => i = bracket_group_end(bytes, i)?,
            _ if b.is_ascii_whitespace() => {
                i += 1;
                continue;
            }
            _ => {
                transpose = (b == b'\'' && !after_plain_literal).then_some(i);
                after_plain_literal = b == b'"';
                i = match string_literal_end(bytes, i) {
                    Some(end) => end?,
                    None => i + 1,
                };
                tail = i;
                continue;
            }
        }
        transpose = None;
        after_plain_literal = false;
        tail = i;
    }
    Ok(transpose.unwrap_or(tail))
}

/// End of the `(...)` / `[...]` group that opens at `open`; `r(132)` when its brackets cross or
/// never close.
fn bracket_group_end(bytes: &[u8], open: usize) -> Result<usize, SessionError> {
    let mut closers: Vec<u8> = Vec::new();
    let mut i = open;
    while let Some(&b) = bytes.get(i) {
        if let Some(end) = string_literal_end(bytes, i) {
            i = end?;
            continue;
        }
        i += 1;
        match b {
            b'(' => closers.push(b')'),
            b'[' => closers.push(b']'),
            b')' | b']' => {
                if closers.pop() != Some(b) {
                    return Err(unbalanced());
                }
                if closers.is_empty() {
                    return Ok(i);
                }
            }
            _ => {}
        }
    }
    Err(unbalanced())
}

/// Apply Stata 19.5's lexical rules for matrix-expression operands (black-box verified) before
/// tokenizing:
/// - Blanks inside any `(...)` / `[...]` nesting vanish, so split operands join: `B[1 2,3]` is
///   `B[12,3]`, `(1 . 5)` is `1.5`, and `(sc 1)` names `sc1`. At the top level (`nested == false`)
///   a blank still separates operands (`1 2` is `r(198)`).
/// - A string literal ends its operand: `M["row" 1, "col"]` and `strlen("ab" (1,2))` ignore the
///   text after the closing quote (see [`string_operand_tail_end`]).
/// - Unbalanced parentheses, brackets, or quotes raise `r(132)`.
fn normalize_operands(text: &str, nested: bool) -> Result<Cow<'_, str>, SessionError> {
    let bytes = text.as_bytes();
    let mut out = String::new();
    let mut kept = 0usize;
    let mut closers: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let dropped_to = if b.is_ascii_whitespace() {
            let end = bytes[i..]
                .iter()
                .position(|b| !b.is_ascii_whitespace())
                .map_or(bytes.len(), |len| i + len);
            if !nested && closers.is_empty() {
                i = end;
                continue;
            }
            end
        } else if let Some(end) = string_literal_end(bytes, i) {
            i = end?;
            string_operand_tail_end(bytes, i, b == b'"')?
        } else {
            match b {
                b'(' => closers.push(b')'),
                b'[' => closers.push(b']'),
                b')' | b']' if closers.pop() != Some(b) => return Err(unbalanced()),
                _ => {}
            }
            i += 1;
            continue;
        };
        if dropped_to > i {
            out.push_str(&text[kept..i]);
            kept = dropped_to;
            i = dropped_to;
        }
    }
    if !closers.is_empty() {
        return Err(unbalanced());
    }
    if kept == 0 {
        return Ok(Cow::Borrowed(text));
    }
    out.push_str(&text[kept..]);
    Ok(Cow::Owned(out))
}

fn mtokenize(text: &str) -> Result<Vec<SpannedTok>, SessionError> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let start = i;
        let tok = match b {
            b' ' | b'\t' | b'\n' | b'\r' => {
                i += 1;
                continue;
            }
            b'(' => MTok::LParen,
            b')' => MTok::RParen,
            b'[' => MTok::LBracket,
            b']' => MTok::RBracket,
            b',' => MTok::Comma,
            b'\\' => MTok::Backslash,
            b'+' => MTok::Plus,
            b'-' => MTok::Minus,
            b'*' => MTok::Star,
            b'/' => MTok::Slash,
            b'#' => MTok::Hash,
            b'\'' => MTok::Quote,
            b'=' | b'^' | b'<' | b'>' | b'!' | b'~' | b'&' | b'|' | b':' | b'@' => {
                MTok::Op(b as char)
            }
            b'`' if bytes.get(i + 1) == Some(&b'"') => {
                let mut depth = 1usize;
                let mut j = i + 2;
                let content_start = j;
                let mut content_end = bytes.len();
                while j < bytes.len() {
                    if bytes[j] == b'`' && bytes.get(j + 1) == Some(&b'"') {
                        depth += 1;
                        j += 2;
                    } else if bytes[j] == b'"' && bytes.get(j + 1) == Some(&b'\'') {
                        depth -= 1;
                        if depth == 0 {
                            content_end = j;
                            j += 2;
                            break;
                        }
                        j += 2;
                    } else {
                        j += 1;
                    }
                }
                if depth != 0 {
                    return Err(SessionError::syntax(
                        "unterminated compound string in matrix expression",
                    ));
                }
                let s = text[content_start..content_end].to_string();
                i = j;
                out.push(SpannedTok {
                    tok: MTok::Str(s),
                    start,
                    end: i,
                });
                continue;
            }
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += 1;
                }
                let s = text[i + 1..j.min(bytes.len())].to_string();
                i = (j + 1).min(bytes.len());
                out.push(SpannedTok {
                    tok: MTok::Str(s),
                    start,
                    end: i,
                });
                continue;
            }
            b'.' if bytes[i..].starts_with(b"...")
                && !matches!(
                    out.last().map(|t| &t.tok),
                    Some(
                        MTok::Num(_)
                            | MTok::Miss(_)
                            | MTok::Str(_)
                            | MTok::Ident(_)
                            | MTok::RParen
                            | MTok::RBracket
                            | MTok::Quote
                            | MTok::DotDot
                    )
                ) =>
            {
                // Black-box Stata 19.5: lexes `..` (2 dots) rather than a 3-dot token; leading
                // `...` (no preceding operand) starts with bare missing `.` followed by `..`,
                // so `...` -> `. ..` (r(198)), `....` -> `. .. .` (full axis), `.....` ->
                // `. .. ..` (r(111)), and infix `1...6` -> `1 .. .6`.
                i += 1;
                out.push(SpannedTok {
                    tok: MTok::Num(f64::NAN),
                    start,
                    end: i,
                });
                continue;
            }
            b'.' if bytes[i..].starts_with(b"..") => {
                i += 2;
                out.push(SpannedTok {
                    tok: MTok::DotDot,
                    start,
                    end: i,
                });
                continue;
            }
            b'.' if bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase)
                && !bytes.get(i + 2).copied().is_some_and(is_ident_byte) =>
            {
                let tag = &text[i..i + 2];
                let code = StataMissing::parse_tag(tag).ok_or_else(|| {
                    SessionError::syntax(format!(
                        "invalid missing value `{tag}` in matrix expression"
                    ))
                })?;
                i += 2;
                out.push(SpannedTok {
                    tok: MTok::Miss(code),
                    start,
                    end: i,
                });
                continue;
            }
            b'0'..=b'9' | b'.' => {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'.' && !bytes[j..].starts_with(b"..") {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                let has_digits = j > i + usize::from(bytes[i] == b'.');
                if has_digits && j < bytes.len() && matches!(bytes[j], b'e' | b'E') {
                    let mut k = j + 1;
                    if k < bytes.len() && matches!(bytes[k], b'+' | b'-') {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k].is_ascii_digit() {
                        while k < bytes.len() && bytes[k].is_ascii_digit() {
                            k += 1;
                        }
                        j = k;
                    }
                }
                let slice = &text[i..j];
                let v = if slice == "." {
                    f64::NAN
                } else {
                    slice.parse::<f64>().map_err(|_| {
                        SessionError::syntax(format!(
                            "invalid number `{slice}` in matrix expression"
                        ))
                    })?
                };
                i = j.max(i + 1);
                out.push(SpannedTok {
                    tok: MTok::Num(v),
                    start,
                    end: i,
                });
                continue;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let mut j = i;
                while j < bytes.len() && is_ident_byte(bytes[j]) {
                    j += 1;
                }
                let s = text[i..j].to_string();
                i = j;
                out.push(SpannedTok {
                    tok: MTok::Ident(s),
                    start,
                    end: i,
                });
                continue;
            }
            _ => {
                // `i` is always at a character boundary (every token above is ASCII).
                let ch = text[i..]
                    .chars()
                    .next()
                    .unwrap_or(char::REPLACEMENT_CHARACTER);
                return Err(SessionError::syntax(format!(
                    "unexpected character `{ch}` in matrix expression"
                )));
            }
        };
        i += 1;
        out.push(SpannedTok { tok, start, end: i });
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum MVal<'a> {
    Scalar(MatrixCell),
    /// A matrix in memory or in stored results is borrowed.
    Matrix(Cow<'a, StataMatrix>),
    String(String),
    UndefNullmat(String),
}

impl<'a> MVal<'a> {
    fn computed(m: StataMatrix) -> Self {
        Self::Matrix(Cow::Owned(m))
    }

    fn into_matrix(self) -> Result<Cow<'a, StataMatrix>, SessionError> {
        match self {
            Self::Scalar(c) => Ok(Cow::Owned(mat_literal_cell(c))),
            Self::Matrix(m) => Ok(m),
            Self::String(_) => Err(SessionError::type_mismatch("type mismatch")),
            Self::UndefNullmat(name) => Err(SessionError::runtime(
                111,
                format!("matrix {name} not found"),
            )),
        }
    }

    fn require_scalar(self) -> Result<MatrixCell, SessionError> {
        match self {
            Self::Scalar(c) => Ok(c),
            Self::Matrix(_) | Self::String(_) | Self::UndefNullmat(_) => {
                Err(SessionError::type_mismatch("type mismatch"))
            }
        }
    }

    fn require_matrix_allow_empty(self) -> Result<Cow<'a, StataMatrix>, SessionError> {
        match self {
            Self::Matrix(m) => Ok(m),
            Self::UndefNullmat(name) => Err(SessionError::runtime(
                111,
                format!("matrix {name} not found"),
            )),
            Self::Scalar(_) | Self::String(_) => Err(SessionError::type_mismatch("type mismatch")),
        }
    }

    fn require_matrix(self) -> Result<Cow<'a, StataMatrix>, SessionError> {
        let m = self.require_matrix_allow_empty()?;
        if m.rows == 0 || m.cols == 0 {
            return Err(SessionError::runtime(111, "matrix not found"));
        }
        Ok(m)
    }
}

/// Format an arbitrary Rust `&str` as a valid Stata string expression literal.
fn stata_string_literal(s: &str) -> String {
    if !s.contains('"') {
        format!("\"{s}\"")
    } else if !s.contains("`\"") && !s.contains("\"'") && !s.ends_with('`') {
        format!("`\"{s}\"'")
    } else {
        let parts: Vec<String> = s.split('"').map(|p| format!("\"{p}\"")).collect();
        format!("({})", parts.join("+char(34)+"))
    }
}

struct MParser<'a, 't> {
    session: &'a StataSession,
    /// What `return(name)` reads.
    returns: Option<&'a crate::session::ReturnStore>,
    text: &'t str,
    toks: Vec<SpannedTok>,
    pos: usize,
    forbid_dataset_var: bool,
    forbid_matrix_ops: bool,
}

impl<'a> MParser<'a, '_> {
    fn peek(&self) -> Option<&MTok> {
        self.toks.get(self.pos).map(|t| &t.tok)
    }

    fn peek_at(&self, offset: usize) -> Option<&MTok> {
        self.toks.get(self.pos + offset).map(|t| &t.tok)
    }

    fn next(&mut self) -> Option<MTok> {
        let t = self.toks.get(self.pos).map(|t| t.tok.clone());
        self.pos += 1;
        t
    }

    fn expect(&mut self, tok: &MTok) -> Result<(), SessionError> {
        if self.peek() == Some(tok) {
            self.pos += 1;
            Ok(())
        } else {
            let found = self
                .toks
                .get(self.pos)
                .map_or("end of expression", |t| &self.text[t.start..t.end]);
            Err(SessionError::syntax(format!(
                "matrix expression: expected {tok:?}, found {found}"
            )))
        }
    }

    /// The next token is `tok` and touches the previous one. Calls and subscripts require this
    /// (black-box Stata 19.5: top-level `A [1,1]` is `r(198)` and `I (2)` is `r(111)`; inside
    /// brackets [`normalize_operands`] has already removed the blank).
    fn at_adjacent(&self, tok: &MTok) -> bool {
        self.pos > 0
            && self
                .toks
                .get(self.pos)
                .is_some_and(|t| t.tok == *tok && t.start == self.toks[self.pos - 1].end)
    }

    /// Consume the `[]` of `A[]` / `e(b)[]`, which selects the whole matrix (black-box Stata
    /// 19.5).
    fn eat_empty_subscript(&mut self) -> bool {
        let found = self.at_adjacent(&MTok::LBracket) && self.peek_at(1) == Some(&MTok::RBracket);
        if found {
            self.pos += 2;
        }
        found
    }

    /// Black-box Stata 19.5: an operand glued to the operand that starts at `start_tok`
    /// (`(A)[1,1]`, `A[1,1]2`, `A'A`, `e(b)1`) is `r(303)` after a `[...]` group, `r(198)` after
    /// `e()`/`r()`/`get()`/`nullmat()`/`_b[]`, `r(133)` after or before parentheses, and
    /// `r(111)` otherwise.
    fn reject_glued_operand(&self, start_tok: usize) -> Result<(), SessionError> {
        let glued = self.toks.get(self.pos).is_some_and(|t| {
            t.start == self.toks[self.pos - 1].end
                && matches!(
                    t.tok,
                    MTok::Num(_)
                        | MTok::Miss(_)
                        | MTok::Ident(_)
                        | MTok::Str(_)
                        | MTok::LParen
                        | MTok::LBracket
                )
        });
        if !glued {
            return Ok(());
        }
        let last = self.toks[start_tok..self.pos]
            .iter()
            .rev()
            .map(|t| &t.tok)
            .find(|t| **t != MTok::Quote);
        Err(match &self.toks[start_tok].tok {
            MTok::LBracket => SessionError::runtime(303, "equation not found"),
            MTok::Ident(name)
                if matches!(name.as_str(), "_b" | "_se" | "_coef")
                    || matches!(name.as_str(), "e" | "r" | "get" | "nullmat")
                        && self.toks[start_tok + 1].tok == MTok::LParen =>
            {
                SessionError::syntax("invalid syntax")
            }
            _ if last == Some(&MTok::RParen)
                || last != Some(&MTok::RBracket)
                    && (self.peek() == Some(&MTok::LParen)
                        || self.peek_at(1) == Some(&MTok::LParen)) =>
            {
                SessionError::runtime(133, "unknown function ()")
            }
            _ => SessionError::runtime(111, "matrix not found"),
        })
    }

    fn join_vals(
        a: MVal<'a>,
        b: MVal<'a>,
        join_fn: fn(&StataMatrix, &StataMatrix) -> Result<StataMatrix, SessionError>,
    ) -> Result<MVal<'a>, SessionError> {
        match (a, b) {
            (MVal::UndefNullmat(_), MVal::String(_)) | (MVal::String(_), MVal::UndefNullmat(_)) => {
                Err(SessionError::type_mismatch("type mismatch"))
            }
            (MVal::UndefNullmat(name), MVal::Matrix(m))
            | (MVal::Matrix(m), MVal::UndefNullmat(name))
                if m.rows == 0 && m.cols == 0 =>
            {
                Err(SessionError::runtime(
                    111,
                    format!("matrix {name} not found"),
                ))
            }
            (MVal::UndefNullmat(_), other @ (MVal::Scalar(_) | MVal::Matrix(_)))
            | (other @ (MVal::Scalar(_) | MVal::Matrix(_)), MVal::UndefNullmat(_)) => {
                Ok(MVal::Matrix(other.into_matrix()?))
            }
            (MVal::UndefNullmat(name), MVal::UndefNullmat(_)) => Err(SessionError::runtime(
                111,
                format!("matrix {name} not found"),
            )),
            (lhs, rhs) => {
                let (a, b) = (lhs.into_matrix()?, rhs.into_matrix()?);
                Ok(MVal::computed(join_fn(&a, &b)?))
            }
        }
    }

    /// An error if something is left of a matrix expression.
    fn end(&self) -> Result<(), SessionError> {
        if self.pos == self.toks.len() {
            return Ok(());
        }
        if self.peek() == Some(&MTok::DotDot) {
            return Err(SessionError::runtime(111, "invalid matrix expression"));
        }
        Err(SessionError::syntax(format!(
            "matrix expression: unexpected trailing input in `{}`",
            self.text
        )))
    }

    fn rowlist(&mut self) -> Result<MVal<'a>, SessionError> {
        let mut acc = self.collist()?;
        while self.peek() == Some(&MTok::Backslash) {
            self.pos += 1;
            let rhs = self.collist()?;
            acc = Self::join_vals(acc, rhs, vjoin)?;
        }
        Ok(acc)
    }

    fn collist(&mut self) -> Result<MVal<'a>, SessionError> {
        let mut acc = self.logical_or()?;
        while self.peek() == Some(&MTok::Comma) {
            self.pos += 1;
            let rhs = self.logical_or()?;
            acc = Self::join_vals(acc, rhs, hjoin)?;
        }
        Ok(acc)
    }

    fn logical_or(&mut self) -> Result<MVal<'a>, SessionError> {
        let mut acc = self.logical_and()?;
        while self.peek() == Some(&MTok::Op('|')) {
            self.pos += 1;
            let rhs = self.logical_and()?;
            if self.forbid_matrix_ops
                && (matches!(acc, MVal::Matrix(_) | MVal::UndefNullmat(_))
                    || matches!(rhs, MVal::Matrix(_) | MVal::UndefNullmat(_)))
            {
                return Err(matrix_ops_forbidden());
            }
            let a = acc.require_scalar()?;
            let b = rhs.require_scalar()?;
            let res = cell_is_truthy(a) || cell_is_truthy(b);
            acc = MVal::Scalar(MatrixCell::Finite(f64::from(u8::from(res))));
        }
        Ok(acc)
    }

    fn logical_and(&mut self) -> Result<MVal<'a>, SessionError> {
        let mut acc = self.comparison(1)?;
        while self.peek() == Some(&MTok::Op('&')) {
            self.pos += 1;
            let rhs = self.comparison(1)?;
            if self.forbid_matrix_ops
                && (matches!(acc, MVal::Matrix(_) | MVal::UndefNullmat(_))
                    || matches!(rhs, MVal::Matrix(_) | MVal::UndefNullmat(_)))
            {
                return Err(matrix_ops_forbidden());
            }
            let a = acc.require_scalar()?;
            let b = rhs.require_scalar()?;
            let res = cell_is_truthy(a) && cell_is_truthy(b);
            acc = MVal::Scalar(MatrixCell::Finite(f64::from(u8::from(res))));
        }
        Ok(acc)
    }

    fn compare_vals(lhs: MVal, rhs: MVal) -> Result<std::cmp::Ordering, SessionError> {
        match (lhs, rhs) {
            (MVal::Scalar(a), MVal::Scalar(b)) => Ok(compare_matrix_cells(a, b)),
            (MVal::String(a), MVal::String(b)) => Ok(a.cmp(&b)),
            _ => Err(SessionError::type_mismatch("type mismatch")),
        }
    }

    /// Stata 19.5 comparison precedence (all left-associative, below `+`/`-` and above `&`/`|`,
    /// black-box verified across all 49 operator pairs):
    /// `~=` (7) > `!=` (6) > `>` (5) > `<` (4) > `<=` (3) > `>=` (2) > `==` (1).
    fn comparison(&mut self, min_prec: u8) -> Result<MVal<'a>, SessionError> {
        #[derive(Clone, Copy)]
        enum CmpOp {
            Eq,
            Ne,
            Lt,
            Le,
            Gt,
            Ge,
        }
        let mut acc = self.arithmetic(0)?;
        loop {
            let adjacent = self
                .toks
                .get(self.pos + 1)
                .is_some_and(|n| self.toks[self.pos].end == n.start);
            let Some((op, prec, advance)) = (match (self.peek(), self.peek_at(1)) {
                (Some(MTok::Op('~')), Some(MTok::Op('='))) => Some((CmpOp::Ne, 7u8, 2)),
                (Some(MTok::Op('!')), Some(MTok::Op('='))) => Some((CmpOp::Ne, 6, 2)),
                (Some(MTok::Op('>')), Some(MTok::Op('='))) => Some((CmpOp::Ge, 2, 2)),
                (Some(MTok::Op('<')), Some(MTok::Op('='))) => Some((CmpOp::Le, 3, 2)),
                (Some(MTok::Op('>')), _) => Some((CmpOp::Gt, 5, 1)),
                (Some(MTok::Op('<')), _) => Some((CmpOp::Lt, 4, 1)),
                (Some(MTok::Op('=')), Some(MTok::Op('='))) if adjacent => Some((CmpOp::Eq, 1, 2)),
                _ => None,
            }) else {
                break;
            };
            if prec < min_prec {
                break;
            }
            self.pos += advance;
            let rhs = self.comparison(prec + 1)?;
            if self.forbid_matrix_ops
                && (matches!(acc, MVal::Matrix(_) | MVal::UndefNullmat(_))
                    || matches!(rhs, MVal::Matrix(_) | MVal::UndefNullmat(_)))
            {
                return Err(matrix_ops_forbidden());
            }
            let ord = Self::compare_vals(acc, rhs)?;
            let matched = match op {
                CmpOp::Eq => ord.is_eq(),
                CmpOp::Ne => ord.is_ne(),
                CmpOp::Lt => ord.is_lt(),
                CmpOp::Le => ord.is_le(),
                CmpOp::Gt => ord.is_gt(),
                CmpOp::Ge => ord.is_ge(),
            };
            acc = MVal::Scalar(MatrixCell::Finite(f64::from(u8::from(matched))));
        }
        Ok(acc)
    }

    /// Operators that bind at least as tight as `level` (black-box Stata 19.5): `A + B - C` is
    /// `A + (B - C)`, `A * B / 2` is `A * (B / 2)`, and `A / 2 # B` is `A / (2 # B)`.
    fn arithmetic(&mut self, level: u8) -> Result<MVal<'a>, SessionError> {
        let mut acc = self.unary()?;
        loop {
            let binds = match self.peek() {
                Some(MTok::Plus) => 0,
                Some(MTok::Minus) => 1,
                Some(MTok::Star) => 2,
                Some(MTok::Slash) => 3,
                Some(MTok::Hash) => 4,
                _ => break,
            };
            if binds < level {
                break;
            }
            match self.peek() {
                Some(sign @ (MTok::Plus | MTok::Minus)) => {
                    let sign = if *sign == MTok::Plus { 1.0 } else { -1.0 };
                    self.pos += 1;
                    if sign > 0.0 && self.peek() == Some(&MTok::Plus) {
                        return Err(SessionError::runtime(111, "matrix + not found"));
                    }
                    let rhs = self.arithmetic(binds + 1)?;
                    if self.forbid_matrix_ops
                        && (matches!(acc, MVal::Matrix(_) | MVal::UndefNullmat(_))
                            || matches!(rhs, MVal::Matrix(_) | MVal::UndefNullmat(_)))
                    {
                        return Err(matrix_ops_forbidden());
                    }
                    acc = Self::add_values(acc, rhs, sign)?;
                }
                Some(MTok::Star) => {
                    self.pos += 1;
                    let rhs = self.arithmetic(binds + 1)?;
                    if self.forbid_matrix_ops
                        && (matches!(acc, MVal::Matrix(_) | MVal::UndefNullmat(_))
                            || matches!(rhs, MVal::Matrix(_) | MVal::UndefNullmat(_)))
                    {
                        return Err(matrix_ops_forbidden());
                    }
                    acc = match (acc, rhs) {
                        (MVal::Scalar(a), MVal::Scalar(b)) => {
                            MVal::Scalar(to_cell(cell_value(&a) * cell_value(&b)))
                        }
                        (MVal::Scalar(s), MVal::Matrix(m)) | (MVal::Matrix(m), MVal::Scalar(s)) => {
                            if m.rows == 0 || m.cols == 0 {
                                return Err(SessionError::runtime(111, "matrix not found"));
                            }
                            MVal::computed(mat_scale(&m, cell_value(&s)))
                        }
                        // `"r"*2` is `"rr"`.
                        (MVal::String(s), MVal::Scalar(n)) | (MVal::Scalar(n), MVal::String(s)) => {
                            let count = StataValue::Numeric(StataNum::from_f64(cell_value(&n)));
                            match StataValue::Str(s).mul_stata(&count)? {
                                StataValue::Str(s) => MVal::String(s),
                                _ => return Err(SessionError::type_mismatch("type mismatch")),
                            }
                        }
                        (MVal::UndefNullmat(_), MVal::String(_))
                        | (MVal::String(_), MVal::UndefNullmat(_)) => {
                            return Err(SessionError::type_mismatch("type mismatch"));
                        }
                        (MVal::UndefNullmat(name), _) | (_, MVal::UndefNullmat(name)) => {
                            return Err(SessionError::runtime(
                                111,
                                format!("matrix {name} not found"),
                            ));
                        }
                        (lhs, rhs) => {
                            let a = lhs.require_matrix()?;
                            let b = rhs.require_matrix()?;
                            MVal::computed(mat_mul(&a, &b)?)
                        }
                    };
                }
                Some(MTok::Hash) => {
                    if self.forbid_matrix_ops {
                        return Err(SessionError::runtime(111, "invalid operator #"));
                    }
                    self.pos += 1;
                    let rhs = self.arithmetic(binds + 1)?;
                    if matches!(
                        (&acc, &rhs),
                        (MVal::UndefNullmat(_), MVal::Scalar(_) | MVal::String(_))
                            | (MVal::Scalar(_) | MVal::String(_), MVal::UndefNullmat(_))
                    ) {
                        return Err(SessionError::type_mismatch("type mismatch"));
                    }
                    if let MVal::UndefNullmat(name) = &acc {
                        return Err(SessionError::runtime(
                            111,
                            format!("matrix {name} not found"),
                        ));
                    }
                    if let MVal::UndefNullmat(name) = &rhs {
                        return Err(SessionError::runtime(
                            111,
                            format!("matrix {name} not found"),
                        ));
                    }
                    let a = acc.require_matrix()?;
                    let b = rhs.require_matrix()?;
                    acc = MVal::computed(mat_kron(&a, &b));
                }
                Some(MTok::Slash) => {
                    self.pos += 1;
                    let rhs = self.arithmetic(binds + 1)?;
                    if self.forbid_matrix_ops
                        && (matches!(acc, MVal::Matrix(_) | MVal::UndefNullmat(_))
                            || matches!(rhs, MVal::Matrix(_) | MVal::UndefNullmat(_)))
                    {
                        return Err(matrix_ops_forbidden());
                    }
                    let denom = rhs.require_scalar()?;
                    acc = match acc {
                        MVal::Scalar(a) => {
                            MVal::Scalar(to_cell(cell_value(&a) / cell_value(&denom)))
                        }
                        MVal::Matrix(m) => {
                            if m.rows == 0 || m.cols == 0 {
                                return Err(SessionError::runtime(111, "matrix not found"));
                            }
                            let d = cell_value(&denom);
                            if !d.is_finite() || d == 0.0 {
                                return Err(SessionError::runtime(
                                    504,
                                    "matrix has missing values",
                                ));
                            }
                            MVal::computed(mat_scale(&m, 1.0 / d))
                        }
                        MVal::UndefNullmat(name) => {
                            return Err(SessionError::runtime(
                                111,
                                format!("matrix {name} not found"),
                            ));
                        }
                        MVal::String(_) => {
                            return Err(SessionError::type_mismatch("type mismatch"));
                        }
                    };
                }
                _ => break,
            }
        }
        Ok(acc)
    }

    /// `a + sign * b`
    fn add_values(a: MVal<'a>, b: MVal<'a>, sign: f64) -> Result<MVal<'a>, SessionError> {
        Ok(match (a, b) {
            (MVal::Scalar(a), MVal::Scalar(b)) => {
                MVal::Scalar(to_cell(cell_value(&a) + sign * cell_value(&b)))
            }
            (MVal::String(mut a), MVal::String(b)) if sign > 0.0 => {
                a.push_str(&b);
                MVal::String(a)
            }
            (MVal::Scalar(s), MVal::Matrix(m)) => {
                if m.rows == 0 || m.cols == 0 {
                    return Err(SessionError::runtime(111, "matrix not found"));
                }
                if m.rows != 1 || m.cols != 1 {
                    return Err(conformability());
                }
                MVal::computed(mat_default(
                    1,
                    1,
                    &[cell_value(&s) + sign * cell_value(&m.values[0])],
                ))
            }
            (MVal::Matrix(m), MVal::Scalar(s)) => {
                if m.rows == 0 || m.cols == 0 {
                    return Err(SessionError::runtime(111, "matrix not found"));
                }
                if m.rows != 1 || m.cols != 1 {
                    return Err(conformability());
                }
                MVal::computed(mat_default(
                    1,
                    1,
                    &[cell_value(&m.values[0]) + sign * cell_value(&s)],
                ))
            }
            (MVal::UndefNullmat(_), MVal::String(_)) | (MVal::String(_), MVal::UndefNullmat(_)) => {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            (MVal::UndefNullmat(name), _) | (_, MVal::UndefNullmat(name)) => {
                return Err(SessionError::runtime(
                    111,
                    format!("matrix {name} not found"),
                ));
            }
            (lhs, rhs) => {
                let a = lhs.require_matrix()?;
                let b = rhs.require_matrix()?;
                MVal::computed(mat_add(&a, &b, sign)?)
            }
        })
    }

    /// Black-box Stata 19.5: unary `+` is accepted only directly before a finite numeric
    /// literal (`+2`, `+ 2.5`, `2^+2`); `+(1)` / `+fn(...)` raise `r(133)`, and `+Bn`, `+sc`,
    /// `+.`, `+.a`, `+!0`, `+"a"` raise `r(111)`.
    fn consume_unary_plus(&mut self) -> Result<(), SessionError> {
        self.pos += 1;
        match self.peek() {
            Some(MTok::Num(v)) if !v.is_nan() => Ok(()),
            Some(MTok::LParen) => Err(SessionError::runtime(133, "unknown function +()")),
            Some(MTok::Ident(_)) if self.peek_at(1) == Some(&MTok::LParen) => {
                Err(SessionError::runtime(133, "unknown function +()"))
            }
            _ => Err(SessionError::runtime(111, "matrix + not found")),
        }
    }

    fn unary(&mut self) -> Result<MVal<'a>, SessionError> {
        if self.peek() == Some(&MTok::Minus) {
            self.pos += 1;
            let inner = self.unary()?;
            if self.forbid_matrix_ops && matches!(inner, MVal::Matrix(_) | MVal::UndefNullmat(_)) {
                return Err(matrix_ops_forbidden());
            }
            return Ok(match inner {
                MVal::Scalar(c) => MVal::Scalar(to_cell(-cell_value(&c))),
                other => {
                    let m = other.require_matrix()?;
                    MVal::computed(mat_scale(&m, -1.0))
                }
            });
        }
        if self.peek() == Some(&MTok::Plus) {
            self.consume_unary_plus()?;
            return self.power();
        }
        if matches!(self.peek(), Some(MTok::Op('!' | '~'))) {
            self.pos += 1;
            if matches!(self.peek(), Some(MTok::Minus | MTok::Plus)) {
                return Err(SessionError::syntax("invalid syntax"));
            }
            let inner = self.unary()?.require_scalar()?;
            return Ok(MVal::Scalar(MatrixCell::Finite(f64::from(u8::from(
                !cell_is_truthy(inner),
            )))));
        }
        self.power()
    }

    /// Unary exponent operand of `^` (`2^!0`, `2^-!0`, `2^--1`) stopping before another `^` so
    /// `2^-2^2` stays left-associative `(2^-2)^2 = 0.0625`.
    fn power_exponent(&mut self) -> Result<MVal<'a>, SessionError> {
        if self.peek() == Some(&MTok::Minus) {
            self.pos += 1;
            let inner = self.power_exponent()?.require_scalar()?;
            return Ok(MVal::Scalar(to_cell(-cell_value(&inner))));
        }
        if self.peek() == Some(&MTok::Plus) {
            self.consume_unary_plus()?;
            return self.postfix();
        }
        if matches!(self.peek(), Some(MTok::Op('!' | '~'))) {
            self.pos += 1;
            if matches!(self.peek(), Some(MTok::Minus | MTok::Plus)) {
                return Err(SessionError::syntax("invalid syntax"));
            }
            let inner = self.power_exponent()?.require_scalar()?;
            return Ok(MVal::Scalar(MatrixCell::Finite(f64::from(u8::from(
                !cell_is_truthy(inner),
            )))));
        }
        self.postfix()
    }

    /// `a ^ b` between scalar operands (black-box Stata 19.5: binds tighter than unary minus,
    /// `-2^2` is -4; left-associative, `2^3^2` is 64 and `2^-2^2` is 0.0625; missing base or
    /// exponent yields `.`; a matrix or string operand is r(109)).
    fn power(&mut self) -> Result<MVal<'a>, SessionError> {
        let mut acc = self.postfix()?;
        while self.peek() == Some(&MTok::Op('^')) {
            self.pos += 1;
            let rhs = self.power_exponent()?;
            let base = cell_value(&acc.require_scalar()?);
            let exp = cell_value(&rhs.require_scalar()?);
            let cell = if base.is_finite() && exp.is_finite() {
                to_cell(rustata_mata::vmath::power(base, exp))
            } else {
                MatrixCell::Missing(StataMissing::Dot)
            };
            acc = MVal::Scalar(cell);
        }
        Ok(acc)
    }

    fn postfix(&mut self) -> Result<MVal<'a>, SessionError> {
        let primary_start = self.pos;
        let mut v = self.primary()?;
        while self.peek() == Some(&MTok::Quote) {
            if self.forbid_matrix_ops {
                if matches!(
                    self.toks.get(self.pos.saturating_sub(1)).map(|t| &t.tok),
                    Some(MTok::RParen)
                ) {
                    if matches!(
                        self.toks.get(primary_start).map(|t| &t.tok),
                        Some(MTok::Ident(id)) if id == "e" || id == "r"
                    ) {
                        return Err(SessionError::syntax("invalid syntax"));
                    }
                    return Err(SessionError::runtime(133, "unknown function ()"));
                }
                return Err(SessionError::runtime(111, "matrix not found"));
            }
            self.pos += 1;
            // The transpose of a number is that number, by which one can still divide (black-box Stata 19.5).
            if !matches!(v, MVal::Scalar(_)) {
                let m = v.require_matrix()?;
                v = MVal::computed(mat_transpose(&m));
            }
        }
        self.reject_glued_operand(primary_start)?;
        Ok(v)
    }

    fn call_text(&mut self, start_tok: usize) -> Result<String, SessionError> {
        // Consume a balanced `( ... )` and return the full call text starting at `start_tok`.
        let mut depth = 0usize;
        while let Some(t) = self.next() {
            match t {
                MTok::LParen => depth += 1,
                MTok::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        let s = self.toks[start_tok].start;
                        let e = self.toks[self.pos - 1].end;
                        return Ok(self.text[s..e].to_string());
                    }
                }
                _ => {}
            }
        }
        Err(SessionError::syntax(
            "matrix expression: unbalanced parentheses",
        ))
    }

    /// Consume `name[ ... ]` (the bracket follows the identifier at `start_tok`) and return its
    /// text.
    fn bracket_text(&mut self, start_tok: usize) -> Result<String, SessionError> {
        let mut depth = 0usize;
        while let Some(t) = self.next() {
            match t {
                MTok::LBracket => depth += 1,
                MTok::RBracket => {
                    depth -= 1;
                    if depth == 0 {
                        let s = self.toks[start_tok].start;
                        let e = self.toks[self.pos - 1].end;
                        return Ok(self.text[s..e].to_string());
                    }
                }
                _ => {}
            }
        }
        Err(SessionError::syntax(
            "matrix expression: unbalanced brackets",
        ))
    }

    fn bracket_has_top_comma(&self) -> bool {
        if self.peek() != Some(&MTok::LBracket) {
            return false;
        }
        let mut depth = 0usize;
        for t in &self.toks[self.pos..] {
            match t.tok {
                MTok::LBracket | MTok::LParen => depth += 1,
                MTok::RBracket | MTok::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return false;
                    }
                }
                MTok::Comma if depth == 1 => return true,
                _ => {}
            }
        }
        false
    }

    /// Recognize `[eq]_b[term]` / `[eq]_se[term]` / `[eq]_coef[term]` or shorthand `[eq]coefname`
    /// starting at `start_tok` (where the opening `[` has already been consumed).
    fn try_eq_coef_text(&mut self, start_tok: usize) -> Option<String> {
        let mut idx = self.pos;
        let mut depth = 1usize;
        while idx < self.toks.len() {
            match self.toks[idx].tok {
                MTok::LBracket => depth += 1,
                MTok::RBracket => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            idx += 1;
        }
        if depth != 0 {
            return None;
        }
        let after_eq = idx + 1;
        if let Some(MTok::Ident(coef)) = self.toks.get(after_eq).map(|t| &t.tok)
            && matches!(coef.as_str(), "_b" | "_se" | "_coef")
            && self.toks.get(after_eq + 1).map(|t| &t.tok) == Some(&MTok::LBracket)
        {
            let mut j = after_eq + 1;
            let mut d2 = 0usize;
            while j < self.toks.len() {
                match self.toks[j].tok {
                    MTok::LBracket => d2 += 1,
                    MTok::RBracket => {
                        d2 -= 1;
                        if d2 == 0 {
                            let s = self.toks[start_tok].start;
                            let e = self.toks[j].end;
                            self.pos = j + 1;
                            return Some(self.text[s..e].to_string());
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            return None;
        }
        // Shorthand `[eq]coefname` (byte-adjacent to `]` when `e(b)` is active).
        let eq = self.text[self.toks[start_tok].end..self.toks[idx].start].trim();
        let close_byte = self.toks[idx].end;
        if is_valid_eq_ref(eq)
            && self.session.e_returns().get_matrix("b").is_some()
            && let Some(first) = self.toks.get(after_eq)
            && first.start == close_byte
            && self
                .text
                .as_bytes()
                .get(close_byte)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            let mut j = after_eq;
            let mut prev_end = close_byte;
            while let Some(tok) = self.toks.get(j) {
                if tok.start != prev_end {
                    break;
                }
                let slice = &self.text[tok.start..tok.end];
                if !slice
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'#' | b'@'))
                {
                    break;
                }
                prev_end = tok.end;
                j += 1;
            }
            if j > after_eq {
                let s = self.toks[start_tok].start;
                self.pos = j;
                return Some(self.text[s..prev_end].to_string());
            }
        }
        None
    }

    fn args(&mut self) -> Result<Vec<MVal<'a>>, SessionError> {
        self.expect(&MTok::LParen)?;
        let mut out = Vec::new();
        if self.peek() == Some(&MTok::RParen) {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.logical_or()?);
            match self.next() {
                Some(MTok::Comma) => continue,
                Some(MTok::RParen) => break,
                Some(MTok::DotDot) => {
                    return Err(SessionError::runtime(111, "invalid matrix expression"));
                }
                _ => return Err(SessionError::syntax("matrix expression: expected `)`")),
            }
        }
        Ok(out)
    }

    /// Parse parenthesized arguments and evaluate them right-to-left (black-box Stata 19.5 for
    /// `mreldif(a, b)` in matrix expressions: `mreldif(nosuch, I(2, 3))` -> `r(198)`,
    /// `mreldif(I(2, 3), nosuch)` -> `r(111)`).
    fn args_rtl(&mut self) -> Result<Vec<MVal<'a>>, SessionError> {
        self.expect(&MTok::LParen)?;
        if self.peek() == Some(&MTok::RParen) {
            self.pos += 1;
            return Ok(Vec::new());
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut seg_start = self.pos;
        let mut depth = 0usize;
        let mut close_idx = None;
        let mut j = self.pos;
        while j < self.toks.len() {
            match self.toks[j].tok {
                MTok::LParen | MTok::LBracket => depth += 1,
                MTok::RBracket => {
                    if depth == 0 {
                        return Err(SessionError::syntax("matrix expression: unexpected `]`"));
                    }
                    depth -= 1;
                }
                MTok::RParen => {
                    if depth == 0 {
                        spans.push((seg_start, j));
                        close_idx = Some(j);
                        break;
                    }
                    depth -= 1;
                }
                MTok::Comma if depth == 0 => {
                    spans.push((seg_start, j));
                    seg_start = j + 1;
                }
                _ => {}
            }
            j += 1;
        }
        let Some(end_paren) = close_idx else {
            return Err(SessionError::syntax("matrix expression: expected `)`"));
        };
        self.pos = end_paren + 1;
        let mut rev_vals = Vec::with_capacity(spans.len());
        for (s, e) in spans.into_iter().rev() {
            if s == e {
                return Err(SessionError::syntax("matrix expression: empty argument"));
            }
            let mut sub = MParser {
                session: self.session,
                returns: self.returns,
                text: self.text,
                toks: self.toks[s..e].to_vec(),
                pos: 0,
                forbid_dataset_var: self.forbid_dataset_var,
                forbid_matrix_ops: self.forbid_matrix_ops,
            };
            let v = sub.logical_or()?;
            if sub.pos != sub.toks.len() {
                if matches!(sub.peek(), Some(MTok::DotDot)) {
                    return Err(SessionError::runtime(111, "invalid matrix expression"));
                }
                return Err(SessionError::syntax("matrix expression: expected `)`"));
            }
            rev_vals.push(v);
        }
        rev_vals.reverse();
        Ok(rev_vals)
    }

    fn primary(&mut self) -> Result<MVal<'a>, SessionError> {
        let start_tok = self.pos;
        match self.next() {
            Some(MTok::Num(v)) => Ok(MVal::Scalar(to_cell(v))),
            Some(MTok::Miss(code)) => Ok(MVal::Scalar(MatrixCell::Missing(code))),
            Some(MTok::Str(s)) => Ok(MVal::String(s)),
            Some(MTok::LParen) => {
                if self.forbid_matrix_ops {
                    let mut depth = 1usize;
                    let mut j = self.pos;
                    while j < self.toks.len() && depth > 0 {
                        match self.toks[j].tok {
                            MTok::LParen => depth += 1,
                            MTok::RParen => depth -= 1,
                            _ => {}
                        }
                        j += 1;
                    }
                    if depth == 0 && self.toks.get(j).map(|t| &t.tok) == Some(&MTok::Quote) {
                        return Err(SessionError::runtime(133, "unknown function ()"));
                    }
                }
                let v = if self.forbid_matrix_ops {
                    self.logical_or()?
                } else {
                    self.rowlist()?
                };
                if matches!(self.peek(), Some(MTok::DotDot))
                    || (self.forbid_matrix_ops
                        && matches!(self.peek(), Some(MTok::Comma | MTok::Backslash)))
                {
                    return Err(SessionError::runtime(111, "invalid matrix expression"));
                }
                self.expect(&MTok::RParen)?;
                Ok(v)
            }
            // `[eq]_b[name]` / `[eq]_se[name]` / `[eq]_coef[name]`, or square-bracket grouping
            // `[A \ 1, 2, J(1, k, .)]`.
            Some(MTok::LBracket) => {
                if let Some(text) = self.try_eq_coef_text(start_tok) {
                    return self.scalar_fallback(&text);
                }
                if self.forbid_matrix_ops {
                    return Err(matrix_ops_forbidden());
                }
                let v = self.rowlist()?;
                self.expect(&MTok::RBracket)?;
                Ok(v)
            }
            Some(MTok::Ident(name)) => {
                if self.at_adjacent(&MTok::LParen) {
                    return self.function(&name, start_tok);
                }
                let subscripted = self.at_adjacent(&MTok::LBracket);
                // Coefficient references `_b[name]` / `_se[name]` / `_coef[name]` are scalars.
                if matches!(name.as_str(), "_b" | "_se" | "_coef") && subscripted {
                    let text = self.bracket_text(start_tok)?;
                    return self.scalar_fallback(&text);
                }
                // Single-argument `ident[obs]` without a top-level comma is always a dataset-
                // variable subscript in Stata (supports abbreviations like `zv[1]`, and returns
                // `r(111)` when no variable matches even if a matrix/scalar shares the name),
                // except that an empty `A[]` is the whole matrix or scalar. Inside 1-arg matrix
                // inspection functions (`rowsof`, `colsof`, `trace`, `det`, `issymmetric`,
                // `matmissing`, `mreldif`), dataset-variable references raise `r(111)`.
                let whole = self.eat_empty_subscript();
                if subscripted && !whole && !self.bracket_has_top_comma() {
                    if self.forbid_dataset_var
                        || resolve_dataset_var_is_string(self.session, &name).is_none()
                    {
                        return Err(SessionError::runtime(111, format!("{name} not found")));
                    }
                    let text = self.bracket_text(start_tok)?;
                    return self.scalar_fallback(&text);
                }
                if let Some(m) = self.session.matrix(&name) {
                    if subscripted && !whole {
                        return self.subscript(m);
                    }
                    return Ok(MVal::Matrix(Cow::Borrowed(m)));
                }
                if let Some(s) = self.session.scalar(&name) {
                    return Ok(match s {
                        StataScalar::Float(v) => MVal::Scalar(to_cell(*v)),
                        StataScalar::Missing(code) => MVal::Scalar(MatrixCell::Missing(*code)),
                        StataScalar::String(st) => MVal::String(st.clone()),
                    });
                }
                if matches!(name.as_str(), "_rc" | "_N" | "_n" | "_pi") {
                    // System values read as scalars (black-box Stata 19.5); a bare variable name
                    // stays "matrix not found".
                    return self.scalar_fallback(&name);
                }
                Err(SessionError::runtime(
                    111,
                    format!("matrix {name} not found"),
                ))
            }
            other => {
                // Black-box Stata 19.5: a missing operand is `r(111)` (`1 +`, `(1,)`, `* 1`),
                // except for an empty group (`()`), a lone unary `-`, and an empty column
                // subscript (`A[1,]`), which are `r(198)`.
                let before = start_tok.checked_sub(1).map(|i| &self.toks[i].tok);
                if matches!(
                    (before, &other),
                    (Some(MTok::LParen), Some(MTok::RParen))
                        | (Some(MTok::LBracket), Some(MTok::RBracket))
                        | (Some(MTok::Comma), Some(MTok::RBracket))
                ) || (before == Some(&MTok::Minus) && start_tok == 1)
                {
                    return Err(SessionError::syntax("invalid syntax"));
                }
                Err(SessionError::runtime(111, "matrix not found"))
            }
        }
    }

    fn function(&mut self, name: &str, start_tok: usize) -> Result<MVal<'a>, SessionError> {
        match name {
            "e" | "r" | "return" => {
                // e(b), e(V), r(table), return(b), or a scalar/string return e(N)/e(cmd).
                let save = self.pos;
                self.pos += 1;
                if let Some(MTok::Ident(inner)) = self.peek().cloned()
                    && self.toks.get(self.pos + 1).map(|t| &t.tok) == Some(&MTok::RParen)
                {
                    self.pos += 2;
                    // What a program is going to return has no elements yet.
                    if name == "return" && self.at_adjacent(&MTok::LBracket) {
                        return Err(SessionError::syntax("invalid syntax"));
                    }
                    let store = match name {
                        "e" => Some(self.session.e_returns()),
                        "r" => Some(self.session.r_returns()),
                        _ => self.returns,
                    };
                    let matrix = |key: &str| store.and_then(|store| store.get_matrix(key));
                    if name == "e" && inner == "sample" {
                        let in_sample = self
                            .session
                            .e_sample()
                            .and_then(|mask| mask.first().copied())
                            .unwrap_or(false);
                        return Ok(MVal::Scalar(MatrixCell::Finite(f64::from(u8::from(
                            in_sample,
                        )))));
                    }
                    if let Some(m) = matrix(&inner) {
                        let (source, whole) = (format!("{name}({inner})"), m);
                        if !self.eat_empty_subscript() && self.at_adjacent(&MTok::LBracket) {
                            // Unlike a named matrix, a missing row or column subscript
                            // (`e(b)[1]`, `e(b)[,1]`) is `r(198)`.
                            if self.peek_at(1) == Some(&MTok::Comma)
                                || !self.bracket_has_top_comma()
                            {
                                return Err(SessionError::syntax("invalid syntax"));
                            }
                            return Ok(match self.subscript(m)? {
                                MVal::Matrix(m) => {
                                    MVal::Matrix(with_fit_notes(self.session, &source, whole, m))
                                }
                                cell => cell,
                            });
                        }
                        let m = with_fit_notes(self.session, &source, whole, Cow::Borrowed(m));
                        return Ok(MVal::Matrix(m));
                    }
                    // Black-box Stata 19.5: absent `e(b)`, `e(V)`, and (in matrix expressions)
                    // `e(Cns)` do not read as `.` like any other absent result:
                    // - Without estimates (`e(b)` absent) they are `r(301)`.
                    // - With estimates, `e(V)` is an empty `0 x 0` matrix (e.g. after
                    //   `ereturn post B`) and `e(Cns)` is `r(111)`.
                    // - An element (`e(V)[1,1]`) reads as `.` in both cases.
                    let scalar_only = self.forbid_matrix_ops;
                    if name == "e"
                        && (matches!(inner.as_str(), "b" | "V") || (inner == "Cns" && !scalar_only))
                    {
                        let has_estimates = matrix("b").is_some();
                        if scalar_only && !has_estimates {
                            return Ok(MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)));
                        }
                        let empty = StataMatrix {
                            rows: 0,
                            cols: 0,
                            values: Vec::new(),
                            row_stripes: Vec::new(),
                            col_stripes: Vec::new(),
                            notes: Default::default(),
                        };
                        if !self.eat_empty_subscript() && self.at_adjacent(&MTok::LBracket) {
                            if self.peek_at(1) == Some(&MTok::Comma)
                                || !self.bracket_has_top_comma()
                            {
                                return Err(SessionError::syntax("invalid syntax"));
                            }
                            return self.subscript(&empty);
                        }
                        if !has_estimates {
                            return Err(SessionError::runtime(301, "last estimates not found"));
                        }
                        if inner == "Cns" {
                            return Err(SessionError::runtime(111, "matrix e(Cns) not found"));
                        }
                        return Ok(MVal::computed(empty));
                    }
                    return Ok(match store.and_then(|store| store.get_value(&inner)) {
                        Some(StataScalar::Float(v)) => MVal::Scalar(to_cell(v)),
                        Some(StataScalar::Missing(code)) => MVal::Scalar(MatrixCell::Missing(code)),
                        Some(StataScalar::String(s)) => MVal::String(s),
                        None => MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)),
                    });
                }
                self.pos = save;
                let text = self.call_text(start_tok)?;
                self.scalar_fallback(&text)
            }
            "get" => {
                if self.forbid_matrix_ops {
                    return Err(SessionError::runtime(133, "unknown function get()"));
                }
                self.expect(&MTok::LParen)?;
                let what = match self.next() {
                    Some(MTok::Ident(w)) => w,
                    _ => return Err(SessionError::syntax("get() requires _b or VCE")),
                };
                self.expect(&MTok::RParen)?;
                let store = self.session.e_returns();
                let key = match what.as_str() {
                    "_b" => "b",
                    "VCE" => "V",
                    "Cns" if store.get_matrix("Cns").is_some() => "Cns",
                    "Rr" if store.get_matrix("b").is_some() => {
                        return tested_constraints(self.session)
                            .map(MVal::computed)
                            .ok_or_else(|| SessionError::runtime(111, "Rr not found"));
                    }
                    // Black-box Stata 19.5: only `get(H)` is more, which is not here.
                    _ if store.get_matrix("b").is_some() => {
                        return Err(SessionError::runtime(111, format!("{what} not found")));
                    }
                    other => other,
                };
                if let Some(m) = store.get_matrix(key) {
                    let m = with_fit_notes(self.session, "e(b)", m, Cow::Borrowed(m));
                    return Ok(MVal::Matrix(m));
                }
                if key == "V" && store.get_matrix("b").is_some() {
                    return Ok(MVal::computed(StataMatrix {
                        rows: 0,
                        cols: 0,
                        values: Vec::new(),
                        row_stripes: Vec::new(),
                        col_stripes: Vec::new(),
                        notes: Default::default(),
                    }));
                }
                Err(SessionError::runtime(301, "last estimates not found"))
            }
            "nullmat" => {
                if self.forbid_matrix_ops {
                    return Err(SessionError::runtime(133, "unknown function nullmat()"));
                }
                // `nullmat(name)` accepts only a matrix identifier; an undefined matrix acts as an
                // identity inside `,` / `\`, and raises `r(111)` when standalone or combined with
                // non-join operators.
                self.expect(&MTok::LParen)?;
                if let Some(MTok::Ident(inner)) = self.peek().cloned()
                    && self.peek_at(1) == Some(&MTok::RParen)
                {
                    self.pos += 2;
                    return Ok(match self.session.matrix(&inner) {
                        Some(m) => MVal::Matrix(Cow::Borrowed(m)),
                        None => MVal::UndefNullmat(inner),
                    });
                }
                Err(SessionError::runtime(111, "matrix not found"))
            }
            "rowsof" | "colsof" | "trace" | "det" | "diag0cnt" | "issymmetric" | "matmissing"
            | "mreldif" => {
                let prev = self.forbid_dataset_var;
                self.forbid_dataset_var = true;
                let res = if name == "mreldif" {
                    self.args_rtl()
                } else {
                    self.args()
                };
                self.forbid_dataset_var = prev;
                let args = res?;
                self.matrix_function(name, &args)
            }
            "inv" | "invsym" | "syminv" | "diag" | "vec" | "vech" | "vecp" | "invvech"
            | "invvecp" | "vecdiag" | "J" | "I" | "hadamard" | "cholesky" | "corr" | "sweep"
            | "matuniform" => {
                if self.forbid_matrix_ops {
                    return Err(SessionError::runtime(
                        133,
                        format!("unknown function {name}()"),
                    ));
                }
                let args = self.args()?;
                self.matrix_function(name, &args)
            }
            "el" | "rownumb" | "colnumb" => {
                let args = self.args()?;
                self.matrix_function(name, &args)
            }
            "scalar" => {
                // Black-box Stata 19.5: inside matrix expressions, `scalar(expr)` evaluates its
                // argument under matrix-expression rules (equivalent to parenthesized `rowlist`,
                // rejecting empty `scalar()` with `r(198)`).
                self.expect(&MTok::LParen)?;
                if self.peek() == Some(&MTok::RParen) {
                    return Err(SessionError::syntax("scalar() requires an expression"));
                }
                let val = if self.forbid_matrix_ops {
                    self.logical_or()?
                } else {
                    self.rowlist()?
                };
                self.expect(&MTok::RParen)?;
                Ok(val)
            }
            "c" => {
                let save = self.pos;
                self.pos += 1;
                let known_ident = if let Some(MTok::Ident(inner)) = self.peek().cloned()
                    && self.peek_at(1) == Some(&MTok::RParen)
                {
                    let known = matches!(
                        inner.as_str(),
                        "N" | "k"
                            | "pi"
                            | "maxbyte"
                            | "minbyte"
                            | "maxint"
                            | "minint"
                            | "maxlong"
                            | "minlong"
                            | "maxfloat"
                            | "minfloat"
                            | "maxdouble"
                            | "mindouble"
                            | "version"
                            | "userversion"
                            | "seed"
                            | "rngstate"
                            | "matsize"
                    ) || crate::commands::data_glue::c_setting(self.session, &inner)
                        .is_some()
                        || crate::runtime::ado_spine::c_value(self.session, &inner).is_some();
                    known.then_some(inner)
                } else {
                    None
                };
                self.pos = save;
                let text = self.call_text(start_tok)?;
                if known_ident.is_none() {
                    return Err(SessionError::runtime(133, format!("unknown {text}")));
                }
                self.scalar_fallback(&text)
            }
            "s" | "has_eprop" | "d" | "td" | "w" | "tw" | "m" | "tm" | "q" | "tq" | "h" | "th"
            | "y" | "tc" | "tC" => {
                let text = self.call_text(start_tok)?;
                self.scalar_fallback(&text)
            }
            "cond" => {
                let args = self.args()?;
                if !(args.len() == 3 || args.len() == 4) {
                    return Err(SessionError::syntax("cond() requires 3 or 4 arguments"));
                }
                let c = args[0].clone().require_scalar()?;
                let is_str = matches!(args[1], MVal::String(_));
                for branch in &args[1..] {
                    match (is_str, branch) {
                        (true, MVal::String(_)) | (false, MVal::Scalar(_)) => {}
                        _ => return Err(SessionError::type_mismatch("type mismatch")),
                    }
                }
                let chosen = match c {
                    MatrixCell::Missing(_) => {
                        if args.len() == 4 {
                            &args[3]
                        } else {
                            &args[1]
                        }
                    }
                    MatrixCell::Finite(v) if v != 0.0 => &args[1],
                    MatrixCell::Finite(_) => &args[2],
                };
                Ok(chosen.clone())
            }
            _ => {
                if matches!(
                    name.to_ascii_lowercase().as_str(),
                    "e" | "r"
                        | "get"
                        | "inv"
                        | "invsym"
                        | "syminv"
                        | "diag"
                        | "vec"
                        | "vech"
                        | "vecp"
                        | "invvech"
                        | "invvecp"
                        | "sweep"
                        | "matuniform"
                        | "vecdiag"
                        | "j"
                        | "i"
                        | "hadamard"
                        | "nullmat"
                        | "cholesky"
                        | "corr"
                        | "trace"
                        | "det"
                        | "diag0cnt"
                        | "rowsof"
                        | "colsof"
                        | "el"
                        | "issymmetric"
                        | "matmissing"
                        | "mreldif"
                        | "rownumb"
                        | "colnumb"
                        | "c"
                        | "s"
                        | "scalar"
                        | "cond"
                        | "has_eprop"
                        | "d"
                        | "td"
                        | "w"
                        | "tw"
                        | "m"
                        | "tm"
                        | "q"
                        | "tq"
                        | "h"
                        | "th"
                        | "y"
                        | "tc"
                ) {
                    return Err(SessionError::runtime(
                        133,
                        format!("unknown function {name}()"),
                    ));
                }
                // Evaluate scalar-function arguments under matrix-expression rules (`matrix >
                // scalar`, bare dataset variables rejected, computed matrices allowed inside
                // nested matrix functions), then pass pure serialized literals to
                // `eval_scalar_expr`.
                let args = self.args()?;
                if args
                    .iter()
                    .any(|a| matches!(a, MVal::Matrix(_) | MVal::UndefNullmat(_)))
                {
                    let dummy = vec!["0"; args.len()].join(",");
                    if let Err(err) = eval_scalar_expr(self.session, &format!("{name}({dummy})"))
                        && matches!(err.rc(), 133 | 199)
                    {
                        return Err(err);
                    }
                    return Err(SessionError::type_mismatch("type mismatch"));
                }
                let serialized: Vec<String> = args
                    .iter()
                    .map(|a| match a {
                        MVal::Scalar(MatrixCell::Finite(v)) => literal(*v),
                        MVal::Scalar(MatrixCell::Missing(code)) => code.as_str().to_string(),
                        MVal::String(s) => stata_string_literal(s),
                        MVal::Matrix(_) | MVal::UndefNullmat(_) => unreachable!("checked above"),
                    })
                    .collect();
                let call = format!("{name}({})", serialized.join(","));
                Ok(match eval_scalar_expr(self.session, &call)? {
                    StataScalar::Float(v) => MVal::Scalar(to_cell(v)),
                    StataScalar::Missing(code) => MVal::Scalar(MatrixCell::Missing(code)),
                    StataScalar::String(s) => MVal::String(s),
                })
            }
        }
    }

    fn resolve_inspect_matrix<'b>(
        &self,
        val: &'b MVal<'a>,
        allow_string: bool,
    ) -> Result<Option<&'b StataMatrix>, SessionError> {
        match val {
            MVal::Matrix(m) => Ok(Some(m)),
            MVal::UndefNullmat(_) => Ok(None),
            MVal::String(s) if allow_string => Ok(self.session.matrix(s)),
            _ => Err(SessionError::type_mismatch("type mismatch")),
        }
    }

    fn scalar_fallback(&self, text: &str) -> Result<MVal<'a>, SessionError> {
        let rewritten = rewrite_expr_text(self.session, text)?;
        Ok(
            match eval_scalar_expr(self.session, rewritten.as_deref().unwrap_or(text))? {
                StataScalar::Float(v) => MVal::Scalar(to_cell(v)),
                StataScalar::Missing(code) => MVal::Scalar(MatrixCell::Missing(code)),
                StataScalar::String(s) => MVal::String(s),
            },
        )
    }

    fn matrix_function(&mut self, name: &str, args: &[MVal<'a>]) -> Result<MVal<'a>, SessionError> {
        let need_args = |n: usize| -> Result<(), SessionError> {
            if args.len() == n {
                Ok(())
            } else {
                Err(SessionError::syntax(format!(
                    "{name}() requires {n} argument(s)"
                )))
            }
        };
        let one = |args: &[MVal<'a>]| -> Result<Cow<'a, StataMatrix>, SessionError> {
            need_args(1)?;
            args[0].clone().require_matrix()
        };
        let dim_arg = |v: &MVal| -> Result<usize, SessionError> {
            let raw = cell_value(&v.clone().require_scalar()?);
            let n = raw.round();
            if !n.is_finite() || !(1.0..=11000.0).contains(&n) {
                return Err(SessionError::syntax(format!(
                    "{name}(): invalid matrix dimension"
                )));
            }
            Ok(n as usize)
        };
        match name {
            "trace" | "det" | "diag0cnt" | "rowsof" | "colsof" | "issymmetric" | "matmissing" => {
                need_args(1)?;
                let Some(m) = self.resolve_inspect_matrix(&args[0], true)? else {
                    return Ok(MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)));
                };
                let v = match name {
                    "rowsof" => m.rows as f64,
                    "colsof" => m.cols as f64,
                    "matmissing" => mat_has_missing(m),
                    "issymmetric" => mat_issymmetric(m),
                    "diag0cnt" => mat_diag0cnt(m),
                    _ if m.rows != m.cols => f64::NAN,
                    "trace" => (0..m.rows)
                        .map(|i| cell_value(&m.values[i * m.cols + i]))
                        .sum(),
                    _ => determinant(&mat_vals(m), m.rows),
                };
                return Ok(MVal::Scalar(to_cell(v)));
            }
            "el" => {
                need_args(3)?;
                let m = self.resolve_inspect_matrix(&args[0], true)?;
                let r = cell_value(&args[1].clone().require_scalar()?);
                let c = cell_value(&args[2].clone().require_scalar()?);
                let Some(m) = m else {
                    return Ok(MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)));
                };
                let cell = if r.is_finite() && c.is_finite() {
                    let (ri, ci) = (r.trunc() as i64, c.trunc() as i64);
                    if ri >= 1 && ci >= 1 && (ri as usize) <= m.rows && (ci as usize) <= m.cols {
                        m.values[(ri as usize - 1) * m.cols + ci as usize - 1]
                    } else {
                        MatrixCell::Missing(StataMissing::Dot)
                    }
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                };
                return Ok(MVal::Scalar(cell));
            }
            "mreldif" => {
                need_args(2)?;
                let a = self.resolve_inspect_matrix(&args[0], false)?;
                let b = self.resolve_inspect_matrix(&args[1], false)?;
                let (Some(a), Some(b)) = (a, b) else {
                    return Ok(MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)));
                };
                return Ok(MVal::Scalar(to_cell(mat_mreldif(a, b))));
            }
            "rownumb" | "colnumb" => {
                need_args(2)?;
                let m = self.resolve_inspect_matrix(&args[0], true)?;
                let target = match &args[1] {
                    MVal::String(s) => s.as_str(),
                    _ => return Err(SessionError::type_mismatch("type mismatch")),
                };
                let Some(m) = m else {
                    return Ok(MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)));
                };
                let stripes = if name == "rownumb" {
                    &m.row_stripes
                } else {
                    &m.col_stripes
                };
                let v = stripe_index_colnumb(stripes, target).map_or(f64::NAN, |i| (i + 1) as f64);
                return Ok(MVal::Scalar(to_cell(v)));
            }
            _ => {}
        }
        Ok(MVal::computed(match name {
            "inv" => {
                let m = one(args)?;
                if m.rows != m.cols {
                    return Err(conformability());
                }
                check_no_missing(&m)?;
                let inv = invert_general(&mat_vals(&m), m.rows)
                    .ok_or_else(|| SessionError::runtime(504, "matrix has missing values"))?;
                let (rows, cols) = (m.col_stripes.clone(), m.row_stripes.clone());
                let out = mat_from(m.cols, m.rows, rows, cols, &inv)
                    .with_notes(&m.notes.cols, &m.notes.rows);
                names_from(m, out)
            }
            // `invsym(M)` / `syminv(M)` (black-box Stata 19.5): non-square -> r(503),
            // non-symmetric -> r(505), missing values -> r(504).
            "invsym" | "syminv" => {
                let m = one(args)?;
                if m.rows != m.cols {
                    return Err(conformability());
                }
                check_symmetric(&m)?;
                check_no_missing(&m)?;
                let inv = invsym_vals(&mat_vals(&m), m.rows);
                let (rows, cols) = (m.col_stripes.clone(), m.row_stripes.clone());
                let out = mat_from(m.cols, m.rows, rows, cols, &inv)
                    .with_notes(&m.notes.cols, &m.notes.rows);
                names_from(m, out)
            }
            "diag" => {
                let m = one(args)?;
                let (n, stripes, notes) = if m.rows == 1 {
                    (m.cols, m.col_stripes.clone(), &m.notes.cols)
                } else if m.cols == 1 {
                    (m.rows, m.row_stripes.clone(), &m.notes.rows)
                } else {
                    return Err(conformability());
                };
                let mut cells = vec![MatrixCell::Finite(0.0); n * n];
                for i in 0..n {
                    cells[i * n + i] = m.values[i];
                }
                StataMatrix::new(n, n, stripes.clone(), stripes, cells).with_notes(notes, notes)
            }
            "vec" | "vech" | "vecp" => {
                let m = one(args)?;
                if name != "vec" && m.rows != m.cols {
                    return Err(conformability());
                }
                let mut cells = Vec::with_capacity(m.values.len());
                let mut rs = Vec::with_capacity(m.values.len());
                for j in 0..m.cols {
                    let eq = if m.col_stripes[j].1.is_empty() {
                        format!("c{}", j + 1)
                    } else {
                        m.col_stripes[j].1.clone()
                    };
                    // The columns from the diagonal on, or down to it.
                    let rows = match name {
                        "vech" => j..m.rows,
                        "vecp" => 0..j + 1,
                        _ => 0..m.rows,
                    };
                    for i in rows {
                        cells.push(m.values[i * m.cols + j]);
                        rs.push((eq.clone(), m.row_stripes[i].1.clone()));
                    }
                }
                StataMatrix::new(cells.len(), 1, rs, default_stripes(1, 'c'), cells)
                    .with_notes(&m.notes.rows, &NameNotes::Unknown)
            }
            // Black-box Stata 19.5: the names are those of the first column of `vech()`, or of the
            // last one of `vecp()`, without equations.
            "invvech" | "invvecp" => {
                let m = one(args)?;
                // A single number has the name of its row.
                let (len, names, notes) = if m.rows == 1 && m.cols > 1 {
                    (m.cols, &m.col_stripes, &m.notes.cols)
                } else {
                    (m.rows, &m.row_stripes, &m.notes.rows)
                };
                let size = |n: usize| n * (n + 1) / 2;
                let n = (1..=len).find(|&n| size(n) >= len).unwrap_or(0);
                if size(n) != len || len == 0 {
                    return Err(conformability());
                }
                let by_rows = name == "invvecp";
                let names = &names[if by_rows { len - n } else { 0 }..][..n];
                let stripes: Vec<_> = (names.iter())
                    .map(|(_, name)| (String::new(), name.clone()))
                    .collect();
                let mut cells = Vec::with_capacity(n * n);
                for i in 0..n {
                    for j in 0..n {
                        let (low, high) = (i.min(j), i.max(j));
                        cells.push(if by_rows {
                            m.values[size(high) + low]
                        } else {
                            m.values[low * n + high - size(low)]
                        });
                    }
                }
                StataMatrix::new(n, n, stripes.clone(), stripes, cells).with_notes(notes, notes)
            }
            "sweep" => {
                need_args(2)?;
                let m = args[0].clone().require_matrix()?;
                let at = cell_value(&args[1].clone().require_scalar()?).round();
                if m.rows != m.cols || !(1.0..=m.rows as f64).contains(&at) {
                    return Err(conformability());
                }
                check_no_missing(&m)?;
                let (n, k, a) = (m.rows, at as usize - 1, mat_vals(&m));
                let pivot = a[k * n + k];
                if pivot == 0.0 {
                    return Err(SessionError::runtime(508, "zero on the diagonal"));
                }
                let mut out = a.clone();
                for i in 0..n {
                    for j in 0..n {
                        out[i * n + j] = match (i == k, j == k) {
                            (true, true) => 1.0 / pivot,
                            (true, false) => a[k * n + j] / pivot,
                            (false, true) => -a[i * n + k] / pivot,
                            _ => a[i * n + j] - a[i * n + k] * a[k * n + j] / pivot,
                        };
                    }
                }
                let (mut rows, mut cols) = (m.row_stripes.clone(), m.col_stripes.clone());
                std::mem::swap(&mut rows[k], &mut cols[k]);
                mat_from(n, n, rows, cols, &out).with_notes(&m.notes.rows, &m.notes.cols)
            }
            "matuniform" => {
                need_args(2)?;
                let (r, c) = (dim_arg(&args[0])?, dim_arg(&args[1])?);
                let draw = |_| crate::runtime::expr::checked_draw(self.session.rng_uniform());
                mat_default(r, c, &(0..r * c).map(draw).collect::<Result<Vec<_>, _>>()?)
            }
            "vecdiag" => {
                let m = one(args)?;
                if m.rows != m.cols || m.rows == 0 {
                    return Err(conformability());
                }
                let cells: Vec<MatrixCell> =
                    (0..m.rows).map(|i| m.values[i * m.cols + i]).collect();
                StataMatrix::new(
                    1,
                    m.cols,
                    default_stripes(1, 'r'),
                    m.col_stripes.clone(),
                    cells,
                )
                .with_notes(&NameNotes::Unknown, &m.notes.cols)
            }
            "J" => {
                need_args(3)?;
                let r = dim_arg(&args[0])?;
                let c = dim_arg(&args[1])?;
                let cell = args[2].clone().require_scalar()?;
                StataMatrix::new(
                    r,
                    c,
                    default_stripes(r, 'r'),
                    default_stripes(c, 'c'),
                    vec![cell; r * c],
                )
            }
            "I" => {
                need_args(1)?;
                let n = dim_arg(&args[0])?;
                let mut vals = vec![0.0; n * n];
                for i in 0..n {
                    vals[i * n + i] = 1.0;
                }
                mat_default(n, n, &vals)
            }
            "hadamard" => {
                need_args(2)?;
                let a = args[0].clone().require_matrix()?;
                let b = args[1].clone().require_matrix()?;
                if a.rows != b.rows || a.cols != b.cols {
                    return Err(conformability());
                }
                // Black-box Stata 19.5: finite left operand `0` yields `0` even when the right
                // operand is missing (`hadamard((0, ., 0, .a), (., 0, .a, 0))` -> `[0, ., 0, .]`).
                let vals: Vec<f64> = mat_vals(&a)
                    .iter()
                    .zip(mat_vals(&b))
                    .map(|(&x, y)| if x == 0.0 { 0.0 } else { x * y })
                    .collect();
                mat_from(
                    a.rows,
                    a.cols,
                    a.row_stripes.clone(),
                    a.col_stripes.clone(),
                    &vals,
                )
                .with_notes(&a.notes.rows, &a.notes.cols)
            }
            "cholesky" => {
                let m = one(args)?;
                let n = m.rows;
                if n != m.cols {
                    return Err(conformability());
                }
                check_symmetric(&m)?;
                check_no_missing(&m)?;
                let a = mat_vals(&m);
                let mut l = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let mut s = a[i * n + j];
                        for k in 0..j {
                            s -= l[i * n + k] * l[j * n + k];
                        }
                        if i == j {
                            if s <= 0.0 {
                                return Err(SessionError::runtime(
                                    506,
                                    "matrix not positive definite",
                                ));
                            }
                            l[i * n + i] = s.sqrt();
                        } else {
                            l[i * n + j] = s / l[j * n + j];
                        }
                    }
                }
                mat_from(n, n, m.row_stripes.clone(), m.col_stripes.clone(), &l)
                    .with_notes(&m.notes.rows, &m.notes.cols)
            }
            "corr" => {
                let m = one(args)?;
                let n = m.rows;
                if n != m.cols {
                    return Err(conformability());
                }
                check_symmetric(&m)?;
                check_no_missing(&m)?;
                let a = mat_vals(&m);
                if (0..n).any(|i| a[i * n + i] <= 0.0) {
                    return Err(SessionError::runtime(504, "matrix has missing values"));
                }
                let mut vals = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let v = a[i * n + j] / (a[i * n + i] * a[j * n + j]).sqrt();
                        if !v.is_finite() {
                            return Err(SessionError::runtime(504, "matrix has missing values"));
                        }
                        vals[i * n + j] = v;
                    }
                }
                mat_from(n, n, m.row_stripes.clone(), m.col_stripes.clone(), &vals)
                    .with_notes(&m.notes.rows, &m.notes.cols)
            }
            _ => unreachable!("listed matrix function"),
        }))
    }

    fn subscript(&mut self, m: &StataMatrix) -> Result<MVal<'a>, SessionError> {
        if self.forbid_matrix_ops {
            let open_tok = self.pos;
            self.expect(&MTok::LBracket)?;
            let mut depth = 1usize;
            while depth > 0 {
                match self.next() {
                    Some(MTok::LBracket) => depth += 1,
                    Some(MTok::RBracket) => depth -= 1,
                    Some(_) => {}
                    None => {
                        return Err(SessionError::syntax(
                            "matrix expression: unbalanced brackets",
                        ));
                    }
                }
            }
            let open_byte = self.toks[open_tok].end;
            let close_byte = self.toks[self.pos - 1].start;
            let inner = &self.text[open_byte..close_byte];
            let cell = matrix_element_inner(self.session, m, inner, self.forbid_dataset_var)?;
            return Ok(MVal::Scalar(cell));
        }
        let is_empty_mat = m.rows == 0 || m.cols == 0;
        self.expect(&MTok::LBracket)?;
        let row_raw = self.parse_raw_axis()?;
        self.expect(&MTok::Comma)?;
        let col_raw = self.parse_raw_axis()?;
        self.expect(&MTok::RBracket)?;
        // Phase 1 (black-box Stata 19.5): type-check all parsed endpoints across both axes first
        // (`M5[0.."noeq:", Bn]`, `M5["nosuch"..Bn, 1]`, `V0[Bn..1, 1]` -> r(109)).
        Self::check_raw_axis_types(&row_raw)?;
        Self::check_raw_axis_types(&col_raw)?;
        // Phase 2: resolve string stripe and equation endpoints across both axes before checking
        // `is_empty_mat` or numeric bounds (`M5[0.."noeq:", 1]` / `M5[0..1, "noeq:"]` /
        // `V0[0.."noeq:", 1]` -> r(303); `M5[99.."nosuch", 1]` / `M5[0..1, "nosuch"]` -> r(111);
        // `M5[0.."eq2:", 1]` -> r(198)).
        let row_res = Self::resolve_axis_strings(row_raw, &m.row_stripes)?;
        let col_res = Self::resolve_axis_strings(col_raw, &m.col_stripes)?;
        // A plain numeric single-element subscript `A[i,j]` (no `..`, `...`, or string-valued
        // stripe/equation expression) is a scalar: lone numeric indices truncate (`Bn[1.6, 1]` ->
        // row 1, `Bn[0.6, 1]` -> `.`), its 1 x 1 result has default names (`r1`/`c1`), and an
        // out-of-range, missing, or 0x0 element reads as `.`.
        // Whenever either axis enters submatrix mode (`..`, `...`, or a string-valued subscript),
        // lone numeric indices on the other axis round (`raw.round()`, e.g. `Bn[1.6, 1..2]` ->
        // row 2, `Bn[0.5, "ca"]` -> row 1, `Bn[2.5, "ca"]` -> `r(503)`), and any non-range missing
        // value selects every row/column.
        if let (ResolvedAxis::LoneNum(r_raw), ResolvedAxis::LoneNum(c_raw)) = (&row_res, &col_res) {
            let trunc_idx = |raw: f64, len: usize| -> Option<usize> {
                let v = raw.trunc();
                (v >= 1.0 && v <= len as f64).then(|| v as usize - 1)
            };
            let cell = match (trunc_idx(*r_raw, m.rows), trunc_idx(*c_raw, m.cols)) {
                (Some(r), Some(c)) => m.values[r * m.cols + c],
                _ => MatrixCell::Missing(crate::session::StataMissing::Dot),
            };
            return Ok(MVal::Scalar(cell));
        }
        // Phase 3: finalize numeric bounds, missing endpoints, and `is_empty_mat` (`r(111)`).
        let rows = Self::finalize_sub_axis(row_res, m.rows, is_empty_mat)?;
        let cols = Self::finalize_sub_axis(col_res, m.cols, is_empty_mat)?;
        // Cells are copied as-is, so extended missing values (`.a`) keep their code.
        let mut cells = Vec::with_capacity(rows.len() * cols.len());
        for &r in &rows {
            for &c in &cols {
                cells.push(m.values[r * m.cols + c]);
            }
        }
        let mut row_stripes: Vec<(String, String)> =
            rows.iter().map(|&r| m.row_stripes[r].clone()).collect();
        let mut col_stripes: Vec<(String, String)> =
            cols.iter().map(|&c| m.col_stripes[c].clone()).collect();
        normalize_sliced_bn_stripes(&mut row_stripes, &m.row_stripes);
        normalize_sliced_bn_stripes(&mut col_stripes, &m.col_stripes);
        let part = StataMatrix::new(rows.len(), cols.len(), row_stripes, col_stripes, cells);
        let part = part.with_notes(&m.notes.rows, &m.notes.cols);
        Ok(MVal::computed(part))
    }

    fn parse_raw_axis(&mut self) -> Result<RawAxis<'a>, SessionError> {
        let atom_start = self.pos;
        let start = self.logical_or()?;
        let atom_end = self.pos;
        let start_is_bare_dot = atom_end == atom_start + 1
            && matches!(self.toks[atom_start].tok, MTok::Num(v) if v.is_nan());
        if self.peek() == Some(&MTok::DotDot) {
            self.pos += 1;
            if start_is_bare_dot {
                return self.parse_bare_dot_dotdot();
            }
            if matches!(self.peek(), None | Some(MTok::Comma | MTok::RBracket)) {
                return Err(SessionError::syntax("invalid syntax"));
            }
            let end = self.logical_or()?;
            if self.peek() == Some(&MTok::DotDot) {
                if matches!(self.peek_at(1), None | Some(MTok::Comma | MTok::RBracket)) {
                    return Err(SessionError::syntax("invalid syntax"));
                }
                return Err(SessionError::runtime(111, "invalid subscript"));
            }
            return Ok(RawAxis::Range { start, end });
        }
        Ok(RawAxis::Single(start))
    }

    /// Parse the RHS of bare `. .. <rhs>` (including leading `...<rhs>` / `....` / `....6` / `.....`).
    /// Black-box Stata 19.5 validates this at parse time before Phase 1/2/other-axis errors:
    /// - `(` directly after `..` -> `r(133)` (`unknown function ..()`)
    /// - Empty (`,` / `]` / EOF) -> `r(198)`
    /// - Leading `.`-prefixed missing or decimal fraction (`.`, `.a`, `.5`, `....6`, `. == .`,
    ///   `. + 1`, excluding malformed `.e1`/`.ab`) -> `Range(., end)` (missing `end` gives full
    ///   axis, finite `end` gives `r(503)` in matrix context)
    /// - Integer literal (`1`) or a signed number (`-1.5`, `+sc`, `-(1)`) -> `r(198)`; a signed
    ///   matrix or string -> `r(109)`
    /// - Non-integer numeric (`1.5`) or anything else (`"noeq:"`, `sc_miss`, `..`, `.e1`) -> `r(111)`
    fn parse_bare_dot_dotdot(&mut self) -> Result<RawAxis<'a>, SessionError> {
        match self.peek() {
            Some(MTok::LParen) => Err(SessionError::runtime(133, "unknown function ..()")),
            None | Some(MTok::Comma | MTok::RBracket) => {
                Err(SessionError::syntax("invalid syntax"))
            }
            Some(MTok::Miss(_)) => {
                let end = self.logical_or()?;
                if self.peek() == Some(&MTok::DotDot) {
                    return Err(SessionError::runtime(111, "invalid subscript"));
                }
                Ok(RawAxis::Range {
                    start: MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)),
                    end,
                })
            }
            Some(MTok::Num(_)) => {
                let tok = &self.toks[self.pos];
                let slice = &self.text[tok.start..tok.end];
                if slice.starts_with('.') {
                    if slice == "."
                        && self.toks.get(self.pos + 1).is_some_and(|next| {
                            next.start == tok.end && matches!(next.tok, MTok::Ident(_))
                        })
                    {
                        return Err(SessionError::runtime(111, "invalid subscript"));
                    }
                    let end = self.logical_or()?;
                    if self.peek() == Some(&MTok::DotDot) {
                        return Err(SessionError::runtime(111, "invalid subscript"));
                    }
                    return Ok(RawAxis::Range {
                        start: MVal::Scalar(MatrixCell::Missing(StataMissing::Dot)),
                        end,
                    });
                }
                if slice.bytes().all(|b| b.is_ascii_digit()) {
                    Err(SessionError::syntax("invalid syntax"))
                } else {
                    Err(SessionError::runtime(111, "invalid subscript"))
                }
            }
            Some(MTok::Minus | MTok::Plus) => {
                self.pos += 1;
                match self.logical_or()? {
                    MVal::Scalar(_) => Err(SessionError::syntax("invalid syntax")),
                    _ => Err(SessionError::type_mismatch("type mismatch")),
                }
            }
            _ => Err(SessionError::runtime(111, "invalid subscript")),
        }
    }

    fn check_raw_axis_types(axis: &RawAxis) -> Result<(), SessionError> {
        let check = |v: &MVal| match v {
            MVal::Matrix(_) | MVal::UndefNullmat(_) => {
                Err(SessionError::type_mismatch("type mismatch"))
            }
            MVal::Scalar(_) | MVal::String(_) => Ok(()),
        };
        match axis {
            RawAxis::Single(v) => check(v),
            RawAxis::Range { start, end } => {
                check(start)?;
                check(end)
            }
        }
    }

    /// Resolve a string or numeric range endpoint against `stripes` (black-box Stata 19.5:
    /// an equation string `"eq:"` or `""`/`" "` resolves via `equation_slice_indices` — missing
    /// equation raises `r(303)` / `#0:` raises `r(111)`, a singleton 1-stripe equation is accepted
    /// as an endpoint, and a multi-stripe or empty equation raises `r(198)`).
    fn resolve_endpoint(
        val: MVal,
        stripes: &[(String, String)],
        round: bool,
    ) -> Result<Option<usize>, SessionError> {
        match val {
            MVal::String(name) => {
                if is_eq_slice_spec(&name) {
                    let idxs = equation_slice_indices(stripes, &name).expect("eq slice")?;
                    if idxs.len() == 1 {
                        return Ok(Some(idxs[0]));
                    }
                    return Err(SessionError::syntax(format!(
                        "equation subscript `{name}` not allowed in range"
                    )));
                }
                stripe_index_exact(stripes, &name)
                    .map(Some)
                    .ok_or_else(|| SessionError::runtime(111, format!("{name} not found")))
            }
            MVal::Scalar(c) => {
                let raw = cell_value(&c);
                let v = if round { raw.round() } else { raw.trunc() };
                if !(v >= 1.0 && v <= stripes.len() as f64) {
                    Ok(None)
                } else {
                    Ok(Some(v as usize - 1))
                }
            }
            MVal::Matrix(_) | MVal::UndefNullmat(_) => {
                Err(SessionError::type_mismatch("type mismatch"))
            }
        }
    }

    fn resolve_axis_strings(
        raw: RawAxis,
        stripes: &[(String, String)],
    ) -> Result<ResolvedAxis, SessionError> {
        match raw {
            RawAxis::Single(val) => match val {
                MVal::String(name) => {
                    if is_eq_slice_spec(&name) {
                        let indices = equation_slice_indices(stripes, &name).expect("eq slice")?;
                        return Ok(ResolvedAxis::EqSlice(indices));
                    }
                    let idx = stripe_index_exact(stripes, &name)
                        .ok_or_else(|| SessionError::runtime(111, format!("{name} not found")))?;
                    Ok(ResolvedAxis::SingleStripe(idx))
                }
                MVal::Scalar(c) => Ok(ResolvedAxis::LoneNum(cell_value(&c))),
                MVal::Matrix(_) | MVal::UndefNullmat(_) => {
                    Err(SessionError::type_mismatch("type mismatch"))
                }
            },
            RawAxis::Range { start, end } => {
                let start_is_missing = matches!(&start, MVal::Scalar(MatrixCell::Missing(_)));
                let end_is_missing = matches!(&end, MVal::Scalar(MatrixCell::Missing(_)));
                let start_idx = Self::resolve_endpoint(start, stripes, true)?;
                let end_idx = Self::resolve_endpoint(end, stripes, true)?;
                Ok(ResolvedAxis::Range {
                    start_idx,
                    end_idx,
                    start_is_missing,
                    end_is_missing,
                })
            }
        }
    }

    fn finalize_sub_axis(
        axis: ResolvedAxis,
        len: usize,
        is_empty_mat: bool,
    ) -> Result<Vec<usize>, SessionError> {
        let invalid = || SessionError::runtime(503, "subscript invalid");
        match axis {
            ResolvedAxis::EqSlice(idxs) => {
                if is_empty_mat {
                    return Err(SessionError::runtime(111, "matrix not found"));
                }
                Ok(idxs)
            }
            ResolvedAxis::SingleStripe(idx) => {
                if is_empty_mat {
                    return Err(SessionError::runtime(111, "matrix not found"));
                }
                Ok(vec![idx])
            }
            ResolvedAxis::LoneNum(raw) => {
                if is_empty_mat {
                    return Err(SessionError::runtime(111, "matrix not found"));
                }
                if !raw.is_finite() {
                    return Ok((0..len).collect());
                }
                let v = raw.round();
                if v >= 1.0 && v <= len as f64 {
                    Ok(vec![v as usize - 1])
                } else {
                    Err(invalid())
                }
            }
            ResolvedAxis::Range {
                start_idx,
                end_idx,
                start_is_missing,
                end_is_missing,
            } => {
                if start_is_missing {
                    if end_is_missing {
                        if is_empty_mat {
                            return Err(SessionError::runtime(111, "matrix not found"));
                        }
                        return Ok((0..len).collect());
                    }
                    return Err(invalid());
                }
                if is_empty_mat {
                    return Err(SessionError::runtime(111, "matrix not found"));
                }
                let s = start_idx.ok_or_else(invalid)?;
                let e = if end_is_missing {
                    len - 1
                } else {
                    end_idx.ok_or_else(invalid)?
                };
                if e < s {
                    return Err(invalid());
                }
                Ok((s..=e).collect())
            }
        }
    }
}

enum RawAxis<'a> {
    Single(MVal<'a>),
    Range { start: MVal<'a>, end: MVal<'a> },
}

enum ResolvedAxis {
    LoneNum(f64),
    SingleStripe(usize),
    EqSlice(Vec<usize>),
    Range {
        start_idx: Option<usize>,
        end_idx: Option<usize>,
        start_is_missing: bool,
        end_is_missing: bool,
    },
}

/// Evaluate a scalar-context `diag0cnt(...)` / `mreldif(...)` argument using `MParser` in
/// no-dataset-variable, no-matrix-operators mode (matches Stata 19.5's `matrix > scalar`
/// namespace while allowing bare/parenthesized matrix references and scalar element lookups).
fn eval_scalar_matrix_arg<'a>(
    session: &'a StataSession,
    text: &str,
    func: &str,
) -> Result<MVal<'a>, SessionError> {
    if let Some(err) = check_scalar_transpose_quote_err(text, false) {
        return Err(err);
    }
    let text = &*normalize_operands(text, true)?;
    let toks = mtokenize(text)?;
    if toks.is_empty() {
        return Err(SessionError::syntax(format!("{func}(): invalid argument")));
    }
    let mut p = MParser {
        session,
        returns: session.pending_r_returns(),
        text,
        toks,
        pos: 0,
        forbid_dataset_var: true,
        forbid_matrix_ops: true,
    };
    let val = p.logical_or()?;
    if p.pos != p.toks.len() {
        if matches!(p.peek(), Some(MTok::Comma | MTok::Backslash | MTok::DotDot)) {
            return Err(SessionError::runtime(111, "invalid matrix expression"));
        }
        return Err(SessionError::syntax("invalid syntax"));
    }
    Ok(val)
}

/// Evaluate a matrix expression, or read the matrix `e(b)` or `r(table)`, where a command takes
/// one. `return(name)` is known to `matrix X = ...` only (black-box Stata 19.5: `: colnames
/// (return(b))` is r(111)).
pub fn eval_matrix_expr(session: &StataSession, text: &str) -> Result<StataMatrix, SessionError> {
    if text.contains("return") {
        let toks = mtokenize(&normalize_operands(text, false)?)?;
        let is_return = |pair: &[SpannedTok]| {
            matches!(&pair[0].tok, MTok::Ident(name) if name == "return")
                && pair[1].tok == MTok::LParen
        };
        if toks.windows(2).any(is_return) {
            return Err(SessionError::runtime(
                111,
                format!("{} not found", text.trim()),
            ));
        }
    }
    matrix_expression(session, text, session.pending_r_returns())
}

/// Evaluate a matrix expression (`(1,2\3,4)`, `A*B'`, `inv(X'X)`, `e(b)`, ...), in which
/// `return(name)` reads `returns`.
fn matrix_expression(
    session: &StataSession,
    text: &str,
    returns: Option<&crate::session::ReturnStore>,
) -> Result<StataMatrix, SessionError> {
    let text = &*normalize_operands(text, false)?;
    let toks = mtokenize(text)?;
    if toks.is_empty() {
        return Err(SessionError::syntax("matrix expression required"));
    }
    let mut p = MParser {
        session,
        returns,
        text,
        toks,
        pos: 0,
        forbid_dataset_var: false,
        forbid_matrix_ops: false,
    };
    let val = p.rowlist()?;
    p.end()?;
    let mut m = name_literal_positions(val.into_matrix()?.into_owned());
    m.notes.settle(&m.row_stripes, &m.col_stripes);
    Ok(m)
}

// =============================================================================================
// `matrix` command
// =============================================================================================

fn check_matrix_name(name: &str) -> Result<(), SessionError> {
    if is_valid_stata_name(name) && name.len() <= 32 {
        Ok(())
    } else {
        Err(SessionError::runtime(198, format!("{name} invalid name")))
    }
}

/// Find the top-level assignment `=` outside quotes, compound quotes, `(...)`, and `[...]`,
/// ignoring relational `==`, `!=`, `~=`, `<=`, `>=`.
fn find_top_level_eq(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            match bytes[i] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                b'=' if depth == 0 => {
                    let prev = i.checked_sub(1).and_then(|k| bytes.get(k).copied());
                    let next = bytes.get(i + 1).copied();
                    if !matches!(prev, Some(b'=' | b'!' | b'~' | b'<' | b'>')) && next != Some(b'=')
                    {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Evaluate a numeric LHS subscript of `matrix A[i,j] = exp` before RHS / matrix lookup
/// (black-box Stata 19.5: range dots raise `r(198)`, string / bare matrix / `e(b)` / `fn(Matrix)`
/// raise `r(109)`, missing or rounded `< 1` immediately raises `r(503)` before RHS evaluation and
/// target lookup; only upper-bound `>= dim` waits until after target lookup).
fn lhs_subscript_value(session: &StataSession, raw: &str) -> Result<usize, SessionError> {
    let raw = raw.trim();
    if raw.is_empty() || has_top_range_dots(raw) {
        return Err(SessionError::syntax(
            "matrix element assignment requires numeric [row,col]",
        ));
    }
    if is_matrix_return_ref(session, raw) {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    if raw.bytes().all(|b| b.is_ascii_digit())
        && let Ok(idx) = raw.parse::<usize>()
    {
        return if idx >= 1 {
            Ok(idx - 1)
        } else {
            Err(SessionError::runtime(503, "subscript invalid"))
        };
    }
    let rewritten;
    let expr_text = if has_matrix_ref_candidate(session, raw) {
        const HEAD: &str = "display ";
        let stmt = format!("{HEAD}{raw}");
        if let Some(r) = rewrite_statement_refs(session, &stmt)? {
            rewritten = r.strip_prefix(HEAD).unwrap_or(&r).to_string();
            rewritten.as_str()
        } else {
            raw
        }
    } else {
        raw
    };
    if let Some(er_err) = check_e_r_matrix_ref_err(session, expr_text) {
        return Err(er_err);
    }
    let scalar = match eval_scalar_expr(session, expr_text) {
        Ok(s) => s,
        Err(err) => {
            if let Some(mat_err) = check_scalar_subscript_matrix_err(session, raw) {
                return Err(mat_err);
            }
            return Err(err);
        }
    };
    match scalar {
        StataScalar::Float(v) => {
            let idx = v.round();
            if !idx.is_finite() || idx < 1.0 {
                Err(SessionError::runtime(503, "subscript invalid"))
            } else if idx > usize::MAX as f64 {
                Ok(usize::MAX)
            } else {
                Ok(idx as usize - 1)
            }
        }
        StataScalar::Missing(_) => Err(SessionError::runtime(503, "subscript invalid")),
        StataScalar::String(_) => Err(SessionError::type_mismatch("type mismatch")),
    }
}

fn resolve_lhs_bound(idx: usize, dim: usize) -> Result<usize, SessionError> {
    if idx < dim {
        Ok(idx)
    } else {
        Err(SessionError::runtime(503, "subscript invalid"))
    }
}

/// Execute `matrix <subcommand>` / `matrix [define] A = expr` / `matrix A[i,j] = exp`.
pub fn exec_matrix(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    let word_end = rest
        .find(|c: char| c.is_whitespace() || c == '=' || c == '[')
        .unwrap_or(rest.len());
    let raw_sub = &rest[..word_end];
    let mut sub_buf = [0u8; 16];
    let sub_owned;
    let sub: &str = if !raw_sub.bytes().any(|b| b.is_ascii_uppercase()) {
        raw_sub
    } else if raw_sub.len() <= sub_buf.len() {
        for (dst, &b) in sub_buf.iter_mut().zip(raw_sub.as_bytes()) {
            *dst = b.to_ascii_lowercase();
        }
        std::str::from_utf8(&sub_buf[..raw_sub.len()]).expect("valid utf8")
    } else {
        sub_owned = raw_sub.to_ascii_lowercase();
        sub_owned.as_str()
    };
    let tail = rest[word_end..].trim_start();
    let is_assign = tail.starts_with('=') || tail.starts_with('[');
    match sub {
        "def" | "defi" | "defin" | "define" if !is_assign => matrix_assign(session, tail),
        "in" | "inp" | "inpu" | "input" if !is_assign => matrix_input(session, tail),
        "l" | "li" | "lis" | "list" if !is_assign && !tail.is_empty() => matrix_list(session, tail),
        "drop" if !is_assign => {
            for name in tail.split_whitespace() {
                if name == "_all" {
                    session.clear_matrices();
                } else if session.remove_matrix(name).is_none() {
                    return Err(SessionError::runtime(
                        111,
                        format!("matrix {name} not found"),
                    ));
                }
            }
            Ok(())
        }
        "dir" if tail.is_empty() => {
            let lines: Vec<String> = session
                .matrices()
                .iter()
                .map(|(name, m)| format!("{name:>12}[{},{}]", m.rows, m.cols))
                .collect();
            for line in lines {
                session.write_output_line(&line);
            }
            Ok(())
        }
        "rename" | "ren" if !is_assign => {
            let names: Vec<&str> = tail.split_whitespace().collect();
            if names.len() != 2 {
                return Err(SessionError::syntax("matrix rename old new"));
            }
            check_matrix_name(names[1])?;
            let m = session.remove_matrix(names[0]).ok_or_else(|| {
                SessionError::runtime(111, format!("matrix {} not found", names[0]))
            })?;
            session.set_matrix(names[1], m);
            Ok(())
        }
        // Black-box Stata 19.5: `rown`, `coln`, `rowe` and `cole` are the shortest forms.
        _ if !is_assign
            && sub.len() >= 4
            && ["rownames", "colnames", "roweq", "coleq"]
                .iter()
                .any(|full| full.starts_with(sub)) =>
        {
            matrix_names(session, sub, tail)
        }
        "ac" | "acc" | "accu" | "accum" if !is_assign => matrix_accum(session, tail),
        "veca" | "vecac" | "vecacc" | "vecaccu" | "vecaccum" if !is_assign => {
            matrix_vecaccum(session, tail)
        }
        "sco" | "scor" | "score" if !is_assign => matrix_score(session, tail),
        "symeigen" if !is_assign => matrix_symeigen(session, tail),
        "eigenvalues" if !is_assign => matrix_eigenvalues(session, tail),
        "glsaccum" | "opaccum" | "svd" | "dissimilarity" if !is_assign => {
            Err(SessionError::not_implemented(format!("matrix {sub}")))
        }
        _ => matrix_assign(session, rest),
    }
}

fn matrix_assign(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let Some(eq) = find_top_level_eq(text) else {
        return Err(SessionError::syntax(format!(
            "matrix: invalid syntax `{text}`"
        )));
    };
    let lhs = text[..eq].trim();
    let rhs = text[eq + 1..].trim();
    if let Some(open) = lhs.find('[') {
        // Element / submatrix assignment `matrix A[i,j] = matrix_exp`.
        // Exact Stata 19.5 evaluation order: (1) target matrix name (`r(198)`), (2) split `[r, c]`
        // into 2 non-range subscripts and evaluate `r, c` to numeric scalars (`r(198)`/`r(111)`/
        // `r(109)`), (3) evaluate RHS, (4) look up `session.matrix(name)` (`r(111)`), (5) check
        // `1..=dim` bounds and submatrix block fit (`r(503)`).
        let name = lhs[..open].trim();
        check_matrix_name(name)?;
        let Some(inner) = lhs[open + 1..].strip_suffix(']') else {
            return Err(SessionError::syntax(format!(
                "matrix: invalid syntax `{text}`"
            )));
        };
        let (r_raw, c_raw) = if !inner
            .bytes()
            .any(|b| matches!(b, b'"' | b'(' | b')' | b'[' | b']'))
            && let Some((left, right)) = inner.split_once(',')
            && !right.contains(',')
        {
            (
                lhs_subscript_value(session, left)?,
                lhs_subscript_value(session, right)?,
            )
        } else {
            let parts = split_top_commas(&normalize_operands(inner, false)?);
            if parts.len() < 2 {
                // `A[1] = 5` and `A[] = 5`.
                return Err(unbalanced());
            }
            if parts.len() != 2 {
                return Err(SessionError::syntax(
                    "matrix element assignment requires [row,col]",
                ));
            }
            (
                lhs_subscript_value(session, &parts[0])?,
                lhs_subscript_value(session, &parts[1])?,
            )
        };
        let fast_cell = fast_element_cell(session, rhs)?;
        let rhs_mat = if fast_cell.is_none() {
            Some(matrix_expression(
                session,
                rhs,
                session.pending_r_returns(),
            )?)
        } else {
            None
        };
        let (r, c, m_rows, m_cols) = {
            let m = session
                .matrix(name)
                .ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))?;
            if m.rows == 0 || m.cols == 0 {
                return Err(SessionError::runtime(
                    111,
                    format!("matrix {name} not found"),
                ));
            }
            let r = resolve_lhs_bound(r_raw, m.rows)?;
            let c = resolve_lhs_bound(c_raw, m.cols)?;
            (r, c, m.rows, m.cols)
        };
        if let Some(cell) = fast_cell {
            let m = session.matrix_mut(name).expect("matrix checked above");
            m.values[r * m.cols + c] = cell;
            return Ok(());
        }
        let value = rhs_mat.expect("evaluated above");
        if r + value.rows > m_rows || c + value.cols > m_cols {
            return Err(conformability());
        }
        let m = session.matrix_mut(name).expect("matrix checked above");
        for i in 0..value.rows {
            for j in 0..value.cols {
                m.values[(r + i) * m.cols + c + j] = value.values[i * value.cols + j];
            }
        }
        return Ok(());
    }
    check_matrix_name(lhs)?;
    let m = match rows_to_append(session, lhs, rhs)? {
        Some(added) => {
            let old = session.matrix_mut(lhs).expect("the matrix that grows");
            let empty = StataMatrix::new(0, 0, Vec::new(), Vec::new(), Vec::new());
            let mut grown = std::mem::replace(old, empty);
            if added.rows > 0 {
                let had_lost_rows =
                    matches!(grown.notes.rows, crate::estimation::result::NameNotes::Lost);
                grown.notes.rows = grown.notes.rows.join(&added.notes.rows, &added.row_stripes);
                if grown.notes.rows.is_unknown() {
                    grown.notes.rows = if had_lost_rows {
                        crate::estimation::result::NameNotes::Lost
                    } else {
                        crate::estimation::result::NameNotes::by_hand(&added.row_stripes)
                    };
                }
                grown.rows += added.rows;
                grown.values.extend(added.values);
                grown.row_stripes.extend(added.row_stripes);
            }
            name_literal_positions(grown)
        }
        None => matrix_expression(session, rhs, session.pending_r_returns())?,
    };
    session.set_matrix(lhs, m);
    Ok(())
}

/// The rows behind the backslash in `matrix name = nullmat(name) \ rows` and
/// `matrix name = name \ rows`, also in parentheses; `None` for every other expression.
///
/// Programs collect their results this way, one row after the other. [`vjoin`] would copy all earlier
/// rows and their names each time.
fn rows_to_append(
    session: &StataSession,
    name: &str,
    text: &str,
) -> Result<Option<StataMatrix>, SessionError> {
    let first = text.trim_start_matches(|c: char| c == '(' || c.is_ascii_whitespace());
    if !first.starts_with(name) && !first.starts_with("nullmat") {
        return Ok(None);
    }
    let text = &*normalize_operands(text, false)?;
    let toks = mtokenize(text)?;
    let is_name = |tok: &SpannedTok| matches!(&tok.tok, MTok::Ident(ident) if ident == name);
    let groups = (toks.iter())
        .take_while(|tok| tok.tok == MTok::LParen)
        .count();
    let start = match &toks[groups..] {
        [matrix, join, ..] if is_name(matrix) && join.tok == MTok::Backslash => groups + 2,
        [function, open, matrix, close, join, ..]
            if matches!(&function.tok, MTok::Ident(ident) if ident == "nullmat")
                && function.end == open.start
                && open.tok == MTok::LParen
                && is_name(matrix)
                && close.tok == MTok::RParen
                && join.tok == MTok::Backslash =>
        {
            groups + 5
        }
        _ => return Ok(None),
    };
    // One list of columns up to the end of the groups, and nothing behind them.
    let mut depth = 0_usize;
    for (at, tok) in toks.iter().enumerate().skip(start) {
        match tok.tok {
            MTok::LParen | MTok::LBracket => depth += 1,
            MTok::RParen | MTok::RBracket if depth > 0 => depth -= 1,
            MTok::RParen if at + groups >= toks.len() => break,
            MTok::RParen | MTok::RBracket => return Ok(None),
            MTok::Backslash if depth == 0 => return Ok(None),
            _ => {}
        }
    }
    let Some(columns) = (session.matrix(name))
        .filter(|matrix| matrix.rows > 0 && matrix.cols > 0)
        .map(|matrix| matrix.cols)
    else {
        return Ok(None);
    };
    let mut p = MParser {
        session,
        returns: session.pending_r_returns(),
        text,
        toks,
        pos: start,
        forbid_dataset_var: false,
        forbid_matrix_ops: false,
    };
    let rows = match p.collist()? {
        MVal::UndefNullmat(_) => StataMatrix::new(0, 0, Vec::new(), Vec::new(), Vec::new()),
        rows => rows.into_matrix()?.into_owned(),
    };
    if (rows.rows, rows.cols) != (0, 0) && rows.cols != columns {
        return Err(conformability());
    }
    for _ in 0..groups {
        if p.peek() == Some(&MTok::DotDot) {
            return Err(SessionError::runtime(111, "invalid matrix expression"));
        }
        p.expect(&MTok::RParen)?;
    }
    p.end()?;
    Ok(Some(rows))
}

/// Zero-alloc fast path for plain numeric/missing literals and non-matrix `r(name)` / `e(name)`
/// returns on `matrix A[i,j] = rhs`. Returns `Ok(None)` for any matrix-valued or compound
/// expression so [`eval_matrix_expr`] handles it uniformly.
fn fast_element_cell(
    session: &StataSession,
    rhs: &str,
) -> Result<Option<MatrixCell>, SessionError> {
    let bytes = rhs.as_bytes();
    let Some(&first) = bytes.first() else {
        return Ok(None);
    };
    if first.is_ascii_digit() || first == b'-' || first == b'.' {
        if rhs == "." {
            return Ok(Some(MatrixCell::Missing(StataMissing::Dot)));
        }
        if bytes.len() == 2
            && first == b'.'
            && bytes[1].is_ascii_lowercase()
            && let Some(code) = StataMissing::parse_tag(rhs)
        {
            return Ok(Some(MatrixCell::Missing(code)));
        }
        if !bytes.iter().any(|b| {
            b.is_ascii_whitespace()
                || matches!(
                    b,
                    b'(' | b')'
                        | b'['
                        | b']'
                        | b','
                        | b'\\'
                        | b'\''
                        | b'='
                        | b'<'
                        | b'>'
                        | b'!'
                        | b'~'
                        | b'&'
                        | b'|'
                        | b'^'
                        | b'*'
                        | b'/'
                        | b'#'
                )
        }) && let Ok(v) = rhs.parse::<f64>()
            && v.is_finite()
        {
            return Ok(Some(to_cell(v)));
        }
    } else if matches!(first, b'r' | b'e') && bytes.get(1) == Some(&b'(') && rhs.ends_with(')') {
        let inner = rhs[2..rhs.len() - 1].trim();
        if is_valid_stata_name(inner) {
            let store = if first == b'r' {
                session.r_returns()
            } else {
                session.e_returns()
            };
            if store.get_matrix(inner).is_some() || (first == b'e' && matches!(inner, "b" | "V")) {
                return Ok(None);
            }
            return match store.get_value(inner) {
                Some(StataScalar::Float(v)) => Ok(Some(to_cell(v))),
                Some(StataScalar::Missing(code)) => Ok(Some(MatrixCell::Missing(code))),
                Some(StataScalar::String(_)) => Err(SessionError::type_mismatch("type mismatch")),
                None => Ok(Some(MatrixCell::Missing(StataMissing::Dot))),
            };
        }
    }
    Ok(None)
}

fn matrix_input(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let Some(eq) = text.find('=') else {
        return Err(SessionError::syntax("matrix input name = (...)"));
    };
    let name = text[..eq].trim();
    check_matrix_name(name)?;
    let body = text[eq + 1..].trim();
    let inner = body
        .strip_prefix('(')
        .and_then(|b| b.strip_suffix(')'))
        .ok_or_else(|| SessionError::syntax("matrix input requires (...)"))?;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for row in inner.split('\\') {
        let vals = row
            .replace(',', " ")
            .split_whitespace()
            .map(|t| {
                if t == "." {
                    Ok(f64::NAN)
                } else {
                    t.parse::<f64>().map_err(|_| {
                        SessionError::syntax(format!("matrix input: invalid number `{t}`"))
                    })
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        rows.push(vals);
    }
    let cols = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|r| r.len() != cols) {
        return Err(conformability());
    }
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    session.set_matrix(name, mat_default(rows.len(), cols, &flat));
    Ok(())
}

/// A matrix stripe name as Stata stores it. Black-box Stata 19.5: an optional `eq:` prefix plus
/// a single valid Unicode Stata identifier followed by whitespace and one balanced parenthesized
/// group with no internal whitespace (empty allowed) loses its whitespace (`"Beta (medium)"` ->
/// `Beta(medium)`, `"año (z)"` -> `año(z)`, `"eq:Age (years)"` -> `eq:Age(years)`, `"eq: (c)"` ->
/// `eq:(c)`, `"a (b,c)"` -> `a(b,c)`, `"Beta ()"` -> `Beta()`, `"a ( b)"` -> `a(b)`,
/// `"x (y+z)"` -> `x(y+z)`); multi-word labels, leading/trailing whitespace, and every other name
/// are kept verbatim (`"Milk per cow (liters)"`, `"Beta (med 1)"`, `"foo-bar (baz)"`,
/// `"1a (b)"`, `"f( x )"`, `"a (b) (c)"`, `"x (y) "`, `"a (b"`, `"u )"`, `"a  b c"`).
#[must_use]
pub fn normalize_stripe_name(name: &str) -> String {
    fn is_ident(s: &str) -> bool {
        let mut chars = s.chars();
        chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
            && chars.all(|c| c.is_alphanumeric() || c == '_')
    }
    fn has_alpha_dot_alpha(s: &str) -> bool {
        let chars: Vec<char> = s.chars().collect();
        chars.windows(3).any(|w| {
            w[1] == '.'
                && (w[0].is_alphabetic() || w[0] == '_')
                && (w[2].is_alphabetic() || w[2] == '_')
        })
    }
    fn collapse_paren_name(s: &str, allow_colon: bool) -> String {
        if s.starts_with(|c: char| c.is_ascii_whitespace()) {
            return s.to_string();
        }
        let Some(body) = s.strip_suffix(')') else {
            return s.to_string();
        };
        let Some(open) = body.find('(') else {
            return s.to_string();
        };
        let prefix = &body[..open];
        if !prefix.ends_with(|c: char| c.is_ascii_whitespace()) {
            return s.to_string();
        }
        let ident = prefix.trim_end_matches(|c: char| c.is_ascii_whitespace());
        if !is_ident(ident) {
            return s.to_string();
        }
        let inside = &body[open + 1..];
        if inside.is_empty() {
            return format!("{ident}()");
        }
        if inside.ends_with(|c: char| c.is_ascii_whitespace())
            || inside.contains(['(', ')', '*', '@', '|', '<', '>'])
            || (!allow_colon && inside.contains(':'))
        {
            return s.to_string();
        }
        let parts: Vec<&str> = inside.split(',').collect();
        let mut cleaned: Vec<&str> = Vec::with_capacity(parts.len());
        for &part in &parts {
            let pt = part.trim_start_matches(|c: char| c.is_ascii_whitespace());
            if pt.is_empty()
                || pt.ends_with(|c: char| c.is_ascii_whitespace())
                || pt.bytes().any(|b| b.is_ascii_whitespace())
            {
                return s.to_string();
            }
            if pt.contains('.')
                && (parts.len() > 1 || pt.starts_with('.') || has_alpha_dot_alpha(pt))
            {
                return s.to_string();
            }
            cleaned.push(pt);
        }
        format!("{ident}({})", cleaned.join(","))
    }

    let first_paren = name.find('(');
    if let Some(colon) = name.find(':')
        && first_paren.is_none_or(|p| colon < p)
    {
        let eq = &name[..colon];
        let rhs = &name[colon + 1..];
        if rhs.starts_with(|c: char| c.is_ascii_whitespace()) {
            let trimmed = rhs.trim_start_matches(|c: char| c.is_ascii_whitespace());
            return format!("{eq}:{trimmed}");
        }
        return format!("{eq}:{}", collapse_paren_name(rhs, true));
    }
    collapse_paren_name(name, false)
}

fn matrix_names(session: &mut StataSession, sub: &str, text: &str) -> Result<(), SessionError> {
    let Some(eq) = text.find('=') else {
        return Err(SessionError::syntax(format!("matrix {sub} name = names")));
    };
    let name = text[..eq].trim();
    // A quoted name (`"min-c pvalue"`) is one name without its quotes.
    let names: Vec<String> = crate::commands::split_closed_tokens(text[eq + 1..].trim())?
        .iter()
        .map(|n| normalize_stripe_name(crate::runtime::macros::unquote_stata_literal(n)))
        .collect();
    let is_row = sub.starts_with("row");
    let is_eq = sub[3..].starts_with('e');
    let m = session
        .matrix_mut(name)
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))?;
    let (stripes, notes) = if is_row {
        (&mut m.row_stripes, &mut m.notes.rows)
    } else {
        (&mut m.col_stripes, &mut m.notes.cols)
    };
    // Fewer names than stripes repeat the last name (black-box Stata 19.5: `matrix rownames
    // A = a b` on 6 rows names them `a b b b b b`, and one equation name covers every stripe);
    // more names than stripes is a conformability error. No names change nothing.
    if names.is_empty() {
        return Ok(());
    }
    if names.len() > stripes.len() {
        return Err(conformability());
    }
    let last = names[names.len() - 1].clone();
    let names: Vec<String> = names
        .into_iter()
        .chain(std::iter::repeat(last))
        .take(stripes.len())
        .collect();
    if is_eq {
        for (s, n) in stripes.iter_mut().zip(&names) {
            let clean = n.split(':').next().unwrap_or(n);
            s.0 = if clean == "_" || clean.is_empty() {
                String::new()
            } else {
                clean.to_string()
            };
        }
    } else {
        // An equation-only name (`eq:`) keeps the stripe's name (black-box Stata 19.5:
        // `matrix colnames b = sa_0_1_.5:` after `d _cons` gives `sa_0_1_.5:d sa_0_1_.5:_cons`),
        // and the placeholder equation `_` clears the equation to empty (`""`). `/cut1` is the free
        // parameter `cut1` of the equation `/`.
        for (s, n) in stripes.iter_mut().zip(&names) {
            let parameter = n.strip_prefix('/').filter(|name| !name.is_empty());
            match n.split_once(':').or(parameter.map(|name| ("/", name))) {
                Some((e, nm)) => {
                    s.0 = if e == "_" {
                        String::new()
                    } else {
                        e.to_string()
                    };
                    if !nm.is_empty() {
                        s.1 = nm.to_string();
                    }
                }
                None => s.1 = n.clone(),
            }
        }
    }
    *notes = NameNotes::by_hand(stripes);
    Ok(())
}

fn fmt_cell(v: f64) -> String {
    if v.is_finite() {
        StataScalar::from_f64(v).to_macro_string()
    } else {
        ".".to_string()
    }
}

fn matrix_list(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let (main, _) = crate::commands::split_options(text);
    let name = main.trim();
    let m = command_matrix(session, name)?.clone();
    print_matrix(session, name, &m);
    Ok(())
}

/// `matlist matrix_exp [, options]`: display the value of a matrix expression (a matrix name,
/// a subscripted range such as `A[1..k, 1..6]`, or any expression `matrix define` accepts).
/// The display options (`format()`, `title()`, `nodotz`, ...) only change the layout and are
/// accepted without effect on the listing.
pub fn exec_matlist(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // The options start at the first comma outside brackets, parentheses and quotes (the
    // subscript `A[1..k, 1..6]` holds one).
    let mut depth = 0usize;
    let mut quoted = false;
    let mut cut = rest.len();
    for (i, c) in rest.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '(' | '[' if !quoted => depth += 1,
            ')' | ']' if !quoted => depth = depth.saturating_sub(1),
            ',' if !quoted && depth == 0 => {
                cut = i;
                break;
            }
            _ => {}
        }
    }
    let text = rest[..cut].trim();
    if text.is_empty() {
        return Err(SessionError::syntax("matrix expression required"));
    }
    // Black-box Stata 19.5: the results that a program is going to return are missing here.
    let m = matrix_expression(session, text, None)?;
    print_matrix(session, "", &m);
    Ok(())
}

fn print_matrix(session: &mut StataSession, name: &str, m: &StataMatrix) {
    let mut lines = if name.is_empty() {
        Vec::new()
    } else {
        vec![format!("{name}[{},{}]", m.rows, m.cols)]
    };
    let label = |s: &(String, String)| {
        if s.0.is_empty() {
            s.1.clone()
        } else {
            format!("{}:{}", s.0, s.1)
        }
    };
    let header: String = m
        .col_stripes
        .iter()
        .map(|s| format!("{:>11}", label(s)))
        .collect();
    lines.push(format!("{:13}{header}", ""));
    let v = mat_vals(m);
    for i in 0..m.rows {
        let row: String = (0..m.cols)
            .map(|j| format!("{:>11}", fmt_cell(v[i * m.cols + j])))
            .collect();
        lines.push(format!("{:>12} {row}", label(&m.row_stripes[i])));
    }
    for line in lines {
        session.write_output_line(&line);
    }
}

// =============================================================================================
// `matrix accum` / `matrix vecaccum` / `matrix score` / `matrix symeigen`
// =============================================================================================
//
// Black-box Stata 19.5 contracts:
// - `matrix accum A = varlist [if] [in] [weight] [, noconstant deviations means(M)]` forms
//   `X'WX` over the listwise-complete sample with `_cons` appended last unless `noconstant`.
//   `aweight`/`pweight` are normalized to sum to the observation count, `fweight`/`iweight` are
//   used as given; `r(N)` is the (weighted for `fw`/`iw`) observation count. Under
//   `deviations` every non-constant column is centered at its weighted mean while the `_cons`
//   row and column keep the raw weighted sums; `means(M)` is the `1 x k` row vector (row
//   `_cons`) of those means with `1` under `_cons`. Factor base levels stay as zero rows.
// - `matrix vecaccum a = y varlist ...` is the `1 x k` row `y'WX` (row stripe `y`).
// - `matrix score [type] v = b [if] [in] [, equation() replace forcezero missval(#)]` is the
//   linear combination of the data with the columns of row vector `b` (first equation unless
//   `equation(eq|#k)`, `r(303)` when absent); a variable named by `b` but absent from the data
//   is `r(111)` unless `forcezero`; missing values give missing unless `missval(#)`.
// - `matrix symeigen X v = A` decomposes symmetric `A` (`r(505)` otherwise, `r(504)` with
//   missing values): eigenvalues descending in `v` (`1 x k`, row `r1`, columns `e#`),
//   unit-norm eigenvectors in the columns of `X` (rows named like `A`'s rows), each signed so
//   that its elements sum to a positive number.

/// Parsed `[if] [in] [weight]` body of `matrix accum` / `matrix vecaccum`.
struct AccumBody {
    varlist: String,
    if_expr: Option<String>,
    in_range: Option<crate::commands::InRange>,
    weight: Option<crate::estimation::sample::WeightSpec>,
}

fn parse_accum_body(text: &str) -> Result<AccumBody, SessionError> {
    let (body, weight) = crate::estimation::sample::extract_weight_clause(text)?;
    let (varlist, if_expr, in_range) = crate::commands::extract_if_in(&body)?;
    Ok(AccumBody {
        varlist: varlist.trim().to_string(),
        if_expr,
        in_range,
        weight,
    })
}

/// The weighted design of `matrix accum` / `vecaccum`: columns (kept rows), effective weights,
/// stripes and `r(N)`.
struct AccumDesign {
    columns: Vec<Vec<f64>>,
    stripes: Vec<(String, String)>,
    notes: NameNotes,
    weights: Vec<f64>,
    n_report: f64,
    /// Extra leading numeric column (the `vecaccum` dependent variable) over kept rows.
    lead: Option<Vec<f64>>,
}

fn accum_design(
    session: &mut StataSession,
    body: &AccumBody,
    lead_var: Option<&str>,
    include_constant: bool,
) -> Result<AccumDesign, SessionError> {
    use crate::dataset::ts_ops::{materialize_ts_columns, with_ts_columns};
    use crate::estimation::factor::{
        FittedColumnSpec, FittedComponent, expand_design_matrix, parse_factor_varlist,
    };
    use crate::estimation::sample::{SampleRoleSpec, WeightKind, build_estimation_sample};
    with_ts_columns(session, true, |session| {
        let all: Vec<&str> = (session.dataset().variables().iter())
            .map(|var| var.name.as_str())
            .collect();
        let words = body.varlist.split_whitespace().map(|word| match word {
            "_all" => Cow::Owned(all.join(" ")),
            word => Cow::Borrowed(word),
        });
        let list = words.collect::<Vec<_>>().join(" ");
        let expanded_list =
            crate::estimation::factor::expand_plain_wildcards(session.dataset(), &list)?;
        let parsed = parse_factor_varlist(&expanded_list)?;
        let mut required = Vec::new();
        if let Some(lead) = lead_var {
            required.push(lead.to_string());
        }
        required.extend(parsed.referenced_variables());
        materialize_ts_columns(session, &required)?;
        let sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr: body.if_expr.clone(),
                in_range: body.in_range.clone(),
                required_numeric_vars: required,
                required_any_type_vars: Vec::new(),
                weight: body.weight.clone(),
            },
        )?;
        let n = sample.n_kept();
        if n == 0 {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        // Black-box Stata 19.5: one row was too few before version 19, but not with iweights.
        if n == 1
            && session.version_num() < 19.0
            && sample.weight_kind() != Some(WeightKind::Importance)
        {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let expanded =
            expand_design_matrix(session.dataset(), &sample, &parsed, "", include_constant)?;
        // Black-box Stata 19.5: a variable that is named again keeps its name and its numbers, and
        // a single level that is named again has no second column.
        let var_of = |spec: &FittedColumnSpec| match &spec.components[..] {
            [FittedComponent::Continuous { var, .. }] => Some(var.clone()),
            _ => None,
        };
        let specs = &expanded.spec.columns;
        let mut stripes = expanded.spec.stripes();
        let mut columns = expanded.full_columns;
        for at in (0..specs.len()).rev().filter(|&at| specs[at].is_duplicate) {
            let Some(var) = var_of(&specs[at]) else {
                stripes.remove(at);
                columns.remove(at);
                continue;
            };
            let same = |s: &FittedColumnSpec| !s.is_omitted && var_of(s).as_ref() == Some(&var);
            if let Some(first) = specs.iter().position(same) {
                stripes[at] = stripes[first].clone();
                columns[at] = columns[first].clone();
            }
        }
        let raw_w = sample.weights().map(<[f64]>::to_vec);
        let (weights, n_report) = match (raw_w, sample.weight_kind()) {
            (Some(w), Some(WeightKind::Analytic)) => {
                let total: f64 = w.iter().sum();
                let scale = n as f64 / total;
                (w.iter().map(|v| v * scale).collect(), n as f64)
            }
            (Some(w), _) => {
                let total: f64 = w.iter().sum();
                (w, total)
            }
            (None, _) => (vec![1.0; n], n as f64),
        };
        let lead = match lead_var {
            Some(name) => {
                let var = session.dataset().variable(name).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {name} not found"))
                })?;
                Some(
                    sample
                        .kept_rows()
                        .iter()
                        .map(|&row| match var.data().get_num(row) {
                            Some(StataNum::Finite(v)) => v,
                            _ => f64::NAN,
                        })
                        .collect(),
                )
            }
            None => None,
        };
        let mut used = vec![false; session.dataset().n_obs()];
        (sample.kept_rows().iter()).for_each(|&row| used[row] = true);
        Ok(AccumDesign {
            notes: find_notes(session, &stripes, Some(&used)),
            stripes,
            columns,
            weights,
            n_report,
            lead,
        })
    })
}

/// Split `name = rest` (the left side must be a valid matrix name).
fn split_matrix_target<'a>(text: &'a str, sub: &str) -> Result<(&'a str, &'a str), SessionError> {
    let Some(eq) = text.find('=') else {
        return Err(SessionError::syntax(format!("matrix {sub}: = expected")));
    };
    let name = text[..eq].trim();
    check_matrix_name(name)?;
    Ok((name, text[eq + 1..].trim()))
}

fn matrix_accum(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(text);
    let (name, rest) = split_matrix_target(main, "accum")?;
    let mut noconstant = false;
    let mut deviations = false;
    let mut means_name: Option<String> = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if (lower.len() >= 3 && "noconstant".starts_with(&lower)) && opt.arg.is_none() {
            noconstant = true;
        } else if "deviations".starts_with(&lower) && opt.arg.is_none() {
            deviations = true;
        } else if "means".starts_with(&lower) {
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            check_matrix_name(arg)?;
            means_name = Some(arg.to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let body = parse_accum_body(rest)?;
    let design = accum_design(session, &body, None, !noconstant)?;
    let k = design.columns.len();
    let w = &design.weights;
    let sum_w: f64 = w.iter().sum();
    // `_cons` comes last; its row holds raw weighted sums even under `deviations`.
    let cons = k - usize::from(!noconstant);
    let raw_sums: Vec<f64> = (design.columns.iter())
        .map(|col| col.iter().zip(w).map(|(x, wi)| x * wi).sum())
        .collect();
    let means: Vec<f64> = (raw_sums.iter().enumerate())
        .map(|(j, sum)| if j == cons { 1.0 } else { sum / sum_w })
        .collect();
    let sums = PairSums::new(cons, w, WeightOrder::Last, -0.0, |j| {
        let mean = if deviations { means[j] } else { 0.0 };
        design.columns[j].iter().map(move |x| x - mean)
    });
    let mut vals = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..=a {
            let s = if a == cons {
                raw_sums[b]
            } else {
                sums.get(a, b)
            };
            vals[a * k + b] = s;
            vals[b * k + a] = s;
        }
    }
    let m = mat_from(k, k, design.stripes.clone(), design.stripes.clone(), &vals);
    session.set_matrix(name, m.with_notes(&design.notes, &design.notes));
    if let Some(mname) = means_name {
        let mm = mat_from(
            1,
            k,
            vec![(String::new(), "_cons".to_string())],
            design.stripes.clone(),
            &means,
        );
        session.set_matrix(&mname, mm.with_notes(&NameNotes::Unknown, &design.notes));
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", scalar(design.n_report));
    Ok(())
}

fn matrix_vecaccum(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(text);
    let (name, rest) = split_matrix_target(main, "vecaccum")?;
    let mut noconstant = false;
    for opt in crate::commands::parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if (lower.len() >= 3 && "noconstant".starts_with(&lower)) && opt.arg.is_none() {
            noconstant = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let mut body = parse_accum_body(rest)?;
    let trimmed = body.varlist.trim_start().to_string();
    let split = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let depvar_raw = trimmed[..split].to_string();
    if depvar_raw.is_empty() {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let depvar = crate::dataset::ts_ops::canonical_term(
        &crate::estimation::factor::resolve_term_abbrevs(session.dataset(), &depvar_raw),
    );
    if !crate::dataset::ts_ops::is_ts_column_name(&depvar) && depvar.contains(['.', '#']) {
        return Err(SessionError::syntax(format!(
            "{depvar_raw}: factor-variable operators not allowed"
        )));
    }
    body.varlist = trimmed[split..].trim().to_string();
    let design = accum_design(session, &body, Some(&depvar), !noconstant)?;
    let y = design.lead.as_deref().unwrap_or(&[]);
    let vals: Vec<f64> = design
        .columns
        .iter()
        .map(|col| {
            col.iter()
                .zip(y)
                .zip(&design.weights)
                .map(|((x, yi), wi)| x * yi * wi)
                .sum()
        })
        .collect();
    let k = vals.len();
    let m = mat_from(
        1,
        k,
        vec![(String::new(), depvar.clone())],
        design.stripes,
        &vals,
    );
    session.set_matrix(name, m.with_notes(&NameNotes::Unknown, &design.notes));
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", scalar(design.n_report));
    Ok(())
}

/// One factor/continuous atom of a coefficient stripe (`x`, `2.g`, `1b.g`, `o.x`, `c.x`).
#[derive(Debug, Clone)]
enum ScoreAtom {
    Continuous(String),
    Level(String, f64),
}

/// Parse a coefficient stripe term into atoms (`None` for `_cons`). Supports plain variables,
/// factor indicators (`2.g`, `1b.g`), time-series continuous terms (`L.x`, `D.z`, `cL.x`, `oL.x`),
/// and time-series factor indicators (`1L.g`, `0bL.g`).
fn parse_score_term(term: &str) -> Result<Option<Vec<ScoreAtom>>, SessionError> {
    if term == "_cons" || term == "o._cons" {
        return Ok(None);
    }
    let mut atoms = Vec::new();
    for part in term.split('#') {
        let part = part.trim();
        let Some(comp) = parse_coef_component(part) else {
            return Err(SessionError::not_implemented(format!(
                "matrix score: operator in `{term}`"
            )));
        };
        if comp.contrast_base.is_some() {
            return Err(SessionError::not_implemented(format!(
                "matrix score: operator in `{term}`"
            )));
        }
        let var = comp.ts_var();
        let atom = match comp.level {
            None => ScoreAtom::Continuous(var),
            Some(level) => ScoreAtom::Level(var, level as f64),
        };
        atoms.push(atom);
    }
    Ok(Some(atoms))
}

/// The parts of a coefficient name as they stand in a fitted design.
pub(super) fn coefficient_components(term: &str) -> Result<Vec<FittedComponent>, SessionError> {
    if term == "_cons" || term == "o._cons" {
        return Ok(vec![FittedComponent::Constant]);
    }
    let component = |part: &str| {
        let parsed = parse_coef_component(part).filter(|parsed| parsed.contrast_base.is_none());
        let parsed = parsed.ok_or_else(|| {
            SessionError::not_implemented(format!("the coefficient name {term} in this command"))
        })?;
        let tag = match (parsed.has_base, parsed.has_omit) {
            (true, _) => LevelTag::Base,
            (_, true) => LevelTag::Omitted,
            _ if part.contains("bn.") => LevelTag::BaseNone,
            _ => LevelTag::Normal,
        };
        Ok(match parsed.level {
            Some(level) => FittedComponent::FactorLevel {
                var: parsed.ts_var(),
                level,
                tag,
            },
            None => FittedComponent::Continuous {
                var: parsed.ts_var(),
                omitted_tag: parsed.has_omit,
            },
        })
    };
    term.split('#').map(component).collect()
}

/// A column of the coefficient vector of `matrix score`.
struct ScoreTerm {
    coef: f64,
    /// The atoms with their variables (`None` if `forcezero` stands in for one); `None` for `_cons`.
    atoms: Option<Vec<(ScoreAtom, Option<usize>)>>,
}

impl ScoreTerm {
    /// The variables of the levels, if the term adds an exact zero on every row that is not at all
    /// of these levels.
    fn level_vars(&self) -> Option<Vec<usize>> {
        let atoms = self.atoms.as_ref()?;
        let is_level = |(atom, _): &(ScoreAtom, _)| matches!(atom, ScoreAtom::Level(..));
        let last = atoms.iter().rposition(is_level)?;
        // Two variables ahead of a level may have an infinite product, and infinity times zero is
        // missing. So is a missing coefficient times zero.
        let ahead = atoms[..last].iter().filter(|atom| !is_level(atom)).count();
        if ahead > 1 || !self.coef.is_finite() || atoms.iter().any(|(_, var)| var.is_none()) {
            return None;
        }
        let levels = atoms.iter().filter(|atom| is_level(atom));
        levels.map(|&(_, var)| var).collect()
    }

    /// What the term adds on a row with these values; `None` if a value is missing.
    #[inline]
    fn at(&self, value: impl Fn(Option<usize>) -> Option<f64>) -> Option<f64> {
        let mut prod = 1.0;
        if let Some(atoms) = &self.atoms {
            for (atom, var) in atoms {
                let v = value(*var)?;
                prod *= match atom {
                    ScoreAtom::Continuous(_) => v,
                    ScoreAtom::Level(..) if var.is_none() => 0.0,
                    ScoreAtom::Level(_, level) => f64::from(u8::from(v == *level)),
                };
            }
        }
        Some(self.coef * prod)
    }
}

/// The column of the data behind the name of a coefficient.
pub(super) struct CoefficientColumn(ScoreTerm);

impl CoefficientColumn {
    /// Its value on a row, `None` if a variable is missing there.
    pub(super) fn value(&self, data: &crate::dataset::StataDataset, row: usize) -> Option<f64> {
        let variables = data.variables();
        self.0.at(|var| match variables[var?].data().get_num(row) {
            Some(StataNum::Finite(value)) => Some(value),
            _ => None,
        })
    }
}

/// The columns behind the names of coefficients: variables, factor and time-series terms, and
/// `_cons`. The caller keeps the scope of temporary time-series columns.
pub(super) fn coefficient_columns(
    session: &mut StataSession,
    names: &[&str],
) -> Result<Vec<CoefficientColumn>, SessionError> {
    let mut all = Vec::with_capacity(names.len());
    let mut lagged = Vec::new();
    for name in names {
        let atoms = parse_score_term(name)?;
        for atom in atoms.iter().flatten() {
            let (ScoreAtom::Continuous(var) | ScoreAtom::Level(var, _)) = atom;
            if crate::dataset::ts_ops::is_ts_column_name(var) && !lagged.contains(var) {
                lagged.push(var.clone());
            }
        }
        all.push(atoms);
    }
    if !lagged.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &lagged)?;
    }
    let data = session.dataset();
    let with_variable = |atom: ScoreAtom| {
        let (ScoreAtom::Continuous(var) | ScoreAtom::Level(var, _)) = &atom;
        let index = data.variable_index(var);
        let index =
            index.ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
        Ok::<_, SessionError>((atom, Some(index)))
    };
    all.into_iter()
        .map(|atoms| {
            let atoms = atoms.map(|atoms| {
                let atoms = atoms.into_iter().map(with_variable);
                atoms.collect::<Result<Vec<_>, _>>()
            });
            let atoms = atoms.transpose()?;
            Ok(CoefficientColumn(ScoreTerm { coef: 1.0, atoms }))
        })
        .collect()
}

/// Terms that follow each other and take their levels from the same variables, by these levels: a
/// row has a value in few of them, often in one of thousands.
struct ScoreTable<'a> {
    level_vars: Vec<usize>,
    /// Every variable of the terms: the score of a row is missing if one of them is.
    vars: Vec<usize>,
    by_levels: HashMap<Vec<i64>, Vec<&'a ScoreTerm>, FxBuildHasher>,
}

impl<'a> ScoreTable<'a> {
    fn new(level_vars: Vec<usize>, terms: &'a [ScoreTerm]) -> Self {
        let mut vars = level_vars.clone();
        let mut by_levels: HashMap<Vec<i64>, Vec<&ScoreTerm>, FxBuildHasher> = HashMap::default();
        for term in terms {
            let atoms = || term.atoms.iter().flatten();
            vars.extend(atoms().filter_map(|&(_, var)| var));
            let levels = atoms().filter_map(|(atom, _)| match atom {
                ScoreAtom::Level(_, level) => Some(*level as i64),
                ScoreAtom::Continuous(_) => None,
            });
            by_levels.entry(levels.collect()).or_default().push(term);
        }
        vars.sort_unstable();
        vars.dedup();
        Self {
            level_vars,
            vars,
            by_levels,
        }
    }
}

fn matrix_score(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
        matrix_score_inner(session, text)
    })
}

fn matrix_score_inner(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    use crate::dataset::{ColumnData, StataStorageType, StataVariable};
    let (main, opts_raw) = crate::commands::split_options(text);
    let Some(eq) = main.find('=') else {
        return Err(SessionError::syntax("matrix score: = expected"));
    };
    let lhs: Vec<&str> = main[..eq].split_whitespace().collect();
    let (explicit_type, newvar) = match lhs.as_slice() {
        [v] => (None, *v),
        [t, v] => {
            let ty = StataStorageType::parse(t)
                .filter(|t| t.is_numeric())
                .ok_or_else(|| SessionError::syntax(format!("{t} invalid storage type")))?;
            (Some(ty), *v)
        }
        _ => return Err(SessionError::syntax("matrix score: invalid syntax")),
    };
    if !crate::commands::is_valid_stata_varname(newvar) {
        return Err(SessionError::syntax(format!("{newvar} invalid name")));
    }
    let rhs = main[eq + 1..].trim();
    let (bname_part, if_expr, in_range) = crate::commands::extract_if_in(rhs)?;
    let bname = bname_part.trim();
    let mut equation: Option<String> = None;
    let mut replace = false;
    let mut forcezero = false;
    let mut missval: Option<f64> = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if lower.len() >= 2 && "equation".starts_with(&lower) {
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            if arg.is_empty() {
                return Err(SessionError::syntax("equation() requires an argument"));
            }
            equation = Some(arg.to_string());
        } else if lower == "replace" && opt.arg.is_none() {
            replace = true;
        } else if lower == "forcezero" && opt.arg.is_none() {
            forcezero = true;
        } else if lower == "missval" {
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            missval = Some(eval_number(session, arg)?);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if replace && explicit_type.is_some() {
        return Err(SessionError::runtime(
            101,
            "a storage type is not allowed with replace",
        ));
    }
    let b = command_matrix(session, bname)?.clone();
    if b.rows != 1 {
        return Err(conformability());
    }
    // Equation selection: the first equation unless `equation(name|#k)`.
    let mut eq_order: Vec<&str> = Vec::new();
    for s in &b.col_stripes {
        if !eq_order.contains(&s.0.as_str()) {
            eq_order.push(s.0.as_str());
        }
    }
    let target_eq: String = match &equation {
        None => eq_order
            .first()
            .map(|s| (*s).to_string())
            .unwrap_or_default(),
        Some(spec) => {
            if let Some(num) = spec.strip_prefix('#') {
                let idx: usize = num
                    .trim()
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("equation({spec}) invalid")))?;
                eq_order
                    .get(idx.wrapping_sub(1))
                    .map(|s| (*s).to_string())
                    .ok_or_else(|| {
                        SessionError::runtime(303, format!("equation {spec} not found"))
                    })?
            } else if eq_order.contains(&spec.as_str()) {
                spec.clone()
            } else {
                return Err(SessionError::runtime(
                    303,
                    format!("equation {spec} not found"),
                ));
            }
        }
    };
    // Pre-materialize any time-series columns referenced in `target_eq` stripes.
    let mut score_ts_terms: Vec<String> = Vec::new();
    for stripe in &b.col_stripes {
        if stripe.0 != target_eq {
            continue;
        }
        if let Some(list) = parse_score_term(&stripe.1)? {
            for atom in list {
                let var = match atom {
                    ScoreAtom::Continuous(v) | ScoreAtom::Level(v, _) => v,
                };
                if crate::dataset::ts_ops::is_ts_column_name(&var)
                    && !score_ts_terms.contains(&var)
                    && (!forcezero
                        || crate::dataset::ts_ops::parse_ts_varname(&var).is_some_and(|r| {
                            crate::dataset::ts_ops::resolve_ts_base_var_index(
                                session.dataset(),
                                &r.var,
                            )
                            .is_ok()
                        }))
                {
                    score_ts_terms.push(var);
                }
            }
        }
    }
    if !score_ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &score_ts_terms)?;
    }
    // Resolve each selected column to (coefficient, atoms with variable columns).
    let mut terms = Vec::new();
    for (j, stripe) in b.col_stripes.iter().enumerate() {
        if stripe.0 != target_eq {
            continue;
        }
        let coef = cell_value(&b.values[j]);
        let atoms = match parse_score_term(&stripe.1)? {
            None => None,
            Some(list) => {
                let mut out = Vec::new();
                for atom in list {
                    let var = match &atom {
                        ScoreAtom::Continuous(v) | ScoreAtom::Level(v, _) => v.clone(),
                    };
                    let idx = session.dataset().variable_index(&var);
                    match idx {
                        Some(i) => {
                            if !session.dataset().variables()[i].storage_type().is_numeric() {
                                return Err(SessionError::type_mismatch(format!(
                                    "variable {var} is string"
                                )));
                            }
                        }
                        None if forcezero => {}
                        None => {
                            return Err(SessionError::runtime(
                                111,
                                format!("variable {var} not found"),
                            ));
                        }
                    }
                    out.push((atom, idx));
                }
                Some(out)
            }
        };
        terms.push(ScoreTerm { coef, atoms });
    }
    let n_obs = session.dataset().n_obs();
    let mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let existing = session.dataset().variable_index(newvar);
    if existing.is_some() && !replace {
        return Err(SessionError::runtime(
            110,
            format!("{newvar} already defined"),
        ));
    }
    let ds = session.dataset();
    // `replace` leaves the rows outside `if` and `in` as they are.
    let mut col = existing
        .map(|i| ds.variables()[i].data())
        .filter(|data| data.storage_type().is_numeric())
        .cloned()
        .unwrap_or_else(|| {
            ColumnData::empty_of_type(explicit_type.unwrap_or(StataStorageType::Float), n_obs)
        });
    let value_at = |idx: Option<usize>, row: usize| -> Option<f64> {
        match idx {
            None => Some(0.0),
            Some(i) => match ds.variables()[i].data().get_num(row) {
                Some(StataNum::Finite(v)) => Some(v),
                _ => missval,
            },
        }
    };
    // The terms in their order, in runs that a table may shorten: the terms that it leaves out are
    // zeros, which do not change a sum.
    let mut runs: Vec<(&[ScoreTerm], Option<ScoreTable>)> = Vec::new();
    let mut rest = terms.as_slice();
    if n_obs < 64 || rest.len() < 8 || missval.is_some_and(|v| !v.is_finite()) {
        // A few rows or terms are read faster without a table.
        runs.push((rest, None));
        rest = &[];
    }
    while !rest.is_empty() {
        let vars = rest[0].level_vars();
        let same = |term: &&ScoreTerm| vars.is_some() && term.level_vars() == vars;
        let len = 1 + rest[1..].iter().take_while(same).count();
        let (run, after) = rest.split_at(len);
        let vars = vars.filter(|_| len >= 8);
        runs.push((run, vars.map(|vars| ScoreTable::new(vars, run))));
        rest = after;
    }
    let mut levels: Vec<i64> = Vec::new();
    let mut score_at = |row: usize| -> Option<f64> {
        let mut total = 0.0;
        for (run, table) in &runs {
            let Some(table) = table else {
                for term in *run {
                    total += term.at(|var| value_at(var, row))?;
                }
                continue;
            };
            for &var in &table.vars {
                value_at(Some(var), row)?;
            }
            levels.clear();
            for &var in &table.level_vars {
                let v = value_at(Some(var), row)?;
                levels.extend(Some(v as i64).filter(|&level| level as f64 == v));
            }
            // A value that is not whole is no level, and then the key is too short to be found.
            for term in table.by_levels.get(levels.as_slice()).into_iter().flatten() {
                total += term.at(|var| value_at(var, row))?;
            }
        }
        Some(total)
    };
    for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            continue;
        }
        let score = score_at(row).unwrap_or(f64::NAN);
        col.set_value(row, StataValue::Numeric(StataNum::from_f64(score)))?;
    }
    if existing.is_some() {
        session.dataset_mut().replace_variable_data(newvar, col)?;
    } else {
        session
            .dataset_mut()
            .add_variable(StataVariable::new(newvar, col))?;
    }
    Ok(())
}

/// Black-box Stata 19.5 symmetry tolerance for `syminv()` / `matrix symeigen` (`1e-8` relative
/// to `|a| + |b|`, accepting floating-point rounding asymmetry from `A * B * A'`).
fn is_approx_symmetric(a: f64, b: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    (a - b).abs() < 1e-8 * (a.abs() + b.abs()).max(1e-12)
}

/// The matrix that `matrix symeigen` and `matrix eigenvalues` take: a name. Black-box Stata 19.5
/// finds no `e(V)` or `I(2)` there (r(111)), and text behind the name of a matrix is r(198).
fn eigen_matrix(session: &StataSession, text: &str) -> Result<StataMatrix, SessionError> {
    let len = text.find(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_');
    let (name, rest) = text.split_at(len.unwrap_or(text.len()));
    if !name.starts_with(|c: char| c.is_alphabetic() || c == '_') {
        return Err(SessionError::syntax(format!("{text} invalid name")));
    }
    match session.matrix(name) {
        None => Err(SessionError::runtime(
            111,
            format!("matrix {name} not found"),
        )),
        Some(_) if !rest.is_empty() => Err(SessionError::syntax("invalid syntax")),
        Some(matrix) => Ok(matrix.clone()),
    }
}

/// The eigenvalues of a symmetric matrix from the largest down and the vectors, in columns, as
/// `matrix symeigen` gives them.
pub(crate) fn sorted_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    arranged_eigen(&jacobi_symmetric(a, n), n)
}

/// Eigenvalues from the largest down with their vectors, which have length 1 and a sum of at
/// least 0.
pub(crate) fn arranged_eigen((eig, vecs): &(Vec<f64>, Vec<f64>), n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| eig[j].total_cmp(&eig[i]));
    let mut xvals = vec![0.0; n * n];
    let mut evals = Vec::with_capacity(n);
    for (col, &src) in order.iter().enumerate() {
        evals.push(eig[src]);
        let column: Vec<f64> = (0..n).map(|r| vecs[r * n + src]).collect();
        let norm = column.iter().map(|x| x * x).sum::<f64>().sqrt();
        let total: f64 = column.iter().sum();
        let sign = if total < -1e-12 * norm { -1.0 } else { 1.0 };
        for (r, value) in column.iter().enumerate() {
            xvals[r * n + col] = sign * value / norm;
        }
    }
    (evals, xvals)
}

fn matrix_symeigen(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let Some(eq) = text.find('=') else {
        return Err(SessionError::syntax("matrix symeigen X v = A"));
    };
    let names: Vec<&str> = text[..eq].split_whitespace().collect();
    let [xname, vname] = names.as_slice() else {
        return Err(SessionError::syntax("matrix symeigen X v = A"));
    };
    check_matrix_name(xname)?;
    check_matrix_name(vname)?;
    let a = eigen_matrix(session, text[eq + 1..].trim())?;
    let n = a.rows;
    if a.cols != n {
        return Err(SessionError::runtime(505, "matrix not symmetric"));
    }
    let mut vals = mat_vals(&a);
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    for i in 0..n {
        for j in 0..i {
            let a_ij = vals[i * n + j];
            let a_ji = vals[j * n + i];
            if !is_approx_symmetric(a_ij, a_ji) {
                return Err(SessionError::runtime(505, "matrix not symmetric"));
            }
            let avg = 0.5 * (a_ij + a_ji);
            vals[i * n + j] = avg;
            vals[j * n + i] = avg;
        }
    }
    let (evals, xvals) = sorted_eigen(&vals, n);
    let e_stripes: Vec<(String, String)> =
        (1..=n).map(|i| (String::new(), format!("e{i}"))).collect();
    let xmat = mat_from(n, n, a.row_stripes.clone(), e_stripes.clone(), &xvals)
        .with_notes(&a.notes.rows, &NameNotes::Unknown);
    let vmat = mat_from(
        1,
        n,
        vec![(String::new(), "r1".to_string())],
        e_stripes,
        &evals,
    );
    session.set_matrix(*xname, xmat);
    session.set_matrix(*vname, vmat);
    Ok(())
}

/// `matrix eigenvalues r c = A`: nonsymmetric eigenvalues of square real matrix `A`, stored as
/// `1 x n` row vectors `r` (row `real`, columns `c1..cn`) and `c` (row `complex`, columns
/// `c1..cn`).
fn matrix_eigenvalues(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let Some(eq) = text.find('=') else {
        return Err(SessionError::syntax("matrix eigenvalues r c = A"));
    };
    let names: Vec<&str> = text[..eq].split_whitespace().collect();
    let [rname, cname] = names.as_slice() else {
        return Err(SessionError::syntax("matrix eigenvalues r c = A"));
    };
    check_matrix_name(rname)?;
    check_matrix_name(cname)?;
    let a = eigen_matrix(session, text[eq + 1..].trim())?;
    let n = a.rows;
    if a.cols != n {
        return Err(SessionError::runtime(198, "matrix must be square"));
    }
    let vals = mat_vals(&a);
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(SessionError::runtime(198, "matrix has missing values"));
    }
    let mat = faer::Mat::from_fn(n, n, |r, c| vals[r * n + c]);
    let evd = mat
        .eigen()
        .map_err(|_| SessionError::runtime(504, "matrix eigenvalues failed to converge"))?;
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    for j in 0..n {
        let lam = evd.S().column_vector()[j];
        re.push(lam.re);
        im.push(lam.im);
    }
    let col_stripes: Vec<(String, String)> =
        (1..=n).map(|i| (String::new(), format!("c{i}"))).collect();
    let rmat = mat_from(
        1,
        n,
        vec![(String::new(), "real".to_string())],
        col_stripes.clone(),
        &re,
    );
    let cmat = mat_from(
        1,
        n,
        vec![(String::new(), "complex".to_string())],
        col_stripes,
        &im,
    );
    session.set_matrix(*rname, rmat);
    session.set_matrix(*cname, cmat);
    Ok(())
}

/// `_robust varlist [if] [in] [weight] [, variance(matname) minus(#) cluster(varname) psu(varname)
/// zeroweight]`: Stata's Huber/White/sandwich variance estimator (`[P] _robust`).
///
/// Replaces `variance(matname)` (or `e(V)` when omitted) in place with `D M D`, where `D` is the
/// input variance matrix and `M` is the scaled outer-product meat of observation (or cluster)
/// scores `u_{ij} = s_{i, eq(j)} * x_{ij}`.
pub fn exec_underscore_robust(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        exec_underscore_robust_inner(session, rest)
    })
}

fn exec_underscore_robust_inner(
    session: &mut StataSession,
    rest: &str,
) -> Result<(), SessionError> {
    use std::collections::HashMap;

    use crate::estimation::sample::WeightKind;

    let (main, opts_raw) = crate::commands::split_options(rest);
    let body = parse_accum_body(main)?;
    let mut variance_mat: Option<String> = None;
    let mut minus: i64 = 1;
    let mut cluster_var: Option<String> = None;
    let mut zeroweight = false;

    for opt in crate::commands::parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if !lower.is_empty() && "variance".starts_with(&lower) {
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            if arg.is_empty() {
                return Err(SessionError::syntax(
                    "_robust: variance() requires a matrix name",
                ));
            }
            variance_mat = Some(arg.to_string());
        } else if !lower.is_empty() && "minus".starts_with(&lower) {
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            let v = eval_number(session, arg)?;
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                return Err(SessionError::runtime(
                    198,
                    format!("_robust: invalid minus({arg})"),
                ));
            }
            minus = v as i64;
        } else if (lower.len() >= 2 && "cluster".starts_with(&lower)) || lower == "psu" {
            let arg = opt.arg.as_deref().map(str::trim).unwrap_or_default();
            if arg.is_empty() {
                return Err(SessionError::syntax(
                    "_robust: cluster() requires a varname",
                ));
            }
            cluster_var = Some(arg.to_string());
        } else if lower == "zeroweight" && opt.arg.is_none() {
            zeroweight = true;
        } else if matches!(
            lower.as_str(),
            "strata" | "fpc" | "subpop" | "vsrs" | "srssubpop"
        ) {
            return Err(SessionError::not_implemented(format!("_robust {lower}")));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    let score_vars = crate::commands::resolve_varlist(session.dataset(), &body.varlist, false)?;
    if score_vars.is_empty() {
        return Err(SessionError::syntax("_robust: varlist required"));
    }
    let mut score_indices = Vec::with_capacity(score_vars.len());
    for name in &score_vars {
        let idx = session
            .dataset()
            .variable_index(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        if !session.dataset().variables()[idx]
            .storage_type()
            .is_numeric()
        {
            return Err(SessionError::type_mismatch(format!(
                "variable {name} is string"
            )));
        }
        score_indices.push(idx);
    }

    let d_mat = match &variance_mat {
        Some(name) => session
            .matrix(name)
            .cloned()
            .ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))?,
        None => session
            .e_returns()
            .get_matrix("V")
            .cloned()
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?,
    };
    let k = d_mat.rows;
    if d_mat.cols != k || k == 0 {
        return Err(conformability());
    }
    let d_vals = mat_vals(&d_mat);
    if d_vals.iter().any(|v| !v.is_finite()) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }

    // Group columns of D by contiguous equation blocks (matching Stata `[P] _robust`).
    let mut eq_for_col = Vec::with_capacity(k);
    let mut n_eqs = 0usize;
    let mut prev_eq: Option<&str> = None;
    for stripe in &d_mat.col_stripes {
        if prev_eq != Some(stripe.0.as_str()) {
            n_eqs += 1;
            prev_eq = Some(stripe.0.as_str());
        }
        eq_for_col.push(n_eqs - 1);
    }
    if score_indices.len() != n_eqs {
        return Err(SessionError::runtime(
            198,
            format!(
                "_robust: expected {n_eqs} score variable(s) for {n_eqs} equation(s), got {}",
                score_indices.len()
            ),
        ));
    }

    // Pre-materialize any time-series columns referenced by non-zero rows/columns of D.
    let mut robust_ts_terms: Vec<String> = Vec::new();
    for (col_idx, stripe) in d_mat.col_stripes.iter().enumerate() {
        let row_col_nonzero =
            (0..k).any(|t| d_vals[col_idx * k + t] != 0.0 || d_vals[t * k + col_idx] != 0.0);
        if !row_col_nonzero {
            continue;
        }
        if let Some(list) = parse_score_term(&stripe.1)? {
            for atom in list {
                let var = match atom {
                    ScoreAtom::Continuous(v) | ScoreAtom::Level(v, _) => v,
                };
                if crate::dataset::ts_ops::is_ts_column_name(&var)
                    && !robust_ts_terms.contains(&var)
                {
                    robust_ts_terms.push(var);
                }
            }
        }
    }
    if !robust_ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &robust_ts_terms)?;
    }

    type ResolvedAtoms = Vec<(ScoreAtom, Option<usize>)>;
    // Resolve each column's regressor atoms from `d_mat.col_stripes`.
    let mut col_atoms: Vec<Option<ResolvedAtoms>> = Vec::with_capacity(k);
    for stripe in &d_mat.col_stripes {
        let parsed = parse_score_term(&stripe.1)?;
        let resolved = match parsed {
            None => None,
            Some(list) => {
                let mut atoms = Vec::with_capacity(list.len());
                for atom in list {
                    let var = match &atom {
                        ScoreAtom::Continuous(v) | ScoreAtom::Level(v, _) => v.as_str(),
                    };
                    let idx = session.dataset().variable_index(var);
                    match idx {
                        Some(i) => {
                            if !session.dataset().variables()[i].storage_type().is_numeric() {
                                return Err(SessionError::type_mismatch(format!(
                                    "variable {var} is string"
                                )));
                            }
                        }
                        None => {
                            // Omitted stripes or missing regressor names contribute 0 when their
                            // row/column in D is zero; otherwise fail with r(111).
                            let row_col_nonzero = (0..k).any(|t| {
                                d_vals[col_atoms.len() * k + t] != 0.0
                                    || d_vals[t * k + col_atoms.len()] != 0.0
                            });
                            if row_col_nonzero {
                                return Err(SessionError::runtime(
                                    111,
                                    format!("variable {var} not found"),
                                ));
                            }
                        }
                    }
                    atoms.push((atom, idx));
                }
                Some(atoms)
            }
        };
        col_atoms.push(resolved);
    }

    let cluster_idx =
        match &cluster_var {
            Some(raw) => {
                let name = crate::runtime::ado_loader::resolve_var_abbrev(session, raw)?;
                Some(session.dataset().variable_index(&name).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {name} not found"))
                })?)
            }
            None => None,
        };

    let n_obs = session.dataset().n_obs();
    let mask =
        crate::commands::eval_row_mask(session, body.if_expr.as_deref(), body.in_range.as_ref())?;
    let weight_ast = body
        .weight
        .as_ref()
        .map(|w| crate::runtime::expr::parse_expr(&w.expr))
        .transpose()?;
    let weight_kind = body.weight.as_ref().map(|w| w.kind);

    let ds = session.dataset();
    // Collect active rows, their scores (unweighted), weights, and cluster keys.
    #[derive(Hash, PartialEq, Eq, PartialOrd, Ord)]
    enum ClKey {
        Num(u64),
        Str(Vec<u8>),
    }

    let mut active_rows: Vec<(usize, f64, Option<ClKey>)> = Vec::new();
    let mut sum_w = 0.0f64;
    let mut n_count = 0usize;

    'row_loop: for (row, &keep) in mask.iter().enumerate().take(n_obs) {
        if !keep {
            continue;
        }
        // Check score variables non-missing.
        for &si in &score_indices {
            if !matches!(
                ds.variables()[si].data().get_num(row),
                Some(StataNum::Finite(_))
            ) {
                continue 'row_loop;
            }
        }
        // Check cluster variable non-missing (if clustered).
        let cl_key = if let Some(ci) = cluster_idx {
            let var = &ds.variables()[ci];
            if var.storage_type().is_string() {
                let bytes = match var.data().get(row) {
                    Some(StataValue::Str(s)) if !s.is_empty() => s.into_bytes(),
                    Some(StataValue::StrBytes(b)) if !b.is_empty() => b,
                    Some(StataValue::StrL(l)) if !l.as_bytes().is_empty() => l.as_bytes().to_vec(),
                    _ => continue 'row_loop,
                };
                Some(ClKey::Str(bytes))
            } else {
                match var.data().get_num(row) {
                    Some(StataNum::Finite(v)) => Some(ClKey::Num(stata_f64_sort_key(v))),
                    _ => continue 'row_loop,
                }
            }
        } else {
            None
        };
        // Check weight non-missing & valid.
        let w = if let Some(ast) = &weight_ast {
            match crate::runtime::expr::eval_expr(ast, session, Some(row))?.as_num()? {
                StataNum::Finite(v) => {
                    if v < 0.0 {
                        return Err(SessionError::runtime(402, "negative weights encountered"));
                    }
                    if v == 0.0 && !zeroweight {
                        continue 'row_loop;
                    }
                    if matches!(weight_kind, Some(WeightKind::Frequency)) && v.fract() != 0.0 {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger frequency weights",
                        ));
                    }
                    v
                }
                _ => continue 'row_loop,
            }
        } else {
            1.0
        };
        // Check regressor columns non-missing.
        for atoms in col_atoms.iter().flatten() {
            for (_, idx_opt) in atoms {
                if let Some(vi) = *idx_opt
                    && !matches!(
                        ds.variables()[vi].data().get_num(row),
                        Some(StataNum::Finite(_))
                    )
                {
                    continue 'row_loop;
                }
            }
        }
        sum_w += w;
        n_count += 1;
        active_rows.push((row, w, cl_key));
    }

    if n_count == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let n_eff: f64 = if matches!(weight_kind, Some(WeightKind::Frequency)) {
        sum_w
    } else {
        n_count as f64
    };
    let aw_scale = if matches!(weight_kind, Some(WeightKind::Analytic)) && sum_w > 0.0 {
        (n_count as f64) / sum_w
    } else {
        1.0
    };

    // Helper to compute unweighted observation score vector u_i (length k).
    let mut u_buf = vec![0.0f64; k];
    let fill_u = |row: usize, u: &mut [f64]| {
        for j in 0..k {
            let s = match ds.variables()[score_indices[eq_for_col[j]]]
                .data()
                .get_num(row)
            {
                Some(StataNum::Finite(v)) => v,
                _ => 0.0,
            };
            let x = match &col_atoms[j] {
                None => 1.0,
                Some(atoms) => {
                    let mut prod = 1.0;
                    for (atom, idx_opt) in atoms {
                        match (atom, *idx_opt) {
                            (_, None) => prod = 0.0,
                            (ScoreAtom::Continuous(_), Some(vi)) => {
                                if let Some(StataNum::Finite(v)) =
                                    ds.variables()[vi].data().get_num(row)
                                {
                                    prod *= v;
                                } else {
                                    prod = 0.0;
                                }
                            }
                            (ScoreAtom::Level(_, lv), Some(vi)) => {
                                if let Some(StataNum::Finite(v)) =
                                    ds.variables()[vi].data().get_num(row)
                                {
                                    prod *= f64::from(u8::from(v == *lv));
                                } else {
                                    prod = 0.0;
                                }
                            }
                        }
                    }
                    prod
                }
            };
            u[j] = s * x;
        }
    };

    let mut meat = vec![0.0f64; k * k];
    let n_clust: Option<usize>;

    if cluster_idx.is_some() {
        let mut clusters: HashMap<ClKey, Vec<f64>> = HashMap::new();
        for (row, w, cl_key) in active_rows {
            fill_u(row, &mut u_buf);
            let mult = match weight_kind {
                Some(WeightKind::Analytic) => w * aw_scale,
                Some(WeightKind::Probability | WeightKind::Importance | WeightKind::Frequency) => w,
                None => 1.0,
            };
            let entry = clusters
                .entry(cl_key.expect("clustered"))
                .or_insert_with(|| vec![0.0f64; k]);
            for j in 0..k {
                entry[j] += mult * u_buf[j];
            }
        }
        let g = clusters.len();
        n_clust = Some(g);
        for g_vec in in_key_order(clusters) {
            for r in 0..k {
                let gr = g_vec[r];
                for c in r..k {
                    meat[r * k + c] += gr * g_vec[c];
                }
            }
        }
        for r in 0..k {
            for c in 0..r {
                meat[r * k + c] = meat[c * k + r];
            }
        }
    } else {
        n_clust = None;
        for (row, w, _) in active_rows {
            fill_u(row, &mut u_buf);
            let outer_mult = match weight_kind {
                Some(WeightKind::Frequency) => w,
                Some(WeightKind::Analytic) => {
                    let mw = w * aw_scale;
                    mw * mw
                }
                Some(WeightKind::Probability | WeightKind::Importance) => w * w,
                None => 1.0,
            };
            for r in 0..k {
                let ur = outer_mult * u_buf[r];
                for c in r..k {
                    meat[r * k + c] += ur * u_buf[c];
                }
            }
        }
        for r in 0..k {
            for c in 0..r {
                meat[r * k + c] = meat[c * k + r];
            }
        }
    }

    // Finite-sample scaling factor matching black-box Stata 19.5 `[P] _robust`.
    let scale = if minus == 0 {
        1.0
    } else if let Some(g) = n_clust {
        if g <= 1 {
            return Err(SessionError::runtime(
                498,
                "_robust: need at least 2 clusters",
            ));
        }
        let denom = n_eff - (minus as f64);
        if denom <= 0.0 {
            return Err(SessionError::runtime(
                498,
                "_robust: insufficient observations for minus()",
            ));
        }
        (g as f64 / (g as f64 - 1.0)) * ((n_eff - 1.0) / denom)
    } else {
        let denom = n_eff - (minus as f64);
        if denom <= 0.0 {
            return Err(SessionError::runtime(
                498,
                "_robust: insufficient observations for minus()",
            ));
        }
        n_eff / denom
    };

    // Sandwich: V = scale * D * M * D (symmetrized).
    let mut dm = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for t in 0..k {
                acc += d_vals[i * k + t] * meat[t * k + j];
            }
            dm[i * k + j] = acc;
        }
    }
    let mut v_out = vec![0.0f64; k * k];
    for i in 0..k {
        for j in i..k {
            let mut acc = 0.0;
            for t in 0..k {
                acc += dm[i * k + t] * d_vals[t * k + j];
            }
            let val = scale * acc;
            v_out[i * k + j] = val;
            v_out[j * k + i] = val;
        }
    }

    let out_mat = mat_from(k, k, d_mat.row_stripes, d_mat.col_stripes, &v_out);
    match variance_mat {
        Some(name) => session.set_matrix(name, out_mat),
        None => session.e_returns_mut().set_matrix("V", out_mat),
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", scalar(n_eff));
    r.set_scalar("sum_w", scalar(sum_w));
    if let Some(g) = n_clust {
        r.set_scalar("N_clust", scalar(g as f64));
    }
    Ok(())
}

// =============================================================================================
// ereturn post / repost / display
// =============================================================================================

/// Options of `ereturn post` / `ereturn repost`. Black-box Stata 19.5 reads an option with an
/// empty argument (`esample()`, `depname()`, `properties()`) as if it was not given.
#[derive(Default)]
struct PostOptions {
    depname: Option<String>,
    obs: Option<f64>,
    dof: Option<f64>,
    esample: Option<String>,
    properties: Option<String>,
    noclear: bool,
    rename: bool,
    buildfvinfo: bool,
}

/// Parse the options of `ereturn post` / `repost`. Names are case-sensitive with Stata's
/// minimum abbreviations; a repeated option and a missing or unexpected argument are `r(198)`.
fn parse_post_options(opts: &str, repost: bool) -> Result<PostOptions, SessionError> {
    // (name, minimum abbreviation, takes an argument)
    const POST: &[(&str, usize, bool)] = &[
        ("depname", 3, true),
        ("obs", 1, true),
        ("dof", 1, true),
        ("esample", 1, true),
        ("properties", 4, true),
        ("buildfvinfo", 7, false),
        ("findomitted", 11, false),
        ("noclear", 7, false),
    ];
    const REPOST: &[(&str, usize, bool)] = &[
        ("esample", 1, true),
        ("properties", 4, true),
        ("rename", 3, false),
        ("buildfvinfo", 7, false),
        ("findomitted", 11, false),
    ];
    let mut out = PostOptions::default();
    let mut seen: Vec<&str> = Vec::new();
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        let known = if repost { REPOST } else { POST };
        let Some(&(name, _, takes_arg)) = known
            .iter()
            .find(|(full, min, _)| opt.name.len() >= *min && full.starts_with(opt.name.as_str()))
        else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if seen.contains(&name) || opt.arg.is_some() != takes_arg {
            return Err(SessionError::syntax(format!(
                "option {name} incorrectly specified"
            )));
        }
        seen.push(name);
        let arg = opt.arg.as_deref().unwrap_or_default();
        match name {
            "depname" => out.depname = post_option_word(arg)?,
            "obs" => {
                // Stored like a Stata `long`: truncated, and dropped outside its range.
                out.obs = post_option_number(arg)?
                    .map(f64::trunc)
                    .filter(|n| (-2_147_483_647.0..=2_147_483_620.0).contains(n));
            }
            "dof" => out.dof = post_option_number(arg)?.filter(|n| *n >= 0.0),
            "esample" => out.esample = post_option_word(arg)?,
            "properties" => {
                let text = arg
                    .replace("`\"", " ")
                    .replace("\"'", " ")
                    .replace('"', " ");
                let words: Vec<&str> = text.split_whitespace().collect();
                out.properties = (!words.is_empty()).then(|| words.join(" "));
            }
            "noclear" => out.noclear = true,
            "rename" => out.rename = true,
            "buildfvinfo" => out.buildfvinfo = true,
            _ => {}
        }
    }
    Ok(out)
}

/// A one-word option argument: bare text without blanks, or one quoted string (kept verbatim).
/// `None` when it is empty.
fn post_option_word(arg: &str) -> Result<Option<String>, SessionError> {
    let arg = arg.trim();
    if arg.is_empty() {
        return Ok(None);
    }
    let word = crate::commands::unquote_stata_string(arg)?;
    let malformed = match string_literal_end(arg.as_bytes(), 0) {
        Some(end) => end? != arg.len(),
        None => word.contains(|c: char| c.is_whitespace() || c == '"'),
    };
    if malformed {
        return Err(SessionError::syntax(format!("{arg} invalid name")));
    }
    Ok((!word.is_empty()).then_some(word))
}

/// A numeric-literal option argument (`obs(2+3)` is `r(198)`); a missing value is `None`.
fn post_option_number(arg: &str) -> Result<Option<f64>, SessionError> {
    let arg = arg.trim();
    if matches!(arg.as_bytes(), [b'.'] | [b'.', b'a'..=b'z']) {
        return Ok(None);
    }
    let literal = arg
        .bytes()
        .all(|c| c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.' | b'e' | b'E'));
    match arg.parse::<f64>() {
        // `-0` is posted as 0.
        Ok(n) if literal => Ok(n.is_finite().then_some(n + 0.0)),
        _ => Err(SessionError::syntax(format!("`{arg}` is not a number"))),
    }
}

/// Read one matrix operand of `ereturn post` / `repost`: the name of an existing matrix, and the
/// text after it. Only the leading name is looked up, so `nosuch*2` and `e(b)` are `r(111)` while
/// `b*2` is `r(198)`.
fn posted_matrix_name<'a>(
    session: &StataSession,
    text: &'a str,
) -> Result<(String, &'a str), SessionError> {
    let invalid = || SessionError::syntax(format!("{text} invalid name"));
    let (name, rest) = split_leading_word(text);
    if !is_valid_stata_name(name) {
        return Err(invalid());
    }
    if session.matrix(name).is_none() {
        return Err(SessionError::runtime(
            111,
            format!("matrix {name} not found"),
        ));
    }
    let after = rest.trim_start();
    if let Some(exp) = after.strip_prefix('=') {
        return Err(posted_expression_error(session, exp));
    }
    if after.len() == rest.len() && !after.is_empty() && !after.starts_with('[') {
        return Err(invalid());
    }
    Ok((name.to_string(), after))
}

/// Split off the leading run of name characters.
fn split_leading_word(text: &str) -> (&str, &str) {
    let end = text.find(|c: char| !(c == '_' || c.is_alphanumeric()));
    text.split_at(end.unwrap_or(text.len()))
}

/// Why `name=exp` is not a matrix operand. Stata evaluates everything after the `=`, up to an `if`
/// or `in`, before it refuses a string or matrix with `r(109)` and a number with `r(198)`.
fn posted_expression_error(session: &StataSession, exp: &str) -> SessionError {
    let exp = match normalize_operands(exp.trim(), false) {
        Ok(exp) => exp,
        Err(err) => return err,
    };
    let bytes = exp.as_bytes();
    let mut qualifier = None;
    let mut at = 0;
    while qualifier.is_none() && at < bytes.len() {
        if let Some(end) = string_literal_end(bytes, at) {
            at = end.unwrap_or(bytes.len());
            continue;
        }
        if at == 0 || bytes[at].is_ascii_whitespace() {
            let word = exp[at..].split_whitespace().next();
            qualifier = matches!(word, Some("if" | "in")).then_some(at);
        }
        at += 1;
    }
    let exp = exp[..qualifier.unwrap_or(exp.len())].trim_end();
    let (name, rest) = split_leading_word(exp);
    let mut rest = rest.trim_start().chars();
    let operand = rest
        .next()
        .is_none_or(|c| matches!(c, '=' | '_') || c.is_alphanumeric());
    if operand && session.matrix(name).is_some() {
        return SessionError::type_mismatch("type mismatch");
    }
    match eval_rewritten_scalar(session, exp) {
        _ if exp.is_empty() || exp.starts_with('=') => SessionError::syntax("invalid syntax"),
        Ok(StataScalar::String(_)) => SessionError::type_mismatch("type mismatch"),
        Ok(_) if qualifier.is_some() => SessionError::runtime(101, "if and in not allowed"),
        Ok(_) => SessionError::syntax("invalid syntax"),
        Err(err) => err,
    }
}

/// The `e(wtype)` / `e(wexp)` pair to post.
type PostedWeight = (&'static str, String);

/// Parse the `[type=exp]` after the operands of `ereturn post` / `repost`, if there is one, into
/// the weight to post. A bare `[weight=exp]` is checked but posts nothing, and `[]` means no
/// weight.
fn parse_post_weight(
    session: &StataSession,
    text: &str,
) -> Result<Option<PostedWeight>, SessionError> {
    let Some(clause) = text.trim_end().strip_prefix('[') else {
        return Ok(None);
    };
    let bad = || SessionError::syntax("invalid weight specification");
    let clause = clause.strip_suffix(']').ok_or_else(bad)?;
    if clause.trim().is_empty() {
        return Ok(None);
    }
    let (kind, expr) = clause.split_once('=').ok_or_else(bad)?;
    let kind = kind.trim();
    let wtype = crate::estimation::sample::WeightKind::parse(kind)
        .filter(|_| !kind.contains(|c: char| c.is_ascii_uppercase()))
        .ok_or_else(bad)?;
    let expr = expr.trim_start();
    if expr.is_empty() {
        return Err(bad());
    }
    let ast = crate::runtime::expr::parse_expr(expr)?;
    // Checked in an empty dataset too: names must exist and the result must be numeric.
    if !matches!(
        crate::runtime::expr::eval_expr(&ast, session, None)?,
        StataValue::Numeric(_)
    ) {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    Ok((!"weight".starts_with(kind)).then(|| (wtype.stata_name(), format!("= {expr}"))))
}

/// The `e(sample)` mask held by the `esample()` variable, with the variable's full name.
fn post_esample_mask(
    session: &StataSession,
    name: &str,
    repost: bool,
) -> Result<(String, Vec<bool>), SessionError> {
    if !is_valid_stata_name(name) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    let var = crate::runtime::ado_loader::resolve_var_abbrev(session, name)?;
    let col = session
        .dataset()
        .variable(&var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
    let mask = (0..session.dataset().n_obs())
        .map(|row| match col.data().get(row) {
            Some(StataValue::Numeric(StataNum::Finite(x))) if x == 0.0 || x == 1.0 => Ok(x == 1.0),
            other => {
                // `post` and `repost` report the same defect with different codes.
                let code = match (repost, other) {
                    (false, _) => 471,
                    (true, Some(StataValue::Numeric(_))) => 2,
                    (true, _) => 7,
                };
                Err(SessionError::runtime(
                    code,
                    format!("esample() variable {var} must contain only 0 and 1"),
                ))
            }
        })
        .collect::<Result<Vec<bool>, SessionError>>()?;
    Ok((var, mask))
}

/// Matrix names given for `e(b)`, `e(V)`, and `e(Cns)`: positional in `ereturn post`,
/// `b=`/`V=`/`Cns=` assignments in `ereturn repost`. Returns the weight clause after them too.
/// Operands are read, and refused, from left to right.
fn posted_matrix_names<'a>(
    session: &StataSession,
    main: &'a str,
    repost: bool,
) -> Result<([Option<String>; 3], &'a str), SessionError> {
    let mut names = [None, None, None];
    let mut rest = main.trim_start();
    if let Some(exp) = rest.strip_prefix('=') {
        return Err(posted_expression_error(session, exp));
    }
    for slot in 0.. {
        if rest.is_empty() || rest.starts_with('[') {
            break;
        }
        let (word, after) = split_leading_word(rest);
        if matches!(word, "if" | "in") {
            return Err(SessionError::runtime(101, "if and in not allowed"));
        }
        if !repost && slot == names.len() {
            return Err(SessionError::runtime(101, "varlist not allowed"));
        }
        let mut slot = slot;
        if repost {
            let operand = after.trim_start().strip_prefix('=');
            slot = match (word, operand) {
                ("b", Some(_)) => 0,
                ("V", Some(_)) => 1,
                ("C" | "Cns", Some(_)) => 2,
                _ => names.len(),
            };
            if names.get(slot).is_none_or(Option::is_some) {
                return Err(SessionError::syntax(
                    "ereturn repost: expected b=, V=, or Cns=",
                ));
            }
            rest = operand.unwrap_or_default().trim_start();
        }
        let (name, after) = posted_matrix_name(session, rest)?;
        names[slot] = Some(name);
        rest = after;
    }
    Ok((names, rest))
}

/// `ereturn post [b [V [Cns]]] [weight] [, options]`, or `ereturn repost [b=b] [V=V] [Cns=C]
/// [weight] [, options]`.
///
/// Everything is validated before anything changes: when Stata 19.5 refuses the command, the
/// named matrices, the `esample()` variable, and the previous `e()` results all stay.
pub fn exec_ereturn_post(
    session: &mut StataSession,
    text: &str,
    repost: bool,
) -> Result<(), SessionError> {
    let (main, opts) = crate::commands::split_options(text);
    let (names, weight) = posted_matrix_names(session, main, repost)?;
    let weight = parse_post_weight(session, weight)?;
    let options = parse_post_options(opts, repost)?;
    let [mut b, mut v, mut cns] = names
        .each_ref()
        .map(|name| name.as_deref().and_then(|n| session.matrix(n).cloned()));

    // Parameter names of the posted results: those of `b`, or for `repost` without `rename`
    // the ones `e(b)` already has.
    let previous = session
        .e_returns()
        .get_matrix("b")
        .map(|m| m.col_stripes.clone());
    let current = previous.clone().filter(|_| repost);
    if options.rename && b.is_none() {
        return Err(SessionError::syntax("option rename requires b="));
    }
    if repost && current.is_none() {
        // Results set by `ereturn local` and the like after `ereturn clear` do not count as
        // estimates; a `post` without `b` does (see below), but has no `e(b)` to replace.
        if session.e_sample().is_none() {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        if b.is_some() || v.is_some() || cns.is_some() {
            return Err(conformability());
        }
    }
    // `repost V=` replaces an `e(V)`; it cannot add one.
    if repost && v.is_some() && session.e_returns().get_matrix("V").is_none() {
        return Err(conformability());
    }
    let k = match (&current, &b) {
        (Some(current), _) => current.len(),
        (None, Some(b)) => b.cols,
        (None, None) => 0,
    };
    if b.as_ref().is_some_and(|m| (m.rows, m.cols) != (1, k))
        || v.as_ref().is_some_and(|m| (m.rows, m.cols) != (k, k))
        || cns.as_ref().is_some_and(|m| m.cols != k + 1)
    {
        return Err(conformability());
    }
    // Black-box Stata 19.5: `buildfvinfo` does nothing to names that stay.
    let builds_notes = options.buildfvinfo && (options.rename || current.is_none());
    let (stripes, notes) = match (current, &b) {
        (Some(current), _) if !options.rename => (current, fit_notes(session, &[])),
        (_, Some(b)) => {
            let mut notes = b.notes.clone();
            notes.settle(&b.row_stripes, &b.col_stripes);
            (b.col_stripes.clone(), notes.cols)
        }
        _ => (Vec::new(), NameNotes::Unknown),
    };
    for (matrix, name) in [&b, &v, &cns].into_iter().zip(&names) {
        if let (Some(matrix), Some(name)) = (matrix, name)
            && matrix
                .values
                .iter()
                .any(|c| matches!(c, MatrixCell::Missing(_)))
        {
            return Err(SessionError::runtime(
                504,
                format!("matrix {name} has missing values"),
            ));
        }
    }
    let esample = match &options.esample {
        Some(name) => Some(post_esample_mask(session, name, repost)?),
        None => None,
    };
    // An empty `e(sample)` marks results posted without `b` as estimates.
    let mark_posted = !repost && b.is_none() && esample.is_none();

    // The command is accepted: consume the matrices and post.
    settle_result_notes(session);
    let has_esample = esample.is_some();
    for name in names.iter().flatten() {
        session.remove_matrix(name);
    }
    if let Some(b) = &mut b {
        // The row of `e(b)` is always `y1`, with or without `depname()`.
        b.row_stripes = vec![(String::new(), "y1".to_string())];
        b.col_stripes = stripes.clone();
    }
    if let Some(v) = &mut v {
        v.row_stripes = stripes.clone();
        v.col_stripes = stripes.clone();
    }
    if let Some(cns) = &mut cns {
        cns.row_stripes = (1..=cns.rows)
            .map(|i| (String::new(), format!("r{i}")))
            .collect();
        cns.col_stripes = constraint_stripes(&stripes);
    }
    let mut native = None;
    session.swap_active_estimation(&mut native);
    if !repost && !options.noclear {
        session.clear_estimation();
        native = None;
    }
    let changed = Reposted {
        noclear: !repost,
        renamed: previous.as_ref() != Some(&stripes),
        b: b.is_some(),
        v: v.is_some() || !repost,
        weight: weight.is_some(),
        depname: options.depname.is_some(),
        esample: esample.as_ref().map(|(_, mask)| mask.clone()),
    };
    let e = session.e_returns_mut();
    // Black-box Stata 19.5: `ereturn repost` leaves the names as `estimates use` has read them.
    e.is_from_file &= repost && !options.rename;
    // These are no longer the stored results, so `estimates restore` has to bring those back.
    for name in STORED_SET_MACROS {
        e.macros.remove(name);
    }
    if !repost {
        for name in ["b", "V", "Cns"] {
            e.matrices.remove(name);
        }
        e.macros.remove("properties");
    } else if options.rename {
        if let Some(v) = e.matrices.get_mut("V").filter(|v| v.cols == k) {
            v.row_stripes = stripes.clone();
            v.col_stripes = stripes.clone();
        }
        if let Some(cns) = e.matrices.get_mut("Cns").filter(|cns| cns.cols == k + 1) {
            cns.col_stripes = constraint_stripes(&stripes);
        }
    }
    let default_properties = match (&b, &v) {
        (Some(_), Some(_)) if !repost => Some("b V".to_string()),
        (Some(_), None) if !repost => Some("b".to_string()),
        _ => None,
    };
    for (name, matrix) in [("b", b), ("V", v), ("Cns", cns)] {
        if let Some(matrix) = matrix {
            e.set_matrix(name, matrix);
        }
    }
    if let Some(properties) = options.properties.or(default_properties) {
        e.set_macro("properties", properties);
    }
    if let Some((wtype, wexp)) = weight {
        e.set_macro("wtype", wtype);
        e.set_macro("wexp", wexp);
    }
    if let Some(depname) = options.depname {
        e.set_macro("depvar", depname);
    }
    if let Some(n) = options.obs {
        e.set_scalar("N", scalar(n));
    }
    if let Some(df) = options.dof {
        e.set_scalar("df_r", scalar(df));
    }
    // `areg` keeps a signature of its data. Take it again for renamed variables, unless the data
    // have already changed: `predict, d` / `residuals` / `xbd` is `r(459)` then.
    let resign = (changed.renamed || changed.depname)
        && native
            .as_ref()
            .is_some_and(|est| areg_data_intact(session, est, changed.esample.as_deref()));
    let mut native = native.and_then(|est| repost_native_estimation(session, est, &changed));
    if repost {
        session.swap_active_estimation(&mut native);
        // `test, accumulate` carries on after `repost`, matching constraints to coefficients by
        // position, but starts afresh after `post, noclear`.
        if let Some(mut tests) = session.test_constraints().cloned()
            && tests.generation == session.estimation_generation()
            && tests.colnames.len() == k
        {
            tests.colnames = stripes.iter().map(|(eq, x)| format!("{eq}:{x}")).collect();
            session.set_test_constraints(Some(tests));
        }
    } else {
        session.set_active_estimation(native);
    }
    if let Some((var, mask)) = esample {
        session.set_e_sample(Some(mask))?;
        session.dataset_mut().remove_variable(&var)?;
    }
    let (built, checked) = match session.e_sample() {
        // Black-box Stata 19.5: without estimation sample, as after `estimates use`, they stay.
        Some(used) if builds_notes && (has_esample || used.contains(&true)) => {
            build_notes(session, &stripes, used)
        }
        _ => (None, Ok(())),
    };
    let notes = built.unwrap_or(notes);
    for name in ["b", "V"] {
        if let Some(matrix) = session.e_returns_mut().matrices.get_mut(name)
            && matrix.cols == stripes.len()
        {
            matrix.notes.cols = notes.clone();
            if name == "V" {
                matrix.notes.rows = notes.clone();
            }
        }
    }
    if mark_posted && session.e_sample().is_none() {
        session.set_e_sample(Some(vec![false; session.dataset().n_obs()]))?;
    }
    if changed.b || changed.depname || changed.weight || changed.esample.is_some() {
        refresh_native_group_effects(session, resign);
    }
    checked
}

/// Column names of `e(Cns)`: those of `e(b)` and the right-hand side `_r`, which gets an equation
/// name when the coefficients have one.
fn constraint_stripes(stripes: &[(String, String)]) -> Vec<(String, String)> {
    let named = stripes.iter().any(|(eq, _)| !eq.is_empty());
    let mut stripes = stripes.to_vec();
    let eq = if named { "_Cns" } else { "" };
    stripes.push((eq.to_string(), "_r".to_string()));
    stripes
}

/// Macros by which `e()` results are known as a stored set.
const STORED_SET_MACROS: [&str; 2] = ["_estimates_name", "_estimates_title"];

/// What an `ereturn repost` or `ereturn post, noclear` replaced in the existing `e()` results.
struct Reposted {
    noclear: bool,
    renamed: bool,
    b: bool,
    v: bool,
    weight: bool,
    depname: bool,
    esample: Option<Vec<bool>>,
}

/// Bring the native estimation record in line with the `e()` results just posted over it, so
/// `predict`, `margins`, and the other postestimation commands keep applying the model
/// (`invlogit(x'b)`, scores, weights) to the posted values, as Stata's do. `None` when the
/// record cannot describe the posted parameters, which leaves those commands with `e(b)`.
fn repost_native_estimation(
    session: &StataSession,
    mut est: EstimationResult,
    changed: &Reposted,
) -> Option<EstimationResult> {
    let e = session.e_returns();
    if est.cmd == "dprobit" && changed.noclear {
        return None;
    }
    for name in STORED_SET_MACROS {
        est.macros.remove(name);
    }
    if changed.noclear {
        est.macros
            .insert(POSTED_VARIANCE.to_string(), String::new());
    }
    // `pca` and `factor` have no `e(b)`, and do not use one posted over them.
    if !matches!(est.cmd.as_str(), "pca" | "factor") {
        repost_native_parameters(e, &mut est, changed)?;
    }
    if let Some(mask) = &changed.esample {
        est.esample.clone_from(mask);
    }
    // After `regress`, `predict` ignores reposted weights (`margins` reads them from `e()`).
    if changed.weight && est.cmd != "regress" {
        for name in ["wtype", "wexp"] {
            if let Some(value) = e.get_macro(name) {
                est.macros.insert(name.to_string(), value.to_string());
            }
        }
    }
    if let Some(own) = est.scalars.get("df_r").cloned() {
        est.scalars.entry(FITTED_DF_R.to_string()).or_insert(own);
    }
    for name in ["N", "df_r"] {
        if let Some(value) = e.get_scalar(name) {
            est.scalars.insert(name.to_string(), value.clone());
        }
    }
    Some(est)
}

/// The part of [`repost_native_estimation`] that concerns the parameters.
fn repost_native_parameters(
    e: &ReturnStore,
    est: &mut EstimationResult,
    changed: &Reposted,
) -> Option<()> {
    let b = e.get_matrix("b")?;
    // `repost` keeps the number of columns, so the record may already describe only the first
    // equation of the results.
    let first_only = changed.noclear || est.b.len() != b.cols;
    let k = if changed.renamed || first_only {
        let by_equation = first_only || e.get_macro("prefix").is_some();
        rename_native_terms(est, &b.col_stripes, by_equation)?
    } else {
        b.cols
    };
    // The leading `rows` x `k` block of a posted matrix.
    let leading = |m: &StataMatrix, rows: usize| -> Vec<f64> {
        let rows = m.values.chunks(m.cols.max(1)).take(rows);
        rows.flat_map(|row| &row[..k]).map(cell_value).collect()
    };
    if changed.b {
        est.b = leading(b, 1);
        refresh_native_parameters(est);
    }
    if changed.v || changed.b && est.v.len() != k * k {
        // Without `e(V)` point predictions still work and standard errors are missing.
        let v = e.get_matrix("V");
        est.v = v.map_or_else(|| vec![f64::NAN; k * k], |v| leading(v, k));
        // Black-box Stata 19.5: `repost V` leaves an exact fit an inverse of zero.
        match est.extra_matrices.get_mut(UNSCALED_INVERSE) {
            Some(inverse) if !changed.noclear => inverse.values.fill(MatrixCell::Finite(0.0)),
            _ => drop(est.extra_matrices.remove(UNSCALED_INVERSE)),
        }
    }
    if changed.depname
        && let Some(depvar) = e.get_macro("depvar")
    {
        rename_native_depvar(est, depvar)?;
    }
    Some(())
}

/// Native `predict` finds `rho`, `sigma`, and the like in the scalars of the record, and Stata in
/// the parameters of `e(b)`, so bring the former up to date with a posted `b`.
fn refresh_native_parameters(est: &mut EstimationResult) {
    let parameter = |name: String| {
        let at = est
            .stripes
            .iter()
            .position(|(equation, term)| match equation.as_str() {
                "/" => *term == name,
                // `intreg` has it as an equation.
                "lnsigma" => name == "lnsigma" && term == "_cons",
                _ => false,
            });
        at.map(|at| est.b[at])
    };
    let mut scalars = Vec::new();
    for group in ["", "0", "1"] {
        let rho = parameter(format!("athrho{group}")).map(f64::tanh);
        let sigma = parameter(format!("lnsigma{group}")).map(f64::exp);
        let lambda = rho.zip(sigma).map(|(rho, sigma)| rho * sigma);
        scalars.extend(
            [("rho", rho), ("sigma", sigma), ("lambda", lambda)]
                .map(|(name, value)| (format!("{name}{group}"), value)),
        );
    }
    for (name, term, value) in [
        ("sigma", "sigma", (|v| v) as fn(f64) -> f64),
        ("sigma_u", "lnsig2u", |v| (v / 2.0).exp()),
        ("alpha", "lnalpha", f64::exp),
        ("delta", "lndelta", f64::exp),
        ("r", "ln_r", f64::exp),
        ("s", "ln_s", f64::exp),
    ] {
        scalars.push((name.to_string(), parameter(term.to_string()).map(value)));
    }
    for (name, value) in scalars {
        if let Some(value) = value {
            est.scalars.insert(name, StataScalar::from_f64(value));
        }
    }
}

/// Give a record the coefficient names of a posted `b`, and return how many of its columns the
/// record describes. As in Stata, equations correspond by position, whatever their names, and
/// terms by name within them: terms the equation already has keep their design column; others are
/// read as variables, factor levels, and interactions. A model of one equation is applied to the
/// first posted one. `None` when the equations do not line up or a term is none of these.
///
/// The record keeps its own equation names, by which native commands find their columns, except
/// for the systems whose `predict, equation()` takes the posted ones.
fn rename_native_terms(
    est: &mut EstimationResult,
    posted: &[(String, String)],
    by_equation: bool,
) -> Option<usize> {
    if est.cmd == "sem" {
        // `sem` keeps its own names.
        return (est.stripes.len() == posted.len()).then_some(posted.len());
    }
    let same_equation = |a: &(String, String), b: &(String, String)| a.0 == b.0;
    let native: Vec<_> = est.stripes.chunk_by(same_equation).collect();
    let mut wanted: Vec<_> = posted.chunk_by(same_equation).collect();
    if native.len() == 1 {
        // `regress` and the commands built on it read a reposted `b` without its equation names,
        // but not one of `post, noclear`, nor after `svy:` or `bootstrap:`.
        let regress = matches!(
            est.cmd.as_str(),
            "regress" | "anova" | "areg" | "ivreg" | "rreg"
        );
        if (regress || is_xtreg_fe(est)) && !by_equation {
            wanted = vec![posted];
        }
        wanted.truncate(1);
    }
    // `predict` needs equations of one width after `mlogit`, and the fitted variance equations
    // after `intreg` and `xtmelogit`.
    let misfit = match est.cmd.as_str() {
        "mlogit" => wanted.iter().any(|w| w.len() != wanted[0].len()),
        "intreg" | "xtmelogit" => native[1..] != wanted[1..],
        _ => false,
    };
    if native.len() != wanted.len() || misfit {
        return None;
    }
    let distinct = |at: usize| wanted[..at].iter().all(|w| w[0].0 != wanted[at][0].0);
    let posted_names =
        matches!(est.cmd.as_str(), "sureg" | "reg3") && (0..wanted.len()).all(distinct);
    // `/lnalpha`, `/cut1`, and the like are parameters, not variables. `/var(e.y)` is one
    // parameter for any `y`.
    let is_variance = |term: &str| term.starts_with("var(e.");
    let same_parameter = |((_, a), (_, b)): (&(String, String), &(String, String))| {
        a == b || is_variance(a) && is_variance(b)
    };
    let mut same_terms = true;
    for (native, wanted) in native.iter().zip(&wanted) {
        let same_width = native.len() == wanted.len();
        if native[0].0.starts_with('/') {
            if !same_width || !native.iter().zip(*wanted).all(same_parameter) {
                return None;
            }
        } else {
            same_terms &= same_width && native.iter().zip(*wanted).all(|(a, b)| a.1 == b.1);
        }
    }
    let k = wanted.iter().map(|w| w.len()).sum();
    if same_terms && !posted_names {
        return Some(k);
    }
    if est.design.columns.len() != est.stripes.len() || est.ml_model.is_some() {
        return None;
    }
    let mut columns = Vec::with_capacity(k);
    let mut start = 0;
    for (native, wanted) in native.iter().zip(&wanted) {
        let own = &est.design.columns[start..start + native.len()];
        start += native.len();
        if native[0].0.starts_with('/') {
            columns.extend_from_slice(own);
            continue;
        }
        for (posted_eq, term) in *wanted {
            let known = native.iter().position(|(_, old)| old == term);
            let mut column = match known {
                Some(at) => own[at].clone(),
                None => posted_design_column(term)?,
            };
            let equation = if posted_names {
                posted_eq
            } else {
                &native[0].0
            };
            column.stripe = (equation.clone(), term.clone());
            columns.push(column);
        }
    }
    let depvars: Vec<&str> = est.depvar.split_whitespace().collect();
    if posted_names && depvars.len() == native.len() {
        // Each equation goes with the dependent variable of the fitted equation of its name.
        let depvars = wanted.iter().enumerate().map(|(at, wanted)| {
            let named = native.iter().position(|terms| terms[0].0 == wanted[0].0);
            depvars[named.unwrap_or(at)]
        });
        est.depvar = depvars.collect::<Vec<_>>().join(" ");
    }
    for component in columns.iter().flat_map(|c| &c.components) {
        if let FittedComponent::FactorLevel { var, level, .. } = component {
            let levels = est.design.factor_levels.entry(var.clone()).or_default();
            if let Err(at) = levels.binary_search(level) {
                levels.insert(at, *level);
            }
        }
    }
    est.stripes = columns.iter().map(|c| c.stripe.clone()).collect();
    est.design.include_constant = est.stripes.iter().any(|(_, term)| term == "_cons");
    est.design.columns = columns;
    est.design.aliases = None;
    est.design.alias_snapshot = None;
    est.anova_state = None;
    Some(k)
}

fn is_xtreg_fe(est: &EstimationResult) -> bool {
    est.cmd == "xtreg" && est.macros.get("model").is_some_and(|m| m == "fe")
}

/// Give a record a new dependent variable. Native commands find the main equation by its name, so
/// the equation (and `/var(e.y)` parameters) named after the old variable follow. `None` when
/// another equation already has the new name.
fn rename_native_depvar(est: &mut EstimationResult, depvar: &str) -> Option<()> {
    let old = std::mem::replace(&mut est.depvar, depvar.to_string());
    est.macros.insert("depvar".to_string(), depvar.to_string());
    if old == depvar || !est.stripes.iter().any(|(eq, _)| *eq == old) {
        return Some(());
    }
    if est.stripes.iter().any(|(eq, _)| eq == depvar) {
        return None;
    }
    let (old_var, new_var) = (format!("(e.{old})"), format!("(e.{depvar})"));
    let columns = est.design.columns.iter_mut().map(|c| &mut c.stripe);
    for (eq, term) in est.stripes.iter_mut().chain(columns) {
        if *eq == old {
            *eq = depvar.to_string();
        } else if eq.starts_with('/') {
            *term = term.replace(&old_var, &new_var);
        }
    }
    Some(())
}

/// The design column named by a posted coefficient (`x`, `_cons`, `2.g`, `1b.g#c.x`).
fn posted_design_column(term: &str) -> Option<FittedColumnSpec> {
    let mut column = FittedColumnSpec {
        stripe: (String::new(), term.to_string()),
        components: Vec::new(),
        is_base: false,
        is_empty: false,
        is_duplicate: false,
        is_omitted: false,
        drops_predicted_obs: false,
        perfect_pred_kept_value: 0.0,
    };
    if matches!(term, "_cons" | "o._cons") {
        column.components.push(FittedComponent::Constant);
        column.is_omitted = term != "_cons";
        return Some(column);
    }
    for part in term.split('#') {
        let part = parse_coef_component(part)?;
        if part.contrast_base.is_some() {
            return None;
        }
        column.is_base |= part.has_base;
        column.is_omitted |= part.has_base || part.has_omit;
        let var = part.ts_var();
        column.components.push(match part.level {
            Some(level) => FittedComponent::FactorLevel {
                var,
                level,
                tag: match (part.has_base, part.has_omit) {
                    (true, _) => LevelTag::Base,
                    (false, true) => LevelTag::Omitted,
                    (false, false) => LevelTag::Normal,
                },
            },
            None => FittedComponent::Continuous {
                var,
                omitted_tag: part.has_omit,
            },
        });
    }
    Some(column)
}

/// Recompute the group effects behind `predict, d` / `u` after `areg` and `xtreg, fe` from posted
/// results: as in Stata, the (`areg`: weighted) sum of `y - x'b` in each group of `e(sample)` over
/// its size. Observations with a missing `y` or `x'b` count in the size; to the sum, `areg` adds
/// nothing for them and `xtreg` the part that is not missing. With `resign`, the `areg` data
/// signature is taken again for the new variables.
fn refresh_native_group_effects(session: &mut StataSession, resign: bool) {
    let mut native = None;
    session.swap_active_estimation(&mut native);
    if let Some(est) = &mut native
        && (est.cmd == "areg" || is_xtreg_fe(est))
    {
        let refreshed = with_model_ts_columns(session, est, |session| {
            native_group_effects(session, est, resign)
        });
        // Without its variables the model cannot be evaluated; `predict` reports which is gone.
        let (effects, signature) = refreshed.unwrap_or_default();
        if let Some(fe) = est.absorbed_fe.first_mut() {
            fe.group_values = effects.into();
        }
        if resign {
            est.areg_sample_signature = signature;
        }
        // Other weights than the model's own count as changed data.
        if let Some(signature) = &mut est.areg_sample_signature
            && let Some(wexp) = est.macros.get("wexp")
            && signature.weight_expr.as_deref() != Some(weight_expression(wexp))
        {
            signature.hash_sum = signature.hash_sum.wrapping_add(1);
        }
    }
    session.swap_active_estimation(&mut native);
}

/// Run `body` with the time-series columns (`L.x`) of a native record's model materialized.
fn with_model_ts_columns<T>(
    session: &mut StataSession,
    est: &EstimationResult,
    body: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    use crate::dataset::ts_ops::{is_ts_column_name, materialize_ts_columns, with_ts_columns};
    let mut terms = vec![est.depvar.clone()];
    terms.extend(
        est.design
            .columns
            .iter()
            .flat_map(|c| &c.components)
            .filter_map(|component| match component {
                FittedComponent::Continuous { var, .. }
                | FittedComponent::FactorLevel { var, .. } => Some(var.clone()),
                FittedComponent::Constant => None,
            }),
    );
    terms.retain(|term| is_ts_column_name(term));
    with_ts_columns(session, true, |session| {
        materialize_ts_columns(session, &terms)?;
        body(session)
    })
}

/// Whether the data still match the signature an `areg` record took of them, over the
/// observations of a replacement `esample` if there is one.
fn areg_data_intact(
    session: &mut StataSession,
    est: &EstimationResult,
    esample: Option<&[bool]>,
) -> bool {
    let Some(taken) = &est.areg_sample_signature else {
        return false;
    };
    let rows = sample_rows(esample.or_else(|| session.e_sample()));
    with_model_ts_columns(session, est, |session| {
        AregSampleSignature::compute(
            session,
            &est.depvar,
            &est.design,
            &taken.absorb_var,
            taken.weight_expr.as_deref(),
            &rows,
        )
    })
    .is_ok_and(|now| now.as_ref() == Some(taken))
}

/// The observations marked in an estimation sample.
fn sample_rows(sample: Option<&[bool]>) -> Vec<usize> {
    let used = sample.unwrap_or_default();
    (0..used.len()).filter(|&row| used[row]).collect()
}

/// The expression of an `e(wexp)` value (`= w`).
fn weight_expression(wexp: &str) -> &str {
    wexp.trim_start().trim_start_matches('=').trim()
}

type GroupEffects = std::collections::BTreeMap<FeGroupKey, f64>;

fn native_group_effects(
    session: &StataSession,
    est: &EstimationResult,
    resign: bool,
) -> Result<(GroupEffects, Option<AregSampleSignature>), SessionError> {
    let Some([group_var]) = est.absorbed_fe.first().map(|fe| fe.group_vars.as_slice()) else {
        return Ok(Default::default());
    };
    let ds = session.dataset();
    let column = |name: &str| {
        ds.variable(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
    };
    let (group, depvar) = (column(group_var)?, column(&est.depvar)?);
    let weight = est
        .areg_sample_signature
        .as_ref()
        .and_then(|signature| signature.weight_expr.as_deref());
    let weight_ast = weight.map(crate::runtime::expr::parse_expr).transpose()?;
    let rows = sample_rows(session.e_sample());
    let mut sums: std::collections::BTreeMap<FeGroupKey, (f64, f64)> = Default::default();
    for &row in &rows {
        let xb = est
            .design
            .evaluate_xb(ds, row, &est.b, UnseenLevelPolicy::Zero)?;
        let key = group
            .data()
            .get(row)
            .and_then(|cell| FeKeyAtom::from_stata_value(&cell));
        let weight = match &weight_ast {
            Some(ast) => crate::runtime::expr::eval_expr(ast, session, Some(row))?.as_num()?,
            None => StataNum::Finite(1.0),
        };
        let y = match depvar.data().get_num(row) {
            Some(StataNum::Finite(y)) => Some(y),
            _ => None,
        };
        let residual = if est.cmd == "areg" {
            y.zip(xb).map_or(0.0, |(y, xb)| y - xb)
        } else {
            y.unwrap_or(0.0) - xb.unwrap_or(0.0)
        };
        if let (Some(key), StataNum::Finite(w)) = (key, weight) {
            let (total, weights) = sums.entry(FeGroupKey::Tuple(vec![key])).or_default();
            *total += w * residual;
            *weights += w;
        }
    }
    let effects = sums
        .into_iter()
        .filter(|(_, (_, weights))| *weights > 0.0)
        .map(|(key, (total, weights))| (key, total / weights))
        .collect();
    let signature = if resign && est.cmd == "areg" {
        AregSampleSignature::compute(session, &est.depvar, &est.design, group_var, weight, &rows)?
    } else {
        None
    };
    Ok((effects, signature))
}

fn eval_number(session: &StataSession, text: &str) -> Result<f64, SessionError> {
    match eval_scalar_expr(session, text.trim())? {
        StataScalar::Float(v) => Ok(v),
        _ => Err(SessionError::syntax(format!("`{text}` is not a number"))),
    }
}

/// `ereturn display`: coefficient table from `e(b)`/`e(V)`.
pub fn exec_ereturn_display(session: &mut StataSession, text: &str) -> Result<(), SessionError> {
    let level = parse_level(session, crate::commands::split_options(text).1)?;
    let stripes = posted_coefs(session)?.b.col_stripes.clone();
    crate::runtime::ado_spine::check_error_codes(session)?;
    let table = crate::runtime::ado_spine::generic_coef_table(session, level);
    let values = table.map(|table| (table.row_stripes[2].1.clone(), mat_vals(&table)));
    let (stat, values) = values.unwrap_or_default();
    let mut lines = vec![format!(
        "{:>12} | {:>11} {:>10} {stat:>8} {:>6}  [{level}% conf. interval]",
        "",
        "Coefficient",
        "Std. err.",
        format!("P>|{stat}|")
    )];
    let fixed = |x: f64, digits: usize| match x.is_finite() {
        true => format!("{x:.digits$}"),
        false => ".".to_string(),
    };
    for (idx, (_, name)) in stripes.iter().enumerate() {
        let [b, se, stat, p, ll, ul] =
            [0, 1, 2, 3, 4, 5].map(|row| values[row * stripes.len() + idx]);
        lines.push(format!(
            "{name:>12} | {:>11} {:>10} {:>8} {:>6}  {:>10} {:>10}",
            fmt_cell(b),
            fmt_cell(se),
            fixed(stat, 2),
            fixed(p, 3),
            fmt_cell(ll),
            fmt_cell(ul)
        ));
    }
    let shown = session.output_enabled();
    if shown {
        for line in lines {
            session.write_output_line(&line);
        }
    }
    // Like Stata 19.5, `ereturn display` is r-class: `r(table)` (b, se, t|z, pvalue, ll, ul, df,
    // crit, eform rows), `r(level)`, `r(k_eform)`, and (when displayed) `r(PT)` (`k x 6` display
    // matrix) plus `r(PT_has_cnotes)`, `r(PT_has_legend)`, `r(PT_k_ctitles)`.
    if let Some(table) = crate::runtime::ado_spine::generic_coef_table(session, level) {
        let banner = session
            .e_returns()
            .get_macro("vcetype")
            .is_some_and(|v| !v.trim().is_empty());
        let pt = if shown {
            let k = table.cols;
            let mut vals = Vec::with_capacity(k * 6);
            for j in 0..k {
                // Black-box Stata 19.5: `r(PT)` has `.b` beside the coefficient for every code, also
                // for those that leave `r(table)` as it is.
                let error = crate::runtime::ado_spine::error_code(session.e_returns(), j);
                let is_hidden = error.is_some_and(|code| (1..=10).any(|c| f64::from(c) == code));
                for r_idx in 0..6 {
                    vals.push(match is_hidden && r_idx > 0 {
                        true => MatrixCell::Missing(StataMissing::B),
                        false => table.values[r_idx * k + j],
                    });
                }
            }
            Some(crate::session::StataMatrix {
                rows: k,
                cols: 6,
                row_stripes: (1..=k).map(|i| (String::new(), format!("r{i}"))).collect(),
                col_stripes: (1..=6).map(|c| (String::new(), format!("c{c}"))).collect(),
                values: vals,
                notes: Default::default(),
            })
        } else {
            None
        };
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("level", StataScalar::from_f64(level));
        r.set_scalar("k_eform", StataScalar::from_f64(1.0));
        r.set_matrix("table", table);
        if let Some(pt_mat) = pt {
            r.set_scalar("PT_has_cnotes", StataScalar::from_f64(0.0));
            r.set_scalar("PT_has_legend", StataScalar::from_f64(0.0));
            r.set_scalar(
                "PT_k_ctitles",
                StataScalar::from_f64(if banner { 2.0 } else { 1.0 }),
            );
            r.set_matrix("PT", pt_mat);
        }
    }
    Ok(())
}

fn parse_level(session: &StataSession, opts: &str) -> Result<f64, SessionError> {
    let default_level = match eval_scalar_expr(session, "c(level)") {
        Ok(StataScalar::Float(v)) if (10.0..=99.99).contains(&v) => v,
        _ => 95.0,
    };
    let mut level = default_level;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        let lower = opt.name.to_ascii_lowercase();
        if matches!(lower.as_str(), "l" | "le" | "lev" | "leve" | "level") {
            let Some(raw) = opt.arg.as_deref() else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {}() incorrectly specified", opt.name),
                ));
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                level = default_level;
                continue;
            }
            level = eval_number(session, trimmed)?;
            if !(10.0..=99.99).contains(&level) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
        }
    }
    Ok(level)
}

// =============================================================================================
// Linear forms of coefficients (`test`, `lincom`)
// =============================================================================================

#[derive(Debug, Clone)]
struct LinForm {
    coefs: Vec<f64>,
    cons: f64,
}

impl LinForm {
    fn constant(k: usize, v: f64) -> Self {
        Self {
            coefs: vec![0.0; k],
            cons: v,
        }
    }

    fn is_const(&self) -> bool {
        self.coefs.iter().all(|c| *c == 0.0)
    }

    fn scale(mut self, s: f64) -> Self {
        self.coefs.iter_mut().for_each(|c| *c *= s);
        self.cons *= s;
        self
    }

    fn over(mut self, s: f64) -> Self {
        self.coefs.iter_mut().for_each(|c| *c /= s);
        self.cons /= s;
        self
    }

    fn add(mut self, other: &Self, sign: f64) -> Self {
        for (a, b) in self.coefs.iter_mut().zip(&other.coefs) {
            *a += sign * b;
        }
        self.cons += sign * other.cons;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
enum LTok {
    Num(f64),
    /// `(eq, name, from_explicit_b)`: `from_explicit_b` is `true` for `_b[...]` / `_coef[...]`.
    Coef(Option<String>, String, bool),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

/// `true` for `<digits>[.<digits>]e` / `E` (a numeric mantissa awaiting a signed exponent).
fn is_mantissa_with_exponent_marker(word: &str) -> bool {
    let Some(mantissa) = word.strip_suffix(['e', 'E']) else {
        return false;
    };
    let mut dots = 0;
    let mut digits = 0;
    for c in mantissa.chars() {
        match c {
            '0'..='9' => digits += 1,
            '.' => dots += 1,
            _ => return false,
        }
    }
    digits > 0 && dots <= 1
}

/// A name in brackets without the pair of quotes around all of it. `None` for what Stata 19.5 cuts
/// off (`"x"z`), does not find (`" x "`) or reads as the first name (`""`).
fn unquoted_name(text: &str) -> Option<&str> {
    let text = text.trim();
    let within = |open, close| text.strip_prefix(open)?.strip_suffix(close);
    let inner = within("`\"", "\"'")
        .or_else(|| within("\"", "\""))
        .unwrap_or(text);
    (!inner.is_empty() && !inner.contains('"') && inner.trim() == inner).then_some(inner)
}

/// The equation and the name of `_b["x"]`, `_b["eq:x"]`, `_b["eq":"x"]` and `["eq"]_b[x]` without
/// their quotes, see [`unquoted_name`].
fn quoted_coef_name(eq: Option<&str>, name: &str) -> Option<(Option<String>, String)> {
    let Some(eq) = eq else {
        return Some((None, unquoted_name(name)?.to_string()));
    };
    let both = format!("{eq}:{name}");
    let (eq, name) = match unquoted_name(&both) {
        Some(both) => both.split_once(':')?,
        None => (unquoted_name(eq)?, unquoted_name(name)?),
    };
    Some((Some(eq.to_string()), name.to_string()))
}

/// An equation in a quoted reference: a name. In quotes, Stata 19.5 reads `_` and `#k` in other ways
/// than without (`["#1"]x` after `regress` is r(303), `["_"]x` looks in all equations).
fn is_equation_name(eq: &str) -> bool {
    is_valid_eq_ref(eq) && eq != "_" && !eq.starts_with('#')
}

/// Every byte of a multi-byte UTF-8 character is >= 0x80, so names with Unicode letters
/// (`1.région`, which `testparm i.région` passes on) are taken whole.
fn is_coef_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || !b.is_ascii() || matches!(b, b'_' | b'.' | b'#' | b'@')
}

/// The expression of `test` or `lincom` without the quotes that Stata 19.5 drops before it reads
/// names: around a word (`"x" + "z"`, `"x = z"`, open at the end of the line), around an equation
/// (`["eq"]x`) and around the name behind it (`[eq]"x"`). `_b["x"]` is left to the lookup. All other
/// quotes are refused, also where Stata drops them and reads another name (`[eq]"x"z`, `x"z"`).
fn without_name_quotes(text: &str, is_test: bool) -> Result<String, SessionError> {
    if !text.contains('"') {
        return Ok(text.to_string());
    }
    // The text in the quotes at the start of `s` and what follows them (`None`: they stay open).
    fn quoted(s: &str) -> Option<(&str, Option<&str>)> {
        let (inner, close) = match s.strip_prefix("`\"") {
            Some(inner) => (inner, "\"'"),
            None => (s.strip_prefix('"')?, "\""),
        };
        Some(match inner.split_once(close) {
            Some((inner, after)) => (inner, Some(after)),
            None => (inner, None),
        })
    }
    let is_whole = |s: &str| {
        let count = |c: char| s.matches(c).count();
        !s.trim().is_empty()
            && !s.contains(['`', '\''])
            && count('(') == count(')')
            && count('[') == count(']')
    };
    let mut out = String::with_capacity(text.len());
    let (mut rest, mut depth, mut is_word_start) = (text, 0usize, true);
    let mut has_name_behind_equation = false;
    while let Some(ch) = rest.chars().next() {
        if let Some((inner, after)) = quoted(rest) {
            if !is_word_start || depth > 0 || inner.contains('"') {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            if !is_whole(inner) {
                return Err(SessionError::syntax(format!("invalid name \"{inner}\"")));
            }
            out.push_str(inner);
            out.push(' ');
            rest = after.unwrap_or_default();
            continue;
        }
        if ch == '['
            && let Some((inner, after)) = rest[1..].split_once(']')
        {
            if inner.matches('"').count() % 2 == 1 {
                return Err(SessionError::runtime(132, "too few quotes"));
            }
            (rest, is_word_start) = (after, false);
            if out.ends_with("_b") || out.ends_with("_coef") {
                out.push_str(&format!("[{inner}]"));
                continue;
            }
            let name = quoted(after);
            let eq = unquoted_name(inner)
                .filter(|eq| (name.is_none() && !inner.contains('"')) || is_equation_name(eq))
                .ok_or_else(|| SessionError::runtime(303, "equation not found"))?;
            out.push_str(&format!("[{eq}]"));
            if let Some((name, after)) = name {
                let is_end = |c: char| c.is_whitespace() || "=+-*/)".contains(c);
                rest = after
                    .filter(|after| after.is_empty() || after.starts_with(is_end))
                    .filter(|_| !name.is_empty() && name.bytes().all(is_coef_name_byte))
                    .ok_or_else(|| SessionError::syntax(format!("invalid name \"{name}\"")))?;
                out.push_str(name);
                has_name_behind_equation = true;
            }
            continue;
        }
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        is_word_start = ch.is_whitespace();
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    // Beside quotes, the equations `_` and `#k` and a blank between `[eq]` and the name are refused.
    let brackets = || out.split('[').filter_map(|part| part.split_once(']'));
    let is_unnamed = |inner: &str| {
        let (eq, _) = inner.split_once(':').unwrap_or((inner, ""));
        inner.trim_start().starts_with('#') || eq.trim() == "_"
    };
    let is_detached = |after: &str| {
        let name = after.trim_start();
        name.len() < after.len() && name.bytes().next().is_some_and(is_coef_name_byte)
    };
    if brackets().any(|(inner, after)| is_unnamed(inner) || is_detached(after)) {
        return Err(SessionError::runtime(303, "equation not found"));
    }
    // Stata reads each group of `test (x = 0) ([eq]"z")` on its own, with `=` or as a list.
    if is_test && out.contains('(') {
        return Err(SessionError::syntax(
            "test: quotes are not supported together with parentheses",
        ));
    }
    // Without `=`, `test` takes a list of names. Stata refuses numbers, sums and `_b[x]` there and
    // reads `[eq]"x"` as the first coefficient of the equation.
    let first = out.split('[').next().unwrap_or_default();
    let words = || {
        let outside = std::iter::once(first).chain(brackets().map(|(_, after)| after));
        outside.flat_map(str::split_whitespace)
    };
    let is_name = |word: &str| {
        let word = word.trim_start_matches(':');
        let is_number = !word.starts_with(char::is_alphabetic) && word.parse::<f64>().is_ok();
        !is_number && !matches!(word, "_b" | "_coef") && word.bytes().all(is_coef_name_byte)
    };
    if is_test
        && !words().any(|word| word.contains('='))
        && (has_name_behind_equation || !words().all(is_name))
    {
        return Err(SessionError::runtime(
            111,
            "test: a list of names is required",
        ));
    }
    Ok(out)
}

fn ltokenize(text: &str) -> Result<Vec<LTok>, SessionError> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut pending_eq: Option<String> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' => i += 1,
            b'+' => {
                out.push(LTok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(LTok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(LTok::Star);
                i += 1;
            }
            b'/' => {
                // Where an operand starts, `/cut1` is a free parameter (black-box Stata 19.5).
                let is_division = matches!(
                    out.last(),
                    Some(LTok::Num(_) | LTok::Coef(..) | LTok::RParen)
                );
                let is_name = |b: &u8| b.is_ascii_alphabetic() || *b == b'_';
                match !is_division && bytes.get(i + 1).is_some_and(is_name) {
                    true => pending_eq = Some("/".to_string()),
                    false => out.push(LTok::Slash),
                }
                i += 1;
            }
            b'(' => {
                out.push(LTok::LParen);
                i += 1;
            }
            b')' => {
                out.push(LTok::RParen);
                i += 1;
            }
            b'[' => {
                let close = text[i..]
                    .find(']')
                    .map(|c| c + i)
                    .ok_or_else(|| SessionError::syntax("unmatched `[`"))?;
                pending_eq = Some(text[i + 1..close].trim().to_string());
                i = close + 1;
            }
            _ if is_coef_name_byte(b) => {
                let mut j = i;
                while j < bytes.len() && is_coef_name_byte(bytes[j]) {
                    j += 1;
                }
                // Signed exponent of a numeric literal (`1e-7`, `3.2E+5`).
                if is_mantissa_with_exponent_marker(&text[i..j])
                    && j + 1 < bytes.len()
                    && matches!(bytes[j], b'+' | b'-')
                    && bytes[j + 1].is_ascii_digit()
                {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                let word = &text[i..j];
                if (word == "_b" || word == "_coef") && j < bytes.len() && bytes[j] == b'[' {
                    let close = text[j..]
                        .find(']')
                        .map(|c| c + j)
                        .ok_or_else(|| SessionError::syntax("unmatched `[`"))?;
                    let inner = text[j + 1..close].trim();
                    let (eq, name) = match inner.split_once(':') {
                        Some((e, n)) => (Some(e.trim().to_string()), n.trim().to_string()),
                        None => (pending_eq.take(), inner.to_string()),
                    };
                    out.push(LTok::Coef(eq, name, true));
                    i = close + 1;
                    continue;
                }
                if pending_eq.is_none()
                    && let Ok(v) = word.parse::<f64>()
                {
                    out.push(LTok::Num(v));
                } else {
                    out.push(LTok::Coef(pending_eq.take(), word.to_string(), false));
                }
                i = j;
            }
            _ => {
                let ch = text[i..]
                    .chars()
                    .next()
                    .unwrap_or(char::REPLACEMENT_CHARACTER);
                return Err(SessionError::syntax(format!(
                    "unexpected `{ch}` in coefficient expression"
                )));
            }
        }
    }
    Ok(out)
}

struct LParser<'a> {
    view: &'a CoefView,
    session: Option<&'a StataSession>,
    toks: Vec<LTok>,
    pos: usize,
}

impl LParser<'_> {
    /// Whether the next token is `tok`, which is read then.
    fn next_is(&mut self, tok: &LTok) -> bool {
        let found = self.toks.get(self.pos) == Some(tok);
        self.pos += usize::from(found);
        found
    }

    /// As in every expression, `-` binds tighter than `+` and `/` tighter than `*`.
    fn sum(&mut self) -> Result<LinForm, SessionError> {
        let mut acc = self.difference()?;
        while self.next_is(&LTok::Plus) {
            acc = acc.add(&self.difference()?, 1.0);
        }
        Ok(acc)
    }

    fn difference(&mut self) -> Result<LinForm, SessionError> {
        let mut acc = self.product()?;
        while self.next_is(&LTok::Minus) {
            acc = acc.add(&self.product()?, -1.0);
        }
        Ok(acc)
    }

    fn product(&mut self) -> Result<LinForm, SessionError> {
        let mut acc = self.quotient()?;
        while self.next_is(&LTok::Star) {
            let rhs = self.quotient()?;
            acc = if acc.is_const() {
                rhs.scale(acc.cons)
            } else if rhs.is_const() {
                acc.scale(rhs.cons)
            } else {
                return Err(Self::nonlinear());
            };
        }
        Ok(acc)
    }

    fn quotient(&mut self) -> Result<LinForm, SessionError> {
        let mut acc = self.unary()?;
        while self.next_is(&LTok::Slash) {
            let rhs = self.unary()?;
            if !rhs.is_const() {
                return Err(Self::nonlinear());
            }
            acc = acc.over(rhs.cons);
        }
        Ok(acc)
    }

    fn nonlinear() -> SessionError {
        SessionError::runtime(131, "nonlinear expression not allowed")
    }

    fn unary(&mut self) -> Result<LinForm, SessionError> {
        match self.toks.get(self.pos) {
            Some(LTok::Minus) => {
                self.pos += 1;
                Ok(self.unary()?.scale(-1.0))
            }
            Some(LTok::Plus) => {
                self.pos += 1;
                self.unary()
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Result<LinForm, SessionError> {
        let k = self.view.k();
        match self.toks.get(self.pos).cloned() {
            Some(LTok::Num(v)) => {
                self.pos += 1;
                Ok(LinForm::constant(k, v))
            }
            Some(LTok::Coef(eq, name, from_b)) => {
                self.pos += 1;
                // Handle `scalar(name)`, `r(name)`, `e(name)` inside `lincom`/`test` expressions.
                if !from_b
                    && eq.is_none()
                    && matches!(name.to_ascii_lowercase().as_str(), "scalar" | "r" | "e")
                    && self.toks.get(self.pos) == Some(&LTok::LParen)
                    && let Some(LTok::Coef(None, inner, false)) =
                        self.toks.get(self.pos + 1).cloned()
                    && self.toks.get(self.pos + 2) == Some(&LTok::RParen)
                {
                    self.pos += 3;
                    let ns = name.to_ascii_lowercase();
                    // Black-box Stata 19.5: `lincom` and `test` are `rclass` commands, so `r()`
                    // is cleared before evaluating their expressions — any `r(...)` reference
                    // evaluates to missing (`.`), causing `lincom` to return `r(504)` and `test`
                    // to drop the constraint (`F = .`, `p = .`). `scalar()` and `e()` survive.
                    if ns == "r" {
                        return Ok(LinForm::constant(k, f64::NAN));
                    }
                    let val = self.session.and_then(|sess| match ns.as_str() {
                        "scalar" => sess.scalar(&inner).map(|s| match s {
                            StataScalar::Float(v) if v.is_finite() => *v,
                            _ => f64::NAN,
                        }),
                        "e" => Some(sess.e_returns().get_scalar(&inner).map_or(
                            f64::NAN,
                            |s| match s {
                                StataScalar::Float(v) if v.is_finite() => *v,
                                _ => f64::NAN,
                            },
                        )),
                        _ => None,
                    });
                    return match val {
                        Some(v) => Ok(LinForm::constant(k, v)),
                        None => Err(SessionError::runtime(111, format!("{inner} not found"))),
                    };
                }
                // Black-box Stata 19.5: bare `x#z` (two bare names without `.`) in `lincom`/`test`
                // is `r(198)`, whereas `_b[x#z]` and `1.run#EC` (having a `.`) are valid.
                if !from_b && name.contains('#') && !name.contains('.') {
                    return Err(SessionError::syntax(format!(
                        "invalid interaction `{name}`"
                    )));
                }
                let found = if from_b {
                    self.view.find(eq.as_deref(), &name)
                } else {
                    self.view.find_lincom(eq.as_deref(), &name)
                };
                if let Some(idx) = found {
                    let mut f = LinForm::constant(k, 0.0);
                    f.coefs[idx] = 1.0;
                    Ok(f)
                } else if !from_b
                    && eq.is_none()
                    && let Some(sess) = self.session
                    && let Some(StataScalar::Float(v)) = sess.scalar(&name)
                    && v.is_finite()
                {
                    Ok(LinForm::constant(k, *v))
                } else {
                    Err(SessionError::runtime(111, format!("{name} not found")))
                }
            }
            Some(LTok::LParen) => {
                self.pos += 1;
                let f = self.sum()?;
                if self.toks.get(self.pos) != Some(&LTok::RParen) {
                    return Err(SessionError::syntax("expected `)`"));
                }
                self.pos += 1;
                Ok(f)
            }
            other => Err(SessionError::syntax(format!(
                "invalid coefficient expression near {other:?}"
            ))),
        }
    }
}

fn parse_linform_with_session(
    view: &CoefView,
    session: Option<&StataSession>,
    text: &str,
) -> Result<LinForm, SessionError> {
    let toks = ltokenize(text)?;
    if toks.is_empty() {
        return Err(SessionError::syntax("expression required"));
    }
    let mut p = LParser {
        view,
        session,
        toks,
        pos: 0,
    };
    let f = p.sum()?;
    if p.pos != p.toks.len() {
        return Err(SessionError::syntax(format!("invalid expression `{text}`")));
    }
    Ok(f)
}

/// Constraint rows (`R`, `r`) of one `exp = exp [= exp ...]` equation.
fn parse_constraint(
    view: &CoefView,
    session: Option<&StataSession>,
    text: &str,
) -> Result<Vec<(Vec<f64>, f64)>, SessionError> {
    // `==` is accepted as `=` (`test (_b[x]==0)`; black-box verified against Stata 19.5).
    let text = text.replace("==", "=");
    let sides: Vec<&str> = text.split('=').collect();
    let forms = sides
        .iter()
        .map(|s| {
            if s.trim().is_empty() {
                Err(SessionError::syntax("invalid constraint"))
            } else {
                parse_linform_with_session(view, session, s)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    if forms.len() == 1 {
        let f = &forms[0];
        return Ok(vec![(f.coefs.clone(), -f.cons)]);
    }
    Ok(forms
        .windows(2)
        .map(|w| {
            let diff = w[0].clone().add(&w[1], -1.0);
            (diff.coefs, -diff.cons)
        })
        .collect())
}

// =============================================================================================
// test
// =============================================================================================

/// One linear restriction row `(R_j, r_j)` of a Wald test.
type Restriction = (Vec<f64>, f64);

/// `test [eq1=eq2[=eq3...]] [: varlist]`: every listed (default: every non-constant) coefficient is
/// equal across the equations. Returns `None` when `main` is another form. Black-box Stata 19.5: a
/// coefficient that one of the equations lacks is an error.
fn equation_equality_constraints(
    view: &CoefView,
    main: &str,
    with_cons: bool,
) -> Result<Option<Vec<Restriction>>, SessionError> {
    let Some(inner_end) = main.starts_with('[').then(|| main.find(']')).flatten() else {
        return Ok(None);
    };
    let inner = &main[1..inner_end];
    if !inner.contains('=') {
        return Ok(None);
    }
    let after = main[inner_end + 1..].trim();
    let varlist: Option<Vec<String>> = match after.strip_prefix(':') {
        Some(list) => Some(list.split_whitespace().map(str::to_string).collect()),
        None if after.is_empty() => None,
        None => return Ok(None),
    };
    let eqs: Vec<String> = inner.split('=').map(|e| e.trim().to_string()).collect();
    if eqs.len() < 2 || eqs.iter().any(String::is_empty) {
        return Err(SessionError::syntax("test: invalid equation list"));
    }
    for eq in &eqs {
        if !view.stripes.iter().any(|(e, _)| e == eq) {
            return Err(SessionError::runtime(
                303,
                format!("equation {eq} not found"),
            ));
        }
    }
    let vars: Vec<String> = match varlist {
        Some(list) if !list.is_empty() => list,
        _ => {
            let names = |eq: &String| -> Vec<String> {
                let of_eq = view.stripes.iter().filter(|(e, _)| e == eq);
                of_eq.map(|(_, name)| name.clone()).collect()
            };
            let mut first = names(&eqs[0]);
            for other in eqs[1..].iter().map(names) {
                if first.len() != other.len() || first.iter().any(|name| !other.contains(name)) {
                    let what = "the equations have different coefficients";
                    return Err(SessionError::runtime(111, what));
                }
            }
            first.retain(|name| with_cons || name != "_cons");
            first
        }
    };
    if vars.is_empty() {
        return Err(SessionError::runtime(
            198,
            "equations have no variables in common",
        ));
    }
    let k = view.k();
    let mut rows = Vec::new();
    for var in &vars {
        let first = view
            .find(Some(&eqs[0]), var)
            .ok_or_else(|| SessionError::runtime(111, format!("[{}]{var} not found", eqs[0])))?;
        for eq in &eqs[1..] {
            let other = view
                .find(Some(eq), var)
                .ok_or_else(|| SessionError::runtime(111, format!("[{eq}]{var} not found")))?;
            let mut row = vec![0.0; k];
            row[first] += 1.0;
            row[other] -= 1.0;
            rows.push((row, 0.0));
        }
    }
    Ok(Some(rows))
}

/// `test [eq]` (every non-`_cons` coefficient in equation `eq`) and `test [eq]: varlist`.
/// Returns `None` when `main` is another form (e.g. `[eq]x = 0` or `[eq]x [eq]z`).
fn single_equation_constraints(
    view: &CoefView,
    main: &str,
    with_cons: bool,
) -> Result<Option<Vec<Restriction>>, SessionError> {
    let Some(inner_end) = main.starts_with('[').then(|| main.find(']')).flatten() else {
        return Ok(None);
    };
    let inner = main[1..inner_end].trim();
    if inner.is_empty() || inner.contains('=') {
        return Ok(None);
    }
    let after = main[inner_end + 1..].trim();
    let varlist: Option<Vec<String>> = match after.strip_prefix(':') {
        Some(list) => Some(list.split_whitespace().map(str::to_string).collect()),
        None if after.is_empty() => None,
        None => return Ok(None),
    };
    let resolved_eq = if let Some(rest) = inner.strip_prefix('#')
        && let Ok(n) = rest.parse::<usize>()
        && n >= 1
    {
        let mut uniq: Vec<&str> = Vec::new();
        for (e, _) in &view.stripes {
            if !uniq.contains(&e.as_str()) {
                uniq.push(e.as_str());
            }
        }
        uniq.get(n - 1).copied().map(str::to_string)
    } else if view.stripes.iter().any(|(e, _)| e == inner) {
        Some(inner.to_string())
    } else if let Some(ts) = crate::dataset::ts_ops::parse_ts_varname(inner) {
        let canon = ts.canonical_name();
        view.stripes
            .iter()
            .any(|(e, _)| e == &canon)
            .then_some(canon)
    } else {
        None
    };
    let Some(eq) = resolved_eq else {
        return Err(SessionError::runtime(
            303,
            format!("equation {inner} not found"),
        ));
    };
    let k = view.k();
    let mut rows = Vec::new();
    match varlist {
        Some(list) if !list.is_empty() => {
            for var in &list {
                let idx = view
                    .find(Some(&eq), var)
                    .ok_or_else(|| SessionError::runtime(111, format!("[{eq}]{var} not found")))?;
                let mut row = vec![0.0; k];
                row[idx] = 1.0;
                rows.push((row, 0.0));
            }
        }
        Some(_) => {
            return Err(SessionError::syntax("test: varlist required after `:`"));
        }
        None => {
            for (idx, (e, name)) in view.stripes.iter().enumerate() {
                if e == &eq && (with_cons || name != "_cons") {
                    let mut row = vec![0.0; k];
                    row[idx] = 1.0;
                    rows.push((row, 0.0));
                }
            }
            if rows.is_empty() {
                return Err(SessionError::runtime(
                    111,
                    format!("equation {eq} has no non-constant coefficients"),
                ));
            }
        }
    }
    Ok(Some(rows))
}

/// Split a `test` varlist (`test x z`, `test [eq1]L2.x[eq1]L.x`, `test [eq1]_b[x][eq2]_b[x]`)
/// into individual coefficient-constraint tokens, splitting on whitespace and also before `[eq]`
/// when adjacent `[eq]coef` terms appear without separating spaces (black-box Stata 19.5).
fn split_test_varlist_tokens(main: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut bracket_depth = 0usize;
    let bytes = main.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() && bracket_depth == 0 {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            i += 1;
            continue;
        }
        if b == b'[' && bracket_depth == 0 && !cur.is_empty() {
            let is_coef_bracket =
                cur == "_b" || cur == "_coef" || cur.ends_with("]_b") || cur.ends_with("]_coef");
            if !is_coef_bracket {
                tokens.push(std::mem::take(&mut cur));
            }
        }
        if b == b'[' {
            bracket_depth += 1;
        } else if b == b']' {
            bracket_depth = bracket_depth.saturating_sub(1);
        }
        let ch = main[i..].chars().next().expect("valid char");
        cur.push(ch);
        i += ch.len_utf8();
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Execute `testparm varlist [, equal df(#) nosvyadjust]`: the joint Wald test that the
/// `varlist` coefficients of the first `e(b)` equation are zero (`equal`: equal to each other).
///
/// Black-box Stata 19.5: each term is matched against the
/// `e(b)` column names by variable and factor level, ignoring the base / omitted marks typed in
/// the term; the marks on the `e(b)` names decide (see `parse_coef_name`: base and omitted
/// coefficients are never tested, and `bn` is not a base). A factor component is every level with
/// `i.` or a base operator (`ib1.`, `b1.`, `ib(2).`, `ib(first).`, `bn.`, and standalone `1b.`),
/// the listed levels with `i(1 3).`, and one level with `#.` (other marks ignored: `1o.`, `o1.`,
/// `1bn.`, and `1b.` inside an interaction); see `classify_testparm_operator`. `c.x` and a bare
/// `x` are continuous, except that every bare name of a token with `#` / `##` is a factor
/// (`g##h` is `i.g##i.h`). Plain names expand as a dataset varlist (wildcards,
/// ranges, abbreviations), `(g h)` groups distribute an operator, interactions match in any
/// component order, and `a##b` is `a b a#b`.
/// Terms without a coefficient are skipped; nothing left to test is r(111), an invalid name or
/// a factor range (`1.g-3.g`) r(198), and `equal` with a single coefficient r(102).
/// Terms naming the same factor more than once merge (see `merge_testparm_terms`:
/// `ib(last).g 1.g` tests only `1.g`), two different base operators for one factor are r(198),
/// and names may hold any Unicode letter (`testparm i.région`).
/// `equation()` takes an equation by name or as `#1`, `#2`, ...; without it the terms are tested in
/// all equations. An option given twice is r(198). An error leaves an empty `r()`.
pub fn exec_testparm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (main, opts) = crate::commands::split_options(rest);
    let mut equal = false;
    let mut equation = String::new();
    let mut passthrough: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    if main.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    // Black-box Stata 19.5: an unknown variable is reported before a wrong option.
    let mut terms: Vec<TpTerm> = Vec::new();
    let list = crate::commands::join_range_spacing(main);
    for token in split_testparm_tokens(&crate::dataset::ts_ops::dot_number_lists(&list)) {
        terms.extend(parse_testparm_token(
            session.dataset(),
            &dot_operator_group(token),
        )?);
    }
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        let arg = opt.arg.as_deref().map(str::trim);
        let is = |word: &str, least: usize| opt.name.len() >= least && word.starts_with(&*opt.name);
        let name = match arg {
            Some(_) if is("equation", 2) => "equation",
            Some(_) if opt.name == "df" => "df",
            None if is("equal", 1) => "equal",
            None if is("nosvyadjust", 5) => "nosvyadjust",
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        };
        if !seen.insert(name) {
            return Err(SessionError::option_not_allowed(name));
        }
        let arg = arg.unwrap_or_default();
        match name {
            "equal" => equal = true,
            "nosvyadjust" => passthrough.push(name.to_string()),
            "equation" => equation = arg.to_string(),
            _ => {
                if let Some(df) = crate::runtime::ado_loader::positive_number_option(arg)? {
                    passthrough.push(format!("df({df:e})"));
                }
            }
        }
    }
    let view = coef_view(session)?;
    if seen.contains("nosvyadjust") && session.e_returns().get_macro("prefix") != Some("svy") {
        return Err(SessionError::option_not_allowed("nosvyadjust"));
    }
    let first_eq = view
        .stripes
        .first()
        .map(|(e, _)| e.clone())
        .unwrap_or_default();
    // Black-box Stata 19.5: `testparm` matches candidate names against the first equation only
    // (except after `mlogit` when the first outcome is the base, `e(ibaseout) == 1`, where every
    // stripe in equation 1 is omitted `o.` and Stata matches against the second equation), then
    // delegates those matched names to `test`, which tests them across every equation.
    let match_eq = if !equation.is_empty() {
        let mut names: Vec<&String> = view.stripes.iter().map(|(e, _)| e).collect();
        names.dedup();
        let number = equation.strip_prefix('#').and_then(|n| n.parse().ok());
        let found = match number {
            Some(number) => names.iter().zip(1..).find(|(_, n)| *n == number),
            None => names.iter().zip(1..).find(|(name, _)| ***name == equation),
        };
        let rc = if first_eq.is_empty() || number == Some(0) {
            111
        } else {
            303
        };
        let missing = || SessionError::runtime(rc, format!("equation {equation} not found"));
        found.ok_or_else(missing)?.0.to_string()
    } else if session.e_returns().get_macro("cmd") == Some("mlogit")
        && matches!(
            session.e_returns().get_scalar("ibaseout"),
            Some(StataScalar::Float(v)) if (*v - 1.0).abs() < 1e-12
        )
    {
        view.stripes
            .iter()
            .map(|(e, _)| e)
            .find(|e| **e != first_eq)
            .cloned()
            .unwrap_or(first_eq)
    } else {
        first_eq
    };
    let coefs: Vec<(&str, Vec<TpPart>, bool)> = view
        .stripes
        .iter()
        .filter(|(e, _)| *e == match_eq)
        .map(|(_, n)| {
            let (parts, skipped) = parse_coef_name(n);
            (n.as_str(), parts, skipped)
        })
        .collect();
    let mut picked: Vec<String> = Vec::new();
    for term in merge_testparm_terms(terms)? {
        for (name, parts, skipped) in &coefs {
            if !*skipped && interaction_matches(&term, parts) && !picked.iter().any(|p| p == name) {
                picked.push((*name).to_string());
            }
        }
    }
    if picked.is_empty() {
        return Err(SessionError::runtime(111, "no such variables"));
    }
    if !(equation.is_empty() || match_eq.is_empty()) {
        for name in &mut picked {
            *name = format!("[{match_eq}]{name}");
        }
    }
    let mut spec = if equal {
        if picked.len() < 2 {
            return Err(SessionError::runtime(102, "too few variables specified"));
        }
        picked[1..]
            .iter()
            .map(|n| format!("({} = {n})", picked[0]))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        picked.join(" ")
    };
    if !passthrough.is_empty() {
        spec.push_str(", ");
        spec.push_str(&passthrough.join(" "));
    }
    exec_test(session, &spec)
}

/// Puts the dot into `L(x z)` and `L(1)F(x)`. Black-box Stata 19.5: `testparm` reads time-series
/// operators in front of names in parentheses as `L.(x z)` and `L(1)F.(x)`. The number list has its
/// dot already: `L(1).F(x)`. Behind a digit there is no such dot: `l1(x)` is the variables `l1` and `x`.
fn dot_operator_group(token: String) -> String {
    let dotted = || {
        let head = token.strip_suffix(')')?;
        let (operators, names) = head.split_at(head.rfind('(')?);
        let mut depth = 0usize;
        let is_chain = operators.bytes().all(|b| {
            depth = (depth + usize::from(b == b'(')).saturating_sub(usize::from(b == b')'));
            depth > 0 || b").LFDSlfds0123456789".contains(&b)
        });
        let starts = |text: &str, ok: fn(char) -> bool| text.starts_with(ok);
        (is_chain
            && starts(operators, char::is_alphabetic)
            && operators.ends_with(|c: char| "LFDSlfds".contains(c))
            && starts(&names[1..], |c| c.is_alphabetic() || c == '_'))
        .then(|| format!("{operators}.{names})"))
    };
    dotted().unwrap_or(token)
}

/// One component of a `testparm` term or of an `e(b)` column name.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TpPart {
    /// A continuous variable, with its time-series operator (upper case, `""` for none).
    Cont { var: String, ts: String },
    /// A factor variable at the given levels (`None`: every level).
    Factor {
        var: String,
        levels: Option<Vec<i64>>,
    },
}

/// Whether the term components `term` match the coefficient components `coef` in some order.
fn interaction_matches(term: &[TpPart], coef: &[TpPart]) -> bool {
    fn part_matches(t: &TpPart, c: &TpPart) -> bool {
        match (t, c) {
            (TpPart::Cont { var: a, ts: ta }, TpPart::Cont { var: b, ts: tb }) => {
                a == b && ta == tb
            }
            (
                TpPart::Factor { var: a, levels },
                TpPart::Factor {
                    var: b,
                    levels: Some(level),
                },
            ) => a == b && levels.as_ref().is_none_or(|ls| ls.contains(&level[0])),
            _ => false,
        }
    }
    fn assign(term: &[TpPart], coef: &[TpPart], used: &mut Vec<bool>) -> bool {
        let Some((first, rest)) = term.split_first() else {
            return true;
        };
        for (j, c) in coef.iter().enumerate() {
            if !used[j] && part_matches(first, c) {
                used[j] = true;
                if assign(rest, coef, used) {
                    return true;
                }
                used[j] = false;
            }
        }
        false
    }
    term.len() == coef.len() && assign(term, coef, &mut vec![false; coef.len()])
}

/// `(components, skipped)` of an `e(b)` column name. Black-box Stata 19.5: a coefficient with an
/// omitted component (`1o.g`, `o.x`, `0b.g#co.x`, `1oL.g`) or with every component a base level
/// (`0b.g`, `0bL.g`, `0b.g#0b.h`) is skipped; `0b.g#1.h` and `0b.g#c.x` (cell-means interactions)
/// are tested.
fn parse_coef_name(name: &str) -> (Vec<TpPart>, bool) {
    let mut omitted = false;
    let mut all_base = true;
    let parts = name
        .split('#')
        .map(|comp| {
            if let Some(parsed) = parse_coef_component(comp)
                && parsed.contrast_base.is_none()
            {
                omitted |= parsed.has_omit;
                all_base &= parsed.has_base;
                if let Some(level) = parsed.level {
                    return TpPart::Factor {
                        var: parsed.ts_var(),
                        levels: Some(vec![level]),
                    };
                }
                return TpPart::Cont {
                    var: parsed.var,
                    ts: parsed.ts,
                };
            }
            let Some((ops, var)) = comp.split_once('.') else {
                all_base = false;
                return TpPart::Cont {
                    var: comp.to_string(),
                    ts: String::new(),
                };
            };
            let lower = ops.to_ascii_lowercase();
            omitted |= lower.contains('o');
            all_base &= base_marked(&lower);
            let digits: String = ops.chars().filter(char::is_ascii_digit).collect();
            let letters: String = ops
                .chars()
                .filter(|c| !c.is_ascii_digit() && !matches!(c, 'b' | 'n' | 'o' | 'c'))
                .collect();
            if !lower.contains('c') && letters.is_empty() && !digits.is_empty() {
                TpPart::Factor {
                    var: var.to_string(),
                    levels: digits.parse().ok().map(|l| vec![l]),
                }
            } else {
                TpPart::Cont {
                    var: var.to_string(),
                    ts: ops
                        .chars()
                        .filter(|c| !matches!(c, 'b' | 'n' | 'o' | 'c'))
                        .collect::<String>()
                        .to_ascii_uppercase(),
                }
            }
        })
        .collect();
    (parts, omitted || all_base)
}

/// A `b` operator that is not part of `bn` (no base).
fn base_marked(ops_lower: &str) -> bool {
    let bytes = ops_lower.as_bytes();
    bytes
        .iter()
        .enumerate()
        .any(|(i, &c)| c == b'b' && bytes.get(i + 1) != Some(&b'n'))
}

/// The whitespace-separated tokens of a `testparm` varlist, keeping `( ... )` groups whole.
fn split_testparm_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for c in text.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if c.is_whitespace() && depth == 0 {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The base a factor operator declares (black-box Stata 19.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TpBase {
    /// No base declared: `i.`, a bare factor, an explicit level, a continuous variable.
    Default,
    /// A numeric base `ib#.`, `b#.`, `ib(#).`, `b(#).`.
    Numeric(i64),
    /// A base-marked level `#b.` / `i#b.`.
    Marked(i64),
    /// `ib(first).` / `b(first).`.
    First,
    /// `ib(last).` / `b(last).`.
    Last,
    /// `ib(freq).` / `b(freq).`.
    Freq,
    /// `ib(#k).` / `b(#k).`: the `k`-th level.
    Nth(i64),
    /// `ibn.`, `bn.`, `ib(none).`.
    NoBase,
    /// `o#.` inside an interaction: every level, declaring no base.
    OmitLevel(i64),
}

impl TpBase {
    /// The base this operator pins the factor to, `None` for `i.` (compatible with any base);
    /// `2b.` declares the same base as `ib2.`.
    fn declared(self) -> Option<Self> {
        match self {
            Self::Default | Self::OmitLevel(_) => None,
            Self::Marked(level) => Some(Self::Numeric(level)),
            other => Some(other),
        }
    }

    /// The level of a numeric base (`ib2.`, `b(2).`, `2b.`).
    fn numeric_level(self) -> Option<i64> {
        match self {
            Self::Numeric(level) | Self::Marked(level) => Some(level),
            _ => None,
        }
    }

    /// The level an every-level interaction component stands for once the interaction is
    /// listed with explicit levels of the same factor (`ib2.h` / `b(2).h` / `o2.h` are `2.h`).
    fn flagged_level(self) -> Option<i64> {
        match self {
            Self::Numeric(level) | Self::OmitLevel(level) => Some(level),
            _ => None,
        }
    }
}

/// A `testparm` term: its components and, per component, the base its operator declares.
#[derive(Debug, Clone)]
struct TpTerm {
    parts: Vec<TpPart>,
    bases: Vec<TpBase>,
}

/// Merge the terms that name the same factor variable more than once (black-box Stata 19.5).
///
/// - Two different base operators for one factor anywhere in the varlist are r(198)
///   (`ib(last).g ib(2).g`, `ib(2).g 1b.g`, `ib(2).g#i.h ib(3).g`, `ib(first).g ib(#1).g`); `i.`
///   goes with any base, and a base repeated (`ib(2).g b2.g 2b.g`) is no conflict.
/// - A factor main effect listed at explicit levels (`1.g`, `i(1 2).g`) and at every level
///   (`i.g`, `ib(last).g`, standalone `2b.g`) tests the explicit levels only: a named base
///   (`i.`, `ib(first)`, `ib(last)`, `ib(freq)`, `ib(#k)`, `ib(none)`, `ibn`, `bn`) adds nothing
///   (`ib(last).g 1.g` is `1.g`), a standalone `#b.` adds level `#` (`2b.g 1.g` tests 1 and 2),
///   and a numeric base (`ib2.`, `b(2).`) adds its level when the factor's first mention in the
///   varlist is a main effect (`ib(2).g 1.g` and `1.g i.g#i.h ib(2).g` test levels 1 and 2,
///   `i.g#i.h ib(2).g 1.g` level 1). Explicit levels that are all numeric bases of the factor
///   restrict nothing (`ib(2).g 2.g` tests every level). A numeric or `#b.` base
///   inside an interaction counts too, even with no every-level main effect listed
///   (`1.g ib(2).g#1.h` and `1.g 2b.g#1.h` test levels 1 and 2, `ib(2).g#1.h 1.g` level 1,
///   `2.g ib(2).g#1.h` and `1.g 1b.g#1.h` every level); `o2.g#1.h` declares no base.
/// - The listings of one interaction (the same factors and continuous components, in any
///   order) with an explicit level in some factor component are merged by
///   [`most_specific_listings`] (`1.g#1.h 1.g#i.h` tests `1.g#1.h` only,
///   `i.g#i.h 1.g#i.h` tests `1.g#1.h 1.g#2.h`, `1.g#i.h i.g#1.h` tests nothing).
///   Otherwise, when exactly one of its factors has explicit main-effect levels and none of its
///   factors has a numeric base anywhere in the varlist, that factor's component is restricted
///   to those levels (`i.g##i.h 1.g` and `i.g#i.h 1.g 1.k` test `1.g#1.h 1.g#2.h`, but
///   `i.g#i.h 1.g 1.h` and `i.g#i.h ib(2).g 1.g` test every `g#h` cell). Interactions with a
///   continuous component are never restricted by main-effect levels (`i.g#c.x 1.g`).
fn merge_testparm_terms(terms: Vec<TpTerm>) -> Result<Vec<Vec<TpPart>>, SessionError> {
    fn factor_var(part: &TpPart) -> Option<&str> {
        match part {
            TpPart::Factor { var, .. } => Some(var),
            TpPart::Cont { .. } => None,
        }
    }
    fn explicit_levels(part: &TpPart) -> Option<&[i64]> {
        match part {
            TpPart::Factor {
                levels: Some(levels),
                ..
            } => Some(levels),
            _ => None,
        }
    }
    // The identity of a term with a factor component: its factor variables and continuous
    // components, sorted (`1.g#1.h#c.x` and `c.x#1.h#i.g` are one interaction).
    let signature = |t: &TpTerm| -> Option<Vec<String>> {
        if !t.parts.iter().any(|p| factor_var(p).is_some()) {
            return None;
        }
        let mut sig: Vec<String> = t
            .parts
            .iter()
            .map(|p| match p {
                TpPart::Factor { var, .. } => format!("i.{var}"),
                TpPart::Cont { var, ts } => format!("c{ts}.{var}"),
            })
            .collect();
        sig.sort();
        Some(sig)
    };
    // Per factor: its declared base, numeric base levels, explicit main-effect levels, and
    // whether its first mention is a main effect.
    let mut declared: HashMap<String, TpBase> = HashMap::new();
    let mut numeric: HashMap<String, Vec<i64>> = HashMap::new();
    let mut main_levels: HashMap<String, Vec<i64>> = HashMap::new();
    let mut first_standalone: HashMap<String, bool> = HashMap::new();
    for term in &terms {
        for (part, base) in term.parts.iter().zip(&term.bases) {
            let Some(var) = factor_var(part) else {
                continue;
            };
            first_standalone
                .entry(var.to_string())
                .or_insert(term.parts.len() == 1);
            if let Some(decl) = base.declared() {
                match declared.get(var) {
                    Some(prev) if *prev != decl => {
                        return Err(SessionError::runtime(
                            198,
                            format!("{var}: conflicting base levels specified"),
                        ));
                    }
                    Some(_) => {}
                    None => {
                        declared.insert(var.to_string(), decl);
                    }
                }
            }
            if let Some(level) = base.numeric_level() {
                numeric.entry(var.to_string()).or_default().push(level);
            }
        }
        if let [part] = term.parts.as_slice()
            && let (Some(var), Some(levels)) = (factor_var(part), explicit_levels(part))
        {
            let entry = main_levels.entry(var.to_string()).or_default();
            for &l in levels {
                if !entry.contains(&l) {
                    entry.push(l);
                }
            }
        }
    }
    let no_levels: Vec<i64> = Vec::new();
    let numeric_of = |var: &str| numeric.get(var).unwrap_or(&no_levels);
    let mut out: Vec<Vec<TpPart>> = Vec::new();
    let mut done = vec![false; terms.len()];
    for i in 0..terms.len() {
        if done[i] {
            continue;
        }
        let Some(sig) = signature(&terms[i]) else {
            out.push(terms[i].parts.clone());
            continue;
        };
        let group: Vec<usize> = (i..terms.len())
            .filter(|&j| !done[j] && signature(&terms[j]).as_ref() == Some(&sig))
            .collect();
        for &j in &group {
            done[j] = true;
        }
        let (restricted, every): (Vec<usize>, Vec<usize>) = group
            .iter()
            .partition(|&&j| terms[j].parts.iter().any(|p| explicit_levels(p).is_some()));
        let factors: Vec<String> = sig
            .iter()
            .filter_map(|s| s.strip_prefix("i."))
            .map(str::to_string)
            .collect();
        let continuous = factors.len() < sig.len();
        if !continuous && let [var] = factors.as_slice() {
            let explicit = main_levels.get(var).unwrap_or(&no_levels);
            let bases = numeric_of(var);
            if explicit.is_empty() {
                out.extend(group.iter().map(|&j| terms[j].parts.clone()));
                continue;
            }
            if explicit.iter().all(|l| bases.contains(l)) {
                // Also when the base is an interaction's (`2.g ib(2).g#1.h`).
                out.push(vec![TpPart::Factor {
                    var: var.clone(),
                    levels: None,
                }]);
                continue;
            }
            let mut added: Vec<i64> = every
                .iter()
                .filter_map(|&j| match terms[j].bases[0] {
                    TpBase::Marked(level) => Some(level),
                    _ => None,
                })
                .collect();
            // Every numeric base of the factor, an interaction's included
            // (`1.g ib(2).g#1.h` tests 1.g and 2.g, `ib(2).g#1.h 1.g` 1.g only).
            if first_standalone.get(var) == Some(&true) {
                added.extend(bases.iter().copied());
            }
            let mut levels = explicit.clone();
            for level in added {
                if !levels.contains(&level) {
                    levels.push(level);
                }
            }
            if every.is_empty() && levels.len() == explicit.len() {
                out.extend(group.iter().map(|&j| terms[j].parts.clone()));
                continue;
            }
            out.push(vec![TpPart::Factor {
                var: var.clone(),
                levels: Some(levels),
            }]);
        } else if !restricted.is_empty() {
            let listings: Vec<&TpTerm> = group.iter().map(|&j| &terms[j]).collect();
            out.extend(most_specific_listings(&listings));
        } else if continuous {
            out.extend(group.iter().map(|&j| terms[j].parts.clone()));
        } else {
            let limited: Vec<&String> = factors
                .iter()
                .filter(|v| main_levels.get(v.as_str()).is_some_and(|l| !l.is_empty()))
                .collect();
            let restrict = match limited.as_slice() {
                [var] if factors.iter().all(|v| numeric_of(v).is_empty()) => Some(*var),
                _ => None,
            };
            for &j in &every {
                let mut parts = terms[j].parts.clone();
                if let Some(var) = restrict {
                    for part in &mut parts {
                        if let TpPart::Factor { var: v, levels } = part
                            && v == var
                        {
                            *levels = main_levels.get(var).cloned();
                        }
                    }
                }
                out.push(parts);
            }
        }
    }
    Ok(out)
}

/// The cells `testparm` tests for the listings of one interaction (the same factors and
/// continuous components) when some listing names an explicit level (black-box Stata 19.5).
///
/// An every-level component with a numeric base or an `o#.` mark (`ib(2).h`, `b2.h`, `o2.h`)
/// stands for that level once another listing names explicit levels of the same factor
/// (`1.g#ib(2).h 2.g#1.h` tests `1.g#2.h 2.g#1.h`, `ib(2).g#i.h 1.g#i.h` tests `1.g#h 2.g#h`;
/// alone, `1.g#ib(2).h` tests every `h` level). Only the listings whose factors with explicit
/// levels are all the factors any listing restricts are kept, their cells united: `1.g#1.h
/// 1.g#i.h`, `1.g#1.h 2.g#i.h`, `1.g#1.h i.g#2.h` and `1.g#1.h#c.x i.g#i.h#c.x` test the
/// `1.g#1.h` cell only, `1.g#1.h 2.g#2.h i.g#i.h` two cells, `1.g#i.h 2.g#i.h` four,
/// `i.g#2.h 1.g#i.h 3.g#1.h` `3.g#1.h`. When no listing restricts every such factor
/// (`1.g#i.h i.g#1.h`, `1.g#1.h#i.k 1.g#i.h#1.k`) the interaction tests nothing, and
/// `testparm` is r(111) unless another term is left.
fn most_specific_listings(listings: &[&TpTerm]) -> Vec<Vec<TpPart>> {
    let explicit: Vec<&str> = listings
        .iter()
        .flat_map(|t| &t.parts)
        .filter_map(|p| match p {
            TpPart::Factor {
                var,
                levels: Some(_),
            } => Some(var.as_str()),
            _ => None,
        })
        .collect();
    let resolved: Vec<Vec<TpPart>> = listings
        .iter()
        .map(|t| {
            t.parts
                .iter()
                .zip(&t.bases)
                .map(|(part, base)| match (part, base.flagged_level()) {
                    (TpPart::Factor { var, levels: None }, Some(level))
                        if explicit.contains(&var.as_str()) =>
                    {
                        TpPart::Factor {
                            var: var.clone(),
                            levels: Some(vec![level]),
                        }
                    }
                    _ => part.clone(),
                })
                .collect()
        })
        .collect();
    let restricted = |parts: &[TpPart]| -> Vec<String> {
        let mut vars: Vec<String> = parts
            .iter()
            .filter_map(|p| match p {
                TpPart::Factor {
                    var,
                    levels: Some(_),
                } => Some(var.clone()),
                _ => None,
            })
            .collect();
        vars.sort();
        vars.dedup();
        vars
    };
    let mut all: Vec<String> = resolved.iter().flat_map(|p| restricted(p)).collect();
    all.sort();
    all.dedup();
    resolved
        .into_iter()
        .filter(|parts| restricted(parts) == all)
        .collect()
}

/// The terms (each a list of interacted components) a `testparm` token stands for.
///
/// Black-box Stata 19.5: every bare name of a token with `#`
/// or `##` is a factor (`g##h` is `i.g##i.h`, `g##c.x` is `i.g##c.x`, `(g h)##k` is
/// `i.(g h)##i.k`), and `a##b` is `a b a#b`, each a standalone term or an interaction; a `#`
/// inside parentheses (`ib(#2).g`) is not an interaction.
fn parse_testparm_token(
    dataset: &crate::dataset::StataDataset,
    token: &str,
) -> Result<Vec<TpTerm>, SessionError> {
    let invalid = || SessionError::runtime(198, format!("{token} invalid name"));
    if !token.contains('.') && !token.contains('#') {
        // A plain varlist token (wildcards, ranges and abbreviations).
        if token.starts_with(|c: char| c.is_ascii_digit()) {
            return Err(invalid());
        }
        return Ok(crate::commands::resolve_varlist(dataset, token, false)?
            .into_iter()
            .map(|var| TpTerm {
                parts: vec![TpPart::Cont {
                    var,
                    ts: String::new(),
                }],
                bases: vec![TpBase::Default],
            })
            .collect());
    }
    let factor_default =
        split_top_level(token, "#").len() > 1 || split_top_level(token, "##").len() > 1;
    // `a##b` is `a b a#b` (every non-empty subset of the factors, in order).
    let full: Vec<&str> = split_top_level(token, "##");
    let mut groups: Vec<Vec<&str>> = Vec::new();
    if full.len() > 1 {
        let k = full.len().min(8);
        for mask in 1u32..(1 << k) {
            groups.push(
                (0..k)
                    .filter(|i| mask & (1 << i) != 0)
                    .flat_map(|i| split_top_level(full[i], "#"))
                    .collect(),
            );
        }
    } else {
        groups.push(split_top_level(token, "#"));
    }
    let mut terms: Vec<TpTerm> = Vec::new();
    for comps in groups {
        let interaction = comps.len() > 1;
        // Each component expands to one or more alternatives (variable lists, groups).
        let mut alternatives: Vec<Vec<(TpPart, TpBase)>> = Vec::new();
        for comp in comps {
            if comp.is_empty() {
                return Err(invalid());
            }
            alternatives.push(parse_testparm_component(
                dataset,
                comp,
                factor_default,
                interaction,
                token,
            )?);
        }
        let mut product: Vec<TpTerm> = vec![TpTerm {
            parts: Vec::new(),
            bases: Vec::new(),
        }];
        for alts in &alternatives {
            let mut next = Vec::with_capacity(product.len() * alts.len());
            for prefix in &product {
                for (part, base) in alts {
                    let mut term = prefix.clone();
                    term.parts.push(part.clone());
                    term.bases.push(*base);
                    next.push(term);
                }
            }
            product = next;
        }
        terms.extend(product);
    }
    Ok(terms)
}

/// `text` split at each `sep` (`#` or `##`) outside parentheses (`ib(#2).g#h` is `ib(#2).g`,
/// `h`). Walks characters, so names with multi-byte letters (`i.région#i.h`) split cleanly
/// (byte stepping panicked inside `é`).
fn split_top_level<'a>(text: &'a str, sep: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut chars = text.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 && text[i..].starts_with(sep) => {
                // `#` never splits a `##`: skip its second `#`.
                let doubled = sep == "#" && text[i + c.len_utf8()..].starts_with('#');
                if !doubled {
                    out.push(&text[start..i]);
                    start = i + sep.len();
                }
                let skip = if doubled { 1 } else { sep.chars().count() - 1 };
                for _ in 0..skip {
                    chars.next();
                }
            }
            _ => {}
        }
    }
    out.push(&text[start..]);
    out
}

/// What the operator of one `testparm` component selects.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TpOperator {
    /// No operator: a factor inside `#` / `##`, else a continuous variable.
    Bare,
    /// A continuous variable with this (upper-case) time-series operator.
    Continuous(String),
    /// Every level of a factor, with the base the operator declares.
    AllLevels(TpBase),
    /// The listed levels of a factor, with the base the operator declares (`1b.` inside an
    /// interaction declares base 1).
    Levels(Vec<i64>, TpBase),
}

/// Classify the operator `ops` (before the `.`) of a `testparm` component; `interaction`: the
/// component is one of several `#`-joined ones.
///
/// Black-box Stata 19.5, case-insensitive letters:
/// - `i`, `bn`, `ibn` and the base operators `ib#` / `b#` (also `ib02`), `ib(arg)` / `b(arg)`
///   with `arg` `first`, `last`, `freq`, `none` (lower case), `#k` or an integer `>= 0` select
///   every level; another `arg` (`ib(a)`, `ib(-1)`, `ib(1.5)`, `ib(2 3)`, `ib()`) is r(111);
/// - `i(numlist)` selects the listed levels (`i()` r(198), a bad numlist r(111));
/// - `#` with `i`, `o` or `bn` marks (`2`, `i2`, `2i`, `2o`, `o2`, `i2o`, `2bn`) selects level
///   `#`, except `o#` inside an interaction (every level); `#b` / `i#b` selects every level
///   standalone and level `#` inside an interaction;
/// - `c`, `o` and time-series operators make the component continuous;
/// - anything else (`io`, `oi`, `ib`, `b`, `nb`, `ibn2`, `ib2n`, `ib(2)o`, `i(1 2)b`,
///   `oib(2)`) is r(198).
fn classify_testparm_operator(
    ops: &str,
    interaction: bool,
    token: &str,
) -> Result<TpOperator, SessionError> {
    let invalid = || SessionError::runtime(198, format!("{token} invalid name"));
    let no_such = || SessionError::runtime(111, "no such variables");
    let lower = ops.to_ascii_lowercase();
    if lower.is_empty() {
        return Ok(TpOperator::Bare);
    }
    if let Some(open) = lower.find('(') {
        let head = &lower[..open];
        if matches!(head, "ib" | "b" | "i") {
            if !lower.ends_with(')') {
                return Err(invalid());
            }
            let arg = ops[open + 1..ops.len() - 1].trim();
            if head == "i" {
                if arg.is_empty() {
                    return Err(invalid());
                }
                return crate::runtime::ado_loader::expand_numlist(arg)
                    .map(|levels| {
                        TpOperator::Levels(
                            levels.into_iter().map(|v| v as i64).collect(),
                            TpBase::Default,
                        )
                    })
                    .map_err(|_| no_such());
            }
            let number = arg.strip_prefix('#').unwrap_or(arg);
            let base = match arg {
                "first" => TpBase::First,
                "last" => TpBase::Last,
                "freq" => TpBase::Freq,
                "none" => TpBase::NoBase,
                _ if !number.is_empty() && number.chars().all(|c| c.is_ascii_digit()) => {
                    match (arg.starts_with('#'), number.parse::<i64>()) {
                        (false, Ok(level)) => TpBase::Numeric(level),
                        (true, Ok(k)) => TpBase::Nth(k),
                        _ => TpBase::Default,
                    }
                }
                _ => return Err(no_such()),
            };
            return Ok(TpOperator::AllLevels(base));
        }
    }
    let head = lower.split('(').next().unwrap_or_default();
    if head.contains(['c', 'l', 'f', 'd', 's']) || lower == "o" {
        return Ok(TpOperator::Continuous(
            ops.chars()
                .filter(|c| !matches!(c.to_ascii_lowercase(), 'c' | 'o'))
                .collect::<String>()
                .to_ascii_uppercase(),
        ));
    }
    if lower.contains(['(', ')']) {
        return Err(invalid());
    }
    let first_digit = lower.find(|c: char| c.is_ascii_digit());
    let Some(first_digit) = first_digit else {
        return match lower.as_str() {
            "i" => Ok(TpOperator::AllLevels(TpBase::Default)),
            "bn" | "ibn" => Ok(TpOperator::AllLevels(TpBase::NoBase)),
            _ => Err(invalid()),
        };
    };
    let digits_end = lower[first_digit..]
        .find(|c: char| !c.is_ascii_digit())
        .map_or(lower.len(), |i| first_digit + i);
    let (before, digits, after) = (
        &lower[..first_digit],
        &lower[first_digit..digits_end],
        &lower[digits_end..],
    );
    let level = digits.parse::<i64>().map_err(|_| invalid())?;
    match (before, after) {
        // Base operators `ib#` / `b#`.
        ("ib" | "b", "") => Ok(TpOperator::AllLevels(TpBase::Numeric(level))),
        // A base-marked level `#b` / `i#b`.
        ("" | "i", "b") => Ok(if interaction {
            TpOperator::Levels(vec![level], TpBase::Marked(level))
        } else {
            TpOperator::AllLevels(TpBase::Marked(level))
        }),
        ("o", "") if interaction => Ok(TpOperator::AllLevels(TpBase::OmitLevel(level))),
        ("" | "i" | "o", "" | "i" | "o" | "bn") => {
            Ok(TpOperator::Levels(vec![level], TpBase::Default))
        }
        _ => Err(invalid()),
    }
}

/// Expand the number list of a time-series operator (`L(1/2)`, `i.L(-1/1)`) inside a `testparm`
/// operator prefix without touching factor parenthesized arguments (`ib(last)`, `i(1 2)`). `None`
/// for a list that is no such list, and for two of them.
fn expand_testparm_ts_numlists(ops: &str) -> Option<Vec<String>> {
    use crate::runtime::ado_loader::{expand_ts_ops, n_ts_number_lists};
    let is_list = |at: &usize| n_ts_number_lists(&ops[..=*at]) == 1;
    match n_ts_number_lists(ops) {
        0 => Some(vec![ops.to_string()]),
        1 => {
            let open = ops.match_indices('(').map(|(at, _)| at).find(is_list)?;
            let close = matching_close(ops.as_bytes(), open, b'(', b')')?;
            let pieces = expand_ts_ops(&ops[open - 1..=close])?;
            let whole = |piece| format!("{}{piece}{}", &ops[..open - 1], &ops[close + 1..]);
            Some(pieces.into_iter().map(whole).collect())
        }
        _ => None,
    }
}

/// Separate time-series operators (`L#`, `F#`, `D#`, `S#`) from factor/continuous operators in a
/// dot-separated `testparm` operator string (`i.L`, `L.i`, `1L`, `D.L`, `c.L`, `ib(last).L`),
/// returning `(remaining_factor_ops, canonical_ts_chain)`.
fn split_testparm_ts_ops(ops: &str) -> (String, crate::dataset::ts_ops::TsChain) {
    use crate::dataset::ts_ops::{MAX_DIFFERENCE_ORDER, TsChain, TsOperator};
    let mut ts_ops: Vec<TsOperator> = Vec::new();
    let mut factor_rem = String::new();
    let bytes = ops.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'(' {
            depth += 1;
            factor_rem.push('(');
            i += 1;
            continue;
        }
        if b == b')' {
            depth = depth.saturating_sub(1);
            factor_rem.push(')');
            i += 1;
            continue;
        }
        if depth > 0 {
            let ch = ops[i..].chars().next().expect("char boundary");
            factor_rem.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'.' {
            i += 1;
            continue;
        }
        let lower_b = b.to_ascii_lowercase();
        if matches!(lower_b, b'l' | b'f' | b'd' | b's') {
            let start = i;
            i += 1;
            let dstart = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let order: Option<u32> = if i == dstart {
                Some(1)
            } else {
                ops[dstart..i].parse().ok()
            };
            if let Some(ord) = order
                && !(lower_b == b'd' && ord > MAX_DIFFERENCE_ORDER)
            {
                ts_ops.push(match lower_b {
                    b'l' => TsOperator::Lag(ord),
                    b'f' => TsOperator::Lead(ord),
                    b'd' => TsOperator::Difference(ord),
                    _ => TsOperator::SeasonalDifference(ord),
                });
                continue;
            }
            factor_rem.push_str(&ops[start..i]);
            continue;
        }
        let ch = ops[i..].chars().next().expect("char boundary");
        factor_rem.push(ch);
        i += ch.len_utf8();
    }
    (factor_rem, TsChain::from_ops(&ts_ops))
}

/// One `#` component of a `testparm` term (`ops.var`, `ops.(v1 v2)` or a bare name);
/// `factor_default`: a bare name is a factor (the token has `#` / `##`).
fn parse_testparm_component(
    dataset: &crate::dataset::StataDataset,
    comp: &str,
    factor_default: bool,
    interaction: bool,
    token: &str,
) -> Result<Vec<(TpPart, TpBase)>, SessionError> {
    let invalid = || SessionError::runtime(198, format!("{token} invalid name"));
    // The operator ends at the LAST `.` outside parentheses (so `i.L.g`, `D.L.z`, `c.L.x` keep all
    // chained operators in `ops`).
    let mut depth = 0usize;
    let mut dot: Option<usize> = None;
    for (i, c) in comp.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => {
                dot = Some(i);
            }
            _ => {}
        }
    }
    let (ops, var_spec) = match dot {
        Some(i) => (&comp[..i], &comp[i + 1..]),
        None => ("", comp),
    };
    let group = var_spec.starts_with('(');
    let var_spec = var_spec
        .strip_prefix('(')
        .and_then(|v| v.strip_suffix(')'))
        .unwrap_or(var_spec);
    let mut vars: Vec<String> = Vec::new();
    for spec in var_spec.split_whitespace() {
        // A name starts with a letter (any script: `région`, `élan`), `_` or a wildcard.
        if spec.contains(['.', '(', ')', '#'])
            || !spec.starts_with(|c: char| c.is_alphabetic() || matches!(c, '_' | '*' | '?'))
        {
            return Err(invalid());
        }
        for var in crate::commands::resolve_varlist(dataset, spec, false)? {
            if !vars.contains(&var) {
                vars.push(var);
            }
        }
    }
    if vars.is_empty() {
        return Err(invalid());
    }
    let op_variants = expand_testparm_ts_numlists(ops).ok_or_else(invalid)?;
    let mut out = Vec::new();
    for ops_variant in op_variants {
        let (factor_rem, ts_chain) = split_testparm_ts_ops(&ops_variant);
        let ts_prefix = ts_chain.prefix();
        let has_ts = !ts_prefix.is_empty();
        // Black-box Stata 19.5: `o.x` and `co.L(1/2).x` test nothing. The mark counts for one
        // variable only, `o.(x z)` is `x z` and `o.x#i.g` is `c.x#i.g`.
        let omitted = !factor_default && !group && factor_rem.contains(['o', 'O']);
        let operator = if factor_rem.is_empty() {
            if has_ts && !factor_default {
                TpOperator::Continuous(ts_prefix.clone())
            } else {
                TpOperator::Bare
            }
        } else {
            classify_testparm_operator(&factor_rem, interaction, token)?
        };
        let is_factor = matches!(
            operator,
            TpOperator::AllLevels(_) | TpOperator::Levels(_, _)
        ) || (matches!(operator, TpOperator::Bare) && factor_default);
        if is_factor && has_ts && !ts_chain.is_pure_shift() {
            return Err(invalid());
        }
        if omitted && matches!(operator, TpOperator::Continuous(_)) {
            continue;
        }
        for var in &vars {
            let ts_var = if ts_prefix.is_empty() {
                var.clone()
            } else {
                format!("{ts_prefix}.{var}")
            };
            let item = match &operator {
                TpOperator::Bare if factor_default => (
                    TpPart::Factor {
                        var: ts_var,
                        levels: None,
                    },
                    TpBase::Default,
                ),
                TpOperator::Bare => (
                    TpPart::Cont {
                        var: var.clone(),
                        ts: ts_prefix.clone(),
                    },
                    TpBase::Default,
                ),
                TpOperator::Continuous(extra_ts) => (
                    TpPart::Cont {
                        var: var.clone(),
                        ts: if ts_prefix.is_empty() {
                            extra_ts.clone()
                        } else {
                            ts_prefix.clone()
                        },
                    },
                    TpBase::Default,
                ),
                TpOperator::AllLevels(base) => (
                    TpPart::Factor {
                        var: ts_var,
                        levels: None,
                    },
                    *base,
                ),
                TpOperator::Levels(levels, base) => (
                    TpPart::Factor {
                        var: ts_var,
                        levels: Some(levels.clone()),
                    },
                    *base,
                ),
            };
            out.push(item);
        }
    }
    Ok(out)
}

/// If `main` consists solely of one or more whitespace-separated parenthesized constraint groups
/// `(c1) (c2) ...`, return the inner slices. If `main` starts with `(` but has top-level
/// operators after the closing `)` (such as `(a + b) = (c + d)` or `(a + b) - (c + d) = 0`),
/// return `Ok(None)` so the caller parses it as a single algebraic constraint.
fn split_parenthesized_constraints(main: &str) -> Result<Option<Vec<&str>>, SessionError> {
    if !main.starts_with('(') {
        return Ok(None);
    }
    let bytes = main.as_bytes();
    let mut i = 0usize;
    let mut groups = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'(' {
            // Top-level algebraic operator (`=`, `+`, `-`, `*`, `/`) after a parenthesized
            // subexpression: this is a single expression, not a list of `(constraint)` groups.
            if matches!(bytes[i], b'=' | b'+' | b'-' | b'*' | b'/') {
                return Ok(None);
            }
            return Err(SessionError::syntax(
                "test: constraints must be parenthesized",
            ));
        }
        let close = matching_close(bytes, i, b'(', b')')
            .ok_or_else(|| SessionError::syntax("test: unbalanced parentheses"))?;
        groups.push(&main[i + 1..close]);
        i = close + 1;
    }
    Ok((!groups.is_empty()).then_some(groups))
}

/// Execute `test` (Wald test of linear constraints on `e(b)`).
pub fn exec_test(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (main, opts) = crate::commands::split_options(rest);
    let mut accumulate = false;
    let mut notest = false;
    let mut nosvyadjust = false;
    let (mut with_cons, mut show_coef) = (false, false);
    let mut matvlc: Option<String> = None;
    let mut df_override: Option<f64> = None;
    let mut has_df = false;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        match opt.name.to_ascii_lowercase().as_str() {
            "a" | "ac" | "acc" | "accu" | "accum" | "accumu" | "accumul" | "accumula"
            | "accumulat" | "accumulate" => accumulate = true,
            "not" | "note" | "notes" | "notest" => notest = true,
            name if name.len() >= 5 && "nosvyadjust".starts_with(name) => nosvyadjust = true,
            name if name.len() >= 4 && "constant".starts_with(name) => with_cons = true,
            "coef" => show_coef = true,
            // Black-box Stata 19.5: the statistic, its degrees of freedom and what is dropped are
            // the same with it, also under a singular `e(V)`.
            name if name.len() >= 3 && "minimum".starts_with(name) && opt.arg.is_none() => {}
            "matvlc" => {
                let name = opt.arg.as_deref().unwrap_or_default().trim();
                if !name.is_empty() && !crate::commands::is_valid_stata_name_syntax(name) {
                    return Err(SessionError::syntax(format!("{name} invalid name")));
                }
                matvlc = Some(name.to_string()).filter(|name| !name.is_empty());
            }
            // `df(#)`: F reference distribution with `#` denominator degrees of freedom.
            // Only in small letters and only once.
            "df" if opt.arg.is_some() && opt.name == "df" && !has_df => {
                has_df = true;
                let arg = opt.arg.as_deref().unwrap_or_default();
                df_override = crate::runtime::ado_loader::positive_number_option(arg)?;
            }
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let view = coef_view(session)?;
    // `test "g"` is no term of `anova` (black-box Stata 19.5).
    let is_quoted = main.contains('"');
    let main = without_name_quotes(main, true)?;
    let main = main.trim();
    if main.is_empty() {
        return Err(SessionError::syntax("test: nothing to test"));
    }
    if !accumulate
        && !is_quoted
        && !has_df
        && matvlc.is_none()
        && !show_coef
        && crate::estimation::anova::try_exec_anova_test(session, main)?.is_some()
    {
        return Ok(());
    }
    let mut constraints: Vec<(Vec<f64>, f64)> = Vec::new();
    if let Some(rows) = equation_equality_constraints(&view, main, with_cons)? {
        constraints.extend(rows);
    } else if let Some(rows) = single_equation_constraints(&view, main, with_cons)? {
        constraints.extend(rows);
    } else if let Some(groups) = split_parenthesized_constraints(main)? {
        for group in groups {
            constraints.extend(parse_constraint(&view, Some(session), group)?);
        }
    } else if main.contains('=') {
        constraints.extend(parse_constraint(&view, Some(session), main)?);
    } else {
        let k = view.k();
        let equations = CoefView::stripe_equations(&view.stripes);
        for token in split_test_varlist_tokens(main) {
            let unqualified_bare = !token.contains(['[', ']', ':', '+', '-', '*', '/', '(', ')']);
            if unqualified_bare {
                let matches = CoefView::find_all_eqs(&view.stripes, &equations, &token);
                if !matches.is_empty() {
                    for idx in matches {
                        let mut row = vec![0.0; k];
                        row[idx] = 1.0;
                        constraints.push((row, 0.0));
                    }
                    continue;
                }
            }
            constraints.extend(parse_constraint(&view, Some(session), &token)?);
        }
    }
    let v = view.require_v()?;
    let k = view.k();
    if accumulate {
        // Stata accumulates only onto constraints built on the *same* active estimation
        // results; after a new fit, `ereturn post`/`clear`, or `estimates restore` of other
        // results, `accumulate` silently starts afresh.
        let generation = session.estimation_generation();
        let colnames = view.colnames();
        if let Some(previous) = session
            .test_constraints()
            .filter(|tc| tc.generation == generation && tc.colnames == colnames)
        {
            let mut all = previous.rows.clone();
            all.extend(constraints);
            constraints = all;
        }
    }
    session.set_test_constraints(Some(TestConstraints {
        generation: session.estimation_generation(),
        colnames: view.colnames(),
        rows: constraints.clone(),
    }));
    if notest {
        return Ok(());
    }

    let q = constraints.len();
    // Black-box Stata 19.5: a constraint whose LHS coefficient vector `R_j` has a non-finite
    // entry (e.g. `test x1 = r(mean) * x2`) is dropped (`df` decreases, `dropped_#` set);
    // a finite `R_j` with a missing scalar RHS `r_j` (e.g. `test x1 = r(mean)`) preserves full
    // rank `df` with no dropped constraint and yields missing `F` / `p`.
    let non_finite_rows: Vec<bool> = constraints
        .iter()
        .map(|(row, _r)| row.iter().any(|c| !c.is_finite()))
        .collect();
    let finite_constraints: Vec<(Vec<f64>, f64)> = constraints
        .iter()
        .zip(&non_finite_rows)
        .map(|((row, r), &bad)| {
            if bad {
                (vec![0.0; k], 0.0)
            } else {
                (row.clone(), *r)
            }
        })
        .collect();
    if show_coef && constraints.iter().any(|(_, r)| !r.is_finite()) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    let rb: Vec<f64> = finite_constraints
        .iter()
        .map(|(row, r)| row.iter().zip(&view.b).map(|(a, b)| a * b).sum::<f64>() - r)
        .collect();
    let m = restriction_covariance(&finite_constraints, v, k);
    let least_squares = least_squares_variance(session);
    let selected_by = match &least_squares {
        Some(LeastSquares {
            inverse: Some(inverse),
            ..
        }) if inverse.len() == k * k => {
            Cow::Owned(restriction_covariance(&finite_constraints, inverse, k))
        }
        Some(ols) => Cow::Owned(m.iter().map(|x| x / ols.s2).collect()),
        None => Cow::Borrowed(&m),
    };
    let (kept, dropped) = select_wald_restrictions(&selected_by, q);
    let is_exact = least_squares.is_some_and(|ols| ols.is_exact);
    let df = kept.len();
    let wald = if df == 0 || is_exact || kept.iter().any(|&i| !rb[i].is_finite()) {
        f64::NAN
    } else {
        normalized_wald(&m, q, &kept, &rb)
    };
    if let Some(name) = matvlc {
        let names = |axis| (1..=q).map(move |i| (String::new(), format!("{axis}{i}")));
        let cells = m.iter().map(|x| MatrixCell::Finite(*x)).collect();
        let matrix = StataMatrix::new(q, q, names('r').collect(), names('c').collect(), cells);
        session.set_matrix(name, matrix);
    }

    let mut store = ReturnStore::default();
    store.set_scalar("drop", scalar(if dropped.is_empty() { 0.0 } else { 1.0 }));
    for (n, idx) in dropped.iter().enumerate() {
        store.set_scalar(format!("dropped_{}", n + 1), scalar((idx + 1) as f64));
    }
    let emit_output = !notest && session.output_enabled();
    let mut lines = Vec::new();
    if emit_output {
        for (i, (row, r)) in constraints.iter().enumerate() {
            lines.push(format!(
                " ({:>2})  {}",
                i + 1,
                render_constraint(&view, row, *r)
            ));
        }
        if !dropped.is_empty() {
            for idx in &dropped {
                lines.push(format!("       Constraint {} dropped", idx + 1));
            }
        }
        lines.push(String::new());
    }
    let is_svy = session
        .e_returns()
        .get_macro("prefix")
        .is_some_and(|p| p == "svy");
    match df_override.or(view.df_r) {
        Some(df_r) => {
            // Black-box Stata 19.5: after `svy:`, `test` applies the Korn-Graubard design
            // degrees-of-freedom adjustment `F_adj = ((df_r - q + 1) / (df_r * q)) * W` with
            // `r(df_r) = df_r - q + 1` (including when `df(#)` is given), unless `nosvyadjust`
            // is specified. When `df_r - q + 1 <= 0`, Stata posts `df_r = 0`, `F = 0`, `p = .`.
            let (eff_df_r, f, p) = if is_svy && !nosvyadjust && df > 0 {
                let d_adj = df_r - df as f64 + 1.0;
                if d_adj > 0.0 && df_r > 0.0 {
                    let f_val = (d_adj / (df_r * df as f64)) * wald;
                    (d_adj, f_val, ftail(df as f64, d_adj, f_val))
                } else {
                    (0.0, 0.0, f64::NAN)
                }
            } else {
                let f_val = wald / df as f64;
                (df_r, f_val, ftail(df as f64, df_r, f_val))
            };
            store.set_scalar("df_r", scalar(eff_df_r));
            store.set_scalar("F", scalar(f));
            store.set_scalar("df", scalar(df as f64));
            store.set_scalar("p", scalar(p));
            if emit_output {
                lines.push(format!(
                    "       F({df:>3},{:>6}) ={:>9.2}",
                    fmt_cell(eff_df_r),
                    f
                ));
                lines.push(format!("{:>20} ={:>10.4}", "Prob > F", p));
            }
        }
        None => {
            // Black-box Stata 19.5: a linear regression without `e(df_r)` has no statistic, but
            // the p-value of its own degrees of freedom.
            let (wald, p) = match fitted_df_r(session) {
                Some(own) => (f64::NAN, ftail(df as f64, own, wald / df as f64)),
                None => (wald, chi2tail(df as f64, wald)),
            };
            store.set_scalar("chi2", scalar(wald));
            store.set_scalar("df", scalar(df as f64));
            store.set_scalar("p", scalar(p));
            if emit_output {
                lines.push(format!("{:>12}chi2({df:>3}) ={:>9.2}", "", wald));
                lines.push(format!("{:>20} ={:>10.4}", "Prob > chi2", p));
            }
        }
    }
    if show_coef && emit_output {
        let level = parse_level(session, "")?;
        let constraints = (&finite_constraints[..], &m[..], &kept[..], &rb[..]);
        lines.extend(constrained_coefficients(&view, v, constraints, level));
    }
    *session.r_returns_mut() = store;
    if emit_output {
        for line in lines {
            session.write_output_line(&line);
        }
    }
    Ok(())
}

/// The table of `test, coef`: the coefficients under the constraints that were kept,
/// `b - V R' inv(R V R') (R b - r)`. Black-box Stata 19.5: `z` and normal intervals after every
/// command, no standard error where the constraints fix a coefficient.
fn constrained_coefficients(
    view: &CoefView,
    v: &[f64],
    (rows, m, kept, rb): (&[Restriction], &[f64], &[usize], &[f64]),
    level: f64,
) -> Vec<String> {
    let (k, q, df) = (view.k(), rows.len(), kept.len());
    let pairs = kept.iter().flat_map(|a| kept.iter().map(move |b| (a, b)));
    let sub: Vec<f64> = pairs.map(|(a, b)| m[a * q + b]).collect();
    let inv = invert_general(&sub, df).unwrap_or_else(|| invsym_vals(&sub, df));
    let number = |x: f64| {
        let shown = crate::runtime::expr_ext::format_display(StataNum::from_f64(x), "%9.0g");
        shown.unwrap_or_default().trim().to_string()
    };
    let crit = invnormal_tail((1.0 - level / 100.0) / 2.0);
    let mut lines = vec![
        String::new(),
        "Constrained coefficients".to_string(),
        format!(
            "{:>12} | {:>11} {:>10} {:>8} {:>6}  [{level}% conf. interval]",
            "", "Coefficient", "Std. err.", "z", "P>|z|"
        ),
    ];
    for (i, (eq, name)) in view.stripes.iter().enumerate() {
        let new_equation = i == 0 || view.stripes[i - 1].0 != *eq;
        if new_equation && view.stripes.iter().any(|(other, _)| other != eq) {
            lines.push(format!("{eq:<12} |"));
        }
        let row = &v[i * k..(i + 1) * k];
        if row[i] == 0.0 && view.b[i] == 0.0 {
            continue; // a base level
        }
        let loads = |a: &usize| {
            let used = rows[*a].0.iter().zip(row).filter(|(r, _)| **r != 0.0);
            used.map(|(r, v)| r * v).sum::<f64>()
        };
        let vr: Vec<f64> = kept.iter().map(loads).collect();
        let (mut b, mut var) = (view.b[i], row[i]);
        for (at, x) in inv.iter().enumerate() {
            b -= vr[at / df] * x * rb[kept[at % df]];
            var -= vr[at / df] * x * vr[at % df];
        }
        // What is left of a coefficient that the constraints fix is rounding.
        let fixed = var <= 1e-10 * row[i];
        let noise = 1e-10 * view.b[i].abs();
        let is_tiny = |(row, r): &Restriction| {
            let largest = row.iter().fold(0.0, |max: f64, a| max.max(a.abs()));
            *r != 0.0 && r.abs() <= noise * largest
        };
        if fixed && b.abs() < noise && !rows.iter().any(is_tiny) {
            b = 0.0;
        }
        let mut line = format!("{name:>12} | {:>11}", number(b));
        if !fixed {
            let (se, z) = (var.sqrt(), b / var.sqrt());
            line.push_str(&format!(
                " {:>10} {z:>8.2} {:>6.3}  {:>10} {:>10}",
                number(se),
                2.0 * normal_tail(z.abs()),
                number(b - crit * se),
                number(b + crit * se)
            ));
        }
        lines.push(line);
    }
    lines
}

/// `R V R'` for restriction rows `R`, skipping zero-weight terms on both sides (so a
/// non-finite `V` cell that no restriction loads on cannot contaminate the result).
fn restriction_covariance(constraints: &[(Vec<f64>, f64)], v: &[f64], k: usize) -> Vec<f64> {
    // Most restrictions load on one or two of the coefficients.
    let mut terms = Vec::with_capacity(constraints.len());
    let mut ends = vec![0];
    for (row, _) in constraints {
        let cells = row.iter().copied().enumerate();
        terms.extend(cells.filter(|&(_, weight)| weight != 0.0));
        ends.push(terms.len());
    }
    let mut m = Vec::with_capacity(constraints.len() * constraints.len());
    for left in ends.windows(2) {
        for right in ends.windows(2) {
            let mut s = 0.0;
            for &(a, ra) in &terms[left[0]..left[1]] {
                for &(c, rc) in &terms[right[0]..right[1]] {
                    s += ra * v[a * k + c] * rc;
                }
            }
            m.push(s);
        }
    }
    m
}

/// What `test` needs to know about ordinary least squares.
struct LeastSquares {
    s2: f64,
    /// `(X'WX)^-1`, if the fit kept it.
    inverse: Option<Vec<f64>>,
    is_exact: bool,
}

/// The variance of the residuals if the active results are from ordinary least squares.
/// Black-box Stata 19.5: `test` then selects its restrictions by `(X'WX)^-1` and not by `e(V)`. So
/// the units of the outcome do not matter, and an exact fit has restrictions, but no `F`. That
/// holds after `ereturn repost` too, but not after `ereturn post`, `bootstrap:` or `jackknife:`.
fn least_squares_variance(session: &StataSession) -> Option<LeastSquares> {
    let est = session.active_estimation()?;
    let is = |name: &str, value: &str| est.macros.get(name).is_some_and(|v| v == value);
    let ordinary = match est.cmd.as_str() {
        "regress" | "areg" | "prais" => is("vce", "ols"),
        "xtreg" => is("model", "fe") && is("vce", "conventional"),
        // Without an `e(vce)`, unless a prefix has replaced `e(V)`.
        "anova" | "rreg" => !est.macros.contains_key("vce"),
        _ => false,
    };
    if !ordinary || est.macros.contains_key(POSTED_VARIANCE) {
        return None;
    }
    let scalar = |name: &str| match est.scalars.get(name) {
        Some(StataScalar::Float(value)) => Some(*value),
        _ => None,
    };
    let s2 = scalar("rmse")?.powi(2);
    // The others post zeros, but `anova` posts the rounding of an exact fit.
    let sums = scalar("rss").zip(scalar("mss").filter(|_| est.cmd == "anova"));
    let inverse = est.extra_matrices.get(UNSCALED_INVERSE);
    Some(LeastSquares {
        s2,
        inverse: inverse.map(mat_vals),
        is_exact: s2 == 0.0 || sums.is_some_and(|(rss, mss)| is_exact_fit(rss, rss + mss)),
    })
}

/// Relative Schur-complement tolerance below which a restriction is dependent on those kept.
const WALD_DEPENDENCE_TOL: f64 = 1e-9;
/// Absolute variance below which a restriction carries no information.
const WALD_ZERO_VARIANCE: f64 = 1e-19;

/// Stata's choice of linearly independent restrictions for `test` (black-box derived).
///
/// Pivoted elimination on `M = R V R'`: repeatedly take the undecided restriction with the
/// largest current Schur-complement variance (ties: lowest index). It is dropped when its
/// original variance is below [`WALD_ZERO_VARIANCE`] or when its Schur complement is below
/// [`WALD_DEPENDENCE_TOL`] times its original variance; otherwise it is kept and eliminated
/// from the remaining ones. The relative test is invariant to rescaling a restriction (it is
/// the squared sine of the restriction's angle to the span of the kept ones, in the `V`
/// metric).
///
/// Returns `(kept, dropped)` 0-based indices, each ascending.
fn select_wald_restrictions(m: &[f64], q: usize) -> (Vec<usize>, Vec<usize>) {
    Arch::new().dispatch(WaldSelection { m, q })
}

struct WaldSelection<'a> {
    m: &'a [f64],
    q: usize,
}

impl WithSimd for WaldSelection<'_> {
    type Output = (Vec<usize>, Vec<usize>);

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        let Self { m, q } = self;
        let orig: Vec<f64> = (0..q).map(|i| m[i * q + i]).collect();
        // The diagonal of the Schur complement is always up to date. The rest, `s`, has a row and a
        // column for each restriction in `ids` and still lacks `-= factors * pivots`.
        let mut variance = orig.clone();
        let mut s = m.to_vec();
        let mut ids: Vec<usize> = (0..q).collect();
        let block = PIVOT_BLOCK.min(q);
        let mut factors = vec![0.0; q * block];
        let mut pivots = Vec::with_capacity(q * block);
        let mut pending = 0;
        // Positions in `ids`.
        let mut undecided = ids.clone();
        let (mut kept, mut dropped) = (Vec::new(), Vec::new());
        while !undecided.is_empty() {
            let n = ids.len();
            let mut best = 0usize;
            for pos in 1..undecided.len() {
                let (cand, cur) = (ids[undecided[pos]], ids[undecided[best]]);
                if variance[cand] > variance[cur] || variance[cur].is_nan() {
                    best = pos;
                }
            }
            let at = undecided.remove(best);
            let j = ids[at];
            let sjj = variance[j];
            let independent = orig[j] >= WALD_ZERO_VARIANCE
                && sjj.is_finite()
                && sjj >= WALD_DEPENDENCE_TOL * orig[j];
            if !independent {
                dropped.push(j);
                continue;
            }
            kept.push(j);
            pivots.extend_from_slice(&s[at * n..][..n]);
            let (earlier, pivot) = pivots.split_at_mut(pending * n);
            subtract_pivots(
                pivot,
                &factors[at * block..][..pending],
                earlier,
                0..n,
                false,
            );
            for &a in &undecided {
                let factors = &mut factors[a * block..][..block];
                let mut saj = s[a * n + at];
                for (f, earlier) in factors.iter().zip(earlier.chunks_exact(n)) {
                    saj -= f * earlier[at];
                }
                let f = saj / sjj;
                factors[pending] = f;
                variance[ids[a]] -= f * pivot[a];
            }
            pending += 1;
            if pending == block {
                let mut end = 0;
                for &a in &undecided {
                    let factors = &factors[a * block..][..block];
                    subtract_pivots(&mut s[a * n..][..n], factors, &pivots, 0..n, false);
                    for &c in &undecided {
                        s[end] = s[a * n + c];
                        end += 1;
                    }
                }
                ids = undecided.iter().map(|&a| ids[a]).collect();
                undecided = (0..ids.len()).collect();
                pivots.clear();
                pending = 0;
            }
        }
        kept.sort_unstable();
        dropped.sort_unstable();
        (kept, dropped)
    }
}

/// Wald statistic `d' M^-1 d` over the kept restrictions, computed on the unit-diagonal
/// rescaling `D M D` / `D d` (`D = diag(M_ii)^(-1/2)`) so it is invariant to restriction scale.
fn normalized_wald(m: &[f64], q: usize, kept: &[usize], rb: &[f64]) -> f64 {
    let df = kept.len();
    let scale: Vec<f64> = kept.iter().map(|&a| m[a * q + a].sqrt().recip()).collect();
    let sub: Vec<f64> = (0..df)
        .flat_map(|i| (0..df).map(move |j| (i, j)))
        .map(|(i, j)| m[kept[i] * q + kept[j]] * scale[i] * scale[j])
        .collect();
    let z: Vec<f64> = (0..df).map(|i| rb[kept[i]] * scale[i]).collect();
    let inv = invert_general(&sub, df).unwrap_or_else(|| invsym_vals(&sub, df));
    let mut w = 0.0;
    for i in 0..df {
        for j in 0..df {
            w += z[i] * inv[i * df + j] * z[j];
        }
    }
    w
}

fn render_constraint(view: &CoefView, row: &[f64], r: f64) -> String {
    let mut out = String::new();
    for (idx, &c) in row.iter().enumerate() {
        if c == 0.0 {
            continue;
        }
        let (eq, name) = &view.stripes[idx];
        let label = if eq.is_empty() {
            name.clone()
        } else {
            format!("[{eq}]{name}")
        };
        let sign = if c < 0.0 { "-" } else { "+" };
        if out.is_empty() {
            if c < 0.0 {
                out.push('-');
            }
        } else {
            out.push_str(&format!(" {sign} "));
        }
        if c.abs() != 1.0 {
            out.push_str(&format!("{}*", fmt_cell(c.abs())));
        }
        out.push_str(&label);
    }
    format!("{out} = {}", fmt_cell(r))
}

// =============================================================================================
// lincom
// =============================================================================================

/// Execute `lincom exp [, level(#)]`.
pub fn exec_lincom(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (main, opts) = crate::commands::split_options(rest);
    let level = parse_level(session, opts)?;
    let mut eform_label: Option<String> = None;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        let lower = opt.name.to_ascii_lowercase();
        match lower.as_str() {
            "l" | "le" | "lev" | "leve" | "level" => {}
            "irr" => eform_label = Some("IRR".to_string()),
            "or" => eform_label = Some("Odds ratio".to_string()),
            "hr" => eform_label = Some("Haz. ratio".to_string()),
            "rrr" => eform_label = Some("RRR".to_string()),
            "shr" => eform_label = Some("SHR".to_string()),
            "eform" => {
                let lbl = opt
                    .arg
                    .as_deref()
                    .map(|a| a.trim().trim_matches('"').to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "exp(b)".to_string());
                eform_label = Some(lbl);
            }
            _ => {
                return Err(SessionError::option_not_allowed(&lower));
            }
        }
    }
    let mut view = coef_view(session)?;
    // Black-box Stata 19.5: unlike `test`, no text of a program counts here, except after `anova`.
    if session
        .active_estimation()
        .is_none_or(|est| est.cmd != "anova")
    {
        let has_scalar = session.e_returns().get_scalar("df_r").is_some();
        view.df_r = fitted_df_r(session).or(view.df_r.filter(|_| has_scalar));
    }
    if main.contains('=') {
        return Err(SessionError::syntax("lincom: = not allowed in expression"));
    }
    let form =
        parse_linform_with_session(&view, Some(session), &without_name_quotes(main, false)?)?;
    if !form.cons.is_finite() || form.coefs.iter().any(|c| !c.is_finite()) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    let v = view.require_v()?;
    let raw_estimate = form
        .coefs
        .iter()
        .zip(&view.b)
        .filter(|(a, _)| **a != 0.0)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        + form.cons;
    let raw_se = lincom_se(&form.coefs, v);
    // Black-box Stata 19.5: the combination counts as the last tested constraint.
    session.set_test_constraints(Some(TestConstraints {
        generation: session.estimation_generation(),
        colnames: view.colnames(),
        rows: vec![(form.coefs.clone(), 0.0 - form.cons)],
    }));
    let alpha = (1.0 - level / 100.0) / 2.0;
    let mut store = ReturnStore::default();
    let stat_name = match view.df_r {
        Some(df) => {
            store.set_scalar("df", scalar(df));
            "t"
        }
        None => "z",
    };
    let (stat, p, raw_lb, raw_ub) = lincom_inference(raw_estimate, raw_se, view.df_r, alpha);
    let (estimate, se, lb, ub) = if eform_label.is_some() {
        let eb = raw_estimate.exp();
        (eb, eb * raw_se, raw_lb.exp(), raw_ub.exp())
    } else {
        (raw_estimate, raw_se, raw_lb, raw_ub)
    };
    store.set_scalar("estimate", scalar(estimate));
    store.set_scalar("se", scalar(se));
    store.set_scalar(stat_name, scalar(stat));
    store.set_scalar("p", scalar(p));
    store.set_scalar("lb", scalar(lb));
    store.set_scalar("ub", scalar(ub));
    store.set_scalar("level", scalar(level));
    *session.r_returns_mut() = store;
    if session.output_enabled() {
        let coef_hdr = eform_label.as_deref().unwrap_or("Coefficient");
        let lines = vec![
            format!(
                " ( 1)  {}",
                render_constraint(&view, &form.coefs, -form.cons)
            ),
            String::new(),
            format!(
                "{:>12} | {:>11} {:>10} {:>8} {:>6}  [{level}% conf. interval]",
                "", coef_hdr, "Std. err.", stat_name, "P>|t|"
            ),
            format!(
                "{:>12} | {:>11} {:>10} {:>8.2} {:>6.3}  {:>10} {:>10}",
                "(1)",
                fmt_cell(estimate),
                fmt_cell(se),
                stat,
                p,
                fmt_cell(lb),
                fmt_cell(ub)
            ),
        ];
        for line in lines {
            session.write_output_line(&line);
        }
    }
    Ok(())
}

/// `e(df_r)` as the last linear regression left it, whatever a program has stored since. Black-box
/// Stata 19.5: `lincom` goes on with it, and so does `test` of a term of `anova`. Results that
/// came with `ereturn post` have none, and neither have `areg` with clusters other than the absorbed
/// variable and `xtreg, fe` outside its usual routine (such clusters, `dfadj`, `nonest`, version 13).
pub(crate) fn fitted_df_r(session: &StataSession) -> Option<f64> {
    let est = session.active_estimation()?;
    let text = |name: &str| est.macros.get(name).map(String::as_str);
    let has_own = match est.cmd.as_str() {
        "regress" | "rreg" | "anova" | "prais" => true,
        "areg" => text("clustvar").is_none_or(|var| Some(var) == text("absvar")),
        "xtreg" => text("estmethod") == Some("xtreg_fe"),
        _ => false,
    };
    let has_prefix = text("prefix").is_some_and(|prefix| !prefix.is_empty());
    if !has_own || has_prefix || est.macros.contains_key(POSTED_VARIANCE) {
        return None;
    }
    if let Some(df) = residual_df_of_cluster_hc(est) {
        return Some(df);
    }
    let own = est.scalars.get(FITTED_DF_R).or(est.scalars.get("df_r"))?;
    match own {
        StataScalar::Float(df) if df.is_finite() => Some(*df),
        _ => None,
    }
}

/// Black-box Stata 19.5: after `regress, vce(hc2 clustvar)` or `vce(hc3 clustvar)`, `lincom` (but not
/// `test`) takes the rows minus the coefficients, not `e(df_r)`, which counts the clusters.
fn residual_df_of_cluster_hc(est: &EstimationResult) -> Option<f64> {
    let is_hc = matches!(est.macros.get("vce")?.as_str(), "hc2" | "hc3");
    if est.cmd != "regress" || !is_hc || !est.macros.contains_key("clustvar") {
        return None;
    }
    let Some(StataScalar::Float(n)) = est.scalars.get("N") else {
        return None;
    };
    let kept = est.design.columns.iter().filter(|c| !c.is_omitted).count();
    Some(n - kept as f64)
}

/// `(t|z, p, lb, ub)` for `lincom`'s `estimate` with standard error `se`.
///
/// Stata reports a zero standard error but no statistic or interval for it, and a missing one
/// (negative or non-finite `a' V a`) leaves all four missing with `_rc = 0`; in either case no
/// distribution function is evaluated. `df_r` selects the Student-t (finite, positive `df_r`)
/// or normal reference distribution.
fn lincom_inference(estimate: f64, se: f64, df_r: Option<f64>, alpha: f64) -> (f64, f64, f64, f64) {
    const MISSING: (f64, f64, f64, f64) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    if !(se.is_finite() && se > 0.0 && estimate.is_finite()) {
        return MISSING;
    }
    let stat = estimate / se;
    if !stat.is_finite() {
        return MISSING;
    }
    let (p, crit) = match df_r {
        Some(df) if valid_df(df) => (2.0 * ttail(df, stat.abs()), invttail(df, alpha)),
        Some(_) => return (stat, f64::NAN, f64::NAN, f64::NAN),
        None => (2.0 * normal_tail(stat.abs()), invnormal_tail(alpha)),
    };
    (stat, p, estimate - crit * se, estimate + crit * se)
}

/// Relative roundoff band within which a slightly negative `a' V a` is treated as zero.
const LINCOM_ROUNDOFF: f64 = 1e-12;

/// Standard error of `a' b` from `a' V a`, skipping zero-weight terms on both sides.
///
/// A non-finite variance, or one that is negative beyond roundoff (`-var > 1e-12 * scale`
/// with `scale = sum |a_i V_ij a_j|`), has no standard error (missing, as in Stata); a
/// negative value within roundoff is clamped to zero.
fn lincom_se(coefs: &[f64], v: &[f64]) -> f64 {
    let k = coefs.len();
    let (mut var, mut scale) = (0.0_f64, 0.0_f64);
    for (i, &ai) in coefs.iter().enumerate() {
        if ai == 0.0 {
            continue;
        }
        for (j, &aj) in coefs.iter().enumerate() {
            if aj == 0.0 {
                continue;
            }
            let term = ai * v[i * k + j] * aj;
            var += term;
            scale += term.abs();
        }
    }
    if !var.is_finite() {
        f64::NAN
    } else if var >= 0.0 {
        var.sqrt()
    } else if -var <= LINCOM_ROUNDOFF * scale {
        0.0
    } else {
        f64::NAN
    }
}

// =============================================================================================
// ttest
// =============================================================================================

struct Moments {
    n: f64,
    mean: f64,
    sd: f64,
}

fn moments(values: &[f64]) -> Moments {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let ss: f64 = values.iter().map(|v| (v - mean).powi(2)).sum();
    let sd = if n > 1.0 {
        (ss / (n - 1.0)).sqrt()
    } else {
        f64::NAN
    };
    Moments { n, mean, sd }
}

fn numeric_column(session: &StataSession, var: &str) -> Result<Vec<Option<f64>>, SessionError> {
    let col = session
        .dataset()
        .variable(var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
    if col.storage_type().is_string() {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    Ok((0..session.dataset().n_obs())
        .map(|row| match col.data().get_num(row) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        })
        .collect())
}

/// The cells of the numeric variable `var`.
fn numeric_cells<'a>(session: &'a StataSession, var: &str) -> Result<&'a ColumnData, SessionError> {
    let col = session
        .dataset()
        .variable(var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
    if col.storage_type().is_string() {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    Ok(col.data())
}

/// The value in `row`, if it is not missing.
fn finite_cell(cells: &ColumnData, row: usize) -> Option<f64> {
    cells.get_num(row).and_then(StataNum::finite)
}

/// The values in the rows of `sample` that are not missing.
fn finite_cells(cells: &ColumnData, sample: &RowSelection) -> Vec<f64> {
    let mut values = Vec::with_capacity(sample.count());
    sample.for_each_row(|row| {
        if let Some(value) = finite_cell(cells, row) {
            values.push(value);
        }
    });
    values
}

/// Execute `ttest` (one-sample, paired, unpaired, and `by()` two-sample forms).
pub fn exec_ttest(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let mut by: Option<String> = None;
    let mut unequal = false;
    let mut welch = false;
    let mut unpaired = false;
    let mut reverse = false;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        match opt.name.to_ascii_lowercase().as_str() {
            "by" => by = opt.arg.map(|a| a.trim().to_string()),
            "une" | "uneq" | "unequ" | "unequa" | "unequal" => unequal = true,
            "w" | "we" | "wel" | "welc" | "welch" => {
                welch = true;
                unequal = true;
            }
            "unp" | "unpa" | "unpai" | "unpair" | "unpaire" | "unpaired" => unpaired = true,
            "rev" | "reve" | "rever" | "revers" | "reverse" => reverse = true,
            "l" | "le" | "lev" | "leve" | "level" => {}
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let level = parse_level(session, opts)?;
    let alpha = (1.0 - level / 100.0) / 2.0;
    let (body, if_expr, in_range) = crate::commands::extract_if_in(main)?;
    let sample = if session.dataset().n_obs() == 0 {
        RowSelection::All(0)
    } else {
        eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?
    };
    let body = body.trim().to_string();
    let mut store = ReturnStore::default();
    let table;
    let ci = |m: f64, se: f64, df: f64| {
        let c = invttail(df, alpha);
        (m - c * se, m + c * se)
    };

    if let Some((lhs, rhs)) = body.split_once("==").or_else(|| body.split_once('=')) {
        let var = crate::runtime::ado_loader::resolve_var_abbrev(session, lhs.trim())?;
        let rhs = rhs.trim();
        let rhs_var = if rhs.parse::<f64>().is_ok() {
            None
        } else {
            Some(crate::runtime::ado_loader::resolve_var_abbrev(
                session, rhs,
            )?)
        };
        let x = numeric_cells(session, &var)?;
        match rhs_var {
            None => {
                let mu0 = rhs.parse::<f64>().expect("checked");
                let vals = finite_cells(x, &sample);
                if vals.is_empty() {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                let mo = moments(&vals);
                let se = mo.sd / mo.n.sqrt();
                let df = mo.n - 1.0;
                let t = (mo.mean - mu0) / se;
                let (lb, ub) = ci(mo.mean, se, df);
                store.set_scalar("N_1", scalar(mo.n));
                store.set_scalar("mu_1", scalar(mo.mean));
                store.set_scalar("df_t", scalar(df));
                store.set_scalar("t", scalar(t));
                store.set_scalar("p", scalar(2.0 * ttail(df, t.abs())));
                store.set_scalar("p_l", scalar(t_cdf(df, t)));
                store.set_scalar("p_u", scalar(ttail(df, t)));
                store.set_scalar("se", scalar(se));
                store.set_scalar("sd_1", scalar(mo.sd));
                store.set_scalar("level", scalar(level));
                store.set_scalar("lb_1", scalar(lb));
                store.set_scalar("ub_1", scalar(ub));
                let (head, name, null) = ("Variable", var.as_str(), rhs);
                table = t_test(&store, &TTestForm::One { head, name, null });
            }
            Some(var2) => {
                let names = [var.as_str(), var2.as_str()];
                let y = numeric_cells(session, &var2)?;
                if unpaired {
                    let a = finite_cells(x, &sample);
                    let b = finite_cells(y, &sample);
                    two_sample(&mut store, &a, &b, unequal, welch, level)?;
                    let form = TTestForm::Two {
                        head: "Variable",
                        names,
                        unequal,
                        welch,
                    };
                    table = t_test(&store, &form);
                } else {
                    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(sample.count());
                    sample.for_each_row(|row| {
                        if let (Some(a), Some(b)) = (finite_cell(x, row), finite_cell(y, row)) {
                            pairs.push((a, b));
                        }
                    });
                    if pairs.is_empty() {
                        return Err(SessionError::runtime(2000, "no observations"));
                    }
                    let a: Vec<f64> = pairs.iter().map(|p| p.0).collect();
                    let b: Vec<f64> = pairs.iter().map(|p| p.1).collect();
                    let d: Vec<f64> = pairs.iter().map(|p| p.0 - p.1).collect();
                    let (ma, mb, md) = (moments(&a), moments(&b), moments(&d));
                    let df = md.n - 1.0;
                    let se = md.sd / md.n.sqrt();
                    let t = md.mean / se;
                    let (se1, se2) = (ma.sd / ma.n.sqrt(), mb.sd / mb.n.sqrt());
                    let (lb1, ub1) = ci(ma.mean, se1, df);
                    let (lb2, ub2) = ci(mb.mean, se2, df);
                    let (lbd, ubd) = ci(md.mean, se, df);
                    store.set_scalar("N_1", scalar(ma.n));
                    store.set_scalar("mu_1", scalar(ma.mean));
                    store.set_scalar("N_2", scalar(mb.n));
                    store.set_scalar("mu_2", scalar(mb.mean));
                    store.set_scalar("df_t", scalar(df));
                    store.set_scalar("t", scalar(t));
                    store.set_scalar("p", scalar(2.0 * ttail(df, t.abs())));
                    store.set_scalar("p_l", scalar(t_cdf(df, t)));
                    store.set_scalar("p_u", scalar(ttail(df, t)));
                    store.set_scalar("se", scalar(se));
                    store.set_scalar("sd_1", scalar(ma.sd));
                    store.set_scalar("sd_2", scalar(mb.sd));
                    store.set_scalar("level", scalar(level));
                    store.set_scalar("se_1", scalar(se1));
                    store.set_scalar("lb_1", scalar(lb1));
                    store.set_scalar("ub_1", scalar(ub1));
                    store.set_scalar("se_2", scalar(se2));
                    store.set_scalar("lb_2", scalar(lb2));
                    store.set_scalar("ub_2", scalar(ub2));
                    store.set_scalar("mu_diff", scalar(md.mean));
                    store.set_scalar("sd_diff", scalar(md.sd));
                    store.set_scalar("lb_diff", scalar(lbd));
                    store.set_scalar("ub_diff", scalar(ubd));
                    table = t_test(&store, &TTestForm::Paired { names });
                }
            }
        }
    } else {
        let Some(by_raw) = by else {
            return Err(SessionError::runtime(
                198,
                "ttest: by() option or == required",
            ));
        };
        let var = crate::runtime::ado_loader::resolve_var_abbrev(session, &body)?;
        let by_var = crate::runtime::ado_loader::resolve_var_abbrev(session, &by_raw)?;
        let x = numeric_cells(session, &var)?;
        let g_col = session.dataset().variable(&by_var).expect("resolved");
        // Group on the exact stored value (`0` and `0.000001` are distinct groups); groups
        // are ordered as `sort` would order them.
        let data = session.dataset();
        let mut used = UsedRows::new(sample, data.n_obs());
        used.unselect_missing(x);
        used.unselect_missing(g_col.data());
        let by_index = data.variable_index(&by_var).expect("resolved");
        let levels = used.levels(data, by_index, session.processors());
        let keys = levels.first_rows.iter();
        let mut groups: Vec<(GroupKey, Vec<f64>)> = keys
            .filter_map(|&row| GroupKey::of_cell(g_col.data(), row))
            .zip(levels.parted(&used.values_or_nan(x)))
            .collect();
        groups.sort_by(|a, b| GroupKey::cmp_sort(&a.0, &b.0));
        if groups.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        if groups.len() != 2 {
            return Err(SessionError::runtime(
                420,
                if groups.len() == 1 {
                    "1 group found, 2 required"
                } else {
                    "more than 2 groups found, only 2 allowed"
                },
            ));
        }
        // `reverse` swaps which group is first, so every group-1/group-2 result and the sign
        // of the difference (`mu_diff`, `t`, `p_l`/`p_u`) follow the reversed order.
        let ((first, a), (second, b)) = if reverse {
            (&groups[1], &groups[0])
        } else {
            (&groups[0], &groups[1])
        };
        two_sample(&mut store, a, b, unequal, welch, level)?;
        let names = [first, second].map(|group| group.title(session.dataset(), g_col));
        let form = TTestForm::Two {
            head: "Group",
            names: [&names[0], &names[1]],
            unequal,
            welch,
        };
        table = t_test(&store, &form);
    }
    *session.r_returns_mut() = store;
    session.write_output_line(&table);
    Ok(())
}

/// Exact `by()` group value for `ttest` (numeric values compare bit-exactly, with `-0 == 0`).
#[derive(Debug, Clone, PartialEq)]
enum GroupKey {
    Num(f64),
    Str(String),
}

impl GroupKey {
    fn num(v: f64) -> Self {
        // Canonicalize `-0.0` so it groups with `0.0`.
        Self::Num(if v == 0.0 { 0.0 } else { v })
    }

    /// The group that the value in `row` stands for; none if it is missing.
    fn of_cell(cells: &ColumnData, row: usize) -> Option<Self> {
        let text = |bytes: &[u8]| Self::Str(crate::byte_text::bytes_to_text(bytes).into_owned());
        match cells.get(row)? {
            StataValue::Numeric(value) => value.finite().map(Self::num),
            value if value.is_missing() => None,
            StataValue::Str(s) => Some(Self::Str(s)),
            StataValue::StrBytes(bytes) => Some(text(&bytes)),
            StataValue::StrL(long) => Some(text(long.as_bytes())),
        }
    }

    /// The name of the group in the table: the start of its value label, its text or its number.
    /// Black-box Stata 19.5: `.25` loses its point.
    fn title(&self, data: &StataDataset, var: &StataVariable) -> String {
        let text = match self {
            Self::Num(v) => match lookup_value_label(data, var, StataNum::Finite(*v)) {
                Some(label) => label.chars().take(8).collect(),
                None => {
                    let number: String = format_macro_number(*v).chars().take(8).collect();
                    number.strip_prefix('.').unwrap_or(&number).to_string()
                }
            },
            Self::Str(text) => first_columns(&crate::byte_text::display_text(text), 8).to_string(),
        };
        text.trim().to_string()
    }

    fn cmp_sort(a: &Self, b: &Self) -> std::cmp::Ordering {
        match (a, b) {
            (Self::Num(x), Self::Num(y)) => x.total_cmp(y),
            (Self::Str(x), Self::Str(y)) => {
                crate::byte_text::text_to_bytes(x).cmp(&crate::byte_text::text_to_bytes(y))
            }
            (Self::Num(_), Self::Str(_)) => std::cmp::Ordering::Less,
            (Self::Str(_), Self::Num(_)) => std::cmp::Ordering::Greater,
        }
    }
}

fn two_sample(
    store: &mut ReturnStore,
    a: &[f64],
    b: &[f64],
    unequal: bool,
    welch: bool,
    level: f64,
) -> Result<(), SessionError> {
    if a.is_empty() || b.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let alpha = (1.0 - level / 100.0) / 2.0;
    let (ma, mb) = (moments(a), moments(b));
    let combined: Vec<f64> = a.iter().chain(b).copied().collect();
    let mc = moments(&combined);
    let (va, vb) = (ma.sd.powi(2) / ma.n, mb.sd.powi(2) / mb.n);
    let (se, df) = if unequal {
        let se = (va + vb).sqrt();
        let df = if welch {
            (va + vb).powi(2) / (va.powi(2) / (ma.n + 1.0) + vb.powi(2) / (mb.n + 1.0)) - 2.0
        } else {
            (va + vb).powi(2) / (va.powi(2) / (ma.n - 1.0) + vb.powi(2) / (mb.n - 1.0))
        };
        (se, df)
    } else {
        let df = ma.n + mb.n - 2.0;
        let sp2 = ((ma.n - 1.0) * ma.sd.powi(2) + (mb.n - 1.0) * mb.sd.powi(2)) / df;
        ((sp2 * (1.0 / ma.n + 1.0 / mb.n)).sqrt(), df)
    };
    let diff = ma.mean - mb.mean;
    let t = diff / se;
    let ci = |m: f64, se: f64, df: f64| {
        let c = invttail(df, alpha);
        (m - c * se, m + c * se)
    };
    let (se1, se2, sec) = (
        ma.sd / ma.n.sqrt(),
        mb.sd / mb.n.sqrt(),
        mc.sd / mc.n.sqrt(),
    );
    let (lb1, ub1) = ci(ma.mean, se1, ma.n - 1.0);
    let (lb2, ub2) = ci(mb.mean, se2, mb.n - 1.0);
    let (lbc, ubc) = ci(mc.mean, sec, mc.n - 1.0);
    let (lbd, ubd) = ci(diff, se, df);
    for (k, v) in [
        ("N_1", ma.n),
        ("mu_1", ma.mean),
        ("N_2", mb.n),
        ("mu_2", mb.mean),
        ("df_t", df),
        ("t", t),
        ("p", 2.0 * ttail(df, t.abs())),
        ("p_l", t_cdf(df, t)),
        ("p_u", ttail(df, t)),
        ("se", se),
        ("sd_1", ma.sd),
        ("sd_2", mb.sd),
        ("sd", mc.sd),
        ("level", level),
        ("se_1", se1),
        ("lb_1", lb1),
        ("ub_1", ub1),
        ("se_2", se2),
        ("lb_2", lb2),
        ("ub_2", ub2),
        ("N_combined", mc.n),
        ("mu_combined", mc.mean),
        ("se_combined", sec),
        ("lb_combined", lbc),
        ("ub_combined", ubc),
        ("mu_diff", diff),
        ("lb_diff", lbd),
        ("ub_diff", ubd),
    ] {
        store.set_scalar(k, scalar(v));
    }
    Ok(())
}

/// Immediate t-test (`ttesti #obs1 #mean1 #sd1 #val` or `ttesti #obs1 #mean1 #sd1 #obs2 #mean2 #sd2`).
pub fn exec_ttesti(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let mut unequal = false;
    let mut welch = false;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        match opt.name.to_ascii_lowercase().as_str() {
            "une" | "uneq" | "unequ" | "unequa" | "unequal" => unequal = true,
            "w" | "we" | "wel" | "welc" | "welch" => {
                welch = true;
                unequal = true;
            }
            "l" | "le" | "lev" | "leve" | "level" => {}
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let level = parse_level(session, opts)?;
    let alpha = (1.0 - level / 100.0) / 2.0;
    let nums: Vec<f64> = main
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>().map_err(|_| {
                SessionError::syntax(format!("ttesti: invalid numeric argument {tok:?}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let ci = |m: f64, se: f64, df: f64| {
        let c = invttail(df, alpha);
        (m - c * se, m + c * se)
    };
    let mut store = ReturnStore::default();
    let table = match nums.as_slice() {
        [n1, m1, sd1, mu0] => {
            if *n1 < 1.0 || n1.fract() != 0.0 || *sd1 < 0.0 {
                return Err(SessionError::runtime(198, "ttesti: invalid arguments"));
            }
            let df = n1 - 1.0;
            let se = sd1 / n1.sqrt();
            let t = (m1 - mu0) / se;
            let (lb, ub) = ci(*m1, se, df);
            for (k, v) in [
                ("N_1", *n1),
                ("mu_1", *m1),
                ("df_t", df),
                ("t", t),
                ("p", 2.0 * ttail(df, t.abs())),
                ("p_l", t_cdf(df, t)),
                ("p_u", ttail(df, t)),
                ("se", se),
                ("sd_1", *sd1),
                ("level", level),
                ("lb_1", lb),
                ("ub_1", ub),
            ] {
                store.set_scalar(k, scalar(v));
            }
            let null = main.split_whitespace().last().unwrap_or("");
            let form = TTestForm::One {
                head: "",
                name: "x",
                null,
            };
            t_test(&store, &form)
        }
        [n1, m1, sd1, n2, m2, sd2] => {
            if *n1 < 1.0
                || n1.fract() != 0.0
                || *n2 < 1.0
                || n2.fract() != 0.0
                || *sd1 < 0.0
                || *sd2 < 0.0
            {
                return Err(SessionError::runtime(198, "ttesti: invalid arguments"));
            }
            two_sample_summary(
                &mut store, *n1, *m1, *sd1, *n2, *m2, *sd2, unequal, welch, level,
            );
            let form = TTestForm::Two {
                head: "",
                names: ["x", "y"],
                unequal,
                welch,
            };
            t_test(&store, &form)
        }
        _ => {
            return Err(SessionError::syntax(
                "ttesti requires 4 (one-sample) or 6 (two-sample) numeric arguments",
            ));
        }
    };
    *session.r_returns_mut() = store;
    session.write_output_line(&table);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn two_sample_summary(
    store: &mut ReturnStore,
    n1: f64,
    m1: f64,
    sd1: f64,
    n2: f64,
    m2: f64,
    sd2: f64,
    unequal: bool,
    welch: bool,
    level: f64,
) {
    let alpha = (1.0 - level / 100.0) / 2.0;
    let nc = n1 + n2;
    let mc = (n1 * m1 + n2 * m2) / nc;
    let ss_total = (n1 - 1.0) * sd1 * sd1
        + (n2 - 1.0) * sd2 * sd2
        + n1 * (m1 - mc).powi(2)
        + n2 * (m2 - mc).powi(2);
    let sdc = if nc > 1.0 {
        (ss_total / (nc - 1.0)).sqrt()
    } else {
        f64::NAN
    };
    let (v1, v2) = (sd1 * sd1 / n1, sd2 * sd2 / n2);
    let (se, df) = if unequal {
        let se = (v1 + v2).sqrt();
        let df = if welch {
            (v1 + v2).powi(2) / (v1 * v1 / (n1 + 1.0) + v2 * v2 / (n2 + 1.0)) - 2.0
        } else {
            (v1 + v2).powi(2) / (v1 * v1 / (n1 - 1.0) + v2 * v2 / (n2 - 1.0))
        };
        (se, df)
    } else {
        let df = n1 + n2 - 2.0;
        let sp2 = ((n1 - 1.0) * sd1 * sd1 + (n2 - 1.0) * sd2 * sd2) / df;
        ((sp2 * (1.0 / n1 + 1.0 / n2)).sqrt(), df)
    };
    let diff = m1 - m2;
    let t = diff / se;
    let ci = |m: f64, s: f64, d: f64| {
        let c = invttail(d, alpha);
        (m - c * s, m + c * s)
    };
    let (se1, se2, sec) = (sd1 / n1.sqrt(), sd2 / n2.sqrt(), sdc / nc.sqrt());
    let (lb1, ub1) = ci(m1, se1, n1 - 1.0);
    let (lb2, ub2) = ci(m2, se2, n2 - 1.0);
    let (lbc, ubc) = ci(mc, sec, nc - 1.0);
    let (lbd, ubd) = ci(diff, se, df);
    for (k, v) in [
        ("N_1", n1),
        ("mu_1", m1),
        ("N_2", n2),
        ("mu_2", m2),
        ("df_t", df),
        ("t", t),
        ("p", 2.0 * ttail(df, t.abs())),
        ("p_l", t_cdf(df, t)),
        ("p_u", ttail(df, t)),
        ("se", se),
        ("sd_1", sd1),
        ("sd_2", sd2),
        ("sd", sdc),
        ("level", level),
        ("se_1", se1),
        ("lb_1", lb1),
        ("ub_1", ub1),
        ("se_2", se2),
        ("lb_2", lb2),
        ("ub_2", ub2),
        ("N_combined", nc),
        ("mu_combined", mc),
        ("se_combined", sec),
        ("lb_combined", lbc),
        ("ub_combined", ubc),
        ("mu_diff", diff),
        ("lb_diff", lbd),
        ("ub_diff", ubd),
    ] {
        store.set_scalar(k, scalar(v));
    }
}

/// Noncentral t CDF `P(T <= t | df, ncp)` via Lenth (AS 243) / Benton-Krishnamoorthy
/// mode-centered regularized incomplete beta recurrence.
///
/// Evaluates `beta_reg` only at the Poisson mode `j0 = floor(ncp^2 / 2)` (twice total: for the
/// even half-integer series `a = j0 + 0.5` and odd integer series `a = j0 + 1.0`), then steps
/// upward and downward in `O(1)` flops per term using the exact incomplete-beta shift identity:
/// - `I_x(a + 1, b) = I_x(a, b) - g(a, b, x)`, `g(a + 1) = g(a) * x * (a + b) / (a + 1)`
/// - `I_x(a - 1, b) = I_x(a, b) + g(a - 1, b, x)`, `g(a - 1) = g(a) * a / ((a - 1 + b) * x)`
///
/// where `g(a, b, x) = Gamma(a + b) / (Gamma(a + 1) * Gamma(b)) * x^a * (1 - x)^b`.
fn noncentral_t_cdf(df: f64, ncp: f64, t: f64) -> f64 {
    use statrs::function::beta::beta_reg;
    use statrs::function::gamma::ln_gamma;

    if !df.is_finite() || df <= 0.0 || !ncp.is_finite() || !t.is_finite() {
        return f64::NAN;
    }
    if t < 0.0 {
        return 1.0 - noncentral_t_cdf(df, -ncp, -t);
    }
    let phi_neg_ncp = super::heavy_math::norm_cdf(-ncp);
    if t == 0.0 {
        return phi_neg_ncp;
    }
    let half_df = 0.5 * df;
    let t2 = t * t;
    let denom = t2 + df;
    if !denom.is_finite() {
        // `t^2` overflowed (`t > ~1.3e154`): `x -> 1`, `I_1(a, b) = 1`.
        return 1.0;
    }
    let x = t2 / denom;
    let one_minus_x = df / denom;
    if x == 0.0 {
        return phi_neg_ncp;
    }
    if one_minus_x == 0.0 {
        return 1.0;
    }
    let lambda = 0.5 * ncp * ncp;
    if lambda == 0.0 {
        return (0.5 + 0.5 * beta_reg(0.5, half_df, x)).clamp(0.0, 1.0);
    }
    // For extreme `|ncp| > 10_000` (`lambda > 5e7`), avoid >85k Poisson series steps:
    // - For huge `df >= 1e8`, `sqrt(V / df)` is tightly Gaussian around `1 - 1 / (4 * df)`.
    // - For `df < 1e8`, `P(T <= t) = E_Z[Q(df/2, (df/2) * ((Z + ncp) / t)^2)]` is smooth
    //   in `Z ~ N(0, 1)` under 7-point probabilists' Gauss-Hermite (matches `< 1e-6` at crossover).
    if lambda > 5e7 {
        if df >= 1e8 {
            let z = (t * (1.0 - 0.25 / df) - ncp) / (1.0 + t2 / (2.0 * df)).sqrt();
            return super::heavy_math::norm_cdf(z);
        }
        if ncp < 0.0 {
            return 1.0;
        }
        // 7-point probabilists' Gauss-Hermite nodes/weights for Z ~ N(0, 1) (symmetric pairs).
        const GH7_POS: [(f64, f64); 3] = [
            (1.154_405_394_739_968_2, 0.240_123_178_605_012_75),
            (2.366_759_410_734_541_6, 0.030_757_123_967_586_48),
            (3.750_439_717_725_742_5, 0.000_548_268_855_972_216_6),
        ];
        const GH7_W0: f64 = 0.457_142_857_142_857_13;
        let eval_z = |z: f64| -> f64 {
            let num = z + ncp;
            if num <= 0.0 {
                return 1.0;
            }
            let r = num / t;
            let arg = half_df * r * r;
            if !arg.is_finite() {
                0.0
            } else {
                statrs::function::gamma::gamma_ur(half_df, arg)
            }
        };
        let mut acc = GH7_W0 * eval_z(0.0);
        for &(z, w) in &GH7_POS {
            acc += w * (eval_z(z) + eval_z(-z));
        }
        return acc.clamp(0.0, 1.0);
    }

    let sign = if ncp >= 0.0 { 1.0 } else { -1.0 };
    let ln_x = if t2 <= df { x.ln() } else { -(df / t2).ln_1p() };
    let ln_1mx = if t2 <= df {
        -(t2 / df).ln_1p()
    } else {
        one_minus_x.ln()
    };
    let ln_lam = lambda.ln();

    // Asymptotic Stirling correction `Delta(z) = ln Gamma(z) - ((z - 0.5) ln z - z + 0.5 ln 2pi)`.
    // For `z >= 16`, 6 terms achieve `< 1e-17` absolute error.
    #[inline]
    fn stirling_delta(z: f64) -> f64 {
        let inv = 1.0 / z;
        let inv2 = inv * inv;
        inv * (1.0 / 12.0
            + inv2
                * (-1.0 / 360.0
                    + inv2
                        * (1.0 / 1260.0
                            + inv2
                                * (-1.0 / 1680.0
                                    + inv2 * (1.0 / 1188.0 + inv2 * (-691.0 / 360_360.0))))))
    }

    // Cancellation-free `ln(1 + u) - u` for small `|u|`.
    #[inline]
    fn ln1p_minus_u(u: f64) -> f64 {
        if u.abs() < 0.25 {
            let mut term = -u * u;
            let mut acc = 0.0;
            for k in 2..32 {
                let d = term / f64::from(k);
                acc += d;
                if d.abs() <= 1e-17 * acc.abs() {
                    break;
                }
                term *= -u;
            }
            acc
        } else {
            u.ln_1p() - u
        }
    }

    // Cancellation-free `ln(Gamma(a + b) / (Gamma(a + 1) * Gamma(b)) * x^a * (1 - x)^b)` so
    // large `df` (e.g. `1e6`+) never suffers `ln_gamma(a + b) - ln_gamma(b)` precision loss.
    let ln_g_exact = |a: f64, b: f64| -> f64 {
        if b >= 16.0 && b >= a {
            let u = a / b;
            let diff = a * (x * (a + b)).ln() + b * ln1p_minus_u(u) - 0.5 * u.ln_1p()
                + (stirling_delta(a + b) - stirling_delta(b));
            diff - ln_gamma(a + 1.0) + b * ln_1mx
        } else if a >= 16.0 && a > b {
            let c = a + 1.0;
            let d = b - 1.0;
            let u = d / c;
            let diff = d * (one_minus_x * (a + b)).ln() + c * ln1p_minus_u(u) - 0.5 * u.ln_1p()
                + (stirling_delta(a + b) - stirling_delta(c));
            diff - ln_gamma(b) + a * ln_x + ln_1mx
        } else {
            ln_gamma(a + b) - ln_gamma(a + 1.0) - ln_gamma(b) + a * ln_x + b * ln_1mx
        }
    };

    #[inline]
    fn betacf_opt(a: f64, b: f64, x: f64) -> Option<f64> {
        const TINY: f64 = 1e-30;
        let qab = a + b;
        let qap = a + 1.0;
        let qam = a - 1.0;
        let mut c = 1.0_f64;
        let mut d = 1.0 - qab * x / qap;
        if d.abs() < TINY {
            d = TINY;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=2000 {
            let mf = f64::from(m);
            let m2 = 2.0 * mf;
            let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = 1.0 + aa / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            h *= d * c;
            let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = 1.0 + aa / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                return Some(h);
            }
        }
        None
    }

    // Start at the Poisson mode `j0 = floor(lambda)` to avoid underflow for large `|ncp|`.
    let j0 = lambda.floor().max(0.0) as i64;
    let j0f = j0 as f64;
    let a_p0 = j0f + 0.5;
    let a_q0 = j0f + 1.0;

    let p0 = (-lambda + j0f * ln_lam - ln_gamma(j0f + 1.0)).exp();
    let q0 = (-lambda + (j0f + 0.5) * ln_lam - ln_gamma(j0f + 1.5)).exp();

    let ln_g_p0 = ln_g_exact(a_p0, half_df);
    let ln_g_q0 = ln_g_exact(a_q0, half_df);

    const UNDERFLOW_LN: f64 = -680.0;
    const SCALE_UNDERFLOW: f64 = 1e-295;

    let mut g_p_up = if ln_g_p0 > UNDERFLOW_LN {
        ln_g_p0.exp()
    } else {
        0.0
    };
    let mut g_q_up = if ln_g_q0 > UNDERFLOW_LN {
        ln_g_q0.exp()
    } else {
        0.0
    };

    // Evaluate the 2 seed incomplete betas using our cancellation-free `g(a, b, x)` and Lentz
    // continued fraction (`I_x(a, b) = g * betacf(a, b, x)` or `1 - g * (a/b) * betacf(b, a, 1-x)`),
    // falling back to `statrs::beta_reg` only if Lentz does not converge.
    let eval_ix0 = |a: f64, g: f64| -> f64 {
        let split = (a + 1.0) / (a + half_df + 2.0);
        if g == 0.0 {
            if x < split { 0.0 } else { 1.0 }
        } else if x < split {
            betacf_opt(a, half_df, x)
                .map_or_else(|| beta_reg(a, half_df, x), |cf| (g * cf).clamp(0.0, 1.0))
        } else {
            betacf_opt(half_df, a, one_minus_x).map_or_else(
                || beta_reg(a, half_df, x),
                |cf| (1.0 - g * (a / half_df) * cf).clamp(0.0, 1.0),
            )
        }
    };
    let ix_p0 = eval_ix0(a_p0, g_p_up);
    let ix_q0 = eval_ix0(a_q0, g_q_up);

    #[inline]
    fn step_g(g: &mut f64, ln_g: &mut f64, ratio: f64) {
        if *g > 0.0 {
            *g *= ratio;
            if *g < SCALE_UNDERFLOW {
                *ln_g = if *g > 0.0 { g.ln() } else { f64::NEG_INFINITY };
                *g = 0.0;
            }
        } else if ln_g.is_finite() {
            *ln_g += ratio.ln();
            if *ln_g > UNDERFLOW_LN {
                *g = ln_g.exp();
            }
        }
    }

    let mut sum = p0 * ix_p0 + sign * q0 * ix_q0;

    let mut p_up = p0;
    let mut q_up = q0;
    let mut ix_p_up = ix_p0;
    let mut ix_q_up = ix_q0;
    let mut ln_g_p_up = ln_g_p0;
    let mut ln_g_q_up = ln_g_q0;

    let mut p_dn = p0;
    let mut q_dn = q0;
    let mut ix_p_dn = ix_p0;
    let mut ix_q_dn = ix_q0;
    let mut ln_g_p_dn = ln_g_p0;
    let mut ln_g_q_dn = ln_g_q0;
    let mut g_p_dn = g_p_up;
    let mut g_q_dn = g_q_up;

    // 12 sigma around the Poisson mode covers tail weight < 1e-30 even for large `lambda`.
    let max_steps = (2000_i64)
        .max((12.0 * lambda.sqrt()).ceil() as i64)
        .min(100_000);

    for step in 1..=max_steps {
        let mut added = 0.0;
        let mut weight_rem = 0.0;

        // Upward step: j = j0 + step (stepping from j_prev = j - 1)
        let j_up = j0 + step;
        if p_up > 0.0 || q_up > 0.0 {
            let jf = j_up as f64;
            let a_p_prev = jf - 0.5;
            let a_q_prev = jf;
            p_up *= lambda / jf;
            q_up *= lambda / (jf + 0.5);

            ix_p_up = (ix_p_up - g_p_up).max(0.0);
            ix_q_up = (ix_q_up - g_q_up).max(0.0);

            step_g(
                &mut g_p_up,
                &mut ln_g_p_up,
                x * (a_p_prev + half_df) / (a_p_prev + 1.0),
            );
            step_g(
                &mut g_q_up,
                &mut ln_g_q_up,
                x * (a_q_prev + half_df) / (a_q_prev + 1.0),
            );

            added += p_up * ix_p_up + sign * q_up * ix_q_up;
            weight_rem += p_up + q_up;
        }

        // Downward step: j = j0 - step (stepping from j_prev = j + 1)
        let j_dn = j0 - step;
        if j_dn >= 0 && (p_dn > 0.0 || q_dn > 0.0) {
            let j_prev_f = (j_dn + 1) as f64;
            let a_p_prev = j_prev_f + 0.5;
            let a_q_prev = j_prev_f + 1.0;
            p_dn *= j_prev_f / lambda;
            q_dn *= (j_prev_f + 0.5) / lambda;

            step_g(
                &mut g_p_dn,
                &mut ln_g_p_dn,
                a_p_prev / ((a_p_prev - 1.0 + half_df) * x),
            );
            ix_p_dn = (ix_p_dn + g_p_dn).min(1.0);

            step_g(
                &mut g_q_dn,
                &mut ln_g_q_dn,
                a_q_prev / ((a_q_prev - 1.0 + half_df) * x),
            );
            ix_q_dn = (ix_q_dn + g_q_dn).min(1.0);

            added += p_dn * ix_p_dn + sign * q_dn * ix_q_dn;
            weight_rem += p_dn + q_dn;
        }

        sum += added;
        if step > 10 && weight_rem <= 1e-17 && added.abs() <= 1e-15 * sum.abs().max(1.0) {
            break;
        }
    }
    (phi_neg_ncp + 0.5 * sum).clamp(0.0, 1.0)
}

/// Invert noncentral-t CDF for the noncentrality parameter `ncp` such that
/// `P(T <= t | df, ncp) == p` (equivalent to Stata's `npnt(df, t, p)`).
///
/// Uses a normal-approximation initial bracket around `t - z_p * sqrt(1 + t^2 / (2 * df))`
/// followed by safeguarded Brent's method on the strictly decreasing monotone function
/// `f(ncp) = P(T <= t | df, ncp) - p`.
fn inv_noncentral_t_ncp(df: f64, t: f64, p: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Normal};

    if !(df.is_finite() && df > 0.0 && t.is_finite() && p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    let f = |ncp: f64| noncentral_t_cdf(df, ncp, t) - p;

    let z_p = Normal::new(0.0, 1.0)
        .expect("standard normal")
        .inverse_cdf(p);
    let sd_approx = (1.0 + (t * t) / (2.0 * df)).sqrt();
    let guess = if (t - z_p * sd_approx).is_finite() {
        t - z_p * sd_approx
    } else {
        t
    };
    let spread = (0.5_f64).max(0.25 * (guess - t).abs()).min(10.0);

    let mut lo = guess - spread;
    let mut hi = guess + spread;
    let mut flo = f(lo);
    let mut fhi = f(hi);
    if flo == 0.0 {
        return lo;
    }
    if fhi == 0.0 {
        return hi;
    }

    // `f(ncp)` is strictly decreasing in `ncp`, so we need `flo >= 0 >= fhi`.
    let mut step = (hi - lo).max(2.0);
    while flo < 0.0 && step < 1e8 {
        hi = lo;
        fhi = flo;
        lo -= step;
        flo = f(lo);
        if flo == 0.0 {
            return lo;
        }
        step *= 2.0;
    }
    step = (hi - lo).max(2.0);
    while fhi > 0.0 && step < 1e8 {
        lo = hi;
        flo = fhi;
        hi += step;
        fhi = f(hi);
        if fhi == 0.0 {
            return hi;
        }
        step *= 2.0;
    }

    // Safeguarded Brent's method maintaining bracket `(a, b)` with `fa` and `fb` opposite sign.
    let (mut a, mut fa) = (lo, flo);
    let (mut b, mut fb) = (hi, fhi);
    let (mut c, mut fc) = (a, fa);
    let mut d = b - a;
    let mut e = d;

    for _ in 0..100 {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 0.5e-13 * (1.0 + b.abs());
        let m = 0.5 * (c - b);
        if m.abs() <= tol || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p_num, mut q_den) = if (a - c).abs() <= f64::EPSILON * (1.0 + a.abs()) {
                // Secant step
                (2.0 * m * s, 1.0 - s)
            } else {
                // Inverse quadratic interpolation
                let q = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0)),
                    (q - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let mut p_adj = p_num;
            if p_adj > 0.0 {
                q_den = -q_den;
            } else {
                p_adj = -p_adj;
            }
            let min1 = 3.0 * m * q_den - (tol * q_den).abs();
            let min2 = (e * q_den).abs();
            if 2.0 * p_adj < min1.min(min2) && q_den != 0.0 {
                e = d;
                d = p_adj / q_den;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }
        a = b;
        fa = fb;
        if d.abs() > tol {
            b += d;
        } else {
            b += if m >= 0.0 { tol } else { -tol };
        }
        fb = f(b);
    }
    b
}

/// Compute effect sizes and exact noncentral-t CIs for `esizei` and `esize twosample`.
#[allow(clippy::too_many_arguments)]
fn compute_esize_twosample(
    n1: f64,
    m1: f64,
    sd1: f64,
    n2: f64,
    m2: f64,
    sd2: f64,
    unequal: bool,
    welch: bool,
    all: bool,
    cohensd: bool,
    hedgesg: bool,
    glassd: bool,
    pbcorr: bool,
    level: f64,
) -> ReturnStore {
    use statrs::function::gamma::ln_gamma;

    let mut store = ReturnStore::default();
    let alpha = (1.0 - level / 100.0) / 2.0;
    let df_pool = n1 + n2 - 2.0;
    let sp = (((n1 - 1.0) * sd1 * sd1 + (n2 - 1.0) * sd2 * sd2) / df_pool).sqrt();
    let scale = (n1 * n2 / (n1 + n2)).sqrt();
    let df_ci = if unequal {
        let (v1, v2) = (sd1 * sd1 / n1, sd2 * sd2 / n2);
        if welch {
            (v1 + v2).powi(2) / (v1 * v1 / (n1 + 1.0) + v2 * v2 / (n2 + 1.0)) - 2.0
        } else {
            (v1 + v2).powi(2) / (v1 * v1 / (n1 - 1.0) + v2 * v2 / (n2 - 1.0))
        }
    } else {
        df_pool
    };
    let d = (m1 - m2) / sp;
    let j_exact =
        (ln_gamma(0.5 * df_pool) - 0.5 * (0.5 * df_pool).ln() - ln_gamma(0.5 * (df_pool - 1.0)))
            .exp();
    let g = d * j_exact;
    let t_d = d * scale;
    let nc_lo = inv_noncentral_t_ncp(df_ci, t_d, 1.0 - alpha);
    let nc_hi = inv_noncentral_t_ncp(df_ci, t_d, alpha);
    let (lb_d, ub_d) = (nc_lo / scale, nc_hi / scale);

    let default_pair = !all && !cohensd && !hedgesg && !glassd && !pbcorr;
    let show_d = default_pair || all || cohensd;
    let show_g = default_pair || all || hedgesg;
    let show_glass = all || glassd;
    let show_rpb = all || pbcorr;

    if show_d {
        store.set_scalar("d", scalar(d));
        store.set_scalar("lb_d", scalar(lb_d));
        store.set_scalar("ub_d", scalar(ub_d));
    }
    if show_g {
        store.set_scalar("g", scalar(g));
        store.set_scalar("lb_g", scalar(lb_d * j_exact));
        store.set_scalar("ub_g", scalar(ub_d * j_exact));
    }
    if show_glass {
        let d1 = (m1 - m2) / sd1;
        let t1 = d1 * scale;
        let lb_d1 = inv_noncentral_t_ncp(n1 - 1.0, t1, 1.0 - alpha) / scale;
        let ub_d1 = inv_noncentral_t_ncp(n1 - 1.0, t1, alpha) / scale;
        let d2 = (m1 - m2) / sd2;
        let t2 = d2 * scale;
        let lb_d2 = inv_noncentral_t_ncp(n2 - 1.0, t2, 1.0 - alpha) / scale;
        let ub_d2 = inv_noncentral_t_ncp(n2 - 1.0, t2, alpha) / scale;
        store.set_scalar("delta1", scalar(d1));
        store.set_scalar("lb_delta1", scalar(lb_d1));
        store.set_scalar("ub_delta1", scalar(ub_d1));
        store.set_scalar("delta2", scalar(d2));
        store.set_scalar("lb_delta2", scalar(lb_d2));
        store.set_scalar("ub_delta2", scalar(ub_d2));
    }
    if show_rpb {
        let h_fac = (n1 + n2) * (n1 + n2 - 2.0) / (n1 * n2);
        let to_r = |dv: f64| dv / (dv * dv + h_fac).sqrt();
        store.set_scalar("r_pb", scalar(to_r(d)));
        store.set_scalar("lb_r_pb", scalar(to_r(lb_d)));
        store.set_scalar("ub_r_pb", scalar(to_r(ub_d)));
    }
    if unequal {
        store.set_scalar("df_t", scalar(df_ci));
    }
    store.set_scalar("N_1", scalar(n1));
    store.set_scalar("N_2", scalar(n2));
    store.set_scalar("level", scalar(level));
    store
}

/// Whether `name` is `glassdelta`, a prefix of it down to `glassd`, or the existing `glass` alias.
fn is_glassdelta_option(name: &str) -> bool {
    name == "glass" || abbrev(name, "glassdelta", 6)
}

/// Noncentral F CDF `P(F <= f | df1, df2, ncp)` as a Poisson mixture of beta cdfs.
fn noncentral_f_cdf(df1: f64, df2: f64, ncp: f64, f: f64) -> f64 {
    use statrs::function::beta::beta_reg;
    use statrs::function::gamma::ln_gamma;

    if !(df1.is_finite()
        && df2.is_finite()
        && ncp.is_finite()
        && f.is_finite()
        && df1 > 0.0
        && df2 > 0.0
        && ncp >= 0.0)
    {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 0.0;
    }
    let x = (df1 * f) / (df1 * f + df2);
    let central = |j: f64| beta_reg(0.5 * df1 + j, 0.5 * df2, x);
    if ncp == 0.0 {
        return central(0.0);
    }
    let lambda = 0.5 * ncp;
    let j0 = lambda.floor().max(0.0);
    let pois0 = (-lambda + j0 * lambda.ln() - ln_gamma(j0 + 1.0)).exp();
    let mut sum = pois0 * central(j0);
    let mut weight = pois0;

    let mut pois = pois0;
    let mut j = j0;
    while j > 0.0 {
        pois *= j / lambda;
        j -= 1.0;
        sum += pois * central(j);
        weight += pois;
        if pois < 1e-16 {
            break;
        }
    }

    pois = pois0;
    j = j0;
    loop {
        j += 1.0;
        pois *= lambda / j;
        sum += pois * central(j);
        weight += pois;
        if j > j0 + 1.0 && pois < 1e-16 && weight > 1.0 - 1e-12 {
            break;
        }
        if j > 100_000.0 {
            break;
        }
    }
    sum.clamp(0.0, 1.0)
}

/// Invert the noncentral-F cdf for `ncp` such that `P(F <= f | df1, df2, ncp) == p`.
fn inv_noncentral_f_ncp(df1: f64, df2: f64, f: f64, p: f64) -> f64 {
    if !(df1 > 0.0 && df2 > 0.0 && f.is_finite() && p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    let g = |ncp: f64| noncentral_f_cdf(df1, df2, ncp, f) - p;
    let mut lo = 0.0;
    let mut hi = (1.0 + f).max(1.0) * (df1 + df2 + 1.0);
    if g(lo) <= 0.0 {
        return 0.0;
    }
    let mut step = hi;
    while g(hi) > 0.0 && step < 1e12 {
        lo = hi;
        hi += step;
        step *= 2.0;
    }
    if g(hi) > 0.0 {
        return f64::NAN;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if g(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo).abs() <= 1e-12 * (1.0 + mid.abs()) {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Effect sizes for an F statistic: `esizei #df1 #df2 #F`.
fn compute_esize_f(df1: f64, df2: f64, f_stat: f64, level: f64) -> ReturnStore {
    let mut store = ReturnStore::default();
    let eta2 = f_stat / (f_stat + df2 / df1);
    let epsilon2 = (f_stat - 1.0) / (f_stat + df2 / df1);
    let omega2 = (f_stat - 1.0) / (f_stat + (df2 + 1.0) / df1);
    let alpha = (1.0 - level / 100.0) / 2.0;
    let n = df1 + df2 + 1.0;
    let ncp_lo = inv_noncentral_f_ncp(df1, df2, f_stat, 1.0 - alpha);
    let ncp_hi = inv_noncentral_f_ncp(df1, df2, f_stat, alpha);
    let to_eta = |ncp: f64| {
        if ncp.is_finite() && ncp > 0.0 {
            ncp / (ncp + n)
        } else {
            f64::NAN
        }
    };
    store.set_scalar("eta2", scalar(eta2));
    store.set_scalar("lb_eta2", scalar(to_eta(ncp_lo)));
    store.set_scalar("ub_eta2", scalar(to_eta(ncp_hi)));
    store.set_scalar("epsilon2", scalar(epsilon2));
    store.set_scalar("omega2", scalar(omega2));
    store.set_scalar("level", scalar(level));
    store
}

/// Immediate effect-size command: `esizei #obs1 #mean1 #sd1 #obs2 #mean2 #sd2 [, options]` or
/// `esizei #df1 #df2 #F [, level(#)]`.
pub fn exec_esizei(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let nums: Vec<f64> = main
        .split_whitespace()
        .map(|tok| {
            tok.parse::<f64>().map_err(|_| {
                SessionError::syntax(format!("esizei: invalid numeric argument {tok:?}"))
            })
        })
        .collect::<Result<_, _>>()?;
    if nums.len() == 3 {
        for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
            match opt.name.to_ascii_lowercase().as_str() {
                "l" | "le" | "lev" | "leve" | "level" => {}
                other => {
                    return Err(SessionError::option_not_allowed(other));
                }
            }
        }
        let level = parse_level(session, opts)?;
        let [df1, df2, f_stat] = nums.as_slice() else {
            unreachable!("length checked");
        };
        if !(*df1 > 0.0 && *df2 > 0.0 && f_stat.is_finite() && *f_stat >= 0.0) {
            return Err(SessionError::runtime(198, "esizei: invalid arguments"));
        }
        let store = compute_esize_f(*df1, *df2, *f_stat, level);
        let table = esize_f(&store);
        *session.r_returns_mut() = store;
        session.write_output_line(&table);
        return Ok(());
    }
    let mut unequal = false;
    let mut welch = false;
    let mut all = false;
    let mut cohensd = false;
    let mut hedgesg = false;
    let mut glassd = false;
    let mut pbcorr = false;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "une" | "uneq" | "unequ" | "unequa" | "unequal" => unequal = true,
            "w" | "we" | "wel" | "welc" | "welch" => {
                welch = true;
                unequal = true;
            }
            "all" => all = true,
            "cohensd" | "cohen" => cohensd = true,
            "hedgesg" | "hedges" => hedgesg = true,
            "pbcorr" => pbcorr = true,
            "l" | "le" | "lev" | "leve" | "level" => {}
            other if is_glassdelta_option(other) => glassd = true,
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let level = parse_level(session, opts)?;
    let [n1, m1, sd1, n2, m2, sd2] = nums.as_slice() else {
        return Err(SessionError::syntax(
            "esizei requires 6 numeric arguments: #obs1 #mean1 #sd1 #obs2 #mean2 #sd2, or 3 for an F statistic",
        ));
    };
    if *n1 < 2.0
        || n1.fract() != 0.0
        || *n2 < 2.0
        || n2.fract() != 0.0
        || *sd1 <= 0.0
        || *sd2 <= 0.0
    {
        return Err(SessionError::runtime(198, "esizei: invalid arguments"));
    }
    let store = compute_esize_twosample(
        *n1, *m1, *sd1, *n2, *m2, *sd2, unequal, welch, all, cohensd, hedgesg, glassd, pbcorr,
        level,
    );
    let table = esize_means(&store, &EsizeMeanForm::Immediate);
    *session.r_returns_mut() = store;
    session.write_output_line(&table);
    Ok(())
}

/// Effect-size command: `esize twosample varname [if] [in], by(groupvar) [options]` or
/// `esize unpaired var1 == var2 [if] [in] [, options]`.
pub fn exec_esize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    let split = trimmed
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(trimmed.len());
    let (sub, tail) = trimmed.split_at(split);
    let sub_l = sub.to_ascii_lowercase();
    if !(sub_l == "twosample" || sub_l == "two" || sub_l == "unpaired" || sub_l == "unp") {
        return Err(SessionError::not_implemented(format!("esize {sub}")));
    }
    let (main, opts) = crate::commands::split_options(tail);
    let mut by: Option<String> = None;
    let mut unequal = false;
    let mut welch = false;
    let mut reverse = false;
    let mut all = false;
    let mut cohensd = false;
    let mut hedgesg = false;
    let mut glassd = false;
    let mut pbcorr = false;
    for opt in crate::runtime::ado_loader::split_option_tokens(opts) {
        match opt.name.to_ascii_lowercase().as_str() {
            "by" => by = opt.arg.map(|a| a.trim().to_string()),
            "une" | "uneq" | "unequ" | "unequa" | "unequal" => unequal = true,
            "w" | "we" | "wel" | "welc" | "welch" => {
                welch = true;
                unequal = true;
            }
            "rev" | "reve" | "rever" | "revers" | "reverse" => reverse = true,
            "all" => all = true,
            "cohensd" | "cohen" => cohensd = true,
            "hedgesg" | "hedges" => hedgesg = true,
            "pbcorr" => pbcorr = true,
            "l" | "le" | "lev" | "leve" | "level" => {}
            other if is_glassdelta_option(other) => glassd = true,
            other => {
                return Err(SessionError::option_not_allowed(other));
            }
        }
    }
    let level = parse_level(session, opts)?;
    let (body, if_expr, in_range) = crate::commands::extract_if_in(main)?;
    let mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let unpaired = sub_l.starts_with("unp");
    let mut group_names = ["Group 1".to_string(), "Group 2".to_string()];
    let (a, b) = if unpaired {
        let Some((lhs, rhs)) = body
            .trim()
            .split_once("==")
            .or_else(|| body.trim().split_once('='))
        else {
            return Err(SessionError::syntax("esize unpaired requires var1 == var2"));
        };
        let v1 = crate::runtime::ado_loader::resolve_var_abbrev(session, lhs.trim())?;
        let v2 = crate::runtime::ado_loader::resolve_var_abbrev(session, rhs.trim())?;
        let x1 = numeric_column(session, &v1)?;
        let x2 = numeric_column(session, &v2)?;
        let a: Vec<f64> = x1
            .iter()
            .zip(&mask)
            .filter_map(|(v, &m)| if m { *v } else { None })
            .collect();
        let b: Vec<f64> = x2
            .iter()
            .zip(&mask)
            .filter_map(|(v, &m)| if m { *v } else { None })
            .collect();
        (a, b)
    } else {
        let Some(by_raw) = by else {
            return Err(SessionError::runtime(198, "esize twosample: by() required"));
        };
        let var = crate::runtime::ado_loader::resolve_var_abbrev(session, body.trim())?;
        let by_var = crate::runtime::ado_loader::resolve_var_abbrev(session, &by_raw)?;
        let x = numeric_column(session, &var)?;
        let g_col = session.dataset().variable(&by_var).expect("resolved");
        let keys: Vec<Option<GroupKey>> = (0..session.dataset().n_obs())
            .map(|row| match g_col.data().get(row) {
                Some(StataValue::Numeric(StataNum::Finite(v))) => Some(GroupKey::num(v)),
                Some(StataValue::Str(s)) if !s.is_empty() => Some(GroupKey::Str(s)),
                Some(StataValue::StrBytes(b)) if !b.is_empty() => Some(GroupKey::Str(
                    crate::byte_text::bytes_to_text(&b).into_owned(),
                )),
                Some(StataValue::StrL(l)) if !l.as_bytes().is_empty() => Some(GroupKey::Str(
                    crate::byte_text::bytes_to_text(l.as_bytes()).into_owned(),
                )),
                _ => None,
            })
            .collect();
        let mut groups: Vec<GroupKey> = keys
            .iter()
            .zip(&x)
            .zip(&mask)
            .filter_map(|((k, v), &m)| if m && v.is_some() { k.clone() } else { None })
            .collect();
        groups.sort_by(GroupKey::cmp_sort);
        groups.dedup();
        if groups.len() != 2 {
            return Err(SessionError::runtime(
                420,
                "more or fewer than 2 groups found, only 2 allowed",
            ));
        }
        let pick = |g: &GroupKey| -> Vec<f64> {
            x.iter()
                .zip(&keys)
                .zip(&mask)
                .filter_map(|((v, k), &m)| match (m, v, k) {
                    (true, Some(v), Some(k)) if k == g => Some(*v),
                    _ => None,
                })
                .collect()
        };
        let (first, second) = if reverse {
            (&groups[1], &groups[0])
        } else {
            (&groups[0], &groups[1])
        };
        group_names = [
            first.title(session.dataset(), g_col),
            second.title(session.dataset(), g_col),
        ];
        (pick(first), pick(second))
    };
    if a.len() < 2 || b.len() < 2 {
        return Err(SessionError::runtime(2000, "insufficient observations"));
    }
    let (ma, mb) = (moments(&a), moments(&b));
    let store = compute_esize_twosample(
        ma.n, ma.mean, ma.sd, mb.n, mb.mean, mb.sd, unequal, welch, all, cohensd, hedgesg, glassd,
        pbcorr, level,
    );
    let form = if unpaired {
        EsizeMeanForm::Unpaired
    } else {
        EsizeMeanForm::Groups {
            names: [&group_names[0], &group_names[1]],
        }
    };
    let table = esize_means(&store, &form);
    *session.r_returns_mut() = store;
    session.write_output_line(&table);
    Ok(())
}

// =============================================================================================
// hausman — Hausman specification test
// =============================================================================================

/// Execute `hausman name_consistent [name_efficient] [, constant alleqs skipeqs(...) equations(...)
/// force df(#) sigmamore sigmaless tconsistent(...) tefficient(...)]`.
pub fn exec_hausman(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = crate::commands::split_options(rest);
    let mut names_tok: Vec<&str> = main_raw.split_whitespace().collect();
    if names_tok.is_empty() || names_tok.len() > 2 {
        return Err(SessionError::runtime(
            198,
            "hausman requires 1 or 2 estimation result names",
        ));
    }
    let name_c = names_tok.remove(0).to_string();
    let name_e = names_tok
        .pop()
        .map(str::to_string)
        .unwrap_or_else(|| ".".to_string());

    let mut include_cons = false;
    let mut alleqs = false;
    let mut skipeqs: Vec<String> = Vec::new();
    let mut eq_pairs: Vec<(usize, usize)> = Vec::new();
    let mut force = false;
    let mut sigmamore = false;
    let mut sigmaless = false;
    let mut df_override: Option<f64> = None;
    let mut tconsistent: Option<String> = None;
    let mut tefficient: Option<String> = None;

    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim).unwrap_or("");
        if l.len() >= 4 && "constant".starts_with(&l) {
            include_cons = true;
        } else if l.len() >= 3 && "alleqs".starts_with(&l) {
            alleqs = true;
        } else if l.len() >= 4 && "skipeqs".starts_with(&l) {
            skipeqs = arg.split_whitespace().map(str::to_string).collect();
        } else if l.len() >= 2 && "equations".starts_with(&l) {
            for piece in arg.split([',', ' ']).filter(|s| !s.is_empty()) {
                let (a, b) = piece.split_once(':').ok_or_else(|| {
                    SessionError::runtime(198, format!("invalid equations() spec `{piece}`"))
                })?;
                let ia: usize = a
                    .trim()
                    .parse()
                    .map_err(|_| SessionError::runtime(198, format!("invalid equation `{a}`")))?;
                let ib: usize = b
                    .trim()
                    .parse()
                    .map_err(|_| SessionError::runtime(198, format!("invalid equation `{b}`")))?;
                if ia == 0 || ib == 0 {
                    return Err(SessionError::runtime(
                        198,
                        "equation numbers must be positive",
                    ));
                }
                eq_pairs.push((ia - 1, ib - 1));
            }
        } else if l == "force" {
            force = true;
        } else if l.len() >= 6 && "sigmamore".starts_with(&l) {
            sigmamore = true;
        } else if l.len() >= 6 && "sigmaless".starts_with(&l) {
            sigmaless = true;
        } else if l == "df" {
            let d: f64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("df({arg}) invalid")))?;
            if !(d.is_finite() && d > 0.0) {
                return Err(SessionError::runtime(198, "df() must be positive"));
            }
            df_override = Some(d);
        } else if l.len() >= 4 && "tconsistent".starts_with(&l) {
            tconsistent = Some(arg.to_string());
        } else if l.len() >= 4 && "tefficient".starts_with(&l) {
            tefficient = Some(arg.to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.raw_name));
        }
    }
    if sigmamore && sigmaless {
        return Err(SessionError::runtime(
            198,
            "options sigmamore and sigmaless may not be combined",
        ));
    }

    session.materialize_deferred_esample();
    type HausmanModel = (
        ReturnStore,
        Option<crate::estimation::EstimationResult>,
        Option<Vec<bool>>,
    );
    let fetch_store = |session: &StataSession, nm: &str| -> Result<HausmanModel, SessionError> {
        if nm == "." {
            if session.e_returns().get_macro("cmd").is_none() {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
            Ok((
                session.e_returns().clone(),
                session.active_estimation().cloned(),
                session.e_sample().map(|s| s.to_vec()),
            ))
        } else {
            let slot = session.stored_estimates().get(nm).ok_or_else(|| {
                SessionError::runtime(111, format!("estimation result {nm} not found"))
            })?;
            Ok((
                slot.e_returns.clone(),
                slot.estimation.clone(),
                session.stored_estimate_sample(nm).map(|s| s.to_vec()),
            ))
        }
    };

    let (ec, est_c, smp_c) = fetch_store(session, &name_c)?;
    let (ee, est_e, smp_e) = fetch_store(session, &name_e)?;

    if !force {
        for (nm, st) in [(&name_c, &ec), (&name_e, &ee)] {
            let vce = st.get_macro("vce").unwrap_or("").to_ascii_lowercase();
            let wtype = st.get_macro("wtype").unwrap_or("").to_ascii_lowercase();
            if matches!(vce.as_str(), "robust" | "cluster" | "linearized") || wtype == "pweight" {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "hausman cannot be used with vce({vce}) or p-weighted data ({nm}); specify force to override"
                    ),
                ));
            }
        }
    }

    let bc_mat = ec
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(301, format!("e(b) not found in {name_c}")))?;
    let vc_mat = ec
        .get_matrix("V")
        .ok_or_else(|| SessionError::runtime(301, format!("e(V) not found in {name_c}")))?;
    let be_mat = ee
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(301, format!("e(b) not found in {name_e}")))?;
    let ve_mat = ee
        .get_matrix("V")
        .ok_or_else(|| SessionError::runtime(301, format!("e(V) not found in {name_e}")))?;

    let is_omitted_or_base = |v_mat: &StataMatrix, idx: usize, name: &str| -> bool {
        let diag = cell_value(&v_mat.values[idx * v_mat.cols + idx]);
        if !diag.is_finite() || diag == 0.0 {
            return true;
        }
        name.split('#').any(|c| {
            c.rsplit_once('.').is_some_and(|(ops, _)| {
                let ol = ops.to_ascii_lowercase();
                ol.contains('o')
                    || (ol.ends_with('b') && ol.starts_with(|ch: char| ch.is_ascii_digit()))
            })
        })
    };

    let collect_eqs = |mat: &StataMatrix| -> Vec<String> {
        let mut eqs = Vec::new();
        for (eq, _) in &mat.col_stripes {
            if !eq.starts_with('/') && !eqs.contains(eq) {
                eqs.push(eq.clone());
            }
        }
        eqs
    };
    let eqs_c = collect_eqs(bc_mat);
    let eqs_e = collect_eqs(be_mat);

    let mut matched: Vec<(String, usize, usize)> = Vec::new();
    let match_eq_pair = |eq_c: &str, eq_e: &str, matched: &mut Vec<(String, usize, usize)>| {
        for (ic, (ec_s, nc_s)) in bc_mat.col_stripes.iter().enumerate() {
            if ec_s != eq_c || nc_s.starts_with('/') {
                continue;
            }
            if !include_cons && nc_s == "_cons" {
                continue;
            }
            if is_omitted_or_base(vc_mat, ic, nc_s) {
                continue;
            }
            let canon_c = canon_coef_name(nc_s);
            if let Some(ie) = be_mat
                .col_stripes
                .iter()
                .enumerate()
                .find_map(|(j, (ee_s, ne_s))| {
                    if ee_s != eq_e || ne_s.starts_with('/') {
                        return None;
                    }
                    if !include_cons && ne_s == "_cons" {
                        return None;
                    }
                    if is_omitted_or_base(ve_mat, j, ne_s) {
                        return None;
                    }
                    (canon_coef_name(ne_s) == canon_c).then_some(j)
                })
            {
                let label = if eq_c.is_empty() {
                    nc_s.clone()
                } else {
                    format!("{eq_c}:{nc_s}")
                };
                matched.push((label, ic, ie));
            }
        }
    };

    if !eq_pairs.is_empty() {
        for &(ia, ib) in &eq_pairs {
            let eq_c = eqs_c.get(ia).ok_or_else(|| {
                SessionError::runtime(303, format!("equation #{} not found in {name_c}", ia + 1))
            })?;
            let eq_e = eqs_e.get(ib).ok_or_else(|| {
                SessionError::runtime(303, format!("equation #{} not found in {name_e}", ib + 1))
            })?;
            match_eq_pair(eq_c, eq_e, &mut matched);
        }
    } else if alleqs {
        for eq_c in &eqs_c {
            if skipeqs.iter().any(|s| s == eq_c) {
                continue;
            }
            if eqs_e.contains(eq_c) {
                match_eq_pair(eq_c, eq_c, &mut matched);
            }
        }
    } else if let (Some(eq_c), Some(eq_e)) = (eqs_c.first(), eqs_e.first()) {
        match_eq_pair(eq_c, eq_e, &mut matched);
    }

    if matched.is_empty() {
        return Err(SessionError::runtime(498, "no common coefficients"));
    }

    let get_sigma = |session: &mut StataSession,
                     st: &ReturnStore,
                     est: Option<&crate::estimation::EstimationResult>,
                     smp: Option<&[bool]>|
     -> Option<f64> {
        if let Some(StataScalar::Float(v)) = st.get_scalar("rmse")
            && v.is_finite()
            && *v > 0.0
        {
            return Some(*v);
        }
        let is_xtreg_re =
            st.get_macro("cmd") == Some("xtreg") && st.get_macro("model") == Some("re");
        if is_xtreg_re {
            return est.and_then(|e| compute_xtreg_re_rmse(session, st, e, smp));
        }
        for k in ["sigma_e", "sigma"] {
            if let Some(StataScalar::Float(v)) = st.get_scalar(k)
                && v.is_finite()
                && *v > 0.0
            {
                return Some(*v);
            }
        }
        None
    };
    let mut scale_c = 1.0_f64;
    let mut scale_e = 1.0_f64;
    if sigmamore || sigmaless {
        let sc = get_sigma(session, &ec, est_c.as_ref(), smp_c.as_deref());
        let se = get_sigma(session, &ee, est_e.as_ref(), smp_e.as_deref());
        match (sc, se) {
            (Some(sc), Some(se)) => {
                if sigmamore {
                    scale_c = (se / sc) * (se / sc);
                } else {
                    scale_e = (sc / se) * (sc / se);
                }
            }
            _ => {
                let opt = if sigmamore { "sigmamore" } else { "sigmaless" };
                return Err(SessionError::runtime(
                    198,
                    format!("{opt} may not be specified when e(rmse) or e(sigma) is not available"),
                ));
            }
        }
    }

    let k = matched.len();
    let mut db = vec![0.0_f64; k];
    let mut dv = vec![0.0_f64; k * k];
    let mut bc_sub = vec![0.0_f64; k];
    let mut be_sub = vec![0.0_f64; k];
    for (r, &(_, ic_r, ie_r)) in matched.iter().enumerate() {
        let br = cell_value(&bc_mat.values[ic_r]);
        let er = cell_value(&be_mat.values[ie_r]);
        bc_sub[r] = br;
        be_sub[r] = er;
        db[r] = br - er;
        for (c, &(_, ic_c, ie_c)) in matched.iter().enumerate() {
            let vcr = cell_value(&vc_mat.values[ic_r * vc_mat.cols + ic_c]) * scale_c;
            let ver = cell_value(&ve_mat.values[ie_r * ve_mat.cols + ie_c]) * scale_e;
            dv[r * k + c] = vcr - ver;
        }
    }
    for r in 0..k {
        for c in (r + 1)..k {
            let avg = 0.5 * (dv[r * k + c] + dv[c * k + r]);
            dv[r * k + c] = avg;
            dv[c * k + r] = avg;
        }
    }

    // Moore-Penrose pseudoinverse via symmetric eigendecomposition.
    // Black-box Stata 19.5: drops near-zero directions below `k * 1e-9 * max(|lambda|)`.
    let (evals, evecs) = crate::estimation::ml_common::sym_eigen(&dv, k);
    let max_ev = evals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let tol = (max_ev * (k as f64) * 1e-9).max(1e-30);
    let mut rank = 0usize;
    let mut chi2 = 0.0_f64;
    let mut has_neg_ev = false;
    for (ei, &lam) in evals.iter().enumerate() {
        if lam.abs() <= tol {
            continue;
        }
        if lam < 0.0 {
            has_neg_ev = true;
        }
        rank += 1;
        // Eigenvector `ei` is column `ei` of `evecs` (`evecs[r * k + ei]`).
        let mut proj = 0.0_f64;
        for r in 0..k {
            proj += evecs[r * k + ei] * db[r];
        }
        chi2 += (proj * proj) / lam;
    }
    let df = df_override.unwrap_or(rank as f64);
    let p_val = if chi2 <= 0.0 {
        1.0
    } else if df > 0.0 && chi2.is_finite() {
        chi2tail(df, chi2)
    } else {
        f64::NAN
    };

    if session.output_enabled() {
        let lbl_c = tconsistent.as_deref().unwrap_or(&name_c);
        let lbl_e = tefficient.as_deref().unwrap_or(&name_e);
        session.write_output_line("");
        session.write_output_line("                 ---- Coefficients ----");
        session.write_output_line(
            "             |      (b)          (B)            (b-B)     sqrt(diag(V_b-V_B))",
        );
        session.write_output_line(&format!(
            "             | {:>10}   {:>10}        Difference       Std. err.",
            lbl_c, lbl_e
        ));
        session.write_output_line(
            "-------------+----------------------------------------------------------------",
        );
        for (i, (lbl, _, _)) in matched.iter().enumerate() {
            let ddiag = dv[i * k + i];
            let se_str = if ddiag >= 0.0 {
                format!("{:>14.7}", ddiag.sqrt())
            } else {
                format!("{:>14}", ".")
            };
            session.write_output_line(&format!(
                "{:>12} | {:>10.7}   {:>10.7}       {:>10.7}    {se_str}",
                lbl, bc_sub[i], be_sub[i], db[i]
            ));
        }
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
        session.write_output_line(&format!(
            "    chi2({df:.0}) = (b-B)'[(V_b-V_B)^(-1)](b-B) = {:>8.2}",
            chi2
        ));
        session.write_output_line(&format!("Prob > chi2 = {:>7.4}", p_val));
        if has_neg_ev || rank < k {
            session.write_output_line("(V_b-V_B is not positive definite)");
        }
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("chi2", scalar(chi2));
    r.set_scalar("df", scalar(df));
    r.set_scalar("p", scalar(p_val));
    r.set_scalar("rank", scalar(rank as f64));
    Ok(())
}

/// Cache Stata's exact GLS `e(rmse)` onto active `xtreg, re` estimation results right before
/// `estimates store` so subsequent dataset mutations (`replace`, `drop`, `preserve; clear`) never
/// corrupt `hausman, sigmamore/sigmaless`.
pub fn cache_xtreg_re_rmse_if_missing(session: &mut StataSession) {
    let needs = session.e_returns().get_macro("cmd") == Some("xtreg")
        && session.e_returns().get_macro("model") == Some("re")
        && session.e_returns().get_scalar("rmse").is_none();
    if !needs {
        return;
    }
    session.materialize_deferred_esample();
    let st = session.e_returns().clone();
    let Some(est) = session.active_estimation().cloned() else {
        return;
    };
    let smp = session.e_sample().map(|s| s.to_vec());
    if let Some(rmse) = compute_xtreg_re_rmse(session, &st, &est, smp.as_deref()) {
        session
            .e_returns_mut()
            .set_scalar("rmse", StataScalar::from_f64(rmse));
    }
}

/// Compute Stata's exact GLS `e(rmse)` for a stored `xtreg, re` model when `xtreg, re` omitted
/// `e(rmse)` from its `e()` scalars: `sqrt(sum_i sum_t (r_it - theta_i * rbar_i)^2 / (N - rank))`
/// where `theta_i = 1 - sigma_e / sqrt(T_i * sigma_u^2 + sigma_e^2)`.
fn compute_xtreg_re_rmse(
    session: &mut StataSession,
    st: &ReturnStore,
    est: &crate::estimation::EstimationResult,
    smp: Option<&[bool]>,
) -> Option<f64> {
    if st.get_macro("cmd") != Some("xtreg") || st.get_macro("model") != Some("re") {
        return None;
    }
    let sigma_e = match st.get_scalar("sigma_e") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v >= 0.0 => *v,
        _ => return None,
    };
    let sigma_u = match st.get_scalar("sigma_u") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v >= 0.0 => *v,
        _ => 0.0,
    };
    let ivar = st.get_macro("ivar")?.to_string();
    let depvar = est.depvar.clone();
    let rank = match st.get_scalar("rank") {
        Some(StataScalar::Float(v)) if v.is_finite() && *v >= 0.0 => *v,
        _ => est.design.columns.iter().filter(|c| !c.is_omitted).count() as f64,
    };

    let mut ts_terms: Vec<String> = Vec::new();
    if crate::dataset::ts_ops::is_ts_column_name(&depvar) {
        ts_terms.push(depvar.clone());
    }
    for col in &est.design.columns {
        if col.is_omitted {
            continue;
        }
        for comp in &col.components {
            let vn_opt = match comp {
                crate::estimation::factor::FittedComponent::Continuous { var, .. }
                | crate::estimation::factor::FittedComponent::FactorLevel { var, .. } => {
                    Some(var.as_str())
                }
                crate::estimation::factor::FittedComponent::Constant => None,
            };
            if let Some(vn) = vn_opt
                && crate::dataset::ts_ops::is_ts_column_name(vn)
                && !ts_terms.iter().any(|t| t == vn)
            {
                ts_terms.push(vn.to_string());
            }
        }
    }

    let result: Result<Option<f64>, SessionError> =
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            if !ts_terms.is_empty() {
                crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
            }
            let ds = session.dataset();
            let n_obs = ds.n_obs();
            let mask: &[bool] = match smp {
                Some(s) if s.len() == n_obs => s,
                _ if est.esample.len() == n_obs => &est.esample,
                _ => return Ok(None),
            };
            let Some(pvar) = ds.variable(&ivar) else {
                return Ok(None);
            };
            let Some(yvar) = ds.variable(&depvar) else {
                return Ok(None);
            };
            let mut groups: std::collections::BTreeMap<u64, Vec<f64>> =
                std::collections::BTreeMap::new();
            let mut n_used = 0usize;
            let mut design_rows = est.design.rows(ds);
            for (row, &in_sample) in mask.iter().enumerate() {
                if !in_sample {
                    continue;
                }
                let Some(crate::dataset::StataNum::Finite(yv)) = yvar.data().get_num(row) else {
                    continue;
                };
                let Some(crate::dataset::StataNum::Finite(pv)) = pvar.data().get_num(row) else {
                    continue;
                };
                let Some(xrow) = design_rows.get(row)? else {
                    continue;
                };
                let mut xb = 0.0_f64;
                for (xj, &bj) in xrow.iter().zip(est.b.iter()) {
                    if bj.is_finite() && xj.is_finite() {
                        xb += xj * bj;
                    }
                }
                let pkey = if pv == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    pv.to_bits()
                };
                groups.entry(pkey).or_default().push(yv - xb);
                n_used += 1;
            }
            let denom = n_used as f64 - rank;
            if denom <= 0.0 {
                return Ok(None);
            }
            let se2 = sigma_e * sigma_e;
            let su2 = sigma_u * sigma_u;
            let mut rss = 0.0_f64;
            for res_vec in groups.values() {
                let ti = res_vec.len() as f64;
                let rbar = res_vec.iter().sum::<f64>() / ti;
                let denom_t = ti * su2 + se2;
                let theta = if denom_t > 0.0 {
                    1.0 - sigma_e / denom_t.sqrt()
                } else {
                    0.0
                };
                let shift = theta * rbar;
                for &r in res_vec {
                    let g = r - shift;
                    rss += g * g;
                }
            }
            let rmse = (rss / denom).sqrt();
            Ok((rmse.is_finite() && rmse > 0.0).then_some(rmse))
        });
    result.ok().flatten()
}

// =============================================================================================
// predictnl — Nonlinear predictions and delta-method standard errors / CIs / Wald tests
// =============================================================================================

/// Execute `predictnl [type] newvar = exp [if] [in] [, se(v) variance(v) wald(v) p(v) ci(lo hi)
/// level(#) g(stub) iterate(#) force]`.
pub fn exec_predictnl(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = crate::commands::split_options(rest);
    if session.e_returns().get_matrix("b").is_none()
        || session.e_returns().get_matrix("V").is_none()
    {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }

    let (lhs_raw, rhs_raw) = main_raw
        .split_once('=')
        .ok_or_else(|| SessionError::runtime(198, "predictnl requires `newvar = exp`"))?;
    let lhs_parts: Vec<&str> = lhs_raw.split_whitespace().collect();
    let (storage_ty, newvar) = match lhs_parts.as_slice() {
        [v] => (session.default_numeric_type(), (*v).to_string()),
        [ty, v] => {
            let st = match ty.to_ascii_lowercase().as_str() {
                "byte" => crate::dataset::StataStorageType::Byte,
                "int" => crate::dataset::StataStorageType::Int,
                "long" => crate::dataset::StataStorageType::Long,
                "float" => crate::dataset::StataStorageType::Float,
                "double" => crate::dataset::StataStorageType::Double,
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid storage type `{ty}`"),
                    ));
                }
            };
            (st, (*v).to_string())
        }
        _ => {
            return Err(SessionError::runtime(
                198,
                "predictnl requires `[type] newvar = exp`",
            ));
        }
    };
    if !is_valid_stata_name(&newvar) {
        return Err(SessionError::runtime(
            198,
            format!("invalid name `{newvar}`"),
        ));
    }

    let (exp_str, if_expr, in_range) = crate::commands::extract_if_in(rhs_raw.trim())?;
    if exp_str.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            "predictnl requires an expression after `=`",
        ));
    }

    let mut se_var: Option<String> = None;
    let mut var_var: Option<String> = None;
    let mut wald_var: Option<String> = None;
    let mut p_var: Option<String> = None;
    let mut ci_vars: Option<(String, String)> = None;
    let mut g_stub: Option<String> = None;
    let mut level = crate::runtime::ado_spine::confidence_level(session);

    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim).unwrap_or("");
        if l == "se" {
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "se() requires a variable name"));
            }
            se_var = Some(arg.to_string());
        } else if l.len() >= 3 && "variance".starts_with(&l) {
            if arg.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "variance() requires a variable name",
                ));
            }
            var_var = Some(arg.to_string());
        } else if l.len() >= 4 && "wald".starts_with(&l) {
            if arg.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "wald() requires a variable name",
                ));
            }
            wald_var = Some(arg.to_string());
        } else if l == "p" {
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "p() requires a variable name"));
            }
            p_var = Some(arg.to_string());
        } else if l == "ci" {
            let parts: Vec<&str> = arg.split_whitespace().collect();
            if parts.len() != 2 {
                return Err(SessionError::runtime(
                    198,
                    "ci() requires exactly two variable names",
                ));
            }
            ci_vars = Some((parts[0].to_string(), parts[1].to_string()));
        } else if l == "g" {
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "g() requires a stub name"));
            }
            g_stub = Some(arg.to_string());
        } else if crate::estimation::result::is_level_option(&l) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l == "force" || (l.len() >= 4 && "iterate".starts_with(&l)) {
            // Accepted options.
        } else {
            return Err(SessionError::option_not_allowed(&opt.raw_name));
        }
    }

    let b_orig = session
        .e_returns()
        .get_matrix("b")
        .expect("checked")
        .clone();
    let v_mat = session
        .e_returns()
        .get_matrix("V")
        .expect("checked")
        .clone();
    let p_len = b_orig.cols;
    if v_mat.rows != p_len || v_mat.cols != p_len {
        return Err(SessionError::runtime(503, "e(b) and e(V) not conformable"));
    }

    // Validate all new variable names do not already exist.
    let mut check_names = vec![newvar.clone()];
    if let Some(ref v) = se_var {
        check_names.push(v.clone());
    }
    if let Some(ref v) = var_var {
        check_names.push(v.clone());
    }
    if let Some(ref v) = wald_var {
        check_names.push(v.clone());
    }
    if let Some(ref v) = p_var {
        check_names.push(v.clone());
    }
    if let Some((ref lo, ref hi)) = ci_vars {
        check_names.push(lo.clone());
        check_names.push(hi.clone());
    }
    if let Some(ref stub) = g_stub {
        for j in 1..=p_len {
            check_names.push(format!("{stub}{j}"));
        }
    }
    for vn in &check_names {
        if !is_valid_stata_name(vn) {
            return Err(SessionError::runtime(198, format!("invalid name `{vn}`")));
        }
        if session.dataset().variable(vn).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {vn} already defined"),
            ));
        }
    }

    let mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    let active_rows: Vec<usize> = (0..n_obs).filter(|&r| mask[r]).collect();

    let need_delta = se_var.is_some()
        || var_var.is_some()
        || wald_var.is_some()
        || p_var.is_some()
        || ci_vars.is_some()
        || g_stub.is_some();

    // A coefficient without a variance is not moved.
    let steps: Vec<Option<f64>> = (b_orig.values.iter().enumerate())
        .map(|(j, b)| {
            let (b, v) = (cell_value(b), cell_value(&v_mat.values[j * p_len + j]));
            let moves = v.is_finite() && v > 0.0 && b.is_finite();
            moves.then(|| (1e-6 * b.abs().max(v.sqrt())).max(1e-14))
        })
        .collect();
    let steps = need_delta.then_some(steps.as_slice());
    let values = super::predictnl::evaluate(session, exp_str.trim(), &active_rows, steps)?;
    let base_vals = &values.base;

    let push_col = |session: &mut StataSession,
                    name: &str,
                    ty: crate::dataset::StataStorageType,
                    vals: &[f64]|
     -> Result<(), SessionError> {
        let col = crate::dataset::ColumnData::empty_of_type(ty, n_obs);
        let var = crate::dataset::StataVariable::new(name.to_string(), col);
        session
            .dataset_mut()
            .add_variable(var)
            .map_err(|e| SessionError::runtime(110, e.to_string()))?;
        let ds = session.dataset_mut();
        for (idx, &row) in active_rows.iter().enumerate() {
            let v = vals[idx];
            if v.is_finite() {
                ds.set_cell(name, row, StataValue::Numeric(StataNum::Finite(v)))?;
            }
        }
        Ok(())
    };

    push_col(session, &newvar, storage_ty, base_vals)?;

    if need_delta {
        let v_vals: Vec<f64> = v_mat.values.iter().map(cell_value).collect();
        let z_crit = invnormal_tail((1.0 - level / 100.0) / 2.0);
        let mut var_out = vec![f64::NAN; active_rows.len()];
        let mut se_out = vec![f64::NAN; active_rows.len()];
        let mut wald_out = vec![f64::NAN; active_rows.len()];
        let mut p_out = vec![f64::NAN; active_rows.len()];
        let mut lo_out = vec![f64::NAN; active_rows.len()];
        let mut hi_out = vec![f64::NAN; active_rows.len()];

        let mut gradient: Vec<(usize, f64)> = Vec::new();
        for idx in 0..active_rows.len() {
            let yv = base_vals[idx];
            if !yv.is_finite() {
                continue;
            }
            values.gradient(idx, &mut gradient);
            if gradient.iter().any(|(_, g)| !g.is_finite()) {
                continue;
            }
            let mut quad = 0.0_f64;
            for &(r, gr) in &gradient {
                for &(c, gc) in &gradient {
                    let vij = v_vals[r * p_len + c];
                    if vij.is_finite() {
                        quad += gr * vij * gc;
                    }
                }
            }
            if !quad.is_finite() {
                continue;
            }
            let vr = quad.max(0.0);
            let sr = vr.sqrt();
            var_out[idx] = vr;
            se_out[idx] = sr;
            if vr > 0.0 {
                let w = (yv * yv) / vr;
                wald_out[idx] = w;
                p_out[idx] = chi2tail(1.0, w);
            }
            lo_out[idx] = yv - z_crit * sr;
            hi_out[idx] = yv + z_crit * sr;
        }

        let aux_ty = session.default_numeric_type();
        if let Some(ref vn) = se_var {
            push_col(session, vn, aux_ty, &se_out)?;
        }
        if let Some(ref vn) = var_var {
            push_col(session, vn, aux_ty, &var_out)?;
        }
        if let Some(ref vn) = wald_var {
            push_col(session, vn, aux_ty, &wald_out)?;
        }
        if let Some(ref vn) = p_var {
            push_col(session, vn, aux_ty, &p_out)?;
        }
        if let Some((ref lo, ref hi)) = ci_vars {
            push_col(session, lo, aux_ty, &lo_out)?;
            push_col(session, hi, aux_ty, &hi_out)?;
        }
        if let Some(ref stub) = g_stub {
            for j in 0..p_len {
                let slopes = values.derivatives_by(j);
                push_col(session, &format!("{stub}{}", j + 1), aux_ty, &slopes)?;
            }
        }
        if session.output_enabled() {
            if p_var.is_some() {
                session.write_output_line(
                    "note: p-values are with respect to the chi-squared(1) distribution.",
                );
            }
            if ci_vars.is_some() {
                session.write_output_line(
                    "note: confidence intervals calculated using Z critical values.",
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A look at one cell must not copy the matrix.
    #[test]
    fn matrix_expressions_borrow_named_matrices() {
        let mut session = StataSession::new(std::env::temp_dir());
        let script = "matrix A = (1, 2)\nmatrix b = A\nereturn post b";
        session.run_script(script).unwrap();
        for text in ["A", "(A)", "e(b)"] {
            let val = eval_scalar_matrix_arg(&session, text, "trace").unwrap();
            assert!(matches!(val, MVal::Matrix(Cow::Borrowed(_))), "{text}");
        }
    }

    /// The inverse has the bits of a loop over one cell after the other, also without symmetry.
    #[test]
    fn an_inverse_by_rows_has_the_bits_of_one_by_cells() {
        for n in 1..24 {
            let cell = |i: usize, j: usize| match i.abs_diff(j) {
                0 if i == 3 => 0.0,
                0 => 40.0 + (i as f64).sqrt(),
                _ => {
                    ((i * j + i + j) as f64 * 0.7).sin()
                        + if n % 2 == 0 { 1e-9 * i as f64 } else { 0.0 }
                }
            };
            let a: Vec<f64> = (0..n * n).map(|k| cell(k / n, k % n)).collect();
            let mut m = a.clone();
            let mut swept = vec![false; n];
            for k in 0..n {
                let d = m[k * n + k];
                swept[k] = a[k * n + k] != 0.0 && d.abs() > 1e-13 * a[k * n + k].abs();
                if !swept[k] {
                    continue;
                }
                let before = m.clone();
                for (at, cell) in m.iter_mut().enumerate() {
                    let (i, j) = (at / n, at % n);
                    *cell = match (i == k, j == k) {
                        (true, true) => -1.0 / d,
                        (false, false) => *cell - before[i * n + k] * before[k * n + j] / d,
                        _ => *cell / d,
                    };
                }
            }
            let expected = (0..n * n).map(|at| match swept[at / n] && swept[at % n] {
                true => (-m[at]).to_bits(),
                false => 0,
            });
            let found = invsym_vals(&a, n);
            assert!(expected.eq(found.iter().map(|v| v.to_bits())), "{n}");
        }
    }

    /// `rows` behind `a`, once appended and once with the whole matrix built again.
    #[test]
    fn appended_rows_are_those_of_a_new_matrix() {
        let start = "clear all
            set obs 5
            set seed 7
            generate x = _n
            scalar two = 2
            matrix b = (7, 8 \\ 9, .a)
            matrix rownames b = q:one two
            matrix colnames b = u v
            matrix a = b[1, 1...]";
        let after = |assignment: &str| {
            let mut session = StataSession::new(std::env::temp_dir());
            session.run_script(start).unwrap();
            let code = matrix_assign(&mut session, assignment).map_err(|e| e.rc());
            session.run_script("matrix last = (runiform(), 1)").unwrap();
            let matrix = |name: &str| session.matrix(name).cloned();
            (code, matrix("a"), matrix("last"))
        };
        for rows in [
            "(1, 2)",
            "1, two",
            "b",
            "b, b",
            "b[2, 1...]",
            "a",
            "(b \\ 1, runiform())",
            "J(2, 2, .)",
            "J(0, 0, .)",
            "nullmat(b)",
            "nullmat(nosuch)",
            "nosuch",
            "\"text\"",
            "5",
            "(1, 2) .. 3",
            "(1, 2) 3",
            "-",
            "",
            "b \\ b",
            "b \\ (1, runiform(), 2)",
        ] {
            for (open, close) in [
                ("", ""),
                ("(", ")"),
                ("((", "))"),
                ("(", ")'"),
                ("(", ") * 2"),
            ] {
                // A part of a matrix is no short form, so it takes the way of all other expressions.
                let whole = after(&format!("a = {open}a[1..., 1...] \\ {rows}{close}"));
                for left in ["a", "nullmat(a)", " nullmat( a )"] {
                    let short = after(&format!("a = {open}{left} \\ {rows}{close}"));
                    assert_eq!(short, whole, "{open}{left} {rows}{close}");
                }
            }
        }
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script(start).unwrap();
        for (text, appends) in [
            ("nullmat(a) \\ (1, 2)", true),
            ("((a \\ 1, 2))", true),
            ("a \\ b \\ b", false),
            ("(a \\ b)'", false),
            ("(a) \\ b", false),
            ("b \\ a", false),
            ("a, b", false),
        ] {
            let rows = rows_to_append(&session, "a", text).unwrap();
            assert_eq!(rows.is_some(), appends, "{text}");
        }
    }

    #[test]
    fn canon_names_drop_markers() {
        assert_eq!(canon_coef_name("1b.g"), "1.g");
        assert_eq!(canon_coef_name("o.x"), "x");
        assert_eq!(canon_coef_name("2.g#c.x"), "2.g#c.x");
        assert_eq!(canon_coef_name("1bn.g"), "1.g");
        assert_eq!(canon_coef_name("2vs1bn.tri"), "2vs1.tri");
        assert_eq!(canon_coef_name("2vs1bno.tri"), "2vs1.tri");
        assert_eq!(
            canon_coef_name("0vs0bn.two#2vs1bn.tri"),
            "0vs0.two#2vs1.tri"
        );
        assert_eq!(canon_coef_name("2vs1.tri#0vs0.two"), "0vs0.two#2vs1.tri");
        assert!(coef_has_base_mismatch("2vs1b.tri", "2vs1bn.tri"));
        assert!(!coef_has_base_mismatch("2vs1.tri", "2vs1bn.tri"));
        assert!(!coef_has_base_mismatch("2vs1bn.tri", "2vs1.tri"));
        assert!(coef_has_omit_mark("2vs1bno.tri"));
        assert!(!coef_has_omit_mark("2vs1bn.tri"));
        assert_eq!(
            split_factor_stripe_piece("2vs1bn.tri"),
            Some(("2vs1", "bn", "tri"))
        );
    }

    #[test]
    fn invsym_inverts_spd_and_zeroes_singular() {
        let inv = invsym_vals(&[4.0, 2.0, 2.0, 3.0], 2);
        let expected = invert_general(&[4.0, 2.0, 2.0, 3.0], 2).unwrap();
        for (a, b) in inv.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12);
        }
        let sing = invsym_vals(&[1.0, 0.0, 0.0, 0.0], 2);
        assert_eq!(sing, vec![1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn linear_tokens_distinguish_numbers_and_factor_terms() {
        let toks = ltokenize("2.g - 1.g + 2*x1 + 0.5").unwrap();
        assert_eq!(toks[0], LTok::Coef(None, "2.g".into(), false));
        assert_eq!(toks[2], LTok::Coef(None, "1.g".into(), false));
        assert_eq!(toks[4], LTok::Num(2.0));
        assert_eq!(toks[8], LTok::Num(0.5));
    }

    fn num(s: Option<&StataScalar>) -> f64 {
        match s {
            Some(StataScalar::Float(v)) => *v,
            _ => f64::NAN,
        }
    }

    fn eye(k: usize) -> Vec<f64> {
        (0..k * k)
            .map(|i| f64::from(u8::from(i % (k + 1) == 0)))
            .collect()
    }

    /// `(df, wald, dropped)` of restrictions `rows` (each `(R_i, r_i)`) given `b` and `V`.
    fn wald_of(rows: &[(Vec<f64>, f64)], b: &[f64], v: &[f64]) -> (usize, f64, Vec<usize>) {
        let k = b.len();
        let m = restriction_covariance(rows, v, k);
        let q = rows.len();
        let rb: Vec<f64> = rows
            .iter()
            .map(|(row, r)| row.iter().zip(b).map(|(a, x)| a * x).sum::<f64>() - r)
            .collect();
        let (kept, dropped) = select_wald_restrictions(&m, q);
        let w = if kept.is_empty() {
            f64::NAN
        } else {
            normalized_wald(&m, q, &kept, &rb)
        };
        (kept.len(), w, dropped)
    }

    fn session_with(script: &str) -> StataSession {
        let dir = std::env::temp_dir();
        let mut session = StataSession::new(&dir);
        session.set_output_enabled(false);
        crate::runtime::execute_source(&mut session, "postest_unit", script, None)
            .unwrap_or_else(|e| panic!("script failed: {e:?}"));
        session
    }

    const POST_ABC: &str = "program define postv, eclass\n    args n1 n2 vexp\n    matrix b = (0.5, -0.3, 1)\n    matrix colnames b = `n1' `n2' _cons\n    matrix V = `vexp'\n    matrix colnames V = `n1' `n2' _cons\n    matrix rownames V = `n1' `n2' _cons\n    ereturn post b V\n    ereturn local cmd \"postv\"\nend\n";

    #[test]
    fn wald_rank_and_statistic_are_invariant_to_restriction_scale() {
        let b = [0.5, -0.3, 1.0];
        let v = eye(3);
        let base = wald_of(
            &[(vec![1.0, 0.0, 0.0], 0.0), (vec![0.0, 1.0, 0.0], 0.0)],
            &b,
            &v,
        );
        assert_eq!(base.0, 2);
        assert!((base.1 - 0.34).abs() < 1e-12);
        for (s1, s2) in [(1.0, 1e-7), (1e-7, 1e-7), (1e7, 1e-7), (1e-9, 1.0)] {
            let scaled = wald_of(
                &[(vec![s1, 0.0, 0.0], 0.0), (vec![0.0, s2, 0.0], 0.0)],
                &b,
                &v,
            );
            assert_eq!(scaled.0, 2, "scale ({s1}, {s2}) must keep df = 2");
            assert!(scaled.2.is_empty());
            assert!(
                (scaled.1 - base.1).abs() <= 1e-12 * base.1,
                "scale ({s1}, {s2}): {} vs {}",
                scaled.1,
                base.1
            );
        }
    }

    #[test]
    fn collinear_and_zero_variance_restrictions_drop_like_stata() {
        let b = [0.5, -0.3, 1.0];
        let v = eye(3);
        // Exact duplicate (scaled): one restriction survives.
        let (df, w, dropped) = wald_of(
            &[(vec![1.0, 0.0, 0.0], 0.0), (vec![2.0, 0.0, 0.0], 0.0)],
            &b,
            &v,
        );
        assert_eq!((df, dropped.as_slice()), (1, &[0][..]));
        assert!((w - 0.25).abs() < 1e-12);
        // x1 + x2, x1, x2: the third restriction is implied by the first two.
        let rows = [
            (vec![1.0, 1.0, 0.0], 0.0),
            (vec![1.0, 0.0, 0.0], 0.0),
            (vec![0.0, 1.0, 0.0], 0.1),
        ];
        assert_eq!(wald_of(&rows, &b, &v).2, vec![2]);
        // Two duplicate pairs: dropped indices are reported ascending (Stata: 2 and 4).
        let rows = [
            (vec![2.0, 0.0, 0.0], 0.0),
            (vec![1.0, 0.0, 0.0], 0.0),
            (vec![0.0, 3.0, 0.0], 0.0),
            (vec![0.0, 1.0, 1e-6], 0.0),
        ];
        assert_eq!(wald_of(&rows, &b, &v).2, vec![1, 3]);
        // Near-collinear: sin^2 of the angle vs the kept restriction against 1e-9.
        let near = |c: f64| {
            wald_of(
                &[(vec![1.0, 0.0, 0.0], 0.0), (vec![1.0, c, 0.0], 0.0)],
                &b,
                &v,
            )
        };
        assert_eq!(near(3.15e-5).0, 1);
        assert_eq!(near(3.17e-5).0, 2);
        // Variance below 1e-19 carries no information: df = 0 and a missing statistic.
        let v_tiny = [1e-20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (df, w, dropped) = wald_of(&[(vec![1.0, 0.0, 0.0], 0.0)], &b, &v_tiny);
        assert_eq!((df, dropped), (0, vec![0]));
        assert!(w.is_nan());
        // A zero restriction row (`x1 = x1`) is dropped.
        assert_eq!(wald_of(&[(vec![0.0, 0.0, 0.0], 0.0)], &b, &v).0, 0);
    }

    #[test]
    fn restriction_covariance_and_lincom_skip_zero_weight_terms() {
        let mut v = eye(3);
        v[1] = f64::NAN; // V[x1, x2]
        v[3] = f64::NAN; // V[x2, x1]
        let m = restriction_covariance(&[(vec![0.0, 1.0, 0.0], 0.0)], &v, 3);
        assert_eq!(m, vec![1.0]);
        assert_eq!(lincom_se(&[0.0, 1.0, 1.0], &v), 2.0_f64.sqrt());
        assert!(lincom_se(&[1.0, 1.0, 0.0], &v).is_nan());
    }

    /// The elimination of [`select_wald_restrictions`] with one pass over the matrix per pivot.
    fn select_one_by_one(m: &[f64], q: usize) -> (Vec<usize>, Vec<usize>) {
        let mut s = m.to_vec();
        let mut undecided: Vec<usize> = (0..q).collect();
        let (mut kept, mut dropped) = (Vec::new(), Vec::new());
        while !undecided.is_empty() {
            let mut best = 0;
            for pos in 1..undecided.len() {
                let (cand, cur) = (undecided[pos] * (q + 1), undecided[best] * (q + 1));
                if s[cand] > s[cur] || s[cur].is_nan() {
                    best = pos;
                }
            }
            let j = undecided.remove(best);
            let (orig, sjj) = (m[j * (q + 1)], s[j * (q + 1)]);
            if orig < WALD_ZERO_VARIANCE
                || !sjj.is_finite()
                || orig.is_nan()
                || sjj < WALD_DEPENDENCE_TOL * orig
            {
                dropped.push(j);
                continue;
            }
            kept.push(j);
            for &a in &undecided {
                let f = s[a * q + j] / sjj;
                for &c in &undecided {
                    s[a * q + c] -= f * s[j * q + c];
                }
            }
        }
        kept.sort_unstable();
        dropped.sort_unstable();
        (kept, dropped)
    }

    /// [`invert_general`] with one pass over the matrix and the identity beside it per pivot.
    fn invert_one_by_one(vals: &[f64], n: usize) -> Option<Vec<f64>> {
        let (mut a, mut inv) = (vals.to_vec(), eye(n));
        let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
        for col in 0..n {
            let pivot = (col..n).max_by(|&x, &y| {
                let (x, y) = (a[x * n + col].abs(), a[y * n + col].abs());
                x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)
            })?;
            let p = a[pivot * n + col];
            if p.abs() <= 1e-14 * scale {
                return None;
            }
            for j in 0..n {
                a.swap(pivot * n + j, col * n + j);
                inv.swap(pivot * n + j, col * n + j);
                a[col * n + j] /= p;
                inv[col * n + j] /= p;
            }
            for r in (0..n).filter(|&r| r != col) {
                let f = a[r * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        a[r * n + j] -= f * a[col * n + j];
                        inv[r * n + j] -= f * inv[col * n + j];
                    }
                }
            }
        }
        Some(inv)
    }

    #[test]
    fn pivots_in_blocks_keep_every_bit_and_every_choice() {
        let bits = |v: Option<Vec<f64>>| {
            let bit = |x: f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
            v.map(|v| v.into_iter().map(bit).collect::<Vec<_>>())
        };
        let block = PIVOT_BLOCK;
        let (mut dropped, mut singular) = (0, 0);
        for n in [1, 2, 3, 7, block - 1, block, block + 1, 2 * block, 80] {
            let noise = |i: usize, j: usize| {
                (43758.5 * (12.9898 * i as f64 + 78.233 * j as f64).sin()).fract()
            };
            // Factor levels of two sizes with equal covariances, each tested three times.
            let levels = |i: usize, j: usize| {
                0.05 + f64::from(i / 3 == j / 3) * 0.3 / (4 + i / 3 % 2) as f64
            };
            // Fewer independent columns than restrictions, and a restriction without variance.
            let dependent = |i: usize, j: usize| {
                let products = (0..=n * 2 / 3).map(|t| noise(t, i) * noise(t, j));
                f64::from(i != 1 && j != 1) * products.sum::<f64>()
            };
            // Not symmetric, with zeros: rows are exchanged and some factors are 0.
            let general = |i: usize, j: usize| match ((i + 2 * j) % 5, j % 7) {
                (0, _) => 0.0,
                (_, 1) => -1e3 * noise(i, j),
                _ => noise(i, j),
            };
            // An inverse with zeros of both signs.
            let sparse = |i: usize, j: usize| match (i + j + 1 == n, i % 9) {
                (true, _) => -2.0 - noise(i, j),
                (_, 4) => noise(i, j),
                _ => 0.0,
            };
            let matrix = |cell: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                (0..n * n).map(|at| cell(at / n, at % n)).collect()
            };
            let mut matrices = vec![
                matrix(&levels),
                matrix(&dependent),
                matrix(&general),
                matrix(&sparse),
            ];
            for damage in [f64::NAN, f64::INFINITY, 1e300, -0.0] {
                for mut m in [matrix(&dependent), matrix(&general), matrix(&sparse)] {
                    m[n * n / 3] = damage;
                    matrices.push(m);
                }
            }
            for (shape, m) in matrices.iter().enumerate() {
                let chosen = select_wald_restrictions(m, n);
                assert_eq!(chosen, select_one_by_one(m, n), "shape {shape}, n = {n}");
                let inverse = bits(invert_general(m, n));
                assert_eq!(
                    inverse,
                    bits(invert_one_by_one(m, n)),
                    "shape {shape}, n = {n}"
                );
                dropped += chosen.1.len();
                singular += usize::from(inverse.is_none());
            }
        }
        assert!(dropped > 0 && singular > 0);
    }

    #[test]
    fn lincom_se_is_missing_for_invalid_variance_and_clamps_only_roundoff() {
        // Negative diagonal.
        let v = [-1.0, 0.0, 0.0, 1.0];
        assert!(lincom_se(&[1.0, 0.0], &v).is_nan());
        assert_eq!(lincom_se(&[0.0, 1.0], &v), 1.0);
        // Indefinite: a'Va = 1 + 1 - 2*1.5 < 0.
        let v = [1.0, -1.5, -1.5, 1.0];
        assert!(lincom_se(&[1.0, 1.0], &v).is_nan());
        // Exact zero and roundoff-level negatives give se = 0.
        let v = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(lincom_se(&[1.0, -1.0], &v), 0.0);
        let v = [1.0, 1.0 + 1e-15, 1.0 + 1e-15, 1.0];
        assert_eq!(lincom_se(&[1.0, -1.0], &v), 0.0);
        // A materially negative value is not clamped.
        let v = [1.0, 1.0 + 1e-9, 1.0 + 1e-9, 1.0];
        assert!(lincom_se(&[1.0, -1.0], &v).is_nan());
        // NaN in a loaded cell.
        assert!(lincom_se(&[1.0], &[f64::NAN]).is_nan());
    }

    #[test]
    fn distribution_helpers_are_total_on_missing_and_invalid_inputs() {
        // statrs panics on these (e.g. `StudentsT::sf(NaN)`); the helpers return missing.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(ttail(15.0, bad).is_nan());
            assert!(t_cdf(15.0, bad).is_nan());
            assert!(invttail(15.0, bad).is_nan());
            assert!(normal_tail(bad).is_nan());
            assert!(invnormal_tail(bad).is_nan());
            assert!(ftail(1.0, 15.0, bad).is_nan());
            assert!(chi2tail(1.0, bad).is_nan());
            assert!(ttail(bad, 1.0).is_nan());
            assert!(ftail(bad, 15.0, 1.0).is_nan());
            assert!(chi2tail(bad, 1.0).is_nan());
        }
        for df in [0.0, -1.0] {
            assert!(ttail(df, 1.0).is_nan());
            assert!(invttail(df, 0.025).is_nan());
            assert!(ftail(df, 15.0, 1.0).is_nan());
            assert!(ftail(1.0, df, 1.0).is_nan());
            assert!(chi2tail(df, 1.0).is_nan());
        }
        for p in [0.0, 1.0, -0.5, 1.5] {
            assert!(invttail(15.0, p).is_nan());
            assert!(invnormal_tail(p).is_nan());
        }
        assert!((invnormal_tail(0.025) - 1.959_963_984_540_054).abs() < 1e-12);
        assert!((2.0 * ttail(15.0, 0.3) - 0.768_294_534_535_552_1).abs() < 1e-12);
    }

    #[test]
    fn lincom_inference_never_evaluates_distributions_without_a_positive_se() {
        for df in [Some(15.0), None] {
            for se in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
                let (stat, p, lb, ub) = lincom_inference(0.5, se, df, 0.025);
                assert!(stat.is_nan() && p.is_nan() && lb.is_nan() && ub.is_nan());
            }
        }
        let (t, p, lb, ub) = lincom_inference(-0.3, 1.0, Some(15.0), 0.025);
        assert_eq!(t, -0.3);
        assert!((p - 0.768_294_534_535_552_1).abs() < 1e-12);
        assert!((lb + 2.431_449_545_559_773_6).abs() < 1e-12);
        assert!((ub - 1.831_449_545_559_773_7).abs() < 1e-12);
    }

    #[test]
    fn lincom_with_negative_variance_and_finite_df_r_is_rc_0_with_missing_inference() {
        // `e(df_r) = 15` with a negative posted variance panicked inside
        // the Student-t CDF; Stata returns `_rc = 0` with missing se/t/p/lb/ub and r(df) = 15.
        let post = "program define postd, eclass\n    args dof\n    matrix b = (0.5, -0.3, 1)\n    matrix colnames b = x1 x2 _cons\n    matrix V = (-1, 0, 0 \\ 0, 1, 0 \\ 0, 0, 1)\n    matrix colnames V = x1 x2 _cons\n    matrix rownames V = x1 x2 _cons\n    if \"`dof'\" != \"\" {\n        ereturn post b V, dof(`dof')\n    }\n    else {\n        ereturn post b V\n    }\nend\n";
        for (dof, stat) in [("15", "t"), ("", "z")] {
            let session = session_with(&format!("{post}postd {dof}\nlincom x1\n"));
            let r = session.r_returns();
            assert_eq!(num(r.get_scalar("estimate")), 0.5);
            for key in ["se", stat, "p", "lb", "ub"] {
                assert!(num(r.get_scalar(key)).is_nan(), "{dof:?} r({key})");
            }
            if dof.is_empty() {
                assert!(r.get_scalar("df").is_none());
            } else {
                assert_eq!(num(r.get_scalar("df")), 15.0);
            }
            // `test x1` drops the zero-information restriction: df = 0, F/chi2 and p missing.
            let session = session_with(&format!("{post}postd {dof}\ntest x1\n"));
            let r = session.r_returns();
            assert_eq!(num(r.get_scalar("df")), 0.0);
            assert!(num(r.get_scalar("p")).is_nan());
        }
    }

    #[test]
    fn se_reference_is_missing_for_negative_or_invalid_diagonal_variance() {
        // Stata's `_se[]` is missing for any negative V[i,i] (even
        // -1e-20) and exactly 0 for V[i,i] == 0.
        let session = session_with(&format!(
            "{POST_ABC}postv x1 x2 \"(-1, 0, 0 \\ 0, 4, 0 \\ 0, 0, 0)\"\n"
        ));
        assert!(coef_ref(&session, None, "x1", true).unwrap().is_nan());
        assert_eq!(coef_ref(&session, None, "x2", true).unwrap(), 2.0);
        assert_eq!(coef_ref(&session, None, "_cons", true).unwrap(), 0.0);
        let session = session_with(&format!(
            "{POST_ABC}postv x1 x2 \"(-1e-20, 0, 0 \\ 0, 1, 0 \\ 0, 0, 1)\"\nscalar s1 = _se[x1]\nscalar s2 = `=_se[x1]'\nlocal m = _se[x1]\nscalar s3 = `m'\n"
        ));
        assert!(coef_ref(&session, None, "x1", true).unwrap().is_nan());
        for name in ["s1", "s2", "s3"] {
            assert!(num(session.scalar(name)).is_nan(), "{name}");
        }
    }

    #[test]
    fn quotes_inside_a_bracketed_name_are_not_dropped() {
        // Stata reads `x` in `_b["x"z]` and `_b["x""z"]`; a refusal is fine, reading `xz` is not.
        for name in [
            "\"x\"z",
            "\"x\"\"z\"",
            "x\"z\"",
            "\" x \"",
            "\"\"",
            "`\"\"x\"\"'",
        ] {
            assert_eq!(quoted_coef_name(None, name), None, "{name}");
            assert_eq!(quoted_coef_name(Some(name), "x"), None, "{name}");
            let error = without_name_quotes(&format!("[{name}]x"), false).unwrap_err();
            assert_eq!(error.rc(), 303, "{name}");
            let kept = format!("_b[{name}] = 0");
            assert_eq!(without_name_quotes(&kept, true).unwrap(), kept);
        }
        // Stata reads another name than the text without the quotes: `x` in `[y]"x"2`, the first
        // coefficient of the equation in `test [y]"x"`.
        for text in [
            "[y]\"x\"2",
            "[y]\"x\"z",
            "[y]\"x\"#c.z",
            "[y]\"x+z\"",
            "[y]\"_b\"[x]",
        ] {
            assert!(without_name_quotes(text, false).is_err(), "{text}");
        }
        for text in [
            "[y]\"x\"",
            "z [y] \"x\"",
            "`\"\"x\"\"'",
            "\"x\" 2",
            "_b[\"x\"]",
            "x\"z\"",
            "[y]:\"x\"",
        ] {
            assert!(without_name_quotes(text, true).is_err(), "{text}");
        }
        // Stata reads each group on its own, so `[y]"z"` in one without `=` is another name.
        for text in [
            "(x = 0) ([y]\"z\")",
            "([y]\"z\") (x = 0)",
            "([y]\"z\" == 0) ([\"y2\"]`\"w\"')",
            "([y2]\"w\" = 0) (x)",
            "(_b[\"x\"] = 0) (_b[\"z\"])",
            "(x = 0) \"(z = 0)\"",
        ] {
            let error = without_name_quotes(text, true).unwrap_err();
            assert_eq!(error.rc(), 198, "{text}");
        }
        let groups = "(x = 0) ([y]z)";
        assert_eq!(without_name_quotes(groups, true).unwrap(), groups);
        for (text, clean) in [
            ("[y]\"x\" = [\"y2\"]\"x\"", "[y]x = [y2]x"),
            ("[y]: \"x\" z", "[y]: x  z"),
        ] {
            assert_eq!(without_name_quotes(text, true).unwrap(), clean);
        }
        // `_` looks in all equations in Stata, `find_coef_in_stripes` does not.
        let stripes =
            [("eq1", "x"), ("", "x")].map(|(eq, name)| (eq.to_string(), name.to_string()));
        let opts = CoefLookupOpts {
            default_first_eq_only: true,
            allow_abbrev: true,
            strict_omit: true,
        };
        for (name, at) in [
            ("\"eq1:x\"", Some(0)),
            ("\"_:x\"", None),
            ("\"#2:x\"", None),
        ] {
            let (eq, name) = name.split_once(':').expect("an equation");
            assert_eq!(find_coef_in_stripes(&stripes, Some(eq), name, opts), at);
        }
        for (eq, name) in [("\"y", "x\""), ("\"y\"", "x"), ("y", "\"x\"")] {
            let clean = Some((Some("y".to_string()), "x".to_string()));
            assert_eq!(quoted_coef_name(Some(eq), name), clean);
        }
    }

    #[test]
    fn exponent_literals_tokenize_as_numbers() {
        let toks = ltokenize("1e-7*x1 + 3.2E+5*x2 - 2e3*_cons").unwrap();
        assert_eq!(toks[0], LTok::Num(1e-7));
        assert_eq!(toks[2], LTok::Coef(None, "x1".into(), false));
        assert_eq!(toks[4], LTok::Num(3.2e5));
        assert_eq!(toks[8], LTok::Num(2e3));
        // A factor-level term is not a mantissa.
        let toks = ltokenize("2.g - 1").unwrap();
        assert_eq!(toks[0], LTok::Coef(None, "2.g".into(), false));
        assert!(!is_mantissa_with_exponent_marker("1.ge"));
        assert!(is_mantissa_with_exponent_marker("3.25e"));
    }

    #[test]
    fn ttest_group_keys_are_exact_and_sorted() {
        assert_eq!(GroupKey::num(-0.0), GroupKey::num(0.0));
        assert_ne!(GroupKey::num(0.0), GroupKey::num(0.000_001));
        let mut keys = vec![GroupKey::num(1e-6), GroupKey::num(-2.0), GroupKey::num(0.0)];
        keys.sort_by(GroupKey::cmp_sort);
        assert_eq!(
            keys,
            vec![GroupKey::num(-2.0), GroupKey::num(0.0), GroupKey::num(1e-6)]
        );
    }

    #[test]
    fn ttest_by_reverse_swaps_groups_before_signed_statistics() {
        let script = "set obs 10\ngen double g = cond(_n <= 4, 0, 0.000001)\ngen double a = _n * 1.5 + (g > 0)\nttest a, by(g)\nscalar t0 = r(t)\nscalar n0 = r(N_1)\nscalar pl0 = r(p_l)\nttest a, by(g) reverse\n";
        let s = session_with(script);
        let r = s.r_returns();
        assert_eq!(num(s.scalar("n0")), 4.0);
        assert_eq!(num(r.get_scalar("N_1")), 6.0);
        assert!((num(r.get_scalar("t")) + num(s.scalar("t0"))).abs() < 1e-12);
        assert!((num(r.get_scalar("p_u")) - num(s.scalar("pl0"))).abs() < 1e-12);
    }

    #[test]
    fn lincom_and_test_without_v_are_rc_321_and_se_is_rc_111() {
        let script = "program define postb, eclass\n    matrix b = (0.5, -0.3)\n    matrix colnames b = x1 x2\n    ereturn post b\nend\npostb\ncapture lincom x1\nscalar rc1 = _rc\ncapture test x1\nscalar rc2 = _rc\ncapture scalar s = _se[x1]\nscalar rc3 = _rc\n";
        let s = session_with(script);
        assert_eq!(num(s.scalar("rc1")), 321.0);
        assert_eq!(num(s.scalar("rc2")), 321.0);
        assert_eq!(num(s.scalar("rc3")), 111.0);
    }

    #[test]
    fn ereturn_post_rejects_missing_v_and_keeps_previous_results() {
        let script = format!(
            "{POST_ABC}postv x1 x2 \"I(3)\"\ncapture postv z1 z2 \"(1, ., 0 \\ ., 1, 0 \\ 0, 0, 1)\"\nscalar rc = _rc\n"
        );
        let s = session_with(&script);
        assert_eq!(num(s.scalar("rc")), 504.0);
        let b = s.e_returns().get_matrix("b").expect("previous e(b) kept");
        assert_eq!(b.col_stripes[0].1, "x1");
    }

    #[test]
    fn test_accumulate_is_bound_to_estimation_generation_and_stripes() {
        let script = format!(
            "{POST_ABC}postv a1 a2 \"I(3)\"\ntest a1\npostv b1 b2 \"I(3)\"\ntest b2, accumulate\nscalar d1 = r(df)\ntest b1\nestimates store m\ntest b2, accumulate\nscalar d2 = r(df)\npostv b1 b2 \"I(3)\"\ntest b2, accumulate\nscalar d3 = r(df)\n"
        );
        let s = session_with(&script);
        // Same k, different names: fresh start.
        assert_eq!(num(s.scalar("d1")), 1.0);
        // `estimates store` keeps the constraints.
        assert_eq!(num(s.scalar("d2")), 2.0);
        // Re-posting identical results is a new estimation: fresh start.
        assert_eq!(num(s.scalar("d3")), 1.0);
        let tc = s.test_constraints().expect("constraints recorded");
        assert_eq!(tc.generation, s.estimation_generation());
        assert_eq!(tc.colnames, vec![":b1", ":b2", ":_cons"]);
        assert_eq!(tc.rows.len(), 1);
    }

    /// `testparm` splits terms by character, so a
    /// multi-byte letter no longer panics, and names of any script work end to end.
    #[test]
    fn testparm_splits_multibyte_names_by_character() {
        assert_eq!(split_top_level("i.région#i.h", "#"), ["i.région", "i.h"]);
        assert_eq!(split_top_level("région##g#é", "##"), ["région", "g#é"]);
        assert_eq!(split_top_level("é##ü#ö", "#"), ["é##ü", "ö"]);
        assert_eq!(split_top_level("ib(#2).é#h", "#"), ["ib(#2).é", "h"]);
        assert!(crate::commands::is_valid_stata_name_syntax("région"));
        assert!(crate::commands::is_valid_stata_name_syntax(&"é".repeat(32)));
        assert!(!crate::commands::is_valid_stata_name_syntax(
            &"é".repeat(33)
        ));
        assert!(!crate::commands::is_valid_stata_name_syntax("1région"));
        let s = session_with(
            "set obs 30\ngen g = mod(_n,3)\ngen y = g + sin(_n)\nquietly regress y i.g\n\
             capture testparm i.région\nscalar rc1 = _rc\ngen région = mod(_n,3)\n\
             quietly regress y i.région\ncapture testparm i.région\nscalar rc2 = _rc\n\
             scalar df2 = r(df)\ncapture testparm 1.région 2.région\nscalar df3 = r(df)\n\
             capture testparm r?gion\nscalar rc4 = _rc\n",
        );
        assert_eq!(num(s.scalar("rc1")), 111.0);
        assert_eq!(num(s.scalar("rc2")), 0.0);
        assert_eq!(num(s.scalar("df2")), 2.0);
        assert_eq!(num(s.scalar("df3")), 2.0);
        // `r?gion` names the factor `région` as a continuous variable: nothing to test.
        assert_eq!(num(s.scalar("rc4")), 111.0);
    }

    /// Explicit levels beside base operators merge by
    /// black-box Stata 19.5's rules (see `merge_testparm_terms`).
    #[test]
    fn testparm_merges_explicit_levels_beside_bases_like_stata() {
        let s = session_with(
            "set obs 120\ngen g = mod(_n,4)\ngen h = mod(_n,3)\n\
             gen y = g + sin(_n) + 0.3*h + cos(3*_n)\nquietly regress y i.g##i.h\n\
             testparm ib(last).g 1.g\nscalar df1 = r(df)\ntestparm ib(2).g 1.g\n\
             scalar df2 = r(df)\ntestparm i.g#i.h ib(2).g 1.g\nscalar df3 = r(df)\n\
             testparm i.g##i.h 1.g\nscalar df4 = r(df)\ntestparm i.g#i.h 1.g 1.h\n\
             scalar df5 = r(df)\ntestparm ib(2).g 2.g\nscalar df6 = r(df)\n\
             testparm i.g#i.h 1.g#i.h\nscalar df7 = r(df)\ntestparm 2b.g 1.g\n\
             scalar df8 = r(df)\ncapture testparm ib(last).g ib(2).g\nscalar rc9 = _rc\n\
             capture testparm ib(2).g 2b.g b(2).g\nscalar rc10 = _rc\n",
        );
        for (name, want) in [
            ("df1", 1.0),
            ("df2", 2.0),
            ("df3", 7.0),
            ("df4", 5.0),
            ("df5", 8.0),
            ("df6", 3.0),
            ("df7", 2.0),
            ("df8", 2.0),
            ("rc9", 198.0),
            ("rc10", 0.0),
        ] {
            assert_eq!(num(s.scalar(name)), want, "{name}");
        }
    }

    /// Review #4 (black-box Stata 19.5 degrees of freedom).
    #[test]
    fn testparm_merges_interaction_listings_like_stata() {
        let cases = [
            ("1.g#1.h 1.g#i.h", 1.0),
            ("1.g#i.h 1.g#1.h", 1.0),
            ("1.g#1.h i.g#2.h", 1.0),
            ("1.g#1.h 2.g#2.h i.g#i.h", 2.0),
            ("1.g#i.h 2.g#i.h", 4.0),
            ("i.g#2.h 1.g#i.h 3.g#1.h", 1.0),
            ("1.g 1.g#i.h i.g#1.h", 1.0),
            ("1.g#ib(2).h 2.g#1.h", 2.0),
            ("1.g#ib(2).h", 2.0),
            ("o1.g#1.h 1.g#i.h", 1.0),
            ("1.g ib(2).g#1.h", 5.0),
            ("ib(2).g#1.h 1.g", 4.0),
            ("2.g ib(2).g#1.h", 6.0),
        ];
        let mut script = String::from(
            "set obs 120\ngen g = mod(_n,4)\ngen h = mod(_n,3)\n\
             gen y = g + sin(_n) + 0.3*h + cos(3*_n)\nquietly regress y i.g##i.h\n\
             capture testparm 1.g#i.h i.g#1.h\nscalar rc0 = _rc\n",
        );
        for (i, (spec, _)) in cases.iter().enumerate() {
            script.push_str(&format!("testparm {spec}\nscalar df{i} = r(df)\n"));
        }
        let s = session_with(&script);
        assert_eq!(num(s.scalar("rc0")), 111.0, "1.g#i.h i.g#1.h");
        for (i, (spec, want)) in cases.iter().enumerate() {
            assert_eq!(num(s.scalar(&format!("df{i}"))), *want, "{spec}");
        }
    }

    #[test]
    fn noncentral_t_cdf_and_inv_match_reference_across_regimes() {
        use statrs::distribution::{ContinuousCDF, Normal};
        use statrs::function::beta::beta_reg;
        use statrs::function::gamma::ln_gamma;

        fn reference_cdf(df: f64, ncp: f64, t: f64) -> f64 {
            if t < 0.0 {
                return 1.0 - reference_cdf(df, -ncp, -t);
            }
            let norm = Normal::new(0.0, 1.0).unwrap();
            if t == 0.0 {
                return norm.cdf(-ncp);
            }
            let half_df = 0.5 * df;
            let x = (t * t) / (t * t + df);
            let lambda = 0.5 * ncp * ncp;
            let sign = if ncp >= 0.0 { 1.0 } else { -1.0 };
            let j0 = lambda.floor().max(0.0) as i64;
            let term = |j: i64| -> (f64, f64) {
                let jf = j as f64;
                let p_j = if lambda == 0.0 {
                    if j == 0 { 1.0 } else { 0.0 }
                } else {
                    (-lambda + jf * lambda.ln() - ln_gamma(jf + 1.0)).exp()
                };
                let (q_j, q_part) = if ncp == 0.0 {
                    (0.0, 0.0)
                } else {
                    let q_j = (-lambda + (jf + 0.5) * lambda.ln() - ln_gamma(jf + 1.5)).exp();
                    (q_j, sign * q_j * beta_reg(jf + 1.0, half_df, x))
                };
                (p_j * beta_reg(jf + 0.5, half_df, x) + q_part, p_j + q_j)
            };
            let (mut sum, _) = term(j0);
            for step in 1..=2000 {
                let mut added = 0.0;
                let mut w_rem = 0.0;
                if j0 + step <= 1_000_000 {
                    let (t_up, w_up) = term(j0 + step);
                    added += t_up;
                    w_rem += w_up;
                }
                if j0 - step >= 0 {
                    let (t_dn, w_dn) = term(j0 - step);
                    added += t_dn;
                    w_rem += w_dn;
                }
                sum += added;
                if step > 10 && w_rem <= 1e-17 && added.abs() <= 1e-15 * sum.abs().max(1.0) {
                    break;
                }
            }
            (norm.cdf(-ncp) + 0.5 * sum).clamp(0.0, 1.0)
        }

        for &df in &[0.5, 1.0, 2.0, 5.0, 25.0, 250.0, 10_000.0, 1_000_000.0] {
            // `statrs::beta_reg` itself loses ~1e-11 precision at `df = 1e6` due to
            // `ln_gamma(a + b) - ln_gamma(b)`; exact 50-digit check below verifies `df = 1e6` to `1e-12`.
            let tol = if df >= 1_000_000.0 { 1e-10 } else { 1e-12 };
            for &ncp in &[-40.0, -12.0, -3.5, -0.5, 0.0, 0.5, 3.5, 12.0, 40.0] {
                for &t in &[-30.0, -5.0, -0.25, 0.0, 0.25, 2.0, 10.0, 45.0] {
                    let got = noncentral_t_cdf(df, ncp, t);
                    let want = reference_cdf(df, ncp, t);
                    assert!(
                        (got - want).abs() <= tol,
                        "cdf mismatch df={df} ncp={ncp} t={t}: got={got} want={want}"
                    );
                }
            }
        }

        // Regression: tail mass far below Poisson mode `j0 = 72` & 50-digit exact `df = 1e6` truth
        assert!((noncentral_t_cdf(250.0, 12.0, 5.0) - 4.163_543_743_017_082e-12).abs() < 1e-16);
        assert!((noncentral_t_cdf(250.0, -12.0, -5.0) - 0.999_999_999_995_836_4).abs() < 1e-15);
        assert!(
            (noncentral_t_cdf(1_000_000.0, -3.5, -5.0) - 0.066_808_577_390_715_75).abs() < 1e-12
        );

        // Extreme underflow regime (`ln_g < -680`) and large `|ncp|` crossover (`lambda > 5e7`)
        assert!(noncentral_t_cdf(10_000.0, 200.0, 200.0) > 0.45);
        assert!(noncentral_t_cdf(10_000.0, 200.0, 200.0) < 0.55);
        // Small-df + huge-ncp (`ncp = 10_001`): inverse-chi2 limit matches `P(chi2(10) >= 10)`
        let small_df_hi_ncp = noncentral_t_cdf(10.0, 10_001.0, 10_001.0);
        let chi2_tail_10 = statrs::function::gamma::gamma_ur(5.0, 5.0);
        assert!(
            (small_df_hi_ncp - chi2_tail_10).abs() < 1e-5,
            "small-df huge-ncp: got={small_df_hi_ncp} chi2_tail={chi2_tail_10}"
        );
        // Large-df + huge-ncp (`df = 1e6`, `ncp = 20_000`)
        let big_df_hi_ncp = noncentral_t_cdf(1e6, 20_000.0, 20_000.0);
        assert!(big_df_hi_ncp > 0.49 && big_df_hi_ncp < 0.51);
        assert!((noncentral_t_cdf(10.0, 1.0, 1e160) - 1.0).abs() == 0.0);
        assert!(noncentral_t_cdf(0.0, 1.0, 1.0).is_nan());
        assert!(noncentral_t_cdf(10.0, f64::NAN, 1.0).is_nan());
        assert!(inv_noncentral_t_ncp(10.0, 1.0, 0.0).is_nan());
        assert!(inv_noncentral_t_ncp(10.0, 1.0, 1.0).is_nan());

        // Inversion round-trips across small/large df, negative/zero/large t, and tail probabilities
        for &df in &[1.0, 3.0, 20.0, 500.0, 50_000.0] {
            for &t in &[-25.0, -3.0, 0.0, 1.5, 15.0, 40.0] {
                for &p in &[0.005, 0.025, 0.5, 0.975, 0.995] {
                    let ncp = inv_noncentral_t_ncp(df, t, p);
                    let back = noncentral_t_cdf(df, ncp, t);
                    assert!(
                        (back - p).abs() <= 1e-11,
                        "inv roundtrip df={df} t={t} p={p}: ncp={ncp} back={back}"
                    );
                }
            }
        }
    }
}
