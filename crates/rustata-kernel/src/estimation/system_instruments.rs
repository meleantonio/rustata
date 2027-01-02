//! The instruments of `reg3`: which of their columns count, and regressions on these. Other commands
//! choose their regressors in the same way.

use std::collections::HashMap;

use rustata_mata::projections::{SIDE, step, step_each};

use crate::estimation::ml_common::{cross, cross_vec, invert_sym, mat_vec, sym_invsym_pivoted};
use crate::estimation::ordered_products::FEW_COLS;
use crate::estimation::timeseries::has_clear_shares;

/// The sum of squares up to which a column counts as zero.
const NOTHING: f64 = 1e-24;
/// The share of its sum of squares up to which a column is taken for a sum of those before.
const SPANNED: f64 = 1e-12;

/// Which columns count.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    /// See [`NOTHING`].
    pub(crate) nothing: f64,
    /// See [`SPANNED`]. Far below the shares that [`has_clear_shares`] proves.
    pub(crate) spanned: f64,
    /// A column with a larger sum of squares does not count.
    pub(crate) largest: f64,
}

/// Of `reg3`.
const INSTRUMENTS: Limits = Limits {
    nothing: NOTHING,
    spanned: SPANNED,
    largest: f64::INFINITY,
};

impl Limits {
    fn holds(self, whole: f64) -> bool {
        whole > self.nothing && whole <= self.largest
    }

    /// Whether a column with the sum of squares `whole` counts if the ones before leave `rest` of it.
    fn leaves(self, rest: f64, whole: f64) -> bool {
        rest > self.spanned * whole && rest <= self.largest
    }
}

/// The columns that are no sums of earlier ones. The weights `w` must not be negative.
pub(crate) fn independent_columns(columns: &[&[f64]], w: &[f64], limits: Limits) -> Vec<usize> {
    // So few take less time one after the other than a look at their products.
    if columns.len() < FEW_COLS {
        let alone: Vec<usize> = (0..columns.len()).collect();
        return not_spanned_within(columns, &alone, w, limits);
    }
    let (n, firsts) = (w.len(), first_of_each(columns));
    let is_new = |&j: &usize| firsts[j] == j && limits.holds(square(columns[j], w));
    let kept: Vec<usize> = (0..columns.len()).filter(is_new).collect();
    // Of more columns than rows some are always sums of others.
    if kept.len() <= n {
        let (k, rows) = (kept.len(), by_rows(columns, &kept, n));
        if has_clear_shares(&cross(&rows, &rows, w, n, k, k), k, n + 1) {
            return kept;
        }
    }
    not_spanned_within(columns, &firsts, w, limits)
}

/// The columns that are no sums of earlier ones.
pub(crate) struct Instruments<'a> {
    w: &'a [f64],
    count: usize,
    /// Row by row.
    rows: Vec<f64>,
    /// The inverse of the cross products.
    inverse: Vec<f64>,
}

impl<'a> Instruments<'a> {
    /// The weights `w` must not be negative.
    pub(crate) fn of(columns: &[&[f64]], w: &'a [f64]) -> Self {
        let n = w.len();
        let products = |kept: &[usize]| {
            let rows = by_rows(columns, kept, n);
            let cross = cross(&rows, &rows, w, n, kept.len(), kept.len());
            (rows, cross)
        };
        // Equations with the same regressors name them again, and a copy never counts.
        let firsts = first_of_each(columns);
        let is_new = |&j: &usize| firsts[j] == j && square(columns[j], w) > NOTHING;
        let mut kept: Vec<usize> = (0..columns.len()).filter(is_new).collect();
        // Of more columns than rows some are always sums of others.
        let tried = (kept.len() <= n).then(|| products(&kept));
        let (rows, cross) = match tried {
            // The shares that this proves are so far above the limit that no rounding of the screen
            // gets there. The weights add one rounding to each product.
            Some((rows, cross)) if has_clear_shares(&cross, kept.len(), n + 1) => (rows, cross),
            tried => {
                // The screen needs as much memory for its directions as the rows.
                let tried = tried.map(|(_, cross)| cross);
                let screened = not_spanned(columns, &firsts, w);
                match tried {
                    Some(cross) if screened == kept => (by_rows(columns, &kept, n), cross),
                    _ => {
                        kept = screened;
                        products(&kept)
                    }
                }
            }
        };
        let count = kept.len();
        let inverse =
            invert_sym(&cross, count).unwrap_or_else(|| sym_invsym_pivoted(&cross, count).0);
        Self {
            w,
            count,
            rows,
            inverse,
        }
    }

    /// The fitted values of the regression of `v` on the instruments.
    pub(crate) fn fitted(&self, v: &[f64]) -> Vec<f64> {
        let (n, p) = (v.len(), self.count);
        let products = cross_vec(&self.rows, v, self.w, n, p);
        let b = mat_vec(&self.inverse, &products, p);
        let row = |i: usize| self.rows[i * p..(i + 1) * p].iter();
        (0..n)
            .map(|i| row(i).zip(&b).fold(0.0, |sum, (z, b)| sum + z * b))
            .collect()
    }
}

fn by_rows(columns: &[&[f64]], kept: &[usize], n: usize) -> Vec<f64> {
    let mut rows = Vec::with_capacity(n * kept.len());
    (0..n).for_each(|i| rows.extend(kept.iter().map(|&j| columns[j][i])));
    rows
}

fn square(v: &[f64], w: &[f64]) -> f64 {
    w.iter().zip(v).map(|(w, v)| w * v * v).sum()
}

/// For each column the first one with the same numbers.
fn first_of_each(columns: &[&[f64]]) -> Vec<usize> {
    const ODD: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |key: u64, x: &f64| (key.rotate_left(5) ^ x.to_bits()).wrapping_mul(ODD);
    let mut known: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut first = |(j, column): (usize, &&[f64])| {
        let alike = known.entry(column.iter().fold(0, mix)).or_default();
        if let Some(&first) = alike.iter().find(|&&i| columns[i] == *column) {
            return first;
        }
        alike.push(j);
        j
    };
    columns.iter().enumerate().map(&mut first).collect()
}

/// [`not_spanned_within`] the limits of `reg3`.
fn not_spanned(columns: &[&[f64]], firsts: &[usize], w: &[f64]) -> Vec<usize> {
    not_spanned_within(columns, firsts, w, INSTRUMENTS)
}

/// The columns that are no sums of earlier ones, by one pass of Gram-Schmidt with the weights `w`.
/// `firsts` is [`first_of_each`].
///
/// [`SIDE`] columns at a time go through the directions so far. Each of them takes the same steps as
/// alone, so that it is kept or not for the same number.
fn not_spanned_within(
    columns: &[&[f64]],
    firsts: &[usize],
    w: &[f64],
    limits: Limits,
) -> Vec<usize> {
    let has_weights = w.iter().any(|w| *w != 1.0);
    let mut buffer = Vec::new();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
    let mut side_by_side: Vec<[f64; SIDE]> = Vec::new();
    let mut at = 0;
    while at < columns.len() {
        let mut group = Vec::with_capacity(SIDE);
        while at < columns.len() && group.len() < SIDE {
            let whole = square(columns[at], w);
            // A copy of a kept column leaves nothing but rounding.
            if limits.holds(whole) && kept.binary_search(&firsts[at]).is_err() {
                group.push((at, whole));
            }
            at += 1;
        }
        // One or two columns take less time one after the other.
        let before = if group.len() > 2 { basis.len() } else { 0 };
        if before > 0 {
            side_by_side.clear();
            side_by_side.resize(w.len(), [0.0; SIDE]);
            for (lane, &(j, _)) in group.iter().enumerate() {
                let cells = side_by_side.iter_mut().zip(columns[j]);
                cells.for_each(|(cells, x)| cells[lane] = *x);
            }
            let mut last = None;
            for q in &basis {
                let next = weighted(q, w, has_weights, &mut buffer);
                let c = step_each(
                    &mut side_by_side,
                    last.as_ref().map(|(c, q)| (c, *q)),
                    Some(next),
                );
                last = Some((c, &q[..]));
            }
            step_each(&mut side_by_side, last.as_ref().map(|(c, q)| (c, *q)), None);
        }
        for (lane, &(j, whole)) in group.iter().enumerate() {
            let mut v: Vec<f64> = match before {
                0 => columns[j].to_vec(),
                _ => side_by_side.iter().map(|cells| cells[lane]).collect(),
            };
            let mut last = None;
            for q in &basis[before..] {
                let next = weighted(q, w, has_weights, &mut buffer);
                last = Some((step(&mut v, last, Some(next)), &q[..]));
            }
            step(&mut v, last, None);
            let rest = square(&v, w);
            if limits.leaves(rest, whole) {
                let scale = 1.0 / rest.sqrt();
                v.iter_mut().for_each(|v| *v *= scale);
                basis.push(v);
                kept.push(j);
            }
        }
    }
    kept
}

/// `q` times the weights.
fn weighted<'a>(q: &'a [f64], w: &[f64], has_weights: bool, buffer: &'a mut Vec<f64>) -> &'a [f64] {
    if !has_weights {
        return q;
    }
    buffer.clear();
    buffer.extend(w.iter().zip(q).map(|(w, q)| w * q));
    buffer
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The screen one column after the other, with plain loops.
    fn plain_screen(columns: &[&[f64]], w: &[f64], [nothing, spanned]: [f64; 2]) -> Vec<usize> {
        let n = w.len();
        let (mut kept, mut basis) = (Vec::new(), Vec::<Vec<f64>>::new());
        for (j, column) in columns.iter().enumerate() {
            let whole: f64 = (0..n).map(|i| w[i] * column[i] * column[i]).sum();
            if whole <= nothing {
                continue;
            }
            let mut v = column.to_vec();
            for q in &basis {
                let c: f64 = (0..n).map(|i| w[i] * q[i] * v[i]).sum();
                (0..n).for_each(|i| v[i] -= c * q[i]);
            }
            let rest: f64 = (0..n).map(|i| w[i] * v[i] * v[i]).sum();
            if rest > spanned * whole {
                let scale = 1.0 / rest.sqrt();
                v.iter_mut().for_each(|v| *v *= scale);
                basis.push(v);
                kept.push(j);
            }
        }
        kept
    }

    #[test]
    fn instruments_are_those_of_the_plain_screen() {
        let mut state = 88_172_645_463_325_252_u64;
        let mut draw = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % below
        };
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (mut n_proven, mut n_copies, mut n_close) = (0, 0, [0, 0]);
        for round in 0..600 {
            let (n, k) = (2 + draw(70) as usize, 1 + draw(40) as usize);
            let w: Vec<f64> = match draw(3) {
                0 => (0..n).map(|_| (1 + draw(900)) as f64 / 300.0).collect(),
                _ => vec![1.0; n],
            };
            // Sums of two columns with noise around the limit, in some rounds only.
            let has_sums = draw(2) == 0;
            let mut columns: Vec<Vec<f64>> = Vec::new();
            let mut close = Vec::new();
            for j in 0..k {
                let mut other = || draw(j.max(1) as u64) as usize;
                let (a, b) = (other(), other());
                let column = match draw(10) {
                    0 | 1 if j > 0 => columns[a].clone(),
                    2 => vec![1.0; n],
                    3 if has_sums => vec![0.0; n],
                    4 | 5 if has_sums && j > 0 => {
                        close.push(j);
                        let noise = [0.0, 3e-7, 1e-6, 3e-6][draw(4) as usize];
                        let cell = |i: usize| columns[a][i] - 2.0 * columns[b][i];
                        (0..n)
                            .map(|i| cell(i) * (1.0 + noise * draw(100) as f64 / 50.0))
                            .collect()
                    }
                    6 | 7 => (0..n).map(|_| f64::from(draw(5) == 0)).collect(),
                    _ => (0..n).map(|_| draw(2_000) as f64 - 900.0).collect(),
                };
                columns.push(column);
            }
            let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let kept = plain_screen(&columns, &w, [1e-24, 1e-12]);
            let firsts = first_of_each(&columns);
            assert_eq!(not_spanned(&columns, &firsts, &w), kept, "round {round}");

            let found = Instruments::of(&columns, &w);
            let rows = by_rows(&columns, &kept, n);
            assert_eq!(found.count, kept.len(), "round {round}");
            assert_eq!(bits(&found.rows), bits(&rows), "round {round}");
            let products = cross(&rows, &rows, &w, n, kept.len(), kept.len());
            n_proven += usize::from(has_clear_shares(&products, kept.len(), n + 1));
            n_copies += usize::from((0..k).any(|j| firsts[j] != j));
            for j in close {
                n_close[usize::from(kept.contains(&j))] += 1;
            }
        }
        // Both ways are in use, and the limit decides about sums.
        assert!(n_proven > 100 && n_proven < 500, "{n_proven}");
        assert!(n_copies > 100, "{n_copies}");
        assert!(n_close[0] > 100 && n_close[1] > 100, "{n_close:?}");
    }

    #[test]
    fn columns_within_other_limits_are_those_of_the_plain_screen() {
        let limits = Limits {
            nothing: 0.0,
            spanned: 1e-9,
            largest: f64::MAX,
        };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) % below
        };
        // Proven, with more columns than rows, and sums near the limit that are kept or not.
        let (mut n_proven, mut n_wide, mut n_close) = (0, 0, [0, 0]);
        for round in 0..600 {
            let (n, k) = (2 + draw(70) as usize, 1 + draw(40) as usize);
            let w = vec![1.0; n];
            let level: Vec<u64> = (0..n).map(|_| draw(1 + k as u64)).collect();
            // A last column that is a sum of two others with noise around the limit, in some rounds.
            let noise = [0.0, 1e-5, 3e-5, 1e-4, 1.0][draw(5) as usize];
            let mut columns: Vec<Vec<f64>> = (0..k as u64)
                .map(|j| match draw(6) {
                    0 => (0..n).map(|_| draw(2_000) as f64 - 900.0).collect(),
                    1 => vec![[0.0, 1.0, 1e-160, f64::MAX][draw(4) as usize]; n],
                    _ => level.iter().map(|&l| f64::from(l == j)).collect(),
                })
                .collect();
            let (a, b) = (draw(k as u64) as usize, draw(k as u64) as usize);
            let mut cell = |i: usize| {
                (columns[a][i] - 2.0 * columns[b][i]) * (1.0 + noise * draw(100) as f64 / 50.0)
            };
            let last = (0..n).map(&mut cell).collect();
            columns.push(last);
            let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            // Columns whose sum of squares is no number do not count.
            let finite: Vec<usize> = (0..=k)
                .filter(|&j| square(columns[j], &w).is_finite())
                .collect();
            let usable: Vec<&[f64]> = finite.iter().map(|&j| columns[j]).collect();
            let kept: Vec<usize> = plain_screen(&usable, &w, [0.0, 1e-9])
                .into_iter()
                .map(|j| finite[j])
                .collect();
            let found = independent_columns(&columns, &w, limits);
            assert_eq!(found, kept, "round {round}");

            let rows = by_rows(&columns, &kept, n);
            let products = cross(&rows, &rows, &w, n, kept.len(), kept.len());
            n_proven += usize::from(has_clear_shares(&products, kept.len(), n + 1));
            n_wide += usize::from(k > n);
            n_close[usize::from(kept.contains(&k))] += 1;
        }
        assert!(n_proven > 100 && n_wide > 50, "{n_proven} {n_wide}");
        assert!(n_close[0] > 100 && n_close[1] > 100, "{n_close:?}");
    }
}
