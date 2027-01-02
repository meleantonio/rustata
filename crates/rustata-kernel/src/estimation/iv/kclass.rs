//! The k-class estimators of `ivreg2` and `ivreghdfe`: `liml`, `fuller(#)` and `kclass(#)`, with the
//! variance of `coviv`.
//!
//! With `M` the projection off the instruments, `b` solves `(X'X - k X'MX) b = X'y - k X'My`. LIML
//! takes for `k` the smallest ratio `e'e / e'Me` over all `b`, and `fuller(a)` subtracts
//! `a / (N - L)` from it. The formulas are those of the textbooks (Davidson and MacKinnon 1993,
//! chapter 18), and live runs show which of them each stored result follows.

use std::collections::BTreeMap;

use fixreg_core::api::Psd;
use fixreg_core::hac::Kernel;
use fixreg_core::session::ClusterDim;
use statrs::distribution::{ChiSquared, ContinuousCDF};

use super::moment_sums::{ClusterSets, Table, robust_moments, weighted};
use super::{
    CivCtx, CivVce, SecondStep, SecondStepFit, civ_col_norm, civ_gmm_resid, civ_gram,
    civ_partial_basis, civ_quad, civ_residualize, civ_xty, dense_chol, dense_mul, dense_transpose,
    dense_tri_lower_inv, f64_cell, float_scalar, ranktest_lag_pairs, repair_psd_matrix, set_sc,
    stata_invsym, stata_invsym_scaled, sym_eigen_desc,
};
use crate::commands::ParsedOption;
use crate::estimation::timeseries::SeriesKey;
use crate::session::{SessionError, StataMatrix, StataScalar};

/// The options as typed.
#[derive(Default)]
pub(super) struct KClassOptions {
    liml: bool,
    coviv: bool,
    fuller: Option<f64>,
    kclass: Option<f64>,
}

impl KClassOptions {
    /// Keep `option` if it is one of these.
    pub(super) fn take(&mut self, option: &ParsedOption) -> Result<bool, SessionError> {
        let name = option.raw_name.as_str();
        let once = |before: bool| match before {
            true => Err(SessionError::syntax(format!(
                "option {name} may not be specified more than once"
            ))),
            false => Ok(()),
        };
        match name {
            "liml" | "coviv" => {
                if option.arg.is_some() {
                    return Err(SessionError::syntax(format!("option {name}() not allowed")));
                }
                let flag = match name {
                    "liml" => &mut self.liml,
                    _ => &mut self.coviv,
                };
                once(*flag)?;
                *flag = true;
            }
            "fuller" => {
                once(self.fuller.is_some())?;
                self.fuller = Some(number(name, option.arg.as_deref())?);
            }
            _ if !name.is_empty() && "kclass".starts_with(name) => {
                once(self.kclass.is_some())?;
                self.kclass = Some(number(name, option.arg.as_deref())?);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The estimator, or `None` for 2SLS and for `gmm2s` alone. In both options a zero is the
    /// same as no option, and a negative `fuller()` is plain LIML.
    pub(super) fn estimator(&self, gmm2s: bool) -> Result<Option<KClass>, SessionError> {
        let fuller = self.fuller.filter(|&value| value != 0.0);
        let kclass = self.kclass.filter(|&value| value != 0.0);
        if kclass.is_some_and(f64::is_nan) {
            return Err(SessionError::runtime(504, "matrix has missing values"));
        }
        if fuller.is_some_and(f64::is_nan) {
            let text = "fuller() requires a number";
            return Err(SessionError::runtime(3351, text));
        }
        if self.liml && gmm2s {
            let text = "options liml and gmm2s may not be combined";
            return Err(SessionError::runtime(198, text));
        }
        if self.liml && fuller.is_some_and(|value| value < 0.0) {
            return Err(SessionError::runtime(198, "invalid fuller()"));
        }
        if kclass.is_some_and(|value| value < 0.0) {
            return Err(SessionError::runtime(3200, "kclass() must not be negative"));
        }
        let rule = match (self.liml || fuller.is_some(), kclass) {
            (true, Some(_)) if fuller.is_some_and(|value| value > 0.0) => {
                let text = "options fuller() and kclass() may not be combined";
                return Err(SessionError::runtime(3200, text));
            }
            (true, Some(_)) => {
                let text = "options liml and kclass() together are not implemented";
                return Err(SessionError::not_implemented(text));
            }
            (true, None) => Rule::Liml(fuller.filter(|&value| value > 0.0)),
            (false, Some(k)) => Rule::Fixed(k),
            (false, None) => return Ok(None),
        };
        Ok(Some(KClass {
            rule,
            coviv: self.coviv,
        }))
    }
}

/// The number of an option, which is one literal and not an expression. `.` is NaN.
fn number(name: &str, arg: Option<&str>) -> Result<f64, SessionError> {
    let text = arg.map_or("", str::trim);
    if text == "." {
        return Ok(f64::NAN);
    }
    let digits = text.bytes().all(|c| b"0123456789+-.eE".contains(&c));
    (text.parse().ok())
        .filter(|value: &f64| digits && value.is_finite())
        .ok_or_else(|| SessionError::syntax(format!("option {name}() incorrectly specified")))
}

#[derive(Clone, Copy)]
enum Rule {
    /// LIML, with the number of `fuller()`.
    Liml(Option<f64>),
    Fixed(f64),
}

pub(super) struct KClass {
    rule: Rule,
    coviv: bool,
}

/// `k`, and the root of LIML that it comes from.
struct Root {
    k: f64,
    lambda: Option<f64>,
}

/// Columns as orthonormal ones times a triangular matrix. Sums of products of the columns themselves
/// lose too many digits for a year next to its square.
struct Basis {
    q: Vec<Vec<f64>>,
    /// The inverse of the triangular matrix.
    back: Vec<f64>,
}

impl Basis {
    /// `None` if a column depends on those before it.
    fn new(cols: &[&[f64]], w: &[f64]) -> Option<Self> {
        let (q, n) = (civ_partial_basis(cols, w), cols.len());
        (q.len() == n).then(|| {
            let lower = dense_tri_lower_inv(&civ_gram(cols, &refs(&q), w), n);
            let back = dense_transpose(&lower, n, n);
            Self { q, back }
        })
    }

    /// The variance of the coefficients of the columns, from the one of the basis.
    fn variance(&self, v: &[f64]) -> Vec<f64> {
        let n = self.q.len();
        let half = dense_mul(&self.back, n, n, v, n);
        let back = dense_transpose(&self.back, n, n);
        symmetric(dense_mul(&half, n, n, &back, n), n)
    }
}

fn refs(cols: &[Vec<f64>]) -> Vec<&[f64]> {
    cols.iter().map(Vec::as_slice).collect()
}

/// A k-class estimate.
struct Normal {
    b: Vec<f64>,
    /// The inverse of `X'X - k X'MX` for the basis of the regressors.
    inverse: Vec<f64>,
}

impl KClass {
    /// The option as the texts of errors name it.
    pub(super) const fn option(&self) -> &'static str {
        match self.rule {
            Rule::Liml(None) => "liml",
            Rule::Liml(Some(_)) => "fuller()",
            Rule::Fixed(_) => "kclass()",
        }
    }

    pub(super) const fn title(&self) -> &'static str {
        match self.rule {
            Rule::Liml(_) => "LIML estimation",
            Rule::Fixed(_) => "k-class estimation",
        }
    }

    /// The estimator of the larger model of `endog()`: LIML stays, without `fuller()`, and a given
    /// `k` does not.
    pub(super) fn of_endog_test(&self) -> Option<Self> {
        matches!(self.rule, Rule::Liml(_)).then_some(Self {
            rule: Rule::Liml(None),
            coviv: false,
        })
    }

    fn root(
        &self,
        y: &[f64],
        (endogenous, exogenous): (&[&[f64]], &[&[f64]]),
        n_z: usize,
        basis: &[Vec<f64>],
        w: &[f64],
    ) -> Result<Root, SessionError> {
        let fuller = match self.rule {
            Rule::Fixed(k) => return Ok(Root { k, lambda: None }),
            Rule::Liml(fuller) => fuller.unwrap_or(0.0),
        };
        let free = w.iter().sum::<f64>() - n_z as f64;
        // A model with as many instruments as regressors has the root 1, whatever the data.
        let lambda = match endogenous.len() + exogenous.len() == n_z {
            true => 1.0,
            false => liml_root(y, endogenous, exogenous, basis, w)
                .ok_or_else(|| SessionError::runtime(504, "matrix has missing values"))?,
        };
        if fuller > free {
            let text = "fuller() is larger than the observations without the instruments";
            return Err(SessionError::runtime(3351, text));
        }
        Ok(Root {
            k: lambda - fuller / free.max(f64::MIN_POSITIVE),
            lambda: Some(lambda),
        })
    }

    /// The residuals of the estimator, for the tests of `endog()` and `orthog()`.
    pub(super) fn residuals(
        &self,
        ctx: &CivCtx<'_>,
        x: &[&[f64]],
        z: &[&[f64]],
    ) -> Option<Vec<f64>> {
        let basis = civ_partial_basis(z, ctx.w);
        // A tested regressor of `endog()` is among the instruments.
        let (exogenous, endogenous): (Vec<&[f64]>, Vec<_>) = x.iter().partition(|x| z.contains(x));
        let sides = (&endogenous[..], &exogenous[..]);
        let root = self.root(ctx.y, sides, z.len(), &basis, ctx.w).ok()?;
        let fit = estimate(ctx.y, x, &Basis::new(x, ctx.w)?, &basis, ctx.w, root.k)?;
        Some(residuals(ctx.y, x, &fit.b))
    }

    /// Estimate on `step` and store everything that differs from 2SLS.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        &self,
        step: &SecondStep,
        vce: &KClassVce<'_>,
        effective_small: bool,
        b_full: &mut [f64],
        v_full: &mut [f64],
        scalars: &mut BTreeMap<String, StataScalar>,
        macros: &mut BTreeMap<String, String>,
        extra_matrices: &mut BTreeMap<String, StataMatrix>,
    ) -> Result<(), SessionError> {
        // The matrix is not definite far beyond the root of LIML, and for a regressor that no
        // instrument explains. Live Stata 19.5 goes on with a variance that has rows of zeros.
        let singular = || {
            let text = format!("{} without a definite matrix of moments", self.option());
            SessionError::not_implemented(text)
        };
        let x: Vec<&[f64]> = step.x.iter().map(|(_, col)| col.as_slice()).collect();
        let z: Vec<&[f64]> = step.z.iter().map(Vec::as_slice).collect();
        let (w, sw, k, l) = (&step.w[..], step.sw, x.len(), z.len());
        let of_x = Basis::new(&x, w).ok_or_else(singular)?;
        let of_z = Basis::new(&z, w).ok_or_else(singular)?;
        let (q_x, q_z) = (refs(&of_x.q), refs(&of_z.q));
        let root = self.root(&step.y, x.split_at(step.n_endog), l, &of_z.q, w)?;
        let at = |k| estimate(&step.y, &x, &of_x, &of_z.q, w, k).ok_or_else(singular);
        let fit = at(root.k)?;
        let e = residuals(&step.y, &x, &fit.b);
        let s2 = e.iter().zip(w).map(|(e, w)| w * e * e).sum::<f64>() / sw;

        let bread = match self.coviv {
            true => at(1.0)?.inverse,
            false => fit.inverse,
        };
        let s = vce.moments(&z, w, sw, &e, s2);
        // The same for the basis of the instruments. `psd0` and `psda` change `s` itself, which has
        // too few digits for badly scaled instruments.
        let s_basis = match vce.psd {
            Psd::None => vce.moments(&q_z, w, sw, &e, s2),
            _ if stata_invsym(&civ_gram(&z, &z, w), l).1 < l => return Err(singular()),
            _ => {
                let half = dense_mul(&dense_transpose(&of_z.back, l, l), l, l, &s, l);
                symmetric(dense_mul(&half, l, l, &of_z.back, l), l)
            }
        };
        let iid = vce.is_iid();
        let small_factor = step.small_factor(scalars, effective_small)?;
        let factor = if effective_small { small_factor } else { 1.0 };
        if factor == 0.0 {
            return Err(SessionError::runtime(504, "matrix has missing values"));
        }
        let (v_basis, scale) = match iid {
            true => (bread, s2),
            false => {
                let half = dense_mul(&bread, k, k, &civ_gram(&q_x, &q_z, w), l);
                let middle = dense_mul(&half, k, l, &s_basis, l);
                let v = dense_mul(&middle, k, l, &dense_transpose(&half, k, l), k);
                (v, sw)
            }
        };
        let mut v = of_x.variance(&v_basis);
        v.iter_mut().for_each(|v| *v *= scale);
        let rank_v = stata_invsym(&v, k).1;
        v.iter_mut().for_each(|v| *v *= factor);

        let rank_s = stata_invsym(&s, l).1;
        scalars.insert("rankS".into(), StataScalar::from_f64(rank_s as f64));
        let j = match (iid, rank_s < l) {
            (false, true) => None,
            _ if l == k => Some(0.0),
            (true, _) => Some(civ_xty(&q_z, &e, w).iter().map(|g| g * g).sum::<f64>() / s2),
            // Hansen's J belongs to the efficient estimator with this `S`.
            (false, false) => {
                let data = CivCtx {
                    y: &step.y,
                    w,
                    rw: w,
                    vce: &CivVce::Iid,
                };
                let (inverse, _) = stata_invsym_scaled(&s_basis, l);
                civ_gmm_resid(&data, &q_x, &q_z, &inverse)
                    .map(|e| civ_quad(&inverse, &civ_xty(&q_z, &e, w)) / sw)
            }
        };

        if let Some(stored) = extra_matrices.get_mut("S") {
            stored.values = s.iter().copied().map(f64_cell).collect();
        }
        extra_matrices.remove("W");
        let fit = SecondStepFit {
            b: fit.b,
            v,
            rank_v: if iid && s2 > 0.0 { k } else { rank_v },
            small_factor,
            j,
        };
        step.store(
            &fit,
            &e,
            effective_small,
            stata_invsym,
            b_full,
            v_full,
            scalars,
        );
        self.store_root(&root, sw, j.is_some(), scalars);
        let model = match self.rule {
            Rule::Liml(_) => "liml",
            Rule::Fixed(_) => "kclass",
        };
        macros.insert("model".into(), model.into());
        macros.insert("title".into(), self.title().into());
        Ok(())
    }

    /// `k`, the root, and the two tests of the overidentifying restrictions by Anderson and Rubin,
    /// which have p-values only next to a J statistic.
    fn store_root(
        &self,
        root: &Root,
        n: f64,
        has_j: bool,
        scalars: &mut BTreeMap<String, StataScalar>,
    ) {
        let df = float_scalar(scalars, "jdf").unwrap_or(0.0);
        let mut set = |name: &str, value: f64| set_sc(scalars, name, value);
        set("kclass", root.k);
        let Some(lambda) = root.lambda else {
            return;
        };
        set("lambda", lambda);
        if let Rule::Liml(Some(fuller)) = self.rule {
            set("fuller", fuller);
        }
        set("arubindf", df);
        for (name, p, value) in [
            ("arubin", "arubinp", n * lambda.ln()),
            ("arubin_lin", "arubin_linp", n * (lambda - 1.0)),
        ] {
            set(name, value);
            if let Some(chi2) = ChiSquared::new(df).ok().filter(|_| has_j && df > 0.0) {
                set(p, chi2.sf(value.max(0.0)));
            }
        }
    }
}

/// The smallest root of LIML. `None` if `y` and the endogenous regressors have a combination that
/// the instruments explain in full.
fn liml_root(
    y: &[f64],
    endogenous: &[&[f64]],
    exogenous: &[&[f64]],
    basis: &[Vec<f64>],
    w: &[f64],
) -> Option<f64> {
    let cols = || std::iter::once(y).chain(endogenous.iter().copied());
    let off = |basis: &[Vec<f64>]| -> Vec<Vec<f64>> {
        cols().map(|col| civ_residualize(col, basis, w)).collect()
    };
    let (mut given, mut off) = (off(&civ_partial_basis(exogenous, w)), off(basis));
    let g = given.len();
    let mut shares = Vec::with_capacity(g);
    for ((col, given), off) in cols().zip(&mut given).zip(&mut off) {
        let (total, left) = (civ_col_norm(col, w), civ_col_norm(off, w));
        if left.is_nan() || left <= 1e-12 * total {
            return None;
        }
        let whole = civ_col_norm(given, w);
        given.iter_mut().for_each(|v| *v /= whole);
        off.iter_mut().for_each(|v| *v /= left);
        shares.push(left / whole);
    }
    let gram = |cols: &[Vec<f64>]| civ_gram(&refs(cols), &refs(cols), w);
    let mut of_off = gram(&off);
    let root = dense_chol(&of_off, g)?;
    if (0..g).any(|i| root[i * g + i] < 1e-6) {
        return None;
    }
    // The largest root of the inverse ratio keeps its digits for a regressor that the instruments
    // explain almost in full.
    for (cell, value) in of_off.iter_mut().enumerate() {
        *value *= shares[cell / g] * shares[cell % g];
    }
    let inverse = dense_tri_lower_inv(&dense_chol(&gram(&given), g)?, g);
    let half = dense_mul(&inverse, g, g, &of_off, g);
    let ratio = dense_mul(&half, g, g, &dense_transpose(&inverse, g, g), g);
    let (roots, _) = sym_eigen_desc(&symmetric(ratio, g), g);
    (roots.first().map(|root| root.recip())).filter(|root| root.is_finite())
}

fn symmetric(mut m: Vec<f64>, n: usize) -> Vec<f64> {
    for a in 0..n {
        for b in 0..a {
            let mean = 0.5 * (m[a * n + b] + m[b * n + a]);
            (m[a * n + b], m[b * n + a]) = (mean, mean);
        }
    }
    m
}

pub(super) fn residuals(y: &[f64], x: &[&[f64]], b: &[f64]) -> Vec<f64> {
    let mut e = y.to_vec();
    for (col, b) in x.iter().zip(b) {
        for (e, x) in e.iter_mut().zip(*col) {
            *e -= b * x;
        }
    }
    e
}

/// The estimate for `k`, from the bases of the regressors and the instruments. `None` if the matrix
/// of the normal equations is not definite.
fn estimate(
    y: &[f64],
    x: &[&[f64]],
    of_x: &Basis,
    of_z: &[Vec<f64>],
    w: &[f64],
    k: f64,
) -> Option<Normal> {
    let n = x.len();
    let q_x = refs(&of_x.q);
    let off: Vec<Vec<f64>> = (q_x.iter()).map(|q| civ_residualize(q, of_z, w)).collect();
    let off = refs(&off);
    let mut a = civ_gram(&off, &off, w);
    for (c, a) in a.iter_mut().enumerate() {
        *a = f64::from(u8::from(c / n == c % n)) - k * *a;
    }
    let root = dense_chol(&a, n)?;
    if (0..n).any(|i| root[i * n + i] < 1e-5) {
        return None;
    }
    let half = dense_tri_lower_inv(&root, n);
    let inverse = dense_mul(&dense_transpose(&half, n, n), n, n, &half, n);
    // The second and third pass remove the rounding errors of the first.
    let mut b = vec![0.0; n];
    for _ in 0..3 {
        let e = residuals(y, x, &b);
        let (right, left) = (civ_xty(&q_x, &e, w), civ_xty(&off, &e, w));
        let right: Vec<f64> = right.iter().zip(&left).map(|(r, l)| r - k * l).collect();
        let step = dense_mul(&inverse, n, n, &right, 1);
        for (b, step) in b.iter_mut().zip(dense_mul(&of_x.back, n, n, &step, 1)) {
            *b += step;
        }
    }
    Some(Normal { b, inverse })
}

/// The lags of `bw()`.
pub(super) struct Lags {
    /// The weight of the kernel for every lag from the first.
    weights: Vec<f64>,
    keys: Vec<Option<SeriesKey>>,
    period: SeriesKey,
}

impl Lags {
    pub(super) fn new(
        kernel: Kernel,
        bw: f64,
        times: &[f64],
        delta: f64,
        keys: Vec<Option<SeriesKey>>,
        period: SeriesKey,
    ) -> Self {
        let span = match kernel.is_spectral() {
            true => {
                let first = times.iter().copied().fold(f64::INFINITY, f64::min);
                let last = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                fixreg_core::hac::ivreg2_spectral_span(first, last, delta)
            }
            false => 0,
        };
        Self {
            weights: fixreg_core::hac::ivreg2_lag_weights(kernel, bw, span),
            keys,
            period,
        }
    }

    /// For every lag with a weight, the weight and the pairs of a row and the one before it.
    fn pairs(&self) -> impl Iterator<Item = (f64, Vec<(usize, usize)>)> + '_ {
        let weighted = (1..)
            .zip(&self.weights)
            .filter(|&(_, &weight)| weight != 0.0);
        weighted.map(|(lag, &weight)| {
            let pairs = ranktest_lag_pairs(&self.keys, self.period * lag as SeriesKey);
            (weight, pairs)
        })
    }
}

/// The variance of the moment conditions that the options ask for.
pub(super) struct KClassVce<'a> {
    pub(super) robust: bool,
    pub(super) clusters: &'a [ClusterDim],
    /// The solver row of every row of `clusters`.
    pub(super) row_order: &'a [u32],
    /// The weights count rows.
    pub(super) frequencies: bool,
    pub(super) lags: Option<Lags>,
    pub(super) psd: Psd,
    pub(super) threads: usize,
}

impl KClassVce<'_> {
    fn is_iid(&self) -> bool {
        !self.robust && self.clusters.is_empty() && self.lags.is_none()
    }

    /// `S` at the residuals `e`, of which `s2` is the mean square.
    fn moments(&self, z: &[&[f64]], w: &[f64], sw: f64, e: &[f64], s2: f64) -> Vec<f64> {
        let (n, l) = (e.len(), z.len());
        let same_error = self.clusters.is_empty() && !self.robust;
        let mut rows = vec![0.0; n * l];
        for (b, col) in z.iter().enumerate() {
            for (row, z) in rows.chunks_exact_mut(l).zip(*col) {
                row[b] = *z;
            }
        }
        let mut s = if !self.clusters.is_empty() {
            let order = || self.row_order.iter().map(|&row| row as usize);
            let scores = weighted(w, e);
            let scores: Vec<f64> = order().map(|row| scores[row]).collect();
            let sorted: Vec<f64> = order()
                .flat_map(|row| rows[row * l..][..l].iter().copied())
                .collect();
            ClusterSets::new(self.clusters, self.row_order).outer_products(
                &[scores],
                Table::rows(&sorted, l),
                self.threads,
            )
        } else if self.robust {
            let of_row = match self.frequencies {
                true => w.to_vec(),
                false => w.iter().map(|w| w * w).collect(),
            };
            robust_moments(&of_row, e, Table::rows(&rows, l), self.threads)
        } else {
            let zz = civ_gram(z, z, w);
            zz.into_iter().map(|v| v * s2).collect()
        };
        s.iter_mut().for_each(|v| *v /= sw);
        for (weight, pairs) in self.lags.iter().flat_map(Lags::pairs) {
            let mut lagged = vec![0.0; l * l];
            let mut errors = 0.0;
            for (row, before) in pairs {
                let both = w[row] * w[before];
                errors += both * e[row] * e[before];
                let score = match same_error {
                    true => both,
                    false => both * e[row] * e[before],
                };
                let (now, then) = (&rows[row * l..][..l], &rows[before * l..][..l]);
                for (cells, z) in lagged.chunks_exact_mut(l).zip(now) {
                    for (cell, then) in cells.iter_mut().zip(then) {
                        *cell += score * z * then;
                    }
                }
            }
            let scale = match same_error {
                true => weight * errors / sw / sw,
                false => weight / sw,
            };
            for a in 0..l {
                for b in 0..l {
                    s[a * l + b] += scale * (lagged[a * l + b] + lagged[b * l + a]);
                }
            }
        }
        if !self.is_iid() {
            repair_psd_matrix(&mut s, l, self.psd);
        }
        s
    }
}
