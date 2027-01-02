//! Shared derivative-based numerical optimization engine (`nr`, `bfgs`, `dfp`, `bhhh`, hybrid
//! schedules, linear equality constraints, and OIM/OPG/robust/cluster VCE) backing both Mata
//! `optimize()` and Stata's programmable `ml` engine.

use faer::Mat;

use crate::opt_numderiv::{NO_DERIVATIVES, ValueOnly};
pub use crate::row_loops::sweep_all_by_rows;

/// Supported derivative-based optimization algorithms (matching Stata `[M-5] optimize()` and
/// `[R] maximize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptTechnique {
    Nr,
    Bfgs,
    Dfp,
    Bhhh,
}

impl OptTechnique {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nr => "nr",
            Self::Bfgs => "bfgs",
            Self::Dfp => "dfp",
            Self::Bhhh => "bhhh",
        }
    }
}

/// Cycling technique schedule parsed from strings like `"nr"`, `"bfgs"`, or `"bfgs 5 nr 5"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TechniqueSchedule {
    pub entries: Vec<(OptTechnique, usize)>,
    /// The list as it was given.
    pub text: String,
}

impl Default for TechniqueSchedule {
    fn default() -> Self {
        Self {
            entries: vec![(OptTechnique::Nr, 5)],
            text: "nr".into(),
        }
    }
}

impl TechniqueSchedule {
    /// Parse a Stata `technique(...)` specification.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let tokens: Vec<&str> = spec.split_whitespace().collect();
        if tokens.is_empty() {
            return Ok(Self::default());
        }
        let mut entries = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            let tech = match tokens[i].to_ascii_lowercase().as_str() {
                "nr" => OptTechnique::Nr,
                "bfgs" => OptTechnique::Bfgs,
                "dfp" => OptTechnique::Dfp,
                "bhhh" => OptTechnique::Bhhh,
                other => {
                    return Err(format!("technique {other} not allowed"));
                }
            };
            i += 1;
            let count = if i < tokens.len() {
                if let Ok(n) = tokens[i].parse::<usize>() {
                    if n == 0 {
                        return Err("technique iteration count must be positive".to_string());
                    }
                    i += 1;
                    n
                } else {
                    5
                }
            } else {
                5
            };
            entries.push((tech, count));
        }
        let text = tokens.join(" ").to_ascii_lowercase();
        Ok(Self { entries, text })
    }

    /// Active technique for 1-based iteration `iter`.
    #[must_use]
    pub fn technique_at(&self, iter: usize) -> OptTechnique {
        if self.entries.len() == 1 {
            return self.entries[0].0;
        }
        let cycle: usize = self.entries.iter().map(|(_, c)| *c).sum();
        if cycle == 0 {
            return OptTechnique::Nr;
        }
        let mut rem = iter.saturating_sub(1) % cycle;
        for &(tech, count) in &self.entries {
            if rem < count {
                return tech;
            }
            rem -= count;
        }
        self.entries[0].0
    }

    /// Whether the schedule uses BHHH at any iteration.
    #[must_use]
    pub fn uses_bhhh(&self) -> bool {
        self.entries.iter().any(|(t, _)| *t == OptTechnique::Bhhh)
    }

    /// Whether `bhhh` is the only entry, also with a count.
    #[must_use]
    pub fn is_single_bhhh(&self) -> bool {
        matches!(self.entries[..], [(OptTechnique::Bhhh, _)])
    }

    /// Whether the outer products give the default variance. Black-box Stata 19.5: only after `bhhh`
    /// alone, not after `bhhh 5` or `bhhh bhhh`.
    #[must_use]
    pub fn is_pure_bhhh(&self) -> bool {
        self.is_single_bhhh() && self.text == "bhhh"
    }
}

/// Strategy for handling non-concave / singular Hessians during Newton–Raphson steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SingularHMethod {
    #[default]
    ModifiedMarquardt,
    Hybrid,
}

impl SingularHMethod {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModifiedMarquardt => "m-marquardt",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Linear equality constraint system `A * b = r`, parameterized via nullspace projection
/// `b = b_part + T * theta` where `T` (`k x q`) has orthonormal columns spanning `ker(A)`.
#[derive(Debug, Clone)]
pub struct ConstraintSystem {
    /// Ambient parameter dimension `k`.
    pub k: usize,
    /// Reduced free dimension `q = k - rank(A)`.
    pub q: usize,
    /// Particular solution `b_part` of length `k` satisfying `A * b_part = r`.
    pub b_part: Vec<f64>,
    /// Orthonormal nullspace basis `T` stored row-major (`k x q`).
    pub t_mat: Vec<f64>,
}

impl ConstraintSystem {
    /// Construct from a row-major `m x (k + 1)` constraint matrix `[A, r]` representing `A b = r`.
    pub fn from_cns_matrix(cns: &[f64], m: usize, k: usize) -> Result<Self, String> {
        if m == 0 || k == 0 {
            let mut t_mat = vec![0.0; k * k];
            for i in 0..k {
                t_mat[i * k + i] = 1.0;
            }
            return Ok(Self {
                k,
                q: k,
                b_part: vec![0.0; k],
                t_mat,
            });
        }
        if cns.len() != m * (k + 1) {
            return Err(format!(
                "constraint matrix length {} does not match {}x{}",
                cns.len(),
                m,
                k + 1
            ));
        }
        let mut a = Mat::<f64>::zeros(m, k);
        let mut r_vec = vec![0.0; m];
        for row in 0..m {
            for col in 0..k {
                let v = cns[row * (k + 1) + col];
                if !v.is_finite() {
                    return Err("constraint matrix contains missing or non-finite values".into());
                }
                a[(row, col)] = v;
            }
            let rv = cns[row * (k + 1) + k];
            if !rv.is_finite() {
                return Err("constraint rhs contains missing or non-finite values".into());
            }
            r_vec[row] = rv;
        }

        let svd = a
            .svd()
            .map_err(|_| "SVD failed on constraint matrix".to_string())?;
        let u = svd.U();
        let s = svd.S().column_vector();
        let v = svd.V();
        let s_len = m.min(k);
        let s_max = (0..s_len).map(|i| s[i].abs()).fold(0.0f64, f64::max);
        let tol = 1e-12 * s_max.max(1.0);
        let rank = (0..s_len).filter(|&i| s[i].abs() > tol).count();

        // Particular solution b_part = V_r * S_r^{-1} * U_r' * r.
        let mut ut_r = vec![0.0; rank];
        for j in 0..rank {
            let mut sum = 0.0;
            for row in 0..m {
                sum += u[(row, j)] * r_vec[row];
            }
            ut_r[j] = sum / s[j];
        }
        let mut b_part = vec![0.0; k];
        for row in 0..k {
            let mut sum = 0.0;
            for j in 0..rank {
                sum += v[(row, j)] * ut_r[j];
            }
            b_part[row] = sum;
        }

        // Verify constraint consistency ||A * b_part - r||_inf.
        let r_scale = r_vec.iter().map(|x| x.abs()).fold(1.0f64, f64::max);
        for row in 0..m {
            let mut lhs = 0.0;
            for col in 0..k {
                lhs += a[(row, col)] * b_part[col];
            }
            if (lhs - r_vec[row]).abs() > 1e-7 * r_scale {
                return Err("constraints are inconsistent".into());
            }
        }

        let q = k.saturating_sub(rank);
        let mut onto_free = identity(k);
        for (i, x) in onto_free.iter_mut().enumerate() {
            *x -= (0..rank)
                .map(|j| v[(i / k, j)] * v[(i % k, j)])
                .sum::<f64>();
        }
        Ok(Self {
            k,
            q,
            b_part,
            t_mat: Self::basis(onto_free, k, q),
        })
    }

    /// An orthonormal basis (by column) of the space that `left` projects onto: the parameters in no
    /// constraint, then what the constraints leave of the others' directions, in order. For up to two
    /// of the latter Stata has these directions, too.
    fn basis(mut left: Vec<f64>, k: usize, q: usize) -> Vec<f64> {
        let mut basis = vec![0.0; k * q];
        for col in 0..q {
            let size = |i: usize| left[i * k + i];
            let most = (0..k).map(size).fold(0.0, f64::max);
            let enough = if most > 1.0 - 1e-9 {
                most - 1e-9
            } else {
                0.1 * most
            };
            let i = (0..k).position(|i| size(i) > enough).unwrap_or(0);
            let norm = size(i).sqrt();
            let mut row: Vec<f64> = left[i * k..(i + 1) * k].iter().map(|x| x / norm).collect();
            for x in &mut row {
                *x = if x.abs() > 1e-14 { *x } else { 0.0 };
            }
            let entries = entries(&row, false);
            if entries.len() == 2 && entries[1].1 < 0.0 {
                row.iter_mut().for_each(|x| *x = -*x);
            }
            for &(r, x) in &entries {
                for &(c, y) in &entries {
                    left[r * k + c] -= x * y;
                }
            }
            for (r, x) in row.into_iter().enumerate() {
                basis[r * q + col] = x;
            }
        }
        basis
    }

    /// Map reduced parameter vector `theta` (`q`) to ambient vector `b = b_part + T * theta` (`k`).
    #[must_use]
    pub fn expand(&self, theta: &[f64]) -> Vec<f64> {
        let mut b = self.b_part.clone();
        for (row, bi) in b.iter_mut().enumerate().take(self.k) {
            let mut sum = 0.0;
            for (col, &th) in theta.iter().enumerate().take(self.q) {
                sum += self.t_mat[row * self.q + col] * th;
            }
            *bi += sum;
        }
        b
    }

    /// Project ambient initial point `b0` onto the feasible affine subspace: `theta0 = T' * (b0 - b_part)`.
    #[must_use]
    pub fn project_point(&self, b0: &[f64]) -> Vec<f64> {
        let mut theta = vec![0.0; self.q];
        for (col, th) in theta.iter_mut().enumerate().take(self.q) {
            let mut sum = 0.0;
            for (row, &b0_r) in b0.iter().enumerate().take(self.k) {
                sum += self.t_mat[row * self.q + col] * (b0_r - self.b_part[row]);
            }
            *th = sum;
        }
        theta
    }

    /// Project ambient gradient `g` (`k`) to reduced gradient `T' * g` (`q`).
    #[must_use]
    pub fn project_grad(&self, g: &[f64]) -> Vec<f64> {
        let mut g_red = vec![0.0; self.q];
        for (col, gr) in g_red.iter_mut().enumerate().take(self.q) {
            let mut sum = 0.0;
            for (row, &g_r) in g.iter().enumerate().take(self.k) {
                sum += self.t_mat[row * self.q + col] * g_r;
            }
            *gr = sum;
        }
        g_red
    }

    /// Project ambient gradient `g` (`k`) onto the tangent space `ker(A)`: `T * (T' * g)`.
    #[must_use]
    pub fn project_tangent_grad(&self, g: &[f64]) -> Vec<f64> {
        let g_red = self.project_grad(g);
        let mut g_proj = vec![0.0; self.k];
        for (row, gp) in g_proj.iter_mut().enumerate().take(self.k) {
            let mut sum = 0.0;
            for (col, &gr) in g_red.iter().enumerate().take(self.q) {
                sum += self.t_mat[row * self.q + col] * gr;
            }
            *gp = sum;
        }
        g_proj
    }

    /// The entries of each row of `T` that count in a product with `other`. A zero changes no sum,
    /// except where it meets a cell that is not finite. A parameter in no constraint has one entry.
    fn rows_for(&self, other: &[f64]) -> Vec<Vec<(usize, f64)>> {
        let all = other.iter().any(|x| !x.is_finite());
        let row = |r: usize| &self.t_mat[r * self.q..(r + 1) * self.q];
        (0..self.k).map(|r| entries(row(r), all)).collect()
    }

    /// Project ambient `k x k` symmetric matrix `M` to reduced `q x q` matrix `T' * M * T`.
    #[must_use]
    pub fn project_sym(&self, m: &[f64]) -> Vec<f64> {
        let (k, q) = (self.k, self.q);
        // Each cell is the sum over the rows of `T` in their order
        let mut mt = vec![0.0; k * q];
        let rows = self.rows_for(m);
        for r in 0..k {
            let sums = &mut mt[r * q..(r + 1) * q];
            for (x, row) in m[r * k..(r + 1) * k].iter().zip(&rows) {
                for &(c, t) in row {
                    sums[c] += x * t;
                }
            }
        }
        let mut out = vec![0.0; q * q];
        for (j, row) in self.rows_for(&mt).iter().enumerate() {
            for &(r, t) in row {
                add_times(&mut out[r * q..(r + 1) * q], t, &mt[j * q..(j + 1) * q]);
            }
        }
        symmetrize(&mut out, q);
        out
    }

    /// Lift reduced `q x q` covariance matrix `V_red` back to full `k x k` matrix `T * V_red * T'`.
    #[must_use]
    pub fn lift_sym(&self, v_red: &[f64]) -> Vec<f64> {
        let (k, q) = (self.k, self.q);
        let mut tv = vec![0.0; k * q];
        for (r, row) in self.rows_for(v_red).iter().enumerate() {
            for &(j, t) in row {
                add_times(&mut tv[r * q..(r + 1) * q], t, &v_red[j * q..(j + 1) * q]);
            }
        }
        let mut out = vec![0.0; k * k];
        let rows = self.rows_for(&tv);
        for r in 0..k {
            let from = &tv[r * q..(r + 1) * q];
            for (cell, row) in out[r * k..(r + 1) * k].iter_mut().zip(&rows) {
                for &(j, t) in row {
                    *cell += from[j] * t;
                }
            }
        }
        symmetrize(&mut out, k);
        out
    }
}

/// The entries of a row that are not zero, or `all` of them, with their columns.
fn entries(row: &[f64], all: bool) -> Vec<(usize, f64)> {
    let entries = row.iter().copied().enumerate();
    entries.filter(|&(_, x)| all || x != 0.0).collect()
}

fn add_times(sums: &mut [f64], t: f64, row: &[f64]) {
    for (sum, x) in sums.iter_mut().zip(row) {
        *sum += t * x;
    }
}

/// Configuration for [`optimize_derivative`] and [`evaluate_once`].
#[derive(Debug, Clone)]
pub struct OptConfig {
    pub maximize: bool,
    pub schedule: TechniqueSchedule,
    pub singular_h: SingularHMethod,
    pub max_iter: usize,
    pub ptol: f64,
    pub vtol: f64,
    pub nrtol: f64,
    pub ignore_nrtol: bool,
    pub constraints: Option<ConstraintSystem>,
    /// How the curvature is inverted.
    pub sweeps: Sweeps,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            maximize: true,
            schedule: TechniqueSchedule::default(),
            singular_h: SingularHMethod::ModifiedMarquardt,
            max_iter: 300,
            ptol: 1e-6,
            vtol: 1e-7,
            nrtol: 1e-5,
            ignore_nrtol: false,
            constraints: None,
            sweeps: sweep_all_by_rows,
        }
    }
}

/// Raw evaluator return at parameter vector `b`.
#[derive(Debug, Clone)]
pub struct EvalOutput {
    /// Objective scalar value (`None` = missing / infeasible).
    pub value: Option<f64>,
    /// Analytical gradient `1 x k` (in objective's native sign, before max/min sign flip). Where there
    /// is no value, elements that are not numbers make a numerical Hessian missing, and `None` leaves
    /// zeros in it, which is what Stata has for `ml`'s `lf1`.
    pub grad: Option<Vec<f64>>,
    /// Analytical Hessian `k x k` (`d^2 f / db^2`, in objective's native sign).
    pub hess: Option<Vec<f64>>,
    /// Per-observation unweighted scores `(n_obs, n_obs * k row-major)` if available.
    pub scores: Option<(usize, Vec<f64>)>,
    /// Per-observation outer-product-of-gradients (`k x k` weighted `sum c_i s_i s_i'`) if
    /// already weighted by the caller; when `None`, computed from `scores` as `S' S`.
    pub opg: Option<Vec<f64>>,
}

/// Callback contract implemented by Mata `optimize()` and Stata `ml` evaluators.
pub trait OptEvaluator<E> {
    fn dim(&self) -> usize;
    /// Evaluate objective at `b` with requested derivative order `todo` (`0`, `1`, or `2`).
    fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, E>;
    /// The gradient at a point above or below `b` that a numerical Hessian needs. `last` is the
    /// one on the same side of the parameter before.
    fn eval_side(&mut self, b: &[f64], _last: Option<Vec<f64>>) -> Result<Option<Vec<f64>>, E> {
        Ok(self.eval(b, 1)?.grad)
    }
    /// The value at the last point if a parameter had no usable step for derivatives there. `eval` has
    /// no value then.
    fn stuck(&self) -> Option<f64> {
        None
    }
    /// Whether a point that passes the tolerances may be the last one, given its gradient.
    fn settled(&self, _b: &[f64], _grad: &[f64]) -> bool {
        true
    }
    /// Whether `bfgs` and `dfp` take the order of operations that gives the bits of Stata's
    /// `optimize()`. It is no gain where the likelihood has other last bits.
    fn exact_updates(&self) -> bool {
        true
    }
    /// Whether the end of a run looks once more at a Hessian that is already known, which tells
    /// something new only where the evaluator changes from call to call.
    fn looks_again(&self) -> bool {
        true
    }
    /// The scores at `b`, the last point of `eval`, if they need the steps of its gradient.
    fn scores(&mut self, _b: &[f64]) -> Result<Option<(usize, Vec<f64>)>, E> {
        Ok(None)
    }
    /// Whether `eval(b, 1)` returns a complete analytical gradient.
    fn has_grad(&self) -> bool;
    /// Whether `eval(b, 2)` returns a complete analytical Hessian.
    fn has_hess(&self) -> bool;
    /// Whether observation-level scores are available (either analytically or via `eval_obs_values`).
    fn has_scores(&self) -> bool {
        false
    }
    /// Optional per-observation objective values (used for finite-diff scores on `gf0` evaluators).
    fn eval_obs_values(&mut self, _b: &[f64]) -> Result<Option<Vec<f64>>, E> {
        Ok(None)
    }
    /// Compute the outer-product-of-gradients (`k x k`) from per-observation scores.
    /// Defaults to unweighted `sum_i s_i s_i'`; weighted ML models override this with `w_i` (`fw`)
    /// or `w_i^2` (`pw`/`aw`/`iw`).
    fn compute_opg(&self, scores: &[f64], n_obs: usize) -> Vec<f64> {
        opg_from_scores(scores, n_obs, self.dim())
    }
    /// Optional cooperative cancellation check called once per iteration.
    fn check_cancel(&self) -> Result<(), E> {
        Ok(())
    }
}

/// Result returned by [`optimize_derivative`] and [`evaluate_once`].
#[derive(Debug, Clone)]
pub struct OptResult {
    pub params: Vec<f64>,
    pub value: f64,
    pub value0: f64,
    pub grad: Vec<f64>,
    pub hess: Vec<f64>,
    pub scores: Option<(usize, Vec<f64>)>,
    pub v_oim: Vec<f64>,
    pub v_opg: Option<Vec<f64>>,
    pub rank_oim: usize,
    pub rank_opg: usize,
    pub iterations: usize,
    pub converged: bool,
    pub ilog: Vec<f64>,
    pub evaluations: [usize; 3],
    pub error_code: i32,
    pub return_code: i32,
    pub error_text: String,
}

impl OptResult {
    fn failure(
        params: Vec<f64>,
        k: usize,
        value0: f64,
        evaluations: [usize; 3],
        error_code: i32,
        return_code: i32,
        error_text: impl Into<String>,
    ) -> Self {
        Self {
            params,
            value: f64::NAN,
            value0,
            grad: vec![f64::NAN; k],
            hess: vec![f64::NAN; k * k],
            scores: None,
            v_oim: vec![0.0; k * k],
            v_opg: None,
            rank_oim: 0,
            rank_opg: 0,
            iterations: 0,
            converged: false,
            ilog: Vec::new(),
            evaluations,
            error_code,
            return_code,
            error_text: error_text.into(),
        }
    }
}

// =============================================================================================
// Linear algebra helpers
// =============================================================================================

pub fn symmetrize(m: &mut [f64], n: usize) {
    for r in 0..n {
        for c in (r + 1)..n {
            let avg = 0.5 * (m[r * n + c] + m[c * n + r]);
            m[r * n + c] = avg;
            m[c * n + r] = avg;
        }
    }
}

#[must_use]
pub fn mat_vec(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for r in 0..n {
        let mut s = 0.0;
        for c in 0..n {
            s += a[r * n + c] * x[c];
        }
        out[r] = s;
    }
    out
}

#[must_use]
pub fn matmul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for k in 0..n {
            let aik = a[r * n + k];
            if aik == 0.0 {
                continue;
            }
            for c in 0..n {
                out[r * n + c] += aik * b[k * n + c];
            }
        }
    }
    out
}

/// Jacobi eigendecomposition of a dense symmetric `n x n` matrix.
/// Returns `(eigenvalues, eigenvectors_col_major_in_row_major_storage)` where column `j` of
/// `vecs` (`vecs[r * n + j]`) is the eigenvector for `vals[j]`.
#[must_use]
pub fn sym_eigen_jacobi(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    symmetrize(&mut m, n);
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_sweeps = (n * n * 40).max(100);
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        let mut p = 0;
        let mut q = 0;
        for r in 0..n {
            for c in (r + 1)..n {
                let val = m[r * n + c].abs();
                if val > max_off {
                    max_off = val;
                    p = r;
                    q = c;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = m[p * n + p];
        let aqq = m[q * n + q];
        let apq = m[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let cos = 1.0 / (1.0 + t * t).sqrt();
        let sin = t * cos;
        m[p * n + p] = app - t * apq;
        m[q * n + q] = aqq + t * apq;
        m[p * n + q] = 0.0;
        m[q * n + p] = 0.0;
        for i in 0..n {
            if i == p || i == q {
                continue;
            }
            let mip = m[i * n + p];
            let miq = m[i * n + q];
            m[i * n + p] = cos * mip - sin * miq;
            m[p * n + i] = m[i * n + p];
            m[i * n + q] = sin * mip + cos * miq;
            m[q * n + i] = m[i * n + q];
        }
        for i in 0..n {
            let vip = v[i * n + p];
            let viq = v[i * n + q];
            v[i * n + p] = cos * vip - sin * viq;
            v[i * n + q] = sin * vip + cos * viq;
        }
    }
    ((0..n).map(|i| m[i * n + i]).collect(), v)
}

/// Sweeps the rows and columns of a symmetric `n x n` matrix that the function picks by the diagonal so
/// far. The result has the bits of [`sweep_all_by_rows`], or those of its transpose: both cells `[i,j]`
/// and `[j,i]` are averaged afterwards.
pub type Sweeps = fn(&mut [f64], usize, &mut dyn FnMut(&[f64]) -> Option<usize>);

/// Stata-compatible `invsym()` generalized inverse of a symmetric PSD `n x n` matrix via
/// complete diagonal pivoting. Returns `(inv, rank)`.
#[must_use]
pub fn sym_invsym_pivoted(a: &[f64], n: usize, sweeps: Sweeps) -> (Vec<f64>, usize) {
    const ABS_TOL: f64 = 1e-19;
    const REL_TOL: f64 = 1e-9;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut m = a.to_vec();
    symmetrize(&mut m, n);
    let orig: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let mut swept = vec![false; n];
    let mut rank = 0usize;
    sweeps(&mut m, n, &mut |diagonal| {
        let mut best_k: Option<usize> = None;
        let mut best_d = 0.0f64;
        for k in 0..n {
            if swept[k] {
                continue;
            }
            let o = orig[k];
            let d = diagonal[k];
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
        let k = best_k?;
        swept[k] = true;
        rank += 1;
        Some(k)
    });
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

/// Invert a symmetric positive-definite matrix via Cholesky, returning `None` if not strictly PD.
#[must_use]
pub fn invert_spd(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    // Invert lower triangular L.
    let mut linv = vec![0.0; n * n];
    for i in 0..n {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum += l[i * n + k] * linv[k * n + j];
            }
            linv[i * n + j] = -sum / l[i * n + i];
        }
    }
    // A^{-1} = L^{-T} L^{-1}.
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i.max(j)..n {
                sum += linv[k * n + i] * linv[k * n + j];
            }
            inv[i * n + j] = sum;
            inv[j * n + i] = sum;
        }
    }
    Some(inv)
}

/// Compute `S' S` (`k x k`) from unweighted observation scores `scores` (`n_obs x k`).
#[must_use]
pub fn opg_from_scores(scores: &[f64], n_obs: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * k];
    for i in 0..n_obs {
        let s = &scores[i * k..(i + 1) * k];
        for a in 0..k {
            let sa = s[a];
            if sa == 0.0 || !sa.is_finite() {
                continue;
            }
            for c in a..k {
                let sc = s[c];
                if sc.is_finite() {
                    out[a * k + c] += sa * sc;
                }
            }
        }
    }
    for a in 0..k {
        for c in (a + 1)..k {
            out[c * k + a] = out[a * k + c];
        }
    }
    out
}

/// Compute robust or cluster sandwich variance `c * bread * meat * bread`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn sandwich_vce(
    bread: &[f64],
    k: usize,
    scores: &[f64],
    n_obs: usize,
    weights: Option<&[f64]>,
    is_fweight: bool,
    clusters: Option<(&[usize], usize)>,
    n_eff: f64,
) -> Vec<f64> {
    if k == 0 || n_obs == 0 {
        return vec![0.0; k * k];
    }
    let mut meat = vec![0.0; k * k];
    let factor = match clusters {
        Some((ids, g)) => {
            let mut sums = vec![0.0; g * k];
            for i in 0..n_obs {
                let wi = weights.map_or(1.0, |w| w[i]);
                let gi = ids[i];
                let s = &scores[i * k..(i + 1) * k];
                for a in 0..k {
                    sums[gi * k + a] += wi * s[a];
                }
            }
            for gi in 0..g {
                let u = &sums[gi * k..(gi + 1) * k];
                for a in 0..k {
                    for c in 0..k {
                        meat[a * k + c] += u[a] * u[c];
                    }
                }
            }
            if g <= 1 {
                0.0
            } else {
                (g as f64) / ((g - 1) as f64)
            }
        }
        None => {
            for i in 0..n_obs {
                let wi = weights.map_or(1.0, |w| w[i]);
                let ci = if is_fweight { wi } else { wi * wi };
                let s = &scores[i * k..(i + 1) * k];
                for a in 0..k {
                    let f = ci * s[a];
                    for c in 0..k {
                        meat[a * k + c] += f * s[c];
                    }
                }
            }
            if n_eff > 1.0 {
                n_eff / (n_eff - 1.0)
            } else {
                0.0
            }
        }
    };
    let tmp = matmul_sq(bread, &meat, k);
    let mut v = matmul_sq(&tmp, bread, k);
    for x in &mut v {
        *x *= factor;
    }
    symmetrize(&mut v, k);
    v
}

// =============================================================================================
// Numerical derivatives & full-space evaluation wrapper
// =============================================================================================

struct FullEval {
    /// Objective value in *maximization* orientation (`+f` for max, `-f` for min). It is not a number
    /// where the evaluator returns derivatives without it: a fit can end there, but not go on.
    val: f64,
    /// Gradient in *maximization* orientation (`k`).
    grad: Vec<f64>,
    /// Hessian in *maximization* orientation (`k x k`), present when `todo >= 2`.
    hess: Option<Vec<f64>>,
    /// Per-observation scores `(n_obs, n_obs * k)` in *maximization* orientation, if available.
    scores: Option<(usize, Vec<f64>)>,
    /// Weighted/unweighted OPG (`k x k`), if available.
    opg: Option<Vec<f64>>,
}

impl FullEval {
    /// This pass, with the scores of an `earlier` one at the same point where it has none.
    fn or_scores(mut self, earlier: Self) -> Self {
        if self.scores.is_none() {
            (self.scores, self.opg) = (earlier.scores, earlier.opg);
        }
        self
    }
}

struct Driver<'a, E, Ev: OptEvaluator<E>> {
    eval: &'a mut Ev,
    sign: f64,
    k: usize,
    evals: [usize; 3],
    _marker: std::marker::PhantomData<E>,
}

impl<'a, E, Ev: OptEvaluator<E>> Driver<'a, E, Ev> {
    fn new(eval: &'a mut Ev, maximize: bool) -> Self {
        let k = eval.dim();
        Self {
            eval,
            sign: if maximize { 1.0 } else { -1.0 },
            k,
            evals: [0; 3],
            _marker: std::marker::PhantomData,
        }
    }

    fn eval_value(&mut self, b: &[f64]) -> Result<Option<f64>, E> {
        self.evals[0] += 1;
        let out = self.eval.eval(b, 0)?;
        Ok(out.value.filter(|v| v.is_finite()).map(|v| self.sign * v))
    }

    /// The point `theta`; its value is not a number where the evaluator has none.
    fn at(&mut self, cns: Option<&ConstraintSystem>, theta: Vec<f64>) -> Result<Point, E> {
        let b = cns.map_or_else(|| theta.clone(), |c| c.expand(&theta));
        let val = self.eval_value(&b)?.unwrap_or(f64::NAN);
        Ok(Point { theta, b, val })
    }

    /// Stata's search along `d`. The step `first * d` is halved until nothing is lost, up to `halvings`
    /// times. If it was good at once, it is made longer by `more`, twice that and so on while that gains.
    ///
    /// Black-box Stata 19.5: the last halving comes too late, even if it gains. The error is the value
    /// there, not a number if there is none.
    fn search(
        &mut self,
        cns: Option<&ConstraintSystem>,
        from: &Point,
        d: &[f64],
        [first, mut more]: [f64; 2],
        halvings: usize,
    ) -> Result<Result<Point, f64>, E> {
        let ahead = |from: &[f64], length: f64| {
            let steps = from.iter().zip(d);
            steps.map(|(t, x)| t + length * x).collect::<Vec<f64>>()
        };
        let mut best = self.at(cns, ahead(&from.theta, first))?;
        let mut halved = 0;
        let least = from.val;
        while halved < halvings && (best.val.is_nan() || least.is_nan() || best.val < least) {
            halved += 1;
            let ends = best.theta.iter().zip(&from.theta);
            best = self.at(cns, ends.map(|(x, t)| 0.5 * (x + t)).collect())?;
        }
        if halved == halvings {
            return Ok(Err(best.val));
        }
        if halved > 0 {
            return Ok(Ok(best));
        }
        loop {
            // Black-box: the pieces are added one after another, which decides the last bit.
            let next = self.at(cns, ahead(&best.theta, more))?;
            if next.val.is_nan() || next.val <= best.val {
                return Ok(Ok(best));
            }
            best = next;
            more *= 2.0;
        }
    }

    /// Why there is no value with derivatives.
    fn lost(&self) -> (i32, &'static str) {
        let no_steps = self.eval.stuck().is_some();
        if no_steps {
            (5, NO_DERIVATIVES)
        } else {
            NO_VALUE
        }
    }

    /// Finite-difference observation-level scores (`n_obs x k`) when `eval_obs_values` is available.
    fn num_scores(&mut self, b: &[f64]) -> Result<Option<(usize, Vec<f64>)>, E> {
        if let Some((n_obs, mut scores)) = self.eval.scores(b)? {
            scores.iter_mut().for_each(|x| *x *= self.sign);
            return Ok(Some((n_obs, scores)));
        }
        let Some(v0) = self.eval.eval_obs_values(b)? else {
            return Ok(None);
        };
        let n_obs = v0.len();
        if n_obs == 0 {
            return Ok(None);
        }
        let mut scores = vec![0.0; n_obs * self.k];
        let mut work = b.to_vec();
        for j in 0..self.k {
            let h = 1e-5 * b[j].abs().max(1.0);
            work[j] = b[j] + h;
            let vp = self.eval.eval_obs_values(&work)?;
            work[j] = b[j] - h;
            let vm = self.eval.eval_obs_values(&work)?;
            work[j] = b[j];
            match (vp, vm) {
                (Some(p), Some(m)) if p.len() == n_obs && m.len() == n_obs => {
                    for i in 0..n_obs {
                        scores[i * self.k + j] = self.sign * (p[i] - m[i]) / (2.0 * h);
                    }
                }
                (Some(p), _) if p.len() == n_obs => {
                    for i in 0..n_obs {
                        scores[i * self.k + j] = self.sign * (p[i] - v0[i]) / h;
                    }
                }
                (_, Some(m)) if m.len() == n_obs => {
                    for i in 0..n_obs {
                        scores[i * self.k + j] = self.sign * (v0[i] - m[i]) / h;
                    }
                }
                _ => {}
            }
        }
        Ok(Some((n_obs, scores)))
    }

    /// Finite-difference Hessian at `b`: central differences of the analytical gradient.
    fn num_hess(&mut self, b: &[f64]) -> Result<Vec<f64>, E> {
        let k = self.k;
        let mut h_mat = vec![0.0; k * k];
        let mut work = b.to_vec();
        let (mut above, mut below) = (None, None);
        for j in 0..k {
            let step = (b[j].abs() + 1e-4) * 1e-4; // as in Stata
            work[j] = b[j] + step;
            above = self.eval.eval_side(&work, above)?;
            work[j] = b[j] - step;
            below = self.eval.eval_side(&work, below)?;
            work[j] = b[j];
            self.evals[1] += 2;
            if let (Some(gp), Some(gm)) = (&above, &below)
                && gp.len() == k
                && gm.len() == k
            {
                for i in 0..k {
                    h_mat[i * k + j] = self.sign * (gp[i] - gm[i]) / (2.0 * step);
                }
            }
        }
        symmetrize(&mut h_mat, k);
        Ok(h_mat)
    }

    fn eval_full(
        &mut self,
        b: &[f64],
        need_hess: bool,
        need_scores: bool,
    ) -> Result<Option<FullEval>, E> {
        let req_todo: u8 = if need_hess && self.eval.has_hess() {
            2
        } else if self.eval.has_grad() {
            1
        } else {
            0
        };
        self.evals[req_todo as usize] += 1;
        let out = self.eval.eval(b, req_todo)?;
        let val = match out.value.filter(|v| v.is_finite()) {
            Some(v) => self.sign * v,
            None if out.grad.is_some() && out.hess.is_some() => f64::NAN,
            None => return Ok(None),
        };

        // Missing elements stay here and in the Hessian: the search deals with them as Stata does
        let Some(mut grad) = out.grad.filter(|g| g.len() == self.k) else {
            return Ok(None);
        };
        for x in &mut grad {
            *x *= self.sign;
        }

        let hess = if need_hess {
            match out.hess {
                Some(mut h) if h.len() == self.k * self.k => {
                    for x in &mut h {
                        *x *= self.sign;
                    }
                    symmetrize(&mut h, self.k);
                    Some(h)
                }
                _ => Some(self.num_hess(b)?),
            }
        } else {
            None
        };

        let scores = match out.scores {
            Some((n_obs, mut sc)) if sc.len() == n_obs * self.k => {
                for x in &mut sc {
                    *x *= self.sign;
                }
                Some((n_obs, sc))
            }
            _ if need_scores => self.num_scores(b)?,
            _ => None,
        };

        let opg = out.opg.or_else(|| {
            scores
                .as_ref()
                .map(|(n_obs, sc)| self.eval.compute_opg(sc, *n_obs))
        });

        Ok(Some(FullEval {
            val,
            grad,
            hess,
            scores,
            opg,
        }))
    }
}

/// Error code and text where a fit meets a point without a value.
const NO_VALUE: (i32, &str) = (
    7,
    "cannot compute an improvement -- discontinuous region encountered",
);

/// A point of the search in the free parameters `theta`, with all parameters and the value there.
#[derive(Clone)]
struct Point {
    theta: Vec<f64>,
    b: Vec<f64>,
    val: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn identity(q: usize) -> Vec<f64> {
    (0..q * q)
        .map(|i| f64::from(u8::from(i % (q + 1) == 0)))
        .collect()
}

/// The inverse of a negated Hessian (or of outer products of scores), and whether that passes for
/// definite: by the pivot rule of `invsym()`, where a zero on the diagonal does not count. A matrix
/// with missing elements has no inverse.
fn curvature_inverse(info: &[f64], q: usize, sweeps: Sweeps) -> (Vec<f64>, bool) {
    if info.iter().any(|x| !x.is_finite()) {
        return (vec![f64::NAN; q * q], false);
    }
    let (inv, rank) = sym_invsym_pivoted(info, q, sweeps);
    let informed = (0..q).filter(|&i| info[i * q + i] != 0.0).count();
    (inv, rank >= informed)
}

/// Modified Marquardt: the diagonal grows, more each time, until the matrix passes for definite.
fn marquardt_inverse(mut info: Vec<f64>, q: usize, sweeps: Sweeps) -> Vec<f64> {
    let mut grow = 1.1;
    loop {
        for x in info.iter_mut().step_by(q + 1) {
            *x += grow * x.abs();
        }
        let (inv, definite) = curvature_inverse(&info, q, sweeps);
        if definite || grow > 1e14 {
            return inv;
        }
        grow *= 2.0;
    }
}

/// The two directions of `singularHmethod(hybrid)`: a Newton step among the eigenvectors whose
/// eigenvalues are clearly positive, and the gradient among the others.
fn hybrid_directions(info: &[f64], g: &[f64], q: usize) -> [Vec<f64>; 2] {
    let (values, vectors) = sym_eigen_jacobi(info, q);
    let top = values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut out = [vec![0.0; q], vec![0.0; q]];
    for (c, &value) in values.iter().enumerate() {
        let along: f64 = (0..q).map(|r| vectors[r * q + c] * g[r]).sum();
        let positive = value > 1e-7 * top;
        let (part, size) = if positive {
            (0, along / value)
        } else {
            (1, along)
        };
        for r in 0..q {
            out[part][r] += vectors[r * q + c] * size;
        }
    }
    out
}

/// The `bfgs` or `dfp` update of the inverse `h` for a step `s` that took the gradient from `g0` to
/// `g`. With `y = g0 - g`, there is none when `s'y * y'hy` is less than `1e-8` of `s's * y'y`.
///
/// Black-box Stata 19.5: with `exact`, the order of the operations gives the bits of its matrix. They
/// count, because a search that gains nothing ends with the last bit of the value.
fn quasi_newton_update(
    h: &mut [f64],
    s: &[f64],
    [g0, g]: [&[f64]; 2],
    bfgs: bool,
    exact: bool,
) -> bool {
    let q = s.len();
    let y: Vec<f64> = g0.iter().zip(g).map(|(a, b)| a - b).collect();
    let hy = mat_vec(h, &y, q);
    let (sy, yhy) = (dot(s, &y), dot(&y, &hy));
    let least = 1e-8 * dot(s, s) * dot(&y, &y);
    if sy == 0.0 || yhy == 0.0 || (sy * yhy).abs() < least {
        return false;
    }
    let ahead: Vec<f64> = s.iter().map(|x| x / sy).collect();
    let back: Vec<f64> = hy.iter().map(|x| x / yhy).collect();
    let u: Vec<f64> = ahead.iter().zip(&back).map(|(a, b)| a - b).collect();
    let cell = |r: usize, c: usize| {
        let extra = if bfgs { yhy * u[r] * u[c] } else { 0.0 };
        h[r * q + c] + s[r] * ahead[c] - (hy[r] * back[c] - extra)
    };
    let plain = |r: usize, c: usize| {
        let change = if bfgs {
            (1.0 + yhy / sy) * s[r] * s[c] / sy - (hy[r] * s[c] + s[r] * hy[c]) / sy
        } else {
            s[r] * s[c] / sy - hy[r] * hy[c] / yhy
        };
        h[r * q + c] + change
    };
    let mean = |i: usize| (cell(i / q, i % q) + cell(i % q, i / q)) / 2.0;
    let next: Vec<f64> = (0..q * q)
        .map(|i| if exact { mean(i) } else { plain(i / q, i % q) })
        .collect();
    let usable = next.iter().all(|x| x.is_finite());
    if usable {
        h.copy_from_slice(&next);
    }
    usable
}

/// Evaluate an optimization problem once at `b0` without iterating (backs `optimize_evaluate()`).
pub fn evaluate_once<E, Ev: OptEvaluator<E>>(
    eval: &mut Ev,
    b0: &[f64],
    cfg: &OptConfig,
) -> Result<OptResult, E> {
    if eval.has_grad() {
        return evaluate_with_gradient(eval, b0, cfg);
    }
    evaluate_with_gradient(&mut ValueOnly::new(eval, cfg), b0, cfg)
}

fn evaluate_with_gradient<E, Ev: OptEvaluator<E>>(
    eval: &mut Ev,
    b0: &[f64],
    cfg: &OptConfig,
) -> Result<OptResult, E> {
    let k = eval.dim();
    if b0.len() != k {
        return Ok(OptResult::failure(
            b0.to_vec(),
            k,
            f64::NAN,
            [0; 3],
            111,
            3498,
            "initial parameter vector length mismatch",
        ));
    }
    let b = match &cfg.constraints {
        Some(cns) => {
            let theta = cns.project_point(b0);
            cns.expand(&theta)
        }
        None => b0.to_vec(),
    };
    let need_scores = eval.has_scores();
    let mut drv = Driver::new(eval, cfg.maximize);
    let found = drv.eval_full(&b, true, need_scores)?;
    let Some(fe) = found.filter(|f| !f.val.is_nan()) else {
        // No derivatives, and a value at most, are no error
        return Ok(OptResult {
            value: drv.eval.stuck().unwrap_or(f64::NAN),
            v_oim: vec![f64::NAN; k * k],
            ..OptResult::failure(b, k, f64::NAN, drv.evals, 0, 0, "")
        });
    };
    let sign = drv.sign;
    let hess_max = fe.hess.unwrap_or_else(|| vec![0.0; k * k]);
    let neg_h_full: Vec<f64> = hess_max.iter().map(|&x| -x).collect();
    let (mut v_oim, rank_oim) = compute_v_from_info(&neg_h_full, k, cfg);
    if hess_max.iter().any(|x| x.is_nan()) {
        v_oim.fill(f64::NAN);
    }
    let (v_opg, rank_opg) = match &fe.opg {
        Some(opg) => {
            let (v, rk) = compute_v_from_info(opg, k, cfg);
            (Some(v), rk)
        }
        None => (None, 0),
    };
    let value = sign * fe.val;
    let raw_grad: Vec<f64> = fe.grad.iter().map(|&x| sign * x).collect();
    let grad = match &cfg.constraints {
        Some(c) => c.project_tangent_grad(&raw_grad),
        None => raw_grad,
    };
    let hess: Vec<f64> = hess_max.iter().map(|&x| sign * x).collect();
    let scores = fe.scores.map(|(n, mut sc)| {
        if sign < 0.0 {
            for x in &mut sc {
                *x = -*x;
            }
        }
        (n, sc)
    });
    Ok(OptResult {
        params: b,
        value,
        value0: f64::NAN,
        grad,
        hess,
        scores,
        v_oim,
        v_opg,
        rank_oim,
        rank_opg,
        iterations: 0,
        converged: false,
        ilog: vec![value],
        evaluations: drv.evals,
        error_code: 0,
        return_code: 0,
        error_text: String::new(),
    })
}

fn compute_v_from_info(info_full: &[f64], k: usize, cfg: &OptConfig) -> (Vec<f64>, usize) {
    if info_full.iter().any(|x| !x.is_finite()) {
        return (vec![0.0; k * k], 0);
    }
    match &cfg.constraints {
        Some(c) => {
            if c.q == 0 {
                return (vec![0.0; k * k], 0);
            }
            let info_red = c.project_sym(info_full);
            let (v_red, rk) = sym_invsym_pivoted(&info_red, c.q, cfg.sweeps);
            (c.lift_sym(&v_red), rk)
        }
        None => sym_invsym_pivoted(info_full, k, cfg.sweeps),
    }
}

/// Maximize or minimize `eval` starting from `b0` using `cfg.schedule` (`nr`/`bfgs`/`dfp`/`bhhh`).
pub fn optimize_derivative<E, Ev: OptEvaluator<E>>(
    eval: &mut Ev,
    b0: &[f64],
    cfg: &OptConfig,
) -> Result<OptResult, E> {
    let again = eval.looks_again();
    if eval.has_grad() {
        return optimize_with_gradient(eval, b0, cfg, again);
    }
    optimize_with_gradient(&mut ValueOnly::new(eval, cfg), b0, cfg, again)
}

#[allow(clippy::too_many_lines)]
fn optimize_with_gradient<E, Ev: OptEvaluator<E>>(
    eval: &mut Ev,
    b0: &[f64],
    cfg: &OptConfig,
    again: bool,
) -> Result<OptResult, E> {
    let k = eval.dim();
    if k == 0 || b0.len() != k {
        return Ok(OptResult::failure(
            b0.to_vec(),
            k,
            f64::NAN,
            [0; 3],
            111,
            3498,
            "initial parameter vector missing or nonconformable",
        ));
    }
    if cfg.schedule.uses_bhhh() && !eval.has_scores() {
        return Ok(OptResult::failure(
            b0.to_vec(),
            k,
            f64::NAN,
            [0; 3],
            111,
            3498,
            "technique(bhhh) requires observation-level evaluator (lf/gf)",
        ));
    }

    let q = cfg.constraints.as_ref().map_or(k, |c| c.q);
    let theta = match &cfg.constraints {
        Some(c) => c.project_point(b0),
        None => b0.to_vec(),
    };
    let expand = |th: &[f64]| -> Vec<f64> {
        match &cfg.constraints {
            Some(c) => c.expand(th),
            None => th.to_vec(),
        }
    };
    let project_grad = |g: &[f64]| -> Vec<f64> {
        match &cfg.constraints {
            Some(c) => c.project_grad(g),
            None => g.to_vec(),
        }
    };
    let project_sym = |m: &[f64]| -> Vec<f64> {
        match &cfg.constraints {
            Some(c) => c.project_sym(m),
            None => m.to_vec(),
        }
    };

    let b = expand(&theta);
    let init_tech = cfg.schedule.technique_at(1);
    let init_need_hess = init_tech == OptTechnique::Nr;
    let init_need_scores = init_tech == OptTechnique::Bhhh;
    let mut drv = Driver::new(eval, cfg.maximize);
    let first = if q == 0 {
        // Nothing is left to choose: Stata takes the value alone
        drv.evals[0] += 1;
        let value = drv.eval.eval(&b, 0)?.value;
        value.filter(|v| v.is_finite()).map(|v| FullEval {
            val: drv.sign * v,
            grad: vec![0.0; k],
            hess: None,
            scores: None,
            opg: None,
        })
    } else {
        drv.eval_full(&b, init_need_hess, init_need_scores)?
    };
    let Some(mut cur) = first.filter(|f| !f.val.is_nan()) else {
        let (value, code, rc, text) = match drv.eval.stuck() {
            Some(value) => (value, 5, 430, NO_DERIVATIVES),
            None => (f64::NAN, 1, 1400, "initial values not feasible"),
        };
        return Ok(OptResult {
            value,
            ..OptResult::failure(b, k, f64::NAN, drv.evals, code, rc, text)
        });
    };
    let sign = drv.sign;
    let value0 = sign * cur.val;
    let mut ilog = vec![value0];

    // Fully constrained (q == 0): point is uniquely determined.
    if q == 0 {
        return Ok(OptResult {
            params: b,
            value: value0,
            value0,
            grad: cur.grad,
            hess: vec![0.0; k * k],
            scores: None,
            v_oim: vec![0.0; k * k],
            v_opg: drv.eval.has_scores().then(|| vec![0.0; k * k]),
            rank_oim: 0,
            rank_opg: 0,
            iterations: 0,
            converged: true,
            ilog,
            evaluations: drv.evals,
            error_code: 0,
            return_code: 0,
            error_text: String::new(),
        });
    }

    // As decoded from the points at which Stata runs an evaluator. An iteration starts with
    // the matrix of its technique, tells by it whether the last one has converged, and takes a step.
    let cns = cfg.constraints.as_ref();
    let negated = |hess: &Option<Vec<f64>>| -> Vec<f64> {
        let full = hess.as_ref().map(|h| h.iter().map(|x| -x).collect());
        project_sym(&full.unwrap_or_else(|| vec![0.0; k * k]))
    };
    let scaled = |inverse: &[f64], g: &[f64]| dot(&mat_vec(inverse, g, q), g).abs();
    let mut at = Point {
        theta,
        b,
        val: cur.val,
    };
    let mut g_red = project_grad(&cur.grad);
    // The inverse that the last step was taken with: `bfgs` and `dfp` go on from it
    let mut inverse = identity(q);
    // The last step, the gradient before it, and whether little changed
    let mut last: Option<(Vec<f64>, Vec<f64>, bool)> = None;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut gain_rate = 0.01f64;
    let (mut failed_updates, mut stays) = (0, 0);

    let mut stopped = loop {
        let tech = cfg.schedule.technique_at(iterations + 1);
        let (mut info, mut definite) = (Vec::new(), true);
        match tech {
            OptTechnique::Nr => info = negated(&cur.hess),
            OptTechnique::Bhhh => {
                info = project_sym(&cur.opg.clone().unwrap_or_else(|| vec![0.0; k * k]));
            }
            OptTechnique::Bfgs | OptTechnique::Dfp => {
                if let Some((step, g0, _)) = &last {
                    if inverse[0].is_nan() {
                        break Some((9, "Hessian could not be updated -- Hessian is unstable"));
                    }
                    let bfgs = tech == OptTechnique::Bfgs;
                    let exact = drv.eval.exact_updates();
                    if !quasi_newton_update(&mut inverse, step, [g0, &g_red], bfgs, exact) {
                        inverse = identity(q);
                        failed_updates += 1;
                    }
                    if failed_updates > 10 {
                        let text = "cannot compute an improvement -- flat region encountered";
                        break Some((8, text));
                    }
                }
            }
        }
        if !info.is_empty() {
            (inverse, definite) = curvature_inverse(&info, q, cfg.sweeps);
        }

        if last.as_ref().is_some_and(|(_, _, little)| *little) {
            let mut size = scaled(&inverse, &g_red);
            let mut near = definite && size < cfg.nrtol;
            if near && tech != OptTechnique::Nr && !cfg.ignore_nrtol {
                // The true Hessian has to agree
                if cur.hess.is_none() {
                    let Some(full) = drv.eval_full(&at.b, true, false)? else {
                        break Some(drv.lost());
                    };
                    cur = full.or_scores(cur);
                }
                let (true_inverse, definite) =
                    curvature_inverse(&negated(&cur.hess), q, cfg.sweeps);
                size = scaled(&true_inverse, &project_grad(&cur.grad));
                near = definite && size < cfg.nrtol;
            }
            if (near || cfg.ignore_nrtol) && drv.eval.settled(&at.b, &cur.grad) {
                converged = true;
                break None;
            }
            if size.is_nan() {
                iterations -= 1; // the last one found no direction
                break Some((4, "Hessian is not negative semidefinite"));
            }
        }
        if stays > 2 && cfg.schedule.entries.len() == 1 && !info.is_empty() {
            // Nothing can change any more, and Stata goes on like this to the last iteration
            let more = (cfg.max_iter - iterations).min(20);
            ilog.extend(vec![sign * cur.val; more]);
            iterations = cfg.max_iter;
        }
        if iterations >= cfg.max_iter {
            break None;
        }
        drv.eval.check_cancel()?;

        // Where the curvature does not tell how far to go, a step aims at a share of the value
        let share = gain_rate * at.val.abs();
        let lengths = |d: &[f64]| {
            let slope = dot(d, &g_red);
            [if slope == 0.0 { 0.0 } else { share / slope }; 2]
        };
        let found = if inverse[0].is_nan() {
            None
        } else if definite {
            let d = mat_vec(&inverse, &g_red, q);
            drv.search(cns, &at, &d, [1.0, 0.125], 60)?.ok()
        } else if cfg.singular_h == SingularHMethod::ModifiedMarquardt {
            inverse = marquardt_inverse(info, q, cfg.sweeps);
            let d = mat_vec(&inverse, &g_red, q);
            drv.search(cns, &at, &d, lengths(&d), 60)?.ok()
        } else {
            let [newton, rest] = hybrid_directions(&info, &g_red, q);
            let first = match newton.iter().any(|x| *x != 0.0) {
                true => drv.search(cns, &at, &newton, [1.0, 0.125], 60)?,
                false => Err(at.val),
            };
            // Black-box: after a first search in vain, the second one has to reach its last value
            let from = match &first {
                Ok(point) => point.clone(),
                Err(val) => Point {
                    val: *val,
                    ..at.clone()
                },
            };
            let second = drv.search(cns, &from, &rest, lengths(&rest), 10)?;
            second.or(first).ok()
        };
        let found_none = found.is_none();
        let mut next = found.unwrap_or_else(|| at.clone());
        let following = cfg.schedule.technique_at(iterations + 2);
        let need_hess = following == OptTechnique::Nr;
        let need_scores = following == OptTechnique::Bhhh;
        let new = drv.eval_full(&next.b, need_hess, need_scores)?;
        let Some(new) = new.filter(|f| !f.val.is_nan()) else {
            next.val = drv.eval.stuck().map_or(f64::NAN, |value| sign * value);
            at = next;
            break Some(drv.lost());
        };

        iterations += 1;
        ilog.push(sign * new.val);
        let gain = new.val - at.val;
        let moved = (next.b.iter().zip(&at.b))
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0f64, f64::max);
        let little = moved <= cfg.ptol || gain.abs() / (at.val.abs() + 1.0) <= cfg.vtol;
        if iterations > 1 {
            let rate = 0.1 * gain / at.val.abs();
            gain_rate = if rate.is_nan() {
                0.01
            } else {
                rate.clamp(1e-8, 0.01)
            };
        }
        if found_none {
            // Black-box: Stata goes on from this value. It is another one if the evaluator has a memory.
            next.val = new.val;
        }
        stays = if moved == 0.0 { stays + 1 } else { 0 };
        let step = next.theta.iter().zip(&at.theta).map(|(n, o)| n - o);
        let step = step.collect();
        last = Some((
            step,
            std::mem::replace(&mut g_red, project_grad(&new.grad)),
            little,
        ));
        (at, cur) = (next, new);
    };
    let Point { b, val, .. } = at;

    // Final exact full-space derivatives (Hessian + scores if available) at converged b. Black-box: Stata
    // takes them anew, which an evaluator with a memory notices, unless `nr` is the only technique or
    // the last test has just passed with them.
    let tested_by_nr = cfg.schedule.technique_at(iterations + 1) == OptTechnique::Nr;
    let anew = match cfg.schedule.entries[..] {
        [_] => !converged && !tested_by_nr,
        _ => !converged || tested_by_nr,
    };
    if stopped.is_none() && (cur.hess.is_none() || anew && again) {
        if let Some(mut final_fe) = drv.eval_full(&b, true, false)? {
            if final_fe.val.is_nan() && cfg.schedule.is_pure_bhhh() {
                // Without the Hessian, which `bhhh` does not need, there is a value
                (final_fe.val, final_fe.grad) = (cur.val, std::mem::take(&mut cur.grad));
            }
            cur = final_fe.or_scores(cur);
        } else if drv.eval.stuck().is_some() {
            stopped = Some(drv.lost());
        }
    }
    let outward = |g: &[f64]| -> Vec<f64> {
        let raw: Vec<f64> = g.iter().map(|x| sign * x).collect();
        cns.map_or_else(|| raw.clone(), |c| c.project_tangent_grad(&raw))
    };
    if let Some((code, text)) = stopped {
        return Ok(OptResult {
            value: sign * val,
            grad: outward(&cur.grad),
            iterations,
            ilog,
            ..OptResult::failure(b, k, value0, drv.evals, code, 430, text)
        });
    }
    if drv.eval.has_scores() && cur.scores.is_none() {
        cur.scores = drv.num_scores(&b)?;
        let scores = cur.scores.as_ref();
        cur.opg = scores.map(|(n_obs, sc)| drv.eval.compute_opg(sc, *n_obs));
    }

    let hess_max = cur.hess.unwrap_or_else(|| vec![0.0; k * k]);
    let neg_h_full: Vec<f64> = hess_max.iter().map(|&x| -x).collect();
    let (v_oim, rank_oim) = compute_v_from_info(&neg_h_full, k, cfg);
    let (v_opg, rank_opg) = match &cur.opg {
        Some(opg) => {
            let (v, rk) = compute_v_from_info(opg, k, cfg);
            (Some(v), rk)
        }
        None => (None, 0),
    };

    let value = sign * cur.val;
    let grad = outward(&cur.grad);
    let hess: Vec<f64> = hess_max.iter().map(|&x| sign * x).collect();
    let scores = cur.scores.map(|(n, mut sc)| {
        if sign < 0.0 {
            for x in &mut sc {
                *x = -*x;
            }
        }
        (n, sc)
    });

    Ok(OptResult {
        params: b,
        value,
        value0,
        grad,
        hess,
        scores,
        v_oim,
        v_opg,
        rank_oim,
        rank_opg,
        iterations,
        converged,
        ilog,
        evaluations: drv.evals,
        error_code: 0,
        return_code: 0,
        error_text: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `a * b` for `n x k` and `k x m`, every cell a sum from the first term to the last.
    fn product(
        a: &[f64],
        b: impl Fn(usize, usize) -> f64,
        (n, k, m): (usize, usize, usize),
    ) -> Vec<f64> {
        let cell = |i: usize| (0..k).fold(0.0, |s, j| s + a[i / m * k + j] * b(j, i % m));
        (0..n * m).map(cell).collect()
    }

    #[test]
    fn products_with_the_basis_of_constraints_are_plain_sums() {
        let mut state = 7u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as f64 / f64::from(1u32 << 30) - 1.0
        };
        for round in 0..400 {
            let (k, m) = (1 + round % 9, round % 4);
            // Some constraints name two parameters, some many of them
            let few = round % 3 > 0;
            let cns: Vec<f64> = (0..m * (k + 1))
                .map(|i| {
                    if i % (k + 1) == k || (few && next() > -0.5) {
                        0.0
                    } else {
                        next()
                    }
                })
                .collect();
            let system = ConstraintSystem::from_cns_matrix(&cns, m, k).unwrap();
            let q = system.q;
            let t = &system.t_mat;
            let transposed: Vec<f64> = (0..q * k).map(|i| t[i % k * q + i / k]).collect();
            let mut matrix = |n: usize| -> Vec<f64> {
                let mut cells: Vec<f64> = (0..n * n)
                    .map(|_| [next(), 0.0, -0.0, next() * 1e200][(next().abs() * 4.0) as usize % 4])
                    .collect();
                if round % 5 == 4 && n > 0 {
                    cells[round % (n * n)] = [f64::INFINITY, f64::NAN, f64::MAX][round % 3];
                }
                cells
            };
            let bits = |cells: &[f64]| -> Vec<Option<u64>> {
                cells
                    .iter()
                    .map(|x| (!x.is_nan()).then_some(x.to_bits()))
                    .collect()
            };
            let full = matrix(k);
            let half = product(&full, |j, c| t[j * q + c], (k, k, q));
            let mut reduced = product(&transposed, |j, c| half[j * q + c], (q, k, q));
            symmetrize(&mut reduced, q);
            assert_eq!(
                bits(&system.project_sym(&full)),
                bits(&reduced),
                "round {round}"
            );
            let free = matrix(q);
            let half = product(t, |j, c| free[j * q + c], (k, q, q));
            let mut lifted = product(&half, |j, c| transposed[j * k + c], (k, q, k));
            symmetrize(&mut lifted, k);
            assert_eq!(
                bits(&system.lift_sym(&free)),
                bits(&lifted),
                "round {round}"
            );
        }
    }

    struct Quadratic {
        target: Vec<f64>,
        weights: Vec<f64>,
        provide_grad: bool,
        provide_hess: bool,
    }

    impl OptEvaluator<()> for Quadratic {
        fn dim(&self) -> usize {
            self.target.len()
        }
        fn has_grad(&self) -> bool {
            self.provide_grad
        }
        fn has_hess(&self) -> bool {
            self.provide_hess
        }
        fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, ()> {
            let k = self.dim();
            let val: f64 = (0..k)
                .map(|i| -self.weights[i] * (b[i] - self.target[i]).powi(2))
                .sum();
            let grad = if todo >= 1 && self.provide_grad {
                Some(
                    (0..k)
                        .map(|i| -2.0 * self.weights[i] * (b[i] - self.target[i]))
                        .collect(),
                )
            } else {
                None
            };
            let hess = if todo >= 2 && self.provide_hess {
                let mut h = vec![0.0; k * k];
                for i in 0..k {
                    h[i * k + i] = -2.0 * self.weights[i];
                }
                Some(h)
            } else {
                None
            };
            Ok(EvalOutput {
                value: Some(val),
                grad,
                hess,
                scores: None,
                opg: None,
            })
        }
    }

    /// The gradient is exactly zero at the start, or after the first step.
    #[test]
    fn a_zero_gradient_converges() {
        for tech in ["nr", "bfgs", "dfp"] {
            for start in [[2.0, -1.0], [3.0, -1.0]] {
                let mut q = Quadratic {
                    target: vec![2.0, -1.0],
                    weights: vec![1.0, 3.0],
                    provide_grad: true,
                    provide_hess: true,
                };
                let cfg = OptConfig {
                    schedule: TechniqueSchedule::parse(tech).unwrap(),
                    ..Default::default()
                };
                let res = optimize_derivative(&mut q, &start, &cfg).unwrap();
                assert!(res.converged && res.iterations <= 3, "{tech} {start:?}");
                assert!(res.evaluations.iter().sum::<usize>() < 20, "{tech}");
                assert_eq!(res.params, [2.0, -1.0], "{tech}");
                let cfg = OptConfig { max_iter: 0, ..cfg };
                let res = optimize_derivative(&mut q, &start, &cfg).unwrap();
                assert!(!res.converged && res.params == start, "{tech}");
            }
        }
    }

    /// `-w (a + b)^2 - 2 (c - 0.5)^2`, whose Hessian can pass for definite by rounding.
    struct Ridge {
        w: f64,
        hess: Option<Vec<f64>>,
    }

    impl OptEvaluator<()> for Ridge {
        fn dim(&self) -> usize {
            3
        }
        fn has_grad(&self) -> bool {
            true
        }
        fn has_hess(&self) -> bool {
            self.hess.is_some()
        }
        fn eval(&mut self, b: &[f64], _: u8) -> Result<EvalOutput, ()> {
            let (s, c, h) = (b[0] + b[1], b[2] - 0.5, -2.0 * self.w);
            Ok(EvalOutput {
                value: Some(-10.0 - self.w * s * s - 2.0 * c * c),
                grad: Some(vec![h * s, h * s, -4.0 * c]),
                hess: self.hess.clone(),
                scores: None,
                opg: None,
            })
        }
    }

    /// Neither a zero step nor a step to the mirror image may stand for the maximum. There, Stata goes
    /// on to the last iteration.
    #[test]
    fn a_singular_hessian_does_not_end_the_search() {
        let cfg = OptConfig {
            max_iter: 15,
            ..Default::default()
        };
        for provide_hess in [true, false] {
            for w in [1e-3, 0.1, 0.7, 3.0, 7.0, 100.0, 1e4, 3e5] {
                let h = -2.0 * w;
                let hess = provide_hess.then(|| vec![h, h, 0.0, h, h, 0.0, 0.0, 0.0, -4.0]);
                let run = |start: [f64; 3]| {
                    let hess = hess.clone();
                    optimize_derivative(&mut Ridge { w, hess }, &start, &cfg).unwrap()
                };
                for start in [[1.0, 1.0, 0.0], [-3.0, 1.0, 0.5], [0.3, 4.0, -2.0]] {
                    let res = run(start);
                    assert!(
                        (res.value + 10.0).abs() < 1e-9,
                        "{w} {start:?} {}",
                        res.value
                    );
                }
                let res = run([0.0, 0.0, 0.5]);
                assert!(!res.converged && res.iterations == 15, "{w}");
                assert_eq!((res.value, res.rank_oim), (-10.0, 2));
            }
        }
        // Half of the true Hessian, singular but for rounding, never converges: Stata's values
        let tiny = 0.5f64.powi(30);
        let hess = vec![-4.0, -4.0, 0.0, -4.0, -4.0 - tiny, 0.0, 0.0, 0.0, -4.0];
        let mut ridge = Ridge {
            w: 4.0,
            hess: Some(hess),
        };
        for (max_iter, value) in [
            (1, -10.0256),
            (3, -10.000480988813901),
            (15, -10.000000000000048),
        ] {
            let cfg = OptConfig {
                max_iter,
                ..cfg.clone()
            };
            let res = optimize_derivative(&mut ridge, &[1.0, 1.0, 0.5], &cfg).unwrap();
            assert_eq!((res.value, res.converged), (value, false));
        }
    }

    /// `-b^4 / 4`, without a value but with derivatives where `b` is below `gap`.
    struct Quartic {
        gap: f64,
        hess: bool,
    }

    impl OptEvaluator<()> for Quartic {
        fn dim(&self) -> usize {
            1
        }
        fn has_grad(&self) -> bool {
            true
        }
        fn has_hess(&self) -> bool {
            self.hess
        }
        fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, ()> {
            Ok(EvalOutput {
                value: (todo == 0 || b[0] >= self.gap).then(|| -b[0].powi(4) / 4.0),
                grad: (todo >= 1).then(|| vec![-b[0].powi(3)]),
                hess: (todo >= 2 && self.hess).then(|| vec![-3.0 * b[0].powi(2)]),
                scores: None,
                opg: None,
            })
        }
    }

    #[test]
    fn a_value_missing_with_derivatives_is_an_error() {
        for (gap, code) in [(101.0, 1400), (99.0, 430)] {
            let mut quartic = Quartic { gap, hess: true };
            let res = optimize_derivative(&mut quartic, &[100.0], &OptConfig::default());
            assert_eq!(res.unwrap().return_code, code);
        }
    }

    /// The step of Stata, `(|b| + 1e-4) * 1e-4`, shows in the error of the differences: its square.
    #[test]
    fn the_hessian_of_gradients_takes_statas_step() {
        let mut quartic = Quartic {
            gap: 0.0,
            hess: false,
        };
        let res = evaluate_once(&mut quartic, &[100.0], &OptConfig::default()).unwrap();
        let error = -res.hess[0] - 3.0 * 100.0f64.powi(2);
        assert!((error / 1.000_002e-4 - 1.0).abs() < 1e-2, "{error}");
    }

    /// The value rises where the first step has been halved so many times, and falls before that.
    struct Late {
        halvings: i32,
        curvature: Vec<f64>,
    }

    impl OptEvaluator<()> for Late {
        fn dim(&self) -> usize {
            self.curvature.len()
        }
        fn has_grad(&self) -> bool {
            true
        }
        fn has_hess(&self) -> bool {
            true
        }
        fn eval(&mut self, b: &[f64], _: u8) -> Result<EvalOutput, ()> {
            let size = dot(b, b).sqrt();
            let change = match size {
                0.0 => 0.0,
                _ if size <= 0.5f64.powi(self.halvings) => 1.0,
                _ => -1.0,
            };
            let q = self.dim();
            let cell = |i: usize| {
                if i.is_multiple_of(q + 1) {
                    -self.curvature[i / q]
                } else {
                    0.0
                }
            };
            Ok(EvalOutput {
                value: Some(change - 100.0),
                grad: Some(vec![1.0; q]),
                hess: Some((0..q * q).map(cell).collect()),
                scores: None,
                opg: None,
            })
        }
    }

    /// Black-box Stata 19.5: the 60th halving, or the 10th of the second search of `hybrid`, comes too
    /// late. If the first search of `hybrid` ends so, the second one has to reach its last value alone.
    #[test]
    fn the_last_halving_comes_too_late() {
        let small = |halvings: i32| 0.5f64.powi(halvings);
        for (halvings, curvature, hybrid, end, value) in [
            (59, vec![1.0], false, vec![small(59)], -99.0),
            (60, vec![1.0], false, vec![0.0], -100.0),
            (9, vec![-2.0], true, vec![small(9)], -99.0),
            (10, vec![-2.0], true, vec![0.0], -100.0),
            (59, vec![1.0, -1.0], true, vec![small(59), 0.0], -99.0),
            (60, vec![1.0, -1.0], true, vec![0.0, 0.0], -100.0),
            (61, vec![1.0, -1.0], true, vec![0.0, 1.0], -101.0),
        ] {
            let q = curvature.len();
            let mut late = Late {
                halvings,
                curvature,
            };
            let mut cfg = OptConfig {
                max_iter: 1,
                ..Default::default()
            };
            if hybrid {
                cfg.singular_h = SingularHMethod::Hybrid;
            }
            let res = optimize_derivative(&mut late, &vec![0.0; q], &cfg).unwrap();
            assert_eq!((res.params, res.value), (end, value), "{halvings} {q}");
        }
    }

    #[test]
    fn a_quasi_newton_update_needs_some_curvature() {
        // Two parameters on scales that are far apart need more of it
        let cases = [(5e-9, 1.0), (2e-8, 1.0), (0.5, 1e5), (0.5, 1e3)];
        for ((curvature, scale), updated) in cases.into_iter().zip([false, true, false, true]) {
            let start = vec![1.0, 0.0, 0.0, scale * scale];
            let mut h = start.clone();
            let (s, g) = ([1.0, scale], [-curvature, -curvature / scale]);
            let (mut rough, zero) = (h.clone(), [0.0; 2]);
            let done = quasi_newton_update(&mut h, &s, [&zero, &g], true, true);
            assert_eq!([done, h != start], [updated; 2]);
            // The other order of the operations differs in the last bits alone
            assert_eq!(
                quasi_newton_update(&mut rough, &s, [&zero, &g], true, false),
                updated
            );
            let far = |(a, b): (&f64, &f64)| (a - b).abs() > 1e-12 * scale * scale / curvature;
            assert!(!h.iter().zip(&rough).any(far), "{h:?} {rough:?}");
        }
    }

    #[test]
    fn nr_bfgs_dfp_and_constraints_converge_to_exact_optimum() {
        for tech in ["nr", "bfgs", "dfp", "bfgs 2 nr 2"] {
            let mut q = Quadratic {
                target: vec![2.0, -1.0],
                weights: vec![1.0, 3.0],
                provide_grad: true,
                provide_hess: true,
            };
            let cfg = OptConfig {
                schedule: TechniqueSchedule::parse(tech).unwrap(),
                ..OptConfig::default()
            };
            let res = optimize_derivative(&mut q, &[0.0, 0.0], &cfg).unwrap();
            assert!(res.converged, "tech={tech}");
            assert!((res.params[0] - 2.0).abs() < 1e-6, "tech={tech}");
            assert!((res.params[1] + 1.0).abs() < 1e-6, "tech={tech}");
            assert!((res.v_oim[0] - 0.5).abs() < 1e-6, "tech={tech}");
            assert!((res.v_oim[3] - 1.0 / 6.0).abs() < 1e-6, "tech={tech}");
        }

        // Constrained p1 + p2 = 0: exact optimum (1.25, -1.25), V_oim = (0.125, -0.125 \ -0.125, 0.125)
        let mut q = Quadratic {
            target: vec![2.0, -1.0],
            weights: vec![1.0, 3.0],
            provide_grad: false,
            provide_hess: false,
        };
        let cns = ConstraintSystem::from_cns_matrix(&[1.0, 1.0, 0.0], 1, 2).unwrap();
        let cfg = OptConfig {
            constraints: Some(cns),
            ..OptConfig::default()
        };
        let res = optimize_derivative(&mut q, &[0.0, 0.0], &cfg).unwrap();
        assert!(res.converged);
        assert!((res.params[0] - 1.25).abs() < 1e-6);
        assert!((res.params[1] + 1.25).abs() < 1e-6);
        assert!((res.v_oim[0] - 0.125).abs() < 1e-6);
        assert!((res.v_oim[1] + 0.125).abs() < 1e-6);
        assert!((res.v_oim[3] - 0.125).abs() < 1e-6);
    }
}
