use std::cmp::Ordering;
use std::sync::Arc;

use crate::dataset::ts_ops::{
    BoundTsRef, TsChain, TsReader, TsVarRef, eval_ts_chain, parse_op_chunk,
};
use crate::dataset::{
    BYTE_MISSING_BASE, ColumnData, DOUBLE_MISSING_BASE_BITS, INT_MISSING_BASE, LONG_MISSING_BASE,
    LiveSample, MAX_STATA_BYTE, MAX_STATA_DOUBLE, MAX_STATA_FLOAT, MAX_STATA_INT, MAX_STATA_LONG,
    MIN_STATA_BYTE, MIN_STATA_DOUBLE, MIN_STATA_FLOAT, MIN_STATA_INT, MIN_STATA_LONG, PackedDouble,
    StataNum, StataValue, StataVariable, StrLValue,
};
use crate::estimation::postest::{MATRIX_SCALAR_FUNCS, matching_close, split_top_commas};
use crate::runtime::str_expr::{self, BoundStrNum};
use crate::session::{SessionError, StataMissing, StataScalar, StataSession};
use rustata_mata::stdlib::elementary;
use rustata_mata::vmath;
use rustata_mata::wide::wide;

mod branches;
mod groups;
mod num_fns;
mod row_blocks;
mod row_numbers;

use branches::BlockRun;
use groups::{Groups, Piece};
pub(crate) use num_fns::{Density, DrawnExpr, SharedFn, draws};
pub(crate) use row_blocks::{DenseRows, RowBlock, count_on, push_rows};
pub(crate) use row_numbers::RowNumbers;

/// Parsed Stata expression AST reusable across all rows of a dataset.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(StataNum),
    Str(String),
    Ident(String),
    /// Time-series-operated variable (`L.x`, `D2.x`, `S.x`, `L.D.x`), evaluated on calendar
    /// time through the declared `tsset`/`xtset` layout.
    TsVar {
        chain: TsChain,
        var: String,
    },
    Subscript {
        name: String,
        index: Box<Expr>,
    },
    /// Estimation-result reference (`_b[x]`, `_se[eq:x]`, `_coef[1.g]`, `[eq]_b[x]`), kept as its
    /// source text and resolved against `e(b)` / `e(V)` when evaluated.
    Coef(String),
    Call {
        name: String,
        args: Vec<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Plus,
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

/// Group bounds for an active `by varlist:` / `bysort varlist:` prefix.
///
/// Stores, for every observation row of the dataset the prefix was prepared against, the
/// half-open `[start, end)` row range of the contiguous by-group containing that row. While a
/// context is installed on the session (see [`StataSession::set_by_group_context`]), expression
/// evaluation resolves `_n`, `_N`, and explicit subscripts `var[exp]` relative to the current
/// row's group, matching Stata's `by` semantics (`var[_n-1]` is missing in a group's first row and
/// `var[_N]` is the group's last row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByGroupContext {
    by_vars: Vec<String>,
    groups: Arc<Groups>,
}

impl ByGroupContext {
    /// Build a context over `n_obs` rows from ascending group start offsets (`0` must be the first
    /// start when `n_obs > 0`).
    pub fn from_group_starts(
        by_vars: Vec<String>,
        n_obs: usize,
        starts: &[usize],
    ) -> Result<Self, SessionError> {
        if n_obs == 0 && !starts.is_empty() {
            return Err(SessionError::runtime(
                198,
                "by-group starts supplied for an empty dataset",
            ));
        }
        if n_obs > 0 && starts.first() != Some(&0) {
            return Err(SessionError::runtime(
                198,
                "first by-group must start at row 0",
            ));
        }
        if starts.windows(2).any(|w| w[0] >= w[1]) || starts.iter().any(|&s| s >= n_obs) {
            return Err(SessionError::runtime(
                198,
                "by-group starts must be strictly increasing and inside the dataset",
            ));
        }
        Ok(Self {
            by_vars,
            groups: Arc::new(Groups::from_starts(starts, n_obs)),
        })
    }

    /// Partition the current row order of `session`'s dataset into contiguous runs of identical
    /// `by_vars` values (missing values group together). Sortedness is the caller's responsibility.
    pub fn from_contiguous_keys(
        session: &StataSession,
        by_vars: &[String],
    ) -> Result<Self, SessionError> {
        let dataset = session.dataset();
        let mut columns = Vec::with_capacity(by_vars.len());
        for name in by_vars {
            let var = dataset
                .variable(name)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
            columns.push(var);
        }
        let n_obs = dataset.n_obs();
        let cells = columns.iter().map(|var| var.cells_epoch()).collect();
        let groups = groups::remembered(cells, n_obs, || {
            let columns: Vec<&ColumnData> = columns.iter().map(|var| var.data()).collect();
            Groups::of_columns(&columns, n_obs)
        });
        Ok(Self {
            by_vars: by_vars.to_vec(),
            groups,
        })
    }

    #[must_use]
    pub fn by_vars(&self) -> &[String] {
        &self.by_vars
    }

    /// Number of observation rows this context was prepared for.
    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.groups.n_obs()
    }

    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.count()
    }

    /// Half-open `[start, end)` bounds of the group containing `row`.
    #[must_use]
    pub fn group_bounds(&self, row: usize) -> Option<(usize, usize)> {
        self.groups.bounds(row)
    }
}

/// Group bounds for `row` when a `by` context matching the live dataset is active.
pub(crate) fn active_group_bounds(
    session: &StataSession,
    row: Option<usize>,
) -> Option<(usize, usize)> {
    let ctx = session.by_group_context()?;
    if ctx.n_obs() != session.dataset().n_obs() {
        return None;
    }
    ctx.group_bounds(row?)
}

/// Parse a Stata expression string into an AST once for repeated evaluation across rows.
pub fn parse_expr(source: &str) -> Result<Expr, SessionError> {
    // Date/time literal pseudo-functions (`td(01jan2020)`, `tm(2020m1)`, ...).
    let source = &*crate::expr::rewrite_date_literals(source)?;
    let tokens = tokenize(source)?;
    if tokens.is_empty() {
        return Err(SessionError::syntax("empty expression"));
    }
    let mut parser = ExprParser {
        tokens,
        pos: 0,
        no_variables: false,
    };
    let ast = parser.parse_or()?;
    if parser.pos < parser.tokens.len() {
        return Err(SessionError::syntax(format!(
            "unexpected token {:?} in expression {source:?}",
            parser.tokens[parser.pos]
        )));
    }
    Ok(ast)
}

/// Evaluate a scalar expression string in `session` (no active observation row).
pub fn eval_scalar_expr(session: &StataSession, source: &str) -> Result<StataScalar, SessionError> {
    let ast = parse_expr(source)?;
    let val = eval_expr(&ast, session, None)?;
    Ok(stata_value_to_scalar(val))
}

#[cfg(test)]
thread_local! {
    pub(crate) static EVAL_EXPR_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Evaluate a parsed expression at optional 0-based observation index `row`.
pub fn eval_expr(
    expr: &Expr,
    session: &StataSession,
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    #[cfg(test)]
    EVAL_EXPR_CALLS.with(|calls| calls.set(calls.get() + 1));
    match expr {
        Expr::Num(n) => Ok(StataValue::Numeric(*n)),
        // A literal can carry escaped bytes expanded from a macro (see `crate::byte_text`).
        Expr::Str(s) => Ok(crate::byte_text::text_to_value(s.clone())),
        Expr::Ident(name) => resolve_identifier(session, name, row),
        Expr::TsVar { chain, var } => eval_ts_chain(session.dataset(), chain, var, row),
        Expr::Subscript { name, index } => {
            let idx_val = eval_expr(index, session, row)?;
            let idx_num = idx_val.as_num()?;
            let var = abbreviated_variable(session.dataset(), name)
                .ok()
                .flatten()
                .ok_or_else(|| SessionError::runtime(111, format!("{name} not found")))?;
            // Under an active `by` prefix, subscripts index observations within the current group.
            let (base, span) = match active_group_bounds(session, row) {
                Some((start, end)) => (start, end - start),
                None => (0, session.dataset().n_obs()),
            };
            let target_row = match idx_num {
                StataNum::Missing(_) => None,
                StataNum::Finite(v) => {
                    let trunc = v.trunc();
                    if trunc >= 1.0 && trunc <= span as f64 {
                        Some(base + (trunc as usize) - 1)
                    } else {
                        None
                    }
                }
            };
            match target_row {
                Some(r) => Ok(var.data().get(r).expect("validated row index")),
                None => {
                    if var.storage_type().is_numeric() {
                        Ok(StataValue::Numeric(StataNum::Missing(StataMissing::Dot)))
                    } else {
                        Ok(StataValue::Str(String::new()))
                    }
                }
            }
        }
        Expr::Unary { op, expr } => {
            let val = eval_expr(expr, session, row)?;
            match op {
                UnaryOp::Plus => Ok(StataValue::Numeric(val.as_num()?)),
                UnaryOp::Neg => val.neg_stata(),
                UnaryOp::Not => Ok(StataValue::Numeric(val.not_stata()?)),
            }
        }
        Expr::Binary { op, left, right } => {
            let lhs = eval_expr(left, session, row)?;
            let rhs = eval_expr(right, session, row)?;
            match op {
                BinaryOp::Or => Ok(StataValue::Numeric(lhs.or_stata(&rhs)?)),
                BinaryOp::And => Ok(StataValue::Numeric(lhs.and_stata(&rhs)?)),
                BinaryOp::Eq => Ok(StataValue::Numeric(lhs.eq_stata(&rhs)?)),
                BinaryOp::Ne => Ok(StataValue::Numeric(lhs.ne_stata(&rhs)?)),
                BinaryOp::Lt => Ok(StataValue::Numeric(lhs.lt_stata(&rhs)?)),
                BinaryOp::Le => Ok(StataValue::Numeric(lhs.le_stata(&rhs)?)),
                BinaryOp::Gt => Ok(StataValue::Numeric(lhs.gt_stata(&rhs)?)),
                BinaryOp::Ge => Ok(StataValue::Numeric(lhs.ge_stata(&rhs)?)),
                BinaryOp::Add => lhs.add_stata(&rhs),
                BinaryOp::Sub => lhs.sub_stata(&rhs),
                BinaryOp::Mul => lhs.mul_stata(&rhs),
                BinaryOp::Div => lhs.div_stata(&rhs),
                BinaryOp::Pow => lhs.pow_stata(&rhs),
            }
        }
        Expr::Coef(reference) => eval_coef_reference(session, reference),
        Expr::Call { name, args } => eval_function(session, name, args, row),
    }
}

/// Resolve `_b[...]` / `_se[...]` / `_coef[...]` / `[eq]_b[...]` against the active estimation
/// results. The lookup (equation selection including `#n`, factor/time-series and base/omitted
/// name canonicalization, `_se` from the `e(V)` diagonal, `_rc = 111` for an unknown coefficient
/// and `_rc = 303` for an unknown `[eq]`) is the single implementation shared with statement-level
/// rewriting in [`crate::estimation::postest::rewrite_statement_refs`], so expressions evaluated
/// anywhere (inline `` `=_b[x]' `` macros, `if`/`while` conditions, `scalar`, `generate`) agree.
pub(crate) fn eval_coef_reference(
    session: &StataSession,
    reference: &str,
) -> Result<StataValue, SessionError> {
    let literal =
        crate::estimation::postest::rewrite_expr_text(session, reference)?.ok_or_else(|| {
            SessionError::syntax(format!("invalid coefficient reference {reference}"))
        })?;
    let value = eval_expr(&parse_expr(&literal)?, session, None)?;
    Ok(StataValue::Numeric(value.as_num()?))
}

/// Evaluate an inline `` `=exp' `` expression with statement-level reference resolution:
/// besides `_b[]` / `_se[]` (native [`Expr::Coef`]), matrix scalar functions (`el()`,
/// `rowsof()`, `colsof()`, `trace()`, ...) and `A[i,j]` matrix subscripts are replaced by their
/// values exactly as for an ordinary statement before the expression is evaluated.
pub fn eval_inline_expr(session: &StataSession, source: &str) -> Result<StataScalar, SessionError> {
    // A neutral command word keeps the rewrite from treating the expression's first word as a
    // command it must leave alone (`matrix`, `test`, ...).
    const HEAD: &str = "display ";
    let statement = format!("{HEAD}{source}");
    let rewritten = crate::estimation::postest::rewrite_statement_refs(session, &statement)?;
    let expr = rewritten
        .as_deref()
        .and_then(|r| r.strip_prefix(HEAD))
        .unwrap_or(source);
    eval_scalar_expr(session, expr)
}

#[must_use]
pub fn stata_value_to_scalar(val: StataValue) -> StataScalar {
    match val {
        StataValue::Numeric(StataNum::Finite(v)) => StataScalar::from_f64(v),
        StataValue::Numeric(StataNum::Missing(m)) => StataScalar::Missing(m),
        // String scalars keep their exact bytes (escaped, see `crate::byte_text`).
        StataValue::Str(s) | StataValue::StrL(StrLValue::Text(s)) => {
            StataScalar::String(crate::byte_text::bytes_to_text(s.as_bytes()).into_owned())
        }
        StataValue::StrBytes(b) | StataValue::StrL(StrLValue::Binary(b)) => {
            StataScalar::String(crate::byte_text::bytes_to_text(&b).into_owned())
        }
    }
}

#[must_use]
pub fn scalar_to_stata_value(s: StataScalar) -> StataValue {
    match s {
        StataScalar::Float(v) => StataValue::Numeric(StataNum::from_f64(v)),
        StataScalar::Missing(m) => StataValue::Numeric(StataNum::Missing(m)),
        StataScalar::String(txt) => crate::byte_text::text_to_value(txt),
    }
}

/// Evaluate a purely numeric expression over every observation via the canonical [`BoundNumExpr`]
/// compiler (retiring the legacy duplicate `eval_numeric_columnwise` path).
///
/// Parallelizes across fixed chunks via [`crate::parallel::try_run_in_pool`] when
/// `session.processors() > 1` and `n_obs >= PARALLEL_EXPR_THRESHOLD`, producing bit-identical
/// results to `threads == 1`. Returns `None` whenever the expression requires features outside
/// pure [`BoundNumExpr`] (strings returning non-numeric values, unsupported functions, RNG calls,
/// coefficient references, or errors), letting the caller fall back to the general row-by-row
/// [`eval_expr`] loop.
#[must_use]
pub(crate) fn eval_numeric_bound(expr: &Expr, session: &StataSession) -> Option<Vec<StataNum>> {
    let bound = BoundNumExpr::compile(expr, session, None, false)?;
    let ctx = BoundEvalCtx::from_session(session);
    Some(bound.eval_pure_vec(&ctx, None, session.processors()))
}

/// Whether `expr` mentions the bare identifier `name` anywhere (variables, scalars, `_n`, ...).
#[must_use]
pub fn expr_mentions_ident(expr: &Expr, name: &str) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => false,
        Expr::Ident(ident) => ident == name,
        Expr::TsVar { var, .. } => var == name,
        Expr::Subscript { name: var, index } => var == name || expr_mentions_ident(index, name),
        Expr::Call { args, .. } => args.iter().any(|arg| expr_mentions_ident(arg, name)),
        Expr::Unary { expr, .. } => expr_mentions_ident(expr, name),
        Expr::Binary { left, right, .. } => {
            expr_mentions_ident(left, name) || expr_mentions_ident(right, name)
        }
    }
}

/// Whether the place of a row in its group matters to `expr`: `_n`, `_N`, `x[...]`, `sum()`.
#[must_use]
pub(crate) fn expr_counts_rows(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) | Expr::TsVar { .. } => false,
        Expr::Ident(name) => name == "_n" || name == "_N",
        Expr::Subscript { .. } => true,
        Expr::Unary { expr, .. } => expr_counts_rows(expr),
        Expr::Call { name, args } => {
            name.eq_ignore_ascii_case("sum") || args.iter().any(expr_counts_rows)
        }
        Expr::Binary { left, right, .. } => expr_counts_rows(left) || expr_counts_rows(right),
    }
}

/// Whether the order of the rows matters to `expr`: it counts rows, takes lags or draws random numbers.
pub(crate) fn order_matters(expr: &Expr) -> bool {
    expr_counts_rows(expr) || expr_has_ts_term(expr) || num_fns::draws(expr)
}

/// Whether `expr` may read the variable `name`. A name in an expression can be an abbreviation.
#[must_use]
pub(crate) fn expr_may_read(expr: &Expr, name: &str) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) => false,
        // `L.x` reads the panel and time variables too, and `_b[x]` looks its name up in the data.
        Expr::TsVar { .. } | Expr::Coef(_) => true,
        Expr::Ident(ident) => name.starts_with(ident.as_str()),
        Expr::Subscript { name: var, index } => {
            name.starts_with(var.as_str()) || expr_may_read(index, name)
        }
        Expr::Unary { expr, .. } => expr_may_read(expr, name),
        // `c(k)` and `c(width)` depend on all variables.
        Expr::Call {
            name: function,
            args,
        } => function.eq_ignore_ascii_case("c") || args.iter().any(|arg| expr_may_read(arg, name)),
        Expr::Binary { left, right, .. } => expr_may_read(left, name) || expr_may_read(right, name),
    }
}

/// Whether `expr` contains a time-series term (`L.x`). Such a term also reads the panel and time
/// variables and needs the data sorted by them.
#[must_use]
pub(crate) fn expr_has_ts_term(expr: &Expr) -> bool {
    match expr {
        Expr::TsVar { .. } => true,
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) | Expr::Ident(_) => false,
        Expr::Subscript { index: expr, .. } | Expr::Unary { expr, .. } => expr_has_ts_term(expr),
        Expr::Call { args, .. } => args.iter().any(expr_has_ts_term),
        Expr::Binary { left, right, .. } => expr_has_ts_term(left) || expr_has_ts_term(right),
    }
}

/// Numeric unary operator with exactly the semantics of the numeric arms of [`StataValue`]'s
/// `neg_stata` / `not_stata` (unary plus is the identity on numbers).
#[inline(always)]
fn numeric_unary(op: UnaryOp, value: StataNum) -> StataNum {
    match op {
        UnaryOp::Plus => value,
        UnaryOp::Neg => value.neg_stata(),
        UnaryOp::Not => stata_flag(!value.is_truthy()),
    }
}

/// Numeric binary operator with exactly the semantics of the numeric arms of the corresponding
/// [`StataValue`] operators (`cmp_stata` total order for comparisons, Stata truthiness for `&`/`|`).
#[inline(always)]
fn numeric_binary(op: BinaryOp, a: StataNum, b: StataNum) -> StataNum {
    match op {
        BinaryOp::Or => stata_flag(a.is_truthy() || b.is_truthy()),
        BinaryOp::And => stata_flag(a.is_truthy() && b.is_truthy()),
        BinaryOp::Eq => stata_flag(a.cmp_stata(b) == Ordering::Equal),
        BinaryOp::Ne => stata_flag(a.cmp_stata(b) != Ordering::Equal),
        BinaryOp::Lt => stata_flag(a.cmp_stata(b) == Ordering::Less),
        BinaryOp::Le => stata_flag(a.cmp_stata(b) != Ordering::Greater),
        BinaryOp::Gt => stata_flag(a.cmp_stata(b) == Ordering::Greater),
        BinaryOp::Ge => stata_flag(a.cmp_stata(b) != Ordering::Less),
        BinaryOp::Add => a.add_stata(b),
        BinaryOp::Sub => a.sub_stata(b),
        BinaryOp::Mul => a.mul_stata(b),
        BinaryOp::Div => a.div_stata(b),
        BinaryOp::Pow => a.pow_stata(b),
    }
}

#[inline(always)]
fn stata_flag(condition: bool) -> StataNum {
    StataNum::Finite(if condition { 1.0 } else { 0.0 })
}

const PACKED_MISSING_DOT: f64 = PackedDouble::MISSING_DOT.raw();

/// Pack an arbitrary `f64` into Stata's canonical `PackedDouble` raw representation
/// (`|v| <= MAX_STATA_DOUBLE`, `-0.0 -> +0.0`, else system missing `.`).
#[inline(always)]
fn pack_f64(v: f64) -> f64 {
    if v.abs() <= MAX_STATA_DOUBLE {
        // IEEE-754 round-to-nearest-even: `-0.0 + 0.0 == +0.0`, all other finite values bit-exact.
        v + 0.0
    } else {
        PACKED_MISSING_DOT
    }
}

/// A stored `float` cell as a canonical packed `f64`, without branches so that a loop over a
/// column with missing values vectorizes.
#[inline(always)]
fn float_cell_to_packed(raw: f32) -> f64 {
    use crate::dataset::types::{
        FLOAT_MISSING_BASE_BITS, FLOAT_MISSING_MAX_BITS, FLOAT_MISSING_STEP_BITS,
    };
    let offset = raw.to_bits().wrapping_sub(FLOAT_MISSING_BASE_BITS);
    let is_code = (offset <= FLOAT_MISSING_MAX_BITS - FLOAT_MISSING_BASE_BITS)
        & offset.is_multiple_of(FLOAT_MISSING_STEP_BITS);
    let code = DOUBLE_MISSING_BASE_BITS + (u64::from(offset / FLOAT_MISSING_STEP_BITS) << 40);
    let finite = (f64::from(raw) + 0.0).to_bits();
    f64::from_bits(if is_code { code } else { finite })
}

/// Fill `out` with canonical packed-`f64` values from contiguous rows `start..start + out.len()`
/// of numeric column `col`, dispatching on storage type once per block.
#[inline]
pub(crate) fn col_fill_packed_block(col: &ColumnData, start: usize, out: &mut [f64]) {
    wide(
        #[inline(always)]
        || column_block(col, start, out),
    );
}

#[inline(always)]
fn column_block(col: &ColumnData, start: usize, out: &mut [f64]) {
    let len = out.len();
    match col {
        ColumnData::Double(v) => {
            for (dst, &cell) in out.iter_mut().zip(&v.as_slice()[start..start + len]) {
                // `+ 0.0` canonicalizes raw `-0.0` to `+0.0` while leaving all finite values and
                // Stata extended missing codes (`0x7fe0..`) bit-identical.
                *dst = cell.raw() + 0.0;
            }
        }
        ColumnData::Float(v) => {
            let src = &v.as_slice()[start..start + len];
            if v.known_has_missing() == Some(false) {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    *dst = f64::from(cell.raw()) + 0.0;
                }
            } else {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    *dst = float_cell_to_packed(cell.raw());
                }
            }
        }
        ColumnData::Long(v) => {
            let src = &v.as_slice()[start..start + len];
            if v.known_has_missing() == Some(false) {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    *dst = f64::from(cell.raw());
                }
            } else {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    let r = cell.raw();
                    *dst = if r > MAX_STATA_LONG {
                        f64::from_bits(
                            DOUBLE_MISSING_BASE_BITS + (((r - LONG_MISSING_BASE) as u64) << 40),
                        )
                    } else {
                        f64::from(r)
                    };
                }
            }
        }
        ColumnData::Int(v) => {
            let src = &v.as_slice()[start..start + len];
            if v.known_has_missing() == Some(false) {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    *dst = f64::from(cell.raw());
                }
            } else {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    let r = cell.raw();
                    *dst = if r > MAX_STATA_INT {
                        f64::from_bits(
                            DOUBLE_MISSING_BASE_BITS + (((r - INT_MISSING_BASE) as u64) << 40),
                        )
                    } else {
                        f64::from(r)
                    };
                }
            }
        }
        ColumnData::Byte(v) => {
            let src = &v.as_slice()[start..start + len];
            if v.known_has_missing() == Some(false) {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    *dst = f64::from(cell.raw());
                }
            } else {
                for (dst, &cell) in out.iter_mut().zip(src) {
                    let r = cell.raw();
                    *dst = if r > MAX_STATA_BYTE {
                        f64::from_bits(
                            DOUBLE_MISSING_BASE_BITS + (((r - BYTE_MISSING_BASE) as u64) << 40),
                        )
                    } else {
                        f64::from(r)
                    };
                }
            }
        }
        _ => unreachable!("non-numeric column bound in FlatBoundProg"),
    }
}

/// Gather canonical packed-`f64` values for `rows` from numeric column `col`, dispatching on
/// storage type once per chunk.
#[inline]
pub(crate) fn col_fill_packed_rows(col: &ColumnData, rows: &[usize], out: &mut [f64]) {
    debug_assert_eq!(rows.len(), out.len());
    match col {
        ColumnData::Double(v) => {
            let s = v.as_slice();
            for (dst, &row) in out.iter_mut().zip(rows) {
                *dst = s[row].raw() + 0.0;
            }
        }
        ColumnData::Float(v) => {
            let s = v.as_slice();
            if v.known_has_missing() == Some(false) {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = f64::from(s[row].raw()) + 0.0;
                }
            } else {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    let cell = s[row];
                    *dst = if let Some(tag) = cell.missing_tag() {
                        PackedDouble::missing(tag).raw()
                    } else {
                        f64::from(cell.raw()) + 0.0
                    };
                }
            }
        }
        ColumnData::Long(v) => {
            let s = v.as_slice();
            if v.known_has_missing() == Some(false) {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = f64::from(s[row].raw());
                }
            } else {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    let r = s[row].raw();
                    *dst = if r > MAX_STATA_LONG {
                        f64::from_bits(
                            DOUBLE_MISSING_BASE_BITS + (((r - LONG_MISSING_BASE) as u64) << 40),
                        )
                    } else {
                        f64::from(r)
                    };
                }
            }
        }
        ColumnData::Int(v) => {
            let s = v.as_slice();
            if v.known_has_missing() == Some(false) {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = f64::from(s[row].raw());
                }
            } else {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    let r = s[row].raw();
                    *dst = if r > MAX_STATA_INT {
                        f64::from_bits(
                            DOUBLE_MISSING_BASE_BITS + (((r - INT_MISSING_BASE) as u64) << 40),
                        )
                    } else {
                        f64::from(r)
                    };
                }
            }
        }
        ColumnData::Byte(v) => {
            let s = v.as_slice();
            if v.known_has_missing() == Some(false) {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = f64::from(s[row].raw());
                }
            } else {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    let r = s[row].raw();
                    *dst = if r > MAX_STATA_BYTE {
                        f64::from_bits(
                            DOUBLE_MISSING_BASE_BITS + (((r - BYTE_MISSING_BASE) as u64) << 40),
                        )
                    } else {
                        f64::from(r)
                    };
                }
            }
        }
        _ => unreachable!("non-numeric column bound in FlatBoundProg"),
    }
}

#[inline(always)]
fn lag_col_packed_single(col: &ColumnData, ctx: &BoundEvalCtx<'_>, row: usize, offset: i32) -> f64 {
    let (base, span) = match ctx.group_bounds(row) {
        Some((start, end)) => (start, end - start),
        None => (0, ctx.n_obs),
    };
    let pos = (row - base) as i64 + i64::from(offset);
    if pos >= 0 && (pos as u64) < (span as u64) {
        col_get_packed_f64(col, base + pos as usize)
    } else {
        PACKED_MISSING_DOT
    }
}

#[inline]
fn lag_col_fill_packed_block(
    col: &ColumnData,
    ctx: &BoundEvalCtx<'_>,
    start_row: usize,
    offset: i32,
    out: &mut [f64],
) {
    let far = offset.unsigned_abs() as usize;
    // The rows of `out` whose neighbour is in the data.
    let have = if offset < 0 {
        far.saturating_sub(start_row).min(out.len())..out.len()
    } else {
        let last = ctx.n_obs.saturating_sub(far);
        0..last.saturating_sub(start_row).min(out.len())
    };
    out[..have.start].fill(PACKED_MISSING_DOT);
    out[have.end..].fill(PACKED_MISSING_DOT);
    if !have.is_empty() {
        let first = if offset < 0 {
            start_row + have.start - far
        } else {
            start_row + far
        };
        col_fill_packed_block(col, first, &mut out[have]);
    }
    let Some(groups) = ctx.groups() else {
        return;
    };
    for Piece { group, rows } in groups.pieces(start_row, out.len()) {
        // The neighbours of these rows are in another group.
        let without = if offset < 0 {
            rows.start..rows.end.min(group.start.saturating_add(far))
        } else {
            rows.start.max(group.end.saturating_sub(far))..rows.end
        };
        if !without.is_empty() {
            out[without.start - start_row..without.end - start_row].fill(PACKED_MISSING_DOT);
        }
    }
}

/// Replaces each number `k` of `out` by the value of `col` in the row `k` of `group`.
fn subscripts(col: &ColumnData, group: std::ops::Range<usize>, out: &mut [f64]) {
    // `x[1]` and `x[_N]` ask for the same row again and again.
    let mut last = (f64::NAN, PACKED_MISSING_DOT);
    for cell in out {
        let k = *cell;
        if k != last.0 {
            let row = if k > MAX_STATA_DOUBLE {
                None
            } else {
                subscript_offset(k, group.len())
            };
            let value = row.map_or(PACKED_MISSING_DOT, |row| {
                col_get_packed_f64(col, group.start + row)
            });
            last = (k, value);
        }
        *cell = last.1;
    }
}

/// Two packed numbers for [`vmath::powers`]: no numbers if one of them is missing.
fn finite_pair(x: f64, y: f64) -> (f64, f64) {
    if x <= MAX_STATA_DOUBLE && y <= MAX_STATA_DOUBLE {
        (x, y)
    } else {
        (f64::NAN, f64::NAN)
    }
}

#[inline]
fn eval_binary_block(op: BinaryOp, a: &mut [f64], b: &[f64]) {
    wide(
        #[inline(always)]
        || binary_block(op, a, b),
    );
}

#[inline(always)]
fn binary_block(op: BinaryOp, a: &mut [f64], b: &[f64]) {
    debug_assert_eq!(a.len(), b.len());
    match op {
        BinaryOp::Add => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa <= MAX_STATA_DOUBLE && sb <= MAX_STATA_DOUBLE {
                    pack_f64(*sa + sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Sub => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa <= MAX_STATA_DOUBLE && sb <= MAX_STATA_DOUBLE {
                    pack_f64(*sa - sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Mul => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa <= MAX_STATA_DOUBLE && sb <= MAX_STATA_DOUBLE {
                    pack_f64(*sa * sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Div => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa <= MAX_STATA_DOUBLE && sb <= MAX_STATA_DOUBLE && sb != 0.0 {
                    pack_f64(*sa / sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Pow => {
            vmath::powers(a, |i, x| finite_pair(x, b[i]));
            a.iter_mut().for_each(|v| *v = pack_f64(*v));
        }
        BinaryOp::Eq => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa == sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Ne => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa != sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Lt => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa < sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Le => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa <= sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Gt => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa > sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Ge => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa >= sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::And => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa != 0.0 && sb != 0.0 { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Or => {
            for (sa, &sb) in a.iter_mut().zip(b) {
                *sa = if *sa != 0.0 || sb != 0.0 { 1.0 } else { 0.0 };
            }
        }
    }
}

/// The same power of every number of a block: a product of equal factors, as [`vmath::power`] works it out for a whole
/// `exponent` up to 64.
#[inline(always)]
fn whole_power(a: &mut [f64], exponent: f64) {
    let mut factors = [0.0; FLAT_BLOCK_LEN];
    for (factor, product) in factors.iter_mut().zip(a.iter_mut()) {
        let x = if *product <= MAX_STATA_DOUBLE {
            *product
        } else {
            f64::NAN
        };
        *factor = if exponent < 0.0 { 1.0 / x } else { x };
        // No number stays none, also as power of zero.
        *product = if x.is_nan() { x } else { 1.0 };
    }
    for _ in 0..exponent.abs() as u32 {
        for (product, factor) in a.iter_mut().zip(&factors) {
            *product *= factor;
        }
    }
    a.iter_mut().for_each(|v| *v = pack_f64(*v));
}

#[inline]
fn eval_binary_block_const_rhs(op: BinaryOp, a: &mut [f64], rhs: f64) {
    wide(
        #[inline(always)]
        || block_and_number(op, a, rhs),
    );
}

#[inline(always)]
fn block_and_number(op: BinaryOp, a: &mut [f64], rhs: f64) {
    match op {
        BinaryOp::Add => {
            if rhs > MAX_STATA_DOUBLE {
                a.fill(PACKED_MISSING_DOT);
                return;
            }
            for sa in a.iter_mut() {
                *sa = if *sa <= MAX_STATA_DOUBLE {
                    pack_f64(*sa + rhs)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Sub => {
            if rhs > MAX_STATA_DOUBLE {
                a.fill(PACKED_MISSING_DOT);
                return;
            }
            for sa in a.iter_mut() {
                *sa = if *sa <= MAX_STATA_DOUBLE {
                    pack_f64(*sa - rhs)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Mul => {
            if rhs > MAX_STATA_DOUBLE {
                a.fill(PACKED_MISSING_DOT);
                return;
            }
            for sa in a.iter_mut() {
                *sa = if *sa <= MAX_STATA_DOUBLE {
                    pack_f64(*sa * rhs)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Div => {
            if rhs > MAX_STATA_DOUBLE || rhs == 0.0 {
                a.fill(PACKED_MISSING_DOT);
                return;
            }
            for sa in a.iter_mut() {
                *sa = if *sa <= MAX_STATA_DOUBLE {
                    pack_f64(*sa / rhs)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Pow => {
            if rhs > MAX_STATA_DOUBLE {
                a.fill(PACKED_MISSING_DOT);
                return;
            }
            if rhs.abs() <= 64.0 && rhs.fract() == 0.0 {
                a.chunks_mut(FLAT_BLOCK_LEN)
                    .for_each(|a| whole_power(a, rhs));
                return;
            }
            vmath::powers(a, |_, x| finite_pair(x, rhs));
            a.iter_mut().for_each(|v| *v = pack_f64(*v));
        }
        BinaryOp::Eq => {
            for sa in a.iter_mut() {
                *sa = if *sa == rhs { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Ne => {
            for sa in a.iter_mut() {
                *sa = if *sa != rhs { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Lt => {
            for sa in a.iter_mut() {
                *sa = if *sa < rhs { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Le => {
            for sa in a.iter_mut() {
                *sa = if *sa <= rhs { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Gt => {
            for sa in a.iter_mut() {
                *sa = if *sa > rhs { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Ge => {
            for sa in a.iter_mut() {
                *sa = if *sa >= rhs { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::And => {
            if rhs == 0.0 {
                a.fill(0.0);
                return;
            }
            for sa in a.iter_mut() {
                *sa = if *sa != 0.0 { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Or => {
            if rhs != 0.0 {
                a.fill(1.0);
                return;
            }
            for sa in a.iter_mut() {
                *sa = if *sa != 0.0 { 1.0 } else { 0.0 };
            }
        }
    }
}

#[inline]
fn eval_binary_block_const_lhs(op: BinaryOp, lhs: f64, b: &mut [f64]) {
    wide(
        #[inline(always)]
        || number_and_block(op, lhs, b),
    );
}

#[inline(always)]
fn number_and_block(op: BinaryOp, lhs: f64, b: &mut [f64]) {
    match op {
        BinaryOp::Add => {
            if lhs > MAX_STATA_DOUBLE {
                b.fill(PACKED_MISSING_DOT);
                return;
            }
            for sb in b.iter_mut() {
                *sb = if *sb <= MAX_STATA_DOUBLE {
                    pack_f64(lhs + *sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Sub => {
            if lhs > MAX_STATA_DOUBLE {
                b.fill(PACKED_MISSING_DOT);
                return;
            }
            for sb in b.iter_mut() {
                *sb = if *sb <= MAX_STATA_DOUBLE {
                    pack_f64(lhs - *sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Mul => {
            if lhs > MAX_STATA_DOUBLE {
                b.fill(PACKED_MISSING_DOT);
                return;
            }
            for sb in b.iter_mut() {
                *sb = if *sb <= MAX_STATA_DOUBLE {
                    pack_f64(lhs * *sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Div => {
            if lhs > MAX_STATA_DOUBLE {
                b.fill(PACKED_MISSING_DOT);
                return;
            }
            for sb in b.iter_mut() {
                *sb = if *sb <= MAX_STATA_DOUBLE && *sb != 0.0 {
                    pack_f64(lhs / *sb)
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        BinaryOp::Pow => {
            if lhs > MAX_STATA_DOUBLE {
                b.fill(PACKED_MISSING_DOT);
                return;
            }
            vmath::powers(b, |_, y| finite_pair(lhs, y));
            b.iter_mut().for_each(|v| *v = pack_f64(*v));
        }
        BinaryOp::Eq => {
            for sb in b.iter_mut() {
                *sb = if lhs == *sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Ne => {
            for sb in b.iter_mut() {
                *sb = if lhs != *sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Lt => {
            for sb in b.iter_mut() {
                *sb = if lhs < *sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Le => {
            for sb in b.iter_mut() {
                *sb = if lhs <= *sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Gt => {
            for sb in b.iter_mut() {
                *sb = if lhs > *sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Ge => {
            for sb in b.iter_mut() {
                *sb = if lhs >= *sb { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::And => {
            if lhs == 0.0 {
                b.fill(0.0);
                return;
            }
            for sb in b.iter_mut() {
                *sb = if *sb != 0.0 { 1.0 } else { 0.0 };
            }
        }
        BinaryOp::Or => {
            if lhs != 0.0 {
                b.fill(1.0);
                return;
            }
            for sb in b.iter_mut() {
                *sb = if *sb != 0.0 { 1.0 } else { 0.0 };
            }
        }
    }
}

#[inline]
fn eval_unary_block(op: UnaryOp, a: &mut [f64]) {
    wide(
        #[inline(always)]
        || unary_block(op, a),
    );
}

#[inline(always)]
fn unary_block(op: UnaryOp, a: &mut [f64]) {
    match op {
        UnaryOp::Plus => {}
        UnaryOp::Neg => {
            for sa in a.iter_mut() {
                *sa = if *sa <= MAX_STATA_DOUBLE {
                    if *sa == 0.0 { 0.0 } else { -*sa }
                } else {
                    PACKED_MISSING_DOT
                };
            }
        }
        UnaryOp::Not => {
            for sa in a.iter_mut() {
                *sa = if *sa == 0.0 { 1.0 } else { 0.0 };
            }
        }
    }
}

/// Read row `row` of a numeric [`ColumnData`] directly as canonical `PackedDouble` raw `f64`
/// (preserving all 27 extended missing tags `.`..`.z` without boxing into `StataNum`).
#[inline(always)]
fn col_get_packed_f64(col: &ColumnData, row: usize) -> f64 {
    match col {
        ColumnData::Double(v) => v[row].raw() + 0.0,
        ColumnData::Float(v) => {
            let cell = v[row];
            if let Some(tag) = cell.missing_tag() {
                PackedDouble::missing(tag).raw()
            } else {
                f64::from(cell.raw()) + 0.0
            }
        }
        ColumnData::Long(v) => {
            let r = v[row].raw();
            if r > MAX_STATA_LONG {
                f64::from_bits(DOUBLE_MISSING_BASE_BITS + (((r - LONG_MISSING_BASE) as u64) << 40))
            } else {
                f64::from(r)
            }
        }
        ColumnData::Int(v) => {
            let r = v[row].raw();
            if r > MAX_STATA_INT {
                f64::from_bits(DOUBLE_MISSING_BASE_BITS + (((r - INT_MISSING_BASE) as u64) << 40))
            } else {
                f64::from(r)
            }
        }
        ColumnData::Byte(v) => {
            let r = v[row].raw();
            if r > MAX_STATA_BYTE {
                f64::from_bits(DOUBLE_MISSING_BASE_BITS + (((r - BYTE_MISSING_BASE) as u64) << 40))
            } else {
                f64::from(r)
            }
        }
        ColumnData::Str(_) | ColumnData::StrL(_) => {
            unreachable!("numeric column validated by BoundNumExpr::compile")
        }
    }
}

#[inline(always)]
fn packed_unary(op: UnaryOp, a: f64) -> f64 {
    match op {
        UnaryOp::Plus => a,
        UnaryOp::Neg => {
            if a <= MAX_STATA_DOUBLE {
                if a == 0.0 { 0.0 } else { -a }
            } else {
                PACKED_MISSING_DOT
            }
        }
        UnaryOp::Not => {
            if a == 0.0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[inline(always)]
fn packed_binary(op: BinaryOp, a: f64, b: f64) -> f64 {
    match op {
        BinaryOp::Or => {
            if a != 0.0 || b != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::And => {
            if a != 0.0 && b != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Eq => {
            if a == b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Ne => {
            if a != b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Lt => {
            if a < b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Le => {
            if a <= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Gt => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Ge => {
            if a >= b {
                1.0
            } else {
                0.0
            }
        }
        BinaryOp::Add => {
            if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                pack_f64(a + b)
            } else {
                PACKED_MISSING_DOT
            }
        }
        BinaryOp::Sub => {
            if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                pack_f64(a - b)
            } else {
                PACKED_MISSING_DOT
            }
        }
        BinaryOp::Mul => {
            if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                pack_f64(a * b)
            } else {
                PACKED_MISSING_DOT
            }
        }
        BinaryOp::Div => {
            if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE && b != 0.0 {
                pack_f64(a / b)
            } else {
                PACKED_MISSING_DOT
            }
        }
        BinaryOp::Pow => {
            if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                pack_f64(vmath::power(a, b))
            } else {
                PACKED_MISSING_DOT
            }
        }
    }
}

/// Resolve a 1-based Stata row subscript `v` inside a group of length `span` into a 0-based
/// offset `0..span`, using hardware `v as i64` truncation whenever `span < 2^52` (wasm32-safe).
#[inline(always)]
fn subscript_offset(v: f64, span: usize) -> Option<usize> {
    if (span as u64) < (1u64 << 52) {
        let upper = (span as f64) + 1.0;
        if v >= 1.0 && v < upper {
            return Some((v as i64) as usize - 1);
        }
        return None;
    }
    let trunc = v.trunc();
    if trunc >= 1.0 && trunc <= span as f64 {
        Some((trunc as usize) - 1)
    } else {
        None
    }
}

// ===========================================================================
// Pre-bound compiled numeric expression evaluator (`OPT-07` / `OPT-08`)
// ===========================================================================

/// Read-only view of dataset columns supporting whole-dataset scans, split-borrow in-place
/// `replace`, and zero-borrow target exclusion for parallel in-place `replace`.
pub(crate) enum ColumnView<'a> {
    All(&'a [StataVariable]),
    Split {
        left: &'a [StataVariable],
        target_idx: usize,
        target: &'a ColumnData,
        right: &'a [StataVariable],
    },
    SplitOmitted {
        left: &'a [StataVariable],
        target_idx: usize,
        right: &'a [StataVariable],
    },
}

impl<'a> ColumnView<'a> {
    #[inline(always)]
    pub(crate) fn col(&self, idx: usize) -> &'a ColumnData {
        match self {
            Self::All(vars) => vars[idx].data(),
            Self::Split {
                left,
                target_idx,
                target,
                right,
            } => {
                if idx == *target_idx {
                    target
                } else if idx < *target_idx {
                    left[idx].data()
                } else {
                    right[idx - *target_idx - 1].data()
                }
            }
            Self::SplitOmitted {
                left,
                target_idx,
                right,
            } => {
                debug_assert_ne!(idx, *target_idx, "SplitOmitted must not read target_idx");
                if idx < *target_idx {
                    left[idx].data()
                } else {
                    right[idx - *target_idx - 1].data()
                }
            }
        }
    }
}

/// Row-evaluation context for a compiled [`BoundNumExpr`].
pub(crate) struct BoundEvalCtx<'a> {
    pub(crate) cols: ColumnView<'a>,
    pub(crate) n_obs: usize,
    pub(crate) by_ctx: Option<&'a ByGroupContext>,
    pub(crate) e_sample: LiveSample<'a>,
}

impl<'a> BoundEvalCtx<'a> {
    #[inline]
    pub(crate) fn from_session(session: &'a StataSession) -> Self {
        let ds = session.dataset();
        Self {
            cols: ColumnView::All(ds.variables()),
            n_obs: ds.n_obs(),
            by_ctx: session.by_group_context(),
            e_sample: ds.live_sample(),
        }
    }

    /// `ts_ref` over the columns of this context (the live target column during `replace`).
    #[inline]
    fn ts_reader<'r>(&self, ts_ref: &'r BoundTsRef) -> TsReader<'r>
    where
        'a: 'r,
    {
        ts_ref.reader(self.n_obs, |idx| self.cols.col(idx))
    }

    /// The groups of the `by` prefix, if there is one for these rows.
    #[inline]
    fn groups(&self) -> Option<&'a Groups> {
        let groups = &*self.by_ctx?.groups;
        (groups.n_obs() == self.n_obs).then_some(groups)
    }

    #[inline]
    pub(crate) fn group_bounds(&self, row: usize) -> Option<(usize, usize)> {
        self.groups()?.bounds(row)
    }

    /// Writes `_n` of the rows from `first` on.
    #[inline]
    fn row_numbers(&self, first: usize, out: &mut [f64]) {
        if let Some(groups) = self.groups() {
            groups.row_numbers(first, out);
        } else {
            for (k, n) in out.iter_mut().enumerate() {
                *n = (first + k + 1) as f64;
            }
        }
    }

    /// Writes `_N` of the rows from `first` on.
    #[inline]
    fn group_sizes(&self, first: usize, out: &mut [f64]) {
        match self.groups() {
            Some(groups) => groups.sizes(first, out),
            None => out.fill(self.n_obs as f64),
        }
    }

    /// Adds up `out`, the values of the rows from `first` on, within each group. A missing value
    /// counts as zero.
    pub(crate) fn running_sums(&self, first: usize, state: &mut RunningSumState, out: &mut [f64]) {
        let mut add = |group: usize, values: &mut [f64]| {
            if state.last_group != Some(group) {
                state.last_group = Some(group);
                state.total = 0.0;
            }
            for value in values {
                state.total += if *value <= MAX_STATA_DOUBLE {
                    *value
                } else {
                    0.0
                };
                *value = pack_f64(state.total);
            }
        };
        match self.groups() {
            Some(groups) => {
                for Piece { group, rows } in groups.pieces(first, out.len()) {
                    add(group.start, &mut out[rows.start - first..rows.end - first]);
                }
            }
            None => add(0, out),
        }
    }

    /// The row whose value `x[index]` is in `row`: `index` counts within the group of a `by`
    /// prefix. `None` outside of it and for a missing `index`.
    #[inline]
    pub(super) fn subscript_row(&self, row: usize, index: StataNum) -> Option<usize> {
        let StataNum::Finite(index) = index else {
            return None;
        };
        let (start, end) = self.group_bounds(row).unwrap_or((0, self.n_obs));
        subscript_offset(index, end - start).map(|offset| start + offset)
    }
}

#[inline]
pub(super) fn col_str_bytes(col: &ColumnData, row: usize) -> &[u8] {
    match col {
        ColumnData::Str(col) => col.bytes_at(row),
        ColumnData::StrL(values) => values[row].as_bytes(),
        _ => &[],
    }
}

#[derive(Debug, Clone)]
pub(crate) enum BoundMissingArg {
    Num(BoundNumExpr),
    StrCol(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnaryMathFn {
    Abs,
    Sqrt,
    Ln,
    Log10,
    Exp,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Floor,
    Ceil,
    Int,
    Trunc,
    Sign,
    Logit,
    InvLogit,
    Normal,
    InvNormal,
    NormalDen1,
    LnNormalDen1,
    LnNormal,
    LnGamma,
    Round1,
}

/// `mod(x, y)` of a positive `y`: `x - y * floor(x / y)`. Black-box Stata 19.5: where rounding
/// makes that negative, as in `mod(1.7, .1)`, `y` is added.
#[inline(always)]
fn remainder(x: f64, y: f64) -> f64 {
    let rest = x - y * (x / y).floor();
    if rest < 0.0 { rest + y } else { rest }
}

/// `mod(x, y)` for packed values.
#[inline(always)]
fn remainder_packed(x: f64, y: f64) -> f64 {
    if (x <= MAX_STATA_DOUBLE) & (y <= MAX_STATA_DOUBLE) & (y > 0.0) {
        pack_f64(remainder(x, y))
    } else {
        PACKED_MISSING_DOT
    }
}

/// `clip(x, lo, hi)` for packed values.
#[inline(always)]
fn clip_packed(x: f64, lo: f64, hi: f64) -> f64 {
    let (has_lo, has_hi) = (lo <= MAX_STATA_DOUBLE, hi <= MAX_STATA_DOUBLE);
    let raised = if has_lo { x.max(lo) } else { x };
    let clipped = pack_f64(if has_hi { raised.min(hi) } else { raised });
    if x > MAX_STATA_DOUBLE {
        x
    } else if has_lo & has_hi & (lo > hi) {
        PACKED_MISSING_DOT
    } else {
        clipped
    }
}

/// `round(x, y)`. Black-box Stata 19.5: `y` may be negative, and `.a` stays `.a`.
fn round_to(x: StataNum, y: StataNum) -> StataNum {
    match (x, y) {
        (_, StataNum::Missing(_)) => StataNum::Missing(StataMissing::Dot),
        (StataNum::Finite(x), StataNum::Finite(y)) if y != 0.0 => {
            StataNum::from_f64((x / y + 0.5).floor() * y)
        }
        _ => x,
    }
}

/// [`round_to`] for packed values.
#[inline(always)]
fn round_packed(x: f64, y: f64) -> f64 {
    if y > MAX_STATA_DOUBLE {
        PACKED_MISSING_DOT
    } else if x > MAX_STATA_DOUBLE || y == 0.0 {
        x
    } else {
        pack_f64((x / y + 0.5).floor() * y)
    }
}

impl UnaryMathFn {
    /// Whether `.a` stays `.a` (black-box Stata 19.5: only where the result is a whole number).
    #[inline(always)]
    fn keeps_missing(self) -> bool {
        matches!(
            self,
            Self::Floor | Self::Ceil | Self::Int | Self::Trunc | Self::Round1
        )
    }

    #[inline(always)]
    fn eval_finite(self, v: f64) -> Option<f64> {
        match self {
            Self::Abs => Some(v.abs()),
            Self::Sqrt => (v >= 0.0).then(|| v.sqrt()),
            Self::Ln => (v > 0.0).then(|| v.ln()),
            Self::Log10 => (v > 0.0).then(|| v.ln() / std::f64::consts::LN_10),
            Self::Exp => Some(elementary::exp(v)),
            Self::Sin => Some(elementary::sin(v)),
            Self::Cos => Some(elementary::cos(v)),
            Self::Tan => Some(elementary::tan(v)),
            Self::Asin => Some(elementary::asin(v)),
            Self::Acos => Some(elementary::acos(v)),
            Self::Atan => Some(v.atan()),
            Self::Sinh => Some(elementary::sinh(v)),
            Self::Cosh => Some(elementary::cosh(v)),
            Self::Tanh => Some(elementary::tanh(v)),
            Self::Asinh => Some(elementary::asinh(v)),
            Self::Acosh => Some(elementary::acosh(v)),
            Self::Atanh => Some(elementary::atanh(v)),
            Self::Floor => Some(v.floor()),
            Self::Ceil => Some(v.ceil()),
            Self::Int | Self::Trunc => Some(v.trunc()),
            Self::Sign => Some(if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }),
            Self::Logit => (v > 0.0 && v < 1.0).then(|| (v / (1.0 - v)).ln()),
            Self::InvLogit => Some(if v >= 0.0 {
                1.0 / (1.0 + (-v).exp())
            } else {
                let e = elementary::exp(v);
                e / (1.0 + e)
            }),
            Self::Normal => Some(elementary::normal(v)),
            Self::InvNormal => Some(elementary::inv_normal(v)),
            Self::NormalDen1 => Some(elementary::normal_den(v)),
            Self::LnNormalDen1 => Some(elementary::ln_normal_den(v)),
            Self::LnNormal => Some(elementary::ln_normal(v)),
            Self::LnGamma => crate::expr::ln_abs_gamma(v),
            Self::Round1 => Some((v + 0.5).floor()),
        }
    }

    #[inline]
    fn eval(self, x: StataNum) -> StataNum {
        let v = match x {
            StataNum::Finite(v) => v,
            _ if self.keeps_missing() => return x,
            _ => return StataNum::Missing(StataMissing::Dot),
        };
        self.eval_finite(v)
            .map_or(StataNum::Missing(StataMissing::Dot), StataNum::from_f64)
    }

    #[inline(always)]
    fn eval_packed(self, raw: f64) -> f64 {
        if raw > MAX_STATA_DOUBLE {
            return if self.keeps_missing() {
                raw
            } else {
                PACKED_MISSING_DOT
            };
        }
        self.eval_finite(raw).map_or(PACKED_MISSING_DOT, pack_f64)
    }

    /// [`Self::eval_packed`] of every value. `exp()`, `ln()` and their relatives take the values
    /// of a block together, which gives the same bits.
    fn eval_block(self, values: &mut [f64]) {
        /// `f` of `argument(v)` for every `v` that has one, given to `result` along with `v`.
        fn through(
            values: &mut [f64],
            f: fn(&mut [f64]),
            argument: impl Fn(f64) -> Option<f64>,
            result: impl Fn(f64, f64) -> f64,
        ) {
            let mut block = [0.0; FLAT_BLOCK_LEN];
            for values in values.chunks_mut(FLAT_BLOCK_LEN) {
                let block = &mut block[..values.len()];
                for (x, &v) in block.iter_mut().zip(&*values) {
                    *x = argument(v).unwrap_or(0.5);
                }
                f(block);
                for (v, &y) in values.iter_mut().zip(&*block) {
                    let known = argument(*v).is_some();
                    *v = if known {
                        pack_f64(result(*v, y))
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
            }
        }
        let finite = |v: f64| (v <= MAX_STATA_DOUBLE).then_some(v);
        let positive = |v: f64| (v > 0.0 && v <= MAX_STATA_DOUBLE).then_some(v);
        match self {
            Self::Exp => through(values, elementary::exps, finite, |_, y| y),
            Self::Ln => through(values, vmath::ln, positive, |_, y| y),
            Self::Log10 => through(values, vmath::ln, positive, |_, y| {
                y / std::f64::consts::LN_10
            }),
            Self::InvLogit => through(
                values,
                elementary::exps,
                |v| finite(v).map(|v| -v.abs()),
                |v, e| {
                    if v >= 0.0 {
                        1.0 / (1.0 + e)
                    } else {
                        e / (1.0 + e)
                    }
                },
            ),
            Self::Normal => through(values, elementary::normals, finite, |_, p| p),
            Self::LnNormal => through(values, elementary::ln_normals, finite, |_, y| y),
            Self::InvNormal => through(values, elementary::inv_normals, finite, |_, z| z),
            Self::NormalDen1 => through(
                values,
                elementary::exps,
                |v| finite(v).map(num_fns::density_exponent),
                |_, e| e / elementary::ROOT_TAU,
            ),
            // A loop of its own for each of these, so that no row asks which function it is.
            Self::Abs => each(
                values,
                #[inline(always)]
                |v| Self::Abs.eval_packed(v),
            ),
            Self::Sqrt => each(
                values,
                #[inline(always)]
                |v| Self::Sqrt.eval_packed(v),
            ),
            Self::Floor => each(
                values,
                #[inline(always)]
                |v| Self::Floor.eval_packed(v),
            ),
            Self::Ceil => each(
                values,
                #[inline(always)]
                |v| Self::Ceil.eval_packed(v),
            ),
            Self::Int | Self::Trunc => each(
                values,
                #[inline(always)]
                |v| Self::Int.eval_packed(v),
            ),
            Self::Round1 => each(
                values,
                #[inline(always)]
                |v| Self::Round1.eval_packed(v),
            ),
            Self::LnNormalDen1 => each(
                values,
                #[inline(always)]
                |v| Self::LnNormalDen1.eval_packed(v),
            ),
            Self::Sign => each(
                values,
                #[inline(always)]
                |v| Self::Sign.eval_packed(v),
            ),
            _ => values.iter_mut().for_each(|v| *v = self.eval_packed(*v)),
        }
    }
}

/// `f` of every value, in wide registers. `f` needs `#[inline(always)]` code.
#[inline]
fn each(values: &mut [f64], f: impl Fn(f64) -> f64) {
    wide(
        #[inline(always)]
        || values.iter_mut().for_each(|v| *v = f(*v)),
    );
}

/// The same for `f` of two values for each row. The result takes the place of the first one.
#[inline]
fn each_pair(first: &mut [f64], second: &[f64], f: impl Fn(f64, f64) -> f64) {
    wide(
        #[inline(always)]
        || {
            let rows = first.iter_mut().zip(second);
            rows.for_each(|(x, &y)| *x = f(*x, y));
        },
    );
}

/// The same for `f` of three values for each row.
#[inline]
fn each_of_three(
    first: &mut [f64],
    (second, third): (&[f64], &[f64]),
    f: impl Fn(f64, f64, f64) -> f64,
) {
    wide(
        #[inline(always)]
        || {
            let rows = first.iter_mut().zip(second).zip(third);
            rows.for_each(|((x, &y), &z)| *x = f(*x, y, z));
        },
    );
}

/// Block size (in rows) for vectorized [`FlatBoundProg`] chunk evaluation (`8 * 64 * 8 = 4 KiB`
/// L1-resident stack frame).
pub(crate) const FLAT_BLOCK_LEN: usize = 64;

/// Pre-resolved column slice handles for zero-indirection per-row/per-block [`FlatBoundProg`]
/// scans.
pub(crate) enum PreparedCols<'a> {
    Empty,
    Inline([&'a ColumnData; 8], u8),
    Heap(Vec<&'a ColumnData>),
}

impl<'a> PreparedCols<'a> {
    #[inline(always)]
    fn as_slice(&self) -> &[&'a ColumnData] {
        match self {
            Self::Empty => &[],
            Self::Inline(arr, len) => &arr[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline(always)]
    fn get(&self, slot: usize) -> &'a ColumnData {
        self.as_slice()[slot]
    }
}

#[derive(Debug, Clone, Copy)]
enum FlatOp {
    Const(u16),
    Col(u16),
    SubscriptCol(u16),
    LagCol { slot: u16, offset: i32 },
    Ts(u16),
    RowNum,
    NObs,
    ESample,
    StrEq { col: u16, lit: u16, negated: bool },
    StrColMissing(u16),
    RealStrCol(u16),
    StrNum(u16),
    NumFn { slot: u16, args: u16 },
    Unary(UnaryOp),
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    UnaryMath(UnaryMathFn),
    IsMissing,
    Round2,
    Mod,
    Clip,
    Min(u16),
    Max(u16),
    InRange,
    Jump(u16),
    CondBranch { on_false: u16, on_missing: u16 },
    ShortCircuitTruthy(u16),
    InListMatch(u16),
    InListMiss,
    RunningSum(u16),
}

impl FlatOp {
    #[inline(always)]
    fn from_binary_op(op: BinaryOp) -> Self {
        match op {
            BinaryOp::Add => Self::Add,
            BinaryOp::Sub => Self::Sub,
            BinaryOp::Mul => Self::Mul,
            BinaryOp::Div => Self::Div,
            BinaryOp::Pow => Self::Pow,
            BinaryOp::Eq => Self::Eq,
            BinaryOp::Ne => Self::Ne,
            BinaryOp::Lt => Self::Lt,
            BinaryOp::Le => Self::Le,
            BinaryOp::Gt => Self::Gt,
            BinaryOp::Ge => Self::Ge,
            BinaryOp::And => Self::And,
            BinaryOp::Or => Self::Or,
        }
    }

    #[inline(always)]
    fn as_binary_op(self) -> Option<BinaryOp> {
        match self {
            Self::Add => Some(BinaryOp::Add),
            Self::Sub => Some(BinaryOp::Sub),
            Self::Mul => Some(BinaryOp::Mul),
            Self::Div => Some(BinaryOp::Div),
            Self::Pow => Some(BinaryOp::Pow),
            Self::Eq => Some(BinaryOp::Eq),
            Self::Ne => Some(BinaryOp::Ne),
            Self::Lt => Some(BinaryOp::Lt),
            Self::Le => Some(BinaryOp::Le),
            Self::Gt => Some(BinaryOp::Gt),
            Self::Ge => Some(BinaryOp::Ge),
            Self::And => Some(BinaryOp::And),
            Self::Or => Some(BinaryOp::Or),
            _ => None,
        }
    }
}

/// Zero-stack inline single-row & block fast path for the most common expression shapes
/// (`col op const`, `col op col`, `x[_n-1]`, `!missing(x)`, `s == "lit"`, `_n == 1`, etc.),
/// derived directly from the lowered [`FlatOp`] stream so semantics match by construction.
#[derive(Debug, Clone, Copy)]
enum FastKernel {
    General,
    ColOpConst { slot: u16, op: BinaryOp, rhs: f64 },
    ConstOpCol { lhs: f64, op: BinaryOp, slot: u16 },
    ColOpCol { lhs: u16, op: BinaryOp, rhs: u16 },
    ColMissing { slot: u16, negated: bool },
    UnaryCol { slot: u16, op: UnaryOp },
    UnaryMathCol { slot: u16, func: UnaryMathFn },
    LagCol { slot: u16, offset: i32 },
    StrEq { col: u16, lit: u16, negated: bool },
    StrColMissing { col: u16, negated: bool },
    RowNumOpConst { op: BinaryOp, rhs: f64 },
    RowNumOpNObs { op: BinaryOp },
    RowNum,
    NObs,
    ESample,
}

/// Iterative, zero-recursion, packed-`f64` stack program lowered from a pure [`BoundNumExpr`],
/// equipped with inline [`FastKernel`] dispatch for simple shapes and 64-row block evaluation
/// (`branches.rs` has what blocks do with `cond()` and the like).
#[derive(Debug, Clone)]
pub(crate) struct FlatBoundProg {
    ops: Vec<FlatOp>,
    consts: Vec<f64>,
    cols: Vec<usize>,
    subscript_cols: Vec<usize>,
    ts_refs: Vec<BoundTsRef>,
    literals: Vec<Vec<u8>>,
    str_nums: Vec<BoundStrNum>,
    num_fns: Vec<AnyNumFn>,
    max_stack: usize,
    /// How deep steps that jump (`cond()`, `inlist()`, `missing()`) stand inside each other.
    nesting: usize,
    has_running_sum: bool,
    kernel: FastKernel,
}

struct FlatLowerer {
    ops: Vec<FlatOp>,
    consts: Vec<f64>,
    cols: Vec<usize>,
    subscript_cols: Vec<usize>,
    ts_refs: Vec<BoundTsRef>,
    literals: Vec<Vec<u8>>,
    str_nums: Vec<BoundStrNum>,
    num_fns: Vec<AnyNumFn>,
    cur_stack: usize,
    max_stack: usize,
    nesting: usize,
    max_nesting: usize,
    has_running_sum: bool,
}

fn try_extract_row_lag(expr: &BoundNumExpr) -> Option<i32> {
    let finite_int = |n: &StataNum| -> Option<i32> {
        let StataNum::Finite(k) = *n else {
            return None;
        };
        if k.fract() == 0.0 && (-1_000_000.0..=1_000_000.0).contains(&k) {
            Some(k as i32)
        } else {
            None
        }
    };
    match expr {
        BoundNumExpr::RowNum => Some(0),
        BoundNumExpr::Binary(BinaryOp::Sub, l, r) => {
            if matches!(l.as_ref(), BoundNumExpr::RowNum)
                && let BoundNumExpr::Const(n) = r.as_ref()
            {
                return finite_int(n).map(|k| -k);
            }
            None
        }
        BoundNumExpr::Binary(BinaryOp::Add, l, r) => {
            if matches!(l.as_ref(), BoundNumExpr::RowNum)
                && let BoundNumExpr::Const(n) = r.as_ref()
            {
                return finite_int(n);
            }
            if matches!(r.as_ref(), BoundNumExpr::RowNum)
                && let BoundNumExpr::Const(n) = l.as_ref()
            {
                return finite_int(n);
            }
            None
        }
        _ => None,
    }
}

impl FlatLowerer {
    fn new() -> Self {
        Self {
            ops: Vec::new(),
            consts: Vec::new(),
            cols: Vec::new(),
            subscript_cols: Vec::new(),
            ts_refs: Vec::new(),
            literals: Vec::new(),
            str_nums: Vec::new(),
            num_fns: Vec::new(),
            cur_stack: 0,
            max_stack: 0,
            nesting: 0,
            max_nesting: 0,
            has_running_sum: false,
        }
    }

    fn push_n(&mut self, n: usize) {
        self.cur_stack += n;
        if self.cur_stack > self.max_stack {
            self.max_stack = self.cur_stack;
        }
    }

    /// Lowers what stands inside a step that jumps.
    fn lower_inside(&mut self, expr: &BoundNumExpr) -> Option<()> {
        self.nesting += 1;
        self.max_nesting = self.max_nesting.max(self.nesting);
        self.lower(expr)?;
        self.nesting -= 1;
        Some(())
    }

    fn intern_col(&mut self, col_idx: usize) -> Option<u16> {
        if let Some(pos) = self.cols.iter().position(|&c| c == col_idx) {
            return u16::try_from(pos).ok();
        }
        let slot = u16::try_from(self.cols.len()).ok()?;
        self.cols.push(col_idx);
        Some(slot)
    }

    fn intern_const(&mut self, raw: f64) -> Option<u16> {
        let bits = raw.to_bits();
        if let Some(pos) = self.consts.iter().position(|c| c.to_bits() == bits) {
            return u16::try_from(pos).ok();
        }
        let slot = u16::try_from(self.consts.len()).ok()?;
        self.consts.push(raw);
        Some(slot)
    }

    fn intern_lit(&mut self, bytes: &[u8]) -> Option<u16> {
        let slot = u16::try_from(self.literals.len()).ok()?;
        self.literals.push(bytes.to_vec());
        Some(slot)
    }

    fn emit(&mut self, op: FlatOp) -> Option<usize> {
        let idx = self.ops.len();
        let _ = u16::try_from(idx + 1).ok()?;
        self.ops.push(op);
        Some(idx)
    }

    fn lower(&mut self, expr: &BoundNumExpr) -> Option<()> {
        match expr {
            BoundNumExpr::Const(v) => {
                let ci = self.intern_const(v.to_packed_double().raw())?;
                self.emit(FlatOp::Const(ci))?;
                self.push_n(1);
            }
            BoundNumExpr::Col(idx) => {
                let slot = self.intern_col(*idx)?;
                self.emit(FlatOp::Col(slot))?;
                self.push_n(1);
            }
            BoundNumExpr::SubscriptCol { col, index } => {
                let slot = self.intern_col(*col)?;
                if !self.subscript_cols.contains(col) {
                    self.subscript_cols.push(*col);
                }
                if let Some(offset) = try_extract_row_lag(index) {
                    self.emit(FlatOp::LagCol { slot, offset })?;
                    self.push_n(1);
                } else {
                    self.lower(index)?;
                    self.emit(FlatOp::SubscriptCol(slot))?;
                }
            }
            BoundNumExpr::Ts(ts_ref) => {
                // Every column it reads counts as read in other rows, as with a subscript.
                for col in ts_ref.columns() {
                    self.intern_col(col)?;
                    if !self.subscript_cols.contains(&col) {
                        self.subscript_cols.push(col);
                    }
                }
                let slot = u16::try_from(self.ts_refs.len()).ok()?;
                self.ts_refs.push(BoundTsRef::clone(ts_ref));
                self.emit(FlatOp::Ts(slot))?;
                self.push_n(1);
            }
            BoundNumExpr::RowNum => {
                self.emit(FlatOp::RowNum)?;
                self.push_n(1);
            }
            BoundNumExpr::NObs => {
                self.emit(FlatOp::NObs)?;
                self.push_n(1);
            }
            BoundNumExpr::ESample => {
                self.emit(FlatOp::ESample)?;
                self.push_n(1);
            }
            BoundNumExpr::StrEq {
                col,
                literal,
                negated,
            } => {
                let col_slot = self.intern_col(*col)?;
                let lit_slot = self.intern_lit(literal)?;
                self.emit(FlatOp::StrEq {
                    col: col_slot,
                    lit: lit_slot,
                    negated: *negated,
                })?;
                self.push_n(1);
            }
            BoundNumExpr::Unary(op, inner) => {
                self.lower(inner)?;
                self.emit(FlatOp::Unary(*op))?;
            }
            BoundNumExpr::Binary(op, left, right) => {
                self.lower(left)?;
                self.lower(right)?;
                self.emit(FlatOp::from_binary_op(*op))?;
                self.cur_stack -= 1;
            }
            BoundNumExpr::Missing(args) => {
                if args.iter().any(|a| match a {
                    BoundMissingArg::Num(e) => e.has_running_sum(),
                    BoundMissingArg::StrCol(_) => false,
                }) {
                    return None;
                }
                if args.is_empty() {
                    let ci = self.intern_const(0.0)?;
                    self.emit(FlatOp::Const(ci))?;
                    self.push_n(1);
                    return Some(());
                }
                // Straight-line branchless `Or` chain for cheap column-leaf `missing(a, b, ...)`
                // (2..=8 args) so `FlatBoundProg` stays jump-free for 64-row block evaluation.
                let all_leaf_cols = args.len() >= 2
                    && args.len() <= 8
                    && args.iter().all(|a| {
                        matches!(
                            a,
                            BoundMissingArg::StrCol(_) | BoundMissingArg::Num(BoundNumExpr::Col(_))
                        )
                    });
                if all_leaf_cols {
                    for (i, arg) in args.iter().enumerate() {
                        match arg {
                            BoundMissingArg::Num(BoundNumExpr::Col(c)) => {
                                let slot = self.intern_col(*c)?;
                                self.emit(FlatOp::Col(slot))?;
                                self.push_n(1);
                                self.emit(FlatOp::IsMissing)?;
                            }
                            BoundMissingArg::StrCol(c) => {
                                let slot = self.intern_col(*c)?;
                                self.emit(FlatOp::StrColMissing(slot))?;
                                self.push_n(1);
                            }
                            _ => unreachable!(),
                        }
                        if i > 0 {
                            self.emit(FlatOp::Or)?;
                            self.cur_stack -= 1;
                        }
                    }
                    return Some(());
                }
                let mut jumps = Vec::with_capacity(args.len().saturating_sub(1));
                let last = args.len() - 1;
                for (i, arg) in args.iter().enumerate() {
                    match arg {
                        BoundMissingArg::Num(e) => {
                            self.lower_inside(e)?;
                            self.emit(FlatOp::IsMissing)?;
                        }
                        BoundMissingArg::StrCol(c) => {
                            let slot = self.intern_col(*c)?;
                            self.emit(FlatOp::StrColMissing(slot))?;
                            self.push_n(1);
                        }
                    }
                    if i < last {
                        let jmp_idx = self.emit(FlatOp::ShortCircuitTruthy(0))?;
                        jumps.push(jmp_idx);
                        self.cur_stack -= 1;
                    }
                }
                let end_pc = u16::try_from(self.ops.len()).ok()?;
                for j in jumps {
                    self.ops[j] = FlatOp::ShortCircuitTruthy(end_pc);
                }
            }
            BoundNumExpr::UnaryMath(func, inner) => {
                self.lower(inner)?;
                self.emit(FlatOp::UnaryMath(*func))?;
            }
            BoundNumExpr::Round2(x, y) => {
                self.lower(x)?;
                self.lower(y)?;
                self.emit(FlatOp::Round2)?;
                self.cur_stack -= 1;
            }
            BoundNumExpr::Mod(x, y) => {
                self.lower(x)?;
                self.lower(y)?;
                self.emit(FlatOp::Mod)?;
                self.cur_stack -= 1;
            }
            BoundNumExpr::Clip(x, lo, hi) => {
                self.lower(x)?;
                self.lower(lo)?;
                self.lower(hi)?;
                self.emit(FlatOp::Clip)?;
                self.cur_stack -= 2;
            }
            BoundNumExpr::Min(args) | BoundNumExpr::Max(args) => {
                let count = u16::try_from(args.len()).ok()?;
                if count == 0 {
                    let ci = self.intern_const(PACKED_MISSING_DOT)?;
                    self.emit(FlatOp::Const(ci))?;
                    self.push_n(1);
                    return Some(());
                }
                for arg in args {
                    self.lower(arg)?;
                }
                let op = if matches!(expr, BoundNumExpr::Min(_)) {
                    FlatOp::Min(count)
                } else {
                    FlatOp::Max(count)
                };
                self.emit(op)?;
                self.cur_stack -= (count as usize) - 1;
            }
            BoundNumExpr::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                if if_true.has_running_sum()
                    || if_false.has_running_sum()
                    || if_missing
                        .as_deref()
                        .is_some_and(BoundNumExpr::has_running_sum)
                {
                    return None;
                }
                self.lower(cond)?;
                let branch_idx = self.emit(FlatOp::CondBranch {
                    on_false: 0,
                    on_missing: 0,
                })?;
                self.cur_stack -= 1;
                let base_depth = self.cur_stack;
                let true_pc = u16::try_from(self.ops.len()).ok()?;
                self.lower_inside(if_true)?;
                let true_end_jump = self.emit(FlatOp::Jump(0))?;

                self.cur_stack = base_depth;
                let false_pc = u16::try_from(self.ops.len()).ok()?;
                self.lower_inside(if_false)?;

                let (missing_pc, false_end_jump) = if let Some(miss_expr) = if_missing {
                    let fej = self.emit(FlatOp::Jump(0))?;
                    self.cur_stack = base_depth;
                    let mpc = u16::try_from(self.ops.len()).ok()?;
                    self.lower_inside(miss_expr)?;
                    (mpc, Some(fej))
                } else {
                    (true_pc, None)
                };

                let end_pc = u16::try_from(self.ops.len()).ok()?;
                self.ops[branch_idx] = FlatOp::CondBranch {
                    on_false: false_pc,
                    on_missing: missing_pc,
                };
                self.ops[true_end_jump] = FlatOp::Jump(end_pc);
                if let Some(fej) = false_end_jump {
                    self.ops[fej] = FlatOp::Jump(end_pc);
                }
            }
            BoundNumExpr::InList(target, items) => {
                if target.has_running_sum() || items.iter().any(BoundNumExpr::has_running_sum) {
                    return None;
                }
                self.lower(target)?;
                let mut matches = Vec::with_capacity(items.len());
                for item in items {
                    self.lower_inside(item)?;
                    let m_idx = self.emit(FlatOp::InListMatch(0))?;
                    matches.push(m_idx);
                    self.cur_stack -= 1;
                }
                self.emit(FlatOp::InListMiss)?;
                let end_pc = u16::try_from(self.ops.len()).ok()?;
                for m_idx in matches {
                    self.ops[m_idx] = FlatOp::InListMatch(end_pc);
                }
            }
            BoundNumExpr::InRange(z, a, b) => {
                self.lower(z)?;
                self.lower(a)?;
                self.lower(b)?;
                self.emit(FlatOp::InRange)?;
                self.cur_stack -= 2;
            }
            BoundNumExpr::RealStrCol(c) => {
                let slot = self.intern_col(*c)?;
                self.emit(FlatOp::RealStrCol(slot))?;
                self.push_n(1);
            }
            BoundNumExpr::StrNum(num) => {
                let mut read = Vec::new();
                num.for_each_col(&mut |col, other_rows| read.push((col, other_rows)));
                for (col, other_rows) in read {
                    self.intern_col(col)?;
                    if other_rows && !self.subscript_cols.contains(&col) {
                        self.subscript_cols.push(col);
                    }
                }
                let slot = u16::try_from(self.str_nums.len()).ok()?;
                self.str_nums.push(num.as_ref().clone());
                self.emit(FlatOp::StrNum(slot))?;
                self.push_n(1);
            }
            BoundNumExpr::NumFn(value, args) => {
                for arg in args {
                    self.lower(arg)?;
                }
                let slot = u16::try_from(self.num_fns.len()).ok()?;
                self.num_fns.push(value.clone());
                let count = u16::try_from(args.len()).ok()?;
                self.emit(FlatOp::NumFn { slot, args: count })?;
                self.cur_stack -= args.len() - 1;
            }
            BoundNumExpr::RunningSum { slot, inner } => {
                let slot_u16 = u16::try_from(*slot).ok()?;
                self.lower(inner)?;
                self.emit(FlatOp::RunningSum(slot_u16))?;
                self.has_running_sum = true;
            }
            BoundNumExpr::Flat(_)
            | BoundNumExpr::Random(..)
            | BoundNumExpr::Runiform0
            | BoundNumExpr::Runiform2(_, _)
            | BoundNumExpr::Rnormal { .. } => return None,
        }
        Some(())
    }
}

/// The rows of a block: from this one on, or these.
#[derive(Clone, Copy)]
pub(crate) enum FlatChunk<'a> {
    Contig(usize),
    Rows(&'a [usize]),
}

impl FlatChunk<'_> {
    #[inline(always)]
    pub(crate) fn row_at(self, i: usize) -> usize {
        match self {
            Self::Contig(start) => start + i,
            Self::Rows(rows) => rows[i],
        }
    }
}

impl FlatBoundProg {
    fn detect_fast_kernel(ops: &[FlatOp], consts: &[f64]) -> FastKernel {
        match *ops {
            [FlatOp::Col(slot), FlatOp::Const(ci), op] => {
                if let Some(bop) = op.as_binary_op() {
                    FastKernel::ColOpConst {
                        slot,
                        op: bop,
                        rhs: consts[ci as usize],
                    }
                } else {
                    FastKernel::General
                }
            }
            [FlatOp::Const(ci), FlatOp::Col(slot), op] => {
                if let Some(bop) = op.as_binary_op() {
                    FastKernel::ConstOpCol {
                        lhs: consts[ci as usize],
                        op: bop,
                        slot,
                    }
                } else {
                    FastKernel::General
                }
            }
            [FlatOp::Col(lhs), FlatOp::Col(rhs), op] => {
                if let Some(bop) = op.as_binary_op() {
                    FastKernel::ColOpCol { lhs, op: bop, rhs }
                } else {
                    FastKernel::General
                }
            }
            [FlatOp::Col(slot), FlatOp::IsMissing] => FastKernel::ColMissing {
                slot,
                negated: false,
            },
            [
                FlatOp::Col(slot),
                FlatOp::IsMissing,
                FlatOp::Unary(UnaryOp::Not),
            ] => FastKernel::ColMissing {
                slot,
                negated: true,
            },
            [FlatOp::Col(slot), FlatOp::Unary(op)] => FastKernel::UnaryCol { slot, op },
            [FlatOp::Col(slot), FlatOp::UnaryMath(func)] => FastKernel::UnaryMathCol { slot, func },
            [FlatOp::LagCol { slot, offset }] => FastKernel::LagCol { slot, offset },
            [FlatOp::StrEq { col, lit, negated }] => FastKernel::StrEq { col, lit, negated },
            [FlatOp::StrColMissing(col)] => FastKernel::StrColMissing {
                col,
                negated: false,
            },
            [FlatOp::StrColMissing(col), FlatOp::Unary(UnaryOp::Not)] => {
                FastKernel::StrColMissing { col, negated: true }
            }
            [FlatOp::RowNum, FlatOp::Const(ci), op] => {
                if let Some(bop) = op.as_binary_op() {
                    FastKernel::RowNumOpConst {
                        op: bop,
                        rhs: consts[ci as usize],
                    }
                } else {
                    FastKernel::General
                }
            }
            [FlatOp::RowNum, FlatOp::NObs, op] => {
                if let Some(bop) = op.as_binary_op() {
                    FastKernel::RowNumOpNObs { op: bop }
                } else {
                    FastKernel::General
                }
            }
            [FlatOp::RowNum] => FastKernel::RowNum,
            [FlatOp::NObs] => FastKernel::NObs,
            [FlatOp::ESample] => FastKernel::ESample,
            _ => FastKernel::General,
        }
    }

    fn try_lower(expr: &BoundNumExpr) -> Option<Self> {
        let mut lowerer = FlatLowerer::new();
        lowerer.lower(expr)?;
        debug_assert_eq!(lowerer.cur_stack, 1);
        let kernel = if lowerer.has_running_sum {
            FastKernel::General
        } else {
            Self::detect_fast_kernel(&lowerer.ops, &lowerer.consts)
        };
        Some(Self {
            ops: lowerer.ops,
            consts: lowerer.consts,
            cols: lowerer.cols,
            subscript_cols: lowerer.subscript_cols,
            ts_refs: lowerer.ts_refs,
            literals: lowerer.literals,
            str_nums: lowerer.str_nums,
            num_fns: lowerer.num_fns,
            max_stack: lowerer.max_stack,
            nesting: lowerer.max_nesting,
            has_running_sum: lowerer.has_running_sum,
            kernel,
        })
    }

    #[inline]
    fn prepare_cols<'a>(&self, ctx: &BoundEvalCtx<'a>) -> PreparedCols<'a> {
        match self.cols.len() {
            0 => PreparedCols::Empty,
            n @ 1..=8 => {
                let first = ctx.cols.col(self.cols[0]);
                let mut arr = [first; 8];
                for (i, &c) in self.cols.iter().enumerate().skip(1) {
                    arr[i] = ctx.cols.col(c);
                }
                PreparedCols::Inline(arr, n as u8)
            }
            _ => PreparedCols::Heap(self.cols.iter().map(|&c| ctx.cols.col(c)).collect()),
        }
    }

    #[inline(always)]
    fn eval_fast_kernel<'a>(
        &self,
        get_col: impl Fn(usize) -> &'a ColumnData,
        ctx: &BoundEvalCtx<'_>,
        row: usize,
    ) -> Option<f64> {
        Some(match self.kernel {
            FastKernel::General => return None,
            FastKernel::ColOpConst { slot, op, rhs } => {
                let a = col_get_packed_f64(get_col(slot as usize), row);
                packed_binary(op, a, rhs)
            }
            FastKernel::ConstOpCol { lhs, op, slot } => {
                let b = col_get_packed_f64(get_col(slot as usize), row);
                packed_binary(op, lhs, b)
            }
            FastKernel::ColOpCol { lhs, op, rhs } => {
                let a = col_get_packed_f64(get_col(lhs as usize), row);
                let b = col_get_packed_f64(get_col(rhs as usize), row);
                packed_binary(op, a, b)
            }
            FastKernel::ColMissing { slot, negated } => {
                let v = col_get_packed_f64(get_col(slot as usize), row);
                let m = v > MAX_STATA_DOUBLE;
                if if negated { !m } else { m } {
                    1.0
                } else {
                    0.0
                }
            }
            FastKernel::UnaryCol { slot, op } => {
                let a = col_get_packed_f64(get_col(slot as usize), row);
                packed_unary(op, a)
            }
            FastKernel::UnaryMathCol { slot, func } => {
                let a = col_get_packed_f64(get_col(slot as usize), row);
                func.eval_packed(a)
            }
            FastKernel::LagCol { slot, offset } => {
                lag_col_packed_single(get_col(slot as usize), ctx, row, offset)
            }
            FastKernel::StrEq { col, lit, negated } => {
                let eq = col_str_bytes(get_col(col as usize), row)
                    == self.literals[lit as usize].as_slice();
                if if negated { !eq } else { eq } {
                    1.0
                } else {
                    0.0
                }
            }
            FastKernel::StrColMissing { col, negated } => {
                let m = col_str_bytes(get_col(col as usize), row).is_empty();
                if if negated { !m } else { m } {
                    1.0
                } else {
                    0.0
                }
            }
            FastKernel::RowNumOpConst { op, rhs } => {
                let n = match ctx.group_bounds(row) {
                    Some((start, _)) => (row - start + 1) as f64,
                    None => (row + 1) as f64,
                };
                packed_binary(op, n, rhs)
            }
            FastKernel::RowNumOpNObs { op } => {
                let (n, big_n) = match ctx.group_bounds(row) {
                    Some((start, end)) => ((row - start + 1) as f64, (end - start) as f64),
                    None => ((row + 1) as f64, ctx.n_obs as f64),
                };
                packed_binary(op, n, big_n)
            }
            FastKernel::RowNum => match ctx.group_bounds(row) {
                Some((start, _)) => (row - start + 1) as f64,
                None => (row + 1) as f64,
            },
            FastKernel::NObs => match ctx.group_bounds(row) {
                Some((start, end)) => (end - start) as f64,
                None => ctx.n_obs as f64,
            },
            FastKernel::ESample => {
                if ctx
                    .e_sample
                    .rows()
                    .and_then(|mask| mask.get(row).copied())
                    .unwrap_or(false)
                {
                    1.0
                } else {
                    0.0
                }
            }
        })
    }

    #[inline]
    fn eval_direct(&self, ctx: &BoundEvalCtx<'_>, row: usize) -> f64 {
        self.eval_direct_with_sums(ctx, None, row)
    }

    #[inline]
    fn eval_direct_with_sums(
        &self,
        ctx: &BoundEvalCtx<'_>,
        sums: Option<&mut [RunningSumState]>,
        row: usize,
    ) -> f64 {
        if let Some(v) = self.eval_fast_kernel(|slot| ctx.cols.col(self.cols[slot]), ctx, row) {
            return v;
        }
        if self.max_stack <= 8 {
            let mut stack = [0.0f64; 8];
            self.exec_ops(&mut stack, None, ctx, sums, row)
        } else {
            self.eval_large(None, ctx, sums, row)
        }
    }

    #[inline]
    fn eval_prepared(&self, prep: &PreparedCols<'_>, ctx: &BoundEvalCtx<'_>, row: usize) -> f64 {
        self.eval_prepared_with_sums(prep, ctx, None, row)
    }

    #[inline]
    fn eval_prepared_with_sums(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        sums: Option<&mut [RunningSumState]>,
        row: usize,
    ) -> f64 {
        let cols = prep.as_slice();
        if let Some(v) = self.eval_fast_kernel(|slot| cols[slot], ctx, row) {
            return v;
        }
        if self.max_stack <= 8 {
            let mut stack = [0.0f64; 8];
            self.exec_ops(&mut stack, Some(cols), ctx, sums, row)
        } else {
            self.eval_large(Some(cols), ctx, sums, row)
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_large(
        &self,
        cols: Option<&[&ColumnData]>,
        ctx: &BoundEvalCtx<'_>,
        sums: Option<&mut [RunningSumState]>,
        row: usize,
    ) -> f64 {
        if self.max_stack <= 32 {
            let mut stack = [0.0f64; 32];
            self.exec_ops(&mut stack, cols, ctx, sums, row)
        } else {
            let mut stack = vec![0.0f64; self.max_stack];
            self.exec_ops(&mut stack, cols, ctx, sums, row)
        }
    }

    /// Evaluate contiguous rows `start_row..start_row + out.len()` (`out.len() <= FLAT_BLOCK_LEN`)
    /// using per-op block loops so column-type dispatch, opcode dispatch, and binary-op dispatch
    /// are amortized across up to 64 rows at a time.
    #[inline]
    fn eval_block_prepared(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        start_row: usize,
        out: &mut [f64],
    ) {
        self.eval_block_prepared_with_sums(prep, ctx, None, start_row, out);
    }

    #[inline]
    fn eval_block_prepared_with_sums(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        mut sums: Option<&mut [RunningSumState]>,
        start_row: usize,
        out: &mut [f64],
    ) {
        let len = out.len();
        debug_assert!(len <= FLAT_BLOCK_LEN);
        if len == 0 {
            return;
        }
        let cols = prep.as_slice();
        match self.kernel {
            FastKernel::ColOpConst { slot, op, rhs } => {
                col_fill_packed_block(cols[slot as usize], start_row, out);
                eval_binary_block_const_rhs(op, out, rhs);
                return;
            }
            FastKernel::ConstOpCol { lhs, op, slot } => {
                col_fill_packed_block(cols[slot as usize], start_row, out);
                eval_binary_block_const_lhs(op, lhs, out);
                return;
            }
            FastKernel::ColOpCol { lhs, op, rhs } => {
                let mut rhs_buf = [0.0f64; FLAT_BLOCK_LEN];
                col_fill_packed_block(cols[lhs as usize], start_row, out);
                col_fill_packed_block(cols[rhs as usize], start_row, &mut rhs_buf[..len]);
                eval_binary_block(op, out, &rhs_buf[..len]);
                return;
            }
            FastKernel::ColMissing { slot, negated } => {
                col_fill_packed_block(cols[slot as usize], start_row, out);
                if negated {
                    for x in out.iter_mut() {
                        *x = if *x <= MAX_STATA_DOUBLE { 1.0 } else { 0.0 };
                    }
                } else {
                    for x in out.iter_mut() {
                        *x = if *x > MAX_STATA_DOUBLE { 1.0 } else { 0.0 };
                    }
                }
                return;
            }
            FastKernel::UnaryCol { slot, op } => {
                col_fill_packed_block(cols[slot as usize], start_row, out);
                eval_unary_block(op, out);
                return;
            }
            FastKernel::UnaryMathCol { slot, func } => {
                col_fill_packed_block(cols[slot as usize], start_row, out);
                func.eval_block(out);
                return;
            }
            FastKernel::LagCol { slot, offset } => {
                lag_col_fill_packed_block(cols[slot as usize], ctx, start_row, offset, out);
                return;
            }
            FastKernel::RowNum => {
                ctx.row_numbers(start_row, out);
                return;
            }
            FastKernel::NObs => {
                ctx.group_sizes(start_row, out);
                return;
            }
            FastKernel::RowNumOpConst { op, rhs } => {
                ctx.row_numbers(start_row, out);
                eval_binary_block_const_rhs(op, out, rhs);
                return;
            }
            FastKernel::RowNumOpNObs { op } => {
                let mut sizes = [0.0f64; FLAT_BLOCK_LEN];
                ctx.row_numbers(start_row, out);
                ctx.group_sizes(start_row, &mut sizes[..len]);
                eval_binary_block(op, out, &sizes[..len]);
                return;
            }
            FastKernel::General => {}
            _ => {
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self.eval_prepared(prep, ctx, start_row + i);
                }
                return;
            }
        }
        if len >= 4 && self.takes_blocks() {
            self.exec_chunk(cols, ctx, sums, FlatChunk::Contig(start_row), out);
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.eval_prepared_with_sums(prep, ctx, sums.as_deref_mut(), start_row + i);
            }
        }
    }

    /// Evaluate arbitrary selected rows `rows` (`rows.len() <= FLAT_BLOCK_LEN`) using per-op
    /// chunked loops.
    #[inline]
    fn eval_rows_prepared(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        rows: &[usize],
        out: &mut [f64],
    ) {
        self.eval_rows_prepared_with_sums(prep, ctx, None, rows, out);
    }

    #[inline]
    fn eval_rows_prepared_with_sums(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        mut sums: Option<&mut [RunningSumState]>,
        rows: &[usize],
        out: &mut [f64],
    ) {
        let len = rows.len();
        debug_assert_eq!(len, out.len());
        debug_assert!(len <= FLAT_BLOCK_LEN);
        if len == 0 {
            return;
        }
        let cols = prep.as_slice();
        match self.kernel {
            FastKernel::ColOpConst { slot, op, rhs } => {
                col_fill_packed_rows(cols[slot as usize], rows, out);
                eval_binary_block_const_rhs(op, out, rhs);
                return;
            }
            FastKernel::ConstOpCol { lhs, op, slot } => {
                col_fill_packed_rows(cols[slot as usize], rows, out);
                eval_binary_block_const_lhs(op, lhs, out);
                return;
            }
            FastKernel::ColOpCol { lhs, op, rhs } => {
                let mut rhs_buf = [0.0f64; FLAT_BLOCK_LEN];
                col_fill_packed_rows(cols[lhs as usize], rows, out);
                col_fill_packed_rows(cols[rhs as usize], rows, &mut rhs_buf[..len]);
                eval_binary_block(op, out, &rhs_buf[..len]);
                return;
            }
            FastKernel::ColMissing { slot, negated } => {
                col_fill_packed_rows(cols[slot as usize], rows, out);
                if negated {
                    for x in out.iter_mut() {
                        *x = if *x <= MAX_STATA_DOUBLE { 1.0 } else { 0.0 };
                    }
                } else {
                    for x in out.iter_mut() {
                        *x = if *x > MAX_STATA_DOUBLE { 1.0 } else { 0.0 };
                    }
                }
                return;
            }
            FastKernel::UnaryCol { slot, op } => {
                col_fill_packed_rows(cols[slot as usize], rows, out);
                eval_unary_block(op, out);
                return;
            }
            FastKernel::UnaryMathCol { slot, func } => {
                col_fill_packed_rows(cols[slot as usize], rows, out);
                func.eval_block(out);
                return;
            }
            FastKernel::General => {}
            _ => {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = self.eval_prepared(prep, ctx, row);
                }
                return;
            }
        }
        if len >= 4 && self.takes_blocks() {
            self.exec_chunk(cols, ctx, sums, FlatChunk::Rows(rows), out);
        } else {
            for (dst, &row) in out.iter_mut().zip(rows) {
                *dst = self.eval_prepared_with_sums(prep, ctx, sums.as_deref_mut(), row);
            }
        }
    }

    #[inline(never)]
    fn exec_chunk(
        &self,
        cols: &[&ColumnData],
        ctx: &BoundEvalCtx<'_>,
        sums: Option<&mut [RunningSumState]>,
        chunk: FlatChunk<'_>,
        out: &mut [f64],
    ) {
        let mut stack = [[0.0f64; FLAT_BLOCK_LEN]; 8];
        let mut run = BlockRun {
            cols,
            ctx,
            sums,
            stack: &mut stack,
        };
        self.exec_steps(&mut run, 0..self.ops.len(), chunk, out.len(), 0);
        out.copy_from_slice(&stack[0][..out.len()]);
    }

    /// Runs `steps`, which make one value of each of the `len` rows of `chunk`. The values are
    /// at `base` of the stack afterwards; what stands below is not touched.
    #[inline(never)]
    fn exec_steps(
        &self,
        run: &mut BlockRun<'_, '_>,
        steps: std::ops::Range<usize>,
        chunk: FlatChunk<'_>,
        len: usize,
        base: usize,
    ) {
        let (cols, ctx) = (run.cols, run.ctx);
        let mut sp = base;
        let consts = self.consts.as_slice();
        let mut pc = steps.start;

        while pc < steps.end {
            let op = self.ops[pc];
            pc += 1;
            let stack = &mut *run.stack;
            match op {
                FlatOp::Const(ci) => {
                    let number = consts[ci as usize];
                    let next = self.ops[pc..steps.end].first();
                    if let (true, Some(op)) = (sp > base, next.and_then(|op| op.as_binary_op())) {
                        // The right side of an operator, which needs no block of its own.
                        eval_binary_block_const_rhs(op, &mut stack[sp - 1][..len], number);
                        pc += 1;
                    } else {
                        stack[sp][..len].fill(number);
                        sp += 1;
                    }
                }
                FlatOp::Col(slot) => {
                    let dst = &mut stack[sp][..len];
                    match chunk {
                        FlatChunk::Contig(start) => {
                            col_fill_packed_block(cols[slot as usize], start, dst);
                        }
                        FlatChunk::Rows(rows) => {
                            col_fill_packed_rows(cols[slot as usize], rows, dst);
                        }
                    }
                    sp += 1;
                }
                FlatOp::LagCol { slot, offset } => {
                    let col = cols[slot as usize];
                    let dst = &mut stack[sp][..len];
                    match chunk {
                        FlatChunk::Contig(start) => {
                            lag_col_fill_packed_block(col, ctx, start, offset, dst);
                        }
                        FlatChunk::Rows(rows) => {
                            for (d, &row) in dst.iter_mut().zip(rows) {
                                *d = lag_col_packed_single(col, ctx, row, offset);
                            }
                        }
                    }
                    sp += 1;
                }
                FlatOp::Ts(slot) => {
                    let reader = ctx.ts_reader(&self.ts_refs[slot as usize]);
                    let dst = &mut stack[sp][..len];
                    match chunk {
                        FlatChunk::Contig(start) => reader.fill(start, dst),
                        FlatChunk::Rows(rows) => {
                            for (d, &row) in dst.iter_mut().zip(rows) {
                                *d = reader.eval(row).to_packed_double().raw();
                            }
                        }
                    }
                    sp += 1;
                }
                FlatOp::SubscriptCol(slot) => {
                    let col = cols[slot as usize];
                    let buf = &mut stack[sp - 1][..len];
                    match (ctx.groups(), chunk) {
                        (None, _) => subscripts(col, 0..ctx.n_obs, buf),
                        (Some(groups), FlatChunk::Contig(start)) => {
                            for Piece { group, rows } in groups.pieces(start, len) {
                                subscripts(
                                    col,
                                    group,
                                    &mut buf[rows.start - start..rows.end - start],
                                );
                            }
                        }
                        (Some(_), FlatChunk::Rows(rows)) => {
                            for (cell, &row) in buf.iter_mut().zip(rows) {
                                let (start, end) = ctx.group_bounds(row).unwrap_or((0, ctx.n_obs));
                                subscripts(col, start..end, std::slice::from_mut(cell));
                            }
                        }
                    }
                }
                FlatOp::RowNum => {
                    let dst = &mut stack[sp][..len];
                    match chunk {
                        FlatChunk::Contig(start) => ctx.row_numbers(start, dst),
                        FlatChunk::Rows(rows) => {
                            for (d, &row) in dst.iter_mut().zip(rows) {
                                let start = ctx.group_bounds(row).map_or(0, |(start, _)| start);
                                *d = (row - start + 1) as f64;
                            }
                        }
                    }
                    sp += 1;
                }
                FlatOp::NObs => {
                    let dst = &mut stack[sp][..len];
                    match chunk {
                        FlatChunk::Contig(start) => ctx.group_sizes(start, dst),
                        FlatChunk::Rows(rows) => {
                            for (d, &row) in dst.iter_mut().zip(rows) {
                                let (start, end) = ctx.group_bounds(row).unwrap_or((0, ctx.n_obs));
                                *d = (end - start) as f64;
                            }
                        }
                    }
                    sp += 1;
                }
                FlatOp::ESample => {
                    let dst = &mut stack[sp][..len];
                    if let Some(mask) = ctx.e_sample.rows() {
                        for (i, d) in dst.iter_mut().enumerate() {
                            let on = mask.get(chunk.row_at(i)).copied().unwrap_or(false);
                            *d = if on { 1.0 } else { 0.0 };
                        }
                    } else {
                        dst.fill(0.0);
                    }
                    sp += 1;
                }
                FlatOp::StrEq { col, lit, negated } => {
                    let c = cols[col as usize];
                    let target = self.literals[lit as usize].as_slice();
                    let dst = &mut stack[sp][..len];
                    for (i, d) in dst.iter_mut().enumerate() {
                        let eq = col_str_bytes(c, chunk.row_at(i)) == target;
                        *d = if if negated { !eq } else { eq } {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    sp += 1;
                }
                FlatOp::StrColMissing(slot) => {
                    let c = cols[slot as usize];
                    let dst = &mut stack[sp][..len];
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = if col_str_bytes(c, chunk.row_at(i)).is_empty() {
                            1.0
                        } else {
                            0.0
                        };
                    }
                    sp += 1;
                }
                FlatOp::RealStrCol(slot) => {
                    let c = cols[slot as usize];
                    let dst = &mut stack[sp][..len];
                    for (i, d) in dst.iter_mut().enumerate() {
                        *d = crate::runtime::expr_ext::parse_stata_real(col_str_bytes(
                            c,
                            chunk.row_at(i),
                        ))
                        .to_packed_double()
                        .raw();
                    }
                    sp += 1;
                }
                FlatOp::StrNum(slot) => {
                    let rows = (0..len).map(|i| chunk.row_at(i));
                    self.str_nums[slot as usize].eval_into(ctx, rows, &mut stack[sp][..len]);
                    sp += 1;
                }
                FlatOp::NumFn { slot, args } => {
                    let end = sp;
                    sp -= usize::from(args);
                    self.num_fns[slot as usize].of_block(&mut stack[sp..end], len);
                    sp += 1;
                }
                FlatOp::Unary(uop) => {
                    eval_unary_block(uop, &mut stack[sp - 1][..len]);
                }
                FlatOp::Add
                | FlatOp::Sub
                | FlatOp::Mul
                | FlatOp::Div
                | FlatOp::Pow
                | FlatOp::Eq
                | FlatOp::Ne
                | FlatOp::Lt
                | FlatOp::Le
                | FlatOp::Gt
                | FlatOp::Ge
                | FlatOp::And
                | FlatOp::Or => {
                    let bop = op.as_binary_op().expect("binary op");
                    let (left, right) = stack.split_at_mut(sp - 1);
                    eval_binary_block(bop, &mut left[sp - 2][..len], &right[0][..len]);
                    sp -= 1;
                }
                FlatOp::UnaryMath(func) => {
                    func.eval_block(&mut stack[sp - 1][..len]);
                }
                FlatOp::IsMissing => each(
                    &mut stack[sp - 1][..len],
                    #[inline(always)]
                    |x| f64::from(u8::from(x > MAX_STATA_DOUBLE)),
                ),
                FlatOp::Round2 => {
                    let (left, right) = stack.split_at_mut(sp - 1);
                    each_pair(&mut left[sp - 2][..len], &right[0][..len], round_packed);
                    sp -= 1;
                }
                FlatOp::Mod => {
                    let (left, right) = stack.split_at_mut(sp - 1);
                    each_pair(&mut left[sp - 2][..len], &right[0][..len], remainder_packed);
                    sp -= 1;
                }
                FlatOp::Clip => {
                    let (s0, rest) = stack.split_at_mut(sp - 2);
                    let (s1, s2) = rest.split_at_mut(1);
                    each_of_three(
                        &mut s0[sp - 3][..len],
                        (&s1[0][..len], &s2[0][..len]),
                        clip_packed,
                    );
                    sp -= 2;
                }
                FlatOp::Min(k) | FlatOp::Max(k) => {
                    let is_min = matches!(op, FlatOp::Min(_));
                    let count = k as usize;
                    let start = sp - count;
                    let (head, tail) = stack.split_at_mut(start + 1);
                    let best = &mut head[start][..len];
                    each(
                        best,
                        #[inline(always)]
                        |x| {
                            if x <= MAX_STATA_DOUBLE {
                                pack_f64(x)
                            } else {
                                PACKED_MISSING_DOT
                            }
                        },
                    );
                    for other in &tail[..count - 1] {
                        each_pair(
                            best,
                            &other[..len],
                            #[inline(always)]
                            |best, x| {
                                let new = pack_f64(x);
                                let is_better = if is_min { new < best } else { new > best };
                                if (x <= MAX_STATA_DOUBLE) & ((best > MAX_STATA_DOUBLE) | is_better)
                                {
                                    new
                                } else {
                                    best
                                }
                            },
                        );
                    }
                    sp = start + 1;
                }
                FlatOp::InRange => {
                    let (s0, rest) = stack.split_at_mut(sp - 2);
                    let (s1, s2) = rest.split_at_mut(1);
                    each_of_three(
                        &mut s0[sp - 3][..len],
                        (&s1[0][..len], &s2[0][..len]),
                        #[inline(always)]
                        |z, a, b| {
                            let is_from = (a > MAX_STATA_DOUBLE) | (z >= a);
                            f64::from(u8::from((z <= MAX_STATA_DOUBLE) & is_from & (z <= b)))
                        },
                    );
                    sp -= 2;
                }
                FlatOp::RunningSum(slot) => {
                    let sums = run.sums.as_deref_mut();
                    let state = &mut sums
                        .expect("running-sum state provided for FlatOp::RunningSum")
                        [slot as usize];
                    let buf = &mut stack[sp - 1][..len];
                    match chunk {
                        FlatChunk::Contig(start) => ctx.running_sums(start, state, buf),
                        FlatChunk::Rows(rows) => {
                            for (cell, &row) in buf.iter_mut().zip(rows) {
                                ctx.running_sums(row, state, std::slice::from_mut(cell));
                            }
                        }
                    }
                }
                FlatOp::CondBranch { .. } => {
                    pc = self.exec_cond(run, pc - 1, chunk, len, sp - 1);
                }
                FlatOp::InListMatch(_) => {
                    pc = self.exec_in_list(run, pc - 1, chunk, len, sp - 2);
                    sp -= 1;
                }
                FlatOp::InListMiss => stack[sp - 1][..len].fill(0.0),
                FlatOp::ShortCircuitTruthy(_) => {
                    pc = self.exec_any_missing(run, pc - 1, chunk, len, sp - 1);
                }
                FlatOp::Jump(_) => unreachable!("only between the arms of `cond()`"),
            }
        }
        debug_assert_eq!(sp, base + 1);
    }

    #[inline(never)]
    fn exec_ops(
        &self,
        stack: &mut [f64],
        cols: Option<&[&ColumnData]>,
        ctx: &BoundEvalCtx<'_>,
        mut sums: Option<&mut [RunningSumState]>,
        row: usize,
    ) -> f64 {
        let ops = self.ops.as_slice();
        let consts = self.consts.as_slice();
        let n_ops = ops.len();
        let mut pc = 0usize;
        let mut sp = 0usize;

        while pc < n_ops {
            let op = ops[pc];
            pc += 1;
            match op {
                FlatOp::Const(ci) => {
                    stack[sp] = consts[ci as usize];
                    sp += 1;
                }
                FlatOp::Col(slot) => {
                    let col = match cols {
                        Some(cs) => cs[slot as usize],
                        None => ctx.cols.col(self.cols[slot as usize]),
                    };
                    stack[sp] = col_get_packed_f64(col, row);
                    sp += 1;
                }
                FlatOp::LagCol { slot, offset } => {
                    let col = match cols {
                        Some(cs) => cs[slot as usize],
                        None => ctx.cols.col(self.cols[slot as usize]),
                    };
                    stack[sp] = lag_col_packed_single(col, ctx, row, offset);
                    sp += 1;
                }
                FlatOp::Ts(slot) => {
                    let reader = ctx.ts_reader(&self.ts_refs[slot as usize]);
                    stack[sp] = reader.eval(row).to_packed_double().raw();
                    sp += 1;
                }
                FlatOp::SubscriptCol(slot) => {
                    let idx_f = stack[sp - 1];
                    let val = if idx_f > MAX_STATA_DOUBLE {
                        PACKED_MISSING_DOT
                    } else {
                        let (base, span) = match ctx.group_bounds(row) {
                            Some((start, end)) => (start, end - start),
                            None => (0, ctx.n_obs),
                        };
                        match subscript_offset(idx_f, span) {
                            Some(off) => {
                                let col = match cols {
                                    Some(cs) => cs[slot as usize],
                                    None => ctx.cols.col(self.cols[slot as usize]),
                                };
                                col_get_packed_f64(col, base + off)
                            }
                            None => PACKED_MISSING_DOT,
                        }
                    };
                    stack[sp - 1] = val;
                }
                FlatOp::RowNum => {
                    let n = match ctx.group_bounds(row) {
                        Some((start, _)) => (row - start + 1) as f64,
                        None => (row + 1) as f64,
                    };
                    stack[sp] = n;
                    sp += 1;
                }
                FlatOp::NObs => {
                    let n = match ctx.group_bounds(row) {
                        Some((start, end)) => (end - start) as f64,
                        None => ctx.n_obs as f64,
                    };
                    stack[sp] = n;
                    sp += 1;
                }
                FlatOp::ESample => {
                    let on = ctx
                        .e_sample
                        .rows()
                        .and_then(|mask| mask.get(row).copied())
                        .unwrap_or(false);
                    stack[sp] = if on { 1.0 } else { 0.0 };
                    sp += 1;
                }
                FlatOp::StrEq { col, lit, negated } => {
                    let c = match cols {
                        Some(cs) => cs[col as usize],
                        None => ctx.cols.col(self.cols[col as usize]),
                    };
                    let eq = col_str_bytes(c, row) == self.literals[lit as usize].as_slice();
                    stack[sp] = if if negated { !eq } else { eq } {
                        1.0
                    } else {
                        0.0
                    };
                    sp += 1;
                }
                FlatOp::StrColMissing(slot) => {
                    let c = match cols {
                        Some(cs) => cs[slot as usize],
                        None => ctx.cols.col(self.cols[slot as usize]),
                    };
                    stack[sp] = if col_str_bytes(c, row).is_empty() {
                        1.0
                    } else {
                        0.0
                    };
                    sp += 1;
                }
                FlatOp::RealStrCol(slot) => {
                    let c = match cols {
                        Some(cs) => cs[slot as usize],
                        None => ctx.cols.col(self.cols[slot as usize]),
                    };
                    stack[sp] = crate::runtime::expr_ext::parse_stata_real(col_str_bytes(c, row))
                        .to_packed_double()
                        .raw();
                    sp += 1;
                }
                FlatOp::StrNum(slot) => {
                    stack[sp] = self.str_nums[slot as usize].at(ctx, row);
                    sp += 1;
                }
                FlatOp::NumFn { slot, args } => {
                    let value = &self.num_fns[slot as usize];
                    sp -= usize::from(args);
                    stack[sp] = value.of_packed(&stack[sp..sp + usize::from(args)]);
                    sp += 1;
                }
                FlatOp::Unary(uop) => {
                    stack[sp - 1] = packed_unary(uop, stack[sp - 1]);
                }
                FlatOp::Add => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                        pack_f64(a + b)
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
                FlatOp::Sub => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                        pack_f64(a - b)
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
                FlatOp::Mul => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                        pack_f64(a * b)
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
                FlatOp::Div => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE && b != 0.0 {
                        pack_f64(a / b)
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
                FlatOp::Pow => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a <= MAX_STATA_DOUBLE && b <= MAX_STATA_DOUBLE {
                        pack_f64(vmath::power(a, b))
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
                FlatOp::Eq => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a == b { 1.0 } else { 0.0 };
                }
                FlatOp::Ne => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a != b { 1.0 } else { 0.0 };
                }
                FlatOp::Lt => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a < b { 1.0 } else { 0.0 };
                }
                FlatOp::Le => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a <= b { 1.0 } else { 0.0 };
                }
                FlatOp::Gt => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a > b { 1.0 } else { 0.0 };
                }
                FlatOp::Ge => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a >= b { 1.0 } else { 0.0 };
                }
                FlatOp::And => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 };
                }
                FlatOp::Or => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 };
                }
                FlatOp::UnaryMath(func) => {
                    stack[sp - 1] = func.eval_packed(stack[sp - 1]);
                }
                FlatOp::IsMissing => {
                    stack[sp - 1] = if stack[sp - 1] > MAX_STATA_DOUBLE {
                        1.0
                    } else {
                        0.0
                    };
                }
                FlatOp::Round2 => {
                    let y = stack[sp - 1];
                    sp -= 1;
                    stack[sp - 1] = round_packed(stack[sp - 1], y);
                }
                FlatOp::Mod => {
                    let y = stack[sp - 1];
                    let x = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = if x <= MAX_STATA_DOUBLE && y <= MAX_STATA_DOUBLE && y > 0.0 {
                        pack_f64(remainder(x, y))
                    } else {
                        PACKED_MISSING_DOT
                    };
                }
                FlatOp::Clip => {
                    let hi = stack[sp - 1];
                    let lo = stack[sp - 2];
                    let x = stack[sp - 3];
                    sp -= 2;
                    stack[sp - 1] = if x > MAX_STATA_DOUBLE {
                        x
                    } else if lo <= MAX_STATA_DOUBLE && hi <= MAX_STATA_DOUBLE && lo > hi {
                        PACKED_MISSING_DOT
                    } else {
                        let mut v = x;
                        if lo <= MAX_STATA_DOUBLE {
                            v = v.max(lo);
                        }
                        if hi <= MAX_STATA_DOUBLE {
                            v = v.min(hi);
                        }
                        pack_f64(v)
                    };
                }
                FlatOp::Min(k) => {
                    let count = k as usize;
                    let start = sp - count;
                    let mut best: Option<f64> = None;
                    for &v in &stack[start..sp] {
                        if v <= MAX_STATA_DOUBLE {
                            best = Some(match best {
                                Some(cur) => cur.min(v),
                                None => v,
                            });
                        }
                    }
                    sp = start + 1;
                    stack[start] = best.map_or(PACKED_MISSING_DOT, pack_f64);
                }
                FlatOp::Max(k) => {
                    let count = k as usize;
                    let start = sp - count;
                    let mut best: Option<f64> = None;
                    for &v in &stack[start..sp] {
                        if v <= MAX_STATA_DOUBLE {
                            best = Some(match best {
                                Some(cur) => cur.max(v),
                                None => v,
                            });
                        }
                    }
                    sp = start + 1;
                    stack[start] = best.map_or(PACKED_MISSING_DOT, pack_f64);
                }
                FlatOp::InRange => {
                    let b = stack[sp - 1];
                    let a = stack[sp - 2];
                    let z = stack[sp - 3];
                    sp -= 2;
                    let ok = z <= MAX_STATA_DOUBLE && (a > MAX_STATA_DOUBLE || z >= a) && z <= b;
                    stack[sp - 1] = if ok { 1.0 } else { 0.0 };
                }
                FlatOp::Jump(target) => {
                    pc = target as usize;
                }
                FlatOp::CondBranch {
                    on_false,
                    on_missing,
                } => {
                    sp -= 1;
                    let cv = stack[sp];
                    if cv > MAX_STATA_DOUBLE {
                        pc = on_missing as usize;
                    } else if cv == 0.0 {
                        pc = on_false as usize;
                    }
                }
                FlatOp::ShortCircuitTruthy(target) => {
                    let v = stack[sp - 1];
                    if v != 0.0 {
                        stack[sp - 1] = 1.0;
                        pc = target as usize;
                    } else {
                        sp -= 1;
                    }
                }
                FlatOp::InListMatch(target) => {
                    let cand = stack[sp - 1];
                    let tv = stack[sp - 2];
                    sp -= 1;
                    if tv == cand {
                        stack[sp - 1] = 1.0;
                        pc = target as usize;
                    }
                }
                FlatOp::InListMiss => {
                    stack[sp - 1] = 0.0;
                }
                FlatOp::RunningSum(slot) => {
                    let raw = stack[sp - 1];
                    let x = if raw <= MAX_STATA_DOUBLE { raw } else { 0.0 };
                    let group_start = ctx.group_bounds(row).map_or(0, |(s, _)| s);
                    let state = &mut sums
                        .as_deref_mut()
                        .expect("running-sum state provided for FlatOp::RunningSum")
                        [slot as usize];
                    let total = if state.last_group == Some(group_start) {
                        state.total + x
                    } else {
                        state.last_group = Some(group_start);
                        x
                    };
                    state.total = total;
                    stack[sp - 1] = pack_f64(total);
                }
            }
        }
        debug_assert_eq!(sp, 1);
        stack[0]
    }
}

/// Per-call-site accumulator for [`BoundNumExpr::RunningSum`] during sequential
/// `generate` / `replace` evaluation. Automatically resets on each `by:` group boundary.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RunningSumState {
    last_group: Option<usize>,
    total: f64,
}

#[cfg(test)]
thread_local! {
    /// Rows this thread evaluated one at a time with [`BoundNumExpr::eval_pure`].
    pub(crate) static EVAL_PURE_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Pre-bound, infallible per-row numeric expression with all variable/scalar references resolved
/// once up front against the active dataset and session.
#[derive(Debug, Clone)]
pub(crate) enum BoundNumExpr {
    Const(StataNum),
    Col(usize),
    SubscriptCol {
        col: usize,
        index: Box<BoundNumExpr>,
    },
    /// Time-series term (`L.x`, `D2.x`), read from the live columns row by row.
    Ts(Box<BoundTsRef>),
    RowNum,
    NObs,
    ESample,
    StrEq {
        col: usize,
        literal: Vec<u8>,
        negated: bool,
    },
    Unary(UnaryOp, Box<BoundNumExpr>),
    Binary(BinaryOp, Box<BoundNumExpr>, Box<BoundNumExpr>),
    Missing(Vec<BoundMissingArg>),
    UnaryMath(UnaryMathFn, Box<BoundNumExpr>),
    Round2(Box<BoundNumExpr>, Box<BoundNumExpr>),
    Mod(Box<BoundNumExpr>, Box<BoundNumExpr>),
    Clip(Box<BoundNumExpr>, Box<BoundNumExpr>, Box<BoundNumExpr>),
    Min(Vec<BoundNumExpr>),
    Max(Vec<BoundNumExpr>),
    Cond {
        cond: Box<BoundNumExpr>,
        if_true: Box<BoundNumExpr>,
        if_false: Box<BoundNumExpr>,
        if_missing: Option<Box<BoundNumExpr>>,
    },
    InList(Box<BoundNumExpr>, Vec<BoundNumExpr>),
    InRange(Box<BoundNumExpr>, Box<BoundNumExpr>, Box<BoundNumExpr>),
    RealStrCol(usize),
    /// A number computed from strings (`strlen()`, `strpos()`, `s > "m"`).
    StrNum(Box<BoundStrNum>),
    /// A function of numbers alone (`year()`, `float()`, `ttail()`).
    NumFn(AnyNumFn, Vec<BoundNumExpr>),
    Runiform0,
    Runiform2(Box<BoundNumExpr>, Box<BoundNumExpr>),
    Rnormal {
        mean: Option<Box<BoundNumExpr>>,
        sd: Option<Box<BoundNumExpr>>,
    },
    /// Any other function that draws random numbers, of its parameters.
    Random(num_fns::RandomFn, Vec<BoundNumExpr>),
    /// Sequential running `sum(exp)` accumulator bound to `slot` in `&mut [RunningSumState]`.
    RunningSum {
        slot: usize,
        inner: Box<BoundNumExpr>,
    },
    /// Flat iterative packed-`f64` program lowered from a compound pure [`BoundNumExpr`].
    Flat(Box<FlatBoundProg>),
}

/// The value of a function of finite numbers, `None` for missing. The texts that some functions of
/// dates also take are never given here.
pub(crate) type NumFn = fn(&[f64], &[&[u8]]) -> Option<f64>;
/// The most numbers a function of a [`BoundNumExpr`] takes.
const MAX_FN_ARGS: usize = 16;

/// A function of numbers alone.
#[derive(Debug, Clone)]
pub(crate) enum AnyNumFn {
    /// It is missing as soon as one of the numbers is.
    Finite(NumFn),
    Shared(SharedFn),
    /// It has a rule of its own for missing numbers.
    Any(fn(&[StataNum]) -> StataNum),
    /// `normalden()` or `lnnormalden()` of two or three numbers.
    Density(num_fns::Density),
    /// The element of a matrix for one or two subscripts.
    Element(Arc<num_fns::Elements>),
    WithTexts(Arc<num_fns::WithTexts>),
}

impl AnyNumFn {
    /// The values for the first `len` numbers of each argument, put in place of the first one.
    /// Not a part of the loop over the operations, which would get slower for all others.
    #[inline(never)]
    fn of_block(&self, args: &mut [[f64; FLAT_BLOCK_LEN]], len: usize) {
        match self {
            Self::Shared(function) => return function.of_block(args, len),
            Self::Density(function) => return function.of_block(args, len),
            _ => {}
        }
        if let (Self::Finite(value), [numbers]) = (self, &mut *args) {
            for x in &mut numbers[..len] {
                *x = if *x > MAX_STATA_DOUBLE {
                    PACKED_MISSING_DOT
                } else {
                    value(&[*x], &[]).map_or(PACKED_MISSING_DOT, pack_f64)
                };
            }
            return;
        }
        let mut x = [0.0; MAX_FN_ARGS];
        for i in 0..len {
            for (x, arg) in x.iter_mut().zip(&*args) {
                *x = arg[i];
            }
            args[0][i] = self.of_packed(&x[..args.len()]);
        }
    }

    /// The value for at most [`MAX_FN_ARGS`] packed numbers.
    #[inline(never)]
    fn of_packed(&self, args: &[f64]) -> f64 {
        let missing = || args.iter().any(|&x| x > MAX_STATA_DOUBLE);
        match self {
            Self::Finite(_) if missing() => PACKED_MISSING_DOT,
            Self::Finite(value) => value(args, &[]).map_or(PACKED_MISSING_DOT, pack_f64),
            Self::Shared(function) => function.of_packed(args),
            Self::Density(function) => function.of_packed(args),
            Self::Element(elements) => elements.at(args),
            Self::WithTexts(function) => function.of_packed(args),
            Self::Any(value) => {
                let mut x = [StataNum::Finite(0.0); MAX_FN_ARGS];
                for (x, &arg) in x.iter_mut().zip(args) {
                    *x = PackedDouble::from_raw(arg).to_stata_num();
                }
                value(&x[..args.len()]).to_packed_double().raw()
            }
        }
    }

    /// The value for at most [`MAX_FN_ARGS`] numbers.
    pub(super) fn of(&self, args: &[StataNum]) -> StataNum {
        let mut x = [0.0; MAX_FN_ARGS];
        for (x, arg) in x.iter_mut().zip(args) {
            *x = arg.to_packed_double().raw();
        }
        PackedDouble::from_raw(self.of_packed(&x[..args.len()])).to_stata_num()
    }
}

impl BoundNumExpr {
    /// The value in `row` of an expression without random draws and running sums.
    #[inline]
    pub(super) fn at(&self, ctx: &BoundEvalCtx<'_>, row: usize) -> StataNum {
        match self {
            Self::Const(value) => *value,
            _ => self.eval_pure_packed(ctx, row).to_stata_num(),
        }
    }

    /// Call `found(column, whether other rows of it are read)` for every column in `self`, which
    /// is a constant, a column or a flat program.
    pub(super) fn for_each_col(&self, found: &mut dyn FnMut(usize, bool)) {
        match self {
            Self::Col(col) => found(*col, false),
            Self::Flat(prog) => {
                for &col in &prog.cols {
                    found(col, prog.subscript_cols.contains(&col));
                }
            }
            other => debug_assert!(matches!(other, Self::Const(_))),
        }
    }

    fn into_flat_if_pure(self) -> Self {
        if matches!(self, Self::Const(_) | Self::Col(_) | Self::Flat(_)) {
            return self;
        }
        if !self.has_rng() {
            return match FlatBoundProg::try_lower(&self) {
                Some(prog) => Self::Flat(Box::new(prog)),
                None => self,
            };
        }
        // Stateful expression: recursively flatten every pure subtree so `eval_inner` still
        // executes pure sub-expressions on the flat packed-`f64` stack.
        match self {
            Self::RunningSum { slot, inner } => Self::RunningSum {
                slot,
                inner: Box::new(inner.into_flat_if_pure()),
            },
            Self::SubscriptCol { col, index } => Self::SubscriptCol {
                col,
                index: Box::new(index.into_flat_if_pure()),
            },
            Self::Unary(op, inner) => Self::Unary(op, Box::new(inner.into_flat_if_pure())),
            Self::UnaryMath(f, inner) => Self::UnaryMath(f, Box::new(inner.into_flat_if_pure())),
            Self::Binary(op, l, r) => Self::Binary(
                op,
                Box::new(l.into_flat_if_pure()),
                Box::new(r.into_flat_if_pure()),
            ),
            Self::Round2(x, y) => Self::Round2(
                Box::new(x.into_flat_if_pure()),
                Box::new(y.into_flat_if_pure()),
            ),
            Self::Mod(x, y) => Self::Mod(
                Box::new(x.into_flat_if_pure()),
                Box::new(y.into_flat_if_pure()),
            ),
            Self::Clip(x, lo, hi) => Self::Clip(
                Box::new(x.into_flat_if_pure()),
                Box::new(lo.into_flat_if_pure()),
                Box::new(hi.into_flat_if_pure()),
            ),
            Self::Min(args) => Self::Min(args.into_iter().map(Self::into_flat_if_pure).collect()),
            Self::Max(args) => Self::Max(args.into_iter().map(Self::into_flat_if_pure).collect()),
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => Self::Cond {
                cond: Box::new(cond.into_flat_if_pure()),
                if_true: Box::new(if_true.into_flat_if_pure()),
                if_false: Box::new(if_false.into_flat_if_pure()),
                if_missing: if_missing.map(|e| Box::new(e.into_flat_if_pure())),
            },
            Self::InRange(z, a, b) => Self::InRange(
                Box::new(z.into_flat_if_pure()),
                Box::new(a.into_flat_if_pure()),
                Box::new(b.into_flat_if_pure()),
            ),
            Self::Runiform2(a, b) => Self::Runiform2(
                Box::new(a.into_flat_if_pure()),
                Box::new(b.into_flat_if_pure()),
            ),
            Self::Rnormal { mean, sd } => Self::Rnormal {
                mean: mean.map(|e| Box::new(e.into_flat_if_pure())),
                sd: sd.map(|e| Box::new(e.into_flat_if_pure())),
            },
            Self::NumFn(value, args) => Self::NumFn(
                value,
                args.into_iter().map(Self::into_flat_if_pure).collect(),
            ),
            Self::Random(function, args) => {
                let args = args.into_iter().map(Self::into_flat_if_pure).collect();
                Self::Random(function, args)
            }
            other => other,
        }
    }

    /// Compile `expr` into a pre-bound numeric evaluator against `session`.
    /// If `forbid_subscript_col` is `Some(idx)`, subscripts on column `idx` cause `None` (so
    /// `replace x = x[_n-1]` falls back to sequential evaluation), while current-row `Col(idx)`
    /// remains allowed. If `allow_rng` is `false`, any RNG call returns `None`.
    pub(crate) fn compile(
        expr: &Expr,
        session: &StataSession,
        forbid_subscript_col: Option<usize>,
        allow_rng: bool,
    ) -> Option<Self> {
        Self::compile_inner(expr, session, forbid_subscript_col, allow_rng, None)
            .map(Self::into_flat_if_pure)
    }

    /// Compile `expr` into a pre-bound numeric evaluator that also supports sequential running
    /// `sum(...)` accumulators for `generate` / `replace` RHS expressions. Returns the compiled
    /// expression along with the number of distinct `RunningSumState` slots required.
    pub(crate) fn compile_with_running_sum(
        expr: &Expr,
        session: &StataSession,
        forbid_subscript_col: Option<usize>,
        allow_rng: bool,
    ) -> Option<(Self, usize)> {
        let mut sum_slots = 0usize;
        let bound = Self::compile_inner(
            expr,
            session,
            forbid_subscript_col,
            allow_rng,
            Some(&mut sum_slots),
        )?;
        Some((bound.into_flat_if_pure(), sum_slots))
    }

    fn compile_inner(
        expr: &Expr,
        session: &StataSession,
        forbid_subscript_col: Option<usize>,
        allow_rng: bool,
        mut sum_slots: Option<&mut usize>,
    ) -> Option<Self> {
        let ds = session.dataset();
        match expr {
            Expr::Num(n) => Some(Self::Const(*n)),
            Expr::Str(_) => None,
            // Its errors (no `tsset`, not sorted, unknown name) are left to the row evaluator.
            Expr::TsVar { chain, var } => {
                let ts_ref = BoundTsRef::bind(ds, chain, var).ok()?;
                if ts_ref.columns().any(|c| Some(c) == forbid_subscript_col) {
                    return None;
                }
                Some(Self::Ts(Box::new(ts_ref)))
            }
            Expr::Coef(reference) => match eval_coef_reference(session, reference).ok()? {
                StataValue::Numeric(n) => Some(Self::Const(n)),
                _ => None,
            },
            Expr::Ident(name) => match name.as_str() {
                "_rc" => Some(Self::Const(StataNum::Finite(f64::from(session.last_rc())))),
                "_pi" => Some(Self::Const(StataNum::Finite(std::f64::consts::PI))),
                "_cons" => Some(Self::Const(StataNum::Finite(1.0))),
                "_n" => Some(Self::RowNum),
                "_N" => Some(Self::NObs),
                _ => {
                    let abbrev = abbreviated_variable_idx(ds, name).ok()?;
                    if let Some(col_idx) = abbrev {
                        if ds.variables()[col_idx].storage_type().is_numeric() {
                            return Some(Self::Col(col_idx));
                        }
                        return None;
                    }
                    match session.scalar(name)? {
                        StataScalar::Float(v) => Some(Self::Const(StataNum::from_f64(*v))),
                        StataScalar::Missing(m) => Some(Self::Const(StataNum::Missing(*m))),
                        StataScalar::String(_) => None,
                    }
                }
            },
            Expr::Subscript { name, index } => {
                let col_idx = abbreviated_variable_idx(ds, name).ok()??;
                if Some(col_idx) == forbid_subscript_col {
                    return None;
                }
                if !ds.variables()[col_idx].storage_type().is_numeric() {
                    return None;
                }
                let bound_idx = Self::compile_inner(
                    index,
                    session,
                    forbid_subscript_col,
                    allow_rng,
                    sum_slots,
                )?;
                Some(Self::SubscriptCol {
                    col: col_idx,
                    index: Box::new(bound_idx),
                })
            }
            Expr::Unary { op, expr } => {
                let inner =
                    Self::compile_inner(expr, session, forbid_subscript_col, allow_rng, sum_slots)?;
                if let Self::Const(v) = inner {
                    return Some(Self::Const(numeric_unary(*op, v)));
                }
                Some(Self::Unary(*op, Box::new(inner)))
            }
            Expr::Binary { op, left, right } => {
                if matches!(op, BinaryOp::Eq | BinaryOp::Ne)
                    && let Some(str_eq) = compile_str_eq(left, right, *op == BinaryOp::Ne, session)
                {
                    return Some(str_eq);
                }
                if matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                ) && str_expr::is_string(left, session)
                {
                    let (op, forbid) = (*op, forbid_subscript_col);
                    return BoundStrNum::compile_comparison(op, left, right, session, forbid)
                        .map(Self::str_num);
                }
                let lhs = Self::compile_inner(
                    left,
                    session,
                    forbid_subscript_col,
                    allow_rng,
                    sum_slots.as_deref_mut(),
                )?;
                let rhs = Self::compile_inner(
                    right,
                    session,
                    forbid_subscript_col,
                    allow_rng,
                    sum_slots,
                )?;
                if let (Self::Const(a), Self::Const(b)) = (&lhs, &rhs) {
                    return Some(Self::Const(numeric_binary(*op, *a, *b)));
                }
                Some(Self::Binary(*op, Box::new(lhs), Box::new(rhs)))
            }
            Expr::Call { name, args } => compile_call(
                name,
                args,
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots,
            ),
        }
    }

    fn str_num(num: BoundStrNum) -> Self {
        Self::StrNum(Box::new(num))
    }

    #[must_use]
    pub(crate) fn has_rng(&self) -> bool {
        match self {
            Self::Runiform0 | Self::Runiform2(_, _) | Self::Rnormal { .. } | Self::Random(..) => {
                true
            }
            Self::Const(_)
            | Self::Col(_)
            | Self::Ts(_)
            | Self::RowNum
            | Self::NObs
            | Self::ESample
            | Self::StrEq { .. }
            | Self::RealStrCol(_)
            | Self::StrNum(_)
            | Self::Flat(_) => false,
            Self::SubscriptCol { index, .. }
            | Self::Unary(_, index)
            | Self::UnaryMath(_, index)
            | Self::RunningSum { inner: index, .. } => index.has_rng(),
            Self::Binary(_, a, b) | Self::Round2(a, b) | Self::Mod(a, b) => {
                a.has_rng() || b.has_rng()
            }
            Self::Clip(a, b, c) => a.has_rng() || b.has_rng() || c.has_rng(),
            Self::Missing(args) => args.iter().any(|a| match a {
                BoundMissingArg::Num(e) => e.has_rng(),
                BoundMissingArg::StrCol(_) => false,
            }),
            Self::Min(args) | Self::Max(args) | Self::NumFn(_, args) => {
                args.iter().any(Self::has_rng)
            }
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                cond.has_rng()
                    || if_true.has_rng()
                    || if_false.has_rng()
                    || if_missing.as_deref().is_some_and(Self::has_rng)
            }
            Self::InList(target, items) => target.has_rng() || items.iter().any(Self::has_rng),
            Self::InRange(z, a, b) => z.has_rng() || a.has_rng() || b.has_rng(),
        }
    }

    #[must_use]
    pub(crate) fn has_running_sum(&self) -> bool {
        match self {
            Self::RunningSum { .. } => true,
            Self::Flat(prog) => prog.has_running_sum,
            Self::Const(_)
            | Self::Col(_)
            | Self::Ts(_)
            | Self::RowNum
            | Self::NObs
            | Self::ESample
            | Self::StrEq { .. }
            | Self::RealStrCol(_)
            | Self::StrNum(_)
            | Self::Runiform0 => false,
            Self::SubscriptCol { index, .. }
            | Self::Unary(_, index)
            | Self::UnaryMath(_, index) => index.has_running_sum(),
            Self::Binary(_, a, b)
            | Self::Round2(a, b)
            | Self::Mod(a, b)
            | Self::Runiform2(a, b) => a.has_running_sum() || b.has_running_sum(),
            Self::Clip(a, b, c) | Self::InRange(a, b, c) => {
                a.has_running_sum() || b.has_running_sum() || c.has_running_sum()
            }
            Self::Rnormal { mean, sd } => {
                mean.as_deref().is_some_and(Self::has_running_sum)
                    || sd.as_deref().is_some_and(Self::has_running_sum)
            }
            Self::Missing(args) => args.iter().any(|a| match a {
                BoundMissingArg::Num(e) => e.has_running_sum(),
                BoundMissingArg::StrCol(_) => false,
            }),
            Self::Min(args) | Self::Max(args) | Self::NumFn(_, args) | Self::Random(_, args) => {
                args.iter().any(Self::has_running_sum)
            }
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                cond.has_running_sum()
                    || if_true.has_running_sum()
                    || if_false.has_running_sum()
                    || if_missing.as_deref().is_some_and(Self::has_running_sum)
            }
            Self::InList(target, items) => {
                target.has_running_sum() || items.iter().any(Self::has_running_sum)
            }
        }
    }

    #[must_use]
    pub(crate) fn references_col(&self, col_idx: usize) -> bool {
        match self {
            Self::Col(c) | Self::StrEq { col: c, .. } | Self::RealStrCol(c) => *c == col_idx,
            Self::Flat(prog) => prog.cols.contains(&col_idx),
            Self::Ts(ts_ref) => ts_ref.columns().any(|c| c == col_idx),
            Self::SubscriptCol { col, index } => *col == col_idx || index.references_col(col_idx),
            Self::Const(_) | Self::RowNum | Self::NObs | Self::ESample | Self::Runiform0 => false,
            Self::Unary(_, e) | Self::UnaryMath(_, e) | Self::RunningSum { inner: e, .. } => {
                e.references_col(col_idx)
            }
            Self::Binary(_, a, b)
            | Self::Round2(a, b)
            | Self::Mod(a, b)
            | Self::Runiform2(a, b) => a.references_col(col_idx) || b.references_col(col_idx),
            Self::Clip(a, b, c) => {
                a.references_col(col_idx) || b.references_col(col_idx) || c.references_col(col_idx)
            }
            Self::Rnormal { mean, sd } => {
                mean.as_deref().is_some_and(|e| e.references_col(col_idx))
                    || sd.as_deref().is_some_and(|e| e.references_col(col_idx))
            }
            Self::Missing(args) => args.iter().any(|a| match a {
                BoundMissingArg::Num(e) => e.references_col(col_idx),
                BoundMissingArg::StrCol(c) => *c == col_idx,
            }),
            Self::Min(args) | Self::Max(args) | Self::NumFn(_, args) | Self::Random(_, args) => {
                args.iter().any(|e| e.references_col(col_idx))
            }
            Self::StrNum(num) => {
                let mut hit = false;
                num.for_each_col(&mut |col, _| hit |= col == col_idx);
                hit
            }
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                cond.references_col(col_idx)
                    || if_true.references_col(col_idx)
                    || if_false.references_col(col_idx)
                    || if_missing
                        .as_deref()
                        .is_some_and(|e| e.references_col(col_idx))
            }
            Self::InList(target, items) => {
                target.references_col(col_idx) || items.iter().any(|e| e.references_col(col_idx))
            }
            Self::InRange(z, a, b) => {
                z.references_col(col_idx) || a.references_col(col_idx) || b.references_col(col_idx)
            }
        }
    }

    /// Whether this expression contains any subscripted reference `col[index]` targeting `col_idx`
    /// (indicating potential cross-row read-after-write dependence during `replace`).
    #[must_use]
    pub(crate) fn has_subscript_on(&self, col_idx: usize) -> bool {
        match self {
            Self::SubscriptCol { col, index } => *col == col_idx || index.has_subscript_on(col_idx),
            Self::Flat(prog) => prog.subscript_cols.contains(&col_idx),
            Self::Ts(ts_ref) => ts_ref.columns().any(|c| c == col_idx),
            Self::Const(_)
            | Self::Col(_)
            | Self::RowNum
            | Self::NObs
            | Self::ESample
            | Self::StrEq { .. }
            | Self::RealStrCol(_)
            | Self::Runiform0 => false,
            Self::Unary(_, e) | Self::UnaryMath(_, e) | Self::RunningSum { inner: e, .. } => {
                e.has_subscript_on(col_idx)
            }
            Self::Binary(_, a, b)
            | Self::Round2(a, b)
            | Self::Mod(a, b)
            | Self::Runiform2(a, b) => a.has_subscript_on(col_idx) || b.has_subscript_on(col_idx),
            Self::Clip(a, b, c) | Self::InRange(a, b, c) => {
                a.has_subscript_on(col_idx)
                    || b.has_subscript_on(col_idx)
                    || c.has_subscript_on(col_idx)
            }
            Self::Rnormal { mean, sd } => {
                mean.as_deref().is_some_and(|e| e.has_subscript_on(col_idx))
                    || sd.as_deref().is_some_and(|e| e.has_subscript_on(col_idx))
            }
            Self::Missing(args) => args.iter().any(|a| match a {
                BoundMissingArg::Num(e) => e.has_subscript_on(col_idx),
                BoundMissingArg::StrCol(_) => false,
            }),
            Self::Min(args) | Self::Max(args) | Self::NumFn(_, args) | Self::Random(_, args) => {
                args.iter().any(|e| e.has_subscript_on(col_idx))
            }
            Self::StrNum(num) => {
                let mut hit = false;
                num.for_each_col(&mut |col, other_rows| hit |= other_rows && col == col_idx);
                hit
            }
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => {
                cond.has_subscript_on(col_idx)
                    || if_true.has_subscript_on(col_idx)
                    || if_false.has_subscript_on(col_idx)
                    || if_missing
                        .as_deref()
                        .is_some_and(|e| e.has_subscript_on(col_idx))
            }
            Self::InList(target, items) => {
                target.has_subscript_on(col_idx)
                    || items.iter().any(|e| e.has_subscript_on(col_idx))
            }
        }
    }

    /// Evaluate a pure (`!self.has_rng() && !self.has_running_sum()`) expression over `0..len`
    /// (with optional row mask), parallelizing across fixed chunks via
    /// [`crate::parallel::try_run_in_pool`] when `threads > 1 && len >= PARALLEL_EXPR_THRESHOLD`.
    /// Bit-identical to `threads == 1`.
    pub(crate) fn eval_pure_vec(
        &self,
        ctx: &BoundEvalCtx<'_>,
        mask: Option<&[bool]>,
        threads: usize,
    ) -> Vec<StataNum> {
        debug_assert!(
            !self.has_rng() && !self.has_running_sum(),
            "eval_pure_vec requires a pure expression"
        );
        let len = mask.map_or(ctx.n_obs, <[bool]>::len);
        let missing = StataNum::Missing(StataMissing::Dot);
        if len == 0 {
            return Vec::new();
        }
        if let Self::Const(val) = self {
            return match mask {
                None => vec![*val; len],
                Some(m) => m
                    .iter()
                    .map(|&on| if on { *val } else { missing })
                    .collect(),
            };
        }

        let prep = self.prepare_cols(ctx);

        let rows = DenseRows {
            first: 0,
            end: len,
            mask,
            whole_from: self.whole_from(),
        };
        let unpacked = |value| PackedDouble::from_raw(value).to_stata_num();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let count = |_| false;
            if let Some((out, _)) =
                self.collect_in_parallel(threads, &prep, ctx, len, rows, missing, unpacked, count)
            {
                return out;
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = threads;

        match mask {
            None => {
                let mut out = Vec::with_capacity(len);
                let mut buf = [0.0f64; FLAT_BLOCK_LEN];
                let mut row = 0usize;
                while row < len {
                    let n = (len - row).min(FLAT_BLOCK_LEN);
                    self.eval_block_packed_prepared(&prep, ctx, row, &mut buf[..n]);
                    out.extend(buf[..n].iter().copied().map(unpacked));
                    row += n;
                }
                out
            }
            Some(_) => {
                let mut out = vec![missing; len];
                let mut places = [0; FLAT_BLOCK_LEN];
                let mut values = [0.0; FLAT_BLOCK_LEN];
                for start in (0..len).step_by(FLAT_BLOCK_LEN) {
                    let n = (len - start).min(FLAT_BLOCK_LEN);
                    let block = rows.block(start, n, &mut places);
                    let values = self.eval_row_block(&prep, ctx, None, &block, &mut values);
                    block.zip_cells(&mut out, 0, values, |cell, value, on| {
                        *cell = if on { unpacked(value) } else { *cell };
                    });
                }
                out
            }
        }
    }

    #[inline]
    pub(crate) fn prepare_cols<'a>(&self, ctx: &BoundEvalCtx<'a>) -> PreparedCols<'a> {
        match self {
            Self::Col(idx) => PreparedCols::Inline([ctx.cols.col(*idx); 8], 1),
            Self::Flat(prog) => prog.prepare_cols(ctx),
            _ => PreparedCols::Empty,
        }
    }

    /// Evaluate a contiguous block `start_row..start_row + out.len()` (`out.len() <= FLAT_BLOCK_LEN`)
    /// into canonical packed-`f64` values.
    #[inline]
    pub(crate) fn eval_block_packed_prepared(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        start_row: usize,
        out: &mut [f64],
    ) {
        debug_assert!(!self.has_rng() && !self.has_running_sum());
        debug_assert!(out.len() <= FLAT_BLOCK_LEN);
        match self {
            Self::Const(v) => out.fill(v.to_packed_double().raw()),
            Self::Col(_) => col_fill_packed_block(prep.get(0), start_row, out),
            Self::Flat(prog) => prog.eval_block_prepared(prep, ctx, start_row, out),
            _ => {
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self
                        .eval_inner(ctx, None, None, start_row + i)
                        .to_packed_double()
                        .raw();
                }
            }
        }
    }

    /// Evaluate up to [`FLAT_BLOCK_LEN`] arbitrary row indices `rows` into canonical packed-`f64`
    /// values.
    #[inline]
    pub(crate) fn eval_rows_packed_prepared(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        rows: &[usize],
        out: &mut [f64],
    ) {
        debug_assert!(!self.has_rng() && !self.has_running_sum());
        debug_assert_eq!(rows.len(), out.len());
        debug_assert!(rows.len() <= FLAT_BLOCK_LEN);
        match self {
            Self::Const(v) => out.fill(v.to_packed_double().raw()),
            Self::Col(_) => col_fill_packed_rows(prep.get(0), rows, out),
            Self::Flat(prog) => prog.eval_rows_prepared(prep, ctx, rows, out),
            _ => {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = self
                        .eval_inner(ctx, None, None, row)
                        .to_packed_double()
                        .raw();
                }
            }
        }
    }

    /// Evaluate a contiguous block `start_row..start_row + out.len()` (`out.len() <= FLAT_BLOCK_LEN`)
    /// into canonical packed-`f64` values, threading sequential running-sum accumulators when present.
    #[inline]
    pub(crate) fn eval_block_packed_with_sums(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        mut sums: Option<&mut [RunningSumState]>,
        start_row: usize,
        out: &mut [f64],
    ) {
        debug_assert!(!self.has_rng());
        debug_assert!(out.len() <= FLAT_BLOCK_LEN);
        match self {
            Self::Const(v) => out.fill(v.to_packed_double().raw()),
            Self::Col(_) => col_fill_packed_block(prep.get(0), start_row, out),
            Self::Flat(prog) => prog.eval_block_prepared_with_sums(prep, ctx, sums, start_row, out),
            _ => {
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self
                        .eval_inner(ctx, None, sums.as_deref_mut(), start_row + i)
                        .to_packed_double()
                        .raw();
                }
            }
        }
    }

    /// Evaluate up to [`FLAT_BLOCK_LEN`] arbitrary row indices `rows` into canonical packed-`f64`
    /// values, threading sequential running-sum accumulators when present.
    #[inline]
    pub(crate) fn eval_rows_packed_with_sums(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        mut sums: Option<&mut [RunningSumState]>,
        rows: &[usize],
        out: &mut [f64],
    ) {
        debug_assert!(!self.has_rng());
        debug_assert_eq!(rows.len(), out.len());
        debug_assert!(rows.len() <= FLAT_BLOCK_LEN);
        match self {
            Self::Const(v) => out.fill(v.to_packed_double().raw()),
            Self::Col(_) => col_fill_packed_rows(prep.get(0), rows, out),
            Self::Flat(prog) => prog.eval_rows_prepared_with_sums(prep, ctx, sums, rows, out),
            _ => {
                for (dst, &row) in out.iter_mut().zip(rows) {
                    *dst = self
                        .eval_inner(ctx, None, sums.as_deref_mut(), row)
                        .to_packed_double()
                        .raw();
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn eval_pure_packed(&self, ctx: &BoundEvalCtx<'_>, row: usize) -> PackedDouble {
        debug_assert!(!self.has_rng() && !self.has_running_sum());
        match self {
            Self::Const(v) => v.to_packed_double(),
            Self::Col(idx) => PackedDouble::from_raw(col_get_packed_f64(ctx.cols.col(*idx), row)),
            Self::Flat(prog) => PackedDouble::from_raw(prog.eval_direct(ctx, row)),
            _ => self.eval_inner(ctx, None, None, row).to_packed_double(),
        }
    }

    #[inline]
    pub(crate) fn eval_pure(&self, ctx: &BoundEvalCtx<'_>, row: usize) -> StataNum {
        #[cfg(test)]
        EVAL_PURE_ROWS.with(|rows| rows.set(rows.get() + 1));
        debug_assert!(!self.has_running_sum());
        match self {
            Self::Const(v) => *v,
            Self::Col(idx) => ctx.cols.col(*idx).get_num(row).expect("valid numeric row"),
            Self::Flat(prog) => PackedDouble::from_raw(prog.eval_direct(ctx, row)).to_stata_num(),
            _ => self.eval_inner(ctx, None, None, row),
        }
    }

    #[inline]
    pub(crate) fn eval_with_rng(
        &self,
        ctx: &BoundEvalCtx<'_>,
        rng: &mut crate::runtime::rng::StataRng,
        row: usize,
    ) -> StataNum {
        debug_assert!(!self.has_running_sum());
        self.eval_inner(ctx, Some(rng), None, row)
    }

    #[inline]
    pub(crate) fn eval_with_state(
        &self,
        ctx: &BoundEvalCtx<'_>,
        rng: Option<&mut crate::runtime::rng::StataRng>,
        sums: Option<&mut [RunningSumState]>,
        row: usize,
    ) -> StataNum {
        self.eval_inner(ctx, rng, sums, row)
    }

    fn eval_inner(
        &self,
        ctx: &BoundEvalCtx<'_>,
        mut rng: Option<&mut crate::runtime::rng::StataRng>,
        mut sums: Option<&mut [RunningSumState]>,
        row: usize,
    ) -> StataNum {
        match self {
            Self::Const(v) => *v,
            Self::Col(idx) => ctx.cols.col(*idx).get_num(row).expect("valid numeric row"),
            Self::Flat(prog) => {
                PackedDouble::from_raw(prog.eval_direct_with_sums(ctx, sums, row)).to_stata_num()
            }
            Self::SubscriptCol { col, index } => {
                let index = index.eval_inner(ctx, rng.as_deref_mut(), sums.as_deref_mut(), row);
                match ctx.subscript_row(row, index) {
                    Some(row) => (ctx.cols.col(*col).get_num(row)).expect("valid subscript row"),
                    None => StataNum::Missing(StataMissing::Dot),
                }
            }
            Self::Ts(ts_ref) => ctx.ts_reader(ts_ref).eval(row),
            Self::RowNum => {
                if let Some((start, _)) = ctx.group_bounds(row) {
                    StataNum::Finite((row - start + 1) as f64)
                } else {
                    StataNum::Finite((row + 1) as f64)
                }
            }
            Self::NObs => {
                if let Some((start, end)) = ctx.group_bounds(row) {
                    StataNum::Finite((end - start) as f64)
                } else {
                    StataNum::Finite(ctx.n_obs as f64)
                }
            }
            Self::ESample => {
                let on = ctx
                    .e_sample
                    .rows()
                    .and_then(|mask| mask.get(row).copied())
                    .unwrap_or(false);
                stata_flag(on)
            }
            Self::StrEq {
                col,
                literal,
                negated,
            } => {
                let eq = col_str_bytes(ctx.cols.col(*col), row) == literal.as_slice();
                stata_flag(if *negated { !eq } else { eq })
            }
            Self::Unary(op, inner) => numeric_unary(*op, inner.eval_inner(ctx, rng, sums, row)),
            Self::Binary(op, left, right) => {
                let a = left.eval_inner(ctx, rng.as_deref_mut(), sums.as_deref_mut(), row);
                let b = right.eval_inner(ctx, rng, sums, row);
                numeric_binary(*op, a, b)
            }
            Self::Missing(args) => {
                let any = args.iter().any(|arg| match arg {
                    BoundMissingArg::Num(e) => e.eval_inner(ctx, None, None, row).is_missing(),
                    BoundMissingArg::StrCol(c) => col_str_bytes(ctx.cols.col(*c), row).is_empty(),
                });
                stata_flag(any)
            }
            Self::UnaryMath(func, e) => func.eval(e.eval_inner(ctx, rng, sums, row)),
            Self::Round2(x, y) => {
                // The last argument first, as in `eval_function`.
                let yv = y.eval_inner(ctx, rng.as_deref_mut(), sums.as_deref_mut(), row);
                round_to(x.eval_inner(ctx, rng, sums, row), yv)
            }
            Self::Mod(x, y) => {
                // The last argument first, as in `eval_function`.
                let yv = y.eval_inner(ctx, rng.as_deref_mut(), sums.as_deref_mut(), row);
                let xv = x.eval_inner(ctx, rng, sums, row);
                match (xv, yv) {
                    (StataNum::Finite(xv), StataNum::Finite(yv)) if yv > 0.0 => {
                        StataNum::from_f64(remainder(xv, yv))
                    }
                    _ => StataNum::Missing(StataMissing::Dot),
                }
            }
            Self::Clip(x, lo, hi) => {
                let hv = hi.eval_inner(ctx, rng.as_deref_mut(), sums.as_deref_mut(), row);
                let lv = lo.eval_inner(ctx, rng.as_deref_mut(), sums.as_deref_mut(), row);
                let xv = x.eval_inner(ctx, rng, sums, row);
                let StataNum::Finite(mut v) = xv else {
                    return xv;
                };
                if let (StataNum::Finite(l), StataNum::Finite(h)) = (lv, hv)
                    && l > h
                {
                    return StataNum::Missing(StataMissing::Dot);
                }
                if let StataNum::Finite(l) = lv {
                    v = v.max(l);
                }
                if let StataNum::Finite(h) = hv {
                    v = v.min(h);
                }
                StataNum::from_f64(v)
            }
            Self::Min(args) => {
                let mut best: Option<f64> = None;
                for arg in args {
                    if let StataNum::Finite(x) = arg.eval_inner(ctx, None, sums.as_deref_mut(), row)
                    {
                        best = Some(match best {
                            Some(cur) => cur.min(x),
                            None => x,
                        });
                    }
                }
                match best {
                    Some(x) => StataNum::from_f64(x),
                    None => StataNum::Missing(StataMissing::Dot),
                }
            }
            Self::Max(args) => {
                let mut best: Option<f64> = None;
                for arg in args {
                    if let StataNum::Finite(x) = arg.eval_inner(ctx, None, sums.as_deref_mut(), row)
                    {
                        best = Some(match best {
                            Some(cur) => cur.max(x),
                            None => x,
                        });
                    }
                }
                match best {
                    Some(x) => StataNum::from_f64(x),
                    None => StataNum::Missing(StataMissing::Dot),
                }
            }
            Self::Cond {
                cond,
                if_true,
                if_false,
                if_missing,
            } => match cond.eval_inner(ctx, None, sums, row) {
                StataNum::Missing(_) => match if_missing {
                    Some(e) => e.eval_inner(ctx, None, None, row),
                    None => if_true.eval_inner(ctx, None, None, row),
                },
                StataNum::Finite(v) if v != 0.0 => if_true.eval_inner(ctx, None, None, row),
                StataNum::Finite(_) => if_false.eval_inner(ctx, None, None, row),
            },
            Self::InList(target, items) => {
                let tv = target.eval_inner(ctx, None, None, row);
                let matched = items.iter().any(|cand| {
                    tv.cmp_stata(cand.eval_inner(ctx, None, None, row)) == Ordering::Equal
                });
                stata_flag(matched)
            }
            Self::InRange(z, a, b) => {
                let zv = z.eval_inner(ctx, None, sums.as_deref_mut(), row);
                let av = a.eval_inner(ctx, None, sums.as_deref_mut(), row);
                let bv = b.eval_inner(ctx, None, sums, row);
                let ok = match (zv, av, bv) {
                    (StataNum::Missing(_), _, _) => false,
                    (StataNum::Finite(zv), low, high) => {
                        let ge_low = match low {
                            StataNum::Missing(_) => true,
                            StataNum::Finite(av) => zv >= av,
                        };
                        let le_high = match high {
                            StataNum::Missing(_) => true,
                            StataNum::Finite(bv) => zv <= bv,
                        };
                        ge_low && le_high
                    }
                };
                stata_flag(ok)
            }
            Self::RealStrCol(c) => {
                crate::runtime::expr_ext::parse_stata_real(col_str_bytes(ctx.cols.col(*c), row))
            }
            Self::StrNum(num) => PackedDouble::from_raw(num.at(ctx, row)).to_stata_num(),
            Self::NumFn(value, args) => {
                let mut x = [0.0; MAX_FN_ARGS];
                // The last argument first, as in `eval_function`.
                for (i, arg) in args.iter().enumerate().rev() {
                    x[i] = arg
                        .eval_inner(ctx, rng.as_deref_mut(), None, row)
                        .to_packed_double()
                        .raw();
                }
                PackedDouble::from_raw(value.of_packed(&x[..args.len()])).to_stata_num()
            }
            Self::Runiform0 => {
                let u = rng.expect("rng provided for Runiform0").uniform();
                StataNum::from_f64(u)
            }
            Self::Runiform2(a, b) => {
                let av = a.eval_inner(ctx, rng.as_deref_mut(), None, row);
                let bv = b.eval_inner(ctx, rng.as_deref_mut(), None, row);
                match (av, bv) {
                    (StataNum::Finite(a), StataNum::Finite(b)) if a < b => {
                        let u = rng.expect("rng provided for Runiform2").uniform();
                        StataNum::from_f64(a + (b - a) * u)
                    }
                    _ => StataNum::Missing(StataMissing::Dot),
                }
            }
            Self::Rnormal { mean, sd } => {
                let mv = match mean {
                    Some(e) => e.eval_inner(ctx, rng.as_deref_mut(), None, row),
                    None => StataNum::Finite(0.0),
                };
                let sv = match sd {
                    Some(e) => e.eval_inner(ctx, rng.as_deref_mut(), None, row),
                    None => StataNum::Finite(1.0),
                };
                match (mv, sv) {
                    (StataNum::Finite(m), StataNum::Finite(0.0)) => StataNum::from_f64(m),
                    (StataNum::Finite(m), StataNum::Finite(s)) if s > 0.0 => {
                        let z = rng.expect("rng provided for Rnormal").normal();
                        StataNum::from_f64(m + s * z)
                    }
                    _ => StataNum::Missing(StataMissing::Dot),
                }
            }
            Self::Random(function, args) => {
                let rng = rng.expect("rng provided for Random");
                PackedDouble::from_raw(function.eval(args, ctx, rng, row)).to_stata_num()
            }
            Self::RunningSum { slot, inner } => {
                let x = match inner.eval_inner(ctx, rng, sums.as_deref_mut(), row) {
                    StataNum::Finite(v) => v,
                    StataNum::Missing(_) => 0.0,
                };
                let group_start = ctx.group_bounds(row).map_or(0, |(start, _)| start);
                let state = &mut sums.expect("running-sum state provided for RunningSum")[*slot];
                let total = if state.last_group == Some(group_start) {
                    state.total + x
                } else {
                    state.last_group = Some(group_start);
                    x
                };
                state.total = total;
                StataNum::from_f64(total)
            }
        }
    }
}

fn compile_str_eq(
    left: &Expr,
    right: &Expr,
    negated: bool,
    session: &StataSession,
) -> Option<BoundNumExpr> {
    let ds = session.dataset();
    let extract = |col_expr: &Expr, lit_expr: &Expr| -> Option<(usize, Vec<u8>)> {
        let Expr::Ident(name) = col_expr else {
            return None;
        };
        if matches!(name.as_str(), "_rc" | "_pi" | "_N" | "_n") {
            return None;
        }
        let col_idx = abbreviated_variable_idx(ds, name).ok()??;
        if !ds.variables()[col_idx].storage_type().is_string() {
            return None;
        }
        let bytes = match lit_expr {
            Expr::Str(s) => crate::byte_text::text_to_value(s.clone())
                .as_bytes_if_string()?
                .to_vec(),
            Expr::Ident(lit_name) => {
                if matches!(lit_name.as_str(), "_rc" | "_pi" | "_N" | "_n") {
                    return None;
                }
                if abbreviated_variable_idx(ds, lit_name).ok()?.is_some() {
                    return None;
                }
                match session.scalar(lit_name)? {
                    StataScalar::String(txt) => crate::byte_text::text_to_value(txt.clone())
                        .as_bytes_if_string()?
                        .to_vec(),
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some((col_idx, bytes))
    };
    let (col, literal) = extract(left, right).or_else(|| extract(right, left))?;
    Some(BoundNumExpr::StrEq {
        col,
        literal,
        negated,
    })
}

fn compile_call(
    name: &str,
    args: &[Expr],
    session: &StataSession,
    forbid_subscript_col: Option<usize>,
    allow_rng: bool,
    mut sum_slots: Option<&mut usize>,
) -> Option<BoundNumExpr> {
    let name = super::expr_ext::old_function_name(session, name).unwrap_or(name);
    let lower = name.to_ascii_lowercase();
    if allow_rng
        && let Some(found) =
            num_fns::compile_draws(name, &lower, args, session, forbid_subscript_col)
    {
        return found;
    }
    match lower.as_str() {
        "tin" | "twithin" => super::expr_ext::compile_time_range(session, &lower, args),
        "el" if name == "el" => {
            num_fns::compile_element(args, session, forbid_subscript_col, allow_rng)
        }
        "sum" => {
            let slots = sum_slots?;
            if args.len() != 1 {
                return None;
            }
            let slot = *slots;
            *slots += 1;
            let inner = BoundNumExpr::compile_inner(
                &args[0],
                session,
                forbid_subscript_col,
                allow_rng,
                Some(slots),
            )?;
            Some(BoundNumExpr::RunningSum {
                slot,
                inner: Box::new(inner),
            })
        }
        "r" | "e" | "s" | "c" | "scalar" | "return" => {
            let inner = match args {
                [Expr::Ident(inner)] => inner,
                // See `scalar_name_error`.
                [Expr::Ident(inner), _] if lower == "scalar" => inner,
                args => marked_result(args)?.0,
            };
            if lower == "scalar" && scalar_name_error(session, args).is_some()
                || returned_matrix_error(session, &lower, args).is_some()
            {
                return None;
            }
            if lower == "e" && inner == "sample" {
                return Some(BoundNumExpr::ESample);
            }
            let val = eval_namespace_lookup(session, &lower, inner, None).ok()?;
            match val {
                StataValue::Numeric(n) => Some(BoundNumExpr::Const(n)),
                _ => None,
            }
        }
        "missing" | "mi" => {
            if args.is_empty() {
                return None;
            }
            let mut bound_args = Vec::with_capacity(args.len());
            let mut all_const = true;
            let mut empty_text: Option<BoundNumExpr> = None;
            for arg in args {
                let column = match arg {
                    Expr::Ident(name) => str_expr::string_column(name, session),
                    _ => None,
                };
                if let Some(col) = column {
                    all_const = false;
                    bound_args.push(BoundMissingArg::StrCol(col));
                } else if str_expr::is_string(arg, session) {
                    let text = str_expr::BoundStrExpr::compile(arg, session, forbid_subscript_col)?;
                    let is_empty = BoundNumExpr::str_num(BoundStrNum::IsEmpty(text));
                    empty_text = Some(match empty_text {
                        Some(before) => {
                            BoundNumExpr::Binary(BinaryOp::Or, Box::new(before), Box::new(is_empty))
                        }
                        None => is_empty,
                    });
                } else if let Some(b) =
                    BoundNumExpr::compile_inner(arg, session, forbid_subscript_col, false, None)
                {
                    if !matches!(b, BoundNumExpr::Const(_)) {
                        all_const = false;
                    }
                    bound_args.push(BoundMissingArg::Num(b));
                } else {
                    return None;
                }
            }
            let others = if all_const {
                let any = bound_args.iter().any(|a| match a {
                    BoundMissingArg::Num(BoundNumExpr::Const(v)) => v.is_missing(),
                    _ => unreachable!(),
                });
                BoundNumExpr::Const(stata_flag(any))
            } else {
                BoundNumExpr::Missing(bound_args)
            };
            Some(match empty_text {
                Some(text) => BoundNumExpr::Binary(BinaryOp::Or, Box::new(text), Box::new(others)),
                None => others,
            })
        }
        LABEL_CODE => Some(BoundNumExpr::Const(label_code(session, args))),
        // `1.g#c.x` as products of its columns. Every product turns a missing component into
        // `.`, and `0 * g` does the same for a level's `g == level`.
        "__stata_fv_expr" => {
            let Some(Expr::Str(raw)) = args.first() else {
                return None;
            };
            let crate::estimation::factor::FactorExprColumns { parts, omitted } =
                crate::estimation::factor::factor_expr_columns(session.dataset(), raw)?;
            let num = |v: f64| Box::new(BoundNumExpr::Const(StataNum::Finite(v)));
            let col = |idx: usize| Box::new(BoundNumExpr::Col(idx));
            let mut term = num(if omitted { 0.0 } else { 1.0 });
            for (idx, level) in parts {
                let value = match level {
                    Some(level) if !omitted => Box::new(BoundNumExpr::Binary(
                        BinaryOp::Add,
                        Box::new(BoundNumExpr::Binary(
                            BinaryOp::Eq,
                            col(idx),
                            num(level as f64),
                        )),
                        Box::new(BoundNumExpr::Binary(BinaryOp::Mul, num(0.0), col(idx))),
                    )),
                    _ => col(idx),
                };
                term = Box::new(BoundNumExpr::Binary(BinaryOp::Mul, term, value));
            }
            Some(*term)
        }
        "uniform" => {
            if !allow_rng || !args.is_empty() || !session.rng_is_supported() {
                return None;
            }
            Some(BoundNumExpr::Runiform0)
        }
        "runiform" => {
            if !allow_rng || !session.rng_is_supported() {
                return None;
            }
            match args {
                [] => Some(BoundNumExpr::Runiform0),
                [a, b] => Some(BoundNumExpr::Runiform2(
                    Box::new(BoundNumExpr::compile(
                        a,
                        session,
                        forbid_subscript_col,
                        false,
                    )?),
                    Box::new(BoundNumExpr::compile(
                        b,
                        session,
                        forbid_subscript_col,
                        false,
                    )?),
                )),
                _ => None,
            }
        }
        "rnormal" => {
            if !allow_rng || !session.rng_is_supported() {
                return None;
            }
            match args {
                [] => Some(BoundNumExpr::Rnormal {
                    mean: None,
                    sd: None,
                }),
                [m] => Some(BoundNumExpr::Rnormal {
                    mean: Some(Box::new(BoundNumExpr::compile(
                        m,
                        session,
                        forbid_subscript_col,
                        false,
                    )?)),
                    sd: None,
                }),
                [m, s] => Some(BoundNumExpr::Rnormal {
                    mean: Some(Box::new(BoundNumExpr::compile(
                        m,
                        session,
                        forbid_subscript_col,
                        false,
                    )?)),
                    sd: Some(Box::new(BoundNumExpr::compile(
                        s,
                        session,
                        forbid_subscript_col,
                        false,
                    )?)),
                }),
                _ => None,
            }
        }
        "abs" | "sqrt" | "ln" | "log" | "log10" | "exp" | "sin" | "cos" | "tan" | "asin"
        | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "floor"
        | "ceil" | "int" | "trunc" | "sign" | "logit" | "invlogit" | "normal" | "normprob"
        | "invnormal" | "invnorm" | "normalden" | "lnnormalden" | "lnnormal" | "lngamma"
            if args.len() == 1 =>
        {
            let inner = BoundNumExpr::compile_inner(
                &args[0],
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots,
            )?;
            let func = match lower.as_str() {
                "abs" => UnaryMathFn::Abs,
                "sqrt" => UnaryMathFn::Sqrt,
                "ln" | "log" => UnaryMathFn::Ln,
                "log10" => UnaryMathFn::Log10,
                "exp" => UnaryMathFn::Exp,
                "sin" => UnaryMathFn::Sin,
                "cos" => UnaryMathFn::Cos,
                "tan" => UnaryMathFn::Tan,
                "asin" => UnaryMathFn::Asin,
                "acos" => UnaryMathFn::Acos,
                "atan" => UnaryMathFn::Atan,
                "sinh" => UnaryMathFn::Sinh,
                "cosh" => UnaryMathFn::Cosh,
                "tanh" => UnaryMathFn::Tanh,
                "asinh" => UnaryMathFn::Asinh,
                "acosh" => UnaryMathFn::Acosh,
                "atanh" => UnaryMathFn::Atanh,
                "floor" => UnaryMathFn::Floor,
                "ceil" => UnaryMathFn::Ceil,
                "int" => UnaryMathFn::Int,
                "trunc" => UnaryMathFn::Trunc,
                "sign" => UnaryMathFn::Sign,
                "logit" => UnaryMathFn::Logit,
                "invlogit" => UnaryMathFn::InvLogit,
                "normal" | "normprob" => UnaryMathFn::Normal,
                "invnormal" | "invnorm" => UnaryMathFn::InvNormal,
                "normalden" => UnaryMathFn::NormalDen1,
                "lnnormalden" => UnaryMathFn::LnNormalDen1,
                "lnnormal" => UnaryMathFn::LnNormal,
                "lngamma" => UnaryMathFn::LnGamma,
                _ => unreachable!(),
            };
            if let BoundNumExpr::Const(v) = inner {
                return Some(BoundNumExpr::Const(func.eval(v)));
            }
            Some(BoundNumExpr::UnaryMath(func, Box::new(inner)))
        }
        "round" => match args {
            [x] => {
                let bx = BoundNumExpr::compile_inner(
                    x,
                    session,
                    forbid_subscript_col,
                    allow_rng,
                    sum_slots,
                )?;
                if let BoundNumExpr::Const(v) = bx {
                    return Some(BoundNumExpr::Const(UnaryMathFn::Round1.eval(v)));
                }
                Some(BoundNumExpr::UnaryMath(UnaryMathFn::Round1, Box::new(bx)))
            }
            [x, y] => {
                let bx = BoundNumExpr::compile_inner(
                    x,
                    session,
                    forbid_subscript_col,
                    allow_rng,
                    sum_slots.as_deref_mut(),
                )?;
                let by = BoundNumExpr::compile_inner(
                    y,
                    session,
                    forbid_subscript_col,
                    allow_rng,
                    sum_slots,
                )?;
                Some(BoundNumExpr::Round2(Box::new(bx), Box::new(by)))
            }
            _ => None,
        },
        "clip" => {
            if args.len() != 3 {
                return None;
            }
            let bx = BoundNumExpr::compile_inner(
                &args[0],
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots.as_deref_mut(),
            )?;
            let blo = BoundNumExpr::compile_inner(
                &args[1],
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots.as_deref_mut(),
            )?;
            let bhi = BoundNumExpr::compile_inner(
                &args[2],
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots,
            )?;
            Some(BoundNumExpr::Clip(
                Box::new(bx),
                Box::new(blo),
                Box::new(bhi),
            ))
        }
        "mod" => {
            if args.len() != 2 {
                return None;
            }
            let bx = BoundNumExpr::compile_inner(
                &args[0],
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots.as_deref_mut(),
            )?;
            let by = BoundNumExpr::compile_inner(
                &args[1],
                session,
                forbid_subscript_col,
                allow_rng,
                sum_slots,
            )?;
            Some(BoundNumExpr::Mod(Box::new(bx), Box::new(by)))
        }
        "min" | "max" => {
            if args.len() < 2 {
                return None;
            }
            let mut bound = Vec::with_capacity(args.len());
            for arg in args {
                bound.push(BoundNumExpr::compile_inner(
                    arg,
                    session,
                    forbid_subscript_col,
                    false,
                    sum_slots.as_deref_mut(),
                )?);
            }
            Some(if lower == "min" {
                BoundNumExpr::Min(bound)
            } else {
                BoundNumExpr::Max(bound)
            })
        }
        "cond" => {
            if args.len() != 3 && args.len() != 4 {
                return None;
            }
            let cond = BoundNumExpr::compile_inner(
                &args[0],
                session,
                forbid_subscript_col,
                false,
                sum_slots,
            )?;
            let if_true =
                BoundNumExpr::compile_inner(&args[1], session, forbid_subscript_col, false, None)?;
            let if_false =
                BoundNumExpr::compile_inner(&args[2], session, forbid_subscript_col, false, None)?;
            let if_missing = if args.len() == 4 {
                Some(Box::new(BoundNumExpr::compile_inner(
                    &args[3],
                    session,
                    forbid_subscript_col,
                    false,
                    None,
                )?))
            } else {
                None
            };
            Some(BoundNumExpr::Cond {
                cond: Box::new(cond),
                if_true: Box::new(if_true),
                if_false: Box::new(if_false),
                if_missing,
            })
        }
        "inlist" | "inrange"
            if args
                .first()
                .is_some_and(|arg| str_expr::is_string(arg, session)) =>
        {
            BoundStrNum::compile_call(&lower, args, session, forbid_subscript_col)
                .map(BoundNumExpr::str_num)
        }
        "inlist" => {
            if args.len() < 2 {
                return None;
            }
            let target =
                BoundNumExpr::compile_inner(&args[0], session, forbid_subscript_col, false, None)?;
            let mut items = Vec::with_capacity(args.len() - 1);
            for arg in &args[1..] {
                items.push(BoundNumExpr::compile_inner(
                    arg,
                    session,
                    forbid_subscript_col,
                    false,
                    None,
                )?);
            }
            Some(BoundNumExpr::InList(Box::new(target), items))
        }
        "inrange" => {
            if args.len() != 3 {
                return None;
            }
            let z = BoundNumExpr::compile_inner(
                &args[0],
                session,
                forbid_subscript_col,
                false,
                sum_slots.as_deref_mut(),
            )?;
            let a = BoundNumExpr::compile_inner(
                &args[1],
                session,
                forbid_subscript_col,
                false,
                sum_slots.as_deref_mut(),
            )?;
            let b = BoundNumExpr::compile_inner(
                &args[2],
                session,
                forbid_subscript_col,
                false,
                sum_slots,
            )?;
            Some(BoundNumExpr::InRange(Box::new(z), Box::new(a), Box::new(b)))
        }
        "real" => match BoundStrNum::compile_call(&lower, args, session, forbid_subscript_col)? {
            BoundStrNum::Real(str_expr::BoundStrExpr::Col(col)) => {
                Some(BoundNumExpr::RealStrCol(col))
            }
            real => Some(BoundNumExpr::str_num(real)),
        },
        "strlen" | "length" | "ustrlen" | "wordcount" | "strpos" | "index" | "strrpos"
        | "indexnot" | "strmatch" | "date" | "daily" | "clock" | "regexm" | "ustrregexm"
            if name != "Clock" =>
        {
            BoundStrNum::compile_call(&lower, args, session, forbid_subscript_col)
                .map(BoundNumExpr::str_num)
        }
        _ => {
            if args.is_empty() {
                let limit = super::expr_ext::limit(&lower)?;
                return Some(BoundNumExpr::Const(StataNum::from_f64(limit)));
            }
            if args.len() > MAX_FN_ARGS {
                return None;
            }
            if args.iter().any(|arg| matches!(arg, Expr::Str(_))) {
                return num_fns::compile_with_texts(name, args, session, forbid_subscript_col);
            }
            let version = session.version_num();
            let value = super::expr_ext::function_of_numbers(name, &lower, args.len(), version)?;
            let compile = |arg: &Expr| {
                BoundNumExpr::compile_inner(arg, session, forbid_subscript_col, allow_rng, None)
            };
            let args = args.iter().map(compile).collect::<Option<Vec<_>>>()?;
            let constant = |arg: &BoundNumExpr| match arg {
                BoundNumExpr::Const(value) => Some(*value),
                _ => None,
            };
            if let Some(numbers) = args.iter().map(constant).collect::<Option<Vec<_>>>() {
                return Some(BoundNumExpr::Const(value.of(&numbers)));
            }
            Some(BoundNumExpr::NumFn(value, args))
        }
    }
}

/// Target literal of an extracted `col == const` equality predicate.
#[derive(Debug, Clone)]
pub(crate) enum EqTarget {
    Num(StataNum),
    Bytes(Vec<u8>),
}

/// An equality predicate `col == target` (possibly conjoined with extra pure [`BoundNumExpr`]
/// filter) suitable for O(1) lazy CSR index lookup.
#[derive(Debug, Clone)]
pub(crate) struct EqPredicate {
    pub(crate) col_idx: usize,
    pub(crate) target: EqTarget,
    pub(crate) extra_filter: Option<BoundNumExpr>,
}

fn collect_and_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary {
        op: BinaryOp::And,
        left,
        right,
    } = expr
    {
        collect_and_conjuncts(left, out);
        collect_and_conjuncts(right, out);
    } else {
        out.push(expr);
    }
}

fn try_extract_eq_atom(
    expr: &Expr,
    session: &StataSession,
    forbid_col: Option<usize>,
) -> Option<(usize, EqTarget)> {
    let Expr::Binary {
        op: BinaryOp::Eq,
        left,
        right,
    } = expr
    else {
        return None;
    };
    let ds = session.dataset();
    let check_pair = |col_expr: &Expr, val_expr: &Expr| -> Option<(usize, EqTarget)> {
        let Expr::Ident(name) = col_expr else {
            return None;
        };
        if matches!(name.as_str(), "_rc" | "_pi" | "_N" | "_n") {
            return None;
        }
        let col_idx = abbreviated_variable_idx(ds, name).ok()??;
        if Some(col_idx) == forbid_col {
            return None;
        }
        if ds.variables()[col_idx].storage_type().is_numeric() {
            if let Some(BoundNumExpr::Const(n)) =
                BoundNumExpr::compile(val_expr, session, None, false)
            {
                return Some((col_idx, EqTarget::Num(n)));
            }
            return None;
        }
        // String column equality against literal or string scalar.
        let bytes = match val_expr {
            Expr::Str(s) => crate::byte_text::text_to_value(s.clone())
                .as_bytes_if_string()?
                .to_vec(),
            Expr::Ident(lit_name) => {
                if matches!(lit_name.as_str(), "_rc" | "_pi" | "_N" | "_n") {
                    return None;
                }
                if abbreviated_variable_idx(ds, lit_name).ok()?.is_some() {
                    return None;
                }
                match session.scalar(lit_name)? {
                    StataScalar::String(txt) => crate::byte_text::text_to_value(txt.clone())
                        .as_bytes_if_string()?
                        .to_vec(),
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some((col_idx, EqTarget::Bytes(bytes)))
    };
    check_pair(left, right).or_else(|| check_pair(right, left))
}

/// Extract a top-level `col == const` predicate (and optional remaining pure-numeric conjunction)
/// for O(1) lazy equality index lookup. Returns `None` if no safe equality atom is found or if
/// any remaining conjunct cannot be verified error-free via [`BoundNumExpr`].
pub(crate) fn extract_eq_predicate(
    expr: &Expr,
    session: &StataSession,
    forbid_col: Option<usize>,
) -> Option<EqPredicate> {
    let mut conjuncts = Vec::new();
    collect_and_conjuncts(expr, &mut conjuncts);
    let mut chosen: Option<(usize, usize, EqTarget)> = None;
    for (i, c) in conjuncts.iter().enumerate() {
        if let Some((col_idx, target)) = try_extract_eq_atom(c, session, forbid_col) {
            chosen = Some((i, col_idx, target));
            break;
        }
    }
    let (chosen_pos, col_idx, target) = chosen?;
    let mut extra: Option<BoundNumExpr> = None;
    for (i, c) in conjuncts.iter().enumerate() {
        if i == chosen_pos {
            continue;
        }
        let compiled = BoundNumExpr::compile_inner(c, session, forbid_col, false, None)?;
        extra = Some(match extra {
            None => compiled,
            Some(prev) => BoundNumExpr::Binary(BinaryOp::And, Box::new(prev), Box::new(compiled)),
        });
    }
    Some(EqPredicate {
        col_idx,
        target,
        extra_filter: extra.map(BoundNumExpr::into_flat_if_pure),
    })
}

/// Exact variable index, else the unique variable index `name` abbreviates (`Err(())` when ambiguous).
pub(super) fn abbreviated_variable_idx(
    dataset: &crate::dataset::StataDataset,
    name: &str,
) -> Result<Option<usize>, ()> {
    if let Some(idx) = dataset.variable_index(name) {
        return Ok(Some(idx));
    }
    if name.is_empty() || !crate::commands::varabbrev_enabled() {
        return Ok(None);
    }
    let mut found = None;
    for (idx, var) in dataset.variables().iter().enumerate() {
        if var.name.starts_with(name) && crate::dataset::ts_ops::may_stand_for(name, &var.name) {
            if found.is_some() {
                return Err(());
            }
            found = Some(idx);
        }
    }
    Ok(found)
}

fn resolve_identifier(
    session: &StataSession,
    name: &str,
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    match name {
        "_rc" => {
            return Ok(StataValue::Numeric(StataNum::Finite(f64::from(
                session.last_rc(),
            ))));
        }
        "_pi" => return Ok(StataValue::Numeric(StataNum::Finite(std::f64::consts::PI))),
        "_cons" => return Ok(StataValue::Numeric(StataNum::Finite(1.0))),
        "_N" => {
            if let Some((start, end)) = active_group_bounds(session, row) {
                return Ok(StataValue::Numeric(StataNum::Finite((end - start) as f64)));
            }
            return Ok(StataValue::Numeric(StataNum::Finite(
                session.dataset().n_obs() as f64,
            )));
        }
        "_n" => {
            if let (Some((start, _)), Some(r)) = (active_group_bounds(session, row), row) {
                return Ok(StataValue::Numeric(StataNum::Finite(
                    (r - start + 1) as f64,
                )));
            }
            // Black-box Stata 19.5: outside of rows it is 1, also without observations.
            let val = row.map_or(1.0, |r| (r + 1) as f64);
            return Ok(StataValue::Numeric(StataNum::Finite(val)));
        }
        _ => {}
    }

    // In Stata, dataset variables (and unique variable abbreviations) take precedence over
    // scalars of the same name; an ambiguous abbreviation falls back to a scalar.
    let abbrev = abbreviated_variable(session.dataset(), name);
    if let Some(var) = abbrev.unwrap_or(None) {
        let target = match row {
            Some(r) => Some(r),
            None if session.dataset().n_obs() > 0 => Some(0),
            None => None,
        };
        return Ok(match target {
            Some(r) => var.data().get(r).expect("validated row index"),
            None => session.dataset().value_without_rows(var),
        });
    }

    if let Some(val) = session.scalar(name) {
        return Ok(scalar_to_stata_value(val.clone()));
    }
    if abbrev.is_err() {
        return Err(SessionError::runtime(
            111,
            format!("{name} ambiguous abbreviation"),
        ));
    }

    Err(SessionError::runtime(111, format!("{name} not found")))
}

/// Exact variable, else the unique variable `name` abbreviates (`Err(())` when ambiguous).
fn abbreviated_variable<'a>(
    dataset: &'a crate::dataset::StataDataset,
    name: &str,
) -> Result<Option<&'a crate::dataset::StataVariable>, ()> {
    if let Some(var) = dataset.variable(name) {
        return Ok(Some(var));
    }
    if name.is_empty() || !crate::commands::varabbrev_enabled() {
        return Ok(None);
    }
    let mut found = None;
    for var in dataset.variables() {
        if var.name.starts_with(name) && crate::dataset::ts_ops::may_stand_for(name, &var.name) {
            if found.is_some() {
                return Err(());
            }
            found = Some(var);
        }
    }
    Ok(found)
}

fn eval_function(
    session: &StataSession,
    name: &str,
    args: &[Expr],
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    let lower = name.to_ascii_lowercase();

    // Special return-store & system-value forms: r(name), e(name), s(name), c(name), scalar(name).
    match lower.as_str() {
        "__stata_fv_expr" => {
            if let Some(Expr::Str(raw)) = args.first() {
                return Ok(StataValue::Numeric(
                    crate::estimation::factor::eval_factor_expr(session, raw, row)?,
                ));
            }
            return Err(SessionError::syntax("invalid factor expression"));
        }
        LABEL_CODE => return Ok(StataValue::Numeric(label_code(session, args))),
        MATRIX_ELEMENT => {
            // Black-box Stata 19.5: `sc[]` is the scalar `sc`, also beside a variable `sc`.
            if let [Expr::Coef(name), Expr::Num(_), Expr::Num(_)] = args
                && let Some(value) = session.scalar(name)
            {
                return Ok(scalar_to_stata_value(value.clone()));
            }
            return crate::estimation::postest::eval_matrix_element(session, args, row);
        }
        "return" if name == "return" => {
            let inner = pending_result_name(args)
                .ok_or_else(|| SessionError::syntax("return() expects an identifier name"))?;
            let results = session.pending_r_returns();
            if results.is_some_and(|r| r.get_matrix(inner).is_some()) {
                if let [_, Expr::Str(_)] = args {
                    return Ok(StataValue::Numeric(StataNum::Missing(StataMissing::Dot))); // See `resolve_matrix_arg`.
                }
                return crate::estimation::postest::eval_matrix_element(session, args, row);
            }
            return eval_namespace_lookup(session, &lower, inner, row);
        }
        "scalar" if name == "scalar" => {
            // The first argument of a matrix function: a matrix, which its name stands for.
            if let [Expr::Ident(matrix), Expr::Str(_)] = args
                && session.matrix(matrix).is_some()
            {
                return Ok(StataValue::Str(matrix.clone()));
            }
            if let Some(error) = scalar_name_error(session, args) {
                return Err(error);
            }
            let inner = extract_single_ident_arg(&lower, &args[..1])?;
            return eval_namespace_lookup(session, &lower, &inner, row);
        }
        "r" | "e" | "s" | "c" => {
            if let Some(error) = returned_matrix_error(session, &lower, args) {
                return Err(error);
            }
            let n_args = marked_result(args).map_or(args.len(), |_| 1);
            let inner = extract_single_ident_arg(&lower, &args[..n_args])?;
            return eval_namespace_lookup(session, &lower, &inner, row);
        }
        "has_eprop" => {
            let inner = extract_single_ident_arg(&lower, args)?;
            let has = crate::runtime::ado_spine::has_eprop(session, &inner);
            return Ok(StataValue::Numeric(StataNum::Finite(if has {
                1.0
            } else {
                0.0
            })));
        }
        "_by" | "_byindex" | "_byn1" | "_byn2" | "_bylastcall" if args.is_empty() => {
            let value = crate::runtime::ado_spine::by_function(session, &lower).unwrap_or(0.0);
            return Ok(StataValue::Numeric(StataNum::Finite(value)));
        }
        _ => {}
    }

    if name != lower && MATRIX_SCALAR_FUNCS.contains(&lower.as_str()) {
        let message = format!("unknown function {name}()");
        return Err(SessionError::runtime(133, message));
    }
    // `[FN]` pack functions whose arguments are not expressions (`diag0cnt(M)`, `_caller()`).
    if let Some(value) = crate::expr::eval_before_args(session, &lower, args)? {
        return Ok(value);
    }

    // Black-box Stata 19.5 evaluates arguments from the last to the first, unlike the operands
    // of an operator: this decides which draw goes where, and which error is reported.
    let mut vals = Vec::with_capacity(args.len());
    for arg in args.iter().rev() {
        vals.push(eval_expr(arg, session, row)?);
    }
    vals.reverse();

    match lower.as_str() {
        // 1 & 2. missing() / mi()
        "missing" | "mi" => {
            // Black-box Stata 19.5: 0 without arguments.
            let any_missing = vals.iter().any(StataValue::is_missing);
            Ok(StataValue::Numeric(StataNum::Finite(if any_missing {
                1.0
            } else {
                0.0
            })))
        }
        // Random variates (`mt64`): runiform([a, b]), rnormal([m [, s]]). Black-box Stata 19.5:
        // invalid or degenerate arguments return without consuming a draw (`runiform(a, b)`
        // with `a >= b` or a missing bound is `.`; `rnormal(m, 0)` is `m`; a missing `m`/`s` or
        // `s < 0` is `.`).
        // `uniform()` is the pre-Stata-10 name of `runiform()` (same `mt64` stream).
        "runiform" | "uniform" => {
            if lower == "uniform" && !vals.is_empty() {
                return Err(SessionError::syntax("uniform() takes no arguments"));
            }
            let bounds = match vals.len() {
                0 => None,
                2 => Some((vals[0].as_num()?, vals[1].as_num()?)),
                _ => return Err(SessionError::syntax("runiform() takes 0 or 2 arguments")),
            };
            Ok(StataValue::Numeric(match bounds {
                None => StataNum::from_f64(checked_draw(session.rng_uniform())?),
                Some((StataNum::Finite(a), StataNum::Finite(b))) if a < b => {
                    let u = checked_draw(session.rng_uniform())?;
                    StataNum::from_f64(a + (b - a) * u)
                }
                Some(_) => StataNum::Missing(StataMissing::Dot),
            }))
        }
        "rnormal" => {
            let (mean, sd) = match vals.len() {
                0 => (StataNum::Finite(0.0), StataNum::Finite(1.0)),
                1 => (vals[0].as_num()?, StataNum::Finite(1.0)),
                2 => (vals[0].as_num()?, vals[1].as_num()?),
                _ => return Err(SessionError::syntax("rnormal() takes 0 to 2 arguments")),
            };
            Ok(StataValue::Numeric(match (mean, sd) {
                (StataNum::Finite(m), StataNum::Finite(0.0)) => StataNum::from_f64(m),
                (StataNum::Finite(m), StataNum::Finite(s)) if s > 0.0 => {
                    let z = checked_draw(session.rng_normal())?;
                    StataNum::from_f64(m + s * z)
                }
                _ => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 3. abs(x)
        "abs" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(match x {
                StataNum::Finite(v) => StataNum::from_f64(v.abs()),
                StataNum::Missing(_) => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 4. sqrt(x)
        "sqrt" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(match x {
                StataNum::Finite(v) if v >= 0.0 => StataNum::from_f64(v.sqrt()),
                _ => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 5 & 6. ln(x) / log(x)
        "ln" | "log" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(match x {
                StataNum::Finite(v) if v > 0.0 => StataNum::from_f64(v.ln()),
                _ => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 7. exp(x)
        "exp" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(match x {
                StataNum::Finite(v) => StataNum::from_f64(elementary::exp(v)),
                StataNum::Missing(_) => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // Trigonometric and hyperbolic functions (radians); out-of-domain arguments are missing.
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh"
        | "acosh" | "atanh" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(match x {
                StataNum::Finite(v) => {
                    let function = match lower.as_str() {
                        "sin" => elementary::sin,
                        "cos" => elementary::cos,
                        "tan" => elementary::tan,
                        "asin" => elementary::asin,
                        "acos" => elementary::acos,
                        "atan" => f64::atan,
                        "sinh" => elementary::sinh,
                        "cosh" => elementary::cosh,
                        "tanh" => elementary::tanh,
                        "asinh" => elementary::asinh,
                        "acosh" => elementary::acosh,
                        _ => elementary::atanh,
                    };
                    StataNum::from_f64(function(v))
                }
                StataNum::Missing(_) => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // atan2(y, x)
        "atan2" => {
            if vals.len() != 2 {
                return Err(SessionError::syntax("atan2() requires 2 arguments"));
            }
            Ok(StataValue::Numeric(
                match (vals[0].as_num()?, vals[1].as_num()?) {
                    (StataNum::Finite(y), StataNum::Finite(x)) => StataNum::from_f64(y.atan2(x)),
                    _ => StataNum::Missing(StataMissing::Dot),
                },
            ))
        }
        // 8. floor(x)
        "floor" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(UnaryMathFn::Floor.eval(x)))
        }
        // 9. ceil(x)
        "ceil" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(UnaryMathFn::Ceil.eval(x)))
        }
        // 10. round(x [, y]) — Stata rounds half toward +infinity: floor(x + 0.5).
        "round" => {
            if vals.is_empty() || vals.len() > 2 {
                return Err(SessionError::syntax("round() requires 1 or 2 arguments"));
            }
            let x = vals[0].as_num()?;
            Ok(StataValue::Numeric(match vals.get(1) {
                None => UnaryMathFn::Round1.eval(x),
                Some(y) => round_to(x, y.as_num()?),
            }))
        }
        // 11. int(x)
        "int" => {
            let x = expect_1_num(&lower, &vals)?;
            Ok(StataValue::Numeric(UnaryMathFn::Int.eval(x)))
        }
        // 12. mod(x, y) — Stata: `remainder()` when y > 0, otherwise missing.
        "mod" => {
            if vals.len() != 2 {
                return Err(SessionError::syntax("mod() requires 2 arguments"));
            }
            let x = vals[0].as_num()?;
            let y = vals[1].as_num()?;
            Ok(StataValue::Numeric(match (x, y) {
                (StataNum::Finite(xv), StataNum::Finite(yv)) if yv > 0.0 => {
                    StataNum::from_f64(remainder(xv, yv))
                }
                _ => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 13. min(x1, x2 [, ...]) — ignores missing args; returns `.` iff all args missing.
        "min" => {
            if vals.len() < 2 {
                return Err(SessionError::syntax("min() requires at least 2 arguments"));
            }
            let mut best: Option<f64> = None;
            for v in &vals {
                if let StataNum::Finite(x) = v.as_num()? {
                    best = Some(match best {
                        Some(cur) => cur.min(x),
                        None => x,
                    });
                }
            }
            Ok(StataValue::Numeric(match best {
                Some(x) => StataNum::from_f64(x),
                None => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 14. max(x1, x2 [, ...]) — ignores missing args; returns `.` iff all args missing.
        "max" => {
            if vals.len() < 2 {
                return Err(SessionError::syntax("max() requires at least 2 arguments"));
            }
            let mut best: Option<f64> = None;
            for v in &vals {
                if let StataNum::Finite(x) = v.as_num()? {
                    best = Some(match best {
                        Some(cur) => cur.max(x),
                        None => x,
                    });
                }
            }
            Ok(StataValue::Numeric(match best {
                Some(x) => StataNum::from_f64(x),
                None => StataNum::Missing(StataMissing::Dot),
            }))
        }
        // 15. cond(x, a, b [, c])
        "cond" => {
            if vals.len() != 3 && vals.len() != 4 {
                return Err(SessionError::syntax("cond() requires 3 or 4 arguments"));
            }
            let cond_num = vals[0].as_num()?;
            let a_is_num = vals[1].is_numeric();
            if vals[2].is_numeric() != a_is_num
                || (vals.len() == 4 && vals[3].is_numeric() != a_is_num)
            {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            let chosen = match cond_num {
                StataNum::Missing(_) => {
                    if vals.len() == 4 {
                        vals[3].clone()
                    } else {
                        vals[1].clone()
                    }
                }
                StataNum::Finite(v) if v != 0.0 => vals[1].clone(),
                StataNum::Finite(_) => vals[2].clone(),
            };
            Ok(chosen)
        }
        // 16. inlist(z, a [, b, ...])
        "inlist" => {
            if vals.len() < 2 {
                return Err(SessionError::syntax(
                    "inlist() requires at least 2 arguments",
                ));
            }
            let target = &vals[0];
            let mut matched = false;
            for cand in &vals[1..] {
                if target.cmp_stata(cand)? == Ordering::Equal {
                    matched = true;
                }
            }
            Ok(StataValue::Numeric(StataNum::Finite(if matched {
                1.0
            } else {
                0.0
            })))
        }
        // 17. inrange(z, a, b)
        "inrange" => {
            if vals.len() != 3 {
                return Err(SessionError::syntax("inrange() requires 3 arguments"));
            }
            let z = &vals[0];
            let a = &vals[1];
            let b = &vals[2];
            if z.is_numeric() != a.is_numeric() || z.is_numeric() != b.is_numeric() {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            let ok = if z.is_numeric() {
                match (z.as_num()?, a.as_num()?, b.as_num()?) {
                    // Missing `z` is never in range in Stata (even if a or b is `.`).
                    (StataNum::Missing(_), _, _) => false,
                    (StataNum::Finite(zv), low, high) => {
                        let ge_low = match low {
                            StataNum::Missing(_) => true, // missing lower bound means -infinity
                            StataNum::Finite(av) => zv >= av,
                        };
                        let le_high = match high {
                            StataNum::Missing(_) => true, // missing upper bound means +infinity
                            StataNum::Finite(bv) => zv <= bv,
                        };
                        ge_low && le_high
                    }
                }
            } else {
                let zb = z.as_bytes_if_string().unwrap_or_default();
                let ab = a.as_bytes_if_string().unwrap_or_default();
                let bb = b.as_bytes_if_string().unwrap_or_default();
                zb >= ab && zb <= bb
            };
            Ok(StataValue::Numeric(StataNum::Finite(if ok {
                1.0
            } else {
                0.0
            })))
        }
        // 18. strlen(s) (`length()` is its old synonym)
        "strlen" | "length" => {
            let bytes = expect_1_str_bytes(&lower, &vals)?;
            Ok(StataValue::Numeric(StataNum::Finite(bytes.len() as f64)))
        }
        // 19. substr(s, n1, n2)
        "substr" => {
            if vals.len() != 3 {
                return Err(SessionError::syntax("substr() requires 3 arguments"));
            }
            let bytes = expect_str_bytes(&vals[0])?;
            let part = str_expr::substr(bytes, vals[1].as_num()?, vals[2].as_num()?);
            Ok(bytes_to_stata_str(&bytes[part]))
        }
        // 20. strpos(s1, s2); `index()` is its legacy name (black-box Stata 19.5: identical).
        "strpos" | "index" => {
            if vals.len() != 2 {
                return Err(SessionError::syntax(format!(
                    "{lower}() requires 2 arguments"
                )));
            }
            let hay = expect_str_bytes(&vals[0])?;
            let needle = expect_str_bytes(&vals[1])?;
            let pos = str_expr::strpos(hay, needle);
            Ok(StataValue::Numeric(StataNum::Finite(pos as f64)))
        }
        // 20b. indexnot(s1, s2): 1-based byte position of first byte in `s1` not in `s2`, or 0.
        "indexnot" => {
            if vals.len() != 2 {
                return Err(SessionError::syntax("indexnot() requires 2 arguments"));
            }
            let s1 = expect_str_bytes(&vals[0])?;
            let s2 = expect_str_bytes(&vals[1])?;
            let pos = str_expr::index_not(s1, s2);
            Ok(StataValue::Numeric(StataNum::Finite(pos as f64)))
        }
        // 21. lower(s) — ASCII lowercase matching Stata `lower()`.
        "lower" => {
            let bytes = expect_1_str_bytes(&lower, &vals)?;
            let mapped: Vec<u8> = bytes.iter().map(u8::to_ascii_lowercase).collect();
            Ok(bytes_to_stata_str(&mapped))
        }
        // 22. upper(s) — ASCII uppercase matching Stata `upper()`.
        "upper" => {
            let bytes = expect_1_str_bytes(&lower, &vals)?;
            let mapped: Vec<u8> = bytes.iter().map(u8::to_ascii_uppercase).collect();
            Ok(bytes_to_stata_str(&mapped))
        }
        // 23 & 24. trim(s) / strtrim(s) — trims leading and trailing ASCII space `' '` only.
        "trim" | "strtrim" => {
            let bytes = expect_1_str_bytes(&lower, &vals)?;
            Ok(bytes_to_stata_str(
                &bytes[str_expr::trim(bytes, true, true)],
            ))
        }
        // Every other function name is forwarded to the extended-function module (string, date,
        // and bounded-regex functions, with access to the session's regex-capture state), which
        // returns an explicit `_rc = 199` for functions it does not implement.
        _ => crate::runtime::expr_ext::eval_ext_function(session, name, args, &vals, row),
    }
}

fn eval_namespace_lookup(
    session: &StataSession,
    ns: &str,
    inner: &str,
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    // `return(name)` is what the running r-class program is going to leave in `r(name)`.
    let results = match ns {
        "return" => session.pending_r_returns(),
        "r" => Some(session.r_returns()),
        // Whoever looks at `r()` is noted.
        _ => None,
    };
    match ns {
        "r" | "return" => Ok(results
            .and_then(|r| r.get_value(inner))
            .map(scalar_to_stata_value)
            .or_else(|| {
                results?.get_matrix(inner).and_then(|m| {
                    (m.rows == 1 && m.cols == 1).then(|| match m.values[0] {
                        crate::session::MatrixCell::Finite(v) => {
                            StataValue::Numeric(StataNum::from_f64(v))
                        }
                        crate::session::MatrixCell::Missing(tag) => {
                            StataValue::Numeric(StataNum::Missing(tag))
                        }
                    })
                })
            })
            .unwrap_or(StataValue::Numeric(StataNum::Missing(StataMissing::Dot)))),
        "e" => {
            if inner == "sample" {
                let in_sample = match (session.e_sample(), row) {
                    (Some(mask), Some(r)) => mask.get(r).copied().unwrap_or(false),
                    (Some(mask), None) => mask.first().copied().unwrap_or(false),
                    (None, _) => false,
                };
                return Ok(StataValue::Numeric(StataNum::Finite(if in_sample {
                    1.0
                } else {
                    0.0
                })));
            }
            Ok(session
                .e_returns()
                .get_value(inner)
                .map(scalar_to_stata_value)
                .or_else(|| {
                    session.e_returns().get_matrix(inner).and_then(|m| {
                        (m.rows == 1 && m.cols == 1).then(|| match m.values[0] {
                            crate::session::MatrixCell::Finite(v) => {
                                StataValue::Numeric(StataNum::from_f64(v))
                            }
                            crate::session::MatrixCell::Missing(tag) => {
                                StataValue::Numeric(StataNum::Missing(tag))
                            }
                        })
                    })
                })
                .unwrap_or(StataValue::Numeric(StataNum::Missing(StataMissing::Dot))))
        }
        "s" => Ok(session
            .s_returns()
            .get_value(inner)
            .map(scalar_to_stata_value)
            .unwrap_or_else(|| StataValue::Str(String::new()))),
        "scalar" => Ok(session
            .scalar(inner)
            .cloned()
            .map(scalar_to_stata_value)
            .unwrap_or(StataValue::Numeric(StataNum::Missing(StataMissing::Dot)))),
        "c" => {
            let val = match inner {
                "N" => StataValue::Numeric(StataNum::Finite(session.dataset().n_obs() as f64)),
                "k" => StataValue::Numeric(StataNum::Finite(session.dataset().n_vars() as f64)),
                "pi" => StataValue::Numeric(StataNum::Finite(std::f64::consts::PI)),
                "maxbyte" => StataValue::Numeric(StataNum::Finite(f64::from(MAX_STATA_BYTE))),
                "minbyte" => StataValue::Numeric(StataNum::Finite(f64::from(MIN_STATA_BYTE))),
                "maxint" => StataValue::Numeric(StataNum::Finite(f64::from(MAX_STATA_INT))),
                "minint" => StataValue::Numeric(StataNum::Finite(f64::from(MIN_STATA_INT))),
                "maxlong" => StataValue::Numeric(StataNum::Finite(f64::from(MAX_STATA_LONG))),
                "minlong" => StataValue::Numeric(StataNum::Finite(f64::from(MIN_STATA_LONG))),
                "maxfloat" => StataValue::Numeric(StataNum::Finite(f64::from(MAX_STATA_FLOAT))),
                "minfloat" => StataValue::Numeric(StataNum::Finite(f64::from(MIN_STATA_FLOAT))),
                "maxdouble" => StataValue::Numeric(StataNum::Finite(MAX_STATA_DOUBLE)),
                "mindouble" => StataValue::Numeric(StataNum::Finite(MIN_STATA_DOUBLE)),
                "version" => StataValue::Numeric(StataNum::Finite(session.version_num())),
                "userversion" => StataValue::Numeric(StataNum::Finite(session.user_version_num())),
                "seed" | "rngstate" => StataValue::Str(session.rng_state().state_code()),
                "matsize" => StataValue::Numeric(StataNum::Finite(f64::from(session.matsize()))),
                other => crate::commands::data_glue::c_setting(session, other)
                    .or_else(|| crate::runtime::ado_spine::c_value(session, other))
                    .unwrap_or(StataValue::Numeric(StataNum::Missing(StataMissing::Dot))),
            };
            Ok(val)
        }
        _ => unreachable!(),
    }
}

/// The name in the arguments that the parser gives to `return(name)`.
pub(super) fn pending_result_name(args: &[Expr]) -> Option<&str> {
    let [Expr::Coef(result), _] = args else {
        return None;
    };
    result.strip_prefix("return(")?.strip_suffix(')')
}

/// The error for a name inside `scalar(exp)` or `matrix(exp)` that no scalar has. `args` are the
/// name and, for the operand of an operator that takes no matrix, a number. (A string there marks
/// the first argument of a matrix function.)
pub(super) fn scalar_name_error(session: &StataSession, args: &[Expr]) -> Option<SessionError> {
    let Some(Expr::Ident(name)) = args.first() else {
        return Some(SessionError::syntax("scalar() expects one expression"));
    };
    if session.scalar(name).is_some() {
        return None;
    }
    Some(match session.matrix(name) {
        None => SessionError::runtime(111, format!("{name} not found")),
        Some(_) if args.len() == 1 => SessionError::runtime(109, "type mismatch"),
        Some(_) => SessionError::runtime(509, "matrix operators not allowed in this context"),
    })
}

/// The name in `r(name)` or `e(name)` inside `scalar(exp)` or `matrix(exp)`, and the return code
/// that the parser adds for a whole matrix there.
fn marked_result(args: &[Expr]) -> Option<(&String, i32)> {
    let [Expr::Ident(name), Expr::Coef(rc)] = args else {
        return None;
    };
    Some((name, rc.parse().ok()?))
}

/// The error for the result of [`marked_result`] if it is a matrix.
fn returned_matrix_error(
    session: &StataSession,
    store: &str,
    args: &[Expr],
) -> Option<SessionError> {
    let (name, rc) = marked_result(args)?;
    let results = match store {
        "e" => session.e_returns(),
        _ => session.r_returns(),
    };
    let is_matrix = results.get_value(name).is_none() && results.get_matrix(name).is_some();
    is_matrix.then(|| SessionError::runtime(rc, format!("{store}({name}) is a matrix")))
}

fn extract_single_ident_arg(ns: &str, args: &[Expr]) -> Result<String, SessionError> {
    if args.len() != 1 {
        return Err(SessionError::syntax(format!(
            "{ns}() expects exactly one name"
        )));
    }
    match &args[0] {
        Expr::Ident(name) => Ok(name.clone()),
        _ => Err(SessionError::syntax(format!(
            "{ns}() expects an identifier name"
        ))),
    }
}

fn expect_1_num(name: &str, vals: &[StataValue]) -> Result<StataNum, SessionError> {
    if vals.len() != 1 {
        return Err(SessionError::syntax(format!(
            "{name}() requires 1 argument"
        )));
    }
    vals[0].as_num()
}

fn expect_1_str_bytes<'a>(name: &str, vals: &'a [StataValue]) -> Result<&'a [u8], SessionError> {
    if vals.len() != 1 {
        return Err(SessionError::syntax(format!(
            "{name}() requires 1 argument"
        )));
    }
    expect_str_bytes(&vals[0])
}

fn expect_str_bytes(val: &StataValue) -> Result<&[u8], SessionError> {
    val.as_bytes_if_string()
        .ok_or_else(|| SessionError::type_mismatch("type mismatch"))
}

fn bytes_to_stata_str(bytes: &[u8]) -> StataValue {
    match std::str::from_utf8(bytes) {
        Ok(valid) => StataValue::Str(valid.to_string()),
        Err(_) => StataValue::StrBytes(bytes.to_vec()),
    }
}

// ===========================================================================
// Tokenizer & Recursive-Descent Parser
// ===========================================================================

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Missing(StataMissing),
    Str(String),
    /// `"text":label`, the code of a text in a value label.
    LabelCode(String, String),
    Ident(String),
    TsVar(TsVarRef),
    /// Factor / continuous / `#`-interaction expression (`1.g`, `1.g#c.x`, `1.L.g`, `c.x`).
    FactorExpr(String),
    /// `_b[...]`, `_se[...]`, `_coef[...]`, or `[eq]_b[...]` source text.
    Coef(String),
    Element(MatrixElement),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Bang,
    Amp,
    Pipe,
    EqEq,
    BangEq,
    TildeEq,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Black-box Stata 19.5 strips unquoted ASCII whitespace inside parentheses `(...)` and brackets
/// `[...]` (outside string literals `"..."` / `` `"..."' ``) before tokenizing expressions, so
/// `(noise_infused_theta_g _1 - theta_g)^2` resolves `noise_infused_theta_g_1`, `(1 2 + 3)`
/// evaluates to `15`, and `x[M [1,2]]` has an element of `M` as its subscript.
pub(super) fn compact_parenthesized_whitespace(input: &str) -> std::borrow::Cow<'_, str> {
    let bytes = input.as_bytes();
    if !bytes.iter().any(|b| matches!(b, b'(' | b'[')) {
        return std::borrow::Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let mut in_double_quote = false;
    let mut compound_depth = 0usize;
    let mut depth = 0usize;
    let mut changed = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_double_quote && b == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            compound_depth += 1;
            out.push_str("`\"");
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if b == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                compound_depth -= 1;
                out.push_str("\"'");
                i += 2;
                continue;
            }
            let ch = input[i..].chars().next().expect("valid utf8");
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'"' {
            in_double_quote = !in_double_quote;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_double_quote {
            match b {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                _ if depth > 0 && b.is_ascii_whitespace() => {
                    changed = true;
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }
        let ch = input[i..].chars().next().expect("valid utf8");
        out.push(ch);
        i += ch.len_utf8();
    }
    if changed {
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Borrowed(input)
    }
}

fn tokenize(input: &str) -> Result<Vec<Token>, SessionError> {
    let compacted = compact_parenthesized_whitespace(input);
    let input = compacted.as_ref();
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    // The open brackets: whether each belongs to a result such as `r(N)`.
    let mut brackets: Vec<bool> = Vec::new();
    // Where the last string ends.
    let mut string_end = 0usize;
    // The text glued to a string that ends at `end` counts for nothing.
    let skip_glued = |end, in_brackets: bool| {
        super::ado_loader::glued_end(bytes, end, in_brackets)
            .filter(|&next| {
                next == end || in_brackets || !matches!(bytes.get(next), Some(b')' | b']'))
            })
            .ok_or_else(|| SessionError::runtime(132, "quotes, ')' or ']' do not match"))
    };

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Compound quoted string literal `"..."' (supports arbitrary nesting).
        if b == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            i += 2;
            let start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    depth -= 1;
                    if depth == 0 {
                        tokens.push(Token::Str(input[start..i].to_string()));
                        string_end = i + 2;
                        i = skip_glued(string_end, !brackets.is_empty())?;
                        break;
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth != 0 {
                return unclosed_string(tokens, &bytes[..start - 2]);
            }
            continue;
        }

        // Double-quoted string literal.
        if b == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            if i >= bytes.len() {
                return unclosed_string(tokens, &bytes[..start - 1]);
            }
            tokens.push(Token::Str(input[start..i].to_string()));
            string_end = i + 1;
            i = skip_glued(string_end, !brackets.is_empty())?;
            continue;
        }

        // `"text":label`; in `"text"x:label` the text glued to the string has no meaning.
        if b == b':'
            && let Some(Token::Str(text)) = tokens.last_mut()
            && input[string_end..i].trim().is_empty()
        {
            let label = input[i + 1..].trim_start();
            let is_name = |c: char| c.is_alphanumeric() || c == '_';
            let after = label.trim_start_matches(is_name);
            let name = &label[..label.len() - after.len()];
            // Anything else glued to the name makes the value missing in Stata; it is refused.
            let ends = |c: char| c.is_ascii_whitespace() || "+-*/^=!~<>&|,)]".contains(c);
            if name.is_empty() || !after.is_empty() && !after.starts_with(ends) {
                return Err(SessionError::syntax("invalid value label reference"));
            }
            let text = std::mem::take(text);
            tokens.pop();
            tokens.push(Token::LabelCode(text, name.to_string()));
            i = input.len() - after.len();
            continue;
        }

        // Missing value literal `.` or `.a`..`.z` vs numeric literal starting with `.5`.
        if b == b'.' {
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                let (num, next_i) = scan_number(input, i)?;
                tokens.push(Token::Number(num));
                i = next_i;
                continue;
            }
            if i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_lowercase()
                && (i + 2 >= bytes.len()
                    || !(bytes[i + 2].is_ascii_alphanumeric() || bytes[i + 2] == b'_'))
            {
                let tag_str = &input[i..i + 2];
                if let Some(tag) = StataMissing::parse_tag(tag_str) {
                    tokens.push(Token::Missing(tag));
                    i += 2;
                    continue;
                }
            }
            if i + 1 >= bytes.len()
                || !(bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_')
            {
                tokens.push(Token::Missing(StataMissing::Dot));
                i += 1;
                continue;
            }
            return Err(SessionError::syntax(format!(
                "invalid token starting with '.' at {:?}",
                &input[i..]
            )));
        }

        if b.is_ascii_digit() {
            if let Some((num, next_i)) = scan_hex_float(input, i)? {
                match num {
                    StataNum::Finite(v) => tokens.push(Token::Number(v)),
                    StataNum::Missing(tag) => tokens.push(Token::Missing(tag)),
                }
                i = next_i;
                continue;
            }
            if let Some(end) = scan_factor_expr(input, i) {
                tokens.push(Token::FactorExpr(input[i..end].to_string()));
                i = end;
                continue;
            }
            let (num, next_i) = scan_number(input, i)?;
            tokens.push(Token::Number(num));
            i = next_i;
            continue;
        }

        if let Some(len) = ident_char_len(input, i, true) {
            let start = i;
            i += len;
            while let Some(len) = ident_char_len(input, i, false) {
                i += len;
            }
            if COEF_WORDS.contains(&&input[start..i]) && bytes.get(i) == Some(&b'[') {
                let close = matching_close(bytes, i, b'[', b']').ok_or_else(|| {
                    SessionError::syntax(format!("unmatched `[` in {}", &input[start..]))
                })?;
                tokens.push(Token::Coef(input[start..=close].to_string()));
                i = close + 1;
                continue;
            }
            if let Some((element, next_i)) = scan_matrix_element(input, start, i) {
                tokens.push(Token::Element(element));
                i = next_i;
                continue;
            }
            if let Some((reference, next_i)) = scan_ts_reference(input, start, i) {
                if bytes.get(next_i) == Some(&b'#')
                    && let Some(end) = scan_factor_expr(input, start)
                {
                    tokens.push(Token::FactorExpr(input[start..end].to_string()));
                    i = end;
                    continue;
                }
                tokens.push(Token::TsVar(reference));
                i = next_i;
                continue;
            }
            if matches!(bytes.get(i), Some(b'.' | b'#'))
                && let Some(end) = scan_factor_expr(input, start)
            {
                tokens.push(Token::FactorExpr(input[start..end].to_string()));
                i = end;
                continue;
            }
            tokens.push(Token::Ident(input[start..i].to_string()));
            continue;
        }

        // Two-char comparison operators.
        // Black-box Stata 19.5: horizontal whitespace between `!`/`~`/`<`/`>` and `=` is allowed
        // (`x ! = .`, `x ~ = .`, `x < = 10`, `x > = 10`), whereas spaced `= =` outside parentheses
        // remains a syntax error (r(198)); parenthesized `(x = = 1)` is handled above by
        // `compact_parenthesized_whitespace`.
        if matches!(b, b'!' | b'~' | b'<' | b'>') {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                let tok = match b {
                    b'!' => Token::BangEq,
                    b'~' => Token::TildeEq,
                    b'<' => Token::Le,
                    b'>' => Token::Ge,
                    _ => unreachable!(),
                };
                tokens.push(tok);
                i = j + 1;
                continue;
            }
        }
        if i + 1 < bytes.len() && &bytes[i..i + 2] == b"==" {
            tokens.push(Token::EqEq);
            i += 2;
            continue;
        }

        // `[eq]_b[name]` / `[eq]_se[name]` where a value cannot precede (so not a subscript).
        if b == b'['
            && !tokens.last().is_some_and(Token::ends_operand)
            && let Some(end) = scan_eq_coef_reference(input, i)
        {
            tokens.push(Token::Coef(input[i..=end].to_string()));
            i = end + 1;
            continue;
        }

        let single = match b {
            b'(' => Token::LParen,
            b')' => Token::RParen,
            b'[' => Token::LBracket,
            b']' => Token::RBracket,
            b',' => Token::Comma,
            b'+' => Token::Plus,
            b'-' => Token::Minus,
            b'*' => Token::Star,
            b'/' => Token::Slash,
            b'^' => Token::Caret,
            b'!' | b'~' => Token::Bang,
            b'&' => Token::Amp,
            b'|' => Token::Pipe,
            b'<' => Token::Lt,
            b'>' => Token::Gt,
            _ => {
                let ch = input
                    .get(i..)
                    .and_then(|rest| rest.chars().next())
                    .unwrap_or(char::REPLACEMENT_CHARACTER);
                return Err(SessionError::syntax(format!(
                    "unexpected character {ch:?} in expression"
                )));
            }
        };
        let mut closes_result = false;
        match single {
            Token::LParen => brackets.push(matches!(
                tokens.last(),
                Some(Token::Ident(name)) if matches!(name.as_str(), "e" | "r" | "s" | "return")
            )),
            Token::LBracket => brackets.push(false),
            Token::RParen | Token::RBracket => closes_result = brackets.pop().unwrap_or(false),
            _ => {}
        }
        // Black-box Stata 19.5: a doubled `&&` / `||` directly after a string literal is the
        // logical `&` / `|` (`"a"=="a" && "b"=="c"` is 0; unmodified community packages write
        // `if "`a'" == "" && "`b'" == "" {`); after any other operand it stays an error
        // (`1 && 1`, `x==1 && x==1` are r(198), `(1) && (1)` is r(133)).
        if matches!(single, Token::Amp | Token::Pipe)
            && bytes.get(i + 1) == Some(&b)
            && matches!(tokens.last(), Some(Token::Str(_)))
        {
            i += 1;
        }
        i += 1;
        // Black-box Stata 19.5: `(1)z`, `(1)(2)` and `abs(1)"a"` are calls of no function;
        // `r(N)z` lacks an operator.
        let is_operand =
            |b: &u8| !b.is_ascii() || b.is_ascii_alphanumeric() || b"_.([\"`".contains(b);
        // `use f if (x>2)in 1/4` is r(198).
        let is_range = input[i..]
            .strip_prefix("in")
            .is_some_and(|text| text.starts_with(|c: char| c.is_ascii_whitespace()));
        let is_glued = !is_range && bytes.get(i).is_some_and(is_operand);
        if single == Token::RParen && !closes_result && is_glued {
            return Err(SessionError::runtime(133, "unknown function ()"));
        }
        tokens.push(single);
    }

    Ok(tokens)
}

/// The tokens up to a string that never closes: r(132), but behind a blank after an operand the
/// expression has ended before it, and any text there is r(198) (black-box Stata 19.5).
fn unclosed_string(mut tokens: Vec<Token>, before: &[u8]) -> Result<Vec<Token>, SessionError> {
    let is_apart = before.last().is_some_and(u8::is_ascii_whitespace);
    if is_apart && tokens.last().is_some_and(Token::ends_operand) {
        tokens.push(Token::Str(String::new()));
        return Ok(tokens);
    }
    Err(SessionError::runtime(132, "too few quotes"))
}

/// Coefficient-reference words that take a `[...]` subscript of raw coefficient names.
const COEF_WORDS: [&str; 3] = ["_b", "_se", "_coef"];

impl Token {
    /// True when the token completes an operand, so a following `[` is a subscript.
    fn ends_operand(&self) -> bool {
        matches!(
            self,
            Token::Number(_)
                | Token::Missing(_)
                | Token::Str(_)
                | Token::LabelCode(..)
                | Token::Ident(_)
                | Token::TsVar(_)
                | Token::FactorExpr(_)
                | Token::Coef(_)
                | Token::Element(_)
                | Token::RParen
                | Token::RBracket
        )
    }
}

/// The function that stands for a [`MatrixElement`] in a parsed expression. Its first argument
/// is an [`Expr::Coef`], as the value is not to be kept with the expression.
const MATRIX_ELEMENT: &str = "__stata_matrix_element";

/// The function that stands for `"text":label` in a parsed expression. The label is an
/// [`Expr::Coef`] too: its texts can change in a loop.
const LABEL_CODE: &str = "__stata_label_code";

/// The value of `"text":label`. Black-box Stata 19.5: the lowest code of the value label `label`
/// whose text is `text` byte for byte, a missing one as such; `.` without such a code or label.
fn label_code(session: &StataSession, args: &[Expr]) -> StataNum {
    let ds = session.dataset();
    let code = match args {
        [Expr::Str(text), Expr::Coef(label)] => {
            let text = crate::byte_text::text_to_bytes(text);
            let is_text = |code: &&i32| ds.value_label_entry_bytes(label, **code) == Some(&*text);
            let codes = ds.value_labels().get(label.as_str());
            codes.and_then(|codes| codes.keys().find(is_text))
        }
        _ => None,
    };
    let Some(&code) = code else {
        return StataNum::Missing(StataMissing::Dot);
    };
    // The codes above the largest `long` are `.`, `.a`, ..., `.z`.
    let missing = usize::try_from(i64::from(code) - 2_147_483_621).ok();
    match missing.and_then(|at| StataMissing::ALL.get(at)) {
        Some(&missing) => StataNum::Missing(missing),
        None => StataNum::Finite(code.into()),
    }
}

/// `NAME[row, col]`, `e(name)[row, col]` or `r(name)[row, col]`.
#[derive(Clone, Debug, PartialEq)]
struct MatrixElement {
    matrix: String,
    subscripts: Subscripts,
}

#[derive(Clone, Debug, PartialEq)]
enum Subscripts {
    /// Row and column as typed.
    Pair([String; 2]),
    /// A blank before the `[`: black-box Stata 19.5 reads the whole matrix, which an expression
    /// cannot use (`e(b) [1,1]`). Inside parentheses the blank does not count.
    AfterBlank,
    /// `M[]`: the whole matrix, too, but the expression goes on.
    Empty,
    /// Not a row and a column, or an element of what a program is going to return.
    Invalid,
}

/// Scan the element of a matrix whose name, or whose `e` or `r`, is `input[start..end]`. Returns
/// it and the index after its `]`.
fn scan_matrix_element(input: &str, start: usize, end: usize) -> Option<(MatrixElement, usize)> {
    let bytes = input.as_bytes();
    let word = &input[start..end];
    let is_result = matches!(word, "e" | "r" | "return") && bytes.get(end) == Some(&b'(');
    let matrix_end = match is_result.then(|| input[end..].find(')')) {
        Some(Some(len)) => end + len + 1,
        Some(None) => return None,
        None => end,
    };
    let blanks = bytes[matrix_end..]
        .iter()
        .take_while(|b| b.is_ascii_whitespace());
    let open = matrix_end + blanks.count();
    if bytes.get(open) != Some(&b'[') {
        return None;
    }
    let close = matching_close(bytes, open, b'[', b']')?;
    let inner = &input[open + 1..close];
    let pair = <[String; 2]>::try_from(split_top_commas(inner))
        .ok()
        .filter(|pair| pair.iter().all(|subscript| !subscript.is_empty()));
    let is_empty = inner.trim().is_empty();
    if pair.is_none() && !is_result && (open > matrix_end || !is_empty) {
        return None;
    }
    let subscripts = match pair {
        _ if open > matrix_end => Subscripts::AfterBlank,
        _ if is_empty && !matches!(word, "_n" | "_N" | "_pi" | "_rc") => Subscripts::Empty,
        Some(pair) if word != "return" => Subscripts::Pair(pair),
        _ => Subscripts::Invalid,
    };
    let matrix = input[start..matrix_end].to_string();
    Some((MatrixElement { matrix, subscripts }, close + 1))
}

/// Scan `[eq]_b[name]` (also `_se`, `_coef`) OR `[eq]name` shorthand (`[2]x`,
/// `[Approve]_subpop_4`; `eq` an equation name or `#n`) starting at the `[` at `start`;
/// returns the inclusive end index of the reference. Before `_b[` any equation is accepted, as
/// one that does not exist has its own error.
fn scan_eq_coef_reference(input: &str, start: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let close = start + 1 + input[start + 1..].find(']')?;
    let eq = input[start + 1..close].trim();
    let after = &input[close + 1..];
    if let Some(word) = COEF_WORDS
        .into_iter()
        .find(|w| after.starts_with(w) && after.as_bytes().get(w.len()) == Some(&b'['))
    {
        return matching_close(bytes, close + 1 + word.len(), b'[', b']');
    }
    if !crate::estimation::postest::is_valid_eq_ref(eq) {
        return None;
    }
    // Shorthand `[eq]coefname` (e.g. `[2]x`, `[Approve]_subpop_4`, `[y]1.g#c.x`): scan a
    // non-empty coefficient identifier/factor token immediately after `]`.
    let len = crate::estimation::postest::coefficient_name_len(after);
    (len > 0).then_some(close + len)
}

/// The byte length of the name character at `input[i..]` (`first`: the first character of a
/// name), `None` when there is none: `_`, a letter of any script (black-box Stata 19.5: `gen z =
/// région * 2`), and after the first a digit `0-9` and any
/// character that is not ASCII, even a blank or a sign.
fn ident_char_len(input: &str, i: usize, first: bool) -> Option<usize> {
    let c = input.get(i..)?.chars().next()?;
    let later = !first && (c.is_ascii_digit() || !c.is_ascii());
    (c == '_' || c.is_alphabetic() || later).then(|| c.len_utf8())
}

/// Scan a time-series-operated variable starting with the identifier `input[start..end]`:
/// one or more operator chunks (`L`, `l2`, `LD`, `S12`) each followed by `.`, then a variable
/// name (`L.D.x`). Returns the reference and the index just past the variable name.
fn scan_ts_reference(input: &str, start: usize, end: usize) -> Option<(TsVarRef, usize)> {
    let bytes = input.as_bytes();
    let mut ops = Vec::new();
    let mut seg_start = start;
    let mut seg_end = end;
    loop {
        let followed_by_ident =
            bytes.get(seg_end) == Some(&b'.') && ident_char_len(input, seg_end + 1, true).is_some();
        if !followed_by_ident {
            break;
        }
        ops.extend(parse_op_chunk(&input[seg_start..seg_end])?);
        seg_start = seg_end + 1;
        seg_end = seg_start;
        while let Some(len) = ident_char_len(input, seg_end, false) {
            seg_end += len;
        }
    }
    if ops.is_empty() {
        return None;
    }
    Some((
        TsVarRef {
            chain: TsChain::from_ops(&ops),
            var: input[seg_start..seg_end].to_string(),
        },
        seg_end,
    ))
}

/// Scan a Stata factor / continuous / `#`-interaction expression starting at `start`
/// (`1.g`, `1b.g`, `1bn.g`, `1.L.g`, `1L.g`, `L.1.g`, `c.x`, `c.L.x`, `L.c.x`, `o.x`,
/// `1.g#c.x`, `1.g#x`, `1.g#1.h#c.L.x`, `c.x#c.x`).
///
/// Requires at least one `.`-operated component (bare `g#h` returns `None`), and avoids
/// misclassifying decimal floats (`1.5`) or signed scientific notation (`1.e+2`, `1.e-5`).
fn scan_factor_expr(input: &str, start: usize) -> Option<usize> {
    fn scan_component(input: &str, start: usize, after_hash: bool) -> Option<(usize, bool)> {
        let bytes = input.as_bytes();
        let mut i = start;
        let first = *bytes.get(i)?;
        let digits_only_head = if first.is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let after_digits = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric()) {
                i += 1;
            }
            // Must have a `.` after a digit-led factor prefix (`1.g`, `1b.g`, `1L.g`, `1.L.g`).
            if bytes.get(i) != Some(&b'.') {
                return None;
            }
            after_digits == i
        } else if let Some(len) = ident_char_len(input, i, true) {
            i += len;
            while let Some(len) = ident_char_len(input, i, false) {
                i += len;
            }
            if bytes.get(i) != Some(&b'.') {
                return Some((i, false));
            }
            false
        } else {
            return None;
        };

        // Currently at the first `.` of a dotted component.
        if digits_only_head {
            // Reject signed scientific notation (`1.e+2`, `1.E-5`, `1.d+2`, `1.d+ 3`, `1.D-5`) and
            // decimal floats (`1.5`). When the tail after `-` is not a complete all-digit exponent
            // (e.g. `1.d - 0.5`, `1.d - 0.d`, `2.e - 1.5`, `1.d - 1d2`), keep the factor indicator
            // reading just like Stata 19.5.
            let next = *bytes.get(i + 1)?;
            if next.is_ascii_digit() {
                return None;
            }
            if matches!(next, b'e' | b'E' | b'd' | b'D') {
                let mut j = i + 2;
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                if let Some(&sign) = bytes.get(j).filter(|b| matches!(b, b'+' | b'-')) {
                    j += 1;
                    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                        j += 1;
                    }
                    let tail_start = j;
                    while j < bytes.len()
                        && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'.'))
                    {
                        j += 1;
                    }
                    let tail = &bytes[tail_start..j];
                    let complete_digits = !tail.is_empty() && tail.iter().all(u8::is_ascii_digit);
                    // In later `#` interaction components (`1.g#1.d - 1`, `c.x#1.d - 2`), Stata
                    // keeps the factor reading after `-` even when the tail is all digits; after
                    // `+` with a digit-led tail (`1.g#1.d + 1`), Stata still rejects it.
                    if (!after_hash && complete_digits)
                        || (sign == b'+' && tail.first().is_some_and(u8::is_ascii_digit))
                    {
                        return None;
                    }
                }
            }
            if after_hash && i - start == 1 && matches!(bytes[start], b'0' | b'1') {
                // In later `#` interaction components (`1.g#1.dx + 1`, `1.g#0.dx + a`), Stata
                // also rejects `[01].<hex>[xX] + <hexdigit>` (no `-` to split on), while keeping
                // `-` (`1.g#1.dx - 1`) and non-hex tails (`1.g#1.dx + x`, `1.g#1.dx + .5`).
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                    j += 1;
                }
                if j > i + 1 && matches!(bytes.get(j), Some(b'x' | b'X')) {
                    j += 1;
                    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                        j += 1;
                    }
                    if bytes.get(j) == Some(&b'+') {
                        j += 1;
                        while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                            j += 1;
                        }
                        if bytes.get(j).is_some_and(u8::is_ascii_hexdigit) {
                            return None;
                        }
                    }
                }
            }
        }

        let mut last_was_ident = false;
        while bytes.get(i) == Some(&b'.') {
            i += 1;
            if let Some(len) = ident_char_len(input, i, true) {
                i += len;
                while let Some(len) = ident_char_len(input, i, false) {
                    i += len;
                }
                last_was_ident = true;
            } else if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                last_was_ident = false;
                if bytes.get(i) != Some(&b'.') {
                    return None;
                }
            } else {
                return None;
            }
        }
        last_was_ident.then_some((i, true))
    }

    let bytes = input.as_bytes();
    let (mut end, mut any_dotted) = scan_component(input, start, false)?;
    while bytes.get(end) == Some(&b'#') {
        if bytes.get(end + 1) == Some(&b'#') {
            return None;
        }
        let (next_end, dotted) = scan_component(input, end + 1, true)?;
        any_dotted |= dotted;
        end = next_end;
    }
    any_dotted.then_some(end)
}

/// Scan a Stata hexadecimal floating-point literal (`[01].<hex>X[+-]<hex>`, matching `%21x`
/// output) starting at `start`. Horizontal whitespace around the exponent sign (`1.8X + 1`) is
/// accepted as in Stata 19.5 expressions. Returns `Ok(None)` when the prefix is not a hex-float
/// shape, or `Err(r(198))` when it is a malformed hex float (e.g. `2.0X+0`, `1.0X+400`, >13
/// mantissa digits, >3 exponent digits, or `0.<nonzero>X-3ff`).
fn scan_hex_float(input: &str, start: usize) -> Result<Option<(StataNum, usize)>, SessionError> {
    let bytes = input.as_bytes();
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let int_part = &input[start..i];
    // Stata hex floats begin only with `1.` or `0.` (never `2.fx + 1`, `3.fx - 1`, `10.fx + 1`,
    // which are factor-level indicators).
    if !matches!(int_part, "0" | "1") || bytes.get(i) != Some(&b'.') {
        return Ok(None);
    }
    i += 1;
    let frac_start = i;
    while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
        i += 1;
    }
    let frac_part = &input[frac_start..i];
    if frac_part.is_empty() || !matches!(bytes.get(i), Some(b'X' | b'x')) {
        return Ok(None);
    }
    i += 1;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    let Some(&sign_byte) = bytes.get(i).filter(|b| matches!(b, b'+' | b'-')) else {
        return Ok(None);
    };
    i += 1;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    let tail_start = i;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.')) {
        i += 1;
    }
    let tail = &input[tail_start..i];
    if tail.is_empty() || !tail.as_bytes()[0].is_ascii_hexdigit() {
        return Ok(None);
    }
    // If the exponent tail looks like `<digits>[eEdD]` followed by `[ws] [+-] [ws] <digit>`
    // (e.g. `1.dx - 1e-3`, `1.dx - 1e+3`, `1.dx - 1e - 3`, `1.0X - 1e-3`, `1.fx + 1e+3`), Stata
    // gathers that second signed exponent into the same number-like token, fails hex-float
    // parsing, and splits at the token's first `-`:
    //   - `sign_byte == '-'`: falls back to `1.dx` minus `1e-3` (or `r(198)` for `1.0X`).
    //   - `sign_byte == '+' && sign2 == '-'`: splits at `sign2`, leaving `1.fx + 1e` as a hex
    //     float followed by `- 3`.
    //   - `sign_byte == '+' && sign2 == '+'`: no `-` to split on, so errors cleanly.
    let tail_bytes = tail.as_bytes();
    let tail_is_dec_exp_prefix = tail_bytes.len() >= 2
        && matches!(tail_bytes.last(), Some(b'e' | b'E' | b'd' | b'D'))
        && tail_bytes[..tail_bytes.len() - 1]
            .iter()
            .all(u8::is_ascii_digit);
    if tail_is_dec_exp_prefix {
        let mut k = i;
        while k < bytes.len() && matches!(bytes[k], b' ' | b'\t') {
            k += 1;
        }
        if let Some(&sign2) = bytes.get(k).filter(|b| matches!(b, b'+' | b'-')) {
            k += 1;
            while k < bytes.len() && matches!(bytes[k], b' ' | b'\t') {
                k += 1;
            }
            if bytes.get(k).is_some_and(u8::is_ascii_digit) {
                if sign_byte == b'-' {
                    return Ok(None);
                } else if sign2 == b'+' {
                    return Err(SessionError::syntax(format!(
                        "invalid hexadecimal literal {:?}",
                        &input[start..k + 1]
                    )));
                }
            }
        }
    }
    let compact = format!("{int_part}.{frac_part}X{}{tail}", char::from(sign_byte));
    match super::expr_ext::parse_stata_hex_float(&compact, false) {
        Some(num) => Ok(Some((num, i))),
        None if sign_byte == b'-' => {
            // Failed hex-float candidate after `-` falls back to factor-indicator subtraction
            // (`1.dx - 0.5`, `1.dx - 2.dx`, `1.fx - age`, `1.fx - 400`), while digit-led
            // non-factor shapes (`1.0X - 0.5`, `1.8X - 400`, `0.0000000000001X-3ff`) still fail
            // cleanly with r(198) downstream.
            Ok(None)
        }
        None => Err(SessionError::syntax(format!(
            "invalid hexadecimal literal {:?}",
            &input[start..i]
        ))),
    }
}

fn scan_number(input: &str, start: usize) -> Result<(f64, usize), SessionError> {
    let bytes = input.as_bytes();
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    let mut needs_normalize = false;
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E' | b'd' | b'D') {
        let exp_start = i;
        let is_d = matches!(bytes[i], b'd' | b'D');
        i += 1;
        let mut had_space = false;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            had_space = true;
            i += 1;
        }
        let has_sign = i < bytes.len() && matches!(bytes[i], b'+' | b'-');
        if has_sign {
            i += 1;
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
                had_space = true;
                i += 1;
            }
        } else if had_space {
            // `1e 3` without an explicit sign is NOT a scientific literal.
            i = exp_start;
        }
        let digit_start = i;
        if i != exp_start {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == digit_start {
                i = exp_start;
            } else {
                needs_normalize = is_d || had_space;
            }
        }
    }
    let slice = &input[start..i];
    let val = if needs_normalize {
        let normalized: String = slice
            .chars()
            .filter(|c| !matches!(c, ' ' | '\t'))
            .map(|c| if matches!(c, 'd' | 'D') { 'e' } else { c })
            .collect();
        normalized.parse::<f64>()
    } else {
        slice.parse::<f64>()
    }
    .map_err(|_| SessionError::syntax(format!("invalid numeric literal {slice:?}")))?;
    Ok((val, i))
}

struct ExprParser {
    tokens: Vec<Token>,
    pos: usize,
    /// Inside `scalar(exp)` and `matrix(exp)`, where names are scalars and matrices.
    no_variables: bool,
}

impl ExprParser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn parse_or(&mut self) -> Result<Expr, SessionError> {
        let mut left = self.parse_and()?;
        while matches!(self.peek(), Some(Token::Pipe)) {
            self.next();
            let right = self.parse_and()?;
            left = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, SessionError> {
        let mut left = self.parse_binary(0)?;
        while matches!(self.peek(), Some(Token::Amp)) {
            self.next();
            let right = self.parse_binary(0)?;
            left = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    /// Operators that bind at least as tight as `level`. Black-box Stata 19.5: each of them has its
    /// own precedence. `1 == 2 > 0` is `1 == (2 > 0)`, `~=` binds tighter than `!=`, `a * b / c` is
    /// `a * (b / c)` and `a + b - c` is `a + (b - c)`.
    fn parse_binary(&mut self, level: u8) -> Result<Expr, SessionError> {
        let mut left = self.parse_unary()?;
        loop {
            let (op, binds) = match self.peek() {
                Some(Token::EqEq) => (BinaryOp::Eq, 0),
                Some(Token::Ge) => (BinaryOp::Ge, 1),
                Some(Token::Le) => (BinaryOp::Le, 2),
                Some(Token::Lt) => (BinaryOp::Lt, 3),
                Some(Token::Gt) => (BinaryOp::Gt, 4),
                Some(Token::BangEq) => (BinaryOp::Ne, 5),
                Some(Token::TildeEq) => (BinaryOp::Ne, 6),
                Some(Token::Plus) => (BinaryOp::Add, 7),
                Some(Token::Minus) => (BinaryOp::Sub, 8),
                Some(Token::Star) => (BinaryOp::Mul, 9),
                Some(Token::Slash) => (BinaryOp::Div, 10),
                _ => break,
            };
            if binds < level {
                break;
            }
            self.next();
            let right = self.parse_binary(binds + 1)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, SessionError> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                Ok(Expr::Unary {
                    op: UnaryOp::Plus,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            Some(Token::Minus) => {
                self.next();
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            Some(Token::Bang) => {
                self.next();
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            _ => self.parse_pow(),
        }
    }

    /// In Stata, exponentiation `^` binds tighter than unary `-` (`-2^2 == -4`) and is
    /// LEFT-associative (`2^3^2 == (2^3)^2 == 64`), while allowing unary sign on the RHS (`2^-3`).
    fn parse_pow(&mut self) -> Result<Expr, SessionError> {
        let mut left = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::Caret)) {
            self.next();
            let right = self.parse_pow_rhs()?;
            left = Expr::Binary {
                op: BinaryOp::Pow,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_pow_rhs(&mut self) -> Result<Expr, SessionError> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                Ok(Expr::Unary {
                    op: UnaryOp::Plus,
                    expr: Box::new(self.parse_pow_rhs()?),
                })
            }
            Some(Token::Minus) => {
                self.next();
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(self.parse_pow_rhs()?),
                })
            }
            Some(Token::Bang) => {
                self.next();
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(self.parse_pow_rhs()?),
                })
            }
            _ => self.parse_primary(),
        }
    }

    /// The return code for the whole matrix that the tokens `start..end` name: the operand of an
    /// operator other than `!` and `^` is refused differently, also in parentheses of its own.
    fn whole_matrix_rc(&self, mut start: usize, mut end: usize) -> f64 {
        let before = |i: usize| i.checked_sub(1).and_then(|i| self.tokens.get(i));
        while let (Some(Token::LParen), Some(Token::RParen))
        | (Some(Token::LBracket), Some(Token::RBracket)) =
            (before(start), self.tokens.get(end))
            && !matches!(before(start - 1), Some(Token::Ident(_)))
        {
            (start, end) = (start - 1, end + 1);
        }
        let is_operator = |token: &Token| {
            !token.ends_operand()
                && !matches!(
                    token,
                    Token::Bang | Token::LParen | Token::LBracket | Token::Comma
                )
        };
        // `!` binds tighter than the operator that follows.
        let after = match before(start) {
            Some(Token::Bang) => None,
            _ => self.tokens.get(end),
        };
        let is_power = [before(start), after].contains(&Some(&Token::Caret));
        if !is_power && (before(start).is_some_and(is_operator) || after.is_some_and(is_operator)) {
            509.0
        } else {
            109.0
        }
    }

    /// The scalar of [`scalar_name_error`]; the tokens `start..end` stand for it.
    fn scalar_name(&self, mut args: Vec<Expr>, start: usize, end: usize) -> Expr {
        if self.whole_matrix_rc(start, end) == 509.0 {
            args.push(Expr::Num(StataNum::Finite(509.0)));
        }
        let name = "scalar".to_string();
        Expr::Call { name, args }
    }

    /// The return code of [`marked_result`] for the tokens from `start` to here.
    fn result_mark(&self, start: usize) -> Expr {
        Expr::Coef(self.whole_matrix_rc(start, self.pos).to_string())
    }

    fn parse_primary(&mut self) -> Result<Expr, SessionError> {
        match self.next() {
            Some(Token::Number(v)) => Ok(Expr::Num(StataNum::from_f64(v))),
            Some(Token::Missing(tag)) => Ok(Expr::Num(StataNum::Missing(tag))),
            Some(Token::Str(s)) => Ok(Expr::Str(s)),
            Some(Token::LabelCode(text, label)) => Ok(Expr::Call {
                name: LABEL_CODE.to_string(),
                args: vec![Expr::Str(text), Expr::Coef(label)],
            }),
            Some(Token::Coef(reference)) => Ok(Expr::Coef(reference)),
            Some(Token::Element(MatrixElement { matrix, subscripts })) => {
                let refusal = |rc| Expr::Num(StataNum::Finite(rc));
                // `M[1,1]x` and `M[1,1][1]` are read as variables.
                let is_operand = |token: &Token| match token {
                    Token::RParen | Token::RBracket => false,
                    token => {
                        token.ends_operand() || matches!(token, Token::LParen | Token::LBracket)
                    }
                };
                if self.no_variables
                    && !matrix.ends_with(')')
                    && self.peek().is_some_and(is_operand)
                {
                    return Err(SessionError::runtime(111, format!("{matrix} not found")));
                }
                let mut args = vec![Expr::Coef(matrix.clone())];
                match subscripts {
                    Subscripts::Pair(subscripts) => {
                        // A range is no expression, and is refused when the element is read.
                        let has_names = |s: &str| {
                            !s.starts_with(['"', '`'])
                                && s.contains(|c: char| c.is_alphabetic() || c == '_')
                        };
                        let [(row, row_exp), (col, col_exp)] = subscripts.map(|mut s| {
                            let scalar = (self.no_variables && has_names(&s))
                                .then(|| format!("scalar({s})"));
                            let exp = parse_expr(scalar.as_deref().unwrap_or(&s)).ok();
                            // A range such as `k..2` has its own error.
                            let is_range = exp.is_none() && s.contains("..");
                            // `(2)` and `[2]` are no literals, see `parse_fast_path_axis`.
                            let is_literal = !s.contains(['(', '[']);
                            s = scalar.filter(|_| !is_range).unwrap_or(s);
                            if let Some(Expr::Num(StataNum::Finite(v))) = &exp
                                && is_literal
                            {
                                s = v.to_string();
                            }
                            (s, exp)
                        });
                        args.extend([Expr::Str(row), Expr::Str(col)]);
                        let parsed = row_exp.zip(col_exp).map(|(row, col)| [row, col]);
                        args.extend(parsed.into_iter().flatten());
                    }
                    // The blank ends the expression, whatever follows it.
                    Subscripts::AfterBlank => {
                        let end = self.tokens.len();
                        args.push(refusal(self.whole_matrix_rc(self.pos - 1, end)));
                    }
                    Subscripts::Empty => {
                        let is_result = matrix.ends_with(')');
                        args.push(refusal(self.whole_matrix_rc(self.pos - 1, self.pos)));
                        args.push(refusal(if is_result { 198.0 } else { 111.0 }));
                    }
                    Subscripts::Invalid => args.push(refusal(198.0)),
                }
                Ok(Expr::Call {
                    name: MATRIX_ELEMENT.to_string(),
                    args,
                })
            }
            Some(Token::TsVar(TsVarRef { var: name, .. }) | Token::FactorExpr(name))
                if self.no_variables =>
            {
                Err(SessionError::runtime(111, format!("{name} not found")))
            }
            Some(Token::TsVar(reference)) => Ok(Expr::TsVar {
                chain: reference.chain,
                var: reference.var,
            }),
            Some(Token::FactorExpr(raw)) => {
                let mut args = vec![Expr::Str(raw.clone())];
                for (chain, var) in crate::estimation::factor::factor_expr_var_refs(&raw) {
                    if let Some(chain) = chain {
                        args.push(Expr::TsVar { chain, var });
                    } else {
                        args.push(Expr::Ident(var));
                    }
                }
                Ok(Expr::Call {
                    name: "__stata_fv_expr".to_string(),
                    args,
                })
            }
            Some(Token::LParen) => {
                let inner = self.parse_or()?;
                if !matches!(self.next(), Some(Token::RParen)) {
                    return Err(SessionError::syntax("expected ')' in expression"));
                }
                Ok(inner)
            }
            // Square brackets opening an operand group like parentheses (black-box Stata 19.5:
            // `2*[3+4] == 14`, `x[2] * [x + 1]`); right after a name they are a subscript.
            Some(Token::LBracket) => {
                let inner = self.parse_or()?;
                if !matches!(self.next(), Some(Token::RBracket)) {
                    return Err(SessionError::syntax("expected ']' in expression"));
                }
                Ok(inner)
            }
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    let is_lookup = ["e", "r", "s", "c", "return", "scalar", "matrix"]
                        .iter()
                        .any(|lookup| name != *lookup && name.eq_ignore_ascii_case(lookup));
                    if is_lookup {
                        let message = format!("unknown function {name}()");
                        return Err(SessionError::runtime(133, message));
                    }
                    let start = self.pos - 1;
                    self.next();
                    let mut args = Vec::new();
                    let outer = self.no_variables;
                    let takes_matrix = MATRIX_SCALAR_FUNCS.contains(&name.as_str());
                    self.no_variables = match name.as_str() {
                        "scalar" | "matrix" => true,
                        // Their arguments are names.
                        "e" | "r" | "s" | "c" | "return" | "has_eprop" | "mreldif" => false,
                        _ => outer,
                    };
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            let is_matrix = takes_matrix && (args.is_empty() || name == "mreldif");
                            let mut arg = self.parse_or()?;
                            if let Expr::Call { name: called, args } = &mut arg
                                && is_matrix
                                && matches!(called.as_str(), "scalar" | "return" | "r" | "e")
                            {
                                if matches!(called.as_str(), "r" | "e") {
                                    args.truncate(1 + usize::from(marked_result(args).is_none()));
                                } else if name == "mreldif" && called == "scalar" {
                                    arg = args.swap_remove(0);
                                } else {
                                    // See `scalar_name_error`.
                                    args.truncate(1);
                                    args.push(Expr::Str(String::new()));
                                }
                            }
                            args.push(arg);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return Err(SessionError::syntax(format!(
                            "expected ')' after arguments to {name}()"
                        )));
                    }
                    self.no_variables = outer;
                    if matches!(name.as_str(), "scalar" | "matrix") {
                        let [value] = <[Expr; 1]>::try_from(args).map_err(|args| {
                            let rc = if args.is_empty() { 198 } else { 111 };
                            SessionError::runtime(rc, format!("{name}() takes one expression"))
                        })?;
                        return Ok(match value {
                            Expr::Call { name, args } if name == "scalar" && args.len() == 1 => {
                                self.scalar_name(args, start, self.pos)
                            }
                            Expr::Call { name, mut args } if marked_result(&args).is_some() => {
                                args.truncate(1);
                                args.push(self.result_mark(start));
                                Expr::Call { name, args }
                            }
                            value => value,
                        });
                    }
                    if self.no_variables
                        && matches!(name.as_str(), "r" | "e")
                        && matches!(args.as_slice(), [Expr::Ident(result)] if name == "r" || result != "sample")
                    {
                        args.push(self.result_mark(start));
                    }
                    if name == "return"
                        && let [Expr::Ident(result)] = args.as_slice()
                    {
                        let rc = self.whole_matrix_rc(start, self.pos);
                        let result = Expr::Coef(format!("return({result})"));
                        args = vec![result, Expr::Num(StataNum::Finite(rc))];
                    }
                    // Black-box Stata 19.5: undocumented names of the functions that count bytes.
                    let name = match name.as_str() {
                        "bsubstr" => "substr".to_string(),
                        "bstrlen" => "strlen".to_string(),
                        _ => name,
                    };
                    Ok(Expr::Call { name, args })
                } else if matches!(self.peek(), Some(Token::LBracket)) {
                    if self.no_variables {
                        let message = format!("matrix {name} not found");
                        return Err(SessionError::runtime(111, message));
                    }
                    self.next();
                    let idx_expr = self.parse_or()?;
                    let next = self.next();
                    if matches!(next, Some(Token::Comma)) {
                        let message = format!("matrix {name} not found");
                        return Err(SessionError::runtime(111, message));
                    }
                    if !matches!(next, Some(Token::RBracket)) {
                        return Err(SessionError::syntax(format!(
                            "expected ']' after subscript on {name}"
                        )));
                    }
                    Ok(Expr::Subscript {
                        name,
                        index: Box::new(idx_expr),
                    })
                } else if self.no_variables
                    && !matches!(name.as_str(), "_n" | "_N" | "_pi" | "_rc" | "_cons")
                {
                    Ok(self.scalar_name(vec![Expr::Ident(name)], self.pos - 1, self.pos))
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(SessionError::syntax(format!(
                "unexpected token {other:?} in expression"
            ))),
        }
    }
}

#[cfg(test)]
mod by_group_tests {
    use super::*;

    fn num(session: &StataSession, source: &str, row: usize) -> Option<f64> {
        let expr = parse_expr(source).expect("parse");
        match eval_expr(&expr, session, Some(row)).expect("eval") {
            StataValue::Numeric(StataNum::Finite(v)) => Some(v),
            StataValue::Numeric(StataNum::Missing(_)) => None,
            other => panic!("unexpected value {other:?}"),
        }
    }

    #[test]
    fn assert_does_not_walk_the_expression_for_every_row() {
        let mut session = StataSession::new(".");
        session
            .run_script(
                "clear\nset obs 5000\ngen double x = _n\ngen str2 s = \"ab\"\ngen g = 1\nsort g\n",
            )
            .unwrap();
        for line in [
            "assert !missing(x)",
            "assert x == _n & s != \"\"",
            "assert x > 0 if x > 5 in 3/4000",
            "assert x > 0, fast",
            "by g: assert _N == 5000 & x == _n",
        ] {
            super::EVAL_EXPR_CALLS.with(|calls| calls.set(0));
            session.run_script(line).unwrap();
            let calls = super::EVAL_EXPR_CALLS.with(std::cell::Cell::get);
            assert!(calls < 100, "{line}: {calls} evaluations");
        }
    }

    #[test]
    fn by_group_context_makes_n_n_and_subscripts_group_relative() {
        let dir = std::env::temp_dir();
        let mut session = StataSession::new(&dir);
        session
            .run_script(
                "clear\nset obs 5\ngenerate g = cond(_n <= 2, 1, 2)\ngenerate x = 10 * _n\n",
            )
            .expect("setup");
        let ctx = ByGroupContext::from_contiguous_keys(&session, &["g".to_string()]).unwrap();
        assert_eq!(ctx.group_count(), 2);
        assert_eq!(ctx.group_bounds(3), Some((2, 5)));

        // Without a context: dataset-relative.
        assert_eq!(num(&session, "_N", 3), Some(5.0));
        assert_eq!(num(&session, "_n", 3), Some(4.0));

        assert!(session.set_by_group_context(Some(ctx)).is_none());
        assert_eq!(num(&session, "_N", 0), Some(2.0));
        assert_eq!(num(&session, "_N", 3), Some(3.0));
        assert_eq!(num(&session, "_n", 3), Some(2.0));
        assert_eq!(
            num(&session, "x[_n-1]", 2),
            None,
            "first row of a group has no lag"
        );
        assert_eq!(num(&session, "x[_n-1]", 3), Some(30.0));
        assert_eq!(num(&session, "x[_N]", 0), Some(20.0));
        assert_eq!(num(&session, "x[_N]", 2), Some(50.0));
        assert_eq!(num(&session, "x[1]", 4), Some(30.0));

        // Restoring the previous (absent) context returns to dataset-relative evaluation.
        assert!(session.set_by_group_context(None).is_some());
        assert_eq!(num(&session, "x[_N]", 0), Some(50.0));
    }

    /// Results in `scalar()` and `matrix()` behind `by`, next to a matrix. The groups
    /// before may have replaced them.
    #[test]
    fn by_refuses_results_in_matrix_calls_next_to_a_matrix() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 6\ngenerate g = _n > 3\nsort g\ngenerate x = _n\nmatrix M = (1, 2)\n\
                 generate s = \"scalar(r(N))\"\nscalar one = 1\nregress x g\n\
                 program shows\nsyntax [if]\ncount `if'\nend\n",
            )
            .expect("setup");
        for (line, rc) in [
            ("count if matrix(r(R)[_n, 1]) < 99", 199),
            ("count if el(M, 1, rowsof(matrix(r(R)))) < 99", 199),
            ("generate z = scalar(r(N)) + el(M, 1, _n)", 199),
            ("regress x g if scalar(e(N)) > 0 & M[1, 1] == 1", 199),
            ("replace x = matrix(M[1, _b[g] > 0])", 199),
            ("summarize x if scalar(r(N)) > 0", 0),
            ("count if matrix(M[1, 2]) == 2 & scalar(one) == 1", 0),
            ("count if s == \"scalar(r(N))\" & M[1, 1] == 1", 0),
        ] {
            let result = session.run_script(&format!("by g: {line}\n"));
            assert_eq!(result.map_or_else(|error| error.rc(), |_| 0), rc, "{line}");
        }
        assert_eq!(num(&session, "r(N)", 0), Some(3.0));
        let line = "shows if scalar(r(N)) == 3 & M[1, 1] == 1\n";
        session.run_script(line).expect("a program reads its line");
        assert_eq!(num(&session, "r(N)", 0), Some(6.0));
    }

    #[test]
    fn by_group_context_rejects_malformed_starts() {
        assert!(ByGroupContext::from_group_starts(vec![], 3, &[1]).is_err());
        assert!(ByGroupContext::from_group_starts(vec![], 3, &[0, 0]).is_err());
        assert!(ByGroupContext::from_group_starts(vec![], 3, &[0, 3]).is_err());
        assert!(ByGroupContext::from_group_starts(vec![], 0, &[]).is_ok());
    }
}

#[cfg(test)]
mod columnwise_tests {
    use super::*;

    fn mixed_session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 9\n\
                 gen byte b = mod(_n, 3) - 1\n\
                 gen int i = _n * 1000 - 4000\n\
                 gen long l = cond(_n == 6, .b, _n * 100000)\n\
                 gen float f = _n / 3\n\
                 gen double d = cond(_n == 2, ., cond(_n == 3, .a, cond(_n == 4, .z, (_n - 5) / 2)))\n\
                 replace d = -0 if _n == 5\n\
                 gen str3 s = \"a\"\n\
                 scalar sc = 2\n",
            )
            .expect("setup");
        session
    }

    fn row_by_row(session: &StataSession, expr: &Expr) -> Vec<StataNum> {
        (0..session.dataset().n_obs())
            .map(|row| {
                eval_expr(expr, session, Some(row))
                    .and_then(|value| value.as_num())
                    .expect("row evaluation")
            })
            .collect()
    }

    #[test]
    fn columnwise_numeric_evaluation_matches_row_by_row() {
        let session = mixed_session();
        for source in [
            "d",
            "-d",
            "+f",
            "!d",
            "!b",
            "b == 0",
            "d == .",
            "d >= .",
            "d > .a",
            "d < .z",
            "d != 0",
            "d <= 0",
            "l > i",
            "l >= .",
            "f * 3 == _pi",
            "b & d",
            "b | d",
            "!(b == 1) & (d > -1 | l == .b)",
            "i + l",
            "i - d",
            "f * d",
            "i / b",
            "d / 0",
            "b ^ 2",
            "(-2) ^ f",
            "d ^ 0",
            "1 + 2 * 3 - 4 / 5",
            "3 > 2",
            ". == .",
            "f + 1e308 * 10",
            "_n > 2",
            "_N",
            "_rc == 0",
            "missing(d)",
            "d[1]",
            "sc > 1",
            "s == \"a\"",
            "log10(abs(d) + 1)",
            "sign(d)",
            "invlogit(d)",
            "logit(invlogit(d))",
            "normal(d)",
            "invnormal(invlogit(d))",
            "normalden(d)",
            "lnnormalden(d)",
            "lnnormal(d)",
            "asin(clip(d, -1, 1))",
            "acos(clip(d, -1, 1))",
            "atan(d)",
            "sinh(clip(d, -5, 5))",
            "cosh(clip(d, -5, 5))",
            "tanh(d)",
            "asinh(d)",
            "acosh(abs(d) + 1)",
            "atanh(clip(d, -0.9, 0.9))",
            "trunc(d)",
            "clip(d, -1, 1)",
        ] {
            let expr = parse_expr(source).expect(source);
            let bound = eval_numeric_bound(&expr, &session)
                .unwrap_or_else(|| panic!("{source}: expected BoundNumExpr support"));
            let expected = row_by_row(&session, &expr);
            assert_eq!(bound.len(), expected.len(), "{source}");
            for (row, (got, want)) in bound.iter().zip(&expected).enumerate() {
                let same = match (got, want) {
                    (StataNum::Finite(a), StataNum::Finite(b)) => a.to_bits() == b.to_bits(),
                    _ => got == want,
                };
                assert!(
                    same,
                    "{source} row {row}: BoundNumExpr {got:?} vs row {want:?}"
                );
            }
        }
    }

    /// Time-series terms are compiled, not left to the row evaluator, which resolves names and
    /// the layout again for every observation.
    #[test]
    fn time_series_terms_are_compiled() {
        let mut session = mixed_session();
        let sources = [
            "L.d",
            "F2.f",
            "D.l",
            "S3.i",
            "LD2.d",
            "S2S3.f",
            "L.s",
            "d - L.d",
            "L.d < 0 & b == 0",
            "missing(L.d, F.l)",
            "cond(L.d > 0, f, D.f)",
            "d[_n-1] == L.d",
            "f[L.t]",
            "inrange(L.f, 1, 2) | inlist(F.b, 0, .)",
        ];
        let compiles = |session: &StataSession, source: &str| {
            eval_numeric_bound(&parse_expr(source).expect(source), session)
        };
        for source in sources {
            assert!(compiles(&session, source).is_none(), "{source}: no tsset");
        }
        session
            .run_script("gen t = _n + (_n > 6)\ntsset t\n")
            .expect("tsset");
        for source in sources {
            let got = compiles(&session, source)
                .unwrap_or_else(|| panic!("{source}: expected BoundNumExpr support"));
            let want = row_by_row(&session, &parse_expr(source).expect(source));
            assert_eq!(got, want, "{source}");
        }
        session.run_script("sort f d\ngsort -t\n").expect("sort");
        for source in sources {
            assert!(compiles(&session, source).is_none(), "{source}: not sorted");
        }
    }

    #[test]
    fn bound_evaluation_declines_errors_rng_and_string_results() {
        let session = mixed_session();
        for source in [
            "nosuchvar > 1",
            "b + s",
            "runiform()",
            "rnormal()",
            "sum(d)",
            "cond(b, \"a\", \"b\")",
        ] {
            let expr = parse_expr(source).expect(source);
            assert!(
                eval_numeric_bound(&expr, &session).is_none(),
                "{source} must fall back to row-by-row evaluation"
            );
        }
    }

    #[test]
    fn running_sum_bound_compile_and_contiguous_by_groups() {
        let session = mixed_session();
        for (source, want_slots) in [
            ("sum(d)", 1usize),
            ("sum(1)", 1),
            ("sum(d * f) / sum(f)", 2),
            ("sum(sum(d))", 2),
            ("min(sum(d), sum(f)) + max(sum(-d), 0)", 3),
            ("cond(sum(d) > 0, f, 0)", 1),
            ("sum(cond(b, d, 0))", 1),
            ("sum(s == \"a\")", 1),
        ] {
            let expr = parse_expr(source).expect(source);
            let (bound, slots) =
                BoundNumExpr::compile_with_running_sum(&expr, &session, None, true)
                    .unwrap_or_else(|| panic!("{source}: expected BoundNumExpr::RunningSum"));
            assert_eq!(slots, want_slots, "{source} slots");
            assert!(bound.has_running_sum(), "{source} has_running_sum");
        }
        // Short-circuiting / branch-arm / invalid calls must decline compilation.
        for source in [
            "cond(b, sum(d), 0)",
            "missing(sum(d))",
            "inlist(b, sum(d), 1)",
            "sum(s)",
            "sum(d, f)",
        ] {
            let expr = parse_expr(source).expect(source);
            assert!(
                BoundNumExpr::compile_with_running_sum(&expr, &session, None, true).is_none(),
                "{source} must decline BoundNumExpr::RunningSum"
            );
        }
        // Zero-alloc `ByGroupContext::from_contiguous_keys` matches numeric, missing, string, multi-key, and empty datasets.
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            "set obs 7\ngen double g = cond(_n<=2, 1, cond(_n<=4, ., cond(_n<=5, .a, 2)))\n\
             gen str4 k = cond(_n<=2, \"aa\", cond(_n==3, \"\", cond(_n==4, \"\", \"bb\")))\n",
        )
        .unwrap();
        let by_num = ByGroupContext::from_contiguous_keys(&s, &["g".to_string()]).unwrap();
        assert_eq!(by_num.group_count(), 4);
        assert_eq!(by_num.group_bounds(0), Some((0, 2)));
        assert_eq!(by_num.group_bounds(2), Some((2, 4)));
        assert_eq!(by_num.group_bounds(4), Some((4, 5)));
        assert_eq!(by_num.group_bounds(6), Some((5, 7)));
        let by_multi =
            ByGroupContext::from_contiguous_keys(&s, &["g".to_string(), "k".to_string()]).unwrap();
        assert_eq!(by_multi.group_count(), 4);
        let by_empty_keys = ByGroupContext::from_contiguous_keys(&s, &[]).unwrap();
        assert_eq!(by_empty_keys.group_count(), 1);
        assert_eq!(by_empty_keys.group_bounds(3), Some((0, 7)));
        s.run_script("clear\nset obs 0\ngen g = .\n").unwrap();
        let by_zero = ByGroupContext::from_contiguous_keys(&s, &["g".to_string()]).unwrap();
        assert_eq!(by_zero.group_count(), 0);
        assert_eq!(by_zero.group_bounds(0), None);
    }

    #[test]
    fn expr_mentions_ident_sees_every_operand_position() {
        for (source, hit) in [
            ("x > 1", true),
            ("y > 1", false),
            ("!(y & x)", true),
            ("max(y, x)", true),
            ("y[x]", true),
            ("x[1] + y", true),
            ("_b[x]", false),
        ] {
            assert_eq!(
                expr_mentions_ident(&parse_expr(source).expect(source), "x"),
                hit,
                "{source}"
            );
        }
    }
}

#[cfg(test)]
mod coef_reference_tests {
    use super::*;

    fn float(session: &StataSession, source: &str) -> f64 {
        match eval_scalar_expr(session, source).expect(source) {
            StataScalar::Float(v) => v,
            other => panic!("{source}: unexpected {other:?}"),
        }
    }

    fn local_float(session: &StataSession, name: &str) -> f64 {
        let raw = session
            .local_macro(name)
            .unwrap_or_else(|| panic!("local {name}"));
        raw.trim()
            .parse()
            .unwrap_or_else(|_| panic!("local {name} = {raw:?}"))
    }

    fn fitted_session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 30\ngen x = _n\ngen g = 1 + mod(_n, 3)\n\
                 gen y = 2*x + 3*g + mod(_n*7, 5)\nquietly regress y x i.g\n",
            )
            .expect("regress");
        session
    }

    #[test]
    fn text_glued_to_a_value_label_is_refused() {
        // Stata 19.5 makes these missing without a word.
        for glued in [
            "yn[1]", "yn(1)", "yn:yn", "yn.a", "yn#1", "yn'", "\"yn\"", "(yn)",
        ] {
            assert!(parse_expr(&format!("x == \"yes\":{glued}")).is_err());
        }
        for source in ["\"yes\":", ":yn", "x:yn", "\"yes\"x:yn", "(\"yes\"):yn"] {
            assert!(parse_expr(source).is_err(), "{source}");
        }
        assert!(parse_expr("x==\"yes\" : yn&y").is_ok());
    }

    #[test]
    fn coefficient_references_tokenize_as_single_operands() {
        for (source, reference) in [
            ("_b[x]", "_b[x]"),
            ("_se[_cons]", "_se[_cons]"),
            ("_b[1.g]", "_b[1.g]"),
            ("_b[L.x]", "_b[L.x]"),
            ("_b[eq1:x]", "_b[eq1:x]"),
            ("_coef[2.g#c.x]", "_coef[2.g#c.x]"),
            ("[eq1]_b[x]", "[eq1]_b[x]"),
            ("[#2]_se[x]", "[#2]_se[x]"),
        ] {
            assert_eq!(
                parse_expr(source).unwrap(),
                Expr::Coef(reference.to_string()),
                "{source}"
            );
        }
        // A subscript after an operand is still a subscript.
        assert!(matches!(
            parse_expr("x[2]").unwrap(),
            Expr::Subscript { .. }
        ));
        assert!(matches!(
            parse_expr("2*_b[x] + _b[_cons]").unwrap(),
            Expr::Binary { .. }
        ));
    }

    #[test]
    fn matrix_elements_are_read_as_one_operand() {
        let mut session = fitted_session();
        session
            .run_script("matrix M = (4.5, 1 \\ 3, 4)\nscalar sc = 2\nscalar x = 7\n")
            .expect("matrix");
        for (source, value) in [
            ("M[2,1]", 3.0),
            ("sc[] + 1", 3.0),
            ("M[sc[],1] + x[ ]", 10.0),
            ("(M [2,1]) + 1", 4.0),
            ("(M [M[1,2],1])", 4.5),
        ] {
            assert_eq!(float(&session, source), value, "{source}");
        }
        assert_eq!(
            float(&session, "(e(b) [1,1])"),
            float(&session, "el(e(b),1,1)")
        );
        let code = |source: &str| eval_scalar_expr(&session, source).unwrap_err().rc();
        for (source, rc) in [
            ("e(b) [1,1]", 109),
            ("1 + e(b) [1,1]", 509),
            ("(NOPE [1,1])", 111),
            ("e(nope)[1,1]", 198),
            ("return(b)[1,1]", 198),
            ("ROWSOF(M)", 133),
        ] {
            assert_eq!(code(source), rc, "{source}");
        }
        // The value changes with the matrix, so that the statement cache must not keep it: it
        // keeps calls whose arguments are all literals.
        let Expr::Call { args, .. } = parse_expr("(M [1,1])").unwrap() else {
            panic!("no element");
        };
        assert!(matches!(&args[0], Expr::Coef(name) if name == "M"));
    }

    #[test]
    fn coefficient_references_agree_across_expression_contexts() {
        let mut session = fitted_session();
        let b = float(&session, "_b[x]");
        let se_cons = float(&session, "_se[_cons]");
        assert!(b > 1.5 && b < 2.5, "_b[x] = {b}");
        assert!(se_cons > 0.0);
        assert_eq!(float(&session, "_coef[x]"), b);
        assert_eq!(float(&session, "[#1]_b[x]"), b);
        assert_eq!(float(&session, "_b[1.g]"), 0.0, "base level");
        assert_eq!(float(&session, "_b[1b.g]"), 0.0, "base marker");
        assert!(float(&session, "_b[3.g]") != 0.0);
        assert_eq!(float(&session, "-_b[x]"), -b);

        session
            .run_script(
                "local b = `=_b[x]'\nlocal se `=_se[_cons]'\nlocal b3 = `=_b[3.g]'\n\
                 scalar t = _b[x] / _se[x]\nlocal fired 0\nif _b[x] > 0 {\nlocal fired 1\n}\n\
                 local n 0\nwhile _b[x] > `n' {\nlocal n = `n' + 1\n}\n\
                 generate double xb = _b[x]*x + _b[_cons]\n",
            )
            .expect("contexts");
        assert!((local_float(&session, "b") - b).abs() < 1e-6 * b.abs());
        assert!((local_float(&session, "se") - se_cons).abs() < 1e-6 * se_cons);
        assert!((local_float(&session, "b3") - float(&session, "_b[3.g]")).abs() < 1e-6);
        assert_eq!(session.local_macro("fired"), Some("1"));
        assert_eq!(local_float(&session, "n"), b.ceil());
        let t = float(&session, "scalar(t)");
        assert_eq!(t, b / float(&session, "_se[x]"));
        assert_eq!(
            float(&session, "xb[2]"),
            b * 2.0 + float(&session, "_b[_cons]")
        );
    }

    #[test]
    fn coefficient_reference_errors_match_stata_codes() {
        let session = fitted_session();
        assert_eq!(
            eval_scalar_expr(&session, "_b[nosuch]").unwrap_err().rc(),
            111
        );
        let mut session = session;
        session
            .run_script("display `=_se[nosuch]'\n")
            .expect("a failing inline expression expands to nothing");
        session
            .run_script("ereturn clear\n")
            .expect("ereturn clear");
        assert_eq!(eval_scalar_expr(&session, "_b[x]").unwrap_err().rc(), 111);
        let equation = eval_scalar_expr(&session, "[y]_b[x]").unwrap_err();
        assert_eq!(equation.rc(), 303);
    }

    #[test]
    fn inline_expressions_resolve_matrix_functions_and_subscripts() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "matrix A = (1, 2 \\ 3, 4)\nlocal e = `=el(A, 2, 1)'\nlocal r `=rowsof(A)'\n\
                 local a12 `=A[1,2]'\nlocal tr `=trace(A) + 1'\n",
            )
            .expect("matrix inline");
        assert_eq!(session.local_macro("e"), Some("3"));
        assert_eq!(session.local_macro("r"), Some("2"));
        assert_eq!(session.local_macro("a12"), Some("2"));
        assert_eq!(session.local_macro("tr"), Some("6"));
    }

    #[test]
    fn aie279_m6_flat_bound_expr_bit_exact_parity() {
        let mut session = fitted_session();
        session
            .run_script(
                "clear\nset obs 10\n\
                 gen byte b = _n - 3\nreplace b = . in 4\nreplace b = .a in 5\nreplace b = .z in 6\n\
                 gen int ii = _n * 100\nreplace ii = .b in 7\n\
                 gen long ll = _n * 100000\nreplace ll = .c in 8\n\
                 gen float ff = (_n - 5.5) * 0.5\nreplace ff = .d in 9\n\
                 gen double dd = (_n - 4) * 1.25\nreplace dd = . in 2\nreplace dd = .a in 3\nreplace dd = .z in 10\n\
                 gen str8 ss = cond(mod(_n, 2) == 0, \"even\", \"\")\n\
                 gen str8 ns = string(_n * 2)\nreplace ns = \"bad\" in 5\n\
                 gen byte grp = cond(_n <= 4, 1, cond(_n <= 7, 2, 3))\n\
                 reg dd b\n",
            )
            .expect("setup dataset");

        // Inject raw IEEE `-0.0` cells into `dd` and `ff` (as can arrive from `.dta` loads) to
        // verify canonical `+0.0` parity across direct, prepared, block, and sparse-row paths.
        {
            let dd_idx = session.dataset().variable_index("dd").expect("dd");
            let ff_idx = session.dataset().variable_index("ff").expect("ff");
            session
                .dataset_mut()
                .mutate_column_in_place(dd_idx, |col| {
                    if let ColumnData::Double(v) = col {
                        v.as_mut_slice()[0] = PackedDouble::from_raw(-0.0_f64);
                    }
                    Ok(())
                })
                .expect("neg zero dd");
            session
                .dataset_mut()
                .mutate_column_in_place(ff_idx, |col| {
                    if let ColumnData::Float(v) = col {
                        v.as_mut_slice()[0] = crate::dataset::PackedFloat::from_raw(-0.0_f32);
                    }
                    Ok(())
                })
                .expect("neg zero ff");
        }

        let cases = [
            // FastKernel single-op and leaf shapes:
            "dd + 2.5",
            "10 - dd",
            "b + ff",
            "dd == .a",
            "missing(dd)",
            "!missing(dd)",
            "-dd",
            "+dd",
            "!b",
            "abs(dd)",
            "dd[_n-1]",
            "b[_n+1]",
            "dd[_n]",
            "ss == \"even\"",
            "ss != \"even\"",
            "missing(ss)",
            "!missing(ss)",
            "_n == 1",
            "_n == _N",
            "_n",
            "_N",
            // Straight-line multi-op & multi-arg missing shapes:
            "b + ii - ll * ff / (dd + 1)",
            "(dd == .a) + 2*(dd < .z) + 4*(dd <= .a) + 8*(dd > 0) + 16*(dd >= .) + 32*(dd != .)",
            "(b & dd) + 2*(b | dd) + 4*(!b) + 8*(-dd) + 16*(+dd)",
            "dd ^ 2 + b ^ 0.5",
            "trunc(dd) + int(dd) + floor(ff) + ceil(ff) + abs(dd) + sign(b) + round(ff) + round(dd, 0.5)",
            "mod(ll, 3) + clip(dd, -1, 2) + min(b, dd, ff) + max(b, ii, dd)",
            "missing(b, ss, dd) + 2*missing(b, dd, ff)",
            "dd[_n-1] + b[_n+1] + _n / _N + _b[b] * b + _b[_cons] + _se[b]",
            // Branchy Cond / InList / InRange shapes:
            "cond(b > 0, dd * 2, ff - 1) + cond(dd, 10, 20, 30)",
            "inlist(dd, .a, 0, 1.25, .z) + 2*inrange(dd, -2, 3) + 4*inrange(dd, ., 2)",
            "missing(b) + 2*missing(b, ss, dd) + 4*(ss == \"even\") + 8*(ss != \"even\") + real(ns)",
        ];

        let by_ctx =
            ByGroupContext::from_contiguous_keys(&session, &["grp".to_string()]).expect("by ctx");
        let odd_rows: Vec<usize> = (0..session.dataset().n_obs())
            .filter(|r| r % 2 == 1)
            .collect();
        for use_by in [false, true] {
            let ctx = BoundEvalCtx {
                cols: ColumnView::All(session.dataset().variables()),
                n_obs: session.dataset().n_obs(),
                by_ctx: use_by.then_some(&by_ctx),
                e_sample: session.dataset().live_sample(),
            };
            for src in cases {
                let ast = parse_expr(src).expect(src);
                let tree = BoundNumExpr::compile_inner(&ast, &session, None, false, None)
                    .unwrap_or_else(|| panic!("tree compile failed for {src}"));
                let flat = BoundNumExpr::compile(&ast, &session, None, false)
                    .unwrap_or_else(|| panic!("flat compile failed for {src}"));
                let BoundNumExpr::Flat(steps) = &flat else {
                    panic!("expected Flat lowering for {src}");
                };
                let prep = flat.prepare_cols(&ctx);
                let mut block_out = vec![0.0f64; ctx.n_obs];
                flat.eval_block_packed_prepared(&prep, &ctx, 0, &mut block_out);
                let mut rows_out = vec![0.0f64; odd_rows.len()];
                flat.eval_rows_packed_prepared(&prep, &ctx, &odd_rows, &mut rows_out);
                for (row, &got_block) in block_out.iter().enumerate() {
                    let ref_tree = tree.eval_inner(&ctx, None, None, row);
                    let got_direct = flat.eval_pure(&ctx, row);
                    let got_prep = PackedDouble::from_raw(steps.eval_prepared(&prep, &ctx, row))
                        .to_stata_num();
                    assert_eq!(
                        got_direct.to_packed_double().to_bits(),
                        ref_tree.to_packed_double().to_bits(),
                        "direct vs tree mismatch (use_by={use_by}) on {src} row {row}: got={got_direct:?} ref={ref_tree:?}"
                    );
                    assert_eq!(
                        got_prep.to_packed_double().to_bits(),
                        ref_tree.to_packed_double().to_bits(),
                        "prepared vs tree mismatch (use_by={use_by}) on {src} row {row}"
                    );
                    assert_eq!(
                        got_block.to_bits(),
                        ref_tree.to_packed_double().to_bits(),
                        "block vs tree mismatch (use_by={use_by}) on {src} row {row}"
                    );
                    if !use_by {
                        let ref_eval = eval_expr(&ast, &session, Some(row))
                            .expect(src)
                            .as_num()
                            .expect(src);
                        assert_eq!(
                            got_direct.to_packed_double().to_bits(),
                            ref_eval.to_packed_double().to_bits(),
                            "flat vs eval_expr mismatch on {src} row {row}: got={got_direct:?} eval={ref_eval:?}"
                        );
                    }
                }
                for (i, &row) in odd_rows.iter().enumerate() {
                    let ref_tree = tree.eval_inner(&ctx, None, None, row);
                    assert_eq!(
                        rows_out[i].to_bits(),
                        ref_tree.to_packed_double().to_bits(),
                        "rows vs tree mismatch (use_by={use_by}) on {src} row {row}"
                    );
                }
            }
        }
    }

    #[test]
    fn aie279_m8_flat_running_sum_bit_exact_parity() {
        let mut session = StataSession::new(".");
        session
            .run_script(
                "set obs 16\n\
                 gen int grp = floor((_n - 1) / 4) + 1\n\
                 gen double a = _n * 1.5 - 4\n\
                 replace a = . in 3\n\
                 replace a = .a in 10\n\
                 gen double b = mod(_n, 5) + 1\n\
                 replace b = . in 7\n",
            )
            .expect("setup");

        let exprs = [
            "sum(a)",
            "sum(a) / sum(b)",
            "sum(a + sum(b)) - b",
            "cond(sum(a) > 0, a, -b, 99)",
        ];
        let subset = [0usize, 2, 3, 4, 6, 7, 9, 10, 12, 15];

        let by_ctx =
            ByGroupContext::from_contiguous_keys(&session, &["grp".to_string()]).expect("by ctx");
        for use_by in [false, true] {
            let ctx = BoundEvalCtx {
                cols: ColumnView::All(session.dataset().variables()),
                n_obs: session.dataset().n_obs(),
                by_ctx: use_by.then_some(&by_ctx),
                e_sample: session.dataset().live_sample(),
            };
            for src in exprs {
                let ast = parse_expr(src).expect(src);
                let mut tree_slots = 0usize;
                let tree =
                    BoundNumExpr::compile_inner(&ast, &session, None, false, Some(&mut tree_slots))
                        .expect(src);
                let (flat, flat_slots) =
                    BoundNumExpr::compile_with_running_sum(&ast, &session, None, false).expect(src);
                assert_eq!(tree_slots, flat_slots, "{src}");
                assert!(matches!(flat, BoundNumExpr::Flat(_)), "{src}");
                assert!(flat.has_running_sum(), "{src}");

                let prep = flat.prepare_cols(&ctx);
                let mut block_sums = vec![RunningSumState::default(); flat_slots];
                let mut block_out = [0.0f64; 16];
                flat.eval_block_packed_with_sums(
                    &prep,
                    &ctx,
                    Some(&mut block_sums),
                    0,
                    &mut block_out,
                );
                let mut tree_sums = vec![RunningSumState::default(); tree_slots];
                let mut direct_sums = vec![RunningSumState::default(); flat_slots];
                for (row, &got_blk) in block_out.iter().enumerate() {
                    let ref_v = tree.eval_inner(&ctx, None, Some(&mut tree_sums), row);
                    let got_dir = flat.eval_with_state(&ctx, None, Some(&mut direct_sums), row);
                    assert_eq!(
                        got_blk.to_bits(),
                        ref_v.to_packed_double().to_bits(),
                        "block vs tree (use_by={use_by}) on {src} row {row}"
                    );
                    assert_eq!(
                        got_dir.to_packed_double().to_bits(),
                        ref_v.to_packed_double().to_bits(),
                        "direct vs tree (use_by={use_by}) on {src} row {row}"
                    );
                }

                let mut sub_flat_sums = vec![RunningSumState::default(); flat_slots];
                let mut sub_tree_sums = vec![RunningSumState::default(); tree_slots];
                let mut sub_out = vec![0.0f64; subset.len()];
                flat.eval_rows_packed_with_sums(
                    &prep,
                    &ctx,
                    Some(&mut sub_flat_sums),
                    &subset,
                    &mut sub_out,
                );
                for (i, &row) in subset.iter().enumerate() {
                    let ref_v = tree.eval_inner(&ctx, None, Some(&mut sub_tree_sums), row);
                    assert_eq!(
                        sub_out[i].to_bits(),
                        ref_v.to_packed_double().to_bits(),
                        "rows vs tree (use_by={use_by}) on {src} row {row}"
                    );
                }
            }
        }
    }
}

/// A variate drawn from the session generator, failing closed (instead of drawing a different
/// stream) when the selected generator state is one Rustata cannot reproduce bit-exactly
/// (`set rngstream`): such a draw is NaN.
pub(crate) fn checked_draw(value: f64) -> Result<f64, SessionError> {
    if value.is_nan() {
        return Err(SessionError::not_implemented(
            rustata_mata::stdlib::random::NO_DRAWS,
        ));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryOp, MAX_STATA_DOUBLE, PACKED_MISSING_DOT, PackedDouble, UnaryMathFn,
        eval_binary_block, eval_binary_block_const_rhs, numeric_binary,
    };

    #[test]
    fn functions_of_a_block_have_the_bits_of_single_values() {
        let special = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            700.0,
            709.9,
            -746.0,
            -37.519_379_347_120_46,
            -37.6,
            1e300,
            -1e300,
            5e-324,
            MAX_STATA_DOUBLE,
            -MAX_STATA_DOUBLE,
            PACKED_MISSING_DOT,
            PACKED_MISSING_DOT.next_up(),
        ];
        let ordinary = (0..500).map(|i| (f64::from(i) * 0.7).sin() * 30.0);
        let given: Vec<f64> = special.into_iter().chain(ordinary).collect();
        use UnaryMathFn::{
            Abs, Ceil, Exp, Floor, Int, InvLogit, Ln, Log10, Normal, Round1, Sign, Sqrt, Trunc,
        };
        for function in [
            Abs, Ceil, Exp, Floor, Int, InvLogit, Ln, Log10, Normal, Round1, Sign, Sqrt, Trunc,
        ] {
            let mut block = given.clone();
            function.eval_block(&mut block);
            for (&v, y) in given.iter().zip(block) {
                let one = function.eval_packed(v);
                assert_eq!(y.to_bits(), one.to_bits(), "of {v:e}: {y:e}, not {one:e}");
            }
        }
    }

    /// An operator with a number on the right gives the bits of the same operator with a block that holds only this
    /// number, and of single values.
    #[test]
    fn a_number_on_the_right_is_like_a_block_of_it() {
        let numbers = [
            0.0,
            1.0,
            -1.0,
            2.0,
            3.0,
            -2.0,
            7.0,
            63.0,
            -64.0,
            65.0,
            0.5,
            -0.5,
            1e-300,
            1e300,
            MAX_STATA_DOUBLE,
            PACKED_MISSING_DOT,
            // `.a` and `.z`
            f64::from_bits(PACKED_MISSING_DOT.to_bits() + (1 << 40)),
            f64::from_bits(PACKED_MISSING_DOT.to_bits() + (26 << 40)),
        ];
        let ordinary = (0..150).map(|i| (f64::from(i) * 0.7).sin() * 30.0);
        let given: Vec<f64> = (numbers.into_iter())
            .chain([5e-324, -MAX_STATA_DOUBLE])
            .chain(ordinary)
            .collect();
        use BinaryOp::{Add, And, Div, Eq, Ge, Gt, Le, Lt, Mul, Ne, Or, Pow, Sub};
        for op in [Add, And, Div, Eq, Ge, Gt, Le, Lt, Mul, Ne, Or, Pow, Sub] {
            for number in numbers {
                let (mut short, mut long) = (given.clone(), given.clone());
                eval_binary_block_const_rhs(op, &mut short, number);
                eval_binary_block(op, &mut long, &vec![number; given.len()]);
                for ((&v, short), long) in given.iter().zip(short).zip(long) {
                    let what = format!("{op:?} of {v:e} and {number:e}: {short:e}, {long:e}");
                    assert_eq!(short.to_bits(), long.to_bits(), "{what}");
                    let [a, b] = [v, number].map(|x| PackedDouble::from_raw(x).to_stata_num());
                    let one = numeric_binary(op, a, b).to_packed_double().raw();
                    assert_eq!(short.to_bits(), one.to_bits(), "{what}, alone {one:e}");
                }
            }
        }
    }
}
