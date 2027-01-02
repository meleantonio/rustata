//! What a compiled expression calls for a function of numbers that the row evaluator looks up by
//! name in every row: the functions that Mata has too (`tden()`, `ln1m()`), the random numbers of
//! a distribution (`rpoisson()`), the elements of a matrix, and the functions of dates with a text.

use std::convert::Infallible;
use std::sync::Arc;

use rustata_mata::MataReal;
use rustata_mata::stdlib::{Numeric, count, elementary, numeric_function, random};

use super::*;
use crate::runtime::rng::StataRng;
use crate::session::MatrixCell;

// ===========================================================================
// Functions that Mata has too
// ===========================================================================

#[derive(Debug, Clone, Copy)]
enum OfReals {
    One(fn(f64) -> f64),
    Two(fn(f64, f64) -> f64),
    Three(fn(f64, f64, f64) -> f64),
    Four(fn(f64, f64, f64, f64) -> f64),
}

/// A function of one to four reals that Mata has too, such as `binomial()`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SharedFn {
    value: OfReals,
    /// What is done to the numbers first. NaN stands for a missing one.
    prepare: Option<fn(&mut [f64; 4])>,
}

impl SharedFn {
    /// `name()` of `args` numbers. The case of the letters matters.
    pub(crate) fn named(name: &str, args: usize) -> Option<Self> {
        // Only Mata knows these two.
        if matches!(name, "gamma" | "factorial") {
            return None;
        }
        let value = match numeric_function(name, args)? {
            // Mata uses another formula.
            Numeric::One(_) if name == "invcloglog" => OfReals::One(|x| {
                if x > 709.0 {
                    f64::NAN
                } else {
                    1.0 - elementary::exp(-elementary::exp(x))
                }
            }),
            Numeric::One(f) => OfReals::One(f),
            Numeric::Two(f) => OfReals::Two(f),
            Numeric::Three(f) => OfReals::Three(f),
            Numeric::Four(f) => OfReals::Four(f),
        };
        // Three functions give other results in Mata, and four take missing degrees of freedom as
        // infinite ones.
        let prepare: Option<fn(&mut [f64; 4])> = match name {
            "tukeyprob" | "invtukeyprob" | "dunnettprob" | "invdunnettprob" => Some(|x| {
                if x[1].is_nan() {
                    x[1] = f64::INFINITY;
                }
            }),
            "binomial" | "binomialtail" => Some(|x| {
                x[0] = x[0].floor();
                x[1] = x[1].floor();
            }),
            "lnfactorial" => Some(|x| x[0] = count(x[0], x[0]).unwrap_or(f64::NAN)),
            _ => None,
        };
        Some(Self { value, prepare })
    }

    /// The value for the first numbers of `x`; the others are zero. NaN stands for missing.
    #[inline]
    pub(crate) fn of(self, mut x: [f64; 4]) -> f64 {
        if let Some(prepare) = self.prepare {
            prepare(&mut x);
        }
        if x.iter().any(|x| x.is_nan()) {
            return f64::NAN;
        }
        let [a, b, c, d] = x;
        match self.value {
            OfReals::One(f) => f(a),
            OfReals::Two(f) => f(a, b),
            OfReals::Three(f) => f(a, b, c),
            OfReals::Four(f) => f(a, b, c, d),
        }
    }

    /// The value for packed numbers.
    pub(super) fn of_packed(self, args: &[f64]) -> f64 {
        let mut x = [0.0; 4];
        for (x, &arg) in x.iter_mut().zip(args) {
            *x = or_nan(arg);
        }
        pack_f64(self.of(x))
    }

    /// As [`AnyNumFn::of_block`].
    pub(super) fn of_block(self, args: &mut [[f64; FLAT_BLOCK_LEN]], len: usize) {
        if let (OfReals::One(f), None, [numbers]) = (self.value, self.prepare, &mut *args) {
            for x in &mut numbers[..len] {
                *x = if *x > MAX_STATA_DOUBLE {
                    PACKED_MISSING_DOT
                } else {
                    pack_f64(f(*x))
                };
            }
            return;
        }
        let mut x = [0.0; 4];
        for i in 0..len {
            for (x, arg) in x.iter_mut().zip(&*args) {
                *x = or_nan(arg[i]);
            }
            args[0][i] = pack_f64(self.of(x));
        }
    }
}

/// A packed number, NaN for a missing one.
#[inline(always)]
fn or_nan(packed: f64) -> f64 {
    if packed > MAX_STATA_DOUBLE {
        f64::NAN
    } else {
        packed
    }
}

// ===========================================================================
// The normal density
// ===========================================================================

/// What `exp()` is taken of for the density at `z`.
#[inline(always)]
pub(super) fn density_exponent(z: f64) -> f64 {
    -0.5 * z * z
}

/// `normalden(z, s)`, `normalden(x, m, s)`, and both as logarithms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Density {
    pub(crate) log: bool,
    pub(crate) args: usize,
    /// Below version 13 the first of two numbers was not divided by the second one.
    pub(crate) undivided: bool,
}

impl Density {
    /// The place on the standard normal curve and the standard deviation. No place (NaN) where the
    /// result is missing.
    #[inline(always)]
    fn place(self, [x, m, s]: [f64; 3]) -> (f64, f64) {
        let is_missing = |x: f64| x > MAX_STATA_DOUBLE;
        if is_missing(s) || s <= 0.0 {
            return (f64::NAN, 1.0);
        }
        if self.args == 3 {
            let known = !is_missing(x) && !is_missing(m);
            return (if known { (x - m) / s } else { f64::NAN }, s);
        }
        // Black-box Stata: the density is 0 where `z` is missing, its logarithm is missing.
        let z = match is_missing(x) {
            true if self.log => f64::NAN,
            true => f64::INFINITY,
            false => x,
        };
        (if self.undivided { z } else { z / s }, s)
    }

    #[inline(always)]
    fn numbers(self, arg: impl Fn(usize) -> f64) -> [f64; 3] {
        match self.args {
            3 => [arg(0), arg(1), arg(2)],
            _ => [arg(0), 0.0, arg(1)],
        }
    }

    /// The value for two or three packed numbers.
    pub(super) fn of_packed(self, args: &[f64]) -> f64 {
        let (z, s) = self.place(self.numbers(|i| args[i]));
        self.value(
            z,
            s,
            if self.log {
                s.ln()
            } else {
                elementary::exp(density_exponent(z))
            },
        )
    }

    /// `y` is `ln(s)`, or for the density `exp()` of its exponent.
    #[inline(always)]
    fn value(self, z: f64, s: f64, y: f64) -> f64 {
        let value = if self.log {
            elementary::ln_normal_den(z) - y
        } else {
            y / elementary::ROOT_TAU / s
        };
        if z.is_nan() {
            PACKED_MISSING_DOT
        } else {
            pack_f64(value)
        }
    }

    /// As [`AnyNumFn::of_block`]. `exp()` and `ln()` of a block have the same bits.
    pub(super) fn of_block(self, args: &mut [[f64; FLAT_BLOCK_LEN]], len: usize) {
        let mut y = [0.0; FLAT_BLOCK_LEN];
        let (mut z, mut s) = (y, y);
        for i in 0..len {
            (z[i], s[i]) = self.place(self.numbers(|a| args[a][i]));
            y[i] = match z[i] {
                _ if self.log => s[i],
                z if z.is_nan() => 0.0,
                z => density_exponent(z),
            };
        }
        if self.log {
            vmath::ln(&mut y[..len]);
        } else {
            elementary::exps(&mut y[..len]);
        }
        for i in 0..len {
            args[0][i] = self.value(z[i], s[i], y[i]);
        }
    }
}

// ===========================================================================
// Elements of a matrix
// ===========================================================================

/// The part of a matrix that `el(M, exp, exp)` can reach, copied when the expression was compiled.
#[derive(Debug)]
pub(crate) struct Elements {
    /// The number of columns, or 1 if only one subscript depends on the row.
    cols: usize,
    /// Row by row.
    packed: Vec<f64>,
}

/// So many elements are always copied. Of a larger matrix, only as many as there are observations:
/// the copy must not take more time and memory than the statement itself.
const FREE_COPY: usize = 4096;

impl Elements {
    /// The element for one or two packed subscripts. It is missing outside of the matrix.
    pub(super) fn at(&self, subscripts: &[f64]) -> f64 {
        let rows = self.packed.len() / self.cols;
        let at = match *subscripts {
            [x] => place(x, rows),
            [row, col] => place(row, rows)
                .zip(place(col, self.cols))
                .map(|(r, c)| r * self.cols + c),
            _ => None,
        };
        at.map_or(PACKED_MISSING_DOT, |at| self.packed[at])
    }
}

/// The place, from 0, of the subscript `x` if there are `most` of them. Stata cuts a fraction off.
fn place(x: f64, most: usize) -> Option<usize> {
    (x >= 1.0 && x < most as f64 + 1.0).then(|| x as usize - 1)
}

/// A subscript: the same for all rows, or not.
enum Subscript {
    Fixed(f64),
    Varies(BoundNumExpr),
}

/// `el(matrix, row, col)` where at least one of the subscripts depends on the row. A statement makes
/// it of `M[row, col]`, too. The row evaluator does everything unusual: another matrix in every row,
/// texts or missing values as subscripts, and whatever is an error.
pub(super) fn compile_element(
    args: &[Expr],
    session: &StataSession,
    forbid_subscript_col: Option<usize>,
    allow_rng: bool,
) -> Option<BoundNumExpr> {
    let [matrix, row, col] = args else {
        return None;
    };
    let matrix = crate::runtime::expr_ext::constant_matrix_arg(session, matrix)?;
    let subscript = |exp| {
        let exp = BoundNumExpr::compile_inner(exp, session, forbid_subscript_col, allow_rng, None)?;
        match exp {
            BoundNumExpr::Const(StataNum::Finite(v)) => Some(Subscript::Fixed(v)),
            BoundNumExpr::Const(_) => None,
            varies => Some(Subscript::Varies(varies)),
        }
    };
    let (rows, cols) = (matrix.rows, matrix.cols);
    let (picked, subscripts): (Vec<usize>, Vec<BoundNumExpr>) =
        match (subscript(row)?, subscript(col)?) {
            (Subscript::Fixed(_), Subscript::Fixed(_)) => return None,
            (Subscript::Fixed(row), Subscript::Varies(col)) => {
                let row = place(row, rows)?;
                ((row * cols..(row + 1) * cols).collect(), vec![col])
            }
            (Subscript::Varies(row), Subscript::Fixed(col)) => {
                let col = place(col, cols)?;
                ((0..rows).map(|row| row * cols + col).collect(), vec![row])
            }
            (Subscript::Varies(row), Subscript::Varies(col)) => {
                if rows * cols > FREE_COPY.max(session.dataset().n_obs()) {
                    return None;
                }
                ((0..rows * cols).collect(), vec![row, col])
            }
        };
    let packed = picked.into_iter().map(|at| match *matrix.values.get(at)? {
        MatrixCell::Finite(v) => (pack_f64(v).to_bits() == v.to_bits()).then_some(v),
        MatrixCell::Missing(code) => Some(StataNum::Missing(code).to_packed_double().raw()),
    });
    let elements = Elements {
        cols: if subscripts.len() == 2 { cols } else { 1 },
        packed: packed.collect::<Option<_>>()?,
    };
    if elements.packed.is_empty() {
        return None;
    }
    let element = AnyNumFn::Element(Arc::new(elements));
    Some(BoundNumExpr::NumFn(element, subscripts))
}

// ===========================================================================
// Functions of dates with a text
// ===========================================================================

/// The most texts that a function of dates takes here.
const MAX_TEXTS: usize = 2;

/// A function of dates and the texts it gets in every row, such as `"month"`.
#[derive(Debug)]
pub(crate) struct WithTexts {
    value: NumFn,
    texts: Vec<Vec<u8>>,
}

impl WithTexts {
    /// The value for packed numbers.
    pub(super) fn of_packed(&self, args: &[f64]) -> f64 {
        if args.iter().any(|&x| x > MAX_STATA_DOUBLE) {
            return PACKED_MISSING_DOT;
        }
        let mut texts: [&[u8]; MAX_TEXTS] = [&[]; MAX_TEXTS];
        for (text, given) in texts.iter_mut().zip(&self.texts) {
            *text = given;
        }
        let value = (self.value)(args, &texts[..self.texts.len()]);
        value.map_or(PACKED_MISSING_DOT, pack_f64)
    }
}

/// `datepart(d, "month")` and the like, if every text is a literal.
pub(super) fn compile_with_texts(
    name: &str,
    args: &[Expr],
    session: &StataSession,
    forbid_subscript_col: Option<usize>,
) -> Option<BoundNumExpr> {
    let f = MataReal::date_function(name)?;
    let texts = args.len().checked_sub(f.numbers)?;
    if texts > MAX_TEXTS || !(f.texts.0..=f.texts.1).contains(&texts) {
        return None;
    }
    let (numbers, texts) = args.split_at(f.numbers);
    let bytes = |text: &str| crate::byte_text::text_to_bytes(text).into_owned();
    let number = |(i, arg): (usize, &Expr)| match arg {
        Expr::Str(day) if f.weekday && i + 1 == f.numbers => {
            let day = MataReal::weekday(&bytes(day));
            let day = day.map_or(StataNum::Missing(StataMissing::Dot), StataNum::from_f64);
            Some(BoundNumExpr::Const(day))
        }
        arg => BoundNumExpr::compile_inner(arg, session, forbid_subscript_col, false, None),
    };
    let numbers = numbers
        .iter()
        .enumerate()
        .map(number)
        .collect::<Option<_>>()?;
    let text = |arg: &Expr| match arg {
        Expr::Str(text) => Some(bytes(text)),
        _ => None,
    };
    let texts = texts.iter().map(text).collect::<Option<_>>()?;
    let function = WithTexts {
        value: f.value,
        texts,
    };
    let function = AnyNumFn::WithTexts(Arc::new(function));
    Some(BoundNumExpr::NumFn(function, numbers))
}

// ===========================================================================
// Random numbers
// ===========================================================================

impl random::Source for StataRng {
    type Error = Infallible;

    fn uniform(&mut self) -> Result<f64, Infallible> {
        Ok(Self::uniform(self))
    }

    fn normal(&mut self) -> Result<f64, Infallible> {
        Ok(Self::normal(self))
    }
}

/// A function that draws random numbers.
#[derive(Debug, Clone)]
pub(crate) enum RandomFn {
    /// `runiform([a, b])` and `rnormal([m[, s]])`, see [`BoundNumExpr::Runiform2`].
    Uniform,
    Normal,
    /// `runiformint(a, b)`.
    Integer,
    /// A function of [`random::fill`].
    Of(String),
}

impl RandomFn {
    /// A draw for packed parameters.
    fn draw(&self, parameters: &[f64], rng: &mut StataRng) -> f64 {
        let is_missing = parameters.iter().any(|&x| x > MAX_STATA_DOUBLE);
        match (self, parameters) {
            (Self::Of(_), _) => {
                let mut drawn = [0.0];
                self.fill(parameters, rng, &mut drawn);
                drawn[0]
            }
            _ if is_missing => PACKED_MISSING_DOT,
            (Self::Uniform, []) => pack_f64(rng.uniform()),
            (Self::Normal, []) => pack_f64(rng.normal()),
            (Self::Uniform, &[a, b]) if a < b => pack_f64(a + (b - a) * rng.uniform()),
            (Self::Normal, &[m]) => pack_f64(m + rng.normal()),
            (Self::Normal, &[m, 0.0]) => pack_f64(m),
            (Self::Normal, &[m, s]) if s > 0.0 => pack_f64(m + s * rng.normal()),
            (Self::Integer, &[a, b]) => {
                let raw = || rng.raw_u64().ok_or(());
                let drawn = crate::expr::runiformint(a, b, raw);
                drawn.ok().flatten().map_or(PACKED_MISSING_DOT, pack_f64)
            }
            _ => PACKED_MISSING_DOT,
        }
    }

    /// Fills `out` with draws for the same packed parameters, in the order of the rows.
    fn fill(&self, parameters: &[f64], rng: &mut StataRng, out: &mut [f64]) {
        let Self::Of(name) = self else {
            for x in out {
                *x = self.draw(parameters, rng);
            }
            return;
        };
        let mut x = [0.0; 3];
        for (x, &parameter) in x.iter_mut().zip(parameters) {
            *x = or_nan(parameter);
        }
        let known = &x[..parameters.len()];
        // Two functions look at the numbers beside theirs.
        let at_once = match out.len() {
            several @ 2.. if random::draws_one_by_one(name, known) => several,
            _ => 1,
        };
        for out in out.chunks_mut(at_once) {
            rng.fill_variates(name, known, out);
        }
        for x in out {
            *x = pack_f64(*x);
        }
    }

    /// The value of `self` of `args` in `row`.
    pub(super) fn eval(
        &self,
        args: &[BoundNumExpr],
        ctx: &BoundEvalCtx<'_>,
        rng: &mut StataRng,
        row: usize,
    ) -> f64 {
        let mut x = [0.0; MAX_FN_ARGS];
        // The last argument first, as in `eval_function`.
        for (i, arg) in args.iter().enumerate().rev() {
            let value = arg.eval_inner(ctx, Some(rng), None, row);
            x[i] = value.to_packed_double().raw();
        }
        self.draw(&x[..args.len()], rng)
    }
}

/// Whether `expr` calls a function that draws random numbers.
pub(crate) fn draws(expr: &Expr) -> bool {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Ident(_) | Expr::TsVar { .. } | Expr::Coef(_) => false,
        Expr::Subscript { index: e, .. } | Expr::Unary { expr: e, .. } => draws(e),
        Expr::Binary { left, right, .. } => draws(left) || draws(right),
        Expr::Call { name, args } => {
            crate::expr::is_random_function(name) || args.iter().any(draws)
        }
    }
}

/// `name()` if it draws random numbers itself, or if one of its arguments does and `name()` does not
/// evaluate all of them in the form without draws. `None` for every other function, and `Some(None)`
/// if the row evaluator has to do it.
pub(super) fn compile_draws(
    name: &str,
    lower: &str,
    args: &[Expr],
    session: &StataSession,
    forbid_subscript_col: Option<usize>,
) -> Option<Option<BoundNumExpr>> {
    enum Function {
        Random(RandomFn),
        Any(fn(&[StataNum]) -> StataNum),
    }
    use Function::{Any, Random};
    let function = match (lower, args.len()) {
        ("runiformint", 2) => Random(RandomFn::Integer),
        ("runiform", 2) => Random(RandomFn::Uniform),
        ("rnormal", 1 | 2) => Random(RandomFn::Normal),
        ("cond", 3 | 4) => Any(chosen),
        ("min", 2..) => Any(least),
        ("max", 2..) => Any(most),
        ("inlist", 2..) => Any(is_in_list),
        ("inrange", 3) => Any(is_in_range),
        (_, n) => match random::parameters(name) {
            Some((least, most)) if (least..=most).contains(&n) => {
                Random(RandomFn::Of(name.to_string()))
            }
            _ => return None,
        },
    };
    let has_own_form = !matches!(function, Random(RandomFn::Integer | RandomFn::Of(_)));
    if has_own_form && !args.iter().any(draws) {
        return None;
    }
    if args.len() > MAX_FN_ARGS || !session.rng_is_supported() {
        return Some(None);
    }
    let compile = |arg| BoundNumExpr::compile_inner(arg, session, forbid_subscript_col, true, None);
    let args: Option<Vec<_>> = args.iter().map(compile).collect();
    Some(args.map(|args| match function {
        Random(function) => BoundNumExpr::Random(function, args),
        Any(function) => BoundNumExpr::NumFn(AnyNumFn::Any(function), args),
    }))
}

/// `cond(x, a, b[, c])`.
fn chosen(x: &[StataNum]) -> StataNum {
    match x[0] {
        StataNum::Missing(_) => *x.get(3).unwrap_or(&x[1]),
        StataNum::Finite(v) if v != 0.0 => x[1],
        StataNum::Finite(_) => x[2],
    }
}

/// `min(x1, x2, ...)`.
fn least(x: &[StataNum]) -> StataNum {
    let least = x.iter().filter_map(|x| x.finite()).reduce(f64::min);
    least.map_or(StataNum::Missing(StataMissing::Dot), StataNum::from_f64)
}

/// `max(x1, x2, ...)`.
fn most(x: &[StataNum]) -> StataNum {
    let most = x.iter().filter_map(|x| x.finite()).reduce(f64::max);
    most.map_or(StataNum::Missing(StataMissing::Dot), StataNum::from_f64)
}

/// `inlist(x, a, ...)`.
fn is_in_list(x: &[StataNum]) -> StataNum {
    let is_x = |other: &StataNum| x[0].cmp_stata(*other) == Ordering::Equal;
    stata_flag(x[1..].iter().any(is_x))
}

/// `inrange(x, a, b)`. A missing end is no limit.
fn is_in_range(x: &[StataNum]) -> StataNum {
    let Some(v) = x[0].finite() else {
        return stata_flag(false);
    };
    let above = x[1].finite().is_none_or(|least| v >= least);
    let below = x[2].finite().is_none_or(|most| v <= most);
    stata_flag(above && below)
}

/// An expression with random numbers that is evaluated in blocks of up to [`FLAT_BLOCK_LEN`] rows.
///
/// A generator with parameters has to be set up, which can take longer than a draw. If there is only
/// one in the expression, all of its numbers for the block are drawn first, and the rest of the
/// expression follows. The order of the draws is that of the rows, as in the row evaluator.
pub(crate) struct DrawnExpr<'a> {
    expr: &'a BoundNumExpr,
    alone: Option<Draw<'a>>,
}

/// A random function and its parameters.
type Draw<'a> = (&'a RandomFn, Vec<&'a BoundNumExpr>);

impl<'a> DrawnExpr<'a> {
    pub(crate) fn new(expr: &'a BoundNumExpr) -> Self {
        let mut alone = None;
        if !expr.find_only_draw(&mut alone) {
            alone = None;
        }
        Self { expr, alone }
    }

    /// Calls `keep` for the rows of `window` in which the expression is true, some at a time, out
    /// of those with `allowed[row]`.
    pub(crate) fn rows_where(
        &self,
        session: &StataSession,
        window: std::ops::Range<usize>,
        allowed: Option<&[bool]>,
        mut keep: impl FnMut(&[usize]),
    ) {
        session.with_dataset_ref_and_rng_mut(|dataset, rng, by_ctx| {
            let ctx = BoundEvalCtx {
                cols: ColumnView::All(dataset.variables()),
                n_obs: dataset.n_obs(),
                by_ctx,
                e_sample: dataset.live_sample(),
            };
            let mut values = [0.0; FLAT_BLOCK_LEN];
            let mut choose = |chunk: FlatChunk<'_>, len: usize| {
                let values = &mut values[..len];
                self.fill(&ctx, rng, chunk, values);
                // Without a branch, which nobody could predict.
                let (mut found, mut count) = ([0; FLAT_BLOCK_LEN], 0);
                for (i, &x) in values.iter().enumerate() {
                    found[count] = chunk.row_at(i);
                    count += usize::from(x != 0.0);
                }
                keep(&found[..count]);
            };
            let Some(allowed) = allowed else {
                for start in window.clone().step_by(FLAT_BLOCK_LEN) {
                    let len = FLAT_BLOCK_LEN.min(window.end - start);
                    choose(FlatChunk::Contig(start), len);
                }
                return;
            };
            let rows: Vec<_> = window.filter(|&row| allowed[row]).collect();
            for rows in rows.chunks(FLAT_BLOCK_LEN) {
                choose(FlatChunk::Rows(rows), rows.len());
            }
        });
    }

    /// The packed values in the first rows of `chunk`, as many as `out` has.
    pub(crate) fn fill(
        &self,
        ctx: &BoundEvalCtx<'_>,
        rng: &mut StataRng,
        chunk: FlatChunk<'_>,
        out: &mut [f64],
    ) {
        let Some((function, parameters)) = &self.alone else {
            for (i, x) in out.iter_mut().enumerate() {
                let value = self.expr.eval_with_rng(ctx, rng, chunk.row_at(i));
                *x = value.to_packed_double().raw();
            }
            return;
        };
        let mut drawn = [0.0; FLAT_BLOCK_LEN];
        let drawn = &mut drawn[..out.len()];
        let mut blocks = [[0.0; FLAT_BLOCK_LEN]; 3];
        let blocks = &mut blocks[..parameters.len()];
        for (block, parameter) in blocks.iter_mut().zip(parameters) {
            parameter.fill_without_draws(ctx, chunk, &mut block[..out.len()]);
        }
        let is_constant = |p: &&BoundNumExpr| matches!(p, BoundNumExpr::Const(_));
        // So many rows have the same parameters.
        let alike = match parameters.iter().all(is_constant) {
            true => drawn.len().max(1),
            false => 1,
        };
        for (i, drawn) in drawn.chunks_mut(alike).enumerate() {
            let mut x = [0.0; 3];
            for (x, block) in x.iter_mut().zip(&*blocks) {
                *x = block[i];
            }
            function.fill(&x[..parameters.len()], rng, drawn);
        }
        self.expr.combine(ctx, chunk, drawn, out);
    }
}

impl BoundNumExpr {
    /// The random function that `self` is, with its parameters.
    fn as_draw(&self) -> Option<Draw<'_>> {
        Some(match self {
            Self::Random(function, args) => (function, args.iter().collect()),
            Self::Runiform0 => (&RandomFn::Uniform, Vec::new()),
            Self::Runiform2(a, b) => (&RandomFn::Uniform, vec![a, b]),
            Self::Rnormal { mean, sd } => {
                let parameters = mean.iter().chain(sd).map(|p| &**p).collect();
                (&RandomFn::Normal, parameters)
            }
            _ => return None,
        })
    }

    /// Puts the only random function into `found`. False if there are several, or if
    /// [`Self::combine`] does not know what is around it.
    fn find_only_draw<'a>(&'a self, found: &mut Option<Draw<'a>>) -> bool {
        if let Some(draw) = self.as_draw() {
            let is_only = found.is_none() && !draw.1.iter().any(|p| p.has_rng());
            *found = Some(draw);
            return is_only;
        }
        match self {
            Self::Unary(_, e) | Self::UnaryMath(_, e) => e.find_only_draw(found),
            Self::Binary(_, a, b) => a.find_only_draw(found) && b.find_only_draw(found),
            Self::NumFn(_, args) => args.iter().all(|arg| arg.find_only_draw(found)),
            _ => !self.has_rng(),
        }
    }

    /// The packed values of an expression without random numbers.
    fn fill_without_draws(&self, ctx: &BoundEvalCtx<'_>, chunk: FlatChunk<'_>, out: &mut [f64]) {
        let columns = self.prepare_cols(ctx);
        match chunk {
            FlatChunk::Contig(start) => {
                self.eval_block_packed_prepared(&columns, ctx, start, out);
            }
            FlatChunk::Rows(rows) => {
                self.eval_rows_packed_prepared(&columns, ctx, &rows[..out.len()], out);
            }
        }
    }

    /// The packed values, when `drawn` are those of the only random function.
    fn combine(
        &self,
        ctx: &BoundEvalCtx<'_>,
        chunk: FlatChunk<'_>,
        drawn: &[f64],
        out: &mut [f64],
    ) {
        let len = out.len();
        match self {
            Self::Random(..) | Self::Runiform0 | Self::Runiform2(..) | Self::Rnormal { .. } => {
                out.copy_from_slice(drawn);
            }
            _ if !self.has_rng() => self.fill_without_draws(ctx, chunk, out),
            Self::Unary(op, e) => {
                e.combine(ctx, chunk, drawn, out);
                eval_unary_block(*op, out);
            }
            Self::UnaryMath(function, e) => {
                e.combine(ctx, chunk, drawn, out);
                function.eval_block(out);
            }
            Self::Binary(op, a, b) => {
                let mut right = [0.0; FLAT_BLOCK_LEN];
                a.combine(ctx, chunk, drawn, out);
                b.combine(ctx, chunk, drawn, &mut right[..len]);
                eval_binary_block(*op, out, &right[..len]);
            }
            Self::NumFn(function, args) => {
                let mut blocks = vec![[0.0; FLAT_BLOCK_LEN]; args.len()];
                for (block, arg) in blocks.iter_mut().zip(args) {
                    arg.combine(ctx, chunk, drawn, &mut block[..len]);
                }
                function.of_block(&mut blocks, len);
                out.copy_from_slice(&blocks[0][..len]);
            }
            _ => unreachable!("`find_only_draw` refuses it"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::RowSelection;

    /// Reproducible numbers below a bound.
    struct Lots(u64);

    impl Lots {
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }

        fn pick<'t>(&mut self, from: &[&'t str]) -> &'t str {
            from[self.below(from.len())]
        }
    }

    fn session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 90\n\
                 generate byte k = mod(_n, 7) - 2\nreplace k = .b in 12\n\
                 generate double x = (_n - 40) / 4\nreplace x = . in 5\nreplace x = .z in 6\n\
                 generate double p = _n / 91\nreplace p = . in 9\nreplace p = 1 in 10\n\
                 generate int n = 3 * mod(_n, 40)\n\
                 generate double day = 15000 + 37 * _n + .5 * mod(_n, 2)\nreplace day = .a in 7\n\
                 generate str2 s = char(96 + _n)\n\
                 matrix M = (1, 2.5, .a \\ -4, 5e300, 6 \\ 7, 8, . \\ 1e-300, 0, -0.1)\n\
                 matrix rownames M = a b c d\n\
                 matrix one = (3)\nmatrix wide = J(1, 40, 2)\n\
                 matrix big = J(80, 70, 1.5)\nscalar two = 2\n",
            )
            .expect("data");
        session
    }

    /// The packed values of `source` in all rows, and the state of the generator afterwards.
    type Values = (Vec<u64>, String);

    fn by_rows(session: &StataSession, source: &str) -> Result<Values, SessionError> {
        let expr = parse_expr(source)?;
        session.reseed_rng(7);
        let value = |row| {
            let value = eval_expr(&expr, session, Some(row))?.as_num()?;
            Ok(value.to_packed_double().raw().to_bits())
        };
        let n_obs = session.dataset().n_obs();
        let values: Result<_, SessionError> = (0..n_obs).map(value).collect();
        Ok((values?, session.rng_state().state_code()))
    }

    /// `None` if the expression is not compiled. With and without random numbers in blocks.
    fn compiled(session: &StataSession, source: &str) -> Option<Values> {
        let expr = parse_expr(source).expect("expression");
        let bound = BoundNumExpr::compile(&expr, session, None, true)?;
        let n_obs = session.dataset().n_obs();
        let ctx = BoundEvalCtx::from_session(session);
        let mut rng = StataRng::new(7);
        let row_by_row: Vec<u64> = (0..n_obs)
            .map(|row| {
                let value = bound.eval_with_rng(&ctx, &mut rng, row);
                value.to_packed_double().raw().to_bits()
            })
            .collect();
        let state = rng.state_code();
        let drawn = DrawnExpr::new(&bound);
        for contiguous in [true, false] {
            let mut rng = StataRng::new(7);
            let mut blocks = Vec::new();
            for start in (0..n_obs).step_by(FLAT_BLOCK_LEN) {
                let rows: Vec<_> = (start..n_obs.min(start + FLAT_BLOCK_LEN)).collect();
                let mut out = vec![0.0; rows.len()];
                let chunk = match contiguous {
                    true => FlatChunk::Contig(start),
                    false => FlatChunk::Rows(&rows),
                };
                drawn.fill(&ctx, &mut rng, chunk, &mut out);
                blocks.extend(out.iter().map(|x| x.to_bits()));
            }
            assert_eq!(blocks, row_by_row, "{source} in blocks");
            assert_eq!(rng.state_code(), state, "{source} in blocks");
        }
        Some((row_by_row, state))
    }

    /// Both ways give the same numbers and draws. False if only the row evaluator can do it.
    fn is_same(session: &StataSession, source: &str) -> bool {
        let slow = by_rows(session, source);
        match compiled(session, source) {
            None => false,
            Some(fast) => {
                let slow = slow.unwrap_or_else(|err| panic!("{source}: {err:?}"));
                for (row, (fast, slow)) in fast.0.iter().zip(&slow.0).enumerate() {
                    assert_eq!(fast, slow, "{source} in row {row}");
                }
                assert!(fast.1 == slow.1, "{source}: another state of the generator");
                true
            }
        }
    }

    fn assert_same(session: &StataSession, source: &str) {
        assert!(is_same(session, source), "{source} is evaluated row by row");
    }

    const SHARED: &str = "expm1 ln1m log1m ln1p log1p cloglog invcloglog lngamma gamma digamma \
        trigamma factorial lnfactorial comb t ttail invttail invt tden chi2 chi2tail chiprob invchi2 \
        invchi2tail chi2den gammap gammaptail invgammap invgammaptail gammaden F Ftail invF invFtail \
        Fden ibeta ibetatail invibeta invibetatail betaden binomial binomialtail binomialp poisson \
        poissontail poissonp invbinomial invbinomialtail invnbinomial invnbinomialtail invpoisson \
        invpoissontail nbinomial nbinomialtail";

    /// Every name that `numeric_function` has in its source.
    fn shared_names() -> Vec<&'static str> {
        let source = include_str!("../../../../rustata-mata/src/stdlib/dist.rs");
        let table = source.split("fn numeric_function").nth(1).expect("table");
        let table = table.split("\n}\n").next().expect("table");
        let arms = table.lines().filter_map(|line| {
            let (names, _) = line.split_once("=>")?;
            let is_arm = names.trim_start().starts_with('"');
            is_arm.then(|| names.split('"').skip(1).step_by(2))
        });
        arms.flatten().collect()
    }

    #[test]
    fn functions_that_mata_has_too_match_the_row_evaluator() {
        let names = shared_names();
        assert!(names.len() > 80, "{}", names.len());
        for name in SHARED.split_whitespace() {
            assert!(names.contains(&name), "{name}");
        }
        let numbers = [
            "x", "k", "p", "n", "p", "p / 3", "k + 3", "x[_n-1]", "2", "0", "-3", "2.5", ".", ".b",
            "1e10", ".3",
        ];
        let mut random = Lots(0x5851_F42D_4C95_7F2D);
        let session = session();
        for name in names {
            let mut covered = 0;
            for args in 1..=5 {
                let compiled = (0..12)
                    .filter(|_| {
                        let args: Vec<_> = (0..args).map(|_| random.pick(&numbers)).collect();
                        let args = args.join(", ");
                        let mut letters = name.to_string();
                        letters[..1].make_ascii_uppercase();
                        for name in [&letters, &name.to_uppercase(), &name.to_lowercase()] {
                            is_same(&session, &format!("{name}({args})"));
                        }
                        is_same(&session, &format!("{name}({args})"))
                    })
                    .count();
                if SharedFn::named(name, args).is_some() {
                    assert_eq!(compiled, 12, "{name}() of {args} is evaluated row by row");
                }
                covered += compiled;
            }
            let only_in_mata = ["gamma", "factorial"].contains(&name);
            assert!((covered == 0) == only_in_mata, "{name}: {covered}");
        }
    }

    /// The formulas on single numbers that the blocks stand for.
    fn density(of: Density, args: &[f64]) -> f64 {
        let is_missing = |x: f64| x > MAX_STATA_DOUBLE;
        let s = args[args.len() - 1];
        if is_missing(s) || s <= 0.0 {
            return PACKED_MISSING_DOT;
        }
        let z = match args {
            [x, m, _] if is_missing(*x) || is_missing(*m) => return PACKED_MISSING_DOT,
            [x, m, _] => (x - m) / s,
            [z, _] if is_missing(*z) && of.log => return PACKED_MISSING_DOT,
            [z, _] if is_missing(*z) => f64::INFINITY,
            [z, _] if of.undivided => *z,
            [z, _] => z / s,
            _ => unreachable!("two or three numbers"),
        };
        pack_f64(if of.log {
            elementary::ln_normal_den(z) - s.ln()
        } else {
            elementary::normal_den(z) / s
        })
    }

    #[test]
    fn densities_in_blocks_have_the_bits_of_single_ones() {
        let numbers = [
            0.0,
            1.5,
            -0.3,
            37.7,
            -38.6,
            1e-300,
            1e300,
            MAX_STATA_DOUBLE,
            -MAX_STATA_DOUBLE,
            PACKED_MISSING_DOT,
            StataNum::Missing(StataMissing::B).to_packed_double().raw(),
        ];
        let deviations = [
            1.0,
            0.7,
            3e-300,
            1e-320,
            1e300,
            0.0,
            -2.0,
            MAX_STATA_DOUBLE,
            f64::INFINITY,
        ];
        let deviations = deviations.map(pack_f64);
        let mut random = Lots(0x2545_F491_4F6C_DD1D);
        for (args, undivided) in [(2, false), (2, true), (3, false)] {
            for log in [false, true] {
                let function = Density {
                    log,
                    args,
                    undivided,
                };
                for round in 0..400 {
                    let len = 1 + random.below(FLAT_BLOCK_LEN);
                    let mut block = [[0.0; FLAT_BLOCK_LEN]; 3];
                    for (a, values) in block.iter_mut().enumerate().take(args) {
                        let special: &[f64] = if a + 1 == args { &deviations } else { &numbers };
                        for value in &mut values[..len] {
                            let drawn = random.below(10_000) as f64 / 1_250.0;
                            *value = match random.below(3) {
                                0 if round % 2 == 0 => special[random.below(special.len())],
                                _ if a + 1 == args => drawn + 1e-3,
                                _ => drawn - 4.0,
                            };
                        }
                    }
                    let before = block;
                    function.of_block(&mut block, len);
                    for i in 0..len {
                        let numbers: Vec<f64> = (0..args).map(|a| before[a][i]).collect();
                        let expected = density(function, &numbers);
                        let single = function.of_packed(&numbers);
                        assert_eq!(
                            single.to_bits(),
                            expected.to_bits(),
                            "{function:?} {numbers:?}"
                        );
                        let found = block[0][i];
                        assert_eq!(
                            found.to_bits(),
                            expected.to_bits(),
                            "{function:?} {numbers:?}"
                        );
                    }
                }
            }
        }
        let session = session();
        for call in [
            "normalden(x)",
            "normalden(-x * 8)",
            "normalden(x, 2)",
            "normalden(k, x, p)",
            "normalden(x, k, 0)",
            "lnnormalden(x, p)",
            "lnnormalden(x, k, p * 30)",
            "ln(normalden(x, k, 2)) - lnnormalden(p, 1, 3)",
        ] {
            assert_same(&session, call);
        }
    }

    #[test]
    fn random_numbers_match_the_row_evaluator() {
        let session = session();
        let functions = [
            ("rchi2", 1),
            ("rexponential", 1),
            ("rgeometric", 1),
            ("rpoisson", 1),
            ("rt", 1),
            ("rbeta", 2),
            ("rbinomial", 2),
            ("rcauchy", 2),
            ("rgamma", 2),
            ("rigaussian", 2),
            ("rlaplace", 2),
            ("rnbinomial", 2),
            ("rpareto", 2),
            ("rweibull", 2),
            ("rweibull", 3),
            ("rweibullph", 2),
            ("rweibullph", 3),
            ("rhypergeometric", 3),
            ("rlogistic", 0),
            ("rlogistic", 1),
            ("rlogistic", 2),
            ("runiformint", 2),
            ("runiform", 0),
            ("runiform", 2),
            ("rnormal", 0),
            ("rnormal", 1),
            ("rnormal", 2),
        ];
        let numbers = [
            "x",
            "k",
            "p",
            "n",
            "2",
            "0",
            ".4",
            "3.5",
            "1",
            "12",
            "100",
            ".",
            "-2",
            "p * 30",
            "runiform()",
            "rpoisson(p * 9)",
            "rnormal(k, 2)",
            ".999",
            "1e-3",
            "40.5",
        ];
        let mut random = Lots(0x2545_F491_4F6C_DD1D);
        for (name, count) in functions {
            for _ in 0..60 {
                let mut args = [""; 3].map(|_| random.pick(&numbers));
                if name == "rhypergeometric" && random.below(2) == 0 {
                    args = ["n + 40", "k + 9", "30"];
                }
                let call = format!("{name}({})", args[..count].join(", "));
                assert_same(&session, &call);
                let around = random.below(7);
                let source = match around {
                    0 => format!("-{call} * x + 1"),
                    1 => format!("exp({call} / 9) > p"),
                    2 => format!("cond({call} > 1, x, {call}, k)"),
                    3 => format!("max({call}, p, runiform()) + min(x, {call})"),
                    4 => format!("inrange({call}, 0, k) + inlist({call}, 0, 1, 2)"),
                    5 => format!("ttail(k + 3, {call}) - tden(5, x)"),
                    _ => format!("runiform() < p & {call} >= 0"),
                };
                assert_same(&session, &source);
            }
        }
        // Another spelling, or number of parameters, is an error of the row evaluator.
        for source in [
            "Rpoisson(3)",
            "RBETA(2, 3)",
            "rpoisson()",
            "rpoisson(3, 4)",
            "rbeta(2)",
            "runiformint(3)",
            "rnormal(1, 2, 3)",
            "rpoisson(s)",
            "rlogistic(1, 2, 3)",
            "cond(runiform() < .5, s, \"a\")",
            "inlist(runiform())",
            "missing(runiform())",
        ] {
            assert!(compiled(&session, source).is_none(), "{source}");
        }
        assert_same(&session, "RUNIFORMINT(1, 6)");
    }

    /// Two functions look at the numbers beside theirs: around the values where that begins.
    #[test]
    fn draws_for_the_same_parameters_are_those_of_single_calls() {
        let shapes = [
            0.06,
            0.2,
            0.5,
            1.0,
            2.0,
            3.0,
            3.0 + 1e-13,
            3.0 + 1e-9,
            4.5,
            99.0,
            100.0,
            110.0,
            5e4,
        ];
        let shares = [
            1.1e-4, 0.01, 0.0291, 0.0295, 0.05, 0.1, 0.25, 0.5, 0.9, 0.9991,
        ];
        for name in ["rbeta", "rnbinomial"] {
            let seconds = if name == "rbeta" {
                &shapes[1..]
            } else {
                &shares[..]
            };
            for a in shapes {
                for &b in seconds {
                    let function = RandomFn::Of(name.to_string());
                    let (mut one, mut all) = (StataRng::new(3), StataRng::new(3));
                    let mut together = [0.0; 63];
                    function.fill(&[a, b], &mut all, &mut together);
                    let single = [(); 63].map(|()| function.draw(&[a, b], &mut one));
                    let bits = |x: [f64; 63]| x.map(f64::to_bits);
                    assert_eq!(bits(together), bits(single), "{name}({a}, {b})");
                    assert!(one == all, "{name}({a}, {b})");
                }
            }
        }
    }

    #[test]
    fn elements_of_a_matrix_match_the_row_evaluator() {
        let mut session = session();
        session
            .run_script("quietly regress x p\nreturn list")
            .expect("results");
        let subscripts = [
            "1",
            "2",
            "3",
            "k",
            "k + 1",
            "x",
            "p * 5",
            "n",
            "1 + (k == 2)",
            "2.7",
            "_n",
            "-1",
            "1e300 * k",
        ];
        let mut random = Lots(0x9E37_79B9_7F4A_7C15);
        for matrix in ["\"M\"", "\"one\"", "\"wide\"", "\"big\"", "e(b)", "e(V)"] {
            for _ in 0..60 {
                let [row, col] = [(); 2].map(|()| random.pick(&subscripts));
                let source = format!("el({matrix}, {row}, {col})");
                let _ = is_same(&session, &source);
                let _ = is_same(&session, &format!("x * {source} - 1"));
            }
        }
        for source in [
            "el(\"M\", 1, k)",
            "el(\"M\", k, 2)",
            "el(\"M\", k, 1 + (x > 3))",
            "el(\"M\", 1.9, k)",
            "el(\"M\", two, k)",
            "el(\"M\", k, cond(x > 0, ., 1))",
            "el(\"M\", runiformint(1, 4), 1 + rpoisson(1))",
            "el(\"wide\", 1, n)",
            "el(\"big\", 80, n)",
            "el(\"one\", k, 1)",
            "el(e(b), 1, k)",
        ] {
            assert_same(&session, source);
        }
        // Errors, another matrix in every row, a large matrix for few rows, and what is the same
        // in every row.
        for source in [
            "el(\"M\", 1, 2)",
            "el(\"nosuch\", 1, k)",
            "el(M, 1, k)",
            "el(s, 1, k)",
            "el(e(nosuch), 1, k)",
            "el(\"M\", \"a\", k)",
            "el(\"M\", 9, k)",
            "el(\"M\", 0, k)",
            "el(\"M\", ., k)",
            "el(\"M\", s, 1)",
            "el(\"big\", k, n)",
            "EL(\"M\", 1, k)",
        ] {
            assert!(compiled(&session, source).is_none(), "{source}");
        }
        // Copied anew by every statement.
        session
            .run_script(
                "forvalues i = 1/3 {\nmatrix M[1, 1] = `i'\ngenerate double m`i' = M[1, 1 + (k < 0)]\n\
                 quietly summarize m`i'\nlocal most `most' `r(max)'\n}",
            )
            .expect("loop");
        assert_eq!(session.local_macro("most"), Some("2.5 2.5 3"));
    }

    #[test]
    fn functions_of_dates_with_texts_match_the_row_evaluator() {
        let session = session();
        for unit in [
            "year",
            "yy",
            "month",
            "mon",
            "MONTH",
            "day",
            "d",
            "hour",
            "h",
            "minute",
            "second",
            "millisecond",
            "quarter",
            "week",
            "nosuch",
            "",
        ] {
            is_same(&session, &format!("datepart(day, \"{unit}\")"));
            is_same(&session, &format!("clockpart(day * 86400000, \"{unit}\")"));
            is_same(
                &session,
                &format!("datediff(day, day + 40 * k, \"{unit}\")"),
            );
            is_same(
                &session,
                &format!("datediff_frac(day, day + n, \"{unit}\", \"01mar\")"),
            );
        }
        for source in [
            "datepart(day, \"month\")",
            "datediff(day, day + 400, \"year\")",
            "nextdow(day, \"monday\")",
            "previousdow(day, \"su\")",
            "nextdow(day, \"nosuch\")",
        ] {
            assert_same(&session, source);
        }
        for source in [
            "datepart(day, s)",
            "datepart(s, \"month\")",
            "datepart(day)",
        ] {
            assert!(compiled(&session, source).is_none(), "{source}");
        }
    }

    #[test]
    fn ranges_of_time_match_the_row_evaluator() {
        let mut session = session();
        session
            .run_script(
                "generate double t = 40 + _n\nreplace t = . in 3\nreplace t = .c in 4\n\
                 generate float f = 7 * _n\ngenerate int m = _n + 100",
            )
            .expect("variables of time");
        assert!(compiled(&session, "tin(50, 60)").is_none(), "no `tsset`");
        for (time, format, from, to) in [
            ("t", "%9.0g", "50", "70.5"),
            ("t", "%9.0g", "-8.9e307", "8.9e307"),
            ("t", "%td", "20feb1960", "11mar1960"),
            ("f", "%tdCCYY-NN-DD", "01mar1960", "1jun1961"),
            ("m", "%tq", "1986q1", "1999q3"),
            ("m", "%tm", "1969m1", "1973m12"),
            ("m", "%ty", "110", "150"),
            ("f", "%tc", "01jan1960 00:00:00", "02jan1960 00:00:00"),
        ] {
            session
                .run_script(&format!(
                    "tsset, clear\nformat {time} {format}\ntsset {time}"
                ))
                .expect("tsset");
            for name in ["tin", "twithin"] {
                for (from, to) in [(from, to), ("", to), (from, ""), ("", ""), (to, from)] {
                    let range = format!("{name}({from}, {to})");
                    assert_same(&session, &range);
                    assert_same(&session, &format!("k > 1 & !{range}"));
                }
            }
            assert!(compiled(&session, "tin(nosuch, )").is_none());
            assert!(compiled(&session, "tin(-1.7e308, )").is_none());
        }
    }

    /// The next pass of a loop has another variable of time.
    #[test]
    fn a_kept_range_of_time_follows_tsset() {
        let mut session = session();
        session
            .run_script(
                "generate t = _n\ngenerate u = 2 * _n\n\
                 foreach time in t u t {\nquietly tsset `time'\n\
                 quietly count if tin(11, 20)\nlocal counts `counts' `r(N)'\n}\n",
            )
            .expect("loop");
        assert_eq!(session.local_macro("counts"), Some("10 5 10"));
    }

    /// `generate` and `replace` against one row at a time, for some rows, and in groups.
    #[test]
    fn statements_draw_in_the_order_of_the_rows() {
        let mut session = session();
        let n_obs = session.dataset().n_obs();
        let selections = [
            ("", RowSelection::All(n_obs)),
            ("in 11/83", RowSelection::Range(10, 83)),
            (
                "if k > 0",
                RowSelection::Vec((0..n_obs).filter(|r| (r + 1) % 7 > 2).collect()),
            ),
        ];
        for source in [
            "rpoisson(4)",
            "rgamma(2, 3) / x",
            "rbinomial(n, p)",
            "rbeta(3, 3)",
            "rnbinomial(3, .5)",
            "rnbinomial(40, .2)",
            "rnormal(rnormal(), 2)",
            "runiform() + rt(5)",
            "x + rchi2(k)",
        ] {
            let expr = parse_expr(source).expect("expression");
            for (rows, selection) in &selections {
                for storage in ["double", "float", "int"] {
                    let statements = format!(
                        "capture drop new old\nset seed 7\n\
                         generate {storage} new = {source} {rows}\nlocal made = c(rngstate)\n\
                         generate {storage} old = 5\nset seed 7\n\
                         quietly replace old = {source} {rows}\nlocal changed = c(rngstate)"
                    );
                    if session.run_script(&statements).is_err() {
                        // A fraction does not fit an `int`: `replace` makes the variable wider.
                        panic!("{statements}");
                    }
                    session.reseed_rng(7);
                    let mut want = vec![None; n_obs];
                    selection.for_each_row(|row| {
                        let value = eval_expr(&expr, &session, Some(row)).expect("value");
                        want[row] = Some(value.as_num().expect("number"));
                    });
                    let state = session.rng_state().state_code();
                    // The condition is drawn before the value in every row.
                    session
                        .run_script(&format!(
                            "generate double turns = 5\nset seed 7\n\
                             quietly replace turns = {source} if runiform() < .4"
                        ))
                        .expect("replace");
                    let state_of_turns = session.rng_state().state_code();
                    session.reseed_rng(7);
                    let is_drawn = parse_expr("runiform() < .4").expect("condition");
                    let turns = session.dataset().variable_index("turns").expect("column");
                    for row in 0..n_obs {
                        let number = |expr| {
                            let value = eval_expr(expr, &session, Some(row)).expect("value");
                            value.as_num().expect("number")
                        };
                        let want = match number(&is_drawn).is_truthy() {
                            true => number(&expr),
                            false => StataNum::Finite(5.0),
                        };
                        let got = session.dataset().variables()[turns].data().get(row);
                        let got = got.expect("row").as_num().expect("number");
                        assert_eq!(
                            got.to_packed_double().raw().to_bits(),
                            want.to_packed_double().raw().to_bits(),
                            "{source} in turns, row {row}"
                        );
                    }
                    assert!(session.rng_state().state_code() == state_of_turns);
                    session.run_script("drop turns").expect("drop");
                    for name in ["made", "changed"] {
                        assert!(
                            session.local_macro(name) == Some(state.as_str()),
                            "{source} {rows}"
                        );
                    }
                    if storage != "double" {
                        continue;
                    }
                    for (name, other) in [("new", None), ("old", Some(5.0))] {
                        let col = session.dataset().variable_index(name).expect("column");
                        let data = session.dataset().variables()[col].data();
                        for (row, want) in want.iter().enumerate() {
                            let want = want.unwrap_or_else(|| {
                                other.map_or(StataNum::Missing(StataMissing::Dot), StataNum::Finite)
                            });
                            let got = data.get(row).expect("row").as_num().expect("number");
                            assert_eq!(
                                got.to_packed_double().raw().to_bits(),
                                want.to_packed_double().raw().to_bits(),
                                "{name}: {source} {rows}, row {row}"
                            );
                        }
                    }
                }
            }
        }
    }
}
