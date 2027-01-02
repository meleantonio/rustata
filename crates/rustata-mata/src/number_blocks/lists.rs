//! The short loops over the passes of a block.

use faer::traits::pulp::{Arch, Simd, WithSimd};

use super::{Arithmetic, BLOCK, Change};
use crate::number_loops::{Cells, Compare, ListFunction};
use crate::stdlib::{OfReals, mod_real};
use crate::value::{MAX_MATA_DOUBLE, MataReal};
use crate::vm::{arith, real_bool};

/// The numbers that a step reads.
#[derive(Clone, Copy)]
pub(super) enum Operand<'a> {
    Same(MataReal),
    Each(&'a [MataReal]),
}

impl Operand<'_> {
    #[inline(always)]
    pub(super) fn at(&self, pass: usize) -> MataReal {
        match self {
            Self::Same(x) => *x,
            Self::Each(list) => list[pass],
        }
    }

    fn has_missing(&self, passes: usize) -> bool {
        match self {
            Self::Same(x) => x.is_missing(),
            Self::Each(list) => fast(
                #[inline(always)]
                || (list[..passes].iter()).fold(false, |any, x| any | x.is_missing()),
            ),
        }
    }
}

impl Arithmetic {
    pub(super) fn of(self, a: MataReal, b: MataReal) -> MataReal {
        match self {
            Self::Add => arith(a, b, |a, b| a + b),
            Self::Subtract => arith(a, b, |a, b| a - b),
            Self::Multiply => arith(a, b, |a, b| a * b),
            Self::Divide => arith(a, b, |a, b| if b == 0.0 { f64::NAN } else { a / b }),
            Self::Power => arith(a, b, crate::vmath::power),
        }
    }

    /// [`Self::of`] for each pass.
    pub(super) fn fill(self, a: Operand<'_>, b: Operand<'_>, out: &mut [MataReal]) {
        match self {
            Self::Add => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| kept(a, b, a + b),
                    )
                },
            ),
            Self::Subtract => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| kept(a, b, a - b),
                    )
                },
            ),
            Self::Multiply => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| kept(a, b, a * b),
                    )
                },
            ),
            // A division by 0 gives no finite number.
            Self::Divide => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| kept(a, b, a / b),
                    )
                },
            ),
            Self::Power => {
                let mut values = [0.0; BLOCK];
                let values = &mut values[..out.len()];
                let pair = |k: usize, _| (a.at(k).to_stata_double(), b.at(k).to_stata_double());
                crate::vmath::powers(values, pair);
                for (k, (out, &value)) in out.iter_mut().zip(&*values).enumerate() {
                    let (a, b) = pair(k, 0.0);
                    *out = kept(a, b, value);
                }
            }
        }
    }
}

/// `value` as result of `a` and `b`, without a jump: missing if one of them is, or if it is too
/// large or no number.
#[inline(always)]
pub(super) fn kept(a: f64, b: f64, value: f64) -> MataReal {
    let is_finite =
        (a <= MAX_MATA_DOUBLE) & (b <= MAX_MATA_DOUBLE) & (value.abs() <= MAX_MATA_DOUBLE);
    MataReal::from_canonical_raw(if is_finite {
        value
    } else {
        MataReal::MISSING.to_stata_double()
    })
}

/// Run `f`, with all that is inlined in it compiled for the vectors of this processor.
#[inline(always)]
pub(super) fn fast<R>(f: impl FnMut() -> R) -> R {
    struct Fast<F>(F);
    impl<R, F: FnMut() -> R> WithSimd for Fast<F> {
        type Output = R;

        #[inline(always)]
        fn with_simd<S: Simd>(mut self, _simd: S) -> R {
            (self.0)()
        }
    }
    Arch::new().dispatch(Fast(f))
}

#[inline(always)]
pub(super) fn zip<T>(a: Operand<'_>, b: Operand<'_>, out: &mut [T], f: impl Fn(f64, f64) -> T) {
    match (a, b) {
        (Operand::Each(a), Operand::Each(b)) => {
            for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
                *out = f(a.to_stata_double(), b.to_stata_double());
            }
        }
        (Operand::Each(a), Operand::Same(b)) => {
            let b = b.to_stata_double();
            for (out, a) in out.iter_mut().zip(a) {
                *out = f(a.to_stata_double(), b);
            }
        }
        (Operand::Same(a), Operand::Each(b)) => {
            let a = a.to_stata_double();
            for (out, b) in out.iter_mut().zip(b) {
                *out = f(a, b.to_stata_double());
            }
        }
        (Operand::Same(a), Operand::Same(b)) => {
            let (a, b) = (a.to_stata_double(), b.to_stata_double());
            for out in out {
                *out = f(a, b);
            }
        }
    }
}

#[inline(always)]
fn bits(holds: bool) -> u64 {
    if holds { u64::MAX } else { 0 }
}

/// The items with these subscripts. False, and any items, if one of them is no item.
pub(super) fn items(at: Operand<'_>, end: f64, out: &mut [usize]) -> bool {
    let Operand::Each(list) = at else {
        return false;
    };
    let mut are_good = true;
    for (out, at) in out.iter_mut().zip(list) {
        let at = at.to_stata_double();
        are_good &= (at >= 1.0) & (at < end);
        *out = (at as i64 as usize).wrapping_sub(1);
    }
    are_good
}

/// [`items`] for the cells of a matrix.
pub(super) fn cells(row: Operand<'_>, col: Operand<'_>, shape: &Shape, out: &mut [usize]) -> bool {
    let mut are_good = true;
    for (k, out) in out.iter_mut().enumerate() {
        let (row, col) = (row.at(k).to_stata_double(), col.at(k).to_stata_double());
        are_good &= (row >= 1.0) & (row < shape.row_end) & (col >= 1.0) & (col < shape.col_end);
        let row = (row as i64 as usize).wrapping_sub(1);
        *out = (row.wrapping_mul(shape.cols)).wrapping_add((col as i64 as usize).wrapping_sub(1));
    }
    are_good
}

/// The size of a matrix, and the first subscripts that are too large.
pub(super) struct Shape {
    pub(super) cols: usize,
    pub(super) count: usize,
    pub(super) row_end: f64,
    pub(super) col_end: f64,
    pub(super) item_end: f64,
}

impl Shape {
    pub(super) fn of<T>(cells: &Cells<T>) -> Self {
        Self {
            cols: cells.cols,
            count: cells.rows * cells.cols,
            row_end: cells.row_end,
            col_end: cells.col_end,
            item_end: cells.item_end,
        }
    }
}

pub(super) fn choose(mask: &[u64], new: Operand<'_>, old: Operand<'_>, out: &mut [MataReal]) {
    #[inline(always)]
    fn each(
        mask: &[u64],
        out: &mut [MataReal],
        new: impl Fn(usize) -> MataReal,
        old: impl Fn(usize) -> MataReal,
    ) {
        for (k, (out, &mask)) in out.iter_mut().zip(mask).enumerate() {
            *out = if mask != 0 { new(k) } else { old(k) };
        }
    }
    let n = out.len();
    fast(
        #[inline(always)]
        || match (new, old) {
            (Operand::Same(new), Operand::Same(old)) => each(
                mask,
                out,
                #[inline(always)]
                |_| new,
                #[inline(always)]
                |_| old,
            ),
            (Operand::Same(new), Operand::Each(old)) => {
                let old = &old[..n];
                each(
                    mask,
                    out,
                    #[inline(always)]
                    |_| new,
                    #[inline(always)]
                    |k| old[k],
                );
            }
            (Operand::Each(new), Operand::Same(old)) => {
                let new = &new[..n];
                each(
                    mask,
                    out,
                    #[inline(always)]
                    |k| new[k],
                    #[inline(always)]
                    |_| old,
                );
            }
            (Operand::Each(new), Operand::Each(old)) => {
                let (new, old) = (&new[..n], &old[..n]);
                each(
                    mask,
                    out,
                    #[inline(always)]
                    |k| new[k],
                    #[inline(always)]
                    |k| old[k],
                );
            }
        },
    );
}

impl Compare {
    pub(super) fn fill(self, a: Operand<'_>, b: Operand<'_>, out: &mut [u64]) {
        match self {
            Self::Less => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| bits(a < b),
                    )
                },
            ),
            Self::LessEqual => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| bits(a <= b),
                    )
                },
            ),
            Self::Greater => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| bits(a > b),
                    )
                },
            ),
            Self::GreaterEqual => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| bits(a >= b),
                    )
                },
            ),
            Self::Equal => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| bits(a == b),
                    )
                },
            ),
            Self::Unequal => fast(
                #[inline(always)]
                || {
                    zip(
                        a,
                        b,
                        out,
                        #[inline(always)]
                        |a, b| bits(a != b),
                    )
                },
            ),
        }
    }
}

impl ListFunction {
    /// The function of each pass.
    pub(super) fn fill(
        self,
        function: OfReals,
        x: Operand<'_>,
        y: Option<Operand<'_>>,
        out: &mut [MataReal],
    ) {
        let zero = Operand::Same(MataReal::ZERO);
        let whole_list = |out: &mut [MataReal], f: fn(&mut [f64])| {
            let mut values = [0.0; BLOCK];
            let values = &mut values[..out.len()];
            for (k, value) in values.iter_mut().enumerate() {
                *value = x.at(k).to_stata_double();
            }
            f(values);
            for (out, &value) in out.iter_mut().zip(&*values) {
                *out = MataReal::new(value);
            }
        };
        match (self, y) {
            (Self::Exp, None) => whole_list(out, crate::stdlib::elementary::exps),
            (Self::Ln, None) => whole_list(out, crate::vmath::ln),
            (Self::Sqrt, None) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            zero,
                            out,
                            #[inline(always)]
                            |x, _| kept(0.0, 0.0, x.sqrt()),
                        )
                    },
                );
            }
            (Self::Abs, None) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            zero,
                            out,
                            #[inline(always)]
                            |x, _| kept(0.0, 0.0, x.abs()),
                        )
                    },
                );
            }
            (Self::Floor, None) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            zero,
                            out,
                            #[inline(always)]
                            |x, _| kept(0.0, 0.0, x.floor()),
                        )
                    },
                );
            }
            (Self::Missing, None) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            zero,
                            out,
                            #[inline(always)]
                            |x, _| real_bool(x > MAX_MATA_DOUBLE),
                        )
                    },
                );
                return;
            }
            (Self::NonMissing, None) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            zero,
                            out,
                            #[inline(always)]
                            |x, _| real_bool(x <= MAX_MATA_DOUBLE),
                        )
                    },
                );
                return;
            }
            (Self::Min, Some(y)) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            y,
                            out,
                            #[inline(always)]
                            |x, y| kept(x, y, if y < x { y } else { x }),
                        )
                    },
                );
            }
            (Self::Max, Some(y)) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            y,
                            out,
                            #[inline(always)]
                            |x, y| kept(x, y, if y > x { y } else { x }),
                        )
                    },
                );
            }
            (Self::Mod, Some(y)) => {
                fast(
                    #[inline(always)]
                    || {
                        zip(
                            x,
                            y,
                            out,
                            #[inline(always)]
                            |x, y| kept(0.0, 0.0, mod_real(x, y)),
                        )
                    },
                );
            }
            (_, y) => {
                for (k, out) in out.iter_mut().enumerate() {
                    *out = function.call(x.at(k), y.map(|y| y.at(k)));
                }
                return;
            }
        }
        // The lists above are right where no argument is missing.
        let passes = out.len();
        if x.has_missing(passes) || y.is_some_and(|y| y.has_missing(passes)) {
            for (k, out) in out.iter_mut().enumerate() {
                let (x, y) = (x.at(k), y.map(|y| y.at(k)));
                if x.is_missing() || y.is_some_and(MataReal::is_missing) {
                    *out = function.call(x, y);
                }
            }
        }
    }
}

impl Change {
    #[inline(always)]
    pub(super) fn of(self, x: MataReal, by: MataReal) -> MataReal {
        match self {
            Self::Becomes => by,
            Self::First(how) => how.of(x, by),
            Self::Second(how) => how.of(by, x),
        }
    }
}

/// The cells that the passes read and write, one pass after the other: a pass may read what an
/// earlier one has written.
pub(super) struct Cellwise<'a> {
    pub(super) cells: &'a mut [MataReal],
    pub(super) from: &'a [usize],
    pub(super) to: &'a [usize],
    pub(super) is_made: Option<&'a [u64]>,
}

impl Cellwise<'_> {
    /// Returns whether a missing value was written.
    #[inline(always)]
    pub(super) fn each(self, f: impl Fn(usize, MataReal) -> MataReal) -> bool {
        let mut wrote_missing = false;
        for (k, (&from, &to)) in self.from.iter().zip(self.to).enumerate() {
            if self.is_made.is_none_or(|is_made| is_made[k] != 0) {
                let x = f(k, self.cells[from]);
                wrote_missing |= x.is_missing();
                self.cells[to] = x;
            }
        }
        wrote_missing
    }

    pub(super) fn change(self, change: Change, by: Operand<'_>) -> bool {
        use Arithmetic::{Add, Multiply, Subtract};
        #[inline(always)]
        fn with(cells: Cellwise<'_>, by: Operand<'_>, f: impl Fn(f64, f64) -> f64) -> bool {
            let f = |x: MataReal, by: MataReal| {
                let (x, by) = (x.to_stata_double(), by.to_stata_double());
                kept(x, by, f(x, by))
            };
            match by {
                Operand::Same(by) => cells.each(|_, x| f(x, by)),
                Operand::Each(by) => {
                    let by = &by[..cells.from.len()];
                    cells.each(|k, x| f(x, by[k]))
                }
            }
        }
        match change {
            Change::First(Add) | Change::Second(Add) => with(self, by, |x, by| x + by),
            Change::First(Subtract) => with(self, by, |x, by| x - by),
            Change::First(Multiply) | Change::Second(Multiply) => with(self, by, |x, by| x * by),
            _ => self.each(|k, x| change.of(x, by.at(k))),
        }
    }
}
