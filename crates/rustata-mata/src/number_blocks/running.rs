//! Running values: `z = z + e` pass after pass.
//!
//! A pass can change the value in several steps, some of them only under a condition. Each step is
//! `x * times + plus` here, with the same bits: `x - e` is `x * 1 + (-e)`, and no change at all is
//! `x * 1 + (-0)`. So all steps are one kind of loop, and steps of which only one does something,
//! as in `if` and `else`, are one step.

use super::lists::{Operand, fast, kept};
use super::{Arithmetic, BLOCK, Change};
use crate::value::{MAX_MATA_DOUBLE, MataReal};

/// A step of a running value with its numbers, and the passes that make it.
pub(super) struct Now<'a> {
    pub(super) change: Change,
    pub(super) by: Operand<'a>,
    pub(super) mask: Option<&'a [u64]>,
}

/// More steps than this are made one by one. Inner loops that are written out have many.
const MOST_STAGES: usize = 64;

/// The changes of one or more steps, for each pass.
#[derive(Debug, Clone)]
struct Stage {
    times: [f64; BLOCK],
    plus: [f64; BLOCK],
}

/// Memory for [`follow`], which is used again for the next block. It grows with the steps.
#[derive(Debug, Default)]
pub(super) struct Stages(Vec<Stage>);

impl Stages {
    /// The first `count` stages, and one more.
    fn and_next(&mut self, count: usize) -> (&mut [Stage], &mut Stage) {
        if self.0.len() == count {
            self.0.push(Stage {
                times: [0.0; BLOCK],
                plus: [0.0; BLOCK],
            });
        }
        let (before, next) = self.0.split_at_mut(count);
        (before, &mut next[0])
    }
}

const NOTHING: f64 = -0.0;

fn is_nothing(plus: f64) -> bool {
    plus.to_bits() == NOTHING.to_bits()
}

/// The running value after each pass, from `start` on.
pub(super) fn follow<'a>(
    links: impl Iterator<Item = Now<'a>> + Clone,
    start: MataReal,
    stages: &mut Stages,
    out: &mut [MataReal],
) {
    let is_done = !start.is_missing() && follow_finite(links.clone(), start, stages, out);
    if !is_done {
        let mut x = start;
        for (k, out) in out.iter_mut().enumerate() {
            for link in links.clone() {
                if link.mask.is_none_or(|mask| mask[k] != 0) {
                    x = link.change.of(x, link.by.at(k));
                }
            }
            *out = x;
        }
    }
}

/// [`follow`] if no number is missing or gets too large. False if one does, or if a step is another
/// one than those above: then `out` holds nothing.
fn follow_finite<'a>(
    links: impl Iterator<Item = Now<'a>> + Clone,
    start: MataReal,
    stages: &mut Stages,
    out: &mut [MataReal],
) -> bool {
    if !links.clone().all(|link| Stage::can_be(link.change)) {
        return false;
    }
    let n = out.len();
    let mut count = 0;
    let start = start.to_stata_double();
    for link in links {
        if count == MOST_STAGES {
            return false;
        }
        let (before, new) = stages.and_next(count);
        if !fast(
            #[inline(always)]
            || new.fill(&link, n),
        ) {
            return false;
        }
        let is_joined = before.last_mut().is_some_and(|last| {
            fast(
                #[inline(always)]
                || last.join(new, n),
            )
        });
        count += usize::from(!is_joined);
    }
    let stages = &stages.0[..count];
    let is_sum = fast(
        #[inline(always)]
        || {
            (stages.iter()).all(
                #[inline(always)]
                |stage| stage.is_sum(n),
            )
        },
    );
    let mut x = start;
    let mut is_good = true;
    match stages {
        [] => out.fill(MataReal::from_canonical_raw(start)),
        [stage] if is_sum => {
            for (out, plus) in out.iter_mut().zip(&stage.plus) {
                x += plus;
                is_good &= x.abs() <= MAX_MATA_DOUBLE;
                *out = finite(x);
            }
        }
        [stage] => {
            for (out, (times, plus)) in out.iter_mut().zip(stage.times.iter().zip(&stage.plus)) {
                let product = x * times;
                x = product + plus;
                is_good &= (product.abs() <= MAX_MATA_DOUBLE) & (x.abs() <= MAX_MATA_DOUBLE);
                *out = finite(x);
            }
        }
        stages if is_sum => {
            for (k, out) in out.iter_mut().enumerate() {
                for stage in stages {
                    x += stage.plus[k];
                    is_good &= x.abs() <= MAX_MATA_DOUBLE;
                }
                *out = finite(x);
            }
        }
        stages => {
            for (k, out) in out.iter_mut().enumerate() {
                for stage in stages {
                    let product = x * stage.times[k];
                    x = product + stage.plus[k];
                    is_good &= (product.abs() <= MAX_MATA_DOUBLE) & (x.abs() <= MAX_MATA_DOUBLE);
                }
                *out = finite(x);
            }
        }
    }
    is_good
}

/// `x`, or 0 if it is no number for Mata. Then nobody reads it.
#[inline(always)]
fn finite(x: f64) -> MataReal {
    kept(0.0, 0.0, x)
}

impl Stage {
    /// Whether a step with this change is such a sum and product.
    fn can_be(change: Change) -> bool {
        use Arithmetic::{Add, Multiply, Subtract};
        match change {
            Change::First(how) | Change::Second(how) => matches!(how, Add | Subtract | Multiply),
            Change::Becomes => true,
        }
    }

    /// Whether the first `n` passes only add something.
    #[inline(always)]
    fn is_sum(&self, n: usize) -> bool {
        (self.times[..n].iter()).fold(true, |all, &times| all & (times == 1.0))
    }

    /// False if the step is no such sum and product, or needs a missing value.
    #[inline(always)]
    fn fill(&mut self, link: &Now<'_>, n: usize) -> bool {
        use Arithmetic::{Add, Multiply, Subtract};
        use Change::{Becomes, First, Second};
        match link.change {
            First(Add) | Second(Add) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (1.0, by),
            ),
            First(Subtract) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (1.0, -by),
            ),
            Second(Subtract) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (-1.0, by),
            ),
            First(Multiply) | Second(Multiply) => self.fill_with(
                link,
                n,
                #[inline(always)]
                |by| (by, NOTHING),
            ),
            // `x * 0 + (-0)` is 0, so this is only for other numbers.
            Becomes => {
                let is_zero = (0..n).any(|k| is_nothing(link.by.at(k).to_stata_double()));
                !is_zero
                    && self.fill_with(
                        link,
                        n,
                        #[inline(always)]
                        |by| (0.0, by),
                    )
            }
            First(_) | Second(_) => false,
        }
    }

    #[inline(always)]
    fn fill_with(&mut self, link: &Now<'_>, n: usize, f: impl Fn(f64) -> (f64, f64)) -> bool {
        match (link.by, link.mask) {
            (Operand::Each(by), None) => self.fill_each(
                n,
                #[inline(always)]
                |k| by[k],
                #[inline(always)]
                |_| true,
                f,
                by.len(),
            ),
            (Operand::Same(by), None) => self.fill_each(
                n,
                #[inline(always)]
                |_| by,
                #[inline(always)]
                |_| true,
                f,
                BLOCK,
            ),
            (Operand::Each(by), Some(mask)) => self.fill_each(
                n,
                #[inline(always)]
                |k| by[k],
                #[inline(always)]
                |k| mask[k] != 0,
                f,
                by.len().min(mask.len()),
            ),
            (Operand::Same(by), Some(mask)) => self.fill_each(
                n,
                #[inline(always)]
                |_| by,
                #[inline(always)]
                |k| mask[k] != 0,
                f,
                mask.len(),
            ),
        }
    }

    #[inline(always)]
    fn fill_each(
        &mut self,
        n: usize,
        by: impl Fn(usize) -> MataReal,
        is_made: impl Fn(usize) -> bool,
        f: impl Fn(f64) -> (f64, f64),
        len: usize,
    ) -> bool {
        // The compiler needs to see that no list ends before.
        let n = n.min(len).min(BLOCK);
        let mut is_good = true;
        let (times, plus) = (&mut self.times[..n], &mut self.plus[..n]);
        for k in 0..n {
            let by = by(k).to_stata_double();
            let is_made = is_made(k);
            let (t, p) = f(by);
            times[k] = if is_made { t } else { 1.0 };
            plus[k] = if is_made { p } else { NOTHING };
            is_good &= !is_made | (by <= MAX_MATA_DOUBLE);
        }
        is_good
    }

    /// Make both changes in one step, if there is no pass that needs two.
    #[inline(always)]
    fn join(&mut self, next: &Self, n: usize) -> bool {
        let n = n.min(BLOCK);
        let (times, plus) = (&mut self.times[..n], &mut self.plus[..n]);
        let (next_times, next_plus) = (&next.times[..n], &next.plus[..n]);
        let mut can_join = true;
        for k in 0..n {
            let (is_one, is_next_one) = (times[k] == 1.0, next_times[k] == 1.0);
            let (is_zero, is_next_zero) = (is_nothing(plus[k]), is_nothing(next_plus[k]));
            can_join &= is_zero & (is_one | is_next_one) | is_next_one & is_next_zero;
        }
        if !can_join {
            return false;
        }
        for k in 0..n {
            let is_empty = (times[k] == 1.0) & is_nothing(plus[k]);
            times[k] = if is_empty { next_times[k] } else { times[k] };
            plus[k] = if is_nothing(next_plus[k]) {
                plus[k]
            } else {
                next_plus[k]
            };
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Up to 70 steps in each pass, as of inner loops that are written out.
    #[test]
    fn running_values_have_the_bits_of_single_steps() {
        use Arithmetic::{Add, Divide, Multiply, Subtract};
        use Change::{Becomes, First, Second};
        const SMALL: [f64; 8] = [1.0, 0.1, -3.7, 0.5, -1.0, -0.0, 0.0, 1e-300];
        // Three of these are too much, also if the next step takes one back.
        const LARGE: [f64; 4] = [1e16, 4e307, -4e307, 2.0];
        let mut state = 1_u64;
        let mut below = |most: usize| {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (state >> 33) as usize % most
        };
        let mut stages = Stages::default();
        // How many runs with more than three steps took the fast way: sums, and others.
        let mut fast_ones = [0; 2];
        for _ in 0..20_000 {
            let n = 1 + below(BLOCK);
            let most = [4, 12, 70][below(3)];
            let count = 1 + below(most);
            let is_sum = below(2) == 0;
            let (large, missing, masks) = (below(40), below(2_000), below(3));
            let mut number = || match below(60) {
                0 if missing == 0 => MataReal::MISSING,
                1 if large < 6 => MataReal::new(LARGE[below(4)]),
                _ => MataReal::new(SMALL[below(8)]),
            };
            let lists: Vec<Vec<MataReal>> = (0..count)
                .map(|_| (0..n).map(|_| number()).collect())
                .collect();
            let steps: Vec<(Change, Option<Vec<u64>>)> = (0..count)
                .map(|_| {
                    let change = match below(40) {
                        _ if is_sum => First(Add),
                        0..10 => Second(Add),
                        10..20 => First(Subtract),
                        20..25 => Second(Subtract),
                        25..30 => First(Multiply),
                        30..35 => Second(Multiply),
                        39 if count < 4 => First(Divide),
                        _ => Becomes,
                    };
                    let mask = (below(3) < masks).then(|| {
                        (0..n)
                            .map(|_| 0_u64.wrapping_sub(below(2) as u64))
                            .collect()
                    });
                    (change, mask)
                })
                .collect();
            let links = (steps.iter().zip(&lists)).map(|((change, mask), list)| Now {
                change: *change,
                by: match list[0].to_stata_double() == 0.5 {
                    true => Operand::Same(list[0]),
                    false => Operand::Each(list),
                },
                mask: mask.as_deref(),
            });
            let start = MataReal::new(SMALL[below(8)]);
            let mut right = Vec::new();
            let mut x = start;
            for k in 0..n {
                for link in links.clone() {
                    if link.mask.is_none_or(|mask| mask[k] != 0) {
                        x = link.change.of(x, link.by.at(k));
                    }
                }
                right.push(x);
            }
            let mut out = vec![MataReal::MISSING; n];
            let is_fast = follow_finite(links.clone(), start, &mut stages, &mut out);
            fast_ones[usize::from(is_sum)] += usize::from(is_fast && count > 3);
            follow(links, start, &mut stages, &mut out);
            let bits = |list: &[MataReal]| -> Vec<u64> {
                list.iter().map(|x| x.to_stata_double().to_bits()).collect()
            };
            assert_eq!(bits(&out), bits(&right), "{count} steps, {n} passes");
        }
        assert!(fast_ones.iter().all(|&n| n > 1_500), "{fast_ones:?}");
    }
}
