//! What must hold for a list of steps, whatever was moved, joined or left out on the way to it. Debug
//! and test builds check it for every list that is going to run.

use super::BlockLoop;
use crate::number_loops::{Do, Holds, Place};

/// The temporary registers that the bytecode reads after each exit, and where their numbers are.
pub(crate) type Needs = Vec<Vec<(u16, Option<Place>)>>;

/// The places that have a number.
#[derive(Clone, PartialEq)]
struct Written(Vec<u64>);

impl Written {
    fn has(&self, place: Place) -> bool {
        self.0[place as usize / 64] & 1 << (place % 64) != 0
    }

    fn add(&mut self, place: Place) {
        self.0[place as usize / 64] |= 1 << (place % 64);
    }
}

/// Every number that a step reads has been written on every way to it. So has every register that
/// the bytecode reads after an exit.
///
/// The next pass of a loop knows nothing of this one: at the end of a pass, the temporary numbers are
/// gone. Only the size of a matrix stays, and what the bytecode would read there.
pub(crate) fn check_steps(steps: &[Do], blocks: &[BlockLoop], numbers: &[Holds], needs: &Needs) {
    let mut start = Written(vec![0; numbers.len().div_ceil(64)]);
    for (at, holds) in numbers.iter().enumerate() {
        if *holds != Holds::Temporary {
            start.add(at as Place);
        }
    }
    let sizes = steps.iter().filter(|step| matches!(step, Do::Size { .. }));
    let mut stays = start.clone();
    (sizes.filter_map(Do::changes)).for_each(|place| stays.add(place));
    let next_pass = |here: &Written, exit: u16| {
        let mut stays = stays.clone();
        let needed = needs[exit as usize].iter().filter_map(|&(_, place)| place);
        needed.for_each(|place| stays.add(place));
        Written(here.0.iter().zip(&stays.0).map(|(a, b)| a & b).collect())
    };
    let mut written: Vec<Option<Written>> = vec![None; steps.len()];
    let mut open = vec![(0, start)];
    while let Some((at, mut here)) = open.pop() {
        if let Some(before) = &written[at] {
            here.0.iter_mut().zip(&before.0).for_each(|(a, b)| *a &= b);
            if here == *before {
                continue;
            }
        }
        written[at] = Some(here.clone());
        let step = steps[at];
        for part in step.parts() {
            if let Do::Back { exit, .. }
            | Do::Count { exit }
            | Do::Again { exit, .. }
            | Do::Next { exit, .. } = part
            {
                here = next_pass(&here, exit);
            }
            for place in part.reads() {
                assert!(here.has(place), "{step:?} reads a place without a number");
            }
            let block = match part {
                Do::Blocks { which } => Some(&blocks[which as usize]),
                _ => blocks.iter().find(|lp| Some(lp.exit) == part.exit()),
            };
            for &(reg, place) in part
                .exit()
                .or(block.map(|lp| lp.exit))
                .map_or(&[][..], |exit| &needs[exit as usize])
            {
                assert!(
                    place.is_some_and(|place| here.has(place)),
                    "{step:?} leaves without a number for register {reg}"
                );
            }
            // After a block of passes, and to one after a pass.
            open.extend(block.map(|lp| (lp.start as usize, next_pass(&here, lp.exit))));
            part.changes().into_iter().for_each(|place| here.add(place));
        }
        if let Some(to) = step.to() {
            open.push((to as usize, here.clone()));
        }
        if !matches!(step, Do::Leave { .. } | Do::Jump { .. } | Do::Back { .. }) {
            open.push((at + 1, here));
        }
    }
}

/// The same for a pass with the inner loops written out. Some of its jumps lead `outside`.
pub(super) fn check_pass(pass: &[Do], numbers: &[Holds], outside: u32) {
    let mut steps = pass.to_vec();
    for step in &mut steps {
        match step.target() {
            Some(to) if *to == outside => *to = pass.len() as u32,
            _ => {}
        }
    }
    steps.push(Do::Leave { exit: 0 });
    let exits = steps.iter().filter_map(|step| step.exit()).max();
    let nothing = vec![Vec::new(); usize::from(exits.unwrap_or(0)) + 1];
    check_steps(&steps, &[], numbers, &nothing);
}

/// The steps of `new` do the same as those of `old`, one after the other, and lead to the same ones.
/// `starts` are the first steps of blocks in both.
pub(super) fn check_joined(old: &[Do], new: &[Do], starts: impl Iterator<Item = (u32, u32)>) {
    let mut starts: Vec<(u32, u32)> = starts.collect();
    let mut same = |old: Do, new: Do| {
        starts.extend(old.to().zip(new.to()));
        assert_eq!(
            old.without_target(),
            new.without_target(),
            "a step was joined to another one"
        );
    };
    // The old step that each new one begins with.
    let mut begins = Vec::new();
    let mut at = 0;
    let mut behind = None;
    for &step in new {
        begins.push(at as u32);
        if let Some(to) = behind.take() {
            same(Do::Jump { to }, step);
            at += 1;
        } else if let (Do::Jump { to }, Do::Next { .. } | Do::Again { .. }) = (old[at], step) {
            // The end of a pass stands here instead of the jump to it, and one behind it follows.
            same(old[to as usize], step);
            behind = Some(to + 1);
        } else {
            for part in step.parts() {
                same(old[at], part);
                at += 1;
            }
        }
    }
    assert_eq!(at, old.len(), "a step was left out");
    for (old, new) in starts {
        assert_eq!(begins[new as usize], old, "a jump leads to another step");
    }
}

impl Do {
    /// Where the loop goes on in the bytecode if it stops at this step.
    fn exit(self) -> Option<u16> {
        match self {
            Self::Cell { exit, .. }
            | Self::Item { exit, .. }
            | Self::OwnCell { exit, .. }
            | Self::OwnItem { exit, .. }
            | Self::SetCell { exit, .. }
            | Self::SetItem { exit, .. }
            | Self::Size { exit, .. }
            | Self::CallOne { exit, .. }
            | Self::CallTwo { exit, .. }
            | Self::Back { exit, .. }
            | Self::Count { exit }
            | Self::Again { exit, .. }
            | Self::Next { exit, .. }
            | Self::Leave { exit } => Some(exit),
            _ => None,
        }
    }

    /// The step without what [`check_joined`] compares for all steps together. The two numbers of a
    /// sum or product can stand in any order.
    fn without_target(mut self) -> Self {
        if let Some(to) = self.target() {
            *to = 0;
        }
        if let Self::Add { a, b, .. } | Self::Multiply { a, b, .. } = &mut self
            && a > b
        {
            std::mem::swap(a, b);
        }
        self
    }

    /// The two steps that this one does at once, or only itself.
    fn parts(self) -> Vec<Self> {
        let both = match self {
            Self::CopyTwo {
                dst,
                from,
                second,
                second_from,
            } => [
                Self::Copy { dst, from },
                Self::Copy {
                    dst: second,
                    from: second_from,
                },
            ],
            Self::OwnItemBefore {
                dst,
                a,
                b,
                value,
                matrix,
                exit,
            } => [
                Self::Subtract { dst: value, a, b },
                Self::OwnItem {
                    dst,
                    matrix,
                    at: value,
                    exit,
                },
            ],
            Self::AddItem {
                dst,
                a,
                value,
                matrix,
                at,
                exit,
            } => [
                Self::Item {
                    dst: value,
                    matrix,
                    at,
                    exit,
                },
                Self::Add { dst, a, b: value },
            ],
            Self::MultiplyItem {
                dst,
                a,
                value,
                matrix,
                at,
                exit,
            } => [
                Self::Item {
                    dst: value,
                    matrix,
                    at,
                    exit,
                },
                Self::Multiply { dst, a, b: value },
            ],
            Self::AddCell {
                dst,
                a,
                value,
                matrix,
                row,
                col,
                exit,
            } => [
                Self::Cell {
                    dst: value,
                    matrix,
                    row,
                    col,
                    exit,
                },
                Self::Add { dst, a, b: value },
            ],
            Self::MultiplyCell {
                dst,
                a,
                value,
                matrix,
                row,
                col,
                exit,
            } => [
                Self::Cell {
                    dst: value,
                    matrix,
                    row,
                    col,
                    exit,
                },
                Self::Multiply { dst, a, b: value },
            ],
            Self::AddProduct {
                dst,
                a,
                value,
                b,
                c,
            } => [
                Self::Multiply {
                    dst: value,
                    a: b,
                    b: c,
                },
                Self::Add { dst, a, b: value },
            ],
            Self::AddUnless {
                how,
                dst,
                a,
                b,
                limit,
                to,
            } => [
                Self::Add { dst, a, b },
                Self::UnlessCompare {
                    how,
                    a: dst,
                    b: limit,
                    to,
                },
            ],
            Self::ItemUnless {
                how,
                dst,
                matrix,
                at,
                limit,
                exit,
                to,
            } => [
                Self::Item {
                    dst,
                    matrix,
                    at,
                    exit,
                },
                Self::UnlessCompare {
                    how,
                    a: dst,
                    b: limit,
                    to,
                },
            ],
            Self::UnlessBoth {
                how,
                a,
                b,
                second,
                c,
                d,
                to,
            } => [
                Self::UnlessCompare { how, a, b, to },
                Self::UnlessCompare {
                    how: second,
                    a: c,
                    b: d,
                    to,
                },
            ],
            step => return vec![step],
        };
        both.to_vec()
    }
}
