//! Lets lists of numbers that are not needed at the same time share their memory.

use std::collections::BTreeMap;

use super::{Blocks, Held, Link, Mask, Op, Subscript, Value};

/// What the lanes and masks of a step are to it.
#[derive(Clone, Copy, PartialEq)]
enum Use {
    Reads,
    /// Read again when the block is written.
    Keeps,
    Sets,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Which {
    Lane,
    Mask,
}

impl Op {
    /// Call `f` for the number of each lane and mask of the step.
    fn each(&mut self, links: &mut [Link], f: &mut impl FnMut(Which, &mut u16, Use)) {
        fn value(value: &mut Value, how: Use, f: &mut impl FnMut(Which, &mut u16, Use)) {
            if let Value::Lane(lane) = value {
                f(Which::Lane, lane, how);
            }
        }
        fn mask(mask: &mut Option<Mask>, how: Use, f: &mut impl FnMut(Which, &mut u16, Use)) {
            if let Some(mask) = mask {
                f(Which::Mask, mask, how);
            }
        }
        fn subscript(at: &mut Subscript, f: &mut impl FnMut(Which, &mut u16, Use)) {
            match at {
                Subscript::Item(at) => value(at, Use::Reads, f),
                Subscript::Cell(row, col) => {
                    value(row, Use::Reads, f);
                    value(col, Use::Reads, f);
                }
            }
        }
        use Use::{Keeps, Reads, Sets};
        match self {
            Self::Count {
                before, after, by, ..
            } => {
                value(by, Reads, f);
                f(Which::Lane, before, Sets);
                f(Which::Lane, after, Sets);
            }
            Self::Arithmetic { dst, a, b, .. } => {
                value(a, Reads, f);
                value(b, Reads, f);
                f(Which::Lane, dst, Sets);
            }
            Self::Negate { dst, from } => {
                value(from, Reads, f);
                f(Which::Lane, dst, Sets);
            }
            Self::Load {
                dst,
                access,
                mask: here,
            } => {
                subscript(&mut access.at, f);
                mask(here, Reads, f);
                f(Which::Lane, dst, Sets);
            }
            Self::Size {
                dst, mask: here, ..
            } => {
                mask(here, Keeps, f);
                f(Which::Lane, dst, Sets);
            }
            Self::Call {
                dst,
                x,
                y,
                mask: here,
                ..
            } => {
                value(x, Reads, f);
                if let Some(y) = y {
                    value(y, Reads, f);
                }
                mask(here, Keeps, f);
                f(Which::Lane, dst, Sets);
            }
            Self::Number { dst, from } => {
                f(Which::Mask, from, Reads);
                f(Which::Lane, dst, Sets);
            }
            Self::Choose {
                dst,
                mask: here,
                new,
                old,
            } => {
                f(Which::Mask, here, Reads);
                value(new, Reads, f);
                value(old, Reads, f);
                f(Which::Lane, dst, Sets);
            }
            Self::Running {
                dst, links: range, ..
            } => {
                for link in &mut links[range.0 as usize..range.1 as usize] {
                    value(&mut link.by, Reads, f);
                    mask(&mut link.mask, Reads, f);
                }
                f(Which::Lane, dst, Sets);
            }
            Self::Compare { dst, a, b, .. } => {
                value(a, Reads, f);
                value(b, Reads, f);
                f(Which::Mask, dst, Sets);
            }
            Self::Record {
                dst, x, mask: here, ..
            } => {
                value(x, Reads, f);
                mask(here, Reads, f);
                f(Which::Mask, dst, Sets);
            }
            Self::Truth { dst, from } => {
                value(from, Reads, f);
                f(Which::Mask, dst, Sets);
            }
            Self::Not { dst, from } => {
                f(Which::Mask, from, Reads);
                f(Which::Mask, dst, Sets);
            }
            Self::Both { dst, a, b } | Self::Either { dst, a, b } => {
                f(Which::Mask, a, Reads);
                f(Which::Mask, b, Reads);
                f(Which::Mask, dst, Sets);
            }
            Self::Stay { a, b, .. } => {
                value(a, Reads, f);
                value(b, Reads, f);
            }
            Self::Leave { mask } | Self::Skip { mask, .. } => f(Which::Mask, mask, Reads),
            Self::Store {
                from,
                access,
                mask: here,
                ..
            } => {
                subscript(&mut access.at, f);
                value(from, Keeps, f);
                mask(here, Keeps, f);
            }
            Self::Change {
                read,
                written,
                links: range,
                scratch,
                mask: here,
            } => {
                subscript(&mut read.at, f);
                subscript(&mut written.at, f);
                for link in &mut links[range.0 as usize..range.1 as usize] {
                    value(&mut link.by, Keeps, f);
                }
                mask(here, Keeps, f);
                f(Which::Lane, scratch, Keeps);
            }
        }
    }
}

impl Blocks {
    /// Let values share a lane when the first one is no longer needed: fewer lanes stay in the
    /// fastest memory.
    pub(super) fn share_lanes(&mut self) {
        let end = self.ops.len();
        let mut last = BTreeMap::new();
        for (at, op) in self.ops.iter_mut().enumerate() {
            op.each(&mut self.links, &mut |which, number, how| {
                let until = if how == Use::Keeps { end } else { at };
                let last = last.entry((which, *number)).or_insert(until);
                *last = until.max(*last);
            });
        }
        for value in &self.ends {
            match value.held {
                Held::Number(Value::Lane(lane)) => last.insert((Which::Lane, lane), end),
                Held::Condition(mask) => last.insert((Which::Mask, mask), end),
                Held::Number(_) => None,
            };
            if let Some(mask) = value.mask {
                last.insert((Which::Mask, mask), end);
            }
        }

        // Where the passes meet is found out at the end, and how many the inner loops have made.
        let meetings = (self.meetings.iter()).flat_map(|m| [m.reads, m.writes]);
        for mask in meetings.chain(self.inner.iter().copied()) {
            last.extend(mask.map(|mask| ((Which::Mask, mask), end)));
        }

        let mut shared: BTreeMap<(Which, u16), u16> = BTreeMap::new();
        let mut free = [Vec::new(), Vec::new()];
        let mut counts = [0u16; 2];
        let new = |which: Which, free: &mut [Vec<u16>; 2], counts: &mut [u16; 2]| {
            free[which as usize].pop().unwrap_or_else(|| {
                counts[which as usize] += 1;
                counts[which as usize] - 1
            })
        };
        for (at, op) in self.ops.iter_mut().enumerate() {
            let mut ended = Vec::new();
            op.each(&mut self.links, &mut |which, number, _| {
                let old = (which, *number);
                let place =
                    *(shared.entry(old)).or_insert_with(|| new(which, &mut free, &mut counts));
                if last[&old] <= at && !ended.contains(&(which, place)) {
                    ended.push((which, place));
                }
                *number = place;
            });
            for (which, place) in ended {
                free[which as usize].push(place);
            }
        }
        for end in &mut self.ends {
            if let Held::Number(Value::Lane(lane)) = &mut end.held {
                *lane = shared[&(Which::Lane, *lane)];
            }
            if let Held::Condition(mask) = &mut end.held {
                *mask = shared[&(Which::Mask, *mask)];
            }
            if let Some(mask) = &mut end.mask {
                *mask = shared[&(Which::Mask, *mask)];
            }
        }
        let meetings = (self.meetings.iter_mut()).flat_map(|m| [&mut m.reads, &mut m.writes]);
        for mask in meetings.chain(&mut self.inner) {
            *mask = mask.map(|mask| shared[&(Which::Mask, mask)]);
        }
        [self.lanes, self.masks] = counts;
    }
}
