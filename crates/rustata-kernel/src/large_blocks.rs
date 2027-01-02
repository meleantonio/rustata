//! Large blocks of memory that wait for their next use.
//!
//! A column of some million rows has a mapping of its own (see [`crate::heap`]). Given
//! back to the kernel and fetched again by the next statement, it costs one page fault per 4 KB,
//! which takes longer than most work on the column. So a freed block stays here, and the next
//! request gets it.
//!
//! The kept blocks never raise the most memory that blocks from [`COUNTED`] on have needed at one
//! time, and they are never more than [`ALWAYS_ALLOWED`] or than the blocks in use. Blocks that are
//! [set aside](LargeBlocks::set_aside) do not count for either, and when memory is short,
//! [they go first](LargeBlocks::make_way).

use std::alloc::{GlobalAlloc as _, Layout, System};
use std::cell::UnsafeCell;
use std::fmt;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// From this size on, a block has a mapping of its own.
const LARGE: usize = 16 << 20;

/// From this size on, a block counts as memory in use, for which waiting blocks have to make room.
const COUNTED: usize = 1 << 20;

/// No system has a block of this size, and a request for it is not counted. With 32-bit addresses this
/// is less than [`COUNTED`], and no block is kept.
const IMPOSSIBLE: usize = usize::MAX >> 17;

/// Kept even if fewer bytes are in use.
const ALWAYS_ALLOWED: usize = 256 << 20;

/// More blocks in use than this are a reason to look how much memory is free.
const MUCH: usize = 64 << 20;

/// The most blocks that wait.
const PLACES: usize = 32;

/// Everything about the large blocks of one allocator.
pub(crate) struct LargeBlocks {
    is_on: AtomicBool,
    in_use: AtomicUsize,
    /// Those of [`Self::in_use`] that are set aside.
    aside: AtomicUsize,
    /// Without those.
    most_in_use: AtomicUsize,
    /// See [`LargeBlocks::growth`].
    known: AtomicUsize,
    is_locked: AtomicBool,
    kept: UnsafeCell<Kept>,
}

/// The waiting blocks, the oldest first.
struct Kept {
    count: usize,
    bytes: usize,
    blocks: [Block; PLACES],
}

#[derive(Clone, Copy)]
struct Block {
    start: *mut u8,
    size: usize,
}

/// The place of a block with results that may be of use later.
pub(crate) struct Place<'a> {
    list: &'a LargeBlocks,
    size: usize,
}

/// What is in such a block.
#[derive(Debug)]
pub(crate) struct SetAside<'a, T> {
    /// It goes before the block: one that is freed while it still counts as set aside lets more blocks
    /// wait than there may be.
    _place: Place<'a>,
    results: T,
}

impl<'a> Place<'a> {
    pub(crate) const fn with<T>(self, results: T) -> SetAside<'a, T> {
        SetAside {
            _place: self,
            results,
        }
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.list.aside.fetch_sub(self.size, Ordering::Relaxed);
    }
}

impl fmt::Debug for Place<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bytes", self.size)
    }
}

impl<T> Deref for SetAside<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.results
    }
}

// SAFETY: `kept` is only used while `is_locked` is held, and a waiting block belongs to nobody else.
unsafe impl Sync for LargeBlocks {}

impl Kept {
    fn remove(&mut self, place: usize) -> Block {
        let block = self.blocks[place];
        self.blocks.copy_within(place + 1..self.count, place);
        self.count -= 1;
        self.bytes -= block.size;
        block
    }

    /// The smallest block that is large enough, but not one that would lose more than half of its
    /// pages. Else the largest one, if it `may_grow`, which needs no copy.
    fn best_for(&self, size: usize, may_grow: bool) -> Option<usize> {
        let blocks = &self.blocks[..self.count];
        let places = || blocks.iter().map(|block| block.size).enumerate();
        let largest = || {
            places()
                .filter(|&(_, kept)| may_grow && kept < size)
                .max_by_key(|&(_, kept)| kept)
        };
        places()
            .filter(|&(_, kept)| kept >= size && kept / 2 <= size)
            .min_by_key(|&(_, kept)| kept)
            .or_else(largest)
            .map(|(place, _)| place)
    }
}

impl LargeBlocks {
    pub(crate) const fn new() -> Self {
        let nothing = Block {
            start: std::ptr::null_mut(),
            size: 0,
        };
        Self {
            is_on: AtomicBool::new(false),
            in_use: AtomicUsize::new(0),
            aside: AtomicUsize::new(0),
            most_in_use: AtomicUsize::new(0),
            known: AtomicUsize::new(0),
            is_locked: AtomicBool::new(false),
            kept: UnsafeCell::new(Kept {
                count: 0,
                bytes: 0,
                blocks: [nothing; PLACES],
            }),
        }
    }

    pub(crate) fn turn_on(&self) {
        self.is_on.store(true, Ordering::Relaxed);
    }

    /// Whether this list wants to know of a block: only plain blocks can change their size without a
    /// copy.
    #[inline]
    pub(crate) fn takes(&self, size: usize, align: usize) -> bool {
        (COUNTED..IMPOSSIBLE).contains(&size) && align <= 16 && self.is_on.load(Ordering::Relaxed)
    }

    /// Runs `work` on the waiting blocks. None while another thread does so: nobody waits here, and
    /// the caller then asks the system.
    fn with_kept<T>(&self, work: impl FnOnce(&mut Kept) -> T) -> Option<T> {
        if self.is_locked.swap(true, Ordering::Acquire) {
            return None;
        }
        // SAFETY: `is_locked` was free, so that no other reference exists. `work` never allocates.
        let result = work(unsafe { &mut *self.kept.get() });
        self.is_locked.store(false, Ordering::Release);
        Some(result)
    }

    /// [`Self::with_kept`], but waits for the other thread, which holds the list for some
    /// nanoseconds.
    fn wait_for_kept<T>(&self, work: impl Fn(&mut Kept) -> T) -> T {
        loop {
            if let Some(result) = self.with_kept(&work) {
                return result;
            }
            std::thread::yield_now();
        }
    }

    /// Says that a block of `size` bytes, which comes now, holds results for later. What waits is
    /// for the work, and that needs as much as before: nothing has to make room for this block.
    pub(crate) fn set_aside(&self, size: usize) -> Place<'_> {
        let size = if self.takes(size, 1) { size } else { 0 };
        self.aside.fetch_add(size, Ordering::Relaxed);
        Place { list: self, size }
    }

    /// The bytes in use, without those that are set aside.
    fn in_use_now(&self) -> usize {
        let aside = self.aside.load(Ordering::Relaxed);
        self.in_use.load(Ordering::Relaxed).saturating_sub(aside)
    }

    /// The bytes that may wait now.
    fn allowed(&self) -> usize {
        let in_use = self.in_use_now();
        let most = self.most_in_use.load(Ordering::Relaxed);
        in_use.max(ALWAYS_ALLOWED).min(most.saturating_sub(in_use))
    }

    fn count_new(&self, size: usize) {
        self.in_use.fetch_add(size, Ordering::Relaxed);
        let in_use = self.in_use_now();
        self.most_in_use.fetch_max(in_use, Ordering::Relaxed);
    }

    /// Makes room for `size` more bytes. They only count as the most in use once they are there.
    pub(crate) fn make_room(&self, size: usize) {
        self.in_use.fetch_add(size, Ordering::Relaxed);
        self.shrink_to(self.allowed());
        self.count_freed(size);
    }

    fn count_freed(&self, size: usize) {
        let less = |in_use: usize| Some(in_use.saturating_sub(size));
        let before = self
            .in_use
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, less);
        if let Ok(before) = before {
            let in_use = before.saturating_sub(size);
            self.known.fetch_min(in_use, Ordering::Relaxed);
        }
    }

    /// By how many bytes the blocks in use have grown since the last answer, or since there were
    /// fewer. `None` if that is not much.
    pub(crate) fn growth(&self) -> Option<usize> {
        let in_use = self.in_use.load(Ordering::Relaxed);
        let growth = in_use.saturating_sub(self.known.load(Ordering::Relaxed));
        (growth >= MUCH).then(|| {
            self.known.store(in_use, Ordering::Relaxed);
            growth
        })
    }

    /// Calls `release` if the blocks have grown much and fewer than `reserve` bytes would be `free`
    /// after as much again. True if that has let go of something. Its blocks are not for the work: they
    /// go back to the system with those that wait.
    pub(crate) fn make_way(
        &self,
        reserve: usize,
        free: impl FnOnce() -> Option<usize>,
        release: impl FnOnce() -> bool,
    ) -> bool {
        let Some(growth) = self.growth() else {
            return false;
        };
        let needed = growth.saturating_add(reserve);
        let has_released = free().is_some_and(|free| free < needed) && release();
        if has_released {
            self.give_back();
        }
        has_released
    }

    /// Gives the oldest blocks back until at most `allowed` bytes wait. True if it gave any back.
    fn shrink_to(&self, allowed: usize) -> bool {
        let mut gave_back = false;
        let too_many = |kept: &mut Kept| (kept.bytes > allowed).then(|| kept.remove(0));
        while let Some(block) = self.wait_for_kept(too_many) {
            // SAFETY: the block came from `System` and has just left the list.
            unsafe { System.dealloc(block.start, layout(block.size)) };
            gave_back = true;
        }
        gave_back
    }

    /// Gives all waiting blocks back. True if there was one.
    pub(crate) fn give_back(&self) -> bool {
        self.shrink_to(0)
    }

    /// A block of `size` bytes, full of zeros if `zeroed`, or null.
    #[cold]
    #[inline(never)]
    pub(crate) fn allocate(&self, size: usize, zeroed: bool) -> *mut u8 {
        // Bytes that the system adds are zero without being written.
        let take = |kept: &mut Kept| Some(kept.remove(kept.best_for(size, !zeroed)?));
        let taken = (size >= LARGE).then(|| self.with_kept(take)).flatten();
        let taken = taken.flatten().and_then(|block| resize(block, size));
        self.make_room(size);
        // SAFETY: a taken block has `size` bytes, and `size` is not zero.
        let start = unsafe {
            match taken {
                Some(start) => {
                    if zeroed {
                        // All of it: a block that shrank has old contents behind its end, too.
                        start.write_bytes(0, size);
                    }
                    start
                }
                None if zeroed => System.alloc_zeroed(layout(size)),
                None => System.alloc(layout(size)),
            }
        };
        if !start.is_null() {
            self.count_new(size);
        }
        start
    }

    /// Takes a block back that is no longer in use.
    ///
    /// # Safety
    /// The block came from `System` with `size` bytes and an alignment of at most 16, and nobody
    /// uses it any more.
    #[cold]
    #[inline(never)]
    pub(crate) unsafe fn free(&self, start: *mut u8, size: usize) {
        self.count_freed(size);
        let allowed = self.allowed();
        let keep = |kept: &mut Kept| {
            let fits = (LARGE..=allowed).contains(&size) && kept.count < PLACES;
            if fits {
                kept.blocks[kept.count] = Block { start, size };
                kept.count += 1;
                kept.bytes += size;
            }
            fits
        };
        if self.with_kept(keep) != Some(true) {
            // SAFETY: the caller hands the block over.
            unsafe { System.dealloc(start, layout(size)) };
        }
        self.shrink_to(self.allowed());
    }

    /// Counts a block that `System` has made larger or smaller, or new if it had 0 bytes `before`.
    #[cold]
    #[inline(never)]
    pub(crate) fn resized(&self, before: usize, after: usize) {
        if before >= COUNTED {
            self.count_freed(before);
        }
        if after >= COUNTED {
            self.count_new(after);
        }
        self.shrink_to(self.allowed());
    }
}

/// The start of `block` with `size` bytes. If that fails, the block goes back to the system.
fn resize(block: Block, size: usize) -> Option<*mut u8> {
    if block.size == size {
        return Some(block.start);
    }
    // SAFETY: the block came from `System` with this layout, and `size` is not zero.
    let start = unsafe { System.realloc(block.start, layout(block.size), size) };
    if start.is_null() {
        // SAFETY: a failed `realloc` leaves the block as it was.
        unsafe { System.dealloc(block.start, layout(block.size)) };
        return None;
    }
    Some(start)
}

/// The layout with which `System` knows a waiting block.
fn layout(size: usize) -> Layout {
    // SAFETY: 16 is a power of two, and `size` was part of a valid layout.
    unsafe { Layout::from_size_align_unchecked(size, 16) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    /// A list of its own, with `most` bytes used before.
    fn list(most: usize) -> LargeBlocks {
        let list = LargeBlocks::new();
        list.turn_on();
        list.count_new(most);
        list.count_freed(most);
        list
    }

    /// A block of the list, which gets it back in the end.
    struct Block<'a>(&'a LargeBlocks, *mut u8, usize);

    impl<'a> Block<'a> {
        /// With so many MB, all zero.
        fn new(list: &'a LargeBlocks, size: usize) -> Self {
            Self(list, list.allocate(size * MB, true), size * MB)
        }
    }

    impl Drop for Block<'_> {
        fn drop(&mut self) {
            // SAFETY: the block came from the list with this size, and nobody else uses it.
            unsafe { self.0.free(self.1, self.2) };
        }
    }

    /// The sizes of the waiting blocks in MB, the oldest first.
    fn waiting(list: &LargeBlocks) -> Vec<usize> {
        let sizes = |kept: &mut Kept| {
            let blocks = &kept.blocks[..kept.count];
            let bytes: usize = blocks.iter().map(|block| block.size).sum();
            assert_eq!(kept.bytes, bytes);
            blocks.iter().map(|block| block.size / MB).collect()
        };
        list.with_kept(sizes).unwrap()
    }

    /// Allocates blocks of these sizes in MB, and frees them in the same order.
    fn use_blocks(list: &LargeBlocks, sizes: &[usize]) {
        let blocks: Vec<_> = sizes
            .iter()
            .map(|size| (list.allocate(size * MB, false), size * MB))
            .collect();
        for (block, size) in blocks {
            assert!(!block.is_null());
            // SAFETY: the block has `size` bytes, and nobody uses it.
            unsafe { list.free(block, size) };
        }
    }

    #[test]
    fn a_freed_block_serves_the_next_request() {
        let list = list(200 * MB);
        let first = list.allocate(40 * MB, false);
        // SAFETY: the block has 40 MB, and nobody else uses it.
        unsafe {
            first.add(40 * MB - 1).write(7);
            list.free(first, 40 * MB);
        }
        assert_eq!(waiting(&list), [40]);
        let second = list.allocate(40 * MB, false);
        assert_eq!(second, first);
        // SAFETY: as above.
        unsafe {
            assert_eq!(second.add(40 * MB - 1).read(), 7);
            list.free(second, 40 * MB);
        }
        assert!(list.give_back());
        assert!(!list.give_back());
        assert!(waiting(&list).is_empty());
    }

    #[test]
    fn zeros_are_zeros_after_every_change_of_the_size() {
        for sizes in [
            [20 * MB, 20 * MB, 20 * MB],
            [20 * MB, 30 * MB, 30 * MB],
            [30 * MB, 20 * MB, 20 * MB],
            // The last page of a block that shrinks keeps its contents behind the new end.
            [40 * MB, 20 * MB + 5, 20 * MB + 3000],
            [40 * MB, 20 * MB + 5, 24 * MB],
        ] {
            let list = list(300 * MB);
            for (i, size) in sizes.into_iter().enumerate() {
                let is_last = i == 2;
                let block = list.allocate(size, is_last);
                // SAFETY: the block has `size` bytes, and nobody else uses it. It is only read after
                // it has been filled with zeros.
                unsafe {
                    if is_last {
                        let bytes = std::slice::from_raw_parts(block, size);
                        assert!(bytes.iter().all(|&byte| byte == 0), "{sizes:?}");
                    }
                    block.write_bytes(255, size);
                    list.free(block, size);
                }
            }
            list.give_back();
        }
    }

    #[test]
    fn a_block_grows_and_shrinks_with_its_contents() {
        for (before, after) in [(20, 30), (30, 20), (16, 200)] {
            let list = list(300 * MB);
            let block = list.allocate(before * MB, false);
            // SAFETY: the block has `before` MB, and nobody else uses it.
            unsafe {
                block.write_bytes(255, before * MB);
                list.free(block, before * MB);
            }
            let block = list.allocate(after * MB, false);
            assert!(waiting(&list).is_empty());
            // SAFETY: the block has `after` MB, of which the first ones were written above.
            unsafe {
                let old = std::slice::from_raw_parts(block, before.min(after) * MB);
                assert!(old.iter().all(|&byte| byte == 255));
                list.free(block, after * MB);
            }
            list.give_back();
        }
    }

    #[test]
    fn waiting_blocks_never_raise_the_most_in_use() {
        let list = list(0);
        use_blocks(&list, &[20, 20, 20]);
        assert_eq!(waiting(&list), [20, 20, 20]);
        // 50 MB in use and 20 MB waiting are more than the 60 MB of the start.
        let large = list.allocate(50 * MB, false);
        assert!(waiting(&list).is_empty());
        // SAFETY: the block has 50 MB, and nobody uses it.
        unsafe { list.free(large, 50 * MB) };
        list.give_back();
    }

    /// They neither make waiting blocks go nor let more blocks wait.
    #[test]
    fn blocks_that_are_set_aside_do_not_count() {
        let list = list(0);
        use_blocks(&list, &[40, 40]);
        for _ in 0..3 {
            let place = list.set_aside(18 * MB);
            // Zeros, for which nobody takes a larger block.
            let block = place.with(Block::new(&list, 18));
            assert_eq!(waiting(&list), [40, 40]);
            assert_eq!(list.allowed(), 80 * MB);
            drop(block);
            // Now it waits itself, in the place of an older one.
            assert_eq!(waiting(&list), [40, 18]);
            list.give_back();
            use_blocks(&list, &[40, 40]);
        }
        let block = list.allocate(18 * MB, true);
        assert_eq!(waiting(&list), [40]);
        // SAFETY: as above.
        unsafe { list.free(block, 18 * MB) };
        list.give_back();
        // Small blocks are not counted in the first place.
        assert_eq!(list.set_aside(COUNTED - 1).size, 0);
        assert_eq!(list.in_use_now(), 0);
    }

    #[test]
    fn a_block_is_no_longer_set_aside_when_it_goes() {
        let list = list(0);
        let work = Block::new(&list, 40);
        let results = list.set_aside(40 * MB).with(Block::new(&list, 40));
        // With it more would wait or be in use than the work has ever needed.
        drop(results);
        assert!(waiting(&list).is_empty());
        drop(work);
        assert_eq!(waiting(&list), [40]);
        list.give_back();
    }

    /// When memory is short, what nobody keeps any more goes back to the system and does not wait.
    #[test]
    fn what_makes_way_does_not_wait() {
        let list = list(1000 * MB);
        let results = [20, 40].map(|size| {
            let place = list.set_aside(size * MB);
            place.with(Block::new(&list, size))
        });
        let never = || -> bool { panic!("there is enough") };
        // It has grown by less than what counts.
        assert!(!list.make_way(10 * MB, || Some(0), never));
        list.count_new(MUCH);
        let growth = 60 * MB + MUCH;
        assert!(!list.make_way(10 * MB, || Some(growth + 10 * MB), never));
        list.count_new(MUCH);
        assert!(!list.make_way(10 * MB, || None, never));
        list.count_new(MUCH);
        assert!(!list.make_way(10 * MB, || Some(0), || false));
        list.count_new(MUCH);
        let release = || {
            drop(results);
            // They would wait for the work otherwise.
            assert_eq!(waiting(&list), [20, 40]);
            true
        };
        assert!(list.make_way(10 * MB, || Some(MUCH + 10 * MB - 1), release));
        assert!(waiting(&list).is_empty());
        list.count_freed(4 * MUCH);
        assert_eq!(
            (list.in_use_now(), list.in_use.load(Ordering::Relaxed)),
            (0, 0)
        );
    }

    #[test]
    fn few_bytes_wait_while_few_are_in_use() {
        let list = list(4096 * MB);
        assert_eq!(list.allowed(), ALWAYS_ALLOWED);
        list.count_new(1024 * MB);
        assert_eq!(list.allowed(), 1024 * MB);
        list.count_new(2048 * MB);
        assert_eq!(list.allowed(), 1024 * MB);
        list.count_freed(3072 * MB);
        use_blocks(&list, &[16; 20]);
        assert_eq!(waiting(&list), [16; 16]);
        list.give_back();
    }

    #[test]
    fn growth_is_told_once() {
        let list = list(0);
        list.count_new(MUCH - 1);
        assert_eq!(list.growth(), None);
        // Many small steps count like a large one.
        list.count_new(1);
        assert_eq!(list.growth(), Some(MUCH));
        assert_eq!(list.growth(), None);
        list.count_new(3 * MUCH);
        assert_eq!(list.growth(), Some(3 * MUCH));
        // What was given back in between is new again.
        list.count_freed(2 * MUCH);
        assert_eq!(list.growth(), None);
        list.count_new(MUCH);
        assert_eq!(list.growth(), Some(MUCH));
        list.make_room(5 * MUCH);
        assert_eq!(list.growth(), None);
    }

    #[test]
    fn a_block_of_another_size_is_left_alone() {
        let list = list(1000 * MB);
        use_blocks(&list, &[100]);
        // Far smaller, and larger but full of zeros.
        for (size, zeroed) in [(20, false), (120, true)] {
            let block = list.allocate(size * MB, zeroed);
            assert_eq!(waiting(&list), [100]);
            // SAFETY: the block has `size` MB, and nobody uses it.
            unsafe { System.dealloc(block, layout(size * MB)) };
        }
        list.give_back();
    }

    #[test]
    fn nothing_waits_before_the_list_is_on() {
        let list = LargeBlocks::new();
        assert!(!list.takes(LARGE, 8));
        list.turn_on();
        assert!(list.takes(LARGE, 8) && list.takes(LARGE, 16));
        assert!(list.takes(COUNTED, 8) && !list.takes(COUNTED - 1, 8));
        assert!(!list.takes(LARGE, 64) && !list.takes(isize::MAX as usize, 1));
    }

    #[test]
    fn a_request_that_fails_leaves_no_trace() {
        let list = list(100 * MB);
        use_blocks(&list, &[40]);
        assert!(list.allocate(IMPOSSIBLE - 1, false).is_null());
        assert!(list.allocate(IMPOSSIBLE - 1, true).is_null());
        assert_eq!(list.in_use.load(Ordering::Relaxed), 0);
        assert_eq!(list.most_in_use.load(Ordering::Relaxed), 100 * MB);
        assert!(waiting(&list).is_empty());
    }

    #[test]
    fn waiting_blocks_make_room_for_smaller_ones_that_do_not_wait() {
        let list = list(0);
        use_blocks(&list, &[60, 60]);
        assert_eq!(waiting(&list), [60, 60]);
        // Each of them takes the place of a large block that waited.
        let small: Vec<_> = (0..8).map(|_| list.allocate(10 * MB, false)).collect();
        assert_eq!(waiting(&list), Vec::<usize>::new());
        for block in small {
            // SAFETY: the block has 10 MB, and nobody uses it.
            unsafe { list.free(block, 10 * MB) };
        }
        assert!(waiting(&list).is_empty());
        assert_eq!(list.in_use.load(Ordering::Relaxed), 0);
        assert_eq!(list.most_in_use.load(Ordering::Relaxed), 120 * MB);
    }

    #[test]
    fn all_blocks_go_back_while_other_threads_use_the_list() {
        let list = list(1000 * MB);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| (0..200).for_each(|_| use_blocks(&list, &[16, 20])));
            }
            for _ in 0..200 {
                list.give_back();
            }
        });
        list.give_back();
        assert!(waiting(&list).is_empty());
        assert_eq!(list.in_use.load(Ordering::Relaxed), 0);
    }
}
