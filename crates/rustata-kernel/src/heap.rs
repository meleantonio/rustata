//! Settings for the allocator of Linux (glibc), which serves all memory of Rustata.
//!
//! Left alone, it hands the freed columns of a statement back to the kernel, and the next statement
//! fetches them again with one page fault per 4 KB. Every thread keeps the heap of its own that glibc
//! gives it: with one heap for all, threads that fit many small groups (`melogit y x || id:`) wait
//! for its lock most of the time, and are slower than a single thread.

/// Makes the statements of a do-file share freed memory. Call it first in `main`. It changes nothing
/// if the user has settings for `malloc`.
///
/// Larger columns keep a mapping of their own: it can grow without a copy, which keeps the peak of
/// `append` low. False if glibc has refused a value.
pub fn configure() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if !glibc::set_by_user(|name| std::env::var_os(name)) {
        crate::keep_large_blocks();
        return glibc::share_freed_memory();
    }
    true
}

/// Gives free memory back to the kernel, for a session that waits for its user.
///
/// Call it on the thread that runs the commands: `malloc_trim` leaves the free end of every heap but
/// the main one alone, and only a thread of that heap can give it back.
pub fn release_freed_memory() {
    crate::release_large_blocks();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if !glibc::set_by_user(|name| std::env::var_os(name)) {
        glibc::malloc_trim(0);
        glibc::trim_own_heap();
        crate::parallel::on_every_worker(glibc::trim_own_heap);
    }
}

/// Gives the free parts between the blocks back to the kernel. Most kept fits are there: nobody else
/// would get their memory. For the allocator, so that nothing is allocated here, and only if the user
/// has no settings for `malloc`.
pub(crate) fn release_small_blocks() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    glibc::malloc_trim(0);
}

/// The memory that programs can still get, in bytes. `None` if the system does not tell: only Linux
/// does. The allocator asks as well, so that nothing is allocated here.
pub(crate) fn free_memory() -> Option<usize> {
    use std::io::Read as _;
    // It stands in the third line.
    let mut text = [0; 256];
    let read = std::fs::File::open("/proc/meminfo")
        .and_then(|mut file| file.read(&mut text))
        .ok()?;
    let text = std::str::from_utf8(text.get(..read)?).ok()?;
    let mut lines = text.lines();
    let number = lines.find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let number: usize = number.trim().strip_suffix("kB")?.trim_end().parse().ok()?;
    number.checked_mul(1 << 10)
}

/// The same for the heap of a thread that ends. The next thread takes it over, if there is one.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn release_heap_of_ending_thread() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if !glibc::set_by_user(|name| std::env::var_os(name)) {
        glibc::trim_own_heap();
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod glibc {
    use std::ffi::{OsString, c_int};
    use std::sync::{Mutex, PoisonError};

    // From <malloc.h>.
    const M_TRIM_THRESHOLD: c_int = -1;
    const M_MMAP_THRESHOLD: c_int = -3;

    unsafe extern "C" {
        safe fn mallopt(parameter: c_int, value: c_int) -> c_int;
        pub(super) safe fn malloc_trim(pad: usize) -> c_int;
        #[cfg(test)]
        pub(super) fn malloc_usable_size(block: *const u8) -> usize;
    }

    /// The free memory at the end of a heap that is not given back at once, in bytes.
    const KEPT: c_int = 128 << 20;

    pub(super) fn share_freed_memory() -> bool {
        // The limit for mappings first: 32-bit systems refuse it and then stay as they are.
        mallopt(M_MMAP_THRESHOLD, 16 << 20) == 1 && mallopt(M_TRIM_THRESHOLD, KEPT) == 1
    }

    /// Gives back the free end of the heap that this thread allocates from. glibc looks at it when a
    /// block of 64 KB or more is freed.
    pub(super) fn trim_own_heap() {
        // All threads share the limit.
        static LIMIT: Mutex<()> = Mutex::new(());
        let _changed_by_one_thread = LIMIT.lock().unwrap_or_else(PoisonError::into_inner);
        mallopt(M_TRIM_THRESHOLD, 0);
        drop(std::hint::black_box(Vec::<u8>::with_capacity(128 << 10)));
        mallopt(M_TRIM_THRESHOLD, KEPT);
    }

    pub(super) fn set_by_user(variable: impl Fn(&str) -> Option<OsString>) -> bool {
        let settings = [
            "MALLOC_ARENA_MAX",
            "MALLOC_MMAP_THRESHOLD_",
            "MALLOC_TOP_PAD_",
            "MALLOC_TRIM_THRESHOLD_",
        ];
        settings.iter().any(|name| variable(name).is_some())
            || variable("GLIBC_TUNABLES")
                .is_some_and(|tunables| tunables.to_string_lossy().contains("glibc.malloc."))
    }
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests {
    use super::*;

    #[test]
    fn a_column_of_a_million_rows_comes_from_the_heap() {
        assert!(glibc::share_freed_memory());
        let column = Vec::<f64>::with_capacity(1_000_000);
        // SAFETY: `malloc` has allocated the block, and `column` still owns it.
        let usable = unsafe { glibc::malloc_usable_size(column.as_ptr().cast()) };
        // A block with a mapping of its own fills whole pages.
        assert!(usable - 8_000_000 < 64, "{usable}");
    }

    #[test]
    fn free_memory_is_known() {
        let free = free_memory().unwrap();
        assert!((1 << 20..1 << 50).contains(&free), "{free}");
    }

    #[test]
    fn settings_of_the_user_are_noticed() {
        let with = |set: &'static str, value: &'static str| {
            glibc::set_by_user(move |name| (name == set).then(|| value.into()))
        };
        assert!(with("MALLOC_ARENA_MAX", "2"));
        assert!(with("MALLOC_TRIM_THRESHOLD_", "1000000"));
        assert!(with(
            "GLIBC_TUNABLES",
            "glibc.rtld.nns=2:glibc.malloc.perturb=1"
        ));
        assert!(!with("GLIBC_TUNABLES", "glibc.rtld.nns=2"));
        assert!(!with("PATH", "glibc.malloc."));
    }
}
