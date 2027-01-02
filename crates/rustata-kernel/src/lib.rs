//! Pure-Rust Stata execution engine library.
//!
//! Zero Python delegates, zero external YAML admission matrices or `support_root`.

pub mod byte_text;
pub mod commands;
pub mod dataset;
pub mod estimation;
pub mod expr;
pub mod heap;
pub mod inspection;
mod large_blocks;
pub mod mata_host;
mod outside;
pub mod parallel;
pub mod plot;
pub mod runtime;
pub mod session;
pub mod stata_parser;
pub mod state_root;

pub use commands::data_glue::windows::WindowRequest;
pub use dataset::{
    BYTE_MISSING_BASE, CHAR_TARGET_DTA, CHAR_TS_PANEL, CHAR_TS_VAR, ColumnData,
    DOUBLE_MISSING_BASE_BITS, DOUBLE_MISSING_MAX_BITS, DOUBLE_MISSING_STEP_BITS,
    FIXED_STR_INLINE_MAX_WIDTH, FLOAT_MISSING_BASE_BITS, FLOAT_MISSING_MAX_BITS,
    FLOAT_MISSING_STEP_BITS, FixedStr, FixedStrColumn, INT_MISSING_BASE, LONG_MISSING_BASE,
    MAX_FIXED_STR_WIDTH, MAX_STATA_BYTE, MAX_STATA_DOUBLE, MAX_STATA_FLOAT, MAX_STATA_INT,
    MAX_STATA_LONG, MIN_STATA_BYTE, MIN_STATA_DOUBLE, MIN_STATA_FLOAT, MIN_STATA_INT,
    MIN_STATA_LONG, MergeCountEntry, MergeCountKind, MergeCounts, PackedByte, PackedCol,
    PackedDouble, PackedFloat, PackedInt, PackedLong, PackedNum, PanelDeclaration, PanelGap,
    StataDataset, StataNum, StataStorageType, StataValue, StataVariable, StrLValue, TypedNum,
    first_panel_gap, merge_column_counts, panel_declaration, read_dta, write_dta,
    write_dta_checked,
};
pub use inspection::{
    CandidateEntrypoint, EntrypointKind, FindingKind, InspectionFinding, InventoryError,
    ProjectAssetKind, ProjectInventory, ProjectInventoryEntry,
};
pub use plot::{
    AxisSpec, AxisTick, CoefEntry, HistogramBin, HistogramScale, LayerStyle, LegendPosition,
    LegendSpec, Orientation, PlotKind, PlotLayer, PlotPanel, PlotSpec, SERIES_PALETTE_SLOTS,
};
pub use runtime::expr::ByGroupContext;
pub use runtime::{
    ByPrefix, ado_loader, control_flow, execute_source, expr_ext, macros, source, split_by_prefix,
};
pub use session::{
    CURRENT_TRANSCRIPT_SCHEMA_VERSION, CancelToken, ColumnHistogram, ColumnSummary,
    CommunityDispatchPolicy, ExecutionOutcome, ExecutionTraceEntry, INTERRUPTED_RC, MatrixCell,
    MemoryDirEntry, MemoryFs, MissingTagCount, NETWORK_DENIED_PREFIX, NETWORK_DENIED_RC,
    NetworkPolicy, OFFLINE_ENV, OutputSink, PathAccess, PathDenied, PersistedTranscript,
    ProgramClass, ProgramLine, ReturnStore, SHELL_DENIED_PREFIX, SHELL_DENIED_RC,
    SessionCheckpoint, SessionError, ShellPolicy, StataMatrix, StataMissing, StataScalar,
    StataSession, StoredEstimateSlot, TraceKind, TranscriptEntry, TranscriptOrigin, UserProgram,
    VIRTUAL_ADO_ROOT, VIRTUAL_TEMP_ROOT, VIRTUAL_WORKSPACE_ROOT, ValueCount,
    WORKSPACE_DENIED_PREFIX, WORKSPACE_DENIED_RC, WorkspaceDelta, WorkspaceDeltaMeta,
    WorkspaceFileMeta, WorkspaceRootPolicy, append_transcript_entries, env_offline_enabled,
    format_stata_number, load_transcript, reserve_session_sequence, save_transcript,
    transcript_path, validate_session_id,
};
pub use stata_parser::{
    CommandArgument, CommandOption, CommandPrefix, CommandRestriction, DiagnosticKind,
    DiagnosticSeverity, ParsedCommandNode, ParsedScript, ParserDiagnostic, PrefixKind,
    RestrictionKind, SourceContext, SourcePosition, SourceSpan, StataParser, parse_command_shape,
};
pub use state_root::StateRoot;

/// Evict all retained Mata `ScratchPool` buffers across live VMs. Returns `true` iff at least one
/// retained byte was freed (signaling that a failed allocation is worth retrying once).
#[inline]
pub fn evict_mata_scratch_pools() -> bool {
    rustata_mata::value::evict_scratch_pools()
}

/// Process-wide [`std::alloc::GlobalAlloc`] wrapper over [`std::alloc::System`] that transparently
/// evicts retained Mata `ScratchPool` buffers and retries once on any allocation failure.
///
/// Hot path (non-null allocation) adds a single predicted-not-taken null check; the eviction helper
/// uses `try_lock` only and performs zero heap allocations, preventing any re-entry deadlock.
pub struct EvictingSystemAlloc;

/// Where a freed column waits for the next statement. Only glibc can make a block larger without a
/// copy, and only these processors have its plain blocks at multiples of 16, so that the other
/// systems do without.
static LARGE_BLOCKS: large_blocks::LargeBlocks = large_blocks::LargeBlocks::new();

/// Makes [`EvictingSystemAlloc`] keep large blocks for their next use.
pub fn keep_large_blocks() {
    #[cfg(all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    LARGE_BLOCKS.turn_on();
}

/// The place in memory of results that may be of use later, for a block of `size` bytes. Call it
/// before the block is allocated. The blocks that wait for the work do not make room for it, and it is
/// no reason to keep more of them.
pub(crate) fn set_aside(size: usize) -> large_blocks::Place<'static> {
    LARGE_BLOCKS.set_aside(size)
}

/// Gives the blocks that wait for their next use back to the system.
pub fn release_large_blocks() {
    LARGE_BLOCKS.give_back();
}

impl EvictingSystemAlloc {
    /// Gives everything back that only waits for its next use. True if there was something.
    fn release_unused() -> bool {
        // The large buffers of the pools and columns first go to the waiting blocks.
        evict_mata_scratch_pools()
            | session::kept_files::release_all()
            | (session::kept_fits::release_all() > 0)
            | LARGE_BLOCKS.give_back()
    }

    /// `start`, a block that `System` has made of one with `before` bytes. Counts it unless it is
    /// null.
    #[inline]
    fn counted(start: *mut u8, before: usize, after: usize, align: usize) -> *mut u8 {
        if !start.is_null() && LARGE_BLOCKS.takes(before.max(after), align) {
            LARGE_BLOCKS.resized(before, after);
            Self::make_way();
        }
        start
    }

    /// Lets go of the kept fits if the memory for new blocks would come to an end with them. Linux
    /// hands out more than there is, so that nobody asks for them in time. Call it before anybody
    /// writes to the blocks.
    #[cold]
    #[inline(never)]
    fn make_way() {
        /// The new blocks take 64 MB or more. Fits with less than an eighth of that are no reason to
        /// give the waiting blocks back, too: the next statement would have to get them again, and
        /// the fit after it is kept again.
        const WORTH_IT: usize = 8 << 20;
        let reserve = session::kept_fits::MOST_BYTES;
        let release = || session::kept_fits::release_all() >= WORTH_IT;
        if LARGE_BLOCKS.make_way(reserve, heap::free_memory, release) {
            heap::release_small_blocks();
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn evict_and_alloc(layout: std::alloc::Layout) -> *mut u8 {
        use std::alloc::GlobalAlloc as _;
        if Self::release_unused() {
            // SAFETY: caller upholds `GlobalAlloc::alloc` preconditions.
            let start = unsafe { std::alloc::System.alloc(layout) };
            Self::counted(start, 0, layout.size(), layout.align())
        } else {
            std::ptr::null_mut()
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn evict_and_alloc_zeroed(layout: std::alloc::Layout) -> *mut u8 {
        use std::alloc::GlobalAlloc as _;
        if Self::release_unused() {
            // SAFETY: caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
            let start = unsafe { std::alloc::System.alloc_zeroed(layout) };
            Self::counted(start, 0, layout.size(), layout.align())
        } else {
            std::ptr::null_mut()
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn evict_and_realloc(
        ptr: *mut u8,
        layout: std::alloc::Layout,
        new_size: usize,
    ) -> *mut u8 {
        use std::alloc::GlobalAlloc as _;
        if Self::release_unused() {
            // SAFETY: failed `System.realloc` left `ptr` valid and untouched; caller upholds
            // `GlobalAlloc::realloc` preconditions.
            let start = unsafe { std::alloc::System.realloc(ptr, layout, new_size) };
            Self::counted(start, layout.size(), new_size, layout.align())
        } else {
            std::ptr::null_mut()
        }
    }
}

// SAFETY: Every method delegates directly to `std::alloc::System` with identical layout/pointer
// contracts; on null return, `evict_mata_scratch_pools()` drops only unrelated pooled Mata scratch
// buffers via `try_lock` (never allocating) before retrying the exact same `System` call once, and
// both functions `release_all()` do the same with columns of `.dta` files that nobody but their store
// owns, and with the results of fits that are kept for the next time.
unsafe impl std::alloc::GlobalAlloc for EvictingSystemAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let ptr = if LARGE_BLOCKS.takes(layout.size(), layout.align()) {
            let start = LARGE_BLOCKS.allocate(layout.size(), false);
            Self::make_way();
            start
        } else {
            // SAFETY: caller upholds `GlobalAlloc::alloc` preconditions.
            unsafe { std::alloc::System.alloc(layout) }
        };
        if !ptr.is_null() {
            return ptr;
        }
        // SAFETY: same layout preconditions.
        unsafe { Self::evict_and_alloc(layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        let ptr = if LARGE_BLOCKS.takes(layout.size(), layout.align()) {
            let start = LARGE_BLOCKS.allocate(layout.size(), true);
            Self::make_way();
            start
        } else {
            // SAFETY: caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
            unsafe { std::alloc::System.alloc_zeroed(layout) }
        };
        if !ptr.is_null() {
            return ptr;
        }
        // SAFETY: same layout preconditions.
        unsafe { Self::evict_and_alloc_zeroed(layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() && LARGE_BLOCKS.takes(new_size, layout.align()) {
            LARGE_BLOCKS.make_room(new_size - layout.size());
        }
        // SAFETY: caller upholds `GlobalAlloc::realloc` preconditions.
        let new_ptr = unsafe { std::alloc::System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            return Self::counted(new_ptr, layout.size(), new_size, layout.align());
        }
        // SAFETY: failed `System.realloc` preserved `ptr`; same preconditions.
        unsafe { Self::evict_and_realloc(ptr, layout, new_size) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        if LARGE_BLOCKS.takes(layout.size(), layout.align()) {
            // SAFETY: the caller hands over a block that `System` has allocated with this layout.
            unsafe { LARGE_BLOCKS.free(ptr, layout.size()) }
        } else {
            // SAFETY: caller upholds `GlobalAlloc::dealloc` preconditions.
            unsafe { std::alloc::System.dealloc(ptr, layout) }
        }
    }
}
