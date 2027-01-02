//! What one run of a program reads and leaves behind, to find out whether runs of it depend on each
//! other: see [`crate::runtime::repetitions`].
//!
//! A run starts from a session that is the same for all runs, the *base*. Afterwards the whole
//! session is compared with the base. A few things may differ, the [`Cell`]s and what has a name:
//! an estimation leaves other results each time, and a program a new outcome. A later run must not
//! have read one of them before it has replaced it, so reads are noted while a cell or a name still
//! holds what was there at the start. Every other difference means that the runs need their order.
//!
//! Two kinds of parts of a session do not need such notes, since their types see to it
//! ([`super::held`]): a run may not ask for one kind, and not change the other one. What is outside
//! the session is up to [`crate::outside`].

// The browser has one thread.
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

use std::cell::{Cell as Flag, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::mem::swap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

use super::held::Held;
use super::kept_fits::Printed;
use super::{
    BTreeMap as Map, EstimationResult, FrameResources, MatrixCell, Named, Preserved, ReturnStore,
    SessionError, StataMatrix, StataScalar, StataSession, column_summary,
};
use crate::dataset::{DatasetEpochs, StataDataset};
use crate::outside::WatchedRun;

/// What a run may leave other than it was, as bits of a set.
pub(super) type Cell = u8;
pub(super) const R: Cell = 1;
pub(super) const E: Cell = 1 << 1;
pub(super) const S: Cell = 1 << 2;
pub(super) const RC: Cell = 1 << 3;
pub(super) const DATA: Cell = 1 << 4;
/// What `drop _all` tells about the data (their number of variables) and keeps of them.
pub(super) const SHAPE: Cell = 1 << 5;
/// The estimates behind `e()`, with their number and what `test, accumulate` collects.
pub(super) const ESTIMATES: Cell = 1 << 6;
/// Whether there are any estimates, whichever they are.
const ANY_ESTIMATES: Cell = 1 << 7;
const CELLS: usize = 8;

/// What has a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
    Global,
    Scalar,
    Matrix,
    /// The values of a variable. All else about the data is in the cell [`DATA`].
    Column,
    /// The place of a scalar or matrix in the lists of names. A scalar that is set keeps its place
    /// if it was there before, and a text if it had the same size.
    Place,
}

impl From<Named> for Kind {
    fn from(kind: Named) -> Self {
        match kind {
            Named::Global => Self::Global,
            Named::Scalar => Self::Scalar,
            Named::Matrix => Self::Matrix,
        }
    }
}

type Name = (Kind, String);

/// Notes on the run that is going on.
#[derive(Debug, Default)]
pub(crate) struct Watch {
    /// The cells that hold something else than at the start. Those of the results are not here:
    /// see [`ReturnStore::is_from_before`].
    replaced: Flag<Cell>,
    /// The cells that were read before.
    read: Flag<Cell>,
    /// The names that were read before they were set.
    names_read: RefCell<BTreeSet<Name>>,
    /// The names that were set or removed.
    names_set: RefCell<BTreeSet<Name>>,
    /// Whether to note which columns are read: not if that is done (all were), or if it is known
    /// for the command that is running.
    columns_done: Flag<bool>,
    /// Identity of the estimates at the start.
    generation: u64,
    /// Something happened that no run may do.
    refused: Flag<bool>,
    /// The line that has refused first, for whoever wants to know why a fit is not kept.
    #[cfg(any(test, debug_assertions))]
    refused_at: Flag<Option<&'static std::panic::Location<'static>>>,
    /// The other runs, if this is one of many: then the session is a copy.
    others: Option<(Arc<Others>, usize)>,
    /// The state of [`Others`] that was compared last.
    compared: Flag<usize>,
    memory: Memory,
    /// The run is a fit of an ordinary session, see [`super::kept_fits`].
    of_fit: Option<Box<OfFit>>,
}

/// What is noted of a fit beside the rest.
#[derive(Debug, Default)]
struct OfFit {
    printed: RefCell<Vec<Printed>>,
    /// Which of `r()` and `s()` somebody could change.
    lent: Flag<Cell>,
    /// The state of the random numbers was looked at. That a number was drawn shows in the end, by
    /// the state.
    has_read_rng: Flag<bool>,
    /// See [`StataSession::note_new_table`].
    has_new_table: Flag<bool>,
}

/// A copy of a session that is watched would do things that nobody sees, so none is made.
impl Clone for Watch {
    fn clone(&self) -> Self {
        self.refuse();
        Self {
            refused: Flag::new(true),
            others: self.others.clone(),
            of_fit: self.of_fit.as_ref().map(|_| Box::default()),
            ..Self::default()
        }
    }
}

/// How much memory a run needs, in bytes. The columns that it has not changed do not count: all
/// runs share them.
#[derive(Debug, Default)]
struct Memory {
    /// The sizes of columns by the token of their cells, 0 for those that are shared.
    columns: RefCell<BTreeMap<u64, usize>>,
    /// The state of the data that was measured last, and their size.
    data: Flag<Option<(DatasetEpochs, usize)>>,
    most: Flag<usize>,
}

/// What a run has read and left.
#[derive(Debug, Default)]
pub(crate) struct Trace {
    read: Cell,
    left: Cell,
    names_read: BTreeSet<Name>,
    names_left: BTreeSet<Name>,
    /// Also those that hold the same as before.
    names_set: BTreeSet<Name>,
    /// The run did or left something that no run may.
    pub refused: bool,
    /// How much memory the run needed, in bytes, as far as that is known.
    pub memory: usize,
}

impl Trace {
    /// Whether a run that reads the same would read something that this one has left.
    pub(crate) fn would_disturb_the_next(&self) -> bool {
        let mut left = Left::default();
        left.add(0, self);
        self.refused || left.was_read_by(1, self)
    }

    /// Something has read these variables before the run.
    pub(crate) fn note_columns_read(&mut self, names: &[String]) {
        self.read |= DATA;
        let names = names.iter().cloned();
        self.names_read
            .extend(names.map(|name| (Kind::Column, name)));
    }
}

/// What the runs that have ended leave behind.
#[derive(Debug, Default)]
pub(crate) struct Others {
    /// No run needs to go on.
    stop: AtomicBool,
    /// Counts the changes of `left`.
    changes: AtomicUsize,
    left: Mutex<Left>,
}

/// The first and the last run that left something.
type Span = (usize, usize);

#[derive(Debug, Clone, Default)]
pub(crate) struct Left {
    cells: [Option<Span>; CELLS],
    names: BTreeMap<Name, Span>,
    /// The last run that set a name, also to what it was before.
    set: BTreeMap<Name, usize>,
}

fn widen(span: Option<Span>, run: usize) -> Span {
    span.map_or((run, run), |(first, last)| (first.min(run), last.max(run)))
}

fn bits(cells: Cell) -> impl Iterator<Item = usize> {
    (0..CELLS).filter(move |cell| cells >> cell & 1 == 1)
}

impl Left {
    /// `trace` is what run number `run` did.
    pub(crate) fn add(&mut self, run: usize, trace: &Trace) {
        for cell in bits(trace.left) {
            self.cells[cell] = Some(widen(self.cells[cell], run));
        }
        for name in &trace.names_left {
            let span = widen(self.names.get(name).copied(), run);
            self.names.insert(name.clone(), span);
        }
        for name in &trace.names_set {
            let last = self.set.entry(name.clone()).or_insert(run);
            *last = run.max(*last);
        }
    }

    /// Whether run number `run` has read what an earlier one had left.
    fn was_read(&self, run: usize, read: Cell, names: &BTreeSet<Name>) -> bool {
        let before = |span: &Span| span.0 < run;
        bits(read).any(|cell| self.cells[cell].as_ref().is_some_and(before))
            || names
                .iter()
                .any(|name| self.names.get(name).is_some_and(before))
    }

    pub(crate) fn was_read_by(&self, run: usize, trace: &Trace) -> bool {
        self.was_read(run, trace.read, &trace.names_read)
    }

    /// The last runs from this one on leave everything that all runs leave. `last` is the last one.
    pub(crate) fn first_needed(&self, last: usize) -> usize {
        let cells = self.cells.iter().flatten().map(|span| span.1);
        let names = self.names.values().map(|span| span.1);
        let ends = cells.chain(names).chain(self.set.values().copied());
        ends.min().unwrap_or(last).min(last)
    }
}

impl Others {
    pub(crate) fn stop(&self) {
        self.stop.store(true, Relaxed);
    }

    pub(crate) fn has_stopped(&self) -> bool {
        self.stop.load(Relaxed)
    }

    /// Tells the runs that go on what this one has left.
    pub(crate) fn add(&self, run: usize, trace: &Trace) {
        if trace.left == 0 && trace.names_left.is_empty() {
            return;
        }
        let mut left = self.left.lock().unwrap_or_else(PoisonError::into_inner);
        left.add(run, trace);
        drop(left);
        self.changes.fetch_add(1, Relaxed);
    }
}

impl Watch {
    #[inline]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    fn refuse(&self) {
        #[cfg(any(test, debug_assertions))]
        if !self.refused.get() {
            self.refused_at.set(Some(std::panic::Location::caller()));
        }
        self.refused.set(true);
    }

    #[cfg(any(test, debug_assertions))]
    pub(super) fn refused_at(&self) -> Option<String> {
        self.refused_at.get().map(ToString::to_string)
    }

    /// The notes for a fit. `generation` is the number of the estimates before it.
    pub(super) fn of_fit(generation: u64) -> Self {
        Self {
            generation,
            // The columns note by themselves that they are read.
            columns_done: Flag::new(true),
            of_fit: Some(Box::default()),
            ..Self::default()
        }
    }

    pub(super) const fn is_of_fit(&self) -> bool {
        self.of_fit.is_some()
    }

    pub(super) fn note_printed(&self, printed: Printed) {
        if let Some(fit) = &self.of_fit {
            fit.printed.borrow_mut().push(printed);
        }
    }

    pub(super) fn printed(&self) -> Vec<Printed> {
        let printed = self.of_fit.as_ref().map(|fit| fit.printed.take());
        printed.unwrap_or_default()
    }

    /// Whether somebody could change these results.
    pub(super) fn has_lent(&self, results: Cell) -> bool {
        (self.of_fit.as_ref()).is_some_and(|fit| fit.lent.get() & results != 0)
    }

    /// Whether the fit has said which table is shown.
    pub(super) fn has_new_table(&self) -> bool {
        let fit = self.of_fit.as_ref();
        fit.is_some_and(|fit| fit.has_new_table.get())
    }

    pub(super) fn has_read_rng(&self) -> bool {
        self.of_fit
            .as_ref()
            .is_some_and(|fit| fit.has_read_rng.get())
    }

    /// The reason why the fit cannot be kept, if these notes know one that is not `overlooked`.
    /// `with_estimates`: `e()` and the estimates of before are compared.
    pub(super) fn why_no_fit(
        &self,
        with_estimates: bool,
        overlooked: impl Fn(&'static str) -> bool,
    ) -> Result<(), &'static str> {
        let read = |cells: Cell| self.read.get() & cells != 0;
        let of_kind = |names: &RefCell<BTreeSet<Name>>, kind: Kind| {
            names.borrow().iter().any(|name| name.0 == kind)
        };
        // The data note themselves what is read of them. A program that replaces them does not
        // compare the new ones with the old.
        for (refused, reason) in [
            (self.refused.get(), "something that is not compared"),
            (self.is_replaced(DATA), "other data"),
            (read(R), "r()"),
            (read(E) && !with_estimates, "e()"),
            (read(S), "s()"),
            (read(RC), "_rc"),
            (
                read(ESTIMATES | ANY_ESTIMATES) && !with_estimates,
                "the estimates of before",
            ),
            (of_kind(&self.names_read, Kind::Scalar), "a scalar"),
            (of_kind(&self.names_read, Kind::Matrix), "a matrix"),
            (of_kind(&self.names_read, Kind::Global), "a global macro"),
            (
                of_kind(&self.names_read, Kind::Place),
                "a place among the names",
            ),
            (
                of_kind(&self.names_read, Kind::Column),
                "a column by its name",
            ),
            (!self.names_set.borrow().is_empty(), "a new name"),
        ] {
            if !overlooked(reason) && refused {
                return Err(reason);
            }
        }
        Ok(())
    }

    fn note(&self, cell: Cell) {
        if self.read.replace(self.read.get() | cell) & cell != cell {
            self.compare_again();
        }
    }

    /// Something else was read than was compared with [`Others`].
    fn compare_again(&self) {
        self.compared.set(usize::MAX);
    }

    pub(super) fn is_replaced(&self, cell: Cell) -> bool {
        self.replaced.get() & cell != 0
    }

    fn replace(&self, cell: Cell) {
        self.replaced.set(self.replaced.get() | cell);
    }

    /// An error once this run is not needed, or has read what another one has changed: it could
    /// then go on forever.
    fn check(&self) -> Result<(), SessionError> {
        let Some((others, run)) = &self.others else {
            return Ok(());
        };
        let changes = others.changes.load(Relaxed);
        if changes != self.compared.replace(changes) {
            let left = others.left.lock().unwrap_or_else(PoisonError::into_inner);
            let names = self.names_read.borrow();
            if left.was_read(*run, self.read.get(), &names) {
                others.stop();
            }
        }
        if others.has_stopped() || self.refused.get() {
            // The program can go on after this error, with `capture`, but its result is worthless.
            self.refused.set(true);
            return Err(SessionError::interrupted());
        }
        Ok(())
    }
}

/// Hands `$do` every part of the session `$self` that repetitions may not use, or not change.
macro_rules! each_held {
    ($self:expr, $do:ident) => {
        // Of the type `Kept`.
        $do!($self.output_buffer);
        $do!($self.output_sink);
        $do!($self.transcript);
        $do!($self.execution_trace);
        $do!($self.log_files);
        $do!($self.written_files);
        $do!($self.mata_vm);
        $do!($self.mata_libraries);
        $do!($self.mata_timers);
        $do!($self.plots);
        $do!($self.displayed_plot);
        $do!($self.ml_store);
        $do!($self.putexcel_target);
        $do!($self.readable_workbook);
        // Of the type `Fixed`.
        $do!($self.other_frames);
        $do!($self.saved_dta_filedates);
        $do!($self.collected_tables);
        $do!($self.current_collection);
        $do!($self.stored_estimates);
        $do!($self.stored_estimate_order);
        $do!($self.stored_estimate_slots);
        $do!($self.programs);
        $do!($self.file_handles);
        $do!($self.private_temp_dir);
        $do!($self.ado_path);
        $do!($self.ado_sysdirs);
        $do!($self.site_ado_dir);
        $do!($self.community_dispatch_policy);
        $do!($self.shadowed_local_ado_warnings);
        $do!($self.ado_programs);
        $do!($self.ado_traced);
        $do!($self.ado_private);
        $do!($self.execution_policy);
        $do!($self.workspace_policy);
        $do!($self.shell_policy);
        $do!($self.network_policy);
        $do!($self.webuse_address);
        $do!($self.ado_spine);
        $do!($self.data_glue);
        $do!($self.current_plot_name);
        $do!($self.plot_counter);
    };
}
pub(super) use each_held;

/// What a copy for runs goes without: all of the type `Kept`, a store of results that can be computed
/// again, and the columns of files. Those could be shared, but no run reads a file, and the threads
/// would only wait for each other.
#[derive(Default)]
struct Rest {
    output_buffer: super::smcl::Printed,
    output_sink: Option<super::OutputSink>,
    transcript: Vec<super::TranscriptEntry>,
    execution_trace: Vec<super::ExecutionTraceEntry>,
    log_files: Vec<super::OpenLog>,
    written_files: Map<String, Arc<super::WriteFile>>,
    mata_vm: rustata_mata::vm::MataVm,
    mata_libraries: crate::runtime::mata_runtime::MataLibraryState,
    mata_timers: crate::mata_host::MataTimers,
    plots: Vec<crate::plot::PlotSpec>,
    displayed_plot: Option<crate::plot::PlotSpec>,
    ml_store: crate::estimation::ml::MlSessionStore,
    putexcel_target: Option<crate::commands::excel::PutExcelTarget>,
    readable_workbook: Option<crate::commands::excel::WorkbookContents>,
    column_summary_cache: Option<column_summary::SummaryCache>,
    kept_files: super::kept_files::KeptFiles,
    known_design: crate::estimation::reghdfe::known::KnownDesign,
    kept_fits: super::kept_fits::KeptFits,
}

/// Bit for bit the same, while `==` tells apart two missing results of a computation.
pub(super) fn same_scalar(a: &StataScalar, b: &StataScalar) -> bool {
    match (a, b) {
        (StataScalar::Float(a), StataScalar::Float(b)) => a.to_bits() == b.to_bits(),
        _ => a == b,
    }
}

pub(super) fn same_matrix(a: &StataMatrix, b: &StataMatrix) -> bool {
    let same = |(a, b): (&MatrixCell, &MatrixCell)| match (a, b) {
        (MatrixCell::Finite(a), MatrixCell::Finite(b)) => a.to_bits() == b.to_bits(),
        _ => a == b,
    };
    a.rows == b.rows
        && a.cols == b.cols
        && a.row_stripes == b.row_stripes
        && a.col_stripes == b.col_stripes
        && a.notes == b.notes
        && a.values.len() == b.values.len()
        && a.values.iter().zip(&b.values).all(same)
}

pub(super) fn same_map<K: Ord, V>(
    a: &Map<K, V>,
    b: &Map<K, V>,
    same: impl Fn(&V, &V) -> bool,
) -> bool {
    a.len() == b.len() && (a.iter().zip(b)).all(|((a, x), (b, y))| a == b && same(x, y))
}

pub(super) fn same_results(a: &ReturnStore, b: &ReturnStore) -> bool {
    a.scalars.is_same_by(&b.scalars, same_scalar)
        && a.macros == b.macros
        && same_map(&a.matrices, &b.matrices, same_matrix)
        && a.has_same_notes(b)
}

/// The names that do not hold the same in both.
fn differences<V>(
    kind: Kind,
    now: &Map<String, V>,
    base: &Map<String, V>,
    same: impl Fn(&V, &V) -> bool,
    found: &mut BTreeSet<Name>,
) {
    let changed = now.iter().filter(|(name, value)| {
        let before = base.get(*name);
        before.is_none_or(|before| !same(value, before))
    });
    let gone = base.iter().filter(|(name, _)| !now.contains_key(*name));
    found.extend(changed.chain(gone).map(|(name, _)| (kind, name.clone())));
}

/// Whether two frames hold the same. No `..` here: whoever adds a field has to compare it.
fn same_resources(a: &FrameResources, b: &FrameResources) -> bool {
    let FrameResources {
        preserved,
        came_back,
        tempvars,
        tempnames,
        tempfiles,
        temp_counter_base,
        tempfile_counter_base,
        began,
    } = a;
    let is_same = |(a, b): (&Preserved, &Preserved)| {
        let same_data = match (&a.data, &b.data) {
            (None, None) => true,
            (Some(a), Some(b)) => a
                .columns_changed_since(b)
                .is_some_and(|names| names.is_empty()),
            _ => false,
        };
        same_data && a.tempvars == b.tempvars
    };
    preserved.keys().eq(b.preserved.keys())
        && preserved.values().zip(b.preserved.values()).all(is_same)
        && *came_back == b.came_back
        && *tempvars == b.tempvars
        && *tempnames == b.tempnames
        && *tempfiles == b.tempfiles
        && *temp_counter_base == b.temp_counter_base
        && *tempfile_counter_base == b.tempfile_counter_base
        && *began == b.began
}

impl StataSession {
    /// Calls `run` and notes what it reads and leaves. `base` is a copy of this session as it is
    /// now, which [`Self::copy_for_runs`] made. `others` are the runs beside this one if this
    /// session is such a copy itself, with the number of this run.
    pub(crate) fn watched<T>(
        &mut self,
        base: &Self,
        others: Option<(Arc<Others>, usize)>,
        run: impl FnOnce(&mut Self) -> T,
    ) -> (T, Trace) {
        for store in [
            &mut self.r_returns,
            &mut self.e_returns,
            &mut self.s_returns,
        ] {
            store.mark_from_before(true);
        }
        macro_rules! begin {
            ($part:expr) => {
                $part.note(false)
            };
        }
        each_held!(self, begin);
        let outside = WatchedRun::begin(others.is_some());
        let watch = Watch {
            generation: self.estimation_generation,
            others,
            ..Watch::default()
        };
        let shared = self.all_data().flat_map(StataDataset::variables);
        *watch.memory.columns.borrow_mut() = shared.map(|v| (v.cells_epoch(), 0)).collect();
        self.watch = Some(Box::new(watch));

        let result = run(self);
        self.note_memory();
        let trace = self.end_watch(base, outside.has_asked());
        (result, trace)
    }

    /// Whether a program runs that repetitions are made of. A fit whose reads are noted runs like any
    /// other.
    pub(crate) fn is_watched(&self) -> bool {
        self.watch.as_ref().is_some_and(|watch| !watch.is_of_fit())
    }

    /// The data and those that `preserve` has put aside.
    fn all_data(&self) -> impl Iterator<Item = &StataDataset> {
        let preserved = self.frame_resources.iter();
        let preserved = preserved.flat_map(FrameResources::preserved_data);
        std::iter::once(&self.dataset).chain(preserved)
    }

    /// Whether a run has used a part of the session that no run may.
    fn has_touched_held(&self) -> bool {
        let mut touched = false;
        macro_rules! look {
            ($part:expr) => {
                touched |= $part.was_touched()
            };
        }
        each_held!(self, look);
        touched
    }

    /// The names of these parts.
    #[cfg(test)]
    pub(crate) fn touched_parts(&self) -> Vec<&'static str> {
        let mut touched = Vec::new();
        macro_rules! look {
            ($part:expr) => {
                if $part.was_touched() {
                    touched.push(stringify!($part));
                }
            };
        }
        each_held!(self, look);
        touched
    }

    /// The end of a run that began in the state of `base`.
    fn end_watch(&mut self, base: &Self, has_changed_outside: bool) -> Trace {
        let Some(watch) = self.watch.take() else {
            return Trace::default();
        };
        let mut trace = Trace {
            read: watch.read.get(),
            left: watch.replaced.get() & (RC | ESTIMATES),
            names_read: watch.names_read.into_inner(),
            refused: watch.refused.get()
                || has_changed_outside
                || self.has_touched_held()
                || !self.is_same_beside_cells(base),
            memory: watch.memory.most.get(),
            ..Trace::default()
        };
        // Results that are still those from before, but not the same, were read and changed.
        let stores = [
            (R, &self.r_returns, &base.r_returns),
            (E, &self.e_returns, &base.e_returns),
            (S, &self.s_returns, &base.s_returns),
        ];
        for (cell, now, before) in stores {
            if !now.is_from_before() {
                trace.left |= cell;
            } else if !same_results(now, before) {
                trace.left |= cell;
                trace.read |= cell;
            }
        }
        if self.estimation_generation != watch.generation {
            trace.left |= ESTIMATES;
        }
        if self.last_rc != base.last_rc {
            trace.left |= RC;
        }
        if self.active_estimation.is_some() != base.active_estimation.is_some()
            || self.e_returns_have_estimates() != base.e_returns_have_estimates()
        {
            trace.left |= ANY_ESTIMATES;
        }
        let left = &mut trace.names_left;
        if let Some(columns) = self.dataset.columns_changed_since(&base.dataset) {
            left.extend(
                columns
                    .into_iter()
                    .map(|name| (Kind::Column, name.to_string())),
            );
        } else {
            trace.left |= DATA;
            if !self.dataset.keeps_the_same_when_emptied(&base.dataset) {
                trace.left |= SHAPE;
            }
        }
        let (scalars, matrices) = (&self.scalars, &self.matrices);
        differences(Kind::Scalar, scalars, &base.scalars, same_scalar, left);
        differences(Kind::Matrix, matrices, &base.matrices, same_matrix, left);
        let same = |a: &String, b: &String| a == b;
        differences(Kind::Global, &self.globals, &base.globals, same, left);
        // A temporary name that is gone again has left nothing.
        let known = |session: &Self, (kind, name): &Name| match kind {
            Kind::Scalar => session.scalars.contains_key(name),
            Kind::Matrix => session.matrices.contains_key(name),
            Kind::Global => session.globals.contains_key(name),
            Kind::Column => false,
            Kind::Place => {
                session.scalars.contains_key(name) || session.matrices.contains_key(name)
            }
        };
        trace.names_set = watch.names_set.into_inner();
        (trace.names_set).retain(|name| known(self, name) || known(base, name));
        let places = trace.names_set.iter().filter(|name| name.0 == Kind::Place);
        trace.names_left.extend(places.cloned());
        for store in [
            &mut self.r_returns,
            &mut self.e_returns,
            &mut self.s_returns,
        ] {
            store.mark_from_before(false);
        }
        trace
    }

    /// Puts everything back that a run has left, so that the next one can start.
    pub(crate) fn go_back_to(&mut self, base: &Self, trace: &Trace) {
        if trace.left & R != 0 {
            self.r_returns.clone_from(&base.r_returns);
        }
        if trace.left & E != 0 {
            self.e_returns.clone_from(&base.e_returns);
        }
        if trace.left & ESTIMATES != 0 {
            self.active_estimation.clone_from(&base.active_estimation);
            self.estimates_changed();
            self.test_constraints.clone_from(&base.test_constraints);
            self.estimation_generation = base.estimation_generation;
        }
        if trace.left & S != 0 {
            self.s_returns.clone_from(&base.s_returns);
        }
        if trace.left & RC != 0 {
            self.last_rc = base.last_rc;
        }
        let mut other_data = trace.left & DATA != 0;
        for (kind, name) in &trace.names_left {
            match kind {
                Kind::Scalar => put_back(&mut self.scalars, &base.scalars, name),
                Kind::Matrix => put_back(&mut self.matrices, &base.matrices, name),
                Kind::Global => put_back(&mut self.globals, &base.globals, name),
                Kind::Column => other_data = true,
                Kind::Place => self.births.put_back(&base.births, name),
            }
        }
        if other_data {
            self.dataset = base.dataset.clone();
            self.revisions.observed.set(self.dataset.epochs());
        }
        self.displayed_etable.clone_from(&base.displayed_etable);
        self.r_returns_etable_grace = base.r_returns_etable_grace;
    }

    /// Notes that a cell is read.
    #[inline]
    pub(super) fn note_read(&self, cell: Cell) {
        if let Some(watch) = &self.watch
            && !watch.is_replaced(cell)
        {
            watch.note(cell);
            if cell == DATA && !watch.columns_done.replace(true) {
                let columns = self.dataset.variables().iter();
                columns.for_each(|column| self.note_name_read(Kind::Column, &column.name));
            }
        }
    }

    /// Notes that a cell now holds something else than before.
    #[inline]
    pub(super) fn note_replaced(&self, cell: Cell) {
        if let Some(watch) = &self.watch {
            watch.replace(cell);
        }
    }

    #[inline]
    pub(super) fn note_results_read(&self, cell: Cell, results: &ReturnStore) {
        if let Some(watch) = &self.watch
            && results.is_from_before()
        {
            watch.note(cell);
        }
    }

    #[inline]
    pub(super) fn note_estimates_read(&self) {
        if let Some(watch) = &self.watch
            && self.estimation_generation == watch.generation
        {
            watch.note(ESTIMATES);
        }
    }

    /// [`Self::note_estimates_read`] for the constraints of `test`, which are not a part of the
    /// estimates that a fit has left.
    pub(super) fn note_constraints_read(&self) {
        self.note_estimates_read();
        let watch = self.watch.as_ref();
        if watch.is_some_and(|watch| self.estimation_generation == watch.generation) {
            self.note_refused_in_fit();
        }
    }

    pub(super) fn note_any_estimates_read(&self) {
        if let Some(watch) = &self.watch
            && (self.e_returns.is_from_before() || self.estimation_generation == watch.generation)
        {
            watch.note(ANY_ESTIMATES);
        }
    }

    #[inline]
    pub(super) fn note_name_read(&self, kind: impl Into<Kind>, name: &str) {
        if let Some(watch) = &self.watch {
            let name = (kind.into(), name.to_string());
            if !watch.names_set.borrow().contains(&name)
                && watch.names_read.borrow_mut().insert(name)
            {
                watch.compare_again();
            }
        }
    }

    #[inline]
    pub(super) fn note_name_set(&self, kind: impl Into<Kind>, name: &str) {
        if let Some(watch) = &self.watch {
            let mut set = watch.names_set.borrow_mut();
            let mut add = |kind| set.insert((kind, name.to_string()));
            let kind = kind.into();
            add(kind);
            // A name is a scalar or a matrix, whichever is newer.
            match kind {
                Kind::Global | Kind::Column | Kind::Place => {}
                Kind::Scalar => _ = add(Kind::Matrix),
                Kind::Matrix => _ = add(Kind::Scalar),
            }
        }
    }

    /// Has to be called before something happens that no run may do if the runs are to go on beside
    /// each other. An error means that this is one of them, and that it must not happen.
    #[inline]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub(crate) fn refuse_watched(&self) -> Result<(), SessionError> {
        self.note_refused();
        match &self.watch {
            Some(watch) if watch.others.is_some() => Err(SessionError::interrupted()),
            _ => Ok(()),
        }
    }

    /// [`Self::refuse_watched`] for what changes nothing but this session: nobody will look at a
    /// copy after this.
    #[inline]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub(crate) fn note_refused(&self) {
        if let Some(watch) = &self.watch {
            watch.refuse();
        }
    }

    fn notes_of_fit(&self) -> Option<&OfFit> {
        self.watch.as_ref()?.of_fit.as_deref()
    }

    /// Somebody looks at the state of the random numbers.
    pub(super) fn note_rng_read(&self) {
        if let Some(fit) = self.notes_of_fit() {
            fit.has_read_rng.set(true);
        }
    }

    /// The table that is shown now is no longer that of the command before, or there is none.
    pub(super) fn note_new_table(&self) {
        if let Some(fit) = self.notes_of_fit() {
            fit.has_new_table.set(true);
        }
    }

    /// Somebody looks at the table that is shown, which must not be that of the command before a fit.
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub(super) fn note_table_used(&self) {
        if (self.notes_of_fit()).is_some_and(|fit| !fit.has_new_table.get()) {
            self.note_refused_in_fit();
        }
    }

    /// [`Self::note_refused`] for what a repetition may do, but not a fit that is to be kept.
    #[inline]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub(super) fn note_refused_in_fit(&self) {
        if let Some(watch) = self.watch.as_ref().filter(|watch| watch.is_of_fit()) {
            watch.refuse();
        }
    }

    /// Notes that somebody can change these results.
    #[inline]
    pub(super) fn note_lent(&self, results: Cell) {
        if let Some(fit) = self.notes_of_fit() {
            fit.lent.set(fit.lent.get() | results);
        }
    }

    /// Notes how much memory the run needs now, for [`Trace::memory`].
    pub(crate) fn note_memory(&self) {
        let Some(memory) = self.watch.as_ref().map(|watch| &watch.memory) else {
            return;
        };
        let columns = match memory.data.get() {
            Some((epochs, size)) if epochs == self.dataset.epochs() => size,
            _ => {
                let mut sizes = memory.columns.borrow_mut();
                let (mut all, mut largest) = (0usize, 0);
                for variable in self.all_data().flat_map(StataDataset::variables) {
                    let size = sizes.entry(variable.cells_epoch());
                    let size = *size.or_insert_with(|| variable.bytes());
                    all = all.saturating_add(size);
                    largest = size.max(largest);
                }
                // A command makes a new column beside the old one, or beside its values.
                let size = all.saturating_add(largest);
                memory.data.set(Some((self.dataset.epochs(), size)));
                size
            }
        };
        let cells = |matrix: &StataMatrix| matrix.values.len();
        let stores = [
            &self.matrices,
            &self.e_returns.matrices,
            &self.r_returns.matrices,
        ];
        let cells: usize = stores.into_iter().flat_map(Map::values).map(cells).sum();
        // The base of a copy has them, too.
        let matrices = cells.saturating_mul(2 * size_of::<MatrixCell>());
        // An estimator works with the variables of the model and some more of their length.
        let terms = self.e_returns.matrices.get("b").map_or(0, |b| b.cols);
        let model = (terms + 4).saturating_mul(self.dataset.n_obs().saturating_mul(8));
        let size = columns.saturating_add(matrices).saturating_add(model);
        memory.most.set(size.max(memory.most.get()));
    }

    /// An error if this run is one of several, and nobody needs its result any more.
    pub(super) fn check_watch(&self) -> Result<(), SessionError> {
        let Some(watch) = self.watch.as_ref().filter(|watch| !watch.is_of_fit()) else {
            return Ok(());
        };
        if self.has_touched_held() {
            watch.refused.set(true);
        }
        watch.check()
    }

    // Not everything that is looked at matters for the results. These functions note nothing.

    /// The data, for a look that no result depends on.
    pub(crate) const fn dataset_unwatched(&self) -> &StataDataset {
        &self.dataset
    }

    /// Whether it is worth to search a statement for references to a matrix or to `e(b)`. Whoever
    /// finds one reads what it refers to.
    pub(crate) fn may_have_matrix_refs(&self) -> bool {
        !self.matrices.is_empty() || self.e_returns.get_matrix("b").is_some()
    }

    /// The active estimates, only to find out whether others are a copy of them. Whoever made the
    /// copy has read them.
    pub(crate) const fn estimation_to_compare(&self) -> Option<&EstimationResult> {
        self.active_estimation.as_ref()
    }

    /// Runs `command`, which is `clear` or `drop _all`: it gives the data up, but tells something
    /// about them, and keeps something.
    pub(crate) fn giving_up_the_data<T>(
        &mut self,
        command: impl FnOnce(&mut Self) -> Result<T, SessionError>,
    ) -> Result<T, SessionError> {
        let Some(watch) = (self.watch.as_ref()).filter(|watch| !watch.is_replaced(DATA)) else {
            return command(self);
        };
        let read = watch.read.get();
        let names_read = watch.names_read.borrow().clone();
        let result = command(self)?;
        if let Some(watch) = &self.watch
            && self.dataset.n_vars() == 0
        {
            let others = watch.read.get() & !(DATA | SHAPE);
            watch.read.set(read | others | SHAPE);
            let mut names = watch.names_read.borrow_mut();
            names.retain(|name| name.0 != Kind::Column || names_read.contains(name));
            watch.replace(DATA | SHAPE);
        }
        Ok(result)
    }

    /// Runs `command`, which does not depend on the data although it touches them.
    pub(crate) fn not_reading_the_data<T>(&mut self, command: impl FnOnce(&mut Self) -> T) -> T {
        let read = self.watch.as_ref().map(|watch| watch.read.get());
        let result = self.with_columns_done(command);
        if let (Some(watch), Some(before)) = (&self.watch, read) {
            let others = watch.read.get() & !(DATA | SHAPE);
            watch.read.set(others | before);
        }
        result
    }

    fn with_columns_done<T>(&mut self, command: impl FnOnce(&mut Self) -> T) -> T {
        let done = self
            .watch
            .as_ref()
            .map(|watch| watch.columns_done.replace(true));
        let result = command(self);
        if let (Some(watch), Some(done)) = (&self.watch, done) {
            watch.columns_done.set(done);
        }
        result
    }

    /// Runs `command`, which reads the values of no other variables than those of `reads`, and
    /// replaces all values of those of `sets`, or drops or adds them.
    pub(crate) fn with_known_columns<T>(
        &mut self,
        (reads, sets): (&[String], &[String]),
        command: impl FnOnce(&mut Self) -> Result<T, SessionError>,
    ) -> Result<T, SessionError> {
        let emptied = |watch: &Watch| watch.is_replaced(DATA);
        if self.watch.as_deref().is_none_or(emptied) {
            return command(self);
        }
        for name in reads {
            self.note_name_read(Kind::Column, name);
        }
        let result = self.with_columns_done(command)?;
        for name in sets {
            self.note_name_set(Kind::Column, name);
        }
        Ok(result)
    }

    /// Runs `work`, whose changes to the notes of programs from `.ado` files say nothing of what they
    /// hold: a program goes in and out again, or its temporary names end with it.
    pub(crate) fn with_unnoted_spine<T>(&mut self, work: impl FnOnce(&mut Self) -> T) -> T {
        let before = self.ado_spine.was_touched();
        let result = work(self);
        self.ado_spine.note(before);
        result
    }

    /// Exchanges what a copy for runs goes without.
    fn swap_rest(&mut self, other: &mut Rest) {
        let Rest {
            output_buffer,
            output_sink,
            transcript,
            execution_trace,
            log_files,
            written_files,
            mata_vm,
            mata_libraries,
            mata_timers,
            plots,
            displayed_plot,
            ml_store,
            putexcel_target,
            readable_workbook,
            column_summary_cache,
            kept_files,
            known_design,
            kept_fits,
        } = other;
        swap(self.output_buffer.unnoted_mut(), output_buffer);
        swap(self.output_sink.unnoted_mut(), output_sink);
        swap(self.transcript.unnoted_mut(), transcript);
        swap(self.execution_trace.unnoted_mut(), execution_trace);
        swap(self.log_files.unnoted_mut(), log_files);
        swap(self.written_files.unnoted_mut(), written_files);
        swap(self.mata_vm.unnoted_mut(), mata_vm);
        swap(self.mata_libraries.unnoted_mut(), mata_libraries);
        swap(self.mata_timers.unnoted_mut(), mata_timers);
        swap(self.plots.unnoted_mut(), plots);
        swap(self.displayed_plot.unnoted_mut(), displayed_plot);
        swap(self.ml_store.unnoted_mut(), ml_store);
        swap(self.putexcel_target.unnoted_mut(), putexcel_target);
        swap(self.readable_workbook.unnoted_mut(), readable_workbook);
        swap(&mut self.column_summary_cache, column_summary_cache);
        swap(&mut self.kept_files, kept_files);
        swap(&mut self.known_design, known_design);
        swap(&mut self.kept_fits, kept_fits);
    }

    /// A copy for runs, also on another thread.
    pub(crate) fn copy_for_runs(&mut self) -> Self {
        let mut rest = Rest::default();
        self.swap_rest(&mut rest);
        let copy = self.clone();
        self.swap_rest(&mut rest);
        copy
    }

    /// Goes back to when `base` was made by [`Self::copy_for_runs`].
    pub(crate) fn put_back(&mut self, mut base: Self) {
        let mut rest = Rest::default();
        self.swap_rest(&mut rest);
        base.swap_rest(&mut rest);
        *self = base;
        // The estimates of `base`, but the kept fits of `self`.
        self.estimates_changed();
    }

    /// Whether everything but the cells and the names is as in `base`.
    ///
    /// No `..` here: whoever adds a field has to say what a run may do with it. If in doubt, give it
    /// the type `Kept` or `Fixed`.
    fn is_same_beside_cells(&self, base: &Self) -> bool {
        let Self {
            // The cells, and the notes on them.
            dataset: _,
            r_returns: _,
            e_returns: _,
            s_returns: _,
            active_estimation: _,
            test_constraints: _,
            estimation_generation: _,
            last_rc: _,
            scalars: _,
            matrices: _,
            globals: _,
            births: _,
            watch: _,
            // The caller compares them.
            rng: _,
            sort_stream: _,
            // Counters that only tell that something has changed, and stores of results that can
            // be computed again or read from a file.
            long_macro_writes: _,
            revisions: _,
            histogram_build_count: _,
            column_summary_cache: _,
            kept_files: _,
            known_design: _,
            kept_fits: _,
            panel_memory: _,
            // Whoever asks for a run of `margins` has its results in `r()`.
            margins_runs: _,
            zero_byte_marker_pool: _,
            // Nothing changes them within a session, or only its owner does.
            session_id: _,
            incarnation_id: _,
            cancel_token: _,
            memory_fs: _,
            processors_max: _,
            #[cfg(test)]
                ignore_ambient_pkg_env: _,
            #[cfg(test)]
                ssc_base_url_override: _,
            #[cfg(test)]
                allow_loopback_http: _,
            // `each_held`: their types note what happens to them.
            output_buffer: _,
            output_sink: _,
            transcript: _,
            execution_trace: _,
            log_files: _,
            written_files: _,
            mata_vm: _,
            mata_libraries: _,
            mata_timers: _,
            plots: _,
            displayed_plot: _,
            ml_store: _,
            putexcel_target: _,
            readable_workbook: _,
            other_frames: _,
            saved_dta_filedates: _,
            collected_tables: _,
            current_collection: _,
            stored_estimates: _,
            stored_estimate_order: _,
            stored_estimate_slots: _,
            programs: _,
            file_handles: _,
            private_temp_dir: _,
            ado_path: _,
            ado_sysdirs: _,
            site_ado_dir: _,
            community_dispatch_policy: _,
            shadowed_local_ado_warnings: _,
            ado_programs: _,
            ado_traced: _,
            ado_private: _,
            execution_policy: _,
            workspace_policy: _,
            shell_policy: _,
            network_policy: _,
            webuse_address: _,
            ado_spine: _,
            data_glue: _,
            current_plot_name: _,
            plot_counter: _,
            // Everything else has to be the same.
            working_directory,
            current_frame,
            last_regex_captures,
            local_frames,
            program_class_stack,
            in_vce_bootstrap,
            typed_fit,
            in_by_group,
            in_later_by_group,
            smcl,
            output_enabled,
            version,
            user_version,
            caller_version,
            own_dates,
            default_numeric_type,
            varabbrev,
            matsize,
            searches_left,
            row_restriction,
            defer_esample,
            deferred_esample_rows,
            by_recall_depth,
            by_group_context,
            frame_resources,
            temp_counter,
            tempfile_counter,
            else_skip,
            pending_r_returns,
            ado_context,
            processors,
            // What `etable` would show. Runs that each show something of their own differ in no way
            // that a later one can read.
            displayed_etable,
            r_returns_etable_grace,
        } = self;
        let held = |a: &Vec<FrameResources>, b: &Vec<FrameResources>| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_resources(a, b))
        };
        let same_pending = |a: &Vec<Option<ReturnStore>>, b: &Vec<Option<ReturnStore>>| {
            let same = |(a, b): (&Option<ReturnStore>, &Option<ReturnStore>)| match (a, b) {
                (Some(a), Some(b)) => same_results(a, b),
                (None, None) => true,
                _ => false,
            };
            a.len() == b.len() && a.iter().zip(b).all(same)
        };
        local_frames.is_same(&base.local_frames)
            && held(frame_resources, &base.frame_resources)
            && same_pending(pending_r_returns, &base.pending_r_returns)
            && *smcl == base.smcl
            && last_regex_captures.unnoted() == base.last_regex_captures.unnoted()
            && *working_directory == base.working_directory
            && *current_frame == base.current_frame
            && *program_class_stack == base.program_class_stack
            && *in_vce_bootstrap == base.in_vce_bootstrap
            && *typed_fit == base.typed_fit
            && *in_by_group == base.in_by_group
            && *in_later_by_group == base.in_later_by_group
            && *output_enabled == base.output_enabled
            && *version == base.version
            && *user_version == base.user_version
            && caller_version.to_bits() == base.caller_version.to_bits()
            && *own_dates == base.own_dates
            && *default_numeric_type == base.default_numeric_type
            && *varabbrev == base.varabbrev
            && *matsize == base.matsize
            && *searches_left == base.searches_left
            && *row_restriction == base.row_restriction
            && *defer_esample == base.defer_esample
            && *deferred_esample_rows == base.deferred_esample_rows
            && *by_recall_depth == base.by_recall_depth
            // Whoever starts repetitions does it for all rows.
            && by_group_context.is_none()
            && base.by_group_context.is_none()
            && *temp_counter == base.temp_counter
            && *tempfile_counter == base.tempfile_counter
            && *else_skip == base.else_skip
            && *ado_context == base.ado_context
            && *processors == base.processors
            && displayed_etable.is_some() == base.displayed_etable.is_some()
            && *r_returns_etable_grace == base.r_returns_etable_grace
    }
}

fn put_back<V: Clone>(now: &mut Map<String, V>, base: &Map<String, V>, name: &str) {
    match base.get(name) {
        Some(value) => now.insert(name.to_string(), value.clone()),
        None => now.remove(name),
    };
}

#[cfg(test)]
mod tests {
    /// The parts of the session of the types `Kept` and `Fixed`, as their struct tells, are those
    /// that the notes go through.
    #[test]
    fn every_held_part_is_looked_at() {
        let (session, here) = (include_str!("mod.rs"), include_str!("watch.rs"));
        let fields = session.split("pub struct StataSession {").nth(1).unwrap();
        let fields = fields.split("\n}").next().unwrap();
        let of_type = |kind: &str| -> Vec<&str> {
            let fields = fields.lines().filter(|line| line.contains(kind));
            fields
                .map(|line| line.split(':').next().unwrap().trim())
                .map(|name| name.trim_start_matches("pub(crate) "))
                .collect()
        };
        let looked_at = here.split("macro_rules! each_held").nth(1).unwrap();
        let looked_at = looked_at.split("\n}").next().unwrap();
        let (kept, fixed) = looked_at.split_once("Of the type `Fixed`").unwrap();
        let names = |text: &'static str| -> Vec<&str> {
            let parts = text.split("$do!($self.").skip(1);
            parts.map(|part| part.split(')').next().unwrap()).collect()
        };
        let sorted = |mut names: Vec<&'static str>| {
            names.sort_unstable();
            names
        };
        assert_eq!(sorted(of_type(": Kept<")), sorted(names(kept)));
        assert_eq!(sorted(of_type(": Fixed<")), sorted(names(fixed)));
    }
}
