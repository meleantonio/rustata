//! Results of fits that are put back when the same fit comes again.
//!
//! A do-file is run again and again while it is written, and most of its estimation commands find
//! everything as it was the time before. Then the results and the output of the first time are put
//! back. Nothing but the time tells the difference.
//!
//! A fit is a function of what it reads. So the first time everything that it reads is noted, by the
//! types that hold it and not by a guess from its text ([`super::watch`], [`super::held`],
//! `dataset::reads`). It is only kept if all of that is something that can be compared later:
//!
//! - the text of the command,
//! - the cells of the variables that it looked at, by their token, the same memory, or a number of
//!   128 bits ([`ColumnData::fingerprint`]),
//! - all that the data have beside their cells, whether it was read or not ([`Shape`]),
//! - the settings of the session, whether they were read or not ([`Settings`]),
//! - the rows of `e(sample)`, the state of the random numbers and `c(changed)`, if it looked at them.
//!
//! A fit that looks at anything else is not kept: other results, scalars, matrices, macros, files,
//! the program that it runs in. Nor is one that draws a random number, that leaves anything else than
//! results and output, or that failed.
//!
//! So there are only two ways to read a part of the session: one that is noted, or a function that
//! hands out nothing but what is compared, such as [`StataSession::spine_settings`]. And what a fit has
//! not written is not put back, because it need not be what it was when the fit ran.
//!
//! `margins` reads the estimates of the fit before it. It is found again if those that stand are the
//! ones that the same kept fit has left ([`KeptFits::standing`]), and `e()` holds the same.
//!
//! Only results, output and those numbers stay in memory, never the columns ([`Column`]), and
//! matrices in a small form ([`packed`]). They have a limit ([`most_bytes`]). If they reach it, those
//! stay that save the most time for their memory ([`shelf`]). When the memory of the machine runs
//! out, all of them go ([`release_all`]).
//!
//! `RUSTATA_KEEP_FITS=0` turns all this off. If a result differs with it, the fault is here.

#[cfg(any(test, debug_assertions))]
mod check;
mod packed;
mod shelf;
#[cfg(test)]
mod tests;

pub(crate) use shelf::release_all;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use rustata_mata::sort_order::SortStream;

use packed::{Estimates, Packer, Results};
use shelf::OwnShelf;

use super::held::Held;
use super::scalar_map::{LaterId, PlannedNumber};
use super::watch::{self, Watch, each_held};
use super::{
    DisplayedEtable, EstimationResult, ProgramClass, ReturnStore, SessionError, StataMatrix,
    StataSession, StataStorageType, Version, smcl,
};
use crate::dataset::{
    ColumnData, DatasetEpochs, NotedSince, Shape, Shared, SmallMarks, StataDataset, ts_ops,
};
use crate::estimation::estimability::{DesignAliasSnapshot, capture_weights_for_estimation};
use crate::estimation::factor::TermRules;
use crate::estimation::margins::MarginsSave;
use crate::outside::WatchedRun;
use crate::runtime::ado_spine::SpineSettings;
use crate::runtime::rng::StataRng;

/// The most that all results together may take, whatever the data take.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MOST_BYTES: usize = 512 << 20;
/// The same in a browser. There it is also no more than the data take, but small data may have
/// [`FEW_BYTES`] in any case.
#[cfg(target_arch = "wasm32")]
pub(crate) const MOST_BYTES: usize = 64 << 20;
#[cfg(target_arch = "wasm32")]
const FEW_BYTES: usize = 4 << 20;
/// Of the same command, with other data each time.
const MOST_OF_ONE_TEXT: usize = 8;
/// A shorter fit is over before its results are found.
const SHORT: Duration = Duration::from_millis(1);
/// The share of the time of all fits that may go into numbers of columns that are not needed in the
/// end, with some to begin with.
const SHARE: u32 = 50;
const TO_BEGIN_WITH: Duration = Duration::from_millis(1);
/// Bytes of numbers that [`ColumnData::fingerprint`] reads in a nanosecond, with a reserve.
const BYTES_PER_NANOSECOND: usize = 4;
/// With fewer known columns than this nobody looks which of them are still of use.
const FEW_COLUMNS: usize = 64;

/// With this many variables their names, types and labels are looked at when the fit is over: if it was
/// a short one, that would have been the longer part.
const MANY_VARIABLES: usize = 500;
/// About how long that takes for each variable.
const NANOSECONDS_FOR_A_VARIABLE: usize = 50;
/// About how long it takes to pack a cell of `e()`, and to find the same one in the estimates. A
/// simple regression on thousands of dummies takes only some times as long for each cell of `e(V)`.
const NANOSECONDS_FOR_A_CELL: usize = 5;

/// About how long it takes to copy 1,000 bytes of labels, notes or characteristics. The data have them
/// in common with a fit that is kept: whoever changes them after it has to copy all of them.
const NANOSECONDS_FOR_LABELS: usize = 750;
/// So many bytes of them may be held without a fit that is kept. To copy them takes no longer than to
/// look at all names again.
const FEW_LABELS: usize = 64 << 10;

/// Whether `RUSTATA_KEEP_FITS=0` is set.
fn is_turned_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        super::kept_files::says_no(std::env::var_os("RUSTATA_KEEP_FITS").as_deref())
    })
}

/// Whether each kept fit is computed all the same and compared: in the tests of this crate, and in
/// other builds with debug assertions if `RUSTATA_CHECK_KEPT_FITS` is set. Then every fit is kept,
/// however short.
pub(crate) fn are_checked() -> bool {
    static CHECKED: OnceLock<bool> = OnceLock::new();
    cfg!(test)
        || cfg!(debug_assertions)
            && *CHECKED.get_or_init(|| std::env::var_os("RUSTATA_CHECK_KEPT_FITS").is_some())
}

/// Whether a test leaves out this part of the comparisons on purpose, to see that the check finds out.
#[cfg(not(test))]
const fn is_overlooked(_part: &'static str) -> bool {
    false
}
#[cfg(test)]
use tests::is_overlooked;

/// The settings of a session that a fit may read. They are compared by value, whether it did or not.
#[derive(Debug, PartialEq)]
struct Settings {
    working_directory: PathBuf,
    current_frame: String,
    program_class_stack: Vec<ProgramClass>,
    ado_context: Vec<Option<Arc<str>>>,
    smcl: smcl::SmclState,
    output_enabled: bool,
    version: Version,
    user_version: Version,
    caller_version: u64,
    own_dates: bool,
    default_numeric_type: StataStorageType,
    varabbrev: [bool; 2],
    /// `stepwise` has rules of its own for the bases of its fits.
    term_rules: TermRules,
    matsize: u32,
    processors: [usize; 2],
    /// All of `SpineSettings`: `set level`, also as text, and the constraints
    level: (Option<u64>, String),
    constraints: Vec<(u32, String)>,
    /// `StataSession::set_options`
    options: BTreeMap<String, String>,
}

/// Counters that no fit reads without moving them.
#[derive(Debug, PartialEq)]
struct Counters {
    temp_counter: u64,
    tempfile_counter: u64,
    long_macro_writes: u64,
    else_skip: bool,
}

/// The cells of a variable, as a fit has seen them.
struct Column {
    token: u64,
    /// To find the same memory again. As long as this points to it nobody can write there, and
    /// whoever wants to change the column moves it to another place. The cells themselves go with the
    /// last owner: what stays is the head of a `ColumnData`.
    cells: Weak<ColumnData>,
    bytes: usize,
    fingerprint: OnceLock<u128>,
}

/// The rows of a sample, one bit for each.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Sample {
    rows: usize,
    /// Empty: all rows.
    bits: Vec<u64>,
}

/// Text on its way to the user, in the form in which the fit has handed it over.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Printed {
    Line(String),
    Text(String),
    Smcl(String, bool),
}

/// What [`DesignAliasSnapshot`] holds, without the columns: those are taken from the data again.
#[derive(Debug)]
struct Snapshot {
    /// Their names, such as `x` or `L.x`.
    columns: Vec<String>,
    has_weights: bool,
}

/// The commands of which the session keeps what they leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// It leaves new estimates, whatever stood there.
    Fit,
    /// It reads the estimates of a fit and leaves them alone, as `margins` does.
    After,
}

/// The estimates that stand when a kept fit has left them: its number, and the name and the title
/// that `estimates store` has given them since.
#[derive(Clone, PartialEq)]
struct Standing {
    fit: u64,
    name: Option<String>,
    title: Option<String>,
}

impl Standing {
    fn of(fit: u64) -> Self {
        Self {
            fit,
            name: None,
            title: None,
        }
    }
}

/// The estimates that a command has read.
struct Read {
    of: Standing,
    /// `e()` is compared all the same: programs can change it.
    e_returns: Arc<Results>,
    /// The number of `e()` for later, which `e_returns` does not have.
    later: Option<LaterId>,
    /// What `e_returns` takes, without what the fit has as well.
    bytes: usize,
}

/// The estimates that a fit has left.
struct Left {
    e_returns: Arc<Results>,
    /// Without what follows.
    estimates: Estimates,
    sample: Arc<Sample>,
    snapshot: Option<Snapshot>,
    later: Option<(String, PlannedNumber)>,
    /// How many times the estimates got a new number.
    generations: u64,
    /// The marks of changes before and after, if the fit has not only changed the sample.
    tokens: Option<(DatasetEpochs, DatasetEpochs)>,
    /// Whether the fit made a variable with a name like those of temporary variables.
    made_temporary: bool,
}

/// What `etable` shows after a fit, which can be a copy of the estimates.
struct Table {
    /// Without them.
    beside: DisplayedEtable,
    estimates: Option<Estimates>,
}

/// A fit, or a command after one, with all that it has read and left.
pub(crate) struct Fit {
    number: u64,
    text: String,
    // Read:
    settings: Settings,
    shape: Arc<Shape>,
    columns: Vec<(usize, Arc<Column>)>,
    /// Where the random numbers of `sort` stood, if the fit has looked at them.
    stream: Option<SortStream>,
    /// `e(sample)`, if the fit has looked at it: `Some(None)` if there was none.
    sample: Option<Option<Arc<Sample>>>,
    /// The state of the random numbers, if the fit has looked at it.
    rng: Option<StataRng>,
    /// `c(changed)`, if the fit has looked at it or could have set it.
    changed: Option<bool>,
    /// The estimates, for a command of the kind [`Kind::After`].
    read: Option<Read>,
    // Left. What the command has not replaced is `None`: it stays what it is when that comes again.
    r_returns: Option<ReturnStore>,
    s_returns: Option<ReturnStore>,
    /// `None` for a command of the kind [`Kind::After`].
    left: Option<Left>,
    /// `Some(None)` if no table is shown any more.
    displayed_etable: Option<Option<Table>>,
    last_rc: Option<i32>,
    /// What `margins` has added for `_marg_save`.
    margins_run: Option<Arc<MarginsSave>>,
    /// There is none before a fit that is kept.
    last_level: Option<f64>,
    stream_moved: (SortStream, SortStream),
    printed: Vec<Printed>,
    took: Duration,
    /// What the results take, without those parts that several fits share.
    bytes: usize,
}

/// The fits of a session. A copy of the session begins without any.
#[derive(Default)]
pub(super) struct KeptFits {
    shelf: OwnShelf,
    /// Columns by token: those of the fits, and others whose number is known.
    columns: BTreeMap<u64, Arc<Column>>,
    /// The tokens of those whose number is not known.
    waiting: BTreeSet<u64>,
    /// With this many [`Self::column`] looks for those that are of no use any more.
    most_columns: usize,
    /// How long the looks at data with many variables may still take that are only of use for a fit
    /// which changes the data and puts them back: see [`StataSession::data_before_fit`].
    for_looks: Duration,
    /// The fit whose estimates stand as it has left them, but for `e()`.
    standing: Option<Standing>,
    last_number: u64,
    /// The time that all fits have taken.
    fitting: Duration,
    /// The time that went into numbers of columns, without those that a fit was found with.
    counting: Duration,
    /// How many fits were put back, and why the last one that ran was not kept.
    #[cfg(any(test, debug_assertions))]
    pub(super) found: usize,
    #[cfg(any(test, debug_assertions))]
    pub(super) refused: Option<&'static str>,
    /// The line of the source that did not want it, if one did.
    #[cfg(any(test, debug_assertions))]
    pub(super) refused_at: Option<String>,
    /// In the place of [`most_bytes`], and of the time that the next fit takes.
    #[cfg(test)]
    limit: Option<usize>,
    #[cfg(test)]
    took: Option<Duration>,
    /// See [`Self::keeps_all`].
    #[cfg(test)]
    is_choosy: bool,
}

impl Clone for KeptFits {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for KeptFits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shelf = self.shelf.lock();
        let texts = shelf.fits().map(|fit| &fit.text);
        f.debug_set().entries(texts).finish()
    }
}

/// What has to be known from before a fit.
struct Before {
    settings: Settings,
    counters: Counters,
    /// `None` if it can be found out after the fit: [`MANY_VARIABLES`].
    shape: Option<Arc<Shape>>,
    /// The token of all but the samples.
    token: u64,
    /// The tokens of the cells of each variable, `None` if that would take too long.
    cells: Option<Vec<u64>>,
    tokens: DatasetEpochs,
    temporary_mark: u64,
    marks: SmallMarks,
    stream: SortStream,
    rng: StataRng,
    generation: u64,
    /// How many runs of `margins` there were.
    margins_runs: u64,
    sample: Option<Shared<Vec<bool>>>,
    /// For a command of the kind [`Kind::After`].
    read: Option<Read>,
    noted_since: NotedSince,
}

/// What the notes of a run tell.
struct Seen {
    watch: Watch,
    /// Whether `r()`, `e()` and `s()` are new ones.
    replaced: [bool; 3],
    /// The part of the session that was used although no fit may.
    part: Option<&'static str>,
    stream: bool,
    has_asked_outside: bool,
}

/// Ends the notes, also after an error or a panic.
struct Watching<'a>(&'a mut StataSession);

impl Watching<'_> {
    fn end(self, outside: &WatchedRun) -> Seen {
        let part = self.0.part_used_by_fit();
        let stream = self.0.sort_stream.was_used();
        let results = [&self.0.r_returns, &self.0.e_returns, &self.0.s_returns];
        let replaced = results.map(|results| !results.is_from_before());
        let watch = self.0.watch.take().map(|watch| *watch);
        Seen {
            watch: watch.unwrap_or_default(),
            replaced,
            part,
            stream,
            has_asked_outside: outside.has_asked(),
        }
    }
}

impl Drop for Watching<'_> {
    fn drop(&mut self) {
        self.0.watch = None;
        self.0.mark_results_from_before(false);
    }
}

/// Lets go of the labels that no kept fit has, however the run of a fit ends: with one that is kept or
/// not, with an error or with a panic.
struct Recording<'a>(&'a mut StataSession);

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        self.0.kept_fits.shelf.lock().let_labels_go(FEW_LABELS);
    }
}

impl Settings {
    /// Whether these are the same, but for the parts that a test overlooks.
    fn is_same(&self, other: &Self) -> bool {
        let Self {
            working_directory,
            current_frame,
            program_class_stack,
            ado_context,
            smcl,
            output_enabled,
            version,
            user_version,
            caller_version,
            own_dates,
            default_numeric_type,
            varabbrev,
            term_rules,
            matsize,
            processors,
            level,
            constraints,
            options,
        } = self;
        let or = |part: &'static str, same: bool| is_overlooked(part) || same;
        or(
            "working directory",
            *working_directory == other.working_directory,
        ) && or("frame", *current_frame == other.current_frame)
            && or(
                "programs",
                *program_class_stack == other.program_class_stack,
            )
            && or("ado files", *ado_context == other.ado_context)
            && or("line size", *smcl == other.smcl)
            && or("quietly", *output_enabled == other.output_enabled)
            && or("version", *version == other.version)
            && or("user version", *user_version == other.user_version)
            && or("caller version", *caller_version == other.caller_version)
            && or("rule of dates", *own_dates == other.own_dates)
            && or("type", *default_numeric_type == other.default_numeric_type)
            && or("varabbrev", *varabbrev == other.varabbrev)
            && or("rules of terms", *term_rules == other.term_rules)
            && or("matsize", *matsize == other.matsize)
            && or("processors", *processors == other.processors)
            && or("level", *level == other.level)
            && or("constraints", *constraints == other.constraints)
            && or("options", *options == other.options)
    }
}

impl Column {
    fn new(token: u64, cells: Option<&Arc<ColumnData>>) -> Self {
        Self {
            token,
            cells: cells.map_or_else(Weak::new, Arc::downgrade),
            bytes: cells.map_or(0, |cells| cells.bytes()),
            fingerprint: OnceLock::new(),
        }
    }

    /// Whether these cells are known to be the same without a look at them.
    fn is_surely(&self, (token, cells): (u64, Option<&Arc<ColumnData>>)) -> bool {
        self.token == token
            || cells.is_some_and(|cells| {
                // A `Weak` that never had anything points nowhere, `cells` never does.
                std::ptr::eq(self.cells.as_ptr(), Arc::as_ptr(cells))
            })
    }

    /// Whether neither the number is known nor the cells are there. Then nobody can tell the column
    /// from another one.
    fn is_lost(&self) -> bool {
        self.fingerprint.get().is_none() && self.cells.strong_count() == 0
    }

    /// About how long it takes to find the number, nothing if it is there.
    fn cost(&self) -> Duration {
        match self.fingerprint.get() {
            Some(_) => Duration::ZERO,
            None => Duration::from_nanos((self.bytes / BYTES_PER_NANOSECOND) as u64),
        }
    }

    /// `None` if it is not known and the cells are gone.
    fn fingerprint(&self) -> Option<u128> {
        if let Some(known) = self.fingerprint.get() {
            return Some(*known);
        }
        let cells = self.cells.upgrade()?;
        Some(*self.fingerprint.get_or_init(|| cells.fingerprint()))
    }
}

/// 64 rows as the bits of a word, the first row as the lowest bit.
fn one_bit_each(rows: &[bool; 64]) -> u64 {
    let eights = rows.as_chunks::<8>().0.iter().enumerate();
    eights.fold(0, |word, (at, eight)| {
        // The factor moves the lowest bit of byte `i` to bit `56 + i`, and no two bits meet.
        let bytes = u64::from_le_bytes(eight.map(u8::from));
        word | (bytes.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * at)
    })
}

/// All rows as such words. Behind the last row are zeros.
fn words_of(rows: &[bool]) -> impl Iterator<Item = u64> {
    let (words, rest) = rows.as_chunks::<64>();
    let last = (!rest.is_empty()).then(|| {
        let mut rows = [false; 64];
        rows[..rest.len()].copy_from_slice(rest);
        one_bit_each(&rows)
    });
    words.iter().map(one_bit_each).chain(last)
}

impl Sample {
    fn new(rows: &[bool]) -> Self {
        let mut bits: Vec<u64> = words_of(rows).collect();
        let used = bits.iter().map(|word| word.count_ones() as usize);
        if used.sum::<usize>() == rows.len() {
            bits = Vec::new();
        }
        Self {
            rows: rows.len(),
            bits,
        }
    }

    /// Whether these are the rows.
    fn is(&self, rows: &[bool]) -> bool {
        self.rows == rows.len()
            && if self.bits.is_empty() {
                let mut parts = rows.chunks(64);
                parts.all(|part| part.iter().fold(true, |all, &used| all & used))
            } else {
                words_of(rows).eq(self.bits.iter().copied())
            }
    }

    fn rows(&self) -> Vec<bool> {
        if self.bits.is_empty() {
            return vec![true; self.rows];
        }
        let mut rows = Vec::with_capacity(self.rows);
        for (at, word) in self.bits.iter().enumerate() {
            let in_word = 64.min(self.rows - 64 * at);
            rows.extend((0..in_word).map(|bit| word >> bit & 1 == 1));
        }
        rows
    }
}

fn bytes_of_text(text: &str) -> usize {
    size_of::<String>() + text.len()
}

fn bytes_of_matrix(matrix: &StataMatrix) -> usize {
    let stripes = matrix.row_stripes.iter().chain(&matrix.col_stripes);
    let stripes = stripes.map(|(eq, name)| bytes_of_text(eq) + bytes_of_text(name));
    size_of_val(matrix.values.as_slice()) + stripes.sum::<usize>()
}

fn bytes_of_texts(texts: &BTreeMap<String, String>) -> usize {
    let texts = texts.iter();
    texts
        .map(|(a, b)| bytes_of_text(a) + bytes_of_text(b))
        .sum()
}

fn bytes_of_results(results: &ReturnStore) -> usize {
    let matrices = results.matrices.values().map(bytes_of_matrix);
    matrices.sum::<usize>() + bytes_of_texts(&results.macros) + 80 * results.scalars.len()
}

/// Without the sample, the snapshot and `e(V)`.
fn bytes_of_estimates(estimates: &EstimationResult) -> usize {
    let matrices = estimates.extra_matrices.values().map(bytes_of_matrix);
    let effects = estimates
        .absorbed_fe
        .iter()
        .map(|fe| fe.group_values.bytes());
    let levels = estimates.design.factor_levels.values().map(Vec::len);
    // A column has its name twice, and a part or two with the name of a variable.
    let columns = 400 * estimates.design.columns.len() + 100 * estimates.stripes.len();
    size_of_val(estimates.b.as_slice())
        + matrices.sum::<usize>()
        + effects.sum::<usize>()
        + 8 * levels.sum::<usize>()
        + columns
        + bytes_of_texts(&estimates.macros)
        + 80 * estimates.scalars.len()
}

impl Table {
    fn new(table: &DisplayedEtable, packer: &mut Packer) -> Self {
        let DisplayedEtable::Estimation {
            cmd,
            level,
            eform,
            eform_title,
            vsquish,
            beta,
            shown,
            replayed_est: Some(estimates),
        } = table
        else {
            return Self {
                beside: table.clone(),
                estimates: None,
            };
        };
        let mut packed = Estimates::new(estimates, packer);
        // As a rule these are empty already.
        packed.beside.esample.clone_from(&estimates.esample);
        let snapshot = &estimates.design.alias_snapshot;
        packed.beside.design.alias_snapshot.clone_from(snapshot);
        Self {
            beside: DisplayedEtable::Estimation {
                cmd: cmd.clone(),
                level: *level,
                eform: *eform,
                eform_title: eform_title.clone(),
                vsquish: *vsquish,
                beta: *beta,
                shown: *shown,
                replayed_est: None,
            },
            estimates: Some(packed),
        }
    }

    fn all(&self) -> DisplayedEtable {
        let mut table = self.beside.clone();
        if let DisplayedEtable::Estimation { replayed_est, .. } = &mut table {
            let estimates = self.estimates.as_ref();
            *replayed_est = estimates.map(|estimates| Box::new(estimates.all()));
        }
        table
    }

    /// Without the packed matrices.
    fn bytes(&self) -> usize {
        let cells = match &self.beside {
            DisplayedEtable::EstimatesTable { rows, .. } => {
                let cells = rows.iter().flatten();
                cells.map(|cell| bytes_of_text(cell)).sum()
            }
            DisplayedEtable::Estimation { .. } | DisplayedEtable::Margins { .. } => 0,
        };
        let estimates = self.estimates.as_ref();
        let of = |estimates: &Estimates| {
            bytes_of_estimates(&estimates.beside) + estimates.beside.esample.len()
        };
        cells + estimates.map_or(0, of)
    }
}

/// Whether so much work to keep a fit would be a noticeable part of the time that it `took`.
fn is_long_beside(took: Duration, nanoseconds: usize) -> bool {
    Duration::from_nanos(nanoseconds as u64) > took / 10
}

/// Whether to copy so many `bytes` of labels would be too much beside the time that a fit `took`. It may
/// be a larger part than other work: labels are rarely changed.
fn are_long_labels(took: Duration, bytes: usize) -> bool {
    Duration::from_nanos((bytes / 1000 * NANOSECONDS_FOR_LABELS) as u64) > took / 2
}

/// The most that the results may take beside these data.
#[cfg(target_arch = "wasm32")]
fn most_bytes(data: &StataDataset) -> usize {
    data.bytes_unnoted().clamp(FEW_BYTES, MOST_BYTES)
}

/// The most that the results may take: an eighth of the memory that is free now, if the system tells,
/// and never more than an eighth of what the machine has.
#[cfg(not(target_arch = "wasm32"))]
fn most_bytes(_data: &StataDataset) -> usize {
    let of_machine = usize::try_from(super::kept_files::most_held_bytes()).unwrap_or(usize::MAX);
    let free = crate::heap::free_memory().unwrap_or(usize::MAX);
    MOST_BYTES.min(of_machine).min(free / 8)
}

impl Snapshot {
    /// Of `snapshot`, which belongs to these estimates and `data`. `None` if it holds anything that
    /// the data do not have.
    fn of(
        snapshot: &DesignAliasSnapshot,
        estimates: &EstimationResult,
        data: &StataDataset,
    ) -> Option<Self> {
        // No `..` here: whoever adds a field has to say where it comes from.
        let DesignAliasSnapshot {
            n_obs,
            columns,
            esample,
            weights,
        } = snapshot;
        let is_of_data = |(name, cells): &(String, Arc<ColumnData>)| {
            if let Some(place) = data.variable_index(name) {
                let now = data.column_unnoted(place).1;
                return now.is_some_and(|now| Arc::ptr_eq(now, cells));
            }
            // `L.x` was only there while the fit ran.
            ts_ops::temporary_column(data, name).is_some_and(|again| {
                Arc::ptr_eq(&again, cells) || again.fingerprint() == cells.fingerprint()
            })
        };
        let same = *n_obs == data.n_obs()
            && **esample == estimates.esample
            && columns.iter().all(is_of_data);
        same.then(|| Self {
            columns: columns.iter().map(|(name, _)| name.clone()).collect(),
            has_weights: weights.is_some(),
        })
    }

    /// The snapshot again, for a session that holds the same data.
    fn again(&self, estimates: &EstimationResult, session: &StataSession) -> DesignAliasSnapshot {
        let command = estimates.macros.get("cmd").unwrap_or(&estimates.cmd);
        let text = |name: &str| estimates.macros.get(name).map(String::as_str);
        let weights = (self.has_weights)
            .then(|| capture_weights_for_estimation(session, command, text("wtype"), text("wexp")))
            .flatten();
        let data = &session.dataset;
        let columns = self.columns.iter().map(|name| {
            let variable = data.variable(name);
            let cells = variable.map(|variable| variable.data_arc());
            let cells = cells.or_else(|| ts_ops::temporary_column(data, name));
            (name.clone(), cells.expect("the data are the same"))
        });
        DesignAliasSnapshot {
            n_obs: data.n_obs(),
            columns: columns.collect(),
            esample: Arc::new(estimates.esample.clone()),
            weights,
        }
    }
}

impl KeptFits {
    /// The column with this token.
    fn column(&mut self, token: u64, cells: Option<&Arc<ColumnData>>) -> Arc<Column> {
        if self.columns.len() >= self.most_columns {
            self.forget_columns();
        }
        let mut new = || {
            self.waiting.insert(token);
            Arc::new(Column::new(token, cells))
        };
        let column = self.columns.entry(token).or_insert_with(&mut new);
        if cells.is_some() && column.is_lost() {
            // The last time its rows were still to be copied out of another column.
            *column = new();
        }
        Arc::clone(column)
    }

    /// Forgets the columns that nobody has any more and that no fit needs.
    fn forget_columns(&mut self) {
        (self.columns)
            .retain(|_, column| Arc::strong_count(column) > 1 || column.cells.strong_count() > 0);
        self.waiting
            .retain(|token| self.columns.contains_key(token));
        self.most_columns = FEW_COLUMNS.max(2 * self.columns.len());
    }

    /// Whether there is time for this much more that may be in vain.
    fn has_time_for(&self, cost: Duration) -> bool {
        are_checked() || self.counting + cost <= self.fitting / SHARE + TO_BEGIN_WITH
    }

    /// Finds the numbers of the columns of the fits, as far as there is time. Those that have to
    /// wait can be found later, as long as their cells are there.
    fn count_columns(&mut self) {
        let start = Instant::now();
        let before = self.counting;
        while let Some(token) = self.waiting.last().copied() {
            let column = self.columns.get(&token).filter(|column| !column.is_lost());
            if let Some(column) = column.cloned() {
                if !self.has_time_for(column.cost()) {
                    break;
                }
                column.fingerprint();
                self.counting = before + start.elapsed();
            }
            self.waiting.remove(&token);
        }
    }

    /// Whether each fit is kept that can be, however short it was and however long that takes.
    fn keeps_all(&self) -> bool {
        #[cfg(test)]
        if self.is_choosy {
            return false;
        }
        are_checked()
    }

    fn add(&mut self, fit: Fit, limit: usize) -> Option<Arc<Fit>> {
        self.fitting += fit.took;
        let added = self.shelf.add(fit, limit);
        self.count_columns();
        added
    }

    /// The most that the results may take beside `data`.
    fn limit(&self, data: &StataDataset) -> usize {
        #[cfg(test)]
        if let Some(limit) = self.limit {
            return limit;
        }
        most_bytes(data)
    }

    /// All fits, the first one that ran as the first.
    #[cfg(test)]
    fn fits(&self) -> Vec<Arc<Fit>> {
        let mut fits: Vec<_> = self.shelf.lock().fits().cloned().collect();
        fits.sort_unstable_by_key(|fit| fit.number);
        fits
    }
}

impl Fit {
    /// The sample that it has read and the one that it has left, or only one if it is the same.
    fn samples(&self) -> impl Iterator<Item = &Arc<Sample>> {
        let read = self.sample.iter().flatten().next();
        let left = self.left.as_ref().map(|left| &left.sample);
        let left = left.filter(|left| read.is_none_or(|read| !Arc::ptr_eq(read, left)));
        read.into_iter().chain(left)
    }

    fn kind(&self) -> Kind {
        match self.left {
            Some(_) => Kind::Fit,
            None => Kind::After,
        }
    }
}

impl StataSession {
    /// Somebody has changed the estimates, or could do so: they are no longer those of a kept fit.
    /// Whoever writes to `active_estimation` has to call this.
    pub(super) fn estimates_changed(&mut self) {
        self.kept_fits.standing = None;
    }

    /// Gives the estimates the name, and the title if there is one, under which `estimates store`
    /// has stored them. They are new estimates for whoever goes by their number, but what a kept fit
    /// has left they are still.
    pub(crate) fn name_active_estimation(&mut self, name: &str, title: Option<String>) {
        let Some(mut named) = self.active_estimation.clone() else {
            return;
        };
        let mut standing = self.kept_fits.standing.take();
        let mut set = |key: &str, text: &str| {
            named.macros.insert(key.to_string(), text.to_string());
        };
        set("_estimates_name", name);
        if let Some(title) = &title {
            set("_estimates_title", title);
        }
        self.set_active_estimation(Some(named));
        if let Some(standing) = &mut standing {
            standing.name = Some(name.to_string());
            standing.title = title.or(standing.title.take());
        }
        self.kept_fits.standing = standing;
    }

    /// Whether the estimates are those of a kept fit, so that a command after it could be kept, too.
    pub(crate) fn has_kept_estimates(&self) -> bool {
        self.kept_fits.standing.is_some()
    }

    /// The estimates that a command after a fit reads.
    fn estimates_to_read(&self) -> Option<Read> {
        let of = self.kept_fits.standing.clone()?;
        let shelf = self.kept_fits.shelf.lock();
        let kept = Arc::clone(&shelf.fit(of.fit)?.left.as_ref()?.e_returns);
        drop(shelf);
        let later = self.e_returns.scalars.later_id();
        let (e_returns, bytes) = match kept.are(&self.e_returns, later.as_ref()) {
            true => (kept, 0),
            // `estimates store` adds a name.
            false => {
                let (changed, bytes) = kept.changed_to(&self.e_returns);
                (Arc::new(changed), bytes)
            }
        };
        Some(Read {
            of,
            e_returns,
            later,
            bytes,
        })
    }

    /// Whether the command that runs now may be a kept fit, or become one.
    pub(crate) fn may_keep_fit(&self) -> bool {
        // A session that is watched, or that is a copy for a repetition, does without.
        self.watch.is_none()
            && !self.in_vce_bootstrap
            && !self.in_later_by_group
            && self.row_restriction.is_none()
            && self.by_group_context.is_none()
            && !is_turned_off()
    }

    /// The settings, and the counters that have to stand still. `None` if a fit would now depend on
    /// something that is not compared.
    ///
    /// No `..` here: whoever adds a field has to say what a fit may do with it. If in doubt, give it
    /// the type `Kept`, `Fixed` or `Noted`: a fit that uses such a part is not kept.
    fn fit_settings(&self) -> Option<(Settings, Counters)> {
        let Self {
            working_directory,
            current_frame,
            program_class_stack,
            ado_context,
            smcl,
            output_enabled,
            version,
            user_version,
            caller_version,
            own_dates,
            default_numeric_type,
            varabbrev,
            matsize,
            processors,
            processors_max,
            temp_counter,
            tempfile_counter,
            long_macro_writes,
            else_skip,
            // These have one value while a fit may be kept.
            in_vce_bootstrap,
            in_later_by_group,
            in_by_group,
            typed_fit,
            searches_left,
            row_restriction,
            defer_esample,
            deferred_esample_rows,
            by_recall_depth,
            by_group_context,
            r_returns_etable_grace: _,
            // What `spine_settings` and `set_options` tell of these two is compared. A fit that uses
            // anything else there is not kept: `part_used_by_fit`.
            ado_spine: _,
            data_glue: _,
            // What a fit has read of these is noted, see `fit_of`.
            dataset: _,
            r_returns: _,
            e_returns: _,
            s_returns: _,
            displayed_etable: _,
            active_estimation: _,
            test_constraints: _,
            estimation_generation: _,
            last_rc: _,
            scalars: _,
            matrices: _,
            globals: _,
            births: _,
            revisions: _,
            rng: _,
            sort_stream: _,
            // Nothing changes them within a session, or only its owner does.
            session_id: _,
            incarnation_id: _,
            cancel_token: _,
            memory_fs: _,
            #[cfg(test)]
                ignore_ambient_pkg_env: _,
            #[cfg(test)]
                ssc_base_url_override: _,
            #[cfg(test)]
                allow_loopback_http: _,
            // The notes themselves.
            watch: _,
            kept_fits: _,
            // Memories of what can be found again: whoever asks one of them shows the token of the
            // cells, which is noted, or gets memory that is all zero.
            panel_memory: _,
            column_summary_cache: _,
            histogram_build_count: _,
            zero_byte_marker_pool: _,
            kept_files: _,
            // Whoever finds something here has the bits that he would compute.
            known_design: _,
            // `margins` adds its run, also when it is put back. Nobody asks for one who is kept.
            margins_runs: _,
            // `part_used_by_fit`: their types note what happens to them.
            local_frames: _,
            frame_resources: _,
            pending_r_returns: _,
            last_regex_captures: _,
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
            current_plot_name: _,
            plot_counter: _,
        } = self;
        let is_plain = !in_vce_bootstrap
            && !in_later_by_group
            && !in_by_group
            && typed_fit.is_empty()
            && searches_left.get().is_none()
            && row_restriction.is_none()
            && !defer_esample
            && deferred_esample_rows.is_none()
            && *by_recall_depth == 0
            && by_group_context.is_none()
            && !crate::dataset::ts_ops::is_in_ts_scope();
        if !is_plain {
            return None;
        }
        let SpineSettings {
            level,
            level_str,
            constraints,
        } = self.spine_settings();
        let settings = Settings {
            working_directory: working_directory.clone(),
            current_frame: current_frame.clone(),
            program_class_stack: program_class_stack.clone(),
            ado_context: ado_context.clone(),
            smcl: smcl.clone(),
            output_enabled: *output_enabled,
            version: version.clone(),
            user_version: user_version.clone(),
            caller_version: caller_version.to_bits(),
            own_dates: *own_dates,
            default_numeric_type: *default_numeric_type,
            varabbrev: [*varabbrev, crate::commands::varabbrev_enabled()],
            term_rules: TermRules::of_this_thread(),
            matsize: *matsize,
            processors: [*processors, *processors_max],
            level: (level.map(f64::to_bits), level_str.to_string()),
            constraints: constraints.to_vec(),
            options: self.set_options().clone(),
        };
        let counters = Counters {
            temp_counter: *temp_counter,
            tempfile_counter: *tempfile_counter,
            long_macro_writes: *long_macro_writes,
            else_skip: *else_skip,
        };
        Some((settings, counters))
    }

    /// Every fit runs from now on, for tests of what a fit itself remembers.
    #[cfg(test)]
    pub(crate) fn keep_no_fits(&mut self) {
        self.kept_fits.limit = Some(0);
    }

    /// A part of the session that somebody has used since the notes began, although nothing compares
    /// it with later. Whatever is to be read without a note needs a function of its own that hands out
    /// nothing but what [`Settings`] has.
    fn part_used_by_fit(&self) -> Option<&'static str> {
        let mut used = None;
        macro_rules! look {
            ($part:expr) => {
                if $part.was_used() {
                    used = Some(stringify!($part));
                }
            };
        }
        each_held!(self, look);
        look!(self.local_frames);
        look!(self.frame_resources);
        look!(self.pending_r_returns);
        look!(self.last_regex_captures);
        used
    }

    /// Whether the first change of `r()` would leave the table of the command before, or take
    /// something over from the old results: [`Self::sync_active_etable_display_meta`].
    fn old_table_matters(&self) -> bool {
        self.r_returns_etable_grace != 0
            || self.displayed_etable.is_none()
                && self.r_returns.matrices.contains_key("table")
                && self.r_returns.scalars.contains_key("level")
    }

    /// The shape of the data, which most of the time is the one that was asked for last.
    fn shape_of_data(&mut self) -> Arc<Shape> {
        let token = self.dataset.token_beside_samples();
        let last = self.kept_fits.shelf.lock().last_shape().cloned();
        let shape = match last {
            Some((known, shape)) if known == token => return shape,
            // Other cells, but the rest is the same.
            Some((_, shape)) if self.dataset.has_shape(&shape, |_| false) => shape,
            _ => {
                let mut shelf = self.kept_fits.shelf.lock();
                Arc::new(self.dataset.shape(shelf.label_sizes()))
            }
        };
        self.kept_fits.shelf.set_last_shape(token, &shape);
        shape
    }

    /// The shape and the tokens of the cells for a fit that runs now, unless that has to wait. Some
    /// fits add columns and take them away again, and are only kept if this is known. With many
    /// variables most fits do without: after each one of the others it is found out for a while.
    fn data_before_fit(&mut self) -> (Option<Arc<Shape>>, Option<Vec<u64>>) {
        let has_few = self.dataset.variables().len() < MANY_VARIABLES;
        if has_few || !self.kept_fits.for_looks.is_zero() {
            let start = Instant::now();
            let cells = self.dataset.tokens_unnoted().collect();
            let shape = self.shape_of_data();
            let left = self.kept_fits.for_looks.saturating_sub(start.elapsed());
            self.kept_fits.for_looks = left;
            return (Some(shape), Some(cells));
        }
        let token = self.dataset.token_beside_samples();
        let shelf = self.kept_fits.shelf.lock();
        let known = shelf.last_shape().filter(|(known, _)| *known == token);
        (known.map(|(_, shape)| Arc::clone(shape)), None)
    }

    fn has_shape(&self, shape: &Arc<Shape>) -> bool {
        let token = self.dataset.token_beside_samples();
        let last = self.kept_fits.shelf.lock().last_shape().cloned();
        if last.is_some_and(|(known, last)| known == token && Arc::ptr_eq(&last, shape)) {
            return true;
        }
        let same = self.dataset.has_shape(shape, is_overlooked);
        if same {
            self.kept_fits.shelf.set_last_shape(token, shape);
        }
        same
    }

    /// Whether the cells that `fit` has read are the same now.
    fn has_columns_of(&mut self, fit: &Fit) -> bool {
        let mut others = Vec::new();
        for (place, before) in &fit.columns {
            let now = self.dataset.column_unnoted(*place);
            if is_overlooked("cells") || before.is_surely(now) {
                continue;
            }
            let now = self.kept_fits.column(now.0, now.1);
            if now.is_lost() || before.is_lost() {
                return false;
            }
            others.push((before, now));
        }
        let cost: Duration = others.iter().map(|(a, b)| a.cost() + b.cost()).sum();
        if cost > fit.took / 10 && !are_checked() || !self.kept_fits.has_time_for(cost) {
            return false;
        }
        let start = Instant::now();
        let same = others.iter().all(|(before, now)| {
            let now = now.fingerprint();
            now.is_some() && now == before.fingerprint()
        });
        if !same {
            self.kept_fits.counting += start.elapsed();
        }
        same
    }

    fn has_sample_of(&self, fit: &Fit) -> bool {
        match (&fit.sample, self.dataset.active_sample_unnoted()) {
            (None, _) | (Some(None), None) => true,
            (Some(Some(before)), Some(now)) => before.is(now),
            _ => false,
        }
    }

    /// The fit that `text` stands for, if it has run before and would do the same again.
    pub(crate) fn find_fit(&mut self, text: &str, kind: Kind) -> Option<Arc<Fit>> {
        let standing = self.kept_fits.standing.as_ref();
        let is_of_kind = |fit: &&Arc<Fit>| {
            fit.kind() == kind && (fit.read.as_ref()).is_none_or(|read| Some(&read.of) == standing)
        };
        let shelf = self.kept_fits.shelf.lock();
        let fits: Vec<Arc<Fit>> = shelf.with_text(text).filter(is_of_kind).cloned().collect();
        drop(shelf);
        if fits.is_empty() || self.old_table_matters() {
            return None;
        }
        let (settings, _) = self.fit_settings()?;
        let level = crate::estimation::result::last_explicit_level();
        let stream = self.sort_stream.unnoted().get();
        let is_dirty = self.dataset.is_dirty_unnoted();
        let found = fits.into_iter().find(|fit| {
            level.is_none()
                && fit.settings.is_same(&settings)
                && (is_overlooked("stream") || fit.stream.is_none_or(|before| before == stream))
                && (is_overlooked("e(sample)") || self.has_sample_of(fit))
                && (is_overlooked("random state")
                    || (fit.rng.as_ref()).is_none_or(|before| *before == *self.rng.borrow()))
                && (is_overlooked("changed") || fit.changed.is_none_or(|before| before == is_dirty))
                && (is_overlooked("e()")
                    || fit.read.as_ref().is_none_or(|read| {
                        (read.e_returns).are(&self.e_returns, read.later.as_ref())
                    }))
                && self.has_shape(&fit.shape)
                && self.has_columns_of(fit)
        })?;
        self.kept_fits.shelf.lock().note_used(&found);
        #[cfg(any(test, debug_assertions))]
        {
            self.kept_fits.found += 1;
        }
        Some(found)
    }

    /// Leaves what `fit` has left when it ran.
    pub(crate) fn put_back_fit(&mut self, fit: &Fit) -> Result<(), SessionError> {
        self.check_cancelled()?;
        for printed in &fit.printed {
            match printed {
                Printed::Line(line) => self.write_output_line(line),
                Printed::Text(text) => self.write_output_text(text),
                Printed::Smcl(text, as_is) => self.write_smcl(text, *as_is),
            }
        }
        if let Some(left) = &fit.left {
            self.put_back_estimates(left)?;
            self.kept_fits.standing = Some(Standing::of(fit.number));
        }
        if let Some(r_returns) = &fit.r_returns {
            self.r_returns.clone_from(r_returns);
        }
        if let Some(run) = &fit.margins_run {
            (self.margins_runs).keep(self.r_returns.clone(), Arc::clone(run));
        }
        if let Some(s_returns) = &fit.s_returns {
            self.s_returns.clone_from(s_returns);
        }
        if let Some(table) = &fit.displayed_etable {
            self.displayed_etable = table.as_ref().map(Table::all);
        }
        // Both are 0 before and after a fit that is kept, and `None` before it.
        self.r_returns_etable_grace = 0;
        crate::estimation::result::set_last_explicit_level(fit.last_level);
        if let Some(last_rc) = fit.last_rc {
            self.last_rc = last_rc;
        }
        let (from, to) = fit.stream_moved;
        let stream = self.sort_stream.unnoted();
        stream.set(match fit.stream {
            // It stands where it stood then.
            Some(_) => to,
            None => stream.get().moved_as(from, to),
        });
        Ok(())
    }

    fn put_back_estimates(&mut self, left: &Left) -> Result<(), SessionError> {
        if let Some((before, after)) = left.tokens {
            self.dataset.renew_tokens_like(before, after);
        }
        if left.made_temporary {
            self.dataset.renew_temporary_mark();
        }
        self.set_e_sample(Some(left.sample.rows()))?;
        let mut estimates = left.estimates.all();
        estimates.esample = left.sample.rows();
        if let Some(snapshot) = &left.snapshot {
            estimates.design.alias_snapshot = Some(Arc::new(snapshot.again(&estimates, self)));
        }
        self.e_returns = left.e_returns.all();
        if let Some((name, planned)) = &left.later {
            let number = planned.number(&self.dataset);
            let number = number.expect("the data have the same variables");
            self.e_returns.scalars.bring_later_back(name, number);
            self.let_go_of_old_data();
        }
        self.active_estimation = Some(estimates);
        self.test_constraints = None;
        self.estimation_generation = self.estimation_generation.wrapping_add(left.generations);
        Ok(())
    }

    /// Runs `fit`, which is the command `text`, and keeps what it leaves if that can be put back
    /// later. The run itself is the ordinary one, whatever comes of it.
    pub(crate) fn record_fit(
        &mut self,
        text: &str,
        kind: Kind,
        fit: impl FnOnce(&mut Self) -> Result<(), SessionError>,
    ) -> Result<Option<Arc<Fit>>, SessionError> {
        Recording(self).0.run_and_keep(text, kind, fit)
    }

    fn run_and_keep(
        &mut self,
        text: &str,
        kind: Kind,
        fit: impl FnOnce(&mut Self) -> Result<(), SessionError>,
    ) -> Result<Option<Arc<Fit>>, SessionError> {
        let level = crate::estimation::result::last_explicit_level();
        let settings = self.fit_settings().filter(|_| level.is_none());
        let read = match kind {
            Kind::Fit => None,
            Kind::After => self.estimates_to_read(),
        };
        let can_start = !self.old_table_matters() && (kind == Kind::Fit || read.is_some());
        let Some((settings, counters)) = settings.filter(|_| can_start) else {
            fit(self)?;
            self.note_why_not("the state before it");
            return Ok(None);
        };
        let (shape, cells) = self.data_before_fit();
        let before = Before {
            settings,
            counters,
            shape,
            token: self.dataset.token_beside_samples(),
            cells,
            tokens: self.dataset.epochs_to_compare(),
            temporary_mark: self.dataset.temporary_mark(),
            marks: self.dataset.small_marks(),
            stream: self.sort_stream.unnoted().get(),
            rng: self.rng.borrow().clone(),
            generation: self.estimation_generation,
            margins_runs: self.margins_runs.number(),
            sample: self.dataset.sample_to_keep(),
            read,
            noted_since: self.dataset.note_reads(),
        };
        macro_rules! begin {
            ($part:expr) => {
                $part.forget()
            };
        }
        each_held!(self, begin);
        begin!(self.local_frames);
        begin!(self.frame_resources);
        begin!(self.pending_r_returns);
        begin!(self.last_regex_captures);
        begin!(self.sort_stream);
        self.mark_results_from_before(true);
        self.watch = Some(Box::new(Watch::of_fit(self.estimation_generation)));
        let outside = WatchedRun::begin(false);

        let start = Instant::now();
        let watching = Watching(self);
        fit(&mut *watching.0)?;
        let took = start.elapsed();
        #[cfg(test)]
        let took = watching.0.kept_fits.took.unwrap_or(took);
        let seen = watching.end(&outside);
        drop(outside);

        if took < SHORT && !self.kept_fits.keeps_all() {
            return Ok(None);
        }
        #[cfg(any(test, debug_assertions))]
        {
            self.kept_fits.refused_at = seen.watch.refused_at();
        }
        let limit = self.kept_fits.limit(&self.dataset);
        match self.fit_of(text, before, &seen, took, limit) {
            Ok(fit) => {
                if fit.left.is_some() {
                    self.kept_fits.standing = Some(Standing::of(fit.number));
                }
                let added = self.kept_fits.add(fit, limit);
                let others = if added.is_none() {
                    "others, worth more"
                } else {
                    ""
                };
                self.note_why_not(others);
                Ok(added)
            }
            Err(reason) => {
                self.kept_fits.fitting += took;
                self.kept_fits.shelf.lock().shrink_to(limit);
                self.note_why_not(reason);
                Ok(None)
            }
        }
    }

    fn mark_results_from_before(&mut self, yes: bool) {
        for store in [
            &mut self.r_returns,
            &mut self.e_returns,
            &mut self.s_returns,
        ] {
            store.mark_from_before(yes);
        }
    }

    #[cfg_attr(not(any(test, debug_assertions)), allow(unused_variables))]
    fn note_why_not(&mut self, reason: &'static str) {
        #[cfg(any(test, debug_assertions))]
        {
            self.kept_fits.refused = (!reason.is_empty()).then_some(reason);
        }
    }

    /// The fit that has just run, or why it cannot be kept.
    fn fit_of(
        &mut self,
        text: &str,
        before: Before,
        seen: &Seen,
        took: Duration,
        limit: usize,
    ) -> Result<Fit, &'static str> {
        let when = |refused: bool, reason: &'static str| match !is_overlooked(reason) && refused {
            true => Err(reason),
            false => Ok(()),
        };
        let keeps_all = self.kept_fits.keeps_all();
        // What it has read.
        when(seen.has_asked_outside, "something outside of the session")?;
        if let Some(part) = seen.part {
            when(true, part)?;
        }
        seen.watch
            .why_no_fit(before.read.is_some(), is_overlooked)?;
        let reads = self.dataset.reads(before.noted_since);
        let sample = match (reads.active_sample, &before.sample) {
            (false, _) => None,
            (true, rows) => {
                let rows = rows.as_ref().map(|rows| Sample::new(rows));
                Some(rows.map(|rows| self.kept_fits.shelf.lock().sample(rows)))
            }
        };
        when(reads.stored_samples, "a stored sample")?;
        when(reads.file, "the name of the file")?;

        // What it has left beside its results.
        let after = self.fit_settings().ok_or("the state after it")?;
        let (settings, counters) = after;
        when(
            settings != before.settings || counters != before.counters,
            "a setting",
        )?;
        when(*self.rng.borrow() != before.rng, "random numbers")?;
        when(
            self.dataset.small_marks() != before.marks,
            "a mark of the data",
        )?;
        let has_other_token = self.dataset.token_beside_samples() != before.token;
        let is_same_data = !has_other_token
            || (before.shape.as_ref().zip(before.cells.as_ref())).is_some_and(|(shape, cells)| {
                self.dataset.has_shape(shape, |_| false)
                    && (self.dataset.tokens_unnoted()).eq(cells.iter().copied())
            });
        if has_other_token {
            // It may come again soon. In vain or not, this is a small part of its time.
            self.kept_fits.for_looks = self.kept_fits.for_looks.max(took / 10);
        }
        if before.shape.is_none() {
            let cost = NANOSECONDS_FOR_A_VARIABLE * self.dataset.variables().len();
            let is_long = is_long_beside(took, cost) && !keeps_all;
            when(is_long, "its many variables")?;
        }
        when(!is_same_data, "a change of the data")?;
        let [new_r, new_e, new_s] = seen.replaced;
        when(!new_r && seen.watch.has_lent(watch::R), "r() of before")?;
        when(!new_s && seen.watch.has_lent(watch::S), "s() of before")?;
        when(self.r_returns_etable_grace != 0, "a table that waits")?;
        when(
            new_r && self.r_returns.scalars.later().is_some()
                || self.s_returns.scalars.later().is_some(),
            "a number for later",
        )?;
        // Not even a try with results that are too large, also if half of each matrix is enough: the
        // rest makes copies.
        let matrices = self.e_returns.matrices.values().filter(|_| new_e);
        let cells: usize = matrices.map(|matrix| matrix.values.len()).sum();
        when(cells * size_of::<f64>() / 2 > limit, "its size")?;
        let is_long = is_long_beside(took, NANOSECONDS_FOR_A_CELL * cells) && !keeps_all;
        when(is_long, "its large matrices")?;
        let printed = seen.watch.printed();
        let of_printed = |printed: &Printed| match printed {
            Printed::Line(text) | Printed::Text(text) | Printed::Smcl(text, _) => {
                size_of::<Printed>() + text.len()
            }
        };
        let of_r = if new_r {
            bytes_of_results(&self.r_returns)
        } else {
            0
        };
        let margins_run = match self.margins_runs.number() - before.margins_runs {
            0 => None,
            1 => self.margins_runs.last().cloned(),
            _ => return Err("several runs of `margins`"),
        };
        // It holds what is in `r()`, with names for each cell.
        let of_run = margins_run.as_ref().map_or(0, |_| 2 * of_r);
        let mut bytes = 5000 + of_r + of_run + printed.iter().map(of_printed).sum::<usize>();
        let mut packer = Packer::default();
        let left = match &before.read {
            None => {
                when(!new_e, "e() of before")?;
                let read = sample.iter().flatten().next();
                let left = self.left_by_fit(&before, read, has_other_token, &mut packer, &when)?;
                bytes += bytes_of_results(left.e_returns.beside())
                    + bytes_of_estimates(&left.estimates.beside)
                    + left.later.as_ref().map_or(0, |(_, later)| later.bytes());
                Some(left)
            }
            Some(read) => {
                when(
                    self.kept_fits.standing.as_ref() != Some(&read.of)
                        || self.estimation_generation != before.generation
                        || !read.e_returns.are(&self.e_returns, read.later.as_ref())
                        || self.dataset.epochs_to_compare() != before.tokens,
                    "a change of the estimates",
                )?;
                bytes += read.bytes;
                None
            }
        };
        let new_table = (seen.watch.has_new_table()).then_some(&self.displayed_etable);
        let displayed_etable =
            new_table.map(|table| (table.as_ref()).map(|table| Table::new(table, &mut packer)));
        let table = displayed_etable.iter().flatten().next();
        bytes += table.map_or(0, Table::bytes) + packer.bytes();
        when(bytes > limit, "its size")?;

        let columns = reads.columns.into_iter().map(|place| {
            let (token, cells) = self.dataset.column_unnoted(place);
            (place, self.kept_fits.column(token, cells))
        });
        let columns = columns.collect();
        let shape = before.shape.unwrap_or_else(|| self.shape_of_data());
        let labels = self.kept_fits.shelf.lock().bytes_of_new_labels(&shape);
        when(
            are_long_labels(took, labels) && !keeps_all,
            "its many labels",
        )?;
        self.kept_fits.last_number += 1;
        Ok(Fit {
            number: self.kept_fits.last_number,
            text: text.to_string(),
            settings,
            shape,
            columns,
            stream: seen.stream.then_some(before.stream),
            sample,
            rng: seen.watch.has_read_rng().then_some(before.rng),
            // One that changes the data and puts them back leaves the mark of a change.
            changed: (reads.changed || has_other_token).then_some(before.marks.dirty),
            read: before.read,
            r_returns: new_r.then(|| self.r_returns.clone()),
            s_returns: new_s.then(|| self.s_returns.clone()),
            left,
            displayed_etable,
            last_rc: seen.watch.is_replaced(watch::RC).then_some(self.last_rc),
            margins_run,
            last_level: crate::estimation::result::last_explicit_level(),
            stream_moved: (before.stream, self.sort_stream.unnoted().get()),
            printed,
            took,
            bytes,
        })
    }

    /// The new estimates of a fit, without the columns of the data. `read` is the sample that the fit
    /// has read.
    fn left_by_fit(
        &self,
        before: &Before,
        read: Option<&Arc<Sample>>,
        has_other_token: bool,
        packer: &mut Packer,
        when: &impl Fn(bool, &'static str) -> Result<(), &'static str>,
    ) -> Result<Left, &'static str> {
        when(self.test_constraints.is_some(), "a test")?;
        let generations = self.estimation_generation.wrapping_sub(before.generation);
        when(generations == 0, "the same estimates")?;
        let estimates = self.active_estimation.as_ref().ok_or("no estimates")?;
        when(estimates.ml_model.is_some(), "a model of `ml`")?;
        when(estimates.anova_state.is_some(), "a model of `anova`")?;
        let sample = self.dataset.active_sample_unnoted().ok_or("no sample")?;
        when(sample != estimates.esample, "two samples")?;
        let snapshot = match &estimates.design.alias_snapshot {
            Some(snapshot) => {
                let snapshot = Snapshot::of(snapshot, estimates, &self.dataset);
                Some(snapshot.ok_or("columns that the data do not have")?)
            }
            None => None,
        };
        let later = match self.e_returns.scalars.later() {
            Some((name, number)) => {
                let planned = number.planned(&self.dataset);
                Some((name.to_string(), planned.ok_or("a number for later")?))
            }
            None => None,
        };
        let sample = Sample::new(sample);
        let sample = match read.filter(|read| ***read == sample) {
            Some(read) => Arc::clone(read),
            None => self.kept_fits.shelf.lock().sample(sample),
        };
        Ok(Left {
            e_returns: Arc::new(Results::new(&self.e_returns, packer)),
            estimates: Estimates::new(estimates, packer),
            sample,
            snapshot,
            later,
            generations,
            tokens: has_other_token.then(|| (before.tokens, self.dataset.epochs_to_compare())),
            made_temporary: self.dataset.temporary_mark() != before.temporary_mark,
        })
    }

    /// Runs `print`, which hands `printed` over to the user. A fit may print: when it is put back,
    /// this is called again, with whatever is there then to show or to log it.
    pub(super) fn printing(
        &mut self,
        printed: impl FnOnce() -> Printed,
        print: impl FnOnce(&mut Self),
    ) {
        let Some(watch) = self.watch.as_ref().filter(|watch| watch.is_of_fit()) else {
            return print(self);
        };
        watch.note_printed(printed());
        let used = [
            self.output_buffer.was_touched(),
            self.log_files.was_touched(),
            self.output_sink.was_touched(),
        ];
        print(self);
        self.output_buffer.note(used[0]);
        self.log_files.note(used[1]);
        self.output_sink.note(used[2]);
    }
}
