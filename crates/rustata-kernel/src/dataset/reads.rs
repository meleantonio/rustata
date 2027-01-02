//! What a command reads of the data, and all that data have beside their cells: for
//! `session::kept_fits`, which may only use the results of a fit again if everything is the same
//! that the fit has read.
//!
//! The cells of each variable, the samples and the name of the file note by themselves that somebody
//! looks at them. Whoever adds another way to them has to go through one of the functions that do.
//! All the rest is compared by value ([`Shape`]), whether it was read or not.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use super::column_cell;
use super::shared::Shared;
use super::{ColumnData, DatasetEpochs, StataDataset, StataStorageType, VariableMeta};

/// Whether somebody has looked at `e(sample)`, at the samples of stored estimates, at the name and
/// the date of the file, or at `c(changed)`.
#[derive(Debug)]
pub(super) struct SampleReads {
    active: AtomicBool,
    /// `e(sample)` was replaced since: whoever looks at it now does not look at the old one.
    active_is_new: bool,
    stored: AtomicBool,
    file: AtomicBool,
    changed: AtomicBool,
}

impl Default for SampleReads {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(true),
            active_is_new: false,
            stored: AtomicBool::new(true),
            file: AtomicBool::new(true),
            changed: AtomicBool::new(true),
        }
    }
}

/// Nobody watches what is read of a clone.
impl Clone for SampleReads {
    fn clone(&self) -> Self {
        self.note_active();
        self.note_stored();
        self.note_file();
        self.note_changed();
        Self::default()
    }
}

impl PartialEq for SampleReads {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Without a write if it is noted already: threads share this.
#[inline]
fn note(read: &AtomicBool) {
    if !read.load(Relaxed) {
        read.store(true, Relaxed);
    }
}

impl SampleReads {
    #[inline]
    pub(super) fn note_active(&self) {
        if !self.active_is_new {
            note(&self.active);
        }
    }

    pub(super) fn active_is_replaced(&mut self) {
        self.active_is_new = true;
    }

    #[inline]
    pub(super) fn note_stored(&self) {
        note(&self.stored);
    }

    #[inline]
    pub(super) fn note_file(&self) {
        note(&self.file);
    }

    /// Also for whoever sets it: a fit that does so after a change leaves another state than one
    /// that finds the data unchanged.
    #[inline]
    pub(super) fn note_changed(&self) {
        note(&self.changed);
    }
}

/// `e(sample)` for whoever may need it: every expression gets it, few look at the rows. Only that is
/// noted.
#[derive(Clone, Copy)]
pub(crate) struct LiveSample<'a> {
    rows: Option<&'a [bool]>,
    /// `None` if the look is noted already.
    reads: Option<&'a SampleReads>,
}

impl<'a> LiveSample<'a> {
    pub(super) const fn of(rows: Option<&'a [bool]>, reads: &'a SampleReads) -> Self {
        let reads = Some(reads);
        Self { rows, reads }
    }

    #[inline]
    pub(crate) fn rows(&self) -> Option<&'a [bool]> {
        if let Some(reads) = self.reads {
            reads.note_active();
        }
        self.rows
    }
}

/// Of rows that somebody has looked up.
impl<'a> From<Option<&'a [bool]>> for LiveSample<'a> {
    fn from(rows: Option<&'a [bool]>) -> Self {
        Self { rows, reads: None }
    }
}

/// See [`StataDataset::token_beside_samples`].
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SamplesChanged {
    /// The data token after the last change of a sample.
    after: u64,
    /// The token beside the samples then.
    beside: u64,
}

impl PartialEq for SamplesChanged {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// All that data have beside their cells and samples, as far as a fit could read it.
#[derive(Debug, PartialEq)]
pub(crate) struct Shape {
    dataset_label: Option<String>,
    dataset_label_bytes: Option<Vec<u8>>,
    n_obs: usize,
    variables: Vec<(Shared<VariableMeta>, StataStorageType)>,
    value_labels: Shared<BTreeMap<String, BTreeMap<i32, String>>>,
    value_label_bytes: Shared<BTreeMap<String, BTreeMap<i32, Vec<u8>>>>,
    characteristics: Shared<BTreeMap<(String, String), String>>,
    characteristic_bytes: Shared<BTreeMap<(String, String), Vec<u8>>>,
    sort_keys: Vec<String>,
    /// See [`Self::bytes`] and [`Self::shared_parts`].
    bytes: usize,
    bytes_of_parts: [usize; 4],
}

/// How much memory the parts of the last [`Shape`] take that others may have as well. To count it
/// again for each fit would take too long if there are a hundred thousand labels.
#[derive(Default)]
pub(crate) struct LabelSizes([Option<(Weak<dyn Any + Send + Sync>, usize)>; 4]);

impl LabelSizes {
    /// The size of part number `part`, which is at `place`. It is counted if it is not the last one.
    fn of(
        &mut self,
        part: usize,
        place: Weak<dyn Any + Send + Sync>,
        count: impl FnOnce() -> usize,
    ) -> usize {
        let known = self.0[part].as_ref();
        let known = known.filter(|(last, _)| std::ptr::addr_eq(last.as_ptr(), place.as_ptr()));
        let bytes = known.map_or_else(count, |(_, bytes)| *bytes);
        self.0[part] = Some((place, bytes));
        bytes
    }
}

/// What a fit leaves as it is. Whoever looks at one of these is noted.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SmallMarks {
    pub(crate) dirty: bool,
    source_path: Option<String>,
    file_date: Option<String>,
    legacy_sync_wrote_delta: u8,
}

/// What was read since [`StataDataset::note_reads`].
#[derive(Debug)]
pub(crate) struct Reads {
    /// The places of the variables whose cells were read.
    pub(crate) columns: Vec<usize>,
    pub(crate) active_sample: bool,
    pub(crate) stored_samples: bool,
    pub(crate) file: bool,
    /// `c(changed)` was read or set.
    pub(crate) changed: bool,
}

/// Since when the reads are noted.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NotedSince(u64);

impl StataDataset {
    /// From now on [`Self::reads`] tells what is read. This takes as long for many variables as for
    /// one.
    pub(crate) fn note_reads(&mut self) -> NotedSince {
        let SampleReads {
            active,
            active_is_new,
            stored,
            file,
            changed,
        } = &mut self.sample_reads;
        *active_is_new = false;
        for read in [active, stored, file, changed] {
            *read.get_mut() = false;
        }
        NotedSince(column_cell::begin_notes())
    }

    pub(crate) fn reads(&self, since: NotedSince) -> Reads {
        let places = self.variables.iter().enumerate();
        Reads {
            columns: places
                .filter(|(_, variable)| variable.data.was_read_since(since.0))
                .map(|(place, _)| place)
                .collect(),
            active_sample: self.sample_reads.active.load(Relaxed),
            stored_samples: self.sample_reads.stored.load(Relaxed),
            file: self.sample_reads.file.load(Relaxed),
            changed: self.sample_reads.changed.load(Relaxed),
        }
    }

    /// `c(changed)`, without a note that somebody looks.
    pub(crate) const fn is_dirty_unnoted(&self) -> bool {
        self.dirty
    }

    /// The column at `place` with the token of its cells, without a note that somebody looks. `None`
    /// if its rows still wait to be copied out of another column.
    pub(crate) fn column_unnoted(&self, place: usize) -> (u64, Option<&Arc<ColumnData>>) {
        let variable = &self.variables[place];
        (variable.cells_epoch.0, variable.data.known_unnoted())
    }

    /// The token of the cells of each variable, without a note that somebody looks.
    pub(crate) fn tokens_unnoted(&self) -> impl Iterator<Item = u64> {
        self.variables.iter().map(|variable| variable.cells_epoch.0)
    }

    /// The memory that the cells take, without a note that somebody looks.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn bytes_unnoted(&self) -> usize {
        self.variables
            .iter()
            .map(|variable| variable.data.bytes())
            .sum()
    }

    /// `e(sample)`, without a note that somebody looks.
    pub(crate) fn active_sample_unnoted(&self) -> Option<&[bool]> {
        self.active_sample.as_ref().map(|mask| mask.as_slice())
    }

    /// The rows of `e(sample)` to keep for later, without a note that somebody looks. Whoever
    /// changes the sample leaves these alone.
    pub(crate) fn sample_to_keep(&self) -> Option<Shared<Vec<bool>>> {
        self.active_sample.clone()
    }

    /// A token that only changes when something else than a sample does, or a [`SmallMarks`]: every
    /// fit replaces `e(sample)`, and nothing else.
    pub(crate) fn token_beside_samples(&self) -> u64 {
        let data = self.epochs.0.data;
        if self.samples_changed.after == data {
            self.samples_changed.beside
        } else {
            data
        }
    }

    /// Records that a sample has changed, but nothing else.
    pub(super) fn mark_samples_changed(&mut self) {
        let beside = self.token_beside_samples();
        self.mark_data_changed();
        self.samples_changed = SamplesChanged {
            after: self.epochs.0.data,
            beside,
        };
    }

    /// The change tokens, without a note that somebody looks: see `token_users`.
    pub(crate) const fn epochs_to_compare(&self) -> DatasetEpochs {
        self.epochs.0
    }

    /// Renews the tokens that differ between `before` and `after`, as a command did that made a
    /// column and removed it again.
    pub(crate) fn renew_tokens_like(&mut self, before: DatasetEpochs, after: DatasetEpochs) {
        if before.schema != after.schema {
            self.mark_structure_changed();
        } else if before.structure != after.structure {
            self.mark_row_structure_changed();
        } else if before.data != after.data {
            self.mark_data_changed();
        }
    }

    /// Whether these data have this shape, but for the parts that are `overlooked` (a test does so).
    ///
    /// No `..` here: whoever adds a field has to say whether a fit could read it.
    pub(crate) fn has_shape(
        &self,
        shape: &Shape,
        overlooked: impl Fn(&'static str) -> bool,
    ) -> bool {
        let Self {
            dataset_label,
            dataset_label_bytes,
            n_obs,
            variables,
            value_labels,
            value_label_bytes,
            characteristics,
            characteristic_bytes,
            sort_keys,
            // They note that they are read.
            active_sample: _,
            stored_samples: _,
            stored_sample_missing: _,
            source_path: _,
            file_date: _,
            dirty: _,
            sample_reads: _,
            // `SmallMarks`. Only the command that has written it reads it.
            legacy_sync_wrote_delta: _,
            // These follow from the others: marks of changes, and what can be found again.
            name_index: _,
            epochs: _,
            latest_temporary: _,
            samples_changed: _,
            row_order_epoch: _,
            verified_sort: _,
            prepared_columns: _,
            lagged_columns: _,
            // Only data without rows are asked for it, and no fit of those comes to an end.
            former_row: _,
        } = self;
        let or = |part: &'static str, same: bool| overlooked(part) || same;
        let same_variable = |(variable, (meta, kind)): (&super::StataVariable, &(_, _))| {
            let super::StataVariable {
                meta: own,
                data,
                // Whoever looks at these is noted.
                col_epoch: _,
                cells_epoch: _,
                nonzero_bound: _,
            } = variable;
            or("types", data.storage_type() == *kind) && or("names and labels", own == meta)
        };
        *n_obs > 0
            && or("rows", *n_obs == shape.n_obs)
            && variables.len() == shape.variables.len()
            && or("sort order", *sort_keys == shape.sort_keys)
            && or("label of the data", *dataset_label == shape.dataset_label)
            && *dataset_label_bytes == shape.dataset_label_bytes
            && variables.iter().zip(&shape.variables).all(same_variable)
            && or("value labels", *value_labels == shape.value_labels)
            && *value_label_bytes == shape.value_label_bytes
            && or("characteristics", *characteristics == shape.characteristics)
            && *characteristic_bytes == shape.characteristic_bytes
    }

    pub(crate) fn shape(&self, known: &mut LabelSizes) -> Shape {
        let variables = self.variables.iter();
        let mut shape = Shape {
            dataset_label: self.dataset_label.clone(),
            dataset_label_bytes: self.dataset_label_bytes.clone(),
            n_obs: self.n_obs,
            variables: variables
                .map(|variable| (variable.meta.clone(), variable.storage_type()))
                .collect(),
            value_labels: self.value_labels.clone(),
            value_label_bytes: self.value_label_bytes.clone(),
            characteristics: self.characteristics.clone(),
            characteristic_bytes: self.characteristic_bytes.clone(),
            sort_keys: self.sort_keys.clone(),
            bytes: 0,
            bytes_of_parts: [0; 4],
        };
        (shape.bytes, shape.bytes_of_parts) = shape.sizes(known);
        shape
    }

    /// The marks that a fit has to leave as they are.
    pub(crate) fn small_marks(&self) -> SmallMarks {
        SmallMarks {
            dirty: self.dirty,
            source_path: self.source_path.0.clone(),
            file_date: self.file_date.0.clone(),
            legacy_sync_wrote_delta: self.legacy_sync_wrote_delta.0,
        }
    }
}

impl Shape {
    /// About how much memory this takes, without [`Self::shared_parts`]. The names of the variables and
    /// their labels count in full, although another shape can have most of them as well: with
    /// thousands of variables it would take too long to look who else has each of them.
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// The place and the size of each part that other shapes may have as well. So have the data that
    /// have this shape, but only until somebody changes a label or reads other data.
    pub(crate) fn shared_parts(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let places = [
            self.value_labels.place(),
            self.value_label_bytes.place(),
            self.characteristics.place(),
            self.characteristic_bytes.place(),
        ];
        let parts = places.into_iter().zip(self.bytes_of_parts);
        parts.filter(|(_, bytes)| *bytes > 0)
    }

    /// [`Self::bytes`], and what [`Self::shared_parts`] take.
    pub(crate) fn sizes(&self, known: &mut LabelSizes) -> (usize, [usize; 4]) {
        // About what an entry of a map takes beside its texts.
        const ENTRY: usize = 32;
        // No `..` here: whoever adds a part has to say how much memory it takes.
        let Self {
            dataset_label,
            dataset_label_bytes,
            n_obs: _,
            variables,
            value_labels,
            value_label_bytes,
            characteristics,
            characteristic_bytes,
            sort_keys,
            bytes: _,
            bytes_of_parts: _,
        } = self;
        let text = |text: &Option<String>| text.as_ref().map_or(0, String::len);
        let names = variables.iter().map(|(meta, _)| {
            let VariableMeta {
                name,
                label,
                label_bytes,
                display_format,
                value_label_name,
            } = &**meta;
            let texts = name.len() + display_format.len() + text(label) + text(value_label_name);
            let raw = label_bytes.as_ref().map_or(0, Vec::len);
            size_of::<VariableMeta>() + texts + raw
        });
        let keys = sort_keys.iter().map(|key| size_of::<String>() + key.len());
        let bytes = size_of::<Self>()
            + size_of_val(variables.as_slice())
            + names.sum::<usize>()
            + keys.sum::<usize>()
            + text(dataset_label)
            + dataset_label_bytes.as_ref().map_or(0, Vec::len);
        let of = |(target, name): &(String, String)| 3 * ENTRY + target.len() + name.len();
        let parts = [
            known.of(0, value_labels.place_to_know(), || {
                let labels = value_labels.values().flat_map(BTreeMap::values);
                labels.map(|label| ENTRY + label.len()).sum()
            }),
            known.of(1, value_label_bytes.place_to_know(), || {
                let labels = value_label_bytes.values().flat_map(BTreeMap::values);
                labels.map(|label| ENTRY + label.len()).sum()
            }),
            known.of(2, characteristics.place_to_know(), || {
                let texts = characteristics.iter();
                texts.map(|(names, text)| of(names) + text.len()).sum()
            }),
            known.of(3, characteristic_bytes.place_to_know(), || {
                let texts = characteristic_bytes.iter();
                texts.map(|(names, text)| of(names) + text.len()).sum()
            }),
        ];
        (bytes, parts)
    }

    #[cfg(test)]
    pub(crate) fn has_right_sizes(&self) -> bool {
        self.sizes(&mut LabelSizes::default()) == (self.bytes, self.bytes_of_parts)
    }
}
