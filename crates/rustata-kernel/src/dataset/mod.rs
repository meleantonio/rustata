mod column_cell;
mod derived;
pub mod diagnostics;
pub mod dta_io;
mod dta_stream;
mod dta_text;
mod equal_rows;
mod falling;
mod fingerprint;
mod levels;
mod no_rows;
mod parts;
mod reads;
mod shared;
mod sort_group;
mod tie_order;
pub mod ts_ops;
pub mod types;
#[cfg(target_os = "linux")]
mod write_behind;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use self::column_cell::ColumnCell;
use self::equal_rows::PreparedColumns;
pub(crate) use self::no_rows::FormerRow;
pub(crate) use self::parts::{Characteristics, StoredSamples, ValueLabels, of_target};
use self::reads::SampleReads;
pub(crate) use self::reads::{LabelSizes, LiveSample, NotedSince, Shape, SmallMarks};
pub(crate) use self::shared::Shared;
use crate::session::SessionError;
#[cfg(test)]
use crate::session::StataMissing;

pub use diagnostics::{
    MergeCountEntry, MergeCountKind, MergeCounts, PanelDeclaration, PanelGap, first_panel_gap,
    merge_column_counts, panel_declaration,
};
pub use dta_io::{read_dta, write_dta, write_dta_checked};
pub(crate) use equal_rows::{EqualRows, RowList};
pub(crate) use levels::ColumnLevels;
pub use rustata_mata::sort_order::SortStream;
pub(crate) use sort_group::{sort_key_row_pairs_with_threads, sort_numbers};
pub use types::{
    BYTE_MISSING_BASE, ColumnData, DOUBLE_MISSING_BASE_BITS, DOUBLE_MISSING_MAX_BITS,
    DOUBLE_MISSING_STEP_BITS, FIXED_STR_INLINE_MAX_WIDTH, FLOAT_MISSING_BASE_BITS,
    FLOAT_MISSING_MAX_BITS, FLOAT_MISSING_STEP_BITS, FixedStr, FixedStrColumn, INT_MISSING_BASE,
    LONG_MISSING_BASE, MAX_FIXED_STR_WIDTH, MAX_STATA_BYTE, MAX_STATA_DOUBLE, MAX_STATA_FLOAT,
    MAX_STATA_INT, MAX_STATA_LONG, MIN_STATA_BYTE, MIN_STATA_DOUBLE, MIN_STATA_FLOAT,
    MIN_STATA_INT, MIN_STATA_LONG, PackedByte, PackedCol, PackedDouble, PackedFloat, PackedInt,
    PackedLong, PackedNum, StataNum, StataStorageType, StataValue, StrLValue, TypedNum,
    truncate_utf8_bytes,
};

pub const CHAR_TARGET_DTA: &str = "_dta";
pub const CHAR_TS_PANEL: &str = "_TSpanel";
pub const CHAR_TS_VAR: &str = "_TStvar";

mod arc_column_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::{ColumnCell, ColumnData};

    pub fn serialize<S: Serializer>(data: &Arc<ColumnData>, ser: S) -> Result<S::Ok, S::Error> {
        data.as_ref().serialize(ser)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<ColumnCell, D::Error> {
        ColumnData::deserialize(de).map(|data| Arc::new(data).into())
    }
}

/// Per-column mutation token (ignored by equality and serde) so read-only column indexes stay
/// valid when unrelated columns are mutated.
#[derive(Clone, Copy)]
struct ColEpoch(u64);

impl Default for ColEpoch {
    fn default() -> Self {
        Self(next_dataset_epoch())
    }
}

impl PartialEq for ColEpoch {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for ColEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ColEpoch")
    }
}

/// What [`StataVariable::cells_state`] keeps.
pub(crate) struct CellsState(ColEpoch, ColEpoch, NonzeroBoundHint);

/// Optional conservative bounding range `lo..hi` outside of which every cell of a numeric
/// [`StataVariable`] is guaranteed to equal finite `0` (`false` in Stata `if` expressions), with the
/// token of the cells that it was found for ([`StataVariable::cells_epoch`]): it says nothing about
/// any others. Ignored by equality and serde.
#[derive(Clone, Default)]
struct NonzeroBoundHint(Option<(std::ops::Range<usize>, u64)>);

impl PartialEq for NonzeroBoundHint {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for NonzeroBoundHint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("NonzeroBoundHint").field(&self.0).finish()
    }
}

/// What a [`StataVariable`] is beside its cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariableMeta {
    pub name: String,
    pub label: Option<String>,
    /// Exact raw bytes of [`label`](Self::label) when it contains non-UTF-8 bytes; absent for
    /// valid UTF-8 labels so [`label`](Self::label) remains plain UTF-8 for `.dta` I/O and display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label_bytes: Option<Vec<u8>>,
    pub display_format: String,
    pub value_label_name: Option<String>,
}

/// Column definition and metadata inside a [`StataDataset`]. The fields of [`VariableMeta`] are
/// used as if they were its own; copies of the variable share them until one is changed.
///
/// The underlying [`ColumnData`] is accessed read-only via [`data`](Self::data) and stored
/// copy-on-write via [`Arc<ColumnData>`]; all length-preserving and schema-changing mutations
/// go through [`StataDataset`] methods so `column.len() == dataset.n_obs()` and storage bounds
/// remain strictly invariant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StataVariable {
    #[serde(flatten)]
    meta: Shared<VariableMeta>,
    #[serde(with = "arc_column_serde")]
    data: ColumnCell,
    #[serde(skip)]
    col_epoch: ColEpoch,
    /// Renewed with `col_epoch`, and also when rows are added, dropped or reordered.
    #[serde(skip)]
    cells_epoch: ColEpoch,
    #[serde(skip)]
    nonzero_bound: NonzeroBoundHint,
}

impl Deref for StataVariable {
    type Target = VariableMeta;

    fn deref(&self) -> &VariableMeta {
        &self.meta
    }
}

impl DerefMut for StataVariable {
    fn deref_mut(&mut self) -> &mut VariableMeta {
        &mut self.meta
    }
}

impl StataVariable {
    #[must_use]
    pub fn new(name: impl Into<String>, data: ColumnData) -> Self {
        Self::with_arc(name, Arc::new(data))
    }

    /// Construct a variable sharing an existing CoW [`Arc<ColumnData>`] in `O(1)`.
    #[must_use]
    pub fn with_arc(name: impl Into<String>, data: Arc<ColumnData>) -> Self {
        let display_format = data.storage_type().default_format();
        Self {
            meta: Shared::from(VariableMeta {
                name: name.into(),
                label: None,
                label_bytes: None,
                display_format,
                value_label_name: None,
            }),
            data: data.into(),
            col_epoch: ColEpoch::default(),
            cells_epoch: ColEpoch::default(),
            nonzero_bound: NonzeroBoundHint::default(),
        }
    }

    #[must_use]
    pub fn with_metadata(
        name: impl Into<String>,
        label: Option<String>,
        display_format: impl Into<String>,
        value_label_name: Option<String>,
        data: ColumnData,
    ) -> Self {
        Self::with_metadata_arc(
            name,
            label,
            display_format,
            value_label_name,
            Arc::new(data),
        )
    }

    /// Construct a variable with metadata sharing an existing CoW [`Arc<ColumnData>`] in `O(1)`.
    #[must_use]
    pub fn with_metadata_arc(
        name: impl Into<String>,
        label: Option<String>,
        display_format: impl Into<String>,
        value_label_name: Option<String>,
        data: Arc<ColumnData>,
    ) -> Self {
        let fmt = display_format.into();
        let display_format = if fmt.is_empty() {
            data.storage_type().default_format()
        } else {
            fmt
        };
        Self {
            meta: Shared::from(VariableMeta {
                name: name.into(),
                label,
                label_bytes: None,
                display_format,
                value_label_name,
            }),
            data: data.into(),
            col_epoch: ColEpoch::default(),
            cells_epoch: ColEpoch::default(),
            nonzero_bound: NonzeroBoundHint::default(),
        }
    }

    /// Raw bytes of the variable label (preserving non-UTF-8 bytes when present).
    #[must_use]
    pub fn label_raw_bytes(&self) -> Option<&[u8]> {
        if let Some(ref bytes) = self.label_bytes {
            Some(bytes.as_slice())
        } else {
            self.label.as_deref().map(str::as_bytes)
        }
    }

    /// Set the variable label from exact raw bytes, keeping [`label`](Self::label) as plain UTF-8
    /// (lossy only when non-UTF-8 bytes are present, in which case exact bytes are kept in
    /// `label_bytes`).
    pub fn set_label_bytes(&mut self, bytes: Option<Vec<u8>>) {
        match bytes.filter(|b| !b.is_empty()) {
            None => {
                self.label = None;
                self.label_bytes = None;
            }
            Some(raw) => match String::from_utf8(raw) {
                Ok(text) => {
                    self.label = Some(text);
                    self.label_bytes = None;
                }
                Err(err) => {
                    let raw = err.into_bytes();
                    self.label = Some(String::from_utf8_lossy(&raw).into_owned());
                    self.label_bytes = Some(raw);
                }
            },
        }
    }

    /// Copy both UTF-8 and raw-byte variable label fields from `other`.
    pub fn copy_label_from(&mut self, other: &Self) {
        self.label = other.label.clone();
        self.label_bytes = other.label_bytes.clone();
    }

    #[must_use]
    pub fn data(&self) -> &ColumnData {
        self.data.as_ref()
    }

    /// Share the underlying column buffer in O(1) without copying.
    #[must_use]
    pub fn data_arc(&self) -> Arc<ColumnData> {
        Arc::clone(&self.data)
    }

    /// The shared column buffer, unless its rows still wait to be copied out of another column.
    pub(crate) fn held_data(&self) -> Option<&Arc<ColumnData>> {
        self.data.held()
    }

    /// A new variable like this one, with other data of the same type.
    fn with_data(&self, data: ColumnCell) -> Self {
        Self {
            meta: self.meta.clone(),
            data,
            col_epoch: ColEpoch::default(),
            cells_epoch: ColEpoch::default(),
            nonzero_bound: NonzeroBoundHint::default(),
        }
    }

    fn bump_epoch(&mut self) {
        self.col_epoch = ColEpoch(next_dataset_epoch());
        self.cells_epoch = self.col_epoch;
    }

    /// Whether all but the values is the same. No `..` here, as in
    /// [`StataDataset::columns_changed_since`].
    fn is_same_beside_cells(&self, other: &Self) -> bool {
        let Self {
            meta,
            data,
            col_epoch: _,
            cells_epoch: _,
            nonzero_bound: _,
        } = self;
        *meta == other.meta && data.storage_type() == other.data.storage_type()
    }

    /// How much memory the values take.
    pub(crate) fn bytes(&self) -> usize {
        self.data.bytes()
    }

    /// Token of the exact cells: variables with equal tokens hold the same values in the same
    /// rows. (`col_epoch` survives row changes, which `verified_sort` relies on.)
    pub(crate) fn cells_epoch(&self) -> u64 {
        // Whoever knows the token can know what somebody has found out about the cells before.
        self.data.note_read();
        self.cells_epoch.0
    }

    /// Token of the column: it stays when rows are added, dropped or reordered and in copies, and no
    /// other variable has it. New values renew it.
    pub(crate) fn column_epoch(&self) -> u64 {
        self.data.note_read();
        self.col_epoch.0
    }

    /// The epochs and the bound, for [`StataDataset::cells_left_alone`].
    pub(crate) fn cells_state(&self) -> CellsState {
        CellsState(self.col_epoch, self.cells_epoch, self.nonzero_bound.clone())
    }

    /// Optional conservative bounding range `lo..hi` outside of which every cell of this numeric
    /// variable is guaranteed to be finite `0`.
    #[must_use]
    pub(crate) fn nonzero_bound(&self) -> Option<std::ops::Range<usize>> {
        let (bound, cells) = self.nonzero_bound.0.as_ref()?;
        (*cells == self.cells_epoch()).then(|| bound.clone())
    }

    /// Install a verified conservative nonzero bounding range (caller guarantees every cell
    /// outside `bound` is finite `0`).
    pub(crate) fn set_nonzero_bound_unchecked(&mut self, bound: Option<std::ops::Range<usize>>) {
        if let Some(ref r) = bound {
            debug_assert!(r.start <= r.end && r.end <= self.len());
        }
        self.nonzero_bound = NonzeroBoundHint(bound.map(|bound| (bound, self.cells_epoch())));
    }

    /// Record that rows were added, dropped or reordered.
    fn note_rows_changed(&mut self) {
        self.cells_epoch = ColEpoch::default();
    }

    /// Consume this variable and extract its uniquely owned `PackedByte` buffer together with its
    /// verified `nonzero_bound` (for `O(|group|)` zero-and-recycle of `marksample` tempvars).
    pub(crate) fn into_unique_bounded_byte_buf(
        self,
    ) -> Option<(Vec<PackedByte>, std::ops::Range<usize>)> {
        let bound = self.nonzero_bound()?;
        let col = Arc::try_unwrap(self.data.into_arc()).ok()?;
        match col {
            ColumnData::Byte(packed) => Some((packed.into_vec(), bound)),
            _ => None,
        }
    }

    #[must_use]
    pub fn storage_type(&self) -> StataStorageType {
        self.data.storage_type()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Source of process-unique dataset mutation epochs (see [`DatasetEpochs`]).
static NEXT_DATASET_EPOCH: AtomicU64 = AtomicU64::new(1);

fn next_dataset_epoch() -> u64 {
    NEXT_DATASET_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// A mark in time for [`StataDataset::made_temporary_since`].
pub(crate) fn dataset_epoch_now() -> u64 {
    NEXT_DATASET_EPOCH.load(Ordering::Relaxed)
}

/// Opaque change tokens of one [`StataDataset`] value.
///
/// Every mutation stamps the dataset with fresh epochs drawn from one process-wide sequence:
///
/// - a **structural** change renews both `structure` and `data`: observations added, removed, or
///   reordered ([`StataDataset::set_obs`], [`StataDataset::retain_rows`],
///   [`StataDataset::permute_rows`]), variables added, dropped, or renamed, a variable switching
///   between numeric and string storage, or an explicit retype
///   ([`StataDataset::recast_variable_data`]);
/// - any **other** change renews only `data`: cell values (including same-kind storage
///   promotion by `replace`), labels, formats, value labels, characteristics, the declared sort
///   order, and estimation-sample masks.
///
/// A new or deserialized dataset starts with fresh epochs, and a clone shares its source's
/// epochs until either is mutated. Two dataset values with equal `structure` epochs therefore
/// have the same variables (names, order, numeric/string kind) and the same observations (count
/// and order); equal `data` epochs as well mean identical contents. `StataSession` folds these
/// tokens into its monotonic `dataset_revision` / `structural_revision` counters, which is how
/// every mutation path (dataset methods, `dataset_mut()`, `set_dataset()`, `restore`) is tracked
/// without per-command bookkeeping. The values themselves are meaningless beyond equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DatasetEpochs {
    data: u64,
    structure: u64,
    schema: u64,
}

impl DatasetEpochs {
    fn fresh() -> Self {
        let epoch = next_dataset_epoch();
        Self {
            data: epoch,
            structure: epoch,
            schema: epoch,
        }
    }

    /// Token renewed by every change.
    #[must_use]
    pub const fn data(self) -> u64 {
        self.data
    }

    /// Token renewed by structural changes (row order/count or variable schema).
    #[must_use]
    pub const fn structure(self) -> u64 {
        self.structure
    }

    /// Token renewed only by variable-schema changes (variables added, dropped, renamed,
    /// reordered, or retyped; preserved across row-only `sort`/`set obs`/`keep`/`drop`).
    #[must_use]
    pub const fn schema(self) -> u64 {
        self.schema
    }
}

/// [`StataDataset`] field holding its [`DatasetEpochs`]. Ignored by equality (datasets with the
/// same contents compare equal whatever their history) and by serde (a deserialized dataset is a
/// new value with fresh epochs).
#[derive(Clone, Copy)]
struct EpochStamp(DatasetEpochs);

impl Default for EpochStamp {
    fn default() -> Self {
        Self(DatasetEpochs::fresh())
    }
}

impl PartialEq for EpochStamp {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for EpochStamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EpochStamp")
    }
}

/// The epoch of the last variable with a name like those of temporary variables; 0 if there was
/// none. It tells about the past of the data, so equality ignores it.
#[derive(Debug, Clone, Copy, Default)]
struct LatestTemporary(u64);

impl PartialEq for LatestTemporary {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Monotonic token bumped only when physical row order or row count changes in a way that can
/// break an established sort order (`set_obs`, `permute_rows_unchecked_with_threads`, clearing all
/// variables). Ignored by equality and serde.
#[derive(Clone, Copy)]
struct RowOrderEpoch(u64);

impl Default for RowOrderEpoch {
    fn default() -> Self {
        Self(next_dataset_epoch())
    }
}

impl RowOrderEpoch {
    fn bump(&mut self) {
        self.0 = next_dataset_epoch();
    }
}

impl PartialEq for RowOrderEpoch {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for RowOrderEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RowOrderEpoch")
    }
}

#[derive(Clone)]
struct VerifiedSort {
    row_order_epoch: u64,
    /// Process-unique `ColEpoch` values of the verified leading sort keys in order.
    key_col_epochs: Vec<u64>,
}

/// Private kernel-verified physical sort order, separate from Stata-visible `sort_keys`.
///
/// Only populated after a full-dataset (`0..n_obs`) kernel sort verification proves ascending
/// Stata order under the exact `cmp_rows` ordering. Because every entry is pinned to both
/// `RowOrderEpoch` and per-column `ColEpoch`s, any row reorder, `set_obs`, column cell mutation,
/// `recast`, or variable replacement automatically invalidates the check fail-closed — even if
/// callers restore Stata-visible `sort_keys` via [`StataDataset::set_sort_keys`] (such as
/// `recast, force`, DTA import, or ad-hoc comparators).
///
/// Ignored by equality and serde (deserialized datasets start unverified).
#[derive(Default)]
struct VerifiedSortCache(RefCell<Option<VerifiedSort>>);

impl Clone for VerifiedSortCache {
    fn clone(&self) -> Self {
        Self(RefCell::new(self.0.borrow().clone()))
    }
}

impl PartialEq for VerifiedSortCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for VerifiedSortCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VerifiedSortCache")
    }
}

/// Copy-on-write variable-name index (`name -> position in variables`). Derived strictly from
/// `StataDataset::variables`, so it is ignored by equality and rebuilt on deserialization.
#[derive(Clone, Default)]
struct NameIndex(Arc<NamePlaces>);

/// Each name has a number that stays the same while the variable exists. When variables move, only
/// the two small tables of numbers change, so no name has to be hashed and looked up again.
#[derive(Clone, Default)]
struct NamePlaces {
    numbers: HashMap<String, usize, FxBuildHasher>,
    /// The position of the variable with each number.
    places: Vec<usize>,
    /// The number of the variable at each position.
    order: Vec<usize>,
    /// Numbers without a variable, for the next new ones.
    free: Vec<usize>,
}

impl NameIndex {
    fn from_variables(variables: &[StataVariable]) -> Self {
        let mut index = NamePlaces::default();
        index.numbers.reserve(variables.len());
        for var in variables {
            index.push(var.name.clone());
        }
        Self(Arc::new(index))
    }

    fn get(&self, name: &str) -> Option<usize> {
        let number = *self.0.numbers.get(name)?;
        Some(self.0.places[number])
    }

    fn make_mut(&mut self) -> &mut NamePlaces {
        Arc::make_mut(&mut self.0)
    }
}

impl NamePlaces {
    /// A new variable at the end.
    fn push(&mut self, name: String) {
        let place = self.order.len();
        let number = if let Some(number) = self.free.pop() {
            self.places[number] = place;
            number
        } else {
            self.places.push(place);
            self.places.len() - 1
        };
        self.order.push(number);
        self.numbers.insert(name, number);
    }

    /// Without the variable `name`, which stands at `place`.
    fn remove(&mut self, name: &str, place: usize) {
        self.numbers.remove(name);
        self.free.push(self.order.remove(place));
        self.renumber(place..self.order.len());
    }

    /// Without the variables `names`, which stand where `dropped` is set.
    fn remove_all(&mut self, names: &[String], dropped: &[bool]) {
        for name in names {
            self.numbers.remove(name);
        }
        let mut place = 0;
        let free = &mut self.free;
        self.order.retain(|&number| {
            let keep = !dropped[place];
            place += 1;
            if !keep {
                free.push(number);
            }
            keep
        });
        self.renumber(0..self.order.len());
    }

    fn rename(&mut self, old: &str, new: &str) {
        if let Some(number) = self.numbers.remove(old) {
            self.numbers.insert(new.to_string(), number);
        }
    }

    /// The variables from `first` on have moved: position `first + i` now holds the one that was at
    /// `from[i]`.
    fn rearrange(&mut self, first: usize, from: &[usize]) {
        let moved: Vec<usize> = from.iter().map(|&place| self.order[place]).collect();
        let places = first..first + moved.len();
        self.order[places.clone()].copy_from_slice(&moved);
        self.renumber(places);
    }

    fn renumber(&mut self, places: std::ops::Range<usize>) {
        for place in places {
            self.places[self.order[place]] = place;
        }
    }
}

impl PartialEq for NameIndex {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl fmt::Debug for NameIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NameIndex")
    }
}

#[derive(Deserialize)]
struct StataDatasetSerde {
    dataset_label: Option<String>,
    #[serde(default)]
    dataset_label_bytes: Option<Vec<u8>>,
    n_obs: usize,
    variables: Vec<StataVariable>,
    value_labels: BTreeMap<String, BTreeMap<i32, String>>,
    #[serde(default)]
    value_label_bytes: BTreeMap<String, BTreeMap<i32, Vec<u8>>>,
    characteristics: BTreeMap<(String, String), String>,
    #[serde(default)]
    characteristic_bytes: BTreeMap<(String, String), Vec<u8>>,
    sort_keys: Vec<String>,
    active_sample: Option<Vec<bool>>,
    stored_samples: BTreeMap<String, Vec<bool>>,
    #[serde(default)]
    stored_sample_missing: BTreeMap<String, Vec<bool>>,
    #[serde(default)]
    dirty: bool,
}

impl From<StataDatasetSerde> for StataDataset {
    fn from(raw: StataDatasetSerde) -> Self {
        let name_index = NameIndex::from_variables(&raw.variables);
        Self {
            dataset_label: raw.dataset_label,
            dataset_label_bytes: raw.dataset_label_bytes,
            n_obs: raw.n_obs,
            variables: raw.variables,
            name_index,
            value_labels: raw.value_labels.into(),
            value_label_bytes: raw.value_label_bytes.into(),
            characteristics: raw.characteristics.into(),
            characteristic_bytes: raw.characteristic_bytes.into(),
            sort_keys: raw.sort_keys,
            active_sample: raw.active_sample.map(Shared::from),
            stored_samples: raw.stored_samples.into(),
            stored_sample_missing: raw.stored_sample_missing.into(),
            dirty: raw.dirty,
            epochs: EpochStamp::default(),
            row_order_epoch: RowOrderEpoch::default(),
            verified_sort: VerifiedSortCache::default(),
            prepared_columns: PreparedColumns::default(),
            lagged_columns: ts_ops::LaggedColumns::default(),
            latest_temporary: LatestTemporary::default(),
            source_path: SourcePath::default(),
            file_date: SourcePath::default(),
            legacy_sync_wrote_delta: LegacySyncDeltaFlag::default(),
            former_row: FormerRow::default(),
            sample_reads: SampleReads::default(),
            samples_changed: reads::SamplesChanged::default(),
        }
    }
}

fn is_empty_map<K, V>(map: &Shared<BTreeMap<K, V>>) -> bool {
    map.is_empty()
}

/// Whether `characteristics` has some of the variable `name`.
fn has_characteristics<V>(characteristics: &BTreeMap<(String, String), V>, name: &str) -> bool {
    of_target(characteristics, name).next().is_some()
}

/// Gives the characteristics of the variable `from` to the variable `to`.
fn move_characteristics<V: Clone>(
    characteristics: &mut Shared<BTreeMap<(String, String), V>>,
    from: &str,
    to: &str,
) {
    let names = of_target(characteristics, from).map(|(name, _)| name.to_string());
    for name in names.collect::<Vec<_>>() {
        if let Some(value) = characteristics.remove(&(from.to_string(), name.clone())) {
            characteristics.insert((to.to_string(), name), value);
        }
    }
}

/// Stata-faithful typed columnar dataset.
///
/// Owns all variable columns, dataset/variable labels, display formats, value label tables,
/// dataset and variable characteristics (including `_dta[_TSpanel]` and `_dta[_TStvar]`),
/// sort keys, dirty-state tracking (for Stata's `r(4)` unsaved-changes guard on `use`), AND
/// observation-aligned estimation sample masks (both active `e(sample)` and stored `_est_<name>`
/// masks).
///
/// Modeling `active_sample` and `stored_samples` directly on `StataDataset` enforces the
/// unified row-permutation and row-selection invariant: every call to [`permute_rows`] or
/// [`retain_rows`] updates every variable column, active `e(sample)`, and every stored
/// `_est_<name>` mask together in place without clearing estimation state or misaligning masks.
///
/// Stored `_est_<name>` masks are tri-state, mirroring Stata's physical `byte` variable: `1`
/// (in sample), `0` (out of sample), or missing `.` for observations that did not exist when the
/// estimates were stored (rows added by `merge`, `append`, or `set obs`). The `bool` view
/// ([`stored_sample`](Self::stored_sample)) reports membership (`== 1`), so a missing row is
/// `false` there, while [`stored_sample_tristate`](Self::stored_sample_tristate) distinguishes it.
/// The active `e(sample)` is always two-state: added rows are simply outside the sample.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(from = "StataDatasetSerde")]
pub struct StataDataset {
    dataset_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dataset_label_bytes: Option<Vec<u8>>,
    n_obs: usize,
    variables: Vec<StataVariable>,
    #[serde(skip)]
    name_index: NameIndex,
    value_labels: Shared<BTreeMap<String, BTreeMap<i32, String>>>,
    #[serde(default, skip_serializing_if = "is_empty_map")]
    value_label_bytes: Shared<BTreeMap<String, BTreeMap<i32, Vec<u8>>>>,
    characteristics: Shared<BTreeMap<(String, String), String>>,
    #[serde(default, skip_serializing_if = "is_empty_map")]
    characteristic_bytes: Shared<BTreeMap<(String, String), Vec<u8>>>,
    sort_keys: Vec<String>,
    active_sample: Option<Shared<Vec<bool>>>,
    stored_samples: Shared<BTreeMap<String, Vec<bool>>>,
    /// Rows whose stored `_est_<name>` cell is missing (`.`); absent when no row is missing.
    #[serde(default)]
    stored_sample_missing: Shared<BTreeMap<String, Vec<bool>>>,
    #[serde(default)]
    dirty: bool,
    /// Change tokens folded into the session's revision counters (see [`DatasetEpochs`]).
    #[serde(skip)]
    epochs: EpochStamp,
    /// Physical row-order epoch for fail-closed verification of cached sort order.
    #[serde(skip)]
    row_order_epoch: RowOrderEpoch,
    /// Kernel-verified physical sort order (never populated by unverified `set_sort_keys` or serde).
    #[serde(skip)]
    verified_sort: VerifiedSortCache,
    /// Columns that repeated conditions like `if id == 7` search for a value.
    #[serde(skip)]
    prepared_columns: PreparedColumns,
    /// Columns like `L.x` that commands ask for again and again.
    #[serde(skip)]
    lagged_columns: ts_ops::LaggedColumns,
    /// When a variable last got a name like those of temporary variables.
    #[serde(skip)]
    latest_temporary: LatestTemporary,
    /// Last `.dta` filename loaded via `use` or written via `save`/`saveold` (`c(filename)`),
    /// preserved across `preserve`/`restore` and frame switches, ignored by value equality.
    #[serde(skip)]
    source_path: SourcePath,
    /// Last `.dta` timestamp loaded via `use` or written via `save`/`saveold` (`c(filedate)`),
    /// preserved across `preserve`/`restore` and frame switches, ignored by value equality.
    #[serde(skip)]
    file_date: SourcePath,
    /// Which samples were read, see [`reads`].
    #[serde(skip)]
    sample_reads: SampleReads,
    /// The data token after the last change of a sample, and what it was before if only samples have
    /// changed since: see [`Self::token_beside_samples`].
    #[serde(skip)]
    samples_changed: reads::SamplesChanged,
    /// Bitmask tracking whether the most recent [`Self::sync_legacy_iis_tis_for_xt`] created
    /// `_TSdelta` (bit 0) and/or `_TSitrvl` (bit 1), so [`Self::rollback_synced_legacy_ts_chars`]
    /// preserves any pre-existing `_TSdelta`/`_TSitrvl` characteristics.
    #[serde(skip)]
    legacy_sync_wrote_delta: LegacySyncDeltaFlag,
    /// What is left of the rows of data that lost all of them.
    #[serde(skip)]
    former_row: FormerRow,
}

/// What a data file has beside its cells: enough to make the data again with
/// [`Self::with_cells`].
pub(crate) struct WithoutCells {
    dataset_label: Option<String>,
    dataset_label_bytes: Option<Vec<u8>>,
    n_obs: usize,
    /// With an empty column each.
    variables: Vec<StataVariable>,
    name_index: NameIndex,
    value_labels: Shared<BTreeMap<String, BTreeMap<i32, String>>>,
    value_label_bytes: Shared<BTreeMap<String, BTreeMap<i32, Vec<u8>>>>,
    characteristics: Shared<BTreeMap<(String, String), String>>,
    characteristic_bytes: Shared<BTreeMap<(String, String), Vec<u8>>>,
    sort_keys: Vec<String>,
}

impl WithoutCells {
    /// Of `data`, which have just been read.
    pub(crate) fn new(data: &StataDataset) -> Self {
        let no_cells = Arc::new(ColumnData::empty_of_type(StataStorageType::Byte, 0));
        let variables = data.variables.iter();
        Self {
            dataset_label: data.dataset_label.clone(),
            dataset_label_bytes: data.dataset_label_bytes.clone(),
            n_obs: data.n_obs,
            variables: variables
                .map(|var| var.with_data(Arc::clone(&no_cells).into()))
                .collect(),
            name_index: data.name_index.clone(),
            value_labels: data.value_labels.clone(),
            value_label_bytes: data.value_label_bytes.clone(),
            characteristics: data.characteristics.clone(),
            characteristic_bytes: data.characteristic_bytes.clone(),
            sort_keys: data.sort_keys.clone(),
        }
    }

    pub(crate) fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// About how much memory this takes.
    pub(crate) fn size_in_bytes(&self) -> u64 {
        let labels = self.value_labels.values().map(|label| label.len() as u64);
        let texts = self.characteristics.values().map(|text| text.len() as u64);
        400 * self.variables.len() as u64 + 60 * labels.sum::<u64>() + 2 * texts.sum::<u64>()
    }

    /// The data as a read of the file gives them, with `columns` as the cells.
    pub(crate) fn with_cells(&self, columns: Vec<Arc<ColumnData>>) -> StataDataset {
        let variables = self.variables.iter().zip(columns);
        StataDataset {
            dataset_label: self.dataset_label.clone(),
            dataset_label_bytes: self.dataset_label_bytes.clone(),
            n_obs: self.n_obs,
            variables: variables
                .map(|(var, column)| var.with_data(column.into()))
                .collect(),
            name_index: self.name_index.clone(),
            value_labels: self.value_labels.clone(),
            value_label_bytes: self.value_label_bytes.clone(),
            characteristics: self.characteristics.clone(),
            characteristic_bytes: self.characteristic_bytes.clone(),
            sort_keys: self.sort_keys.clone(),
            ..StataDataset::default()
        }
    }
}

#[derive(Debug, Clone, Default)]
struct SourcePath(Option<String>);

impl PartialEq for SourcePath {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct LegacySyncDeltaFlag(u8);

impl PartialEq for LegacySyncDeltaFlag {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl StataDataset {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_obs(n_obs: usize) -> Self {
        Self {
            n_obs,
            dirty: n_obs > 0,
            ..Self::default()
        }
    }

    pub fn read_dta(path: impl AsRef<Path>) -> Result<Self, SessionError> {
        dta_io::read_dta(path.as_ref())
    }

    pub fn write_dta(&self, path: impl AsRef<Path>) -> Result<(), SessionError> {
        dta_io::write_dta(self, path.as_ref())
    }

    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    #[must_use]
    pub fn n_vars(&self) -> usize {
        self.variables.len()
    }

    /// Consume this dataset and return its owned variable columns in `O(1)` (used by `append`
    /// after validation so column buffers can be reused or dropped immediately as output columns
    /// are constructed).
    #[must_use]
    pub(crate) fn into_variables(self) -> Vec<StataVariable> {
        self.variables
    }

    /// Gives back the room that `append` has kept free in the columns. This changes no data.
    pub(crate) fn release_spare_room(&mut self) {
        for var in &mut self.variables {
            if let Some(column) = var.data.only_reference_mut() {
                column.release_spare_room();
            }
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n_obs == 0 && self.variables.is_empty()
    }

    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.sample_reads.note_changed();
        self.dirty
    }

    /// Black-box Stata 19.5: mutations targeting system/temporary variables whose names begin
    /// with `__` (`tempvar` names like `__000000` as well as literal `__foo`) do not set
    /// `c(changed)` (`dirty`).
    #[inline]
    fn is_temp_var_name(name: &str) -> bool {
        name.starts_with("__")
    }

    /// Whether a variable got a name like those of temporary variables after
    /// [`dataset_epoch_now`] gave `mark`. It may be gone again.
    pub(crate) fn made_temporary_since(&self, mark: u64) -> bool {
        self.latest_temporary.0 >= mark
    }

    /// Another number after each variable with a name like those of temporary variables.
    pub(crate) const fn temporary_mark(&self) -> u64 {
        self.latest_temporary.0
    }

    /// As if such a variable had been made and dropped again.
    pub(crate) fn renew_temporary_mark(&mut self) {
        self.latest_temporary.0 = next_dataset_epoch();
    }

    /// These data take the place of `gone`, or those go away beside them: what
    /// [`Self::made_temporary_since`] tells about `gone` stays true.
    pub(crate) fn outlive(&mut self, gone: &Self) {
        let latest = self.latest_temporary.0.max(gone.latest_temporary.0);
        self.latest_temporary = LatestTemporary(latest);
    }

    /// Removes the variable `name` if it has the column with this [`StataVariable::column_epoch`].
    pub(crate) fn remove_column(&mut self, name: &str, column: u64) {
        let of_name = self.variable_index(name);
        if of_name.is_some_and(|index| self.variables()[index].column_epoch() == column) {
            let _ = self.remove_variable(name);
        }
    }

    /// Makes a change whose names are those of the command, such as a column that it needs for
    /// itself. To [`Self::made_temporary_since`] the program made none of them.
    pub(crate) fn with_hidden_names<R>(&mut self, change: impl FnOnce(&mut Self) -> R) -> R {
        let latest = self.latest_temporary;
        let result = change(self);
        self.latest_temporary = latest;
        result
    }

    #[inline]
    fn mark_dirty_if_user_var(&mut self, name: &str) {
        if !Self::is_temp_var_name(name) {
            self.dirty = true;
        }
    }

    pub fn mark_clean(&mut self) {
        self.sample_reads.note_changed();
        self.dirty = false;
    }

    pub fn mark_dirty(&mut self) {
        self.sample_reads.note_changed();
        self.dirty = true;
    }

    /// Last `.dta` filename loaded via `use` or saved via `save`/`saveold`.
    #[must_use]
    pub fn source_path(&self) -> Option<&str> {
        self.sample_reads.note_file();
        self.source_path.0.as_deref()
    }

    /// Record the `.dta` filename associated with this dataset (`use` / `save` / `saveold`).
    pub fn set_source_path(&mut self, path: Option<String>) {
        self.source_path.0 = path;
    }

    /// Last `.dta` save timestamp loaded via `use` or saved via `save`/`saveold` (`c(filedate)`).
    #[must_use]
    pub fn file_date(&self) -> Option<&str> {
        self.sample_reads.note_file();
        self.file_date.0.as_deref()
    }

    /// Record the `.dta` save timestamp associated with this dataset (`use` / `save` / `saveold`).
    pub fn set_file_date(&mut self, date: Option<String>) {
        self.file_date.0 = date;
    }

    /// Change tokens of this dataset value (see [`DatasetEpochs`]).
    #[must_use]
    pub const fn epochs(&self) -> DatasetEpochs {
        self.epochs.0
    }

    /// The columns with other values than in `other`, of which this is a copy. Values that were
    /// written anew count as others, whatever they are. `None`: something else differs, too.
    ///
    /// No `..` here: whoever adds a field has to say whether it matters.
    pub(crate) fn columns_changed_since(&self, other: &Self) -> Option<Vec<&str>> {
        let Self {
            dataset_label,
            dataset_label_bytes,
            n_obs,
            variables,
            value_labels: _,
            value_label_bytes: _,
            characteristics,
            characteristic_bytes,
            sort_keys,
            active_sample,
            stored_samples,
            stored_sample_missing,
            dirty,
            source_path,
            file_date,
            legacy_sync_wrote_delta,
            former_row,
            // These follow from the others: marks of changes, and what can be found again.
            name_index: _,
            epochs: _,
            row_order_epoch: _,
            verified_sort: _,
            prepared_columns: _,
            lagged_columns: _,
            latest_temporary: _,
            sample_reads: _,
            samples_changed: _,
        } = self;
        let columns = || variables.iter().zip(&other.variables);
        let same = *n_obs == other.n_obs
            && variables.len() == other.variables.len()
            && columns().all(|(a, b)| a.is_same_beside_cells(b))
            && *dirty == other.dirty
            && *dataset_label == other.dataset_label
            && *dataset_label_bytes == other.dataset_label_bytes
            && *characteristics == other.characteristics
            && *characteristic_bytes == other.characteristic_bytes
            && *sort_keys == other.sort_keys
            && *active_sample == other.active_sample
            && *stored_samples == other.stored_samples
            && *stored_sample_missing == other.stored_sample_missing
            && source_path.0 == other.source_path.0
            && file_date.0 == other.file_date.0
            && legacy_sync_wrote_delta.0 == other.legacy_sync_wrote_delta.0
            && former_row.is_the_same(&other.former_row)
            && self.has_same_value_labels(other);
        let changed = columns().filter(|(a, b)| {
            a.cells_epoch.0 != b.cells_epoch.0 || !a.data.is_the_same_memory(&b.data)
        });
        same.then(|| changed.map(|(a, _)| a.name.as_str()).collect())
    }

    fn has_same_value_labels(&self, other: &Self) -> bool {
        self.value_labels == other.value_labels && self.value_label_bytes == other.value_label_bytes
    }

    /// Whether `drop _all` tells the same about both and leaves the same. Data without variables
    /// stay as they are then, and so do their observations.
    pub(crate) fn keeps_the_same_when_emptied(&self, other: &Self) -> bool {
        let temporary = |data: &Self| {
            let names = data.variables.iter().map(|variable| &variable.name);
            let mut names: Vec<String> = names.filter(|n| n.starts_with("__")).cloned().collect();
            names.sort_unstable();
            names
        };
        !self.variables.is_empty()
            && self.variables.len() == other.variables.len()
            && self.has_same_value_labels(other)
            && temporary(self) == temporary(other)
    }

    /// All but the rows: no cells and no samples.
    pub(crate) fn without_rows(&self) -> Self {
        let empty = |var: &StataVariable| {
            var.with_data(Arc::new(ColumnData::empty_of_type(var.storage_type(), 0)).into())
        };
        Self {
            dataset_label: self.dataset_label.clone(),
            dataset_label_bytes: self.dataset_label_bytes.clone(),
            variables: self.variables.iter().map(empty).collect(),
            name_index: self.name_index.clone(),
            value_labels: self.value_labels.clone(),
            value_label_bytes: self.value_label_bytes.clone(),
            characteristics: self.characteristics.clone(),
            characteristic_bytes: self.characteristic_bytes.clone(),
            sort_keys: self.sort_keys.clone(),
            source_path: self.source_path.clone(),
            file_date: self.file_date.clone(),
            ..Self::default()
        }
    }

    /// Give the variables of [`Self::without_rows`] their cells back. `None`: they do not fit, or
    /// there are none, which would leave nothing to check `n_obs` against.
    pub(crate) fn with_cells(mut self, n_obs: usize, cells: Vec<Arc<ColumnData>>) -> Option<Self> {
        let fits = |(var, data): (&StataVariable, &Arc<ColumnData>)| {
            data.len() == n_obs && data.storage_type() == var.storage_type()
        };
        let same_number = !cells.is_empty() && cells.len() == self.variables.len();
        if !same_number || !self.variables.iter().zip(&cells).all(fits) {
            return None;
        }
        for (var, data) in self.variables.iter_mut().zip(cells) {
            var.data = data.into();
            var.bump_epoch();
        }
        self.n_obs = n_obs;
        self.row_order_epoch.bump();
        self.mark_structure_changed();
        Some(self)
    }

    /// Record a non-structural change (cell values or metadata). Every `StataDataset` mutator
    /// already records its own change; call this only after changing data by other means.
    pub fn mark_data_changed(&mut self) {
        self.epochs.0.data = next_dataset_epoch();
    }

    /// Record a structural change (variables added, dropped, renamed, reordered, or retyped).
    /// Renews `data`, `structure`, and `schema` epochs.
    pub fn mark_structure_changed(&mut self) {
        self.epochs.0 = DatasetEpochs::fresh();
    }

    /// Record a row-only structural change (`sort`, `set obs`, `keep`/`drop` rows): renews
    /// `data` and `structure` epochs while preserving `schema` so cached variable-index plans
    /// stay valid across repeated in-loop sorts.
    pub fn mark_row_structure_changed(&mut self) {
        let epoch = next_dataset_epoch();
        self.epochs.0.data = epoch;
        self.epochs.0.structure = epoch;
    }

    #[must_use]
    pub fn dataset_label(&self) -> Option<&str> {
        self.dataset_label.as_deref()
    }

    #[must_use]
    pub fn dataset_label_raw_bytes(&self) -> Option<&[u8]> {
        if let Some(ref bytes) = self.dataset_label_bytes {
            Some(bytes.as_slice())
        } else {
            self.dataset_label.as_deref().map(str::as_bytes)
        }
    }

    pub fn set_dataset_label(&mut self, label: Option<String>) {
        self.dataset_label = label.filter(|s| !s.is_empty());
        self.dataset_label_bytes = None;
        self.dirty = true;
        self.mark_data_changed();
    }

    pub fn set_dataset_label_bytes(&mut self, bytes: Option<Vec<u8>>) {
        match bytes.filter(|b| !b.is_empty()) {
            None => {
                self.dataset_label = None;
                self.dataset_label_bytes = None;
            }
            Some(raw) => match String::from_utf8(raw) {
                Ok(text) => {
                    self.dataset_label = Some(text);
                    self.dataset_label_bytes = None;
                }
                Err(err) => {
                    let raw = err.into_bytes();
                    self.dataset_label = Some(String::from_utf8_lossy(&raw).into_owned());
                    self.dataset_label_bytes = Some(raw);
                }
            },
        }
        self.dirty = true;
        self.mark_data_changed();
    }

    #[must_use]
    pub fn variables(&self) -> &[StataVariable] {
        &self.variables
    }

    #[must_use]
    pub fn variable_index(&self, name: &str) -> Option<usize> {
        self.name_index.get(name)
    }

    #[must_use]
    pub fn variable(&self, name: &str) -> Option<&StataVariable> {
        self.variable_index(name).map(|idx| &self.variables[idx])
    }

    /// Set a single cell value on `var_name` at `row`, enforcing Stata type and coercion rules.
    pub fn set_cell(
        &mut self,
        var_name: &str,
        row: usize,
        value: StataValue,
    ) -> Result<(), SessionError> {
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        Arc::make_mut(&mut self.variables[idx].data).set_value(row, value)?;
        self.variables[idx].bump_epoch();
        if let Some(pos) = self.sort_keys.iter().position(|k| k == var_name) {
            self.sort_keys.truncate(pos);
        }
        self.mark_dirty_if_user_var(var_name);
        self.mark_data_changed();
        Ok(())
    }

    /// Mutate an existing variable's column in place (CoW via [`Arc::make_mut`]), updating
    /// `sort_keys`, `dirty`, `col_epoch`, and the dataset epoch once.
    ///
    /// Callers must ensure `f` preserves `column.len() == self.n_obs` and all Stata storage
    /// invariants, and leaves the column unchanged if returning `Err`.
    pub(crate) fn mutate_column_in_place<R>(
        &mut self,
        index: usize,
        f: impl FnOnce(&mut ColumnData) -> Result<R, SessionError>,
    ) -> Result<R, SessionError> {
        let old_len = self.n_obs;
        let old_is_string = self.variables[index].data.storage_type().is_string();
        // Bump `col_epoch` unconditionally before invoking `f` so cached `verified_sort` /
        // `prepared_columns` entries fail closed even if a caller's closure partially mutates `col` and
        // returns `Err`.
        self.variables[index].bump_epoch();
        let col = Arc::make_mut(&mut self.variables[index].data);
        let result = f(col)?;
        debug_assert_eq!(col.len(), old_len);
        let new_is_string = col.storage_type().is_string();
        let var_name = &self.variables[index].name;
        if let Some(pos) = self.sort_keys.iter().position(|k| k == var_name) {
            self.sort_keys.truncate(pos);
        }
        if !Self::is_temp_var_name(var_name) {
            self.dirty = true;
        }
        if new_is_string == old_is_string {
            self.mark_data_changed();
        } else {
            self.mark_structure_changed();
        }
        Ok(result)
    }

    /// Split variable columns around `index` so bulk `replace` can read every other column
    /// (plus the current cell of `index`) while mutating column `index` in place via CoW. The epoch
    /// of the column is renewed in any case. Call
    /// [`finalize_column_mutation`](Self::finalize_column_mutation) afterwards iff any row was
    /// selected/mutated, or else [`cells_left_alone`](Self::cells_left_alone).
    pub(crate) fn with_column_mut_and_refs<R>(
        &mut self,
        index: usize,
        f: impl FnOnce(&[StataVariable], &mut ColumnData, &[StataVariable], Option<&[bool]>) -> R,
    ) -> R {
        let active_sample = self.active_sample.as_ref().map(|mask| mask.as_slice());
        let (left, rest) = self.variables.split_at_mut(index);
        let (target_var, right) = rest.split_first_mut().expect("valid variable index");
        target_var.bump_epoch();
        let col = Arc::make_mut(&mut target_var.data);
        f(left, col, right, active_sample)
    }

    /// After [`Self::with_column_mut_and_refs`] wrote no cell: what was known of the column `before`
    /// is still true.
    pub(crate) fn cells_left_alone(&mut self, index: usize, before: CellsState) {
        let var = &mut self.variables[index];
        CellsState(var.col_epoch, var.cells_epoch, var.nonzero_bound) = before;
    }

    /// Runs `change`, which leaves the variables in place, without touching the sort order that
    /// `: sortedby` shows. Stata does so when Mata writes values, even if the rows are then out of
    /// order.
    pub(crate) fn keeping_sort_keys<T>(&mut self, change: impl FnOnce(&mut Self) -> T) -> T {
        let keys = std::mem::take(&mut self.sort_keys);
        let result = change(self);
        self.sort_keys = keys;
        result
    }

    /// [`Self::finalize_column_mutation`] of a `replace` that changed `changes` values. Without a
    /// change the rows stay sorted and `c(changed)` stays as it is.
    pub(crate) fn finish_replace(&mut self, index: usize, is_string: bool, changes: usize) {
        if changes > 0 {
            return self.finalize_column_mutation(index, is_string);
        }
        let was_dirty = self.dirty;
        self.keeping_sort_keys(|data| data.finalize_column_mutation(index, is_string));
        self.dirty = was_dirty;
    }

    /// Record completion of an in-place column update on `index` (bumping `col_epoch`, truncating
    /// `sort_keys`, marking `dirty`, and bumping the dataset epoch once).
    pub(crate) fn finalize_column_mutation(&mut self, index: usize, old_is_string: bool) {
        let new_is_string = self.variables[index].data.storage_type().is_string();
        self.variables[index].bump_epoch();
        let var_name = &self.variables[index].name;
        if let Some(pos) = self.sort_keys.iter().position(|k| k == var_name) {
            self.sort_keys.truncate(pos);
        }
        if !Self::is_temp_var_name(var_name) {
            self.dirty = true;
        }
        if new_is_string == old_is_string {
            self.mark_data_changed();
        } else {
            self.mark_structure_changed();
        }
    }

    /// Set cell by pre-resolved index (used by `replace` fallback path to avoid name hashing).
    pub(crate) fn set_cell_by_index(
        &mut self,
        idx: usize,
        row: usize,
        value: StataValue,
    ) -> Result<(), SessionError> {
        Arc::make_mut(&mut self.variables[idx].data).set_value(row, value)?;
        self.variables[idx].bump_epoch();
        let var_name = &self.variables[idx].name;
        if let Some(pos) = self.sort_keys.iter().position(|k| k == var_name) {
            self.sort_keys.truncate(pos);
        }
        if !Self::is_temp_var_name(var_name) {
            self.dirty = true;
        }
        self.mark_data_changed();
        Ok(())
    }

    /// Replace an existing variable's columnar buffer after validating its length and cell bounds.
    ///
    /// An in-place value change (including `replace`'s automatic promotion within numeric or
    /// within string storage) is non-structural; a switch between numeric and string storage
    /// (`destring`/`tostring, replace`) is structural (see [`DatasetEpochs`]).
    pub fn replace_variable_data(
        &mut self,
        var_name: &str,
        data: ColumnData,
    ) -> Result<(), SessionError> {
        let data = data.with_binary_texts().unwrap_or(data);
        data.validate()?;
        self.replace_variable_data_unchecked_valid(var_name, data)
    }

    /// Replace an existing variable's columnar buffer when every cell is already guaranteed valid
    /// by construction (e.g. `0`/`1` `PackedByte` markers from `marksample`/`markout`).
    pub(crate) fn replace_variable_data_unchecked_valid(
        &mut self,
        var_name: &str,
        data: ColumnData,
    ) -> Result<(), SessionError> {
        self.replace_variable_shared(var_name, Arc::new(data))
    }

    /// Give an existing variable the columnar buffer that somebody else holds, too, without a copy.
    /// Whoever writes to it next gets one.
    pub(crate) fn replace_variable_shared(
        &mut self,
        var_name: &str,
        data: Arc<ColumnData>,
    ) -> Result<(), SessionError> {
        if data.len() != self.n_obs {
            return Err(SessionError::runtime(
                198,
                format!(
                    "replacement data for {var_name} has {} observations, expected {}",
                    data.len(),
                    self.n_obs
                ),
            ));
        }
        debug_assert!(data.validate().is_ok());
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        let new_type = data.storage_type();
        let old_type = self.variables[idx].data.storage_type();
        self.variables[idx].data = data.into();
        self.variables[idx].bump_epoch();
        // Stata preserves existing numeric display formats across auto-promotions (e.g., byte -> float
        // retains `%8.0g`). A `str#` whose width changes (`replace` widening, `recast`,
        // `compress`) gets `%{w}s` for the new width `w` (at least 9), keeping a left- or
        // centre-aligned format's alignment, even over an explicit wider format (Stata 19.5:
        // `%-25s` on a `str15` widened to `str20` becomes `%-20s`). Other string retypes widen
        // only a default format.
        if let (StataStorageType::Str(_), StataStorageType::Str(width)) = (old_type, new_type)
            && new_type != old_type
        {
            let fmt = &self.variables[idx].display_format;
            let align = match fmt.as_bytes().get(1) {
                Some(b'-') => "-",
                Some(b'~') => "~",
                _ => "",
            };
            self.variables[idx].display_format = format!("%{align}{}s", width.max(9));
        } else if new_type.is_string()
            && new_type != old_type
            && self.variables[idx].display_format == old_type.default_format()
        {
            self.variables[idx].display_format = new_type.default_format();
        }
        if let Some(pos) = self.sort_keys.iter().position(|k| k == var_name) {
            self.sort_keys.truncate(pos);
        }
        self.mark_dirty_if_user_var(var_name);
        if new_type.is_string() == old_type.is_string() {
            self.mark_data_changed();
        } else {
            self.mark_structure_changed();
        }
        Ok(())
    }

    /// Install a verified conservative nonzero bounding range on an existing variable.
    pub(crate) fn set_variable_nonzero_bound(
        &mut self,
        var_name: &str,
        bound: Option<std::ops::Range<usize>>,
    ) {
        if let Some(idx) = self.variable_index(var_name) {
            self.variables[idx].set_nonzero_bound_unchecked(bound);
        }
    }

    /// Mutate a `ColumnData::Byte` marker column in place over a known bounding range (`O(|bound|)`
    /// without cloning or validating `0..n_obs`), clearing any rows in `bound` not set to `1` and
    /// tightening `nonzero_bound`. Returns `Ok(true)` if handled in place, `Ok(false)` if the
    /// variable is not a `Byte` column.
    pub(crate) fn update_byte_marker_in_bound(
        &mut self,
        var_name: &str,
        old_bound: std::ops::Range<usize>,
        kept_rows: &[usize],
    ) -> Result<bool, SessionError> {
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        if !matches!(self.variables[idx].data.as_ref(), ColumnData::Byte(_)) {
            return Ok(false);
        }
        let n_obs = self.n_obs;
        let lo = old_bound.start.min(n_obs);
        let hi = old_bound.end.min(n_obs);
        if let ColumnData::Byte(col) = Arc::make_mut(&mut self.variables[idx].data) {
            let slice = col.as_mut_slice();
            slice[lo..hi].fill(PackedByte::finite(0));
            let mut min_r = usize::MAX;
            let mut max_r = 0usize;
            for &r in kept_rows {
                if r < n_obs {
                    slice[r] = PackedByte::finite(1);
                    if r < min_r {
                        min_r = r;
                    }
                    if r > max_r {
                        max_r = r;
                    }
                }
            }
            let new_bound = if min_r <= max_r {
                min_r..max_r + 1
            } else {
                0..0
            };
            self.variables[idx].bump_epoch();
            self.variables[idx].set_nonzero_bound_unchecked(Some(new_bound));
        }
        if let Some(pos) = self.sort_keys.iter().position(|k| k == var_name) {
            self.sort_keys.truncate(pos);
        }
        self.mark_dirty_if_user_var(var_name);
        self.mark_data_changed();
        Ok(true)
    }

    /// Retype an existing variable (`compress`, `recast`): like
    /// [`replace_variable_data`](Self::replace_variable_data), always a structural change
    /// (invalidating physical sort verification). Preserves the maximal leading prefix of
    /// Stata-visible `sort_keys` under which the dataset remains in non-decreasing Stata order
    /// (always all of `sort_keys` for lossless `compress`/`recast` and monotone string truncation;
    /// safely truncates if a forced downcast breaks order on a sort key).
    pub fn recast_variable_data(
        &mut self,
        var_name: &str,
        data: ColumnData,
    ) -> Result<(), SessionError> {
        let prev_sort_keys = self.sort_keys.clone();
        self.replace_variable_data(var_name, data)?;
        if prev_sort_keys.len() > self.sort_keys.len() {
            let key_indices: Vec<usize> = prev_sort_keys
                .iter()
                .filter_map(|k| self.variable_index(k))
                .collect();
            let mut keep = key_indices.len();
            for row in 1..self.n_obs {
                for (pos, &col_idx) in key_indices.iter().enumerate().take(keep) {
                    match self.variables[col_idx].data().cmp_rows(row - 1, row) {
                        std::cmp::Ordering::Less => break,
                        std::cmp::Ordering::Equal => {}
                        std::cmp::Ordering::Greater => {
                            keep = pos;
                            break;
                        }
                    }
                }
                if keep == 0 {
                    break;
                }
            }
            self.sort_keys = prev_sort_keys.into_iter().take(keep).collect();
        }
        self.mark_structure_changed();
        Ok(())
    }

    pub fn set_variable_label(
        &mut self,
        var_name: &str,
        label: Option<String>,
    ) -> Result<(), SessionError> {
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        self.variables[idx].label = label.filter(|s| !s.is_empty());
        self.variables[idx].label_bytes = None;
        self.mark_dirty_if_user_var(var_name);
        self.mark_data_changed();
        Ok(())
    }

    pub fn set_variable_label_bytes(
        &mut self,
        var_name: &str,
        bytes: Option<Vec<u8>>,
    ) -> Result<(), SessionError> {
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        self.variables[idx].set_label_bytes(bytes);
        self.mark_dirty_if_user_var(var_name);
        self.mark_data_changed();
        Ok(())
    }

    pub fn set_variable_format(
        &mut self,
        var_name: &str,
        display_format: impl Into<String>,
    ) -> Result<(), SessionError> {
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        self.variables[idx].display_format = display_format.into();
        self.mark_dirty_if_user_var(var_name);
        self.mark_data_changed();
        Ok(())
    }

    pub fn set_variable_value_label(
        &mut self,
        var_name: &str,
        value_label_name: Option<String>,
    ) -> Result<(), SessionError> {
        let idx = self
            .variable_index(var_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {var_name} not found")))?;
        self.variables[idx].value_label_name = value_label_name.filter(|s| !s.is_empty());
        self.mark_dirty_if_user_var(var_name);
        self.mark_data_changed();
        Ok(())
    }

    pub fn add_variable(&mut self, mut var: StataVariable) -> Result<(), SessionError> {
        if let Some(data) = var.data.with_binary_texts() {
            var.data = Arc::new(data).into();
        }
        var.data.validate()?;
        self.add_variable_unchecked_valid(var)
    }

    /// Add a variable whose cells are already guaranteed to satisfy Stata storage bounds by
    /// construction (e.g., coerced via `StataNum::to_byte/to_int/to_long/to_float/to_double`).
    pub(crate) fn add_variable_unchecked_valid(
        &mut self,
        var: StataVariable,
    ) -> Result<(), SessionError> {
        debug_assert!(var.data.validate().is_ok());
        self.add_unchecked(var)
    }

    /// Add a variable that is only there to sort by: its cells may lie outside of the bounds of
    /// their storage type, as those of [`falling_key`](Self::falling_key) do.
    pub(crate) fn add_unchecked(&mut self, mut var: StataVariable) -> Result<(), SessionError> {
        if var.name.is_empty() {
            return Err(SessionError::syntax("variable name must not be empty"));
        }
        if self.variable_index(&var.name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {} already defined", var.name),
            ));
        }
        if var.len() != self.n_obs {
            return Err(SessionError::runtime(
                198,
                format!(
                    "variable {} has {} observations, expected {}",
                    var.name,
                    var.len(),
                    self.n_obs
                ),
            ));
        }
        // Guarantee every variable inside a dataset has a unique `ColEpoch` even if cloned from
        // another `StataVariable`.
        var.bump_epoch();
        let name = var.name.clone();
        let is_temp = Self::is_temp_var_name(&name);
        self.variables.push(var);
        self.name_index.make_mut().push(name);
        if is_temp {
            self.latest_temporary.0 = next_dataset_epoch();
        } else {
            self.dirty = true;
        }
        self.mark_structure_changed();
        Ok(())
    }

    /// Black-box Stata 19.5: dropping the last variable, as `drop _all` does, resets `_N` and
    /// `c(changed)` to 0 (so `use` needs no `clear`) and removes the dataset label, the sort order,
    /// the file name and every characteristic of `_dta`, with the notes and the settings of
    /// `tsset` and `mi`. Value labels stay. `drop _all` does so too if there is no variable.
    pub(crate) fn reset_without_variables(&mut self) {
        self.n_obs = 0;
        self.dataset_label = None;
        self.dataset_label_bytes = None;
        self.active_sample = None;
        self.stored_samples = Shared::default();
        self.stored_sample_missing = Shared::default();
        self.sort_keys.clear();
        self.invalidate_verified_sort();
        self.source_path = SourcePath::default();
        self.file_date = SourcePath::default();
        self.former_row = FormerRow::default();
        self.dirty = false;
        self.characteristics = Shared::default();
        self.characteristic_bytes = Shared::default();
        self.mark_structure_changed();
    }

    pub fn remove_variable(&mut self, name: &str) -> Result<StataVariable, SessionError> {
        let idx = self
            .variable_index(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        let removed = self.variables.remove(idx);
        self.name_index.make_mut().remove(name, idx);
        self.former_row.remove(name);
        if has_characteristics(&self.characteristics, name) {
            self.characteristics.retain(|(target, _), _| target != name);
        }
        if has_characteristics(&self.characteristic_bytes, name) {
            self.characteristic_bytes
                .retain(|(target, _), _| target != name);
        }
        // Preserve any leading sort-key prefix before the dropped variable (matching Stata).
        if let Some(pos) = self.sort_keys.iter().position(|k| k == name) {
            self.sort_keys.truncate(pos);
        }
        if self.variables.is_empty() {
            self.reset_without_variables();
        } else {
            self.mark_dirty_if_user_var(name);
        }
        self.mark_structure_changed();
        Ok(removed)
    }

    /// Remove multiple distinct variables in one O(V) pass instead of repeated `Vec::remove`.
    /// Validates every name before mutating so an unknown or duplicate name returns `r(111)` and
    /// leaves the dataset untouched.
    pub fn remove_variables(&mut self, names: &[String]) -> Result<(), SessionError> {
        if names.is_empty() {
            return Ok(());
        }
        if names.len() == 1 {
            self.remove_variable(&names[0])?;
            return Ok(());
        }
        let mut drop_mask = vec![false; self.variables.len()];
        for name in names {
            let Some(idx) = self.variable_index(name) else {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {name} not found"),
                ));
            };
            if drop_mask[idx] {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {name} not found"),
                ));
            }
            drop_mask[idx] = true;
        }
        for name in names {
            self.former_row.remove(name);
        }
        let mut idx = 0usize;
        self.variables.retain(|_| {
            let keep = !drop_mask[idx];
            idx += 1;
            keep
        });
        if self.variables.len() < names.len() {
            self.name_index = NameIndex::from_variables(&self.variables);
        } else {
            self.name_index.make_mut().remove_all(names, &drop_mask);
        }
        if !self.characteristics.is_empty()
            || !self.characteristic_bytes.is_empty()
            || !self.sort_keys.is_empty()
        {
            let drop_set: HashSet<&str> = names.iter().map(String::as_str).collect();
            if (names.iter()).any(|name| has_characteristics(&self.characteristics, name)) {
                self.characteristics
                    .retain(|(target, _), _| !drop_set.contains(target.as_str()));
            }
            if (names.iter()).any(|name| has_characteristics(&self.characteristic_bytes, name)) {
                self.characteristic_bytes
                    .retain(|(target, _), _| !drop_set.contains(target.as_str()));
            }
            if let Some(pos) = self
                .sort_keys
                .iter()
                .position(|k| drop_set.contains(k.as_str()))
            {
                self.sort_keys.truncate(pos);
            }
        }
        if self.variables.is_empty() {
            self.reset_without_variables();
        } else if names.iter().any(|n| !Self::is_temp_var_name(n)) {
            self.dirty = true;
        }
        self.mark_structure_changed();
        Ok(())
    }

    /// Put the variables in `order`, which names each of them exactly once. Only positions change:
    /// cells, labels, characteristics, sort keys, samples and the dirty flag stay as they are.
    /// Any other list is `r(111)` and leaves the dataset untouched.
    pub(crate) fn reorder_variables(&mut self, order: &[String]) -> Result<(), SessionError> {
        let mut from = Vec::with_capacity(order.len());
        let mut seen = vec![false; self.variables.len()];
        let mut next = 0;
        for name in order {
            // Neighbours mostly stay together, so the next variable is tried before a lookup.
            let follows = self
                .variables
                .get(next)
                .is_some_and(|var| var.name == *name);
            match follows
                .then_some(next)
                .or_else(|| self.variable_index(name))
            {
                Some(idx) if !seen[idx] => {
                    seen[idx] = true;
                    from.push(idx);
                    next = idx + 1;
                }
                _ => {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {name} not found"),
                    ));
                }
            }
        }
        if order.len() != self.variables.len() {
            return Err(SessionError::runtime(111, "variable list is incomplete"));
        }
        self.reorder_variables_by_index(&from);
        Ok(())
    }

    /// [`Self::reorder_variables`] by position: `from` holds every present position once, and the
    /// variable at `from[i]` goes to position `i`.
    pub(crate) fn reorder_variables_by_index(&mut self, from: &[usize]) {
        assert_eq!(from.len(), self.variables.len());
        let moves = |(place, &idx): (usize, &usize)| place != idx;
        let Some(first) = from.iter().enumerate().position(moves) else {
            return;
        };
        let last = from.iter().enumerate().rposition(moves).unwrap_or(first);
        let from = &from[first..=last];
        // Exchange along each cycle, so that a variable is not copied out of the list.
        let mut placed = vec![false; from.len()];
        for start in 0..from.len() {
            let mut place = start;
            while !placed[place] {
                placed[place] = true;
                let next = from[place] - first;
                if next != start {
                    self.variables.swap(first + place, first + next);
                    place = next;
                }
            }
        }
        self.name_index.make_mut().rearrange(first, from);
        self.mark_structure_changed();
    }

    /// Moves the variable at position `from` to position `to`, in front of the one that is there.
    pub(crate) fn move_variable(&mut self, from: usize, to: usize) {
        let mut order: Vec<usize> = (0..self.variables.len()).collect();
        order.remove(from);
        order.insert(to, from);
        self.reorder_variables_by_index(&order);
    }

    pub fn rename_variable(&mut self, old_name: &str, new_name: &str) -> Result<(), SessionError> {
        if new_name.is_empty() {
            return Err(SessionError::syntax("new variable name must not be empty"));
        }
        if old_name == new_name {
            if self.variable_index(old_name).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {old_name} not found"),
                ));
            }
            return Ok(());
        }
        if self.variable_index(new_name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {new_name} already defined"),
            ));
        }
        let idx = self
            .variable_index(old_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {old_name} not found")))?;
        self.variables[idx].name = new_name.to_string();
        self.name_index.make_mut().rename(old_name, new_name);
        self.former_row.rename(old_name, new_name);

        // Update variable-level characteristics and sort keys cleanly.
        move_characteristics(&mut self.characteristics, old_name, new_name);
        move_characteristics(&mut self.characteristic_bytes, old_name, new_name);
        for key in &mut self.sort_keys {
            if key == old_name {
                *key = new_name.to_string();
            }
        }
        // Black-box Stata 19.5: `rename` updates only `_dta[_TSpanel]` / `_dta[_TStvar]`
        // directly, preserving `_dta[_TSdelta]` (legacy `"1"` or custom `delta()`),
        // `_dta[_TSitrvl]` (absent or present), and legacy `_dta[iis]` / `_dta[tis]`.
        if self.ts_panel() == Some(old_name) {
            self.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL, new_name.to_string());
        }
        if self.ts_var() == Some(old_name) {
            self.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR, new_name.to_string());
        }
        if !Self::is_temp_var_name(old_name) || !Self::is_temp_var_name(new_name) {
            self.dirty = true;
        }
        if Self::is_temp_var_name(new_name) {
            self.latest_temporary.0 = next_dataset_epoch();
        }
        self.mark_structure_changed();
        Ok(())
    }

    #[must_use]
    pub fn value_labels(&self) -> &BTreeMap<String, BTreeMap<i32, String>> {
        &self.value_labels
    }

    pub fn value_labels_mut(&mut self) -> &mut BTreeMap<String, BTreeMap<i32, String>> {
        self.dirty = true;
        self.mark_data_changed();
        &mut self.value_labels
    }

    pub fn define_value_label(&mut self, name: impl Into<String>, labels: BTreeMap<i32, String>) {
        let name = name.into();
        self.value_label_bytes.remove(&name);
        self.mark_dirty_if_user_var(&name);
        self.value_labels.insert(name, labels);
        self.mark_data_changed();
    }

    pub fn define_value_label_with_bytes(
        &mut self,
        name: impl Into<String>,
        labels: BTreeMap<i32, String>,
        raw_bytes: BTreeMap<i32, Vec<u8>>,
    ) {
        let name = name.into();
        if raw_bytes.is_empty() {
            self.value_label_bytes.remove(&name);
        } else {
            self.value_label_bytes.insert(name.clone(), raw_bytes);
        }
        self.mark_dirty_if_user_var(&name);
        self.value_labels.insert(name, labels);
        self.mark_data_changed();
    }

    /// Give each code of value label `name` its text, in order and in place, creating the label when
    /// it does not exist. An empty text takes away the one that the code has.
    pub(crate) fn edit_value_label(&mut self, name: &str, edits: Vec<(i32, Vec<u8>)>) {
        let labels = self.value_labels.entry(name.to_string()).or_default();
        let mut raw_bytes = self.value_label_bytes.remove(name).unwrap_or_default();
        for (code, text) in edits {
            raw_bytes.remove(&code);
            if text.is_empty() && labels.remove(&code).is_some() {
                continue;
            }
            match String::from_utf8(text) {
                Ok(text) => {
                    labels.insert(code, text);
                }
                Err(err) => {
                    let raw = err.into_bytes();
                    labels.insert(code, String::from_utf8_lossy(&raw).into_owned());
                    raw_bytes.insert(code, raw);
                }
            }
        }
        if !raw_bytes.is_empty() {
            self.value_label_bytes.insert(name.to_string(), raw_bytes);
        }
        self.mark_dirty_if_user_var(name);
        self.mark_data_changed();
    }

    #[must_use]
    pub fn all_value_labels_raw_bytes(&self) -> BTreeMap<String, BTreeMap<i32, Vec<u8>>> {
        let mut out = BTreeMap::new();
        for (name, map) in self.value_labels.iter() {
            let mut entries = BTreeMap::new();
            let raw_overrides = self.value_label_bytes.get(name);
            for (&code, text) in map {
                let bytes = raw_overrides
                    .and_then(|m| m.get(&code))
                    .cloned()
                    .unwrap_or_else(|| text.as_bytes().to_vec());
                entries.insert(code, bytes);
            }
            out.insert(name.clone(), entries);
        }
        out
    }

    pub fn define_value_label_raw(
        &mut self,
        name: impl Into<String>,
        entries: BTreeMap<i32, Vec<u8>>,
    ) {
        let mut labels = BTreeMap::new();
        let mut raw_bytes = BTreeMap::new();
        for (code, raw) in entries {
            match String::from_utf8(raw) {
                Ok(text) => {
                    labels.insert(code, text);
                }
                Err(err) => {
                    let bytes = err.into_bytes();
                    labels.insert(code, String::from_utf8_lossy(&bytes).into_owned());
                    raw_bytes.insert(code, bytes);
                }
            }
        }
        self.define_value_label_with_bytes(name, labels, raw_bytes);
    }

    #[must_use]
    pub fn value_label_entry_bytes(&self, name: &str, code: i32) -> Option<&[u8]> {
        if let Some(raw) = self.value_label_bytes.get(name).and_then(|m| m.get(&code)) {
            return Some(raw.as_slice());
        }
        self.value_labels
            .get(name)?
            .get(&code)
            .map(|s| s.as_bytes())
    }

    #[must_use]
    pub fn value_label_raw_bytes_map(&self, name: &str) -> Option<&BTreeMap<i32, Vec<u8>>> {
        self.value_label_bytes.get(name)
    }

    pub fn remove_value_label(&mut self, name: &str) {
        self.value_labels.remove(name);
        self.value_label_bytes.remove(name);
        self.mark_dirty_if_user_var(name);
        self.mark_data_changed();
    }

    pub fn retain_value_labels<F>(&mut self, mut keep: F)
    where
        F: FnMut(&str) -> bool,
    {
        self.value_labels.retain(|name, _| keep(name));
        self.value_label_bytes
            .retain(|name, _| self.value_labels.contains_key(name));
        self.dirty = true;
        self.mark_data_changed();
    }

    pub fn clear_value_labels(&mut self) {
        self.value_labels = Shared::default();
        self.value_label_bytes = Shared::default();
        self.dirty = true;
        self.mark_data_changed();
    }

    #[must_use]
    pub fn characteristics(&self) -> &BTreeMap<(String, String), String> {
        &self.characteristics
    }

    pub fn characteristics_mut(&mut self) -> &mut BTreeMap<(String, String), String> {
        self.dirty = true;
        self.mark_data_changed();
        &mut self.characteristics
    }

    #[must_use]
    pub fn characteristic(&self, target: &str, name: &str) -> Option<&str> {
        self.characteristics
            .get(&(target.to_string(), name.to_string()))
            .map(String::as_str)
    }

    #[must_use]
    pub fn characteristic_raw_bytes(&self, target: &str, name: &str) -> Option<&[u8]> {
        let key = (target.to_string(), name.to_string());
        if let Some(raw) = self.characteristic_bytes.get(&key) {
            return Some(raw.as_slice());
        }
        self.characteristics.get(&key).map(|s| s.as_bytes())
    }

    #[must_use]
    pub fn all_characteristics_raw_bytes(&self) -> BTreeMap<(String, String), Vec<u8>> {
        let mut out = BTreeMap::new();
        for (key, value) in self.characteristics.iter() {
            let bytes = self
                .characteristic_bytes
                .get(key)
                .cloned()
                .unwrap_or_else(|| value.as_bytes().to_vec());
            out.insert(key.clone(), bytes);
        }
        out
    }

    /// The value labels, for a data set made from this one.
    pub(crate) fn shared_value_labels(&self) -> ValueLabels {
        ValueLabels {
            texts: self.value_labels.clone(),
            raw_bytes: self.value_label_bytes.clone(),
        }
    }

    /// Takes `labels` in place of the present value labels.
    pub(crate) fn set_value_labels(&mut self, labels: ValueLabels) {
        if labels
            .texts
            .keys()
            .any(|name| !Self::is_temp_var_name(name))
        {
            self.dirty = true;
        }
        self.value_labels = labels.texts;
        self.value_label_bytes = labels.raw_bytes;
        self.mark_data_changed();
    }

    /// The characteristics, for a data set made from this one.
    pub(crate) fn shared_characteristics(&self) -> Characteristics {
        Characteristics {
            texts: self.characteristics.clone(),
            raw_bytes: self.characteristic_bytes.clone(),
        }
    }

    /// Takes those of `characteristics` that belong to the data or to one of its variables, in
    /// place of the present ones.
    pub(crate) fn set_characteristics(&mut self, mut characteristics: Characteristics) {
        characteristics.keep_targets(|target| {
            target == CHAR_TARGET_DTA || self.variable_index(target).is_some()
        });
        let mut targets = characteristics.texts.keys().map(|(target, _)| target);
        if targets.any(|target| !Self::is_temp_var_name(target)) {
            self.dirty = true;
        }
        self.characteristics = characteristics.texts;
        self.characteristic_bytes = characteristics.raw_bytes;
        self.mark_data_changed();
    }

    pub fn replace_characteristics_raw(&mut self, entries: BTreeMap<(String, String), Vec<u8>>) {
        self.characteristics = Shared::default();
        self.characteristic_bytes = Shared::default();
        for ((target, name), raw) in entries {
            if !raw.is_empty() {
                match String::from_utf8(raw) {
                    Ok(text) => {
                        self.characteristics.insert((target, name), text);
                    }
                    Err(err) => {
                        let bytes = err.into_bytes();
                        let lossy = String::from_utf8_lossy(&bytes).into_owned();
                        self.characteristics
                            .insert((target.clone(), name.clone()), lossy);
                        self.characteristic_bytes.insert((target, name), bytes);
                    }
                }
            }
        }
        self.dirty = true;
        self.mark_data_changed();
    }

    pub fn set_characteristic(
        &mut self,
        target: impl Into<String>,
        name: impl Into<String>,
        value: impl Into<String>,
    ) {
        let key = (target.into(), name.into());
        let is_temp = Self::is_temp_var_name(&key.0);
        let value = value.into();
        self.characteristic_bytes.remove(&key);
        if value.is_empty() {
            self.characteristics.remove(&key);
        } else {
            self.characteristics.insert(key, value);
        }
        if !is_temp {
            self.dirty = true;
        }
        self.mark_data_changed();
    }

    pub fn set_characteristic_bytes(
        &mut self,
        target: impl Into<String>,
        name: impl Into<String>,
        raw: Vec<u8>,
    ) {
        let key = (target.into(), name.into());
        let is_temp = Self::is_temp_var_name(&key.0);
        if raw.is_empty() {
            self.characteristics.remove(&key);
            self.characteristic_bytes.remove(&key);
        } else {
            match String::from_utf8(raw) {
                Ok(text) => {
                    self.characteristic_bytes.remove(&key);
                    self.characteristics.insert(key, text);
                }
                Err(err) => {
                    let bytes = err.into_bytes();
                    let lossy = String::from_utf8_lossy(&bytes).into_owned();
                    self.characteristics.insert(key.clone(), lossy);
                    self.characteristic_bytes.insert(key, bytes);
                }
            }
        }
        if !is_temp {
            self.dirty = true;
        }
        self.mark_data_changed();
    }

    pub fn remove_characteristic(&mut self, target: &str, name: &str) -> Option<String> {
        let key = (target.to_string(), name.to_string());
        self.characteristic_bytes.remove(&key);
        let removed = self.characteristics.remove(&key);
        if removed.is_some() {
            self.mark_dirty_if_user_var(target);
            self.mark_data_changed();
        }
        removed
    }

    #[must_use]
    pub fn ts_panel(&self) -> Option<&str> {
        self.characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL)
    }

    #[must_use]
    pub fn ts_var(&self) -> Option<&str> {
        self.characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR)
    }

    /// Legacy `_dta[iis]` panel variable characteristic (separate from `_dta[_TSpanel]`).
    #[must_use]
    pub fn iis_panel(&self) -> Option<&str> {
        self.characteristic(CHAR_TARGET_DTA, "iis")
    }

    /// Legacy `_dta[tis]` time variable characteristic (separate from `_dta[_TStvar]`).
    #[must_use]
    pub fn tis_var(&self) -> Option<&str> {
        self.characteristic(CHAR_TARGET_DTA, "tis")
    }

    /// Synchronize legacy `_dta[iis]` / `_dta[tis]` from current `_dta[_TSpanel]` /
    /// `_dta[_TStvar]` when `_TStvar` exists in the dataset and (if declared) `_TSpanel` also
    /// exists in the dataset (black-box Stata 19.5: time-only `tsset t` refreshes `_dta[tis]`
    /// after `rename`, panel+time `xtset id t` refreshes both `iis` and `tis`, whereas panel-only
    /// `xtset id` and failing queries with dropped variables do not rewrite `iis`/`tis`),
    /// preserving `c(changed)`.
    pub fn sync_legacy_iis_tis_from_ts(&mut self) {
        let Some(tvar) = self
            .characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR)
            .filter(|t| self.variable(t).is_some())
            .map(str::to_string)
        else {
            return;
        };
        let panel = match self.characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL) {
            Some(p) => {
                if self.variable(p).is_none() {
                    return;
                }
                Some(p.to_string())
            }
            None => None,
        };
        let need_iis = panel
            .as_deref()
            .is_some_and(|p| self.characteristic(CHAR_TARGET_DTA, "iis") != Some(p));
        let need_tis = self.characteristic(CHAR_TARGET_DTA, "tis") != Some(tvar.as_str());
        if !need_iis && !need_tis {
            return;
        }
        let was_dirty = self.dirty;
        if let Some(p) = panel
            && need_iis
        {
            self.set_characteristic(CHAR_TARGET_DTA, "iis", p);
        }
        if need_tis {
            self.set_characteristic(CHAR_TARGET_DTA, "tis", tvar);
        }
        self.dirty = was_dirty;
    }

    /// Synchronize legacy `_dta[iis]` / `_dta[tis]` declarations into `_dta[_TSpanel]` /
    /// `_dta[_TStvar]` (and optionally `_TSdelta` / `_TSitrvl`) before `xt*` panel commands run
    /// (black-box Stata 19.5: `xtdescribe`/`xtreg`/`xtlogit` populate `_TS*` from `iis`/`tis`
    /// when `_TSpanel` is absent; `xtsum` populates `_TSpanel`/`_TStvar`), preserving `c(changed)`.
    /// When `_TSpanel` is already set and `write_delta_itrvl` is true, keeps legacy `_dta[iis]`/
    /// `_dta[tis]` synced with `_TSpanel`/`_TStvar` (when both exist).
    /// Returns `true` when `_TS*` was populated from legacy `iis`/`tis`.
    pub fn sync_legacy_iis_tis_for_xt(&mut self, write_delta_itrvl: bool) -> bool {
        if self
            .characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL)
            .is_some()
        {
            if write_delta_itrvl {
                self.sync_legacy_iis_tis_from_ts();
            }
            return false;
        }
        let Some(iis) = self
            .characteristic(CHAR_TARGET_DTA, "iis")
            .map(str::to_string)
        else {
            return false;
        };
        if self.variable(&iis).is_none() {
            return false;
        }
        let tis = self
            .characteristic(CHAR_TARGET_DTA, "tis")
            .filter(|t| self.variable(t).is_some())
            .map(str::to_string);
        let was_dirty = self.dirty;
        self.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL, iis);
        let mut wrote_flags: u8 = 0;
        if let Some(t) = tis {
            self.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR, t);
            if write_delta_itrvl
                && self
                    .characteristic(CHAR_TARGET_DTA, crate::dataset::ts_ops::CHAR_TS_DELTA)
                    .is_none()
            {
                crate::dataset::ts_ops::set_ts_delta(self, 1.0);
                wrote_flags |= 1;
                if self.characteristic(CHAR_TARGET_DTA, "_TSitrvl").is_none() {
                    self.set_characteristic(CHAR_TARGET_DTA, "_TSitrvl", "1".to_string());
                    wrote_flags |= 2;
                }
            }
        }
        self.legacy_sync_wrote_delta = LegacySyncDeltaFlag(wrote_flags);
        self.dirty = was_dirty;
        true
    }

    /// Roll back `_TS*` characteristics populated by [`Self::sync_legacy_iis_tis_for_xt`] when
    /// the subsequent `xt*` command fails before using them, preserving pre-existing `_TSdelta`/
    /// `_TSitrvl` and `c(changed)`.
    pub fn rollback_synced_legacy_ts_chars(&mut self, prev_dirty: bool) {
        self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL);
        self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR);
        let flags = self.legacy_sync_wrote_delta.0;
        if (flags & 1) != 0 {
            self.remove_characteristic(CHAR_TARGET_DTA, crate::dataset::ts_ops::CHAR_TS_DELTA);
        }
        if (flags & 2) != 0 {
            self.remove_characteristic(CHAR_TARGET_DTA, "_TSitrvl");
        }
        self.legacy_sync_wrote_delta = LegacySyncDeltaFlag(0);
        self.dirty = prev_dirty;
    }

    /// Legacy `iis [varname] [, clear]`: touches `_dta[iis]` and clears `_TS*` panel/time
    /// declarations when changing the panel variable (matching black-box Stata 19.5: re-declaring
    /// the same `_dta[iis]` is a no-op that preserves `_TSdelta`/`_TS*`; setting a different or
    /// previously unset `_dta[iis]` clears `_TSpanel`/`_TStvar`/`_TSdelta`/`_TSitrvl`;
    /// `iis, clear` clears `iis` and `_TSpanel`), preserving `c(changed)`.
    pub fn set_iis_only(&mut self, panel_var: Option<String>) {
        let was_dirty = self.dirty;
        match panel_var {
            Some(v) => {
                let unchanged = self.characteristic(CHAR_TARGET_DTA, "iis") == Some(v.as_str());
                self.set_characteristic(CHAR_TARGET_DTA, "iis", v);
                if !unchanged {
                    self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL);
                    self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR);
                    self.remove_characteristic(CHAR_TARGET_DTA, "_TSdelta");
                    self.remove_characteristic(CHAR_TARGET_DTA, "_TSitrvl");
                }
            }
            None => {
                self.remove_characteristic(CHAR_TARGET_DTA, "iis");
                self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL);
            }
        }
        self.dirty = was_dirty;
    }

    /// Legacy `tis [varname] [, clear]`: touches `_dta[tis]` and clears `_TS*` panel/time
    /// declarations when changing the time variable (matching black-box Stata 19.5: re-declaring
    /// the same `_dta[tis]` is a no-op that preserves `_TSdelta`/`_TS*`; setting a different or
    /// previously unset `_dta[tis]` clears `_TSpanel`/`_TStvar`/`_TSdelta`/`_TSitrvl`;
    /// `tis, clear` clears `tis`, `_TSpanel`, and `_TSdelta`), preserving `c(changed)`.
    pub fn set_tis_only(&mut self, time_var: Option<String>) {
        let was_dirty = self.dirty;
        match time_var {
            Some(v) => {
                let unchanged = self.characteristic(CHAR_TARGET_DTA, "tis") == Some(v.as_str());
                self.set_characteristic(CHAR_TARGET_DTA, "tis", v);
                if !unchanged {
                    self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL);
                    self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR);
                    self.remove_characteristic(CHAR_TARGET_DTA, "_TSdelta");
                    self.remove_characteristic(CHAR_TARGET_DTA, "_TSitrvl");
                }
            }
            None => {
                self.remove_characteristic(CHAR_TARGET_DTA, "tis");
                self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL);
                self.remove_characteristic(CHAR_TARGET_DTA, "_TSdelta");
            }
        }
        self.dirty = was_dirty;
    }

    pub fn set_ts_panel(&mut self, panel_var: Option<String>) {
        // Black-box Stata 19.5: `xtset` / `tsset` preserve `c(changed)`.
        let was_dirty = self.dirty;
        match panel_var {
            Some(v) => {
                self.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL, v.clone());
                self.set_characteristic(CHAR_TARGET_DTA, "iis", v);
            }
            None => {
                self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL);
                self.remove_characteristic(CHAR_TARGET_DTA, "iis");
            }
        }
        self.dirty = was_dirty;
    }

    pub fn set_ts_var(&mut self, time_var: Option<String>) {
        // Black-box Stata 19.5: `xtset` / `tsset` preserve `c(changed)`.
        let was_dirty = self.dirty;
        match time_var {
            Some(v) => {
                self.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR, v.clone());
                self.set_characteristic(CHAR_TARGET_DTA, "tis", v);
                self.set_characteristic(CHAR_TARGET_DTA, "_TSitrvl", "1");
                self.set_characteristic(CHAR_TARGET_DTA, "_TSdelta", "+1.0000000000000X+000");
            }
            None => {
                self.remove_characteristic(CHAR_TARGET_DTA, CHAR_TS_VAR);
                self.remove_characteristic(CHAR_TARGET_DTA, "tis");
                self.remove_characteristic(CHAR_TARGET_DTA, "_TSitrvl");
                self.remove_characteristic(CHAR_TARGET_DTA, "_TSdelta");
            }
        }
        self.dirty = was_dirty;
    }

    #[must_use]
    pub fn sort_keys(&self) -> &[String] {
        &self.sort_keys
    }

    /// Invalidate any cached kernel-verified sort order and bump the physical row-order epoch.
    fn invalidate_verified_sort(&mut self) {
        self.row_order_epoch.bump();
        *self.verified_sort.0.get_mut() = None;
    }

    /// O(1) fail-closed check for whether this dataset's physical row order has been kernel-
    /// verified sorted in ascending Stata order for `key_indices` (allowing duplicate references
    /// to an already-seen leading key, since a repeated key is constant within equal leading-key
    /// groups).
    ///
    /// Never trusts unverified Stata-visible [`Self::sort_keys`]: checks `RowOrderEpoch` and every
    /// leading key's process-unique `ColEpoch` directly.
    #[must_use]
    pub(crate) fn is_verified_sorted_by_indices(&self, key_indices: &[usize]) -> bool {
        if key_indices.is_empty() {
            return true;
        }
        let guard = self.verified_sort.0.borrow();
        let Some(verified) = guard.as_ref() else {
            return false;
        };
        if verified.row_order_epoch != self.row_order_epoch.0 || verified.key_col_epochs.is_empty()
        {
            return false;
        }
        let mut pos = 0usize;
        for (i, &idx) in key_indices.iter().enumerate() {
            if key_indices[..i].contains(&idx) {
                continue;
            }
            let Some(&expected_epoch) = verified.key_col_epochs.get(pos) else {
                return false;
            };
            let Some(var) = self.variables.get(idx) else {
                return false;
            };
            // The order says something about the cells.
            var.data.note_read();
            if var.col_epoch.0 != expected_epoch {
                return false;
            }
            pos += 1;
        }
        true
    }

    /// Record that all `0..self.n_obs` rows have been kernel-verified in ascending Stata order by
    /// `key_indices` at the current `row_order_epoch` and per-column `col_epoch`s.
    pub(crate) fn record_verified_sort(&self, key_indices: &[usize]) {
        if key_indices.is_empty() {
            return;
        }
        let mut epochs = Vec::with_capacity(key_indices.len());
        for (i, &idx) in key_indices.iter().enumerate() {
            if key_indices[..i].contains(&idx) {
                continue;
            }
            let Some(var) = self.variables.get(idx) else {
                return;
            };
            epochs.push(var.col_epoch.0);
        }
        if epochs.is_empty() {
            return;
        }
        let mut guard = self.verified_sort.0.borrow_mut();
        if let Some(existing) = guard.as_ref()
            && existing.row_order_epoch == self.row_order_epoch.0
            && existing.key_col_epochs.starts_with(&epochs)
        {
            return;
        }
        *guard = Some(VerifiedSort {
            row_order_epoch: self.row_order_epoch.0,
            key_col_epochs: epochs,
        });
    }

    /// Declare the sort order. Metadata only: reordering rows is
    /// [`permute_rows`](Self::permute_rows), the structural change.
    pub fn set_sort_keys(&mut self, keys: Vec<String>) {
        if self.sort_keys != keys {
            self.sort_keys = keys;
            self.mark_data_changed();
        }
    }

    #[must_use]
    pub fn active_sample(&self) -> Option<&[bool]> {
        self.sample_reads.note_active();
        self.active_sample.as_ref().map(|mask| mask.as_slice())
    }

    /// [`Self::active_sample`] for an expression, which may not need it.
    pub(crate) fn live_sample(&self) -> LiveSample<'_> {
        LiveSample::of(self.active_sample_unnoted(), &self.sample_reads)
    }

    pub fn set_active_sample(&mut self, sample: Option<Vec<bool>>) -> Result<(), SessionError> {
        if let Some(ref mask) = sample
            && mask.len() != self.n_obs
        {
            return Err(SessionError::runtime(
                198,
                format!(
                    "e(sample) length {} does not match dataset n_obs {}",
                    mask.len(),
                    self.n_obs
                ),
            ));
        }
        self.active_sample = sample.map(Shared::from);
        self.sample_reads.active_is_replaced();
        self.mark_samples_changed();
        Ok(())
    }

    /// Take the active `e(sample)` mask without cloning, clearing it on the dataset and renewing
    /// the data epoch (identical side effects to `set_active_sample(None)`). The session does that to
    /// put it back after an error, which is not noted as a look at the rows.
    pub(crate) fn take_active_sample(&mut self) -> Option<Vec<bool>> {
        let taken = self.active_sample.take().map(Shared::into_inner);
        self.sample_reads.active_is_replaced();
        self.mark_samples_changed();
        taken
    }

    #[must_use]
    pub fn stored_samples(&self) -> &BTreeMap<String, Vec<bool>> {
        self.sample_reads.note_stored();
        &self.stored_samples
    }

    #[must_use]
    pub fn stored_sample(&self, name: &str) -> Option<&[bool]> {
        self.sample_reads.note_stored();
        self.stored_samples.get(name).map(Vec::as_slice)
    }

    /// Store a two-state `_est_<name>` mask (every row `0` or `1`).
    pub fn set_stored_sample(
        &mut self,
        name: impl Into<String>,
        mask: Vec<bool>,
    ) -> Result<(), SessionError> {
        if mask.len() != self.n_obs {
            return Err(SessionError::runtime(
                198,
                format!(
                    "stored sample mask length {} does not match dataset n_obs {}",
                    mask.len(),
                    self.n_obs
                ),
            ));
        }
        let name = name.into();
        self.sample_reads.note_stored();
        self.stored_sample_missing.remove(&name);
        self.stored_samples.insert(name, mask);
        self.mark_samples_changed();
        Ok(())
    }

    /// The missing (`.`) rows of a stored `_est_<name>` mask, if it has any.
    pub(crate) fn stored_sample_missing(&self, name: &str) -> Option<&[bool]> {
        self.sample_reads.note_stored();
        self.stored_sample_missing.get(name).map(Vec::as_slice)
    }

    /// Tri-state view of a stored `_est_<name>` mask: `Some(true)` (`1`), `Some(false)` (`0`), or
    /// `None` for a missing (`.`) row.
    #[must_use]
    pub fn stored_sample_tristate(&self, name: &str) -> Option<Vec<Option<bool>>> {
        self.sample_reads.note_stored();
        let in_sample = self.stored_samples.get(name)?;
        let missing = self.stored_sample_missing.get(name);
        Some(
            in_sample
                .iter()
                .enumerate()
                .map(|(row, &flag)| {
                    if missing.is_some_and(|m| m[row]) {
                        None
                    } else {
                        Some(flag)
                    }
                })
                .collect(),
        )
    }

    /// Store a tri-state `_est_<name>` mask (`None` = missing `.`).
    pub fn set_stored_sample_tristate(
        &mut self,
        name: impl Into<String>,
        mask: &[Option<bool>],
    ) -> Result<(), SessionError> {
        let name = name.into();
        let in_sample: Vec<bool> = mask.iter().map(|flag| *flag == Some(true)).collect();
        self.set_stored_sample(name.clone(), in_sample)?;
        if mask.iter().any(Option::is_none) {
            self.stored_sample_missing
                .insert(name, mask.iter().map(Option::is_none).collect());
        }
        Ok(())
    }

    /// Takes the stored samples away, for a data set made from this one.
    pub(crate) fn take_stored_samples(&mut self) -> StoredSamples {
        let samples = self.shared_stored_samples();
        self.clear_stored_samples();
        samples
    }

    /// The stored samples, for a data set made from this one.
    pub(crate) fn shared_stored_samples(&self) -> StoredSamples {
        self.sample_reads.note_stored();
        StoredSamples {
            in_sample: self.stored_samples.clone(),
            missing: self.stored_sample_missing.clone(),
        }
    }

    /// Takes `samples`, which have a mark for each row, in place of the present stored samples.
    pub(crate) fn set_stored_samples(
        &mut self,
        samples: StoredSamples,
    ) -> Result<(), SessionError> {
        let mut masks = samples.in_sample.values().chain(samples.missing.values());
        if let Some(mask) = masks.find(|mask| mask.len() != self.n_obs) {
            return Err(SessionError::runtime(
                198,
                format!(
                    "stored sample mask length {} does not match dataset n_obs {}",
                    mask.len(),
                    self.n_obs
                ),
            ));
        }
        self.sample_reads.note_stored();
        self.stored_samples = samples.in_sample;
        self.stored_sample_missing = samples.missing;
        self.mark_samples_changed();
        Ok(())
    }

    pub fn remove_stored_sample(&mut self, name: &str) -> Option<Vec<bool>> {
        self.sample_reads.note_stored();
        self.stored_sample_missing.remove(name);
        let removed = self.stored_samples.remove(name);
        if removed.is_some() {
            self.mark_samples_changed();
        }
        removed
    }

    pub fn clear_stored_samples(&mut self) {
        self.sample_reads.note_stored();
        if !self.stored_samples.is_empty() {
            self.mark_samples_changed();
        }
        self.stored_samples = Shared::default();
        self.stored_sample_missing = Shared::default();
    }

    /// Grow the dataset observation count (matching Stata `set obs N`), padding new rows with
    /// missing values (`"."` / `""`) and `false` in active and stored sample masks.
    /// Rejects shrinking with `_rc = 198` (matching Stata/SE 19.5).
    pub fn set_obs(&mut self, new_n: usize) -> Result<(), SessionError> {
        if new_n < self.n_obs {
            return Err(SessionError::runtime(
                198,
                format!("obs must be between {} and maxobs", self.n_obs),
            ));
        }
        let add = new_n - self.n_obs;
        if add == 0 {
            return Ok(());
        }
        for var in &mut self.variables {
            Arc::make_mut(&mut var.data).extend_missing(add);
            var.note_rows_changed();
        }
        if let Some(ref mut mask) = self.active_sample {
            mask.resize(new_n, false);
        }
        // New observations are outside every stored sample, and their physical `_est_<name>`
        // cells are missing (`.`), exactly like any other variable extended by `set obs`.
        let old_n = self.n_obs;
        let mut samples = StoredSamples {
            in_sample: std::mem::take(&mut self.stored_samples),
            missing: std::mem::take(&mut self.stored_sample_missing),
        };
        samples.add_rows(old_n, new_n);
        self.stored_samples = samples.in_sample;
        self.stored_sample_missing = samples.missing;
        // Black-box Stata 19.5: growing from 0 obs preserves all `sort_keys`; otherwise `set obs`
        // keeps the maximal leading prefix of `sort_keys` whose last existing value is `<=` the
        // appended missing value (`Finite(_)` or `.` for numeric; `""` for `str#`/`strL`).
        if old_n > 0 && !self.sort_keys.is_empty() {
            let last_row = old_n - 1;
            let keep_len = self
                .sort_keys
                .iter()
                .take_while(|name| {
                    let Some(var) = self.variable(name) else {
                        return false;
                    };
                    match var.data() {
                        ColumnData::Str(col) => col.row_len(last_row) == 0,
                        ColumnData::StrL(vals) => vals[last_row].as_bytes().is_empty(),
                        _ => matches!(
                            var.data().get_num(last_row),
                            Some(StataNum::Finite(_))
                                | Some(StataNum::Missing(crate::session::StataMissing::Dot))
                        ),
                    }
                })
                .count();
            self.sort_keys.truncate(keep_len);
        }
        self.n_obs = new_n;
        self.invalidate_verified_sort();
        self.dirty = true;
        self.mark_row_structure_changed();
        Ok(())
    }

    /// Canonical row-reordering operation (used by `sort` and related row permutations).
    ///
    /// `perm` must be a valid bijection over `0..self.n_obs` where new row `i` receives old row
    /// `perm[i]`. Updates every variable column, active `e(sample)`, and every stored `_est_*`
    /// sample mask atomically in place without clearing estimation state.
    ///
    /// Clears any previous `sort_keys` declaration so arbitrary permutations can never leave
    /// stale sort metadata behind; sorting commands establish new `sort_keys` explicitly after
    /// permuting.
    pub fn permute_rows(&mut self, perm: &[usize]) -> Result<(), SessionError> {
        if perm.len() != self.n_obs {
            return Err(SessionError::runtime(
                198,
                format!(
                    "row permutation length {} != n_obs {}",
                    perm.len(),
                    self.n_obs
                ),
            ));
        }
        let mut seen = vec![false; self.n_obs];
        for &src in perm {
            if src >= self.n_obs {
                return Err(SessionError::runtime(
                    198,
                    format!("row permutation index {src} out of range 0..{}", self.n_obs),
                ));
            }
            if seen[src] {
                return Err(SessionError::runtime(
                    198,
                    format!("row permutation contains duplicate index {src}"),
                ));
            }
            seen[src] = true;
        }

        self.permute_rows_unchecked(perm);
        Ok(())
    }

    /// Record an identity sort without touching any column buffers (preserves `c(changed)`
    /// because sorting never marks a dataset dirty in Stata, clears `sort_keys`, and bumps the
    /// structural epoch).
    pub fn mark_identity_sort(&mut self) {
        self.sort_keys.clear();
        self.mark_row_structure_changed();
    }

    /// Apply a caller-verified bijection `perm` (`perm.len() == self.n_obs`) across every column
    /// and sample mask, reusing one scratch buffer per storage type so gather loops run with full
    /// out-of-order ILP and zero per-column allocations or string clones.
    pub fn permute_rows_unchecked(&mut self, perm: &[usize]) {
        self.permute_rows_unchecked_with_threads(perm, 1);
    }

    /// Parallel-capable variant of [`Self::permute_rows_unchecked`] using at most `threads`
    /// workers. When `threads <= 1` or the cell count is below the parallel threshold, runs
    /// identically on the calling thread.
    pub fn permute_rows_unchecked_with_threads(&mut self, perm: &[usize], threads: usize) {
        debug_assert_eq!(perm.len(), self.n_obs);
        let n = self.n_obs;
        // For large datasets (`N >= L2_PERM_MIN_ROWS`) with at least two L2-eligible columns
        // (numeric or fixed-width string; `StrL` bypasses the schedule), precompute a 2-pass
        // blocked schedule once and share it across every column to eliminate per-column DRAM
        // cache-line & TLB thrashing (especially dramatic on 1T random permutations across wide
        // tables).
        let l2_eligible_cols = self
            .variables
            .iter()
            .filter(|var| !matches!(var.data.as_ref(), ColumnData::StrL(_)))
            .count();
        let l2_plan = if l2_eligible_cols >= 2 {
            sort_group::L2PermPlan::build(perm)
        } else {
            None
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ran_parallel = if threads > 1
            && crate::parallel::is_worth_threads(
                n.saturating_mul(self.variables.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            ) {
            use rayon::prelude::*;
            if self.variables.len() >= 2 {
                let plan_ref = l2_plan.as_ref();
                crate::parallel::try_run_in_pool(threads, || {
                    self.variables.par_iter_mut().for_each(|var| {
                        if let Some(plan) = plan_ref {
                            if let Some(col) = var.data.sole_owner_mut() {
                                match col {
                                    ColumnData::Byte(v) => {
                                        let mut tmp = Vec::new();
                                        v.permute_l2_in_place(plan, &mut tmp);
                                    }
                                    ColumnData::Int(v) => {
                                        let mut tmp = Vec::new();
                                        v.permute_l2_in_place(plan, &mut tmp);
                                    }
                                    ColumnData::Long(v) => {
                                        let mut tmp = Vec::new();
                                        v.permute_l2_in_place(plan, &mut tmp);
                                    }
                                    ColumnData::Float(v) => {
                                        let mut tmp = Vec::new();
                                        v.permute_l2_in_place(plan, &mut tmp);
                                    }
                                    ColumnData::Double(v) => {
                                        let mut tmp = Vec::new();
                                        v.permute_l2_in_place(plan, &mut tmp);
                                    }
                                    ColumnData::Str(col) => {
                                        col.permute_bijection_l2(plan, &mut Vec::new());
                                    }
                                    ColumnData::StrL(v) => {
                                        let mut visited = vec![0u64; n.div_ceil(64)];
                                        types::permute_slice_swap_in_place(v, perm, &mut visited);
                                    }
                                }
                            } else {
                                var.data = Arc::new(var.data.permuted_copy_l2(plan, perm)).into();
                            }
                        } else if let Some(col) = var.data.sole_owner_mut() {
                            match col {
                                ColumnData::Byte(v) => {
                                    let next: Vec<PackedByte> =
                                        perm.iter().map(|&idx| v[idx]).collect();
                                    v.replace_bijection(next);
                                }
                                ColumnData::Int(v) => {
                                    let next: Vec<PackedInt> =
                                        perm.iter().map(|&idx| v[idx]).collect();
                                    v.replace_bijection(next);
                                }
                                ColumnData::Long(v) => {
                                    let next: Vec<PackedLong> =
                                        perm.iter().map(|&idx| v[idx]).collect();
                                    v.replace_bijection(next);
                                }
                                ColumnData::Float(v) => {
                                    let next: Vec<PackedFloat> =
                                        perm.iter().map(|&idx| v[idx]).collect();
                                    v.replace_bijection(next);
                                }
                                ColumnData::Double(v) => {
                                    let next: Vec<PackedDouble> =
                                        perm.iter().map(|&idx| v[idx]).collect();
                                    v.replace_bijection(next);
                                }
                                ColumnData::Str(col) => {
                                    col.permute_bijection(perm, &mut Vec::new());
                                }
                                ColumnData::StrL(v) => {
                                    let mut visited = vec![0u64; n.div_ceil(64)];
                                    types::permute_slice_swap_in_place(v, perm, &mut visited);
                                }
                            }
                        } else {
                            var.data = Arc::new(var.data.permuted_copy(perm)).into();
                        }
                    });
                })
                .is_some()
            } else if n >= crate::parallel::PARALLEL_SUMMARY_ROW_THRESHOLD
                && let Some(var) = self.variables.first_mut()
            {
                crate::parallel::try_run_in_pool(threads, || {
                    if let Some(col) = var.data.sole_owner_mut() {
                        match col {
                            ColumnData::Byte(v) => {
                                let next: Vec<PackedByte> =
                                    perm.par_iter().map(|&idx| v[idx]).collect();
                                v.replace_bijection(next);
                            }
                            ColumnData::Int(v) => {
                                let next: Vec<PackedInt> =
                                    perm.par_iter().map(|&idx| v[idx]).collect();
                                v.replace_bijection(next);
                            }
                            ColumnData::Long(v) => {
                                let next: Vec<PackedLong> =
                                    perm.par_iter().map(|&idx| v[idx]).collect();
                                v.replace_bijection(next);
                            }
                            ColumnData::Float(v) => {
                                let next: Vec<PackedFloat> =
                                    perm.par_iter().map(|&idx| v[idx]).collect();
                                v.replace_bijection(next);
                            }
                            ColumnData::Double(v) => {
                                let next: Vec<PackedDouble> =
                                    perm.par_iter().map(|&idx| v[idx]).collect();
                                v.replace_bijection(next);
                            }
                            ColumnData::Str(col) => {
                                col.permute_bijection(perm, &mut Vec::new());
                            }
                            ColumnData::StrL(v) => {
                                let mut visited = vec![0u64; n.div_ceil(64)];
                                types::permute_slice_swap_in_place(v, perm, &mut visited);
                            }
                        }
                    } else {
                        var.data = Arc::new(var.data.permuted_copy(perm)).into();
                    }
                })
                .is_some()
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(target_arch = "wasm32")]
        let (ran_parallel, _) = (false, threads);

        let mut s_bool: Vec<bool> = Vec::new();
        if !ran_parallel {
            let mut s_byte: Vec<PackedByte> = Vec::new();
            let mut s_int: Vec<PackedInt> = Vec::new();
            let mut s_long: Vec<PackedLong> = Vec::new();
            let mut s_float: Vec<PackedFloat> = Vec::new();
            let mut s_double: Vec<PackedDouble> = Vec::new();
            let mut s_text: Vec<u8> = Vec::new();
            let mut visited: Vec<u64> = Vec::new();

            for var in &mut self.variables {
                if let Some(plan) = l2_plan.as_ref() {
                    if let Some(col) = var.data.sole_owner_mut() {
                        match col {
                            ColumnData::Byte(v) => v.permute_l2_in_place(plan, &mut s_byte),
                            ColumnData::Int(v) => v.permute_l2_in_place(plan, &mut s_int),
                            ColumnData::Long(v) => v.permute_l2_in_place(plan, &mut s_long),
                            ColumnData::Float(v) => v.permute_l2_in_place(plan, &mut s_float),
                            ColumnData::Double(v) => v.permute_l2_in_place(plan, &mut s_double),
                            ColumnData::Str(col) => col.permute_bijection_l2(plan, &mut s_text),
                            ColumnData::StrL(v) => {
                                visited.resize(n.div_ceil(64), 0);
                                types::permute_slice_swap_in_place(v, perm, &mut visited);
                            }
                        }
                    } else {
                        var.data = Arc::new(var.data.permuted_copy_l2(plan, perm)).into();
                    }
                } else if let Some(col) = var.data.sole_owner_mut() {
                    match col {
                        ColumnData::Byte(v) => v.gather_bijection_reuse(perm, &mut s_byte),
                        ColumnData::Int(v) => v.gather_bijection_reuse(perm, &mut s_int),
                        ColumnData::Long(v) => v.gather_bijection_reuse(perm, &mut s_long),
                        ColumnData::Float(v) => v.gather_bijection_reuse(perm, &mut s_float),
                        ColumnData::Double(v) => v.gather_bijection_reuse(perm, &mut s_double),
                        ColumnData::Str(col) => col.permute_bijection(perm, &mut s_text),
                        ColumnData::StrL(v) => {
                            visited.resize(n.div_ceil(64), 0);
                            types::permute_slice_swap_in_place(v, perm, &mut visited);
                        }
                    }
                } else {
                    var.data = Arc::new(var.data.permuted_copy(perm)).into();
                }
            }
        }
        for var in &mut self.variables {
            var.note_rows_changed();
        }
        if let Some(ref mut mask) = self.active_sample {
            gather_copy_reuse(mask, perm, &mut s_bool);
        }
        for mask in self.stored_samples.values_mut() {
            gather_copy_reuse(mask, perm, &mut s_bool);
        }
        for mask in self.stored_sample_missing.values_mut() {
            gather_copy_reuse(mask, perm, &mut s_bool);
        }
        self.sort_keys.clear();
        self.invalidate_verified_sort();
        // Black-box Stata 19.5: `sort`/`gsort`/`bysort`/`tsset`/`xtset` keep `c(changed) == 0`
        // even when rows are physically reordered, so permuting rows does not mark the dataset
        // dirty.
        // Structural even for the identity permutation: `sort` always restructures.
        self.mark_row_structure_changed();
    }

    /// Compute the stable ascending Stata sort permutation for `key_indices` over `start..end_excl`.
    ///
    /// Returns `None` when `start..end_excl` is already in non-decreasing Stata order (so the
    /// caller can call [`Self::mark_identity_sort`] with zero allocations or column moves), or
    /// `Some(perm)` of length `self.n_obs` ready for [`Self::permute_rows_unchecked`].
    #[must_use]
    pub fn sort_order_for_keys(
        &self,
        key_indices: &[usize],
        start: usize,
        end_excl: usize,
    ) -> Option<Vec<usize>> {
        self.sort_order_for_keys_with_threads(key_indices, start, end_excl, 1)
    }

    /// Parallel-capable variant of [`Self::sort_order_for_keys`] using at most `threads` workers.
    ///
    /// Checks kernel-verified sort state in `O(1)` before scanning, and otherwise uses parallel
    /// partitioned MSD/LSD radix sort with packed multi-key integer tuples and `u64` string prefix
    /// packing, preserving exact bit-for-bit stable tie-breaking identical to `threads == 1`.
    #[must_use]
    pub fn sort_order_for_keys_with_threads(
        &self,
        key_indices: &[usize],
        start: usize,
        end_excl: usize,
        threads: usize,
    ) -> Option<Vec<usize>> {
        self.sort_order_noting_changes(key_indices, start..end_excl, threads, None)
    }

    /// The order in which Stata's `sort` puts `rows`: [`Self::sort_order_for_keys_with_threads`]
    /// and then [`Self::place_ties`].
    pub(crate) fn sort_order_with_ties(
        &self,
        key_indices: &[usize],
        rows: std::ops::Range<usize>,
        stream: &mut SortStream,
        threads: usize,
    ) -> Option<Vec<usize>> {
        let mut changes = Vec::new();
        let noted = Some(&mut changes);
        let mut order =
            self.sort_order_noting_changes(key_indices, rows.clone(), threads, noted)?;
        let changes = Some(changes).filter(|changes| !changes.is_empty());
        self.place_ties_knowing(&mut order, key_indices, rows, changes, stream, threads);
        Some(order)
    }

    /// [`Self::sort_order_for_keys_with_threads`]. What it learns about equal rows on the way goes
    /// into `changes`, see [`sort_group::sort_order_for_keys_impl`].
    fn sort_order_noting_changes(
        &self,
        key_indices: &[usize],
        rows: std::ops::Range<usize>,
        threads: usize,
        changes: Option<&mut Vec<u16>>,
    ) -> Option<Vec<usize>> {
        let (start, end_excl) = (rows.start, rows.end);
        let n_sort = end_excl.saturating_sub(start);
        if n_sort <= 1 || key_indices.is_empty() {
            return None;
        }
        // O(1) fail-closed identity fast path: if the full dataset has been kernel-verified
        // sorted by a prefix covering `key_indices` at the current physical row-order and column
        // epochs, then any range `start..end_excl` is also already sorted.
        if self.is_verified_sorted_by_indices(key_indices) {
            return None;
        }
        let perm = sort_group::sort_order_for_keys_impl(
            &self.variables,
            self.n_obs,
            key_indices,
            rows,
            threads,
            changes,
        );
        if perm.is_none() && start == 0 && end_excl == self.n_obs {
            self.record_verified_sort(key_indices);
        }
        perm
    }

    /// Whether the rows are in ascending order by the variables `key_indices`.
    pub(crate) fn rows_in_order(&self, key_indices: &[usize], threads: usize) -> bool {
        if self.is_verified_sorted_by_indices(key_indices) {
            return true;
        }
        let keys: Vec<&ColumnData> = key_indices
            .iter()
            .map(|&i| self.variables[i].data())
            .collect();
        let in_order = sort_group::rows_in_order(&keys, self.n_obs, threads);
        if in_order {
            self.record_verified_sort(key_indices);
        }
        in_order
    }

    /// Puts rows with equal keys in the order in which Stata's `sort` leaves them. `order` is
    /// what [`Self::sort_order_for_keys_with_threads`] gives for `rows`.
    pub(crate) fn place_ties(
        &self,
        order: &mut [usize],
        key_indices: &[usize],
        rows: std::ops::Range<usize>,
        stream: &mut SortStream,
        threads: usize,
    ) {
        self.place_ties_knowing(order, key_indices, rows, None, stream, threads);
    }

    fn place_ties_knowing(
        &self,
        order: &mut [usize],
        key_indices: &[usize],
        rows: std::ops::Range<usize>,
        changes: Option<Vec<u16>>,
        stream: &mut SortStream,
        threads: usize,
    ) {
        let keys: Vec<&ColumnData> = key_indices
            .iter()
            .map(|&i| self.variables[i].data())
            .collect();
        let first = rows.start;
        tie_order::place_ties(&mut order[rows], first, &keys, changes, stream, threads);
    }

    /// Puts rows that are equal in all keys in the order that they have in Stata at the end of a
    /// `sortpreserve` program. `order` holds all rows, sorted by the keys.
    pub(crate) fn place_added_rows(
        &self,
        order: &mut [usize],
        key_indices: &[usize],
        stream: &mut SortStream,
    ) {
        let keys = key_indices.iter().map(|&i| self.variables[i].data());
        tie_order::place_added_rows(order, &keys.collect::<Vec<_>>(), stream);
    }

    /// Group `rows` by equal values across `col_indices`, returning compact CSR [`RowGroups`] in
    /// ascending Stata sort order while preserving the exact relative order of `rows` inside each
    /// group.
    ///
    /// Uses an O(N) pre-sortedness fast path when `rows` is already ordered by `col_indices`, and
    /// flat CSR hash grouping (`O(N + G log G)`, zero per-group heap allocations) or parallel sort
    /// + parallel boundary extraction otherwise.
    #[must_use]
    pub fn group_rows_sorted(&self, col_indices: &[usize], rows: &[usize]) -> RowGroups {
        self.group_rows_sorted_with_threads(col_indices, rows, 1)
    }

    /// Parallel-capable variant of [`Self::group_rows_sorted`] using at most `threads` workers.
    ///
    /// Produces the exact bit-for-bit identical groups and intra-group row order as `threads == 1`.
    #[must_use]
    pub fn group_rows_sorted_with_threads(
        &self,
        col_indices: &[usize],
        rows: &[usize],
        threads: usize,
    ) -> RowGroups {
        Self::group_variables_rows_sorted_with_threads(&self.variables, col_indices, rows, threads)
    }

    /// Group all `0..self.n_obs` rows by equal values across `col_indices` without allocating a
    /// temporary `(0..n_obs)` index vector.
    #[must_use]
    pub fn group_all_rows_sorted_with_threads(
        &self,
        col_indices: &[usize],
        threads: usize,
    ) -> RowGroups {
        let groups = Self::group_variables_all_rows_sorted_with_threads(
            &self.variables,
            self.n_obs,
            col_indices,
            threads,
        );
        if groups.is_identity() && !col_indices.is_empty() && self.n_obs > 1 {
            self.record_verified_sort(col_indices);
        }
        groups
    }

    /// Slice-level entry point for [`Self::group_rows_sorted_with_threads`] over `Sync`
    /// `&[StataVariable]` slices (enabling concurrent grouping of two datasets via `rayon::join`).
    #[must_use]
    pub fn group_variables_rows_sorted_with_threads(
        vars: &[StataVariable],
        col_indices: &[usize],
        rows: &[usize],
        threads: usize,
    ) -> RowGroups {
        group_variables_source_sorted_with_threads(
            vars,
            col_indices,
            RowSource::Slice(rows),
            threads,
        )
    }

    /// Slice-level entry point for [`Self::group_all_rows_sorted_with_threads`] over `Sync`
    /// `&[StataVariable]` slices without allocating an input row-index vector.
    #[must_use]
    pub fn group_variables_all_rows_sorted_with_threads(
        vars: &[StataVariable],
        n_obs: usize,
        col_indices: &[usize],
        threads: usize,
    ) -> RowGroups {
        group_variables_source_sorted_with_threads(
            vars,
            col_indices,
            RowSource::All(n_obs),
            threads,
        )
    }

    /// Canonical row-filtering operation (used by `keep` and `drop`).
    ///
    /// `keep` must have length `self.n_obs`. Retains observations where `keep[i] == true` across
    /// every variable column, active `e(sample)`, and every stored `_est_*` sample mask atomically
    /// in place without clearing estimation state.
    pub fn retain_rows(&mut self, keep: &[bool]) -> Result<(), SessionError> {
        self.retain_rows_with_threads(keep, 1)
    }

    /// Parallel-capable CoW variant of [`Self::retain_rows`] using at most `threads` workers.
    ///
    /// Builds a single branchless `kept_indices` array once from `keep` and compacts uniquely
    /// owned columns in place while building fused filtered copies
    /// (`ColumnData::retained_copy_by_indices`) for CoW-shared `Arc<ColumnData>` columns without
    /// deep-cloning the full pre-filter column first.
    pub fn retain_rows_with_threads(
        &mut self,
        keep: &[bool],
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) -> Result<(), SessionError> {
        if keep.len() != self.n_obs {
            return Err(SessionError::runtime(
                198,
                format!(
                    "row retention mask length {} != n_obs {}",
                    keep.len(),
                    self.n_obs
                ),
            ));
        }
        let n = self.n_obs;
        if n == 0 {
            self.mark_row_structure_changed();
            return Ok(());
        }
        if n <= u32::MAX as usize {
            // Count kept rows first (AVX2 byte-sum, ~0.08 ms for 1M bools) so all-kept / none-
            // kept fast paths avoid any allocation and `kept_indices` allocates exact capacity
            // with zero zero-fill page faults.
            let kept_count: usize = keep.iter().map(|&b| usize::from(b)).sum();
            if kept_count == n {
                // Every row survives (`0 observations deleted`): black-box Stata 19.5 preserves
                // `c(changed)` when no observations are deleted.
                self.mark_row_structure_changed();
                return Ok(());
            }
            if kept_count == 0 {
                self.former_row = FormerRow::of(self, 0);
                for var in &mut self.variables {
                    let ty = var.storage_type();
                    var.data = Arc::new(ColumnData::empty_of_type(ty, 0)).into();
                    var.note_rows_changed();
                }
                if let Some(ref mut mask) = self.active_sample {
                    mask.clear();
                }
                for mask in self.stored_samples.values_mut() {
                    mask.clear();
                }
                for mask in self.stored_sample_missing.values_mut() {
                    mask.clear();
                }
                self.n_obs = 0;
                self.dirty = true;
                self.mark_row_structure_changed();
                return Ok(());
            }

            // Branchless L1-chunked compaction of kept row indices (zero branch mispredictions
            // and exact `kept_count * 4` byte allocation).
            let mut kept_indices = Vec::with_capacity(kept_count);
            let mut chunk_buf = [0u32; 256];
            for (chunk_idx, chunk) in keep.chunks(256).enumerate() {
                let base = (chunk_idx * 256) as u32;
                let mut w = 0usize;
                for (j, &k) in chunk.iter().enumerate() {
                    chunk_buf[w] = base + j as u32;
                    w += usize::from(k);
                }
                kept_indices.extend_from_slice(&chunk_buf[..w]);
            }
            debug_assert_eq!(kept_indices.len(), kept_count);
            self.retain_indices(&kept_indices, threads);
            return Ok(());
        }

        // Fallback for hypothetical `n_obs > u32::MAX`.
        for var in &mut self.variables {
            if let Some(col) = var.data.sole_owner_mut() {
                col.retain_by_mask(keep);
            } else {
                var.data = Arc::new(var.data.retained_copy_by_mask(keep)).into();
            }
            var.note_rows_changed();
        }
        if let Some(ref mut mask) = self.active_sample {
            retain_bool_vec(mask, keep);
        }
        for mask in self.stored_samples.values_mut() {
            retain_bool_vec(mask, keep);
        }
        for mask in self.stored_sample_missing.values_mut() {
            retain_bool_vec(mask, keep);
        }
        self.n_obs = keep.iter().filter(|&&b| b).count();
        self.dirty = true;
        self.mark_row_structure_changed();
        Ok(())
    }

    /// [`Self::retain_rows`] for a short list of rows in ascending order, at least one and not all
    /// of them.
    pub(crate) fn retain_few_rows(&mut self, rows: &[usize]) -> Result<(), SessionError> {
        debug_assert!(!rows.is_empty() && rows.len() < self.n_obs && rows.is_sorted());
        if u32::try_from(self.n_obs).is_err() {
            let mut keep = vec![false; self.n_obs];
            rows.iter().for_each(|&row| keep[row] = true);
            return self.retain_rows(&keep);
        }
        let kept: Vec<u32> = rows.iter().map(|&row| row as u32).collect();
        self.retain_indices(&kept, 1);
        Ok(())
    }

    /// Keeps the rows `kept_indices` of every variable and sample, some but not all.
    fn retain_indices(
        &mut self,
        kept_indices: &[u32],
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) {
        let retain_var = |var: &mut StataVariable| {
            if let Some(col) = var.data.sole_owner_mut() {
                col.retain_by_indices_in_place(kept_indices);
            } else {
                var.data = Arc::new(var.data.retained_copy_by_indices(kept_indices)).into();
            }
            var.note_rows_changed();
        };

        #[cfg(not(target_arch = "wasm32"))]
        let ran_parallel = if threads > 1
            && self.variables.len() >= 2
            && crate::parallel::is_worth_threads(
                self.n_obs.saturating_mul(self.variables.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            ) {
            use rayon::prelude::*;
            let vars_mut = self.variables.as_mut_slice();
            crate::parallel::try_run_in_pool(threads, || {
                vars_mut.par_iter_mut().for_each(retain_var);
            })
            .is_some()
        } else {
            false
        };
        #[cfg(target_arch = "wasm32")]
        let ran_parallel = false;

        if !ran_parallel {
            for var in &mut self.variables {
                retain_var(var);
            }
        }
        if let Some(ref mut mask) = self.active_sample {
            retain_bool_vec_by_indices(mask, kept_indices);
        }
        for mask in self.stored_samples.values_mut() {
            retain_bool_vec_by_indices(mask, kept_indices);
        }
        for mask in self.stored_sample_missing.values_mut() {
            retain_bool_vec_by_indices(mask, kept_indices);
        }
        self.n_obs = kept_indices.len();
        self.dirty = true;
        // Structural even when every row is kept: `drop`/`keep` always restructure.
        self.mark_row_structure_changed();
    }
}

impl StataDataset {
    /// Build a new dataset holding `rows` of `self` (in the given order, duplicates allowed)
    /// with every piece of metadata (labels, formats, value labels, characteristics, dataset
    /// label) and every estimation-sample mask (active and tri-state stored) carried along.
    /// The result declares no sort order; callers that know the rows stay sorted restore it.
    pub fn select_rows(&self, rows: &[usize]) -> Result<Self, SessionError> {
        self.select_rows_with_threads(rows, 1)
    }

    /// Parallel-capable variant of [`Self::select_rows`] gathering directly from `&[usize]`
    /// without `Vec<Option<usize>>` indirection.
    pub fn select_rows_with_threads(
        &self,
        rows: &[usize],
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) -> Result<Self, SessionError> {
        self.check_rows(rows)?;
        let gather_var =
            |var: &StataVariable| var.with_data(Arc::new(var.data.gather_rows(rows)).into());
        let vars_slice = self.variables.as_slice();
        #[cfg(not(target_arch = "wasm32"))]
        let variables: Vec<StataVariable> = if threads > 1
            && vars_slice.len() >= 2
            && crate::parallel::is_worth_threads(
                rows.len().saturating_mul(vars_slice.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            ) {
            use rayon::prelude::*;
            crate::parallel::try_run_in_pool(threads, || {
                vars_slice.par_iter().map(gather_var).collect()
            })
            .unwrap_or_else(|| vars_slice.iter().map(gather_var).collect())
        } else {
            vars_slice.iter().map(gather_var).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let variables: Vec<StataVariable> = vars_slice.iter().map(gather_var).collect();
        self.with_selected(variables, rows)
    }

    /// [`Self::select_rows`] for data that are read once in part and then dropped, such as one
    /// sample of a `bootstrap`: a column is copied when something first reads it. Until then the
    /// result keeps the columns of `self` in memory.
    pub(crate) fn select_rows_when_read(&self, rows: Vec<usize>) -> Result<Self, SessionError> {
        self.check_rows(&rows)?;
        let rows: Arc<[usize]> = rows.into();
        let variables = self.variables.iter();
        let variables = variables
            .map(|var| var.with_data(ColumnCell::rows_of(&var.data, &rows)))
            .collect();
        self.with_selected(variables, &rows)
    }

    fn check_rows(&self, rows: &[usize]) -> Result<(), SessionError> {
        match rows.iter().find(|&&row| row >= self.n_obs) {
            Some(bad) => Err(SessionError::runtime(
                198,
                format!("row index {bad} out of range 0..{}", self.n_obs),
            )),
            None => Ok(()),
        }
    }

    /// The variables that did not wait, or no longer wait, for their first reader.
    #[cfg(test)]
    pub(crate) fn names_of_copied_columns(&self) -> Vec<&str> {
        let copied = self.variables.iter().filter(|var| var.data.is_copied());
        copied.map(|var| var.name.as_str()).collect()
    }

    /// The dataset of [`Self::select_rows`], given its variables.
    fn with_selected(
        &self,
        variables: Vec<StataVariable>,
        rows: &[usize],
    ) -> Result<Self, SessionError> {
        let mut out = Self {
            dataset_label: self.dataset_label.clone(),
            dataset_label_bytes: self.dataset_label_bytes.clone(),
            n_obs: rows.len(),
            variables,
            name_index: self.name_index.clone(),
            value_labels: self.value_labels.clone(),
            value_label_bytes: self.value_label_bytes.clone(),
            characteristics: self.characteristics.clone(),
            characteristic_bytes: self.characteristic_bytes.clone(),
            sort_keys: Vec::new(),
            active_sample: self
                .active_sample
                .as_ref()
                .map(|mask| Shared::from(rows.iter().map(|&row| mask[row]).collect::<Vec<_>>())),
            latest_temporary: self.latest_temporary,
            stored_samples: Shared::default(),
            stored_sample_missing: Shared::default(),
            dirty: true,
            epochs: EpochStamp::default(),
            row_order_epoch: RowOrderEpoch::default(),
            verified_sort: VerifiedSortCache::default(),
            prepared_columns: PreparedColumns::default(),
            lagged_columns: ts_ops::LaggedColumns::default(),
            source_path: self.source_path.clone(),
            file_date: self.file_date.clone(),
            legacy_sync_wrote_delta: LegacySyncDeltaFlag::default(),
            former_row: FormerRow::default(),
            sample_reads: SampleReads::default(),
            samples_changed: reads::SamplesChanged::default(),
        };
        self.pick_stored_samples(&mut out, |mask| rows.iter().map(|&row| mask[row]).collect());
        Ok(out)
    }

    /// Gives `out` the stored samples of `self`, of which `pick` takes the rows of `out`. Its cost
    /// is that of `pick` alone: `by` selects the rows of each group on its own.
    fn pick_stored_samples(&self, out: &mut Self, pick: impl Fn(&[bool]) -> Vec<bool>) {
        for (name, mask) in self.stored_samples.iter() {
            out.stored_samples.insert(name.clone(), pick(mask));
            let missing = self.stored_sample_missing.get(name);
            if let Some(missing) = missing.map(|mask| pick(mask))
                && missing.contains(&true)
            {
                out.stored_sample_missing.insert(name.clone(), missing);
            }
        }
    }

    /// Parallel-capable specialization of [`Self::select_rows_with_threads`] for `expand`: builds
    /// `[0..self.n_obs, extra_rows...]` using a fast `memcpy` prefix for original observations and
    /// gathering only `extra_rows` across columns in parallel.
    pub(crate) fn expand_rows_with_threads(
        &self,
        extra_rows: &[usize],
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) -> Result<Self, SessionError> {
        let total = self.check_extra_rows(extra_rows)?;
        let expand_var = |var: &StataVariable| {
            var.with_data(Arc::new(var.data.gather_with_identity_prefix(extra_rows)).into())
        };
        let vars_slice = self.variables.as_slice();
        #[cfg(not(target_arch = "wasm32"))]
        let variables: Vec<StataVariable> = if threads > 1
            && vars_slice.len() >= 2
            && crate::parallel::is_worth_threads(
                total.saturating_mul(vars_slice.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            ) {
            use rayon::prelude::*;
            crate::parallel::try_run_in_pool(threads, || {
                vars_slice.par_iter().map(expand_var).collect()
            })
            .unwrap_or_else(|| vars_slice.iter().map(expand_var).collect())
        } else {
            vars_slice.iter().map(expand_var).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let variables: Vec<StataVariable> = vars_slice.iter().map(expand_var).collect();

        let active_sample = self.active_sample.as_ref().map(|mask| {
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(mask);
            out.extend(extra_rows.iter().map(|&row| mask[row]));
            Shared::from(out)
        });
        let mut out = Self {
            dataset_label: self.dataset_label.clone(),
            dataset_label_bytes: self.dataset_label_bytes.clone(),
            n_obs: total,
            variables,
            name_index: self.name_index.clone(),
            value_labels: self.value_labels.clone(),
            value_label_bytes: self.value_label_bytes.clone(),
            characteristics: self.characteristics.clone(),
            characteristic_bytes: self.characteristic_bytes.clone(),
            sort_keys: Vec::new(),
            active_sample,
            latest_temporary: self.latest_temporary,
            stored_samples: Shared::default(),
            stored_sample_missing: Shared::default(),
            dirty: true,
            epochs: EpochStamp::default(),
            row_order_epoch: RowOrderEpoch::default(),
            verified_sort: VerifiedSortCache::default(),
            prepared_columns: PreparedColumns::default(),
            lagged_columns: ts_ops::LaggedColumns::default(),
            source_path: self.source_path.clone(),
            file_date: self.file_date.clone(),
            legacy_sync_wrote_delta: LegacySyncDeltaFlag::default(),
            former_row: FormerRow::default(),
            sample_reads: SampleReads::default(),
            samples_changed: reads::SamplesChanged::default(),
        };
        self.pick_stored_samples(&mut out, |mask| {
            let mut picked = Vec::with_capacity(total);
            picked.extend_from_slice(mask);
            picked.extend(extra_rows.iter().map(|&row| mask[row]));
            picked
        });
        Ok(out)
    }

    /// The number of rows with `extra_rows` added, or the reason why they cannot be added.
    fn check_extra_rows(&self, extra_rows: &[usize]) -> Result<usize, SessionError> {
        if let Some(&bad) = extra_rows.iter().find(|&&row| row >= self.n_obs) {
            return Err(SessionError::runtime(
                198,
                format!("row index {bad} out of range 0..{}", self.n_obs),
            ));
        }
        let total = self
            .n_obs
            .checked_add(extra_rows.len())
            .ok_or_else(|| SessionError::runtime(198, "expanded observation count overflow"))?;
        // Preflight fixed-string and Arena byte capacities BEFORE allocating output columns.
        for var in &self.variables {
            if let ColumnData::Str(col) = var.data.as_ref() {
                if col.width() <= FIXED_STR_INLINE_MAX_WIDTH {
                    total.checked_mul(usize::from(col.width())).ok_or_else(|| {
                        SessionError::runtime(198, "expanded string buffer size overflow")
                    })?;
                } else {
                    let extra_bytes =
                        col.arena_extra_bytes_for_rows(extra_rows).ok_or_else(|| {
                            SessionError::runtime(198, "expanded string arena size overflow")
                        })?;
                    let expanded_bytes =
                        col.live_byte_len()
                            .checked_add(extra_bytes)
                            .ok_or_else(|| {
                                SessionError::runtime(198, "expanded string arena size overflow")
                            })?;
                    if (expanded_bytes as u64) > types::ARENA_OFFSET_MASK {
                        return Err(SessionError::runtime(
                            198,
                            "expanded string arena exceeds 48-bit offset limit",
                        ));
                    }
                }
            }
        }
        Ok(total)
    }

    /// Append a copy of each of `extra_rows` at the end of the data, as `expand` does. A few copies
    /// go behind the cells that are there. Many are gathered into new columns: then the time for the
    /// old cells hardly counts, and no copy is made twice.
    pub(crate) fn append_copies_with_threads(
        &mut self,
        extra_rows: &[usize],
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) -> Result<(), SessionError> {
        if extra_rows.len() > self.n_obs / 8 {
            *self = self.expand_rows_with_threads(extra_rows, threads)?;
            return Ok(());
        }
        let total = self.check_extra_rows(extra_rows)?;
        let append = |var: &mut StataVariable| {
            if let Some(cells) = var.data.sole_owner_mut() {
                let copies = cells.gather_rows(extra_rows);
                extend_cast_column_into(cells, &copies).expect("the copies have the same type");
            } else {
                var.data = Arc::new(var.data.gather_with_identity_prefix(extra_rows)).into();
            }
            var.bump_epoch();
        };
        let variables = self.variables.as_mut_slice();
        #[cfg(not(target_arch = "wasm32"))]
        let ran_parallel = threads > 1
            && variables.len() >= 2
            && crate::parallel::is_worth_threads(
                total.saturating_mul(variables.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            )
            && {
                use rayon::prelude::*;
                let append_all = || variables.par_iter_mut().for_each(append);
                crate::parallel::try_run_in_pool(threads, append_all).is_some()
            };
        #[cfg(target_arch = "wasm32")]
        let ran_parallel = false;
        if !ran_parallel {
            variables.iter_mut().for_each(append);
        }
        let samples = self.stored_samples.values_mut();
        let samples = samples.chain(self.stored_sample_missing.values_mut());
        for mask in samples.chain(self.active_sample.as_deref_mut()) {
            for &row in extra_rows {
                mask.push(mask[row]);
            }
        }
        self.n_obs = total;
        self.sort_keys.clear();
        self.invalidate_verified_sort();
        self.legacy_sync_wrote_delta = LegacySyncDeltaFlag::default();
        self.dirty = true;
        self.mark_structure_changed();
        Ok(())
    }

    /// Parallel-capable CoW in-place specialization for uniform `expand k` over all rows
    /// (`0..self.n_obs`): extends uniquely owned columns in place (reusing already-faulted pages
    /// and reducing peak RSS) while taking the CoW copy path for shared `Arc<ColumnData>` columns.
    pub(crate) fn expand_uniform_in_place_with_threads(
        &mut self,
        extra_copies_per_row: usize,
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) -> Result<usize, SessionError> {
        let old_n = self.n_obs;
        if extra_copies_per_row == 0 || old_n == 0 {
            return Ok(0);
        }
        let extra = old_n
            .checked_mul(extra_copies_per_row)
            .ok_or_else(|| SessionError::runtime(198, "expanded observation count overflow"))?;
        let total = old_n
            .checked_add(extra)
            .ok_or_else(|| SessionError::runtime(198, "expanded observation count overflow"))?;
        // Preflight fixed-string and Arena byte capacities BEFORE mutating any column so overflow
        // fails closed with `SessionError` rather than panicking mid-expansion.
        for var in &self.variables {
            if let ColumnData::Str(col) = var.data.as_ref() {
                if col.width() <= FIXED_STR_INLINE_MAX_WIDTH {
                    total.checked_mul(usize::from(col.width())).ok_or_else(|| {
                        SessionError::runtime(198, "expanded string buffer size overflow")
                    })?;
                } else {
                    let extra_bytes = col
                        .live_byte_len()
                        .checked_mul(extra_copies_per_row)
                        .ok_or_else(|| {
                            SessionError::runtime(198, "expanded string arena size overflow")
                        })?;
                    let expanded_bytes = col
                        .arena_backing_len()
                        .checked_add(extra_bytes)
                        .ok_or_else(|| {
                            SessionError::runtime(198, "expanded string arena size overflow")
                        })?;
                    if (expanded_bytes as u64) > types::ARENA_OFFSET_MASK {
                        return Err(SessionError::runtime(
                            198,
                            "expanded string arena exceeds 48-bit offset limit",
                        ));
                    }
                }
            }
        }

        let expand_var = |var: &mut StataVariable| {
            if let Some(col) = var.data.sole_owner_mut() {
                col.expand_uniform_copies_in_place(extra_copies_per_row);
            } else {
                var.data = Arc::new(var.data.expand_uniform_copies(extra_copies_per_row)).into();
            }
            var.note_rows_changed();
        };

        let vars_mut = self.variables.as_mut_slice();
        #[cfg(not(target_arch = "wasm32"))]
        let ran_parallel = if threads > 1
            && vars_mut.len() >= 2
            && crate::parallel::is_worth_threads(
                total.saturating_mul(vars_mut.len()),
                crate::parallel::PARALLEL_PERMUTE_CELL_THRESHOLD,
            ) {
            use rayon::prelude::*;
            crate::parallel::try_run_in_pool(threads, || {
                vars_mut.par_iter_mut().for_each(expand_var);
            })
            .is_some()
        } else {
            false
        };
        #[cfg(target_arch = "wasm32")]
        let ran_parallel = false;

        if !ran_parallel {
            for var in vars_mut {
                expand_var(var);
            }
        }

        let extend_bool_uniform = |mask: &mut Vec<bool>| {
            mask.reserve_exact(extra);
            for i in 0..old_n {
                let b = mask[i];
                mask.extend(std::iter::repeat_n(b, extra_copies_per_row));
            }
        };
        if let Some(ref mut mask) = self.active_sample {
            extend_bool_uniform(mask);
        }
        for mask in self.stored_samples.values_mut() {
            extend_bool_uniform(mask);
        }
        for mask in self.stored_sample_missing.values_mut() {
            extend_bool_uniform(mask);
        }
        self.n_obs = total;
        self.sort_keys.clear();
        self.invalidate_verified_sort();
        self.dirty = true;
        self.mark_row_structure_changed();
        Ok(extra)
    }
}

/// Gather `rows` of `col` into a new column of the same storage type; `None` rows become
/// system missing `.` (numeric) or `""` (string).
#[must_use]
pub fn gather_column(col: &ColumnData, rows: &[Option<usize>]) -> ColumnData {
    fn pick<P: PackedNum>(values: &[P], rows: &[Option<usize>]) -> PackedCol<P> {
        rows.iter()
            .map(|row| row.map_or(P::MISSING_DOT, |idx| values[idx]))
            .collect()
    }
    match col {
        ColumnData::Byte(v) => ColumnData::Byte(pick(v, rows)),
        ColumnData::Int(v) => ColumnData::Int(pick(v, rows)),
        ColumnData::Long(v) => ColumnData::Long(pick(v, rows)),
        ColumnData::Float(v) => ColumnData::Float(pick(v, rows)),
        ColumnData::Double(v) => ColumnData::Double(pick(v, rows)),
        ColumnData::Str(col) => {
            let mut out = FixedStrColumn::with_capacity(col.width(), rows.len());
            for row in rows {
                match row {
                    Some(idx) => out.push_clipped_bytes(col.bytes_at(*idx)),
                    None => out.push_clipped_bytes(&[]),
                }
            }
            ColumnData::Str(out)
        }
        ColumnData::StrL(values) => ColumnData::StrL(
            rows.iter()
                .map(|row| {
                    row.map_or_else(|| StrLValue::Text(String::new()), |idx| values[idx].clone())
                })
                .collect(),
        ),
    }
}

/// Smallest storage type holding every value of both `a` and `b`, following Stata's
/// `append`/`merge` promotion ladder: `byte < int < long`, `byte`/`int` with `float` give
/// `float`, `long` with `float` gives `double`, anything with `double` gives `double`;
/// `str#` widens to the larger width and anything with `strL` gives `strL`. Returns `None` when
/// one type is string and the other numeric.
#[must_use]
pub fn promote_storage_types(a: StataStorageType, b: StataStorageType) -> Option<StataStorageType> {
    use StataStorageType as T;
    if a == b {
        return Some(a);
    }
    match (a, b) {
        (T::Str(x), T::Str(y)) => Some(T::Str(x.max(y))),
        (T::StrL, T::Str(_)) | (T::Str(_), T::StrL) => Some(T::StrL),
        (x, y) if x.is_numeric() && y.is_numeric() => {
            let rank = |t: T| match t {
                T::Byte => 0,
                T::Int => 1,
                T::Long => 2,
                T::Float => 3,
                _ => 4,
            };
            let (lo, hi) = if rank(x) <= rank(y) { (x, y) } else { (y, x) };
            Some(match (lo, hi) {
                (_, T::Double) | (T::Long, T::Float) => T::Double,
                (_, hi) => hi,
            })
        }
        _ => None,
    }
}

/// Convert `col` to `target` storage without losing values: numeric columns are re-encoded
/// (missing tags preserved), `str#` widens to a wider `str#` or to `strL`. Narrowing a string
/// column or crossing string/numeric returns `_rc = 109`.
pub fn cast_column(col: &ColumnData, target: StataStorageType) -> Result<ColumnData, SessionError> {
    if col.storage_type() == target {
        return Ok(col.clone());
    }
    let mismatch = || SessionError::type_mismatch("type mismatch");
    if target.is_numeric() {
        if !col.storage_type().is_numeric() {
            return Err(mismatch());
        }
        let nums = (0..col.len()).map(|row| col.get_num(row).expect("numeric row in range"));
        return Ok(match target {
            StataStorageType::Byte => {
                ColumnData::Byte(nums.map(StataNum::to_packed_byte).collect())
            }
            StataStorageType::Int => ColumnData::Int(nums.map(StataNum::to_packed_int).collect()),
            StataStorageType::Long => {
                ColumnData::Long(nums.map(StataNum::to_packed_long).collect())
            }
            StataStorageType::Float => {
                ColumnData::Float(nums.map(StataNum::to_packed_float).collect())
            }
            _ => ColumnData::Double(nums.map(StataNum::to_packed_double).collect()),
        });
    }
    match (col, target) {
        (ColumnData::Str(col), StataStorageType::Str(new_width)) if new_width >= col.width() => {
            Ok(ColumnData::Str(col.recast_width(new_width)))
        }
        (ColumnData::Str(col), StataStorageType::StrL) => Ok(ColumnData::StrL(
            col.iter()
                .map(|bytes| match std::str::from_utf8(bytes) {
                    Ok(text) => StrLValue::Text(text.to_string()),
                    Err(_) => StrLValue::Binary(bytes.to_vec()),
                })
                .collect(),
        )),
        _ => Err(mismatch()),
    }
}

fn extend_cast_column_into(out: &mut ColumnData, src: &ColumnData) -> Result<(), SessionError> {
    if !can_widen_to(src.storage_type(), out.storage_type()) {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    if src.is_empty() {
        return Ok(());
    }
    match (out, src) {
        (ColumnData::Byte(o), ColumnData::Byte(s)) => o.extend_from_col(s),
        (ColumnData::Int(o), ColumnData::Int(s)) => o.extend_from_col(s),
        (ColumnData::Long(o), ColumnData::Long(s)) => o.extend_from_col(s),
        (ColumnData::Float(o), ColumnData::Float(s)) => o.extend_from_col(s),
        (ColumnData::Double(o), ColumnData::Double(s)) => o.extend_from_col(s),

        (ColumnData::Byte(o), ColumnData::Int(s)) => o.extend_cast_from(s, false),
        (ColumnData::Byte(o), ColumnData::Long(s)) => o.extend_cast_from(s, false),
        (ColumnData::Byte(o), ColumnData::Float(s)) => o.extend_cast_from(s, false),
        (ColumnData::Byte(o), ColumnData::Double(s)) => o.extend_cast_from(s, false),

        (ColumnData::Int(o), ColumnData::Byte(s)) => o.extend_cast_from(s, true),
        (ColumnData::Int(o), ColumnData::Long(s)) => o.extend_cast_from(s, false),
        (ColumnData::Int(o), ColumnData::Float(s)) => o.extend_cast_from(s, false),
        (ColumnData::Int(o), ColumnData::Double(s)) => o.extend_cast_from(s, false),

        (ColumnData::Long(o), ColumnData::Byte(s)) => o.extend_cast_from(s, true),
        (ColumnData::Long(o), ColumnData::Int(s)) => o.extend_cast_from(s, true),
        (ColumnData::Long(o), ColumnData::Float(s)) => o.extend_cast_from(s, false),
        (ColumnData::Long(o), ColumnData::Double(s)) => o.extend_cast_from(s, false),

        (ColumnData::Float(o), ColumnData::Byte(s)) => o.extend_cast_from(s, true),
        (ColumnData::Float(o), ColumnData::Int(s)) => o.extend_cast_from(s, true),
        (ColumnData::Float(o), ColumnData::Long(s)) => o.extend_cast_from(s, false),
        (ColumnData::Float(o), ColumnData::Double(s)) => o.extend_cast_from(s, false),

        (ColumnData::Double(o), ColumnData::Byte(s)) => o.extend_cast_from(s, true),
        (ColumnData::Double(o), ColumnData::Int(s)) => o.extend_cast_from(s, true),
        (ColumnData::Double(o), ColumnData::Long(s)) => o.extend_cast_from(s, true),
        (ColumnData::Double(o), ColumnData::Float(s)) => o.extend_cast_from(s, true),

        (ColumnData::Str(o), ColumnData::Str(s)) => o.extend_from_column(s),
        (ColumnData::StrL(o), ColumnData::StrL(s)) => o.extend_from_slice(s),
        (ColumnData::StrL(o), ColumnData::Str(s)) => {
            o.extend(s.iter().map(|bytes| match std::str::from_utf8(bytes) {
                Ok(text) => StrLValue::Text(text.to_string()),
                Err(_) => StrLValue::Binary(bytes.to_vec()),
            }));
        }
        _ => return Err(SessionError::type_mismatch("type mismatch")),
    }
    Ok(())
}

/// Fused cast + vertical concatenation directly from `&ColumnData` refs (`None` fills missing
/// cells for `row_counts[i]`), eliminating intermediate `cast_column` clones and pre-reserving
/// exact total capacity once.
pub fn concat_cast_columns(
    sources: &[Option<&ColumnData>],
    row_counts: &[usize],
    target: StataStorageType,
) -> Result<ColumnData, SessionError> {
    if sources.len() != row_counts.len() {
        return Err(SessionError::runtime(
            198,
            "concat_cast_columns requires sources and row_counts of equal length",
        ));
    }
    for (src_opt, &count) in sources.iter().zip(row_counts) {
        if let Some(src) = src_opt {
            if src.len() != count {
                return Err(SessionError::runtime(
                    198,
                    format!("source column length {} != expected {count}", src.len()),
                ));
            }
            if !can_widen_to(src.storage_type(), target) {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
        }
    }
    let total: usize = row_counts.iter().sum();
    let total_arena_bytes: usize = if matches!(target, StataStorageType::Str(w) if w > FIXED_STR_INLINE_MAX_WIDTH)
    {
        sources
            .iter()
            .flatten()
            .map(|src| match src {
                ColumnData::Str(s) => s.live_byte_len(),
                _ => 0,
            })
            .sum()
    } else {
        0
    };
    let mut out = ColumnData::with_capacity_for_concat(target, total, total_arena_bytes);
    for (src_opt, &count) in sources.iter().zip(row_counts) {
        match src_opt {
            Some(src) => extend_cast_column_into(&mut out, src)?,
            None => out.extend_missing(count),
        }
    }
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Preflight all type, length, row-count, fixed-string, and Arena byte-offset invariants for
/// [`concat_cast_owned_column`] so `exec_append` can reject every error before consuming the
/// master dataset.
pub(crate) fn preflight_concat_cast_capacity(
    sources: &[Option<&ColumnData>],
    row_counts: &[usize],
    target: StataStorageType,
) -> Result<(), SessionError> {
    if sources.len() != row_counts.len() {
        return Err(SessionError::runtime(
            198,
            "concat_cast_owned_column requires sources and row_counts of equal length",
        ));
    }
    let mut total: usize = 0;
    for (&src_opt, &count) in sources.iter().zip(row_counts) {
        total = total
            .checked_add(count)
            .ok_or_else(|| SessionError::runtime(198, "append observation count overflow"))?;
        if let Some(src) = src_opt {
            if src.len() != count {
                return Err(SessionError::runtime(
                    198,
                    format!("source column length {} != expected {count}", src.len()),
                ));
            }
            if !can_widen_to(src.storage_type(), target) {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
        }
    }
    if let StataStorageType::Str(w) = target {
        if w <= FIXED_STR_INLINE_MAX_WIDTH {
            total.checked_mul(usize::from(w)).ok_or_else(|| {
                SessionError::runtime(198, "appended string buffer size overflow")
            })?;
        } else {
            let mut total_bytes: usize = 0;
            for (idx, &src_opt) in sources.iter().enumerate() {
                if let Some(ColumnData::Str(s)) = src_opt {
                    let add = if idx == 0 && s.width() == w {
                        s.arena_backing_len()
                    } else {
                        s.live_byte_len()
                    };
                    total_bytes = total_bytes.checked_add(add).ok_or_else(|| {
                        SessionError::runtime(198, "appended string arena size overflow")
                    })?;
                }
            }
            if (total_bytes as u64) > types::ARENA_OFFSET_MASK {
                return Err(SessionError::runtime(
                    198,
                    "appended string arena exceeds 48-bit offset limit",
                ));
            }
        }
    }
    Ok(())
}

/// Owned variant of [`concat_cast_columns`] used by `exec_append`: reuses `sources[0]`'s buffer
/// in place via `Arc::try_unwrap` when uniquely owned and already `target` type, and drops each
/// source `Arc<ColumnData>` immediately after copying to minimize peak RSS.
pub(crate) fn concat_cast_owned_column(
    sources: Vec<Option<Arc<ColumnData>>>,
    row_counts: &[usize],
    target: StataStorageType,
) -> Result<ColumnData, SessionError> {
    if sources.len() != row_counts.len() {
        return Err(SessionError::runtime(
            198,
            "concat_cast_owned_column requires sources and row_counts of equal length",
        ));
    }
    for (src_opt, &count) in sources.iter().zip(row_counts) {
        if let Some(src) = src_opt {
            if src.len() != count {
                return Err(SessionError::runtime(
                    198,
                    format!("source column length {} != expected {count}", src.len()),
                ));
            }
            if !can_widen_to(src.storage_type(), target) {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
        }
    }
    let total: usize = row_counts.iter().sum();
    let need_arena_bytes =
        matches!(target, StataStorageType::Str(w) if w > FIXED_STR_INLINE_MAX_WIDTH);
    let total_arena_bytes: usize = if need_arena_bytes {
        sources
            .iter()
            .flatten()
            .map(|src| match src.as_ref() {
                ColumnData::Str(s) => s.live_byte_len(),
                _ => 0,
            })
            .sum()
    } else {
        0
    };

    let mut iter = sources.into_iter().zip(row_counts.iter().copied());
    let mut out = match iter.next() {
        None => ColumnData::with_capacity_for_concat(target, 0, 0),
        Some((Some(first_arc), first_rows)) if first_arc.storage_type() == target => {
            match Arc::try_unwrap(first_arc) {
                Ok(mut owned) => {
                    let add_rows = total.saturating_sub(first_rows);
                    let first_bytes = if need_arena_bytes {
                        match &owned {
                            ColumnData::Str(s) => s.live_byte_len(),
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    owned.reserve_for_concat(
                        add_rows,
                        total_arena_bytes.saturating_sub(first_bytes),
                    );
                    owned
                }
                Err(shared_arc) => {
                    let mut fresh =
                        ColumnData::with_capacity_for_concat(target, total, total_arena_bytes);
                    extend_cast_column_into(&mut fresh, shared_arc.as_ref())?;
                    drop(shared_arc);
                    fresh
                }
            }
        }
        Some((Some(first_arc), _)) => {
            let mut fresh = ColumnData::with_capacity_for_concat(target, total, total_arena_bytes);
            extend_cast_column_into(&mut fresh, first_arc.as_ref())?;
            drop(first_arc);
            fresh
        }
        Some((None, first_rows)) => {
            let mut fresh = ColumnData::with_capacity_for_concat(target, total, total_arena_bytes);
            fresh.extend_missing(first_rows);
            fresh
        }
    };
    for (src_opt, count) in iter {
        match src_opt {
            Some(src_arc) => {
                extend_cast_column_into(&mut out, src_arc.as_ref())?;
                drop(src_arc);
            }
            None => out.extend_missing(count),
        }
    }
    debug_assert_eq!(out.len(), total);
    Ok(out)
}

/// Row-wise choice between two same-typed, same-length columns: row `i` comes from `b` when
/// `take_b[i]`, otherwise from `a`.
pub fn choose_rows(
    a: &ColumnData,
    b: &ColumnData,
    take_b: &[bool],
) -> Result<ColumnData, SessionError> {
    if a.storage_type() != b.storage_type() || a.len() != b.len() || a.len() != take_b.len() {
        return Err(SessionError::runtime(
            198,
            "row choice requires same-typed columns of equal length",
        ));
    }
    fn choose_packed<P: PackedNum>(a: &[P], b: &[P], take_b: &[bool]) -> PackedCol<P> {
        a.iter()
            .zip(b)
            .zip(take_b)
            .map(|((&x, &y), &pick_b)| if pick_b { y } else { x })
            .collect()
    }
    Ok(match (a, b) {
        (ColumnData::Byte(x), ColumnData::Byte(y)) => ColumnData::Byte(choose_packed(x, y, take_b)),
        (ColumnData::Int(x), ColumnData::Int(y)) => ColumnData::Int(choose_packed(x, y, take_b)),
        (ColumnData::Long(x), ColumnData::Long(y)) => ColumnData::Long(choose_packed(x, y, take_b)),
        (ColumnData::Float(x), ColumnData::Float(y)) => {
            ColumnData::Float(choose_packed(x, y, take_b))
        }
        (ColumnData::Double(x), ColumnData::Double(y)) => {
            ColumnData::Double(choose_packed(x, y, take_b))
        }
        (ColumnData::Str(x), ColumnData::Str(y)) => {
            let mut out = FixedStrColumn::with_capacity(x.width(), take_b.len());
            for (row, &pick_b) in take_b.iter().enumerate() {
                out.push_clipped_bytes(if pick_b {
                    y.bytes_at(row)
                } else {
                    x.bytes_at(row)
                });
            }
            ColumnData::Str(out)
        }
        (ColumnData::StrL(x), ColumnData::StrL(y)) => ColumnData::StrL(
            x.iter()
                .zip(y)
                .zip(take_b)
                .map(|((a, b), &pick_b)| if pick_b { b.clone() } else { a.clone() })
                .collect(),
        ),
        _ => unreachable!("storage types checked above"),
    })
}

fn can_widen_to(src: StataStorageType, target: StataStorageType) -> bool {
    if src == target {
        return true;
    }
    if target.is_numeric() {
        return src.is_numeric();
    }
    matches!(
        (src, target),
        (StataStorageType::Str(w), StataStorageType::Str(new_w)) if new_w >= w
    ) || matches!(
        (src, target),
        (StataStorageType::Str(_), StataStorageType::StrL)
    )
}

#[inline]
fn strl_value_from_col(col: &ColumnData, row: usize) -> StrLValue {
    match col {
        ColumnData::StrL(values) => values[row].clone(),
        ColumnData::Str(s) => {
            let bytes = s.bytes_at(row);
            match std::str::from_utf8(bytes) {
                Ok(text) => StrLValue::Text(text.to_string()),
                Err(_) => StrLValue::Binary(bytes.to_vec()),
            }
        }
        _ => StrLValue::Text(String::new()),
    }
}

/// Single-pass fused gather + promotion for `merge` (key columns and non-`update` shared columns).
///
/// For each output row `i`:
/// - When `m_rows[i] == Some(mr)`, reads row `mr` from `m_col`, promoting to `target`.
/// - Otherwise (`m_rows[i] == None`), reads row `ur` from `u_col` when both `u_col` and
///   `u_rows[i]` are `Some`, promoting to `target`; otherwise writes `target`'s missing value.
///
/// Eliminates intermediate `cast_column`, `m_col`, `u_col`, and `take_using` allocations.
pub fn gather_merged_column(
    m_col: &ColumnData,
    u_col: Option<&ColumnData>,
    m_rows: &[Option<usize>],
    u_rows: &[Option<usize>],
    target: StataStorageType,
) -> Result<ColumnData, SessionError> {
    if m_rows.len() != u_rows.len() {
        return Err(SessionError::runtime(
            198,
            "merged gather requires m_rows and u_rows of equal length",
        ));
    }
    if !can_widen_to(m_col.storage_type(), target)
        || u_col.is_some_and(|u| !can_widen_to(u.storage_type(), target))
    {
        return Err(SessionError::type_mismatch("type mismatch"));
    }

    fn gather_same<P: PackedNum>(
        m: &[P],
        u: Option<&[P]>,
        m_rows: &[Option<usize>],
        u_rows: &[Option<usize>],
    ) -> PackedCol<P> {
        m_rows
            .iter()
            .zip(u_rows)
            .map(|(&mr, &ur)| {
                if let Some(r) = mr {
                    m[r]
                } else if let (Some(uv), Some(r)) = (u, ur) {
                    uv[r]
                } else {
                    P::MISSING_DOT
                }
            })
            .collect()
    }

    fn gather_promoted<P: PackedNum>(
        m_col: &ColumnData,
        u_col: Option<&ColumnData>,
        m_rows: &[Option<usize>],
        u_rows: &[Option<usize>],
    ) -> PackedCol<P> {
        m_rows
            .iter()
            .zip(u_rows)
            .map(|(&mr, &ur)| {
                if let Some(r) = mr {
                    P::from_stata_num(m_col.get_num(r).expect("numeric row in range"))
                } else if let (Some(uv), Some(r)) = (u_col, ur) {
                    P::from_stata_num(uv.get_num(r).expect("numeric row in range"))
                } else {
                    P::MISSING_DOT
                }
            })
            .collect()
    }

    Ok(match target {
        StataStorageType::Byte => match (m_col, u_col) {
            (ColumnData::Byte(m), None) => ColumnData::Byte(gather_same(m, None, m_rows, u_rows)),
            (ColumnData::Byte(m), Some(ColumnData::Byte(u))) => {
                ColumnData::Byte(gather_same(m, Some(u), m_rows, u_rows))
            }
            _ => ColumnData::Byte(gather_promoted(m_col, u_col, m_rows, u_rows)),
        },
        StataStorageType::Int => match (m_col, u_col) {
            (ColumnData::Int(m), None) => ColumnData::Int(gather_same(m, None, m_rows, u_rows)),
            (ColumnData::Int(m), Some(ColumnData::Int(u))) => {
                ColumnData::Int(gather_same(m, Some(u), m_rows, u_rows))
            }
            _ => ColumnData::Int(gather_promoted(m_col, u_col, m_rows, u_rows)),
        },
        StataStorageType::Long => match (m_col, u_col) {
            (ColumnData::Long(m), None) => ColumnData::Long(gather_same(m, None, m_rows, u_rows)),
            (ColumnData::Long(m), Some(ColumnData::Long(u))) => {
                ColumnData::Long(gather_same(m, Some(u), m_rows, u_rows))
            }
            _ => ColumnData::Long(gather_promoted(m_col, u_col, m_rows, u_rows)),
        },
        StataStorageType::Float => match (m_col, u_col) {
            (ColumnData::Float(m), None) => ColumnData::Float(gather_same(m, None, m_rows, u_rows)),
            (ColumnData::Float(m), Some(ColumnData::Float(u))) => {
                ColumnData::Float(gather_same(m, Some(u), m_rows, u_rows))
            }
            _ => ColumnData::Float(gather_promoted(m_col, u_col, m_rows, u_rows)),
        },
        StataStorageType::Double => match (m_col, u_col) {
            (ColumnData::Double(m), None) => {
                ColumnData::Double(gather_same(m, None, m_rows, u_rows))
            }
            (ColumnData::Double(m), Some(ColumnData::Double(u))) => {
                ColumnData::Double(gather_same(m, Some(u), m_rows, u_rows))
            }
            _ => ColumnData::Double(gather_promoted(m_col, u_col, m_rows, u_rows)),
        },
        StataStorageType::Str(width) => {
            let mut out = FixedStrColumn::with_capacity(width, m_rows.len());
            for (&mr, &ur) in m_rows.iter().zip(u_rows) {
                let bytes = if let Some(r) = mr {
                    m_col.str_bytes_at(r).unwrap_or(&[])
                } else if let (Some(uv), Some(r)) = (u_col, ur) {
                    uv.str_bytes_at(r).unwrap_or(&[])
                } else {
                    &[]
                };
                out.push_clipped_bytes(bytes);
            }
            ColumnData::Str(out)
        }
        StataStorageType::StrL => {
            let mut out = Vec::with_capacity(m_rows.len());
            for (&mr, &ur) in m_rows.iter().zip(u_rows) {
                if let Some(r) = mr {
                    out.push(strl_value_from_col(m_col, r));
                } else if let (Some(uv), Some(r)) = (u_col, ur) {
                    out.push(strl_value_from_col(uv, r));
                } else {
                    out.push(StrLValue::Text(String::new()));
                }
            }
            ColumnData::StrL(out)
        }
    })
}

/// Single-pass fused gather + promotion + update/conflict tracking for `merge, update [replace]`.
///
/// Updates `updated[i]` / `conflict[i]` in place when both master and using rows are present,
/// matching Stata's exact missing-update and conflict semantics without intermediate columns or
/// per-row `Cell` string clones.
#[allow(clippy::too_many_arguments)]
pub fn gather_merged_column_update(
    m_col: &ColumnData,
    u_col: Option<&ColumnData>,
    m_rows: &[Option<usize>],
    u_rows: &[Option<usize>],
    target: StataStorageType,
    replace: bool,
    updated: &mut [bool],
    conflict: &mut [bool],
) -> Result<ColumnData, SessionError> {
    let n = m_rows.len();
    if u_rows.len() != n || updated.len() != n || conflict.len() != n {
        return Err(SessionError::runtime(
            198,
            "merged update gather requires equal-length row slices",
        ));
    }
    if !can_widen_to(m_col.storage_type(), target)
        || u_col.is_some_and(|u| !can_widen_to(u.storage_type(), target))
    {
        return Err(SessionError::type_mismatch("type mismatch"));
    }

    #[inline]
    fn resolve_packed_pair<P: PackedNum>(
        m_cell: P,
        u_cell: P,
        replace: bool,
        updated: &mut bool,
        conflict: &mut bool,
    ) -> P {
        if m_cell.cmp_stata(u_cell) == std::cmp::Ordering::Equal {
            m_cell
        } else if m_cell.is_missing() {
            *updated = true;
            u_cell
        } else if !u_cell.is_missing() {
            *conflict = true;
            if replace { u_cell } else { m_cell }
        } else {
            m_cell
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_same<P: PackedNum>(
        m: &[P],
        u: Option<&[P]>,
        m_rows: &[Option<usize>],
        u_rows: &[Option<usize>],
        replace: bool,
        updated: &mut [bool],
        conflict: &mut [bool],
    ) -> PackedCol<P> {
        let mut out = Vec::with_capacity(m_rows.len());
        for row in 0..m_rows.len() {
            let val = match (m_rows[row], u_rows[row]) {
                (Some(mr), Some(ur)) => {
                    let m_cell = m[mr];
                    let u_cell = u.map_or(P::MISSING_DOT, |uv| uv[ur]);
                    resolve_packed_pair(
                        m_cell,
                        u_cell,
                        replace,
                        &mut updated[row],
                        &mut conflict[row],
                    )
                }
                (Some(mr), None) => m[mr],
                (None, Some(ur)) => u.map_or(P::MISSING_DOT, |uv| uv[ur]),
                (None, None) => P::MISSING_DOT,
            };
            out.push(val);
        }
        PackedCol::from(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn update_promoted<P: PackedNum>(
        m_col: &ColumnData,
        u_col: Option<&ColumnData>,
        m_rows: &[Option<usize>],
        u_rows: &[Option<usize>],
        replace: bool,
        updated: &mut [bool],
        conflict: &mut [bool],
    ) -> PackedCol<P> {
        let mut out = Vec::with_capacity(m_rows.len());
        for row in 0..m_rows.len() {
            let val = match (m_rows[row], u_rows[row]) {
                (Some(mr), Some(ur)) => {
                    let m_cell = P::from_stata_num(m_col.get_num(mr).expect("numeric"));
                    let u_cell = u_col.map_or(P::MISSING_DOT, |uv| {
                        P::from_stata_num(uv.get_num(ur).expect("numeric"))
                    });
                    resolve_packed_pair(
                        m_cell,
                        u_cell,
                        replace,
                        &mut updated[row],
                        &mut conflict[row],
                    )
                }
                (Some(mr), None) => P::from_stata_num(m_col.get_num(mr).expect("numeric")),
                (None, Some(ur)) => u_col.map_or(P::MISSING_DOT, |uv| {
                    P::from_stata_num(uv.get_num(ur).expect("numeric"))
                }),
                (None, None) => P::MISSING_DOT,
            };
            out.push(val);
        }
        PackedCol::from(out)
    }

    Ok(match target {
        StataStorageType::Byte => match (m_col, u_col) {
            (ColumnData::Byte(m), None) => ColumnData::Byte(update_same(
                m, None, m_rows, u_rows, replace, updated, conflict,
            )),
            (ColumnData::Byte(m), Some(ColumnData::Byte(u))) => ColumnData::Byte(update_same(
                m,
                Some(u),
                m_rows,
                u_rows,
                replace,
                updated,
                conflict,
            )),
            _ => ColumnData::Byte(update_promoted(
                m_col, u_col, m_rows, u_rows, replace, updated, conflict,
            )),
        },
        StataStorageType::Int => match (m_col, u_col) {
            (ColumnData::Int(m), None) => ColumnData::Int(update_same(
                m, None, m_rows, u_rows, replace, updated, conflict,
            )),
            (ColumnData::Int(m), Some(ColumnData::Int(u))) => ColumnData::Int(update_same(
                m,
                Some(u),
                m_rows,
                u_rows,
                replace,
                updated,
                conflict,
            )),
            _ => ColumnData::Int(update_promoted(
                m_col, u_col, m_rows, u_rows, replace, updated, conflict,
            )),
        },
        StataStorageType::Long => match (m_col, u_col) {
            (ColumnData::Long(m), None) => ColumnData::Long(update_same(
                m, None, m_rows, u_rows, replace, updated, conflict,
            )),
            (ColumnData::Long(m), Some(ColumnData::Long(u))) => ColumnData::Long(update_same(
                m,
                Some(u),
                m_rows,
                u_rows,
                replace,
                updated,
                conflict,
            )),
            _ => ColumnData::Long(update_promoted(
                m_col, u_col, m_rows, u_rows, replace, updated, conflict,
            )),
        },
        StataStorageType::Float => {
            match (m_col, u_col) {
                (ColumnData::Float(m), None) => ColumnData::Float(update_same(
                    m, None, m_rows, u_rows, replace, updated, conflict,
                )),
                (ColumnData::Float(m), Some(ColumnData::Float(u))) => ColumnData::Float(
                    update_same(m, Some(u), m_rows, u_rows, replace, updated, conflict),
                ),
                _ => ColumnData::Float(update_promoted(
                    m_col, u_col, m_rows, u_rows, replace, updated, conflict,
                )),
            }
        }
        StataStorageType::Double => match (m_col, u_col) {
            (ColumnData::Double(m), None) => ColumnData::Double(update_same(
                m, None, m_rows, u_rows, replace, updated, conflict,
            )),
            (ColumnData::Double(m), Some(ColumnData::Double(u))) => ColumnData::Double(
                update_same(m, Some(u), m_rows, u_rows, replace, updated, conflict),
            ),
            _ => ColumnData::Double(update_promoted(
                m_col, u_col, m_rows, u_rows, replace, updated, conflict,
            )),
        },
        StataStorageType::Str(width) => {
            let mut out = FixedStrColumn::with_capacity(width, n);
            for row in 0..n {
                let chosen: &[u8] = match (m_rows[row], u_rows[row]) {
                    (Some(mr), Some(ur)) => {
                        let mb = m_col.str_bytes_at(mr).unwrap_or(&[]);
                        let ub = u_col.map_or(&[][..], |uv| uv.str_bytes_at(ur).unwrap_or(&[]));
                        if mb == ub {
                            mb
                        } else if mb.is_empty() {
                            updated[row] = true;
                            ub
                        } else if !ub.is_empty() {
                            conflict[row] = true;
                            if replace { ub } else { mb }
                        } else {
                            mb
                        }
                    }
                    (Some(mr), None) => m_col.str_bytes_at(mr).unwrap_or(&[]),
                    (None, Some(ur)) => {
                        u_col.map_or(&[][..], |uv| uv.str_bytes_at(ur).unwrap_or(&[]))
                    }
                    (None, None) => &[],
                };
                out.push_clipped_bytes(chosen);
            }
            ColumnData::Str(out)
        }
        StataStorageType::StrL => {
            let mut out = Vec::with_capacity(n);
            for row in 0..n {
                let chosen = match (m_rows[row], u_rows[row]) {
                    (Some(mr), Some(ur)) => {
                        let mb = m_col.str_bytes_at(mr).unwrap_or(&[]);
                        let ub = u_col.map_or(&[][..], |uv| uv.str_bytes_at(ur).unwrap_or(&[]));
                        let take_using = if mb == ub {
                            false
                        } else if mb.is_empty() {
                            updated[row] = true;
                            true
                        } else if !ub.is_empty() {
                            conflict[row] = true;
                            replace
                        } else {
                            false
                        };
                        if take_using {
                            u_col.map_or_else(
                                || StrLValue::Text(String::new()),
                                |uv| strl_value_from_col(uv, ur),
                            )
                        } else {
                            strl_value_from_col(m_col, mr)
                        }
                    }
                    (Some(mr), None) => strl_value_from_col(m_col, mr),
                    (None, Some(ur)) => u_col.map_or_else(
                        || StrLValue::Text(String::new()),
                        |uv| strl_value_from_col(uv, ur),
                    ),
                    (None, None) => StrLValue::Text(String::new()),
                };
                out.push(chosen);
            }
            ColumnData::StrL(out)
        }
    })
}

/// Display format of a string variable promoted to the wider `target` by `append`/`merge`:
/// Stata resets it to `target`'s default (`%9s` up to `str9`, `%#s` beyond, `%9s` for `strL`),
/// keeping only a left-justification flag (`%-5s` on `str12` becomes `%-12s`, while `%20s` on
/// `str12` becomes `%12s`). Callers apply it only when the storage type actually changed.
#[must_use]
pub fn widen_string_format(format: &str, target: StataStorageType) -> String {
    if !target.is_string() {
        return format.to_string();
    }
    let default = target.default_format();
    if format.starts_with("%-") {
        default.replacen('%', "%-", 1)
    } else {
        default
    }
}

#[inline]
fn gather_copy_reuse<T: Copy>(v: &mut Vec<T>, perm: &[usize], scratch: &mut Vec<T>) {
    scratch.clear();
    scratch.reserve(perm.len());
    scratch.extend(perm.iter().map(|&idx| v[idx]));
    std::mem::swap(v, scratch);
}

fn retain_bool_vec(vec: &mut Vec<bool>, keep: &[bool]) {
    let mut idx = 0usize;
    vec.retain(|_| {
        let keep_row = keep[idx];
        idx += 1;
        keep_row
    });
}

#[inline]
fn retain_bool_vec_by_indices(vec: &mut Vec<bool>, kept: &[u32]) {
    for (dst, &src) in kept.iter().enumerate() {
        vec[dst] = vec[src as usize];
    }
    vec.truncate(kept.len());
}

#[derive(Default)]
pub(crate) struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // Bijective SplitMix64 avalanche finalizer: the multiply-add step in `write*` only
        // propagates bits upward (low -> high), so keys whose trailing 8-byte word varies solely
        // in upper bits (e.g., integer-valued IEEE-754 doubles, `%tc` timestamps, or zero-padded
        // fixed/strL IDs) would otherwise share identical low bits and collapse into one hashbrown
        // probe chain. Mixing high bits into low bits restores full 64-bit dispersion for both
        // low-bit bucket masks and top-bit partition / h2 tag extraction.
        let mut h = self.0;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let w = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }
}

pub(crate) type FxBuildHasher = std::hash::BuildHasherDefault<FxHasher>;

#[inline]
fn hash_row_cols(cols: &[&ColumnData], row: usize) -> u64 {
    use std::hash::Hasher as _;
    let mut hasher = FxHasher::default();
    for col in cols {
        if let Some(k) = col.native_num_sort_key(row) {
            hasher.write_u64(k);
        } else {
            let bytes = col.str_bytes_at(row).unwrap_or(&[]);
            hasher.write_u64(bytes.len() as u64);
            hasher.write(bytes);
        }
    }
    hasher.finish()
}

fn splice_subrange_perm(n_obs: usize, start: usize, sorted_sub: &[usize]) -> Vec<usize> {
    let end_excl = start + sorted_sub.len();
    let mut perm = Vec::with_capacity(n_obs);
    perm.extend(0..start);
    perm.extend_from_slice(sorted_sub);
    perm.extend(end_excl..n_obs);
    perm
}

// ===========================================================================
// Flat CSR RowGroups (lazy identity fast path)
// ===========================================================================

#[derive(Debug)]
enum RowOrderStorage {
    Explicit(Vec<usize>),
    /// Presorted `0..n` identity order: avoids allocating `8N` bytes for `row_order` unless a
    /// caller actually requests a `&[usize]` slice via [`RowGroups::row_order`] or
    /// [`RowGroups::group`].
    Identity {
        n: usize,
        materialized: OnceLock<Vec<usize>>,
    },
}

impl Clone for RowOrderStorage {
    fn clone(&self) -> Self {
        match self {
            Self::Explicit(v) => Self::Explicit(v.clone()),
            Self::Identity { n, .. } => Self::Identity {
                n: *n,
                materialized: OnceLock::new(),
            },
        }
    }
}

impl PartialEq for RowOrderStorage {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Explicit(a), Self::Explicit(b)) => a == b,
            (Self::Identity { n: a, .. }, Self::Identity { n: b, .. }) => a == b,
            (Self::Explicit(v), Self::Identity { n, .. })
            | (Self::Identity { n, .. }, Self::Explicit(v)) => {
                v.len() == *n && v.iter().enumerate().all(|(i, &r)| i == r)
            }
        }
    }
}

impl Eq for RowOrderStorage {}

/// Compact Compressed Sparse Row (CSR) representation of sorted row groups.
///
/// Uses at most 2 contiguous allocations (`row_order` and `offsets`) regardless of group count
/// `G`, and 1 allocation (`offsets` only) for presorted full-dataset `0..n` identity groupings
/// until a caller materializes `row_order()`.
///
/// Invariant: `offsets.len() == n_groups + 1`, `offsets[0] == 0`,
/// `*offsets.last().unwrap() == total_rows()`, and `offsets` is strictly increasing
/// (every group is non-empty).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowGroups {
    order: RowOrderStorage,
    offsets: Vec<usize>,
}

impl RowGroups {
    /// Empty group collection (0 groups, 0 rows).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            order: RowOrderStorage::Explicit(Vec::new()),
            offsets: vec![0],
        }
    }

    /// Single group containing `rows` (or empty when `rows.is_empty()`).
    #[must_use]
    pub fn from_single(rows: Vec<usize>) -> Self {
        if rows.is_empty() {
            Self::empty()
        } else {
            let n = rows.len();
            Self {
                order: RowOrderStorage::Explicit(rows),
                offsets: vec![0, n],
            }
        }
    }

    /// Construct from explicit `row_order` and CSR `offsets`.
    #[inline]
    pub(crate) fn from_raw_parts(row_order: Vec<usize>, offsets: Vec<usize>) -> Self {
        debug_assert!(!offsets.is_empty());
        debug_assert_eq!(offsets[0], 0);
        debug_assert_eq!(*offsets.last().unwrap(), row_order.len());
        debug_assert!(offsets.windows(2).all(|w| w[0] < w[1]));
        Self {
            order: RowOrderStorage::Explicit(row_order),
            offsets,
        }
    }

    /// Construct an identity-ordered `0..n` grouping without allocating an `8N`-byte `row_order`.
    #[inline]
    pub(crate) fn from_identity(n: usize, offsets: Vec<usize>) -> Self {
        if n == 0 {
            return Self::empty();
        }
        debug_assert!(!offsets.is_empty());
        debug_assert_eq!(offsets[0], 0);
        debug_assert_eq!(*offsets.last().unwrap(), n);
        debug_assert!(offsets.windows(2).all(|w| w[0] < w[1]));
        Self {
            order: RowOrderStorage::Identity {
                n,
                materialized: OnceLock::new(),
            },
            offsets,
        }
    }

    /// True if this grouping uses implicit `0..total_rows()` identity order without having
    /// allocated `row_order`.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        matches!(self.order, RowOrderStorage::Identity { .. })
    }

    /// True when the backing `row_order` vector is currently allocated (for allocation-free
    /// identity regression tests).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_materialized_row_order(&self) -> bool {
        match &self.order {
            RowOrderStorage::Explicit(_) => true,
            RowOrderStorage::Identity { materialized, .. } => materialized.get().is_some(),
        }
    }

    /// Number of non-empty groups.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Whether there are zero groups.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total number of rows across all groups.
    #[inline]
    #[must_use]
    pub fn total_rows(&self) -> usize {
        match &self.order {
            RowOrderStorage::Explicit(v) => v.len(),
            RowOrderStorage::Identity { n, .. } => *n,
        }
    }

    /// Slice of row indices belonging to group `idx`.
    #[inline]
    #[must_use]
    pub fn group(&self, idx: usize) -> &[usize] {
        let start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        &self.row_order()[start..end]
    }

    /// Number of rows in group `idx`.
    #[inline]
    #[must_use]
    pub fn group_len(&self, idx: usize) -> usize {
        self.offsets[idx + 1] - self.offsets[idx]
    }

    /// First row index in group `idx` (every group is guaranteed non-empty; zero allocation even
    /// on identity groupings).
    #[inline]
    #[must_use]
    pub fn first_row(&self, idx: usize) -> usize {
        let start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        debug_assert!(start < end);
        let _ = end;
        match &self.order {
            RowOrderStorage::Explicit(v) => v[start],
            RowOrderStorage::Identity { .. } => start,
        }
    }

    /// Last row index in group `idx` (every group is guaranteed non-empty; zero allocation even
    /// on identity groupings).
    #[inline]
    #[must_use]
    pub fn last_row(&self, idx: usize) -> usize {
        let _start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        debug_assert!(_start < end);
        match &self.order {
            RowOrderStorage::Explicit(v) => v[end - 1],
            RowOrderStorage::Identity { .. } => end - 1,
        }
    }

    /// `j`-th row index inside group `idx` (zero allocation even on identity groupings).
    #[inline]
    #[must_use]
    pub fn group_nth(&self, idx: usize, j: usize) -> usize {
        let start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        let len = end - start;
        assert!(
            j < len,
            "group_nth index {j} out of bounds for group {idx} of length {len}"
        );
        let pos = start + j;
        match &self.order {
            RowOrderStorage::Explicit(v) => v[pos],
            RowOrderStorage::Identity { .. } => pos,
        }
    }

    /// Underlying flat row-index buffer (lazily materializes `(0..n)` once on identity groupings).
    #[inline]
    #[must_use]
    pub fn row_order(&self) -> &[usize] {
        match &self.order {
            RowOrderStorage::Explicit(v) => v.as_slice(),
            RowOrderStorage::Identity { n, materialized } => {
                materialized.get_or_init(|| (0..*n).collect()).as_slice()
            }
        }
    }

    /// Underlying CSR offset array (`len == self.len() + 1`).
    #[inline]
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Sort the row indices inside every group in ascending order in place.
    pub fn sort_each_group_unstable(&mut self) {
        if let RowOrderStorage::Explicit(ref mut v) = self.order {
            for w in self.offsets.windows(2) {
                v[w[0]..w[1]].sort_unstable();
            }
        }
    }

    /// Borrowed iterator over every group's `&[usize]` slice.
    #[inline]
    #[must_use]
    pub fn iter(&self) -> RowGroupsIter<'_> {
        RowGroupsIter {
            groups: self,
            front: 0,
            back: self.len(),
        }
    }

    /// Parallel iterator over every group's `&[usize]` slice (must be called inside
    /// `crate::parallel::try_run_in_pool`).
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub fn par_iter(&self) -> impl rayon::prelude::IndexedParallelIterator<Item = &[usize]> + '_ {
        use rayon::prelude::*;
        (0..self.len()).into_par_iter().map(|i| self.group(i))
    }

    /// Materialize as `Vec<Vec<usize>>` (for test assertions and diagnostics).
    #[must_use]
    pub fn to_vecs(&self) -> Vec<Vec<usize>> {
        self.iter().map(<[usize]>::to_vec).collect()
    }
}

impl std::ops::Index<usize> for RowGroups {
    type Output = [usize];

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        self.group(idx)
    }
}

/// Iterator over `&[usize]` group slices of [`RowGroups`].
#[derive(Debug, Clone)]
pub struct RowGroupsIter<'a> {
    groups: &'a RowGroups,
    front: usize,
    back: usize,
}

impl<'a> Iterator for RowGroupsIter<'a> {
    type Item = &'a [usize];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let idx = self.front;
        self.front += 1;
        Some(self.groups.group(idx))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back - self.front;
        (rem, Some(rem))
    }
}

impl DoubleEndedIterator for RowGroupsIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        Some(self.groups.group(self.back))
    }
}

impl ExactSizeIterator for RowGroupsIter<'_> {}
impl std::iter::FusedIterator for RowGroupsIter<'_> {}

impl<'a> IntoIterator for &'a RowGroups {
    type Item = &'a [usize];
    type IntoIter = RowGroupsIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RowSource<'a> {
    All(usize),
    Slice(&'a [usize]),
}

impl RowSource<'_> {
    #[inline]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::All(n) => n,
            Self::Slice(s) => s.len(),
        }
    }

    #[inline]
    pub(crate) fn get(self, pos: usize) -> usize {
        match self {
            Self::All(_) => pos,
            Self::Slice(s) => s[pos],
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn build_sorted_offsets_par(
    n: usize,
    is_boundary: impl Fn(usize) -> bool + Sync,
) -> Vec<usize> {
    use rayon::prelude::*;
    if n == 0 {
        return vec![0];
    }
    if n == 1 {
        return vec![0, 1];
    }
    let chunk_size = crate::parallel::CHUNK_SIZE;
    let n_chunks = (n - 1).div_ceil(chunk_size);
    let chunks: Vec<Vec<usize>> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = 1 + chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n);
            let mut local = Vec::new();
            for pos in start..end {
                if is_boundary(pos) {
                    local.push(pos);
                }
            }
            local
        })
        .collect();
    let total_bounds: usize = chunks.iter().map(Vec::len).sum();
    let mut offsets = Vec::with_capacity(total_bounds + 2);
    offsets.push(0);
    for c in chunks {
        offsets.extend_from_slice(&c);
    }
    offsets.push(n);
    offsets
}

/// Zero-per-group-allocation serial CSR hash grouper (`O(N + G log G)`).
///
/// Used as the > 4B-row fallback; preserves exact ascending `pos` order inside every group.
pub(crate) fn group_unsorted_serial_by_key<K: Eq + std::hash::Hash + Ord + Copy>(
    rows: RowSource<'_>,
    key_at: impl Fn(usize) -> K,
) -> RowGroups {
    let n = rows.len();
    let use_u32 = n <= u32::MAX as usize;
    let mut index: HashMap<K, usize, FxBuildHasher> = HashMap::default();
    let mut key_counts: Vec<(K, usize)> = Vec::new();
    let mut pos_to_raw_gid_u32: Vec<u32> = Vec::with_capacity(if use_u32 { n } else { 0 });
    let mut pos_to_raw_gid_wide: Vec<usize> = Vec::with_capacity(if use_u32 { 0 } else { n });

    for pos in 0..n {
        let k = key_at(pos);
        let gid = if let Some(&g) = index.get(&k) {
            key_counts[g].1 += 1;
            g
        } else {
            let g = key_counts.len();
            index.insert(k, g);
            key_counts.push((k, 1));
            g
        };
        if use_u32 {
            pos_to_raw_gid_u32.push(gid as u32);
        } else {
            pos_to_raw_gid_wide.push(gid);
        }
    }

    let n_groups = key_counts.len();
    let mut sorted_raw_gids: Vec<usize> = (0..n_groups).collect();
    sorted_raw_gids.sort_unstable_by(|&a, &b| key_counts[a].0.cmp(&key_counts[b].0));

    let mut offsets = Vec::with_capacity(n_groups + 1);
    let mut cursor = vec![0usize; n_groups];
    let mut acc = 0usize;
    offsets.push(0);
    for &raw_gid in &sorted_raw_gids {
        cursor[raw_gid] = acc;
        acc += key_counts[raw_gid].1;
        offsets.push(acc);
    }

    let mut row_order = vec![0usize; n];
    if use_u32 {
        for (pos, &raw_gid) in pos_to_raw_gid_u32.iter().enumerate() {
            let slot = &mut cursor[raw_gid as usize];
            row_order[*slot] = rows.get(pos);
            *slot += 1;
        }
    } else {
        for (pos, &raw_gid) in pos_to_raw_gid_wide.iter().enumerate() {
            let slot = &mut cursor[raw_gid];
            row_order[*slot] = rows.get(pos);
            *slot += 1;
        }
    }
    RowGroups::from_raw_parts(row_order, offsets)
}

fn group_variables_source_sorted_with_threads(
    vars: &[StataVariable],
    col_indices: &[usize],
    rows: RowSource<'_>,
    threads: usize,
) -> RowGroups {
    sort_group::group_variables_source_sorted_impl(vars, col_indices, rows, threads)
}

/// Classification of every `StataDataset` mutator into structural vs non-structural changes
/// (the tokens `StataSession` folds into `structural_revision` / `dataset_revision`).
#[cfg(test)]
mod epoch_tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    enum Change {
        None,
        Data,
        Structure,
    }

    fn change(ds: &mut StataDataset, mutate: impl FnOnce(&mut StataDataset)) -> Change {
        let before = ds.epochs();
        mutate(ds);
        let after = ds.epochs();
        if after.structure() != before.structure() {
            assert_ne!(
                after.data(),
                before.data(),
                "structural changes renew data too"
            );
            Change::Structure
        } else if after.data() != before.data() {
            Change::Data
        } else {
            Change::None
        }
    }

    fn doubles(values: &[f64]) -> ColumnData {
        ColumnData::Double(values.iter().map(|&v| PackedDouble::finite(v)).collect())
    }

    fn sample() -> StataDataset {
        let mut ds = StataDataset::with_obs(3);
        ds.add_variable(StataVariable::new("x", doubles(&[3.0, 1.0, 2.0])))
            .unwrap();
        ds.add_variable(StataVariable::new(
            "s",
            ColumnData::fixed_strings(3, ["a", "b", "c"]),
        ))
        .unwrap();
        ds
    }

    /// Whoever writes cells gives them a new token, also without the calls after a `replace`.
    #[test]
    fn written_cells_have_a_new_epoch_at_once() {
        let mut ds = sample();
        let epochs = |ds: &StataDataset| -> Vec<u64> {
            ds.variables()
                .iter()
                .map(StataVariable::cells_epoch)
                .collect()
        };
        let before = epochs(&ds);
        let state = ds.variables[0].cells_state();
        ds.with_column_mut_and_refs(0, |_, column, _, _| *column = doubles(&[1.0, 2.0, 3.0]));
        let after = epochs(&ds);
        assert_ne!(after[0], before[0]);
        assert_eq!(after[1], before[1]);
        ds.cells_left_alone(0, state);
        assert_eq!(epochs(&ds), before);
    }

    #[test]
    fn values_and_metadata_are_data_changes() {
        let mut ds = sample();
        let num = |v: f64| StataValue::Numeric(StataNum::Finite(v));
        assert_eq!(
            change(&mut ds, |d| d.set_cell("x", 0, num(9.0)).unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d
                .replace_variable_data("x", doubles(&[1.0, 2.0, 3.0]))
                .unwrap()),
            Change::Data
        );
        // Same-kind promotion (double -> float here, or str1 -> str5) is not structural.
        assert_eq!(
            change(&mut ds, |d| {
                d.replace_variable_data(
                    "x",
                    ColumnData::Float(vec![PackedFloat::finite(1.0); 3].into()),
                )
                .unwrap();
            }),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.replace_variable_data("s", ColumnData::fixed_strings(5, ["abcde", "b", "c"]))
                    .unwrap();
            }),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d.set_dataset_label(Some("l".into()))),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d
                .set_variable_label("x", Some("lab".into()))
                .unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d.set_variable_format("x", "%9.2f").unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d
                .set_variable_value_label("x", Some("vl".into()))
                .unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d
                .define_value_label("vl", BTreeMap::from([(1, "one".into())]))),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.value_labels_mut();
            }),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d.set_characteristic("x", "note", "n")),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.characteristics_mut();
            }),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_characteristic("x", "note");
            }),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_characteristic("x", "absent");
            }),
            Change::None
        );
        assert_eq!(
            change(&mut ds, |d| d.set_ts_var(Some("x".into()))),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d.set_sort_keys(vec!["x".into()])),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d.set_sort_keys(vec!["x".into()])),
            Change::None
        );
        assert_eq!(
            change(&mut ds, |d| d
                .set_active_sample(Some(vec![true; 3]))
                .unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d
                .set_stored_sample("m", vec![false; 3])
                .unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| d
                .set_stored_sample_tristate("t", &[None; 3])
                .unwrap()),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_stored_sample("m");
            }),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_stored_sample("m");
            }),
            Change::None
        );
        assert_eq!(
            change(&mut ds, StataDataset::clear_stored_samples),
            Change::Data
        );
        assert_eq!(
            change(&mut ds, StataDataset::clear_stored_samples),
            Change::None
        );
        assert_eq!(change(&mut ds, StataDataset::mark_clean), Change::None);
        assert_eq!(
            change(&mut ds, StataDataset::mark_data_changed),
            Change::Data
        );
    }

    #[test]
    fn row_and_variable_changes_are_structural() {
        let mut ds = sample();
        assert_eq!(
            change(&mut ds, |d| {
                d.add_variable(StataVariable::new("y", doubles(&[0.0; 3])))
                    .unwrap();
            }),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| d.rename_variable("y", "z").unwrap()),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| d.rename_variable("z", "z").unwrap()),
            Change::None
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_variable("z").unwrap();
            }),
            Change::Structure
        );
        // Numeric <-> string storage is a structural change; so is an explicit retype.
        assert_eq!(
            change(&mut ds, |d| {
                d.replace_variable_data("x", ColumnData::fixed_strings(1, ["3", "1", "2"]))
                    .unwrap();
            }),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.recast_variable_data("s", ColumnData::fixed_strings(4, ["a", "b", "c"]))
                    .unwrap();
            }),
            Change::Structure
        );
        // Sorting is structural even when the permutation is the identity, and so are
        // `drop`/`keep` row filters even when every row survives.
        assert_eq!(
            change(&mut ds, |d| d.permute_rows(&[0, 1, 2]).unwrap()),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| d.permute_rows(&[2, 0, 1]).unwrap()),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| d.retain_rows(&[true; 3]).unwrap()),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| d.retain_rows(&[true, false, true]).unwrap()),
            Change::Structure
        );
        assert_eq!(
            change(&mut ds, |d| d.set_obs(5).unwrap()),
            Change::Structure
        );
        assert_eq!(change(&mut ds, |d| d.set_obs(5).unwrap()), Change::None);
        assert_eq!(
            change(&mut ds, StataDataset::mark_structure_changed),
            Change::Structure
        );
        // Failed mutations change nothing.
        assert_eq!(
            change(&mut ds, |d| {
                d.permute_rows(&[0]).unwrap_err();
            }),
            Change::None
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.set_obs(1).unwrap_err();
            }),
            Change::None
        );
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_variable("absent").unwrap_err();
            }),
            Change::None
        );
    }

    #[test]
    fn rows_selected_when_read_are_the_rows_selected_at_once() {
        let mut ds = sample();
        ds.set_sort_keys(vec!["x".into()]);
        ds.set_characteristic("x", "note", "kept");
        let rows = vec![2, 0, 0, 1, 2];
        let selected = ds.select_rows(&rows).unwrap();
        let mut later = ds.select_rows_when_read(rows).unwrap();
        assert!(later.names_of_copied_columns().is_empty());
        assert_eq!(later.n_obs(), 5);
        assert_eq!(later.variable("x").unwrap().len(), 5);
        let _ = later.variable("x").unwrap().data();
        assert_eq!(later.names_of_copied_columns(), ["x"]);
        assert_eq!(later, selected);

        // A change stays out of the data the rows come from, and of clones.
        let before = later.clone();
        later
            .set_cell("x", 1, StataValue::Numeric(StataNum::Finite(99.0)))
            .unwrap();
        assert_ne!(later, selected);
        assert_eq!(before, selected);
        assert_eq!(ds.select_rows(&[2, 0, 0, 1, 2]).unwrap(), selected);

        let error = ds.select_rows_when_read(vec![0, 3]).unwrap_err();
        assert_eq!(error, ds.select_rows(&[0, 3]).unwrap_err());
    }

    #[test]
    fn epochs_identify_values_but_never_affect_equality_or_serialization() {
        let a = sample();
        let b = sample();
        // Independently built datasets with equal contents: equal, but distinct epochs.
        assert_eq!(a, b);
        assert_ne!(a.epochs(), b.epochs());
        assert_ne!(StataDataset::new().epochs(), StataDataset::new().epochs());
        // A clone shares its source's epochs until either is mutated.
        let mut c = a.clone();
        assert_eq!(c.epochs(), a.epochs());
        c.mark_data_changed();
        assert_eq!(c.epochs().structure(), a.epochs().structure());
        assert_ne!(c.epochs().data(), a.epochs().data());
        assert_eq!(c, a);
        // Derived rows are a new value.
        let picked = a.select_rows(&[1, 0]).unwrap();
        assert_ne!(picked.epochs().structure(), a.epochs().structure());
        // Epochs are not serialized; a deserialized dataset is a new value.
        let json = serde_json::to_string(&a).unwrap();
        assert!(!json.contains("epochs"));
        let back: StataDataset = serde_json::from_str(&json).unwrap();
        assert_eq!(back, a);
        assert_ne!(back.epochs(), a.epochs());
        assert!(format!("{a:?}").contains("EpochStamp"));
        assert_eq!(back.variable_index("x"), Some(0));
        assert_eq!(back.variable_index("s"), Some(1));
        assert_eq!(back.variable("s").map(|v| v.name.as_str()), Some("s"));
    }

    #[test]
    fn cow_columns_name_index_and_bulk_remove_invariants() {
        let mut ds = sample();
        ds.add_variable(StataVariable::new("y", doubles(&[4.0, 5.0, 6.0])))
            .unwrap();
        ds.add_variable(StataVariable::new("z", doubles(&[7.0, 8.0, 9.0])))
            .unwrap();
        ds.set_sort_keys(vec!["x".into(), "y".into(), "z".into()]);
        ds.set_characteristic("y", "note", "dropme");
        ds.set_characteristic("z", "note", "keepme");

        // Cloning shares Arc<ColumnData> buffers until a column is mutated.
        let mut cloned = ds.clone();
        assert!(Arc::ptr_eq(
            &ds.variable("x").unwrap().data_arc(),
            &cloned.variable("x").unwrap().data_arc()
        ));
        assert!(Arc::ptr_eq(
            &ds.variable("y").unwrap().data_arc(),
            &cloned.variable("y").unwrap().data_arc()
        ));
        cloned
            .set_cell("x", 0, StataValue::Numeric(StataNum::Finite(99.0)))
            .unwrap();
        assert!(!Arc::ptr_eq(
            &ds.variable("x").unwrap().data_arc(),
            &cloned.variable("x").unwrap().data_arc()
        ));
        assert!(Arc::ptr_eq(
            &ds.variable("y").unwrap().data_arc(),
            &cloned.variable("y").unwrap().data_arc()
        ));
        assert_eq!(
            ds.variable("x").unwrap().data().get_num(0),
            Some(StataNum::Finite(3.0))
        );

        // Bulk remove preserves sort-key prefix, cleans characteristics, updates name_index,
        // and classifies as structural.
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_variables(&["s".into(), "y".into()]).unwrap();
            }),
            Change::Structure
        );
        assert_eq!(ds.n_vars(), 2);
        assert_eq!(ds.variable_index("x"), Some(0));
        assert_eq!(ds.variable_index("z"), Some(1));
        assert_eq!(ds.variable_index("s"), None);
        assert_eq!(ds.variable_index("y"), None);
        assert_eq!(ds.sort_keys(), &["x".to_string()]);
        assert_eq!(ds.characteristic("y", "note"), None);
        assert_eq!(ds.characteristic("z", "note"), Some("keepme"));

        // Failed bulk remove leaves dataset untouched.
        assert_eq!(
            change(&mut ds, |d| {
                d.remove_variables(&["x".into(), "missing_var".into()])
                    .unwrap_err();
            }),
            Change::None
        );
        assert_eq!(ds.n_vars(), 2);

        // Dropping remaining variables resets n_obs and clears sort_keys.
        ds.remove_variables(&["x".into(), "z".into()]).unwrap();
        assert_eq!(ds.n_vars(), 0);
        assert_eq!(ds.n_obs(), 0);
        assert!(ds.sort_keys().is_empty());
    }

    /// A name finds its variable after any mix of changes, also in a copy that shared the index.
    #[test]
    fn names_are_found_after_any_mix_of_changes() {
        let mut state = 7_u64;
        let mut random = |below: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005);
            state = state.wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        let name = |number: usize| format!("v{number}");
        let mut pair = [0, 1].map(|_| (StataDataset::with_obs(2), Vec::<String>::new()));
        for step in 0..4_000 {
            if step % 50 == 0 {
                pair[1] = pair[0].clone();
            }
            let (ds, names) = &mut pair[random(2)];
            let new = name(random(40));
            let taken = names.contains(&new);
            match random(7) {
                3 if !names.is_empty() => {
                    let old = names.remove(random(names.len()));
                    assert_eq!(ds.remove_variable(&old).unwrap().name, old);
                }
                4 => {
                    let share = random(10);
                    let (dropped, kept): (Vec<String>, Vec<String>) =
                        names.drain(..).partition(|_| random(10) < share);
                    ds.remove_variables(&dropped).unwrap();
                    *names = kept;
                }
                5 if !names.is_empty() => {
                    for _ in 0..random(4) {
                        let moved = names.remove(random(names.len()));
                        names.insert(random(names.len() + 1), moved);
                    }
                    ds.reorder_variables(names).unwrap();
                }
                6 if !names.is_empty() && !taken => {
                    let place = random(names.len());
                    ds.rename_variable(&names[place], &new).unwrap();
                    names[place] = new;
                }
                _ => {
                    let cells = doubles(&vec![0.0; ds.n_obs()]);
                    let added = ds.add_variable(StataVariable::new(&new, cells));
                    assert_eq!(added.is_err(), taken);
                    if !taken {
                        names.push(new);
                    }
                }
            }
            let present: Vec<&String> = ds.variables().iter().map(|var| &var.name).collect();
            assert_eq!(present, names.iter().collect::<Vec<_>>());
            for name in (0..40).map(name) {
                let place = names.iter().position(|other| *other == name);
                assert_eq!(ds.variable_index(&name), place, "{name} in step {step}");
            }
        }
    }

    #[test]
    fn chosen_rows_keep_their_marks_in_stored_samples() {
        let mut ds = StataDataset::with_obs(40);
        let marks: Vec<Option<bool>> = (0..40)
            .map(|row| (row % 7 != 2).then_some(row % 2 == 0))
            .collect();
        ds.set_stored_sample_tristate("some", &marks).unwrap();
        ds.set_stored_sample("full", vec![true; 40]).unwrap();
        ds.set_obs(50).unwrap();
        for rows in [
            vec![],
            vec![0, 1],
            vec![45, 2, 2, 7],
            (0..50).rev().collect(),
        ] {
            let chosen = ds.select_rows(&rows).unwrap();
            let later = ds.select_rows_when_read(rows.clone()).unwrap();
            let more = ds.expand_rows_with_threads(&rows, 1).unwrap();
            for name in ["some", "full"] {
                let marks = ds.stored_sample_tristate(name).unwrap();
                let of_rows: Vec<_> = rows.iter().map(|&row| marks[row]).collect();
                for out in [&chosen, &later] {
                    assert_eq!(out.stored_sample_tristate(name).as_ref(), Some(&of_rows));
                    let any_missing = out.stored_sample_missing.contains_key(name);
                    assert_eq!(any_missing, of_rows.contains(&None), "{name} {rows:?}");
                }
                let all = [marks, of_rows].concat();
                assert_eq!(more.stored_sample_tristate(name), Some(all));
            }
        }
    }

    #[test]
    fn stored_samples_of_picked_and_added_rows() {
        let mut ds = StataDataset::with_obs(9);
        let some: Vec<_> = (0..9)
            .map(|row| (row % 4 != 2).then_some(row % 2 == 0))
            .collect();
        ds.set_stored_sample_tristate("some", &some).unwrap();
        ds.set_stored_sample("full", vec![true; 9]).unwrap();
        let samples = ds.shared_stored_samples();
        for rows in [
            vec![],
            vec![Some(8), Some(0), Some(0)],
            vec![None, Some(2), Some(3)],
        ] {
            let mut out = StataDataset::with_obs(rows.len());
            out.set_stored_samples(samples.pick(&rows)).unwrap();
            for name in ["some", "full"] {
                let marks = ds.stored_sample_tristate(name).unwrap();
                let marks: Vec<_> = rows.iter().map(|row| row.and_then(|r| marks[r])).collect();
                assert_eq!(out.stored_sample_tristate(name).as_ref(), Some(&marks));
                let any_missing = out.stored_sample_missing.contains_key(name);
                assert_eq!(any_missing, marks.contains(&None), "{name} {rows:?}");
            }
        }
        let mut more = samples.clone();
        more.add_rows(9, 11);
        let mut out = StataDataset::with_obs(11);
        out.set_stored_samples(more).unwrap();
        let longer: Vec<_> = some.iter().copied().chain([None, None]).collect();
        assert_eq!(out.stored_sample_tristate("some"), Some(longer));
        assert_eq!(ds.stored_sample_tristate("some"), Some(some));
        assert!(out.set_stored_samples(samples).is_err());
    }

    /// `preserve`, `by` and the like copy the dataset for each step: the copy of what does not
    /// change is free, and a change of one of them is not seen in the other.
    #[test]
    fn copies_share_labels_notes_and_names_until_one_changes() {
        let mut ds = StataDataset::with_obs(3);
        for name in ["a", "b"] {
            let mut var =
                StataVariable::new(name, ColumnData::empty_of_type(StataStorageType::Byte, 3));
            var.label = Some(format!("label of {name}"));
            ds.add_variable(var).unwrap();
            ds.set_characteristic_bytes(name, "note1", b"caf\xe9".to_vec());
        }
        ds.define_value_label_raw("yes", BTreeMap::from([(1, b"caf\xe9".to_vec())]));
        ds.set_stored_sample("model", vec![true; 3]).unwrap();
        ds.set_active_sample(Some(vec![true; 3])).unwrap();

        let shares = |copy: &StataDataset| {
            let samples = copy.active_sample.iter().zip(&ds.active_sample);
            [
                copy.value_labels.is_shared_with(&ds.value_labels),
                copy.value_label_bytes.is_shared_with(&ds.value_label_bytes),
                copy.characteristics.is_shared_with(&ds.characteristics),
                copy.characteristic_bytes
                    .is_shared_with(&ds.characteristic_bytes),
                copy.stored_samples.is_shared_with(&ds.stored_samples),
                samples
                    .into_iter()
                    .all(|(copy, own)| copy.is_shared_with(own)),
                copy.variables[0].meta.is_shared_with(&ds.variables[0].meta),
                copy.variables[1].meta.is_shared_with(&ds.variables[1].meta),
            ]
        };
        let mut copy = ds.clone();
        assert_eq!(shares(&copy), [true; 8]);
        // Statements that find nothing to change.
        copy.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_PANEL, "");
        copy.remove_characteristic("a", "note2");
        copy.remove_value_label("no");
        copy.remove_stored_sample("other");
        assert_eq!(shares(&copy), [true; 8]);

        let rows = ds.select_rows(&[2, 0]).unwrap();
        assert_eq!(shares(&rows)[..4], [true; 4]);
        assert_eq!(shares(&rows)[6..], [true; 2]);

        copy.rename_variable("a", "c").unwrap();
        assert_eq!(shares(&copy)[2..4], [false; 2]);
        assert_eq!(shares(&copy)[6..], [false, true]);
        assert_eq!(
            copy.characteristic_raw_bytes("c", "note1"),
            Some(&b"caf\xe9"[..])
        );
        assert_eq!(copy.characteristic_raw_bytes("a", "note1"), None);
        copy.variables[1].label = None;
        copy.define_value_label("yes", BTreeMap::new());
        copy.remove_variable("b").unwrap();
        assert_eq!(copy.characteristics().len(), 1);

        assert_eq!(
            ds.characteristic_raw_bytes("a", "note1"),
            Some(&b"caf\xe9"[..])
        );
        assert_eq!(ds.characteristics().len(), 2);
        assert_eq!(ds.value_label_entry_bytes("yes", 1), Some(&b"caf\xe9"[..]));
        assert_eq!(
            ds.variable("a").unwrap().label.as_deref(),
            Some("label of a")
        );
        assert_eq!(
            ds.variable("b").unwrap().label.as_deref(),
            Some("label of b")
        );
    }

    /// Copies behind the present cells give the dataset that gathering all rows gives, and a dataset
    /// that shares the columns keeps its own rows.
    #[test]
    fn copies_of_a_few_rows_equal_a_new_dataset() {
        use StataStorageType::{Byte, Double, Float, Int, Long, Str, StrL};
        for n in [8, 100, 40_000] {
            let mut ds = StataDataset::with_obs(n);
            for storage in [Byte, Int, Long, Float, Double, Str(3), Str(40), StrL] {
                let mut cells = ColumnData::empty_of_type(storage, n);
                for row in 0..n {
                    let value = match (storage.is_numeric(), row % 5) {
                        (true, 0) => {
                            StataValue::Numeric(StataNum::Missing(StataMissing::ALL[row % 27]))
                        }
                        (true, _) => StataValue::Numeric(StataNum::Finite((row % 90) as f64)),
                        (false, 0) => continue,
                        (false, 1) => StataValue::StrBytes(vec![0xff, b'a']),
                        (false, _) => StataValue::Str(format!("é{row}")),
                    };
                    cells.set_value(row, value).unwrap();
                }
                let name = format!("v{}", ds.n_vars());
                ds.add_variable(StataVariable::new(name, cells)).unwrap();
            }
            let whole = doubles(&vec![1.0; n]);
            ds.add_variable(StataVariable::new("whole", whole)).unwrap();
            ds.set_sort_keys(vec!["v1".into()]);
            ds.set_characteristic("v2", "note1", "about v2");
            ds.set_active_sample(Some((0..n).map(|row| row % 3 == 0).collect()))
                .unwrap();
            let stored: Vec<Option<bool>> = (0..n)
                .map(|row| (row % 7 != 2).then_some(row % 2 == 0))
                .collect();
            ds.set_stored_sample_tristate("some", &stored).unwrap();
            ds.set_stored_sample("full", vec![true; n]).unwrap();
            for threads in [1, 4] {
                for rows in [vec![0], vec![n - 1, 3, 3], (0..n / 8).collect(), vec![2; n]] {
                    ds.mark_clean();
                    let before = ds.clone();
                    let expected = ds.expand_rows_with_threads(&rows, threads).unwrap();
                    // The first time the columns are shared with `before`, the second time not.
                    for shared in [true, false] {
                        let mut grown = ds.clone();
                        if !shared {
                            for var in &mut grown.variables {
                                Arc::make_mut(&mut var.data);
                            }
                        }
                        assert_eq!(
                            change(&mut grown, |d| {
                                d.append_copies_with_threads(&rows, threads).unwrap();
                            }),
                            Change::Structure
                        );
                        assert!(grown == expected, "{n} rows and {} copies", rows.len());
                        assert!(grown.is_dirty() && grown.sort_keys().is_empty());
                        for (new, old) in grown.variables().iter().zip(expected.variables()) {
                            let missing = |var: &StataVariable| var.data().has_any_missing();
                            assert_eq!(missing(new), missing(old), "{}", new.name);
                            assert!(new.data().validate().is_ok());
                        }
                        assert!(ds == before);
                    }
                }
            }
            let bad = ds.append_copies_with_threads(&[n], 1);
            assert_eq!(bad.unwrap_err().rc(), 198);
        }
    }

    /// Only the positions change, and no column is read or stamped again: cached row orders stay
    /// valid, so reordering costs one step per variable whatever the number of rows.
    #[test]
    fn reorder_moves_positions_and_nothing_else() {
        let mut ds = sample();
        for (name, label) in [("y", "why"), ("z", "zed")] {
            let mut var = StataVariable::new(name, doubles(&[4.0, 5.0, 6.0]));
            var.label = Some(label.into());
            ds.add_variable(var).unwrap();
        }
        ds.set_sort_keys(vec!["y".into(), "x".into()]);
        ds.set_characteristic("z", "note", "about z");
        ds.set_characteristic_bytes("s", "raw", vec![200, 1]);
        ds.set_ts_var(Some("x".into()));
        ds.set_stored_sample("m", vec![true, false, true]).unwrap();
        ds.mark_clean();
        let before = ds.clone();
        let names = |ds: &StataDataset| -> Vec<String> {
            ds.variables().iter().map(|v| v.name.clone()).collect()
        };
        assert_eq!(names(&ds), ["x", "s", "y", "z"]);

        let order: Vec<String> = ["z", "x", "s", "y"].map(String::from).to_vec();
        assert_eq!(
            change(&mut ds, |d| d.reorder_variables(&order).unwrap()),
            Change::Structure
        );
        assert_eq!(names(&ds), order);
        for (idx, name) in order.iter().enumerate() {
            assert_eq!(ds.variable_index(name), Some(idx));
            let (new, old) = (ds.variable(name).unwrap(), before.variable(name).unwrap());
            assert_eq!(new, old);
            assert!(Arc::ptr_eq(&new.data_arc(), &old.data_arc()));
            assert_eq!(new.col_epoch.0, old.col_epoch.0, "{name} was added again");
        }
        assert!(!ds.is_dirty());
        // Back in the old order, the whole dataset is what it was.
        ds.reorder_variables(&names(&before)).unwrap();
        assert!(ds == before);

        // The current order is no change, and a list that is no permutation changes nothing.
        assert_eq!(
            change(&mut ds, |d| d.reorder_variables(&names(&before)).unwrap()),
            Change::None
        );
        for bad in [
            &["z", "x", "s"][..],
            &["z", "x", "s", "s"],
            &["z", "x", "s", "q"],
        ] {
            let bad: Vec<String> = bad.iter().map(|n| (*n).to_string()).collect();
            assert_eq!(ds.reorder_variables(&bad).unwrap_err().rc(), 111);
        }
        assert!(ds == before);
    }

    #[test]
    fn sort_order_and_radix_preserve_stability_and_presorted_skip() {
        let n = 5000usize;
        let mut keys = PackedCol::with_capacity(n);
        let mut seq = PackedCol::with_capacity(n);
        let mut state = 0x1234_5678_9abc_def0u64;
        for i in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let cell = match i % 25 {
                0 => PackedDouble::MISSING_DOT,
                1 => PackedDouble::missing(StataMissing::Z),
                2 => PackedDouble::missing(StataMissing::A),
                3 => PackedDouble::finite(-0.0),
                4 => PackedDouble::finite(0.0),
                _ => PackedDouble::finite(((state >> 48) as i64 % 50 - 25) as f64),
            };
            keys.push(cell);
            seq.push(PackedDouble::finite(i as f64));
        }
        let mut ds = StataDataset::with_obs(n);
        ds.add_variable(StataVariable::new("k", ColumnData::Double(keys)))
            .unwrap();
        ds.add_variable(StataVariable::new("seq", ColumnData::Double(seq)))
            .unwrap();
        let mut expected: Vec<usize> = (0..n).collect();
        expected.sort_by(|&a, &b| ds.variables()[0].data().cmp_rows(a, b));
        let perm = ds.sort_order_for_keys(&[0], 0, n).expect("unsorted");
        assert_eq!(perm, expected);

        ds.permute_rows_unchecked(&perm);
        assert!(ds.sort_order_for_keys(&[0], 0, n).is_none());
        // Stability: equal keys keep ascending `seq`.
        for row in 1..n {
            let ord = ds.variables()[0].data().cmp_rows(row - 1, row);
            assert_ne!(ord, std::cmp::Ordering::Greater);
            if ord == std::cmp::Ordering::Equal {
                assert_eq!(
                    ds.variables()[1].data().cmp_rows(row - 1, row),
                    std::cmp::Ordering::Less
                );
            }
        }
    }

    #[test]
    fn group_rows_sorted_matches_reference_across_all_paths() {
        let mut ds = StataDataset::with_obs(8);
        ds.add_variable(StataVariable::new(
            "g1",
            ColumnData::Double(
                vec![
                    PackedDouble::finite(2.0),
                    PackedDouble::MISSING_DOT,
                    PackedDouble::finite(-0.0),
                    PackedDouble::finite(2.0),
                    PackedDouble::finite(0.0),
                    PackedDouble::missing(StataMissing::A),
                    PackedDouble::MISSING_DOT,
                    PackedDouble::finite(-1.0),
                ]
                .into(),
            ),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new(
            "g2",
            ColumnData::Byte(
                vec![
                    PackedByte::finite(2),
                    PackedByte::finite(1),
                    PackedByte::finite(1),
                    PackedByte::finite(1),
                    PackedByte::finite(1),
                    PackedByte::finite(1),
                    PackedByte::finite(1),
                    PackedByte::finite(1),
                ]
                .into(),
            ),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new(
            "s",
            ColumnData::fixed_strings(4, ["b", "a", "b", "a", "", "a", "a", "c"]),
        ))
        .unwrap();

        let all: Vec<usize> = (0..8).collect();
        // Single numeric
        assert_eq!(
            ds.group_rows_sorted(&[0], &all).to_vecs(),
            vec![vec![7], vec![2, 4], vec![0, 3], vec![1, 6], vec![5]]
        );
        // Single string
        assert_eq!(
            ds.group_rows_sorted(&[2], &all).to_vecs(),
            vec![vec![4], vec![1, 3, 5, 6], vec![0, 2], vec![7]]
        );
        // Two numeric
        assert_eq!(
            ds.group_rows_sorted(&[0, 1], &all).to_vecs(),
            vec![vec![7], vec![2, 4], vec![3], vec![0], vec![1, 6], vec![5]]
        );
        // Multi-column mixed numeric + string
        assert_eq!(
            ds.group_rows_sorted(&[0, 1, 2], &all).to_vecs(),
            vec![
                vec![7],
                vec![4],
                vec![2],
                vec![3],
                vec![0],
                vec![1, 6],
                vec![5]
            ]
        );
        // `group_all_rows_sorted_with_threads` matches `group_rows_sorted` across all paths.
        for cols in [&[0][..], &[2][..], &[0, 1][..], &[0, 1, 2][..]] {
            assert_eq!(
                ds.group_all_rows_sorted_with_threads(cols, 1),
                ds.group_rows_sorted(cols, &all)
            );
        }
    }

    #[test]
    fn row_groups_parallel_is_bit_identical_to_serial_across_all_paths() {
        // Exceed PARALLEL_GROUP_THRESHOLD (32_768) so both sorted and unsorted parallel CSR
        // builders run and are cross-checked against `threads == 1`.
        let n = 40_000usize;
        let mut ds = StataDataset::with_obs(n);
        let k_long: Vec<PackedLong> = (0..n)
            .map(|i| PackedLong::finite(((i * 7919 + 13) % 5000) as i32))
            .collect();
        let k_double: Vec<PackedDouble> = (0..n)
            .map(|i| match i % 29 {
                0 => PackedDouble::MISSING_DOT,
                1 => PackedDouble::missing(StataMissing::A),
                _ => PackedDouble::finite((((i * 3571) % 2000) as f64) * 0.25),
            })
            .collect();
        let k_sorted: Vec<PackedLong> =
            (0..n).map(|i| PackedLong::finite((i / 7) as i32)).collect();
        let k_str =
            ColumnData::fixed_strings(8, (0..n).map(|i| format!("k{:04}", (i * 1009) % 1500)));
        ds.add_variable(StataVariable::new("kl", ColumnData::Long(k_long.into())))
            .unwrap();
        ds.add_variable(StataVariable::new(
            "kd",
            ColumnData::Double(k_double.into()),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new("ks", ColumnData::Long(k_sorted.into())))
            .unwrap();
        ds.add_variable(StataVariable::new("s", k_str)).unwrap();

        for cols in [
            &[0][..],       // single u32-key numeric unsorted
            &[1][..],       // single double unsorted with missings
            &[2][..],       // single numeric already sorted
            &[3][..],       // single string unsorted
            &[0, 2][..],    // two u32-key numeric unsorted
            &[0, 1][..],    // two numeric (long + double) unsorted
            &[0, 1, 3][..], // multi-column mixed numeric + string
        ] {
            let g1 = ds.group_all_rows_sorted_with_threads(cols, 1);
            let g4 = ds.group_all_rows_sorted_with_threads(cols, 4);
            assert_eq!(g1, g4, "1t vs 4t mismatch for cols={cols:?}");
            assert_eq!(g1.total_rows(), n);
            let mut seen = vec![false; n];
            for grp in &g1 {
                assert!(!grp.is_empty());
                assert!(grp.windows(2).all(|w| w[0] < w[1]));
                for &r in grp {
                    assert!(!seen[r]);
                    seen[r] = true;
                }
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }

    #[test]
    fn gather_merged_column_and_update_match_cast_gather_choose() {
        let m_num = ColumnData::Int(
            vec![
                PackedInt::finite(10),
                PackedInt::MISSING_DOT,
                PackedInt::missing(StataMissing::A),
                PackedInt::finite(40),
            ]
            .into(),
        );
        let u_num = ColumnData::Double(
            vec![
                PackedDouble::finite(10.0),
                PackedDouble::finite(20.5),
                PackedDouble::missing(StataMissing::B),
                PackedDouble::finite(99.0),
            ]
            .into(),
        );
        let m_rows = [Some(0), Some(1), Some(2), Some(3), None, Some(0)];
        let u_rows = [Some(0), Some(1), Some(2), Some(3), Some(1), None];
        let target = promote_storage_types(m_num.storage_type(), u_num.storage_type()).unwrap();

        let fused = gather_merged_column(&m_num, Some(&u_num), &m_rows, &u_rows, target).unwrap();
        let m_cast = gather_column(&cast_column(&m_num, target).unwrap(), &m_rows);
        let u_cast = gather_column(&cast_column(&u_num, target).unwrap(), &u_rows);
        let take_u: Vec<bool> = m_rows.iter().map(Option::is_none).collect();
        let reference = choose_rows(&m_cast, &u_cast, &take_u).unwrap();
        assert_eq!(fused, reference);

        // Update + replace (including extended missing `.a` -> `.b` and conflict `40` -> `99`).
        let mut updated = vec![false; m_rows.len()];
        let mut conflict = vec![false; m_rows.len()];
        let upd_col = gather_merged_column_update(
            &m_num,
            Some(&u_num),
            &m_rows,
            &u_rows,
            target,
            true,
            &mut updated,
            &mut conflict,
        )
        .unwrap();
        assert_eq!(updated, vec![false, true, true, false, false, false]);
        assert_eq!(conflict, vec![false, false, false, true, false, false]);
        assert_eq!(upd_col.get_num(0), Some(StataNum::Finite(10.0)));
        assert_eq!(upd_col.get_num(1), Some(StataNum::Finite(20.5)));
        assert_eq!(upd_col.get_num(2), Some(StataNum::Missing(StataMissing::B)));
        assert_eq!(upd_col.get_num(3), Some(StataNum::Finite(99.0)));
        assert_eq!(upd_col.get_num(4), Some(StataNum::Finite(20.5)));
        assert_eq!(upd_col.get_num(5), Some(StataNum::Finite(10.0)));
    }

    #[test]
    fn presorted_row_groups_avoids_materializing_row_order_until_slice_access() {
        let n = 40_000usize;
        let mut ds = StataDataset::with_obs(n);
        let id: Vec<PackedLong> = (0..n).map(|i| PackedLong::finite((i / 5) as i32)).collect();
        let t: Vec<PackedInt> = (0..n).map(|i| PackedInt::finite((i % 5) as i16)).collect();
        let s = ColumnData::fixed_strings(12, (0..n).map(|i| format!("G{:08}", i / 5)));
        ds.add_variable(StataVariable::new("id", ColumnData::Long(id.into())))
            .unwrap();
        ds.add_variable(StataVariable::new("t", ColumnData::Int(t.into())))
            .unwrap();
        ds.add_variable(StataVariable::new("s", s)).unwrap();

        for threads in [1usize, 4] {
            for cols in [&[][..], &[0][..], &[0, 1][..], &[2][..], &[0, 2][..]] {
                let mut g = ds.group_all_rows_sorted_with_threads(cols, threads);
                assert!(g.is_identity(), "expected identity for cols={cols:?}");
                assert!(
                    !g.has_materialized_row_order(),
                    "presorted RowGroups must not allocate row_order eagerly"
                );
                assert_eq!(g.total_rows(), n);
                assert_eq!(g.first_row(0), 0);
                assert_eq!(g.last_row(g.len() - 1), n - 1);
                assert_eq!(g.group_nth(0, 0), 0);
                g.sort_each_group_unstable();
                let cloned = g.clone();
                assert_eq!(g, cloned);
                assert!(!g.has_materialized_row_order());
                assert!(!cloned.has_materialized_row_order());

                // Accessing a slice materializes lazily with exact `0..n` contents.
                assert_eq!(g.group(0)[0], 0);
                assert!(g.has_materialized_row_order());
                assert_eq!(g, cloned);
                assert!(!cloned.has_materialized_row_order());
            }
        }
    }

    #[test]
    fn verified_sort_cache_o1_fast_path_is_fail_closed() {
        let mut ds = StataDataset::with_obs(5);
        ds.add_variable(StataVariable::new(
            "a",
            ColumnData::Long(
                [1, 1, 2, 2, 3]
                    .into_iter()
                    .map(PackedLong::finite)
                    .collect(),
            ),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new(
            "b",
            ColumnData::Long(
                [10, 20, 10, 20, 10]
                    .into_iter()
                    .map(PackedLong::finite)
                    .collect(),
            ),
        ))
        .unwrap();
        ds.add_variable(StataVariable::new(
            "c",
            ColumnData::Long(
                [5, 1, 2, 3, 0]
                    .into_iter()
                    .map(PackedLong::finite)
                    .collect(),
            ),
        ))
        .unwrap();

        // Unverified `set_sort_keys` never grants the O(1) verified fast path.
        ds.set_sort_keys(vec!["a".into(), "b".into()]);
        assert!(!ds.is_verified_sorted_by_indices(&[0]));
        assert!(!ds.is_verified_sorted_by_indices(&[0, 1]));

        // Subrange `sort_order_for_keys` returning `None` (`c[1..4] == [1, 2, 3]`) must NOT mark
        // the full dataset verified.
        assert!(ds.sort_order_for_keys_with_threads(&[2], 1, 4, 1).is_none());
        assert!(!ds.is_verified_sorted_by_indices(&[2]));
        assert!(ds.sort_order_for_keys_with_threads(&[2], 0, 5, 1).is_some());

        // Full-dataset scan proving sortedness populates the verified cache.
        assert!(
            ds.sort_order_for_keys_with_threads(&[0, 1], 0, 5, 1)
                .is_none()
        );
        assert!(ds.is_verified_sorted_by_indices(&[0]));
        assert!(ds.is_verified_sorted_by_indices(&[0, 1]));
        assert!(ds.is_verified_sorted_by_indices(&[0, 0, 1]));
        assert!(!ds.is_verified_sorted_by_indices(&[1]));
        assert!(!ds.is_verified_sorted_by_indices(&[0, 2]));

        // `mark_identity_sort` + `set_sort_keys` keeps physical verification intact.
        ds.mark_identity_sort();
        ds.set_sort_keys(vec!["a".into()]);
        assert!(ds.is_verified_sorted_by_indices(&[0, 1]));

        // `retain_rows` preserves ascending order (subsequence of sorted sequence).
        let mut kept = ds.clone();
        kept.retain_rows(&[true, false, true, false, true]).unwrap();
        assert!(kept.is_verified_sorted_by_indices(&[0, 1]));

        // `recast_variable_data` + `set_sort_keys` MUST invalidate verification even though
        // Stata-visible `sort_keys` is restored.
        let mut recasted = ds.clone();
        recasted
            .recast_variable_data(
                "a",
                ColumnData::Byte(
                    [
                        PackedByte::MISSING_DOT,
                        PackedByte::finite(1),
                        PackedByte::finite(2),
                        PackedByte::finite(2),
                        PackedByte::finite(3),
                    ]
                    .into_iter()
                    .collect(),
                ),
            )
            .unwrap();
        recasted.set_sort_keys(vec!["a".into(), "b".into()]);
        assert!(!recasted.is_verified_sorted_by_indices(&[0]));
        assert_eq!(
            recasted.sort_order_for_keys_with_threads(&[0], 0, 5, 1),
            Some(vec![1, 2, 3, 4, 0])
        );

        // `set_cell` on secondary key `b` invalidates `[a, b]` while preserving `[a]`.
        let mut mutated_b = ds.clone();
        mutated_b
            .set_cell("b", 0, StataValue::Numeric(StataNum::Finite(99.0)))
            .unwrap();
        assert!(mutated_b.is_verified_sorted_by_indices(&[0]));
        assert!(!mutated_b.is_verified_sorted_by_indices(&[0, 1]));

        // `set_obs` and `permute_rows` invalidate verification.
        let mut grown = ds.clone();
        grown.set_obs(6).unwrap();
        assert!(!grown.is_verified_sorted_by_indices(&[0]));

        let mut permuted = ds.clone();
        permuted.permute_rows(&[4, 3, 2, 1, 0]).unwrap();
        assert!(!permuted.is_verified_sorted_by_indices(&[0]));

        // Deserialized datasets always start unverified.
        let json = serde_json::to_string(&ds).unwrap();
        let deser: StataDataset = serde_json::from_str(&json).unwrap();
        assert!(!deser.is_verified_sorted_by_indices(&[0]));

        // `group_all_rows_sorted_with_threads` on presorted data caches verification too.
        let g = deser.group_all_rows_sorted_with_threads(&[0, 1], 1);
        assert!(g.is_identity());
        assert!(deser.is_verified_sorted_by_indices(&[0, 1]));
    }

    #[test]
    #[should_panic]
    fn row_groups_identity_first_row_out_of_bounds_panics() {
        let g = RowGroups::from_identity(4, vec![0, 2, 4]);
        let _ = g.first_row(g.len());
    }

    #[test]
    #[should_panic]
    fn row_groups_identity_group_nth_out_of_bounds_panics() {
        let g = RowGroups::from_identity(4, vec![0, 2, 4]);
        let _ = g.group_nth(0, 2);
    }

    #[test]
    fn fxhash_finalizer_disperses_structured_high_bit_keys() {
        // Verify full 64-bit avalanche (both low 16 bits for hashbrown bucket indexing and top 6
        // bits for 64-way CSR partitioning) on structured key shapes whose trailing 8-byte word
        // varies only in upper bits (integer doubles, `%tc` timestamps, zero-padded str16/strL).
        let n = 65_536usize;
        let const_str12 = ColumnData::fixed_strings(12, std::iter::repeat_n("CONST_KEY_12", n));
        let int_double =
            ColumnData::Double((1..=n).map(|i| PackedDouble::finite(i as f64)).collect());
        let tc_double = ColumnData::Double(
            (0..n)
                .map(|i| PackedDouble::finite(1_893_456_000_000.0 + (i as f64) * 1000.0))
                .collect(),
        );
        let str16_padded = ColumnData::fixed_strings(16, (0..n).map(|i| format!("{i:016}")));
        let strl_padded = ColumnData::StrL(
            (0..n)
                .map(|i| StrLValue::Text(format!("{i:016}")))
                .collect(),
        );

        let shapes: &[(&str, Vec<&ColumnData>)] = &[
            ("(const str12, int double)", vec![&const_str12, &int_double]),
            ("(const str12, %tc double)", vec![&const_str12, &tc_double]),
            ("str16 zero-padded id", vec![&str16_padded]),
            ("strL 16-char zero-padded id", vec![&strl_padded]),
        ];

        for (label, cols) in shapes {
            let mut low16_seen = vec![false; 65_536];
            let mut top6_counts = [0usize; 64];
            let mut distinct_low16 = 0usize;
            for row in 0..n {
                let h = hash_row_cols(cols, row);
                let lo = (h & 0xFFFF) as usize;
                if !low16_seen[lo] {
                    low16_seen[lo] = true;
                    distinct_low16 += 1;
                }
                top6_counts[(h >> 58) as usize] += 1;
            }
            assert!(
                distinct_low16 >= 30_000,
                "{label}: low-16-bit hash dispersion collapsed to {distinct_low16} distinct buckets"
            );
            let min_part = *top6_counts.iter().min().unwrap();
            let max_part = *top6_counts.iter().max().unwrap();
            assert!(
                min_part >= 512 && max_part <= 2048,
                "{label}: top-6-bit partition counts skewed (min={min_part}, max={max_part})"
            );
        }
    }

    #[test]
    fn concat_cast_owned_column_unique_cow_and_hint_preservation() {
        // 1. Unique in-place reuse when `sources[0]` is uniquely owned (`Arc::strong_count == 1`)
        //    and already matches `target`.
        let c0 = Arc::new(ColumnData::Double(
            [1.0, 2.0, 3.0]
                .into_iter()
                .map(PackedDouble::finite)
                .collect(),
        ));
        let c1 = Arc::new(ColumnData::Byte(
            [4i8, 5].into_iter().map(PackedByte::finite).collect(),
        ));
        assert_eq!(c0.known_num_has_missing(), Some(false));
        assert_eq!(c1.known_num_has_missing(), Some(false));
        let out_unique =
            concat_cast_owned_column(vec![Some(c0), Some(c1)], &[3, 2], StataStorageType::Double)
                .unwrap();
        assert_eq!(out_unique.len(), 5);
        assert_eq!(out_unique.known_num_has_missing(), Some(false));
        for (row, expected) in [1.0, 2.0, 3.0, 4.0, 5.0].into_iter().enumerate() {
            assert_eq!(out_unique.get_num(row), Some(StataNum::Finite(expected)));
        }

        // 2. CoW shared path when `sources[0]` has refcount > 1: original must remain untouched.
        let shared = Arc::new(ColumnData::Double(
            [10.0, 20.0].into_iter().map(PackedDouble::finite).collect(),
        ));
        let ext_ref = Arc::clone(&shared);
        let c2 = Arc::new(ColumnData::Long(
            [30i32, 40].into_iter().map(PackedLong::finite).collect(),
        ));
        let out_cow = concat_cast_owned_column(
            vec![Some(shared), Some(c2)],
            &[2, 2],
            StataStorageType::Double,
        )
        .unwrap();
        assert_eq!(ext_ref.len(), 2);
        assert_eq!(out_cow.len(), 4);
        assert_eq!(out_cow.known_num_has_missing(), Some(false));

        // 3. Lossy `Long -> Float` keeps `HINT_UNKNOWN` if source wasn't guaranteed lossless,
        //    and missing `None` fill sets `known_num_has_missing() == Some(true)`.
        let c_long = Arc::new(ColumnData::Long(
            [100i32, 200].into_iter().map(PackedLong::finite).collect(),
        ));
        let out_with_none =
            concat_cast_owned_column(vec![Some(c_long), None], &[2, 1], StataStorageType::Double)
                .unwrap();
        assert_eq!(out_with_none.known_num_has_missing(), Some(true));
        assert_eq!(
            out_with_none.get_num(2),
            Some(StataNum::Missing(StataMissing::Dot))
        );

        // 4. Arena `Str(48)` in-place append with dead slack bytes in `sources[0]`.
        let mut a0 = FixedStrColumn::with_capacity(48, 2);
        a0.push_bytes(b"initial_long_string_zero");
        a0.push_bytes(b"initial_long_string_one");
        a0.set_bytes(0, b"short0");
        let mut a1 = FixedStrColumn::with_capacity(48, 2);
        a1.push_bytes(b"from_file_one_a");
        a1.push_bytes(b"");
        let s0 = Arc::new(ColumnData::Str(a0));
        let s1 = Arc::new(ColumnData::Str(a1));
        preflight_concat_cast_capacity(
            &[Some(s0.as_ref()), Some(s1.as_ref())],
            &[2, 2],
            StataStorageType::Str(48),
        )
        .unwrap();
        let out_arena =
            concat_cast_owned_column(vec![Some(s0), Some(s1)], &[2, 2], StataStorageType::Str(48))
                .unwrap();
        assert_eq!(out_arena.str_bytes_at(0), Some(b"short0".as_slice()));
        assert_eq!(
            out_arena.str_bytes_at(1),
            Some(b"initial_long_string_one".as_slice())
        );
        assert_eq!(
            out_arena.str_bytes_at(2),
            Some(b"from_file_one_a".as_slice())
        );
        assert_eq!(out_arena.str_bytes_at(3), Some(b"".as_slice()));
    }

    #[test]
    fn retained_copy_by_mask_fused_cow_all_storage_types() {
        let mask = [true, false, true, false, true];
        let num = ColumnData::Double(
            [1.0, 2.0, 3.0, 4.0, 5.0]
                .into_iter()
                .map(PackedDouble::finite)
                .collect(),
        );
        let num_out = num.retained_copy_by_mask(&mask);
        assert_eq!(num.len(), 5);
        assert_eq!(num_out.len(), 3);
        assert_eq!(num_out.known_num_has_missing(), Some(false));
        assert_eq!(num_out.get_num(0), Some(StataNum::Finite(1.0)));
        assert_eq!(num_out.get_num(1), Some(StataNum::Finite(3.0)));
        assert_eq!(num_out.get_num(2), Some(StataNum::Finite(5.0)));

        let mut fixed = FixedStrColumn::with_capacity(12, 5);
        for i in 0..5 {
            fixed.push_bytes(format!("LONGVAL_{i}").as_bytes());
        }
        fixed.set_bytes(2, b"S2");
        let fixed_col = ColumnData::Str(fixed);
        let fixed_out = fixed_col.retained_copy_by_mask(&mask);
        assert_eq!(fixed_out.str_bytes_at(0), Some(b"LONGVAL_0".as_slice()));
        assert_eq!(fixed_out.str_bytes_at(1), Some(b"S2".as_slice()));
        assert_eq!(fixed_out.str_bytes_at(2), Some(b"LONGVAL_4".as_slice()));

        let mut arena = FixedStrColumn::with_capacity(48, 5);
        for i in 0..5 {
            arena.push_bytes(format!("ARENA_ROW_PAYLOAD_{i}").as_bytes());
        }
        arena.set_bytes(4, b"");
        let arena_col = ColumnData::Str(arena);
        let arena_out = arena_col.retained_copy_by_mask(&mask);
        assert_eq!(
            arena_out.str_bytes_at(0),
            Some(b"ARENA_ROW_PAYLOAD_0".as_slice())
        );
        assert_eq!(
            arena_out.str_bytes_at(1),
            Some(b"ARENA_ROW_PAYLOAD_2".as_slice())
        );
        assert_eq!(arena_out.str_bytes_at(2), Some(b"".as_slice()));

        let strl = ColumnData::StrL(vec![
            StrLValue::Text("t0".into()),
            StrLValue::Text("t1".into()),
            StrLValue::Binary(vec![b'a', 0, b'b']),
            StrLValue::Text("t3".into()),
            StrLValue::Text(String::new()),
        ]);
        let strl_out = strl.retained_copy_by_mask(&mask);
        assert_eq!(strl_out.str_bytes_at(0), Some(b"t0".as_slice()));
        assert_eq!(strl_out.str_bytes_at(1), Some(b"a\0b".as_slice()));
        assert_eq!(strl_out.str_bytes_at(2), Some(b"".as_slice()));
    }
}
