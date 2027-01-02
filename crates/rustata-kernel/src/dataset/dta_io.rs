use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use dta::stata::dta::byte_order::ByteOrder;
use dta::stata::dta::dta_error::DtaError;
use dta::stata::dta::dta_reader::DtaReader;
use dta::stata::dta::long_string_ref::LongStringRef;
use dta::stata::dta::long_string_table::LongStringTable;
use dta::stata::dta::release::Release;
use dta::stata::dta::value::Value;
use dta::stata::dta::value_label_table::ValueLabelTable;
use dta::stata::dta::variable_type::VariableType;
use dta::stata::missing_value::MissingValue;
use dta::stata::stata_byte::StataByte;
use dta::stata::stata_double::StataDouble;
use dta::stata::stata_float::StataFloat;
use dta::stata::stata_int::StataInt;
use dta::stata::stata_long::StataLong;

use crate::dataset::dta_stream::records::{Description, FileText, Records};
use crate::dataset::dta_stream::{self, DtaVarKind, LongTexts, RowLayout};
use crate::dataset::types::{
    ColumnData, FixedStrColumn, MAX_FIXED_STR_WIDTH, MAX_STATA_DOUBLE, MIN_STATA_FLOAT, PackedByte,
    PackedCol, PackedDouble, PackedFloat, PackedInt, PackedLong, StataStorageType, StrLValue,
};
#[cfg(target_os = "linux")]
use crate::dataset::write_behind::WriteBehind;
use crate::dataset::{StataDataset, StataVariable};
use crate::session::kept_files::{KeptRead, is_large_enough};
use crate::session::{SessionError, StataMissing};

const V118_NAME_FIELD_LEN: usize = 129;
const MAX_INITIAL_ROW_RESERVE: usize = 65_536;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

enum RawColumnBuilder {
    Byte(PackedCol<PackedByte>),
    /// Byte column promoted to `int` when a legacy pre-113 file (or `-128`) contains a finite
    /// byte outside `-127..=100`, matching Stata 19.5's lossless pre-113 integer promotion.
    BytePromotedToInt(PackedCol<PackedInt>),
    Int(PackedCol<PackedInt>),
    /// Int column promoted to `long` when a legacy pre-113 file (or `-32768`) contains a finite
    /// int outside `-32767..=32740`.
    IntPromotedToLong(PackedCol<PackedLong>),
    Long(PackedCol<PackedLong>),
    /// Long column promoted to `double` when a legacy pre-113 file (or `-2147483648`) contains a
    /// finite long outside `-2147483647..=2147483620`.
    LongPromotedToDouble(PackedCol<PackedDouble>),
    Float(PackedCol<PackedFloat>),
    /// Float column promoted to `double` when a legacy file contains a finite float `< MIN_STATA_FLOAT`.
    FloatPromotedToDouble(PackedCol<PackedDouble>),
    Double(PackedCol<PackedDouble>),
    Str {
        width: u16,
        bytes: Vec<u8>,
        lens: Vec<usize>,
        max_len: usize,
    },
    StrL(Vec<LongStringRef>),
}

/// Bytes of the header of a binary `.dta` file (releases up to 115).
const BINARY_HEADER_LEN: usize = 109;

/// The part of a `.dta` file a command keeps.
#[derive(Debug, Clone, Default)]
pub(crate) struct DtaSubset {
    /// Names of the variables to read; `None`: all.
    pub(crate) vars: Option<HashSet<String>>,
    /// 0-based observations to read.
    pub(crate) rows: Range<usize>,
    /// Ask [`DtaSelector::test_rows`] which of `rows` to keep, showing it these variables.
    pub(crate) test_vars: Option<HashSet<String>>,
}

/// Chooses, once the variables of a file are known, what is read of it. Files of the formats before
/// 113 (Stata 8) are read whole and the selector is not asked, so its owner still has to drop what
/// it does not want.
///
/// Values that are not kept are not checked: as in Stata 19.5, a damaged value in an unread
/// variable or observation goes unnoticed, and one that needs a wider storage type than the file
/// declares widens only a column that holds it. The structure of the file is checked in full.
pub(crate) trait DtaSelector {
    /// The file is a `.dta` file as far as its header and map tell; the rest is still unread.
    fn head_is_sound(&mut self) {}

    /// `file` has every variable of the file, with its type and without observations.
    fn choose(&mut self, file: &StataDataset, n_obs: usize) -> DtaSubset;

    /// Whether to keep each observation of `chunk`, the next part of [`DtaSubset::rows`]; `None`
    /// to read no further observation.
    fn test_rows(&mut self, _chunk: StataDataset) -> Option<Vec<bool>> {
        None
    }
}

/// Where the bytes of a `.dta` file come from.
#[derive(Clone)]
pub(crate) enum DtaInput {
    File(Arc<fs::File>),
    Bytes(Arc<Vec<u8>>),
}

impl DtaInput {
    fn read(
        &self,
        path: &Path,
        threads: usize,
        select: Option<&mut dyn DtaSelector>,
        kept: Option<&mut KeptRead>,
    ) -> Result<StataDataset, SessionError> {
        match self {
            Self::File(file) => read_dta_from_reader(&**file, path, threads, select, kept),
            Self::Bytes(bytes) => read_dta_bytes_with_threads(bytes, path, threads, select, kept),
        }
    }

    /// The first bytes of the file, at most as many as `buffer` has room for.
    pub(crate) fn head<'a>(&self, buffer: &'a mut [u8]) -> &'a [u8] {
        let mut n = 0;
        match self {
            Self::File(file) => {
                let mut file = &**file;
                if file.rewind().is_ok() {
                    while n < buffer.len() {
                        match file.read(&mut buffer[n..]) {
                            Ok(0) => break,
                            Ok(more) => n += more,
                            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                            Err(_) => return &[],
                        }
                    }
                }
            }
            Self::Bytes(bytes) => {
                n = bytes.len().min(buffer.len());
                buffer[..n].copy_from_slice(&bytes[..n]);
            }
        }
        &buffer[..n]
    }
}

/// An open `.dta` file.
pub(crate) struct DtaSource {
    pub(crate) input: DtaInput,
    /// The columns of the file that are still in memory.
    pub(crate) kept: Option<KeptRead>,
}

impl DtaSource {
    /// Decode the file, or only what `select` chooses. `path` is used for diagnostics only.
    pub(crate) fn read(
        self,
        path: &Path,
        threads: usize,
        select: Option<&mut dyn DtaSelector>,
    ) -> Result<StataDataset, SessionError> {
        let Some(mut kept) = self.kept else {
            return self.input.read(path, threads, select, None);
        };
        let is_whole = select.is_none();
        if let Some(dataset) = kept.whole(is_whole) {
            #[cfg(debug_assertions)]
            if crate::session::kept_files::are_checked() {
                checked::compare(&dataset, &self.input, path, threads);
            }
            // A file of a very old format, which comes with all its variables and observations.
            if let Some(select) = select {
                let mut head = [0; BINARY_HEADER_LEN];
                if is_sound_old_head(self.input.head(&mut head)) {
                    select.head_is_sound();
                }
            }
            kept.finish_whole();
            return Ok(dataset);
        }
        #[cfg(debug_assertions)]
        if crate::session::kept_files::are_checked() {
            return checked::read(&self.input, kept, path, threads, select);
        }
        let dataset = self.input.read(path, threads, select, Some(&mut kept))?;
        kept.finish(&dataset, is_whole);
        Ok(dataset)
    }
}

/// A `.dta` file that was just written: what the session needs to know it again.
pub(crate) enum SavedDta {
    /// The file has the time `modified`, which the clock of the system does not give a file.
    File {
        len: u64,
        modified: SystemTime,
    },
    Bytes(Arc<Vec<u8>>),
}

/// Compares what a read has made of columns in memory with the file.
#[cfg(debug_assertions)]
mod checked {
    use super::{DtaInput, DtaSelector, DtaSubset, KeptRead, Path, SessionError, StataDataset};
    use crate::dataset::ColumnData;

    /// Passes the questions of a read on and remembers the answers.
    struct Recorder<'a> {
        select: &'a mut dyn DtaSelector,
        subset: Option<DtaSubset>,
        keep: Vec<bool>,
        has_stopped: bool,
    }

    impl DtaSelector for Recorder<'_> {
        fn head_is_sound(&mut self) {
            self.select.head_is_sound();
        }

        fn choose(&mut self, file: &StataDataset, n_obs: usize) -> DtaSubset {
            let subset = self.select.choose(file, n_obs);
            self.subset = Some(subset.clone());
            subset
        }

        fn test_rows(&mut self, chunk: StataDataset) -> Option<Vec<bool>> {
            let keep = self.select.test_rows(chunk);
            match &keep {
                Some(keep) => self.keep.extend(keep),
                None => self.has_stopped = true,
            }
            keep
        }
    }

    /// Gives the same answers again, to a read that may ask about other parts of the file.
    struct Replay {
        subset: Option<DtaSubset>,
        keep: std::vec::IntoIter<bool>,
    }

    impl DtaSelector for Replay {
        fn choose(&mut self, _file: &StataDataset, _n_obs: usize) -> DtaSubset {
            self.subset.take().expect("the first read has asked")
        }

        fn test_rows(&mut self, chunk: StataDataset) -> Option<Vec<bool>> {
            Some(self.keep.by_ref().take(chunk.n_obs()).collect())
        }
    }

    pub(super) fn read(
        input: &DtaInput,
        mut kept: KeptRead,
        path: &Path,
        threads: usize,
        select: Option<&mut dyn DtaSelector>,
    ) -> Result<StataDataset, SessionError> {
        let is_whole = select.is_none();
        let mut recorder = select.map(|select| Recorder {
            select,
            subset: None,
            keep: Vec::new(),
            has_stopped: false,
        });
        let select = recorder.as_mut().map(|r| r as &mut dyn DtaSelector);
        let dataset = input.read(path, threads, select, Some(&mut kept))?;
        let has_stopped = recorder.as_ref().is_some_and(|r| r.has_stopped);
        if kept.has_taken() && !has_stopped {
            let mut replay = recorder.map(|recorder| Replay {
                subset: recorder.subset,
                keep: recorder.keep.into_iter(),
            });
            let select = replay.as_mut().map(|r| r as &mut dyn DtaSelector);
            let read = input.read(path, threads, select, None);
            let read = read.expect("the file can be read like the columns in memory");
            assert_same(&dataset, &read, path);
        }
        kept.finish(&dataset, is_whole);
        Ok(dataset)
    }

    pub(super) fn compare(kept: &StataDataset, input: &DtaInput, path: &Path, threads: usize) {
        let read = input.read(path, threads, None, None);
        let read = read.expect("the file can be read like the data in memory");
        assert_same(kept, &read, path);
    }

    fn assert_same(kept: &StataDataset, read: &StataDataset, path: &Path) {
        for (a, b) in kept.variables().iter().zip(read.variables()) {
            assert_eq!(a.name, b.name, "{}", path.display());
            assert_eq!(
                a.storage_type(),
                b.storage_type(),
                "{} {}",
                path.display(),
                a.name
            );
            // `==` takes a negative zero for a zero.
            let is_same = match (a.data(), b.data()) {
                (ColumnData::Float(a), ColumnData::Float(b)) => a
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits())),
                (ColumnData::Double(a), ColumnData::Double(b)) => a
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits())),
                (a, b) => a == b,
            };
            assert!(is_same, "other cells in {} of {}", a.name, path.display());
        }
        assert!(kept == read, "other data in {}", path.display());
    }
}

/// Read a Stata `.dta` file (formats 102–119) into a typed [`StataDataset`].
///
/// Releases 117–119 stream directly from disk in L3-resident chunks without full-file
/// double-buffering or per-row `Vec<Value>` allocations; legacy binary formats
/// 102–115 use pure-Rust `dta 0.6`.
///
/// Handles:
/// - All 5 numeric types (`byte`, `int`, `long`, `float`, `double`) + all 27 missing codes.
/// - Pre-V118 fixed-string transcoding width widening (so UTF-8 output never overflows `str#`).
/// - V117+ raw non-UTF-8 fixed-string bytes (e.g. Stata `gen str1 s = "é"` storing `[0xC3]`).
/// - Text and binary `strL` payloads, dataset/variable/value labels, formats, 0-based `sort_order`,
///   and all dataset/variable characteristics (`_dta[_TSpanel]`, `_dta[_TStvar]`, etc.).
pub fn read_dta(path: &Path) -> Result<StataDataset, SessionError> {
    read_dta_from_reader(open_dta_file(path)?, path, 1, None, None)
}

pub(crate) fn open_dta_file(path: &Path) -> Result<fs::File, SessionError> {
    match fs::File::open(path) {
        Ok(f) => Ok(f),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(SessionError::IoError {
            message: format!("file {} not found", path.display()),
            rc: 601,
        }),
        Err(e) => Err(SessionError::IoError {
            message: format!("failed to read {}: {e}", path.display()),
            rc: 610,
        }),
    }
}

/// Stream-decode a `.dta` file from any `Read + Seek` source (`fs::File`, `Cursor<&[u8]>`, etc.).
/// The formats V113–V115 and V117–V119 stream directly without reading the full file into memory,
/// with up to `threads` workers that decode columns; those that `kept` has are not decoded. The
/// binary formats V102–V108 delegate to `dta 0.6`.
pub(crate) fn read_dta_from_reader<R: Read + Seek>(
    reader: R,
    path: &Path,
    threads: usize,
    select: Option<&mut dyn DtaSelector>,
    kept: Option<&mut KeptRead>,
) -> Result<StataDataset, SessionError> {
    let mut dataset = read_any_dta(reader, path, threads, select, kept)?;
    // Nobody makes a temporary variable by reading it (black-box Stata 19.5).
    dataset.latest_temporary = Default::default();
    Ok(dataset)
}

fn read_any_dta<R: Read + Seek>(
    mut reader: R,
    path: &Path,
    threads: usize,
    select: Option<&mut dyn DtaSelector>,
    kept: Option<&mut KeptRead>,
) -> Result<StataDataset, SessionError> {
    let file_len = reader
        .seek(SeekFrom::End(0))
        .map_err(|e| SessionError::IoError {
            message: format!("failed to seek {}: {e}", path.display()),
            rc: 610,
        })?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| SessionError::IoError {
            message: format!("failed to seek {}: {e}", path.display()),
            rc: 610,
        })?;

    let mut magic = [0u8; 11];
    let magic = &mut magic[..usize::try_from(file_len).unwrap_or(11).min(11)];
    reader
        .read_exact(magic)
        .map_err(|e| SessionError::IoError {
            message: format!("failed to read {}: {e}", path.display()),
            rc: 610,
        })?;
    if magic == b"<stata_dta>" {
        return dta_stream::read_dta_v117_plus(reader, file_len, path, threads, select, kept);
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| SessionError::IoError {
            message: format!("failed to seek {}: {e}", path.display()),
            rc: 610,
        })?;
    if matches!(magic.first(), Some(110 | 111 | 113 | 114 | 115)) {
        let file = OldFile {
            reader: BufReader::new(reader),
            unread: file_len,
            path,
        };
        return read_dta_binary_v110_v115(file, threads, select, kept);
    }

    let mut raw_bytes = Vec::new();
    reader
        .read_to_end(&mut raw_bytes)
        .map_err(|e| SessionError::IoError {
            message: format!("failed to read {}: {e}", path.display()),
            rc: 610,
        })?;
    if let Some(select) = select
        && is_sound_old_head(&raw_bytes)
    {
        select.head_is_sound();
    }
    read_dta_via_dta_crate(&raw_bytes, path)
}

/// Decode `.dta` bytes already read from `path` (used for diagnostics only), exactly as
/// [`read_dta`] decodes a file: lets callers read through a descriptor they opened themselves.
pub(crate) fn read_dta_bytes(raw_bytes: &[u8], path: &Path) -> Result<StataDataset, SessionError> {
    read_dta_bytes_with_threads(raw_bytes, path, 1, None, None)
}

pub(crate) fn read_dta_bytes_with_threads(
    raw_bytes: &[u8],
    path: &Path,
    threads: usize,
    select: Option<&mut dyn DtaSelector>,
    kept: Option<&mut KeptRead>,
) -> Result<StataDataset, SessionError> {
    read_dta_from_reader(Cursor::new(raw_bytes), path, threads, select, kept)
}

/// The release, the byte order, the file type: always 1, which no text has there.
fn is_sound_old_head(bytes: &[u8]) -> bool {
    matches!(bytes, [102..=115, _, 1, ..]) && bytes.len() >= BINARY_HEADER_LEN
}

fn read_dta_via_dta_crate(bytes: &[u8], path: &Path) -> Result<StataDataset, SessionError> {
    let mut char_reader = DtaReader::new()
        .from_reader(Cursor::new(bytes))
        .read_header()
        .map_err(|e| map_dta_read_err(path, e))?
        .read_schema()
        .map_err(|e| map_dta_read_err(path, e))?;

    let header = char_reader.header().clone();
    let n_obs = usize::try_from(header.observation_count()).map_err(|_| SessionError::IoError {
        message: format!("{}: observation count overflows usize", path.display()),
        rc: 610,
    })?;

    let mut dataset = StataDataset::with_obs(n_obs);
    dataset.set_dataset_label(non_empty(header.dataset_label()));

    while let Some(ch) = char_reader
        .read_characteristic()
        .map_err(|e| map_dta_read_err(path, e))?
    {
        dataset.set_characteristic(
            ch.target().as_variable_name().to_string(),
            ch.name().to_string(),
            ch.value().to_string(),
        );
    }

    let mut record_reader = char_reader
        .into_record_reader()
        .map_err(|e| map_dta_read_err(path, e))?;
    let schema = record_reader.schema().clone();
    let encoding = record_reader.encoding();
    let var_count = schema.variables().len();

    let initial_cap = n_obs.min(MAX_INITIAL_ROW_RESERVE);
    let mut builders: Vec<RawColumnBuilder> = schema
        .variables()
        .iter()
        .map(|v| match v.variable_type() {
            VariableType::Byte => RawColumnBuilder::Byte(PackedCol::with_capacity(initial_cap)),
            VariableType::Int => RawColumnBuilder::Int(PackedCol::with_capacity(initial_cap)),
            VariableType::Long => RawColumnBuilder::Long(PackedCol::with_capacity(initial_cap)),
            VariableType::Float => RawColumnBuilder::Float(PackedCol::with_capacity(initial_cap)),
            VariableType::Double => RawColumnBuilder::Double(PackedCol::with_capacity(initial_cap)),
            VariableType::FixedString(width) => RawColumnBuilder::Str {
                width,
                bytes: Vec::with_capacity(initial_cap.saturating_mul(usize::from(width.min(32)))),
                lens: Vec::with_capacity(initial_cap),
                max_len: 0,
            },
            VariableType::LongString => RawColumnBuilder::StrL(Vec::with_capacity(initial_cap)),
        })
        .collect();

    let mut observed_rows = 0usize;
    loop {
        match record_reader.read_record() {
            Ok(Some(record)) => {
                let values = record.values();
                if values.len() != var_count {
                    return Err(SessionError::IoError {
                        message: format!(
                            "{}: row {observed_rows} has {} values, expected {var_count}",
                            path.display(),
                            values.len()
                        ),
                        rc: 610,
                    });
                }
                for (builder, value) in builders.iter_mut().zip(values) {
                    push_dta_value(builder, value, path, observed_rows)?;
                }
                observed_rows += 1;
            }
            Ok(None) => break,
            Err(e) => return Err(map_dta_read_err(path, e)),
        }
    }

    if observed_rows != n_obs {
        return Err(SessionError::IoError {
            message: format!(
                "{}: header declares {n_obs} observations but read {observed_rows}",
                path.display()
            ),
            rc: 610,
        });
    }

    let mut long_string_reader = record_reader
        .into_long_string_reader()
        .map_err(|e| map_dta_read_err(path, e))?;
    let mut strl_table = LongStringTable::for_reading();
    long_string_reader
        .read_remaining_into(&mut strl_table)
        .map_err(|e| map_dta_read_err(path, e))?;

    let mut value_label_reader = long_string_reader
        .into_value_label_reader()
        .map_err(|e| map_dta_read_err(path, e))?;
    let mut vlab_table = ValueLabelTable::new();
    value_label_reader
        .read_remaining_into(&mut vlab_table)
        .map_err(|e| map_dta_read_err(path, e))?;

    for (var_meta, builder) in schema.variables().iter().zip(builders) {
        let data = match builder {
            RawColumnBuilder::Byte(v) => ColumnData::Byte(v),
            RawColumnBuilder::BytePromotedToInt(v) | RawColumnBuilder::Int(v) => ColumnData::Int(v),
            RawColumnBuilder::IntPromotedToLong(v) | RawColumnBuilder::Long(v) => {
                ColumnData::Long(v)
            }
            RawColumnBuilder::Float(v) => ColumnData::Float(v),
            RawColumnBuilder::LongPromotedToDouble(v)
            | RawColumnBuilder::FloatPromotedToDouble(v)
            | RawColumnBuilder::Double(v) => ColumnData::Double(v),
            RawColumnBuilder::Str {
                width,
                bytes,
                lens,
                max_len,
            } => {
                if max_len > usize::from(MAX_FIXED_STR_WIDTH) {
                    let mut out = Vec::with_capacity(lens.len());
                    let mut cursor = 0usize;
                    for len in lens {
                        let slice = &bytes[cursor..cursor + len];
                        cursor += len;
                        out.push(match std::str::from_utf8(slice) {
                            Ok(s) => StrLValue::Text(s.to_string()),
                            Err(_) => StrLValue::Binary(slice.to_vec()),
                        });
                    }
                    ColumnData::StrL(out)
                } else {
                    let effective_width = width.max(max_len as u16).max(1);
                    let mut col = FixedStrColumn::with_capacity(effective_width, lens.len());
                    let mut cursor = 0usize;
                    for len in lens {
                        let slice = &bytes[cursor..cursor + len];
                        cursor += len;
                        col.push_clipped_bytes(slice);
                    }
                    ColumnData::Str(col)
                }
            }
            RawColumnBuilder::StrL(refs) => {
                let mut resolved = Vec::with_capacity(refs.len());
                for (row_idx, ls_ref) in refs.into_iter().enumerate() {
                    if ls_ref.variable() == 0 && ls_ref.observation() == 0 {
                        resolved.push(StrLValue::Text(String::new()));
                    } else if let Some(entry) = strl_table.get(&ls_ref) {
                        if entry.is_binary() {
                            resolved.push(StrLValue::Binary(entry.data().to_vec()));
                        } else {
                            let decoded = entry.data_str(encoding).ok_or_else(|| {
                                SessionError::IoError {
                                    message: format!(
                                        "{}: invalid strL text encoding in variable {:?} row {row_idx}",
                                        path.display(),
                                        var_meta.name()
                                    ),
                                    rc: 610,
                                }
                            })?;
                            resolved.push(StrLValue::Text(decoded.into_owned()));
                        }
                    } else {
                        return Err(SessionError::IoError {
                            message: format!(
                                "{}: dangling strL reference ({}, {}) in variable {:?} row {row_idx}",
                                path.display(),
                                ls_ref.variable(),
                                ls_ref.observation(),
                                var_meta.name()
                            ),
                            rc: 610,
                        });
                    }
                }
                ColumnData::StrL(resolved)
            }
        };

        let variable = StataVariable::with_metadata(
            var_meta.name().to_string(),
            non_empty(var_meta.label()),
            var_meta.format().to_string(),
            non_empty(var_meta.value_label_name()),
            data,
        );
        dataset.add_variable(variable)?;
    }

    // `dta 0.6` exposes 0-based variable indices in `schema.sort_order()`.
    let mut sort_keys = Vec::with_capacity(schema.sort_order().len());
    for &zero_based in schema.sort_order() {
        let idx = zero_based as usize;
        let var = dataset
            .variables()
            .get(idx)
            .ok_or_else(|| SessionError::IoError {
                message: format!(
                    "{}: sort_order index {idx} out of bounds for {} variables",
                    path.display(),
                    dataset.n_vars()
                ),
                rc: 610,
            })?;
        sort_keys.push(var.name.clone());
    }
    dataset.set_sort_keys(sort_keys);

    for set in vlab_table.iter() {
        let mut entries = BTreeMap::new();
        for entry in set.entries() {
            entries.insert(entry.value(), entry.label().to_string());
        }
        dataset.define_value_label(set.name().to_string(), entries);
    }

    dataset.mark_clean();
    Ok(dataset)
}

fn old_file_error(path: &Path, message: &str) -> SessionError {
    SessionError::IoError {
        message: format!("{}: {message}", path.display()),
        rc: 610,
    }
}

/// A file of a format before 117, which is read from the front to the end.
struct OldFile<'a, R> {
    reader: BufReader<R>,
    /// How many bytes are left.
    unread: u64,
    path: &'a Path,
}

impl<R: Read + Seek> OldFile<'_, R> {
    /// The next `n` bytes, which are the `what` of the file.
    fn take(&mut self, n: usize, what: &str) -> Result<Vec<u8>, SessionError> {
        let left = self.unread.checked_sub(n as u64);
        self.unread =
            left.ok_or_else(|| old_file_error(self.path, &format!("truncated {what}")))?;
        let mut bytes = vec![0; n];
        let read = self.reader.read_exact(&mut bytes);
        read.map_err(|e| old_file_error(self.path, &format!("failed reading {what}: {e}")))?;
        Ok(bytes)
    }

    fn position(&mut self) -> Result<u64, SessionError> {
        let position = self.reader.stream_position();
        position.map_err(|e| old_file_error(self.path, &format!("seek failed: {e}")))
    }
}

/// Pure-Rust binary reader for Stata `.dta` formats 110, 111, 113, 114, and 115.
///
/// Matches live Stata 19.5 `use`:
/// - V110 accepts numeric ASCII codes (`b`/`i`/`l`/`f`/`d`) and fixed strings `0x80..=0xFF`
///   (`len = code - 0x7F`, covering `str1..str128`, including Stata 7 SE / R `foreign::write.dta`
///   widths > 80 such as `code = 210` -> `str83`).
/// - V111/V113/V114/V115 accept `0xFB..=0xFF` numerics and `1..=244` fixed strings.
/// - V110/V111 use single missing sentinels (`127`, `32767`, `2147483647`, `float >= 2^127`,
///   `double >= 2^1023`) and losslessly promote finite values in the V113+ extended-missing range
///   (`byte` `101..=126` -> `int`, `int` `32741..=32766` -> `long`, `long` `2147483621..=2147483646`
///   -> `double`), plus `-128`/`-32768`/`-2147483648` and sub-min float promotions.
/// - V113/V114/V115 preserve all 27 missing codes (`.`..`.z`).
/// - V110 accepts the extended string type codes above `0xCF`, which `dta 0.6` rejects.
/// - Raw non-UTF-8 bytes in `str#` data, dataset/variable/value labels, and characteristics are
///   preserved verbatim without CP1252-to-UTF-8 transcoding; for V115 only, the `str#` cells among
///   those that are read and the value labels are widened via Windows-1252 (tracked).
///
/// Of V113/V114/V115 only what `select` chooses is read, and not the columns that `kept` has.
fn read_dta_binary_v110_v115<R: Read + Seek>(
    mut file: OldFile<'_, R>,
    threads: usize,
    mut select: Option<&mut dyn DtaSelector>,
    mut kept: Option<&mut KeptRead>,
) -> Result<StataDataset, SessionError> {
    enum BinCol {
        Byte(PackedCol<PackedByte>),
        ByteToInt(PackedCol<PackedInt>),
        Int(PackedCol<PackedInt>),
        IntToLong(PackedCol<PackedLong>),
        Long(PackedCol<PackedLong>),
        LongToDouble(PackedCol<PackedDouble>),
        Float(PackedCol<PackedFloat>),
        FloatToDouble(PackedCol<PackedDouble>),
        Double(PackedCol<PackedDouble>),
        Str(FixedStrColumn),
    }

    let path = file.path;
    let err = |msg: &str| old_file_error(path, msg);
    fn nul_clipped(slot: &[u8]) -> &[u8] {
        let end = slot.iter().position(|&b| b == 0).unwrap_or(slot.len());
        &slot[..end]
    }

    let bytes = file.take(BINARY_HEADER_LEN, "binary .dta header")?;
    if is_sound_old_head(&bytes)
        && let Some(select) = select.as_deref_mut()
    {
        select.head_is_sound();
    }
    let release = bytes[0];
    let le = match bytes[1] {
        1 => false,
        2 => true,
        other => return Err(err(&format!("invalid binary .dta byteorder {other}"))),
    };
    if bytes[2] != 1 {
        return Err(err(&format!("invalid binary .dta filetype {}", bytes[2])));
    }
    let read_u16 = |s: &[u8]| -> u16 {
        let a = [s[0], s[1]];
        if le {
            u16::from_le_bytes(a)
        } else {
            u16::from_be_bytes(a)
        }
    };
    let read_i16 = |s: &[u8]| -> i16 { read_u16(s) as i16 };
    let read_u32 = |s: &[u8]| -> u32 {
        let a = [s[0], s[1], s[2], s[3]];
        if le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }
    };
    let read_i32 = |s: &[u8]| -> i32 { read_u32(s) as i32 };
    let read_u64 = |s: &[u8]| -> u64 {
        let a = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        if le {
            u64::from_le_bytes(a)
        } else {
            u64::from_be_bytes(a)
        }
    };

    let n_vars = usize::from(read_u16(&bytes[4..6]));
    let n_obs = usize::try_from(read_u32(&bytes[6..10]))
        .map_err(|_| err("observation count overflows usize"))?;
    let label = nul_clipped(&bytes[10..91]).to_vec();

    // 1. typlist (`n_vars` bytes)
    let typlist_bytes = file.take(n_vars, "typlist")?;
    let mut kinds = Vec::with_capacity(n_vars);
    for code in typlist_bytes {
        let kind = if release == 110 {
            match code {
                0x62 => DtaVarKind::Byte,
                0x69 => DtaVarKind::Int,
                0x6C => DtaVarKind::Long,
                0x66 => DtaVarKind::Float,
                0x64 => DtaVarKind::Double,
                0x80..=0xFF => DtaVarKind::FixedStr(u16::from(code - 0x7F)),
                _ => {
                    return Err(err(&format!("invalid V110 variable type code {code}")));
                }
            }
        } else {
            match code {
                0xFB => DtaVarKind::Byte,
                0xFC => DtaVarKind::Int,
                0xFD => DtaVarKind::Long,
                0xFE => DtaVarKind::Float,
                0xFF => DtaVarKind::Double,
                1..=244 => DtaVarKind::FixedStr(u16::from(code)),
                _ => {
                    return Err(err(&format!(
                        "invalid V{release} variable type code {code}"
                    )));
                }
            }
        };
        kinds.push(kind);
    }
    let bo = if le {
        ByteOrder::LittleEndian
    } else {
        ByteOrder::BigEndian
    };
    let layout =
        RowLayout::of_binary_file(release, bo, kinds).ok_or_else(|| err("row width overflow"))?;
    let row_width = layout.row_width();

    // 2. varlist (`n_vars * 33`)
    let varlist_bytes = file.take(
        n_vars
            .checked_mul(33)
            .ok_or_else(|| err("varlist size overflow"))?,
        "varlist",
    )?;
    let var_names: Vec<String> = (0..n_vars)
        .map(|i| decode_label_lenient(nul_clipped(&varlist_bytes[i * 33..(i + 1) * 33])))
        .collect();

    // 3. srtlist (`(n_vars + 1) * 2`)
    let srt_len = n_vars
        .checked_add(1)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| err("srtlist size overflow"))?;
    let srt_bytes = file.take(srt_len, "srtlist")?;
    let mut sort_keys = Vec::new();
    for chunk in srt_bytes.chunks_exact(2) {
        let idx = usize::from(read_u16(chunk));
        if idx == 0 {
            break;
        }
        if idx > n_vars {
            return Err(err(&format!("sort key index {idx} out of bounds")));
        }
        sort_keys.push(var_names[idx - 1].clone());
    }

    // 4. fmtlist (`n_vars * 12` for <=113, `n_vars * 49` for >=114)
    let fmt_slot = if release >= 114 { 49 } else { 12 };
    let fmt_bytes = file.take(
        n_vars
            .checked_mul(fmt_slot)
            .ok_or_else(|| err("fmtlist size overflow"))?,
        "fmtlist",
    )?;
    let var_formats: Vec<String> = (0..n_vars)
        .map(|i| decode_label_lenient(nul_clipped(&fmt_bytes[i * fmt_slot..(i + 1) * fmt_slot])))
        .collect();

    // 5. lbllist (`n_vars * 33`)
    let lbl_bytes = file.take(
        n_vars
            .checked_mul(33)
            .ok_or_else(|| err("lbllist size overflow"))?,
        "lbllist",
    )?;
    let var_vlab_names: Vec<Option<String>> = (0..n_vars)
        .map(|i| {
            let s = decode_label_lenient(nul_clipped(&lbl_bytes[i * 33..(i + 1) * 33]));
            if s.is_empty() { None } else { Some(s) }
        })
        .collect();

    // 6. vlblist (`n_vars * 81`)
    let vlbl_bytes = file.take(
        n_vars
            .checked_mul(81)
            .ok_or_else(|| err("vlblist size overflow"))?,
        "vlblist",
    )?;
    let var_labels: Vec<(Option<String>, Option<Vec<u8>>)> = (0..n_vars)
        .map(|i| {
            let raw = nul_clipped(&vlbl_bytes[i * 81..(i + 1) * 81]);
            if raw.is_empty() {
                (None, None)
            } else if let Ok(s) = std::str::from_utf8(raw) {
                (Some(s.to_string()), None)
            } else {
                (Some(decode_cp1252(raw)), Some(raw.to_vec()))
            }
        })
        .collect();

    // 7. expansion fields (characteristics): `data_type: u8` + `len: u32`
    let mut characteristics = Vec::new();
    loop {
        let hdr = file.take(5, "expansion header")?;
        let data_type = hdr[0];
        let exp_len = usize::try_from(read_u32(&hdr[1..5]))
            .map_err(|_| err("expansion length overflows usize"))?;
        if data_type == 0 && exp_len == 0 {
            break;
        }
        let payload = file.take(exp_len, "expansion payload")?;
        if data_type == 1 && payload.len() >= 66 {
            let target = decode_label_lenient(nul_clipped(&payload[0..33]));
            let cname = decode_label_lenient(nul_clipped(&payload[33..66]));
            let val_raw = nul_clipped(&payload[66..]);
            let val = match std::str::from_utf8(val_raw) {
                Ok(s) => FileText::Utf8(s.to_string()),
                Err(_) => FileText::Raw(val_raw.to_vec()),
            };
            characteristics.push((target, cname, val));
        }
    }

    // 8. data section (`n_obs * row_width` bytes, validated before allocating columns)
    let data_len = n_obs
        .checked_mul(row_width)
        .ok_or_else(|| err("data section size overflow"))?;
    if data_len as u64 > file.unread {
        return Err(err("truncated data section"));
    }
    let start = file.position()?;
    let records = Records {
        names: &var_names,
        layout: &layout,
        n_obs,
        start,
        path,
        threads,
    };
    let is_chosen = release >= 113;
    let taken = if is_chosen {
        let mut taken = records.choose(select.as_deref_mut(), kept.as_deref_mut())?;
        records.read(&mut taken, &mut file.reader, select)?;
        file.unread -= data_len as u64;
        taken
    } else {
        let kinds = layout.kinds();
        let data_bytes = file.take(data_len, "data section")?;
        let mut cols: Vec<BinCol> = kinds
            .iter()
            .map(|&k| match k {
                DtaVarKind::Byte => BinCol::Byte(PackedCol::with_capacity(n_obs)),
                DtaVarKind::Int => BinCol::Int(PackedCol::with_capacity(n_obs)),
                DtaVarKind::Long => BinCol::Long(PackedCol::with_capacity(n_obs)),
                DtaVarKind::Float => BinCol::Float(PackedCol::with_capacity(n_obs)),
                DtaVarKind::Double => BinCol::Double(PackedCol::with_capacity(n_obs)),
                DtaVarKind::FixedStr(w) => BinCol::Str(FixedStrColumn::with_capacity(w, n_obs)),
                DtaVarKind::StrL => unreachable!("binary releases have no `strL`"),
            })
            .collect();

        for r in 0..n_obs {
            let row = &data_bytes[r * row_width..(r + 1) * row_width];
            let mut off = 0usize;
            for (col, &kind) in cols.iter_mut().zip(kinds) {
                let w = kind.byte_width();
                let slice = &row[off..off + w];
                off += w;
                match col {
                    BinCol::Byte(v) => {
                        let raw = slice[0] as i8;
                        if raw == 127 {
                            v.push(PackedByte::MISSING_DOT);
                        } else if raw == -128 || raw > 100 {
                            let mut p = PackedCol::with_capacity(n_obs);
                            for cell in v.iter() {
                                p.push(match cell.missing_tag() {
                                    Some(tag) => PackedInt::missing(tag),
                                    None => PackedInt::finite(i16::from(cell.raw())),
                                });
                            }
                            p.push(PackedInt::finite(i16::from(raw)));
                            *col = BinCol::ByteToInt(p);
                        } else {
                            v.push(PackedByte::finite(raw));
                        }
                    }
                    BinCol::ByteToInt(p) => {
                        let raw = slice[0] as i8;
                        if raw == 127 {
                            p.push(PackedInt::MISSING_DOT);
                        } else {
                            p.push(PackedInt::finite(i16::from(raw)));
                        }
                    }
                    BinCol::Int(v) => {
                        let raw = read_i16(slice);
                        if raw == 32767 {
                            v.push(PackedInt::MISSING_DOT);
                        } else if raw == -32768 || raw > 32740 {
                            let mut p = PackedCol::with_capacity(n_obs);
                            for cell in v.iter() {
                                p.push(match cell.missing_tag() {
                                    Some(tag) => PackedLong::missing(tag),
                                    None => PackedLong::finite(i32::from(cell.raw())),
                                });
                            }
                            p.push(PackedLong::finite(i32::from(raw)));
                            *col = BinCol::IntToLong(p);
                        } else {
                            v.push(PackedInt::finite(raw));
                        }
                    }
                    BinCol::IntToLong(p) => {
                        let raw = read_i16(slice);
                        if raw == 32767 {
                            p.push(PackedLong::MISSING_DOT);
                        } else {
                            p.push(PackedLong::finite(i32::from(raw)));
                        }
                    }
                    BinCol::Long(v) => {
                        let raw = read_i32(slice);
                        if raw == 2_147_483_647 {
                            v.push(PackedLong::MISSING_DOT);
                        } else if raw == -2_147_483_648 || raw > 2_147_483_620 {
                            let mut p = PackedCol::with_capacity(n_obs);
                            for cell in v.iter() {
                                p.push(match cell.missing_tag() {
                                    Some(tag) => PackedDouble::missing(tag),
                                    None => PackedDouble::finite(f64::from(cell.raw())),
                                });
                            }
                            p.push(PackedDouble::finite(f64::from(raw)));
                            *col = BinCol::LongToDouble(p);
                        } else {
                            v.push(PackedLong::finite(raw));
                        }
                    }
                    BinCol::LongToDouble(p) => {
                        let raw = read_i32(slice);
                        if raw == 2_147_483_647 {
                            p.push(PackedDouble::MISSING_DOT);
                        } else {
                            p.push(PackedDouble::finite(f64::from(raw)));
                        }
                    }
                    BinCol::Float(v) => {
                        let bits = read_u32(slice);
                        match dta_stream::decode_stata_f32_bits(bits) {
                            Some((cell, is_miss)) => {
                                if is_miss {
                                    v.push(PackedFloat::MISSING_DOT);
                                } else {
                                    v.push(cell);
                                }
                            }
                            None => {
                                let mut p = PackedCol::with_capacity(n_obs);
                                for cell in v.iter() {
                                    p.push(match cell.missing_tag() {
                                        Some(tag) => PackedDouble::missing(tag),
                                        None => PackedDouble::finite(f64::from(cell.raw())),
                                    });
                                }
                                p.push(PackedDouble::finite(f64::from(f32::from_bits(bits))));
                                *col = BinCol::FloatToDouble(p);
                            }
                        }
                    }
                    BinCol::FloatToDouble(p) => {
                        let bits = read_u32(slice);
                        match dta_stream::decode_stata_f32_bits(bits) {
                            Some((cell, is_miss)) => {
                                if is_miss {
                                    p.push(PackedDouble::MISSING_DOT);
                                } else {
                                    p.push(PackedDouble::finite(f64::from(cell.raw())));
                                }
                            }
                            None => {
                                p.push(PackedDouble::finite(f64::from(f32::from_bits(bits))));
                            }
                        }
                    }
                    BinCol::Double(v) => {
                        let bits = read_u64(slice);
                        let (cell, is_miss) =
                            dta_stream::decode_stata_f64_bits(bits).map_err(err)?;
                        if is_miss {
                            v.push(PackedDouble::MISSING_DOT);
                        } else {
                            v.push(cell);
                        }
                    }
                    BinCol::Str(scol) => {
                        scol.push_clipped_bytes(nul_clipped(slice));
                    }
                }
            }
        }
        let cols = cols.into_iter().map(|col| match col {
            BinCol::Byte(v) => ColumnData::Byte(v),
            BinCol::ByteToInt(v) | BinCol::Int(v) => ColumnData::Int(v),
            BinCol::IntToLong(v) | BinCol::Long(v) => ColumnData::Long(v),
            BinCol::Float(v) => ColumnData::Float(v),
            BinCol::LongToDouble(v) | BinCol::FloatToDouble(v) | BinCol::Double(v) => {
                ColumnData::Double(v)
            }
            BinCol::Str(s) => ColumnData::Str(s),
        });
        records.whole(cols)
    };
    let description = Description {
        label,
        characteristics,
        formats: var_formats,
        value_label_names: var_vlab_names,
        labels: var_labels,
        sort_keys,
    };
    let kept = kept.filter(|_| is_chosen);
    let mut dataset = records.dataset(taken, description, LongTexts::default(), true, kept)?;

    // 9. value_labels (until EOF)
    while file.unread > 0 {
        let hdr = file.take(40, "value-label header")?;
        let tbl_len = usize::try_from(read_i32(&hdr[0..4]))
            .map_err(|_| err("negative value-label table length"))?;
        let lname = decode_label_lenient(nul_clipped(&hdr[4..37]));
        let table = file.take(tbl_len, "value-label table")?;
        if table.len() < 8 {
            return Err(err("truncated value-label counts"));
        }
        let n_entries = usize::try_from(read_i32(&table[0..4]))
            .map_err(|_| err("negative value-label entry count"))?;
        let txt_len = usize::try_from(read_i32(&table[4..8]))
            .map_err(|_| err("negative value-label text length"))?;
        let txt_at = n_entries
            .checked_mul(8)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| err("value-label table overflow"))?;
        let txt_end = txt_at
            .checked_add(txt_len)
            .ok_or_else(|| err("value-label text end overflow"))?;
        if txt_end > table.len() {
            return Err(err("value-label text exceeds table bounds"));
        }
        let txt = &table[txt_at..txt_end];
        let mut entries = BTreeMap::new();
        let mut raw_entries = BTreeMap::new();
        for i in 0..n_entries {
            let off = usize::try_from(read_i32(&table[8 + 4 * i..12 + 4 * i]))
                .map_err(|_| err("negative value-label offset"))?;
            let val = read_i32(&table[8 + 4 * n_entries + 4 * i..12 + 4 * n_entries + 4 * i]);
            let rest = txt
                .get(off..)
                .ok_or_else(|| err("value-label offset out of bounds"))?;
            let raw = nul_clipped(rest);
            if let Ok(s) = std::str::from_utf8(raw) {
                entries.insert(val, s.to_string());
            } else if release == 115 {
                entries.insert(val, decode_cp1252(raw));
            } else {
                entries.insert(val, decode_label_lenient(raw));
                raw_entries.insert(val, raw.to_vec());
            }
        }
        if raw_entries.is_empty() {
            dataset.define_value_label(lname, entries);
        } else {
            dataset.define_value_label_with_bytes(lname, entries, raw_entries);
        }
    }

    dataset.mark_clean();
    Ok(dataset)
}

/// Decode bytes strictly as Windows-1252 (the encoding used by pre-Unicode Stata 117 and earlier
/// files), never interpreting valid UTF-8 multi-byte sequences such as `0xC2 0xA3` (`"Â£"`) as
/// UTF-8.
pub(crate) fn decode_cp1252(raw: &[u8]) -> String {
    const CP1252_80_9F: [char; 32] = [
        '\u{20AC}', '\u{81}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}',
        '\u{2021}', '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{8D}',
        '\u{017D}', '\u{8F}', '\u{90}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}',
        '\u{2013}', '\u{2014}', '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}', '\u{0153}',
        '\u{9D}', '\u{017E}', '\u{0178}',
    ];
    let mut out = String::with_capacity(raw.len());
    for &b in raw {
        out.push(match b {
            0x80..=0x9F => CP1252_80_9F[usize::from(b - 0x80)],
            _ => char::from(b),
        });
    }
    out
}

/// Decode label bytes as UTF-8, falling back to Windows-1252 (the encoding pre-Unicode Stata
/// files and many re-saved files carry) when the bytes are not valid UTF-8.
pub(crate) fn decode_label_lenient(raw: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(raw) {
        return s.to_string();
    }
    decode_cp1252(raw)
}

/// Write a [`StataDataset`] as a Stata 118 `.dta` file (overwriting atomically if `path` exists).
pub fn write_dta(dataset: &StataDataset, path: &Path) -> Result<(), SessionError> {
    write_dta_checked(dataset, path, true)
}

/// Write a [`StataDataset`] as a Stata 118 `.dta` file, streaming directly through a sibling
/// temporary file (`O_CREAT | O_EXCL`) and committing atomically so:
/// - when `replace == false`, existing targets fail atomically with `_rc = 602` (`file already
///   exists`) without a check-then-write race;
/// - when `replace == true`, failed writes never truncate or leave a partial file behind.
pub fn write_dta_checked(
    dataset: &StataDataset,
    path: &Path,
    replace: bool,
) -> Result<(), SessionError> {
    write_dta_release_with_threads(dataset, path, replace, Release::V118, 1).map(|_| ())
}

/// Encode `dataset` as the exact Stata 118 `.dta` bytes [`write_dta_checked`] commits (`path`
/// is used for diagnostics only), so callers can commit them through a descriptor they opened.
pub(crate) fn encode_dta(dataset: &StataDataset, path: &Path) -> Result<Vec<u8>, SessionError> {
    encode_dta_release_with_threads(dataset, path, Release::V118, 1)
}

/// Stream `dataset` as Stata 118 `.dta` directly into any `Write + Seek` target without full-file
/// intermediate buffering, returning the total byte length written.
pub(crate) fn write_dta_v118_to_writer<W: std::io::Write + Seek>(
    dataset: &StataDataset,
    writer: W,
    path: &Path,
    threads: usize,
) -> Result<u64, SessionError> {
    dta_stream::write_dta_v118_to_writer(dataset, writer, path, threads)
}

/// [`write_dta_checked`] in format `release` (`saveold`'s 114/115/117) instead of 118, streaming
/// the observations, with several threads for V118.
///
/// A confined session ([`crate::session::WorkspaceRootPolicy`]) passes the canonical authorised
/// path, so the parent is the canonical authorised directory: the temporary file is created
/// strictly inside it (`O_EXCL`, never through a symbolic link) and renamed (or hard-linked)
/// over the target without walking a `..` or a symbolic link.
///
/// A file in today's format that is worth it comes back, so that the session can know it again.
pub(crate) fn write_dta_release_with_threads(
    dataset: &StataDataset,
    path: &Path,
    replace: bool,
    release: Release,
    threads: usize,
) -> Result<Option<SavedDta>, SessionError> {
    let file = DtaFile::new(dataset, path, release, threads)?;
    // The older releases find out when the file takes its name.
    if release == Release::V118 && !replace && path.exists() {
        return Err(SessionError::runtime(
            602,
            format!("file {} already exists", path.display()),
        ));
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let made =
        crate::outside::may_change_file(path).and_then(|()| crate::outside::create_folders(parent));
    made.map_err(|e| SessionError::IoError {
        message: format!("failed to create directory {}: {e}", parent.display()),
        rc: 603,
    })?;

    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset");
    let tmp_path: PathBuf = parent.join(format!(
        ".{file_name}.rustata-tmp-{}-{seq}",
        std::process::id()
    ));

    let target = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|err| SessionError::IoError {
            message: format!("failed to write {}: {err}", path.display()),
            rc: 603,
        })?;

    // Without a file to replace there is nothing the `rename` waits for.
    #[cfg(target_os = "linux")]
    let written = if replace && path.exists() {
        std::thread::scope(|scope| file.write_to(WriteBehind::new(&target, scope), path))
    } else {
        file.write_to(&target, path)
    };
    #[cfg(not(target_os = "linux"))]
    let written = file.write_to(&target, path);
    let is_kept = matches!(&written, Ok(Some(len)) if is_large_enough(*len));
    let modified = is_kept
        .then(exact_time)
        .flatten()
        .filter(|&now| target.set_modified(now).is_ok());
    drop(target);
    let len = match written {
        Ok(len) => len,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
    };

    commit_temp_file_atomically(&tmp_path, path, replace)?;
    let saved = len.zip(modified);
    Ok(saved.map(|(len, modified)| SavedDta::File { len, modified }))
}

/// The time of now for a file that was just written, exactly. The time that a write leaves is that
/// of the last step of the system's clock, some milliseconds ago, so that two writes in a row can
/// leave the same.
fn exact_time() -> Option<SystemTime> {
    // Some file systems keep steps of 100 ns.
    let now = SystemTime::now();
    let since_1970 = now.duration_since(SystemTime::UNIX_EPOCH).ok()?;
    now.checked_sub(Duration::from_nanos(u64::from(
        since_1970.subsec_nanos() % 100,
    )))
}

/// [`encode_dta`] in format `release`.
pub(crate) fn encode_dta_release_with_threads(
    dataset: &StataDataset,
    path: &Path,
    release: Release,
    threads: usize,
) -> Result<Vec<u8>, SessionError> {
    let file = DtaFile::new(dataset, path, release, threads)?;
    let size = match &file {
        DtaFile::Current { .. } => 0,
        DtaFile::Old(file) => file.size,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(size));
    file.write_to(&mut cursor, path)?;
    Ok(cursor.into_inner())
}

/// A `.dta` file that is about to be written.
enum DtaFile<'a> {
    Current {
        dataset: &'a StataDataset,
        threads: usize,
    },
    Old(OldDtaFile<'a>),
}

/// A file of the releases 114, 115 and 117: `head`, the observations and `tail`.
struct OldDtaFile<'a> {
    head: Vec<u8>,
    rows: dta_stream::RowEncoder<'a>,
    n_obs: usize,
    tail: Vec<u8>,
    size: usize,
}

impl<'a> DtaFile<'a> {
    fn new(
        dataset: &'a StataDataset,
        path: &Path,
        release: Release,
        threads: usize,
    ) -> Result<Self, SessionError> {
        Ok(if release == Release::V118 {
            Self::Current { dataset, threads }
        } else {
            Self::Old(encode_dta_release_legacy(dataset, path, release)?)
        })
    }

    /// Gives the length of a file in today's format.
    fn write_to<W: Write + Seek>(
        &self,
        mut w: W,
        path: &Path,
    ) -> Result<Option<u64>, SessionError> {
        match self {
            Self::Current { dataset, threads } => {
                dta_stream::write_dta_v118_to_writer(dataset, w, path, *threads).map(Some)
            }
            Self::Old(file) => (w.write_all(&file.head))
                .and_then(|()| file.rows.write_rows(&mut w, file.n_obs))
                .and_then(|()| w.write_all(&file.tail))
                .map(|()| None)
                .map_err(|err| SessionError::IoError {
                    message: format!("failed to write {}: {err}", path.display()),
                    rc: 603,
                }),
        }
    }
}

/// Pure-Rust binary `.dta` encoder for `saveold` releases 114 (`version(11)`) and 115
/// (`version(12)`), matching live Stata 19.5: preserves exact in-memory bytes (UTF-8 or legacy
/// raw bytes) verbatim across header label, variable labels, characteristics, `str#` data, and
/// value labels with zero CP1252 mangling and zero `r(603)` failures on raw metadata bytes.
fn encode_dta_binary_v114_v115<'a>(
    dataset: &'a StataDataset,
    path: &Path,
    version_byte: u8,
) -> Result<OldDtaFile<'a>, SessionError> {
    let n_vars = dataset.n_vars();
    let n_obs = dataset.n_obs();
    let nvar_i16 = i16::try_from(n_vars).map_err(|_| SessionError::IoError {
        message: format!(
            "{}: variable count {n_vars} exceeds DTA {version_byte} limit",
            path.display()
        ),
        rc: 603,
    })?;
    let nobs_i32 = i32::try_from(n_obs).map_err(|_| SessionError::IoError {
        message: format!(
            "{}: observation count {n_obs} exceeds DTA {version_byte} limit",
            path.display()
        ),
        rc: 603,
    })?;

    let mut typlist = Vec::with_capacity(n_vars);
    let mut row_len = 0usize;
    for var in dataset.variables() {
        let (code, w): (u8, usize) = match var.storage_type() {
            StataStorageType::Byte => (251, 1),
            StataStorageType::Int => (252, 2),
            StataStorageType::Long => (253, 4),
            StataStorageType::Float => (254, 4),
            StataStorageType::Double => (255, 8),
            StataStorageType::Str(width) => {
                if width == 0 || width > 244 {
                    return Err(SessionError::IoError {
                        message: format!(
                            "{}: string width str{width} on {:?} exceeds DTA {version_byte} limit (str244)",
                            path.display(),
                            var.name
                        ),
                        rc: 459,
                    });
                }
                (width as u8, usize::from(width))
            }
            StataStorageType::StrL => {
                return Err(SessionError::IoError {
                    message: format!(
                        "{}: strL variable {:?} cannot be saved in DTA {version_byte}",
                        path.display(),
                        var.name
                    ),
                    rc: 459,
                });
            }
        };
        typlist.push(code);
        row_len = row_len
            .checked_add(w)
            .ok_or_else(|| SessionError::IoError {
                message: format!("{}: row width overflow", path.display()),
                rc: 603,
            })?;
    }

    let push_padded = |buf: &mut Vec<u8>, raw: &[u8], width: usize| {
        let clean = raw.split(|&b| b == 0).next().unwrap_or(&[]);
        let take = clean.len().min(width.saturating_sub(1));
        buf.extend_from_slice(&clean[..take]);
        buf.resize(buf.len() + (width - take), 0);
    };

    let data_bytes = n_obs
        .checked_mul(row_len)
        .ok_or_else(|| SessionError::IoError {
            message: format!("{}: data size overflow", path.display()),
            rc: 603,
        })?;
    let mut out = Vec::with_capacity(109 + n_vars * 200);

    // 1. Header (109 bytes)
    out.push(version_byte);
    out.push(2); // little-endian
    out.push(1); // filetype
    out.push(0); // unused
    out.extend_from_slice(&nvar_i16.to_le_bytes());
    out.extend_from_slice(&nobs_i32.to_le_bytes());
    let ds_lbl = dataset.dataset_label_raw_bytes().unwrap_or(&[]);
    push_padded(&mut out, ds_lbl, 81);
    push_padded(&mut out, b"", 18); // timestamp
    debug_assert_eq!(out.len(), 109);

    // 2. Descriptors: typlist, varlist (33), srtlist (2*(n+1)), fmtlist (49), lbllist (33), vlblist (81)
    out.extend_from_slice(&typlist);
    for var in dataset.variables() {
        let raw_name = crate::byte_text::text_to_bytes(&var.name);
        push_padded(&mut out, &raw_name, 33);
    }
    let mut sort_written = 0usize;
    for key in dataset.sort_keys() {
        if let Some(idx) = dataset.variable_index(key)
            && sort_written < n_vars
        {
            out.extend_from_slice(&((idx + 1) as i16).to_le_bytes());
            sort_written += 1;
        }
    }
    for _ in sort_written..=n_vars {
        out.extend_from_slice(&0i16.to_le_bytes());
    }
    for var in dataset.variables() {
        push_padded(&mut out, var.display_format.as_bytes(), 49);
    }
    for var in dataset.variables() {
        let vl = var.value_label_name.as_deref().unwrap_or("");
        let raw_vl = crate::byte_text::text_to_bytes(vl);
        push_padded(&mut out, &raw_vl, 33);
    }
    for var in dataset.variables() {
        let lbl = var.label_raw_bytes().unwrap_or(&[]);
        push_padded(&mut out, lbl, 81);
    }

    // 3. Expansion (characteristics, raw bytes verbatim)
    for ((target, name), value) in dataset.characteristics() {
        let raw_val = dataset
            .characteristic_raw_bytes(target, name)
            .unwrap_or(value.as_bytes());
        let clean_val = raw_val.split(|&b| b == 0).next().unwrap_or(&[]);
        let entry_len =
            i32::try_from(33 + 33 + clean_val.len() + 1).map_err(|_| SessionError::IoError {
                message: format!("{}: characteristic length overflow", path.display()),
                rc: 603,
            })?;
        out.push(1);
        out.extend_from_slice(&entry_len.to_le_bytes());
        let raw_target = crate::byte_text::text_to_bytes(target);
        let raw_cname = crate::byte_text::text_to_bytes(name);
        push_padded(&mut out, &raw_target, 33);
        push_padded(&mut out, &raw_cname, 33);
        out.extend_from_slice(clean_val);
        out.push(0);
    }
    out.push(0);
    out.extend_from_slice(&0i32.to_le_bytes());

    // 4. Data records (exact LE numerics + exact raw str# bytes)
    let rows = dta_stream::RowEncoder::new(dataset);
    let head = std::mem::take(&mut out);

    // 5. Value label tables (raw bytes verbatim)
    for (name, entries) in dataset.value_labels() {
        let mut offsets: Vec<i32> = Vec::with_capacity(entries.len());
        let mut values: Vec<i32> = Vec::with_capacity(entries.len());
        let mut text_area: Vec<u8> = Vec::new();
        for (&val, label) in entries {
            let off = i32::try_from(text_area.len()).map_err(|_| SessionError::IoError {
                message: format!("{}: value label text area overflow", path.display()),
                rc: 603,
            })?;
            offsets.push(off);
            values.push(val);
            let raw = dataset
                .value_label_entry_bytes(name, val)
                .unwrap_or(label.as_bytes());
            let clean = raw.split(|&b| b == 0).next().unwrap_or(&[]);
            text_area.extend_from_slice(clean);
            text_area.push(0);
        }
        let n = i32::try_from(entries.len()).map_err(|_| SessionError::IoError {
            message: format!("{}: too many value label entries", path.display()),
            rc: 603,
        })?;
        let txtlen = i32::try_from(text_area.len()).map_err(|_| SessionError::IoError {
            message: format!("{}: value label text length overflow", path.display()),
            rc: 603,
        })?;
        let tbl_len = i32::try_from(8 + entries.len() * 8 + text_area.len()).map_err(|_| {
            SessionError::IoError {
                message: format!("{}: value label table overflow", path.display()),
                rc: 603,
            }
        })?;
        out.extend_from_slice(&tbl_len.to_le_bytes());
        let raw_lname = crate::byte_text::text_to_bytes(name);
        push_padded(&mut out, &raw_lname, 33);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&txtlen.to_le_bytes());
        for off in &offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for val in &values {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&text_area);
    }

    Ok(OldDtaFile {
        size: head.len() + data_bytes + out.len(),
        head,
        rows,
        n_obs,
        tail: out,
    })
}

/// Pure-Rust XML `.dta` release 117 (`saveold` / `saveold, version(13)`) encoder matching
/// live StataNow/SE 19.5 semantics (with empty timestamp, matching V114/V115/V118):
/// - Writes exact in-memory bytes verbatim (UTF-8 such as `café`/`中文`/`Â£` OR legacy raw bytes
///   from V110–V114 files) without CP1252 mangling or `r(603)` failures on non-CP1252 UTF-8.
/// - Writes NUL-terminated `<ch>` characteristic payloads so Stata 19.5 preserves `note0`/`note1`
///   and all dataset/variable characteristics verbatim without truncating the final byte.
/// - Supports `strL` text (`0x82`, NUL-terminated) and binary (`0x81`) GSO records with 4-byte
///   `(u32 v, u32 o)` references and `<map>` offsets matching Stata 13 format 117.
fn encode_dta_xml_v117<'a>(
    dataset: &'a StataDataset,
    path: &Path,
) -> Result<OldDtaFile<'a>, SessionError> {
    let n_vars = dataset.n_vars();
    let n_obs = dataset.n_obs();
    let k_u16 = u16::try_from(n_vars).map_err(|_| SessionError::IoError {
        message: format!(
            "{}: variable count {n_vars} exceeds DTA 117 limit",
            path.display()
        ),
        rc: 603,
    })?;
    let n_u32 = u32::try_from(n_obs).map_err(|_| SessionError::IoError {
        message: format!(
            "{}: observation count {n_obs} exceeds DTA 117 limit",
            path.display()
        ),
        rc: 603,
    })?;

    let mut var_types = Vec::with_capacity(n_vars);
    let mut row_len = 0usize;
    for var in dataset.variables() {
        let (code, w): (u16, usize) = match var.storage_type() {
            StataStorageType::Byte => (65530, 1),
            StataStorageType::Int => (65529, 2),
            StataStorageType::Long => (65528, 4),
            StataStorageType::Float => (65527, 4),
            StataStorageType::Double => (65526, 8),
            StataStorageType::Str(width) => {
                if width == 0 || width > MAX_FIXED_STR_WIDTH {
                    return Err(SessionError::IoError {
                        message: format!(
                            "{}: string width str{width} on {:?} exceeds DTA 117 limit (str2045)",
                            path.display(),
                            var.name
                        ),
                        rc: 603,
                    });
                }
                (width, usize::from(width))
            }
            StataStorageType::StrL => (32768, 8),
        };
        var_types.push(code);
        row_len = row_len
            .checked_add(w)
            .ok_or_else(|| SessionError::IoError {
                message: format!("{}: row width overflow", path.display()),
                rc: 603,
            })?;
    }

    let push_padded = |buf: &mut Vec<u8>, raw: &[u8], width: usize| {
        let clean = raw.split(|&b| b == 0).next().unwrap_or(&[]);
        let take = clean.len().min(width.saturating_sub(1));
        buf.extend_from_slice(&clean[..take]);
        buf.resize(buf.len() + (width - take), 0);
    };

    let data_bytes = n_obs
        .checked_mul(row_len)
        .ok_or_else(|| SessionError::IoError {
            message: format!("{}: data size overflow", path.display()),
            rc: 603,
        })?;
    let mut out = Vec::with_capacity(512 + n_vars * 210);
    let mut slots = [0u64; 14];

    // Slot 0: `<stata_dta><header>...</header>`
    slots[0] = 0;
    out.extend_from_slice(b"<stata_dta><header><release>117</release><byteorder>LSF</byteorder>");
    out.extend_from_slice(b"<K>");
    out.extend_from_slice(&k_u16.to_le_bytes());
    out.extend_from_slice(b"</K><N>");
    out.extend_from_slice(&n_u32.to_le_bytes());
    out.extend_from_slice(b"</N><label>");
    let ds_lbl_raw = dataset.dataset_label_raw_bytes().unwrap_or(&[]);
    let ds_lbl_clean = ds_lbl_raw.split(|&b| b == 0).next().unwrap_or(&[]);
    let ds_lbl = &ds_lbl_clean[..ds_lbl_clean.len().min(80)];
    out.push(ds_lbl.len() as u8);
    out.extend_from_slice(ds_lbl);
    out.extend_from_slice(b"</label><timestamp>");
    out.push(0); // empty timestamp
    out.extend_from_slice(b"</timestamp></header>");

    // Slot 1: `<map>` (14 * u64 LE placeholder)
    slots[1] = out.len() as u64;
    out.extend_from_slice(b"<map>");
    let map_body_start = out.len();
    out.resize(map_body_start + 14 * 8, 0);
    out.extend_from_slice(b"</map>");

    // Slot 2: `<variable_types>`
    slots[2] = out.len() as u64;
    out.extend_from_slice(b"<variable_types>");
    for &code in &var_types {
        out.extend_from_slice(&code.to_le_bytes());
    }
    out.extend_from_slice(b"</variable_types>");

    // Slot 3: `<varnames>` (33-byte NUL-padded slots)
    slots[3] = out.len() as u64;
    out.extend_from_slice(b"<varnames>");
    for var in dataset.variables() {
        let raw_name = crate::byte_text::text_to_bytes(&var.name);
        push_padded(&mut out, &raw_name, 33);
    }
    out.extend_from_slice(b"</varnames>");

    // Slot 4: `<sortlist>` ((K + 1) * u16 LE, 1-based indices terminated by 0)
    slots[4] = out.len() as u64;
    out.extend_from_slice(b"<sortlist>");
    let mut sort_written = 0usize;
    for key in dataset.sort_keys() {
        if let Some(idx) = dataset.variable_index(key)
            && sort_written < n_vars
        {
            out.extend_from_slice(&((idx + 1) as u16).to_le_bytes());
            sort_written += 1;
        }
    }
    for _ in sort_written..=n_vars {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(b"</sortlist>");

    // Slot 5: `<formats>` (49-byte NUL-padded slots)
    slots[5] = out.len() as u64;
    out.extend_from_slice(b"<formats>");
    for var in dataset.variables() {
        push_padded(&mut out, var.display_format.as_bytes(), 49);
    }
    out.extend_from_slice(b"</formats>");

    // Slot 6: `<value_label_names>` (33-byte NUL-padded slots)
    slots[6] = out.len() as u64;
    out.extend_from_slice(b"<value_label_names>");
    for var in dataset.variables() {
        let vl = var.value_label_name.as_deref().unwrap_or("");
        let raw_vl = crate::byte_text::text_to_bytes(vl);
        push_padded(&mut out, &raw_vl, 33);
    }
    out.extend_from_slice(b"</value_label_names>");

    // Slot 7: `<variable_labels>` (81-byte NUL-padded raw bytes)
    slots[7] = out.len() as u64;
    out.extend_from_slice(b"<variable_labels>");
    for var in dataset.variables() {
        let lbl = var.label_raw_bytes().unwrap_or(&[]);
        push_padded(&mut out, lbl, 81);
    }
    out.extend_from_slice(b"</variable_labels>");

    // Slot 8: `<characteristics>` (33-byte target + 33-byte name + raw bytes + trailing NUL)
    slots[8] = out.len() as u64;
    out.extend_from_slice(b"<characteristics>");
    for ((target, name), value) in dataset.characteristics() {
        let raw_val = dataset
            .characteristic_raw_bytes(target, name)
            .unwrap_or(value.as_bytes());
        let clean_val = raw_val.split(|&b| b == 0).next().unwrap_or(&[]);
        let entry_len =
            u32::try_from(33 + 33 + clean_val.len() + 1).map_err(|_| SessionError::IoError {
                message: format!("{}: V117 characteristic length overflow", path.display()),
                rc: 603,
            })?;
        out.extend_from_slice(b"<ch>");
        out.extend_from_slice(&entry_len.to_le_bytes());
        let raw_target = crate::byte_text::text_to_bytes(target);
        let raw_cname = crate::byte_text::text_to_bytes(name);
        push_padded(&mut out, &raw_target, 33);
        push_padded(&mut out, &raw_cname, 33);
        out.extend_from_slice(clean_val);
        out.push(0);
        out.extend_from_slice(b"</ch>");
    }
    out.extend_from_slice(b"</characteristics>");

    // Slot 9: `<data>` (LE numerics + raw str# bytes + 8-byte `(u32 v, u32 o)` strL refs)
    slots[9] = out.len() as u64;
    out.extend_from_slice(b"<data>");
    let encode_ref = |v: u32, o: u64| (u64::from(v) | o << 32).to_le_bytes();
    let (strl_refs, strl_records) =
        dta_stream::plan_long_texts(dataset, encode_ref, |_, _, _| Ok(()))?;
    let mut rows = dta_stream::RowEncoder::new(dataset);
    rows.strl_refs = strl_refs;
    let mut head = std::mem::take(&mut out);
    let rows_end = head.len() + data_bytes;
    out.extend_from_slice(b"</data>");

    // Slot 10: `<strls>` (`GSO` + u32 v + u32 o + u8 t + u32 len + payload)
    slots[10] = (rows_end + out.len()) as u64;
    out.extend_from_slice(b"<strls>");
    for (v, o, value) in strl_records {
        let (t, payload, end): (u8, &[u8], &[u8]) = match value {
            StrLValue::Text(text) => (0x82, text.as_bytes(), &[0]),
            StrLValue::Binary(bytes) => (0x81, bytes, &[]),
        };
        let len = payload.len() + end.len();
        let len_u32 = u32::try_from(len).map_err(|_| SessionError::IoError {
            message: format!("{}: V117 strL payload exceeds 4 GiB", path.display()),
            rc: 603,
        })?;
        out.extend_from_slice(b"GSO");
        out.extend_from_slice(&v.to_le_bytes());
        out.extend_from_slice(&(o as u32).to_le_bytes());
        out.push(t);
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(end);
    }
    out.extend_from_slice(b"</strls>");

    // Slot 11: `<value_labels>` (raw bytes verbatim, 33-byte name + 3-byte pad)
    slots[11] = (rows_end + out.len()) as u64;
    out.extend_from_slice(b"<value_labels>");
    for (name, entries) in dataset.value_labels() {
        let mut offsets: Vec<i32> = Vec::with_capacity(entries.len());
        let mut values: Vec<i32> = Vec::with_capacity(entries.len());
        let mut text_area: Vec<u8> = Vec::new();
        for (&val, label) in entries {
            let off = i32::try_from(text_area.len()).map_err(|_| SessionError::IoError {
                message: format!("{}: V117 value label text area overflow", path.display()),
                rc: 603,
            })?;
            offsets.push(off);
            values.push(val);
            let raw = dataset
                .value_label_entry_bytes(name, val)
                .unwrap_or(label.as_bytes());
            let clean = raw.split(|&b| b == 0).next().unwrap_or(&[]);
            text_area.extend_from_slice(clean);
            text_area.push(0);
        }
        let n = i32::try_from(entries.len()).map_err(|_| SessionError::IoError {
            message: format!("{}: V117 too many value label entries", path.display()),
            rc: 603,
        })?;
        let txtlen = i32::try_from(text_area.len()).map_err(|_| SessionError::IoError {
            message: format!("{}: V117 value label text length overflow", path.display()),
            rc: 603,
        })?;
        let tbl_len = i32::try_from(8 + entries.len() * 8 + text_area.len()).map_err(|_| {
            SessionError::IoError {
                message: format!("{}: V117 value label table overflow", path.display()),
                rc: 603,
            }
        })?;
        out.extend_from_slice(b"<lbl>");
        out.extend_from_slice(&tbl_len.to_le_bytes());
        let raw_lname = crate::byte_text::text_to_bytes(name);
        push_padded(&mut out, &raw_lname, 33);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&txtlen.to_le_bytes());
        for off in &offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for val in &values {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&text_area);
        out.extend_from_slice(b"</lbl>");
    }
    out.extend_from_slice(b"</value_labels>");

    // Slot 12: `</stata_dta>`, Slot 13: EOF
    slots[12] = (rows_end + out.len()) as u64;
    out.extend_from_slice(b"</stata_dta>");
    slots[13] = (rows_end + out.len()) as u64;

    for (idx, &pos) in slots.iter().enumerate() {
        let off = map_body_start + idx * 8;
        head[off..off + 8].copy_from_slice(&pos.to_le_bytes());
    }
    Ok(OldDtaFile {
        size: rows_end + out.len(),
        head,
        rows,
        n_obs,
        tail: out,
    })
}

/// Encode `dataset` in legacy `saveold` release (114, 115, or 117).
fn encode_dta_release_legacy<'a>(
    dataset: &'a StataDataset,
    path: &Path,
    release: Release,
) -> Result<OldDtaFile<'a>, SessionError> {
    // Validate every column upfront before creating or modifying any file.
    for var in dataset.variables() {
        if var.len() != dataset.n_obs() {
            return Err(SessionError::IoError {
                message: format!(
                    "{}: variable {:?} length {} != dataset n_obs {}",
                    path.display(),
                    var.name,
                    var.len(),
                    dataset.n_obs()
                ),
                rc: 603,
            });
        }
        var.data().validate().map_err(|err| SessionError::IoError {
            message: format!("{}: invalid data in {:?}: {err}", path.display(), var.name),
            rc: 603,
        })?;
    }

    if release == Release::V114 {
        return encode_dta_binary_v114_v115(dataset, path, 114);
    }
    if release == Release::V115 {
        return encode_dta_binary_v114_v115(dataset, path, 115);
    }
    if release == Release::V117 {
        return encode_dta_xml_v117(dataset, path);
    }

    Err(SessionError::IoError {
        message: format!("{}: unsupported DTA release", path.display()),
        rc: 603,
    })
}

/// Create `path` as a NEW file holding `bytes`: `O_CREAT | O_EXCL`, so an existing entry at the
/// temporary name (including a planted symbolic link) is never followed or overwritten. A file
/// this call created is removed again when writing it fails.
pub(crate) fn write_new_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    crate::outside::may_change_file(path)?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    if let Err(err) = file.write_all(bytes).and_then(|()| file.flush()) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(err);
    }
    Ok(())
}

fn commit_temp_file_atomically(
    tmp_path: &Path,
    path: &Path,
    replace: bool,
) -> Result<(), SessionError> {
    let commit_res = if let Err(err) = crate::outside::may_change_file(path) {
        Err(err)
    } else if replace {
        fs::rename(tmp_path, path)
    } else {
        // `hard_link` fails atomically with `AlreadyExists` if `path` exists (no race window).
        match fs::hard_link(tmp_path, path) {
            Ok(()) => {
                let _ = fs::remove_file(tmp_path);
                Ok(())
            }
            Err(err) => {
                let _ = fs::remove_file(tmp_path);
                Err(err)
            }
        }
    };

    if let Err(err) = commit_res {
        let _ = fs::remove_file(tmp_path);
        if err.kind() == std::io::ErrorKind::AlreadyExists {
            return Err(SessionError::runtime(
                602,
                format!("file {} already exists", path.display()),
            ));
        }
        return Err(SessionError::IoError {
            message: format!("failed to write {}: {err}", path.display()),
            rc: 603,
        });
    }
    Ok(())
}

pub(crate) fn encode_v118_characteristics_body_raw(
    dataset: &StataDataset,
    path: &Path,
) -> Result<Vec<u8>, SessionError> {
    let mut out = Vec::new();
    for ((target, name), value) in dataset.characteristics() {
        let target_bytes = encode_fixed_v118_name(target, path, "characteristic target")?;
        let name_bytes = encode_fixed_v118_name(name, path, "characteristic name")?;
        let val_bytes = dataset
            .characteristic_raw_bytes(target, name)
            .unwrap_or(value.as_bytes());
        let val_len = val_bytes.len() + 1;
        let total_len = u32::try_from(V118_NAME_FIELD_LEN * 2 + val_len).map_err(|_| {
            SessionError::IoError {
                message: format!("{}: characteristic value too large", path.display()),
                rc: 603,
            }
        })?;
        out.extend_from_slice(b"<ch>");
        out.extend_from_slice(&total_len.to_le_bytes());
        out.extend_from_slice(&target_bytes);
        out.extend_from_slice(&name_bytes);
        out.extend_from_slice(val_bytes);
        out.push(0);
        out.extend_from_slice(b"</ch>");
    }
    Ok(out)
}

pub(crate) fn encode_v118_value_labels_body_raw(
    dataset: &StataDataset,
    path: &Path,
) -> Result<Vec<u8>, SessionError> {
    let mut out = Vec::new();
    for (name, entries) in dataset.value_labels() {
        let name_bytes = encode_fixed_v118_name(name, path, "value label name")?;
        let mut offsets: Vec<u32> = Vec::with_capacity(entries.len());
        let mut values: Vec<i32> = Vec::with_capacity(entries.len());
        let mut text_area: Vec<u8> = Vec::new();

        for (&val, label) in entries {
            let offset = u32::try_from(text_area.len()).map_err(|_| SessionError::IoError {
                message: format!("{}: value label text area overflow", path.display()),
                rc: 603,
            })?;
            offsets.push(offset);
            values.push(val);
            let raw = dataset
                .value_label_entry_bytes(name, val)
                .unwrap_or(label.as_bytes());
            text_area.extend_from_slice(raw);
            text_area.push(0);
        }

        let n = u32::try_from(entries.len()).map_err(|_| SessionError::IoError {
            message: format!("{}: too many value label entries", path.display()),
            rc: 603,
        })?;
        let text_len = u32::try_from(text_area.len()).map_err(|_| SessionError::IoError {
            message: format!("{}: value label text exceeds u32", path.display()),
            rc: 603,
        })?;
        let set_len = 8u32
            .checked_add(n.saturating_mul(8))
            .and_then(|v| v.checked_add(text_len))
            .ok_or_else(|| SessionError::IoError {
                message: format!("{}: value label section length overflow", path.display()),
                rc: 603,
            })?;

        out.extend_from_slice(b"<lbl>");
        out.extend_from_slice(&set_len.to_le_bytes());
        out.extend_from_slice(&name_bytes);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&text_len.to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for val in values {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&text_area);
        out.extend_from_slice(b"</lbl>");
    }
    Ok(out)
}

fn encode_fixed_v118_name(
    text: &str,
    path: &Path,
    kind: &str,
) -> Result<[u8; V118_NAME_FIELD_LEN], SessionError> {
    let bytes = crate::byte_text::text_to_bytes(text);
    if bytes.len() >= V118_NAME_FIELD_LEN {
        return Err(SessionError::IoError {
            message: format!(
                "{}: {kind} {:?} exceeds DTA 118 128-byte limit",
                path.display(),
                text
            ),
            rc: 603,
        });
    }
    let mut buf = [0u8; V118_NAME_FIELD_LEN];
    buf[..bytes.len()].copy_from_slice(&bytes);
    Ok(buf)
}

fn push_dta_value(
    builder: &mut RawColumnBuilder,
    value: &Value<'_>,
    path: &Path,
    row_idx: usize,
) -> Result<(), SessionError> {
    match (builder, value) {
        (slot @ RawColumnBuilder::Byte(_), Value::Byte(b)) => match b {
            StataByte::Present(v) => {
                if let Some(p) = PackedByte::try_finite(*v) {
                    if let RawColumnBuilder::Byte(col) = slot {
                        col.push(p);
                    }
                } else {
                    let prev = match std::mem::replace(
                        slot,
                        RawColumnBuilder::BytePromotedToInt(PackedCol::new()),
                    ) {
                        RawColumnBuilder::Byte(c) => c,
                        _ => unreachable!(),
                    };
                    let mut promoted = PackedCol::with_capacity(prev.len() + 1);
                    for cell in prev.as_slice() {
                        promoted.push(match cell.missing_tag() {
                            Some(tag) => PackedInt::missing(tag),
                            None => PackedInt::finite(i16::from(cell.raw())),
                        });
                    }
                    promoted.push(PackedInt::finite(i16::from(*v)));
                    *slot = RawColumnBuilder::BytePromotedToInt(promoted);
                }
            }
            StataByte::Missing(m) => {
                if let RawColumnBuilder::Byte(col) = slot {
                    col.push(PackedByte::missing(from_dta_missing(*m)));
                }
            }
        },
        (RawColumnBuilder::BytePromotedToInt(col), Value::Byte(b)) => col.push(match b {
            StataByte::Present(v) => PackedInt::finite(i16::from(*v)),
            StataByte::Missing(m) => PackedInt::missing(from_dta_missing(*m)),
        }),
        (slot @ RawColumnBuilder::Int(_), Value::Int(v)) => match v {
            StataInt::Present(x) => {
                if let Some(p) = PackedInt::try_finite(*x) {
                    if let RawColumnBuilder::Int(col) = slot {
                        col.push(p);
                    }
                } else {
                    let prev = match std::mem::replace(
                        slot,
                        RawColumnBuilder::IntPromotedToLong(PackedCol::new()),
                    ) {
                        RawColumnBuilder::Int(c) => c,
                        _ => unreachable!(),
                    };
                    let mut promoted = PackedCol::with_capacity(prev.len() + 1);
                    for cell in prev.as_slice() {
                        promoted.push(match cell.missing_tag() {
                            Some(tag) => PackedLong::missing(tag),
                            None => PackedLong::finite(i32::from(cell.raw())),
                        });
                    }
                    promoted.push(PackedLong::finite(i32::from(*x)));
                    *slot = RawColumnBuilder::IntPromotedToLong(promoted);
                }
            }
            StataInt::Missing(m) => {
                if let RawColumnBuilder::Int(col) = slot {
                    col.push(PackedInt::missing(from_dta_missing(*m)));
                }
            }
        },
        (RawColumnBuilder::IntPromotedToLong(col), Value::Int(v)) => col.push(match v {
            StataInt::Present(x) => PackedLong::finite(i32::from(*x)),
            StataInt::Missing(m) => PackedLong::missing(from_dta_missing(*m)),
        }),
        (slot @ RawColumnBuilder::Long(_), Value::Long(v)) => match v {
            StataLong::Present(x) => {
                if let Some(p) = PackedLong::try_finite(*x) {
                    if let RawColumnBuilder::Long(col) = slot {
                        col.push(p);
                    }
                } else {
                    let prev = match std::mem::replace(
                        slot,
                        RawColumnBuilder::LongPromotedToDouble(PackedCol::new()),
                    ) {
                        RawColumnBuilder::Long(c) => c,
                        _ => unreachable!(),
                    };
                    let mut promoted = PackedCol::with_capacity(prev.len() + 1);
                    for cell in prev.as_slice() {
                        promoted.push(match cell.missing_tag() {
                            Some(tag) => PackedDouble::missing(tag),
                            None => PackedDouble::finite(f64::from(cell.raw())),
                        });
                    }
                    promoted.push(PackedDouble::finite(f64::from(*x)));
                    *slot = RawColumnBuilder::LongPromotedToDouble(promoted);
                }
            }
            StataLong::Missing(m) => {
                if let RawColumnBuilder::Long(col) = slot {
                    col.push(PackedLong::missing(from_dta_missing(*m)));
                }
            }
        },
        (RawColumnBuilder::LongPromotedToDouble(col), Value::Long(v)) => col.push(match v {
            StataLong::Present(x) => PackedDouble::finite(f64::from(*x)),
            StataLong::Missing(m) => PackedDouble::missing(from_dta_missing(*m)),
        }),
        (slot @ RawColumnBuilder::Float(_), Value::Float(v)) => match v {
            StataFloat::Present(x) => {
                if let Some(p) = PackedFloat::try_finite(*x) {
                    if let RawColumnBuilder::Float(col) = slot {
                        col.push(p);
                    }
                } else if x.is_finite() && *x < MIN_STATA_FLOAT {
                    let prev = match std::mem::replace(
                        slot,
                        RawColumnBuilder::FloatPromotedToDouble(PackedCol::new()),
                    ) {
                        RawColumnBuilder::Float(c) => c,
                        _ => unreachable!(),
                    };
                    let mut promoted = PackedCol::with_capacity(prev.len() + 1);
                    for cell in prev.as_slice() {
                        promoted.push(match cell.missing_tag() {
                            Some(tag) => PackedDouble::missing(tag),
                            None => PackedDouble::finite(f64::from(cell.raw())),
                        });
                    }
                    promoted.push(PackedDouble::finite(f64::from(*x)));
                    *slot = RawColumnBuilder::FloatPromotedToDouble(promoted);
                } else if let RawColumnBuilder::Float(col) = slot {
                    col.push(PackedFloat::MISSING_DOT);
                }
            }
            StataFloat::Missing(m) => {
                if let RawColumnBuilder::Float(col) = slot {
                    col.push(PackedFloat::missing(from_dta_missing(*m)));
                }
            }
        },
        (RawColumnBuilder::FloatPromotedToDouble(col), Value::Float(v)) => col.push(match v {
            StataFloat::Present(x) => {
                if x.is_finite() && *x <= crate::dataset::MAX_STATA_FLOAT {
                    PackedDouble::finite(f64::from(*x))
                } else {
                    PackedDouble::MISSING_DOT
                }
            }
            StataFloat::Missing(m) => PackedDouble::missing(from_dta_missing(*m)),
        }),
        (RawColumnBuilder::Double(col), Value::Double(v)) => match v {
            StataDouble::Present(x) => {
                if let Some(p) = PackedDouble::try_finite(*x) {
                    col.push(p);
                } else if !x.is_finite() || *x > MAX_STATA_DOUBLE {
                    col.push(PackedDouble::MISSING_DOT);
                } else {
                    return Err(SessionError::IoError {
                        message: format!(
                            "{}: double value {x} at row {row_idx} below Stata minimum",
                            path.display()
                        ),
                        rc: 610,
                    });
                }
            }
            StataDouble::Missing(m) => col.push(PackedDouble::missing(from_dta_missing(*m))),
        },
        (
            RawColumnBuilder::Str {
                bytes,
                lens,
                max_len,
                ..
            },
            Value::String(s),
        ) => {
            let raw = s.as_bytes();
            let nul_end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let slice = &raw[..nul_end];
            bytes.extend_from_slice(slice);
            lens.push(slice.len());
            if slice.len() > *max_len {
                *max_len = slice.len();
            }
        }
        (RawColumnBuilder::StrL(refs), Value::LongStringRef(r)) => {
            refs.push(*r);
        }
        _ => {
            return Err(SessionError::IoError {
                message: format!(
                    "{}: schema/value type mismatch at row {row_idx}",
                    path.display()
                ),
                rc: 610,
            });
        }
    }
    Ok(())
}

fn non_empty(s: &str) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn map_dta_read_err(path: &Path, err: DtaError) -> SessionError {
    SessionError::IoError {
        message: format!("failed to read {}: {err}", path.display()),
        rc: 610,
    }
}

const fn from_dta_missing(m: MissingValue) -> StataMissing {
    match m {
        MissingValue::System => StataMissing::Dot,
        MissingValue::A => StataMissing::A,
        MissingValue::B => StataMissing::B,
        MissingValue::C => StataMissing::C,
        MissingValue::D => StataMissing::D,
        MissingValue::E => StataMissing::E,
        MissingValue::F => StataMissing::F,
        MissingValue::G => StataMissing::G,
        MissingValue::H => StataMissing::H,
        MissingValue::I => StataMissing::I,
        MissingValue::J => StataMissing::J,
        MissingValue::K => StataMissing::K,
        MissingValue::L => StataMissing::L,
        MissingValue::M => StataMissing::M,
        MissingValue::N => StataMissing::N,
        MissingValue::O => StataMissing::O,
        MissingValue::P => StataMissing::P,
        MissingValue::Q => StataMissing::Q,
        MissingValue::R => StataMissing::R,
        MissingValue::S => StataMissing::S,
        MissingValue::T => StataMissing::T,
        MissingValue::U => StataMissing::U,
        MissingValue::V => StataMissing::V,
        MissingValue::W => StataMissing::W,
        MissingValue::X => StataMissing::X,
        MissingValue::Y => StataMissing::Y,
        MissingValue::Z => StataMissing::Z,
    }
}
