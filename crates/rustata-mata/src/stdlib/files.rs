//! File I/O (`fopen()` ... `fclose()`), `findfile()`, `unlink()`, timers, and dataset
//! mutation (`st_dropvar()`, `st_keepvar()`, `st_dropobsif()`, ..., `st_varrename()`,
//! `st_updata()`).
//!
//! Files are opened through [`MataHost::resolve_path`], so the session's working directory
//! and confinement policy apply. Error codes follow Stata: `fopen()` aborts with `r(601)`
//! (file not found), `r(602)` (file already exists, mode `"w"`), or `r(603)` (cannot
//! open); the `_` forms return the negated code instead. `fget()`/`fread()` return
//! `J(0, 0, "")` at end of file and `fstatus()` is then `-1`.

use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use super::*;
use crate::host::TimerOp;

#[cfg(test)]
mod tests;

/// Counts what may have written to files besides the functions here: Stata commands, and all that
/// happens between two runs of Mata.
static OTHERS: AtomicU64 = AtomicU64::new(0);

/// To be called after Stata commands: what a handle knows about its file may be old now.
pub(crate) fn others_ran() {
    OTHERS.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// For tests: handles ask the file each time.
    static KNOWS_NOTHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What holds as long as nothing else has written to the file, with the [`OTHERS`] of its time.
#[derive(Debug, Clone, Copy)]
struct Since<T>(T, u64);

impl<T> Since<T> {
    fn now(known: T) -> Self {
        Self(known, OTHERS.load(Ordering::Relaxed))
    }

    fn still_holds(&self) -> bool {
        #[cfg(test)]
        if KNOWS_NOTHING.get() {
            return false;
        }
        self.1 == OTHERS.load(Ordering::Relaxed)
    }
}

/// What has been read of a file beyond the last line that `fget()` returned.
#[derive(Debug, Default)]
struct Ahead {
    bytes: Vec<u8>,
    /// The next line begins here.
    at: usize,
    /// Whether the last line came from `bytes`, too.
    goes_on: bool,
    /// Set while nobody else has written to the file.
    is_new: Option<Since<()>>,
}

impl Ahead {
    /// Most bytes of one read. The first one is short: perhaps there is only one line to get.
    const MOST: usize = 1 << 16;
    const FIRST: usize = 1 << 12;

    fn rest(&self) -> &[u8] {
        &self.bytes[self.at..]
    }

    /// Put the place of `file` back to where the next line begins, and forget what comes there.
    fn give_back(&mut self, file: &mut std::fs::File) -> std::io::Result<()> {
        if !self.rest().is_empty() {
            file.seek(SeekFrom::Current(-(self.rest().len() as i64)))?;
        }
        self.bytes.clear();
        self.at = 0;
        self.goes_on = false;
        Ok(())
    }

    /// Read more of `file`. False at its end.
    fn read_more(&mut self, file: &mut std::fs::File) -> Result<bool, NoLine> {
        if self.at > 0 {
            if self.bytes.capacity() > 4 * Self::MOST && self.rest().len() <= Self::MOST {
                let mut rest = crate::value::alloc_elements::<u8>(1, self.rest().len())
                    .map_err(NoLine::Memory)?;
                rest.extend_from_slice(self.rest());
                self.bytes = rest;
            } else {
                self.bytes.drain(..self.at);
            }
            self.at = 0;
        }
        let most = if self.goes_on {
            Self::MOST
        } else {
            Self::FIRST
        };
        self.goes_on = true;
        make_room(&mut self.bytes, most, None).map_err(NoLine::Memory)?;
        let had = self.bytes.len();
        self.bytes.resize(had + most, 0);
        let read = file.read(&mut self.bytes[had..]);
        self.bytes.truncate(had + *read.as_ref().unwrap_or(&0));
        Ok(read? > 0)
    }
}

/// Why `fget()` has no line and is not at the end of the file either.
#[derive(Debug)]
enum NoLine {
    File,
    Memory(MataError),
}

impl From<std::io::Error> for NoLine {
    fn from(_: std::io::Error) -> Self {
        Self::File
    }
}

/// What two handles of the same file have in common.
#[derive(Debug, PartialEq, Eq)]
enum Place {
    /// Device and number of the file there.
    #[cfg(unix)]
    Disk(u64, u64),
    Path(PathBuf),
}

impl Place {
    fn of(file: &FileBacking, path: &Path) -> Self {
        let FileBacking::Native { file, .. } = file else {
            return Self::Path(path.to_path_buf());
        };
        #[cfg(unix)]
        if let Ok(found) = file.metadata() {
            use std::os::unix::fs::MetadataExt as _;
            return Self::Disk(found.dev(), found.ino());
        }
        #[cfg(not(unix))]
        let _ = file;
        Self::Path(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()))
    }
}

#[derive(Debug)]
enum FileBacking {
    Native {
        file: std::fs::File,
        ahead: Ahead,
    },
    /// In-memory virtual file opened for `"r"`, `"w"`, or `"rw"`.
    /// Never overwrites the virtual filesystem on `fclose`; writes are overlaid immediately onto
    /// the live virtual file in `fput`/`fwrite`.
    Memory {
        path: PathBuf,
        cursor: Cursor<Vec<u8>>,
        readable: bool,
        writable: bool,
        /// Set while the live file has the bytes of `cursor`.
        is_live: Option<Since<()>>,
    },
    /// In-memory virtual file opened in `"a"` (append-only) mode. Every write appends directly to
    /// the host virtual filesystem (`O_APPEND` semantics), so concurrent append handles never
    /// clobber each other's writes or overwrite newer data on `fclose`.
    MemoryAppend {
        path: PathBuf,
        pos: u64,
        /// Length of the live file.
        len: Option<Since<u64>>,
    },
}

enum WriteAction {
    Done,
    MemoryOverlay {
        path: PathBuf,
        offset: usize,
        bytes: Vec<u8>,
    },
    MemoryAppend {
        path: PathBuf,
        bytes: Vec<u8>,
        /// Length of the live file afterwards, if it is known.
        new_len: Option<u64>,
    },
}

impl Read for FileBacking {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Native { file, ahead } => {
                ahead.give_back(file)?;
                file.read(buf)
            }
            Self::Memory {
                cursor, readable, ..
            } => {
                if !*readable {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "file not opened for reading",
                    ));
                }
                cursor.read(buf)
            }
            Self::MemoryAppend { .. } => Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file not opened for reading",
            )),
        }
    }
}

impl FileBacking {
    fn write_bytes_plan(&mut self, bytes: &[u8]) -> std::io::Result<WriteAction> {
        match self {
            Self::Native { file, ahead } => {
                ahead.give_back(file)?;
                file.write_all(bytes)?;
                Ok(WriteAction::Done)
            }
            Self::Memory {
                path,
                cursor,
                writable,
                is_live,
                ..
            } => {
                if !*writable {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "file is read-only",
                    ));
                }
                let offset = cursor.position() as usize;
                let is_at_end = offset == cursor.get_ref().len();
                cursor.write_all(bytes)?;
                if is_live.take().is_some_and(|known| known.still_holds()) && is_at_end {
                    return Ok(WriteAction::MemoryAppend {
                        path: path.clone(),
                        bytes: bytes.to_vec(),
                        new_len: Some(cursor.get_ref().len() as u64),
                    });
                }
                Ok(WriteAction::MemoryOverlay {
                    path: path.clone(),
                    offset,
                    bytes: bytes.to_vec(),
                })
            }
            Self::MemoryAppend { path, pos, len } => {
                *pos = pos.saturating_add(bytes.len() as u64);
                let len = len.take().filter(Since::still_holds);
                Ok(WriteAction::MemoryAppend {
                    path: path.clone(),
                    bytes: bytes.to_vec(),
                    new_len: len.map(|len| len.0.saturating_add(bytes.len() as u64)),
                })
            }
        }
    }

    fn sync_memory_after_write(&mut self, new_len_or_buf: Result<Vec<u8>, u64>) {
        match (self, new_len_or_buf) {
            (
                Self::Memory {
                    cursor, is_live, ..
                },
                Ok(latest),
            ) => {
                let pos = cursor.position();
                *cursor = Cursor::new(latest);
                cursor.set_position(pos);
                *is_live = Some(Since::now(()));
            }
            // Its new bytes are at the end of both.
            (Self::Memory { is_live, .. }, Err(_)) => *is_live = Some(Since::now(())),
            (Self::MemoryAppend { pos, len, .. }, Err(new_len)) => {
                *pos = new_len;
                *len = Some(Since::now(new_len));
            }
            _ => {}
        }
    }

    /// Another handle has written to the file.
    fn another_wrote(&mut self) {
        match self {
            Self::Native { ahead, .. } => ahead.is_new = None,
            Self::Memory { is_live, .. } => *is_live = None,
            Self::MemoryAppend { len, .. } => *len = None,
        }
    }

    /// Where the file is read or written next.
    fn tell(&mut self) -> std::io::Result<u64> {
        match self {
            Self::Native { file, ahead } => Ok(file.stream_position()? - ahead.rest().len() as u64),
            _ => self.stream_position(),
        }
    }

    /// What is known of the file from the next line on.
    fn rest(&self) -> std::io::Result<&[u8]> {
        match self {
            Self::Native { ahead, .. } => Ok(ahead.rest()),
            Self::Memory {
                cursor,
                readable: true,
                ..
            } => {
                let bytes = cursor.get_ref();
                let at = usize::try_from(cursor.position()).unwrap_or(usize::MAX);
                Ok(&bytes[at.min(bytes.len())..])
            }
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file not opened for reading",
            )),
        }
    }

    /// Add to [`Self::rest`]. False at the end of the file.
    fn read_more(&mut self) -> Result<bool, NoLine> {
        match self {
            Self::Native { file, ahead } => ahead.read_more(file),
            _ => Ok(false),
        }
    }

    /// The next line begins `bytes` further on, which are part of [`Self::rest`].
    fn skip(&mut self, bytes: usize) {
        match self {
            Self::Native { ahead, .. } => ahead.at += bytes,
            Self::Memory { cursor, .. } => cursor.set_position(cursor.position() + bytes as u64),
            Self::MemoryAppend { .. } => {}
        }
    }

    fn memory_append_path(&self) -> Option<PathBuf> {
        match self {
            Self::MemoryAppend { path, .. } => Some(path.clone()),
            _ => None,
        }
    }

    fn seek_with_end_len(&mut self, pos: SeekFrom, end_len: Option<u64>) -> std::io::Result<u64> {
        match self {
            Self::Native { file, ahead } => {
                ahead.give_back(file)?;
                file.seek(pos)
            }
            Self::Memory { cursor, .. } => cursor.seek(pos),
            Self::MemoryAppend { pos: cur, .. } => {
                let next = match pos {
                    SeekFrom::Start(n) => n,
                    SeekFrom::Current(d) => (*cur as i128 + i128::from(d)).max(0) as u64,
                    SeekFrom::End(d) => {
                        let base = end_len.unwrap_or(*cur);
                        (base as i128 + i128::from(d)).max(0) as u64
                    }
                };
                *cur = next;
                Ok(next)
            }
        }
    }
}

impl Seek for FileBacking {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.seek_with_end_len(pos, None)
    }
}

/// One open file.
#[derive(Debug, Clone)]
pub(crate) struct OpenFile {
    file: Arc<Mutex<FileBacking>>,
    status: i32,
    /// Not opened with `"r"`.
    is_writable: bool,
    place: Arc<Place>,
}

/// Open files (handle = index) and the VM's own timers.
#[derive(Debug, Clone, Default)]
pub(crate) struct FileTable {
    files: Vec<Option<OpenFile>>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Timers {
    timers: std::collections::BTreeMap<usize, (f64, f64, Option<Instant>)>,
}

/// Error text shared by file errors and `ferrortext()`.
fn io_text(code: i32) -> &'static str {
    match code {
        601 => "file not found",
        602 => "file already exists",
        603 => "file could not be opened",
        _ => "I/O error",
    }
}

fn io_error(code: i32, what: &str) -> MataError {
    MataError::runtime(code, format!("{what}: {}", io_text(code)))
}

fn open(c: &mut Call<'_>) -> MataResult<Result<usize, i32>> {
    c.arity(2, 3)?;
    let name = c.str_scalar(0)?;
    let mode = c.str_scalar(1)?.trim().to_ascii_lowercase();
    let path = match c.host_mut().resolve_path(&name) {
        Ok(p) => p,
        Err(_) => return Ok(Err(603)),
    };
    let is_writable = mode != "r";
    if is_writable {
        c.host_mut().write_waiting_text();
        others_ran();
    }
    let here = path.clone();
    let backing = if let Some(bytes) = c.host_mut().builtin_virtual_file(&path) {
        match mode.as_str() {
            "r" => FileBacking::Memory {
                path,
                cursor: Cursor::new(bytes.to_vec()),
                readable: true,
                writable: false,
                is_live: None,
            },
            "w" => return Ok(Err(602)),
            "rw" | "a" => return Ok(Err(603)),
            _ => return Err(range_error(&c.what())),
        }
    } else if c.host_mut().is_builtin_virtual_path(&path) {
        match mode.as_str() {
            "r" => return Ok(Err(601)),
            "w" => {
                return Ok(Err(if c.host_mut().fs_exists(&path) {
                    602
                } else {
                    603
                }));
            }
            "rw" | "a" => return Ok(Err(603)),
            _ => return Err(range_error(&c.what())),
        }
    } else if c.host_mut().fs_uses_virtual() {
        match mode.as_str() {
            "r" => {
                if !c.host_mut().fs_is_file(&path) {
                    return Ok(Err(601));
                }
                let bytes = match c.host_mut().fs_read_bytes(&path) {
                    Ok(b) => b,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Err(601)),
                    Err(_) => return Ok(Err(603)),
                };
                FileBacking::Memory {
                    path,
                    cursor: Cursor::new(bytes),
                    readable: true,
                    writable: false,
                    is_live: None,
                }
            }
            "w" => {
                if c.host_mut().fs_exists(&path) {
                    return Ok(Err(602));
                }
                if c.host_mut()
                    .fs_write_bytes(&path, &[], false, false)
                    .is_err()
                {
                    return Ok(Err(603));
                }
                FileBacking::Memory {
                    path,
                    cursor: Cursor::new(Vec::new()),
                    readable: false,
                    writable: true,
                    is_live: Some(Since::now(())),
                }
            }
            "rw" => {
                let mut is_live = true;
                let bytes = if c.host_mut().fs_is_file(&path) {
                    let bytes = c.host_mut().fs_read_bytes(&path);
                    is_live = bytes.is_ok();
                    bytes.unwrap_or_default()
                } else {
                    if c.host_mut()
                        .fs_write_bytes(&path, &[], true, false)
                        .is_err()
                    {
                        return Ok(Err(603));
                    }
                    Vec::new()
                };
                FileBacking::Memory {
                    path,
                    cursor: Cursor::new(bytes),
                    readable: true,
                    writable: true,
                    is_live: is_live.then(|| Since::now(())),
                }
            }
            "a" => {
                let initial_len = if c.host_mut().fs_is_file(&path) {
                    let bytes = c.host_mut().fs_read_bytes(&path);
                    bytes.ok().map(|b| b.len() as u64)
                } else {
                    if c.host_mut()
                        .fs_write_bytes(&path, &[], true, false)
                        .is_err()
                    {
                        return Ok(Err(603));
                    }
                    Some(0)
                };
                FileBacking::MemoryAppend {
                    path,
                    pos: initial_len.unwrap_or(0),
                    len: initial_len.map(Since::now),
                }
            }
            _ => return Err(range_error(&c.what())),
        }
    } else {
        let mut opts = std::fs::OpenOptions::new();
        match mode.as_str() {
            "r" => {
                if !path.is_file() {
                    return Ok(Err(601));
                }
                opts.read(true);
            }
            "w" => {
                if path.exists() {
                    return Ok(Err(602));
                }
                opts.write(true).create_new(true);
            }
            "rw" => {
                opts.read(true).write(true).create(true);
            }
            "a" => {
                opts.append(true).create(true);
            }
            _ => return Err(range_error(&c.what())),
        }
        let file = match opts.open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Err(601)),
            Err(_) => return Ok(Err(603)),
        };
        if mode != "r" {
            c.host_mut().opened_for_writing(&path);
        }
        FileBacking::Native {
            file,
            ahead: Ahead::default(),
        }
    };
    let entry = OpenFile {
        place: Arc::new(Place::of(&backing, &here)),
        file: Arc::new(Mutex::new(backing)),
        status: 0,
        is_writable,
    };
    let table = &mut c.vm.runtime.files.files;
    let idx = match table.iter().position(Option::is_none) {
        Some(i) => {
            table[i] = Some(entry);
            i
        }
        None => {
            table.push(Some(entry));
            table.len() - 1
        }
    };
    Ok(Ok(idx))
}

fn handle(c: &Call<'_>, i: usize) -> MataResult<OpenFile> {
    let fh = c.real_scalar(i)?.value().unwrap_or(-1.0);
    if fh >= 0.0
        && let Some(Some(f)) = c.vm.runtime.files.files.get(fh as usize)
    {
        return Ok(f.clone());
    }
    Err(MataError::runtime(
        3601,
        format!("{}: invalid file handle", c.what()),
    ))
}

/// [`handle`] of a file that is about to be read, written or searched. One that Mata can write to must
/// hold all text that came before: the place of the next write depends on it.
fn handle_in_use(c: &mut Call<'_>, i: usize) -> MataResult<OpenFile> {
    let f = handle(c, i)?;
    if f.is_writable {
        c.host_mut().write_waiting_text();
    }
    Ok(f)
}

fn set_status(c: &mut Call<'_>, i: usize, status: i32) -> MataResult<()> {
    let fh = c.real_scalar(i)?.value().unwrap_or(-1.0) as usize;
    if let Some(Some(f)) = c.vm.runtime.files.files.get_mut(fh) {
        f.status = status;
    }
    Ok(())
}

fn with_file<T>(
    f: &OpenFile,
    op: impl FnOnce(&mut FileBacking) -> std::io::Result<T>,
) -> Result<T, i32> {
    let mut guard = f.file.lock().map_err(|_| 691)?;
    op(&mut guard).map_err(|_| 691)
}

/// The other handles of the file of `f` have to read it again.
fn has_written(c: &Call<'_>, f: &OpenFile) {
    for other in c.vm.runtime.files.files.iter().flatten() {
        if other.place == f.place
            && !Arc::ptr_eq(&other.file, &f.file)
            && let Ok(mut file) = other.file.lock()
        {
            file.another_wrote();
        }
    }
}

/// Fallibly append `chunk` into `data`, growing as [`make_room`] does.
fn try_append_bytes(data: &mut Vec<u8>, chunk: &[u8], max_cap: Option<usize>) -> MataResult<()> {
    if !chunk.is_empty() {
        make_room(data, chunk.len(), max_cap)?;
        data.extend_from_slice(chunk);
    }
    Ok(())
}

/// Fallibly make room for `more` bytes in `data`, growing geometrically (bounded by `max_cap` when
/// given) and falling back to an exact-fit allocation if the doubled growth fails under tight
/// memory.
fn make_room(data: &mut Vec<u8>, more: usize, max_cap: Option<usize>) -> MataResult<()> {
    let needed = data
        .len()
        .checked_add(more)
        .ok_or_else(|| MataError::runtime(3900, "out of memory"))?;
    if needed > data.capacity() {
        let mut target_cap = if data.capacity() == 0 {
            needed
        } else {
            data.capacity().saturating_mul(2).max(needed)
        };
        if let Some(cap) = max_cap {
            target_cap = target_cap.min(cap);
        }
        let mut next = match crate::value::alloc_elements::<u8>(1, target_cap) {
            Ok(v) => v,
            Err(_) if target_cap > needed => crate::value::alloc_elements::<u8>(1, needed)?,
            Err(e) => return Err(e),
        };
        next.extend_from_slice(data);
        *data = next;
    }
    Ok(())
}

/// Read one line (ended by `\n`, `\r\n`, or `\r`); `None` at end of file. `keep_newline`
/// keeps the terminator. All heap growth is fallible, a failure leaves the place in the file as it
/// was, and returned lines carry zero spare capacity. A file that is open for writing as well is
/// not read ahead: the system has to know where the next write goes.
fn read_line(
    file: &mut FileBacking,
    keep_newline: bool,
    is_writable: bool,
) -> Result<Option<Vec<u8>>, NoLine> {
    if let FileBacking::Native { file, ahead } = file {
        if is_writable {
            file.stream_position()?;
        }
        if !ahead.is_new.is_some_and(|known| known.still_holds()) {
            ahead.give_back(file)?;
            ahead.is_new = Some(Since::now(()));
        }
    }
    // So many bytes are known to hold no end of a line.
    let mut searched = 0;
    let (text, whole) = loop {
        let rest = file.rest()?;
        let is_end = |&byte: &u8| byte == b'\n' || byte == b'\r';
        match rest[searched..].iter().position(is_end) {
            Some(found) => {
                let text = searched + found;
                let next = rest.get(text + 1);
                if rest[text] == b'\n' || next.is_some_and(|&next| next != b'\n') {
                    break (text, text + 1);
                }
                if next.is_some() {
                    break (text, text + 2);
                }
                searched = text;
                if !file.read_more()? {
                    break (text, text + 1);
                }
            }
            None => {
                searched = rest.len();
                if !file.read_more()? {
                    if searched == 0 {
                        return Ok(None);
                    }
                    break (searched, searched);
                }
            }
        }
    };
    let len = if keep_newline { whole } else { text };
    let mut line = Vec::new();
    if len > 0 {
        line = crate::value::alloc_elements::<u8>(1, len).map_err(NoLine::Memory)?;
        line.extend_from_slice(&file.rest()?[..len]);
    }
    file.skip(whole);
    if is_writable && let FileBacking::Native { file, ahead } = file {
        ahead.give_back(file)?;
    }
    Ok(Some(line))
}

fn eof_value() -> MataValue {
    MataValue::StringMatrix(
        Matrix::empty(0, 0).unwrap_or_else(|_| Matrix::scalar(MataString::new())),
    )
}

fn var_names(c: &mut Call<'_>, i: usize) -> MataResult<Vec<String>> {
    match &*c.value(i)? {
        MataValue::StringMatrix(m) => {
            let mut out = Vec::new();
            for s in m.as_slice() {
                for word in s.to_str_lossy().split_whitespace() {
                    out.push(word.to_string());
                }
            }
            Ok(out)
        }
        MataValue::RealMatrix(m) => {
            let idx: Vec<usize> = m
                .as_slice()
                .iter()
                .map(|v| match v.value() {
                    Some(k) if k >= 1.0 => Ok(k as usize),
                    _ => Err(range_error("st_dropvar()")),
                })
                .collect::<MataResult<_>>()?;
            idx.into_iter()
                .map(|k| c.host.borrow().st_varname(k))
                .collect()
        }
        _ => Err(MataError::type_mismatch(format!(
            "{}: variable names or indices required",
            c.what()
        ))),
    }
}

/// Whether argument `i` is one missing value, which stands for all variables in `st_dropvar()` and
/// `st_keepvar()`. Two of them do not.
fn is_all_variables(c: &mut Call<'_>, i: usize) -> MataResult<bool> {
    let value = c.value(i)?;
    let MataValue::RealMatrix(m) = &*value else {
        return Ok(false);
    };
    Ok(matches!(m.as_slice(), [only] if only.value().is_none()))
}

/// Observations (1-based, ascending, distinct) selected by a real vector of observation
/// numbers.
fn obs_list(c: &Call<'_>, i: usize) -> MataResult<Vec<usize>> {
    let m = c.real(i)?;
    let n = c.host.borrow().st_nobs();
    let mut out = Vec::with_capacity(m.len());
    for v in m.as_slice() {
        match v.value() {
            Some(k) if k >= 1.0 && (k as usize) <= n => out.push(k as usize),
            _ => {
                return Err(MataError::runtime(
                    3301,
                    format!("{}: subscript invalid", c.what()),
                ));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Observations where the selection vector is nonzero.
fn obs_where(c: &Call<'_>, i: usize) -> MataResult<Vec<usize>> {
    let m = c.real(i)?;
    let n = c.host.borrow().st_nobs();
    if m.len() != n {
        return Err(conformability(format!(
            "{}: conformability error",
            c.what()
        )));
    }
    Ok(m.as_slice()
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != MataReal::ZERO)
        .map(|(k, _)| k + 1)
        .collect())
}

fn complement(obs: &[usize], n: usize) -> Vec<usize> {
    let mut keep = vec![false; n + 1];
    for &o in obs {
        keep[o] = true;
    }
    (1..=n).filter(|&o| !keep[o]).collect()
}

fn timer_index(c: &Call<'_>, i: usize) -> MataResult<usize> {
    match c.real_scalar(i)?.value() {
        Some(t) if (1.0..=100.0).contains(&t) => Ok(t as usize),
        _ => Err(range_error(&c.what())),
    }
}

fn timer_op(c: &mut Call<'_>, op: TimerOp) -> MataResult<Option<(f64, f64)>> {
    match c.host_mut().timer(op) {
        Err(MataError::NotImplemented(_)) => {}
        other => return other,
    }
    let timers = &mut c.vm.runtime.timers.timers;
    match op {
        TimerOp::On(t) => {
            let e = timers.entry(t).or_insert((0.0, 0.0, None));
            if e.2.is_none() {
                e.2 = Some(Instant::now());
            }
            Ok(None)
        }
        TimerOp::Off(t) => {
            if let Some(e) = timers.get_mut(&t)
                && let Some(start) = e.2.take()
            {
                e.0 += start.elapsed().as_secs_f64();
                e.1 += 1.0;
            }
            Ok(None)
        }
        TimerOp::Clear(None) => {
            timers.clear();
            Ok(None)
        }
        TimerOp::Clear(Some(t)) => {
            timers.remove(&t);
            Ok(None)
        }
        TimerOp::Value(t) => Ok(Some(timers.get(&t).map_or((0.0, 0.0), |e| (e.0, e.1)))),
    }
}

pub(super) fn register(
    map: &mut std::collections::HashMap<&'static str, super::BuiltinEntry>,
    next_id: &mut u16,
) {
    use crate::effects::{BuiltinEffects as E, BuiltinMeta as M};
    super::register_builtins!(map, next_id,
        "fopen" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| match open(c)? {
            Ok(fh) => Ok(rcount(fh)),
            Err(code) => Err(io_error(code, "fopen()")),
        },
        "_fopen" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| match open(c)? {
            Ok(fh) => Ok(rcount(fh)),
            Err(code) => Ok(rs(-f64::from(code))),
        },
        "fclose" | "_fclose" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(1, 1)?;
            let _ = handle(c, 0)?;
            let fh = c.real_scalar(0)?.value().unwrap_or(-1.0) as usize;
            if let Some(slot) = c.vm.runtime.files.files.get_mut(fh) {
                *slot = None;
            }
            Ok(if c.name.starts_with('_') {
                rs(0.0)
            } else {
                MataValue::Void
            })
        },
        "fget" | "_fget" | "fgetnl" | "_fgetnl" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(1, 2)?;
            let f = handle_in_use(c, 0)?;
            let keep = c.name.ends_with("nl");
            let line = match f.file.lock() {
                Ok(mut file) => read_line(&mut file, keep, f.is_writable),
                Err(_) => Err(NoLine::File),
            };
            match line {
                Ok(Some(line)) => {
                    set_status(c, 0, 0)?;
                    Ok(sv(line))
                }
                Ok(None) => {
                    set_status(c, 0, -1)?;
                    Ok(eof_value())
                }
                Err(NoLine::Memory(e)) => Err(e),
                Err(NoLine::File) => {
                    let code = 691;
                    set_status(c, 0, -code)?;
                    if c.name.starts_with('_') {
                        Ok(eof_value())
                    } else {
                        Err(io_error(code, &c.what()))
                    }
                }
            }
        },
        "fread" | "_fread" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(2, 2)?;
            let f = handle_in_use(c, 0)?;
            let len = c.count(1)?;
            if len == 0 {
                set_status(c, 0, 0)?;
                return Ok(sv(Vec::new()));
            }
            let mut buf: Vec<u8> = Vec::new();
            let mut alloc_err: Option<MataError> = None;
            match with_file(&f, |file| {
                let mut chunk = [0u8; 8192];
                while buf.len() < len {
                    let want = (len - buf.len()).min(chunk.len());
                    let n = file.read(&mut chunk[..want])?;
                    if n == 0 {
                        break;
                    }
                    if let Err(e) = try_append_bytes(&mut buf, &chunk[..n], Some(len)) {
                        alloc_err = Some(e);
                        return Ok(());
                    }
                }
                Ok(())
            }) {
                Ok(()) => {
                    if let Some(e) = alloc_err {
                        return Err(e);
                    }
                    if buf.is_empty() {
                        set_status(c, 0, -1)?;
                        Ok(eof_value())
                    } else {
                        set_status(c, 0, 0)?;
                        Ok(sv(crate::value::try_compact_bytes(buf)))
                    }
                }
                Err(code) => Err(io_error(code, &c.what())),
            }
        },
        "fput" | "_fput" | "fwrite" | "_fwrite" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(2, 2)?;
            let f = handle_in_use(c, 0)?;
            let mut bytes = c.str_bytes(1)?.as_bytes().to_vec();
            if c.name.contains("put") {
                bytes.push(b'\n');
            }
            let res = with_file(&f, |file| file.write_bytes_plan(&bytes)).and_then(|action| {
                match action {
                    WriteAction::Done => Ok(()),
                    WriteAction::MemoryAppend {
                        path,
                        bytes: chunk,
                        new_len,
                    } => {
                        c.host_mut()
                            .fs_write_bytes(&path, &chunk, true, true)
                            .map_err(|_| 691)?;
                        let new_len = new_len.or_else(|| {
                            let latest = c.host_mut().fs_read_bytes(&path);
                            latest.ok().map(|latest| latest.len() as u64)
                        });
                        if let Some(new_len) = new_len
                            && let Ok(mut guard) = f.file.lock()
                        {
                            guard.sync_memory_after_write(Err(new_len));
                        }
                        Ok(())
                    }
                    WriteAction::MemoryOverlay {
                        path,
                        offset,
                        bytes: chunk,
                    } => {
                        let mut current = c.host_mut().fs_read_bytes(&path).unwrap_or_default();
                        let end = offset.saturating_add(chunk.len());
                        if current.len() < end {
                            current.resize(end, 0);
                        }
                        current[offset..end].copy_from_slice(&chunk);
                        c.host_mut()
                            .fs_write_bytes(&path, &current, true, false)
                            .map_err(|_| 691)?;
                        if let Ok(mut guard) = f.file.lock() {
                            guard.sync_memory_after_write(Ok(current));
                        }
                        Ok(())
                    }
                }
            });
            has_written(c, &f);
            match res {
                Ok(()) => {
                    set_status(c, 0, 0)?;
                    Ok(if c.name.starts_with('_') {
                        rs(0.0)
                    } else {
                        MataValue::Void
                    })
                }
                Err(code) if c.name.starts_with('_') => Ok(rs(-f64::from(code))),
                Err(code) => Err(io_error(code, &c.what())),
            }
        },
        "fstatus" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let f = handle(c, 0)?;
            Ok(rs(f64::from(f.status)))
        },
        "fseek" | "_fseek" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(3, 3)?;
            let f = handle_in_use(c, 0)?;
            let off = c.real_scalar(1)?.value().unwrap_or(0.0) as i64;
            let whence = c.real_scalar(2)?.value().unwrap_or(-1.0);
            let pos = if whence < 0.0 {
                SeekFrom::Start(off.max(0) as u64)
            } else if whence == 0.0 {
                SeekFrom::Current(off)
            } else {
                SeekFrom::End(off)
            };
            let end_len = if matches!(pos, SeekFrom::End(_)) {
                f.file
                    .lock()
                    .ok()
                    .and_then(|g| g.memory_append_path())
                    .and_then(|p| c.host_mut().fs_read_bytes(&p).ok().map(|b| b.len() as u64))
            } else {
                None
            };
            match with_file(&f, |file| file.seek_with_end_len(pos, end_len)) {
                Ok(_) => {
                    set_status(c, 0, 0)?;
                    Ok(if c.name.starts_with('_') {
                        rs(0.0)
                    } else {
                        MataValue::Void
                    })
                }
                Err(code) if c.name.starts_with('_') => Ok(rs(-f64::from(code))),
                Err(code) => Err(io_error(code, &c.what())),
            }
        },
        "ftell" | "_ftell" [M::readonly(E::READS_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(1, 1)?;
            let f = handle(c, 0)?;
            match with_file(&f, FileBacking::tell) {
                Ok(p) => Ok(rs(p as f64)),
                Err(code) => Err(io_error(code, &c.what())),
            }
        },
        "ferrortext" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let code = c.real_scalar(0)?.value().unwrap_or(0.0).abs() as i32;
            Ok(sv(match code {
                0 => "",
                1 => "end of file",
                code => io_text(code),
            }))
        },
        "freturncode" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            Ok(rs(c.real_scalar(0)?.value().unwrap_or(0.0).abs()))
        },
        "unlink" | "_unlink" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            c.arity(1, 1)?;
            let name = c.str_scalar(0)?;
            let path = c.host_mut().resolve_path(&name)?;
            others_ran();
            // Erasing a file that does not exist succeeds.
            let res = match c.host_mut().fs_remove_file(&path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                other => other,
            };
            match (res, c.name.starts_with('_')) {
                (Ok(()), true) => Ok(rs(0.0)),
                (Ok(()), false) => Ok(MataValue::Void),
                (Err(_), true) => Ok(rs(-693.0)),
                (Err(_), false) => Err(MataError::runtime(693, format!("could not erase {name}"))),
            }
        },
        "mkdir" | "_mkdir" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            if c.name.starts_with('_') {
                c.builtin_arity(1, 2)?;
            } else {
                c.arity(1, 2)?;
            }
            let name = c.str_scalar(0)?;
            let public = c.flag(1, false)?;
            let rc = c.host_mut().mkdir(&name, public)?;
            if c.name.starts_with('_') {
                Ok(rs(f64::from(rc)))
            } else if rc == 0 {
                Ok(MataValue::Void)
            } else {
                Err(MataError::runtime(
                    rc,
                    format!("could not create directory {name}"),
                ))
            }
        },
        "rmdir" | "_rmdir" [M::readonly(E::WRITES_HOST.union(E::STATEFUL_RUNTIME))] => |c| {
            if c.name.starts_with('_') {
                c.builtin_arity(1, 1)?;
            } else {
                c.arity(1, 1)?;
            }
            let name = c.str_scalar(0)?;
            let rc = c.host_mut().rmdir(&name)?;
            if c.name.starts_with('_') {
                Ok(rs(f64::from(rc)))
            } else if rc == 0 {
                Ok(MataValue::Void)
            } else {
                Err(MataError::runtime(
                    rc,
                    format!("could not remove directory {name}"),
                ))
            }
        },
        "chdir" | "_chdir" [M::readonly(E::READS_HOST.union(E::WRITES_HOST).union(E::STATEFUL_RUNTIME))] => |c| {
            if c.name.starts_with('_') {
                c.builtin_arity(1, 1)?;
            } else {
                c.arity(1, 1)?;
            }
            let dir = c.str_scalar(0)?;
            let rc = c.host_mut().chdir(&dir)?;
            if c.name.starts_with('_') {
                Ok(rs(f64::from(rc)))
            } else if rc == 0 {
                Ok(MataValue::Void)
            } else {
                Err(MataError::runtime(rc, format!("unable to change to {dir}")))
            }
        },
        "dir" [M::readonly(E::READS_HOST)] => |c| {
            c.builtin_arity(3, 4)?;
            let reject_view = |c: &Call<'_>, idx: usize| -> MataResult<()> {
                if matches!(c.raw(idx)?, MataValue::View(_)) {
                    return Err(MataError::runtime(
                        3103,
                        format!("{}: view found where array required", c.what()),
                    ));
                }
                Ok(())
            };
            reject_view(c, 0)?;
            let dirname = c.str_scalar(0)?;
            reject_view(c, 1)?;
            let filetype = c.str_scalar(1)?;
            reject_view(c, 2)?;
            let pattern = c.str_scalar(2)?;
            let prefix = if c.has(3) {
                reject_view(c, 3)?;
                c.real_scalar(3)?.value() != Some(0.0)
            } else {
                false
            };
            if !matches!(filetype.as_str(), "files" | "dirs" | "other") {
                return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
            }
            let lookup_dir = if dirname.is_empty() {
                "."
            } else {
                dirname.as_str()
            };
            let Ok(path) = c.host_mut().resolve_path(lookup_dir) else {
                return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
            };
            let Ok(entries) = c.host_mut().fs_list_dir(&path, &filetype) else {
                return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
            };
            let pat_chars: Vec<char> = if pattern.is_empty() {
                vec!['*']
            } else {
                pattern.chars().collect()
            };
            let mut matched: Vec<String> = entries
                .into_iter()
                .filter(|name| glob_match_chars(&pat_chars, name))
                .collect();
            matched.sort();
            let mut out = crate::value::alloc_elements::<MataString>(matched.len(), 1)?;
            for name in matched {
                if prefix {
                    out.push(MataString::from_bytes(path_join_bytes(
                        lookup_dir.as_bytes(),
                        name.as_bytes(),
                    )?));
                } else {
                    out.push(MataString::from(name));
                }
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(
                out.len(),
                1,
                out,
            )?))
        },
        "cat" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 3)?;
            // Stata `cat(string scalar fn, | real scalar line1, real scalar line2)` checks
            // scalar shape (`r(3204)`) before element type (`r(3254)` / `r(3253)`) on every
            // supplied argument before opening `fn`, and rejects a string view for `fn` (`r(3103)`)
            // while allowing 1x1 real views for `line1`/`line2`.
            let fname = {
                let v = c.value(0)?;
                if v.shape() != (1, 1) {
                    return Err(scalar_required(&c.what()));
                }
                match v.as_ref() {
                    MataValue::StringMatrix(m) => {
                        let raw = m.as_slice()[0].as_bytes();
                        let cstr = raw.split(|&b| b == 0).next().unwrap_or(&[]);
                        String::from_utf8_lossy(cstr).into_owned()
                    }
                    _ => return Err(string_required(&c.what())),
                }
            };
            let parse_real_opt = |idx: usize| -> MataResult<Option<MataReal>> {
                if !c.has(idx) {
                    return Ok(None);
                }
                let v = c.value(idx)?;
                if v.shape() != (1, 1) {
                    return Err(scalar_required(&c.what()));
                }
                match v.as_ref() {
                    MataValue::RealMatrix(m) => Ok(Some(m.as_slice()[0])),
                    _ => Err(real_required(&c.what())),
                }
            };
            let line1_arg = parse_real_opt(1)?;
            let line2_arg = parse_real_opt(2)?;
            if matches!(c.raw(0)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    format!("{}: view found where array required", c.what()),
                ));
            }
            if fname.is_empty() {
                return Err(MataError::runtime(
                    3602,
                    format!("{}: invalid filename", c.what()),
                ));
            }
            let start: usize = match line1_arg.and_then(MataReal::value) {
                None => 1,
                Some(v) => {
                    let t = v.trunc();
                    if t <= 1.0 {
                        1
                    } else if t >= (usize::MAX as f64) {
                        usize::MAX
                    } else {
                        t as usize
                    }
                }
            };
            let end: Option<usize> = match line2_arg.and_then(MataReal::value) {
                None => None,
                Some(v) => {
                    let t = v.trunc();
                    if t < 1.0 {
                        Some(0)
                    } else if t >= (usize::MAX as f64) {
                        Some(usize::MAX)
                    } else {
                        Some(t as usize)
                    }
                }
            };
            let empty_range = end.is_some_and(|e| e < start);
            let path = c.host_mut().resolve_path(&fname)?;
            let bytes = if let Some(b) = c.host_mut().builtin_virtual_file(&path) {
                if empty_range {
                    return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                }
                b.to_vec()
            } else if c.host_mut().is_builtin_virtual_path(&path) {
                if c.host_mut().fs_is_dir(&path) {
                    if empty_range {
                        return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                    }
                    return Err(io_error(691, &c.what()));
                }
                return Err(MataError::runtime(601, format!("file {fname} not found")));
            } else if c.host_mut().fs_uses_virtual() {
                if c.host_mut().fs_is_dir(&path) {
                    if empty_range {
                        return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                    }
                    return Err(io_error(691, &c.what()));
                }
                match c.host_mut().fs_read_bytes(&path) {
                    Ok(b) => {
                        if empty_range {
                            return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                        }
                        b
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::IsADirectory => {
                        if empty_range {
                            return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                        }
                        return Err(io_error(691, &c.what()));
                    }
                    Err(_) => {
                        return Err(MataError::runtime(601, format!("file {fname} not found")));
                    }
                }
            } else {
                // Mirror StataNow/SE 19.5's `open(O_RDONLY)` -> empty-range early exit -> `read`:
                // any non-directory `open()` failure (`ENOENT`, `EACCES`, `ENOTDIR`, `ELOOP`,
                // `ENAMETOOLONG`, etc.) returns `r(601)` even when `line2 < line1`; readable
                // directories open cleanly and return `0x1` when `line2 < line1`, raising
                // `r(691)` (`EISDIR`) only when at least one line is requested.
                let mut file = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::IsADirectory => {
                        if empty_range {
                            return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                        }
                        return Err(io_error(691, &c.what()));
                    }
                    Err(_) => {
                        return Err(MataError::runtime(601, format!("file {fname} not found")));
                    }
                };
                if empty_range {
                    return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
                }
                let mut buf = Vec::new();
                if std::io::Read::read_to_end(&mut file, &mut buf).is_err() {
                    return Err(io_error(691, &c.what()));
                }
                buf
            };
            if bytes.is_empty() {
                return Ok(MataValue::StringMatrix(Matrix::empty(0, 1)?));
            }
            // Split raw bytes on `\r\n`, `\n`, or standalone `\r` (with `\n\r` as two breaks),
            // preserving raw bytes including NUL and Latin-1, and keeping empty lines before EOF.
            // Note: unlike Stata's legacy 32,768-byte `fget()` buffer chunking, Rustata keeps
            // arbitrarily long lines intact without silent splitting or huge-`line2` stalls.
            let mut lines: Vec<MataString> = Vec::new();
            let mut pos = 0usize;
            let mut line_no = 1usize;
            while pos < bytes.len() {
                if end.is_some_and(|e| line_no > e) {
                    break;
                }
                let mut line_end = pos;
                while line_end < bytes.len() && bytes[line_end] != b'\n' && bytes[line_end] != b'\r'
                {
                    line_end += 1;
                }
                if line_no >= start {
                    let slice = &bytes[pos..line_end];
                    lines.push(MataString::from_bytes(try_copy_bytes(slice)?));
                }
                if line_end < bytes.len() {
                    if bytes[line_end] == b'\r' && bytes.get(line_end + 1) == Some(&b'\n') {
                        pos = line_end + 2;
                    } else {
                        pos = line_end + 1;
                    }
                } else {
                    pos = bytes.len();
                }
                line_no += 1;
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(
                lines.len(),
                1,
                lines,
            )?))
        },
        "findfile" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 2)?;
            let name = c.str_scalar(0)?;
            let path = if c.has(1) {
                Some(c.str_scalar(1)?)
            } else {
                None
            };
            Ok(sv(c
                .host_mut()
                .find_file(&name, path.as_deref())?
                .unwrap_or_default()))
        },

        // ----- timers -----
        "timer_on" | "timer_off" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let t = timer_index(c, 0)?;
            let op = if c.name == "timer_on" {
                TimerOp::On(t)
            } else {
                TimerOp::Off(t)
            };
            timer_op(c, op)?;
            Ok(MataValue::Void)
        },
        "timer_clear" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(0, 1)?;
            let t = if c.has(0) {
                Some(timer_index(c, 0)?)
            } else {
                None
            };
            timer_op(c, TimerOp::Clear(t))?;
            Ok(MataValue::Void)
        },
        "timer_value" [M::readonly(E::STATEFUL_RUNTIME)] => |c| {
            c.arity(1, 1)?;
            let t = timer_index(c, 0)?;
            let (secs, n) = timer_op(c, TimerOp::Value(t))?.unwrap_or((0.0, 0.0));
            Ok(rv(Matrix::row_vector(vec![
                MataReal::new(secs),
                MataReal::new(n),
            ])))
        },

        // ----- dataset mutation -----
        "st_dropvar" | "st_keepvar" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 1)?;
            if is_all_variables(c, 0)? {
                if c.name == "st_dropvar" {
                    c.host_mut().st_dropvar_all()?;
                }
                return Ok(MataValue::Void);
            }
            let names = var_names(c, 0)?;
            if c.name == "st_dropvar" {
                c.host_mut().st_dropvar(&names)?;
            } else {
                c.host_mut().st_keepvar(&names)?;
            }
            Ok(MataValue::Void)
        },
        "st_dropobsin" | "st_keepobsin" | "st_dropobsif" | "st_keepobsif" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(1, 1)?;
            let selected = if c.name.ends_with("in") {
                obs_list(c, 0)?
            } else {
                obs_where(c, 0)?
            };
            let drop = if c.name.starts_with("st_drop") {
                selected
            } else {
                complement(&selected, c.host_mut().st_nobs())
            };
            if !drop.is_empty() {
                c.host_mut().st_dropobs(&drop)?;
            }
            Ok(MataValue::Void)
        },
        "st_varrename" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(2, 2)?;
            let old = match var_ref(c, 0)? {
                VarRef::Name(n) => n,
                VarRef::Index(k) => c.host_mut().st_varname(k)?,
            };
            let new = c.str_scalar(1)?;
            c.host_mut().st_varrename(&old, &new)?;
            Ok(MataValue::Void)
        },
        "st_updata" [M::readonly(E::READS_HOST.union(E::WRITES_HOST))] => |c| {
            c.arity(0, 1)?;
            if c.has(0) {
                let v = c.flag(0, false)?;
                c.host_mut().st_updata_set(v)?;
                return Ok(MataValue::Void);
            }
            Ok(bool_value(c.host_mut().st_updata()?))
        },

        // ----- path utilities -----
        "pathsplit" [M::mutate_slot((1 << 1) | (1 << 2), E::PURE)] => |c| {
            c.arity(3, 3)?;
            let p = c.str_bytes(0)?;
            let (p1, p2) = path_split_bytes(p.as_bytes());
            let v1 = MataValue::string(MataString::from_bytes(p1.to_vec()));
            let v2 = MataValue::string(MataString::from_bytes(p2.to_vec()));
            // Write arg 2 before arg 1 so aliased `pathsplit("dir/file", p, p)` leaves `"dir"`,
            // matching StataNow/SE 19.5.
            c.set(2, v2)?;
            c.set(1, v1)?;
            Ok(MataValue::Void)
        },
        "pathbasename" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            Ok(MataValue::string(MataString::from_bytes(
                path_basename_bytes(p.as_bytes()).to_vec(),
            )))
        },
        "pathsuffix" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            Ok(MataValue::string(MataString::from_bytes(
                path_suffix_bytes(p.as_bytes()).to_vec(),
            )))
        },
        "pathrmsuffix" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            let bytes = p.as_bytes();
            let suf = path_suffix_bytes(bytes);
            Ok(MataValue::string(MataString::from_bytes(
                bytes[..bytes.len() - suf.len()].to_vec(),
            )))
        },
        "pathisabs" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            Ok(bool_value(path_is_abs_bytes(p.as_bytes())))
        },
        "pathisurl" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            Ok(bool_value(path_is_url_bytes(p.as_bytes())))
        },
        "pathlist" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(0, 1)?;
            let raw: MataString = if c.has(0) {
                c.str_bytes(0)?
            } else {
                match c.host_mut().c_value("adopath") {
                    Ok(MataValue::StringMatrix(m)) if m.is_scalar() => m.as_slice()[0].clone(),
                    Ok(_) | Err(MataError::NotImplemented(_)) => MataString::default(),
                    Err(e) => return Err(e),
                }
            };
            let bytes = raw.as_bytes();
            let count = bytes
                .split(|&b| b == b';')
                .filter(|seg| !trim_leading_ascii_spaces(seg).is_empty())
                .count();
            let mut elems = crate::value::alloc_elements::<MataString>(1, count)?;
            for seg in bytes.split(|&b| b == b';') {
                let trimmed = trim_leading_ascii_spaces(seg);
                if !trimmed.is_empty() {
                    let mut buf = crate::value::alloc_elements::<u8>(1, trimmed.len())?;
                    buf.extend_from_slice(trimmed);
                    elems.push(MataString::from_bytes(buf));
                }
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(1, count, elems)?))
        },
        "pathjoin" [M::PURE_READONLY] => |c| {
            c.builtin_arity(2, 2)?;
            if matches!(c.raw(0)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "pathjoin(): view found where string scalar required",
                ));
            }
            let p1 = c.str_bytes(0)?;
            if matches!(c.raw(1)?, MataValue::View(_)) {
                return Err(MataError::runtime(
                    3103,
                    "pathjoin(): view found where string scalar required",
                ));
            }
            let p2 = c.str_bytes(1)?;
            Ok(MataValue::string(MataString::from_bytes(path_join_bytes(
                p1.as_bytes(),
                p2.as_bytes(),
            )?)))
        },
        "pathresolve" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let p1 = c.str_scalar(0)?;
            let p2 = c.str_scalar(1)?;
            Ok(sv(path_resolve(&p1, &p2)))
        },
        "pathsubsysdir" [M::readonly(E::READS_HOST)] => |c| {
            c.arity(1, 1)?;
            let m = c.string(0)?;
            if m.rows() != 1 {
                return Err(MataError::runtime(
                    3202,
                    "pathsubsysdir(): rowvector required",
                ));
            }
            let n = m.cols();
            let mut out = crate::value::alloc_elements::<MataString>(1, n)?;
            let host = c.host.borrow();
            for elem in m.as_slice() {
                out.push(path_sub_sysdir(&**host, elem)?);
            }
            Ok(MataValue::StringMatrix(Matrix::from_vec(1, n, out)?))
        },
        "pathasciisuffix" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            let suf = path_suffix_bytes(p.as_bytes());
            // Case-sensitive table verified via black-box sweep against StataNow/SE 19.5.
            Ok(bool_value(matches!(
                suf,
                b".ado"
                    | b".class"
                    | b".csv"
                    | b".dct"
                    | b".dlg"
                    | b".do"
                    | b".hlp"
                    | b".idlg"
                    | b".ihlp"
                    | b".key"
                    | b".maint"
                    | b".mata"
                    | b".mnu"
                    | b".raw"
                    | b".scheme"
                    | b".stbcal"
                    | b".sthlp"
                    | b".stjson"
                    | b".style"
                    | b".txt"
            )))
        },
        "pathstatasuffix" [M::PURE_READONLY] => |c| {
            c.builtin_arity(1, 1)?;
            let p = c.str_bytes(0)?;
            let suf = path_suffix_bytes(p.as_bytes());
            // Case-sensitive table verified via black-box sweep against StataNow/SE 19.5.
            Ok(bool_value(matches!(
                suf,
                b".ado"
                    | b".class"
                    | b".dlg"
                    | b".hlp"
                    | b".idlg"
                    | b".ihlp"
                    | b".jar"
                    | b".key"
                    | b".maint"
                    | b".mata"
                    | b".mlib"
                    | b".mnu"
                    | b".mo"
                    | b".plugin"
                    | b".png"
                    | b".py"
                    | b".scheme"
                    | b".stbcal"
                    | b".sthlp"
                    | b".stjson"
                    | b".style"
                    | b".xml"
            )))
        },
    );
}

#[inline]
fn trim_leading_ascii_spaces(bytes: &[u8]) -> &[u8] {
    let start = bytes.iter().position(|&b| b != b' ').unwrap_or(bytes.len());
    &bytes[start..]
}

fn path_is_url_bytes(p: &[u8]) -> bool {
    let Some(pos) = p.windows(3).position(|w| w == b"://") else {
        return false;
    };
    pos > 0
        && p[..pos]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'-')
}

fn path_split_bytes(p: &[u8]) -> (&[u8], &[u8]) {
    if p.is_empty() {
        return (&[], &[]);
    }
    if p == b"/" || p == b"\\" {
        return (&[], p);
    }
    if let Some(scheme_end) = p.windows(3).position(|w| w == b"://")
        && scheme_end > 0
        && p[..scheme_end]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'-')
    {
        let authority_start = scheme_end + 3;
        let s = p.strip_suffix(b"/").unwrap_or(p);
        if s.len() <= authority_start {
            return (&[], s);
        }
        return match s[authority_start..].iter().rposition(|&b| b == b'/') {
            None => (&[], s),
            Some(rel) => {
                let idx = authority_start + rel;
                (&s[..idx], &s[idx + 1..])
            }
        };
    }
    if p.len() >= 2 && p[0].is_ascii_alphabetic() && p[1] == b':' {
        if p.len() == 2 || (p.len() == 3 && matches!(p[2], b'/' | b'\\')) {
            return (&[], p);
        }
        let s = if p.len() > 3 && matches!(p.last(), Some(b'/' | b'\\')) {
            &p[..p.len() - 1]
        } else {
            p
        };
        return match s[2..].iter().rposition(|&b| b == b'/' || b == b'\\') {
            None => (&[], s),
            Some(0) => (&s[..3], &s[3..]),
            Some(rel) => {
                let idx = 2 + rel;
                (&s[..idx], &s[idx + 1..])
            }
        };
    }
    let s = if matches!(p.last(), Some(b'/' | b'\\')) {
        &p[..p.len() - 1]
    } else {
        p
    };
    match s.iter().rposition(|&b| b == b'/' || b == b'\\') {
        None => (&[], s),
        Some(0) => (&s[..1], &s[1..]),
        Some(idx) => (&s[..idx], &s[idx + 1..]),
    }
}

fn path_basename_bytes(p: &[u8]) -> &[u8] {
    match p.iter().rposition(|&b| b == b'/' || b == b'\\') {
        Some(idx) => &p[idx + 1..],
        None => p,
    }
}

fn path_suffix_bytes(p: &[u8]) -> &[u8] {
    let after_sep = p
        .iter()
        .rposition(|&b| b == b'/' || b == b'\\')
        .map_or(0, |i| i + 1);
    match p[after_sep..].iter().rposition(|&b| b == b'.') {
        Some(rel) if after_sep + rel > 0 => &p[after_sep + rel..],
        _ => &[],
    }
}

fn path_is_abs_bytes(p: &[u8]) -> bool {
    if path_is_url_bytes(p) {
        return true;
    }
    #[cfg(windows)]
    {
        p.starts_with(b"/")
            || p.starts_with(b"\\")
            || p.starts_with(b"~/")
            || p.starts_with(b"~\\")
            || (p.len() >= 2 && p[0].is_ascii_alphabetic() && p[1] == b':')
    }
    #[cfg(not(windows))]
    {
        p.starts_with(b"/") || p.starts_with(b"~/")
    }
}

/// Black-box StataNow/SE 19.5 `pathjoin(p1, p2)` on Unix:
/// - Truncates both inputs at the first NUL byte (C-string semantics).
/// - If `p1` is empty returns `p2`; if `p2` is empty returns `p1`.
/// - Normalizes `\` and `:` in `p2` to `/` (leaving `p1` untouched).
/// - Consumes each leading `../` segment from `p2` while `p1` is non-empty, truncating `p1` at
///   the last `/`, `\`, or `:` at byte index `1..p1.len()-1` (or clearing `p1` if `p1.len() >= 2`
///   and none is found; 1-byte `p1` is retained unchanged).
/// - Strips a single leading `/` from any remaining non-empty `p2` and joins with `/` unless
///   `p1` already ends with `/`.
fn path_join_bytes(p1_raw: &[u8], p2_raw: &[u8]) -> MataResult<Vec<u8>> {
    let p1 = p1_raw
        .iter()
        .position(|&b| b == 0)
        .map_or(p1_raw, |i| &p1_raw[..i]);
    let p2_nul = p2_raw
        .iter()
        .position(|&b| b == 0)
        .map_or(p2_raw, |i| &p2_raw[..i]);
    if p1.is_empty() {
        let mut out = crate::value::alloc_elements::<u8>(1, p2_nul.len())?;
        out.extend_from_slice(p2_nul);
        return Ok(out);
    }
    if p2_nul.is_empty() {
        let mut out = crate::value::alloc_elements::<u8>(1, p1.len())?;
        out.extend_from_slice(p1);
        return Ok(out);
    }
    let mut p2_norm = crate::value::alloc_elements::<u8>(1, p2_nul.len())?;
    for &b in p2_nul {
        p2_norm.push(if b == b'\\' || b == b':' { b'/' } else { b });
    }
    let mut base = p1;
    let mut consumed = 0usize;
    let mut trimmed_sep = false;
    while p2_norm[consumed..].starts_with(b"../") && !base.is_empty() {
        consumed += 3;
        if base.len() >= 2 {
            if let Some(rel) = base[1..base.len() - 1]
                .iter()
                .rposition(|&b| matches!(b, b'/' | b'\\' | b':'))
            {
                let sep_idx = 1 + rel;
                base = &base[..=sep_idx];
                trimmed_sep = true;
            } else {
                base = &[];
                trimmed_sep = false;
            }
        }
    }
    if trimmed_sep {
        base = &base[..base.len() - 1];
    }
    if base.is_empty() {
        let raw_rest = &p2_nul[consumed..];
        let mut out = crate::value::alloc_elements::<u8>(1, raw_rest.len())?;
        out.extend_from_slice(raw_rest);
        return Ok(out);
    }
    let rest = &p2_norm[consumed..];
    if rest.is_empty() {
        let mut out = crate::value::alloc_elements::<u8>(1, base.len())?;
        out.extend_from_slice(base);
        return Ok(out);
    }
    let rest = rest.strip_prefix(b"/").unwrap_or(rest);
    let need_sep = usize::from(!base.ends_with(b"/"));
    let total = base
        .len()
        .checked_add(need_sep)
        .and_then(|n| n.checked_add(rest.len()))
        .ok_or_else(|| MataError::runtime(3900, "pathjoin(): out of memory"))?;
    let mut out = crate::value::alloc_elements::<u8>(1, total)?;
    out.extend_from_slice(base);
    if need_sep == 1 {
        out.push(b'/');
    }
    out.extend_from_slice(rest);
    Ok(out)
}

fn path_resolve(p1: &str, p2: &str) -> String {
    let n1 = p1.replace('\\', "/");
    let n2 = p2.replace('\\', "/");
    let combined = if path_is_abs_bytes(n2.as_bytes()) || n1.is_empty() {
        n2
    } else if n2.is_empty() {
        n1
    } else if n1.ends_with('/') {
        format!("{n1}{n2}")
    } else {
        format!("{n1}/{n2}")
    };
    let abs = combined.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = parts.last()
                    && last != ".."
                {
                    parts.pop();
                } else if !abs {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if abs {
        if parts.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", parts.join("/"))
        }
    } else {
        parts.join("/")
    }
}

fn path_sub_sysdir(host: &dyn MataHost, p: &MataString) -> MataResult<MataString> {
    const MAP: [(&[u8], &str); 7] = [
        (b"PLUS", "sysdir_plus"),
        (b"BASE", "sysdir_base"),
        (b"SITE", "sysdir_site"),
        (b"PERSONAL", "sysdir_personal"),
        (b"OLDPLACE", "sysdir_oldplace"),
        (b"STATA", "sysdir_stata"),
        (b"UPDATES", "sysdir_updates"),
    ];
    let bytes = p.as_bytes();
    for (codeword, c_key) in MAP {
        if bytes == codeword {
            return match host.c_value(c_key) {
                Ok(MataValue::StringMatrix(m)) if m.is_scalar() => Ok(m.as_slice()[0].clone()),
                Ok(_) | Err(MataError::NotImplemented(_)) => Ok(p.clone()),
                Err(e) => Err(e),
            };
        }
    }
    Ok(p.clone())
}
