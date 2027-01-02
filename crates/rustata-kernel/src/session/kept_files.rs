//! Columns of `.dta` files that are still in memory, so that a file that has not changed since the
//! session read or saved it need not be decoded again.
//!
//! A column that is handed out again is shared with the store, and whoever changes it gets a copy
//! of its own. What else a file has (names, labels, characteristics, the sort order) comes from the
//! file and never from a `save`; it is kept from the second read of a whole file on.
//!
//! What the store remembers costs little, because it mostly only points to columns that others own:
//! - after a read, and after a `save`, it knows the columns as long as they are in memory unchanged;
//! - when the data that a `save` wrote are thrown away unchanged, it takes them over;
//! - it holds the columns itself from the start for a temporary file, for a file that the session
//!   has saved and read back before, and for columns that had to be decoded a second time.
//!
//! The columns that it holds itself have a limit, and a much lower one for files that have not been
//! read several times yet. The file used least recently goes first, and all go when memory runs out.
//!
//! A file counts as unchanged if it is the same file on the same device with the same size and the
//! same times, and if a change would have shown in these times. [`may_be_remembered`] says for which
//! files that is so. When in doubt the file is read.
//!
//! `RUSTATA_KEEP_FILES=0` turns all this off: every file is read every time. If a result differs
//! with it, the fault is here.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::{Duration, SystemTime};

use crate::dataset::dta_io::{DtaInput, SavedDta};
use crate::dataset::{ColumnData, StataDataset, StataStorageType, StataVariable, WithoutCells};

/// A smaller file is read as fast as its columns are looked up.
const LEAST_FILE_BYTES: u64 = 64 * 1024;
/// How many files, columns and names of files read back the store remembers.
const MOST_FILES: usize = 128;
const MOST_COLUMNS: usize = 100_000;
const MOST_PATHS: usize = 4096;
/// A file read this often is likely to be read again and again. All others together may only hold
/// this much, or as much as the [`LAST_USED`] of them need: a loop that saves one file after the
/// other would otherwise go through ever new memory, which is in no cache of the processor.
const READS_OF_A_LOOP: u32 = 3;
const MOST_BYTES_SELDOM_READ: u64 = 16 * 1024 * 1024;
const LAST_USED: usize = 2;
/// The times of files advance in steps, of some milliseconds on Linux. A change that follows another
/// one within the same step does not show, so the last one has to be older than any step.
const SETTLED: Duration = Duration::from_secs(2);
/// The same where the system does not say whether a program is still writing: long enough that one
/// that writes now and then is noticed.
const SETTLED_IF_NOBODY_CAN_BE_ASKED: Duration = Duration::from_secs(60);

/// Whether `RUSTATA_KEEP_FILES=0` is set.
fn is_turned_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| says_no(std::env::var_os("RUSTATA_KEEP_FILES").as_deref()))
}

/// Whether the value of a variable of the environment turns something off.
pub(super) fn says_no(value: Option<&OsStr>) -> bool {
    let no = ["0", "off", "no", "false"];
    value.is_some_and(|value| no.iter().any(|no| value.eq_ignore_ascii_case(no)))
}

/// Whether each use of a kept column is compared with the file: for tests, with
/// `RUSTATA_CHECK_KEPT_FILES=1` in builds with debug assertions. Then every column is held, also of
/// the smallest file.
pub(crate) fn are_checked() -> bool {
    static CHECKED: OnceLock<bool> = OnceLock::new();
    cfg!(debug_assertions)
        && *CHECKED.get_or_init(|| std::env::var_os("RUSTATA_CHECK_KEPT_FILES").is_some())
}

/// Whether a file of this size is worth remembering.
pub(crate) fn is_large_enough(bytes: u64) -> bool {
    (bytes >= LEAST_FILE_BYTES || are_checked()) && !is_turned_off()
}

/// How many bytes of columns the store may hold itself: an eighth of the memory, at most 1 GB.
pub(super) fn most_held_bytes() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        const MB: u64 = 1024 * 1024;
        if cfg!(target_arch = "wasm32") {
            return 64 * MB;
        }
        // 4 GB where the system does not say.
        let memory = memory_of_machine().unwrap_or(4096 * MB);
        (memory / 8).min(1024 * MB)
    })
}

/// The memory of the machine, or of the container if that is less.
pub(crate) fn memory_of_machine() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find_map(|line| line.strip_prefix("MemTotal:"));
    let kilobytes: u64 = line?.trim().strip_suffix("kB")?.trim().parse().ok()?;
    let groups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let root = Path::new("/sys/fs/cgroup");
    Some(memory_within(root, &groups, kilobytes * 1024))
}

/// The least of `memory` and the limits under `root` of this process, whose control groups are
/// `groups`. With version 1 of them there is no line that starts with `0::/`, or no limit there. In
/// a container the folders of its own group may be missing, and `root` is then that group.
fn memory_within(root: &Path, groups: &str, mut memory: u64) -> u64 {
    let limit = |path: &Path| -> Option<u64> {
        let text = std::fs::read_to_string(path).ok()?;
        text.trim().parse().ok()
    };
    let mut look = |root: &Path, group: Option<&str>, file: &str| {
        let folders = root.join(group.unwrap_or_default());
        for folder in folders.ancestors().take_while(|f| f.starts_with(root)) {
            memory = memory.min(limit(&folder.join(file)).unwrap_or(u64::MAX));
        }
    };
    let group = groups.lines().find_map(|line| line.strip_prefix("0::/"));
    look(root, group, "memory.max");
    let of_version_1 = groups.lines().find_map(|line| {
        let (kinds, path) = line.split_once(':')?.1.split_once(':')?;
        let is_memory = kinds.split(',').any(|kind| kind == "memory");
        is_memory.then_some(path.trim_start_matches('/'))
    });
    look(&root.join("memory"), of_version_1, "memory.limit_in_bytes");
    memory
}

/// Whether a read of some observations may copy them out of columns of this size. These cannot be
/// let go before, so that both need memory at the same time.
fn are_small_enough_to_copy_from(bytes: u64) -> bool {
    bytes <= most_held_bytes()
}

/// What tells one state of a file from every other state and file.
#[derive(Clone)]
enum FileId {
    OnDisk(DiskId),
    /// The contents of a file of a `MemoryFs`. Whatever writes to the file puts other contents in
    /// their place, and their address stays taken as long as this points to it.
    InMemory(Weak<Vec<u8>>),
}

impl PartialEq for FileId {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::OnDisk(a), Self::OnDisk(b)) => a == b,
            (Self::InMemory(a), Self::InMemory(b)) => Weak::ptr_eq(a, b),
            _ => false,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct DiskId {
    size: u64,
    modified: SystemTime,
    /// When the contents, the name or the rights changed. Unix has no way to set this time, and
    /// what sets the other times on Windows does not reach it.
    changed: SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(not(unix))]
    path: PathBuf,
    #[cfg(not(unix))]
    created: SystemTime,
}

impl DiskId {
    #[cfg(unix)]
    fn new(file: &File, _path: &Path) -> Option<Self> {
        use std::os::unix::fs::MetadataExt as _;
        let file = file.metadata().ok()?;
        let since_1970 = Duration::new(
            u64::try_from(file.ctime()).ok()?,
            u32::try_from(file.ctime_nsec()).ok()?,
        );
        file.is_file().then_some(Self {
            size: file.len(),
            modified: file.modified().ok()?,
            changed: SystemTime::UNIX_EPOCH.checked_add(since_1970)?,
            device: file.dev(),
            inode: file.ino(),
        })
    }

    #[cfg(not(unix))]
    fn new(file: &File, path: &Path) -> Option<Self> {
        let changed = Self::time_of_change(file)?;
        let file = file.metadata().ok()?;
        file.is_file().then_some(Self {
            size: file.len(),
            modified: file.modified().ok()?,
            changed,
            path: std::fs::canonicalize(path).ok()?,
            created: file.created().ok()?,
        })
    }

    /// `None` on a file system that has no such time, as FAT.
    #[cfg(windows)]
    fn time_of_change(file: &File) -> Option<SystemTime> {
        use std::os::windows::io::AsRawHandle as _;
        /// `FILE_BASIC_INFO`: when the file was created, read, written and changed, and its
        /// attributes.
        type BasicInfo = [i64; 5];
        const FILE_BASIC_INFO: i32 = 0;
        const STEPS_PER_SECOND: u64 = 10_000_000;
        const FROM_1601_TO_1970: Duration = Duration::from_secs(11_644_473_600);
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetFileInformationByHandleEx(
                file: *mut std::ffi::c_void,
                class: i32,
                out: *mut BasicInfo,
                size: u32,
            ) -> i32;
        }
        let mut out: BasicInfo = [0; 5];
        let size = size_of::<BasicInfo>() as u32;
        // SAFETY: the file is open, and `out` has the size of the structure.
        let status = unsafe {
            GetFileInformationByHandleEx(file.as_raw_handle(), FILE_BASIC_INFO, &raw mut out, size)
        };
        let steps = u64::try_from(out[3]).ok()?;
        if status == 0 || steps == 0 {
            return None;
        }
        let rest = (steps % STEPS_PER_SECOND) as u32 * 100;
        let since_1601 = Duration::new(steps / STEPS_PER_SECOND, rest);
        let year_1601 = SystemTime::UNIX_EPOCH.checked_sub(FROM_1601_TO_1970)?;
        year_1601.checked_add(since_1601)
    }

    #[cfg(not(any(unix, windows)))]
    const fn time_of_change(_file: &File) -> Option<SystemTime> {
        None
    }

    /// Whether every change from now on gives the file another time, if its last one has to be
    /// `least` ago for that.
    fn is_settled(&self, least: Duration) -> bool {
        // A time in the future is no `Ok`.
        let last_change = self.modified.max(self.changed);
        let age = SystemTime::now().duration_since(last_change);
        age.is_ok_and(|age| age >= least)
    }

    /// Whether the file system keeps times that are finer than the steps of the clock. If it only
    /// keeps whole seconds or milliseconds, a clock that is set back can give a file the time again
    /// that it had. The clock itself almost never shows a whole millisecond.
    fn has_fine_times(&self) -> bool {
        let since_1970 = self.changed.duration_since(SystemTime::UNIX_EPOCH);
        since_1970.is_ok_and(|time| time.subsec_nanos() % 1_000_000 != 0)
    }
}

/// How a change of a file by another program shows in the times of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code, reason = "no system has all of them")]
enum Signs {
    /// At once, and the system says whether a program is writing: see [`nobody_writes`].
    AtOnce,
    /// Always, but not always by the time that the change can be read, and nobody can be asked.
    Late,
    /// Not always.
    Missing,
}

/// Who has written a file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Writer {
    Anybody,
    /// The session, just now, with a time that only this file has.
    Session,
    /// The session, just now, under a name that `tempfile` has given it. No other program knows it.
    SessionToTemporary,
}

/// Which files the store may remember, and what is known of later changes. This is the one rule for
/// all systems. A file for which it says `None` is read every time.
///
/// - Linux, on ext2 to ext4, XFS and Btrfs: every file that nobody has open for writing. The system
///   answers that only for files of the user, so those of other users are read every time.
/// - Linux, on other file systems of the machine itself: only temporary files of the session. On
///   `tmpfs` a program can write through a memory map without any sign. In a container (`overlay`)
///   the system does not know who has mapped a file. ZFS and F2FS have not been looked at enough.
/// - macOS, on APFS of the machine itself: every file, but one from somewhere else only a minute after
///   its last change, because a program that is still writing cannot be found.
/// - Windows, on a drive of the machine itself: only temporary files of the session. A program that
///   keeps a file open can hide a change there, and none of this has run on Windows yet. After a
///   test on a real machine, [`signs_at`] may say [`Signs::Late`] there, and the rule is that of macOS.
/// - Everywhere else, so on every network, on FUSE and in folders that a virtual machine shares with
///   its host: no file. These may answer from their own memory.
fn may_be_remembered(file: &File, path: &Path, id: &DiskId, writer: Writer) -> Option<Signs> {
    let signs = signs_at(file, path)?;
    let is_sure = match (signs, writer) {
        (Signs::AtOnce, Writer::Anybody) => id.is_settled(SETTLED) && nobody_writes(file),
        (Signs::AtOnce, Writer::Session) => nobody_writes(file),
        (Signs::Late, Writer::Anybody) => id.is_settled(SETTLED_IF_NOBODY_CAN_BE_ASKED),
        (Signs::Late, Writer::Session) | (_, Writer::SessionToTemporary) => true,
        (Signs::Missing, Writer::Anybody | Writer::Session) => false,
    };
    (is_sure && id.has_fine_times()).then_some(signs)
}

/// Linux says what kind of file system a file is on.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn signs_at(file: &File, _path: &Path) -> Option<Signs> {
    use std::os::fd::AsRawFd as _;
    const EXT: u32 = 0xef53;
    const XFS: u32 = 0x5846_5342;
    const BTRFS: u32 = 0x9123_683e;
    const TMPFS: u32 = 0x0102_1994;
    const OVERLAY: u32 = 0x794c_7630;
    const ZFS: u32 = 0x2fc1_2fc1;
    const F2FS: u32 = 0xf2f5_2010;
    unsafe extern "C" {
        fn fstatfs(file: i32, out: *mut u64) -> i32;
    }
    // `struct statfs` has 120 bytes on these processors and begins with the kind.
    let mut out = [0u64; 32];
    // SAFETY: the file is open, and `out` has room for the structure.
    let status = unsafe { fstatfs(file.as_raw_fd(), out.as_mut_ptr()) };
    match out[0] as u32 {
        _ if status != 0 => None,
        EXT | XFS | BTRFS => Some(Signs::AtOnce),
        TMPFS | OVERLAY | ZFS | F2FS => Some(Signs::Missing),
        _ => None,
    }
}

/// macOS says whether a volume is on the machine itself. Those of FUSE have names of their own, also
/// if they claim to be local.
#[cfg(target_os = "macos")]
fn signs_at(file: &File, _path: &Path) -> Option<Signs> {
    use std::os::fd::AsRawFd as _;
    const MNT_LOCAL: u32 = 0x1000;
    /// `struct statfs` with inodes of 64 bits.
    #[repr(C)]
    struct FileSystem {
        block_sizes: [u32; 2],
        counts: [u64; 5],
        id: [i32; 2],
        owner: u32,
        kind: u32,
        flags: u32,
        sub_kind: u32,
        kind_name: [u8; 16],
        mounted: [[u8; 1024]; 2],
        spare: [u32; 8],
    }
    const _: () = assert!(size_of::<FileSystem>() == 2168);
    unsafe extern "C" {
        #[cfg_attr(target_arch = "x86_64", link_name = "fstatfs$INODE64")]
        fn fstatfs(file: i32, out: *mut FileSystem) -> i32;
    }
    let mut out = std::mem::MaybeUninit::<FileSystem>::zeroed();
    // SAFETY: the file is open, and `out` has the size of the structure.
    let status = unsafe { fstatfs(file.as_raw_fd(), out.as_mut_ptr()) };
    // SAFETY: zeros are a value of every field.
    let out = unsafe { out.assume_init() };
    let is_local = out.flags & MNT_LOCAL != 0 && out.kind_name.starts_with(b"apfs\0");
    (status == 0 && is_local).then_some(Signs::Late)
}

/// On Windows the full name of a file on another computer begins with that computer, also if it was
/// opened by way of a drive.
#[cfg(windows)]
fn signs_at(_file: &File, path: &Path) -> Option<Signs> {
    use std::path::{Component, Prefix};
    let path = std::fs::canonicalize(path).ok()?;
    let Some(Component::Prefix(start)) = path.components().next() else {
        return None;
    };
    matches!(start.kind(), Prefix::VerbatimDisk(_)).then_some(Signs::Missing)
}

#[cfg(not(any(
    windows,
    target_os = "macos",
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
const fn signs_at(_file: &File, _path: &Path) -> Option<Signs> {
    None
}

/// Whether nobody has the file open for writing or mapped into memory for writing. Whoever has could
/// go on without a sign: a page that is written through a memory map gives the file a new time only
/// if it had not been written since it was last put on the disk, and a long `write` does so only when
/// it begins. Whoever comes later gives the file a new time with the first change.
///
/// The system grants a lease for reading in just this case, and only for files of the user. It is
/// given back at once, after some microseconds. A program that opens the file for writing in between
/// waits for that long, or is told to try again if it does not want to wait.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn nobody_writes(file: &File) -> bool {
    use std::os::fd::AsRawFd as _;
    const F_SETSIG: i32 = 10;
    const F_SETLEASE: i32 = 1024;
    const F_RDLCK: i32 = 0;
    const F_UNLCK: i32 = 2;
    /// What the system sends to say that somebody waits for the lease. `SIGIO`, which it takes
    /// otherwise, would end this process; this one is ignored.
    const SIGURG: i32 = 23;
    unsafe extern "C" {
        fn fcntl(file: i32, command: i32, ...) -> i32;
    }
    // SAFETY: the file is open, and all these commands take a number.
    let accepts = |command, value: i32| unsafe { fcntl(file.as_raw_fd(), command, value) } == 0;
    accepts(F_SETSIG, SIGURG) && accepts(F_SETLEASE, F_RDLCK) && accepts(F_SETLEASE, F_UNLCK)
}

/// Not asked: no other system has [`Signs::AtOnce`].
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
const fn nobody_writes(_file: &File) -> bool {
    false
}

/// The columns of the files that a session has read or saved. The clones of a session share them.
#[derive(Clone, Default)]
pub(crate) struct KeptFiles(Arc<Mutex<Store>>);

impl fmt::Debug for KeptFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KeptFiles")
    }
}

#[derive(Default)]
struct Store {
    /// The one used least recently comes first.
    files: Vec<KeptFile>,
    /// Files that the session has saved and read back.
    read_back: HashSet<PathBuf>,
    /// Whether [`release_all`] knows the store.
    is_listed: bool,
    /// Where [`Self::forget_lost_columns`] goes on.
    next_to_tidy: usize,
}

struct KeptFile {
    path: PathBuf,
    id: FileId,
    signs: Signs,
    /// Whether the session has saved it.
    is_own: bool,
    n_reads: u32,
    /// In the order of the file.
    columns: Vec<KeptColumn>,
    rest: Option<Arc<Rest>>,
    /// Whether a read always gives the whole file, as with the formats before Stata 13.
    is_old_format: bool,
    /// The size of what the store holds itself.
    held_bytes: u64,
}

/// What a file has beside its cells.
struct Rest {
    data: WithoutCells,
    /// The date in the head of the file.
    date: Option<String>,
}

#[derive(Default)]
struct KeptColumn {
    data: Cells,
    /// Whether the cells had to be decoded before.
    was_decoded: bool,
    /// Whether a read is known to give these cells, bit for bit. Not known after a `save`.
    is_exact: bool,
}

#[derive(Default)]
enum Cells {
    #[default]
    Unknown,
    /// Somebody else may still own them.
    Seen(Weak<ColumnData>),
    /// The store owns them, too. With their size in bytes.
    Held(Arc<ColumnData>, u64),
}

impl Cells {
    fn held(data: Arc<ColumnData>) -> Self {
        let bytes = size_in_bytes(&data);
        Self::Held(data, bytes)
    }

    fn get(&self) -> Option<Arc<ColumnData>> {
        match self {
            Self::Unknown => None,
            Self::Seen(data) => data.upgrade(),
            Self::Held(data, _) => Some(Arc::clone(data)),
        }
    }
}

fn size_in_bytes(data: &ColumnData) -> u64 {
    match data {
        ColumnData::Str(texts) => match texts.fixed_raw_parts() {
            Some((_, bytes, lens)) => (bytes.len() + lens.len()) as u64,
            None => texts.arena_backing_len() as u64 + 8 * texts.len() as u64,
        },
        _ => data.bytes() as u64,
    }
}

/// Whether a `.dta` file of today's format gives back the cells it was written from. It has no
/// negative zero, no text after a zero byte and no empty binary `strL`.
fn is_saved_exactly(data: &ColumnData) -> bool {
    // In parts, so that the loops over them have no way out and run on vectors.
    match data {
        ColumnData::Byte(_) | ColumnData::Int(_) | ColumnData::Long(_) => true,
        ColumnData::Float(col) => col.as_slice().chunks(4096).all(|part| {
            !(part.iter()).fold(false, |found, cell| found | (cell.to_bits() == 1 << 31))
        }),
        ColumnData::Double(col) => col.as_slice().chunks(4096).all(|part| {
            !(part.iter()).fold(false, |found, cell| found | (cell.to_bits() == 1 << 63))
        }),
        ColumnData::Str(col) => match col.fixed_raw_parts() {
            // Without a zero byte in a text there are as many as the texts are short of the width.
            Some((_, bytes, lens)) => {
                let used: usize = lens.iter().map(|&len| usize::from(len)).sum();
                let zeros = bytes.iter().filter(|&&byte| byte == 0).count();
                zeros == bytes.len().saturating_sub(used)
            }
            None => col.iter().all(|text| !text.contains(&0)),
        },
        ColumnData::StrL(cells) => cells
            .iter()
            .all(|cell| !(cell.is_binary() && cell.is_empty())),
    }
}

impl KeptFile {
    /// Without the columns that the store holds only for later. Those that somebody else owns are
    /// still found.
    fn release(&mut self) {
        for column in &mut self.columns {
            if let Cells::Held(data, _) = &column.data {
                column.data = Cells::Seen(Arc::downgrade(data));
            }
        }
        self.rest = None;
        self.held_bytes = 0;
    }

    fn count_bytes(&mut self) {
        let bytes = self.columns.iter().map(|column| match column.data {
            Cells::Held(_, bytes) => bytes,
            _ => 0,
        });
        let rest = self
            .rest
            .as_ref()
            .map_or(0, |rest| rest.data.size_in_bytes());
        self.held_bytes = bytes.sum::<u64>() + rest;
    }
}

impl Store {
    fn place_of(&self, id: &FileId) -> Option<usize> {
        self.files.iter().rposition(|file| file.id == *id)
    }

    /// Adds `file`, the one used last, in place of what was known under its name.
    fn push(&mut self, mut file: KeptFile) {
        self.files.retain(|other| other.path != file.path);
        file.count_bytes();
        self.files.push(file);
        self.keep_limits();
        self.forget_lost_columns();
    }

    /// Lets go of columns until the store holds no more than it may. Those of the files used last stay.
    fn keep_limits(&mut self) {
        let most = most_held_bytes();
        let release = |files: &mut dyn Iterator<Item = &mut KeptFile>, limits: [u64; 2]| {
            let mut held = 0;
            for (age, file) in files.filter(|file| file.held_bytes > 0).enumerate() {
                if held + file.held_bytes > limits[usize::from(age >= LAST_USED)] {
                    file.release();
                }
                held += file.held_bytes;
            }
        };
        let seldom_read = |file: &&mut KeptFile| file.n_reads < READS_OF_A_LOOP;
        let mut files = self.files.iter_mut().rev().filter(seldom_read);
        release(&mut files, [most / 4, MOST_BYTES_SELDOM_READ.min(most / 4)]);
        release(&mut self.files.iter_mut().rev(), [most; 2]);

        let mut n_columns: usize = self.files.iter().map(|file| file.columns.len()).sum();
        while self.files.len() > MOST_FILES || n_columns > MOST_COLUMNS {
            n_columns -= self.files.remove(0).columns.len();
        }
    }

    /// Looks through a few files for columns that are gone. What still points to one keeps a small
    /// block of memory, which can stand between two large free ones.
    fn forget_lost_columns(&mut self) {
        const FILES_AT_A_TIME: usize = 4;
        for _ in 0..FILES_AT_A_TIME.min(self.files.len()) {
            self.next_to_tidy = (self.next_to_tidy + 1) % self.files.len();
            for column in &mut self.files[self.next_to_tidy].columns {
                if matches!(&column.data, Cells::Seen(data) if data.strong_count() == 0) {
                    column.data = Cells::Unknown;
                }
            }
        }
    }
}

/// The stores of all sessions, for [`release_all`].
static STORES: Mutex<Vec<Weak<Mutex<Store>>>> = Mutex::new(Vec::new());

/// Lets go of all columns that only the stores own, for the allocator, which calls this when memory
/// has run out: it waits for nobody and allocates nothing. True if there were any.
pub(crate) fn release_all() -> bool {
    let Ok(stores) = STORES.try_lock() else {
        return false;
    };
    let mut was_any = false;
    for store in stores.iter().filter_map(Weak::upgrade) {
        if let Ok(mut store) = store.try_lock() {
            for file in &mut store.files {
                was_any |= file.held_bytes > 0;
                file.release();
            }
        }
    }
    was_any
}

impl KeptFiles {
    fn lock(&self) -> MutexGuard<'_, Store> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Makes the store known to [`release_all`].
    fn list(&self) {
        if !std::mem::replace(&mut self.lock().is_listed, true) {
            let mut stores = STORES.lock().unwrap_or_else(PoisonError::into_inner);
            stores.retain(|store| store.strong_count() > 0);
            stores.push(Arc::downgrade(&self.0));
        }
    }

    /// What is known of the file that `input` has opened, `None` if the store has nothing to do with
    /// it. Call it before the data in memory are dropped: they may be the only owner of the columns.
    pub(crate) fn look_up(&self, input: &DtaInput, path: &Path) -> Option<KeptRead> {
        let id = match input {
            DtaInput::File(file) => FileId::OnDisk(DiskId::new(file, path)?),
            DtaInput::Bytes(bytes) => FileId::InMemory(Arc::downgrade(bytes)),
        };
        let size = match (&id, input) {
            (FileId::OnDisk(id), _) => id.size,
            (_, DtaInput::Bytes(bytes)) => bytes.len() as u64,
            _ => 0,
        };
        if !is_large_enough(size) {
            return None;
        }
        let mut known = Vec::new();
        let mut rest = None;
        let mut is_old_format = false;
        let mut store = self.lock();
        let signs = if let Some(place) = store.place_of(&id) {
            let file = &store.files[place];
            let columns = file.columns.iter();
            known = columns
                .map(|column| Some((column.data.get()?, column.is_exact)))
                .collect();
            rest.clone_from(&file.rest);
            is_old_format = file.is_old_format;
            file.signs
        } else {
            // What was known under this name is another file, or an earlier state of this one.
            store.files.retain(|file| file.path != path);
            // Before the first byte is read: whoever opens the file for writing after this changes
            // its times, and `finish` sees that.
            match (&id, input) {
                (FileId::OnDisk(id), DtaInput::File(file)) => {
                    may_be_remembered(file, path, id, Writer::Anybody)?
                }
                _ => Signs::AtOnce,
            }
        };
        drop(store);
        Some(KeptRead {
            files: self.clone(),
            input: input.clone(),
            path: path.to_path_buf(),
            id,
            signs,
            date: rest.as_ref().map(|rest: &Arc<Rest>| rest.date.clone()),
            known,
            rest,
            is_old_format,
            n_vars: None,
            taken: Vec::new(),
            decoded: Vec::new(),
        })
    }

    /// The session has written `dataset` to `path` in today's format. `is_temporary`: it is a file
    /// that `tempfile` has named.
    pub(crate) fn saved(
        &self,
        dataset: &StataDataset,
        path: &Path,
        saved: &SavedDta,
        is_temporary: bool,
    ) {
        let writer = if is_temporary {
            Writer::SessionToTemporary
        } else {
            Writer::Session
        };
        let known = match saved {
            SavedDta::File { len, modified } => File::open(path).ok().and_then(|file| {
                // The time was set to one that no step of the clock gives, so if the file has it,
                // nobody has written to it since. A file system that has rounded it cannot tell.
                let id = DiskId::new(&file, path)?;
                let is_as_written = id.modified == *modified && id.size == *len;
                let signs = may_be_remembered(&file, path, &id, writer)?;
                is_as_written.then_some((FileId::OnDisk(id), signs))
            }),
            SavedDta::Bytes(bytes) => is_large_enough(bytes.len() as u64)
                .then(|| (FileId::InMemory(Arc::downgrade(bytes)), Signs::AtOnce)),
        };
        let Some((id, signs)) = known else {
            return self.forget(path);
        };
        self.list();
        let mut store = self.lock();
        let is_held = is_temporary || store.read_back.contains(path) || are_checked();
        let column = |var: &StataVariable| {
            let data = var.data_arc();
            KeptColumn {
                data: if is_held {
                    Cells::held(data)
                } else {
                    Cells::Seen(Arc::downgrade(&data))
                },
                ..KeptColumn::default()
            }
        };
        store.push(KeptFile {
            path: path.to_path_buf(),
            id,
            signs,
            is_own: true,
            n_reads: 0,
            columns: dataset.variables().iter().map(column).collect(),
            rest: None,
            is_old_format: false,
            held_bytes: 0,
        });
    }

    /// `dataset` is about to be thrown away. Takes over the columns that the session has saved
    /// before and that nobody else owns.
    pub(crate) fn take_over(&self, dataset: &StataDataset) {
        let last_owned = |data: &&Arc<ColumnData>| {
            Arc::weak_count(data) > 0 && Arc::strong_count(data) == 1 && !data.is_empty()
        };
        let columns = dataset.variables().iter();
        let columns = columns.filter_map(StataVariable::held_data);
        let mut wanted: Vec<*const ColumnData> =
            columns.filter(last_owned).map(Arc::as_ptr).collect();
        if wanted.is_empty() {
            return;
        }
        wanted.sort_unstable();
        let mut store = self.lock();
        for file in store.files.iter_mut().filter(|file| file.is_own) {
            let mut is_changed = false;
            for column in &mut file.columns {
                if let Cells::Seen(data) = &column.data
                    && wanted.binary_search(&data.as_ptr()).is_ok()
                    && let Some(data) = data.upgrade()
                {
                    column.data = Cells::held(data);
                    is_changed = true;
                }
            }
            if is_changed {
                file.count_bytes();
            }
        }
        store.keep_limits();
    }

    /// Something else is about to write to `path` or to delete it.
    pub(crate) fn forget(&self, path: &Path) {
        self.lock().files.retain(|file| file.path != path);
    }

    pub(crate) fn forget_all(&self) {
        let mut store = self.lock();
        store.files.clear();
        store.read_back.clear();
    }

    /// Another program is about to run, which may write to any file, also to a temporary one.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn before_other_program(&self) {
        let can_tell = |file: &KeptFile| match &file.id {
            FileId::OnDisk(id) => file.signs == Signs::AtOnce && id.is_settled(SETTLED),
            FileId::InMemory(_) => true,
        };
        self.lock().files.retain(can_tell);
    }
}

/// One read of a `.dta` file: what is known of its columns, and what the read adds to that.
pub(crate) struct KeptRead {
    files: KeptFiles,
    input: DtaInput,
    path: PathBuf,
    id: FileId,
    signs: Signs,
    /// The date in the head of the file, if that is known.
    pub(crate) date: Option<Option<String>>,
    /// The columns that are in memory, and whether the file is known to give exactly their cells.
    known: Vec<Option<(Arc<ColumnData>, bool)>>,
    rest: Option<Arc<Rest>>,
    is_old_format: bool,
    /// How many variables the file has. The reader for the old formats does not ask for columns.
    n_vars: Option<usize>,
    /// Which columns were used.
    taken: Vec<usize>,
    decoded: Vec<(usize, Arc<ColumnData>)>,
}

impl KeptRead {
    /// All that the file has, if it is in memory. For a read that `is_whole`, and for a file that
    /// is always read as a whole.
    pub(crate) fn whole(&mut self, is_whole: bool) -> Option<StataDataset> {
        let data = self.put_together(is_whole);
        if data.is_none() && self.is_old_format {
            // The reader for these formats decodes all columns and needs the memory for them.
            self.known.clear();
        }
        data
    }

    fn put_together(&self, is_whole: bool) -> Option<StataDataset> {
        let rest = self
            .rest
            .as_ref()
            .filter(|_| is_whole || self.is_old_format)?;
        let n_obs = rest.data.n_obs();
        let columns = self.known.iter().map(|column| {
            let (data, is_exact) = column.as_ref()?;
            (*is_exact && data.len() == n_obs).then(|| Arc::clone(data))
        });
        let columns: Option<Vec<_>> = columns.collect();
        Some(rest.data.with_cells(columns?))
    }

    /// After [`Self::whole`] has given the data.
    pub(crate) fn finish_whole(self) {
        let mut store = self.files.lock();
        if let Some(place) = store.place_of(&self.id) {
            let mut file = store.files.remove(place);
            file.n_reads = file.n_reads.saturating_add(1);
            store.files.push(file);
        }
    }

    /// The columns `wanted` of a file with variables of the types `declared` and `n_obs`
    /// observations, by their place in the file. Those that are not in memory have to be decoded.
    /// Of `part`, a read of some observations, it gives all or none, and none if the columns are
    /// large: they stay in memory until their rows are copied, and a read of the file would not need
    /// that memory.
    pub(crate) fn take(
        &mut self,
        declared: &[StataStorageType],
        n_obs: usize,
        wanted: &[usize],
        part: bool,
    ) -> Vec<Option<Arc<ColumnData>>> {
        self.n_vars = Some(declared.len());
        let mut known = std::mem::take(&mut self.known);
        if known.len() != declared.len() {
            return Vec::new();
        }
        let mut taken = vec![None; known.len()];
        for &at in wanted {
            if taken[at].is_some() {
                continue;
            }
            // A value that needs a wider type than the file declares widens its column only if it
            // is read, so such a column says nothing about a part of the observations.
            taken[at] = known[at].take().and_then(|(data, is_exact)| {
                let fits = data.len() == n_obs && (!part || data.storage_type() == declared[at]);
                (fits && (is_exact || is_saved_exactly(&data))).then_some(data)
            });
            if part && taken[at].is_none() {
                return Vec::new();
            }
        }
        let bytes = taken.iter().flatten().map(|data| size_in_bytes(data));
        if part && !are_small_enough_to_copy_from(bytes.sum()) {
            return Vec::new();
        }
        self.taken = (0..taken.len()).filter(|&at| taken[at].is_some()).collect();
        // The names and types of the columns were read after the file was opened.
        if self.taken.is_empty() || !self.is_unchanged() {
            self.taken.clear();
            return Vec::new();
        }
        taken
    }

    /// Whether columns from memory were used.
    #[cfg(debug_assertions)]
    pub(crate) fn has_taken(&self) -> bool {
        !self.taken.is_empty()
    }

    /// All observations of the column at `at` were decoded.
    pub(crate) fn add_decoded(&mut self, at: usize, data: &Arc<ColumnData>) {
        self.decoded.push((at, Arc::clone(data)));
    }

    fn is_unchanged(&self) -> bool {
        match (&self.input, &self.id) {
            (DtaInput::File(file), FileId::OnDisk(id)) => {
                DiskId::new(file, &self.path).as_ref() == Some(id)
            }
            // The contents are those that were opened.
            _ => true,
        }
    }

    /// Remembers what the read has decoded, and has made `dataset` of. Only for a read without an
    /// error. `is_whole`: a read without a selector.
    pub(crate) fn finish(mut self, dataset: &StataDataset, is_whole: bool) {
        let is_old_format = self.n_vars.is_none();
        if is_old_format {
            let columns = dataset.variables().iter().map(StataVariable::data_arc);
            self.decoded = columns.enumerate().collect();
        }
        if self.taken.is_empty() && self.decoded.is_empty() {
            return;
        }
        if !self.is_unchanged() {
            return self.files.forget(&self.path);
        }
        let mut store = self.files.lock();
        let mut file = match store.place_of(&self.id) {
            Some(place) => {
                let mut file = store.files.remove(place);
                if file.rest.is_none() && (is_whole || is_old_format) {
                    let date = self.date.take().flatten();
                    let data = WithoutCells::new(dataset);
                    file.rest = Some(Arc::new(Rest { data, date }));
                }
                file
            }
            None => KeptFile {
                path: std::mem::take(&mut self.path),
                id: self.id.clone(),
                signs: self.signs,
                is_own: false,
                n_reads: 0,
                columns: Vec::new(),
                rest: None,
                is_old_format,
                held_bytes: 0,
            },
        };
        let n_vars = self.n_vars.unwrap_or(dataset.n_vars());
        file.columns.resize_with(n_vars, KeptColumn::default);
        for &at in &self.taken {
            file.columns[at].is_exact = true;
        }
        for (at, data) in self.decoded.drain(..) {
            let column = &mut file.columns[at];
            // Decoded for the second time: the data in memory do not keep it long enough.
            column.data = if column.was_decoded || are_checked() {
                Cells::held(data)
            } else {
                Cells::Seen(Arc::downgrade(&data))
            };
            column.was_decoded = true;
            column.is_exact = true;
        }
        file.n_reads = file.n_reads.saturating_add(1);
        if file.is_own && !store.read_back.contains(&file.path) {
            if store.read_back.len() >= MOST_PATHS {
                store.read_back.clear();
            }
            store.read_back.insert(file.path.clone());
        }
        store.push(file);
        drop(store);
        self.files.list();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{FixedStrColumn, PackedDouble, PackedFloat};
    use crate::session::StataSession;
    use crate::session::memory_fs::MemoryFs;
    use std::io::{Seek as _, SeekFrom, Write as _};

    const DATA: &str = "set obs 9000\ngenerate double x = _n\ngenerate long y = _n * 2\n\
        generate str5 s = \"a\" + string(mod(_n, 7))\ngenerate strL t = \"long \" + s\n";

    fn signs_in(folder: &Path) -> Option<Signs> {
        let path = folder.join("probe");
        let file = File::create_new(&path).unwrap();
        let signs = signs_at(&file, &path);
        std::fs::remove_file(&path).unwrap();
        signs
    }

    /// A new folder where every file may be remembered: for temporary files, or else beside the
    /// tests themselves, as `/tmp` is often in memory. `None` if a machine has no such place.
    fn folder() -> Option<tempfile::TempDir> {
        let tests = std::env::current_exe().unwrap();
        let places = [std::env::temp_dir(), tests.parent().unwrap().to_path_buf()];
        let mut folders = places.iter().filter_map(|at| tempfile::tempdir_in(at).ok());
        folders.find(|folder| signs_in(folder.path()) == Some(Signs::AtOnce))
    }

    fn session(folder: &Path) -> StataSession {
        let mut session = StataSession::new(folder);
        run(&mut session, DATA);
        session
    }

    fn run(session: &mut StataSession, text: &str) {
        session.run_script(text).unwrap();
    }

    fn column(session: &StataSession, at: usize) -> Arc<ColumnData> {
        session.dataset().variables()[at].data_arc()
    }

    fn x(session: &StataSession, row: usize) -> f64 {
        match &*column(session, 0) {
            ColumnData::Double(cells) => cells.as_slice()[row].raw(),
            _ => panic!("another type"),
        }
    }

    /// Puts another number into the place of `old` in the file, whose size stays.
    fn change_in_place(path: &Path, old: f64, new: f64) {
        let bytes = std::fs::read(path).unwrap();
        let at = bytes.windows(8).position(|part| part == old.to_le_bytes());
        let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(at.unwrap() as u64)).unwrap();
        file.write_all(&new.to_le_bytes()).unwrap();
    }

    fn wait_until_settled() {
        std::thread::sleep(SETTLED + Duration::from_millis(100));
    }

    #[test]
    fn a_container_of_either_version_has_its_limit() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        let limit = |file: &str, text: &str| {
            let file = root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        };
        // Version 1 has many lines, and none with `0::/`.
        let version_1 = "12:memory:/docker/ab\n3:cpu,cpuacct:/docker/ab\n";
        assert_eq!(memory_within(root, version_1, 5000), 5000);
        limit("memory/memory.limit_in_bytes", "3000\n");
        assert_eq!(memory_within(root, version_1, 5000), 3000);
        assert_eq!(memory_within(root, version_1, 2000), 2000);
        limit("memory/docker/memory.limit_in_bytes", "2500\n");
        assert_eq!(memory_within(root, version_1, 5000), 2500);
        limit("memory/docker/ab/memory.limit_in_bytes", "1500\n");
        assert_eq!(memory_within(root, version_1, 5000), 1500);
        assert_eq!(memory_within(root, "4:cpu,memory:/docker\n", 5000), 2500);
        assert_eq!(memory_within(root, "4:cpu:/docker\n", 5000), 3000);
        std::fs::remove_dir_all(root.join("memory")).unwrap();
        // With version 2 the groups around it count, too.
        limit("a/memory.max", "4000\n");
        limit("a/b/memory.max", "max\n");
        assert_eq!(memory_within(root, "0::/a/b\n", 5000), 4000);
        assert_eq!(memory_within(root, "0::/\n", 5000), 5000);
    }

    #[test]
    fn what_a_save_wrote_need_not_be_decoded_again() {
        let Some(folder) = folder() else {
            return;
        };
        let mut session = session(folder.path());
        run(&mut session, "save a");
        let before: Vec<_> = (0..4).map(|at| column(&session, at)).collect();
        run(&mut session, "use a, clear");
        assert!((0..4).all(|at| Arc::ptr_eq(&before[at], &column(&session, at))));

        // The store takes the columns over when nobody else has them any more.
        let seen: Vec<_> = before.iter().map(Arc::downgrade).collect();
        drop(before);
        run(&mut session, "clear");
        assert!(seen.iter().all(|column| column.strong_count() == 1));
        run(&mut session, "use a");
        assert!((0..4).all(|at| seen[at].as_ptr() == Arc::as_ptr(&column(&session, at))));
        run(&mut session, "clear all");
        assert!(seen.iter().all(|column| column.strong_count() == 0));
    }

    #[test]
    fn a_column_changed_after_the_save_comes_from_the_file() {
        let Some(folder) = folder() else {
            return;
        };
        let mut session = session(folder.path());
        for start in ["save a", "save a, replace"] {
            run(&mut session, start);
            let y = Arc::as_ptr(&column(&session, 1));
            run(&mut session, "replace x = -5 in 3\nuse a, clear");
            assert_eq!(x(&session, 2), 3.0);
            assert_eq!(y, Arc::as_ptr(&column(&session, 1)));
        }
        let text = "replace x = -5 in 3\nsort x\ndrop y\nsave a, replace\nclear\nuse a";
        run(&mut session, text);
        assert_eq!((x(&session, 0), x(&session, 2)), (-5.0, 2.0));
        assert_eq!(session.dataset().variables().len(), 3);
    }

    #[test]
    fn a_part_of_a_file_in_memory_is_what_the_file_has() {
        let Some(folder) = folder() else {
            return;
        };
        let mut session = session(folder.path());
        run(&mut session, "save a");
        let parts = [
            "if y > 40 & s != \"a3\"",
            "in 7/9",
            "if x < 0",
            "if t == \"long a1\" in 100/8000",
        ];
        for part in parts {
            for what in [
                format!("use a {part}, clear"),
                format!("use s x y t {part} using a, clear"),
            ] {
                run(&mut session, &format!("use a, clear\n{what}"));
                let kept = session.dataset().clone();
                run(&mut session, &format!("clear all\n{what}"));
                assert!(kept == *session.dataset(), "{what}");
                assert_eq!(kept.n_obs(), session.dataset().n_obs());
            }
        }
    }

    #[test]
    fn a_change_right_after_the_save_is_seen() {
        let Some(folder) = folder() else {
            return;
        };
        let path = folder.path().join("a.dta");
        let mut session = session(folder.path());
        for round in 0..30 {
            run(&mut session, "save a, replace");
            change_in_place(&path, 8000.0, 0.5);
            run(&mut session, "use a, clear");
            assert_eq!(x(&session, 7999), 0.5, "round {round}");
            run(&mut session, "replace x = 8000 in 8000");
        }
    }

    #[test]
    fn what_another_session_saves_is_seen() {
        let Some(folder) = folder() else {
            return;
        };
        let mut session = session(folder.path());
        let mut other = self::session(folder.path());
        for round in 0..20 {
            run(&mut session, "save a, replace");
            let text = format!("replace x = -{round} in 1\nsave a, replace");
            run(&mut other, &text);
            run(&mut session, "use a, clear");
            assert_eq!(x(&session, 0), -f64::from(round));
        }
    }

    #[test]
    fn a_changed_file_is_read_again() {
        let Some(folder) = folder() else {
            return;
        };
        let name = |name: &str| folder.path().join(name);
        run(&mut self::session(folder.path()), "save a\nsave b");
        let mut session = StataSession::new(folder.path());
        // A file that has just been written may change again without another time.
        run(&mut session, "use a");
        assert!(session.kept_files.lock().files.is_empty());
        wait_until_settled();
        run(&mut session, "use a, clear");
        let y = column(&session, 1);
        run(&mut session, "use a, clear");
        assert!(Arc::ptr_eq(&y, &column(&session, 1)));

        // The same size and the same time of the last change of the contents.
        let modified = std::fs::metadata(name("a.dta"))
            .unwrap()
            .modified()
            .unwrap();
        change_in_place(&name("a.dta"), 8000.0, 0.25);
        let file = std::fs::File::options().write(true).open(name("a.dta"));
        file.unwrap().set_modified(modified).unwrap();
        run(&mut session, "use a, clear");
        assert_eq!(x(&session, 7999), 0.25);
        assert!(!Arc::ptr_eq(&y, &column(&session, 1)));

        #[cfg(unix)]
        {
            // Another file under the name, and the same file under other names.
            run(&mut session, "use b, clear");
            let of_b = column(&session, 0);
            std::fs::rename(name("b.dta"), name("a.dta")).unwrap();
            std::os::unix::fs::symlink(name("a.dta"), name("link.dta")).unwrap();
            for from in ["a", "link"] {
                run(&mut session, &format!("use {from}, clear"));
                assert_eq!(x(&session, 7999), 8000.0);
            }
            drop(of_b);
            std::fs::hard_link(name("a.dta"), name("hard.dta")).unwrap();
            change_in_place(&name("hard.dta"), 8000.0, 0.125);
            run(&mut session, "use a, clear");
            assert_eq!(x(&session, 7999), 0.125);
        }
        std::fs::remove_file(name("a.dta")).unwrap();
        assert!(session.run_script("use a, clear").is_err());
    }

    #[test]
    fn which_files_may_be_remembered() {
        let Some(folder) = folder() else {
            return;
        };
        let path = folder.path().join("a");
        std::fs::write(&path, "a").unwrap();
        let file = File::open(&path).unwrap();
        let id = DiskId::new(&file, &path).unwrap();
        let may = |id: &DiskId, writer| may_be_remembered(&file, &path, id, writer).is_some();
        let own = [Writer::Session, Writer::SessionToTemporary];
        assert!(own.iter().all(|&writer| may(&id, writer)));
        // It has just been written, and may be again without another time.
        assert!(!may(&id, Writer::Anybody));
        let now = SystemTime::now();
        let changed = |changed: SystemTime| DiskId {
            modified: changed,
            changed,
            ..id.clone()
        };
        let since = |seconds: f64| now - Duration::from_secs_f64(seconds);
        assert!(may(&changed(since(2.1)), Writer::Anybody));
        assert!(!may(&changed(since(1.9)), Writer::Anybody));
        // From a clock that was ahead.
        assert!(!may(
            &changed(now + Duration::from_secs(9)),
            Writer::Anybody
        ));
        // A file system that keeps whole seconds or milliseconds.
        for coarse in [Duration::from_secs(9), Duration::from_millis(9_004)] {
            let id = changed(SystemTime::UNIX_EPOCH + coarse);
            assert!(!may(&id, Writer::Anybody) && own.iter().all(|&writer| !may(&id, writer)));
        }
        // Somebody may be writing.
        let _writer = File::options().write(true).open(&path).unwrap();
        assert!(!may(&changed(since(2.1)), Writer::Anybody) && !may(&id, Writer::Session));
    }

    /// A program that has a file mapped into memory changes it without a sign.
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn a_change_through_a_memory_map_is_seen() {
        use std::os::fd::AsRawFd as _;
        struct Map(*mut u8, usize);
        unsafe extern "C" {
            fn mmap(at: *mut u8, len: usize, may: i32, how: i32, file: i32, from: i64) -> *mut u8;
            fn munmap(at: *mut u8, len: usize) -> i32;
        }
        impl Map {
            fn new(path: &Path) -> Self {
                const READ_AND_WRITE: i32 = 3;
                const SHARED: i32 = 1;
                let file = File::options().read(true).write(true).open(path).unwrap();
                let len = file.metadata().unwrap().len() as usize;
                let start = std::ptr::null_mut();
                // SAFETY: a new map of an open file, which stays when the file is closed.
                let at = unsafe { mmap(start, len, READ_AND_WRITE, SHARED, file.as_raw_fd(), 0) };
                assert!(at.addr() != usize::MAX);
                Self(at, len)
            }

            fn change(&self, place: usize, to: f64) {
                assert!(place + 8 <= self.1);
                // SAFETY: the place is inside of the map.
                unsafe { self.0.add(place).cast::<f64>().write_unaligned(to) };
            }
        }
        impl Drop for Map {
            fn drop(&mut self) {
                // SAFETY: nothing points into the map any more.
                unsafe { munmap(self.0, self.1) };
            }
        }

        let Some(folder) = folder() else {
            return;
        };
        run(&mut self::session(folder.path()), "save a");
        let path = folder.path().join("a.dta");
        let bytes = std::fs::read(&path).unwrap();
        let place = bytes
            .windows(8)
            .position(|part| part == 8000f64.to_le_bytes());
        let place = place.unwrap();
        let mut session = StataSession::new(folder.path());

        // The page is not on the disk yet, or only just: the system decides when.
        let map = Map::new(&path);
        map.change(place, 0.5);
        wait_until_settled();
        run(&mut session, "use a");
        assert_eq!(x(&session, 7999), 0.5);
        assert!(session.kept_files.lock().files.is_empty());
        map.change(place, 0.25);
        run(&mut session, "use a, clear");
        assert_eq!(x(&session, 7999), 0.25);

        // Nobody has the file any more, and who comes later leaves a sign.
        drop(map);
        wait_until_settled();
        run(&mut session, "use a, clear");
        assert_eq!(session.kept_files.lock().files.len(), 1);
        Map::new(&path).change(place, 0.125);
        run(&mut session, "use a, clear");
        assert_eq!(x(&session, 7999), 0.125);
    }

    #[test]
    fn where_a_change_can_hide_only_temporary_files_are_known() {
        let places = [std::env::temp_dir(), PathBuf::from("/dev/shm")];
        let folders = places.iter().filter_map(|at| tempfile::tempdir_in(at).ok());
        for folder in folders.filter(|folder| signs_in(folder.path()) == Some(Signs::Missing)) {
            let mut session = session(folder.path());
            run(&mut session, "save a\nuse a, clear");
            assert!(session.kept_files.lock().files.is_empty());
            wait_until_settled();
            run(&mut session, "use a, clear");
            assert!(session.kept_files.lock().files.is_empty());

            let temporary = format!("{}000001", session.tempfile_prefix());
            run(&mut session, &format!("save {temporary}"));
            let y = column(&session, 1);
            run(
                &mut session,
                &format!("replace x = 1\nuse {temporary}, clear"),
            );
            assert!(Arc::ptr_eq(&y, &column(&session, 1)));
            assert_eq!(x(&session, 4), 5.0);
            // Another program may get the name.
            wait_until_settled();
            session.check_shell_allowed().unwrap();
            assert!(session.kept_files.lock().files.is_empty());
        }
    }

    #[test]
    fn another_program_leaves_a_sign_only_if_the_last_change_is_old() {
        let Some(folder) = folder() else {
            return;
        };
        let mut session = session(folder.path());
        run(&mut session, "save a");
        session.check_shell_allowed().unwrap();
        assert!(session.kept_files.lock().files.is_empty());
        run(&mut session, "save a, replace");
        wait_until_settled();
        session.check_shell_allowed().unwrap();
        assert_eq!(session.kept_files.lock().files.len(), 1);
    }

    #[test]
    fn a_file_opened_for_writing_is_no_longer_known() {
        let Some(folder) = folder() else {
            return;
        };
        std::fs::create_dir(folder.path().join("sub")).unwrap();
        let mut session = session(folder.path());
        for confined in [false, true] {
            let mut name = "a.dta";
            if confined {
                let policy = crate::session::WorkspaceRootPolicy::confined(folder.path());
                session.set_workspace_policy(policy.unwrap());
                name = "sub/../a.dta";
            }
            for write in [
                format!("file open f using \"{name}\", write append\nfile close f"),
                format!("mata: fclose(fopen(\"{name}\", \"rw\"))"),
                format!("mata: fclose(fopen(\"{name}\", \"a\"))"),
                format!("export delimited using \"{name}\", replace"),
            ] {
                run(&mut session, "save a, replace");
                assert_eq!(session.kept_files.lock().files.len(), 1);
                run(&mut session, "mata: fclose(fopen(\"a.dta\", \"r\"))");
                assert_eq!(session.kept_files.lock().files.len(), 1);
                run(&mut session, &write);
                assert!(session.kept_files.lock().files.is_empty(), "{write}");
            }
        }
    }

    #[test]
    fn the_switch_that_turns_the_store_off() {
        let says_no = |value: &str| says_no(Some(OsStr::new(value)));
        assert!(["0", "off", "OFF", "no", "false"].into_iter().all(says_no));
        assert!(!["", "1", "on", "yes", "00"].into_iter().any(says_no));
        assert!(!super::says_no(None));
    }

    #[test]
    fn a_column_decoded_twice_stays() {
        let Some(folder) = folder() else {
            return;
        };
        run(&mut session(folder.path()), "save a");
        wait_until_settled();
        let mut session = StataSession::new(folder.path());
        run(&mut session, "use a\nsort s x\nuse a, clear");
        let seen = Arc::downgrade(&column(&session, 0));
        run(&mut session, "clear");
        assert_eq!(seen.strong_count(), 1);
        run(&mut session, "use a\nreplace x = 1\nuse a, clear");
        assert_eq!(seen.as_ptr(), Arc::as_ptr(&column(&session, 0)));
        assert_eq!(x(&session, 4), 5.0);
    }

    #[test]
    fn a_copy_for_runs_has_a_store_of_its_own() {
        let Some(folder) = folder() else {
            return;
        };
        let mut session = session(folder.path());
        run(&mut session, "save a");
        let y = Arc::as_ptr(&column(&session, 1));
        let mut copy = session.copy_for_runs();
        run(&mut copy, "replace x = 1\nsave b\nuse a, clear\nclear all");
        assert!(copy.kept_files.lock().files.is_empty());
        // The session goes on as if the copy had never been there.
        run(&mut session, "use a, clear");
        assert_eq!(y, Arc::as_ptr(&column(&session, 1)));
        let base = session.copy_for_runs();
        run(&mut session, "clear");
        session.put_back(base);
        assert_eq!(session.kept_files.lock().files.len(), 1);
        assert_eq!(y, Arc::as_ptr(&column(&session, 1)));
        run(&mut session, "replace y = 0\nuse a, clear");
        assert_eq!(x(&session, 4), 5.0);
        let ColumnData::Long(y) = &*column(&session, 1) else {
            panic!("another type")
        };
        assert_eq!(y.as_slice()[4].raw(), 10);
    }

    /// Repetitions keep their data, change them, give them back and throw them away, on several
    /// threads. The session still finds its files, and finds in them what it has saved.
    #[test]
    fn files_are_the_same_after_repetitions() {
        let left = |threads: usize, body: &str| {
            let folder = folder()?;
            let mut session = session(folder.path());
            session.set_processors(threads).unwrap();
            let program = format!("program mc, rclass\n{body}\nreturn scalar m = r(mean)\nend");
            run(&mut session, &program);
            let mut found = Vec::new();
            run(&mut session, "set seed 3\nsave a\nuse a, clear");
            for command in ["simulate m = r(m)", "permute y m = r(m)"] {
                // A program that drops `y` ends the second command.
                run(
                    &mut session,
                    &format!("capture {command}, reps(40) nodots: mc"),
                );
                found.push(session.dataset().clone());
                run(&mut session, "use a, clear");
                found.push(session.dataset().clone());
                assert_eq!((x(&session, 0), x(&session, 8999)), (1.0, 9000.0));
            }
            Some(found)
        };
        for body in [
            "preserve\ndrop if runiform() < .5\nreplace x = y\nsummarize x\nrestore",
            "drop _all\nset obs 9000\ngenerate x = rnormal()\nsummarize x",
            "preserve\nclear\nrestore\nreplace x = rnormal() in 1/9\nsummarize x",
            "use a, clear\nreplace x = rnormal() + y\nsummarize x",
        ] {
            let (one, four) = (left(1, body), left(4, body));
            assert!(one == four, "{body}");
        }
    }

    #[test]
    fn the_files_of_a_memory_fs() {
        let mut session = StataSession::with_memory_fs("kept", MemoryFs::new());
        run(&mut session, DATA);
        run(&mut session, "save a");
        let y = column(&session, 1);
        run(&mut session, "replace x = 1\nuse a, clear");
        assert!(Arc::ptr_eq(&y, &column(&session, 1)));
        assert_eq!(x(&session, 4), 5.0);
        let text = "copy a.dta b.dta\nreplace x = 1\nsave b, replace\nuse a, clear";
        run(&mut session, text);
        assert_eq!(x(&session, 4), 5.0);
        run(&mut session, "use b, clear");
        assert_eq!(x(&session, 4), 1.0);
        run(&mut session, "copy a.dta b.dta, replace\nuse b, clear");
        assert_eq!(x(&session, 4), 5.0);
    }

    #[test]
    fn cells_that_a_file_does_not_give_back() {
        let doubles = |cell: f64| {
            let mut cells = vec![PackedDouble::finite(1.0); 5000];
            cells[4999] = PackedDouble::from_raw(cell);
            is_saved_exactly(&ColumnData::Double(cells.into()))
        };
        assert!(doubles(0.0) && doubles(-1.5) && !doubles(-0.0));
        let floats = |cell: f32| {
            let cells = vec![PackedFloat::from_raw(cell); 3];
            is_saved_exactly(&ColumnData::Float(cells.into()))
        };
        assert!(floats(0.0) && floats(-1.5) && !floats(-0.0));
        let texts = |text: &[u8]| {
            let mut bytes = vec![0; 14];
            bytes[..text.len()].copy_from_slice(text);
            bytes[7..13].copy_from_slice(b"abcdef");
            let column = FixedStrColumn::from_fixed_raw_parts(7, bytes, vec![text.len() as u8, 6]);
            is_saved_exactly(&ColumnData::Str(column))
        };
        assert!(texts(b"abcdef") && texts(b""));
        assert!(!texts(b"ab\0c") && !texts(b"\0") && !texts(b"abcd\0"));
    }

    #[test]
    fn the_columns_held_have_a_limit() {
        let file = |name: usize, bytes: u64| {
            let cells = vec![PackedDouble::finite(1.0)];
            let column = KeptColumn {
                data: Cells::Held(Arc::new(ColumnData::Double(cells.into())), bytes),
                ..KeptColumn::default()
            };
            KeptFile {
                path: PathBuf::from(name.to_string()),
                id: FileId::InMemory(Arc::downgrade(&Arc::new(Vec::new()))),
                signs: Signs::AtOnce,
                is_own: true,
                n_reads: if name < 100 { READS_OF_A_LOOP } else { 0 },
                columns: vec![column],
                rest: None,
                is_old_format: false,
                held_bytes: 0,
            }
        };
        let held = |store: &Store| -> Vec<bool> {
            let files = store.files.iter();
            files
                .map(|file| file.columns[0].data.get().is_some())
                .collect()
        };
        let half = most_held_bytes() / 2;
        let mut store = Store::default();
        store.push(file(1, half));
        store.push(file(2, half));
        assert_eq!(held(&store), [true, true]);
        store.push(file(3, half));
        assert_eq!(held(&store), [false, true, true]);
        // A file that is too large on its own does not push the others out.
        store.push(file(4, 3 * half));
        assert_eq!(held(&store), [false, true, true, false]);
        // Of the files that were not read often, the last two may be large and the others not.
        let mut store = Store::default();
        for (name, bytes) in [(1, half), (101, half / 4), (102, half / 4), (103, half / 4)] {
            store.push(file(name, bytes));
        }
        assert_eq!(held(&store), [true, false, true, true]);
        let few = MOST_BYTES_SELDOM_READ / 4;
        for name in 104..109 {
            store.push(file(name, few));
        }
        assert_eq!(held(&store)[..5], [true, false, false, false, false]);
        assert_eq!(held(&store)[5..], [true; 4]);
        for name in 200..200 + 2 * MOST_FILES {
            store.push(file(name, 1));
        }
        assert_eq!(store.files.len(), MOST_FILES);
    }
}
