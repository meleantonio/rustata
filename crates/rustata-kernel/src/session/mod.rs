pub mod cancel;
mod checkpoint;
pub mod column_summary;
mod held;
pub(crate) mod inner_sorts;
pub(crate) mod json_form;
pub(crate) mod kept_files;
pub(crate) mod kept_fits;
mod locals;
mod log_file;
pub mod memory_fs;
mod scalar_map;
mod smcl;
pub mod transcript;
pub mod types;
pub(crate) mod watch;
pub mod workspace;
pub(crate) mod write_file;

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{SystemTime, UNIX_EPOCH};
#[cfg(target_arch = "wasm32")]
use web_time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::dataset::dta_io::{DtaInput, DtaSelector, DtaSource, SavedDta};
use crate::dataset::{DatasetEpochs, SortStream, StataDataset, StataStorageType};
use crate::estimation::EstimationResult;
use crate::plot::PlotSpec;
use crate::runtime::control_flow::StoredProgram;
use crate::runtime::expr::ByGroupContext;
use held::{Fixed, Kept, Noted, Numbered};
use kept_fits::Printed;
use locals::{LocalFrame, LocalFrames, MacroText};

pub use cancel::{CancelToken, INTERRUPTED_MESSAGE, INTERRUPTED_RC, OutputSink};
pub use checkpoint::{DatasetCheckpoint, LargeValues};
pub use column_summary::{
    ColumnHistogram, ColumnSummary, HISTOGRAM_BINS, MissingTagCount, ValueCount,
};
pub use log_file::OpenLog;
pub use memory_fs::{
    MemoryDirEntry, MemoryFs, VIRTUAL_ADO_ROOT, VIRTUAL_TEMP_ROOT, VIRTUAL_WORKSPACE_ROOT,
    WorkspaceDelta, WorkspaceDeltaMeta, WorkspaceFileMeta,
};
pub use scalar_map::ScalarMap;
pub(crate) use scalar_map::{LaterNumber, LaterPlan, LaterWork};
pub(crate) use smcl::character as smcl_character;
pub use transcript::{
    CURRENT_TRANSCRIPT_SCHEMA_VERSION, PersistedTranscript, TranscriptEntry, TranscriptOrigin,
    append_transcript_entries, load_transcript, reserve_session_sequence, save_transcript,
    transcript_path, validate_session_id,
};
pub use types::{
    ExecutionOutcome, ExecutionTraceEntry, FileHandle, FileHandleMode, MatrixCell, ProgramClass,
    ProgramLine, RestoreMode, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar,
    StoredEstimateSlot, TraceKind, UserProgram, format_macro_number, format_stata_number,
};
pub use workspace::{
    ConfinedDir, ConfinedFile, ConfinedOpenError, PathAccess, PathDenied, WORKSPACE_DENIED_PREFIX,
    WORKSPACE_DENIED_RC, WorkspaceRootPolicy, WriteMode,
};
use write_file::WriteFile;

static NEXT_INCARNATION: AtomicU64 = AtomicU64::new(1);
static NEXT_PRIVATE_TEMP_DIR: AtomicU64 = AtomicU64::new(1);

/// A confined session's private `tempfile` directory: created with mode `0700` under the
/// canonical process temporary directory (so no other user can plant an entry, such as a
/// symbolic link, at a predictable tempfile name) and removed with its contents when the last
/// clone of the session drops.
#[derive(Debug)]
struct PrivateTempDir {
    /// Canonical path.
    path: PathBuf,
}

impl PrivateTempDir {
    fn create(tag: &str) -> io::Result<Self> {
        crate::outside::may_change()?;
        let base = fs::canonicalize(std::env::temp_dir())?;
        for _ in 0..64 {
            let candidate = base.join(format!(
                "rustata-{}-{tag}-{}",
                std::process::id(),
                NEXT_PRIVATE_TEMP_DIR.fetch_add(1, Ordering::Relaxed)
            ));
            #[cfg_attr(not(unix), allow(unused_mut))]
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt as _;
                builder.mode(0o700);
            }
            // `mkdir` never follows a symbolic link planted at `candidate`: it fails instead.
            match builder.create(&candidate) {
                Ok(()) => {
                    if !fs::symlink_metadata(&candidate)?.is_dir() {
                        return Err(io::Error::other(format!(
                            "{} is not a directory",
                            candidate.display()
                        )));
                    }
                    return Ok(Self { path: candidate });
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "cannot create a private temporary directory",
        ))
    }
}

impl Drop for PrivateTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// The Windows verbatim path `path` (`\\?\C:\...`, as canonicalising returns it) with `\` for
/// every `/`. Windows takes such a path literally, so the `/` that Stata code writes after one
/// (`` "`c(sysdir_plus)'d/x.ado" ``) would be part of a name instead of a separator. Only text
/// that already holds the whole path needs this: `Path::join` onto a verbatim path splits what it
/// adds at every `/` itself.
fn verbatim_with_backslashes(path: &str) -> Option<String> {
    (path.starts_with(r"\\?\") && path.contains('/')).then(|| path.replace('/', "\\"))
}

/// `r(691)`, with the text of black-box Stata 19.5, for text of `file write` that cannot be written.
pub(crate) fn write_failed(_: io::Error) -> SessionError {
    SessionError::runtime(691, "I/O error")
}

/// The [`SessionError`] for a failed confined open of `path` (`r(601)` missing, `r(602)`
/// existing, `r(603)` denied or refused).
#[must_use]
pub fn confined_open_error(error: &ConfinedOpenError, path: &Path) -> SessionError {
    match error {
        ConfinedOpenError::Denied(denied) => SessionError::IoError {
            message: denied.to_string(),
            rc: WORKSPACE_DENIED_RC,
        },
        ConfinedOpenError::Io { error, .. } => match error.kind() {
            io::ErrorKind::NotFound => SessionError::IoError {
                message: format!("file {} not found", path.display()),
                rc: 601,
            },
            io::ErrorKind::AlreadyExists => {
                SessionError::runtime(602, format!("file {} already exists", path.display()))
            }
            _ => SessionError::IoError {
                message: format!("file {} could not be opened: {error}", path.display()),
                rc: 603,
            },
        },
    }
}

/// One entry of the disk `.ado` search path (`adopath`).
///
/// StataCorp `BASE`/`SITE`/`UPDATES` installation directories are deliberately not
/// representable: Rustata never searches them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdoPathEntry {
    /// StataCorp `BASE` placeholder: kept so `adopath` positions match Stata, never searched.
    Base,
    /// StataCorp `SITE` placeholder: kept so `adopath` positions match Stata, never searched.
    Site,
    /// The current working directory (`"."`).
    Cwd,
    /// `PERSONAL` (`~/ado/personal/`).
    Personal,
    /// `PLUS` (`~/ado/plus/`).
    Plus,
    /// `OLDPLACE` (`~/ado/`).
    Oldplace,
    /// A directory added with `adopath +`/`adopath ++`, kept as typed and resolved against the
    /// working directory at search time.
    Dir(String),
}

impl AdoPathEntry {
    /// Display label (`"."`, `PERSONAL`, ..., or the directory as typed).
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Base => "BASE".to_string(),
            Self::Site => "SITE".to_string(),
            Self::Cwd => ".".to_string(),
            Self::Personal => "PERSONAL".to_string(),
            Self::Plus => "PLUS".to_string(),
            Self::Oldplace => "OLDPLACE".to_string(),
            Self::Dir(dir) => dir.clone(),
        }
    }
}

/// Active Stata 17+ `table` / `collect` numeric grid.
#[derive(Debug, Clone, Default)]
pub struct CollectedTable {
    pub name: String,
    pub col_headers: Vec<String>,
    pub col_keys: Vec<String>,
    pub rows: Vec<(String, Vec<Option<f64>>)>,
    pub nformat: Option<String>,
}

/// Default ado path in Stata's order: `BASE`, `SITE`, `.`, `PERSONAL`, `PLUS`, `OLDPLACE`.
/// `BASE`/`SITE` are inert placeholders (StataCorp directories are never searched); disk
/// `.ado` lookup therefore walks `.` -> `PERSONAL` -> `PLUS` -> `OLDPLACE`.
#[must_use]
pub fn default_ado_path() -> Vec<AdoPathEntry> {
    vec![
        AdoPathEntry::Base,
        AdoPathEntry::Site,
        AdoPathEntry::Cwd,
        AdoPathEntry::Personal,
        AdoPathEntry::Plus,
        AdoPathEntry::Oldplace,
    ]
}

/// Environment variable overriding Rustata's managed user ado root (`personal`, `plus`, root).
pub const RUSTATA_ADO_HOME_ENV: &str = "RUSTATA_ADO_HOME";

/// Resolved user `sysdir` directories searched for disk `.ado` files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdoSysdirs {
    pub personal: Option<PathBuf>,
    pub plus: Option<PathBuf>,
    pub oldplace: Option<PathBuf>,
}

impl AdoSysdirs {
    /// Build user sysdirs beneath an explicit ado root: `<root>/personal`, `<root>/plus`, `<root>`.
    #[must_use]
    pub fn from_ado_root(ado_root: &Path) -> Self {
        if ado_root.as_os_str().is_empty() {
            return Self::default();
        }
        Self {
            personal: Some(ado_root.join("personal")),
            plus: Some(ado_root.join("plus")),
            oldplace: Some(ado_root.to_path_buf()),
        }
    }

    /// Stata's Unix defaults relative to `home`: `~/ado/personal/`, `~/ado/plus/`, `~/ado/`.
    ///
    /// Used when an explicit private sandbox home is provided (e.g. differential captures and
    /// `--execution-policy` runs). Unsandboxed sessions use [`Self::from_env`], which isolates
    /// Rustata's writable `PLUS` directory away from Stata's `~/ado/plus/`.
    #[must_use]
    pub fn from_home(home: Option<&Path>) -> Self {
        match home {
            Some(home) if !home.as_os_str().is_empty() => Self::from_ado_root(&home.join("ado")),
            _ => Self::default(),
        }
    }

    /// Defaults derived from the process environment, isolated from Stata's `~/ado/plus/` so
    /// unsandboxed `ssc install` (including native-companion stubs) never overwrites or pollutes
    /// a dual-installed Stata user's `~/ado/plus/stata.trk`:
    ///
    /// 1. `RUSTATA_ADO_HOME` if set and non-empty (`<RUSTATA_ADO_HOME>/{personal,plus}`);
    /// 2. `$XDG_DATA_HOME/rustata/ado` if `XDG_DATA_HOME` is set and non-empty;
    /// 3. `$HOME/.rustata/ado` if `HOME` is set and non-empty, else `%USERPROFILE%\.rustata\ado`
    ///    (Windows, where `HOME` is normally unset).
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_env_with(|var| std::env::var_os(var))
    }

    /// Testable form of [`Self::from_env`] accepting an environment lookup closure.
    #[must_use]
    pub fn from_env_with(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Self {
        if let Some(root) = get(RUSTATA_ADO_HOME_ENV).filter(|v| !v.is_empty()) {
            return Self::from_ado_root(&PathBuf::from(root));
        }
        if let Some(xdg) = get("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Self::from_ado_root(&PathBuf::from(xdg).join("rustata").join("ado"));
        }
        if let Some(home) = ["HOME", "USERPROFILE"]
            .into_iter()
            .find_map(|var| get(var).filter(|v| !v.is_empty()))
        {
            return Self::from_ado_root(&PathBuf::from(home).join(".rustata").join("ado"));
        }
        Self::default()
    }
}

/// Restricted execution policy used by the differential harness: nested `do` / `run` /
/// `include` sources and disk `.ado` autoloads may only execute ADMITTED files beneath `root`,
/// read without following symlinks and verified against their admitted SHA-256 at execution
/// time (a file rewritten after staging is refused).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestrictedExecutionPolicy {
    root: PathBuf,
    admitted: BTreeMap<String, String>,
}

impl RestrictedExecutionPolicy {
    /// Policy confining execution to `admitted` (root-relative `/`-separated path -> lowercase
    /// SHA-256) beneath `root`.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>, admitted: BTreeMap<String, String>) -> Self {
        let admitted = admitted
            .into_iter()
            .map(|(path, sha)| (path, sha.trim().to_ascii_lowercase()))
            .collect();
        Self {
            root: root.into(),
            admitted,
        }
    }

    /// Confinement root (the staged working directory).
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Admitted sources (root-relative path -> SHA-256).
    #[must_use]
    pub fn admitted(&self) -> &BTreeMap<String, String> {
        &self.admitted
    }

    /// Read `path` as an admitted source: it must lie beneath the root, be admitted, contain no
    /// symlink component, and hash to its admitted SHA-256.
    pub fn read_admitted(&self, path: &Path) -> Result<Vec<u8>, String> {
        use crate::runtime::ado_loader::safe_open;
        // A `..` after a non-stable component is resolved VERBATIM first: the directory part
        // must walk (`O_NOFOLLOW`, component by component) from the confined root, so
        // `missing/../x.do` is refused when `missing` is absent or a symlink — the lexical
        // normalisation below then names exactly the directory the OS would resolve.
        if safe_open::needs_verbatim_walk(path) {
            let dir = path
                .file_name()
                .and_then(|_| path.parent())
                .ok_or_else(|| {
                    format!("restricted execution: invalid file name {}", path.display())
                })?;
            safe_open::open_dir_verbatim(&self.root, dir, true, &|_| Ok(())).map_err(|err| {
                format!(
                    "restricted execution: {} does not resolve verbatim beneath the confined working directory: {err}",
                    path.display()
                )
            })?;
        }
        let rel = safe_open::relative_beneath(&self.root, path).ok_or_else(|| {
            format!(
                "restricted execution: {} is outside the confined working directory",
                path.display()
            )
        })?;
        let key = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let Some(expected) = self.admitted.get(&key) else {
            return Err(format!(
                "restricted execution: {key} is not an admitted source (only staged `.do` inputs and SHA-256-pinned sources may execute)"
            ));
        };
        let bytes = safe_open::read_beneath(&self.root, &rel)
            .map_err(|err| format!("restricted execution: cannot read {key}: {err}"))?;
        let actual = crate::runtime::ado_loader::source_sha256_hex(&bytes);
        if &actual != expected {
            return Err(format!(
                "restricted execution: {key} hashes to {actual}, not its admitted sha256 {expected}"
            ));
        }
        Ok(bytes)
    }
}

/// Stata return code reported when `shell` / `!` subprocess execution is refused by session
/// policy (or unavailable on `wasm32`).
pub const SHELL_DENIED_RC: i32 = WORKSPACE_DENIED_RC;

/// Prefix of every shell-policy denial diagnostic, so callers and tests can tell a policy
/// refusal apart from an ordinary `r(603)` I/O error.
pub const SHELL_DENIED_PREFIX: &str = "shell policy violation:";

/// Policy controlling OS subprocess execution via `shell` / `sh` / `!` / `xshell` / `!!`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellPolicy {
    /// Default: allowed in unrestricted local CLI/native sessions; hard-disabled in confined
    /// (`WorkspaceRootPolicy::Confined`), restricted (`RestrictedExecutionPolicy`),
    /// virtual-filesystem (`MemoryFs`), and `wasm32` sessions.
    #[default]
    Default,
    /// Explicitly allow OS shell subprocesses (still refused on `wasm32`, under
    /// `RestrictedExecutionPolicy`, and in `MemoryFs` sessions).
    Allowed,
    /// Explicitly deny all `shell` / `!` subprocess execution.
    Denied,
}

/// Stata return code reported when live network package fetches are refused by session policy,
/// `--offline` / `RUSTATA_OFFLINE`, or unavailability on `wasm32`.
pub const NETWORK_DENIED_RC: i32 = 631;

/// Prefix of every network-policy denial diagnostic, so callers and tests can tell a policy
/// refusal apart from an ordinary remote transport error.
pub const NETWORK_DENIED_PREFIX: &str = "network policy violation:";

/// Environment variable that forces offline mode (`1` / `true` / `yes` / `on`).
pub const OFFLINE_ENV: &str = "RUSTATA_OFFLINE";

/// Policy controlling live network package fetches (`ssc` / `net` over HTTPS).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    /// Default: live HTTPS package fetches are allowed in unrestricted native CLI sessions
    /// (unless `RUSTATA_OFFLINE` is set); hard-disabled in confined
    /// (`WorkspaceRootPolicy::Confined`), restricted (`RestrictedExecutionPolicy`),
    /// virtual-filesystem (`MemoryFs`), and `wasm32` sessions.
    #[default]
    Default,
    /// Explicitly allow live HTTPS package fetches even in confined (`serve` / desktop) sessions.
    /// Still refused when `RUSTATA_OFFLINE` is set, under `RestrictedExecutionPolicy`, in
    /// `MemoryFs` sessions, and on `wasm32`.
    Allowed,
    /// Explicitly disable all live network package fetches (`--offline`).
    Offline,
}

/// Whether `RUSTATA_OFFLINE` is enabled in the process environment.
#[must_use]
pub fn env_offline_enabled() -> bool {
    std::env::var(OFFLINE_ENV).ok().is_some_and(|raw| {
        let trimmed = raw.trim();
        !trimmed.is_empty()
            && !matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
    })
}

/// Policy controlling dispatch priority between native Rust community fast paths (`reghdfe`,
/// `ivreg2`, `ivreghdfe`, `ppmlhdfe`, `estout`/`esttab`/`eststo`/`estadd`/`estpost`, `outreg2`,
/// `outreg`, `xtivreg2`, `condivreg`, `avar`, `binscatter`, `rdrobust`/`rdbwselect`/`rdplot`,
/// `coefplot`, `grc1leg`, `gtools`, and native SSC helpers) and disk `.ado` files on `adopath`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommunityDispatchPolicy {
    /// Default Stata-faithful precedence: honor project-local / explicitly prepended `adopath`
    /// `.ado` files (entries ahead of `PLUS`, including `adopath ++`, `.`, and `PERSONAL`,
    /// excluding Rustata's own companion stubs) ahead of native community fast paths, while
    /// standard `PLUS` / `OLDPLACE` packages continue to use fast native implementations.
    ///
    /// Narrowly scoped exception (`is_native_replacement_only_in_auto`): packages whose upstream
    /// `.ado` implementations require host-incompatible internals (`outreg2`/`outreg`/`frmttable`,
    /// `coefplot`/`grc1leg`/`spmap`, `estout`/`esttab`/`eststo`/`estadd`/`estpost` pending
    /// elementwise Mata `substr()`, `condivreg`, `avar`, `cem`) stay on their native Rustata
    /// implementations in `Auto` and emit a one-time diagnostic note whenever a project-local
    /// `.ado` is shadowed. Use `PreferAdo` (`--prefer-ado`) or an in-memory `program define` to
    /// override them.
    #[default]
    Auto,
    /// Prefer any non-stub disk `.ado` file anywhere on `adopath` (including `PLUS` and
    /// `OLDPLACE`) over native community fast paths (`--prefer-ado`, `set rustata_prefer_ado on`,
    /// `set rustata_native_community off`).
    PreferAdo,
    /// Force native Rust community fast paths even when a project-local `.ado` exists on
    /// `adopath` (`--prefer-native`, `set rustata_native_community on`), emitting a diagnostic
    /// warning naming the shadowed local file.
    PreferNative,
}

/// Provenance of a program autoloaded from a disk `.ado` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdoProvenance {
    /// Absolute path of the `.ado` file.
    pub path: PathBuf,
    /// Lowercase hex SHA-256 of the file bytes.
    pub sha256: String,
    /// `true` when loaded from an `adopath` entry ahead of `PLUS` (`adopath ++`, `.`, `PERSONAL`).
    pub project_local: bool,
}

impl AdoProvenance {
    /// Key identifying the defining file (shared by its private subprograms).
    #[must_use]
    pub fn file_key(&self) -> String {
        self.path.display().to_string()
    }
}

/// Per-call-frame resources (one per local macro frame: top level, `do`/`run` file, program).
///
/// Released by [`StataSession::pop_local_frame`]: a preserved dataset is restored, tempvars are
/// dropped, tempname scalars/matrices/file handles are removed, tempfiles are deleted, and the
/// temp-name counters are reset to their values at frame entry (Stata allocates temporary names
/// stack-wise, so a caller reuses `__000001` after a callee that allocated it returns).
#[derive(Debug, Clone, Default)]
struct FrameResources {
    /// What it preserved, by the name of the data frame that was the current one.
    preserved: BTreeMap<String, Preserved>,
    /// The snapshot of the current data frame is the working dataset again: its
    /// [`Preserved::tempvars`] (see [`StataSession::restore_at_program_end`]).
    came_back: Option<Vec<String>>,
    tempvars: Vec<String>,
    tempnames: Vec<String>,
    tempfiles: TempFiles,
    temp_counter_base: u64,
    tempfile_counter_base: u64,
    /// When the frame began, for [`StataDataset::made_temporary_since`].
    began: u64,
}

impl FrameResources {
    /// The snapshots of `preserve`.
    fn preserved_data(&self) -> impl Iterator<Item = &StataDataset> {
        let preserved = self.preserved.values();
        preserved.filter_map(|preserved| preserved.data.as_deref())
    }
}

/// The variables of `data` named by `temps`, or also those whose names start with one of them if
/// `prefixed` (see [`StataSession::release_frame_resources`]).
fn temporary_variables(data: &StataDataset, temps: &[&String], prefixed: bool) -> Vec<String> {
    if !prefixed {
        // `temps` may have a name twice.
        let mut found: Vec<String> = Vec::with_capacity(temps.len());
        for temp in temps {
            if data.variable_index(temp.as_str()).is_some() && !found.contains(temp) {
                found.push((*temp).clone());
            }
        }
        return found;
    }
    // Few names begin as every temporary name does, and wide data have many others.
    let variables = data.variables().iter().map(|var| var.name.as_str());
    let alike: Vec<&str> = variables
        .filter(|name| name.starts_with(TEMPORARY_NAME))
        .collect();
    if alike.is_empty() {
        return Vec::new();
    }
    // Sorted, and without the names that start with another one: then the last of them that is not
    // above a name is the only one that the name can start with.
    let mut sorted: Vec<&str> = temps.iter().map(|temp| temp.as_str()).collect();
    sorted.sort_unstable();
    sorted.dedup_by(|name, before| name.starts_with(*before));
    let is_temporary = |name: &&str| {
        let after = sorted.partition_point(|temp| temp <= name);
        after > 0 && name.starts_with(sorted[after - 1])
    };
    let found = alike.into_iter().filter(is_temporary);
    found.map(str::to_string).collect()
}

impl FrameResources {
    /// Whether the frame has nothing to give back: no temporary name, and no data preserved.
    fn is_untouched(&self) -> bool {
        self.preserved.is_empty()
            && self.came_back.is_none()
            && self.tempvars.is_empty()
            && self.tempnames.is_empty()
            && self.tempfiles.paths.is_empty()
    }
}

/// The `tempfile` paths of a frame, in the order in which they were allocated.
#[derive(Debug, Clone, Default)]
struct TempFiles {
    paths: Vec<PathBuf>,
    /// The paths again, up to the last search. Every opening of a file in a confined session
    /// looks for its path, and there can be thousands. Other sessions never look.
    known: RefCell<HashSet<PathBuf>>,
}

impl TempFiles {
    fn push(&mut self, path: PathBuf) {
        self.paths.push(path);
    }

    fn contains(&self, path: &Path) -> bool {
        let mut known = self.known.borrow_mut();
        let new = known.len()..;
        known.extend(self.paths[new].iter().cloned());
        known.contains(path)
    }

    fn iter(&self) -> std::slice::Iter<'_, PathBuf> {
        self.paths.iter()
    }
}

/// Whether somebody has searched does not count.
impl PartialEq for TempFiles {
    fn eq(&self, other: &Self) -> bool {
        self.paths == other.paths
    }
}

impl FromIterator<PathBuf> for TempFiles {
    fn from_iter<T: IntoIterator<Item = PathBuf>>(paths: T) -> Self {
        let mut files = Self::default();
        paths.into_iter().for_each(|path| files.push(path));
        files
    }
}

/// How the names of `tempvar` and `tempname` begin.
const TEMPORARY_NAME: &str = "__";

/// `value` as `width` upper-case base-36 digits (zero-padded; more digits when it overflows).
fn base36_digits(mut value: u64, width: usize) -> String {
    const DIGITS: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut out = Vec::new();
    while value > 0 || out.len() < width {
        out.push(DIGITS[(value % 36) as usize]);
        value /= 36;
    }
    out.reverse();
    String::from_utf8(out).expect("base-36 digits are ASCII")
}

/// Remove the scalars or the matrices in `map` whose names start with one of `temps`.
fn forget_temporary<T>(
    map: &mut BTreeMap<String, T>,
    births: &mut HashMap<String, u64>,
    temps: &[&String],
) {
    // To read this many names takes less time than to look for each of `temps`.
    const FEW: usize = 32;
    if map.len() <= FEW {
        map.retain(|name, _| {
            let temporary = temps.iter().any(|temp| name.starts_with(temp.as_str()));
            if temporary {
                births.remove(name);
            }
            !temporary
        });
        return;
    }
    for temp in temps {
        // They stand side by side, so no other name is read.
        let temporary: Vec<String> = map
            .range::<str, _>((Bound::Included(temp.as_str()), Bound::Unbounded))
            .map(|(name, _)| name)
            .take_while(|name| name.starts_with(temp.as_str()))
            .cloned()
            .collect();
        for name in temporary {
            births.remove(&name);
            map.remove(&name);
        }
    }
}

/// What `preserve` saved of a data frame.
#[derive(Debug, Clone)]
struct Preserved {
    /// A full dataset snapshot. `None` for `preserve, changed`, which saves only the "changed since
    /// last save" flag: restoring leaves the data.
    data: Option<Box<StataDataset>>,
    /// The tempvars that the program had allocated by then (the snapshot may hold them).
    tempvars: Vec<String>,
}

/// Fits the `e(sample)` marker of a snapshot that comes back to the estimation results of now, see
/// [`StataSession::restore_preserved_snapshot`].
fn fit_sample(data: &mut StataDataset, has_results: bool) {
    if !has_results {
        if data.active_sample().is_some() {
            let _ = data.set_active_sample(None);
        }
    } else if data.active_sample().is_none() {
        let n_obs = data.n_obs();
        let _ = data.set_active_sample(Some(vec![false; n_obs]));
    }
}

/// Monotonic dataset revision counters (see [`StataSession::dataset_revision`] and
/// [`StataSession::structural_revision`]).
///
/// Every `StataDataset` mutator renews the dataset's [`DatasetEpochs`]; the counters fold those
/// tokens in lazily, on the next read, so the `&self` accessors stay cheap and every mutation
/// path is covered (dataset methods through `dataset_mut()`, wholesale assignment through
/// `dataset_mut()`, `set_dataset()`, `restore`, frame exit). Replacing the dataset counts as a
/// structural change explicitly, so the counters never reset.
#[derive(Debug, Clone)]
struct RevisionCounters {
    dataset: Cell<u64>,
    structural: Cell<u64>,
    /// Dataset epochs most recently folded into the counters.
    observed: Cell<DatasetEpochs>,
}

impl RevisionCounters {
    fn new(observed: DatasetEpochs) -> Self {
        Self {
            dataset: Cell::new(0),
            structural: Cell::new(0),
            observed: Cell::new(observed),
        }
    }

    /// Fold the current dataset epochs into the counters: a new structure epoch bumps both
    /// counters, a new data epoch alone bumps only the dataset revision.
    fn fold(&self, current: DatasetEpochs) {
        let observed = self.observed.get();
        if current == observed {
            return;
        }
        if current.structure() == observed.structure() {
            self.bump_dataset();
        } else {
            self.bump_structural();
        }
        self.observed.set(current);
    }

    fn bump_dataset(&self) {
        self.dataset.set(self.dataset.get() + 1);
    }

    fn bump_structural(&self) {
        self.bump_dataset();
        self.structural.set(self.structural.get() + 1);
    }
}

fn new_incarnation_id(session_id: &str) -> String {
    let seq = NEXT_INCARNATION.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    incarnation_id(session_id, seq, nanos)
}

/// With random bits: the counter starts again in every worker of a browser, whose clock may stand
/// still for 0.1 s, and the names of the parts of a checkpoint begin with this.
fn incarnation_id(session_id: &str, seq: u64, nanos: u128) -> String {
    #[cfg(target_arch = "wasm32")]
    let random = getrandom::u64().unwrap_or_default();
    #[cfg(not(target_arch = "wasm32"))]
    let random = RandomState::new().build_hasher().finish();
    format!("{session_id}-inc-{seq}-{nanos}-{random:016x}")
}

/// Programs by their lowercase names.
type Programs = BTreeMap<String, Arc<StoredProgram>>;

/// The text of a `version` command with its number.
#[derive(Debug, Clone)]
pub(crate) struct Version {
    text: MacroText,
    number: f64,
}

impl Version {
    fn new(text: impl Into<MacroText>) -> Self {
        let text = text.into();
        let head = text.as_str().split(',').next().unwrap_or_default();
        let number = head.split_whitespace().next().unwrap_or_default();
        let number = number.parse().unwrap_or(19.5);
        Self { text, number }
    }
}

// The number follows from the text.
impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

/// Execution-time snapshot of the most recently displayed coefficient, margins, or
/// `estimates table` output, consumed exclusively by `putdocx table = etable`.
///
/// Cleared automatically whenever any command mutates `r()` through
/// [`StataSession::r_returns_mut`] or finishes an `rclass` program, without changing any
/// `r()` scalar, macro, or matrix visible to Stata commands.
#[derive(Debug, Clone)]
pub(crate) enum DisplayedEtable {
    Estimation {
        cmd: String,
        level: f64,
        eform: bool,
        eform_title: Option<String>,
        vsquish: bool,
        beta: bool,
        shown: bool,
        replayed_est: Option<Box<EstimationResult>>,
    },
    Margins {
        level: f64,
        shown: bool,
        pwcompare: bool,
    },
    EstimatesTable {
        rows: Vec<Vec<String>>,
        shown: bool,
    },
}

/// Serializable representation of what the top-level frame preserved of one data frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreservedCheckpoint {
    /// `None` for `preserve, changed`.
    pub data: Option<DatasetCheckpoint>,
    pub tempvars: Vec<String>,
}

/// Serializable snapshot of committed session state (top-level locals, working directory, globals,
/// scalars, matrices, `r()`/`e()`/`s()`, active estimation, stored estimates, plots, and
/// revisions) used by single-threaded Browser WASM workers to recover committed state across
/// live Cancel restarts. The datasets (current, other frames, top-level `preserve`) and large
/// results are only named here; [`StataSession::export_checkpoint_part`] returns their contents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionCheckpoint {
    pub working_directory: String,
    pub dataset: DatasetCheckpoint,
    pub current_frame: String,
    pub other_frames: BTreeMap<String, DatasetCheckpoint>,
    /// By the name of the data frame.
    #[serde(default)]
    pub preserved: BTreeMap<String, PreservedCheckpoint>,
    #[serde(default)]
    pub top_tempvars: Vec<String>,
    #[serde(default)]
    pub top_tempnames: Vec<String>,
    #[serde(default)]
    pub top_tempfiles: Vec<String>,
    #[serde(default)]
    pub top_temp_counter_base: u64,
    #[serde(default)]
    pub top_tempfile_counter_base: u64,
    #[serde(default)]
    pub temp_counter: u64,
    #[serde(default)]
    pub tempfile_counter: u64,
    #[serde(default)]
    pub top_locals: BTreeMap<String, String>,
    pub dataset_revision: u64,
    pub structural_revision: u64,
    pub estimation_generation: u64,
    pub last_rc: i32,
    pub varabbrev: bool,
    pub globals: BTreeMap<String, String>,
    pub scalars: BTreeMap<String, StataScalar>,
    pub matrices: BTreeMap<String, StataMatrix>,
    pub r_returns: ReturnStore,
    pub e_returns: ReturnStore,
    pub s_returns: ReturnStore,
    pub active_estimation: Option<EstimationResult>,
    pub stored_estimates: BTreeMap<String, StoredEstimateSlot>,
    pub stored_estimate_order: Vec<String>,
    #[serde(default)]
    pub stored_estimate_slots: Vec<Option<String>>,
    pub plots: Vec<PlotSpec>,
    #[serde(default)]
    pub displayed_plot: Option<PlotSpec>,
    #[serde(default)]
    pub current_plot_name: Option<String>,
    #[serde(default)]
    pub plot_counter: u64,
    #[serde(default)]
    pub community_dispatch_policy: CommunityDispatchPolicy,
    /// What the fields above go without.
    #[serde(default, skip_serializing_if = "LargeValues::is_empty")]
    pub large: LargeValues,
}

impl SessionCheckpoint {
    /// Names of the parts it refers to, each once: the datasets and large results. A name always
    /// stands for the same contents.
    #[must_use]
    pub fn parts(&self) -> BTreeSet<String> {
        let preserved = self.preserved.values();
        let preserved = preserved.filter_map(|preserved| preserved.data.as_ref());
        let datasets = std::iter::once(&self.dataset)
            .chain(self.other_frames.values())
            .chain(preserved);
        let parts = datasets.flat_map(DatasetCheckpoint::parts);
        parts.chain(self.large.parts()).cloned().collect()
    }
}

/// The three kinds of names that `: all` lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Named {
    Global,
    Scalar,
    Matrix,
}

/// When each global and matrix was last set, and when each scalar was made or changed its size. A
/// name is a scalar or a matrix in Stata, whichever is newer.
#[derive(Debug, Clone, Default)]
struct Births {
    count: u64,
    of: [HashMap<String, u64>; 3],
}

impl Births {
    fn add(&mut self, kind: Named, name: &str) {
        self.count += 1;
        let births = &mut self.of[kind as usize];
        if let Some(birth) = births.get_mut(name) {
            *birth = self.count;
            return;
        }
        births.insert(name.to_string(), self.count);
        match kind {
            Named::Global => None,
            Named::Scalar => self.of[Named::Matrix as usize].remove(name),
            Named::Matrix => self.of[Named::Scalar as usize].remove(name),
        };
    }

    fn remove(&mut self, kind: Named, name: &str) {
        self.of[kind as usize].remove(name);
    }

    /// As in `base` for this scalar or matrix.
    fn put_back(&mut self, base: &Self, name: &str) {
        for kind in [Named::Scalar as usize, Named::Matrix as usize] {
            match base.of[kind].get(name) {
                Some(birth) => _ = self.of[kind].insert(name.to_string(), *birth),
                None => _ = self.of[kind].remove(name),
            }
        }
    }
}

/// See [`StataSession::before_run`].
pub(crate) struct BeforeRun {
    random: crate::runtime::rng::StataRng,
    sort: SortStream,
    last_match: Vec<Option<String>>,
}

/// Public, standalone Stata execution session.
///
/// Directly owns all live process-scoped Stata state (dataset handle, local macro frame stack,
/// global macros, scalars, matrices, `r()`/`e()`/`s()` return stores, `e(sample)`, stored
/// estimates, `_rc`, user-defined programs, sort state, output buffer, working directory, and
/// command transcript). Does not depend on any YAML catalog, `support_root`, or Python delegate.
///
/// Persisting or reloading transcripts via [`transcript`] restores command history only; live
/// dataset, macro, scalar, matrix, and estimation state remain strictly process-scoped.
#[derive(Debug, Clone)]
pub struct StataSession {
    session_id: String,
    incarnation_id: String,
    working_directory: PathBuf,
    dataset: StataDataset,
    /// Name of the active Stata 16+ data frame (starts as `"default"`).
    current_frame: String,
    /// Non-active Stata 16+ data frames keyed by name; switching frames swaps with `self.dataset` in O(1).
    other_frames: Fixed<BTreeMap<String, StataDataset>>,
    /// Save timestamps recorded for `.dta` files written by this session (since on-disk `.dta`
    /// headers keep an empty `<timestamp>` for deterministic artifacts), used as a fallback by
    /// `use` when the `.dta` header itself has an empty `<timestamp>`.
    saved_dta_filedates: Fixed<BTreeMap<PathBuf, String>>,
    /// The columns of `.dta` files that need not be decoded again.
    kept_files: kept_files::KeptFiles,
    /// The fixed effects of the last `reghdfe`, for the next one.
    pub(crate) known_design: crate::estimation::reghdfe::known::KnownDesign,
    /// What earlier fits have left, for when they come again.
    kept_fits: kept_fits::KeptFits,
    /// Named Stata 17+ `collect` / `table` rendered grids keyed by case-sensitive collection name.
    collected_tables: Fixed<BTreeMap<String, CollectedTable>>,
    /// Active collection name for `collect style` / `collect export`.
    current_collection: Fixed<Option<String>>,
    local_frames: Noted<LocalFrames>,
    program_class_stack: Vec<ProgramClass>,
    globals: BTreeMap<String, String>,
    /// See [`StataSession::long_macro_writes`].
    long_macro_writes: u64,
    scalars: BTreeMap<String, StataScalar>,
    matrices: BTreeMap<String, StataMatrix>,
    births: Births,
    r_returns: ReturnStore,
    displayed_etable: Option<DisplayedEtable>,
    r_returns_etable_grace: u8,
    e_returns: ReturnStore,
    s_returns: ReturnStore,
    active_estimation: Option<EstimationResult>,
    /// Whether the command that runs is one that its `vce(bootstrap)` repeats.
    pub(crate) in_vce_bootstrap: bool,
    /// The running `regress` or `areg` command: its table is shown before `e(cmdline)` is stored.
    pub(crate) typed_fit: String,
    /// Whether an estimation command runs for a group of `by`.
    pub(crate) in_by_group: bool,
    /// Whether a built-in command runs for a group of `by` after the first.
    pub(crate) in_later_by_group: bool,
    stored_estimates: Fixed<BTreeMap<String, StoredEstimateSlot>>,
    stored_estimate_order: Fixed<Vec<String>>,
    /// Stata's first-free-slot table for stored estimates (black-box verified: dropping or
    /// unholding a middle slot lets the next store reuse that slot position).
    stored_estimate_slots: Fixed<Vec<Option<String>>>,
    last_rc: i32,
    programs: Fixed<Numbered<Programs>>,
    output_buffer: Kept<smcl::Printed>,
    /// What `display` left for the next call: SMCL or as-is mode, an open paragraph.
    smcl: smcl::SmclState,
    output_enabled: bool,
    version: Version,
    /// Caller/user Stata version (`c(userversion)`), updated only at top-level (outside programs
    /// and loops) or with `, user`.
    user_version: Version,
    /// `_caller()`: `c(version)` where the running program or do-file was called.
    caller_version: f64,
    /// Whether a command runs that reads dates by its own version, not by `version`.
    own_dates: bool,
    default_numeric_type: StataStorageType,
    /// `set varabbrev on|off` (`c(varabbrev)`): whether varlists accept unique abbreviations.
    varabbrev: bool,
    /// `set matsize #` (`query memory` / `c(matsize)`); Stata's default is 400.
    matsize: u32,
    transcript: Kept<Vec<TranscriptEntry>>,
    /// Structured trace of disk `.ado` programs and Mata functions executed by this session.
    execution_trace: Kept<Vec<ExecutionTraceEntry>>,
    /// Capture groups `0..=9` recorded by the most recent `regexm()`-family match.
    ///
    /// Interior mutability lets expression evaluation (which borrows the session immutably)
    /// record captures that a later `regexs(n)` call in the same or a following expression reads.
    last_regex_captures: Noted<RefCell<Vec<Option<String>>>>,
    /// `mt64` random-number generator (`set seed`, `runiform()`, `rnormal()`); interior
    /// mutability lets expression evaluation draw variates through an immutable session borrow.
    rng: RefCell<crate::runtime::rng::StataRng>,
    /// The random numbers that `sort` shuffles rows with (`set sortseed`).
    sort_stream: Noted<Cell<SortStream>>,
    /// Notes on what a program reads and leaves, while it runs beside others.
    watch: Option<Box<watch::Watch>>,
    /// How many more searches of `ml` count, see [`Self::limit_searches`].
    searches_left: Cell<Option<usize>>,
    /// Open `log using` files (several with `name()`).
    log_files: Kept<Vec<OpenLog>>,
    /// `by` group restriction for masked per-group execution (estimation commands under `by`).
    row_restriction: Option<RowRestriction>,
    /// When `true` (inside a `by:` masked estimation loop whose command does not read `e(sample)`
    /// mid-loop), defer materializing the full-length `e(sample)` boolean mask until loop exit.
    defer_esample: bool,
    /// Kept original row indices for the most recent deferred estimation sample.
    deferred_esample_rows: Option<Vec<usize>>,
    /// Nesting depth of active `run_by_recall` loops; enables `O(|group|)` zero-backed byte-marker
    /// buffer recycling for `marksample` tempvars.
    by_recall_depth: usize,
    /// Pool of guaranteed all-zero `PackedByte` column buffers recycled across `byable(recall)`
    /// groups so `marksample` avoids `O(G × N)` allocation/zero-fill/page-fault churn.
    zero_byte_marker_pool: Vec<Vec<crate::dataset::PackedByte>>,
    /// Active `by`/`bysort` group context for group-relative `_n`, `_N`, and `var[exp]`.
    by_group_context: Option<ByGroupContext>,
    /// Resources owned by each local macro frame (aligned with `local_frames`).
    frame_resources: Noted<Vec<FrameResources>>,
    /// Next `tempvar`/`tempname` number (`__000000`, `__000001`, ...).
    temp_counter: u64,
    /// Number of the last allocated `tempfile` (`St<pid>_<tag>.000001`, ...).
    tempfile_counter: u64,
    /// Open `file` handles keyed by handle name.
    file_handles: Fixed<BTreeMap<String, FileHandle>>,
    /// The file that each `file` handle open for writing writes to (keyed like `file_handles`).
    written_files: Kept<BTreeMap<String, Arc<WriteFile>>>,
    /// A confined session's private `tempfile` directory (created on first use).
    private_temp_dir: Fixed<Option<Arc<PrivateTempDir>>>,
    /// Set after the most recently evaluated `if` took its true branch: the next `else` is
    /// skipped. Session-global, matching Stata (an `if` in a caller governs a callee's `else`).
    else_skip: bool,
    /// Pending `return` results of each executing program (aligned with `program_class_stack`;
    /// `Some` for `rclass` programs). Posted to `r()` when the program exits.
    pending_r_returns: Noted<Vec<Option<ReturnStore>>>,
    /// Disk `.ado` search path (`adopath`).
    ado_path: Fixed<Vec<AdoPathEntry>>,
    /// Resolved `PERSONAL`/`PLUS`/`OLDPLACE` directories.
    ado_sysdirs: Fixed<AdoSysdirs>,
    /// Optional user-configured non-StataCorp `SITE` ado directory (set via `sysdir set SITE`).
    site_ado_dir: Fixed<Option<PathBuf>>,
    /// Dispatch priority between native community fast paths and disk `.ado` files.
    community_dispatch_policy: Fixed<CommunityDispatchPolicy>,
    /// `(command_lower, shadowed_local_path)` pairs already warned about under `PreferNative`.
    shadowed_local_ado_warnings: Fixed<BTreeSet<(String, PathBuf)>>,
    /// Provenance of each autoloaded (main) program, keyed by lowercase program name.
    ado_programs: Fixed<Numbered<BTreeMap<String, AdoProvenance>>>,
    /// Which of them stand in `execution_trace` with the file they come from now.
    ado_traced: Fixed<Numbered<BTreeSet<String>>>,
    /// Private subprograms of each loaded `.ado` file (file key -> lowercase name -> program).
    ado_private: Fixed<Numbered<BTreeMap<String, Programs>>>,
    /// `.ado` file context of each executing program (aligned with program calls; `Some` for a
    /// program defined in a disk `.ado` file), used to resolve private subprograms.
    ado_context: Vec<Option<Arc<str>>>,
    /// Constraints of the most recent `test` (for `test ..., accumulate`), bound to the active
    /// estimation results they were built on.
    test_constraints: Option<TestConstraints>,
    /// Identity of the active estimation results: incremented whenever they are replaced or
    /// cleared (new fit, `ereturn post`, `ereturn clear`, `estimates restore`, `clear`).
    estimation_generation: u64,
    /// Restricted execution policy (differential harness confinement), if any.
    execution_policy: Fixed<Option<RestrictedExecutionPolicy>>,
    /// Monotonic `dataset_revision` / `structural_revision` counters.
    revisions: RevisionCounters,
    /// What the last `xtset` or `tsset` found in the data.
    pub(crate) panel_memory: crate::commands::panel::PanelMemory,
    /// Persistent Mata state (moved out while a Mata block runs; see
    /// [`StataSession::swap_mata_vm`]).
    mata_vm: Kept<rustata_mata::vm::MataVm>,
    /// Source-backed Mata library registry (`mata mlib`, `mata mosave`, autoload index).
    mata_libraries: Kept<crate::runtime::mata_runtime::MataLibraryState>,
    /// Timers 1-100 shared by Mata `timer_*()` and the `timer` command.
    mata_timers: Kept<crate::mata_host::MataTimers>,
    /// Cooperative cancellation flag polled at statement/loop boundaries, inside solvers, and by
    /// the Mata VM.
    cancel_token: CancelToken,
    /// Streaming receiver of visible output, if any.
    output_sink: Kept<Option<OutputSink>>,
    /// Filesystem confinement of every path a command reaches.
    workspace_policy: Fixed<WorkspaceRootPolicy>,
    /// Policy controlling OS subprocess execution via `shell` / `!`.
    shell_policy: Fixed<ShellPolicy>,
    /// Policy controlling live network package fetches (`ssc` / `net` over HTTPS).
    network_policy: Fixed<NetworkPolicy>,
    /// Where `webuse` looks for datasets.
    webuse_address: Fixed<Option<String>>,
    /// Test-only switch to ignore ambient `RUSTATA_OFFLINE` / `RUSTATA_PKG_MIRROR` env vars.
    #[cfg(test)]
    ignore_ambient_pkg_env: bool,
    /// Test-only SSC base URL override (avoids mutating process environment across parallel tests).
    #[cfg(test)]
    ssc_base_url_override: Option<String>,
    /// Test-only switch allowing loopback HTTP targets in unrestricted unit tests.
    #[cfg(test)]
    allow_loopback_http: bool,
    /// Optional in-memory virtual filesystem (used in browser WASM and sandboxed tests; `None`
    /// on native OS-backed sessions).
    memory_fs: Option<MemoryFs>,
    /// Graphs produced by graphics commands, oldest first (at most [`MAX_RETAINED_PLOTS`]).
    plots: Kept<Vec<crate::plot::PlotSpec>>,
    /// Currently displayed graph targeted by `graph export` (separate from `plots` so `nodraw`,
    /// `graph drop <name>`, and `graph rename` preserve Stata's displayed-window state).
    displayed_plot: Kept<Option<crate::plot::PlotSpec>>,
    /// Name of Stata's active/current memory graph (targeted by bare `graph display` and bare
    /// `gr_edit .`; cleared when that graph is dropped).
    current_plot_name: Fixed<Option<String>>,
    /// Number of the last allocated plot identifier.
    plot_counter: Fixed<u64>,
    /// Column summaries of the last dataset state they were asked for.
    column_summary_cache: Option<column_summary::SummaryCache>,
    /// Number of column-summary (histogram) builds; see [`StataSession::histogram_build_count`].
    histogram_build_count: u64,
    /// `.ado` language-spine state (held results, constraints, byable program frames).
    ado_spine: Fixed<crate::runtime::ado_spine::AdoSpineState>,
    pub(crate) margins_runs: crate::estimation::margins::MarginsRuns,
    /// `postfile` handles, `timer`s, `pause` and `set` options of the data-glue commands.
    data_glue: Fixed<crate::commands::data_glue::GlueState>,
    /// Active / last-posted programmable `ml` model and evaluator context.
    ml_store: Kept<crate::estimation::ml::MlSessionStore>,
    /// Active `putexcel set` target workbook/sheet state.
    putexcel_target: Kept<Option<crate::commands::excel::PutExcelTarget>>,
    /// Contents of the last Excel workbook whose worksheets could all be read.
    pub(crate) readable_workbook: Kept<Option<crate::commands::excel::WorkbookContents>>,
    /// Maximum host CPU processors available to this session (`c(processors_max)` / `c(processors_lic)`).
    processors_max: usize,
    /// Active CPU processor count (`c(processors)`, controlled by `set processors` / `--threads` / `RUSTATA_THREADS`).
    processors: usize,
}

/// Most graphs a session retains; older ones are dropped first.
pub const MAX_RETAINED_PLOTS: usize = 512;

/// Wald restrictions accumulated by `test` (rows `(R_i, r_i)` of `R b = r`).
///
/// Valid only for the estimation results identified by `generation` with coefficient stripes
/// `colnames` (`eq:name`); `test ..., accumulate` on any other results starts afresh.
#[derive(Debug, Clone, PartialEq)]
pub struct TestConstraints {
    pub generation: u64,
    pub colnames: Vec<String>,
    pub rows: Vec<(Vec<f64>, f64)>,
}

/// Name of the default (unnamed) log.
pub const UNNAMED_LOG: &str = "<unnamed>";

/// Row restriction installed for masked per-group `by:` execution.
///
/// `Range(start..end)` avoids allocating an `O(N)` `Vec<bool>` per `by` group, turning `O(G × N)`
/// many-group `by:` scans into `O(N)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowRestriction {
    Range(std::ops::Range<usize>),
    Mask(Vec<bool>),
}

impl RowRestriction {
    /// Whether this restriction is valid for a dataset of `n_obs` observations.
    #[must_use]
    pub fn is_valid_for(&self, n_obs: usize) -> bool {
        match self {
            Self::Range(r) => r.start <= r.end && r.end <= n_obs,
            Self::Mask(m) => m.len() == n_obs,
        }
    }

    #[must_use]
    pub fn contains(&self, row: usize) -> bool {
        match self {
            Self::Range(r) => r.contains(&row),
            Self::Mask(m) => m.get(row).copied().unwrap_or(false),
        }
    }
}

/// Saved active-estimation state (see [`StataSession::estimation_snapshot`]).
#[derive(Debug, Clone)]
pub struct EstimationSnapshot {
    pub(crate) e_returns: ReturnStore,
    active_estimation: Option<EstimationResult>,
    e_sample: Option<Vec<bool>>,
    deferred_esample_rows: Option<Vec<usize>>,
    generation: u64,
    test_constraints: Option<TestConstraints>,
}

/// Format an IEEE-754 double using Stata's exact `%21x` hexadecimal floating-point
/// representation (e.g. `1.0` -> `+1.0000000000000X+000`, `0.0` -> `+0.0000000000000X-3ff`).
#[must_use]
pub(crate) fn format_stata_hex21(v: f64) -> String {
    if !v.is_finite() {
        return "+1.0000000000000X+3ff".to_string();
    }
    let bits = v.to_bits();
    let sign = if (bits >> 63) != 0 { '-' } else { '+' };
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let lead = u8::from(exp_bits != 0);
    let exp = exp_bits - 1023;
    let exp_sign = if exp < 0 { '-' } else { '+' };
    format!(
        "{sign}{lead}.{frac:013x}X{exp_sign}{:03x}",
        exp.unsigned_abs()
    )
}

impl StataSession {
    #[must_use]
    pub fn new(working_directory: impl Into<PathBuf>) -> Self {
        Self::with_id("session-1", working_directory)
    }

    #[must_use]
    pub fn with_id(session_id: impl Into<String>, working_directory: impl Into<PathBuf>) -> Self {
        // Keep `faer`'s global parallelism pinned to `Par::Seq` (initialized once per process) so
        // `threads == 1` sessions and small matrix solves never contend on Rayon's global pool.
        // Large multi-threaded solves pass an explicit `Par::rayon(threads)` inside a scoped pool
        // (`crate::parallel::try_run_in_pool` / `cached_pool`).
        static FAER_GLOBAL_INIT: std::sync::Once = std::sync::Once::new();
        FAER_GLOBAL_INIT.call_once(|| {
            faer::set_global_parallelism(faer::Par::Seq);
        });
        let processors_max = crate::parallel::host_processors_max();
        let processors = crate::parallel::default_processors_from_env(processors_max);
        let session_id = session_id.into();
        let incarnation_id = new_incarnation_id(&session_id);
        let dataset = StataDataset::new();
        let revisions = RevisionCounters::new(dataset.epochs());
        Self {
            session_id,
            incarnation_id,
            working_directory: working_directory.into(),
            dataset,
            current_frame: "default".to_string(),
            other_frames: BTreeMap::new().into(),
            saved_dta_filedates: BTreeMap::new().into(),
            kept_files: kept_files::KeptFiles::default(),
            known_design: Default::default(),
            kept_fits: kept_fits::KeptFits::default(),
            collected_tables: BTreeMap::new().into(),
            current_collection: None.into(),
            local_frames: Noted::default(),
            program_class_stack: Vec::new(),
            globals: BTreeMap::new(),
            long_macro_writes: 0,
            scalars: BTreeMap::new(),
            matrices: BTreeMap::new(),
            births: Births::default(),
            r_returns: ReturnStore::default(),
            displayed_etable: None,
            r_returns_etable_grace: 0,
            e_returns: ReturnStore::default(),
            s_returns: ReturnStore::default(),
            active_estimation: None,
            in_vce_bootstrap: false,
            typed_fit: String::new(),
            in_by_group: false,
            in_later_by_group: false,
            stored_estimates: BTreeMap::new().into(),
            stored_estimate_order: Vec::new().into(),
            stored_estimate_slots: Vec::new().into(),
            last_rc: 0,
            programs: Fixed::default(),
            output_buffer: smcl::Printed::default().into(),
            smcl: smcl::SmclState::new(80),
            output_enabled: true,
            version: Version::new("19.5"),
            user_version: Version::new("19.5"),
            caller_version: 19.5,
            own_dates: false,
            default_numeric_type: StataStorageType::Float,
            varabbrev: true,
            matsize: 400,
            transcript: Vec::new().into(),
            execution_trace: Vec::new().into(),
            last_regex_captures: RefCell::new(Vec::new()).into(),
            rng: RefCell::new(crate::runtime::rng::StataRng::default()),
            sort_stream: Noted::default(),
            watch: None,
            searches_left: Cell::default(),
            log_files: Vec::new().into(),
            row_restriction: None,
            defer_esample: false,
            deferred_esample_rows: None,
            by_recall_depth: 0,
            zero_byte_marker_pool: Vec::new(),
            by_group_context: None,
            frame_resources: vec![FrameResources::default()].into(),
            temp_counter: 0,
            tempfile_counter: 0,
            file_handles: BTreeMap::new().into(),
            written_files: BTreeMap::new().into(),
            private_temp_dir: None.into(),
            else_skip: false,
            pending_r_returns: Vec::new().into(),
            ado_path: default_ado_path().into(),
            ado_sysdirs: AdoSysdirs::from_env().into(),
            site_ado_dir: None.into(),
            community_dispatch_policy: CommunityDispatchPolicy::Auto.into(),
            shadowed_local_ado_warnings: BTreeSet::new().into(),
            ado_programs: Fixed::default(),
            ado_traced: Fixed::default(),
            ado_private: Fixed::default(),
            ado_context: Vec::new(),
            test_constraints: None,
            estimation_generation: 0,
            execution_policy: None.into(),
            revisions,
            panel_memory: crate::commands::panel::PanelMemory::default(),
            mata_vm: rustata_mata::vm::MataVm::default().into(),
            mata_libraries: crate::runtime::mata_runtime::MataLibraryState::default().into(),
            mata_timers: crate::mata_host::MataTimers::default().into(),
            cancel_token: CancelToken::new(),
            output_sink: None.into(),
            workspace_policy: WorkspaceRootPolicy::Unrestricted.into(),
            shell_policy: ShellPolicy::Default.into(),
            network_policy: NetworkPolicy::Default.into(),
            webuse_address: None.into(),
            #[cfg(test)]
            ignore_ambient_pkg_env: false,
            #[cfg(test)]
            ssc_base_url_override: None,
            #[cfg(test)]
            allow_loopback_http: false,
            memory_fs: None,
            plots: Vec::new().into(),
            displayed_plot: None.into(),
            current_plot_name: None.into(),
            plot_counter: 0.into(),
            column_summary_cache: None,
            histogram_build_count: 0,
            ado_spine: crate::runtime::ado_spine::AdoSpineState::default().into(),
            margins_runs: crate::estimation::margins::MarginsRuns::default(),
            data_glue: crate::commands::data_glue::GlueState::default().into(),
            ml_store: crate::estimation::ml::MlSessionStore::default().into(),
            putexcel_target: None.into(),
            readable_workbook: None.into(),
            processors_max,
            processors,
        }
    }

    /// Create a session backed by an in-memory virtual filesystem rooted at `/workspace`.
    #[must_use]
    pub fn with_memory_fs(session_id: impl Into<String>, fs: MemoryFs) -> Self {
        let root = fs.root().to_path_buf();
        let mut session = Self::with_id(session_id, root);
        *session.ado_sysdirs = AdoSysdirs {
            personal: Some(PathBuf::from("/ado/personal")),
            plus: Some(PathBuf::from("/ado/plus")),
            oldplace: Some(PathBuf::from("/ado/oldplace")),
        };
        session.memory_fs = Some(fs);
        session
    }

    /// The attached in-memory virtual filesystem, if any (`None` on native sessions).
    #[must_use]
    pub const fn memory_fs(&self) -> Option<&MemoryFs> {
        self.memory_fs.as_ref()
    }

    /// True when this session operates on an in-memory virtual filesystem instead of the host OS.
    #[must_use]
    pub const fn is_virtual_fs(&self) -> bool {
        self.memory_fs.is_some()
    }

    /// Read all bytes from `path` (via [`MemoryFs`] when virtual, or the host OS filesystem).
    pub fn fs_read_bytes(&self, path: &Path) -> io::Result<Vec<u8>> {
        if let Some(fs) = &self.memory_fs {
            fs.read_bytes(path)
        } else {
            fs::read(path)
        }
    }

    /// Read a UTF-8 text file (via [`MemoryFs`] when virtual, or the host OS filesystem).
    pub fn fs_read_to_string(&self, path: &Path) -> io::Result<String> {
        if let Some(fs) = &self.memory_fs {
            fs.read_to_string(path)
        } else {
            fs::read_to_string(path)
        }
    }

    /// Has to be called before a file or a folder is changed: see [`crate::outside`].
    pub(crate) fn fs_may_change(&self) -> io::Result<()> {
        let refused = |error: SessionError| io::Error::other(error.to_string());
        self.refuse_watched().map_err(refused)?;
        crate::outside::may_change()
    }

    /// [`Self::fs_may_change`] for a run of Mata, whose functions call it as well.
    pub(crate) fn mata_may_change(&self) -> io::Result<()> {
        let refused = |error: SessionError| io::Error::other(error.to_string());
        self.refuse_watched().map_err(refused)?;
        crate::outside::may_change_later()
    }

    /// [`Self::fs_may_change`] for one file that is no folder.
    pub(crate) fn fs_may_change_file(&self, path: &Path) -> io::Result<()> {
        let refused = |error: SessionError| io::Error::other(error.to_string());
        self.refuse_watched().map_err(refused)?;
        crate::outside::may_change_file(path)
    }

    /// Write bytes to `path` (via [`MemoryFs`] when virtual, or the host OS filesystem).
    pub fn fs_write_bytes(
        &self,
        path: &Path,
        bytes: &[u8],
        replace: bool,
        create_parents: bool,
    ) -> io::Result<()> {
        self.fs_may_change_file(path)?;
        self.kept_files.forget(path);
        if let Some(fs) = &self.memory_fs {
            return fs.write_bytes(path, bytes, replace, create_parents);
        }
        if !replace && fs::symlink_metadata(path).is_ok() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("file {} already exists", path.display()),
            ));
        }
        if create_parents && let Some(parent) = path.parent() {
            crate::outside::create_folders(parent)?;
        }
        fs::write(path, bytes)
    }

    /// Append bytes to `path` (via [`MemoryFs`] when virtual, or the host OS filesystem).
    pub fn fs_append_bytes(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.fs_may_change_file(path)?;
        self.kept_files.forget(path);
        if let Some(fs) = &self.memory_fs {
            return fs.append_bytes(path, bytes);
        }
        use std::io::Write as _;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        f.write_all(bytes)
    }

    #[must_use]
    pub fn fs_exists(&self, path: &Path) -> bool {
        if let Some(fs) = &self.memory_fs {
            fs.exists(path)
        } else {
            path.exists()
        }
    }

    #[must_use]
    pub fn fs_is_file(&self, path: &Path) -> bool {
        if let Some(fs) = &self.memory_fs {
            fs.is_file(path)
        } else {
            path.is_file()
        }
    }

    #[must_use]
    pub fn fs_is_dir(&self, path: &Path) -> bool {
        if let Some(fs) = &self.memory_fs {
            fs.is_dir(path)
        } else {
            path.is_dir()
        }
    }

    pub fn fs_create_dir(&self, path: &Path) -> io::Result<()> {
        self.fs_may_change()?;
        if let Some(fs) = &self.memory_fs {
            fs.create_dir(path)
        } else {
            fs::create_dir(path)
        }
    }

    /// `path` is one that [`Self::authorize_path`] has returned. In a confined session, a folder on
    /// the way that has become a link since then is an error with a [`SessionError`].
    pub fn fs_create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.fs_may_change()?;
        if let Some(fs) = &self.memory_fs {
            return fs.create_dir_all(path);
        }
        if !self.workspace_policy.is_confined() {
            return fs::create_dir_all(path);
        }
        match path.ancestors().find(|folder| folder.exists()) {
            Some(folder) if !folder.is_dir() => return Err(io::ErrorKind::NotADirectory.into()),
            Some(folder) if folder == path => return Ok(()),
            _ => {}
        }
        match self.workspace_policy.open_package_dir(path, true) {
            Ok(_) => Ok(()),
            Err(ConfinedOpenError::Io { error, .. }) => Err(error),
            Err(denied) => Err(io::Error::other(confined_open_error(&denied, path))),
        }
    }

    pub fn fs_remove_file(&self, path: &Path) -> io::Result<()> {
        self.fs_may_change()?;
        self.kept_files.forget(path);
        if let Some(fs) = &self.memory_fs {
            fs.remove_file(path)
        } else {
            fs::remove_file(path)
        }
    }

    /// Write the file `path`, not canonicalised, with all that `from` gives. It gets its name when it
    /// is complete, so a program that is stopped leaves no part of it there.
    ///
    /// Black-box Stata 19.5: `copy, replace` puts a new file in the place of the old one, so that
    /// the target of a link and other names of the same file keep their content.
    /// `unzipfile, replace` writes `in_place`.
    ///
    /// An error may hold the [`SessionError`] of a refused path or of `from`.
    pub(crate) fn fs_write_from(
        &self,
        path: &Path,
        replace: bool,
        in_place: bool,
        mut from: impl io::Read,
    ) -> io::Result<()> {
        let allowed = self
            .authorize_path(path, PathAccess::Write)
            .map_err(io::Error::other)?;
        // `file.txt/` and `file.txt/.` name a folder, although `file_name` gives `file.txt`.
        let whole = path.as_os_str().as_encoded_bytes();
        let name = (path.file_name())
            .filter(|name| whole.ends_with(name.as_encoded_bytes()))
            .ok_or(io::ErrorKind::NotADirectory)?;
        if let Some(fs) = &self.memory_fs {
            let mut bytes = Vec::new();
            from.read_to_end(&mut bytes)?;
            return fs.write_bytes(&allowed, &bytes, replace, false);
        }
        self.fs_may_change_file(&allowed)?;
        let refused = |err| match err {
            ConfinedOpenError::Io { error, .. } => error,
            denied => io::Error::other(confined_open_error(&denied, path)),
        };
        let old = match fs::symlink_metadata(path) {
            Ok(old) => Some(old),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(err),
        };
        if old.is_some() {
            if !replace {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
            let open = |mode| self.open_write_confined(path, mode).map_err(refused);
            if in_place || !path.is_file() {
                let mut file = open(WriteMode::Truncate)?.file;
                return io::copy(&mut from, &mut file).map(drop);
            }
            // Whether it may be changed; its folder alone would allow the replacement.
            open(WriteMode::Append)?;
        }
        // What `name` is by now does not matter: a link is replaced and never followed.
        let folder = self.open_policy(path).open_folder_of(path, name);
        folder.map_err(refused)?.write_from(name, replace, from)
    }

    /// Read a `.dta` dataset from `path` (virtual or native).
    pub fn fs_read_dta(&self, path: &Path) -> Result<StataDataset, SessionError> {
        self.fs_read_dta_subset(path, None)
    }

    /// [`Self::fs_read_dta`], reading only what `select` chooses.
    pub(crate) fn fs_read_dta_subset(
        &self,
        path: &Path,
        select: Option<&mut dyn DtaSelector>,
    ) -> Result<StataDataset, SessionError> {
        let (source, file_date) = self.fs_open_dta(path)?;
        let mut ds = source.read(path, self.processors(), select)?;
        ds.set_file_date(file_date);
        Ok(ds)
    }

    /// Open the `.dta` file at `path` (virtual or native), with the date it was saved. Call this
    /// before the data in memory are dropped, whose columns the file may have.
    pub(crate) fn fs_open_dta(
        &self,
        path: &Path,
    ) -> Result<(DtaSource, Option<String>), SessionError> {
        let input = self.open_dta_input(path)?;
        let mut kept = self.kept_files.look_up(&input, path);
        let known_date = kept.as_ref().and_then(|kept| kept.date.clone());
        let date = known_date.unwrap_or_else(|| {
            let mut head = [0; 2048];
            extract_dta_header_timestamp(input.head(&mut head))
        });
        if let Some(kept) = &mut kept {
            kept.date = Some(date.clone());
        }
        let file_date = date.or_else(|| {
            (self.saved_dta_filedates)
                .get(&self.filedate_key(path))
                .cloned()
        });
        Ok((DtaSource { input, kept }, file_date))
    }

    fn open_dta_input(&self, path: &Path) -> Result<DtaInput, SessionError> {
        if let Some(fs) = &self.memory_fs {
            let bytes = fs.contents(path).map_err(|err| match err.kind() {
                io::ErrorKind::NotFound => {
                    SessionError::runtime(601, format!("file {} not found", path.display()))
                }
                _ => SessionError::IoError {
                    message: format!("failed to read {}: {err}", path.display()),
                    rc: 603,
                },
            })?;
            Ok(DtaInput::Bytes(bytes))
        } else {
            let file = crate::dataset::dta_io::open_dta_file(path)?;
            Ok(DtaInput::File(Arc::new(file)))
        }
    }

    /// [`Self::fs_open_dta`] for a file that was downloaded.
    pub(crate) fn open_dta_bytes(bytes: Vec<u8>) -> (DtaSource, Option<String>) {
        let file_date = extract_dta_header_timestamp(&bytes);
        let input = DtaInput::Bytes(Arc::new(bytes));
        (DtaSource { input, kept: None }, file_date)
    }

    fn filedate_key(&self, path: &Path) -> PathBuf {
        if self.memory_fs.is_some() {
            path.to_path_buf()
        } else {
            std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
        }
    }

    /// Record the `c(filedate)` timestamp for a `.dta` written by `save`/`saveold` so a
    /// subsequent `use` in the same session restores `c(filedate)` while keeping on-disk `.dta`
    /// `<timestamp>` deterministic.
    pub fn record_saved_dta_filedate(&mut self, path: &Path, date: String) {
        let key = self.filedate_key(path);
        self.saved_dta_filedates.insert(key, date);
    }

    /// Write a `.dta` dataset to `path` (virtual or native) in the default Stata 118 release.
    pub fn fs_write_dta(
        &self,
        dataset: &StataDataset,
        path: &Path,
        replace: bool,
    ) -> Result<(), SessionError> {
        self.fs_write_dta_release(
            dataset,
            path,
            replace,
            dta::stata::dta::release::Release::V118,
        )
    }

    /// Write a `.dta` dataset to `path` (virtual or native) in a specific Stata release
    /// (e.g. 114/115/117 for `saveold`, 118 for `save`).
    pub fn fs_write_dta_release(
        &self,
        dataset: &StataDataset,
        path: &Path,
        replace: bool,
        release: dta::stata::dta::release::Release,
    ) -> Result<(), SessionError> {
        self.refuse_watched()?;
        let threads = self.processors();
        let is_todays_format = release == dta::stata::dta::release::Release::V118;
        let saved = if let Some(fs) = &self.memory_fs {
            let bytes = crate::dataset::dta_io::encode_dta_release_with_threads(
                dataset, path, release, threads,
            )?;
            let bytes = Arc::new(bytes);
            fs.write_contents(path, Arc::clone(&bytes), replace, false)
                .map_err(|err| match err.kind() {
                    io::ErrorKind::AlreadyExists => SessionError::runtime(
                        602,
                        format!("file {} already exists", path.display()),
                    ),
                    _ => SessionError::IoError {
                        message: format!("failed to write {}: {err}", path.display()),
                        rc: 603,
                    },
                })?;
            is_todays_format.then_some(SavedDta::Bytes(bytes))
        } else {
            crate::dataset::dta_io::write_dta_release_with_threads(
                dataset, path, replace, release, threads,
            )?
        };
        match saved {
            Some(saved) => {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                let is_temporary = name.starts_with(&self.tempfile_prefix());
                self.kept_files.saved(dataset, path, &saved, is_temporary);
            }
            None => self.kept_files.forget(path),
        }
        Ok(())
    }

    /// Import a CSV/TSV file from a literal path (without Stata string interpolation or `cd`).
    pub fn import_delimited_path(&mut self, path: &Path, clear: bool) -> Result<(), SessionError> {
        crate::commands::io::import_delimited_path(self, path, clear)
    }

    /// Import an Excel workbook from a literal path (without Stata string interpolation or `cd`).
    pub fn import_excel_path(
        &mut self,
        path: &Path,
        firstrow: bool,
        clear: bool,
    ) -> Result<(), SessionError> {
        crate::commands::excel::import_excel_path(self, path, firstrow, clear)
    }

    /// The datasets a checkpoint covers: the current one, the other frames, and what the
    /// top-level `preserve` saved.
    fn checkpoint_datasets(&self) -> impl Iterator<Item = &StataDataset> {
        let preserved = self.frame_resources.first().into_iter();
        let preserved = preserved.flat_map(FrameResources::preserved_data);
        std::iter::once(&self.dataset)
            .chain(self.other_frames.values())
            .chain(preserved)
    }

    fn checkpoint_dataset(&self, dataset: &StataDataset) -> DatasetCheckpoint {
        DatasetCheckpoint::new(&self.incarnation_id, dataset)
    }

    /// The contents of one of the [`SessionCheckpoint::parts`] of a checkpoint exported now.
    pub fn export_checkpoint_part(&self, part: &str) -> Result<Vec<u8>, SessionError> {
        self.checkpoint_datasets()
            .find_map(|dataset| checkpoint::export_part(&self.incarnation_id, dataset, part))
            .or_else(|| LargeValues::export_part(self, part))
            .unwrap_or_else(|| {
                let message = format!("no checkpoint part {part}");
                Err(SessionError::runtime(111, message))
            })
    }

    /// Export a serializable checkpoint of all committed session state. Whoever stores it also
    /// needs the [`SessionCheckpoint::parts`] it does not hold yet, before anything else runs.
    #[must_use]
    pub fn export_checkpoint(&self) -> SessionCheckpoint {
        let top_frame = self.frame_resources.first();
        let save = |(frame, preserved): (&String, &Preserved)| {
            let data = preserved.data.as_ref();
            let checkpoint = PreservedCheckpoint {
                data: data.map(|data| self.checkpoint_dataset(data)),
                tempvars: preserved.tempvars.clone(),
            };
            (frame.clone(), checkpoint)
        };
        let preserved = top_frame.into_iter().flat_map(|f| &f.preserved);
        let preserved = preserved.map(save).collect();
        let top_tempvars = top_frame.map(|f| f.tempvars.clone()).unwrap_or_default();
        let top_tempnames = top_frame.map(|f| f.tempnames.clone()).unwrap_or_default();
        let top_tempfiles = top_frame
            .map(|f| {
                f.tempfiles
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        let top_temp_counter_base = top_frame.map(|f| f.temp_counter_base).unwrap_or(0);
        let top_tempfile_counter_base = top_frame.map(|f| f.tempfile_counter_base).unwrap_or(0);
        let top_locals = self.local_frames.outermost().clone().into_macros();
        let large = LargeValues::of(self);
        let returns = |returns: &ReturnStore, parts| {
            returns.with_matrices(checkpoint::small_matrices(&returns.matrices, parts))
        };
        let small_plot =
            |place| (!large.plots.contains_key(&place)).then(|| self.plots[place].clone());
        let small_slot = |(name, slot): (&String, &StoredEstimateSlot)| {
            let small = !large.stored_estimates.contains_key(name);
            small.then(|| (name.clone(), slot.clone()))
        };
        SessionCheckpoint {
            working_directory: self.working_directory.to_string_lossy().into_owned(),
            dataset: self.checkpoint_dataset(&self.dataset),
            current_frame: self.current_frame.clone(),
            other_frames: self
                .other_frames
                .iter()
                .map(|(name, ds)| (name.clone(), self.checkpoint_dataset(ds)))
                .collect(),
            preserved,
            top_tempvars,
            top_tempnames,
            top_tempfiles,
            top_temp_counter_base,
            top_tempfile_counter_base,
            temp_counter: self.temp_counter,
            tempfile_counter: self.tempfile_counter,
            top_locals,
            dataset_revision: self.dataset_revision(),
            structural_revision: self.structural_revision(),
            estimation_generation: self.estimation_generation,
            last_rc: self.last_rc,
            varabbrev: self.varabbrev,
            globals: self.globals.clone(),
            scalars: self.scalars.clone(),
            matrices: checkpoint::small_matrices(&self.matrices, &large.matrices),
            r_returns: returns(&self.r_returns, &large.r_matrices),
            e_returns: returns(&self.e_returns, &large.e_matrices),
            s_returns: self.s_returns.clone(),
            active_estimation: match large.active_estimation {
                Some(_) => None,
                None => self.active_estimation.clone(),
            },
            stored_estimates: self
                .stored_estimates
                .iter()
                .filter_map(small_slot)
                .collect(),
            stored_estimate_order: (*self.stored_estimate_order).clone(),
            stored_estimate_slots: (*self.stored_estimate_slots).clone(),
            plots: (0..self.plots.len()).filter_map(small_plot).collect(),
            displayed_plot: match large.displayed_plot {
                Some(_) => None,
                None => (*self.displayed_plot).clone(),
            },
            current_plot_name: (*self.current_plot_name).clone(),
            plot_counter: *self.plot_counter,
            community_dispatch_policy: *self.community_dispatch_policy,
            large,
        }
    }

    /// Restore a previously exported [`SessionCheckpoint`] into this session. `load_part` returns
    /// the bytes of a part and is asked once for each. On an error nothing has changed.
    pub fn restore_checkpoint(
        &mut self,
        mut checkpoint: SessionCheckpoint,
        mut load_part: impl FnMut(&str) -> Result<Vec<u8>, SessionError>,
    ) -> Result<(), SessionError> {
        checkpoint.load_large_values(&mut load_part)?;
        let mut datasets = checkpoint::Datasets::default();
        let mut load = |saved| datasets.load(saved, &mut load_part);
        let dataset = load(checkpoint.dataset)?;
        let other_frames = checkpoint
            .other_frames
            .into_iter()
            .map(|(name, saved)| Ok((name, load(saved)?)))
            .collect::<Result<BTreeMap<_, _>, SessionError>>()?;
        let preserved = checkpoint.preserved.into_iter();
        let preserved = preserved
            .map(|(frame, saved)| {
                let data = saved
                    .data
                    .map(|data| load(data).map(Box::new))
                    .transpose()?;
                let tempvars = saved.tempvars;
                Ok((frame, Preserved { data, tempvars }))
            })
            .collect::<Result<BTreeMap<_, _>, SessionError>>()?;
        self.current_frame = checkpoint.current_frame;
        *self.other_frames = other_frames;
        self.working_directory = PathBuf::from(checkpoint.working_directory);
        self.dataset = dataset;
        // The revision goes back below, so the cached one could come up again for other cells.
        self.column_summary_cache = None;
        self.known_design.forget();
        let epochs = self.dataset.epochs();
        self.revisions.dataset.set(checkpoint.dataset_revision);
        self.revisions
            .structural
            .set(checkpoint.structural_revision);
        self.revisions.observed.set(epochs);
        self.estimation_generation = checkpoint.estimation_generation;
        self.last_rc = checkpoint.last_rc;
        self.varabbrev = checkpoint.varabbrev;
        self.globals = checkpoint.globals;
        self.long_macro_writes += 1;
        self.scalars = checkpoint.scalars;
        self.matrices = checkpoint.matrices;
        self.births = Births::default();
        (self.globals.keys()).for_each(|name| self.births.add(Named::Global, name));
        (self.scalars.keys()).for_each(|name| self.births.add(Named::Scalar, name));
        (self.matrices.keys()).for_each(|name| self.births.add(Named::Matrix, name));
        self.r_returns = checkpoint.r_returns;
        self.clear_displayed_etable();
        self.e_returns = checkpoint.e_returns;
        self.s_returns = checkpoint.s_returns;
        self.active_estimation = checkpoint.active_estimation;
        self.estimates_changed();
        *self.stored_estimates = checkpoint.stored_estimates;
        *self.stored_estimate_order = checkpoint.stored_estimate_order;
        *self.stored_estimate_slots = if checkpoint.stored_estimate_slots.is_empty() {
            self.stored_estimate_order
                .iter()
                .cloned()
                .map(Some)
                .collect()
        } else {
            checkpoint.stored_estimate_slots
        };
        *self.plots = checkpoint.plots;
        *self.displayed_plot = checkpoint.displayed_plot;
        *self.current_plot_name = checkpoint.current_plot_name;
        *self.plot_counter = checkpoint.plot_counter;
        *self.community_dispatch_policy = checkpoint.community_dispatch_policy;
        self.shadowed_local_ado_warnings.clear();
        self.local_frames
            .set_outermost(LocalFrame::from_macros(checkpoint.top_locals));
        if self.frame_resources.is_empty() {
            self.frame_resources.push(FrameResources::default());
        }
        self.frame_resources[0].preserved = preserved;
        self.frame_resources[0].tempvars = checkpoint.top_tempvars;
        self.frame_resources[0].tempnames = checkpoint.top_tempnames;
        self.frame_resources[0].tempfiles = checkpoint
            .top_tempfiles
            .into_iter()
            .map(PathBuf::from)
            .collect();
        self.frame_resources[0].temp_counter_base = checkpoint.top_temp_counter_base;
        self.frame_resources[0].tempfile_counter_base = checkpoint.top_tempfile_counter_base;
        self.temp_counter = checkpoint.temp_counter;
        self.tempfile_counter = checkpoint.tempfile_counter;
        Ok(())
    }

    /// `.ado` language-spine state.
    #[must_use]
    pub fn ado_spine(&self) -> &crate::runtime::ado_spine::AdoSpineState {
        &self.ado_spine
    }

    pub fn ado_spine_mut(&mut self) -> &mut crate::runtime::ado_spine::AdoSpineState {
        &mut self.ado_spine
    }

    /// `set level` and the constraints. `kept_fits` compares them, so nobody is noted who asks.
    pub(crate) fn spine_settings(&self) -> crate::runtime::ado_spine::SpineSettings<'_> {
        self.ado_spine.unnoted().settings()
    }

    /// Execute a single command or inline snippet through the unified re-entrant executor.
    pub fn eval(&mut self, line: &str) -> Result<ExecutionOutcome, SessionError> {
        crate::runtime::execute_source(self, "<eval>", line, Some(TranscriptOrigin::Cli))
    }

    /// Execute a multi-line `.do` script string through the unified re-entrant executor.
    pub fn run_script(&mut self, source: &str) -> Result<ExecutionOutcome, SessionError> {
        crate::runtime::execute_source(self, "<script>", source, Some(TranscriptOrigin::DoFile))
    }

    /// Read and execute a `.do` file from disk through the unified re-entrant executor.
    ///
    /// Matches Stata do-file scoping: pushes an isolated local macro frame for the duration of
    /// the `.do` file and pops it cleanly on both success and failure.
    pub fn run_do_file(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<ExecutionOutcome, SessionError> {
        let resolved = match self.authorize_path(&self.resolve_os_path(path), PathAccess::Read) {
            Ok(resolved) => resolved,
            Err(error) => {
                self.last_rc = error.rc();
                return Err(error);
            }
        };
        let contents = crate::runtime::ado_loader::read_executable_source(self, &resolved)
            .map(|bytes| crate::byte_text::bytes_to_text(&bytes).into_owned())
            .map_err(|err| {
                let error = SessionError::IoError {
                    message: format!("file {} not found: {err}", resolved.display()),
                    rc: 601,
                };
                self.last_rc = error.rc();
                error
            })?;
        let source_name = resolved.display().to_string();
        self.push_local_frame();
        // `contents` is already kernel byte text (escaped above), so it skips the escaping
        // `execute_source` applies to caller text.
        let res = crate::runtime::execute_source_at_depth(
            self,
            &source_name,
            &contents,
            Some(TranscriptOrigin::DoFile),
            0,
            false,
        );
        self.drop_local_frame();
        res
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub fn incarnation_id(&self) -> &str {
        &self.incarnation_id
    }

    #[must_use]
    pub fn working_directory(&self) -> &Path {
        &self.working_directory
    }

    pub fn set_working_directory(&mut self, path: impl Into<PathBuf>) {
        self.working_directory = path.into();
    }

    #[must_use]
    pub fn dataset(&self) -> &StataDataset {
        self.note_read(watch::DATA);
        &self.dataset
    }

    /// Mutable dataset access. Changes made through it, including assigning a whole new
    /// dataset, are reflected in [`Self::dataset_revision`] / [`Self::structural_revision`].
    pub fn dataset_mut(&mut self) -> &mut StataDataset {
        self.note_read(watch::DATA);
        &mut self.dataset
    }

    /// Gives back the room that `append` has kept free in the columns: for a session that waits
    /// for its user, and for `compress`. This changes no data.
    pub fn release_spare_room(&mut self) {
        self.dataset.release_spare_room();
        let others = self.other_frames.values_mut();
        others.for_each(StataDataset::release_spare_room);
    }

    /// Replace the dataset (`use`, `clear`, `merge`, `append`, `collapse`, `reshape`, ...).
    /// Always a structural change.
    pub fn set_dataset(&mut self, dataset: StataDataset) {
        self.known_design.forget();
        self.replace_dataset(dataset);
    }

    /// Puts `data` in the place of the data in memory and returns these. What
    /// [`StataDataset::made_temporary_since`] tells about them stays true.
    pub(crate) fn exchange_dataset(&mut self, mut data: StataDataset) -> StataDataset {
        data.outlive(&self.dataset);
        std::mem::replace(self.dataset_mut(), data)
    }

    /// The data in memory are about to be thrown away: a file that has just been written from them
    /// may be read again.
    pub(crate) fn keep_saved_columns(&self) {
        self.kept_files.take_over(&self.dataset);
    }

    /// Lets go of the columns of the files read and saved before (`clear all`).
    pub(crate) fn forget_kept_files(&self) {
        self.kept_files.forget_all();
    }

    /// Install `dataset` and count the replacement as one structural change.
    fn replace_dataset(&mut self, mut dataset: StataDataset) {
        dataset.outlive(&self.dataset);
        self.keep_saved_columns();
        self.note_replaced(watch::DATA | watch::SHAPE);
        self.dataset = dataset;
        self.revisions.observed.set(self.dataset.epochs());
        self.revisions.bump_structural();
    }

    // -----------------------------------------------------------------------------------------
    // Stata 16+ data frames (`frame` / `frames` / `cwf` / `pwf`)
    // -----------------------------------------------------------------------------------------

    /// Name of the currently active data frame (`c(frame)`).
    #[must_use]
    pub fn current_frame_name(&self) -> &str {
        &self.current_frame
    }

    pub fn collected_table(&self) -> Option<&CollectedTable> {
        let name = self.current_collection.as_deref()?;
        self.collected_tables.get(name)
    }

    pub fn collected_table_mut(&mut self) -> Option<&mut CollectedTable> {
        let name = (*self.current_collection).clone()?;
        self.collected_tables.get_mut(&name)
    }

    pub fn collected_table_by_name(&self, name: &str) -> Option<&CollectedTable> {
        self.collected_tables.get(name)
    }

    #[must_use]
    pub fn collected_table_names(&self) -> Vec<String> {
        self.collected_tables.keys().cloned().collect()
    }

    pub fn insert_collected_table(&mut self, table: CollectedTable) {
        let name = table.name.clone();
        self.collected_tables.insert(name.clone(), table);
        *self.current_collection = Some(name);
    }

    pub fn clear_collected_tables(&mut self) {
        self.collected_tables.clear();
        *self.current_collection = None;
    }

    pub fn set_collected_table(&mut self, table: Option<CollectedTable>) {
        match table {
            Some(tbl) => self.insert_collected_table(tbl),
            None => self.clear_collected_tables(),
        }
    }

    /// Sorted list of all existing frame names (`c(frames)`).
    #[must_use]
    pub fn frame_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.other_frames.keys().cloned().collect();
        names.push(self.current_frame.clone());
        names.sort();
        names
    }

    #[must_use]
    pub fn frame_exists(&self, name: &str) -> bool {
        self.current_frame == name || self.other_frames.contains_key(name)
    }

    /// Create a new frame initialized with `ds`.
    pub fn frame_create(&mut self, name: &str, mut ds: StataDataset) -> Result<(), SessionError> {
        self.note_refused();
        if self.frame_exists(name) {
            return Err(SessionError::runtime(
                110,
                format!("frame {name} already defined"),
            ));
        }
        // Black-box Stata 19.5: `frame create` and `frame put` create a new unnamed frame
        // (unlike `frame copy`), so `save, replace` without a filename must fail with `r(198)`
        // rather than overwriting the source frame's `.dta` file.
        ds.set_source_path(None);
        ds.set_file_date(None);
        self.other_frames.insert(name.to_string(), ds);
        Ok(())
    }

    /// Switch the active frame to `name` in O(1) via `std::mem::swap`.
    pub fn frame_change(&mut self, name: &str) -> Result<(), SessionError> {
        self.note_refused();
        if self.current_frame == name {
            return Ok(());
        }
        let Some(target) = self.other_frames.remove(name) else {
            return Err(SessionError::runtime(
                111,
                format!("frame {name} not found"),
            ));
        };
        let old_name = std::mem::replace(&mut self.current_frame, name.to_string());
        let old_ds = std::mem::replace(&mut self.dataset, target);
        self.other_frames.insert(old_name, old_ds);
        self.revisions.observed.set(self.dataset.epochs());
        self.revisions.bump_structural();
        Ok(())
    }

    /// Copy frame `from` to frame `to` (overwriting `to` if `replace` is true).
    pub fn frame_copy(&mut self, from: &str, to: &str, replace: bool) -> Result<(), SessionError> {
        self.note_refused();
        if !self.frame_exists(from) {
            return Err(SessionError::runtime(
                111,
                format!("frame {from} not found"),
            ));
        }
        // Black-box Stata 19.5: no frame is copied onto itself.
        if self.frame_exists(to) && (!replace || from == to) {
            return Err(SessionError::runtime(
                110,
                format!("frame {to} already defined"),
            ));
        }
        let cloned = if from == self.current_frame {
            self.dataset.clone()
        } else {
            self.other_frames
                .get(from)
                .expect("checked frame_exists")
                .clone()
        };
        if to == self.current_frame {
            self.set_dataset(cloned);
        } else if let Some(gone) = self.other_frames.insert(to.to_string(), cloned) {
            self.dataset.outlive(&gone);
        }
        Ok(())
    }

    /// Drop a non-active frame `name`.
    pub fn frame_drop(&mut self, name: &str) -> Result<(), SessionError> {
        self.note_refused();
        if name == self.current_frame {
            return Err(SessionError::runtime(119, "cannot drop current frame"));
        }
        let Some(gone) = self.other_frames.remove(name) else {
            return Err(SessionError::runtime(
                111,
                format!("frame {name} not found"),
            ));
        };
        self.dataset.outlive(&gone);
        self.known_design.forget();
        Ok(())
    }

    /// Rename frame `old` to `new`.
    pub fn frame_rename(&mut self, old: &str, new: &str) -> Result<(), SessionError> {
        self.note_refused();
        if !self.frame_exists(old) {
            return Err(SessionError::runtime(111, format!("frame {old} not found")));
        }
        if self.frame_exists(new) {
            return Err(SessionError::runtime(
                110,
                format!("frame {new} already defined"),
            ));
        }
        if old == self.current_frame {
            self.current_frame = new.to_string();
        } else if let Some(ds) = self.other_frames.remove(old) {
            self.other_frames.insert(new.to_string(), ds);
        }
        Ok(())
    }

    /// Reset all frames back to a single empty `"default"` frame (`frames reset` / `clear frames`).
    pub fn frame_reset(&mut self) {
        self.note_refused();
        for gone in std::mem::take(&mut *self.other_frames).values() {
            self.dataset.outlive(gone);
        }
        self.current_frame = "default".to_string();
        self.set_dataset(StataDataset::new());
    }

    /// Mutably borrow the dataset belonging to frame `name`.
    pub fn frame_dataset_mut(&mut self, name: &str) -> Result<&mut StataDataset, SessionError> {
        self.note_refused();
        if self.current_frame == name {
            Ok(&mut self.dataset)
        } else {
            self.other_frames
                .get_mut(name)
                .ok_or_else(|| SessionError::runtime(111, format!("frame {name} not found")))
        }
    }

    /// Monotonic revision of the dataset, bumped by every change to it: cell values (`replace`,
    /// `generate`, Mata view writes, `st_store`), metadata, and every structural change. It
    /// never decreases, including across `clear`, `use`, `restore`, and frame exits. Only
    /// comparisons between values are meaningful.
    #[must_use]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn dataset_revision(&self) -> u64 {
        self.note_refused_in_fit();
        self.revisions.fold(self.dataset.epochs());
        self.revisions.dataset.get()
    }

    /// Monotonic structural revision, bumped only when observations are added, removed, or
    /// reordered (`drop`/`keep` of observations, `sort`, `set obs`, ...), variables are added,
    /// dropped, renamed, or retyped (`generate`, `drop`, `rename`, `compress`, ...), or the
    /// dataset is replaced (`clear`, `use`, `merge`, `append`, `collapse`, `reshape`,
    /// `restore`). In-place value changes such as `replace` leave it unchanged, so a Mata view
    /// stamped with it stays valid exactly until the next structural change.
    #[must_use]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn structural_revision(&self) -> u64 {
        self.note_refused_in_fit();
        self.revisions.fold(self.dataset.epochs());
        self.revisions.structural.get()
    }

    /// Record an in-place change the dataset cannot observe itself: bumps
    /// [`Self::dataset_revision`] only. Changes made through `StataDataset` methods are
    /// tracked automatically.
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn bump_dataset_revision(&mut self) {
        self.note_refused_in_fit();
        self.revisions.fold(self.dataset.epochs());
        self.revisions.bump_dataset();
    }

    /// Record a structural change the dataset cannot observe itself: bumps both
    /// [`Self::dataset_revision`] and [`Self::structural_revision`]. Changes made through
    /// `StataDataset` methods are tracked automatically.
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn bump_structural_revision(&mut self) {
        self.note_refused_in_fit();
        self.revisions.fold(self.dataset.epochs());
        self.revisions.bump_structural();
    }

    /// Resolve a raw OS path (already outside the kernel's escaped byte-text domain) against the
    /// session working directory, lexically (no confinement check; see
    /// [`Self::authorize_path`]).
    pub(crate) fn resolve_os_path(&self, raw: impl AsRef<Path>) -> PathBuf {
        let p = raw.as_ref();
        if p.is_absolute() {
            if cfg!(windows)
                && let Some(native) = p.to_str().and_then(verbatim_with_backslashes)
            {
                return PathBuf::from(native);
            }
            p.to_path_buf()
        } else {
            self.working_directory.join(p)
        }
    }

    /// Resolve a path coming from kernel-escaped command text against the session working
    /// directory, expanding a leading `~` (the home folder, as in Stata) and decoding
    /// [`crate::byte_text`] escapes back to exact OS bytes. Lexical only:
    /// every file operation must pass the result (after any extension inference) through
    /// [`Self::authorize_path`], or use [`Self::resolve_read_path`] /
    /// [`Self::resolve_write_path`] / [`Self::resolve_dir_path`] directly.
    pub(crate) fn lexical_path(&self, raw: impl AsRef<Path>) -> PathBuf {
        let p = raw.as_ref();
        let expanded = p
            .to_str()
            .map(|raw| crate::commands::graphics::expand_session_tilde(self, raw));
        let p = expanded.as_deref().map_or(p, Path::new);
        let decoded: PathBuf = match p.to_str() {
            Some(s) => match crate::byte_text::text_to_bytes(s) {
                std::borrow::Cow::Borrowed(_) => p.to_path_buf(),
                std::borrow::Cow::Owned(bytes) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::ffi::OsStrExt as _;
                        PathBuf::from(std::ffi::OsStr::from_bytes(&bytes))
                    }
                    #[cfg(not(unix))]
                    {
                        PathBuf::from(String::from_utf8_lossy(&bytes).into_owned())
                    }
                }
            },
            None => p.to_path_buf(),
        };
        self.resolve_os_path(decoded)
    }

    /// Authorise the FINAL path of a file operation (after extension inference) under the
    /// session's [`WorkspaceRootPolicy`]. Unrestricted sessions get `path` back unchanged; a
    /// confined session gets the canonical authorised path, or `r(603)` with a
    /// [`WORKSPACE_DENIED_PREFIX`] diagnostic when the path escapes the workspace root (`..`
    /// traversal, a symbolic link pointing outside, a dangling symbolic link). The session's own
    /// `tempfile` paths (and names extending them, such as `` `t'.dta ``) are allowed only inside
    /// the session's private `0700` tempfile directory, and never when a symbolic link or any
    /// non-regular file sits at the name.
    pub fn authorize_path(&self, path: &Path, access: PathAccess) -> Result<PathBuf, SessionError> {
        self.authorize_path_with(path, access, WorkspaceRootPolicy::authorize)
    }

    /// [`Self::authorize_path`] without the user's ado directories, for a caller that cannot say
    /// whether it will read or write (see [`WorkspaceRootPolicy::authorize_workspace`]).
    pub(crate) fn authorize_workspace_path(
        &self,
        path: &Path,
        access: PathAccess,
    ) -> Result<PathBuf, SessionError> {
        self.authorize_path_with(path, access, WorkspaceRootPolicy::authorize_workspace)
    }

    /// [`Self::authorize_path`] for a package command (`ssc`, `net install`, `ado uninstall`),
    /// which may also change the user's ado directories outside the root when the policy grants
    /// them (see [`WorkspaceRootPolicy::authorize_package`]).
    pub(crate) fn authorize_package_path(
        &self,
        path: &Path,
        access: PathAccess,
    ) -> Result<PathBuf, SessionError> {
        self.authorize_path_with(path, access, WorkspaceRootPolicy::authorize_package)
    }

    fn authorize_path_with(
        &self,
        path: &Path,
        access: PathAccess,
        authorize: impl Fn(&WorkspaceRootPolicy, &Path, PathAccess) -> Result<PathBuf, PathDenied>,
    ) -> Result<PathBuf, SessionError> {
        if access != PathAccess::Read {
            self.refuse_watched()?;
        }
        if access == PathAccess::Dir {
            self.sync_logs();
        } else {
            self.sync_log_at(path);
        }
        if access == PathAccess::Write {
            self.kept_files.forget(path);
            // A command that adds to a file may read it first.
            write_file::write_waiting(Some(path));
        }
        if let Some(fs) = &self.memory_fs {
            return fs
                .resolve_confined(&self.working_directory, path)
                .map_err(|_| {
                    let denied = PathDenied {
                        path: path.to_path_buf(),
                        root: fs.root().to_path_buf(),
                        reason: "it resolves outside the workspace root".to_string(),
                        access,
                    };
                    SessionError::IoError {
                        message: denied.to_string(),
                        rc: WORKSPACE_DENIED_RC,
                    }
                });
        }
        if !self.workspace_policy.is_confined() || self.is_session_tempfile(path) {
            return Ok(path.to_path_buf());
        }
        let resolved = authorize(&self.workspace_policy, path, access).map_err(|denied| {
            SessionError::IoError {
                message: denied.to_string(),
                rc: WORKSPACE_DENIED_RC,
            }
        })?;
        if access == PathAccess::Write {
            self.kept_files.forget(&resolved);
        }
        Ok(resolved)
    }

    /// [`Self::lexical_path`] + [`Self::authorize_path`] for reading `raw` (no extension
    /// inference: callers inferring one authorise the final path themselves).
    pub fn resolve_read_path(&self, raw: impl AsRef<Path>) -> Result<PathBuf, SessionError> {
        self.authorize_path(&self.lexical_path(raw), PathAccess::Read)
    }

    /// [`Self::lexical_path`] + [`Self::authorize_path`] for creating or replacing `raw`.
    pub fn resolve_write_path(&self, raw: impl AsRef<Path>) -> Result<PathBuf, SessionError> {
        self.authorize_path(&self.lexical_path(raw), PathAccess::Write)
    }

    /// [`Self::lexical_path`] + authorisation for the directory `raw` that a command searches or
    /// lists (`adopath`, `sysdir set`, `: dir`): beneath the root or a granted ado directory, so
    /// `` sysdir set PLUS "`c(sysdir_plus)'" `` works in every workspace. `cd` and `mkdir`
    /// authorise through [`Self::authorize_path`] and stay beneath the root.
    pub fn resolve_dir_path(&self, raw: impl AsRef<Path>) -> Result<PathBuf, SessionError> {
        self.authorize_package_path(&self.lexical_path(raw), PathAccess::Dir)
    }

    /// Whether `path` is one of this session's live `tempfile` paths, or a name extending one
    /// (`<tempfile>.dta`, `<tempfile>.csv`), directly inside the session's PRIVATE tempfile
    /// directory, with nothing but a regular file (or nothing yet) at that name.
    fn is_session_tempfile(&self, path: &Path) -> bool {
        let Some(private) = self.private_temp_dir.as_ref() else {
            return false;
        };
        let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
            return false;
        };
        if dir != private.path {
            return false;
        }
        match fs::symlink_metadata(path) {
            Ok(metadata) if !metadata.file_type().is_file() => return false,
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return false,
        }
        // Only the whole name, or what stands before one of its dots, can be that of a `tempfile`.
        let name = name.to_string_lossy();
        let dots = name.match_indices('.').map(|(at, _)| at);
        dots.chain([name.len()]).any(|end| {
            let temp = dir.join(&name[..end]);
            let mut frames = self.frame_resources.iter();
            frames.any(|frame| frame.tempfiles.contains(&temp))
        })
    }

    /// The session's filesystem confinement.
    #[must_use]
    pub fn workspace_policy(&self) -> &WorkspaceRootPolicy {
        &self.workspace_policy
    }

    /// Grant this confined session access to exactly one file outside its workspace root (a
    /// file the desktop user picked); see [`WorkspaceRootPolicy::grant_file`]. The root never
    /// changes. Returns the canonical granted path.
    pub fn grant_workspace_file(&mut self, path: &Path) -> io::Result<PathBuf> {
        self.workspace_policy.grant_file(path)
    }

    /// The policy that opens `path`: the workspace policy, or for a live session tempfile a
    /// policy confined to the private tempfile directory.
    fn open_policy(&self, path: &Path) -> Cow<'_, WorkspaceRootPolicy> {
        self.sync_log_at(path);
        if self.workspace_policy.is_confined()
            && self.is_session_tempfile(path)
            && let Some(private) = &*self.private_temp_dir
            && let Ok(policy) = WorkspaceRootPolicy::confined(&private.path)
        {
            return Cow::Owned(policy);
        }
        Cow::Borrowed(&self.workspace_policy)
    }

    /// Authorise and open the FINAL path `path` (relative paths are taken against the working
    /// directory) for reading by descriptor (see [`WorkspaceRootPolicy::open_confined_read`]).
    pub fn open_read_confined(&self, path: &Path) -> Result<ConfinedFile, ConfinedOpenError> {
        let absolute = self.resolve_os_path(path);
        self.open_policy(&absolute).open_confined_read(&absolute)
    }

    /// Authorise and open the FINAL path `path` for writing by descriptor (see
    /// [`WorkspaceRootPolicy::open_confined_write`]).
    pub fn open_write_confined(
        &self,
        path: &Path,
        mode: WriteMode,
    ) -> Result<ConfinedFile, ConfinedOpenError> {
        let absolute = self.resolve_os_path(path);
        self.fs_may_change_file(&absolute)
            .map_err(|error| ConfinedOpenError::Io {
                path: absolute.clone(),
                error,
            })?;
        let opened = self
            .open_policy(&absolute)
            .open_confined_write(&absolute, mode)?;
        self.opened_for_writing(&opened.path);
        Ok(opened)
    }

    /// Something writes to the file at `path` through a handle of its own.
    pub(crate) fn opened_for_writing(&self, path: &Path) {
        self.kept_files.forget(path);
    }

    /// Authorise the FINAL path `path` for writing and open its parent directory by descriptor
    /// (see [`WorkspaceRootPolicy::open_confined_parent`]).
    pub fn open_parent_confined(
        &self,
        path: &Path,
    ) -> Result<(ConfinedDir, std::ffi::OsString), ConfinedOpenError> {
        let absolute = self.resolve_os_path(path);
        self.fs_may_change_file(&absolute)
            .map_err(|error| ConfinedOpenError::Io {
                path: absolute.clone(),
                error,
            })?;
        self.open_policy(&absolute).open_confined_parent(&absolute)
    }

    /// `use <path>, clear` for a typed OS path: no command text, macro expansion or quoting is
    /// involved, so any file name the OS allows (`$`, backslashes, quotes) works. `path` is the
    /// FINAL path (no extension inference; relative paths are taken against the working
    /// directory), authorised and read through one descriptor exactly as
    /// [`Self::open_read_confined`]. Without `clear`, a changed dataset in memory is kept
    /// (`r(4)`). Returns the canonical path read.
    pub fn open_dta_path(&mut self, path: &Path, clear: bool) -> Result<PathBuf, SessionError> {
        if self.dataset().is_dirty() && !clear {
            return Err(SessionError::runtime(
                4,
                "no; dataset in memory has changed since last saved",
            ));
        }
        let threads = self.processors();
        if let Some(fs) = &self.memory_fs {
            let resolved = fs
                .resolve_confined(&self.working_directory, path)
                .map_err(|err| SessionError::IoError {
                    message: err.to_string(),
                    rc: WORKSPACE_DENIED_RC,
                })?;
            let bytes = fs.read_bytes(&resolved).map_err(|err| match err.kind() {
                io::ErrorKind::NotFound => {
                    SessionError::runtime(601, format!("file {} not found", path.display()))
                }
                _ => SessionError::IoError {
                    message: format!("failed to read {}: {err}", path.display()),
                    rc: 610,
                },
            })?;
            let dataset = crate::dataset::dta_io::read_dta_bytes_with_threads(
                &bytes, &resolved, threads, None, None,
            )?;
            self.set_dataset(dataset);
            return Ok(resolved);
        }
        let opened = self
            .open_read_confined(path)
            .map_err(|err| confined_open_error(&err, path))?;
        let dataset = crate::dataset::dta_io::read_dta_from_reader(
            opened.file,
            &opened.path,
            threads,
            None,
            None,
        )?;
        self.set_dataset(dataset);
        Ok(opened.path)
    }

    /// `save <path> [, replace]` for a typed OS path (see [`Self::open_dta_path`]): the dataset
    /// is encoded exactly as `save` encodes it (unattached value labels dropped) and committed
    /// through the authorised parent directory's descriptor (an exclusive temporary file, then
    /// an atomic rename, or a no-clobber link without `replace`, which fails with `r(602)` when
    /// the file exists). The parent directory must exist. Returns the canonical path written and
    /// its size in bytes.
    pub fn save_dta_path(
        &mut self,
        path: &Path,
        replace: bool,
    ) -> Result<(PathBuf, u64), SessionError> {
        if self.dataset.n_vars() == 0 {
            return Err(SessionError::runtime(111, "no variables defined"));
        }
        let attached: std::collections::HashSet<&str> = self
            .dataset
            .variables()
            .iter()
            .filter_map(|var| var.value_label_name.as_deref())
            .collect();
        let has_orphan = self
            .dataset
            .value_labels()
            .keys()
            .any(|name| !attached.contains(name.as_str()));
        let threads = self.processors();
        if let Some(fs) = &self.memory_fs {
            let bytes = if has_orphan {
                let mut to_write = self.dataset.clone();
                to_write.retain_value_labels(|name| attached.contains(name));
                crate::dataset::dta_io::encode_dta_release_with_threads(
                    &to_write,
                    path,
                    dta::stata::dta::release::Release::V118,
                    threads,
                )?
            } else {
                crate::dataset::dta_io::encode_dta_release_with_threads(
                    &self.dataset,
                    path,
                    dta::stata::dta::release::Release::V118,
                    threads,
                )?
            };
            let resolved = fs
                .resolve_confined(&self.working_directory, path)
                .map_err(|err| SessionError::IoError {
                    message: err.to_string(),
                    rc: WORKSPACE_DENIED_RC,
                })?;
            fs.write_bytes(&resolved, &bytes, replace, false)
                .map_err(|err| match err.kind() {
                    io::ErrorKind::AlreadyExists => SessionError::runtime(
                        602,
                        format!("file {} already exists", path.display()),
                    ),
                    _ => SessionError::IoError {
                        message: format!("failed to write {}: {err}", path.display()),
                        rc: 603,
                    },
                })?;
            self.dataset.mark_clean();
            return Ok((resolved, bytes.len() as u64));
        }
        let (dir, name) = self
            .open_parent_confined(path)
            .map_err(|err| confined_open_error(&err, path))?;
        let orphan_trimmed = has_orphan.then(|| {
            let mut to_write = self.dataset.clone();
            to_write.retain_value_labels(|name| attached.contains(name));
            to_write
        });
        let ds_ref = orphan_trimmed.as_ref().unwrap_or(&self.dataset);
        let written_bytes = dir
            .write_atomically_with(&name, replace, |file| {
                crate::dataset::dta_io::write_dta_v118_to_writer(ds_ref, file, path, threads)
            })
            .map_err(|err| match err {
                crate::session::workspace::AtomicWriteError::Writer(e) => e,
                crate::session::workspace::AtomicWriteError::Io(io_err) => match io_err.kind() {
                    io::ErrorKind::AlreadyExists => SessionError::runtime(
                        602,
                        format!("file {} already exists", path.display()),
                    ),
                    _ => SessionError::IoError {
                        message: format!("failed to write {}: {io_err}", path.display()),
                        rc: 603,
                    },
                },
            })?;
        self.dataset.mark_clean();
        Ok((dir.path().join(name), written_bytes))
    }

    /// Install a filesystem confinement. A confined session should also start in (or beneath)
    /// the root: see [`Self::set_working_directory`].
    pub fn set_workspace_policy(&mut self, policy: WorkspaceRootPolicy) {
        *self.workspace_policy = policy;
    }

    /// The session's cancellation token (clone it to cancel from another thread).
    #[must_use]
    pub const fn cancel_token(&self) -> &CancelToken {
        &self.cancel_token
    }

    /// Replace the cancellation token (to share one created by a controller).
    pub fn set_cancel_token(&mut self, token: CancelToken) {
        self.cancel_token = token;
    }

    /// `Err(SessionError::interrupted())` once cancellation was requested.
    pub fn check_cancelled(&self) -> Result<(), SessionError> {
        crate::estimation::result::clear_last_explicit_level();
        self.cancel_token.check()?;
        self.check_watch()
    }

    /// The streaming output receiver, if any.
    #[must_use]
    pub fn output_sink(&self) -> Option<&OutputSink> {
        self.output_sink.as_ref()
    }

    /// Install (or remove) the streaming output receiver.
    pub fn set_output_sink(&mut self, sink: Option<OutputSink>) {
        *self.output_sink = sink;
    }

    /// Next session-unique plot identifier (`plot-1`, `plot-2`, ...).
    pub fn next_plot_id(&mut self) -> String {
        *self.plot_counter += 1;
        format!("plot-{}", *self.plot_counter)
    }

    /// Record a graph produced by a graphics command (the oldest is dropped beyond
    /// [`MAX_RETAINED_PLOTS`]).
    pub fn push_plot(&mut self, plot: crate::plot::PlotSpec) {
        if self.plots.len() >= MAX_RETAINED_PLOTS {
            self.plots.remove(0);
        }
        self.plots.push(plot);
    }

    /// Retained graphs, oldest first.
    #[must_use]
    pub fn plots(&self) -> &[crate::plot::PlotSpec] {
        &self.plots
    }

    /// Mutable access to retained graphs (`gr_edit` updates targeted graphs in place).
    pub fn plots_mut(&mut self) -> &mut [crate::plot::PlotSpec] {
        &mut self.plots
    }

    /// The most recent graph.
    #[must_use]
    pub fn latest_plot(&self) -> Option<&crate::plot::PlotSpec> {
        self.plots.last()
    }

    /// Mutable access to the most recent graph (`graph export` records its SVG there).
    pub fn latest_plot_mut(&mut self) -> Option<&mut crate::plot::PlotSpec> {
        self.plots.last_mut()
    }

    /// The currently displayed graph (target of `graph export`).
    #[must_use]
    pub fn displayed_plot(&self) -> Option<&crate::plot::PlotSpec> {
        self.displayed_plot.as_ref()
    }

    /// Update the currently displayed graph (`None` when cleared).
    pub fn set_displayed_plot(&mut self, plot: Option<crate::plot::PlotSpec>) {
        *self.displayed_plot = plot;
    }

    /// Name of Stata's current memory graph (target of bare `graph display` and bare `gr_edit .`).
    #[must_use]
    pub fn current_plot_name(&self) -> Option<&str> {
        self.current_plot_name.as_deref()
    }

    /// Update Stata's current memory graph name.
    pub fn set_current_plot_name(&mut self, name: Option<String>) {
        *self.current_plot_name = name;
    }

    /// Install a plot into memory in-place (avoiding O(N) full-list cloning and enforcing
    /// [`MAX_RETAINED_PLOTS`]), updating `current_plot_name` and optionally `displayed_plot`.
    pub fn install_retained_plot(
        &mut self,
        plot: crate::plot::PlotSpec,
        replace_same_name: bool,
        make_displayed: bool,
    ) {
        if replace_same_name && let Some(ref name) = plot.name {
            self.plots
                .retain(|p| p.name.as_deref() != Some(name.as_str()));
        }
        while self.plots.len() >= MAX_RETAINED_PLOTS {
            self.plots.remove(0);
        }
        *self.current_plot_name = plot.name.clone();
        if make_displayed {
            *self.displayed_plot = Some(plot.clone());
        }
        self.plots.push(plot);
    }

    /// Drop every retained memory graph (`graph drop _all`): clears memory graphs and current-graph
    /// name while preserving the last displayed window's rendered image and name for `graph export`
    /// (black-box StataNow/SE 19.5: bare `graph export` and `graph export, name(<displayed>)`
    /// succeed with rc 0, whereas `graph export, name(<other>)` returns r(693) and bare
    /// `graph display` returns r(111)).
    pub fn drop_all_plots(&mut self) {
        self.plots.clear();
        *self.current_plot_name = None;
    }

    /// Drop every retained graph and completely clear the displayed graph.
    pub fn clear_plots(&mut self) {
        self.plots.clear();
        *self.displayed_plot = None;
        *self.current_plot_name = None;
    }

    /// Replace the retained memory graph list without changing the currently displayed graph,
    /// enforcing [`MAX_RETAINED_PLOTS`].
    pub fn set_plots_only(&mut self, mut plots: Vec<crate::plot::PlotSpec>) {
        if plots.len() > MAX_RETAINED_PLOTS {
            let excess = plots.len() - MAX_RETAINED_PLOTS;
            plots.drain(0..excess);
        }
        *self.plots = plots;
    }

    /// Per-column summaries of the dataset (storage type, missing counts, min/max/mean/sd,
    /// histogram or top values). Only variables whose cells changed since the last call are
    /// scanned; labels, formats, names and positions are refreshed without a scan.
    pub fn column_summaries(&mut self) -> &[ColumnSummary] {
        self.named_column_summaries().1
    }

    /// The dataset with its [`Self::column_summaries`], and the name that a caller gave to the two
    /// at an earlier call. There is none again once anything about the dataset has changed.
    pub fn named_column_summaries(
        &mut self,
    ) -> (&StataDataset, &[ColumnSummary], &mut Option<String>) {
        let revision = self.dataset_revision();
        let old = self.column_summary_cache.take();
        let cache = match old {
            Some(cache) if cache.revision == revision => cache,
            old => {
                self.histogram_build_count += 1;
                column_summary::SummaryCache::build(old, revision, &self.dataset, self.processors)
            }
        };
        let cache = self.column_summary_cache.insert(cache);
        (&self.dataset, &cache.summaries, &mut cache.name)
    }

    /// Active CPU processor count (`c(processors)`), clamped to `1..=processors_max()`.
    #[must_use]
    pub const fn processors(&self) -> usize {
        self.processors
    }

    /// Maximum logical CPU processors available on this host (`c(processors_max)`).
    #[must_use]
    pub const fn processors_max(&self) -> usize {
        self.processors_max
    }

    /// Licensed processor cap (`c(processors_lic)`): free Stata/MP matches the host CPU count.
    #[must_use]
    pub const fn processors_lic(&self) -> usize {
        self.processors_max
    }

    /// Whether multi-processor mode is available (`c(MP)`): true on multi-core native builds,
    /// false on single-core or `wasm32` targets.
    #[must_use]
    pub const fn is_mp(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.processors_max > 1
        }
    }

    /// Set the active processor count (`set processors <n>` / `--threads <n>`), clamping to
    /// `1..=processors_max()` and rejecting `0` with `r(198)`.
    pub fn set_processors(&mut self, requested: usize) -> Result<usize, SessionError> {
        if requested == 0 {
            return Err(SessionError::syntax(
                "set processors: must be a positive integer",
            ));
        }
        let clamped = requested.clamp(1, self.processors_max);
        self.processors = clamped;
        if clamped == 1 {
            crate::parallel::clear_cached_pool();
        }
        Ok(clamped)
    }

    /// State of the data-glue commands (`postfile` handles, `timer`s, `pause`, `set` options).
    pub(crate) fn data_glue_state(&self) -> &crate::commands::data_glue::GlueState {
        &self.data_glue
    }

    /// The options that `set` has recorded. `kept_fits` compares them, so nobody is noted who asks.
    pub(crate) const fn set_options(&self) -> &BTreeMap<String, String> {
        self.data_glue.unnoted().options()
    }

    /// Mutable [`Self::data_glue_state`].
    pub(crate) fn data_glue_state_mut(&mut self) -> &mut crate::commands::data_glue::GlueState {
        &mut self.data_glue
    }

    /// How many times [`Self::column_summaries`] found a changed dataset.
    #[must_use]
    pub const fn histogram_build_count(&self) -> u64 {
        self.histogram_build_count
    }

    #[must_use]
    pub fn last_rc(&self) -> i32 {
        self.note_read(watch::RC);
        self.last_rc
    }

    pub fn set_last_rc(&mut self, rc: i32) {
        self.note_replaced(watch::RC);
        self.last_rc = rc;
        crate::estimation::result::clear_last_explicit_level();
    }

    #[must_use]
    pub fn version(&self) -> &str {
        self.version.text.as_str()
    }

    /// The active Stata version number (`c(version)`), ignoring
    /// trailing options like `, missing` or `, user`.
    #[must_use]
    pub const fn version_num(&self) -> f64 {
        self.version.number
    }

    pub fn set_version(&mut self, version: impl Into<MacroText>) {
        self.version = Version::new(version);
    }

    #[must_use]
    pub fn user_version(&self) -> &str {
        self.user_version.text.as_str()
    }

    /// `c(userversion)`, ignoring trailing options like `, missing` or `, user`.
    #[must_use]
    pub const fn user_version_num(&self) -> f64 {
        self.user_version.number
    }

    pub fn set_user_version(&mut self, version: impl Into<MacroText>) {
        self.user_version = Version::new(version);
        self.tell_user_version();
    }

    /// The random numbers of the next `set seed` go by the version of the user.
    fn tell_user_version(&mut self) {
        let version = self.user_version_num();
        self.rng.get_mut().set_user_version(version);
        crate::estimation::factor::set_thread_user_version(version);
    }

    /// The version and that of the user, for [`Self::set_versions`].
    pub(crate) fn versions(&self) -> [Version; 2] {
        [self.version.clone(), self.user_version.clone()]
    }

    /// Go back to the versions that [`Self::versions`] has given.
    pub(crate) fn set_versions(&mut self, versions: [Version; 2]) {
        [self.version, self.user_version] = versions;
        self.tell_user_version();
    }

    /// Whether `date()` and `daily()` follow the rule of old do-files, see
    /// [`rustata_mata::stdlib::DateMask::old`].
    pub(crate) fn has_old_dates(&self) -> bool {
        !self.own_dates && self.version_num() < 10.0
    }

    /// `run` something that reads dates by its own, new version.
    pub(crate) fn with_own_dates<T>(&mut self, run: impl FnOnce(&mut Self) -> T) -> T {
        let outer = self.replace_own_dates(true);
        let result = run(self);
        self.replace_own_dates(outer);
        result
    }

    /// Set whether dates are read as under a new version, and return what held before.
    pub(crate) fn replace_own_dates(&mut self, own: bool) -> bool {
        std::mem::replace(&mut self.own_dates, own)
    }

    /// The value of `_caller()`.
    pub(crate) fn caller_version(&self) -> f64 {
        self.caller_version
    }

    /// Set the value of `_caller()` and return the one before.
    pub(crate) fn replace_caller_version(&mut self, version: f64) -> f64 {
        std::mem::replace(&mut self.caller_version, version)
    }

    #[must_use]
    pub fn in_program(&self) -> bool {
        !self.program_class_stack.is_empty()
    }

    #[must_use]
    pub fn active_program_class(&self) -> Option<ProgramClass> {
        self.program_class_stack.last().copied()
    }

    pub(crate) fn push_program_class(&mut self, class: ProgramClass) {
        self.program_class_stack.push(class);
        self.pending_r_returns
            .push((class == ProgramClass::RClass).then(ReturnStore::default));
    }

    /// Leave the innermost program. An `rclass` program replaces `r()` with its pending `return`
    /// results (clearing `r()` when it returned nothing), also when it ends with an error.
    pub(crate) fn pop_program_class(&mut self) {
        self.program_class_stack.pop();
        if let Some(Some(pending)) = self.pending_r_returns.pop() {
            self.r_returns = pending;
            self.clear_displayed_etable();
        }
    }

    /// Pending `return` results of the innermost executing program when it is `rclass`.
    #[must_use]
    pub fn pending_r_returns(&self) -> Option<&ReturnStore> {
        self.pending_r_returns.last().and_then(Option::as_ref)
    }

    /// Pending `return` results of the innermost executing program when it is `rclass`.
    pub fn pending_r_returns_mut(&mut self) -> Option<&mut ReturnStore> {
        self.pending_r_returns.last_mut().and_then(Option::as_mut)
    }

    /// Read a local macro strictly from the active top call frame (matching Stata frame isolation).
    #[must_use]
    pub fn local_macro(&self, name: &str) -> Option<&str> {
        self.local_frames.current().get(name)
    }

    pub fn set_local_macro<'a>(
        &mut self,
        name: impl Into<Cow<'a, str>>,
        value: impl Into<MacroText>,
    ) {
        let old = self
            .local_frames
            .current_mut()
            .set(&name.into(), value.into());
        self.count_long_macro_write(old);
    }

    /// [`Self::set_local_macro`] in the memory of the text that `value` replaces.
    pub(crate) fn put_local_macro(&mut self, name: &str, value: &str) {
        let old = self.local_frames.current_mut().put(name, value);
        self.count_long_macro_write(old);
    }

    /// Set `0` and the positional locals `1`, `2`, ... of a call to its `arguments`, and `*` with
    /// them. Without any arguments nothing is set.
    pub(crate) fn set_arguments(&mut self, arguments: &str) {
        let arguments = arguments.trim();
        if arguments.is_empty() {
            return;
        }
        self.set_local_macro("0", arguments);
        let frame = self.local_frames.current_mut();
        let (mut at, mut any_long) = (0, false);
        crate::runtime::visit_program_args(arguments, |text| {
            at += 1;
            any_long |= frame.set_positional(at, text.into()) >= Self::LONG_MACRO;
        });
        self.long_macro_writes += u64::from(any_long);
    }

    /// Put `tokens` into the positional locals `1`, `2`, ... in place of all that there are, and `*`
    /// with them.
    pub(crate) fn set_tokens(&mut self, tokens: Vec<String>) {
        let frame = self.local_frames.current_mut();
        let mut any_long = frame.end_positional(tokens.len());
        for (at, token) in (1..).zip(tokens) {
            any_long |= frame.set_positional(at, token.into()) >= Self::LONG_MACRO;
        }
        self.long_macro_writes += u64::from(any_long);
    }

    /// Copy the positional locals `1`, `2`, ... to the macros with these `names`.
    pub(crate) fn name_arguments(&mut self, names: &[impl AsRef<str>]) {
        let frame = self.local_frames.current_mut();
        let mut any_long = false;
        let mut set = |frame: &mut LocalFrame, name: &str, text| {
            any_long |= frame.set(name, text) >= Self::LONG_MACRO;
        };
        let is_number = |name: &str| name.starts_with(|c: char| c.is_ascii_digit());
        if names.iter().any(|name| is_number(name.as_ref())) {
            // `args 2 1` exchanges them.
            let texts = (1..=names.len()).map(|at| frame.positional(at).into());
            let texts: Vec<MacroText> = texts.collect();
            for (name, text) in names.iter().zip(texts) {
                set(frame, name.as_ref(), text);
            }
        } else {
            for (at, name) in (1..).zip(names) {
                let text = frame.positional(at).into();
                set(frame, name.as_ref(), text);
            }
        }
        self.long_macro_writes += u64::from(any_long);
    }

    /// Set a local macro in the caller's frame (`c_local`); falls back to the current frame at
    /// top level.
    pub fn set_caller_local_macro<'a>(
        &mut self,
        name: impl Into<Cow<'a, str>>,
        value: impl Into<MacroText>,
    ) {
        let old = self
            .local_frames
            .caller_mut()
            .set(&name.into(), value.into());
        self.count_long_macro_write(old);
    }

    /// Names of the local macros visible in the current frame.
    #[must_use]
    pub fn local_macro_names(&self) -> Vec<String> {
        self.local_frames.current().names()
    }

    /// Follow a change of the positional locals of the current frame in `*`.
    pub(crate) fn refresh_positional_star(&mut self) {
        self.local_frames.current_mut().refresh_star();
    }

    /// `macro shift` by `by` places in the current frame. `*` follows.
    pub(crate) fn shift_positional_locals(&mut self, by: usize) {
        let any_long = self.local_frames.current_mut().shift_positional(by);
        self.long_macro_writes += u64::from(any_long);
    }

    pub fn remove_local_macro(&mut self, name: &str) {
        self.set_local_macro(name, "");
    }

    /// The length in bytes from which [`Self::long_macro_writes`] watches a macro; comparing a
    /// shorter text costs next to nothing.
    pub(crate) const LONG_MACRO: usize = 4096;

    /// A count that moves whenever a macro of at least [`Self::LONG_MACRO`] bytes, in any scope,
    /// is replaced or removed. While it stands still such a macro has the text it had, so a loop
    /// over a long list need not compare the list on every pass. It does not cover `*`, which
    /// follows the positional macros.
    #[must_use]
    pub(crate) const fn long_macro_writes(&self) -> u64 {
        self.long_macro_writes
    }

    /// Count that a macro whose text had `old` bytes was replaced or removed.
    fn count_long_macro_write(&mut self, old: usize) {
        self.long_macro_writes += u64::from(old >= Self::LONG_MACRO);
    }

    /// Push a new call frame (`do`/`run` file or program): an isolated local macro namespace
    /// plus its own `preserve` slot and temporary-resource scope.
    pub fn push_local_frame(&mut self) {
        self.local_frames.push();
        self.frame_resources.push(FrameResources {
            temp_counter_base: self.temp_counter,
            tempfile_counter_base: self.tempfile_counter,
            began: crate::dataset::dataset_epoch_now(),
            ..FrameResources::default()
        });
    }

    /// Pop the innermost call frame, releasing its resources: a dataset preserved in this frame
    /// is restored, tempvars are dropped, tempname scalars/matrices/file handles are removed,
    /// tempfiles are deleted, and temp-name counters rewind. The top-level frame is never popped.
    pub fn drop_local_frame(&mut self) {
        if self.local_frames.len() <= 1 {
            return;
        }
        match self.frame_resources.pop() {
            Some(resources) if resources.is_untouched() => {
                self.temp_counter = resources.temp_counter_base;
                self.tempfile_counter = resources.tempfile_counter_base;
            }
            Some(resources) => self.release_frame_resources(resources),
            None => {}
        }
        self.local_frames.pop();
    }

    /// [`Self::drop_local_frame`] with the macros that the frame had.
    pub fn pop_local_frame(&mut self) -> Option<BTreeMap<String, String>> {
        if self.local_frames.len() <= 1 {
            return None;
        }
        let macros = self.local_frames.current().clone().into_macros();
        self.drop_local_frame();
        Some(macros)
    }

    /// At the end of a `sortpreserve` program: the data that it preserved and did not restore come
    /// back before its rows are put back. Its temporary variables go with [`Self::pop_local_frame`].
    pub(crate) fn restore_at_program_end(&mut self) {
        let Some(frame) = self.frame_resources.last_mut() else {
            return;
        };
        // A temporary frame goes away first.
        if frame.tempnames.contains(&self.current_frame) {
            return;
        }
        if let Some(preserved) = frame.preserved.remove(&self.current_frame)
            && let Some(snapshot) = preserved.data
        {
            frame.came_back = Some(preserved.tempvars);
            self.restore_preserved_snapshot(*snapshot);
        }
    }

    /// [`StataDataset::remove_column`] in what the program that ends now preserved of a data frame.
    pub(crate) fn remove_from_preserved(&mut self, frame: &str, name: &str, column: u64) {
        if let Some(resources) = self.frame_resources.last_mut()
            && let Some(preserved) = resources.preserved.get_mut(frame)
            && let Some(snapshot) = &mut preserved.data
        {
            snapshot.remove_column(name, column);
        }
    }

    fn release_frame_resources(&mut self, resources: FrameResources) {
        // Tempvars are dropped from the frame's working dataset FIRST, then a snapshot this
        // frame preserved is restored; from the restored data only the tempvars that this frame
        // already owned when it preserved ([`Preserved::tempvars`]) are dropped. A caller variable
        // that happens to share a tempvar's name (it was dropped after `preserve`) therefore
        // always survives frame exit. A variable named by a `tempname` is dropped too.
        //
        // Black-box Stata 19.5: a variable merely PREFIXED by a temporary name
        // (`gen `t'1`, `orthog ..., gen(`Zs'*)`) is dropped as well once the frame has made
        // three or more `tempvar`/`tempname` allocations (re-allocating the same local counts;
        // tempfiles and callee frames do not); with one or two only exact names are dropped.
        // Scalars and matrices named by OR prefixed with any of the frame's temporary names are
        // always dropped.
        let allocated: Vec<&String> = resources
            .tempvars
            .iter()
            .chain(&resources.tempnames)
            .collect();
        let prefixed_vars = allocated.len() >= 3;
        // Black-box Stata 19.5: if neither the frame nor one that it called made a variable with
        // such a name, those with the names of its `tempvar`s are older ones of the user, which
        // it met in another data frame or loaded from a file, and stay.
        let made_some = self.dataset.made_temporary_since(resources.began)
            || (self.other_frames.values()).any(|data| data.made_temporary_since(resources.began));
        if made_some && resources.came_back.is_none() {
            self.drop_temporary_variables(&allocated, prefixed_vars);
        }
        // It may have copied them or changed the data frame. Look first: repetitions on several
        // threads may not change other data frames.
        let has_some =
            |data: &StataDataset| !temporary_variables(data, &allocated, prefixed_vars).is_empty();
        if made_some && self.other_frames.values().any(has_some) {
            for data in self.other_frames.values_mut() {
                let temporary = temporary_variables(data, &allocated, prefixed_vars);
                let _ = data.remove_variables(&temporary);
            }
        }
        self.with_unnoted_spine(|session| {
            session.ado_spine.drop_temporary_holds(&allocated);
        });
        for name in &allocated {
            if self.current_frame == **name {
                // Black-box Stata 19.5: if a program exits while its tempname frame is active,
                // Stata switches back to `default`, and makes an empty one if that is gone.
                let _ = self.frame_create("default", StataDataset::new());
                let _ = self.frame_change("default");
            }
            if self.other_frames.contains_key(*name) {
                let _ = self.frame_drop(name);
            }
        }
        let temp_stored: Vec<String> = self
            .stored_estimate_order
            .iter()
            .filter(|name| allocated.contains(name))
            .cloned()
            .collect();
        for name in temp_stored {
            if let Some(slot) = self.remove_stored_estimate(&name) {
                self.dataset.remove_stored_sample(&name);
                let _ = self.dataset.remove_variable(&slot.effective_sample_var());
            }
        }
        // Black-box Stata 19.5: every snapshot comes back in the data frame of its name, whatever
        // the current one is, and also if that is gone by now. A temporary one stays away.
        let mut came_back = resources.came_back;
        for (frame, preserved) in resources.preserved {
            let Some(snapshot) = preserved.data else {
                // `preserve, changed` has no data: a frame that is gone by now comes back empty.
                let is_gone = frame != self.current_frame
                    && !self.other_frames.contains_key(&frame)
                    && !allocated.contains(&&frame);
                if is_gone {
                    self.restore_other_frame(frame, StataDataset::new(), &[]);
                }
                continue;
            };
            if frame == self.current_frame {
                self.restore_preserved_snapshot(*snapshot);
                came_back = Some(preserved.tempvars);
            } else if !allocated.contains(&&frame) {
                let owned: Vec<&String> = preserved.tempvars.iter().collect();
                let temporary = match made_some {
                    true => temporary_variables(&snapshot, &owned, prefixed_vars),
                    false => Vec::new(),
                };
                self.restore_other_frame(frame, *snapshot, &temporary);
            }
        }
        if let Some(owned) = came_back.filter(|_| made_some) {
            let owned: Vec<&String> = owned.iter().collect();
            self.drop_temporary_variables(&owned, prefixed_vars);
        }
        let [_, of_scalars, of_matrices] = &mut self.births.of;
        forget_temporary(&mut self.scalars, of_scalars, &allocated);
        forget_temporary(&mut self.matrices, of_matrices, &allocated);
        for name in &resources.tempnames {
            if self.file_handles.contains_key(name) {
                // Black-box Stata 19.5: the program does not fail if the rest cannot be written.
                let _ = self.close_file_handle(name);
            }
        }
        for path in resources.tempfiles.iter() {
            let _ = self.fs_remove_file(path);
        }
        self.temp_counter = resources.temp_counter_base;
        self.tempfile_counter = resources.tempfile_counter_base;
    }

    /// Drop the variables named by `temps` (exactly), or also every variable whose name starts
    /// with one of them when `prefixed` (see [`Self::release_frame_resources`]).
    fn drop_temporary_variables(&mut self, temps: &[&String], prefixed: bool) {
        let unique = temporary_variables(&self.dataset, temps, prefixed);
        if !unique.is_empty() {
            if self.by_recall_depth > 0 {
                // Recycle uniquely owned bounded byte-marker tempvars in `O(|group|)` time by
                // zeroing only their verified `nonzero_bound` slice before returning to the pool.
                let mut rest = Vec::new();
                for name in unique {
                    let has_bound = self
                        .dataset
                        .variable(&name)
                        .and_then(|v| v.nonzero_bound())
                        .is_some();
                    if has_bound {
                        if let Ok(removed) = self.dataset.remove_variable(&name)
                            && let Some((mut buf, bound)) = removed.into_unique_bounded_byte_buf()
                        {
                            let lo = bound.start.min(buf.len());
                            let hi = bound.end.min(buf.len());
                            buf[lo..hi].fill(crate::dataset::PackedByte::finite(0));
                            self.recycle_zero_byte_buf(buf);
                        }
                    } else {
                        rest.push(name);
                    }
                }
                if !rest.is_empty() {
                    let _ = self.dataset.remove_variables(&rest);
                }
            } else {
                let _ = self.dataset.remove_variables(&unique);
            }
        }
    }

    pub(crate) fn enter_by_recall(&mut self) {
        self.by_recall_depth += 1;
    }

    pub(crate) fn exit_by_recall(&mut self) {
        self.by_recall_depth = self.by_recall_depth.saturating_sub(1);
        if self.by_recall_depth == 0 {
            self.zero_byte_marker_pool.clear();
        }
    }

    /// Take a guaranteed all-zero `Vec<PackedByte>` of length `n` from the `byable(recall)` marker
    /// pool if available (`O(1)`), or allocate a fresh zeroed vector.
    pub(crate) fn take_zero_byte_buf(&mut self, n: usize) -> Vec<crate::dataset::PackedByte> {
        if let Some(pos) = self
            .zero_byte_marker_pool
            .iter()
            .position(|buf| buf.len() == n)
        {
            return self.zero_byte_marker_pool.swap_remove(pos);
        }
        vec![crate::dataset::PackedByte::finite(0); n]
    }

    fn recycle_zero_byte_buf(&mut self, buf: Vec<crate::dataset::PackedByte>) {
        if self.by_recall_depth > 0 && self.zero_byte_marker_pool.len() < 2 && !buf.is_empty() {
            self.zero_byte_marker_pool.push(buf);
        }
    }

    fn current_frame_resources(&mut self) -> &mut FrameResources {
        if self.frame_resources.is_empty() {
            self.frame_resources.push(FrameResources::default());
        }
        self.frame_resources
            .last_mut()
            .expect("frame resources are never empty")
    }

    /// `preserve`: snapshot the dataset (including sort order, characteristics, `e(sample)`,
    /// and stored `_est_*` masks) into the current frame. A second `preserve` in the same frame
    /// fails with `r(621)`, unless another data frame is the current one (black-box Stata 19.5).
    pub fn preserve_dataset(&mut self) -> Result<(), SessionError> {
        if self.has_preserved_dataset() {
            return Err(SessionError::runtime(621, "already preserved"));
        }
        let snapshot = Box::new(self.dataset().clone());
        snapshot.share_searches_of(&self.dataset);
        let frame = self.current_frame_resources();
        let tempvars = frame.tempvars.iter().chain(&frame.tempnames);
        let tempvars = tempvars.cloned().collect();
        self.keep_preserved(Preserved {
            data: Some(snapshot),
            tempvars,
        });
        Ok(())
    }

    fn keep_preserved(&mut self, preserved: Preserved) {
        let frame = self.current_frame.clone();
        let resources = self.current_frame_resources();
        resources.preserved.insert(frame, preserved);
    }

    /// `preserve, changed`: preserve only the "data changed" flag in the current frame, so a
    /// later `restore` (or frame exit) leaves the data as it is. `r(621)` if already preserved.
    pub fn preserve_changed_flag(&mut self) -> Result<(), SessionError> {
        if self.has_preserved_dataset() {
            return Err(SessionError::runtime(621, "already preserved"));
        }
        self.keep_preserved(Preserved {
            data: None,
            tempvars: Vec::new(),
        });
        Ok(())
    }

    /// `restore` / `restore, preserve` / `restore, not` against the current frame's snapshot of the
    /// current data frame (`r(622)` when this frame preserved nothing of it). Estimation results
    /// (`e()`) are untouched; `e(sample)` and stored masks come back with the restored dataset (an
    /// all-zero `e(sample)` when the snapshot predates the current estimation results; see
    /// `restore_preserved_snapshot`).
    pub fn restore_dataset(&mut self, mode: RestoreMode) -> Result<(), SessionError> {
        let resources = self.frame_resources.last_mut();
        let preserved = resources.and_then(|top| top.preserved.remove(&self.current_frame));
        let Some(mut preserved) = preserved else {
            return Err(SessionError::runtime(622, "nothing to restore"));
        };
        match mode {
            RestoreMode::Restore => {
                if let Some(snapshot) = preserved.data.take() {
                    self.restore_preserved_snapshot(*snapshot);
                }
            }
            RestoreMode::KeepSnapshot => {
                if let Some(snapshot) = &preserved.data {
                    self.restore_preserved_snapshot((**snapshot).clone());
                }
                self.keep_preserved(preserved);
            }
            RestoreMode::Discard => {}
        }
        Ok(())
    }

    /// Put a preserved snapshot back as the working dataset (`restore`, `restore, preserve`, or
    /// the automatic restore when the preserving program / do-file frame exits).
    ///
    /// The snapshot carries the `e(sample)` marker the data had when it was preserved, while the
    /// estimation results (`e()`) are untouched. A snapshot preserved BEFORE the current
    /// estimation results therefore comes back with every observation OUTSIDE `e(sample)`: the
    /// marker is present and all `0`, never absent. Black-box verified against Stata 19.5:
    /// `preserve; regress ...; restore` (also with `_N` changed in between, with `restore,
    /// preserve`, and with an `eclass` program that preserves, estimates and exits) keeps `e()`
    /// and reports an all-zero `e(sample)`, whereas `regress ...; preserve; ...; restore` keeps
    /// the estimation sample and `A; preserve; B; restore` brings back A's marker with B's `e()`.
    ///
    /// With NO estimation results posted when the snapshot comes back (`A; preserve; ereturn
    /// clear; restore`, the same through a program's or do-file's automatic restore, or
    /// `A; preserve; B; ereturn clear; restore`), Stata 19.5 reports `e(sample)` as all `0`: the
    /// snapshot's marker is dropped rather than resurrected next to empty `e()`.
    fn restore_preserved_snapshot(&mut self, snapshot: StataDataset) {
        snapshot.share_searches_of(&self.dataset);
        self.replace_dataset(snapshot);
        let has_results = self.has_estimation_results();
        fit_sample(&mut self.dataset, has_results);
    }

    /// The same at the end of a program for a data frame that is not the current one, without the
    /// variables `temporary`.
    fn restore_other_frame(&mut self, frame: String, mut data: StataDataset, temporary: &[String]) {
        self.note_refused();
        fit_sample(&mut data, self.has_estimation_results());
        let _ = data.remove_variables(temporary);
        if let Some(gone) = self.other_frames.get(&frame) {
            data.outlive(gone);
        }
        self.other_frames.insert(frame, data);
    }

    /// Estimation results are posted: `e(b)` exists or `e(cmd)` is set (or a kernel estimator
    /// left its active result).
    #[must_use]
    pub fn has_estimation_results(&self) -> bool {
        self.note_any_estimates_read();
        self.active_estimation.is_some() || self.e_returns_have_estimates()
    }

    fn e_returns_have_estimates(&self) -> bool {
        let command = self.e_returns.macros.get("cmd");
        self.e_returns.matrices.contains_key("b") || command.is_some_and(|cmd| !cmd.is_empty())
    }

    /// Whether the current frame holds a snapshot of the current data frame.
    #[must_use]
    pub fn has_preserved_dataset(&self) -> bool {
        let resources = self.frame_resources.last();
        resources.is_some_and(|top| top.preserved.contains_key(&self.current_frame))
    }

    /// `true` when `name` is already taken by a variable, scalar, matrix, or file handle, is
    /// owned by a live frame, or is a variable of ANY preserved dataset snapshot (so a temporary
    /// name never aliases an existing object, including one `restore` / frame exit brings back).
    fn temp_name_in_use(&self, name: &str) -> bool {
        // A frame gets its names in ascending order: one above the last is not in the list.
        let holds = |names: &[String]| {
            names.last().is_some_and(|last| name <= last.as_str())
                && names.iter().any(|n| n == name)
        };
        self.note_read(watch::SHAPE);
        self.note_name_read(Named::Scalar, name);
        self.note_name_read(Named::Matrix, name);
        self.dataset.variable_index(name).is_some()
            || self.scalars.contains_key(name)
            || self.matrices.contains_key(name)
            || self.file_handles.contains_key(name)
            || self.frame_resources.iter().any(|frame| {
                holds(&frame.tempvars)
                    || holds(&frame.tempnames)
                    || frame
                        .preserved_data()
                        .any(|snapshot| snapshot.variable_index(name).is_some())
            })
    }

    /// Next collision-free `__NNNNNN` temporary name (numbers already in use are skipped). The
    /// six digits count in base 36 with upper-case letters (`__000009`, `__00000A`, ...,
    /// `__00000Z`, `__000010`), as black-box Stata 19.5 does.
    fn next_temp_name(&mut self) -> String {
        loop {
            let name = format!("{TEMPORARY_NAME}{}", base36_digits(self.temp_counter, 6));
            self.temp_counter += 1;
            if !self.temp_name_in_use(&name) {
                return name;
            }
        }
    }

    /// Allocate a frame-scoped `tempvar` name; the variable (if created) is dropped when the
    /// current frame is popped.
    pub fn allocate_tempvar(&mut self) -> String {
        let name = self.next_temp_name();
        self.current_frame_resources().tempvars.push(name.clone());
        name
    }

    /// Forget the last name of [`Self::allocate_tempvar`] where the names have no use, so that a
    /// long loop does not collect them: outside of programs and do-files, whose end would drop the
    /// variable. Its number stays used, as in Stata 19.5.
    pub(crate) fn forget_tempvar(&mut self, name: &str) {
        if let [top] = self.frame_resources.as_mut_slice()
            && top.tempvars.last().is_some_and(|last| last == name)
        {
            top.tempvars.pop();
        }
    }

    /// Allocate a frame-scoped `tempname`; a scalar, matrix, or file handle of that name is
    /// removed when the current frame is popped.
    pub fn allocate_tempname(&mut self) -> String {
        let name = self.next_temp_name();
        self.current_frame_resources().tempnames.push(name.clone());
        name
    }

    fn tempfile_tag(&self) -> String {
        self.incarnation_id
            .bytes()
            .fold(0x811c_9dc5_u32, |acc, b| {
                (acc ^ u32::from(b)).wrapping_mul(0x0100_0193)
            })
            .to_le_bytes()
            .iter()
            .map(|b| char::from(b'a' + b % 26))
            .collect()
    }

    /// What the names of this session's temporary files begin with.
    fn tempfile_prefix(&self) -> String {
        let process = if self.memory_fs.is_some() {
            0
        } else {
            std::process::id()
        };
        format!("St{process}_{}.", self.tempfile_tag())
    }

    /// Allocate a frame-scoped `tempfile` path in the process temporary directory (`TMPDIR`);
    /// the file (if created) is deleted when the current frame is popped. A confined session
    /// allocates inside its private `0700` tempfile directory instead (see
    /// [`Self::authorize_path`]).
    pub fn allocate_tempfile(&mut self) -> PathBuf {
        self.tempfile_counter += 1;
        let name = format!("{}{:06}", self.tempfile_prefix(), self.tempfile_counter);
        if self.memory_fs.is_some() {
            let path = PathBuf::from(VIRTUAL_TEMP_ROOT).join(name);
            self.current_frame_resources().tempfiles.push(path.clone());
            return path;
        }
        let directory = if self.workspace_policy.is_confined() {
            if self.private_temp_dir.is_none() {
                *self.private_temp_dir = PrivateTempDir::create(&self.tempfile_tag())
                    .ok()
                    .map(Arc::new);
            }
            self.private_temp_dir.as_ref().map(|dir| dir.path.clone())
        } else {
            None
        };
        // Without a private directory a confined session's tempfile is never authorised.
        let path = directory.unwrap_or_else(std::env::temp_dir).join(name);
        self.current_frame_resources().tempfiles.push(path.clone());
        path
    }

    /// Whether the next `else` must be skipped (the latest `if` took its true branch).
    #[must_use]
    pub const fn else_skip(&self) -> bool {
        self.else_skip
    }

    pub fn set_else_skip(&mut self, skip: bool) {
        self.else_skip = skip;
    }

    #[must_use]
    pub fn file_handle(&self, name: &str) -> Option<&FileHandle> {
        self.file_handles.get(name)
    }

    pub fn file_handle_mut(&mut self, name: &str) -> Option<&mut FileHandle> {
        self.file_handles.get_mut(name)
    }

    /// The file that a handle open for writing writes to.
    pub(crate) fn written_file(&self, name: &str) -> Option<&Arc<WriteFile>> {
        self.written_files.get(name)
    }

    /// Register a `file` handle open for writing together with its file (`r(110)` if the handle
    /// name is already open).
    pub(crate) fn open_written_file(
        &mut self,
        name: impl Into<String>,
        path: PathBuf,
        place: write_file::Place,
    ) -> Result<(), SessionError> {
        let name = name.into();
        let handle = FileHandle {
            path: path.clone(),
            mode: FileHandleMode::Write,
            contents: Vec::new(),
            position: 0,
        };
        self.open_file_handle(name.clone(), handle)?;
        let file = Arc::new(WriteFile::new(path, place));
        for other in self.written_files.values() {
            file.share_with(other);
        }
        for log in self.log_files.iter() {
            file.share_with_log(&log.path);
        }
        self.written_files.insert(name, file);
        Ok(())
    }

    /// Register an open `file` handle (`r(110)` if the handle name is already open).
    pub fn open_file_handle(
        &mut self,
        name: impl Into<String>,
        handle: FileHandle,
    ) -> Result<(), SessionError> {
        let name = name.into();
        if self.file_handles.contains_key(&name) {
            return Err(SessionError::runtime(
                110,
                format!("file handle {name} already exists"),
            ));
        }
        self.file_handles.insert(name, handle);
        Ok(())
    }

    /// Close one `file` handle: `r(111)` if it is not open, `r(691)` if the rest of its text cannot
    /// be written. It is closed then, too.
    pub fn close_file_handle(&mut self, name: &str) -> Result<(), SessionError> {
        if self.file_handles.remove(name).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("file handle {name} not found"),
            ));
        }
        let written = self.written_files.remove(name);
        written.map_or(Ok(()), |file| file.finish().map_err(write_failed))
    }

    /// `file close _all`. Black-box Stata 19.5: it does not fail if a rest cannot be written.
    pub fn close_all_file_handles(&mut self) {
        let _ = self.end_run_files();
        self.written_files.clear();
        self.file_handles.clear();
    }

    /// Write what `file write` has collected for the files that are open: another program may read
    /// them.
    pub(crate) fn sync_written_files(&self) {
        for file in self.written_files.values() {
            // The next statement with its handle, or the end of the run, tells an error.
            let _ = file.flush();
        }
    }

    /// [`Self::sync_written_files`] at the end of a run: `r(691)`, once, for what cannot be written.
    pub(crate) fn end_run_files(&self) -> Result<(), SessionError> {
        let results = self.written_files.values().map(|file| file.end_run());
        results.fold(Ok(()), Result::and).map_err(write_failed)
    }

    pub fn remove_matrix(&mut self, name: &str) -> Option<StataMatrix> {
        // The caller learns whether there was one.
        self.note_name_read(Named::Matrix, name);
        self.note_name_set(Named::Matrix, name);
        self.note_name_set(watch::Kind::Place, name);
        self.births.remove(Named::Matrix, name);
        self.matrices.remove(name)
    }

    /// The names of a kind in the order of Stata's lists: the newest first.
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub(crate) fn newest_first(&self, kind: Named) -> Vec<&str> {
        self.note_refused();
        let births = self.births.of[kind as usize].iter();
        let mut names: Vec<(u64, &str)> = births.map(|(name, at)| (*at, &**name)).collect();
        names.sort_unstable_by(|a, b| b.cmp(a));
        names.into_iter().map(|(_, name)| name).collect()
    }

    #[must_use]
    pub fn local_frame_depth(&self) -> usize {
        self.local_frames.len()
    }

    #[must_use]
    pub fn global_macro(&self, name: &str) -> Option<&str> {
        self.note_name_read(Named::Global, name);
        if let Some(v) = self.globals.get(name) {
            return Some(v.as_str());
        }
        match name {
            "S_level" => Some(self.spine_settings().level_str),
            "S_OS" => Some(if cfg!(windows) {
                "Windows"
            } else if cfg!(target_os = "macos") {
                "MacOSX"
            } else {
                "Unix"
            }),
            "S_MACH" => Some(if cfg!(target_arch = "aarch64") {
                "PC (64-bit arm64)"
            } else if cfg!(target_arch = "wasm32") {
                "WASM (32-bit wasm32)"
            } else {
                "PC (64-bit x86-64)"
            }),
            _ => None,
        }
    }

    /// Resolve a dynamic built-in system global (`$S_DATE`, `$S_TIME`, `$S_FN`, `$S_FNDATE`)
    /// used during direct `$name` / `${name}` macro expansion:
    /// - `$S_DATE`/`$S_TIME` always expand to `c(current_date)`/`c(current_time)` (ignoring user
    ///   `global S_DATE ...`).
    /// - `$S_FN`/`$S_FNDATE` reflect the active dataset's `c(filename)`/`c(filedate)` (updated by
    ///   `use`/`save`/`saveold`/`clear`/`drop _all`/`import` and `global S_FN`/`global S_FNDATE`,
    ///   preserved across `preserve`/`restore`, frame switches, `macro drop _all`, and
    ///   `macro drop S_*`).
    #[must_use]
    pub fn dynamic_system_global(&self, name: &str) -> Option<String> {
        match name {
            "S_DATE" => match crate::runtime::ado_spine::c_value(self, "current_date") {
                Some(crate::dataset::StataValue::Str(s)) => Some(s),
                _ => None,
            },
            "S_TIME" => match crate::runtime::ado_spine::c_value(self, "current_time") {
                Some(crate::dataset::StataValue::Str(s)) => Some(s),
                _ => None,
            },
            "S_FN" => Some(self.dataset().source_path().unwrap_or("").to_string()),
            "S_FNDATE" => Some(self.dataset().file_date().unwrap_or("").to_string()),
            _ => None,
        }
    }

    pub fn set_global_macro(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let value = value.into();
        let name = name.into();
        if name == "S_FN" {
            self.dataset_mut()
                .set_source_path((!value.is_empty()).then_some(value));
            return;
        }
        if name == "S_FNDATE" {
            self.dataset_mut()
                .set_file_date((!value.is_empty()).then_some(value));
            return;
        }
        self.note_name_set(Named::Global, &name);
        let old = if value.is_empty() {
            self.births.remove(Named::Global, &name);
            self.globals.remove(&name)
        } else {
            self.births.add(Named::Global, &name);
            self.globals.insert(name, value)
        };
        self.count_long_macro_write(old.map_or(0, |old| old.len()));
    }

    pub fn remove_global_macro(&mut self, name: &str) {
        if name == "S_FN" {
            self.dataset_mut().set_source_path(None);
            return;
        }
        if name == "S_FNDATE" {
            self.dataset_mut().set_file_date(None);
            return;
        }
        self.note_name_set(Named::Global, name);
        self.births.remove(Named::Global, name);
        let old = self.globals.remove(name);
        self.count_long_macro_write(old.map_or(0, |old| old.len()));
    }

    pub fn clear_globals(&mut self) {
        self.note_refused();
        self.globals.clear();
        self.births.of[Named::Global as usize].clear();
        self.long_macro_writes += 1;
        self.ml_store.active = None;
        self.ml_store.eval_ctx = None;
    }

    #[must_use]
    pub fn ml_store(&self) -> &crate::estimation::ml::MlSessionStore {
        &self.ml_store
    }

    pub fn ml_store_mut(&mut self) -> &mut crate::estimation::ml::MlSessionStore {
        &mut self.ml_store
    }

    #[must_use]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn globals(&self) -> &BTreeMap<String, String> {
        // Their order tells which one is new.
        self.note_refused();
        &self.globals
    }

    #[must_use]
    pub fn scalar(&self, name: &str) -> Option<&StataScalar> {
        self.note_name_read(Named::Scalar, name);
        self.scalars.get(name)
    }

    pub fn set_scalar(&mut self, name: impl Into<String>, value: StataScalar) {
        let name = name.into();
        // It keeps its place in the lists of names if it was there with this size.
        self.note_name_read(watch::Kind::Place, &name);
        self.note_name_set(Named::Scalar, &name);
        // A number has one size, a text the size of its bytes.
        let size = |value: &StataScalar| match value {
            StataScalar::String(text) => Some(crate::byte_text::text_to_bytes(text).len()),
            _ => None,
        };
        let known = self.births.of[Named::Scalar as usize].contains_key(&name);
        let old = self.scalars.get(&name).filter(|_| known);
        if old.is_none_or(|old| size(old) != size(&value)) {
            self.note_name_set(watch::Kind::Place, &name);
            self.births.add(Named::Scalar, &name);
        }
        self.scalars.insert(name, value);
    }

    pub fn remove_scalar(&mut self, name: &str) -> Option<StataScalar> {
        // The caller learns whether there was one.
        self.note_name_read(Named::Scalar, name);
        self.note_name_set(Named::Scalar, name);
        self.note_name_set(watch::Kind::Place, name);
        self.births.remove(Named::Scalar, name);
        self.scalars.remove(name)
    }

    pub fn clear_scalars(&mut self) {
        self.note_refused();
        self.scalars.clear();
        self.births.of[Named::Scalar as usize].clear();
    }

    #[must_use]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn scalars(&self) -> &BTreeMap<String, StataScalar> {
        self.note_refused();
        &self.scalars
    }

    #[must_use]
    pub fn matrix(&self, name: &str) -> Option<&StataMatrix> {
        self.note_name_read(Named::Matrix, name);
        self.matrices.get(name)
    }

    pub fn matrix_mut(&mut self, name: &str) -> Option<&mut StataMatrix> {
        self.note_name_read(Named::Matrix, name);
        self.matrices.get_mut(name)
    }

    pub fn set_matrix(&mut self, name: impl Into<String>, matrix: StataMatrix) {
        let name = name.into();
        self.note_name_set(Named::Matrix, &name);
        self.note_name_set(watch::Kind::Place, &name);
        self.births.add(Named::Matrix, &name);
        self.matrices.insert(name, matrix);
    }

    pub fn clear_matrices(&mut self) {
        self.note_refused();
        self.matrices.clear();
        self.births.of[Named::Matrix as usize].clear();
    }

    #[must_use]
    pub const fn default_numeric_type(&self) -> StataStorageType {
        self.default_numeric_type
    }

    pub fn set_default_numeric_type(&mut self, ty: StataStorageType) {
        self.default_numeric_type = ty;
    }

    /// `c(varabbrev)`: whether variable names may be abbreviated (Stata's default `on`).
    #[must_use]
    pub const fn varabbrev(&self) -> bool {
        self.varabbrev
    }

    /// `set varabbrev on|off`; also applies to the commands of this thread from now on.
    pub fn set_varabbrev(&mut self, on: bool) {
        self.varabbrev = on;
        crate::commands::set_thread_varabbrev(on);
    }

    /// The `set matsize` value.
    #[must_use]
    pub fn matsize(&self) -> u32 {
        self.matsize
    }

    pub fn set_matsize(&mut self, matsize: u32) {
        self.matsize = matsize;
    }

    #[must_use]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn matrices(&self) -> &BTreeMap<String, StataMatrix> {
        self.note_refused();
        &self.matrices
    }

    #[must_use]
    pub fn r_returns(&self) -> &ReturnStore {
        self.note_results_read(watch::R, &self.r_returns);
        &self.r_returns
    }

    pub fn r_returns_mut(&mut self) -> &mut ReturnStore {
        self.note_lent(watch::R);
        self.sync_active_etable_display_meta();
        if self.r_returns_etable_grace > 0 {
            self.r_returns_etable_grace -= 1;
        } else {
            self.clear_displayed_etable();
        }
        &mut self.r_returns
    }

    /// Persist a direct estimation coefficient-table display (`ereturn display`, `sem`,
    /// `teffects`, `mixed`/`heckman` replays that write `r(table)` + `r(level)` without calling
    /// `set_displayed_etable`) onto `self.e_returns` before `r_returns` is overwritten or cloned.
    pub(crate) fn sync_active_etable_display_meta(&mut self) -> Option<f64> {
        if self.displayed_etable.is_some() || self.r_returns.get_macro("cmd").is_some() {
            return None;
        }
        let Some(StataScalar::Float(lv)) = self.r_returns.get_scalar("level") else {
            return None;
        };
        if !lv.is_finite() || !(10.0..100.0).contains(lv) {
            return None;
        }
        let table = self.r_returns.get_matrix("table")?;
        let b_mat = self.e_returns.get_matrix("b")?;
        if table.rows != 9
            || table.cols != b_mat.cols
            || table.row_stripes.get(8).is_none_or(|(_, s)| s != "eform")
            || table.col_stripes != b_mat.col_stripes
        {
            return None;
        }
        let k = b_mat.cols;
        for j in 0..k {
            if let (Some(MatrixCell::Finite(eb)), Some(MatrixCell::Finite(tb))) =
                (b_mat.values.get(j), table.values.get(j))
                && eb.is_finite()
                && tb.is_finite()
            {
                let raw_match = (tb - eb).abs() <= 1e-5 * (1.0 + eb.abs());
                let is_ef = matches!(
                    table.values.get(8 * k + j),
                    Some(MatrixCell::Finite(v)) if (*v - 1.0).abs() < 1e-6
                );
                let ef_val = eb.exp();
                let ef_match =
                    is_ef && ef_val.is_finite() && (tb - ef_val).abs() <= 1e-4 * (1.0 + ef_val);
                if !raw_match && !ef_match {
                    return None;
                }
            }
        }
        let level = *lv;
        self.e_returns.set_etable_display_level(level);
        Some(level)
    }

    pub(crate) fn displayed_etable(&self) -> Option<&DisplayedEtable> {
        self.note_table_used();
        self.displayed_etable.as_ref()
    }

    /// The table to change a part of it. Whoever puts another one in its place says so with
    /// [`Self::note_new_table`].
    fn displayed_etable_mut(&mut self) -> Option<&mut DisplayedEtable> {
        self.note_table_used();
        self.displayed_etable.as_mut()
    }

    fn sync_etable_display_meta(&mut self, state: &Option<DisplayedEtable>) {
        match state {
            Some(DisplayedEtable::Estimation { level, eform, .. }) => {
                self.e_returns.set_etable_display_meta(*level, *eform);
            }
            Some(DisplayedEtable::Margins { level, .. })
                if self.e_returns.get_macro("cmd") == Some("margins") =>
            {
                self.e_returns.set_etable_display_meta(*level, false);
            }
            _ => {}
        }
    }

    pub(crate) fn set_displayed_etable(&mut self, state: Option<DisplayedEtable>) {
        self.note_new_table();
        self.sync_etable_display_meta(&state);
        self.displayed_etable = state;
        self.r_returns_etable_grace = 0;
    }

    pub(crate) fn set_displayed_etable_with_r_grace(
        &mut self,
        state: Option<DisplayedEtable>,
        grace: u8,
    ) {
        self.note_new_table();
        self.sync_etable_display_meta(&state);
        self.displayed_etable = state;
        self.r_returns_etable_grace = if self.displayed_etable.is_some() {
            grace
        } else {
            0
        };
    }

    pub(crate) fn set_displayed_etable_eform_title(&mut self, title: Option<String>) {
        if title.is_some() {
            self.e_returns.set_etable_display_eform(true);
        }
        if let Some(DisplayedEtable::Estimation { eform_title, .. }) = self.displayed_etable_mut() {
            *eform_title = title;
        }
    }

    pub(crate) fn set_displayed_etable_vsquish(&mut self, on: bool) {
        if let Some(DisplayedEtable::Estimation { vsquish, .. }) = self.displayed_etable_mut() {
            *vsquish = on;
        }
    }

    pub(crate) fn set_displayed_etable_beta(&mut self, on: bool) {
        if let Some(DisplayedEtable::Estimation { beta, .. }) = self.displayed_etable_mut() {
            *beta = on;
        }
    }

    pub(crate) fn set_displayed_etable_replayed_est(&mut self, est: Option<EstimationResult>) {
        self.r_returns_etable_grace = 0;
        if let Some(DisplayedEtable::Estimation { replayed_est, .. }) = self.displayed_etable_mut()
        {
            *replayed_est = est.map(Box::new);
        }
    }

    pub(crate) fn clear_displayed_etable(&mut self) {
        self.note_new_table();
        self.displayed_etable = None;
        self.r_returns_etable_grace = 0;
    }

    #[must_use]
    pub fn e_returns(&self) -> &ReturnStore {
        self.note_results_read(watch::E, &self.e_returns);
        &self.e_returns
    }

    /// Whether `e()` is that of `xtreg, re` without its `e(rmse)`, which is computed later.
    pub(crate) fn lacks_xtreg_re_rmse(&self) -> bool {
        self.e_returns.get_macro("cmd") == Some("xtreg")
            && self.e_returns.get_macro("model") == Some("re")
            && self.e_returns.get_scalar("rmse").is_none()
    }

    pub fn e_returns_mut(&mut self) -> &mut ReturnStore {
        &mut self.e_returns
    }

    /// Temporarily swap `active_estimation` without bumping `estimation_generation` or clearing
    /// `displayed_etable` / `e(sample)` (used for side-effect-free per-model expression evaluation).
    pub(crate) fn swap_active_estimation(&mut self, other: &mut Option<EstimationResult>) {
        self.note_estimates_read();
        self.estimates_changed();
        std::mem::swap(&mut self.active_estimation, other);
    }

    #[must_use]
    pub fn s_returns(&self) -> &ReturnStore {
        self.note_results_read(watch::S, &self.s_returns);
        &self.s_returns
    }

    pub fn s_returns_mut(&mut self) -> &mut ReturnStore {
        self.note_lent(watch::S);
        &mut self.s_returns
    }

    #[must_use]
    pub fn e_sample(&self) -> Option<&[bool]> {
        self.dataset().active_sample()
    }

    pub fn set_e_sample(&mut self, sample: Option<Vec<bool>>) -> Result<(), SessionError> {
        self.note_read(watch::DATA);
        self.deferred_esample_rows = None;
        let marks_rows = sample.as_ref().is_some_and(|rows| rows.contains(&true));
        self.dataset.set_active_sample(sample)?;
        if marks_rows {
            self.forget_other_samples();
        }
        Ok(())
    }

    /// Black-box Stata 19.5: a fit marks its rows in the data frame where it ran, and no other one
    /// has any marks then, also not those of older fits. Results that are posted or restored
    /// without a sample leave those of the other frames, and commands that clear them leave none.
    pub(crate) fn forget_other_samples(&mut self) {
        // No result depends on this look.
        let is_marked = |data: &StataDataset| data.active_sample_unnoted().is_some();
        if self.other_frames.unnoted().values().any(is_marked) {
            for data in self.other_frames.values_mut() {
                if is_marked(data) {
                    let _ = data.set_active_sample(None);
                }
            }
        }
    }

    /// Whether the estimates use this row where it stands now. The mask in the estimates does not move
    /// with the rows, for example after `sort`.
    #[must_use]
    pub(crate) fn in_e_sample(&self, row: usize) -> bool {
        let sample = self.e_sample().and_then(|rows| rows.get(row));
        sample.copied().unwrap_or(false)
    }

    /// The mask in the estimates follows `e(sample)` after rows have moved.
    pub(crate) fn refresh_estimation_sample(&mut self) {
        self.note_estimates_read();
        self.note_read(watch::DATA);
        let rows = self.dataset.active_sample();
        if let (Some(estimates), Some(rows)) = (self.active_estimation.as_mut(), rows)
            && estimates.esample.len() == rows.len()
            && estimates.esample != rows
        {
            estimates.esample = rows.to_vec();
            self.estimates_changed();
        }
    }

    /// Whether `e(sample)` full-mask materialization is currently deferred for a `by:` loop.
    #[must_use]
    pub(crate) fn defer_esample(&self) -> bool {
        self.defer_esample
    }

    /// Enable or disable deferred `e(sample)` materialization, returning the previous setting.
    pub(crate) fn set_defer_esample(&mut self, defer: bool) -> bool {
        std::mem::replace(&mut self.defer_esample, defer)
    }

    /// The rows of the last estimation sample while `e(sample)` waits for the end of a `by:` loop.
    #[must_use]
    pub(crate) fn deferred_esample_rows(&self) -> Option<&[usize]> {
        self.deferred_esample_rows.as_deref()
    }

    /// Record kept original row indices for deferred `e(sample)` materialization without
    /// allocating an `O(N)` boolean mask per `by` group.
    pub(crate) fn set_deferred_esample_rows(&mut self, rows: Vec<usize>) {
        self.deferred_esample_rows = Some(rows);
    }

    /// Materialize any pending deferred `e(sample)` rows into the dataset's `active_sample`,
    /// `active_estimation.esample`, and lazy `DesignAliasSnapshot` (called unconditionally on
    /// exit from `run_by_masked`).
    pub(crate) fn materialize_deferred_esample(&mut self) {
        let Some(rows) = self.deferred_esample_rows.take() else {
            return;
        };
        self.estimates_changed();
        let n_obs = self.dataset.n_obs();
        let mut mask = vec![false; n_obs];
        for r in rows {
            if r < n_obs {
                mask[r] = true;
            }
        }
        let _ = self.dataset.set_active_sample(Some(mask.clone()));
        self.forget_other_samples();
        let fallback_alias_w = self.active_estimation.as_ref().and_then(|est| {
            if est.design.alias_snapshot.is_none()
                && est.design.aliases.is_none()
                && est.design.columns.iter().any(|c| c.is_omitted)
            {
                let e_cmd = est
                    .macros
                    .get("cmd")
                    .map_or(est.cmd.as_str(), String::as_str);
                if crate::estimation::margins::supports_standalone_margins(
                    e_cmd,
                    est.prediction_link,
                ) {
                    return crate::estimation::estimability::capture_weights_for_estimation(
                        self,
                        e_cmd,
                        est.macros.get("wtype").map(String::as_str),
                        est.macros.get("wexp").map(String::as_str),
                    );
                }
            }
            None
        });
        if let Some(est) = self.active_estimation.as_mut() {
            est.esample = mask;
            if let Some(snap) = est.design.alias_snapshot.as_mut() {
                if snap.esample.is_empty() && snap.n_obs == est.esample.len() {
                    std::sync::Arc::make_mut(snap).esample =
                        std::sync::Arc::new(est.esample.clone());
                }
            } else {
                let e_cmd = est
                    .macros
                    .get("cmd")
                    .map_or(est.cmd.as_str(), String::as_str);
                if est.design.aliases.is_none()
                    && crate::estimation::margins::supports_standalone_margins(
                        e_cmd,
                        est.prediction_link,
                    )
                {
                    let p = est.design.columns.len();
                    if !est.design.columns.iter().any(|c| c.is_omitted) {
                        est.design.aliases = Some(crate::estimation::estimability::DesignAliases {
                            active: (0..p).collect(),
                            omitted: Vec::new(),
                        });
                    } else {
                        est.design.alias_snapshot =
                            crate::estimation::estimability::DesignAliasSnapshot::capture(
                                &est.design,
                                &self.dataset,
                                &est.esample,
                            )
                            .map(|snap| std::sync::Arc::new(snap.with_weights(fallback_alias_w)));
                    }
                }
            }
        }
    }

    #[must_use]
    pub fn stored_estimates(&self) -> &BTreeMap<String, StoredEstimateSlot> {
        &self.stored_estimates
    }

    #[must_use]
    pub fn stored_estimate_names(&self) -> &[String] {
        &self.stored_estimate_order
    }

    fn rebuild_stored_estimate_order(&mut self) {
        *self.stored_estimate_order = self
            .stored_estimate_slots
            .iter()
            .filter_map(|s| s.clone())
            .collect();
    }

    pub fn store_estimate_slot(&mut self, mut slot: StoredEstimateSlot) {
        if let Some(lv) = self.sync_active_etable_display_meta()
            && slot.e_returns.get_matrix("b") == self.e_returns.get_matrix("b")
        {
            slot.e_returns.set_etable_display_level(lv);
        }
        let name = slot.name.clone();
        if !self.stored_estimates.contains_key(&name) {
            if let Some(empty) = self.stored_estimate_slots.iter_mut().find(|s| s.is_none()) {
                *empty = Some(name.clone());
            } else {
                self.stored_estimate_slots.push(Some(name.clone()));
            }
            self.rebuild_stored_estimate_order();
        }
        self.stored_estimates.insert(name, slot);
    }

    pub fn remove_stored_estimate(&mut self, name: &str) -> Option<StoredEstimateSlot> {
        for slot in self.stored_estimate_slots.iter_mut() {
            if slot.as_deref() == Some(name) {
                *slot = None;
            }
        }
        while self
            .stored_estimate_slots
            .last()
            .is_some_and(Option::is_none)
        {
            self.stored_estimate_slots.pop();
        }
        self.rebuild_stored_estimate_order();
        self.stored_estimates.remove(name)
    }

    pub fn clear_stored_estimates(&mut self) {
        self.stored_estimates.clear();
        self.stored_estimate_slots.clear();
        self.stored_estimate_order.clear();
    }

    #[must_use]
    pub fn active_estimation(&self) -> Option<&EstimationResult> {
        self.note_estimates_read();
        self.active_estimation.as_ref()
    }

    /// [`Self::active_estimation`] for those who run a command, not for the command itself.
    pub(crate) const fn active_estimation_unnoted(&self) -> Option<&EstimationResult> {
        self.active_estimation.as_ref()
    }

    /// Replace the active estimation results. This starts a new estimation identity
    /// ([`Self::estimation_generation`]) and discards accumulated `test` constraints.
    pub fn set_active_estimation(&mut self, estimation: Option<EstimationResult>) {
        self.active_estimation = estimation;
        self.estimates_changed();
        self.invalidate_estimation_identity();
    }

    /// Clear active estimation results (`e()` store, `active_estimation`, and `e(sample)`).
    /// This starts a new estimation identity and discards accumulated `test` constraints.
    /// Does not clear `displayed_etable` directly so `_estimates hold`/`unhold` and
    /// `margins` followed by `ereturn clear` or `estimates store, nocopy` match Stata;
    /// estimation-backed etables still verify `active_estimation().is_some()` (returning `r(301)`).
    pub fn clear_estimation(&mut self) {
        self.clear_estimation_here();
        self.forget_other_samples();
    }

    /// As [`Self::clear_estimation`], but `e(sample)` only in the current data frame, as at the
    /// start of `ereturn post`.
    pub(crate) fn clear_estimation_here(&mut self) {
        self.e_returns.clear();
        self.active_estimation = None;
        self.estimates_changed();
        let _ = self.set_e_sample(None);
        self.invalidate_estimation_identity();
    }

    /// Capture the active estimation state (`e()`, `e(sample)`, identity, `test` constraints)
    /// so a command that fails in a way Stata treats as non-destructive can put it back.
    #[must_use]
    pub fn estimation_snapshot(&self) -> EstimationSnapshot {
        EstimationSnapshot {
            e_returns: self.e_returns.clone(),
            active_estimation: self.active_estimation.clone(),
            e_sample: self.dataset.active_sample_unnoted().map(<[bool]>::to_vec),
            deferred_esample_rows: self.deferred_esample_rows.clone(),
            generation: self.estimation_generation,
            test_constraints: self.test_constraints.clone(),
        }
    }

    /// Move the active estimation state into a snapshot while clearing `e()`, `active_estimation`,
    /// `e(sample)`, `displayed_etable`, and `test` constraints in one zero-clone step.
    #[must_use]
    pub fn take_estimation_snapshot(&mut self) -> EstimationSnapshot {
        self.note_read(watch::DATA);
        self.clear_displayed_etable();
        self.estimates_changed();
        let snap = EstimationSnapshot {
            e_returns: std::mem::take(&mut self.e_returns),
            active_estimation: self.active_estimation.take(),
            e_sample: self.dataset.take_active_sample(),
            deferred_esample_rows: self.deferred_esample_rows.take(),
            generation: self.estimation_generation,
            test_constraints: self.test_constraints.take(),
        };
        self.estimation_generation = self.estimation_generation.wrapping_add(1);
        snap
    }

    /// Restore a state captured by [`Self::estimation_snapshot`].
    pub fn restore_estimation_snapshot(&mut self, snapshot: EstimationSnapshot) {
        self.note_refused_in_fit();
        self.e_returns = snapshot.e_returns;
        self.active_estimation = snapshot.active_estimation;
        self.estimates_changed();
        if self.set_e_sample(snapshot.e_sample).is_err() {
            let _ = self.set_e_sample(None);
        }
        self.deferred_esample_rows = snapshot.deferred_esample_rows;
        self.estimation_generation = snapshot.generation;
        self.test_constraints = snapshot.test_constraints;
    }

    fn invalidate_estimation_identity(&mut self) {
        self.estimation_generation = self.estimation_generation.wrapping_add(1);
        self.test_constraints = None;
    }

    /// Identity of the active estimation results (changes whenever they are replaced/cleared).
    #[must_use]
    pub fn estimation_generation(&self) -> u64 {
        self.estimation_generation
    }

    pub fn stored_estimates_mut(&mut self) -> &mut BTreeMap<String, StoredEstimateSlot> {
        &mut self.stored_estimates
    }

    #[must_use]
    pub fn stored_estimate_sample(&self, name: &str) -> Option<&[bool]> {
        self.dataset().stored_sample(name)
    }

    pub fn set_stored_estimate_sample(
        &mut self,
        name: impl Into<String>,
        mask: Vec<bool>,
    ) -> Result<(), SessionError> {
        self.dataset_mut().set_stored_sample(name, mask)
    }

    /// Tri-state stored `_est_<name>` mask: `Some(true)` (`1`), `Some(false)` (`0`), or `None`
    /// for a missing (`.`) row such as an observation added by `merge` or `append` after the
    /// estimates were stored.
    #[must_use]
    pub fn stored_estimate_sample_tristate(&self, name: &str) -> Option<Vec<Option<bool>>> {
        self.dataset().stored_sample_tristate(name)
    }

    pub fn set_stored_estimate_sample_tristate(
        &mut self,
        name: impl Into<String>,
        mask: &[Option<bool>],
    ) -> Result<(), SessionError> {
        self.dataset_mut().set_stored_sample_tristate(name, mask)
    }

    /// Numbers for all that decides which program a name means, beside the `.ado` file whose program
    /// asks: with the same numbers a name means the same program, which is in the trace already if it
    /// was then.
    pub(crate) fn numbers_of_programs(&self) -> [u64; 4] {
        [
            self.programs.number(),
            self.ado_programs.number(),
            self.ado_private.number(),
            self.ado_traced.number(),
        ]
    }

    #[must_use]
    pub fn program(&self, name: &str) -> Option<&UserProgram> {
        self.stored_program(name).map(|program| &***program)
    }

    /// Whether there is a program that takes the place of the command `name`. Whoever runs a command
    /// asks this first, also before the results of a kept fit are put back: no fit depends on it.
    pub(crate) fn has_program_for(&self, name: &str) -> bool {
        self.programs.unnoted().contains_key(name)
    }

    pub(crate) fn stored_program(&self, name: &str) -> Option<&Arc<StoredProgram>> {
        self.programs.get(&name.to_ascii_lowercase())
    }

    #[must_use]
    pub fn programs(&self) -> &BTreeMap<String, Arc<StoredProgram>> {
        &self.programs
    }

    pub fn register_program(&mut self, program: UserProgram) -> Result<(), SessionError> {
        let key = program.name.to_ascii_lowercase();
        if self.programs.contains_key(&key) {
            return Err(SessionError::ProgramError {
                message: format!("program {key} already defined"),
                rc: 110,
            });
        }
        self.programs
            .insert(key, Arc::new(StoredProgram::new(program)));
        Ok(())
    }

    pub fn drop_program(&mut self, name: &str) -> Result<(), SessionError> {
        let key = name.to_ascii_lowercase();
        if key == "_all" {
            for prov in self.ado_programs.values() {
                self.mata_vm.drop_scope(&prov.file_key());
            }
            self.programs.clear();
            self.ado_programs.clear();
            self.ado_private.clear();
            return Ok(());
        }
        if self.programs.remove(&key).is_none() {
            return Err(SessionError::ProgramError {
                message: format!("{key} not found"),
                rc: 111,
            });
        }
        // Dropping an autoloaded program invalidates its cache entry (and the private
        // subprograms and Mata functions of its file) so the next call reloads it from the ado
        // path, re-running the file's load-time `mata` blocks.
        if let Some(prov) = self.ado_programs.remove(&key) {
            let file_key = prov.file_key();
            if !self.ado_programs.values().any(|p| p.file_key() == file_key) {
                self.ado_private.remove(&file_key);
                self.mata_vm.drop_scope(&file_key);
            }
        }
        Ok(())
    }

    /// Undo [`Self::register_ado_program`] after the file failed to finish loading (an error in
    /// a load-time `mata` block): its program and private subprograms go, and the Mata function
    /// and struct definitions return exactly to `mata_before` (taken before the load), so a
    /// definition the file replaced regains its earlier body and the next call loads the file
    /// again.
    pub fn unregister_failed_ado(
        &mut self,
        name: &str,
        file_key: &str,
        mata_before: rustata_mata::vm::DefinitionsSnapshot,
    ) {
        let key = name.to_ascii_lowercase();
        if self.ado_programs.remove(&key).is_some() {
            self.programs.remove(&key);
        }
        if !self.ado_programs.values().any(|p| p.file_key() == file_key) {
            self.ado_private.remove(file_key);
        }
        self.mata_vm.restore_definitions(mata_before);
    }

    /// Register a program autoloaded from a disk `.ado` file: `main` becomes a session program
    /// with recorded provenance, `helpers` stay private to the defining file.
    pub fn register_ado_program(
        &mut self,
        main: UserProgram,
        helpers: Vec<UserProgram>,
        provenance: AdoProvenance,
    ) -> Result<(), SessionError> {
        let key = main.name.to_ascii_lowercase();
        let file_key = provenance.file_key();
        self.register_program(main)?;
        let private = self.ado_private.entry(file_key).or_default();
        private.clear();
        for helper in helpers {
            let key = helper.name.to_ascii_lowercase();
            private.insert(key, Arc::new(StoredProgram::new(helper)));
        }
        self.ado_traced.remove(&key);
        self.ado_programs.insert(key, provenance);
        Ok(())
    }

    /// Provenance of program `name` when it was autoloaded from a disk `.ado` file.
    #[must_use]
    pub fn ado_provenance(&self, name: &str) -> Option<&AdoProvenance> {
        self.ado_programs.get(&name.to_ascii_lowercase())
    }

    /// Private subprogram `name` of the `.ado` file identified by `file_key`.
    #[must_use]
    pub fn ado_private_program(&self, file_key: &str, name: &str) -> Option<&UserProgram> {
        self.stored_private_program(file_key, name)
            .map(|program| &***program)
    }

    pub(crate) fn stored_private_program(
        &self,
        file_key: &str,
        name: &str,
    ) -> Option<&Arc<StoredProgram>> {
        self.ado_private
            .get(file_key)
            .and_then(|programs| programs.get(&name.to_ascii_lowercase()))
    }

    /// `discard`: drop every autoloaded program (and the private subprograms of its file) so
    /// the next call reloads it from the ado path.
    pub fn discard_autoloaded_programs(&mut self) {
        let names: Vec<String> = self.ado_programs.keys().cloned().collect();
        for name in names {
            self.programs.remove(&name);
        }
        // Mata functions private to a discarded file are re-registered when it reloads.
        for prov in self.ado_programs.values() {
            self.mata_vm.drop_scope(&prov.file_key());
        }
        self.ado_programs.clear();
        self.ado_private.clear();
        self.shadowed_local_ado_warnings.clear();
    }

    /// SHA-256 of the disk `.ado` file identified by `file_key` (see [`AdoProvenance::file_key`]),
    /// when a program was autoloaded from it.
    #[must_use]
    pub fn ado_file_sha256(&self, file_key: &str) -> Option<&str> {
        self.ado_programs
            .values()
            .find(|p| p.file_key() == file_key)
            .map(|p| p.sha256.as_str())
    }

    /// The session's persistent Mata state.
    #[must_use]
    pub fn mata_vm(&self) -> &rustata_mata::vm::MataVm {
        &self.mata_vm
    }

    /// Mutable access to the session's persistent Mata state (e.g. engine/kernel mode switches).
    pub fn mata_vm_mut(&mut self) -> &mut rustata_mata::vm::MataVm {
        &mut self.mata_vm
    }

    /// Exchange the session's Mata VM with `vm`: the runtime moves the VM out while it runs
    /// Mata code (which borrows the session as its host) and swaps it back in around a
    /// re-entrant `stata()` call, so nested `mata` blocks see the same state.
    pub(crate) fn swap_mata_vm(&mut self, vm: &mut rustata_mata::vm::MataVm) {
        std::mem::swap(&mut *self.mata_vm, vm);
        // Mata writes files of its own.
        crate::outside::may_have_changed();
    }

    /// `mata clear` / `clear mata` / `clear all`: drop every Mata global, global function, and
    /// struct. Functions private to an autoloaded `.ado` file stay with its cached programs
    /// (they go with the programs: `program drop`, `discard`, `clear all`).
    pub fn clear_mata(&mut self) {
        self.mata_vm.clear();
        self.mata_libraries.forget_definitions();
    }

    /// The session's source-backed Mata library registry.
    pub(crate) fn mata_libraries(&self) -> &crate::runtime::mata_runtime::MataLibraryState {
        &self.mata_libraries
    }

    pub(crate) fn mata_libraries_mut(
        &mut self,
    ) -> &mut crate::runtime::mata_runtime::MataLibraryState {
        &mut self.mata_libraries
    }

    /// Timers 1-100 (Mata `timer_*()` and the `timer` command).
    pub(crate) fn mata_timers(&self) -> &crate::mata_host::MataTimers {
        &self.mata_timers
    }

    pub(crate) fn mata_timers_mut(&mut self) -> &mut crate::mata_host::MataTimers {
        &mut self.mata_timers
    }

    /// Enter a program call (`Some(file_key)` for a program defined in a disk `.ado` file).
    pub(crate) fn push_ado_context(&mut self, file_key: Option<impl Into<Arc<str>>>) {
        self.ado_context.push(file_key.map(Into::into));
    }

    pub(crate) fn pop_ado_context(&mut self) {
        self.ado_context.pop();
    }

    /// `.ado` file of the innermost executing program, if it came from a disk `.ado` file.
    #[must_use]
    pub fn current_ado_file(&self) -> Option<&str> {
        self.ado_context.last().and_then(|key| key.as_deref())
    }

    /// [`Self::current_ado_file`] to keep.
    pub(crate) fn shared_ado_file(&self) -> Option<Arc<str>> {
        self.ado_context.last().cloned().flatten()
    }

    /// Constraints of the most recent `test` (accumulated by `test ..., accumulate`), if any
    /// survive since the active estimation results were last replaced or cleared.
    #[must_use]
    pub fn test_constraints(&self) -> Option<&TestConstraints> {
        self.note_constraints_read();
        self.test_constraints.as_ref()
    }

    pub fn set_test_constraints(&mut self, constraints: Option<TestConstraints>) {
        self.note_constraints_read();
        self.note_replaced(watch::ESTIMATES);
        self.test_constraints = constraints;
    }

    /// The disk `.ado` search path.
    #[must_use]
    pub fn ado_path(&self) -> &[AdoPathEntry] {
        &self.ado_path
    }

    pub fn set_ado_path(&mut self, path: Vec<AdoPathEntry>) {
        *self.ado_path = path;
    }

    /// Resolved `PERSONAL`/`PLUS`/`OLDPLACE` directories.
    #[must_use]
    pub fn ado_sysdirs(&self) -> &AdoSysdirs {
        &self.ado_sysdirs
    }

    /// Override the `PERSONAL`/`PLUS`/`OLDPLACE` directories (library embedding and tests).
    pub fn set_ado_sysdirs(&mut self, sysdirs: AdoSysdirs) {
        *self.ado_sysdirs = sysdirs;
    }

    /// Optional user-configured `SITE` ado directory (never a StataCorp installation dir).
    #[must_use]
    pub fn site_ado_dir(&self) -> Option<&PathBuf> {
        self.site_ado_dir.as_ref()
    }

    /// Set the user-configured `SITE` ado directory.
    pub fn set_site_ado_dir(&mut self, dir: Option<PathBuf>) {
        *self.site_ado_dir = dir;
    }

    /// Dispatch priority between native community fast paths and disk `.ado` files.
    #[must_use]
    pub fn community_dispatch_policy(&self) -> CommunityDispatchPolicy {
        *self.community_dispatch_policy
    }

    /// Update the community-command dispatch policy (`Auto`, `PreferAdo`, `PreferNative`).
    pub fn set_community_dispatch_policy(&mut self, policy: CommunityDispatchPolicy) {
        if *self.community_dispatch_policy != policy {
            *self.community_dispatch_policy = policy;
            self.shadowed_local_ado_warnings.clear();
        }
    }

    /// Policy controlling OS subprocess execution (`shell` / `!`).
    #[must_use]
    pub fn shell_policy(&self) -> ShellPolicy {
        *self.shell_policy
    }

    /// Update the policy controlling OS subprocess execution (`shell` / `!`).
    pub fn set_shell_policy(&mut self, policy: ShellPolicy) {
        *self.shell_policy = policy;
    }

    /// Policy controlling live network package fetches (`ssc` / `net`).
    #[must_use]
    pub fn network_policy(&self) -> NetworkPolicy {
        *self.network_policy
    }

    /// Update the policy controlling live network package fetches (`ssc` / `net`).
    pub fn set_network_policy(&mut self, policy: NetworkPolicy) {
        *self.network_policy = policy;
    }

    /// The address that `webuse set` gave, without a slash at its end.
    pub(crate) fn webuse_address(&self) -> Option<&str> {
        self.webuse_address.as_deref()
    }

    pub(crate) fn set_webuse_address(&mut self, address: Option<String>) {
        *self.webuse_address = address;
    }

    /// Test-only: ignore ambient `RUSTATA_OFFLINE` and `RUSTATA_PKG_MIRROR` environment variables
    /// so unit tests stay deterministic regardless of the caller's shell environment.
    #[cfg(test)]
    pub(crate) fn set_ignore_ambient_pkg_env(&mut self, ignore: bool) {
        self.ignore_ambient_pkg_env = ignore;
    }

    #[cfg(test)]
    pub(crate) fn ignores_ambient_pkg_env(&self) -> bool {
        self.ignore_ambient_pkg_env
    }

    #[cfg(not(test))]
    pub(crate) const fn ignores_ambient_pkg_env(&self) -> bool {
        false
    }

    /// Test-only: inject an SSC base URL override without setting process-global env vars.
    #[cfg(test)]
    pub(crate) fn set_ssc_base_url_override(&mut self, url: Option<String>) {
        self.ssc_base_url_override = url;
    }

    #[cfg(test)]
    pub(crate) fn ssc_base_url_override(&self) -> Option<&str> {
        self.ssc_base_url_override.as_deref()
    }

    #[cfg(not(test))]
    pub(crate) const fn ssc_base_url_override(&self) -> Option<&str> {
        None
    }

    /// Test-only: allow loopback HTTP package targets in unrestricted unit tests.
    #[cfg(test)]
    pub(crate) fn set_allow_loopback_http(&mut self, allow: bool) {
        self.allow_loopback_http = allow;
    }

    #[cfg(test)]
    pub(crate) fn allows_loopback_http(&self) -> bool {
        self.allow_loopback_http
    }

    #[cfg(not(test))]
    pub(crate) const fn allows_loopback_http(&self) -> bool {
        false
    }

    /// Verify that live network package fetches (`ssc` / `net`) are permitted in this session.
    ///
    /// Always refuses on `wasm32`, in `MemoryFs` sessions, under `RestrictedExecutionPolicy`, and
    /// when `RUSTATA_OFFLINE` is set. Under `NetworkPolicy::Default`, also refuses in
    /// `WorkspaceRootPolicy::Confined` (`serve` / desktop) sessions unless explicitly opted in
    /// via `NetworkPolicy::Allowed`.
    pub fn check_network_allowed(&self) -> Result<(), SessionError> {
        // Requests are sent on threads of their own, where `outside` knows of no run.
        self.refuse_watched()?;
        #[cfg(target_arch = "wasm32")]
        {
            return Err(SessionError::runtime(
                NETWORK_DENIED_RC,
                format!(
                    "{NETWORK_DENIED_PREFIX} live network package installs are unavailable on wasm32"
                ),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.memory_fs.is_some() {
                return Err(SessionError::runtime(
                    NETWORK_DENIED_RC,
                    format!(
                        "{NETWORK_DENIED_PREFIX} live network package installs are disabled in virtual-filesystem sessions"
                    ),
                ));
            }
            if self.execution_policy.is_some() {
                return Err(SessionError::runtime(
                    NETWORK_DENIED_RC,
                    format!(
                        "{NETWORK_DENIED_PREFIX} live network package installs are disabled under restricted execution policy"
                    ),
                ));
            }
            if !self.ignores_ambient_pkg_env() && env_offline_enabled() {
                return Err(SessionError::runtime(
                    NETWORK_DENIED_RC,
                    format!(
                        "{NETWORK_DENIED_PREFIX} live network package installs are disabled ({OFFLINE_ENV} is set)"
                    ),
                ));
            }
            match *self.network_policy {
                NetworkPolicy::Offline => Err(SessionError::runtime(
                    NETWORK_DENIED_RC,
                    format!(
                        "{NETWORK_DENIED_PREFIX} live network package installs are disabled (offline mode)"
                    ),
                )),
                NetworkPolicy::Default
                    if matches!(*self.workspace_policy, WorkspaceRootPolicy::Confined { .. }) =>
                {
                    Err(SessionError::runtime(
                        NETWORK_DENIED_RC,
                        format!(
                            "{NETWORK_DENIED_PREFIX} live network package installs are disabled in confined sessions (pass --allow-network to opt in)"
                        ),
                    ))
                }
                NetworkPolicy::Default | NetworkPolicy::Allowed => Ok(()),
            }
        }
    }

    /// Verify that OS subprocess execution (`shell` / `!`) is permitted in this session.
    ///
    /// Always refuses on `wasm32` and in `MemoryFs` sessions. Under `ShellPolicy::Default`,
    /// refuses in `WorkspaceRootPolicy::Confined` (`serve` / desktop) and
    /// `RestrictedExecutionPolicy` sessions unless explicitly opted in via `ShellPolicy::Allowed`.
    /// If it is permitted, the caller is taken to run the command next.
    pub fn check_shell_allowed(&self) -> Result<(), SessionError> {
        #[cfg(target_arch = "wasm32")]
        {
            return Err(SessionError::runtime(
                SHELL_DENIED_RC,
                format!("{SHELL_DENIED_PREFIX} shell commands are unavailable on wasm32"),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.memory_fs.is_some() {
                return Err(SessionError::runtime(
                    SHELL_DENIED_RC,
                    format!(
                        "{SHELL_DENIED_PREFIX} shell commands are disabled in virtual-filesystem sessions"
                    ),
                ));
            }
            match *self.shell_policy {
                ShellPolicy::Denied => Err(SessionError::runtime(
                    SHELL_DENIED_RC,
                    format!(
                        "{SHELL_DENIED_PREFIX} shell commands are disabled by session policy (pass --allow-shell to opt in)"
                    ),
                )),
                ShellPolicy::Default if self.execution_policy.is_some() => {
                    Err(SessionError::runtime(
                        SHELL_DENIED_RC,
                        format!(
                            "{SHELL_DENIED_PREFIX} shell commands are disabled under restricted execution policy"
                        ),
                    ))
                }
                ShellPolicy::Default
                    if matches!(*self.workspace_policy, WorkspaceRootPolicy::Confined { .. }) =>
                {
                    Err(SessionError::runtime(
                        SHELL_DENIED_RC,
                        format!(
                            "{SHELL_DENIED_PREFIX} shell commands are disabled in confined sessions (pass --allow-shell to opt in)"
                        ),
                    ))
                }
                ShellPolicy::Default | ShellPolicy::Allowed => {
                    self.kept_files.before_other_program();
                    Ok(())
                }
            }
        }
    }

    /// Record a shadowed-local-`.ado` diagnostic warning for `(command, path)` under
    /// `PreferNative`, returning `true` the first time this pair is seen in the session.
    pub(crate) fn record_shadowed_local_ado_warning(
        &mut self,
        command: &str,
        path: PathBuf,
    ) -> bool {
        self.shadowed_local_ado_warnings
            .insert((command.to_ascii_lowercase(), path))
    }

    /// Restricted execution policy in force, if any.
    #[must_use]
    pub fn execution_policy(&self) -> Option<&RestrictedExecutionPolicy> {
        self.execution_policy.as_ref()
    }

    /// Install (or clear) the restricted execution policy.
    pub fn set_execution_policy(&mut self, policy: Option<RestrictedExecutionPolicy>) {
        *self.execution_policy = policy;
    }

    #[must_use]
    pub fn sort_state(&self) -> &[String] {
        self.dataset().sort_keys()
    }

    pub fn set_sort_state(&mut self, keys: Vec<String>) {
        self.dataset_mut().set_sort_keys(keys);
    }

    #[must_use]
    pub fn output(&self) -> &str {
        self.output_buffer.as_str()
    }

    pub fn clear_output(&mut self) {
        self.output_buffer.clear();
    }

    pub fn take_output(&mut self) -> String {
        self.output_buffer.take()
    }

    #[must_use]
    pub const fn output_enabled(&self) -> bool {
        self.output_enabled
    }

    pub fn set_output_enabled(&mut self, enabled: bool) {
        self.output_enabled = enabled;
    }

    /// Append a line of already-decoded plain UTF-8 output when output is enabled. Callers
    /// formatting kernel-escaped [`crate::byte_text`] strings (such as `display` or `scalar list`)
    /// must decode with [`crate::byte_text::display_text`] before calling this method.
    pub fn write_output_line(&mut self, line: &str) {
        if self.output_enabled {
            self.printing(
                || Printed::Line(line.to_string()),
                |session| session.print_line(line),
            );
        }
    }

    fn print_line(&mut self, line: &str) {
        self.leave_smcl();
        self.output_buffer.push_str(line);
        self.output_buffer.push_str("\n");
        for log in self.log_files.iter().filter(|l| l.on) {
            log.append(line, true);
        }
        if let Some(sink) = &*self.output_sink {
            let mut chunk = String::with_capacity(line.len() + 1);
            chunk.push_str(line);
            chunk.push('\n');
            sink.emit(&chunk);
        }
    }

    /// Append the text of `display` or Mata's `printf()` / `display()`, reading its SMCL
    /// directives unless it is to be printed `as_is` (`display _asis`). Without output nothing
    /// changes: `quietly display "{asis}"` leaves the mode alone.
    pub fn write_smcl(&mut self, text: &str, as_is: bool) {
        if self.output_enabled {
            self.printing(
                || Printed::Smcl(text.to_string(), as_is),
                |session| {
                    let buffer = &mut session.output_buffer;
                    let rendered = session.smcl.render(buffer, text, as_is);
                    session.append_output(&rendered);
                },
            );
        }
    }

    /// `c(linesize)`, the width `{hline}`, `{center:}` and paragraphs fill.
    #[must_use]
    pub const fn linesize(&self) -> usize {
        self.smcl.linesize
    }

    /// `set linesize #`.
    pub const fn set_linesize(&mut self, linesize: usize) {
        self.smcl.linesize = linesize;
    }

    /// Finish what `display` left open before other output follows.
    fn leave_smcl(&mut self) {
        let rest = self.smcl.leave(&mut self.output_buffer);
        self.append_output(&rest);
    }

    /// Append already-decoded plain UTF-8 text (which may contain newlines or lack a trailing one)
    /// to the output buffer.
    pub fn write_output_text(&mut self, text: &str) {
        if self.output_enabled {
            self.printing(
                || Printed::Text(text.to_string()),
                |session| {
                    session.leave_smcl();
                    session.append_output(text);
                },
            );
        }
    }

    fn append_output(&mut self, text: &str) {
        if !text.is_empty() {
            self.output_buffer.push_str(text);
            for log in self.log_files.iter().filter(|l| l.on) {
                log.append(text, false);
            }
            if let Some(sink) = &*self.output_sink {
                sink.emit(text);
            }
        }
    }

    #[must_use]
    pub fn transcript(&self) -> &[TranscriptEntry] {
        &self.transcript
    }

    pub fn record_transcript(&mut self, origin: TranscriptOrigin, command_text: impl Into<String>) {
        let sequence = self.transcript.len() + 1;
        self.transcript.push(TranscriptEntry {
            sequence,
            origin,
            command_text: command_text.into(),
        });
    }

    pub fn replace_transcript(&mut self, entries: Vec<TranscriptEntry>) {
        *self.transcript = entries;
    }

    /// Record one structured execution-trace entry (disk `.ado` program or Mata function).
    pub fn record_trace(
        &mut self,
        kind: TraceKind,
        name: impl Into<String>,
        source_path: Option<PathBuf>,
        source_sha256: impl Into<String>,
    ) {
        self.execution_trace.push(ExecutionTraceEntry {
            kind,
            name: name.into(),
            source_path,
            source_sha256: source_sha256.into(),
        });
    }

    /// Record that program `name` runs ([`TraceKind::DiskAdo`]) if it was autoloaded, and return the
    /// key of its file. A program stands in the trace once for each content of its file, however
    /// often it is called.
    pub(crate) fn record_ado_call(&mut self, name: &str) -> Option<Arc<str>> {
        let key = name.to_ascii_lowercase();
        let file = self.ado_programs.get(&key)?;
        let file_key = file.file_key();
        if !self.ado_traced.contains(&key) {
            let entry = ExecutionTraceEntry {
                kind: TraceKind::DiskAdo,
                name: name.to_string(),
                source_path: Some(file.path.clone()),
                source_sha256: file.sha256.clone(),
            };
            if !self.execution_trace.contains(&entry) {
                self.execution_trace.push(entry);
            }
            self.ado_traced.insert(key);
        }
        Some(file_key.into())
    }

    /// Record that a Mata function ran ([`TraceKind::MataFn`]), identified by the lowercase hex
    /// SHA-256 of its source text.
    pub fn record_mata_fn_trace(
        &mut self,
        name: impl Into<String>,
        source_sha256: impl Into<String>,
    ) {
        self.record_trace(TraceKind::MataFn, name, None, source_sha256);
    }

    #[must_use]
    pub fn execution_trace(&self) -> &[ExecutionTraceEntry] {
        &self.execution_trace
    }

    pub fn clear_execution_trace(&mut self) {
        self.execution_trace.clear();
        self.ado_traced.clear();
        self.mata_vm.clear_trace_cache();
    }

    /// Snapshot of the capture groups recorded by the most recent regex match (`None` for an
    /// unmatched optional group).
    #[must_use]
    pub fn last_regex_captures(&self) -> Vec<Option<String>> {
        self.last_regex_captures.borrow().clone()
    }

    /// Capture group `index` (0 = whole match) from the most recent regex match.
    #[must_use]
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn last_regex_capture(&self, index: usize) -> Option<String> {
        self.note_refused();
        self.last_regex_captures
            .borrow()
            .get(index)
            .cloned()
            .flatten()
    }

    /// Replace the recorded regex capture groups. Takes `&self` so expression evaluation, which
    /// only borrows the session immutably, can record `regexm()` captures.
    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn set_last_regex_captures(&self, captures: Vec<Option<String>>) {
        let mut last = self.last_regex_captures.borrow_mut();
        // What each row has matched is noted outside of the session.
        if *last != captures {
            self.note_refused();
        }
        *last = captures;
    }

    /// `set seed #`.
    pub fn reseed_rng(&self, seed: u64) {
        self.note_refused_in_fit();
        self.rng.borrow_mut().reseed(seed, self.version_num());
    }

    /// Snapshot of the random-number generator (`c(seed)` / `c(rngstate)`).
    #[must_use]
    pub fn rng_state(&self) -> crate::runtime::rng::StataRng {
        self.note_rng_read();
        self.rng.borrow().clone()
    }

    /// Restore a generator snapshot (`set seed <statecode>`).
    pub fn set_rng_state(&self, state: crate::runtime::rng::StataRng) {
        *self.rng.borrow_mut() = state;
    }

    /// Runs `check`, which reads an expression and keeps no number of it: from a generator that
    /// every expression can draw from, and without using up random numbers.
    pub(crate) fn without_drawing<T>(&self, check: impl FnOnce() -> T) -> T {
        let before = self.rng.borrow().clone();
        self.select_rng(crate::runtime::rng::RngSetting::Mt64);
        let checked = check();
        if self.rng.borrow().has_moved_since(&before) {
            self.note_rng_read();
        }
        self.set_rng_state(before);
        checked
    }

    /// `c(rng)`.
    pub(crate) fn rng_setting(&self) -> crate::runtime::rng::RngSetting {
        self.rng.borrow().setting()
    }

    /// `set rng`. Black-box Stata 19.5: what a program or a do-file sets holds until it ends.
    pub(crate) fn select_rng(&self, setting: crate::runtime::rng::RngSetting) {
        self.rng.borrow_mut().select(setting);
    }

    /// The state of the random numbers of `sort` (`c(sortseed)`).
    #[must_use]
    pub fn sort_stream(&self) -> SortStream {
        self.sort_stream.get()
    }

    /// What a command that may start again has to put back. To take it is no use of it: most of these
    /// commands never look at it, and [`kept_fits`] should know.
    pub(crate) fn before_run(&self) -> BeforeRun {
        BeforeRun {
            random: self.rng.borrow().clone(),
            sort: self.sort_stream.unnoted().get(),
            last_match: self.last_regex_captures.unnoted().borrow().clone(),
        }
    }

    /// Puts back what a command has changed.
    pub(crate) fn start_again(&self, before: BeforeRun) {
        let now = self.before_run();
        self.set_rng_state(before.random);
        if now.sort != before.sort {
            self.set_sort_stream(before.sort);
        }
        if now.last_match != before.last_match {
            self.set_last_regex_captures(before.last_match);
        }
    }

    /// `set sortseed`.
    pub fn set_sort_stream(&self, stream: SortStream) {
        self.sort_stream.set(stream);
    }

    /// Lets only the next `left` searches of `ml` move the random numbers of `sort`, or all of them.
    /// Returns the limit that held before.
    pub(crate) fn limit_searches(&self, left: Option<usize>) -> Option<usize> {
        self.searches_left.replace(left)
    }

    /// How many more searches of `ml` count, see [`Self::limit_searches`].
    pub(crate) fn searches_left(&self) -> Option<usize> {
        self.searches_left.get()
    }

    /// The sort of 50 numbers in each search of `ml`.
    pub(crate) fn skip_search(&self) {
        let left = self.searches_left.get();
        if left != Some(0) {
            self.searches_left.set(left.map(|left| left - 1));
            self.skip_sort(50);
        }
    }

    /// Moves the random numbers of `sort` as if it had shuffled `rows` rows.
    pub(crate) fn skip_sort(&self, rows: usize) {
        self.move_sort_stream(rows, self.sort_stream.unnoted());
    }

    /// Nothing depends on where the numbers stand, so this is no look at them.
    fn move_sort_stream(&self, rows: usize, numbers: &Cell<SortStream>) {
        let mut stream = numbers.get();
        stream.skip_rows(rows);
        numbers.set(stream);
    }

    /// The order in which `sort` puts the rows `first..end`, or `None` where they are in order
    /// already. Rows with equal keys come as in Stata, or as they are when `stable`.
    pub(crate) fn sort_order(
        &self,
        key_indices: &[usize],
        first: usize,
        end: usize,
        stable: bool,
    ) -> Option<Vec<usize>> {
        self.sort_order_of(self.dataset(), key_indices, first, end, stable)
    }

    /// [`Self::sort_order`] for other data than those in memory.
    pub(crate) fn sort_order_of(
        &self,
        data: &StataDataset,
        key_indices: &[usize],
        first: usize,
        end: usize,
        stable: bool,
    ) -> Option<Vec<usize>> {
        let threads = self.processors();
        if stable {
            let order = data.sort_order_for_keys_with_threads(key_indices, first, end, threads)?;
            self.skip_sort(end - first);
            return Some(order);
        }
        let mut stream = self.sort_stream.get();
        let order = data.sort_order_with_ties(key_indices, first..end, &mut stream, threads)?;
        self.sort_stream.set(stream);
        Some(order)
    }

    /// Puts equal rows in the order that Stata gives them. `order` has all rows of `data`, sorted
    /// by the keys.
    pub(crate) fn place_ties(&self, data: &StataDataset, order: &mut [usize], keys: &[usize]) {
        let mut stream = self.sort_stream.get();
        let rows = 0..order.len();
        data.place_ties(order, keys, rows, &mut stream, self.processors());
        self.sort_stream.set(stream);
    }

    /// The order of all rows by `key_indices` at the end of a `sortpreserve` program, or `None`
    /// where they are in order already.
    pub(crate) fn order_of_added_rows(&self, key_indices: &[usize]) -> Option<Vec<usize>> {
        let data = self.dataset();
        let rows = data.n_obs();
        let mut order =
            data.sort_order_for_keys_with_threads(key_indices, 0, rows, self.processors())?;
        let mut stream = self.sort_stream.get();
        data.place_added_rows(&mut order, key_indices, &mut stream);
        self.sort_stream.set(stream);
        Some(order)
    }

    /// Whether the active RNG state supports native `mt64` draws without erroring.
    #[must_use]
    pub fn rng_is_supported(&self) -> bool {
        self.note_rng_read();
        self.rng.borrow().unsupported().is_none()
    }

    /// An error where [`Self::rng_is_supported`] is false, for commands that draw many numbers.
    pub(crate) fn check_rng(&self) -> Result<(), SessionError> {
        match self.rng_is_supported() {
            true => Ok(()),
            false => Err(SessionError::not_implemented(
                rustata_mata::stdlib::random::NO_DRAWS,
            )),
        }
    }

    /// Borrow dataset, RNG, and active `by` context simultaneously for zero-overhead bulk loops.
    pub(crate) fn with_dataset_and_rng_mut<R>(
        &mut self,
        f: impl FnOnce(
            &mut StataDataset,
            &mut crate::runtime::rng::StataRng,
            Option<&crate::runtime::expr::ByGroupContext>,
        ) -> R,
    ) -> R {
        let mut rng = self.rng.borrow_mut();
        self.note_read(watch::DATA);
        f(&mut self.dataset, &mut rng, self.by_group_context.as_ref())
    }

    /// Read-only dataset + mutable RNG + active `by` context for bulk `generate` / expression loops.
    pub(crate) fn with_dataset_ref_and_rng_mut<R>(
        &self,
        f: impl FnOnce(
            &StataDataset,
            &mut crate::runtime::rng::StataRng,
            Option<&crate::runtime::expr::ByGroupContext>,
        ) -> R,
    ) -> R {
        let mut rng = self.rng.borrow_mut();
        f(self.dataset(), &mut rng, self.by_group_context.as_ref())
    }

    /// Next `runiform()` variate.
    pub fn rng_uniform(&self) -> f64 {
        self.rng.borrow_mut().uniform()
    }

    /// Fills `out` with the next `runiform()` variates.
    pub(crate) fn rng_fill_uniform(&self, out: &mut [f64]) {
        self.rng.borrow_mut().fill_uniform(out);
    }

    /// The next number of [`rustata_mata::stdlib::random::fill`] (`None` from a generator state
    /// Rustata cannot reproduce).
    pub(crate) fn rng_variate(&self, name: &str, parameters: &[f64]) -> Option<f64> {
        self.rng.borrow_mut().variate(name, parameters)
    }

    /// Next raw 64-bit `mt64` output (`None` from a generator state Rustata cannot reproduce).
    pub fn rng_raw_u64(&self) -> Option<u64> {
        self.rng.borrow_mut().raw_u64()
    }

    /// Next `rnormal()` (standard normal) variate.
    pub fn rng_normal(&self) -> f64 {
        self.rng.borrow_mut().normal()
    }

    /// Fills `out` with the next `rnormal()` variates.
    pub(crate) fn rng_fill_normal(&self, out: &mut [f64]) {
        self.rng.borrow_mut().fill_normal(out);
    }

    /// Active `by`-group row restriction (masked per-group execution), if any.
    #[must_use]
    pub fn row_restriction(&self) -> Option<&RowRestriction> {
        self.row_restriction.as_ref()
    }

    /// Install (or clear) the `by`-group row restriction, returning the previous one.
    pub fn set_row_restriction(
        &mut self,
        restriction: Option<RowRestriction>,
    ) -> Option<RowRestriction> {
        std::mem::replace(&mut self.row_restriction, restriction)
    }

    /// The open `log using` files, in opening order.
    #[must_use]
    pub fn open_logs(&self) -> &[OpenLog] {
        &self.log_files
    }

    /// The open log called `name` (`<unnamed>` for the default log).
    #[must_use]
    pub fn open_log_named(&self, name: &str) -> Option<&OpenLog> {
        self.log_files.iter().find(|l| l.name == name)
    }

    /// Mutable access to the open log called `name` (`log on`/`log off`).
    pub fn open_log_named_mut(&mut self, name: &str) -> Option<&mut OpenLog> {
        self.log_files.iter_mut().find(|l| l.name == name)
    }

    /// A log writing to `path`, a file `log using` has just opened.
    pub(crate) fn new_log(&self, name: String, path: PathBuf, smcl: bool) -> OpenLog {
        let place = match &self.memory_fs {
            Some(fs) => log_file::LogPlace::Memory(fs.clone()),
            None => log_file::LogPlace::Disk(self.open_policy(&path).into_owned()),
        };
        OpenLog::new(name, path, smcl, place)
    }

    /// Start logging output to a new log (`log using`).
    pub fn open_log(&mut self, log: OpenLog) {
        for file in self.written_files.values() {
            file.share_with_log(&log.path);
        }
        self.log_files.push(log);
    }

    /// Bring the open logs' files up to date.
    pub(crate) fn sync_logs(&self) {
        for log in self.log_files.iter() {
            log.sync();
        }
    }

    /// Bring the open log at `path` up to date: a command may read its own open log. Other files
    /// need no write to the log's disk.
    pub(crate) fn sync_log_at(&self, path: &Path) {
        for log in self.log_files.iter().filter(|log| log.has_name_of(path)) {
            log.sync();
        }
    }

    /// [`Self::sync_logs`] at the end of a run: `r(603)`, once, for a log that cannot be written.
    pub(crate) fn end_run_logs(&self) -> Result<(), SessionError> {
        let results = self.log_files.iter().map(OpenLog::end_run);
        results.fold(Ok(()), Result::and)
    }

    /// Stop logging to the log called `name` (`log close name`), returning it.
    pub fn close_log_named(&mut self, name: &str) -> Option<OpenLog> {
        let idx = self.log_files.iter().position(|l| l.name == name)?;
        Some(self.log_files.remove(idx))
    }

    /// Stop logging everywhere (`log close _all`).
    pub fn close_all_logs(&mut self) -> Vec<OpenLog> {
        std::mem::take(&mut self.log_files)
    }

    #[cfg_attr(any(test, debug_assertions), track_caller)]
    pub fn clear_last_regex_captures(&self) {
        self.note_refused();
        self.last_regex_captures.borrow_mut().clear();
    }

    /// Active `by`-group context, if a `by`/`bysort` prefix is currently executing.
    #[must_use]
    pub fn by_group_context(&self) -> Option<&ByGroupContext> {
        self.by_group_context.as_ref()
    }

    /// Install (or clear with `None`) the active `by`-group context, returning the previous one so
    /// callers can restore it after the prefixed command finishes.
    pub fn set_by_group_context(
        &mut self,
        context: Option<ByGroupContext>,
    ) -> Option<ByGroupContext> {
        std::mem::replace(&mut self.by_group_context, context)
    }

    /// Return the active `putexcel set` target, if configured.
    #[must_use]
    pub fn putexcel_target(&self) -> Option<&crate::commands::excel::PutExcelTarget> {
        self.putexcel_target.as_ref()
    }

    /// Mutable access to the active `putexcel set` target.
    pub fn putexcel_target_mut(&mut self) -> &mut Option<crate::commands::excel::PutExcelTarget> {
        &mut self.putexcel_target
    }

    #[must_use]
    pub fn to_persisted_transcript(&self) -> PersistedTranscript {
        PersistedTranscript {
            schema_version: CURRENT_TRANSCRIPT_SCHEMA_VERSION.to_string(),
            session_incarnation_id: self.incarnation_id.clone(),
            session_id: self.session_id.clone(),
            working_directory: self.working_directory.clone(),
            entries: (*self.transcript).clone(),
        }
    }
}

/// Extract the saved dataset timestamp (`c(filedate)`) from the leading bytes of a `.dta` file.
///
/// Parses XML `.dta` headers (releases 117–120) strictly forward from byte 0 using exact release
/// field widths and `<byteorder>` (`LSF`/`MSF`), so dataset labels, variable labels,
/// characteristics, or string cells containing XML-like tags can never spoof `c(filedate)`.
/// Classic binary releases (113–115) read the fixed NUL-terminated 18-byte field at bytes 91..109.
fn extract_dta_header_timestamp(head: &[u8]) -> Option<String> {
    if let Some(rest) = head.strip_prefix(b"<stata_dta><header><release>") {
        let rel = rest.get(..3)?;
        let (k_len, n_len, lbl_len_bytes) = match rel {
            b"117" => (2usize, 4usize, 1usize),
            b"118" => (2usize, 8usize, 2usize),
            b"119" | b"120" => (4usize, 8usize, 2usize),
            _ => return None,
        };
        let rest = rest.get(3..)?.strip_prefix(b"</release><byteorder>")?;
        let bo = rest.get(..3)?;
        let is_le = match bo {
            b"LSF" => true,
            b"MSF" => false,
            _ => return None,
        };
        let rest = rest.get(3..)?.strip_prefix(b"</byteorder><K>")?;
        let rest = rest.get(k_len..)?.strip_prefix(b"</K><N>")?;
        let rest = rest.get(n_len..)?.strip_prefix(b"</N><label>")?;
        let (lbl_len, rest) = if lbl_len_bytes == 1 {
            let (&b, r) = rest.split_first()?;
            (usize::from(b), r)
        } else {
            let b0 = *rest.first()?;
            let b1 = *rest.get(1)?;
            let len = if is_le {
                u16::from_le_bytes([b0, b1])
            } else {
                u16::from_be_bytes([b0, b1])
            };
            (usize::from(len), rest.get(2..)?)
        };
        let rest = rest.get(lbl_len..)?.strip_prefix(b"</label><timestamp>")?;
        let (&ts_len_b, rest) = rest.split_first()?;
        let ts_len = usize::from(ts_len_b);
        let ts_bytes = rest.get(..ts_len)?;
        rest.get(ts_len..)?.strip_prefix(b"</timestamp></header>")?;
        if ts_len == 0 {
            return None;
        }
        // Preserve leading space on single-digit calendar days (e.g., `" 4 Nov 2026 09:05"`,
        // 17 chars) matching StataNow/SE 19.5; clip at NUL and trim only trailing spaces.
        let end = ts_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(ts_bytes.len());
        let s = std::str::from_utf8(&ts_bytes[..end])
            .ok()?
            .trim_end_matches(' ');
        return (!s.trim().is_empty()).then(|| s.to_string());
    }
    if matches!(head.first(), Some(113..=115)) && head.len() >= 109 {
        let raw = &head[91..109];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let s = std::str::from_utf8(&raw[..end]).ok()?.trim_end_matches(' ');
        return (!s.trim().is_empty()).then(|| s.to_string());
    }
    None
}

#[cfg(test)]
mod tempvar_tests {
    use super::*;
    use crate::dataset::{ColumnData, PackedDouble, StataVariable};

    fn session_with_var(name: &str) -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        let mut ds = StataDataset::with_obs(2);
        for var in ["k", name] {
            ds.add_variable(StataVariable::new(
                var,
                ColumnData::Double(
                    vec![PackedDouble::finite(1.0), PackedDouble::finite(1.0)].into(),
                ),
            ))
            .unwrap();
        }
        *session.dataset_mut() = ds;
        session
    }

    fn add_var(session: &mut StataSession, name: &str) {
        session
            .dataset_mut()
            .add_variable(StataVariable::new(
                name,
                ColumnData::Double(
                    vec![PackedDouble::finite(2.0), PackedDouble::finite(2.0)].into(),
                ),
            ))
            .unwrap();
    }

    /// `gen __000000 = 1`, then inside a call frame
    /// `preserve`, `drop __000000`, `tempvar t`: the tempvar never takes a name held by the
    /// preserved snapshot, and frame exit restores the caller's `__000000`.
    #[test]
    fn tempvar_skips_preserved_names_and_frame_exit_keeps_the_callers_variable() {
        let mut session = session_with_var("__000000");
        session.push_local_frame();
        session.preserve_dataset().unwrap();
        session.dataset_mut().remove_variable("__000000").unwrap();
        let t = session.allocate_tempvar();
        assert_ne!(
            t, "__000000",
            "a preserved snapshot's variable is never reused"
        );
        add_var(&mut session, &t);
        session.drop_local_frame();
        assert!(session.dataset().variable_index("__000000").is_some());
        assert!(session.dataset().variable_index(&t).is_none());
    }

    /// Frame exit drops tempvars from the working data BEFORE restoring, and from the restored
    /// snapshot only the tempvars the frame owned when it preserved.
    #[test]
    fn frame_exit_drops_only_owned_tempvars_from_the_restored_snapshot() {
        let mut session = session_with_var("x");
        session.push_local_frame();
        let before = session.allocate_tempvar();
        add_var(&mut session, &before);
        session.preserve_dataset().unwrap();
        let after = session.allocate_tempvar();
        add_var(&mut session, &after);
        session.drop_local_frame();
        let ds = session.dataset();
        assert!(ds.variable_index("x").is_some());
        assert!(
            ds.variable_index(&before).is_none(),
            "owned before preserve"
        );
        assert!(
            ds.variable_index(&after).is_none(),
            "created after preserve"
        );
    }
}

/// Revision-counter contract, driven end to end through `run_script`: in-place value
/// changes bump `dataset_revision` only, structural changes bump both counters, and neither
/// counter ever decreases or resets (including across `clear`, `use`, and `restore`).
#[cfg(test)]
mod revision_tests {
    use super::*;
    use rustata_mata::{ViewHandle, ViewKind, ViewRows};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Revisions {
        data: u64,
        structural: u64,
    }

    fn revisions(session: &StataSession) -> Revisions {
        Revisions {
            data: session.dataset_revision(),
            structural: session.structural_revision(),
        }
    }

    fn run(session: &mut StataSession, script: &str) {
        let outcome = session
            .run_script(script)
            .unwrap_or_else(|err| panic!("{script:?} failed: {err}"));
        assert_eq!(outcome.rc, 0, "{script:?}");
    }

    /// Run `script` and assert it changed cell values or metadata but not the structure.
    fn assert_in_place(session: &mut StataSession, script: &str) {
        let before = revisions(session);
        run(session, script);
        let after = revisions(session);
        assert!(
            after.data > before.data,
            "{script:?} must bump dataset_revision: {before:?} -> {after:?}"
        );
        assert_eq!(
            after.structural, before.structural,
            "{script:?} must not bump structural_revision"
        );
    }

    /// Run `script` and assert it bumped both counters.
    fn assert_structural(session: &mut StataSession, script: &str) {
        let before = revisions(session);
        run(session, script);
        let after = revisions(session);
        assert!(
            after.data > before.data && after.structural > before.structural,
            "{script:?} must bump both revisions: {before:?} -> {after:?}"
        );
    }

    /// Run `script` and assert it left both counters alone.
    fn assert_unchanged(session: &mut StataSession, script: &str) {
        let before = revisions(session);
        run(session, script);
        assert_eq!(revisions(session), before, "{script:?} must not bump");
    }

    fn session_in(dir: &Path) -> StataSession {
        let session = StataSession::new(dir);
        assert_eq!(
            revisions(&session),
            Revisions {
                data: 0,
                structural: 0
            }
        );
        session
    }

    #[test]
    fn replace_is_in_place_while_row_and_variable_changes_are_structural() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = session_in(dir.path());
        assert_structural(&mut s, "set obs 4");
        assert_structural(&mut s, "gen double x = 5 - _n");
        assert_structural(&mut s, "gen str3 name = \"abc\"");
        assert_structural(&mut s, "gen byte small = 1");

        // In-place value changes keep existing views valid.
        assert_in_place(&mut s, "replace x = x * 2");
        assert_in_place(&mut s, "replace x = 99 in 1");
        assert_in_place(&mut s, "replace name = \"zz\" in 2");
        // `replace` promoting storage within numeric (byte -> int) or within string
        // (str3 -> str6) storage is still an in-place change.
        assert_in_place(&mut s, "replace small = 1000 in 1");
        assert_in_place(&mut s, "replace name = \"longer\" in 3");
        // Metadata changes are dataset changes, not structural ones.
        assert_in_place(&mut s, "label variable x \"the x\"");
        assert_in_place(&mut s, "format x %9.2f");

        // Reading the data changes nothing.
        assert_unchanged(&mut s, "summarize x");
        assert_unchanged(&mut s, "display _N");
        // Estimation rewrites `e(sample)` but leaves the structure (and so views) intact.
        assert_structural(&mut s, "gen double y = 3 * x + _n");
        let before = revisions(&s);
        run(&mut s, "quietly regress y x");
        assert_eq!(revisions(&s).structural, before.structural, "regress");

        // Row order, row set, and variable set changes are structural.
        assert_structural(&mut s, "sort x");
        assert_structural(&mut s, "sort x");
        assert_structural(&mut s, "drop in 1");
        assert_structural(&mut s, "keep if x > -1000");
        assert_structural(&mut s, "set obs 6");
        assert_structural(&mut s, "rename name label_text");
        assert_structural(&mut s, "drop small");
        assert_structural(&mut s, "gen double whole = 1");
        assert_structural(&mut s, "compress whole");
        assert_structural(&mut s, "tostring whole, replace");
        assert_structural(&mut s, "order whole");
    }

    #[test]
    fn dataset_replacing_commands_are_structural_and_never_reset_the_counters() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = session_in(dir.path());
        run(
            &mut s,
            "set obs 3\ngen id = _n\ngen double v = _n * 10\nsave \"using_data\", replace",
        );
        let saved = revisions(&s);
        assert!(saved.data > 0 && saved.structural > 0);

        assert_structural(&mut s, "clear");
        let cleared = revisions(&s);
        assert!(cleared.data > saved.data && cleared.structural > saved.structural);
        assert_structural(&mut s, "use \"using_data\"");
        assert_structural(&mut s, "clear");
        run(&mut s, "set obs 3\ngen id = _n\ngen double w = 1");
        assert_structural(&mut s, "merge 1:1 id using \"using_data\"");
        assert_structural(&mut s, "drop _merge");
        assert_structural(&mut s, "append using \"using_data\"");
        assert_structural(&mut s, "collapse (sum) v, by(id)");
        run(
            &mut s,
            "clear\nset obs 2\ngen id = _n\ngen inc1 = 1\ngen inc2 = 2",
        );
        assert_structural(&mut s, "reshape long inc, i(id) j(year)");
        assert_structural(&mut s, "reshape wide inc, i(id) j(year)");

        // `preserve` changes nothing; `restore` replaces the dataset with the snapshot, and the
        // counters keep increasing even though the restored data is older.
        assert_unchanged(&mut s, "preserve");
        assert_in_place(&mut s, "replace inc1 = 7");
        assert_structural(&mut s, "restore");
        assert_unchanged(&mut s, "preserve");
        assert_structural(&mut s, "restore, preserve");
        assert_structural(&mut s, "restore");

        // A program's `preserve` is restored at frame exit: a structural change.
        run(&mut s, "program define tweak\npreserve\ndrop in 1\nend");
        assert_structural(&mut s, "tweak");
        assert!(revisions(&s).data > cleared.data);
    }

    #[test]
    fn direct_api_paths_are_tracked() {
        let mut s = session_in(&std::env::temp_dir());
        run(&mut s, "set obs 2\ngen double x = _n");

        // In-place cell write through `dataset_mut()`.
        let before = revisions(&s);
        s.dataset_mut()
            .set_cell(
                "x",
                0,
                crate::dataset::StataValue::Numeric(crate::dataset::StataNum::Finite(7.0)),
            )
            .unwrap();
        let after = revisions(&s);
        assert!(after.data > before.data);
        assert_eq!(after.structural, before.structural);

        // Wholesale assignment through `dataset_mut()` is a structural change.
        let before = revisions(&s);
        *s.dataset_mut() = StataDataset::with_obs(5);
        let after = revisions(&s);
        assert!(after.data > before.data && after.structural > before.structural);

        // `set_dataset` is structural even for a dataset with identical contents.
        let before = revisions(&s);
        let same = s.dataset().clone();
        s.set_dataset(same);
        let after = revisions(&s);
        assert!(after.data > before.data && after.structural > before.structural);

        // Explicit bumps for changes the dataset cannot observe.
        let before = revisions(&s);
        s.bump_dataset_revision();
        let after = revisions(&s);
        assert_eq!(after.data, before.data + 1);
        assert_eq!(after.structural, before.structural);
        s.bump_structural_revision();
        let last = revisions(&s);
        assert_eq!(last.data, after.data + 1);
        assert_eq!(last.structural, after.structural + 1);

        // Reading the counters is idempotent.
        assert_eq!(revisions(&s), last);
        assert_eq!(revisions(&s), last);
    }

    #[test]
    fn view_handles_stay_valid_across_replace_and_invalidate_on_structural_changes() {
        let mut s = session_in(&std::env::temp_dir());
        run(&mut s, "set obs 3\ngen double x = _n\ngen double y = -_n");
        let stamp = |s: &StataSession| {
            ViewHandle::new(
                s.structural_revision(),
                ViewKind::Numeric,
                vec![0, 1],
                vec!["x".into(), "y".into()],
                ViewRows::All(s.dataset().n_obs()),
            )
            .unwrap()
        };

        let view = stamp(&s);
        run(&mut s, "replace x = x + 100\nreplace y = 0 in 2");
        assert!(view.is_valid_for(s.structural_revision()));

        for script in [
            "drop in 1",
            "keep in 1/2",
            "sort y",
            "set obs 5",
            "gen double z = 1",
            "drop z",
            "rename y yy",
            "clear",
        ] {
            let view = stamp(&s);
            run(&mut s, script);
            assert!(
                !view.is_valid_for(s.structural_revision()),
                "{script:?} must invalidate existing views"
            );
            assert!(view.ensure_valid(s.structural_revision()).is_err());
        }
    }

    #[test]
    fn record_mata_fn_trace_records_a_mata_fn_entry() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.record_mata_fn_trace("mymean", "0123abcd");
        assert_eq!(
            s.execution_trace(),
            &[ExecutionTraceEntry {
                kind: TraceKind::MataFn,
                name: "mymean".to_string(),
                source_path: None,
                source_sha256: "0123abcd".to_string(),
            }]
        );
    }
}

#[cfg(all(test, unix))]
mod confinement_tests {
    use super::*;

    fn confined() -> (tempfile::TempDir, tempfile::TempDir, StataSession) {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(fs::canonicalize(root.path()).unwrap());
        session.set_workspace_policy(WorkspaceRootPolicy::confined(root.path()).unwrap());
        (root, outside, session)
    }

    /// A confined session's tempfiles live in a private `0700` directory, and a symbolic link
    /// (or any non-regular entry) planted at a tempfile name is never authorised.
    #[test]
    fn tempfiles_are_private_and_planted_symlinks_are_refused() {
        use std::os::unix::fs::PermissionsExt as _;
        let (_root, outside, mut session) = confined();
        let first = session.allocate_tempfile();
        let dir = first.parent().unwrap().to_path_buf();
        assert_ne!(dir, fs::canonicalize(std::env::temp_dir()).unwrap());
        assert_eq!(
            fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            session.authorize_path(&first, PathAccess::Write).unwrap(),
            first
        );
        let dta = first.with_extension("000001.dta");
        assert!(session.authorize_path(&dta, PathAccess::Write).is_ok());

        let planted = session.allocate_tempfile();
        let target = outside.path().join("stolen.dta");
        std::os::unix::fs::symlink(&target, &planted).unwrap();
        let err = session
            .authorize_path(&planted, PathAccess::Write)
            .unwrap_err();
        assert_eq!(err.rc(), WORKSPACE_DENIED_RC);
        assert!(
            session
                .open_write_confined(&planted, WriteMode::Truncate)
                .is_err()
        );
        session.run_script("set obs 1\ngenerate x = 1").unwrap();
        let save = session.save_dta_path(&planted, true);
        assert!(save.is_err());
        assert!(
            !target.exists(),
            "nothing was written through the planted link"
        );

        // The same name in the SHARED temp directory is not a session tempfile.
        let shared = std::env::temp_dir().join(first.file_name().unwrap());
        assert!(session.authorize_path(&shared, PathAccess::Write).is_err());

        // The private directory goes away with the session.
        drop(session);
        assert!(!dir.exists());
    }

    /// Exactly the names of live `tempfile`s, and those with something behind a further dot, in
    /// the private directory itself.
    #[test]
    fn only_names_of_live_tempfiles_are_authorised() {
        let (_root, _outside, mut session) = confined();
        let first = session.allocate_tempfile();
        let dir = first.parent().unwrap().to_path_buf();
        let name = first.file_name().unwrap().to_str().unwrap().to_string();
        session.push_local_frame();
        let inner = session.allocate_tempfile();
        for _ in 0..50 {
            session.allocate_tempfile();
        }
        let stem = name.strip_suffix("000001").unwrap();
        let allowed = |session: &StataSession, name: &str| {
            let path = dir.join(name);
            session.authorize_path(&path, PathAccess::Write).is_ok()
        };
        for good in [
            name.clone(),
            format!("{name}."),
            format!("{name}.dta"),
            format!("{name}.dta.bak"),
            format!("{name}..dta"),
            format!("{name}.é"),
            format!("{stem}000002"),
            format!("{stem}000052.gph"),
        ] {
            assert!(allowed(&session, &good), "{good}");
        }
        for bad in [
            stem.to_string(),
            stem.trim_end_matches('.').to_string(),
            format!("{stem}00000"),
            format!("{stem}0000011"),
            format!("{name}x.dta"),
            format!("{name}_1"),
            format!("{stem}000053"),
            format!("{stem}1.000001"),
            format!(".{name}"),
            format!("x{name}"),
            format!("{name}.d/x"),
            format!("{name}/../{stem}000099"),
            "..x".to_string(),
            "other.dta".to_string(),
        ] {
            assert!(!allowed(&session, &bad), "{bad}");
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::ffi::OsStrExt as _;
            let mut raw = name.clone().into_bytes();
            raw.extend(b".\xff");
            let path = dir.join(std::ffi::OsStr::from_bytes(&raw));
            assert!(session.authorize_path(&path, PathAccess::Write).is_ok());
        }
        // A program's own files are gone when it ends.
        session.drop_local_frame();
        assert!(session.authorize_path(&inner, PathAccess::Write).is_err());
        assert!(allowed(&session, &name));
        // A folder at the name is none of them.
        fs::create_dir(&first).unwrap();
        assert!(!allowed(&session, &name));
        assert!(!allowed(&session, &format!("{name}/x")));
    }

    /// `file write` writes through the descriptor `file open` opened.
    #[test]
    fn file_write_never_reopens_the_handle_path() {
        let (root, outside, mut session) = confined();
        let root = fs::canonicalize(root.path()).unwrap();
        fs::create_dir(root.join("sub")).unwrap();
        session
            .run_script("file open h using \"sub/log.txt\", write")
            .unwrap();
        fs::rename(root.join("sub"), root.join("moved")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("sub")).unwrap();
        session
            .run_script("file write h \"one\"\nfile write h \"two\"\nfile close h")
            .unwrap();
        assert_eq!(
            fs::read_to_string(root.join("moved/log.txt")).unwrap(),
            "onetwo"
        );
        assert!(!outside.path().join("log.txt").exists());
        // Without `replace` an existing file is refused atomically (`r(602)`).
        let err = session
            .run_script("file open g using \"moved/log.txt\", write")
            .unwrap_err();
        assert_eq!(err.rc(), 602);
    }

    #[test]
    fn a_leading_tilde_leaves_neither_the_workspace_root_nor_a_memory_file_system() {
        let Some(home) = crate::state_root::user_home().map(PathBuf::from) else {
            return;
        };
        let work = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(work.path());
        assert_eq!(session.lexical_path("~/m21/a.dta"), home.join("m21/a.dta"));
        assert_eq!(session.lexical_path("~"), home);
        // A path that does not come from Stata text is the name of a file.
        assert_eq!(session.resolve_os_path("~/a"), work.path().join("~/a"));

        session.set_workspace_policy(WorkspaceRootPolicy::confined(work.path()).unwrap());
        session.run_script("set obs 1\ngen x = 1").unwrap();
        for command in [
            "save \"~/m21_none/a.dta\", replace",
            "use \"~/m21_none/a.dta\", clear",
            "mkdir \"~/m21_none\"",
            "cd \"~\"",
            "mata: chdir(\"~\")",
            "mata: chdir(\"\")",
            "mata: _ = _mkdir(\"~/m21_none\")",
        ] {
            let err = session.run_script(command).expect_err(command);
            assert_eq!(err.rc(), 603, "{command}: {err}");
            assert!(err.to_string().contains(WORKSPACE_DENIED_PREFIX), "{err}");
        }
        let fopen = "mata: fopen(\"~/m21_none/a.txt\", \"w\")";
        assert_eq!(session.run_script(fopen).unwrap_err().rc(), 603);
        assert_eq!(fs::read_dir(work.path()).unwrap().count(), 0);
        assert!(!home.join("m21_none").exists());

        let memory = StataSession::with_memory_fs("m21", MemoryFs::new());
        for raw in ["~", "~/a.dta"] {
            let inside = memory.working_directory().join(raw);
            assert_eq!(memory.lexical_path(raw), inside);
        }
    }

    /// Without `HOME`, as on Windows. The commands run in a process of their own, so that no other
    /// test sees its environment.
    #[test]
    fn file_commands_expand_a_leading_tilde_to_userprofile() {
        const CHILD: &str = "RUSTATA_TEST_TILDE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let home = tempfile::tempdir().unwrap();
            let test =
                "session::confinement_tests::file_commands_expand_a_leading_tilde_to_userprofile";
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([test, "--exact", "--nocapture"])
                .env_remove("HOME")
                .env("USERPROFILE", home.path())
                .env(CHILD, "1")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&child.stderr);
            assert!(child.status.success(), "{text}");
            for name in ["a.dta", "es.ster", "t.tex", "made/b.csv", "f.txt"] {
                assert!(home.path().join(name).is_file(), "{name}");
            }
            return;
        }
        let work = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(work.path());
        let script = r#"
set obs 9
gen x = _n
gen y = mod(_n, 4)
save "~/a.dta"
use "~/a.dta", clear
regress y x
estimates save "~/es"
estimates use "~/es"
esttab using "~/t.tex"
esttab using "~/t.tex", append
mata: fclose(fopen("~/f.txt", "w"))
* The function of expressions reads the text as it is; the Mata function does not.
assert !fileexists("~/f.txt")
mata: assert(fileexists("~/f.txt"))
mkdir "~/made"
cd "~/made"
export delimited using "b.csv"
mata: chdir("~")
confirm file "made/b.csv"
cd "~/made"
mata: chdir("")
confirm file "made/b.csv"
"#;
        session.run_script(script).unwrap();
        assert_eq!(fs::read_dir(work.path()).unwrap().count(), 0);
    }

    #[test]
    fn ado_sysdirs_from_env_isolates_rustata_plus_from_stata_home_ado_plus() {
        use std::ffi::OsString;

        let home_only = AdoSysdirs::from_env_with(|var| match var {
            "HOME" => Some(OsString::from("/tmp/example-home")),
            _ => None,
        });
        assert_eq!(
            home_only.plus,
            Some(PathBuf::from("/tmp/example-home/.rustata/ado/plus"))
        );
        assert_eq!(
            home_only.personal,
            Some(PathBuf::from("/tmp/example-home/.rustata/ado/personal"))
        );
        assert_eq!(
            home_only.oldplace,
            Some(PathBuf::from("/tmp/example-home/.rustata/ado"))
        );
        assert_ne!(
            home_only.plus,
            Some(PathBuf::from("/tmp/example-home/ado/plus")),
            "default PLUS must never point at Stata's ~/ado/plus"
        );

        let xdg = AdoSysdirs::from_env_with(|var| match var {
            "HOME" => Some(OsString::from("/tmp/example-home")),
            "XDG_DATA_HOME" => Some(OsString::from("/tmp/xdg-data")),
            _ => None,
        });
        assert_eq!(
            xdg.plus,
            Some(PathBuf::from("/tmp/xdg-data/rustata/ado/plus"))
        );

        let explicit = AdoSysdirs::from_env_with(|var| match var {
            "HOME" => Some(OsString::from("/tmp/example-home")),
            "XDG_DATA_HOME" => Some(OsString::from("/tmp/xdg-data")),
            RUSTATA_ADO_HOME_ENV => Some(OsString::from("/tmp/custom-ado")),
            _ => None,
        });
        assert_eq!(explicit.plus, Some(PathBuf::from("/tmp/custom-ado/plus")));
        assert_eq!(
            explicit.personal,
            Some(PathBuf::from("/tmp/custom-ado/personal"))
        );
        assert_eq!(explicit.oldplace, Some(PathBuf::from("/tmp/custom-ado")));

        // Windows sets `USERPROFILE`, not `HOME`; `HOME` wins when a shell sets both.
        let windows = AdoSysdirs::from_env_with(|var| {
            (var == "USERPROFILE").then(|| OsString::from("/tmp/example-profile"))
        });
        assert_eq!(
            windows.plus,
            Some(PathBuf::from("/tmp/example-profile/.rustata/ado/plus"))
        );
        let both = AdoSysdirs::from_env_with(|var| match var {
            "HOME" => Some(OsString::from("/tmp/example-home")),
            "USERPROFILE" => Some(OsString::from("/tmp/example-profile")),
            _ => None,
        });
        assert_eq!(both, home_only);

        let empty = AdoSysdirs::from_env_with(|_| None);
        assert_eq!(empty, AdoSysdirs::default());
    }

    #[test]
    fn slashes_in_windows_verbatim_paths_become_separators() {
        assert_eq!(
            verbatim_with_backslashes(r"\\?\C:\Users\a\.rustata\ado\plus/d/x.ado").as_deref(),
            Some(r"\\?\C:\Users\a\.rustata\ado\plus\d\x.ado")
        );
        // `..` becomes a component of its own, which the workspace policy then judges.
        assert_eq!(
            verbatim_with_backslashes(r"\\?\C:\plus/../x.ado").as_deref(),
            Some(r"\\?\C:\plus\..\x.ado")
        );
        for unchanged in [r"\\?\C:\plus\d\x.ado", "C:/plus/d/x.ado", "/tmp/a/b"] {
            assert_eq!(verbatim_with_backslashes(unchanged), None, "{unchanged}");
        }
    }

    #[test]
    fn stored_estimate_checkpoint_preserves_slot_holes_custom_sample_var_and_guardrails() {
        let mut s = StataSession::new(std::env::temp_dir());
        s.run_script(
            r#"
clear all
set obs 20
gen int g = ceil(_n / 5)
gen int cl = ceil(_n / 10)
gen double x = _n * 0.25
gen double y = 1 + 2 * x + g + 0.1 * sin(_n)
gen int trials = 5
gen int succ = mod(_n, 5)
gen double _est_m_cust = 42

* Create a hole between occupied slots (`m1`, [hole], `m3`) plus a custom `varname()` slot.
quietly regress y x if _n <= 10
estimates store m1
quietly regress y x if _n <= 12
estimates store m2
quietly regress y x if _n <= 14
estimates store m3
estimates drop m2
quietly regress y x if _n <= 15
_estimates hold m_cust, estimates varname(custom_samp)
"#,
        )
        .unwrap();

        // Slot `m_cust` reuses the first free hole (`m1 m_cust m3`); now drop `m_cust`? No,
        // drop `m1` to create a live hole `[None, Some("m_cust"), Some("m3")]` for checkpointing!
        s.run_script("estimates drop m1").unwrap();
        let bytes = serde_json::to_vec(&s.export_checkpoint()).unwrap();
        let decoded: SessionCheckpoint = serde_json::from_slice(&bytes).unwrap();
        let mut s2 = StataSession::new(std::env::temp_dir());
        s2.restore_checkpoint(decoded, |part| s.export_checkpoint_part(part))
            .unwrap();
        assert_eq!(
            *s2.stored_estimate_slots,
            vec![None, Some("m_cust".to_string()), Some("m3".to_string())]
        );
        // Storing a new model fills slot 0 (`n1 m_cust m3`).
        s2.run_script("quietly regress y x if _n <= 8\nestimates store n1")
            .unwrap();
        assert_eq!(s2.stored_estimate_names(), &["n1", "m_cust", "m3"]);
        // Unholding `m_cust` restores its 15-row sample from `custom_samp`, drops `custom_samp`,
        // and leaves the colliding user variable `_est_m_cust == 42` completely intact.
        s2.run_script("_estimates unhold m_cust\ncount if e(sample)\nscalar sn = r(N)")
            .unwrap();
        assert_eq!(
            s2.scalar("sn"),
            Some(&crate::session::StataScalar::Float(15.0))
        );
        assert!(s2.dataset().variable("custom_samp").is_none());
        let guard = s2
            .dataset()
            .variable("_est_m_cust")
            .expect("_est_m_cust must remain intact");
        assert_eq!(
            guard.data().get_num(0),
            Some(crate::dataset::StataNum::Finite(42.0))
        );

        // `reghdfe ..., robust cluster()` must still reject with r(198).
        let err_rhd = s2
            .run_script("reghdfe y x, absorb(g) robust cluster(cl)")
            .unwrap_err();
        assert_eq!(err_rhd.rc(), 198);

        // `margins` after unsupported GLM links/denominators must fail closed with r(199).
        let err_clog = s2
            .run_script(
                "gen byte yb = mod(_n, 3) == 0\nquietly glm yb x, family(binomial) link(cloglog)\nmargins, dydx(x)",
            )
            .unwrap_err();
        assert_eq!(err_clog.rc(), 199);
        let err_binom_n = s2
            .run_script("quietly glm succ x, family(binomial trials) link(logit)\nmargins, dydx(x)")
            .unwrap_err();
        assert_eq!(err_binom_n.rc(), 199);

        // `margins` after absorbed `ppmlhdfe` fails closed with r(199) instead of dropping FE.
        let err_ppml_fe = s2
            .run_script("gen int yc = mod(_n, 4) + 1\nquietly ppmlhdfe yc x, absorb(g)\nmargins")
            .unwrap_err();
        assert_eq!(err_ppml_fe.rc(), 199);

        // Subnormal extreme tails (`1e-320`) never panic and stay finite.
        s2.run_script(
            "scalar s_t5_320 = invttail(5, 1e-320)\nscalar s_f22_200 = invFtail(2, 2, 1e-200)",
        )
        .unwrap();
        assert!(matches!(
            s2.scalar("s_t5_320"),
            Some(crate::session::StataScalar::Float(v)) if v.is_finite() && *v > 1e60
        ));
        assert!(matches!(
            s2.scalar("s_f22_200"),
            Some(crate::session::StataScalar::Float(v)) if v.is_finite() && *v > 1e199
        ));
    }

    #[test]
    fn retained_plot_memory_is_bounded_and_preserves_current_plot() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = StataSession::new(dir.path());
        let outcome = s
            .run_script(
                r#"
clear
set obs 10
gen double x = _n
gen double y = x * 2
forvalues i = 1/600 {
    quietly scatter y x, name(G`i', replace) nodraw
}
"#,
            )
            .unwrap();
        assert_eq!(outcome.rc, 0);
        assert_eq!(
            s.plots().len(),
            MAX_RETAINED_PLOTS,
            "retained plot list must be capped at MAX_RETAINED_PLOTS"
        );
        assert!(
            s.plots().iter().any(|p| p.name.as_deref() == Some("G600")),
            "most recent plot must be retained after eviction"
        );
        assert!(
            !s.plots().iter().any(|p| p.name.as_deref() == Some("G1")),
            "oldest plots must be evicted once MAX_RETAINED_PLOTS is exceeded"
        );
        assert_eq!(s.current_plot_name(), Some("G600"));
    }

    #[test]
    fn rdplot_updates_displayed_and_current_graph_for_export_and_display() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = StataSession::new(dir.path());
        // 1. Standalone `rdplot` with no prior graph must install displayed/current plot so
        // `graph export` succeeds (rc 0) instead of failing with r(601).
        let out1 = s
            .run_script(
                r#"
clear
set obs 120
gen double x = sin(_n * 1.7) + _n / 60
gen double y = 1 + 0.8 * x + sin(_n * 12.9898)
rdplot y x, c(1)
graph export "rdp_alone.svg", replace
"#,
            )
            .unwrap();
        assert_eq!(out1.rc, 0);
        let svg_alone = std::fs::read_to_string(dir.path().join("rdp_alone.svg")).unwrap();
        assert!(svg_alone.contains("Regression function fit"));
        assert_eq!(s.current_plot_name(), Some("Graph"));
        assert_eq!(
            s.displayed_plot()
                .and_then(|p| p.metadata.get("command"))
                .and_then(|v| v.as_str()),
            Some("rdplot")
        );

        // 2. `rdplot` after an earlier `scatter` must supersede the displayed figure so
        // `graph export` writes the RDP figure rather than `FIRST`.
        let out2 = s
            .run_script(
                r#"
scatter y x, title("FIRST")
rdplot y x, c(1) graph_options(title("RDP"))
graph export "rdp_after_scatter.svg", replace
"#,
            )
            .unwrap();
        assert_eq!(out2.rc, 0);
        let svg_after = std::fs::read_to_string(dir.path().join("rdp_after_scatter.svg")).unwrap();
        assert!(!svg_after.contains("FIRST"));
        assert!(svg_after.contains("Regression function fit"));

        // 3. `rdplot` after a named graph must update `current_plot_name` to `"Graph"` so bare
        // `graph display` shows the RDP plot rather than the earlier named graph.
        let out3 = s
            .run_script(
                r#"
scatter y x, name(GA, replace) title("NAMED_GA")
rdplot y x, c(1)
graph display
graph export "rdp_after_named.svg", replace
"#,
            )
            .unwrap();
        assert_eq!(out3.rc, 0);
        let svg_named = std::fs::read_to_string(dir.path().join("rdp_after_named.svg")).unwrap();
        assert!(!svg_named.contains("NAMED_GA"));
        assert!(svg_named.contains("Regression function fit"));
        assert_eq!(s.current_plot_name(), Some("Graph"));
    }

    #[test]
    fn dta_header_timestamp_forward_parser_resists_spoofing() {
        fn build_xml_header(
            release: &[u8; 3],
            byteorder: &[u8; 3],
            label: &[u8],
            timestamp: &[u8],
            trailer: &[u8],
        ) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"<stata_dta><header><release>");
            out.extend_from_slice(release);
            out.extend_from_slice(b"</release><byteorder>");
            out.extend_from_slice(byteorder);
            out.extend_from_slice(b"</byteorder><K>");
            let k_len = if release == b"119" || release == b"120" {
                4
            } else {
                2
            };
            out.extend(std::iter::repeat_n(0u8, k_len));
            out.extend_from_slice(b"</K><N>");
            let n_len = if release == b"117" { 4 } else { 8 };
            out.extend(std::iter::repeat_n(0u8, n_len));
            out.extend_from_slice(b"</N><label>");
            if release == b"117" {
                out.push(label.len() as u8);
            } else {
                let len_u16 = label.len() as u16;
                if byteorder == b"LSF" {
                    out.extend_from_slice(&len_u16.to_le_bytes());
                } else {
                    out.extend_from_slice(&len_u16.to_be_bytes());
                }
            }
            out.extend_from_slice(label);
            out.extend_from_slice(b"</label><timestamp>");
            out.push(timestamp.len() as u8);
            out.extend_from_slice(timestamp);
            out.extend_from_slice(b"</timestamp></header>");
            out.extend_from_slice(trailer);
            out
        }

        let spoof = b"<timestamp>\x1101 Jan 1999 00:00</timestamp></header><map>";
        let real_ts = b"21 Dec 2026 10:40";

        // v117, v118, v119 across both LSF and MSF byteorders with spoofed label AND spoofed payload
        for rel in [b"117", b"118", b"119"] {
            for bo in [b"LSF", b"MSF"] {
                let bytes = build_xml_header(rel, bo, spoof, real_ts, spoof);
                assert_eq!(
                    extract_dta_header_timestamp(&bytes).as_deref(),
                    Some("21 Dec 2026 10:40"),
                    "release {} byteorder {} must extract real header timestamp",
                    std::str::from_utf8(rel).unwrap(),
                    std::str::from_utf8(bo).unwrap(),
                );
                // Empty header timestamp must return None even when payload contains spoofed tag
                let empty_ts = build_xml_header(rel, bo, spoof, b"", spoof);
                assert_eq!(
                    extract_dta_header_timestamp(&empty_ts),
                    None,
                    "empty header timestamp must not be spoofed by trailing payload"
                );
            }
        }

        // Classic binary v114 / v115 headers (bytes 91..109 NUL-terminated), including single-digit
        // calendar days that preserve Stata's leading space (`" 4 Nov 2026 09:05"`, 17 chars).
        let single_day_ts = b" 4 Nov 2026 09:05";
        let xml_single = build_xml_header(b"118", b"LSF", spoof, single_day_ts, spoof);
        assert_eq!(
            extract_dta_header_timestamp(&xml_single).as_deref(),
            Some(" 4 Nov 2026 09:05")
        );
        for rel in [114u8, 115u8] {
            let mut bin = vec![0u8; 128];
            bin[0] = rel;
            bin[91..91 + real_ts.len()].copy_from_slice(real_ts);
            assert_eq!(
                extract_dta_header_timestamp(&bin).as_deref(),
                Some("21 Dec 2026 10:40")
            );
            let mut bin_single = vec![0u8; 128];
            bin_single[0] = rel;
            bin_single[91..91 + single_day_ts.len()].copy_from_slice(single_day_ts);
            assert_eq!(
                extract_dta_header_timestamp(&bin_single).as_deref(),
                Some(" 4 Nov 2026 09:05")
            );
        }

        // End-to-end fresh-session `fs_read_dta` on a real v118 `.dta` whose on-disk `<timestamp>`
        // is populated and whose variable label + string cell contain a spoofed `<timestamp>` tag.
        let dir = tempfile::tempdir().unwrap();
        let dta_path = dir.path().join("ext_spoof.dta");
        let mut writer = StataSession::new(dir.path());
        writer
            .run_script(
                r#"
clear
set obs 1
gen double x = 42
local sp = "<timestamp>" + char(17) + "01 Jan 1999 00:00</timestamp></header><map>"
label variable x "`sp'"
gen str80 s = "`sp'"
save "ext_spoof.dta", replace
"#,
            )
            .unwrap();

        // Patch the deterministic empty `<timestamp>\x00</timestamp>` written by Rustata into a
        // real Stata-style 17-byte header timestamp and verify a fresh session (empty
        // `saved_dta_filedates`) reads the real header timestamp rather than the spoofed payload.
        let raw = fs::read(&dta_path).unwrap();
        let needle = b"<timestamp>\x00</timestamp></header>";
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("v118 header timestamp tag");
        let mut patched = Vec::with_capacity(raw.len() + real_ts.len());
        patched.extend_from_slice(&raw[..pos]);
        patched.extend_from_slice(b"<timestamp>");
        patched.push(real_ts.len() as u8);
        patched.extend_from_slice(real_ts);
        patched.extend_from_slice(b"</timestamp></header>");
        patched.extend_from_slice(&raw[pos + needle.len()..]);
        // Update `<map>` offsets (14 little-endian u64 values right after `<map>`) by +real_ts.len()
        // for all entries after index 0 (header starts at 0, map+all later sections shifted).
        let map_tag = b"<map>";
        let map_pos = patched
            .windows(map_tag.len())
            .position(|w| w == map_tag)
            .expect("v118 <map> tag")
            + map_tag.len();
        let delta = real_ts.len() as u64;
        for idx in 1..14usize {
            let off = map_pos + idx * 8;
            let val = u64::from_le_bytes(patched[off..off + 8].try_into().unwrap());
            patched[off..off + 8].copy_from_slice(&(val + delta).to_le_bytes());
        }
        fs::write(&dta_path, &patched).unwrap();

        let mut reader = StataSession::new(dir.path());
        reader
            .run_script(
                r#"
use "ext_spoof.dta", clear
scalar ok_fd = (`"`c(filedate)'"' == "21 Dec 2026 10:40") & (`"$S_FNDATE"' == "21 Dec 2026 10:40")
"#,
            )
            .unwrap();
        assert_eq!(
            reader.scalar("ok_fd"),
            Some(&crate::session::StataScalar::Float(1.0)),
            "fresh session must read real header timestamp and ignore spoofed varlabel/str cell"
        );
    }
}
