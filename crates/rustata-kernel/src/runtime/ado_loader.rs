//! Disk `.ado` program loader, ado-path management (`adopath`, `discard`), and the ado-file
//! programming commands (`syntax`, `gettoken`, `tokenize`, `marksample`, `markout`, `mark`,
//! `confirm`).
//!
//! The dispatcher calls [`try_autoload`] for every command word that is neither built in nor a
//! session-defined program. The loader searches the permitted ado path (`.` -> `PERSONAL` ->
//! `PLUS` -> `OLDPLACE` plus directories added with `adopath +`/`adopath ++`), checking each
//! directory for `<command>.ado` and then the letter subdirectory `<letter>/<command>.ado`
//! (`_/` for names that do not start with a letter). StataCorp `BASE`/`SITE`/`UPDATES`
//! installation directories are never searched, even when added explicitly. The letter layout
//! is exactly what `ssc` / `net install` (`commands::pkg_mirror`) write into the managed `PLUS`
//! directory, so installed packages are found by a fresh session; natively dispatched commands
//! never reach the loader, so a version-probe companion `.ado` on `PLUS` is only ever seen by
//! `which` (see [`exec_which`]) and never shadows the native implementation.
//!
//! A found file is parsed (not executed): every `program define` block becomes a program; the
//! program named after the file is registered on the session with its provenance (absolute
//! path + SHA-256 of the file bytes) and the other programs stay private to the file. Top-level
//! `mata` blocks run once at load time (see `runtime::mata_runtime::run_ado_mata`): the Mata
//! functions they define are private to the file and tagged with its SHA-256, so every call
//! records a [`TraceKind::MataFn`] entry. Every invocation of an autoloaded program records a
//! [`TraceKind::DiskAdo`] execution-trace entry (see `runtime::exec_user_program`).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::dataset::ts_ops::{BoundTsRef, TsReader};
use crate::dataset::{
    ColumnData, PackedByte, PackedCol, PackedDouble, PackedNum, StataNum, StataStorageType,
    StataValue, StataVariable,
};
use crate::estimation::postest::{MATRIX_SCALAR_FUNCS, split_top_commas};
use crate::runtime::expr::{Expr, eval_expr, eval_numeric_bound, parse_expr};
use crate::runtime::source::is_valid_stata_name;
use crate::session::{
    AdoPathEntry, AdoProvenance, ProgramClass, ProgramLine, SessionError, StataScalar,
    StataSession, TraceKind, UserProgram,
};

/// Lowercase hex SHA-256 of `bytes` (the digest recorded in execution-trace entries).
#[must_use]
pub fn source_sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Record that disk `.ado` program `name` (loaded from `source_path` with contents `source`)
/// executed in `session`.
pub fn record_disk_ado_trace(
    session: &mut StataSession,
    name: &str,
    source_path: Option<PathBuf>,
    source: &[u8],
) {
    session.record_trace(
        TraceKind::DiskAdo,
        name,
        source_path,
        source_sha256_hex(source),
    );
}

pub(crate) mod absent;

// =============================================================================================
// Symlink-safe file access
// =============================================================================================

/// Descriptor-relative, symlink-refusing file reads (no `libc` dependency: the few syscalls are
/// declared directly). The trusted root is opened as an owned directory descriptor
/// (`O_RDONLY | O_DIRECTORY | O_CLOEXEC`); every component below it is opened with
/// `openat(dirfd, component, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_DIRECTORY)` and the leaf with
/// `openat(dirfd, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)`; the leaf must `fstat`
/// as a regular file; on Linux its real path (`/proc/self/fd/<fd>`) must lie inside the real
/// root and pass the caller's clean-room check BEFORE any byte is read; the bytes are then read
/// from that same descriptor. No path is ever re-resolved between check and use.
pub mod safe_open {
    use std::fs::{self, File};
    use std::io::{self, Read};
    use std::path::{Component, Path, PathBuf};

    fn denied(message: String) -> io::Error {
        io::Error::new(io::ErrorKind::PermissionDenied, message)
    }

    /// Lexically normalize `path` (drop `.`, resolve `..` against earlier components).
    #[must_use]
    pub fn lexical_normalize(path: &Path) -> PathBuf {
        let mut out = PathBuf::new();
        for component in path.components() {
            match component {
                Component::CurDir => {}
                // A `..` with nothing before it but other `..` stays.
                Component::ParentDir if out.file_name().is_none() => out.push(".."),
                Component::ParentDir => {
                    out.pop();
                }
                other => out.push(other.as_os_str()),
            }
        }
        out
    }

    /// Split `path` into its STABLE prefix — the root / prefix components and the leading
    /// components that no later `..` pops — and the remainder, which must be resolved
    /// VERBATIM, component by component with `..` included. It is never lexically normalised:
    /// `missing/../x` exists only when `missing` is a real directory, and `link/..` is the
    /// parent of the link's TARGET. A path without `..` is all stable prefix (empty remainder).
    #[must_use]
    pub fn split_stable_prefix(path: &Path) -> (PathBuf, PathBuf) {
        let comps: Vec<Component<'_>> = path
            .components()
            .filter(|c| !matches!(c, Component::CurDir))
            .collect();
        let fixed = comps
            .iter()
            .take_while(|c| matches!(c, Component::Prefix(_) | Component::RootDir))
            .count();
        let mut depth = 0usize;
        let mut stable: Option<usize> = None;
        for component in &comps[fixed..] {
            if matches!(component, Component::ParentDir) {
                depth = depth.saturating_sub(1);
                stable = Some(stable.map_or(depth, |s| s.min(depth)));
            } else {
                depth += 1;
            }
        }
        let keep = fixed + stable.unwrap_or(comps.len() - fixed);
        let base: PathBuf = comps[..keep].iter().collect();
        let rest: PathBuf = comps[keep..].iter().collect();
        (base, rest)
    }

    /// `true` when the remainder of `path` after its stable prefix contains `..`, so it
    /// must be resolved verbatim.
    #[must_use]
    pub fn needs_verbatim_walk(path: &Path) -> bool {
        split_stable_prefix(path)
            .1
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    }

    /// Open directory `path` resolving it VERBATIM.
    ///
    /// - When the stable prefix ([`split_stable_prefix`]) of `path` lies beneath (or is) `anchor`,
    ///   the stable prefix and then the remainder are walked from `anchor`'s descriptor.
    /// - Otherwise the stable prefix is opened as a trusted base, unless `confine` is set, which
    ///   refuses it; the remainder is then walked from that base.
    /// - Every walked component, `..` included, is opened with `openat(..., O_NOFOLLOW |
    ///   O_DIRECTORY)`, and `inspect` sees every opened directory.
    ///
    /// So a missing or symlinked component before a `..` fails the walk, exactly as no
    /// directory exists there for the walk to enter. `path` must be absolute.
    pub fn open_dir_verbatim(
        anchor: &Path,
        path: &Path,
        confine: bool,
        inspect: &dyn Fn(&Path) -> io::Result<()>,
    ) -> io::Result<WalkedDir> {
        if !path.is_absolute() {
            return Err(denied(format!(
                "refusing relative path {} for a verbatim walk",
                path.display()
            )));
        }
        let (base, rest) = split_stable_prefix(path);
        let from_anchor = relative_beneath(anchor, &base)
            .or_else(|| (lexical_normalize(&base) == lexical_normalize(anchor)).then(PathBuf::new));
        match from_anchor {
            Some(rel) => WalkedDir::open_base(anchor)?.walk(&rel.join(&rest), inspect),
            None if confine => Err(denied(format!(
                "refusing {}: its verbatim resolution leaves {}",
                path.display(),
                anchor.display()
            ))),
            None => WalkedDir::open_base(&base)?.walk(&rest, inspect),
        }
    }

    /// Relative path of `path` beneath `root` (both lexically normalized; `root` is also tried
    /// in canonical form). `None` when `path` is outside `root`.
    #[must_use]
    pub fn relative_beneath(root: &Path, path: &Path) -> Option<PathBuf> {
        let normalized = lexical_normalize(path);
        let mut roots = vec![lexical_normalize(root)];
        if let Ok(canonical) = fs::canonicalize(root)
            && !roots.contains(&canonical)
        {
            roots.push(canonical);
        }
        roots.iter().find_map(|r| {
            normalized
                .strip_prefix(r)
                .ok()
                .filter(|rel| {
                    !rel.as_os_str().is_empty()
                        && rel.components().all(|c| matches!(c, Component::Normal(_)))
                })
                .map(Path::to_path_buf)
        })
    }

    /// `true` when `path` lies beneath `root` and one of its components below `root` (the
    /// final one included) is a symlink. Paths outside `root` are not inspected (`false`).
    #[must_use]
    pub fn has_symlink_component_beneath(root: &Path, path: &Path) -> bool {
        let Some(rel) = relative_beneath(root, path) else {
            return false;
        };
        let mut cursor = lexical_normalize(root);
        for component in rel.components() {
            cursor.push(component.as_os_str());
            match fs::symlink_metadata(&cursor) {
                Ok(meta) if meta.file_type().is_symlink() => return true,
                Ok(_) => {}
                Err(_) => return false,
            }
        }
        false
    }

    /// Validated components of a relative path: only normal, non-empty, NUL-free components.
    fn components(rel: &Path) -> io::Result<Vec<&std::ffi::OsStr>> {
        let parts: Vec<&std::ffi::OsStr> = rel
            .components()
            .map(|c| match c {
                Component::Normal(part)
                    if !part.is_empty() && !part.as_encoded_bytes().contains(&0) =>
                {
                    Ok(part)
                }
                _ => Err(denied(format!("unsafe relative path {}", rel.display()))),
            })
            .collect::<io::Result<_>>()?;
        if parts.is_empty() {
            return Err(denied("empty relative path".to_string()));
        }
        Ok(parts)
    }

    #[cfg(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc64",
                target_arch = "s390x",
                target_arch = "loongarch64"
            )
        ),
        target_os = "macos",
        target_os = "freebsd"
    ))]
    mod imp {
        use std::ffi::{CString, OsStr, c_char, c_int};
        use std::fs::File;
        use std::io;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;
        use std::path::{Path, PathBuf};

        unsafe extern "C" {
            fn open(path: *const c_char, flags: c_int, ...) -> c_int;
            fn openat(dirfd: c_int, path: *const c_char, flags: c_int, ...) -> c_int;
        }

        const O_RDONLY: c_int = 0;
        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64"
            )
        ))]
        const O_DIRECTORY: c_int = 0o40_000;
        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64"
            )
        ))]
        const O_NOFOLLOW: c_int = 0o100_000;
        #[cfg(all(
            target_os = "linux",
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64"
            ))
        ))]
        const O_DIRECTORY: c_int = 0o200_000;
        #[cfg(all(
            target_os = "linux",
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc64"
            ))
        ))]
        const O_NOFOLLOW: c_int = 0o400_000;
        #[cfg(target_os = "linux")]
        const O_CLOEXEC: c_int = 0o2_000_000;
        #[cfg(target_os = "linux")]
        const O_NONBLOCK: c_int = 0o4000;
        #[cfg(target_os = "macos")]
        const O_DIRECTORY: c_int = 0x0010_0000;
        #[cfg(target_os = "macos")]
        const O_NOFOLLOW: c_int = 0x0100;
        #[cfg(target_os = "macos")]
        const O_CLOEXEC: c_int = 0x0100_0000;
        #[cfg(target_os = "macos")]
        const O_NONBLOCK: c_int = 0x0004;
        #[cfg(target_os = "freebsd")]
        const O_DIRECTORY: c_int = 0x0002_0000;
        #[cfg(target_os = "freebsd")]
        const O_NOFOLLOW: c_int = 0x0100;
        #[cfg(target_os = "freebsd")]
        const O_CLOEXEC: c_int = 0x0010_0000;
        #[cfg(target_os = "freebsd")]
        const O_NONBLOCK: c_int = 0x0004;

        fn cstring(bytes: &[u8]) -> io::Result<CString> {
            CString::new(bytes)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))
        }

        /// An owned directory descriptor.
        pub struct DirFd(OwnedFd);

        impl DirFd {
            /// Open the trusted root directory (its own ancestors are trusted).
            pub fn open_root(path: &Path) -> io::Result<Self> {
                let c = cstring(path.as_os_str().as_bytes())?;
                // Safety: valid NUL-terminated path; the returned descriptor is owned below.
                let fd = unsafe { open(c.as_ptr(), O_RDONLY | O_DIRECTORY | O_CLOEXEC) };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // Safety: `fd` is a freshly opened descriptor nobody else owns.
                Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
            }

            /// Open subdirectory `name` (one component) without following a symlink.
            pub fn open_subdir(&self, name: &OsStr) -> io::Result<Self> {
                let c = cstring(name.as_bytes())?;
                // Safety: valid directory descriptor + NUL-terminated single component.
                let fd = unsafe {
                    openat(
                        self.0.as_raw_fd(),
                        c.as_ptr(),
                        O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_DIRECTORY,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // Safety: freshly opened, owned descriptor.
                Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
            }

            /// Open leaf `name` (one component) read-only without following a symlink (and
            /// without blocking on a FIFO); the caller `fstat`s it.
            pub fn open_leaf(&self, name: &OsStr) -> io::Result<File> {
                let c = cstring(name.as_bytes())?;
                // Safety: valid directory descriptor + NUL-terminated single component.
                let fd = unsafe {
                    openat(
                        self.0.as_raw_fd(),
                        c.as_ptr(),
                        O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // Safety: freshly opened, owned descriptor.
                Ok(unsafe { File::from_raw_fd(fd) })
            }

            /// Real path of this directory descriptor (`None` where it cannot be queried).
            pub fn real_path(&self) -> io::Result<Option<PathBuf>> {
                fd_real_path(self.0.as_raw_fd())
            }
        }

        /// Real path of an open descriptor via `/proc/self/fd` (Linux; `None` elsewhere).
        #[cfg(target_os = "linux")]
        pub fn fd_real_path(fd: c_int) -> io::Result<Option<PathBuf>> {
            std::fs::read_link(format!("/proc/self/fd/{fd}")).map(Some)
        }

        #[cfg(not(target_os = "linux"))]
        pub fn fd_real_path(_fd: c_int) -> io::Result<Option<PathBuf>> {
            Ok(None)
        }

        /// Real path of an open file (`None` where it cannot be queried).
        pub fn file_real_path(file: &File) -> io::Result<Option<PathBuf>> {
            fd_real_path(file.as_raw_fd())
        }
    }

    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64",
                target_arch = "powerpc64",
                target_arch = "s390x",
                target_arch = "loongarch64"
            )
        ),
        target_os = "macos",
        target_os = "freebsd"
    )))]
    mod imp {
        //! Path-based fallback (platforms without the descriptor walk): `lstat` each component
        //! and refuse symlinks; not race-free.
        use std::ffi::OsStr;
        use std::fs::{self, File};
        use std::io;
        use std::path::{Path, PathBuf};

        pub struct DirFd(PathBuf);

        fn refuse(path: &Path) -> io::Error {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("refusing symlink or non-directory {}", path.display()),
            )
        }

        impl DirFd {
            pub fn open_root(path: &Path) -> io::Result<Self> {
                if !fs::metadata(path)?.is_dir() {
                    return Err(refuse(path));
                }
                Ok(Self(path.to_path_buf()))
            }

            pub fn open_subdir(&self, name: &OsStr) -> io::Result<Self> {
                let path = self.0.join(name);
                let meta = fs::symlink_metadata(&path)?;
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(refuse(&path));
                }
                Ok(Self(path))
            }

            pub fn open_leaf(&self, name: &OsStr) -> io::Result<File> {
                let path = self.0.join(name);
                if fs::symlink_metadata(&path)?.file_type().is_symlink() {
                    return Err(refuse(&path));
                }
                File::open(path)
            }

            pub fn real_path(&self) -> io::Result<Option<PathBuf>> {
                Ok(None)
            }
        }

        pub fn file_real_path(_file: &File) -> io::Result<Option<PathBuf>> {
            Ok(None)
        }
    }

    /// Open regular file `rel` beneath the trusted directory `root` by a descriptor-relative
    /// walk that never follows a symlink (see the module docs). `inspect` receives the opened
    /// file's real path (Linux `/proc/self/fd`; elsewhere the canonical root joined with `rel`,
    /// exact because no component was a symlink) BEFORE any byte is read and may refuse it
    /// (clean-room checks). Absolute paths, `.` / `..` components, symlinks (directory or leaf),
    /// non-regular files and an opened descriptor resolving outside the real root are refused.
    pub fn open_beneath_checked(
        root: &Path,
        rel: &Path,
        inspect: &dyn Fn(&Path) -> io::Result<()>,
    ) -> io::Result<File> {
        let parts = components(rel)?;
        let (leaf, dirs) = parts.split_last().expect("non-empty components");
        let root_fd = imp::DirFd::open_root(root)?;
        let real_root = match root_fd.real_path()? {
            Some(path) => path,
            None => fs::canonicalize(root)?,
        };
        let mut dir = root_fd;
        for part in dirs {
            dir = dir.open_subdir(part).map_err(|err| {
                // A missing intermediate directory means the file is simply absent (`ENOENT`
                // is kept as `NotFound`); a symlink (`ELOOP`), a non-directory (`ENOTDIR`), a
                // permission error or anything else is a refusal.
                if err.kind() == io::ErrorKind::NotFound {
                    err
                } else {
                    denied(format!(
                        "refusing {} beneath {}: component {:?} is not a real directory ({err})",
                        rel.display(),
                        root.display(),
                        part
                    ))
                }
            })?;
        }
        let file = dir.open_leaf(leaf).map_err(|err| {
            if err.kind() == io::ErrorKind::NotFound {
                err
            } else {
                denied(format!(
                    "refusing {} beneath {}: {err}",
                    rel.display(),
                    root.display()
                ))
            }
        })?;
        // fstat of the opened descriptor: only a regular file is ever read.
        if !file.metadata()?.file_type().is_file() {
            return Err(denied(format!(
                "{} beneath {} is not a regular file",
                rel.display(),
                root.display()
            )));
        }
        let real = match imp::file_real_path(&file)? {
            Some(path) => path,
            None => {
                let mut path = real_root.clone();
                for part in &parts {
                    path.push(part);
                }
                path
            }
        };
        if !real.starts_with(&real_root) || real == real_root {
            return Err(denied(format!(
                "{} resolved outside {} ({})",
                rel.display(),
                real_root.display(),
                real.display()
            )));
        }
        if let Some(real_dir) = dir.real_path()?
            && real.parent() != Some(real_dir.as_path())
        {
            return Err(denied(format!(
                "{} is not inside its opened directory {}",
                real.display(),
                real_dir.display()
            )));
        }
        inspect(&real)?;
        Ok(file)
    }

    /// A directory reached by a descriptor walk that never follows a symlink below its trusted
    /// base: the base is opened once (`O_RDONLY | O_DIRECTORY | O_CLOEXEC`) and every further
    /// component with `openat(dirfd, component, O_RDONLY | O_NOFOLLOW | O_CLOEXEC |
    /// O_DIRECTORY)`. No path is re-resolved between a check and the use of the descriptor.
    ///
    /// Also supports read-only in-memory virtual built-in directories (zero host filesystem
    /// access) used to expose clean-room built-in `color-*.style` entries at `BASE`'s position
    /// on `adopath`.
    enum WalkedDirKind {
        Real(imp::DirFd),
        VirtualBuiltinRoot,
        VirtualBuiltinColorDir,
    }

    pub struct WalkedDir {
        kind: WalkedDirKind,
        display: PathBuf,
    }

    fn open_null_device() -> io::Result<File> {
        #[cfg(unix)]
        {
            File::open("/dev/null")
        }
        #[cfg(windows)]
        {
            File::open("NUL")
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err(io::Error::new(
                io::ErrorKind::NotFound,
                "virtual built-in descriptor unavailable on this platform",
            ))
        }
    }

    impl WalkedDir {
        /// Open the trusted base directory `path` (its own ancestors are trusted).
        pub fn open_base(path: &Path) -> io::Result<Self> {
            Ok(Self {
                kind: WalkedDirKind::Real(imp::DirFd::open_root(path)?),
                display: path.to_path_buf(),
            })
        }

        /// Virtual built-in `BASE` root exposing clean-room `color-*.style` entries under its
        /// `"c"` letter subdirectory without touching the host filesystem.
        #[must_use]
        pub(crate) fn virtual_builtin_root() -> Self {
            Self {
                kind: WalkedDirKind::VirtualBuiltinRoot,
                display: PathBuf::from(super::VIRTUAL_BUILTIN_ROOT_DIR),
            }
        }

        /// Whether this entry is a read-only virtual built-in directory (not backed by a real
        /// filesystem descriptor).
        #[must_use]
        pub(crate) fn is_virtual_builtin(&self) -> bool {
            !matches!(self.kind, WalkedDirKind::Real(_))
        }

        /// Lexical display path (the base joined with the walked components).
        #[must_use]
        pub fn display(&self) -> &Path {
            &self.display
        }

        /// Real path of the directory descriptor (Linux `/proc/self/fd`; `None` elsewhere or for
        /// virtual built-in directories).
        pub fn real_path(&self) -> io::Result<Option<PathBuf>> {
            match &self.kind {
                WalkedDirKind::Real(fd) => fd.real_path(),
                WalkedDirKind::VirtualBuiltinRoot | WalkedDirKind::VirtualBuiltinColorDir => {
                    Ok(None)
                }
            }
        }

        /// Walk `rel` component by component from this descriptor into a NEW descriptor: `.` is
        /// skipped, `..` opens the parent descriptor, every other component is opened with
        /// `O_NOFOLLOW | O_DIRECTORY` (a symlink or non-directory component is refused), and
        /// `inspect` sees the real path of EVERY opened directory descriptor before the walk
        /// descends further (clean-room checks). An empty `rel` re-opens this directory.
        pub fn walk(
            &self,
            rel: &Path,
            inspect: &dyn Fn(&Path) -> io::Result<()>,
        ) -> io::Result<Self> {
            let fd = match &self.kind {
                WalkedDirKind::Real(fd) => fd,
                WalkedDirKind::VirtualBuiltinRoot => {
                    if rel == Path::new(super::VIRTUAL_BUILTIN_COLOR_SUBDIR)
                        || rel == Path::new(super::VIRTUAL_BUILTIN_STYLE_SUBDIR)
                    {
                        return Ok(Self {
                            kind: WalkedDirKind::VirtualBuiltinColorDir,
                            display: self.display.join(rel),
                        });
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("virtual built-in directory has no subdir {}", rel.display()),
                    ));
                }
                WalkedDirKind::VirtualBuiltinColorDir => {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!(
                            "virtual built-in leaf directory has no subdir {}",
                            rel.display()
                        ),
                    ));
                }
            };
            let mut current = fd.open_subdir(std::ffi::OsStr::new("."))?;
            let mut display = self.display.clone();
            for component in rel.components() {
                let name = match component {
                    Component::CurDir => continue,
                    Component::ParentDir => std::ffi::OsStr::new(".."),
                    Component::Normal(part)
                        if !part.is_empty() && !part.as_encoded_bytes().contains(&0) =>
                    {
                        part
                    }
                    _ => {
                        return Err(denied(format!(
                            "refusing {} beneath {}: absolute or invalid component",
                            rel.display(),
                            self.display.display()
                        )));
                    }
                };
                current = current.open_subdir(name).map_err(|err| {
                    if err.kind() == io::ErrorKind::NotFound {
                        err
                    } else {
                        denied(format!(
                            "refusing {} beneath {}: component {name:?} is not a real directory ({err})",
                            rel.display(),
                            self.display.display()
                        ))
                    }
                })?;
                display.push(name);
                if let Some(real) = current.real_path()? {
                    inspect(&real)?;
                }
            }
            Ok(Self {
                kind: WalkedDirKind::Real(current),
                display: lexical_normalize(&display),
            })
        }

        /// Open the regular file `name` (one component) in this directory without following a
        /// symlink (and without blocking on a FIFO). The descriptor must `fstat` as a regular
        /// file and its real path must lie directly inside this directory; `inspect` sees that
        /// real path BEFORE any byte is read. Returns the file and its real path.
        pub fn open_file(
            &self,
            name: &str,
            inspect: &dyn Fn(&Path) -> io::Result<()>,
        ) -> io::Result<(File, PathBuf)> {
            if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
                return Err(denied(format!("invalid file name {name:?}")));
            }
            let fd = match &self.kind {
                WalkedDirKind::Real(fd) => fd,
                WalkedDirKind::VirtualBuiltinRoot => {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("file {name} not found in virtual built-in root"),
                    ));
                }
                WalkedDirKind::VirtualBuiltinColorDir => {
                    if super::builtin_color_style(name).is_some() {
                        return Ok((open_null_device()?, self.display.join(name)));
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("file {name} not found in virtual built-in styles"),
                    ));
                }
            };
            let file = fd.open_leaf(std::ffi::OsStr::new(name)).map_err(|err| {
                if err.kind() == io::ErrorKind::NotFound {
                    err
                } else {
                    denied(format!(
                        "refusing {name} in {}: {err}",
                        self.display.display()
                    ))
                }
            })?;
            if !file.metadata()?.file_type().is_file() {
                return Err(denied(format!(
                    "{name} in {} is not a regular file",
                    self.display.display()
                )));
            }
            let dir_real = fd.real_path()?;
            let real = match imp::file_real_path(&file)? {
                Some(path) => path,
                None => match &dir_real {
                    Some(dir) => dir.join(name),
                    None => fs::canonicalize(&self.display)
                        .unwrap_or_else(|_| self.display.clone())
                        .join(name),
                },
            };
            if let Some(dir) = &dir_real
                && real.parent() != Some(dir.as_path())
            {
                return Err(denied(format!(
                    "{} is not inside its opened directory {}",
                    real.display(),
                    dir.display()
                )));
            }
            inspect(&real)?;
            Ok((file, real))
        }
    }

    /// [`open_beneath_checked`] without an extra inspection.
    pub fn open_beneath(root: &Path, rel: &Path) -> io::Result<File> {
        open_beneath_checked(root, rel, &|_| Ok(()))
    }

    /// Read regular file `rel` beneath `root` from the descriptor opened by
    /// [`open_beneath_checked`] (`inspect` runs before any byte is read).
    pub fn read_beneath_checked(
        root: &Path,
        rel: &Path,
        inspect: &dyn Fn(&Path) -> io::Result<()>,
    ) -> io::Result<Vec<u8>> {
        let mut file = open_beneath_checked(root, rel, inspect)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    /// Read regular file `rel` beneath directory `root`, refusing absolute paths, `..`
    /// traversal and every symlink component (directories and the file itself).
    pub fn read_beneath(root: &Path, rel: &Path) -> io::Result<Vec<u8>> {
        read_beneath_checked(root, rel, &|_| Ok(()))
    }

    /// Open regular file `name` (a single component) inside directory `dir` (see
    /// [`open_beneath_checked`]).
    pub fn open_in_dir(dir: &Path, name: &str) -> io::Result<File> {
        if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
            return Err(denied(format!("invalid file name {name:?}")));
        }
        open_beneath(dir, Path::new(name))
    }

    /// Read regular file `name` inside directory `dir` (see [`open_in_dir`]).
    pub fn read_in_dir(dir: &Path, name: &str) -> io::Result<Vec<u8>> {
        let mut file = open_in_dir(dir, name)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(bytes)
    }
}

// =============================================================================================
// Clean-room virtual built-in `color-*.style` definitions (zero disk access)
// =============================================================================================

/// Synthetic root prefix for read-only in-memory built-in files exposed at `BASE`'s position on
/// `adopath`. Never touches the host filesystem or any StataCorp installation directory.
pub(crate) const VIRTUAL_BUILTIN_ROOT_DIR: &str = "__rustata_builtin__";

/// Virtual subdirectory beneath [`VIRTUAL_BUILTIN_ROOT_DIR`] holding built-in `color-*.style`
/// files (`c` matches `ado_spine::exec_findfile`'s letter descent so `findfile ..., nodescend`
/// rejects built-in color styles with `r(601)`, matching StataNow/SE 19.5; `style` matches
/// Stata's `style/color-*.style` layout in Mata `findfile()`).
pub(crate) const VIRTUAL_BUILTIN_COLOR_SUBDIR: &str = "c";
pub(crate) const VIRTUAL_BUILTIN_STYLE_SUBDIR: &str = "style";

/// Clean-room table of the 90 documented Stata named color style definitions, sorted strictly by
/// exact lowercase filename (`color-<name>.style`). Every RGB triple was verified exclusively
/// through black-box differential probes (`colorpalette <name>, ipolate(2) nograph`) against
/// StataNow/SE 19.5 without reading any StataCorp file on disk.
const BUILTIN_COLOR_STYLES: &[(&str, &str)] = &[
    ("color-black.style", "set rgb \"0 0 0\"\n"),
    ("color-blue.style", "set rgb \"0 0 255\"\n"),
    ("color-bluishgray.style", "set rgb \"217 230 235\"\n"),
    ("color-bluishgray8.style", "set rgb \"210 215 228\"\n"),
    ("color-brown.style", "set rgb \"156 136 71\"\n"),
    ("color-cranberry.style", "set rgb \"193 5 52\"\n"),
    ("color-cyan.style", "set rgb \"0 255 255\"\n"),
    ("color-dimgray.style", "set rgb \"232 232 232\"\n"),
    ("color-dkgreen.style", "set rgb \"0 96 0\"\n"),
    ("color-dknavy.style", "set rgb \"30 45 83\"\n"),
    ("color-dkorange.style", "set rgb \"227 126 0\"\n"),
    ("color-ebblue.style", "set rgb \"0 139 188\"\n"),
    ("color-ebg.style", "set rgb \"198 211 223\"\n"),
    ("color-edkblue.style", "set rgb \"62 100 125\"\n"),
    ("color-eggshell.style", "set rgb \"255 251 240\"\n"),
    ("color-eltblue.style", "set rgb \"130 192 233\"\n"),
    ("color-eltgreen.style", "set rgb \"151 182 176\"\n"),
    ("color-emerald.style", "set rgb \"45 109 102\"\n"),
    ("color-emidblue.style", "set rgb \"123 146 168\"\n"),
    ("color-erose.style", "set rgb \"191 161 156\"\n"),
    ("color-forest_green.style", "set rgb \"85 117 47\"\n"),
    ("color-gold.style", "set rgb \"255 210 0\"\n"),
    ("color-gray.style", "set rgb \"128 128 128\"\n"),
    ("color-green.style", "set rgb \"0 128 0\"\n"),
    ("color-gs0.style", "set rgb \"0 0 0\"\n"),
    ("color-gs1.style", "set rgb \"16 16 16\"\n"),
    ("color-gs10.style", "set rgb \"160 160 160\"\n"),
    ("color-gs11.style", "set rgb \"176 176 176\"\n"),
    ("color-gs12.style", "set rgb \"192 192 192\"\n"),
    ("color-gs13.style", "set rgb \"208 208 208\"\n"),
    ("color-gs14.style", "set rgb \"224 224 224\"\n"),
    ("color-gs15.style", "set rgb \"240 240 240\"\n"),
    ("color-gs16.style", "set rgb \"255 255 255\"\n"),
    ("color-gs2.style", "set rgb \"32 32 32\"\n"),
    ("color-gs3.style", "set rgb \"48 48 48\"\n"),
    ("color-gs4.style", "set rgb \"64 64 64\"\n"),
    ("color-gs5.style", "set rgb \"80 80 80\"\n"),
    ("color-gs6.style", "set rgb \"96 96 96\"\n"),
    ("color-gs7.style", "set rgb \"112 112 112\"\n"),
    ("color-gs8.style", "set rgb \"128 128 128\"\n"),
    ("color-gs9.style", "set rgb \"144 144 144\"\n"),
    ("color-khaki.style", "set rgb \"202 194 126\"\n"),
    ("color-lavender.style", "set rgb \"147 141 210\"\n"),
    ("color-lime.style", "set rgb \"0 255 0\"\n"),
    ("color-ltblue.style", "set rgb \"173 216 230\"\n"),
    ("color-ltbluishgray.style", "set rgb \"234 242 243\"\n"),
    ("color-ltbluishgray8.style", "set rgb \"225 230 240\"\n"),
    ("color-ltkhaki.style", "set rgb \"229 218 165\"\n"),
    ("color-magenta.style", "set rgb \"255 0 255\"\n"),
    ("color-maroon.style", "set rgb \"144 53 59\"\n"),
    ("color-midblue.style", "set rgb \"0 128 255\"\n"),
    ("color-midgreen.style", "set rgb \"0 176 0\"\n"),
    ("color-mint.style", "set rgb \"0 255 128\"\n"),
    ("color-navy.style", "set rgb \"26 71 111\"\n"),
    ("color-navy8.style", "set rgb \"39 63 111\"\n"),
    ("color-none.style", "set rgb \"0 0 0\"\n"),
    ("color-olive.style", "set rgb \"92 71 23\"\n"),
    ("color-olive_teal.style", "set rgb \"192 220 192\"\n"),
    ("color-orange.style", "set rgb \"255 127 0\"\n"),
    ("color-orange_red.style", "set rgb \"255 69 0\"\n"),
    ("color-pink.style", "set rgb \"255 0 128\"\n"),
    ("color-purple.style", "set rgb \"128 0 128\"\n"),
    ("color-red.style", "set rgb \"255 0 0\"\n"),
    ("color-sand.style", "set rgb \"217 194 99\"\n"),
    ("color-sandb.style", "set rgb \"255 228 116\"\n"),
    ("color-sienna.style", "set rgb \"160 82 45\"\n"),
    ("color-stblue.style", "set rgb \"26 133 255\"\n"),
    ("color-stc1.style", "set rgb \"26 133 255\"\n"),
    ("color-stc10.style", "set rgb \"250 163 7\"\n"),
    ("color-stc11.style", "set rgb \"117 139 253\"\n"),
    ("color-stc12.style", "set rgb \"254 217 183\"\n"),
    ("color-stc13.style", "set rgb \"8 35 76\"\n"),
    ("color-stc14.style", "set rgb \"248 141 173\"\n"),
    ("color-stc15.style", "set rgb \"15 81 86\"\n"),
    ("color-stc2.style", "set rgb \"212 17 89\"\n"),
    ("color-stc3.style", "set rgb \"0 191 127\"\n"),
    ("color-stc4.style", "set rgb \"255 212 0\"\n"),
    ("color-stc5.style", "set rgb \"79 44 153\"\n"),
    ("color-stc6.style", "set rgb \"255 99 51\"\n"),
    ("color-stc7.style", "set rgb \"77 183 255\"\n"),
    ("color-stc8.style", "set rgb \"124 0 21\"\n"),
    ("color-stc9.style", "set rgb \"15 239 175\"\n"),
    ("color-stgreen.style", "set rgb \"0 191 127\"\n"),
    ("color-stone.style", "set rgb \"215 210 158\"\n"),
    ("color-stred.style", "set rgb \"212 17 89\"\n"),
    ("color-styellow.style", "set rgb \"255 212 0\"\n"),
    ("color-sunflowerlime.style", "set rgb \"234 255 170\"\n"),
    ("color-teal.style", "set rgb \"110 142 132\"\n"),
    ("color-white.style", "set rgb \"255 255 255\"\n"),
    ("color-yellow.style", "set rgb \"255 255 0\"\n"),
];

/// Look up a clean-room built-in `color-*.style` file by exact lowercase leaf name.
#[must_use]
pub(crate) fn builtin_color_style(file_name: &str) -> Option<&'static str> {
    BUILTIN_COLOR_STYLES
        .binary_search_by_key(&file_name, |(name, _)| *name)
        .ok()
        .map(|idx| BUILTIN_COLOR_STYLES[idx].1)
}

/// Canonical virtual path returned by Mata `findfile` for a built-in `color-*.style` entry.
#[must_use]
pub(crate) fn virtual_builtin_style_path(file_name: &str) -> String {
    format!("{VIRTUAL_BUILTIN_ROOT_DIR}/{VIRTUAL_BUILTIN_STYLE_SUBDIR}/{file_name}")
}

/// Canonical virtual path relative to `working_directory`, if `path` lexically resolves to
/// `__rustata_builtin__` or a descendant of it WITHOUT escaping above `__rustata_builtin__`.
///
/// Handles `./__rustata_builtin__/...`, `sub/../__rustata_builtin__/...`,
/// `<working_directory>/__rustata_builtin__/...`, and `__rustata_builtin__/style/..`.
/// Paths that escape via `..` (e.g. `__rustata_builtin__/../../outside.txt`) return `None` so
/// they go through normal `WorkspaceRootPolicy` confinement and clean-room guards.
#[must_use]
pub(crate) fn canonical_virtual_builtin_path(
    working_directory: &Path,
    path: &Path,
) -> Option<PathBuf> {
    let rel = if path.is_absolute() {
        safe_open::relative_beneath(working_directory, path)?
    } else {
        safe_open::lexical_normalize(path)
    };
    let mut comps = rel.components();
    match comps.next() {
        Some(std::path::Component::Normal(root))
            if root.to_str() == Some(VIRTUAL_BUILTIN_ROOT_DIR) =>
        {
            if rel
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
            {
                Some(rel)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Whether `path` is the exact virtual built-in root (`__rustata_builtin__` or
/// `__rustata_builtin__/`).
#[must_use]
pub(crate) fn is_virtual_builtin_root(path: &Path) -> bool {
    let mut comps = path.components();
    matches!(
        (comps.next(), comps.next()),
        (Some(std::path::Component::Normal(root)), None)
            if root.to_str() == Some(VIRTUAL_BUILTIN_ROOT_DIR)
    )
}

/// Whether `path` is the exact virtual built-in style directory (`__rustata_builtin__/style` or
/// `__rustata_builtin__/style/`).
#[must_use]
pub(crate) fn is_virtual_builtin_style_dir(path: &Path) -> bool {
    let mut comps = path.components();
    matches!(
        (comps.next(), comps.next(), comps.next()),
        (
            Some(std::path::Component::Normal(root)),
            Some(std::path::Component::Normal(subdir)),
            None,
        ) if root.to_str() == Some(VIRTUAL_BUILTIN_ROOT_DIR)
            && subdir.to_str() == Some(VIRTUAL_BUILTIN_STYLE_SUBDIR)
    )
}

/// Whether `path` lies strictly at or beneath the synthetic `__rustata_builtin__` namespace
/// (ignoring leading `.`, and never matching paths with `..` or root prefixes).
#[must_use]
pub(crate) fn is_under_virtual_builtin_namespace(path: &Path) -> bool {
    let mut comps = path
        .components()
        .skip_while(|c| matches!(c, std::path::Component::CurDir));
    let Some(std::path::Component::Normal(root)) = comps.next() else {
        return false;
    };
    root.to_str() == Some(VIRTUAL_BUILTIN_ROOT_DIR)
        && comps.all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// List entries of a virtual built-in directory (`__rustata_builtin__` or
/// `__rustata_builtin__/style`) for Mata `dir()`. Returns `None` for any non-virtual path.
#[must_use]
pub(crate) fn list_virtual_builtin_dir(path: &Path, filetype: &str) -> Option<Vec<&'static str>> {
    if is_virtual_builtin_root(path) {
        return Some(match filetype {
            "dirs" => vec![VIRTUAL_BUILTIN_STYLE_SUBDIR],
            _ => Vec::new(),
        });
    }
    if is_virtual_builtin_style_dir(path) {
        return Some(match filetype {
            "files" => BUILTIN_COLOR_STYLES.iter().map(|(name, _)| *name).collect(),
            _ => Vec::new(),
        });
    }
    None
}

/// Return the read-only in-memory bytes for `path` iff it matches the exact three-component
/// virtual built-in path `__rustata_builtin__/(style|c)/<known_color_style>` (no `..`, no
/// leading `/`).
#[must_use]
pub(crate) fn builtin_color_style_bytes_for_path(path: &Path) -> Option<&'static [u8]> {
    let mut comps = path.components();
    let std::path::Component::Normal(root) = comps.next()? else {
        return None;
    };
    let std::path::Component::Normal(subdir) = comps.next()? else {
        return None;
    };
    let std::path::Component::Normal(leaf) = comps.next()? else {
        return None;
    };
    if comps.next().is_some() {
        return None;
    }
    let subdir = subdir.to_str()?;
    if root.to_str()? != VIRTUAL_BUILTIN_ROOT_DIR
        || (subdir != VIRTUAL_BUILTIN_STYLE_SUBDIR && subdir != VIRTUAL_BUILTIN_COLOR_SUBDIR)
    {
        return None;
    }
    builtin_color_style(leaf.to_str()?).map(str::as_bytes)
}

/// Clean-room inspection of an opened executable source (run on the descriptor's real path
/// before any byte is read): nothing inside a StataCorp installation directory is ever read.
pub fn clean_room_source_check(real: &Path) -> std::io::Result<()> {
    if real.parent().is_some_and(is_stata_installation_dir) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "clean-room: refusing {} inside a StataCorp installation directory",
                real.display()
            ),
        ));
    }
    Ok(())
}

/// Read an executable source (`do`/`run`/`include` file or `.ado`) for `session`.
///
/// Under a restricted execution policy the path must lie beneath the policy root, be an
/// admitted source and hash to its admitted SHA-256 (read without following symlinks).
/// Otherwise the file is read by a descriptor-relative walk ([`safe_open`]) that never follows a
/// symlink: from the working directory when the path is beneath it (every component below the
/// working directory is checked), otherwise from the file's own parent directory; the opened
/// descriptor must pass the clean-room check before it is read.
///
/// Links in the path are resolved before that walk, as Stata does: `~/Dropbox` is a link on many
/// Macs. Not in a confined session, whose paths are authorised and real already: a link found
/// there now is one that was not there then.
pub fn read_executable_source(session: &StataSession, path: &Path) -> Result<Vec<u8>, String> {
    session.sync_log_at(path);
    if let Some(policy) = session.execution_policy() {
        return policy.read_admitted(path);
    }
    if let Some(mem_fs) = session.memory_fs() {
        let resolved = mem_fs
            .resolve_confined(session.working_directory(), path)
            .map_err(|err| err.to_string())?;
        return mem_fs.read_bytes(&resolved).map_err(|err| err.to_string());
    }
    let real = if session.workspace_policy().is_confined() {
        None
    } else {
        std::fs::canonicalize(path).ok()
    };
    if let Some(real) = &real {
        session.sync_log_at(real);
    }
    let path = real.as_deref().unwrap_or(path);
    let working_directory = session.working_directory();
    // A `..` after a non-stable component is resolved VERBATIM (never lexically normalised):
    // the directory part is walked `O_NOFOLLOW` component by component (from the working
    // directory descriptor when its stable prefix lies beneath it), so `missing/../x.do` fails
    // when `missing` is absent or a symlink, exactly as no such directory can be entered.
    if path.is_absolute() && safe_open::needs_verbatim_walk(path) {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("invalid file name {}", path.display()))?;
        let dir = path
            .parent()
            .ok_or_else(|| format!("invalid file name {}", path.display()))?;
        return safe_open::open_dir_verbatim(working_directory, dir, false, &clean_room_dir_check)
            .and_then(|dir| dir.open_file(name, &clean_room_source_check))
            .and_then(|(mut file, _)| {
                use std::io::Read as _;
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes).map(|_| bytes)
            })
            .map_err(|err| err.to_string());
    }
    let read = if let Some(rel) = safe_open::relative_beneath(working_directory, path) {
        safe_open::read_beneath_checked(working_directory, &rel, &clean_room_source_check)
    } else {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = path
            .file_name()
            .ok_or_else(|| format!("invalid file name {}", path.display()))?;
        safe_open::read_beneath_checked(dir, Path::new(name), &clean_room_source_check)
    };
    read.map_err(|err| err.to_string())
}

// =============================================================================================
// Ado path search & loading
// =============================================================================================

/// Which portion of `session.ado_path()` to search when resolving disk `.ado` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdoSearchScope {
    /// Entire `adopath` (`.`, `PERSONAL`, `PLUS`, `OLDPLACE`, and user dirs).
    All,
    /// Only entries ahead of `PLUS` on `adopath` (`adopath ++` dirs, `.`, `PERSONAL`, and
    /// any `Dir(...)` placed before `PLUS`, excluding `PLUS` and `OLDPLACE`).
    ProjectLocal,
}

fn scoped_ado_entries(
    ado_path: &[AdoPathEntry],
    scope: AdoSearchScope,
) -> Vec<(&AdoPathEntry, bool)> {
    let plus_pos = ado_path
        .iter()
        .position(|e| matches!(e, AdoPathEntry::Plus));
    let mut out = Vec::with_capacity(ado_path.len());
    for (idx, entry) in ado_path.iter().enumerate() {
        let is_project_local = plus_pos.is_none_or(|p| idx < p)
            && !matches!(entry, AdoPathEntry::Plus | AdoPathEntry::Oldplace);
        if scope == AdoSearchScope::ProjectLocal && !is_project_local {
            continue;
        }
        out.push((entry, is_project_local));
    }
    out
}

/// Attempt to autoload `command` (as typed: `.ado` file names are case-sensitive) from a disk
/// `.ado` file anywhere on `adopath`. Returns `Ok(true)` when a program named `command` was
/// registered on `session` and should now be executed; `Ok(false)` when no file was found or the
/// file does not define the program.
pub fn try_autoload(session: &mut StataSession, command: &str) -> Result<bool, SessionError> {
    try_autoload_scoped(session, command, AdoSearchScope::All, false)
}

/// Attempt to autoload `command` from the portion of `adopath` selected by `scope`.
///
/// When `skip_companion_stubs` is `true`, Rustata-generated version-probe companion headers
/// (`pkg_mirror::COMPANION_STUB_MARKER`) are skipped so they never shadow native Rust fast paths
/// (even under `--prefer-ado`).
pub fn try_autoload_scoped(
    session: &mut StataSession,
    command: &str,
    scope: AdoSearchScope,
    skip_companion_stubs: bool,
) -> Result<bool, SessionError> {
    if !is_valid_stata_name(command) || command.len() > 32 {
        return Ok(false);
    }
    let search = absent::Search::begin(session, command, scope, skip_companion_stubs);
    if search.as_ref().is_some_and(|s| s.is_known(session)) {
        return Ok(false);
    }
    let candidates = locate_named_sources_scoped(
        session,
        &format!("{command}.ado"),
        skip_companion_stubs,
        scope,
    );
    for located in candidates {
        let path = located.search_dir.join(&located.rel);
        // Restricted policy: an admitted, hash-pinned source. Otherwise the bytes are read from
        // the descriptor the ado-path walk opened (every directory below the working directory /
        // trusted base opened `O_NOFOLLOW`, the `.ado` itself `O_NOFOLLOW`, every descriptor
        // clean-room checked before anything is read).
        let read = match session.execution_policy() {
            Some(policy) => policy.read_admitted(&path),
            None => located.source.read_bytes(),
        };
        let bytes = read.map_err(|err| {
            SessionError::runtime(
                603,
                format!("file {} could not be opened: {err}", path.display()),
            )
        })?;
        if skip_companion_stubs && crate::commands::pkg_mirror::is_companion_stub_bytes(&bytes) {
            continue;
        }
        let text = crate::byte_text::bytes_to_text(&bytes);
        let source_name = path.display().to_string();
        let programs = parse_ado_programs(&source_name, &text)?;
        // Program names are case-sensitive: `foo.ado` must define `foo` exactly.
        let mut main = None;
        let mut helpers = Vec::new();
        for program in programs {
            if program.name == command && main.is_none() {
                main = Some(program);
            } else {
                helpers.push(program);
            }
        }
        let Some(main) = main else {
            return Ok(false);
        };
        let provenance = AdoProvenance {
            path: located.real_path,
            sha256: source_sha256_hex(&bytes),
            project_local: located.project_local,
        };
        let (file_key, sha256) = (provenance.file_key(), provenance.sha256.clone());
        let main_name = main.name.clone();
        let mata_before = session.mata_vm().definitions_snapshot(&file_key);
        session.register_ado_program(main, helpers, provenance)?;
        // Top-level `mata` blocks define the file's private Mata functions. Loading is atomic:
        // when one fails, everything the file registered is unwound and it is not cached, so the
        // next call loads it (and fails) again.
        if let Err(err) = crate::runtime::mata_runtime::run_ado_mata(
            session,
            &text,
            &source_name,
            &file_key,
            &sha256,
        ) {
            session.unregister_failed_ado(&main_name, &file_key, mata_before);
            return Err(err);
        }
        return Ok(true);
    }
    if let Some(search) = search {
        search.found_nothing(session);
    }
    Ok(false)
}

/// Locate the real path of the first non-stub disk `.ado` file in `scope` that defines `command`
/// (never loading or executing it). Used for `--prefer-native` shadowed-local diagnostics.
#[must_use]
pub fn find_non_stub_ado_path(
    session: &StataSession,
    command: &str,
    scope: AdoSearchScope,
) -> Option<PathBuf> {
    if !is_valid_stata_name(command) || command.len() > 32 {
        return None;
    }
    let search = absent::Search::begin(session, command, scope, true);
    if search.as_ref().is_some_and(|s| s.is_known(session)) {
        return None;
    }
    let candidates = locate_named_sources_scoped(session, &format!("{command}.ado"), true, scope);
    let mut only_stubs = true;
    for located in candidates {
        let path = located.search_dir.join(&located.rel);
        let bytes = match session.execution_policy() {
            Some(policy) => match policy.read_admitted(&path) {
                Ok(b) => b,
                Err(_) => continue,
            },
            None => match located.source.read_bytes() {
                Ok(b) => b,
                Err(_) => {
                    only_stubs = false;
                    continue;
                }
            },
        };
        only_stubs &= crate::commands::pkg_mirror::is_companion_stub_bytes(&bytes);
        if defines_command(&located.real_path, command, bytes) {
            return Some(located.real_path);
        }
    }
    if let Some(search) = search.filter(|_| only_stubs) {
        search.found_nothing(session);
    }
    None
}

/// The last answer of [`defines_command`] for one file.
struct Answer {
    command: String,
    bytes: Vec<u8>,
    defines: bool,
}

thread_local! {
    static ANSWERS: std::cell::RefCell<std::collections::HashMap<PathBuf, Answer>> =
        std::cell::RefCell::default();
}

/// Whether the text `bytes` of the `.ado` file `path` defines `command` and is no companion stub.
///
/// Every `esttab` in a project that brings its own `esttab.ado` asks this, so the last answer for
/// each file is kept. It counts only for the very same text: no time stamp has to be trusted.
fn defines_command(path: &Path, command: &str, bytes: Vec<u8>) -> bool {
    const MAX_FILES: usize = 64;
    ANSWERS.with_borrow_mut(|answers| {
        if let Some(last) = answers.get(path)
            && last.command == command
            && last.bytes == bytes
        {
            return last.defines;
        }
        let defines = !bytes.is_empty()
            && !crate::commands::pkg_mirror::is_companion_stub_bytes(&bytes)
            && parse_ado_programs(
                &path.display().to_string(),
                &crate::byte_text::bytes_to_text(&bytes),
            )
            .is_ok_and(|progs| progs.iter().any(|p| p.name == command));
        if answers.len() >= MAX_FILES {
            answers.clear();
        }
        let answer = Answer {
            command: command.to_string(),
            bytes,
            defines,
        };
        answers.insert(path.to_path_buf(), answer);
        defines
    })
}

/// Locate `<command>.ado` on the session's ado path.
#[must_use]
pub fn find_ado_file(session: &StataSession, command: &str) -> Option<PathBuf> {
    find_ado_source(session, command).map(|(dir, rel)| dir.join(rel))
}

/// Locate `<command>.ado` on the session's ado path as `(search directory, relative path)`
/// (`foo.ado` or `f/foo.ado`), found by the same descriptor walk that autoloading reads from
/// (see [`open_ado_search_dirs`]).
#[must_use]
pub fn find_ado_source(session: &StataSession, command: &str) -> Option<(PathBuf, PathBuf)> {
    locate_ado_source(session, command).map(|located| (located.search_dir, located.rel))
}

enum AdoSource {
    File(std::fs::File),
    Memory(Vec<u8>),
}

impl AdoSource {
    fn read_bytes(self) -> Result<Vec<u8>, String> {
        match self {
            AdoSource::File(mut file) => {
                use std::io::Read as _;
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes)
                    .map(|_| bytes)
                    .map_err(|err| err.to_string())
            }
            AdoSource::Memory(bytes) => Ok(bytes),
        }
    }
}

/// An `.ado` source located on the ado path, still open on the descriptor the walk opened.
struct LocatedAdo {
    search_dir: PathBuf,
    rel: PathBuf,
    real_path: PathBuf,
    source: AdoSource,
    project_local: bool,
}

/// Find and OPEN `<command>.ado` (then `<letter>/<command>.ado`) in each search directory of
/// [`open_ado_search_dirs`], in order. The letter directory is opened `O_NOFOLLOW` from the
/// search directory's descriptor and the `.ado` `O_NOFOLLOW` from its directory's descriptor; a
/// symlinked, non-regular or clean-room-refused candidate is skipped (never read).
fn locate_ado_source(session: &StataSession, command: &str) -> Option<LocatedAdo> {
    locate_named_sources(session, &format!("{command}.ado"), false)
        .into_iter()
        .next()
}

/// The path of the first `file_name` on the ado path and what is in it, found and opened as an
/// `.ado` file is, so never in a Stata installation. It is only read. The second value is `None`
/// where the execution policy does not admit the file.
pub(crate) fn read_text_on_ado_path(
    session: &StataSession,
    file_name: &str,
) -> Option<(PathBuf, Option<Vec<u8>>)> {
    let located = locate_named_sources(session, file_name, false).pop()?;
    let path = located.search_dir.join(&located.rel);
    let bytes = match session.execution_policy() {
        Some(policy) => policy.read_admitted(&path).ok(),
        None => located.source.read_bytes().ok(),
    };
    Some((path, bytes))
}

/// Whether `<command>.ado` can be located on the active ado-path.
pub(crate) fn has_ado_on_path(session: &StataSession, command: &str) -> bool {
    locate_ado_source(session, command).is_some()
}

/// Find and OPEN `file_name` (then `<letter>/<file_name>`) in each search directory of
/// [`open_ado_search_dirs`], in ado-path order: the first match, or every match when `all`.
/// The letter is the lowercase first letter of `file_name` (`_` otherwise), as `net install`
/// lays out `PLUS`.
fn locate_named_sources(session: &StataSession, file_name: &str, all: bool) -> Vec<LocatedAdo> {
    locate_named_sources_scoped(session, file_name, all, AdoSearchScope::All)
}

fn locate_named_sources_scoped(
    session: &StataSession,
    file_name: &str,
    all: bool,
    scope: AdoSearchScope,
) -> Vec<LocatedAdo> {
    let letter = file_name
        .chars()
        .next()
        .filter(char::is_ascii_alphabetic)
        .map_or_else(|| "_".to_string(), |c| c.to_ascii_lowercase().to_string());
    let mut found = Vec::new();
    let _search = MarkerSearch::start();
    if let Some(mem_fs) = session.memory_fs() {
        for (entry, project_local) in scoped_ado_entries(session.ado_path(), scope) {
            if matches!(entry, AdoPathEntry::Base) {
                if scope == AdoSearchScope::All
                    && let Some(content) = builtin_color_style(file_name)
                {
                    let root = PathBuf::from(VIRTUAL_BUILTIN_ROOT_DIR);
                    let rel = Path::new(VIRTUAL_BUILTIN_COLOR_SUBDIR).join(file_name);
                    found.push(LocatedAdo {
                        real_path: root.join(&rel),
                        search_dir: root,
                        rel,
                        source: AdoSource::Memory(content.as_bytes().to_vec()),
                        project_local: false,
                    });
                    if !all {
                        return found;
                    }
                }
                continue;
            }
            let dir_path = match ado_search_base(session, entry) {
                None => continue,
                Some(AdoSearchBase::WorkingDirectory(rel)) => {
                    mem_fs.resolve_confined(session.working_directory(), &rel)
                }
                Some(AdoSearchBase::Absolute { base, rest }) => {
                    mem_fs.resolve_confined(&base, &rest)
                }
            };
            let Ok(dir_path) = dir_path else { continue };
            if !mem_fs.is_dir(&dir_path) {
                continue;
            }
            let direct = dir_path.join(file_name);
            if let Ok(bytes) = mem_fs.read_bytes(&direct) {
                found.push(LocatedAdo {
                    search_dir: dir_path.clone(),
                    rel: PathBuf::from(file_name),
                    real_path: direct,
                    source: AdoSource::Memory(bytes),
                    project_local,
                });
                if !all {
                    return found;
                }
                continue;
            }
            let nested_rel = Path::new(&letter).join(file_name);
            let nested = dir_path.join(&nested_rel);
            if let Ok(bytes) = mem_fs.read_bytes(&nested) {
                found.push(LocatedAdo {
                    search_dir: dir_path,
                    rel: nested_rel,
                    real_path: nested,
                    source: AdoSource::Memory(bytes),
                    project_local,
                });
                if !all {
                    return found;
                }
            }
        }
        return found;
    }
    for (dir, project_local) in open_ado_search_dirs_scoped(session, scope) {
        if dir.is_virtual_builtin() {
            if let Some(content) = builtin_color_style(file_name) {
                let rel = Path::new(VIRTUAL_BUILTIN_COLOR_SUBDIR).join(file_name);
                let search_dir = dir.display().to_path_buf();
                found.push(LocatedAdo {
                    real_path: search_dir.join(&rel),
                    search_dir,
                    rel,
                    source: AdoSource::Memory(content.as_bytes().to_vec()),
                    project_local: false,
                });
                if !all {
                    return found;
                }
            }
            continue;
        }
        if let Ok((file, real_path)) = dir.open_file(file_name, &clean_room_source_check) {
            found.push(LocatedAdo {
                search_dir: dir.display().to_path_buf(),
                rel: PathBuf::from(file_name),
                real_path,
                source: AdoSource::File(file),
                project_local,
            });
            if !all {
                return found;
            }
            continue;
        }
        let Ok(letter_dir) = dir.walk(Path::new(&letter), &clean_room_dir_check) else {
            continue;
        };
        if let Ok((file, real_path)) = letter_dir.open_file(file_name, &clean_room_source_check) {
            found.push(LocatedAdo {
                search_dir: dir.display().to_path_buf(),
                rel: Path::new(&letter).join(file_name),
                real_path,
                source: AdoSource::File(file),
                project_local,
            });
            if !all {
                return found;
            }
        }
    }
    found
}

/// `which <name>[.<ext>] [, all]`: the path of the first (every, with `all`) `<name>.ado` (or
/// the named file) on the ado path, followed by the file's `*!` version-header lines. Files
/// installed by `ssc` / `net install` into `PLUS` letter directories (including Rustata's
/// version-probe companion headers for natively dispatched commands) are found like any other
/// ado-path file; `which` never executes anything. Under a restricted execution policy the
/// header lines are shown only for admitted sources.
pub fn exec_which(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let mut all = false;
    for opt in crate::commands::parse_options(opts)? {
        match opt.name.as_str() {
            "all" => all = true,
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("which: option {other} not allowed"),
                ));
            }
        }
    }
    let name = main.trim();
    if name.is_empty() || name.contains(char::is_whitespace) {
        return Err(SessionError::syntax("which: one command name required"));
    }
    if name.contains(['/', '\\', '\0']) || name.starts_with('.') {
        return Err(SessionError::syntax(format!("which: invalid name {name}")));
    }
    let file_name = if name.contains('.') {
        name.to_string()
    } else {
        format!("{name}.ado")
    };
    let found = locate_named_sources(session, &file_name, all);
    if found.is_empty() {
        let message = if name.contains('.') {
            format!("file {name} not found")
        } else {
            format!("command {name} not found as either built-in or ado-file")
        };
        return Err(SessionError::runtime(111, message));
    }
    for located in found {
        let path = located.search_dir.join(&located.rel);
        let bytes = match session.execution_policy() {
            Some(policy) => policy.read_admitted(&path).ok(),
            None => located.source.read_bytes().ok(),
        };
        session.write_output_line(&path.display().to_string());
        let text = bytes
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default();
        for line in text.lines().filter(|line| line.starts_with("*!")) {
            session.write_output_line(line.trim_end());
        }
    }
    Ok(())
}

/// `sysdir [list]` and `sysdir set PLUS|PERSONAL|OLDPLACE <dir>`: show or set the user ado
/// directories (`PLUS` is where `ssc` / `net install` install packages). StataCorp `STATA` /
/// `BASE` / `SITE` / `UPDATES` are never shown or set (clean-room). Under a confined
/// [`crate::session::WorkspaceRootPolicy`] the directory must lie beneath the workspace root.
pub fn exec_sysdir(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let words = crate::commands::split_quoted_tokens(rest.trim())?;
    match words.first().map(|w| w.to_ascii_lowercase()).as_deref() {
        None | Some("list") if words.len() <= 1 => {
            let sysdirs = session.ado_sysdirs().clone();
            for codeword in ["STATA", "BASE"] {
                session.write_output_line(&format!("{codeword:>8}:  (not searched)"));
            }
            let site_dir = session.site_ado_dir().cloned();
            session.write_output_line(&format!(
                "{:>8}:  {}",
                "SITE",
                if site_dir.is_some() {
                    dir_label(&site_dir)
                } else {
                    "(not searched)".to_string()
                }
            ));
            for (codeword, dir) in [
                ("PLUS", &sysdirs.plus),
                ("PERSONAL", &sysdirs.personal),
                ("OLDPLACE", &sysdirs.oldplace),
            ] {
                session.write_output_line(&format!("{codeword:>8}:  {}", dir_label(dir)));
            }
            Ok(())
        }
        Some("set") if words.len() == 3 => {
            let codeword = words[1].as_str();
            let raw = crate::commands::unquote_stata_string(&words[2])?;
            if raw.trim().is_empty() {
                return Err(SessionError::syntax("sysdir set: directory required"));
            }
            let dir = session.resolve_dir_path(&raw)?;
            let mut sysdirs = session.ado_sysdirs().clone();
            match codeword {
                "PLUS" => sysdirs.plus = Some(dir),
                "PERSONAL" => sysdirs.personal = Some(dir),
                "OLDPLACE" => sysdirs.oldplace = Some(dir),
                "SITE" => {
                    if is_stata_corp_dir_for_site(&dir) {
                        return Err(SessionError::runtime(
                            199,
                            "sysdir set SITE: clean-room: StataCorp directories cannot be set",
                        ));
                    }
                    session.set_site_ado_dir(Some(dir));
                    return Ok(());
                }
                "STATA" | "BASE" | "UPDATES" => {
                    return Err(SessionError::runtime(
                        199,
                        format!(
                            "sysdir set {codeword}: clean-room: StataCorp directories cannot be set"
                        ),
                    ));
                }
                other => {
                    return Err(SessionError::runtime(111, format!("{other} not found")));
                }
            }
            session.set_ado_sysdirs(sysdirs);
            Ok(())
        }
        _ => Err(SessionError::syntax(format!(
            "sysdir: invalid syntax `{}`",
            rest.trim()
        ))),
    }
}

/// Clean-room inspection of every opened ado search DIRECTORY descriptor (its real path):
/// nothing inside a StataCorp installation directory is ever searched or read.
pub fn clean_room_dir_check(real: &Path) -> std::io::Result<()> {
    if is_stata_installation_dir(real) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "clean-room: refusing ado search directory {} inside a StataCorp installation",
                real.display()
            ),
        ));
    }
    Ok(())
}

/// Where the descriptor walk of one ado-path entry starts.
enum AdoSearchBase {
    /// A project-local directory: walked from the working-directory descriptor by these
    /// components (`.` / `..` / names; empty = the working directory itself).
    WorkingDirectory(PathBuf),
    /// An absolute directory outside the working directory (`PERSONAL` / `PLUS` / `OLDPLACE` or
    /// an absolute `adopath` entry): its stable prefix (the components no later `..` pops) is
    /// the trusted base, and the remainder is walked VERBATIM from it (`..` included).
    Absolute { base: PathBuf, rest: PathBuf },
}

fn ado_search_base(session: &StataSession, entry: &AdoPathEntry) -> Option<AdoSearchBase> {
    let wd = session.working_directory();
    // An absolute entry is never lexically normalised: `missing/../existing` is only a search
    // directory when `missing` is a real directory (not absent, not a symlink), so only the
    // stable prefix is located lexically and everything after it is walked verbatim.
    let classify = |path: PathBuf| -> AdoSearchBase {
        let (base, rest) = safe_open::split_stable_prefix(&path);
        if let Some(rel) = safe_open::relative_beneath(wd, &base) {
            AdoSearchBase::WorkingDirectory(rel.join(rest))
        } else if safe_open::lexical_normalize(&base) == safe_open::lexical_normalize(wd) {
            AdoSearchBase::WorkingDirectory(rest)
        } else {
            AdoSearchBase::Absolute { base, rest }
        }
    };
    let sysdirs = session.ado_sysdirs();
    match entry {
        AdoPathEntry::Base => None,
        AdoPathEntry::Site => session.site_ado_dir().cloned().map(classify),
        AdoPathEntry::Cwd => Some(AdoSearchBase::WorkingDirectory(PathBuf::new())),
        AdoPathEntry::Personal => sysdirs.personal.clone().map(classify),
        AdoPathEntry::Plus => sysdirs.plus.clone().map(classify),
        AdoPathEntry::Oldplace => sysdirs.oldplace.clone().map(classify),
        AdoPathEntry::Dir(raw) => {
            let path = Path::new(raw);
            Some(if path.is_absolute() {
                classify(path.to_path_buf())
            } else {
                AdoSearchBase::WorkingDirectory(path.to_path_buf())
            })
        }
    }
}

/// Open every search directory of the session's ado path, in search order, as a directory
/// descriptor (StataCorp `BASE` / `SITE` and installation directories excluded).
///
/// The stable working directory is opened ONCE (`O_RDONLY | O_DIRECTORY | O_CLOEXEC`); `.` and
/// every project-local entry (relative `adopath` entries, and absolute entries / sysdirs that lie
/// beneath the working directory) are walked component by component from that descriptor with
/// `openat(..., O_NOFOLLOW)`, so a project-local directory replaced by a symlink (even between
/// two autoloads) is never searched. An absolute entry outside the working directory is opened
/// as its own trusted base. Every opened directory descriptor's real path
/// (`/proc/self/fd/<fd>`) passes the clean-room installation check before it is searched.
pub(crate) fn open_ado_search_dirs(session: &StataSession) -> Vec<safe_open::WalkedDir> {
    open_ado_search_dirs_scoped(session, AdoSearchScope::All)
        .into_iter()
        .map(|(dir, _)| dir)
        .collect()
}

fn open_ado_search_dirs_scoped(
    session: &StataSession,
    scope: AdoSearchScope,
) -> Vec<(safe_open::WalkedDir, bool)> {
    let wd = safe_open::WalkedDir::open_base(session.working_directory()).ok();
    let mut out = Vec::new();
    for (entry, project_local) in scoped_ado_entries(session.ado_path(), scope) {
        if matches!(entry, AdoPathEntry::Base) {
            if scope == AdoSearchScope::All {
                out.push((safe_open::WalkedDir::virtual_builtin_root(), false));
            }
            continue;
        }
        let opened = match ado_search_base(session, entry) {
            None => continue,
            Some(AdoSearchBase::WorkingDirectory(rel)) => match &wd {
                Some(wd) => wd.walk(&rel, &clean_room_dir_check),
                None => continue,
            },
            Some(AdoSearchBase::Absolute { base, rest }) => safe_open::WalkedDir::open_base(&base)
                .and_then(|base| base.walk(&rest, &clean_room_dir_check)),
        };
        let Ok(dir) = opened else {
            continue;
        };
        let real = match dir.real_path() {
            Ok(Some(real)) => real,
            Ok(None) => {
                std::fs::canonicalize(dir.display()).unwrap_or_else(|_| dir.display().to_path_buf())
            }
            Err(_) => continue,
        };
        if is_stata_installation_dir_canonical(&real) {
            continue;
        }
        // Workspace confinement: a confined session never searches (or loads `.ado` / `.mlib`
        // files from) a directory outside its workspace root.
        if !session.workspace_policy().contains_canonical(&real) {
            continue;
        }
        out.push((dir, project_local));
    }
    out
}

/// Resolved directories of the session's ado path, in search order: exactly the directories
/// the descriptor walk of [`open_ado_search_dirs`] opens (StataCorp installation directories
/// and symlinked project-local directories excluded).
#[must_use]
pub fn ado_search_dirs(session: &StataSession) -> Vec<PathBuf> {
    if let Some(mem_fs) = session.memory_fs() {
        let mut out = Vec::new();
        for entry in session.ado_path() {
            let candidate = match ado_search_base(session, entry) {
                None => continue,
                Some(AdoSearchBase::WorkingDirectory(rel)) => session.working_directory().join(rel),
                Some(AdoSearchBase::Absolute { base, rest }) => base.join(rest),
            };
            if let Ok(resolved) = mem_fs.resolve_confined(session.working_directory(), &candidate)
                && mem_fs.is_dir(&resolved)
                && !out.contains(&resolved)
            {
                out.push(resolved);
            }
        }
        return out;
    }
    open_ado_search_dirs(session)
        .iter()
        .filter(|dir| !dir.is_virtual_builtin())
        .map(|dir| dir.display().to_path_buf())
        .collect()
}

const STATA_INSTALL_MARKERS: &[&str] = &[
    "stata.lic",
    "stata-se",
    "stata-mp",
    "xstata-se",
    "xstata-mp",
    "StataSE",
    "StataMP",
];

/// Zero-allocation check for `.../ado/<sub1|sub2|...>` path segments (ASCII case-insensitive).
fn path_has_ado_subdir(path: &Path, include_site: bool) -> bool {
    let mut prev_ado = false;
    for comp in path.components() {
        let Some(seg) = comp.as_os_str().to_str() else {
            prev_ado = false;
            continue;
        };
        if prev_ado
            && (seg.eq_ignore_ascii_case("base")
                || seg.eq_ignore_ascii_case("updates")
                || (include_site && seg.eq_ignore_ascii_case("site")))
        {
            return true;
        }
        prev_ado = seg.eq_ignore_ascii_case("ado");
    }
    false
}

/// Live (uncached) marker probe on a single directory using a reusable `PathBuf` scratch.
fn dir_has_stata_marker_live(dir: &Path, scratch: &mut PathBuf) -> bool {
    scratch.clear();
    scratch.push(dir);
    for marker in STATA_INSTALL_MARKERS {
        scratch.push(marker);
        let hit = scratch.is_file();
        scratch.pop();
        if hit {
            return true;
        }
    }
    false
}

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct DirMarkerStamp {
    dev: u64,
    ino: u64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
    len: u64,
}

#[cfg(unix)]
struct DirMarkerCache {
    entries: std::collections::HashMap<PathBuf, (DirMarkerStamp, bool)>,
    scratch: PathBuf,
}

#[cfg(unix)]
thread_local! {
    static DIR_MARKER_CACHE: std::cell::RefCell<DirMarkerCache> =
        std::cell::RefCell::new(DirMarkerCache {
            entries: std::collections::HashMap::with_capacity(64),
            scratch: PathBuf::with_capacity(256),
        });
}

/// Fail-closed single-directory Stata marker check: validates `(dev, ino, mtime, ctime, len)` via
/// 1 `stat` syscall and only caches/reuses entries (`true` or `false`) for directories whose
/// `mtime`/`ctime` are strictly older than 2 seconds (preventing any coarse-timer same-jiffy
/// race if a marker file is created or removed inside a recently modified directory).
#[cfg(unix)]
fn dir_has_stata_marker(dir: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    use std::time::{SystemTime, UNIX_EPOCH};

    let Ok(meta) = std::fs::metadata(dir) else {
        let mut scratch = PathBuf::with_capacity(256);
        return dir_has_stata_marker_live(dir, &mut scratch);
    };
    let stamp = DirMarkerStamp {
        dev: meta.dev(),
        ino: meta.ino(),
        mtime: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
        ctime: meta.ctime(),
        ctime_nsec: meta.ctime_nsec(),
        len: meta.len(),
    };
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0i64, |d| d.as_secs().min(i64::MAX as u64) as i64);
    let stable_for_cache =
        now_secs > stamp.mtime.saturating_add(2) && now_secs > stamp.ctime.saturating_add(2);

    DIR_MARKER_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if stable_for_cache
            && let Some(&(cached_stamp, cached_hit)) = cache.entries.get(dir)
            && cached_stamp == stamp
        {
            return cached_hit;
        }
        let hit = dir_has_stata_marker_live(dir, &mut cache.scratch);
        if stable_for_cache {
            if cache.entries.len() >= 512 {
                cache.entries.clear();
            }
            cache.entries.insert(dir.to_path_buf(), (stamp, hit));
        }
        hit
    })
}

#[cfg(not(unix))]
fn dir_has_stata_marker(dir: &Path) -> bool {
    let mut scratch = PathBuf::with_capacity(256);
    dir_has_stata_marker_live(dir, &mut scratch)
}

thread_local! {
    /// Folders in which the search that runs now has found no Stata marker, nor in their parents.
    static SEARCHED_DIRS: std::cell::RefCell<Option<Vec<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

/// One search along the ado path. The walk asks about the same folders and their parents again
/// for every descriptor it opens; until this is dropped, each folder is looked at once.
struct MarkerSearch;

impl MarkerSearch {
    fn start() -> Self {
        SEARCHED_DIRS.set(Some(Vec::new()));
        Self
    }
}

impl Drop for MarkerSearch {
    fn drop(&mut self) {
        SEARCHED_DIRS.set(None);
    }
}

fn any_ancestor_has_stata_marker(canonical: &Path) -> bool {
    let mut current = Some(canonical);
    while let Some(dir) = current {
        let searched = |dirs: &Vec<PathBuf>| dirs.iter().any(|clean| clean.starts_with(dir));
        if SEARCHED_DIRS.with_borrow(|dirs| dirs.as_ref().is_some_and(searched)) {
            break;
        }
        if dir_has_stata_marker(dir) {
            return true;
        }
        current = dir.parent();
    }
    SEARCHED_DIRS.with_borrow_mut(|dirs| {
        if let Some(dirs) = dirs {
            dirs.push(canonical.to_path_buf());
        }
    });
    false
}

fn is_stata_installation_dir_canonical(canonical: &Path) -> bool {
    path_has_ado_subdir(canonical, true) || any_ancestor_has_stata_marker(canonical)
}

/// Clean-room guard: `true` for StataCorp installation directories (`.../ado/base`,
/// `.../ado/site`, `.../ado/updates`, or any directory below a folder holding a Stata
/// executable or license file). Only existence is checked; nothing there is ever read.
pub fn is_stata_installation_dir(dir: &Path) -> bool {
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    is_stata_installation_dir_canonical(&canonical)
}

/// Clean-room guard for `sysdir set SITE <dir>`: rejects StataCorp installation trees
/// (`.../ado/base`, `.../ado/updates`, or any ancestor holding a Stata executable or license
/// file) while allowing project-local `.../ado/site` isolation paths (including non-existent
/// macOS/Windows paths from replication scripts). Every directory actually opened for ado
/// searching still passes [`clean_room_dir_check`].
fn is_stata_corp_dir_for_site(dir: &Path) -> bool {
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    path_has_ado_subdir(&canonical, false) || any_ancestor_has_stata_marker(&canonical)
}
/// Exact 1-based source span of one top-level `program ... end` parsed from an `.ado` file.
#[derive(Debug, Clone)]
pub(crate) struct AdoProgramSpan {
    /// 1-based line where `program [define]` begins.
    pub start_line: usize,
    /// Optional top-level code on `start_line` preceding `program [define]` (e.g. `local a = 1;`).
    pub prefix_before_start: Option<String>,
    /// 1-based line where the program's closing `end` / `end;` appears.
    pub close_line: usize,
    /// Optional trailing code on `close_line` after `end;` in `#delimit ;` mode (e.g. `mata:;` or
    /// `#delimit cr;`).
    pub tail_after_end: Option<String>,
    /// Whether `#delimit ;` was active immediately after this program closed (Stata persists
    /// `#delimit` changes made inside a program definition).
    pub delimit_semi_after_end: bool,
}

/// programs (`*!` headers, `version`, `mata` blocks) are skipped here; `mata` blocks run
/// separately once the file's programs are registered.
pub fn parse_ado_programs(source_name: &str, text: &str) -> Result<Vec<UserProgram>, SessionError> {
    parse_ado_programs_with_spans(source_name, text).map(|(progs, _)| progs)
}

pub(crate) fn parse_ado_programs_with_spans(
    source_name: &str,
    text: &str,
) -> Result<(Vec<UserProgram>, Vec<AdoProgramSpan>), SessionError> {
    let lines: Vec<&str> = crate::runtime::source::source_lines(text);
    let mut programs: Vec<UserProgram> = Vec::new();
    let mut spans: Vec<AdoProgramSpan> = Vec::new();
    let mut line_consumed_offset: Option<(usize, usize)> = None;
    let mut seen = BTreeSet::new();
    let mut semicolon = false;
    let mut comment_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut top_semi_stmt: Option<TopSemiStmt> = None;
    let mut i = 0usize;
    let mut pushback_line: Option<(usize, String)> = None;
    let next_line =
        |idx: &mut usize, pb: &mut Option<(usize, String)>| -> Option<(usize, String)> {
            if let Some(pushed) = pb.take() {
                return Some(pushed);
            }
            if *idx >= lines.len() {
                return None;
            }
            let ln = *idx + 1;
            let raw = lines[*idx].to_string();
            *idx += 1;
            Some((ln, raw))
        };
    let skip_mata_block = |initial_tail: Option<&str>,
                           initial_depth: u32,
                           idx: &mut usize,
                           pb: &mut Option<(usize, String)>,
                           outer_comment_depth: &mut usize| {
        let mut mata_comment_depth = initial_depth;
        if let Some(tail) = initial_tail
            && !tail.trim().is_empty()
        {
            let code =
                crate::runtime::mata_runtime::scan_mata_comment_line(tail, &mut mata_comment_depth);
            if crate::runtime::mata_runtime::is_block_end(&code) {
                *outer_comment_depth = mata_comment_depth as usize;
                return;
            }
        }
        while let Some((_, mata_raw)) = next_line(idx, pb) {
            let code = crate::runtime::mata_runtime::scan_mata_comment_line(
                &mata_raw,
                &mut mata_comment_depth,
            );
            if crate::runtime::mata_runtime::is_block_end(&code) {
                *outer_comment_depth = mata_comment_depth as usize;
                return;
            }
        }
        *outer_comment_depth = mata_comment_depth as usize;
    };
    while let Some((line_no, raw_first_line)) = next_line(&mut i, &mut pushback_line) {
        if semicolon && let Some(mut st) = top_semi_stmt.take() {
            match st.scan(&raw_first_line, &mut comment_depth) {
                Some(end) => {
                    let tail = &raw_first_line[end..];
                    if !st.is_star && is_mata_block_open(st.text.trim()) {
                        comment_depth = 0;
                        skip_mata_block(
                            Some(tail),
                            0,
                            &mut i,
                            &mut pushback_line,
                            &mut comment_depth,
                        );
                        continue;
                    }
                    if !st.is_star {
                        update_brace_depth(&st.text, &mut brace_depth);
                    }
                    if !tail.trim().is_empty() {
                        pushback_line = Some((line_no, tail.to_string()));
                    }
                }
                None => top_semi_stmt = Some(st),
            }
            continue;
        }
        let depth_at_start = comment_depth;
        let mut last_line_no = line_no;
        let mut last_raw_line = raw_first_line.clone();
        let mut last_depth_before = comment_depth;
        let (mut cleaned, mut continues) = strip_comments(&raw_first_line, &mut comment_depth);
        // Join `///` continuations (or unclosed block comments) on top-level lines once non-empty
        // code has started (e.g., `program define foo ///\n , rclass`), while leaving `///` banner
        // lines with empty code as transparent before the next line. In `#delimit ;` mode, do not
        // join here — headers join until `;` below and non-header statements carry quote/comment
        // state across lines via `TopSemiStmt`.
        while !semicolon && (continues || comment_depth > 0) && !cleaned.trim().is_empty() {
            let Some((next_ln, next_raw)) = next_line(&mut i, &mut pushback_line) else {
                break;
            };
            last_depth_before = comment_depth;
            last_line_no = next_ln;
            let (next_cleaned, next_cont) = strip_comments(&next_raw, &mut comment_depth);
            last_raw_line = next_raw;
            if !next_cleaned.is_empty() {
                if !cleaned.ends_with(' ') && !next_cleaned.starts_with(' ') {
                    cleaned.push(' ');
                }
                cleaned.push_str(&next_cleaned);
            }
            continues = next_cont;
        }
        let trimmed = cleaned.trim();
        if trimmed.is_empty() || (!semicolon && trimmed.starts_with('*')) {
            continue;
        }
        if semicolon
            && let Some(semi_pos) =
                crate::runtime::source::find_first_raw_semicolon(&raw_first_line, depth_at_start)
        {
            let before = &raw_first_line[..=semi_pos];
            let after = &raw_first_line[semi_pos + 1..];
            let mut d = depth_at_start;
            let (before_clean, _) = strip_comments(before, &mut d);
            if let Some(mode) = parse_delimit(before_clean.trim()) {
                comment_depth = d;
                semicolon = mode;
                if !after.trim().is_empty() {
                    pushback_line = Some((line_no, after.to_string()));
                }
                continue;
            }
        }
        if let Some(mode) = parse_delimit(trimmed) {
            semicolon = mode;
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        // In `#delimit ;` mode, a top-level `program define ...;` header may span lines or be
        // followed by body code/comments on the same physical line (`program define z; di 1; end;`,
        // `program define z; /// note`, `program define z; /* ...`).
        let mut header_raw_after_semi: Option<(usize, String)> = None;
        let mut trimmed_owned = trimmed.to_string();
        if semicolon && looks_like_ado_program_header_start(&trimmed_owned) {
            while find_unquoted_semi(&trimmed_owned).is_none() {
                let Some((next_ln, next_raw)) = next_line(&mut i, &mut pushback_line) else {
                    break;
                };
                last_depth_before = comment_depth;
                last_line_no = next_ln;
                let (next_cleaned, _) = strip_comments(&next_raw, &mut comment_depth);
                last_raw_line = next_raw;
                if !next_cleaned.is_empty() {
                    if !trimmed_owned.ends_with(' ') && !next_cleaned.starts_with(' ') {
                        trimmed_owned.push(' ');
                    }
                    trimmed_owned.push_str(&next_cleaned);
                }
            }
            if let Some(semi) = find_unquoted_semi(&trimmed_owned) {
                if let Some(raw_semi) = crate::runtime::source::find_first_raw_semicolon(
                    &last_raw_line,
                    last_depth_before,
                ) {
                    let tail = &last_raw_line[raw_semi + 1..];
                    if !tail.trim().is_empty() {
                        header_raw_after_semi = Some((last_line_no, tail.to_string()));
                    }
                }
                trimmed_owned.truncate(semi);
            }
        }
        let semi_pos_in_trimmed = if semicolon {
            find_unquoted_semi(&trimmed_owned)
        } else {
            None
        };
        if let Some(semi) = semi_pos_in_trimmed {
            trimmed_owned.truncate(semi);
        }
        let trimmed = trimmed_owned.trim();
        // Black-box Stata 19.5: top-level `exit` (outside `{ ... }` version guards and not
        // continuing an open `;`-mode statement such as `if cond\n exit 9;` or `* see\n exit;`)
        // in an `.ado` file stops reading the rest of the file.
        if brace_depth == 0 && is_top_level_exit(trimmed) {
            break;
        }
        if (!semicolon || semi_pos_in_trimmed.is_some()) && is_mata_block_open(trimmed) {
            // Skip a top-level `mata:` / `m:` / `version N: mata:` block through its `end`,
            // tracking nested `/* ... */` comments (including comments opened after `;` on the
            // opener line) identically to `SourceCursor`.
            if semicolon {
                let raw_tail = crate::runtime::source::find_first_raw_semicolon(
                    &raw_first_line,
                    depth_at_start,
                )
                .map(|pos| &raw_first_line[pos + 1..]);
                comment_depth = 0;
                skip_mata_block(raw_tail, 0, &mut i, &mut pushback_line, &mut comment_depth);
            } else {
                let init_depth = comment_depth as u32;
                comment_depth = 0;
                skip_mata_block(
                    None,
                    init_depth,
                    &mut i,
                    &mut pushback_line,
                    &mut comment_depth,
                );
            }
            continue;
        }
        let Some(header) = parse_program_header(trimmed, line_no)? else {
            if semicolon {
                // Re-scan the raw line as a top-level `;`-delimited statement with carried quote,
                // compound-quote, and block-comment state so wrapped strings, star comments, and
                // same-line `stmt; program define foo;` all match Stata 19.5.
                comment_depth = depth_at_start;
                top_semi_stmt = Some(TopSemiStmt::new(trimmed.starts_with('*')));
                pushback_line = Some((line_no, raw_first_line));
            } else {
                update_brace_depth(trimmed, &mut brace_depth);
            }
            continue;
        };
        let orig_start_line = lines.get(line_no.saturating_sub(1)).copied().unwrap_or("");
        let start_offset = if orig_start_line.ends_with(&raw_first_line) {
            orig_start_line.len() - raw_first_line.len()
        } else {
            0
        };
        let prev_end = line_consumed_offset
            .filter(|(ln, _)| *ln == line_no)
            .map_or(0, |(_, off)| off);
        let prefix_before_start = (start_offset > prev_end)
            .then(|| orig_start_line[prev_end..start_offset].to_string())
            .filter(|s| !s.trim().is_empty());
        if let Some(tail) = header_raw_after_semi {
            // Any block comment opened after `;` on the header line is preserved in `tail` and
            // scanned from depth 0 inside the program body.
            comment_depth = 0;
            pushback_line = Some(tail);
        }
        let mut body = Vec::new();
        let initial_semicolon = semicolon;
        let mut body_comment_depth = 0usize;
        let mut body_continuing = false;
        let mut semi_state = crate::runtime::source::SemiBodyState::default();
        let mut closed = false;
        let mut close_line = line_no;
        let mut tail_after_end: Option<String> = None;
        while let Some((body_line_no, raw)) = next_line(&mut i, &mut pushback_line) {
            if semicolon {
                match crate::runtime::source::scan_semicolon_program_line(
                    &raw,
                    body.len(),
                    &mut body_comment_depth,
                    &mut semi_state,
                )? {
                    crate::runtime::source::SemiLineResult::Closed {
                        raw_before_end,
                        raw_after_end_semi,
                        truncate_body_to,
                    } => {
                        if let Some(trunc) = truncate_body_to {
                            body.truncate(trunc);
                        }
                        if !raw_before_end.is_empty() {
                            body.push(ProgramLine {
                                line_number: body_line_no,
                                raw_source: raw_before_end.to_string(),
                            });
                        }
                        if !raw_after_end_semi.trim().is_empty() {
                            tail_after_end = Some(raw_after_end_semi.to_string());
                            pushback_line = Some((body_line_no, raw_after_end_semi.to_string()));
                        }
                        close_line = body_line_no;
                        let orig_close = lines
                            .get(close_line.saturating_sub(1))
                            .copied()
                            .unwrap_or("");
                        let end_offset = if !raw_after_end_semi.is_empty()
                            && orig_close.ends_with(raw_after_end_semi)
                        {
                            orig_close.len() - raw_after_end_semi.len()
                        } else {
                            orig_close.len()
                        };
                        line_consumed_offset = Some((close_line, end_offset));
                        comment_depth = body_comment_depth;
                        closed = true;
                        break;
                    }
                    crate::runtime::source::SemiLineResult::Continue {
                        new_delimit_semicolon,
                        split_at,
                        pushback_tail,
                    } => {
                        if let Some(is_semi) = new_delimit_semicolon {
                            // Black-box Stata 19.5: `#delimit` inside `program define ... end`
                            // persists for subsequent programs in the same `.ado` file after `end;`.
                            semicolon = is_semi;
                            if !is_semi {
                                semi_state.reset();
                                body_continuing = false;
                            }
                        }
                        if let Some(tail) = pushback_tail {
                            let head_end = split_at.unwrap_or(raw.len());
                            body.push(ProgramLine {
                                line_number: body_line_no,
                                raw_source: raw[..head_end].to_string(),
                            });
                            pushback_line = Some((body_line_no, tail.to_string()));
                        } else if let Some(split_pos) = split_at {
                            body.push(ProgramLine {
                                line_number: body_line_no,
                                raw_source: raw[..split_pos].to_string(),
                            });
                            semi_state.stmt_start_body_idx = Some(body.len());
                            body.push(ProgramLine {
                                line_number: body_line_no,
                                raw_source: raw[split_pos..].to_string(),
                            });
                        } else {
                            body.push(ProgramLine {
                                line_number: body_line_no,
                                raw_source: raw,
                            });
                        }
                    }
                }
                continue;
            }

            let depth_before = body_comment_depth;
            let (cleaned, line_cont) = strip_comments(&raw, &mut body_comment_depth);
            let t = cleaned.trim();
            let at_stmt_start = !body_continuing && (depth_before == 0 || body_comment_depth == 0);
            if at_stmt_start {
                if let Some(mode) = parse_delimit(t) {
                    // Black-box Stata 19.5: `#delimit` inside `program define ... end` persists
                    // for subsequent programs in the same `.ado` file after `end;`.
                    semicolon = mode;
                    if mode {
                        semi_state.reset();
                        body_continuing = false;
                        body.push(ProgramLine {
                            line_number: body_line_no,
                            raw_source: raw,
                        });
                        continue;
                    }
                } else if crate::runtime::source::starts_with_end_word(t) {
                    close_line = body_line_no;
                    let orig_close = lines
                        .get(close_line.saturating_sub(1))
                        .copied()
                        .unwrap_or("");
                    line_consumed_offset = Some((close_line, orig_close.len()));
                    if body_comment_depth > 0 {
                        tail_after_end = Some("/*".repeat(body_comment_depth));
                    }
                    comment_depth = body_comment_depth;
                    closed = true;
                    break;
                }
            }
            // A `///` banner line with no preceding code (`t.is_empty() && !body_continuing`)
            // leaves the next line at statement start (so `/// banner\nend` still closes the
            // program), whereas `code ///\nend` or `* note ///\nend` continues the prior line
            // and must NOT terminate `program define` (black-box verified in Stata 19.5).
            body_continuing =
                (line_cont || body_comment_depth > 0) && (!t.is_empty() || body_continuing);
            body.push(ProgramLine {
                line_number: body_line_no,
                raw_source: raw,
            });
        }
        if !closed {
            return Err(SessionError::ProgramError {
                message: format!(
                    "unterminated program `{}` defined at {source_name}:{line_no}",
                    header.name
                ),
                rc: 198,
            });
        }
        if let Some(prev) = spans.last_mut()
            && prev.close_line == line_no
        {
            // Everything between `prev`'s `end;` and this program's `program` is already
            // captured in `prefix_before_start`, and everything after this program's `end;`
            // is in `tail_after_end`; clearing `prev.tail_after_end` prevents double-emission.
            prev.tail_after_end = None;
        }
        spans.push(AdoProgramSpan {
            start_line: line_no,
            prefix_before_start,
            close_line,
            tail_after_end,
            delimit_semi_after_end: semicolon,
        });
        if header.plugin {
            continue;
        }
        if !seen.insert(header.name.clone()) {
            return Err(SessionError::ProgramError {
                message: format!("program {} already defined", header.name),
                rc: 110,
            });
        }
        let mut program = UserProgram {
            name: header.name,
            class: header.class,
            delimit_semicolon: initial_semicolon,
            source_name: source_name.to_string(),
            definition_line: line_no,
            lines: body,
        };
        if header.sortpreserve {
            crate::runtime::mark_sortpreserve(&mut program);
        }
        if let Some(mode) = header.byable {
            crate::runtime::mark_byable(&mut program, mode);
        }
        programs.push(program);
    }
    Ok((programs, spans))
}

struct ProgramHeader {
    name: String,
    class: ProgramClass,
    plugin: bool,
    sortpreserve: bool,
    byable: Option<crate::runtime::ByableMode>,
}

/// Tolerant `program [define] name [, options]` header parser (ignores `properties()`; flags
/// `plugin`, `sortpreserve`, and `byable()` programs).
fn parse_program_header(
    trimmed: &str,
    line_no: usize,
) -> Result<Option<ProgramHeader>, SessionError> {
    let (main, opts) = match crate::commands::split_options(trimmed) {
        (main, opts) if trimmed.contains(',') => (main, opts),
        _ => (trimmed, ""),
    };
    let mut words = main.split_whitespace();
    let Some(first) = words.next() else {
        return Ok(None);
    };
    let first = first.to_ascii_lowercase();
    if !matches!(
        first.as_str(),
        "pr" | "pro" | "prog" | "progr" | "progra" | "program"
    ) {
        return Ok(None);
    }
    let Some(second) = words.next() else {
        return Ok(None);
    };
    let second_lower = second.to_ascii_lowercase();
    let name = if matches!(
        second_lower.as_str(),
        "de" | "def" | "defi" | "defin" | "define"
    ) {
        let Some(n) = words.next() else {
            return Ok(None);
        };
        n
    } else if matches!(
        second_lower.as_str(),
        "drop" | "dir" | "l" | "li" | "lis" | "list" | "version"
    ) {
        return Ok(None);
    } else {
        second
    };
    if words.next().is_some() || !is_valid_stata_name(name) {
        return Ok(None);
    }
    let mut class = ProgramClass::NClass;
    let mut class_seen = false;
    let mut plugin = false;
    let mut sortpreserve = false;
    let mut byable = None;
    let mut properties_seen = false;
    // Static `.ado` headers may contain unexpanded Stata macro expressions such as
    // `` `=cond(c(stata_version)>=11, "sortpreserve", "")' ``; only enforce strict option
    // rejection when `opts` contains no unexpanded macro references.
    let has_macro = opts.contains('`') || opts.contains('$');
    for opt in split_option_tokens(opts) {
        let raw = opt.name.as_str();
        if opt.arg.is_none()
            && let Some(c) = crate::runtime::parse_program_class_option(raw)
        {
            if !has_macro && class_seen {
                return Err(SessionError::ProgramError {
                    message: format!(
                        "duplicate program class option `{}` at line {line_no}",
                        opt.raw
                    ),
                    rc: 198,
                });
            }
            class = c;
            class_seen = true;
        } else if opt.arg.is_some() && crate::runtime::is_byable_option(raw) {
            if !has_macro && byable.is_some() {
                return Err(SessionError::ProgramError {
                    message: format!("duplicate byable option `{}` at line {line_no}", opt.raw),
                    rc: 198,
                });
            }
            let arg = opt.arg.as_deref().unwrap_or("");
            if let Some(parsed) = crate::runtime::parse_byable_option(arg) {
                byable = Some(parsed);
            } else if !has_macro {
                return Err(SessionError::ProgramError {
                    message: format!("invalid byable({arg}) at line {line_no}"),
                    rc: 198,
                });
            }
        } else if opt.arg.is_none() && crate::runtime::is_plugin_option(raw) {
            if !has_macro && plugin {
                return Err(SessionError::ProgramError {
                    message: format!("duplicate plugin option `{}` at line {line_no}", opt.raw),
                    rc: 198,
                });
            }
            plugin = true;
        } else if opt.arg.is_none() && crate::runtime::is_sortpreserve_option(raw) {
            if !has_macro && sortpreserve {
                return Err(SessionError::ProgramError {
                    message: format!(
                        "duplicate sortpreserve option `{}` at line {line_no}",
                        opt.raw
                    ),
                    rc: 198,
                });
            }
            sortpreserve = true;
        } else if opt.arg.is_some() && crate::runtime::is_properties_option(raw) {
            if !has_macro && properties_seen {
                return Err(SessionError::ProgramError {
                    message: format!(
                        "duplicate properties option `{}` at line {line_no}",
                        opt.raw
                    ),
                    rc: 198,
                });
            }
            properties_seen = true;
        } else if !has_macro {
            return Err(SessionError::ProgramError {
                message: format!("unsupported program option `{}` at line {line_no}", opt.raw),
                rc: 198,
            });
        }
    }
    Ok(Some(ProgramHeader {
        name: name.to_string(),
        class,
        plugin,
        sortpreserve,
        byable,
    }))
}

pub(crate) fn parse_delimit(trimmed: &str) -> Option<bool> {
    let after_hash = trimmed.strip_prefix('#')?.trim_start();
    let kw_end = after_hash
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(after_hash.len());
    let kw = after_hash[..kw_end].to_ascii_lowercase();
    if kw.is_empty() || !"delimit".starts_with(&kw) {
        return None;
    }
    let rest = &after_hash[kw_end..];
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) && !rest.starts_with(';') {
        return None;
    }
    let mut comment_depth = 0usize;
    let (cleaned, _) = strip_comments(rest, &mut comment_depth);
    let trimmed_clean = cleaned.trim();
    let first_end = trimmed_clean
        .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(trimmed_clean.len());
    if &trimmed_clean[..first_end] == "cr" {
        Some(false)
    } else {
        Some(true)
    }
}

fn is_top_level_exit(trimmed: &str) -> bool {
    trimmed == "exit"
        || trimmed
            .strip_prefix("exit")
            .is_some_and(|rest| rest.starts_with(char::is_whitespace) || rest.starts_with(','))
}

fn looks_like_ado_program_header_start(trimmed: &str) -> bool {
    let mut parts = trimmed.split_whitespace();
    let Some(first) = parts.next() else {
        return false;
    };
    if !matches!(
        first.to_ascii_lowercase().as_str(),
        "pr" | "pro" | "prog" | "progr" | "progra" | "program"
    ) {
        return false;
    }
    let Some(second) = parts.next() else {
        return false;
    };
    !matches!(
        second.to_ascii_lowercase().as_str(),
        "drop" | "dir" | "l" | "li" | "lis" | "list" | "version"
    )
}

fn update_brace_depth(line: &str, depth: &mut usize) {
    let bytes = line.as_bytes();
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            match bytes[i] {
                b'{' => *depth += 1,
                b'}' => *depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        i += 1;
    }
}

/// Top-level `;`-delimited non-program statement scanner for `.ado` files: carries double-quote,
/// compound-quote, and nested `/* ... */` comment depth across physical lines. Plain `"..."`
/// protects `;`, whereas an unquoted `;` terminates the statement even inside an open `` `" ``
/// compound quote (black-box verified against Stata 19.5 for both live statements and `*` star
/// comments). `is_star` suppresses brace-depth updates inside star comments.
struct TopSemiStmt {
    text: String,
    in_quote: bool,
    compound: usize,
    is_star: bool,
}

impl TopSemiStmt {
    fn new(is_star: bool) -> Self {
        Self {
            text: String::new(),
            in_quote: false,
            compound: 0,
            is_star,
        }
    }

    /// Scan `raw` until the terminating unquoted `;` (returning the byte offset just past `;`),
    /// or return `None` when the statement continues onto the next physical line.
    fn scan(&mut self, raw: &str, depth: &mut usize) -> Option<usize> {
        let b = raw.as_bytes();
        let mut i = 0usize;
        while i < b.len() {
            if *depth > 0 {
                if b[i..].starts_with(b"/*") {
                    *depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    *depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if !self.in_quote && b[i..].starts_with(b"`\"") {
                self.compound += 1;
                self.text.push_str("`\"");
                i += 2;
                continue;
            }
            if self.compound > 0 && b[i..].starts_with(b"\"'") {
                self.compound -= 1;
                self.text.push_str("\"'");
                i += 2;
                continue;
            }
            if self.compound == 0 && b[i] == b'"' {
                self.in_quote = !self.in_quote;
                self.text.push('"');
                i += 1;
                continue;
            }
            if !self.in_quote {
                if self.compound == 0 {
                    if b[i..].starts_with(b"/*") {
                        *depth = 1;
                        i += 2;
                        continue;
                    }
                    if b[i..].starts_with(b"//") && (i == 0 || b[i - 1].is_ascii_whitespace()) {
                        break;
                    }
                }
                if b[i] == b';' {
                    return Some(i + 1);
                }
            }
            let ch = raw[i..].chars().next().expect("valid UTF-8");
            self.text.push(ch);
            i += ch.len_utf8();
        }
        self.text.push(' ');
        None
    }
}

fn find_unquoted_semi(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 && bytes[i] == b';' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// `mata` / `mata:` / `m` / `m:` (optionally `mata, strict` style options) alone on a line
/// opens a block, possibly behind `capture` / `quietly` / `noisily` / `version N:` prefixes.
fn is_mata_block_open(trimmed: &str) -> bool {
    if crate::runtime::mata_runtime::prefixed_block_opener(trimmed).is_some() {
        return true;
    }
    let (_, rest) = crate::runtime::peel_prefixes(trimmed);
    let lower = rest.to_ascii_lowercase();
    let Some(rest) = lower.strip_prefix("mata") else {
        return false;
    };
    let rest = rest.trim();
    rest.is_empty() || rest == ":" || (rest.starts_with(',') && !rest.contains(':'))
}

/// Strip `//`, `///`, and nested `/* */` comments from one line, honouring `"..."` and
/// `` `"..."' `` quotes. Returns `(cleaned_line, continues_with_triple_slash)`.
fn strip_comments(line: &str, comment_depth: &mut usize) -> (String, bool) {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    while i < bytes.len() {
        if *comment_depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                *comment_depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                *comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !in_quote && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            out.push_str("`\"");
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            out.push_str("\"'");
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 {
            if bytes[i..].starts_with(b"/*") {
                *comment_depth = 1;
                i += 2;
                continue;
            }
            if bytes[i..].starts_with(b"///") && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                return (out, true);
            }
            if bytes[i..].starts_with(b"//") && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
                break;
            }
        }
        let ch = line[i..].chars().next().expect("char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, false)
}

// =============================================================================================
// adopath / discard
// =============================================================================================

/// Execute `adopath [+|++|-] <dir>`.
///
/// `+` appends, `++` prepends (an entry already on the path moves), `-` removes by name or
/// 1-based position (`_rc = 111` when absent). `BASE` and `SITE` keep their positions but are
/// never searched; `UPDATES` and `STATA` are accepted as no-ops.
pub fn exec_adopath(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    if rest.is_empty() {
        list_adopath(session);
        return Ok(());
    }
    let (op, arg) = if let Some(arg) = rest.strip_prefix("++") {
        ("++", arg)
    } else if let Some(arg) = rest.strip_prefix('+') {
        ("+", arg)
    } else if let Some(arg) = rest.strip_prefix('-') {
        ("-", arg)
    } else {
        return Err(SessionError::syntax(format!(
            "adopath: invalid syntax `{rest}`"
        )));
    };
    let arg = crate::commands::unquote_stata_string(arg.trim())?;
    if arg.is_empty() {
        return Err(SessionError::syntax("adopath: directory required"));
    }
    let mut path = session.ado_path().to_vec();
    match op {
        "-" => {
            let idx = if let Ok(pos) = arg.parse::<usize>() {
                (pos >= 1 && pos <= path.len()).then(|| pos - 1)
            } else {
                match parse_adopath_entry(&arg) {
                    Some(entry) => path.iter().position(|e| *e == entry),
                    None => return Ok(()),
                }
            };
            let Some(idx) = idx else {
                return Err(SessionError::runtime(111, format!("{arg} not in adopath")));
            };
            path.remove(idx);
        }
        _ => {
            let Some(entry) = parse_adopath_entry(&arg) else {
                // StataCorp installation codewords are accepted but never searched.
                return Ok(());
            };
            // A confined session only adds directories beneath its workspace root (sysdir
            // codewords outside it are accepted but never searched: see
            // `open_ado_search_dirs`).
            if let AdoPathEntry::Dir(dir) = &entry {
                session.resolve_dir_path(dir)?;
            }
            path.retain(|e| *e != entry);
            if op == "++" {
                path.insert(0, entry);
            } else {
                path.push(entry);
            }
        }
    }
    session.set_ado_path(path);
    list_adopath(session);
    Ok(())
}

fn parse_adopath_entry(arg: &str) -> Option<AdoPathEntry> {
    Some(match arg {
        "." => AdoPathEntry::Cwd,
        "BASE" => AdoPathEntry::Base,
        "SITE" => AdoPathEntry::Site,
        "PERSONAL" => AdoPathEntry::Personal,
        "PLUS" => AdoPathEntry::Plus,
        "OLDPLACE" => AdoPathEntry::Oldplace,
        "UPDATES" | "STATA" => return None,
        other => AdoPathEntry::Dir(other.trim_end_matches('/').to_string()),
    })
}

fn list_adopath(session: &mut StataSession) {
    let sysdirs = session.ado_sysdirs().clone();
    let lines: Vec<String> = session
        .ado_path()
        .iter()
        .enumerate()
        .map(|(idx, entry)| {
            let (tag, dir) = match entry {
                AdoPathEntry::Base => ("(BASE)".to_string(), "(not searched)".to_string()),
                AdoPathEntry::Site => {
                    let site = session.site_ado_dir().cloned();
                    let lbl = if site.is_some() {
                        dir_label(&site)
                    } else {
                        "(not searched)".to_string()
                    };
                    ("(SITE)".to_string(), lbl)
                }
                AdoPathEntry::Cwd => (String::new(), ".".to_string()),
                AdoPathEntry::Personal => ("(PERSONAL)".to_string(), dir_label(&sysdirs.personal)),
                AdoPathEntry::Plus => ("(PLUS)".to_string(), dir_label(&sysdirs.plus)),
                AdoPathEntry::Oldplace => ("(OLDPLACE)".to_string(), dir_label(&sysdirs.oldplace)),
                AdoPathEntry::Dir(raw) => (String::new(), raw.clone()),
            };
            format!("  [{}]  {tag:<11} \"{dir}\"", idx + 1)
        })
        .collect();
    for line in lines {
        session.write_output_line(&line);
    }
}

fn dir_label(dir: &Option<PathBuf>) -> String {
    dir.as_ref()
        .map(|d| format!("{}/", d.display()))
        .unwrap_or_default()
}

/// Execute `discard`: drop autoloaded programs (do-file programs survive) and clear `r()`,
/// `e()`, `s()` and stored estimates.
pub fn exec_discard(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    if !rest.trim().is_empty() {
        return Err(SessionError::syntax("discard takes no arguments"));
    }
    session.discard_autoloaded_programs();
    crate::outside::may_have_changed();
    crate::estimation::estimates::exec_estimates(session, "clear")?;
    session.clear_estimation();
    session.r_returns_mut().clear();
    session.s_returns_mut().clear();
    Ok(())
}

// =============================================================================================
// Shared tokenizing helpers
// =============================================================================================

/// One option token as typed (`name`, `name(arg)`).
#[derive(Debug, Clone)]
pub(crate) struct OptionToken {
    pub raw: String,
    pub name: String,
    pub arg: Option<String>,
}

impl OptionToken {
    /// `r(198)` when an option that takes no argument has one.
    pub(crate) fn no_arg(&self) -> Result<(), SessionError> {
        if self.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {} takes no argument",
                self.name
            )));
        }
        Ok(())
    }
}

/// Black-box Stata 19.5: an option ends at the parenthesis that closes its argument, so
/// `vce(robust)nolog` is two options. What follows a word that is no `name(...)` stays with it.
fn split_behind_arguments(mut word: &str) -> Vec<String> {
    let mut options = Vec::new();
    let is_name = |text: &str| {
        let mut chars = text.chars();
        chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
            && chars.all(|c| c.is_alphanumeric() || c == '_')
    };
    while let Some(open) = word.find('(').filter(|&open| is_name(&word[..open])) {
        let bytes = word.as_bytes();
        let (mut at, mut depth) = (open + 1, 1);
        while at < bytes.len() && depth > 0 {
            if bytes[at] == b'"' || bytes[at..].starts_with(b"`\"") {
                at = quoted_end(bytes, at);
                continue;
            }
            depth += i32::from(bytes[at] == b'(') - i32::from(bytes[at] == b')');
            at += 1;
        }
        let next = word[at..].chars().next();
        if !next.is_some_and(|c| c.is_alphabetic() || c == '_') {
            break;
        }
        options.push(word[..at].to_string());
        word = &word[at..];
    }
    options.push(word.to_string());
    options
}

/// Split an options string into tokens at top-level whitespace (parentheses and quotes bind) and
/// behind an argument in parentheses.
pub(crate) fn split_option_tokens(text: &str) -> Vec<OptionToken> {
    // Black-box Stata 19.5: blanks may separate an option name from its argument
    // (`touse (`touse')`, `n    (3)`), so a parenthesised word joins the bare name before it.
    let mut words: Vec<String> = Vec::new();
    for mut word in split_top_level_words(text) {
        if word.starts_with('(')
            && let Some(name) = words.pop_if(|name| !name.contains(['(', '"', '`', ',']))
        {
            word.insert_str(0, &name);
        }
        words.extend(split_behind_arguments(&word));
    }
    words
        .into_iter()
        .map(|raw| {
            let (name, arg) = match raw.find('(') {
                Some(open) if raw.ends_with(')') => (
                    raw[..open].trim().to_string(),
                    Some(raw[open + 1..raw.len() - 1].to_string()),
                ),
                _ => (raw.clone(), None),
            };
            OptionToken { raw, name, arg }
        })
        .collect()
}

/// Whether `c` belongs to an option word scanned by [`scan_syntax_options`].
fn is_syntax_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '+' | '$') || !c.is_ascii()
}

/// Scan the options part of a command line the way Stata's `syntax` does (black-box StataNow/SE
/// 19.5), which is stricter than the whitespace split of [`split_option_tokens`]:
///
/// - `name(...)` ends at its matching `)` (quotes protect parentheses), so whatever follows
///   starts a new option without needing a blank: `absorb(a b)vce(robust)` is two options;
/// - blanks may separate a name from its `(...)`;
/// - a name is a run of word characters, a relational operator (`<=`) or any other single
///   character: `zz=2` is the three options `zz`, `=` and `2`, `*a` is `*` and `a`, and a stray
///   `)` is an option of its own;
/// - a bare quoted string is an option whose name lost its closing quote (`"a b"` is `"a b`);
/// - a comma between options and an unclosed quote inside `(...)` are r(198), an unclosed `(` is
///   r(100).
///
/// `raw` is the text an option left over for `*` contributes to `` `options' ``.
pub(crate) fn scan_syntax_options(text: &str) -> Result<Vec<OptionToken>, SessionError> {
    let bytes = text.as_bytes();
    let skip_blanks = |mut i: usize| {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    let mut i = skip_blanks(0);
    while let Some(first) = text[i..].chars().next() {
        let name = if first == '"' || text[i..].starts_with("`\"") {
            let end = quoted_end(bytes, i);
            let quoted = &text[i..end];
            i = end;
            let inner = if let Some(rest) = quoted.strip_prefix("`\"") {
                rest.strip_suffix("\"'").unwrap_or(rest)
            } else {
                let rest = &quoted[1..];
                rest.strip_suffix('"').unwrap_or(rest)
            };
            format!("\"{inner}")
        } else if first == ',' {
            return Err(SessionError::runtime(198, "option , not allowed"));
        } else {
            let word: usize = text[i..]
                .chars()
                .take_while(|&c| is_syntax_word_char(c))
                .map(char::len_utf8)
                .sum();
            let start = i;
            let is_relation = b"<>=!~".contains(&bytes[i]) && bytes.get(i + 1) == Some(&b'=');
            i += word.max(if is_relation { 2 } else { first.len_utf8() });
            text[start..i].to_string()
        };
        i = skip_blanks(i);
        let mut arg = None;
        if bytes.get(i) == Some(&b'(') {
            let open = i + 1;
            let mut depth = 1usize;
            i = open;
            while depth > 0 {
                match bytes.get(i) {
                    None => {
                        return Err(SessionError::runtime(
                            100,
                            format!("option {name}(): unmatched open parenthesis"),
                        ));
                    }
                    Some(b'"') => {
                        i = closed_quote_end(bytes, i)?;
                        continue;
                    }
                    Some(b'`') if bytes.get(i + 1) == Some(&b'"') => {
                        i = closed_quote_end(bytes, i)?;
                        continue;
                    }
                    Some(b'(') => depth += 1,
                    Some(b')') => depth -= 1,
                    Some(_) => {}
                }
                i += 1;
            }
            arg = Some(text[open..i - 1].to_string());
            i = skip_blanks(i);
        }
        let raw = match &arg {
            Some(arg) => format!("{name}({arg})"),
            None => name.clone(),
        };
        out.push(OptionToken { raw, name, arg });
    }
    Ok(out)
}

/// The end (exclusive) of the quoted string starting at `start`, or r(198) when it never closes.
fn closed_quote_end(bytes: &[u8], start: usize) -> Result<usize, SessionError> {
    closed_string_end(bytes, start)
        .ok_or_else(|| SessionError::runtime(198, "invalid syntax: unmatched quote"))
}

/// The value a `string` (not `asis`) option stores (black-box Stata 19.5): its blank-separated
/// words, one level of quotes removed from every word that starts with a quote, rejoined by
/// single blanks. `"a" "b"` stores `a b`, `"a b", all` stores `a b , all`, `x=="a"` is unchanged.
pub(crate) fn requote_string_option(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut words: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = quoted_end(bytes, i);
            words.push(strip_enclosing_quotes(&text[start..i]));
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            words.push(&text[start..i]);
        }
    }
    words.join(" ")
}

/// True when `text` contains a `,` outside `"..."` and `` `"..."' `` quotes.
pub(crate) fn has_unquoted_comma(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_quote && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote && compound == 0 && bytes[i] == b',' {
            return true;
        }
        i += 1;
    }
    false
}

/// Split `text` at whitespace outside quotes, parentheses and brackets.
pub(crate) fn split_top_level_words(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut compound = 0usize;
    let mut in_quote = false;
    let mut start: Option<usize> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if bytes[i..].starts_with(b"`\"") {
            compound += 1;
            start.get_or_insert(i);
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && b == b'"' {
            in_quote = !in_quote;
            start.get_or_insert(i);
            i += 1;
            continue;
        }
        if compound == 0 && !in_quote {
            match b {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth = depth.saturating_sub(1),
                _ => {}
            }
            if b.is_ascii_whitespace() && depth == 0 {
                if let Some(s) = start.take() {
                    out.push(text[s..i].to_string());
                }
                i += 1;
                continue;
            }
        }
        start.get_or_insert(i);
        i += 1;
    }
    if let Some(s) = start {
        out.push(text[s..].to_string());
    }
    out
}

/// Find the end (exclusive) of a quoted string starting at `start` (`"` or `` `" ``): the end of
/// the text when it never closes.
pub(crate) fn quoted_end(bytes: &[u8], start: usize) -> usize {
    closed_string_end(bytes, start).unwrap_or(bytes.len())
}

/// The end (exclusive) of the quoted string starting at `start`, or `None` when it never closes.
pub(super) fn closed_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes[start..].starts_with(b"`\"") {
        let mut depth = 0usize;
        let mut i = start;
        while i < bytes.len() {
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"\"'") {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return Some(i);
                }
            } else {
                i += 1;
            }
        }
        None
    } else {
        let len = bytes[start + 1..].iter().position(|b| *b == b'"')?;
        Some(start + 1 + len + 1)
    }
}

/// Strip one level of `"..."` or `` `"..."' `` quotes when they enclose all of `text`.
pub(crate) fn strip_enclosing_quotes(text: &str) -> &str {
    let quotes = if text.starts_with("`\"") {
        2
    } else {
        usize::from(text.starts_with('"'))
    };
    if quotes > 0 && closed_string_end(text.as_bytes(), 0) == Some(text.len()) {
        &text[quotes..text.len() - quotes]
    } else {
        text
    }
}

fn set_macro_target(session: &mut StataSession, target: &str, value: &str) {
    if let Some(name) = target.strip_prefix("(global)") {
        session.set_global_macro(name.trim(), value);
    } else {
        let name = target.strip_prefix("(local)").unwrap_or(target).trim();
        session.set_local_macro(name, value);
    }
}

fn read_macro_source(session: &StataSession, source: &str) -> String {
    if let Some(name) = source.strip_prefix("(global)") {
        session
            .global_macro(name.trim())
            .unwrap_or_default()
            .to_string()
    } else {
        let name = source.strip_prefix("(local)").unwrap_or(source).trim();
        session.local_macro(name).unwrap_or_default().to_string()
    }
}

// =============================================================================================
// gettoken / tokenize
// =============================================================================================

#[derive(Debug, Clone, Default)]
struct TokenizeOpts {
    parse: Option<Vec<char>>,
    quotes: bool,
    bind: bool,
    match_paren: bool,
}

struct NextToken {
    token: String,
    rest_start: usize,
    quoted: bool,
    matched: Option<char>,
}

/// The length of the quote that opens at `at`: 2 for `` `" ``, 1 for `"` and 0 for none.
fn opening_quote_len(bytes: &[u8], at: usize) -> usize {
    match bytes.get(at) {
        Some(b'"') => 1,
        Some(b'`') if bytes.get(at + 1) == Some(&b'"') => 2,
        _ => 0,
    }
}

/// Extract the next token of `s` per Stata `gettoken` rules.
///
/// Black-box Stata 19.5: only blanks (no tabs) are skipped or separate by default. A quoted string
/// at the start is a token without its quotes, also when it never closes. A quote inside a word
/// keeps the text up to its end in the word (`a"b c"d` is one token) unless `"` is a separator.
fn next_token(s: &str, opts: &TokenizeOpts) -> Result<NextToken, SessionError> {
    let bytes = s.as_bytes();
    let pchars = opts.parse.as_deref().unwrap_or(&[' ']);
    let start = s.len() - s.trim_start_matches(' ').len();
    let plain = |end: usize| NextToken {
        token: s[start..end].to_string(),
        rest_start: end,
        quoted: false,
        matched: None,
    };
    let Some(first) = s[start..].chars().next() else {
        return Ok(plain(start));
    };
    let is_sep = |b: u8| pchars.iter().any(|&c| c.is_ascii() && c as u8 == b);
    let quote = opening_quote_len(bytes, start);
    if quote > 0 {
        let closed = closed_string_end(bytes, start);
        let inner = &s[start + quote..closed.map_or(s.len(), |end| end - quote)];
        // `quotes` keeps the quotes, normalized to compound form whatever the source used.
        let token = if opts.quotes {
            format!("`\"{inner}\"'")
        } else {
            inner.to_string()
        };
        return Ok(NextToken {
            token,
            rest_start: closed.unwrap_or(s.len()),
            quoted: true,
            matched: None,
        });
    }
    if opts.match_paren && first == '(' {
        let mut depth = 0usize;
        let mut j = start;
        while j < bytes.len() {
            if opening_quote_len(bytes, j) > 0 {
                j = closed_string_end(bytes, j).unwrap_or(bytes.len());
                continue;
            }
            // Square brackets count like round ones, but only `)` ends the group.
            match bytes[j] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                _ => {}
            }
            j += 1;
            if depth == 0 {
                if bytes[j - 1] == b']' {
                    break;
                }
                return Ok(NextToken {
                    token: s[start + 1..j - 1].to_string(),
                    rest_start: j,
                    quoted: false,
                    matched: Some(first),
                });
            }
        }
        return Err(SessionError::runtime(132, "too few ')'"));
    }
    if is_sep(bytes[start]) {
        // Black-box Stata 19.5: `gettoken` combines two-character relational operators
        // (`==`, `>=`, `<=`, `!=`, `~=`) when the leading character is in `parse()` and is
        // immediately followed by `=`.
        let is_pair =
            matches!(first, '=' | '>' | '<' | '!' | '~') && bytes.get(start + 1) == Some(&b'=');
        return Ok(plain(start + 1 + usize::from(is_pair)));
    }
    let mut depth = 0usize;
    let mut j = start;
    while j < bytes.len() && (depth > 0 || !is_sep(bytes[j])) {
        if opening_quote_len(bytes, j) > 0 {
            // A quote that never closes runs to the end.
            j = closed_string_end(bytes, j).unwrap_or(bytes.len());
            continue;
        }
        match bytes[j] {
            b'(' | b'[' if opts.bind => depth += 1,
            b')' | b']' if opts.bind => depth = depth.saturating_sub(1),
            _ => {}
        }
        j += 1;
    }
    Ok(plain(j))
}

/// The options of `gettoken` and `tokenize`, with the names in `qed()` and `match()`. As for any
/// built-in command they are lower case and given once (black-box Stata 19.5). `tokenize` has only
/// `parse()`.
fn parse_tokenize_options(
    opts_text: &str,
    is_tokenize: bool,
) -> Result<(TokenizeOpts, Option<String>, Option<String>), SessionError> {
    let mut opts = TokenizeOpts::default();
    let mut qed = None;
    let mut matchname = None;
    let mut seen: Vec<&str> = Vec::new();
    for opt in scan_syntax_options(opts_text)? {
        let refused = || SessionError::option_not_allowed(&opt.name);
        let name = match opt.name.as_str() {
            "p" | "pa" | "par" | "pars" | "parse" => "parse",
            "q" | "qu" | "quo" | "quot" | "quote" | "quotes" => "quotes",
            "m" | "ma" | "mat" | "matc" | "match" => "match",
            "bind" => "bind",
            "qed" => "qed",
            _ => return Err(refused()),
        };
        if seen.contains(&name) || is_tokenize && name != "parse" {
            return Err(refused());
        }
        seen.push(name);
        let mut arg = opt.arg.as_deref().map(str::trim);
        let typed = arg;
        if name != "parse" {
            arg = arg.map(strip_enclosing_quotes);
        }
        // Several words in quotes are read, but no macro can be called that.
        let longest = if name == "qed" { 31 } else { 32 };
        let is_lost = |arg: &str| {
            typed != Some(arg)
                && arg.contains(' ')
                && arg.chars().count() <= longest
                && arg
                    .split(' ')
                    .all(|word| word.is_empty() || is_local_name(word))
        };
        match (name, arg) {
            // An empty `parse()` is the default, and an empty `qed()` or `match()` is none.
            ("parse", Some(arg)) => {
                let chars: Vec<char> = strip_enclosing_quotes(arg).chars().collect();
                opts.parse = Some(chars).filter(|chars| !chars.is_empty());
            }
            ("quotes", None) => opts.quotes = true,
            ("bind", None) => opts.bind = true,
            ("qed" | "match", Some("")) => {}
            ("qed", Some(arg)) if is_lost(arg) => {}
            ("match", Some(arg))
                if is_lost(arg) && arg.starts_with(|c: char| c.is_alphabetic() || c == '_') =>
            {
                opts.match_paren = true;
            }
            ("qed", Some(arg)) if is_local_name(arg) => qed = Some(arg.to_string()),
            ("match", Some(arg)) if is_valid_stata_name(arg) && arg.chars().count() <= 32 => {
                opts.match_paren = true;
                matchname = Some(arg.to_string());
            }
            _ => return Err(refused()),
        }
    }
    Ok((opts, qed, matchname))
}

/// Execute `gettoken emname1 [emname2] : emname3 [, parse() quotes qed() match() bind]`.
pub fn exec_gettoken(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some(colon) = rest.find(':') else {
        return Err(SessionError::syntax("gettoken: `:` required"));
    };
    let targets = group_macro_names(&rest[..colon]);
    if targets.is_empty() || targets.len() > 2 {
        return Err(SessionError::syntax(
            "gettoken: one or two target names required",
        ));
    }
    let (source_part, opts_text) = crate::commands::split_options(&rest[colon + 1..]);
    let sources = group_macro_names(source_part);
    let source = sources
        .first()
        .ok_or_else(|| SessionError::syntax("gettoken: one source macro name required"))?;
    for name in targets.iter().chain([source]) {
        let is_name = match name.strip_prefix("(global)") {
            Some(name) => is_valid_stata_name(name) && name.chars().count() <= 32,
            None => is_local_name(name.strip_prefix("(local)").unwrap_or(name)),
        };
        if !is_name {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
    }
    if sources.len() > 1 {
        return Err(SessionError::runtime(101, "one source macro name allowed"));
    }
    let (opts, qed, matchname) = parse_tokenize_options(opts_text, false)?;
    let text = read_macro_source(session, source);
    // Black-box Stata 19.5: one name may be given for several results, and the last one stays.
    let next = match next_token(&text, &opts) {
        Ok(next) => next,
        Err(error) => {
            set_macro_target(session, &targets[0], "");
            if let Some(qed) = qed {
                set_macro_target(session, &qed, "0");
            }
            return Err(error);
        }
    };
    let rest_text = text[next.rest_start..].to_string();
    if let Some(name) = &matchname {
        set_macro_target(session, name, "");
    }
    set_macro_target(session, &targets[0], &next.token);
    if let Some(second) = targets.get(1) {
        set_macro_target(session, second, &rest_text);
    }
    if let (Some(name), Some(matched)) = (matchname, next.matched) {
        set_macro_target(session, &name, &matched.to_string());
    }
    if let Some(qed) = qed {
        set_macro_target(session, &qed, if next.quoted { "1" } else { "0" });
    }
    Ok(())
}

/// Split `gettoken` macro operands, keeping a `(local)` / `(global)` qualifier with its name, if it
/// has one. The global `_x` is the local `x`.
fn group_macro_names(text: &str) -> Vec<String> {
    let text = text.replace('(', " (").replace(')', ") ");
    let mut out = Vec::new();
    let mut words = text.split_whitespace().peekable();
    while let Some(word) = words.next() {
        if !matches!(word, "(local)" | "(global)") {
            out.push(word.to_string());
            continue;
        }
        let name = words
            .next_if(|name| !name.starts_with('('))
            .unwrap_or_default();
        out.push(match name.strip_prefix('_') {
            Some(local) if word == "(global)" && !local.is_empty() => local.to_string(),
            _ => format!("{word}{name}"),
        });
    }
    out
}

/// The text and the options of `tokenize`. Black-box Stata 19.5: the text is one quoted string, or
/// everything up to the first comma, also one inside quotes, parentheses or brackets. A tab, which
/// can come from a macro, is no blank.
fn tokenize_operands(rest: &str) -> Result<(&str, &str), SessionError> {
    let rest = rest.trim_matches(' ');
    let quote = opening_quote_len(rest.as_bytes(), 0);
    let (text, options) = if quote == 0 {
        rest.split_once(',').unwrap_or((rest, ""))
    } else {
        let end = closed_string_end(rest.as_bytes(), 0)
            .ok_or_else(|| SessionError::syntax("invalid syntax"))?;
        let after = rest[end..].trim_start_matches(' ');
        let options = match after.strip_prefix(',') {
            None if !after.is_empty() => {
                return Err(SessionError::runtime(101, format!("{after} not allowed")));
            }
            options => options.unwrap_or_default(),
        };
        (&rest[quote..end - quote], options)
    };
    // Commas behind the last option are ignored.
    let options = options.trim_end_matches([' ', ',']);
    if options.contains('\t') && options.trim_ascii().is_empty() || options.ends_with('\t') {
        return Err(SessionError::syntax("invalid option"));
    }
    Ok((text, options))
}

/// Execute `tokenize [string] [, parse("pchars")]`: store tokens in locals `1`, `2`, ... and
/// clear stale higher-numbered positional locals.
pub fn exec_tokenize(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (text, opts_text) = tokenize_operands(rest)?;
    let (opts, ..) = parse_tokenize_options(opts_text, true)?;
    let mut tokens = Vec::new();
    let mut remaining = text;
    while !remaining.trim_start_matches(' ').is_empty() {
        let next = next_token(remaining, &opts)?;
        tokens.push(next.token);
        remaining = &remaining[next.rest_start..];
    }
    session.set_tokens(tokens);
    Ok(())
}

// =============================================================================================
// Variable-list and numlist expansion
// =============================================================================================

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VarlistRules {
    pub ts: bool,
    pub fv: bool,
}

/// Resolve one variable name: exact match, else a unique abbreviation (`_rc = 111` when none
/// or ambiguous).
pub(crate) fn resolve_var_abbrev(
    session: &StataSession,
    name: &str,
) -> Result<String, SessionError> {
    let ds = session.dataset();
    if ds.variable(name).is_some() {
        return Ok(name.to_string());
    }
    if !name.is_empty() && !name.contains(['*', '?', '~']) && session.varabbrev() {
        let matches: Vec<&str> = ds
            .variables()
            .iter()
            .map(|v| v.name.as_str())
            .filter(|v| v.starts_with(name))
            .collect();
        match matches.len() {
            1 => return Ok(matches[0].to_string()),
            0 => {}
            _ => {
                return Err(SessionError::runtime(
                    111,
                    format!("{name} ambiguous abbreviation"),
                ));
            }
        }
    }
    Err(SessionError::runtime(
        111,
        format!("variable {name} not found"),
    ))
}

fn wildcard_matches(session: &StataSession, pattern: &str) -> Vec<String> {
    let pattern = pattern.replace('~', "*");
    session
        .dataset()
        .variables()
        .iter()
        .filter(|v| crate::commands::wildcard_match(&pattern, &v.name))
        .map(|v| v.name.clone())
        .collect()
}

/// Expand a plain (operator-free) varlist token: `_all`, `*`, wildcards, ranges, abbreviations.
fn expand_plain_token(session: &StataSession, tok: &str) -> Result<Vec<String>, SessionError> {
    if tok == "_all" || tok == "*" {
        return Ok(session
            .dataset()
            .variables()
            .iter()
            .map(|v| v.name.clone())
            .collect());
    }
    if tok.contains(['*', '?', '~']) {
        // Black-box Stata 19.5: `~` stands for any characters in the name of a single variable.
        let is_single = tok.contains('~');
        if is_single && tok.contains('*') {
            return Err(SessionError::syntax(format!("{tok} invalid name")));
        }
        let found = wildcard_matches(session, tok);
        if found.is_empty() || (is_single && found.len() > 1) {
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found"),
            ));
        }
        return Ok(found);
    }
    if let Some((a, b)) = tok.split_once('-') {
        if a.is_empty() || b.is_empty() || b.contains('-') {
            return Err(SessionError::syntax(format!("{tok} invalid name")));
        }
        let a = resolve_var_abbrev(session, a)?;
        let b = resolve_var_abbrev(session, b)?;
        let ds = session.dataset();
        let ia = ds.variable_index(&a).expect("resolved");
        let ib = ds.variable_index(&b).expect("resolved");
        if ia > ib {
            return Err(SessionError::runtime(
                111,
                format!("{tok}: variables out of order"),
            ));
        }
        return Ok(ds.variables()[ia..=ib]
            .iter()
            .map(|v| v.name.clone())
            .collect());
    }
    Ok(vec![resolve_var_abbrev(session, tok)?])
}

/// Parsed categorical factor-variable operator (`i`, `2`, `i02`, `i(2 0 2)`, `2b`, `2o`, `i2b2`,
/// `i2o2`, `ib(02)`, `ib(#02)`, `ibn`, `o2`, `io(0/2)`, `ib1o(0 2)`, `i(1 2)b1o2`, `2b1o`, `o2b1`,
/// ...), verified black-box against StataNow/SE 19.5.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedCatFvOp {
    pub(crate) levels: Vec<i64>,
    /// Explicitly written lead levels ONLY (`<digits>`, `i<digits>`, `i(<numlist>)`), excluding
    /// implicitly added numeric base `bk` or omits, so `i2b1`, `2b1`, `i(2)b1`, `1b2` still have a
    /// unique lead level when distributed over `o.<var>` or stripped by `c.(...)`.
    pub(crate) lead_levels: Vec<i64>,
    pub(crate) base: Option<String>,
    pub(crate) omits: Vec<i64>,
    /// Omitted levels from the final `o<spec>` clause (used by `#` interaction zipping when
    /// multiple `o` clauses appear on one token, e.g. `o1o2.g#o1.h` -> `io2.g#io1.h`).
    pub(crate) last_omit_clause: Vec<i64>,
    /// True when the base came from resolving bare `b` (`1b`, `2.b`, `o2b`, `1b.(...)`), as
    /// opposed to an explicit `b<arg>` (`1b1`, `ib1`, `i1b1`, `ib1.(1.g)`). Stata treats a
    /// bare-`b` component as marked on the RHS of a same-variable `#` interaction (`2o.g#1b.g`
    /// and `2o.g#1b.(2.g)` -> `r(198)`), whereas explicit `b<k>` is unmarked (`2o.g#1b1.g` and
    /// `2o.g#ib1.(1.g)` -> `rc 0`).
    pub(crate) bare_b_base: bool,
}

fn balanced_paren_end(s: &str) -> Option<usize> {
    if !s.starts_with('(') {
        return None;
    }
    let mut depth = 0usize;
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse and canonicalize a parenthesized FV base argument (`ib(...)` / `b(...)`).
///
/// Black-box StataNow/SE 19.5 rules:
/// - Keywords are case-sensitive lowercase: `first`, `last`, `freq`, `none` (normalized to `"n"`).
/// - Positional base `#<nonneg_int>` (including `#0`; leading zeros stripped: `#02` -> `#2`).
/// - Single non-negative integer (`02` -> `"2"`). Multi-value numlists, range syntax (`0/0`,
///   `2/2`), negatives, decimals, uppercase keywords, and empty parens are rejected (`r(111)`,
///   or `r(198)` after a bare leading digit prefix like `2b(1 2)`).
fn parse_fv_base_paren(inner: &str, bare_digit_lead: bool) -> Result<String, i32> {
    let err_rc = if bare_digit_lead { 198 } else { 111 };
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Err(err_rc);
    }
    if trimmed == "none" {
        return Ok("n".to_string());
    }
    if matches!(trimmed, "first" | "last" | "freq") {
        return Ok(format!("({trimmed})"));
    }
    if let Some(rest) = trimmed.strip_prefix('#') {
        if rest.is_empty() {
            return Err(198);
        }
        if rest.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = rest.parse::<u64>()
        {
            return Ok(format!("(#{n})"));
        }
        return Err(err_rc);
    }
    if trimmed.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = trimmed.parse::<i64>()
    {
        return Ok(n.to_string());
    }
    Err(err_rc)
}

/// Classify the first offending token in an invalid parenthesized FV numlist (`i(...)` / `o(...)`)
/// into StataNow/SE 19.5's exact `r(111)` vs `r(198)` error code split.
fn classify_invalid_fv_numlist_err(trimmed: &str, bare_digit_lead: bool) -> i32 {
    if bare_digit_lead || trimmed.is_empty() {
        return 198;
    }
    let is_plain_nonneg_int = |tok: &str| -> bool {
        if tok.is_empty() {
            return false;
        }
        if let Some(rest) = tok.strip_prefix('-') {
            !rest.is_empty() && rest.bytes().all(|b| b == b'0')
        } else {
            tok.bytes().all(|b| b.is_ascii_digit())
        }
    };
    let classify_plain_tok = |tok: &str| -> i32 {
        let rest = tok.strip_prefix('-').unwrap_or(tok);
        if rest.is_empty() || rest.starts_with('.') {
            return 198;
        }
        if rest.as_bytes()[0].is_ascii_digit() {
            let d = rest.bytes().take_while(u8::is_ascii_digit).count();
            if d == rest.len() || rest.as_bytes()[d] == b'.' {
                // Negative plain integer (`-1`) or `<digits>.<...>` (`2.0`, `1.a`, `1.0e1`,
                // `1.0:2`, `-2.0`) -> r(198).
                return 198;
            }
            // `<digits><non-dot>` (`1:2.0`, `1:3`, `1e1`, `1:a`) -> r(111).
            return 111;
        }
        111
    };

    // Walk left-to-right across space/comma/slash-delimited tokens (keeping `(...)` intact).
    // Once a valid `(...)` stepped token has been parsed, any subsequent invalid token in the
    // numlist fails with r(198) (`i(1(1)3 foo)`, `i(1(1)3 a.b)`, `i(1 2(1)4 a.b)`).
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut seen_step_paren = false;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b',' | b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                b' ' | b'\t' | b',' | b'/' if depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let seg = &trimmed[start..i];
        if let Some(open) = seg.find('(') {
            let prefix = &seg[..open];
            if !prefix.is_empty() && !is_plain_nonneg_int(prefix) {
                return if seen_step_paren {
                    198
                } else {
                    classify_plain_tok(prefix)
                };
            }
            let after_open = &seg[open + 1..];
            let Some(close) = after_open.find(')') else {
                return 198;
            };
            let step = after_open[..close].trim();
            if step.is_empty() {
                return 198;
            }
            let step_digits = step.strip_prefix('-').unwrap_or(step);
            if step_digits.is_empty() || !step_digits.bytes().all(|b| b.is_ascii_digit()) {
                return if seen_step_paren {
                    198
                } else {
                    classify_plain_tok(step)
                };
            }
            if step_digits.bytes().all(|b| b == b'0') {
                return 198;
            }
            let suffix = &after_open[close + 1..];
            if !suffix.is_empty() && !is_plain_nonneg_int(suffix) {
                return 198;
            }
            seen_step_paren = true;
        } else if !is_plain_nonneg_int(seg) {
            return if seen_step_paren {
                198
            } else {
                classify_plain_tok(seg)
            };
        }
    }
    198
}

/// Parse a parenthesized FV level/omit numlist (`i(...)`, `o(...)`, `io(...)`).
///
/// Black-box StataNow/SE 19.5 rules: accepts only non-empty non-negative integer numlists
/// (digits, `-0`, `,`, `/`, stepped `a(d)b`, whitespace) with non-zero step. Invalid inputs
/// classify left-to-right into exact `r(111)` vs `r(198)` error codes.
fn parse_fv_numlist_paren(inner: &str, bare_digit_lead: bool) -> Result<Vec<i64>, i32> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Err(198);
    }
    let has_only_allowed_chars = trimmed.bytes().all(|b| {
        b.is_ascii_digit() || matches!(b, b'-' | b' ' | b'\t' | b',' | b'/' | b'(' | b')')
    });
    if !has_only_allowed_chars {
        return Err(classify_invalid_fv_numlist_err(trimmed, bare_digit_lead));
    }
    // Reject zero step in stepped range notation `a(0)b` (`i(1(0)1).g` -> r(198)).
    let mut scan = trimmed;
    while let Some(open) = scan.find('(') {
        let after = &scan[open + 1..];
        let Some(close) = after.find(')') else {
            return Err(198);
        };
        let step_str = after[..close].trim();
        let step_digits = step_str.strip_prefix('-').unwrap_or(step_str);
        if !step_digits.is_empty() && step_digits.bytes().all(|b| b == b'0') {
            return Err(198);
        }
        scan = &after[close + 1..];
    }
    if let Ok(nums) = crate::runtime::control_flow::expand_numlist(trimmed)
        && !nums.is_empty()
        && nums
            .iter()
            .all(|n| n.is_finite() && *n >= 0.0 && n.fract() == 0.0)
    {
        return Ok(nums.into_iter().map(|n| n as i64).collect());
    }
    Err(198)
}

/// Whether `op` is a valid non-categorical continuous/omit FV operator (`c`, `cc`, `o`, `oo`,
/// `co`, `oc`, `coo`, ...): non-empty and consisting exclusively of `c`/`o` letters.
pub(crate) fn is_non_cat_fv_op(op: &str) -> bool {
    !op.is_empty()
        && op
            .bytes()
            .all(|b| matches!(b.to_ascii_lowercase(), b'c' | b'o'))
}

/// Single authoritative factor-variable operator parser shared by `expand_varlist` (`syntax
/// varlist(fv)`) and `signestimationsample`, matching StataNow/SE 19.5 black-box semantics.
///
/// - Returns `Ok(None)` for valid non-categorical FV operators (`c`, `cc`, `co`, `oc`, `o`, `oo`, ...).
/// - Returns `Ok(Some(ParsedCatFvOp))` for valid categorical FV operators.
/// - Returns `Err(111)` or `Err(198)` for invalid FV operators (preserving Stata's exact error
///   code split between invalid parenthesized arguments and invalid operator syntax).
pub(crate) fn parse_cat_fv_op(op: &str) -> Result<Option<ParsedCatFvOp>, i32> {
    parse_cat_fv_op_with_seed(None, op, false, false)
}

/// Parse a categorical FV operator `op`, optionally continuing from an outer `<cat_op>.(...)`
/// seed (`seed = Some(outer)`) for parenthesized categorical group distribution (`ib1.(2o.g h)`,
/// `1b.(2b.g h)`, `2.(1b.g h)`, `o2.(o1.g h)`, `2.(b.g)`, `ib(first).(ibn.g h)`).
///
/// - `from_group`: true when `op` appeared inside `<outer_cat>.(...)` (so an inner bare `b`
///   with no explicit base resolves to `i(0 k)b0ok`, matching StataNow/SE 19.5 `2.(b.g)` /
///   `o2.(b.g)` vs multi-dot `2.b.g` -> `i2b2.g`).
/// - `has_dot_sep`: true when `op` was concatenated across dot-separated segments (`1.c(1)`,
///   `2.b(a)`, `1.i(a)`), disabling single-segment `bare_digit_lead` `r(198)` suppression.
fn parse_cat_fv_op_with_seed(
    seed: Option<&ParsedCatFvOp>,
    op: &str,
    from_group: bool,
    has_dot_sep: bool,
) -> Result<Option<ParsedCatFvOp>, i32> {
    if op.is_empty() {
        return Err(198);
    }
    if seed.is_none() {
        if is_non_cat_fv_op(op) {
            return Ok(None);
        }
        // Non-categorical `c`/`o` prefix ending with `c(` (`c(1)`, `c()`, `c(1)o`, `cc(1)`,
        // `oc(1)`, `ooc(1)`, `coc(1)`, `oc()`) returns r(111), while `co(1)` returns r(198).
        if !op.as_bytes()[0].is_ascii_digit() {
            let after_co = op.trim_start_matches(['c', 'C', 'o', 'O']);
            if after_co.starts_with('(') {
                let before_len = op.len() - after_co.len();
                if before_len > 0 && matches!(op.as_bytes()[before_len - 1], b'c' | b'C') {
                    return Err(111);
                }
            }
        }
        if op.eq_ignore_ascii_case("i") {
            return Ok(Some(ParsedCatFvOp {
                levels: Vec::new(),
                lead_levels: Vec::new(),
                base: None,
                omits: Vec::new(),
                last_omit_clause: Vec::new(),
                bare_b_base: false,
            }));
        }
    }

    let mut s = op;
    let mut levels: Vec<i64> = seed.map(|o| o.levels.clone()).unwrap_or_default();
    let mut lead_levels: Vec<i64> = seed.map(|o| o.lead_levels.clone()).unwrap_or_default();
    let mut omits: Vec<i64> = seed.map(|o| o.omits.clone()).unwrap_or_default();
    let mut last_omit_clause: Vec<i64> =
        seed.map(|o| o.last_omit_clause.clone()).unwrap_or_default();
    let seed_had_omits = seed.is_some_and(|o| !o.omits.is_empty());
    let mut inner_had_digit_lead = false;
    let mut seen_numlist_paren = false;
    let mut last_was_paren = false;

    if s.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        let d = s.bytes().take_while(u8::is_ascii_digit).count();
        let lvl = s[..d].parse::<i64>().map_err(|_| 198i32)?;
        levels.push(lvl);
        lead_levels.push(lvl);
        inner_had_digit_lead = true;
        s = &s[d..];
    }

    // Black-box StataNow/SE 19.5 modifier algebra:
    // - `i` / `i<lvl>` / `i(<numlist>)` can appear repeatedly anywhere in a categorical FV
    //   operator (`ii`, `i1i2`, `o1i2`, `ib1i2`, `ib(1)i`, `1bi`, `1ib`, `o2bi`, `o2ib`).
    // - Identical repeated explicit bases (`bnbn`, `b1b1`, `ib1b(1)`, `ib(first)b(first)`,
    //   `ib(#1)b(#1)`, `ib(none)bn`, `ibnb(none)`) are idempotent; unparenthesized `bn` also
    //   overrides a prior keyword base (`ib(first)bn`, `ib(last)bn`, `ib(freq)bn`). Other
    //   conflicting explicit `b<arg>` pairs return r(198).
    // - An explicit `b<arg>` overrides any bare `b` anywhere in the token (`1bbn`, `1bobn`,
    //   `1obbn`, `o2bbn`, `i(1 2)bbn`, `1bo2bn`, `2o1bbn`, `bo1obn`, `bo1ob2`, `1b.(2b.g)`).
    // - Bare `o` or bare `i` before an explicit `o<spec>` or `i<spec>` is cleared by that
    //   subsequent explicit spec (`obo1`, `boo1`, `1obo1`, `1io1b`, `boi2`, `ibi2` -> `i<k>b<k>`),
    //   while a trailing bare `o` or trailing bare `i` after levels/omits + bare `b` produces
    //   `i(0 <k>)b0o<k>` (`1bo`, `o2bo`, `1bi`, `1ib`, `o2bi`, `o2ib`, `2.(b.g)`, `o2.(b.g)`).
    let bare_digit_lead = seed.is_none() && !has_dot_sep && inner_had_digit_lead;
    let mut explicit_base: Option<String> = seed.and_then(|o| o.base.clone());
    let mut seen_paren_b = false;
    let mut had_bare_b = false;
    let mut had_bare_o = false;
    let mut trailing_bare_o = false;
    // A leading digit on the inner op (`1b` inside `o(1 1).(1b.g)`) is an explicit lead level
    // and clears the group's implicit bare-`i` marker (unlike bare `b` in `2.(b.g)` / `o2.(b.g)`).
    let mut trailing_bare_i = from_group && !inner_had_digit_lead;
    let mut had_explicit_o = seed_had_omits;

    while !s.is_empty() {
        let ch = s.as_bytes()[0].to_ascii_lowercase();
        // No operator has a character outside ASCII.
        let rest = s.get(1..).ok_or(198i32)?;
        match ch {
            b'i' => {
                if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    let d = rest.bytes().take_while(u8::is_ascii_digit).count();
                    let lvl = rest[..d].parse::<i64>().map_err(|_| 198i32)?;
                    levels.push(lvl);
                    lead_levels.push(lvl);
                    trailing_bare_o = false;
                    trailing_bare_i = false;
                    last_was_paren = false;
                    s = &rest[d..];
                } else if rest.starts_with('(') {
                    let end = balanced_paren_end(rest).ok_or(198i32)?;
                    let nums = parse_fv_numlist_paren(&rest[1..end], bare_digit_lead)?;
                    levels.extend(nums.iter().copied());
                    lead_levels.extend(nums);
                    trailing_bare_o = false;
                    trailing_bare_i = false;
                    seen_numlist_paren = true;
                    last_was_paren = true;
                    s = &rest[end + 1..];
                } else {
                    if !lead_levels.is_empty() || !omits.is_empty() {
                        trailing_bare_i = true;
                    }
                    last_was_paren = false;
                    s = rest;
                }
            }
            b'b' => {
                let has_explicit_arg = rest.starts_with('(')
                    || matches!(rest.as_bytes().first(), Some(b'n' | b'N'))
                    || rest.as_bytes().first().is_some_and(u8::is_ascii_digit);
                if has_explicit_arg {
                    let (new_val, is_unparen_bn, is_paren) =
                        if matches!(rest.as_bytes().first(), Some(b'n' | b'N')) {
                            s = &rest[1..];
                            ("n".to_string(), true, false)
                        } else if rest.starts_with('(') {
                            let end = balanced_paren_end(rest).ok_or(198i32)?;
                            let parsed = parse_fv_base_paren(&rest[1..end], bare_digit_lead)?;
                            s = &rest[end + 1..];
                            (parsed, false, true)
                        } else {
                            let d = rest.bytes().take_while(u8::is_ascii_digit).count();
                            let n = rest[..d].parse::<i64>().map_err(|_| 198i32)?;
                            s = &rest[d..];
                            (n.to_string(), false, false)
                        };
                    if let Some(prev) = explicit_base.as_deref() {
                        if prev == new_val {
                            seen_paren_b |= is_paren;
                        } else if is_unparen_bn && matches!(prev, "(first)" | "(last)" | "(freq)") {
                            explicit_base = Some(new_val);
                        } else {
                            return Err(198);
                        }
                    } else {
                        explicit_base = Some(new_val);
                        seen_paren_b = is_paren;
                    }
                    last_was_paren = is_paren;
                } else {
                    had_bare_b = true;
                    last_was_paren = false;
                    s = rest;
                }
            }
            b'o' => {
                let has_explicit_arg = rest.starts_with('(')
                    || rest.as_bytes().first().is_some_and(u8::is_ascii_digit);
                if has_explicit_arg {
                    had_explicit_o = true;
                    trailing_bare_o = false;
                    trailing_bare_i = false;
                    let added: Vec<i64> = if rest.starts_with('(') {
                        let end = balanced_paren_end(rest).ok_or(198i32)?;
                        let nums = parse_fv_numlist_paren(&rest[1..end], bare_digit_lead)?;
                        seen_numlist_paren = true;
                        last_was_paren = true;
                        s = &rest[end + 1..];
                        nums
                    } else {
                        let d = rest.bytes().take_while(u8::is_ascii_digit).count();
                        let olvl = rest[..d].parse::<i64>().map_err(|_| 198i32)?;
                        last_was_paren = false;
                        s = &rest[d..];
                        vec![olvl]
                    };
                    last_omit_clause = added.clone();
                    omits.extend(added);
                } else {
                    had_bare_o = true;
                    trailing_bare_o = true;
                    last_was_paren = false;
                    s = rest;
                }
            }
            b'c' => {
                return Err(if rest.starts_with('(') && !bare_digit_lead {
                    111
                } else {
                    198
                });
            }
            b'(' if explicit_base.is_some() => {
                return Err(if bare_digit_lead || last_was_paren {
                    198
                } else {
                    111
                });
            }
            _ => {
                // Black-box StataNow/SE 19.5 post-`b(...)` partition: contrast/TS-diff/FV
                // operator letters `{a, c, d, e, g, h, j, o, p, q, r, s, u}` always return
                // r(198), while non-operator letters `{k, m, n, t, v, w, x, y, z}` and digits
                // return r(111) when `seen_paren_b && !bare_digit_lead && !seen_numlist_paren`.
                let is_reserved_op_letter = matches!(
                    ch,
                    b'a' | b'c'
                        | b'd'
                        | b'e'
                        | b'g'
                        | b'h'
                        | b'j'
                        | b'o'
                        | b'p'
                        | b'q'
                        | b'r'
                        | b's'
                        | b'u'
                );
                return Err(
                    if seen_paren_b
                        && !bare_digit_lead
                        && !seen_numlist_paren
                        && !is_reserved_op_letter
                    {
                        111
                    } else {
                        198
                    },
                );
            }
        }
    }

    let single_lead_lvl = {
        let mut it = lead_levels.iter().copied();
        it.next().filter(|&f| it.all(|x| x == f))
    };
    let lead_list = !lead_levels.is_empty() && single_lead_lvl.is_none();

    // End-of-token resolution for bare `o` (when no explicit `o<spec>` was written).
    if had_bare_o && !had_explicit_o {
        if let Some(lvl) = single_lead_lvl {
            omits.push(lvl);
            last_omit_clause = vec![lvl];
        } else if !lead_list {
            // `ib1o`, `ibno`, `b1o`, `bno`, `ib(first)o`, `bo`, `ibo`, `ib1io` -> r(198).
            return Err(198);
        }
    }

    // End-of-token resolution for `base` (`explicit_base` overrides any bare `b`).
    let mut base = explicit_base;
    let mut resolved_bare_b = false;
    if had_bare_b && base.is_none() {
        resolved_bare_b = true;
        let unique_omit_lvl = {
            let mut it = omits.iter().copied();
            it.next().filter(|&first| it.all(|x| x == first))
        };
        let force_base_zero = trailing_bare_o || trailing_bare_i;
        if lead_list {
            // `i(1 2)b`, `i(1 2)bi`, `1i2b`, `2.(1b.g)`, `1b.2b.g` (no explicit `b<arg>`) -> r(198).
            return Err(198);
        } else if let Some(lvl) = single_lead_lvl {
            if !had_explicit_o && !had_bare_o {
                if trailing_bare_i {
                    // `1bi`, `1ib`, `i1bi`, `i1ib`, `bi2i`, `2.(b.g)`, `2.(ib.g)` -> `i(0 k)b0ok`.
                    omits.push(lvl);
                    last_omit_clause = vec![lvl];
                    base = Some("0".to_string());
                } else {
                    // `2b`, `i(2)b`, `i(2 2)b`, `bi2`, `ibi2`, `2.b` -> `i2b2`.
                    base = Some(lvl.to_string());
                }
            } else if had_bare_o && !had_explicit_o {
                // `1bo`, `1ob`, `1boi`, `1obi`, `2.(bo.g)` -> `i(0 k)b0ok`;
                // `boi2`, `bo.2` (bare `o` preceded `i2`) -> `i2b2`.
                base = Some(if force_base_zero {
                    "0".to_string()
                } else {
                    lvl.to_string()
                });
            } else if unique_omit_lvl == Some(lvl) {
                // `2o2b`, `1bo1`, `1obo1`, `1io1b` -> `i<k>b<k>`;
                // `1bo1o`, `1o1bi`, `1o1ib`, `1bo1i` -> `i(0 <k>)b0o<k>`.
                base = Some(if force_base_zero {
                    "0".to_string()
                } else {
                    lvl.to_string()
                });
            } else {
                // `1bo2`, `i1bo2`, `2o1b`, `o2.(1b.g)` -> r(198).
                return Err(198);
            }
        } else if let Some(olvl) = unique_omit_lvl {
            // `o2b`, `io2b`, `bo1`, `obo1`, `o2.b` -> `i<k>b<k>`;
            // `o1ob`, `o2bo`, `o2bi`, `o2ib`, `bo2i`, `o2.(b.g)` -> `i(0 <k>)b0o<k>`.
            levels.push(olvl);
            base = Some(if force_base_zero {
                "0".to_string()
            } else {
                olvl.to_string()
            });
        } else {
            // `b`, `ib`, `bi`, `bo`, `ibo`, `o(1 2)b`, `o(1 2)bi`, `i.(b.g)` -> r(198).
            return Err(198);
        }
    }

    // Black-box StataNow/SE 19.5: every token carrying explicit levels includes any explicit
    // numeric base and any omitted levels in its effective level set (`2b1`, `i2b1`, `2o1`,
    // `o1i2`, `o(1 2)i3`, `i(0 1)o2`, `o2.(1.g)`, `1b.(o2.g)`).
    if !levels.is_empty() {
        if let Some(bk) = base.as_deref().and_then(|b| b.parse::<i64>().ok()) {
            levels.push(bk);
        }
        if !omits.is_empty() {
            levels.extend(omits.iter().copied());
        }
    }

    Ok(Some(ParsedCatFvOp {
        levels,
        lead_levels,
        base,
        omits,
        last_omit_clause,
        bare_b_base: seed.is_some_and(|o| o.bare_b_base) || resolved_bare_b,
    }))
}

/// Strip base from an outer categorical operator when descending into a nested `c.(...)` group
/// (`1b.(c.(o.x1))` -> `i1o1.x1`, `2b1.(c.(o.x1))` -> `i2o2.x1`, `2b1.(c.(g#h))` -> `2.g#2.h`,
/// `1b.(c.(g#h))` -> `1o.g#1o.h`, `i(1 2)b1.(c.(o.x1))` -> `i(1 2).x1`).
fn strip_base_for_c_group(outer: &ParsedCatFvOp) -> ParsedCatFvOp {
    let mut omits = outer.omits.clone();
    let mut last_omit_clause = outer.last_omit_clause.clone();
    let unique_lead = {
        let mut it = outer.lead_levels.iter().copied();
        it.next().filter(|&f| it.all(|x| x == f))
    };
    if omits.is_empty()
        && let Some(lvl) = unique_lead
        && outer.base.as_deref().and_then(|b| b.parse::<i64>().ok()) == Some(lvl)
    {
        omits.push(lvl);
        last_omit_clause = vec![lvl];
    }
    let mut levels = outer.lead_levels.clone();
    if !levels.is_empty() && !omits.is_empty() {
        levels.extend(omits.iter().copied());
    }
    ParsedCatFvOp {
        levels,
        lead_levels: outer.lead_levels.clone(),
        base: None,
        omits,
        last_omit_clause,
        bare_b_base: false,
    }
}

/// Render a canonical `ParsedCatFvOp` back to an FV operator string that round-trips cleanly
/// through `parse_cat_fv_op` (including preserving both full `omits` and the final
/// `last_omit_clause` via `o<extra>o<last>` when an outer `o<spec>.(...)` merges with an inner
/// `o<spec>` so standalone rendering sees the union while `#` interaction zipping uses only the
/// inner clause).
fn render_parsed_cat_fv_op(op: &ParsedCatFvOp) -> String {
    let lvls_src = if !op.lead_levels.is_empty() {
        &op.lead_levels
    } else {
        &op.levels
    };
    let lvls: std::collections::BTreeSet<i64> = lvls_src.iter().copied().collect();
    let num_base = op.base.as_deref().and_then(|b| b.parse::<i64>().ok());
    let mut last_omits: Vec<i64> = if !op.last_omit_clause.is_empty() {
        op.last_omit_clause.clone()
    } else {
        let s: std::collections::BTreeSet<i64> = op.omits.iter().copied().collect();
        s.into_iter().collect()
    };
    let mut extra_omits: Vec<i64> = {
        let s: std::collections::BTreeSet<i64> = op
            .omits
            .iter()
            .copied()
            .filter(|v| !last_omits.contains(v))
            .collect();
        s.into_iter().collect()
    };
    // Only strip numeric base from `last_omits` when it is the single-slot `[bk]` and no earlier
    // `extra_omits` clause would otherwise become the new `last_omit_clause` on re-parse
    // (`ib1.(o1.g)` -> `ib1.g`, `1b.(o.g)` -> `i1b1.g`, while `1b.(o(1 1).g#o(3 4).h)` keeps
    // `o(1 1)` and `2b1.(o.(x1#o1.g))` keeps `o2o1`).
    if let Some(bk) = num_base {
        extra_omits.retain(|&v| v != bk);
        if extra_omits.is_empty() && last_omits.as_slice() == [bk] {
            last_omits.clear();
        }
    }
    let append_omit_clause = |out: &mut String, list: &[i64]| {
        if list.len() == 1 {
            out.push('o');
            out.push_str(&list[0].to_string());
        } else if list.len() > 1 {
            out.push_str("o(");
            for (i, o) in list.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(&o.to_string());
            }
            out.push(')');
        }
    };
    let mut out = String::from("i");
    if lvls.len() == 1 {
        out.push_str(&lvls.iter().next().unwrap().to_string());
    } else if lvls.len() > 1 {
        out.push('(');
        for (i, lvl) in lvls.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&lvl.to_string());
        }
        out.push(')');
    }
    if let Some(b) = &op.base {
        out.push('b');
        out.push_str(b);
    }
    append_omit_clause(&mut out, &extra_omits);
    append_omit_clause(&mut out, &last_omits);
    out
}

/// Render a `ParsedCatFvOp` for standalone display (merging any `extra_omits` and
/// `last_omit_clause` into a single sorted `o(...)` clause, e.g. `o2.o1.l.g` -> `io(1 2)L.g`).
fn render_parsed_cat_fv_op_merged_omits(op: &ParsedCatFvOp) -> String {
    let mut merged = op.clone();
    merged.lead_levels = op.levels.clone();
    let all_omits: Vec<i64> = op
        .omits
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<i64>>()
        .into_iter()
        .collect();
    merged.last_omit_clause = all_omits;
    render_parsed_cat_fv_op(&merged)
}

#[derive(Debug, Clone)]
enum ParsedFvOp {
    Cat(ParsedCatFvOp),
    NonCat { has_c: bool, has_o: bool },
}

impl ParsedFvOp {
    fn is_cat(&self) -> bool {
        matches!(self, Self::Cat(_))
    }

    fn noncat_prefix(&self) -> Option<&'static str> {
        match self {
            Self::NonCat {
                has_c: true,
                has_o: true,
            } => Some("co"),
            Self::NonCat {
                has_c: false,
                has_o: true,
            } => Some("o"),
            Self::NonCat {
                has_c: true,
                has_o: false,
            } => Some("c"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedPieceOps {
    fv_op: Option<ParsedFvOp>,
    ts_list: Vec<String>,
    ts_has_ds: bool,
}

impl ParsedPieceOps {
    fn has_fv(&self) -> bool {
        self.fv_op.is_some()
    }

    fn has_cat_fv(&self) -> bool {
        self.fv_op.as_ref().is_some_and(ParsedFvOp::is_cat)
    }

    fn has_ts(&self) -> bool {
        !self.ts_list.is_empty()
    }
}

fn raw_ts_has_diff_or_seasonal(raw_ts: &str) -> bool {
    raw_ts
        .bytes()
        .any(|b| matches!(b, b'd' | b'D' | b's' | b'S'))
}

/// The factor-variable letters and the time-series operators of `seg` when such letters are between
/// two lags: `lcd.x` is `cLD.x` and `l2ol(1).x` is `oL2L(1).x`.
fn split_between_lags(seg: &str) -> Option<(String, String)> {
    let (mut fv, mut ts) = (String::new(), String::new());
    let mut is_between = false;
    let mut rest = seg;
    while let Some(letter) = rest.chars().next() {
        let bytes = rest.as_bytes();
        let len = match bytes.get(1) {
            Some(b'(') => bracket_end(bytes, 1)?,
            _ => 1 + bytes[1..].iter().take_while(|b| b.is_ascii_digit()).count(),
        };
        match letter.to_ascii_lowercase() {
            'l' | 'f' | 'd' | 's' => {
                is_between |= !fv.is_empty();
                ts.push_str(&rest[..len]);
            }
            letter @ ('i' | 'c' | 'o') if len == 1 && !ts.is_empty() => fv.push(letter),
            _ => return None,
        }
        rest = &rest[len..];
    }
    is_between.then_some((fv, ts))
}

/// Split a single dot-free operator chunk into `(fv_part, ts_prefixes, ts_has_ds)` if it is
/// purely TS or a single-segment combined FV+TS / TS+FV (`cL`, `0bL`, `iL2`, `ib(1)L`, `l2c`,
/// `L2o`). Rejects `D`/`S` TS operators (including `D0`/`S0`) combined with categorical FV with
/// `Err(198)`.
fn split_seg_fv_ts<'a>(
    seg: &'a str,
    seed_cat: Option<&ParsedCatFvOp>,
    multi_seg: bool,
) -> Result<(Option<&'a str>, Vec<String>, bool), i32> {
    if let Some(ts) = expand_ts_ops(seg) {
        return Ok((None, ts, raw_ts_has_diff_or_seasonal(seg)));
    }
    if let Some((fv, ts)) = split_between_lags(seg) {
        let has_ds = raw_ts_has_diff_or_seasonal(&ts);
        let fv = match &*fv {
            "i" | "ii" if !has_ds => Some("i"),
            "c" | "cc" => Some("c"),
            "o" | "oo" => Some("o"),
            "co" | "oc" => Some("co"),
            _ => None,
        };
        if let Some(ts) = expand_ts_ops(&ts).filter(|_| fv.is_some()) {
            return Ok((fv, ts, has_ds));
        }
    }
    let is_valid_fv_piece = |part: &str| -> Result<Option<bool>, i32> {
        if is_non_cat_fv_op(part) {
            return Ok(Some(false));
        }
        match parse_cat_fv_op(part) {
            Ok(cat_opt) => Ok(Some(cat_opt.is_some())),
            Err(111) => Err(111),
            Err(_) => {
                if let Some(seed) = seed_cat
                    && let Ok(cat_opt) = parse_cat_fv_op_with_seed(Some(seed), part, true, false)
                {
                    return Ok(Some(cat_opt.is_some()));
                }
                if multi_seg
                    && part
                        .bytes()
                        .all(|b| matches!(b.to_ascii_lowercase(), b'i' | b'b' | b'o'))
                {
                    return Ok(Some(true));
                }
                Ok(None)
            }
        }
    };
    let mut depth = 0usize;
    for (pos, ch) in seg.char_indices() {
        if pos > 0 && depth == 0 {
            let (left, right) = seg.split_at(pos);
            if let Some(ts) = expand_ts_ops(right) {
                let has_ds = raw_ts_has_diff_or_seasonal(right);
                match is_valid_fv_piece(left) {
                    Ok(Some(is_cat)) => {
                        if is_cat && has_ds {
                            return Err(198);
                        }
                        return Ok((Some(left), ts, has_ds));
                    }
                    Err(111) => return Err(111),
                    _ => {}
                }
            }
            // Single-segment TS+FV (e.g. `L2o`, `l2c`, `l10c`, `L2i`, `L(1/2)o`): the FV suffix
            // never starts with a digit (numeric levels after TS require a dot, e.g. `L2.1b.g`),
            // so `L2o` parses as lag 2 + `o` (not lag 1 + `2o`) and `L2b` is rejected (r(198)).
            if !right.as_bytes()[0].is_ascii_digit()
                && let Some(ts) = expand_ts_ops(left)
            {
                let has_ds = raw_ts_has_diff_or_seasonal(left);
                match is_valid_fv_piece(right) {
                    Ok(Some(is_cat)) => {
                        if is_cat && has_ds {
                            return Err(198);
                        }
                        return Ok((Some(right), ts, has_ds));
                    }
                    Err(111) => return Err(111),
                    _ => {}
                }
            }
        }
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok((Some(seg), Vec::new(), false))
}

/// Find the last `.` at paren depth 0 in `text`.
fn last_top_dot(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut found = None;
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => found = Some(i),
            _ => {}
        }
    }
    found
}

/// Split `ops` on `.` at paren depth 0 and parse/compose all operator segments into a single
/// `(has_fv, has_cat_fv, has_ts, ts_prefixes)` tuple.
fn parse_piece_ops(
    ops: &str,
    context: &str,
) -> Result<(bool, bool, bool, Vec<String>), SessionError> {
    let parsed = parse_piece_ops_detailed(ops, context, None, None, false)?;
    Ok((
        parsed.has_fv(),
        parsed.has_cat_fv(),
        parsed.has_ts(),
        parsed.ts_list,
    ))
}

/// Whether `text` is a factor-variable operator and a time-series operator, as in `cL`.
fn is_behind_lag(text: &str) -> bool {
    let lags = text.trim_start_matches(['c', 'C', 'o', 'O']);
    lags.len() < text.len() && ts_only(lags) && lags.starts_with(|c: char| c.is_ascii_alphabetic())
}

/// Split `ops` on `.` at paren depth 0, composing multi-dot FV segments (`i.i`, `o2.o1`, `1.2`,
/// `2.b`, `2.ib`, `c.o`, `o.c`, `o2.o1.l`, `l.o2.o1`) and validating `D`/`S` TS disallowance on
/// categorical FV and optional `VarlistRules`.
fn parse_piece_ops_detailed(
    ops: &str,
    context: &str,
    rules: Option<VarlistRules>,
    seed_cat: Option<&ParsedCatFvOp>,
    from_group: bool,
) -> Result<ParsedPieceOps, SessionError> {
    if ops.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("{context} invalid name"),
        ));
    }
    let mut segs = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (i, c) in ops.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => {
                segs.push(&ops[start..i]);
                start = i + 1;
            }
            // `cLo.x` is `cL.o.x`.
            'c' | 'o' if depth == 0 && is_behind_lag(&ops[start..i]) => {
                segs.push(&ops[start..i]);
                start = i;
            }
            _ => {}
        }
    }
    segs.push(&ops[start..]);

    let multi_seg = segs.len() > 1;
    let mut fv_parts: Vec<&str> = Vec::new();
    let mut has_ts = false;
    let mut ts_has_ds = false;
    let mut ts_prefixes = vec![String::new()];
    let mut n_ts_lists = 0;
    for (idx, seg) in segs.into_iter().enumerate() {
        if seg.is_empty() {
            if idx == 0 {
                return Err(SessionError::runtime(
                    198,
                    format!("{context} invalid name"),
                ));
            }
            continue;
        }
        let (fv_part, seg_ts, seg_ts_has_ds) = match split_seg_fv_ts(seg, seed_cat, multi_seg) {
            Ok(split) => split,
            Err(111) => {
                return Err(SessionError::runtime(
                    111,
                    format!("{context}: invalid factor-variable operator {seg}"),
                ));
            }
            Err(rc) => {
                let msg = if seg.contains('(') {
                    format!("{context}: invalid time-series operator {seg}")
                } else {
                    format!("{context}: invalid operator {seg}")
                };
                return Err(SessionError::runtime(rc, msg));
            }
        };
        if let Some(fp) = fv_part {
            fv_parts.push(fp);
        }
        if !seg_ts.is_empty() {
            has_ts = true;
            ts_has_ds |= seg_ts_has_ds;
            // Black-box Stata 19.5: `L(1/2)D(1/2).x` is r(198), `L(1/2).(L(1/2).x)` is not.
            n_ts_lists += n_ts_number_lists(seg);
            if n_ts_lists > 1 {
                return Err(SessionError::runtime(
                    198,
                    format!("{context}: invalid time-series operator {ops}"),
                ));
            }
            if ts_prefixes.len().saturating_mul(seg_ts.len()) > MAX_TS_RANGE_TERMS {
                return Err(SessionError::runtime(
                    198,
                    format!("{context}: time-series operator range too large"),
                ));
            }
            ts_prefixes = ts_prefixes
                .iter()
                .flat_map(|p| seg_ts.iter().map(move |s| format!("{p}{s}")))
                .collect();
        }
    }

    let fv_op = if fv_parts.is_empty() {
        None
    } else {
        // Multi-dot FV segments must each start with a valid FV opener (`0`-`9`, `i`, `b`, `o`,
        // `c`) so bogus splits like `b.n.g` or `i.b.n.g` never glue into `bn`.
        if fv_parts.len() > 1
            && fv_parts.iter().any(|p| {
                !p.as_bytes().first().is_some_and(|b| {
                    b.is_ascii_digit()
                        || matches!(b.to_ascii_lowercase(), b'i' | b'b' | b'o' | b'c')
                })
            })
        {
            let msg = if ops.contains('(') {
                format!("{context}: invalid time-series operator {ops}")
            } else {
                format!("{context}: invalid operator {ops}")
            };
            return Err(SessionError::runtime(198, msg));
        }
        let mut combined_fv = String::new();
        for (idx, part) in fv_parts.iter().enumerate() {
            if idx > 0 && part.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                combined_fv.push('i');
            }
            combined_fv.push_str(part);
        }
        if is_non_cat_fv_op(&combined_fv) {
            let has_c = combined_fv.bytes().any(|b| matches!(b, b'c' | b'C'));
            let has_o = combined_fv.bytes().any(|b| matches!(b, b'o' | b'O'));
            Some(ParsedFvOp::NonCat { has_c, has_o })
        } else {
            let has_dot_sep = fv_parts.len() > 1;
            match parse_cat_fv_op_with_seed(seed_cat, &combined_fv, from_group, has_dot_sep) {
                Ok(Some(cat)) => Some(ParsedFvOp::Cat(cat)),
                Ok(None) => {
                    let has_c = combined_fv.bytes().any(|b| matches!(b, b'c' | b'C'));
                    let has_o = combined_fv.bytes().any(|b| matches!(b, b'o' | b'O'));
                    Some(ParsedFvOp::NonCat { has_c, has_o })
                }
                Err(111) => {
                    return Err(SessionError::runtime(
                        111,
                        format!("{context}: invalid factor-variable operator {ops}"),
                    ));
                }
                Err(rc) => {
                    let msg = if ops.contains('(') {
                        format!("{context}: invalid time-series operator {ops}")
                    } else {
                        format!("{context}: invalid operator {ops}")
                    };
                    return Err(SessionError::runtime(rc, msg));
                }
            }
        }
    };

    let has_fv = fv_op.is_some();
    let has_cat_fv = fv_op.as_ref().is_some_and(ParsedFvOp::is_cat);
    // StataNow/SE 19.5 rejects `D`/`S` time-series operators combined with categorical FV with
    // `r(198)` under BOTH `fv`-only and `fv ts` (ahead of `r(101)`).
    if has_cat_fv && ts_has_ds {
        return Err(SessionError::runtime(
            198,
            format!("{context}: factor-variable and time-series operators may not be combined"),
        ));
    }
    if let Some(r) = rules
        && ((has_fv && !r.fv) || (has_ts && !r.ts))
    {
        return Err(SessionError::runtime(
            101,
            "factor-variable and time-series operators not allowed",
        ));
    }
    let ts_list = if has_ts { ts_prefixes } else { Vec::new() };
    Ok(ParsedPieceOps {
        fv_op,
        ts_list,
        ts_has_ds,
    })
}

/// The number of time-series operators in `operators` that have a number list.
pub(crate) fn n_ts_number_lists(operators: &str) -> usize {
    let (mut depth, mut before, mut n) = (0usize, b' ', 0);
    for b in operators.bytes() {
        match b {
            b'(' => {
                n += usize::from(depth == 0 && b"LFDS".contains(&before.to_ascii_uppercase()));
                depth += 1;
            }
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        before = b;
    }
    n
}

/// Whether `b` may stand in the number list of a time-series operator.
fn is_ts_number_byte(b: u8) -> bool {
    b.is_ascii_digit() || b.is_ascii_whitespace() || b"-/(),:".contains(&b)
}

/// The numbers `text` in the brackets of a time-series operator, if they are any.
fn ts_numbers(text: &str) -> Option<Vec<f64>> {
    if text.trim().is_empty() || !text.bytes().all(is_ts_number_byte) || text.contains("- ") {
        return None;
    }
    let numbers = crate::runtime::control_flow::expand_numlist(text).ok()?;
    (1..=MAX_TS_RANGE_TERMS)
        .contains(&numbers.len())
        .then_some(numbers)
}

/// Expand a time-series operator prefix into the list of normalized operator strings. Each
/// operator letter (`L` / `F` / `D` / `S`) takes an optional count (`L2`) or a parenthesized
/// numlist range (`L(1/2)`), and chained operators combine as a cartesian product, in order:
/// `L(1/2)` -> `L`, `L2`; `L(0/1)` -> ``, `L`; `L(1/2)D` -> `LD`, `L2D`; `DL(1/2)` -> `DL`,
/// `DL2`; a stepped numlist nests balanced parentheses: `L(1(2)5)` -> `L`, `L3`, `L5`,
/// `L(5(-2)1)` -> `L5`, `L3`, `L`, and `L(1(2)5)D` -> `LD`, `L3D`, `L5D` (black-box verified
/// against Stata 19.5). A negative lag is a lead, and the other way round (`L(-1/1)` -> `F`, ``,
/// `L`). An empty (`L()`), unbalanced (`L(1(2)5`) or malformed (`L(1/q)`, `L2(1/2)`, `L(1e0)`,
/// `D(-1)`) range is `None`, i.e. r(198).
pub(crate) fn expand_ts_ops(op: &str) -> Option<Vec<String>> {
    let chars: Vec<char> = op.to_ascii_uppercase().chars().collect();
    if chars.is_empty() {
        return None;
    }
    let mut prefixes = vec![String::new()];
    let mut i = 0usize;
    while i < chars.len() {
        let letter = chars[i];
        if !matches!(letter, 'L' | 'F' | 'D' | 'S') {
            return None;
        }
        i += 1;
        let group: Vec<String> = if chars.get(i) == Some(&'(') {
            // The range is the BALANCED parenthesised numlist: a stepped numlist nests its
            // own parentheses (`L(1(2)5)` is lags 1, 3, 5), so the first `)` is not the end.
            let mut depth = 0usize;
            let mut close = None;
            for (k, c) in chars.iter().enumerate().skip(i) {
                match c {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(k);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let close = close?;
            let inner: String = chars[i + 1..close].iter().collect();
            i = close + 1;
            let nums = ts_numbers(&inner)?;
            let mut group = Vec::with_capacity(nums.len());
            for n in nums {
                let letter = match letter {
                    _ if n >= 0.0 => letter,
                    'L' => 'F',
                    'F' => 'L',
                    _ => return None,
                };
                if !n.is_finite() || n.fract() != 0.0 {
                    return None;
                }
                group.push(match n.abs() as i64 {
                    0 => String::new(),
                    1 => letter.to_string(),
                    k => format!("{letter}{k}"),
                });
            }
            group
        } else {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let digits: String = chars[start..i].iter().collect();
            vec![if digits.is_empty() {
                letter.to_string()
            } else {
                match digits.parse::<u64>() {
                    Ok(0) => String::new(),
                    Ok(1) => letter.to_string(),
                    Ok(k) => format!("{letter}{k}"),
                    Err(_) => return None,
                }
            }]
        };
        if prefixes.len().saturating_mul(group.len()) > MAX_TS_RANGE_TERMS {
            return None;
        }
        prefixes = prefixes
            .iter()
            .flat_map(|p| group.iter().map(move |g| format!("{p}{g}")))
            .collect();
    }
    Some(prefixes)
}

/// Upper bound on the operator combinations one time-series operator prefix may expand to
/// (`L(1/1000)F(1/1000)` would otherwise allocate a million terms); beyond it the prefix is
/// refused (r(198)) instead of exhausting memory.
const MAX_TS_RANGE_TERMS: usize = 10_000;

/// Expand a varlist (abbreviations, wildcards, ranges, parenthesized groups, and optionally
/// time-series / factor operators) into its terms.
pub(crate) fn expand_varlist(
    session: &StataSession,
    text: &str,
    rules: VarlistRules,
) -> Result<Vec<String>, SessionError> {
    Ok(expand_varlist_tagged(session, text, rules)?
        .into_iter()
        .map(|(term, _)| term)
        .collect())
}

/// Expand a varlist like [`expand_varlist`], tagging each expanded term with whether it was
/// generated as a main effect by a `##` factorial expansion (used by `signestimationsample` to
/// strip omits from generated main effects while preserving omits on standalone terms).
pub(crate) fn expand_varlist_tagged(
    session: &StataSession,
    text: &str,
    rules: VarlistRules,
) -> Result<Vec<(String, bool)>, SessionError> {
    let mut fv_state = FvCheckState::default();
    Ok(expand_varlist_tagged_inner(
        session,
        text,
        rules,
        false,
        false,
        None,
        Some(&mut fv_state),
    )?
    .into_iter()
    .map(|item| {
        let term = match item.term.contains('.') {
            true => with_ordered_ts_ops(&item.term),
            false => item.term,
        };
        (term, item.from_dh)
    })
    .collect())
}

/// The term `term` of a variable list with its time-series operators in the order of
/// [`ordered_ts_ops`]: `i.g#cDL.x` is `i.g#cLD.x` and `LF.x` is `x`.
fn with_ordered_ts_ops(term: &str) -> String {
    let ordered = |piece: &str| {
        let point = last_top_dot(piece)?;
        let (operators, name) = (&piece[..point], &piece[point + 1..]);
        let (factor, ts) = split_fv_ts_ops(operators);
        let ts = ordered_ts_ops(ts)?;
        Some(match factor.is_empty() && ts.is_empty() {
            true => name.to_string(),
            false => format!("{factor}{ts}.{name}"),
        })
    };
    let pieces = split_top_hash_pieces(term).into_iter();
    let pieces: Vec<String> = pieces
        .map(|piece| ordered(piece).unwrap_or_else(|| piece.to_string()))
        .collect();
    pieces.join("#")
}

/// The time-series operators `operators` as Stata 19.5 (black-box) stores them: the lags less the
/// leads, then the differences added up, then the seasonal differences by their length. `DL2L` is
/// `L3D`, `SDS2D` is `D2SS2` and `LF` is nothing.
pub(crate) fn ordered_ts_ops(operators: &str) -> Option<String> {
    let (mut lags, mut differences, mut seasons) = (0i64, 0i64, Vec::new());
    let mut rest = operators;
    while !rest.is_empty() {
        let (letter, behind) = rest.split_at_checked(1)?;
        let n_digits = behind.bytes().take_while(u8::is_ascii_digit).count();
        let (number, after) = behind.split_at(n_digits);
        let number = match number {
            "" => 1,
            _ => i64::from(number.parse::<u32>().ok()?),
        };
        match letter {
            "L" | "l" => lags += number,
            "F" | "f" => lags -= number,
            "D" | "d" => differences += number,
            "S" | "s" => seasons.push(number),
            _ => return None,
        }
        rest = after;
    }
    seasons.sort_unstable();
    let lag = if lags < 0 { 'F' } else { 'L' };
    let ordered = [(lag, lags.abs()), ('D', differences)].into_iter();
    let ordered = ordered.chain(seasons.into_iter().map(|season| ('S', season)));
    Some(
        ordered
            .map(|(letter, number)| match number {
                0 => String::new(),
                1 => letter.to_string(),
                _ => format!("{letter}{number}"),
            })
            .collect(),
    )
}

/// Split the operators of a component into factor-variable and time-series operators. Letters
/// inside parentheses belong to the former (`ib(last)L`).
fn split_fv_ts_ops(ops: &str) -> (&str, &str) {
    let mut depth = 0usize;
    let ts_at = ops.bytes().position(|b| {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth == 0 && matches!(b.to_ascii_uppercase(), b'L' | b'F' | b'D' | b'S')
    });
    ops.split_at(ts_at.unwrap_or(ops.len()))
}

/// The time-series operators at the end of `ops` without the points between them: `L2D` for
/// `c.L2.D.`.
fn ts_operators(ops: &str) -> String {
    let mut depth = 0usize;
    let mut text = split_fv_ts_ops(ops).1.to_string();
    text.retain(|c| {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        depth > 0 || c != '.'
    });
    text
}

/// Whether the term `term` of a variable list has a time-series operator.
fn has_ts_operator((term, _): &(String, bool)) -> bool {
    let mut pieces = split_top_hash_pieces(term).into_iter();
    pieces.any(|piece| {
        let operators = last_top_dot(piece).map_or("", |point| &piece[..point]);
        !split_fv_ts_ops(operators).1.is_empty()
    })
}

/// Marks of the variables that are kept apart in [`syntax_fv_terms`], one for each group.
const GROUP_MARKS: std::ops::RangeInclusive<char> = '\u{e000}'..='\u{f8ff}';

/// The terms of a variable list that `syntax` reads.
#[derive(Default)]
struct VariableList {
    /// The `(term, came from a ## main effect)` pairs of [`expand_varlist_tagged`].
    terms: Vec<(String, bool)>,
    /// Which of them are a list `(...)`.
    groups: Vec<std::ops::Range<usize>>,
    /// Where the terms of each word end, if there are groups. `0.h##2.h` is one word.
    word_ends: Vec<usize>,
}

/// The text `syntax` stores for the terms of a factor-variable varlist (black-box StataNow/SE
/// 19.5), given the `(term, came from a ## main effect)` pairs of [`expand_varlist_tagged`]; see
/// [`stored_factor_terms`](super::ado_support::stored_factor_terms) for the rules. `min=`, `max=`
/// and `varname` count the elements: `i.g i.g` is one variable, and so is an interaction with all
/// its terms, `1.g#c.x 2.g#c.x`, which are one element here.
///
/// To them a variable with time-series operators is one variable more: `1b.L.g 2.L.g` is
/// `i(1 2)b1L.g`. So is a factor variable in each group `(...)`. Outside of the groups it is the
/// one that was used last, but not in the group directly in front if there is another:
/// `1.g (2.g) 0.g` is `i(0 1).g i2.g`, and `1.g (2.g) (x) 0.g` is `i1.g i(0 2).g x`. An
/// interaction outside of the groups goes to the first one with the same variables:
/// `1.g x (2.g#c.x) 1.g#c.x` is `i1.g x 1.g#c.x 2.g#c.x`. Base levels are those of each one.
///
/// The levels that `##` adds to a variable are also in the next group that has it, if that is not
/// their first use: `1.g 2.g##c.x (3.g)` is `i(1 2).g x 2.g#c.x i(2 3).g`. Those of a second `##`
/// are in the group behind that one.
fn syntax_fv_terms(list: &VariableList) -> Result<Vec<String>, SessionError> {
    let terms = &list.terms;
    if !terms.iter().any(|(term, _)| term.contains('.')) {
        return Ok(terms.iter().map(|(term, _)| term.clone()).collect());
    }
    // The name of `L.g` while its terms are put together. No typed name has these characters.
    let one_name = |piece: &str| {
        let point = last_top_dot(piece)?;
        let (operators, name) = (&piece[..point], &piece[point + 1..]);
        let lags = expand_ts_ops(&ts_operators(operators))?;
        let factor = split_fv_ts_ops(operators).0.trim_end_matches('.');
        let name = match lags.first()?.as_str() {
            "" => name.to_string(),
            lag => format!("\u{1}{lag}\u{2}{name}"),
        };
        Some(match factor {
            "" => name,
            _ => format!("{factor}.{name}"),
        })
    };
    // `i.g` and `ib2.g` have no levels.
    let has_levels = |piece: &str| {
        let levels = piece.trim_start_matches(['i', 'I']);
        levels.starts_with(|c: char| c.is_ascii_digit() || c == '(')
    };
    // The marks of the groups that have a factor variable, and those of the variables of the first
    // interaction with the same variables. What is outside of the groups has none at first.
    type Marks = Vec<Option<char>>;
    let mut factors: std::collections::HashMap<String, Marks> = Default::default();
    let mut interactions: std::collections::HashMap<Vec<(bool, String)>, Marks> =
        Default::default();
    let mut bases: std::collections::HashMap<Option<char>, FvCheckState> = Default::default();
    // Base levels that come from interactions elsewhere.
    let mut more_bases: std::collections::HashMap<String, String> = Default::default();
    // Levels of `##` for the next groups with the variable, and those that a group has got.
    // Those of one word go together.
    type Waiting = VecDeque<(usize, Vec<String>)>;
    let mut waiting: std::collections::HashMap<String, Waiting> = Default::default();
    let mut carried: std::collections::HashMap<(String, Option<char>), Vec<String>> =
        Default::default();
    // Whether the levels of a variable go on that one word with `##` has.
    let mut goes_on: std::collections::HashMap<(usize, String), bool> = Default::default();
    let mut named = Vec::with_capacity(terms.len());
    for (at, (term, from_dh)) in terms.iter().enumerate() {
        let mut has_base = false;
        let pieces = split_top_hash_pieces(term).into_iter();
        let mut pieces: Vec<String> = pieces
            .map(|piece| one_name(piece).unwrap_or_else(|| piece.to_string()))
            .collect();
        // Whether it is a factor, and its name.
        let is_alone = pieces.len() == 1;
        let variable = |piece: &str| {
            let name = base_name(piece);
            let operators = piece[..piece.len() - name.len()].trim_end_matches('.');
            let is_plain = operators.is_empty() && is_alone || is_non_cat_fv_op(operators);
            (!is_plain, name.to_string())
        };
        let mut variables: Vec<_> = pieces.iter().map(|piece| variable(piece)).collect();
        variables.sort_unstable();
        variables.dedup_by(|other, one| one.0 && other == one); // `i.g#i.g` is `i.g`
        if variables.len() > 1 || variables[0].0 {
            let mut groups = list.groups.iter().zip(GROUP_MARKS);
            let before = groups.clone().take_while(|(group, _)| group.end <= at);
            let last = before.last().map(|(_, mark)| mark);
            let group = groups.find(|(group, _)| group.contains(&at));
            // Outside of the groups, the last one is passed over if another has the variable.
            let mark = |(is_factor, name): &(bool, String)| match (group, factors.get(name)) {
                (Some((_, mark)), _) => Some(mark),
                (None, Some(marks)) if *is_factor => {
                    let mut marks = marks.iter().rev().copied();
                    let latest = marks.next().flatten();
                    let other = marks.next().filter(|_| latest == last);
                    other.unwrap_or(latest)
                }
                _ => None,
            };
            let mut marks: Marks = variables.iter().map(mark).collect();
            let mut check_base = |marks: &Marks, piece: &str, typed: &str| {
                let at = variables.iter().position(|other| *other == variable(piece));
                let base = lagged_factor(typed).and_then(|(var, op)| Some((var, op.base?)));
                match (at, base) {
                    (Some(at), Some((var, base))) => {
                        let bases = bases.entry(marks[at]).or_default();
                        bases.register_base(&var, &base)
                    }
                    _ => Ok(()),
                }
            };
            for (piece, typed) in pieces.iter().zip(split_top_hash_pieces(term)) {
                check_base(&marks, piece, typed)?;
            }
            if variables.len() > 1 {
                let first = interactions
                    .entry(variables.clone())
                    .or_insert(marks.clone());
                if group.is_none() && marks != *first {
                    // The base level stays where the variable was used last. Here it is one more
                    // omitted level, unless there are only such levels.
                    // Only the first piece of a variable adds it, and `i.g#ib2.g` if nothing else
                    // in the term names a level.
                    let any_levels = pieces.iter().any(|piece| has_levels(piece));
                    let mut any_omits = false;
                    let mut joined = Vec::with_capacity(pieces.len());
                    for (piece, typed) in pieces.iter_mut().zip(split_top_hash_pieces(term)) {
                        let at = variables.iter().position(|other| *other == variable(piece));
                        let is_first = !joined.contains(&at);
                        let is_leading = joined.iter().all(|other| *other == at);
                        joined.push(at);
                        let Some((_, mut op)) = lagged_factor(typed) else {
                            continue;
                        };
                        any_omits |= !op.omits.is_empty();
                        let (Some(at), Some(base)) = (at, op.base.take()) else {
                            continue;
                        };
                        let name = &variables[at].1;
                        let level = base.parse::<i64>().ok();
                        let is_added = match is_first {
                            true => any_levels || op.omits.is_empty(),
                            false => is_leading && !any_levels && !any_omits,
                        };
                        if is_added {
                            op.omits.extend(level);
                            any_omits = true;
                            has_base = true;
                        }
                        op.levels.clear();
                        op.last_omit_clause.clear();
                        let operators = render_parsed_cat_fv_op(&op);
                        *piece = format!("{operators}.{name}");
                        more_bases.insert(name.chars().chain(marks[at]).collect(), base);
                    }
                    marks.clone_from(first);
                }
            }
            let mut is_first = false;
            for ((is_factor, name), mark) in variables.iter().zip(&marks) {
                let seen = factors.get(name).is_some_and(|seen| seen.contains(mark));
                if *is_factor && !seen {
                    factors.entry(name.clone()).or_default().push(*mark);
                    let levels = waiting.get_mut(name).and_then(VecDeque::pop_front);
                    is_first = levels.is_none();
                    carried.extend(levels.map(|(_, levels)| ((name.clone(), *mark), levels)));
                }
            }
            // `1.g#2.g` is one like `i(1 2).g`, and its levels go on like those of `##`.
            if variables.len() == 1 {
                let (name, mark) = (&variables[0].1, marks[0]);
                for level in carried.remove(&(name.clone(), mark)).unwrap_or_default() {
                    let with_mark = |piece: &&str| piece.chars().chain(mark).collect::<String>();
                    let pieces = split_top_hash_pieces(&level);
                    let pieces: Vec<String> = pieces.iter().map(with_mark).collect();
                    named.push((pieces.join("#"), true));
                }
                if *from_dh || !is_alone {
                    let word = list.word_ends.partition_point(|end| *end <= at);
                    let goes_on = goes_on.entry((word, name.clone())).or_insert(!is_first);
                    if *goes_on && pieces.iter().any(|piece| has_levels(piece)) {
                        let waiting = waiting.entry(name.clone()).or_default();
                        match waiting.back_mut().filter(|(of, _)| *of == word) {
                            Some((_, levels)) => levels.push(pieces.join("#")),
                            None => waiting.push_back((word, vec![pieces.join("#")])),
                        }
                    }
                }
            }
            for piece in &mut pieces {
                let at = variables.iter().position(|other| *other == variable(piece));
                piece.extend(at.and_then(|at| marks[at]));
            }
        }
        named.push((pieces.join("#"), *from_dh || has_base));
    }
    let stored = super::ado_support::stored_factor_terms(named, more_bases)?;
    let shown = |mut term: String| {
        term.retain(|c| !GROUP_MARKS.contains(&c));
        term
    };
    let shown = |term: String| match shown(term) {
        // The operators follow those of the factor: `i(1 2)b1L.g`, `cL.x`.
        term if term.contains('\u{1}') => term
            .replace(".\u{1}", "")
            .replace('\u{1}', "")
            .replace('\u{2}', "."),
        term => term,
    };
    // The variables of an interaction, and which are continuous.
    let interaction = |term: &str| {
        let pieces = split_top_hash_pieces(term).into_iter();
        let mut variables: Vec<(bool, String)> = pieces
            .map(|piece| (piece.starts_with('c'), base_name(piece).to_string()))
            .collect();
        variables.sort_unstable();
        (variables.len() > 1).then_some(variables)
    };
    let mut elements: Vec<String> = Vec::with_capacity(stored.len());
    let mut last = None;
    for term in stored {
        let variables = interaction(&term);
        match elements.last_mut() {
            Some(element) if variables.is_some() && variables == last => {
                element.push(' ');
                element.push_str(&shown(term));
            }
            _ => elements.push(shown(term)),
        }
        last = variables;
    }
    Ok(elements)
}

/// Internal expanded varlist item carrying per-`#`-component `bare_b_flags` (1-to-1 with
/// `split_top_hash_pieces(&term)`) so nested bare-`b` distribution (`1b.(2.g)`, `i.(1b.(2.g))`,
/// `1b.(2.g#2.g)`, `1b.(2.g#c.x1)`) stays distinguishable from explicit `b<k>` (`1b1.g`,
/// `ib1.(1.g)`) during incremental `FvCheckState` validation.
#[derive(Debug, Clone)]
struct ExpandedTerm {
    term: String,
    from_dh: bool,
    bare_b_flags: Vec<bool>,
}

impl ExpandedTerm {
    fn single(term: String, bare_b: bool) -> Self {
        Self {
            term,
            from_dh: false,
            bare_b_flags: vec![bare_b],
        }
    }

    fn plain(term: String) -> Self {
        Self::single(term, false)
    }
}

/// The variable of the factor `piece` with its time-series operators, and what else its operators
/// say. `ib2.L.g` and `ib1.g` are two variables, `ib2.LF.g` and `ib1.g` are one.
pub(super) fn lagged_factor(piece: &str) -> Option<(String, ParsedCatFvOp)> {
    let dot = last_top_dot(piece)?;
    let (operators, lags) = split_fv_ts_ops(&piece[..dot]);
    let parsed = parse_cat_fv_op(operators.trim_end_matches('.')).ok()??;
    let name = &piece[dot + 1..];
    let lags = ts_operators(lags);
    let var = match ordered_ts_ops(&lags).unwrap_or(lags) {
        lags if lags.is_empty() => name.to_string(),
        lags => format!("{lags}.{name}"),
    };
    Some((var, parsed))
}

/// Incremental left-to-right FV validation state threaded across `expand_varlist_tagged` when
/// `rules.fv` is enabled, matching StataNow/SE 19.5 error ordering (`ib1.g ib2.g i.s`,
/// `o(0 2).g#o1.h nonexist`, `i.g#2o.g#2o.g i.s` all fail `r(198)` before later tokens are
/// resolved or string-checked).
#[derive(Default)]
struct FvCheckState {
    explicit_bases: std::collections::HashMap<String, String>,
}

impl FvCheckState {
    fn register_base(&mut self, var: &str, base: &str) -> Result<(), SessionError> {
        if let Some(prev) = self.explicit_bases.get(var) {
            if prev != base {
                return Err(SessionError::runtime(
                    198,
                    format!("conflicting base levels specified for factor variable {var}"),
                ));
            }
        } else {
            self.explicit_bases
                .insert(var.to_string(), base.to_string());
        }
        Ok(())
    }

    fn validate_term(&mut self, item: &ExpandedTerm) -> Result<(), SessionError> {
        self.validate_term_inner(&item.term, &item.bare_b_flags, true)
    }

    fn validate_term_inner(
        &mut self,
        term: &str,
        bare_b_flags: &[bool],
        check_omit_slot_len: bool,
    ) -> Result<(), SessionError> {
        let pieces = split_top_hash_pieces(term);
        if pieces.len() == 1 {
            if let Some((var, parsed)) = lagged_factor(term)
                && let Some(b) = parsed.base.as_deref()
            {
                self.register_base(&var, b)?;
            }
            return Ok(());
        }

        // Validate same-variable `#` conflicts (`i.g#2o.g#2o.g`, `i.g#2b.g#2o.g`,
        // `i2b1.g#2o.g`, `1.g#ib1.g#ib2.g`), cross-factor omit-slot length equality
        // (`o(0 2).g#o1.h`, `i(1 2)b2.g#o(0 1).h`), and explicit base consistency left-to-right.
        struct MiniCat {
            levels: std::collections::BTreeSet<i64>,
            base: Option<String>,
            omits: std::collections::BTreeSet<i64>,
            omit_raw: Vec<i64>,
        }
        let mut merged: Vec<(String, MiniCat)> = Vec::new();
        for (piece_idx, piece) in pieces.into_iter().enumerate() {
            let Some((var, parsed)) = lagged_factor(piece) else {
                continue;
            };
            if let Some(b) = parsed.base.as_deref() {
                self.register_base(&var, b)?;
            }
            let piece_bare_b = bare_b_flags.get(piece_idx).copied().unwrap_or(false);
            if let Some((_, existing)) = merged.iter_mut().find(|(vn, _)| *vn == var) {
                let prev_marked = !existing.omit_raw.is_empty()
                    || !existing.omits.is_empty()
                    || existing
                        .base
                        .as_deref()
                        .is_some_and(|b| b.parse::<i64>().is_ok());
                let next_marked = !parsed.omits.is_empty() || parsed.bare_b_base || piece_bare_b;
                if prev_marked && next_marked {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid interaction on factor variable {var}"),
                    ));
                }
                existing.levels.extend(parsed.lead_levels.iter().copied());
                if !existing.levels.is_empty() && !parsed.omits.is_empty() {
                    existing.levels.extend(parsed.omits.iter().copied());
                }
                if let Some(b) = parsed.base {
                    existing.base = Some(b);
                }
                if !parsed.omits.is_empty() {
                    existing.omits.extend(parsed.omits.iter().copied());
                    existing.omit_raw = parsed.last_omit_clause;
                }
            } else {
                let levels: std::collections::BTreeSet<i64> =
                    parsed.levels.iter().copied().collect();
                let omits: std::collections::BTreeSet<i64> = parsed.omits.iter().copied().collect();
                merged.push((
                    var,
                    MiniCat {
                        levels,
                        base: parsed.base,
                        omits,
                        omit_raw: parsed.last_omit_clause,
                    },
                ));
            }
        }
        if check_omit_slot_len {
            let mut omit_slot_len = 0usize;
            for (_, st) in &merged {
                let slot_len = if !st.omit_raw.is_empty() {
                    Some(st.omit_raw.len())
                } else if st.base.as_deref().is_some_and(|b| b.parse::<i64>().is_ok()) {
                    Some(1)
                } else {
                    None
                };
                if let Some(len) = slot_len {
                    if omit_slot_len == 0 {
                        omit_slot_len = len;
                    } else if omit_slot_len != len {
                        return Err(SessionError::runtime(
                            198,
                            "factor-variable omit lists must have equal length in interaction",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn expand_varlist_tagged_inner(
    session: &StataSession,
    text: &str,
    rules: VarlistRules,
    in_interaction: bool,
    bare_defaults_to_cat: bool,
    outer_cat: Option<&ParsedCatFvOp>,
    mut fv_state: Option<&mut FvCheckState>,
) -> Result<Vec<ExpandedTerm>, SessionError> {
    let mut out = Vec::new();
    let text = crate::commands::join_range_spacing(text);
    for tok in split_top_level_words(&text) {
        let items = expand_varlist_token_inner(
            session,
            &tok,
            rules,
            in_interaction,
            bare_defaults_to_cat,
            outer_cat,
            fv_state.as_deref_mut(),
        )?;
        out.extend(items);
    }
    Ok(out)
}

fn has_top_level_hash(tok: &str) -> bool {
    let mut depth = 0usize;
    for c in tok.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '#' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

/// Split `tok` at top-level `#` and `##`, returning `(pieces, separators)`.
fn split_top_hashes(tok: &str) -> Result<(Vec<&str>, Vec<&str>), SessionError> {
    let bytes = tok.as_bytes();
    let mut pieces = Vec::new();
    let mut seps = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'#' if depth == 0 => {
                let piece = &tok[start..i];
                if piece.is_empty() {
                    return Err(SessionError::runtime(198, format!("{tok} invalid")));
                }
                pieces.push(piece);
                if bytes.get(i + 1) == Some(&b'#') {
                    seps.push("##");
                    i += 2;
                } else {
                    seps.push("#");
                    i += 1;
                }
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    let last = &tok[start..];
    if last.is_empty() {
        return Err(SessionError::runtime(198, format!("{tok} invalid")));
    }
    pieces.push(last);
    Ok((pieces, seps))
}

/// Reject categorical FV operators applied to string variables with StataNow/SE 19.5's `r(109)`
/// during varlist expansion (`syntax varlist(fv)`, `signestimationsample`, etc.). Non-categorical
/// continuous/omit operators (`c.`, `o.`, `co.`, `oc.`) are allowed on string variables.
fn reject_cat_fv_string(session: &StataSession, term: &str) -> Result<(), SessionError> {
    for base in term_base_vars(term) {
        if session
            .dataset()
            .variable(&base)
            .is_some_and(|v| v.data().storage_type().is_string())
        {
            return Err(SessionError::runtime(
                109,
                format!("{base}: factor variables may not contain string variables"),
            ));
        }
    }
    Ok(())
}

/// Ensure a single `#`-component carries an explicit FV operator: in Stata `#` / `##`
/// interactions, any component lacking `c.`/`i.`/`o.`/base/level defaults to categorical `i.`,
/// which immediately rejects string variables (`r(109)`) and `D`/`S` time-series operators
/// (`r(198)`, e.g. `D.x1#o1.g`, `L.i.g#D.x1`).
fn ensure_fv_component(session: &StataSession, comp: &str) -> Result<String, SessionError> {
    if let Some(dot) = last_top_dot(comp) {
        let parsed = parse_piece_ops_detailed(&comp[..dot], comp, None, None, false)?;
        if parsed.has_fv() {
            return Ok(comp.to_string());
        }
        if parsed.ts_has_ds {
            return Err(SessionError::runtime(
                198,
                format!("{comp}: factor-variable and time-series operators may not be combined"),
            ));
        }
        reject_cat_fv_string(session, comp)?;
        let rest = &comp[dot + 1..];
        let ts = parsed.ts_list.first().map(String::as_str).unwrap_or("");
        return Ok(format!("i{ts}.{rest}"));
    }
    reject_cat_fv_string(session, comp)?;
    Ok(format!("i.{comp}"))
}

/// Split `term` on `#` / `##` ONLY at paren depth 0 so `#` inside parenthesized factor specs
/// (such as `ib(#2).g`) is never treated as an interaction separator.
pub(super) fn split_top_hash_pieces(term: &str) -> Vec<&str> {
    let bytes = term.as_bytes();
    let mut pieces = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'#' if depth == 0 => {
                if start < i {
                    pieces.push(&term[start..i]);
                }
                while i < bytes.len() && bytes[i] == b'#' {
                    i += 1;
                }
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if start < bytes.len() {
        pieces.push(&term[start..]);
    }
    pieces
}

/// Apply an operator prefix (`L`, `L2`, `c`, `i`, ...) to every top-level `#`-component of `term`.
fn apply_op_to_term(op: &str, term: &str) -> String {
    if op.is_empty() {
        return term.to_string();
    }
    split_top_hash_pieces(term)
        .into_iter()
        .map(|comp| format!("{op}.{comp}"))
        .collect::<Vec<_>>()
        .join("#")
}

/// Apply an outer non-categorical FV op (`c.`, `o.`, `co.`, `oc.`) onto a single already-expanded
/// term inside `ops.(...)` when NOT inside an outer `<cat_op>.(...)`.
fn apply_non_cat_group_op(has_c: bool, has_o: bool, var: String, in_interaction: bool) -> String {
    let omit_prefix = if has_c { "co" } else { "o" };
    if has_top_level_hash(&var) {
        if has_o {
            split_top_hash_pieces(&var)
                .into_iter()
                .map(|comp| {
                    if let Some(d) = last_top_dot(comp)
                        && is_non_cat_fv_op(&comp[..d])
                    {
                        format!("co.{}", &comp[d + 1..])
                    } else {
                        comp.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("#")
        } else {
            var
        }
    } else if let Some(d) = last_top_dot(&var) {
        let inner_op = &var[..d];
        let rest = &var[d + 1..];
        if is_non_cat_fv_op(inner_op) {
            let inner_has_o = inner_op.bytes().any(|b| matches!(b, b'o' | b'O'));
            let inner_has_c = inner_op.bytes().any(|b| matches!(b, b'c' | b'C'));
            if in_interaction && (has_o || inner_has_o) {
                let pfx = if has_c || inner_has_c { "co" } else { "o" };
                format!("{pfx}.{rest}")
            } else {
                format!("c.{rest}")
            }
        } else if let Ok((fv, _, has_ts, _)) = parse_piece_ops(inner_op, &var) {
            if fv {
                var
            } else if has_ts && !in_interaction {
                // Standalone `c.(L.x1)`, `o.(L.x1)`, `c.(D.x1)`, `o.(D.x1)` drop `c.`/`o.` -> `L.x1`/`D.x1`.
                var
            } else if in_interaction && has_o {
                apply_op_to_term(omit_prefix, &var)
            } else {
                apply_op_to_term("c", &var)
            }
        } else if in_interaction && has_o {
            apply_op_to_term(omit_prefix, &var)
        } else {
            apply_op_to_term("c", &var)
        }
    } else if in_interaction && has_o {
        apply_op_to_term(omit_prefix, &var)
    } else {
        apply_op_to_term("c", &var)
    }
}

/// Merge an outer categorical operator `outer` with bare `o.` (using `outer.lead_levels` so
/// `i2b1.(o.x1)` / `2b1.(o.x1)` / `1b2.(o.x1)` omit their single explicit lead level while
/// `i(1 2)b1.(o.x1)` does not).
fn merge_outer_cat_with_bare_o(outer: &ParsedCatFvOp) -> ParsedCatFvOp {
    let mut merged = outer.clone();
    if merged.omits.is_empty() {
        let unique_lead = {
            let mut it = merged.lead_levels.iter().copied();
            it.next().filter(|&f| it.all(|x| x == f))
        };
        if let Some(lvl) = unique_lead {
            merged.omits.push(lvl);
            merged.last_omit_clause = vec![lvl];
        }
    }
    merged
}

/// Unwrap outer redundant bare parentheses `((a b))` -> `a b` when matching a single-group token.
fn unwrap_bare_parens(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim();
        if trimmed.starts_with('(') && balanced_paren_end(trimmed) == Some(trimmed.len() - 1) {
            s = &trimmed[1..trimmed.len() - 1];
        } else {
            return trimmed;
        }
    }
}

/// Apply TS prefixes `ts_list` onto an already-expanded term, rejecting `D`/`S` combined with
/// categorical FV (`r(198)`, e.g. `D.(o2.g)`, `D.(i.g)`, `D.(o2.g c.x1)`).
fn apply_ts_to_term(
    ts_list: &[String],
    ts_has_ds: bool,
    term: &str,
    in_interaction: bool,
) -> Result<Vec<String>, SessionError> {
    // Check every `#`-component for categorical FV when `D`/`S` is applied, and format each
    // component with canonical `<fv><TS>.<var>` ordering.
    let comps = split_top_hash_pieces(term);
    let comp_in_interaction = in_interaction || comps.len() > 1;
    let mut out = Vec::with_capacity(ts_list.len());
    for ts in ts_list {
        let mut rendered_comps = Vec::with_capacity(comps.len());
        for comp in &comps {
            if let Some(d) = last_top_dot(comp) {
                let inner_op = &comp[..d];
                let rest = &comp[d + 1..];
                let parsed = parse_piece_ops_detailed(inner_op, comp, None, None, false)?;
                if parsed.has_cat_fv() && ts_has_ds {
                    return Err(SessionError::runtime(
                        198,
                        format!(
                            "{comp}: factor-variable and time-series operators may not be combined"
                        ),
                    ));
                }
                let inner_ts = parsed.ts_list.first().map(String::as_str).unwrap_or("");
                let comb_ts = format!("{ts}{inner_ts}");
                match &parsed.fv_op {
                    Some(ParsedFvOp::Cat(cat)) => {
                        let cat_str = if comp_in_interaction {
                            render_parsed_cat_fv_op(cat)
                        } else {
                            render_parsed_cat_fv_op_merged_omits(cat)
                        };
                        rendered_comps.push(format!("{cat_str}{comb_ts}.{rest}"));
                    }
                    // Black-box Stata 19.5: `i.g#L.(co.x)` is `i.g#cL.x`, but `L.(i.g#co.x)` is
                    // `iL.g#coL.x`.
                    Some(ParsedFvOp::NonCat { has_o, .. }) => {
                        if *has_o && comps.len() > 1 {
                            rendered_comps.push(format!("co{comb_ts}.{rest}"));
                        } else if comp_in_interaction {
                            rendered_comps.push(format!("c{comb_ts}.{rest}"));
                        } else if comb_ts.is_empty() {
                            rendered_comps.push(rest.to_string());
                        } else {
                            rendered_comps.push(format!("{comb_ts}.{rest}"));
                        }
                    }
                    None => {
                        if comb_ts.is_empty() {
                            rendered_comps.push(rest.to_string());
                        } else {
                            rendered_comps.push(format!("{comb_ts}.{rest}"));
                        }
                    }
                }
            } else if ts.is_empty() {
                rendered_comps.push((*comp).to_string());
            } else {
                rendered_comps.push(format!("{ts}.{comp}"));
            }
        }
        out.push(rendered_comps.join("#"));
    }
    Ok(out)
}

/// Recursively expand a non-categorical group (`c.(...)` / `o.(...)` / `co.(...)`) when inside an
/// outer categorical `<cat_op>.(...)`, matching StataNow/SE 19.5's exact distribution rules:
/// - `co.(...)` inside `<cat_op>` with explicit levels/omits -> immediate `r(198)`.
/// - `c.(...)` inside `<cat_op>`: plain variables become `c.<var>`; inner explicit items/groups/
///   `#` inherit `strip_base_for_c_group(outer)` (`1b.(c.(o.x1 x2) g)` -> `i1o1.x1 x2 i1b1.g`,
///   `2b1.(c.(o.x1 x2))` -> `i2o2.x1 x2`, `o2.(c.(o.x1 x2) g)` -> `io2.x1 x2 io2.g`).
/// - `o.(...)` inside `<cat_op>` with explicit levels/omits: plain variables merge `outer` + bare
///   `o.` (`o2.(o.(c.x1 x2) g)` -> `x1 io2.x2 io2.g`), while inner `c.<var>` / `c.(...)` stay
///   continuous and inner `co.<var>` returns `r(198)`.
#[allow(clippy::too_many_arguments)]
fn expand_noncat_group_under_cat(
    session: &StataSession,
    has_c: bool,
    has_o: bool,
    outer: &ParsedCatFvOp,
    inner_raw: &str,
    rules: VarlistRules,
    in_interaction: bool,
    fv_state: &mut Option<&mut FvCheckState>,
    out: &mut Vec<ExpandedTerm>,
) -> Result<(), SessionError> {
    let outer_has_lvls_or_omits = !outer.levels.is_empty() || !outer.omits.is_empty();
    if has_c && has_o {
        if outer_has_lvls_or_omits {
            return Err(SessionError::runtime(
                198,
                "invalid factor-variable operator",
            ));
        }
        return expand_noncat_group_standalone(
            session,
            true,
            true,
            inner_raw,
            rules,
            in_interaction,
            fv_state,
            out,
        );
    }
    if !has_c && has_o && !outer_has_lvls_or_omits {
        return expand_noncat_group_standalone(
            session,
            false,
            true,
            inner_raw,
            rules,
            in_interaction,
            fv_state,
            out,
        );
    }
    let outer_for_c = if has_c {
        Some(strip_base_for_c_group(outer))
    } else {
        None
    };
    let outer_for_o_hash = if !has_c && has_o {
        Some(merge_outer_cat_with_bare_o(outer))
    } else {
        None
    };
    let effective_outer = outer_for_c.as_ref().unwrap_or(outer);

    let inner_text = crate::commands::join_range_spacing(inner_raw);
    for sub_tok in split_top_level_words(&inner_text) {
        if sub_tok.starts_with('(') && balanced_paren_end(&sub_tok) == Some(sub_tok.len() - 1) {
            expand_noncat_group_under_cat(
                session,
                has_c,
                has_o,
                outer,
                &sub_tok[1..sub_tok.len() - 1],
                rules,
                in_interaction,
                fv_state,
                out,
            )?;
            continue;
        }
        if has_top_level_hash(&sub_tok) {
            let hash_outer = outer_for_o_hash.as_ref().unwrap_or(effective_outer);
            let sub_vars = expand_varlist_token_inner(
                session,
                &sub_tok,
                rules,
                in_interaction,
                false,
                Some(hash_outer),
                fv_state.as_deref_mut(),
            )?;
            out.extend(sub_vars);
        } else if let Some(dot) = last_top_dot(&sub_tok) {
            // Inside `c.(...)` under `outer_cat`, pure-TS terms (`L.x1`, `D.x1`) have no FV op
            // and stay continuous (`o2.(c.(L.x1) g)` -> `L.x1 io2.g`, `o2.(c.(D.x1) g)` -> `D.x1 io2.g`).
            let is_pure_ts = has_c
                && parse_piece_ops_detailed(&sub_tok[..dot], &sub_tok, Some(rules), None, false)
                    .is_ok_and(|p| !p.has_fv() && p.has_ts());
            if is_pure_ts {
                let sub_vars = expand_varlist_token_inner(
                    session,
                    &sub_tok,
                    rules,
                    in_interaction,
                    false,
                    None,
                    fv_state.as_deref_mut(),
                )?;
                for item in sub_vars {
                    let term = if in_interaction {
                        if let Some(d) = last_top_dot(&item.term) {
                            format!("c{}.{}", &item.term[..d], &item.term[d + 1..])
                        } else {
                            format!("c.{}", item.term)
                        }
                    } else {
                        item.term
                    };
                    out.push(ExpandedTerm {
                        term,
                        from_dh: item.from_dh,
                        bare_b_flags: item.bare_b_flags,
                    });
                }
            } else {
                let sub_vars = expand_varlist_token_inner(
                    session,
                    &sub_tok,
                    rules,
                    in_interaction,
                    false,
                    Some(effective_outer),
                    fv_state.as_deref_mut(),
                )?;
                out.extend(sub_vars);
            }
        } else {
            // Plain variable inside `c.(...)` or `o.(...)` under `outer_cat`:
            let plain = expand_plain_token(session, &sub_tok)?;
            for var in plain {
                if has_c {
                    out.push(ExpandedTerm::plain(format!("c.{var}")));
                } else {
                    // `o.(x2)` under `<cat_op>` with explicit levels/omits -> merge `outer` + bare `o.`
                    reject_cat_fv_string(session, &var)?;
                    let merged = merge_outer_cat_with_bare_o(outer);
                    let item = ExpandedTerm::single(
                        format!("{}.{var}", render_parsed_cat_fv_op(&merged)),
                        merged.bare_b_base,
                    );
                    if rules.fv
                        && let Some(state) = fv_state.as_deref_mut()
                    {
                        state.validate_term(&item)?;
                    }
                    out.push(item);
                }
            }
        }
    }
    Ok(())
}

/// Recursively expand a non-categorical group (`c.(...)` / `o.(...)` / `co.(...)`) when NOT
/// inside an outer `<cat_op>.(...)`, preserving nested non-cat groups (`o.((c.(x1 x2)))#o1.g`,
/// `c.(o.(x1 x2))#o1.g`, `co.(c.(x1 x2))#o1.g`).
#[allow(clippy::too_many_arguments)]
fn expand_noncat_group_standalone(
    session: &StataSession,
    has_c: bool,
    has_o: bool,
    inner_raw: &str,
    rules: VarlistRules,
    in_interaction: bool,
    fv_state: &mut Option<&mut FvCheckState>,
    out: &mut Vec<ExpandedTerm>,
) -> Result<(), SessionError> {
    let inner_text = crate::commands::join_range_spacing(inner_raw);
    for sub_tok in split_top_level_words(&inner_text) {
        if sub_tok.starts_with('(') && balanced_paren_end(&sub_tok) == Some(sub_tok.len() - 1) {
            expand_noncat_group_standalone(
                session,
                has_c,
                has_o,
                &sub_tok[1..sub_tok.len() - 1],
                rules,
                in_interaction,
                fv_state,
                out,
            )?;
            continue;
        }
        let unwrapped = unwrap_bare_parens(&sub_tok);
        let sub_is_noncat_group = last_top_dot(unwrapped).is_some_and(|d| {
            let inner_rhs = &unwrapped[d + 1..];
            parse_piece_ops_detailed(&unwrapped[..d], unwrapped, None, None, false)
                .is_ok_and(|p| matches!(p.fv_op, Some(ParsedFvOp::NonCat { .. })) && !p.has_ts())
                && inner_rhs.starts_with('(')
                && balanced_paren_end(inner_rhs) == Some(inner_rhs.len() - 1)
        });
        let sub_vars = expand_varlist_token_inner(
            session,
            &sub_tok,
            rules,
            in_interaction,
            false,
            None,
            None,
        )?;
        for item in sub_vars {
            let term = if sub_is_noncat_group {
                item.term
            } else {
                apply_non_cat_group_op(has_c, has_o, item.term, in_interaction)
            };
            let expanded = ExpandedTerm {
                term,
                from_dh: item.from_dh,
                bare_b_flags: item.bare_b_flags,
            };
            if rules.fv
                && let Some(state) = fv_state.as_deref_mut()
            {
                state.validate_term(&expanded)?;
            }
            out.push(expanded);
        }
    }
    Ok(())
}

/// Normalize every `#`-component of an expanded token list (applying implicit `i.` and checking
/// string variables + `D`/`S` disallowance).
fn normalize_hash_pieces(
    session: &StataSession,
    raw_list: Vec<ExpandedTerm>,
) -> Result<Vec<ExpandedTerm>, SessionError> {
    let mut fv_list = Vec::with_capacity(raw_list.len());
    for item in raw_list {
        let mut norm_parts = Vec::new();
        for sub in split_top_hash_pieces(&item.term) {
            norm_parts.push(ensure_fv_component(session, sub)?);
        }
        fv_list.push(ExpandedTerm {
            term: norm_parts.join("#"),
            from_dh: item.from_dh,
            bare_b_flags: item.bare_b_flags,
        });
    }
    Ok(fv_list)
}

/// Recursively unwrap nested bare parentheses inside an `<ops>.(...)` group on `#`/`##` RHS so
/// incremental same-variable conflict validation runs after EACH inner word (`i.g#2o.g#i.((2o.g s))`
/// and `i.g#2o.g#1b.(2o.g s)` fail `r(198)` before `s` is resolved).
#[allow(clippy::too_many_arguments)]
fn expand_hash_rhs_op_group_words(
    session: &StataSession,
    parsed: &ParsedPieceOps,
    outer_cat: Option<&ParsedCatFvOp>,
    inner_raw: &str,
    rules: VarlistRules,
    combos: &[ExpandedTerm],
    fv_state: &mut Option<&mut FvCheckState>,
    acc: &mut Vec<ExpandedTerm>,
) -> Result<(), SessionError> {
    let inner_text = crate::commands::join_range_spacing(inner_raw);
    for sub_tok in split_top_level_words(&inner_text) {
        if sub_tok.starts_with('(') && balanced_paren_end(&sub_tok) == Some(sub_tok.len() - 1) {
            expand_hash_rhs_op_group_words(
                session,
                parsed,
                outer_cat,
                &sub_tok[1..sub_tok.len() - 1],
                rules,
                combos,
                fv_state,
                acc,
            )?;
            continue;
        }
        let mut sub_out = Vec::new();
        expand_op_group_single_word(
            session,
            parsed,
            outer_cat,
            &sub_tok,
            rules,
            true,
            fv_state,
            &mut sub_out,
        )?;
        let sub_norm = normalize_hash_pieces(session, sub_out)?;
        if rules.fv
            && let Some(state) = fv_state.as_deref_mut()
        {
            for a in combos {
                for b in &sub_norm {
                    let mut probe_flags =
                        Vec::with_capacity(a.bare_b_flags.len() + b.bare_b_flags.len());
                    probe_flags.extend_from_slice(&a.bare_b_flags);
                    probe_flags.extend_from_slice(&b.bare_b_flags);
                    let probe = format!("{}#{}", a.term, b.term);
                    state.validate_term_inner(&probe, &probe_flags, false)?;
                }
            }
        }
        acc.extend(sub_norm);
    }
    Ok(())
}

/// Recursively expand one `#`/`##` RHS piece (handling nested bare parentheses `((...))` and
/// `<op>.(...)` groups word-by-word) and incrementally validate same-variable `#` conflicts and
/// explicit base consistency against `combos` after EACH sub-item (`check_omit_slot_len = false`,
/// so `i.g#2o.g#((2o.g i.s))`, `i.g#2o.g#i.(2o.g s)`, `i.g#2o.g#i.((2o.g s))`,
/// `i.g#2o.g#1b.(2o.g s)`, `ib1.g#i.(ib2.g s)` fail `r(198)` ahead of `i.s`/`nonexist` while
/// `o(0 2).g#(o1.h i.s)` / `o(0 2).g#i.(o1.h s)` still report `r(109)`).
#[allow(clippy::too_many_arguments)]
fn expand_hash_rhs_piece(
    session: &StataSession,
    piece: &str,
    rules: VarlistRules,
    outer_cat: Option<&ParsedCatFvOp>,
    combos: &[ExpandedTerm],
    fv_state: &mut Option<&mut FvCheckState>,
    acc: &mut Vec<ExpandedTerm>,
) -> Result<(), SessionError> {
    // 1. Bare parenthesized group `(a b c)` (including nested `((...))`): recurse per word.
    if piece.starts_with('(') && balanced_paren_end(piece) == Some(piece.len() - 1) {
        let inner_text = crate::commands::join_range_spacing(&piece[1..piece.len() - 1]);
        for sub_tok in split_top_level_words(&inner_text) {
            expand_hash_rhs_piece(session, &sub_tok, rules, outer_cat, combos, fv_state, acc)?;
        }
        return Ok(());
    }
    // 2. Operator group `<ops>.(...)` on RHS: parse `<ops>` once, then expand word-by-word
    //    (recursively unwrapping nested bare parens) and incrementally validate against `combos`.
    if let Some(dot) = last_top_dot(piece) {
        let (ops, rhs) = (&piece[..dot], &piece[dot + 1..]);
        if rhs.starts_with('(') && balanced_paren_end(rhs) == Some(rhs.len() - 1) {
            let parsed =
                parse_piece_ops_detailed(ops, piece, Some(rules), outer_cat, outer_cat.is_some())?;
            return expand_hash_rhs_op_group_words(
                session,
                &parsed,
                outer_cat,
                &rhs[1..rhs.len() - 1],
                rules,
                combos,
                fv_state,
                acc,
            );
        }
    }
    // 3. Single token (or inner `#`/`##` expression from a recursive bare paren):
    let sub_raw = expand_varlist_token_inner(
        session,
        piece,
        rules,
        true,
        true,
        outer_cat,
        fv_state.as_deref_mut(),
    )?;
    let sub_norm = normalize_hash_pieces(session, sub_raw)?;
    if rules.fv
        && let Some(state) = fv_state.as_deref_mut()
    {
        for a in combos {
            for b in &sub_norm {
                let mut probe_flags =
                    Vec::with_capacity(a.bare_b_flags.len() + b.bare_b_flags.len());
                probe_flags.extend_from_slice(&a.bare_b_flags);
                probe_flags.extend_from_slice(&b.bare_b_flags);
                let probe = format!("{}#{}", a.term, b.term);
                state.validate_term_inner(&probe, &probe_flags, false)?;
            }
        }
    }
    acc.extend(sub_norm);
    Ok(())
}

/// Expand one top-level word `sub_tok` inside an already-parsed operator group `<parsed>.(...)`,
/// distributing categorical, non-categorical, or TS operators down into `sub_tok`.
#[allow(clippy::too_many_arguments)]
fn expand_op_group_single_word(
    session: &StataSession,
    parsed: &ParsedPieceOps,
    outer_cat: Option<&ParsedCatFvOp>,
    sub_tok: &str,
    rules: VarlistRules,
    in_interaction: bool,
    fv_state: &mut Option<&mut FvCheckState>,
    out: &mut Vec<ExpandedTerm>,
) -> Result<(), SessionError> {
    if sub_tok.starts_with('(') && balanced_paren_end(sub_tok) == Some(sub_tok.len() - 1) {
        let inner_text = crate::commands::join_range_spacing(&sub_tok[1..sub_tok.len() - 1]);
        for word in split_top_level_words(&inner_text) {
            expand_op_group_single_word(
                session,
                parsed,
                outer_cat,
                &word,
                rules,
                in_interaction,
                fv_state,
                out,
            )?;
        }
        return Ok(());
    }
    // The names in a group with a time-series operator are not yet the variables that take a base.
    let mut own_state = FvCheckState::default();
    match &parsed.fv_op {
        None => {
            // Pure TS group `L.(...)` / `D.(...)`
            if outer_cat.is_some() && parsed.ts_has_ds {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "{sub_tok}: factor-variable and time-series operators may not be combined"
                    ),
                ));
            }
            let sub_vars = expand_varlist_token_inner(
                session,
                sub_tok,
                rules,
                in_interaction,
                false,
                outer_cat,
                Some(&mut own_state),
            )?;
            for item in sub_vars {
                for term in apply_ts_to_term(
                    &parsed.ts_list,
                    parsed.ts_has_ds,
                    &item.term,
                    in_interaction,
                )? {
                    let expanded = ExpandedTerm {
                        term,
                        from_dh: item.from_dh,
                        bare_b_flags: item.bare_b_flags.clone(),
                    };
                    if rules.fv
                        && let Some(state) = fv_state.as_deref_mut()
                    {
                        state.validate_term(&expanded)?;
                    }
                    out.push(expanded);
                }
            }
        }
        Some(ParsedFvOp::NonCat { has_c, has_o }) => {
            let mut sub_out = Vec::new();
            let mut sub_state = match parsed.has_ts() {
                true => Some(&mut own_state),
                false => fv_state.as_deref_mut(),
            };
            if let Some(outer) = outer_cat {
                expand_noncat_group_under_cat(
                    session,
                    *has_c,
                    *has_o,
                    outer,
                    sub_tok,
                    rules,
                    in_interaction,
                    &mut sub_state,
                    &mut sub_out,
                )?;
            } else {
                expand_noncat_group_standalone(
                    session,
                    *has_c,
                    *has_o,
                    sub_tok,
                    rules,
                    in_interaction,
                    &mut sub_state,
                    &mut sub_out,
                )?;
            }
            if parsed.has_ts() {
                for item in sub_out {
                    for term in apply_ts_to_term(
                        &parsed.ts_list,
                        parsed.ts_has_ds,
                        &item.term,
                        in_interaction,
                    )? {
                        let expanded = ExpandedTerm {
                            term,
                            from_dh: item.from_dh,
                            bare_b_flags: item.bare_b_flags.clone(),
                        };
                        if let Some(state) = fv_state.as_deref_mut() {
                            state.validate_term(&expanded)?;
                        }
                        out.push(expanded);
                    }
                }
            } else {
                out.extend(sub_out);
            }
        }
        Some(ParsedFvOp::Cat(merged_cat)) => {
            // `parsed` was already parsed with `seed_cat = outer_cat`, so `merged_cat` carries
            // the composed outer + current categorical operator!
            let sub_vars = expand_varlist_token_inner(
                session,
                sub_tok,
                rules,
                in_interaction,
                false,
                Some(merged_cat),
                match parsed.has_ts() {
                    true => Some(&mut own_state),
                    false => fv_state.as_deref_mut(),
                },
            )?;
            if parsed.has_ts() {
                for item in sub_vars {
                    for term in apply_ts_to_term(
                        &parsed.ts_list,
                        parsed.ts_has_ds,
                        &item.term,
                        in_interaction,
                    )? {
                        let expanded = ExpandedTerm {
                            term,
                            from_dh: item.from_dh,
                            bare_b_flags: item.bare_b_flags.clone(),
                        };
                        if let Some(state) = fv_state.as_deref_mut() {
                            state.validate_term(&expanded)?;
                        }
                        out.push(expanded);
                    }
                }
            } else {
                out.extend(sub_vars);
            }
        }
    }
    Ok(())
}

fn expand_varlist_token_inner(
    session: &StataSession,
    tok: &str,
    rules: VarlistRules,
    in_interaction: bool,
    bare_defaults_to_cat: bool,
    outer_cat: Option<&ParsedCatFvOp>,
    mut fv_state: Option<&mut FvCheckState>,
) -> Result<Vec<ExpandedTerm>, SessionError> {
    if !has_balanced_parens(tok) {
        return Err(SessionError::runtime(
            198,
            format!("{tok}: invalid time-series operator"),
        ));
    }
    if has_top_level_hash(tok) {
        if !rules.fv {
            return Err(SessionError::runtime(
                101,
                "factor-variable and time-series operators not allowed",
            ));
        }
        let (pieces, seps) = split_top_hashes(tok)?;
        // Black-box Stata 19.5: `#` and `##` share the same precedence and associate left-to-right.
        // Expand & combine left-to-right, validating same-var conflicts incrementally per RHS
        // sub-item (including nested `((...))` and `<op>.(...)`) and running full omit-slot-length
        // validation at the end of EACH `#`/`##` step (`o(0 2).g#o1.h#i.s` -> r(198), while
        // `o(0 2).g#(o1.h i.s)` -> r(109)).
        let first_raw = expand_single_piece_inner(
            session,
            pieces[0],
            rules,
            true,
            true,
            outer_cat,
            fv_state.as_deref_mut(),
        )?;
        let mut combos = normalize_hash_pieces(session, first_raw)?;

        for (idx, piece) in pieces.into_iter().skip(1).enumerate() {
            let sep = seps[idx];
            let mut piece_list = Vec::new();
            expand_hash_rhs_piece(
                session,
                piece,
                rules,
                outer_cat,
                &combos,
                &mut fv_state,
                &mut piece_list,
            )?;

            let prod_len = combos.len().saturating_mul(piece_list.len());
            let new_len = if sep == "##" {
                combos
                    .len()
                    .saturating_add(piece_list.len())
                    .saturating_add(prod_len)
            } else {
                prod_len
            };
            if new_len > MAX_TS_RANGE_TERMS {
                return Err(SessionError::runtime(
                    198,
                    format!("{tok}: interaction expansion too large"),
                ));
            }
            let mut next: Vec<ExpandedTerm> = Vec::with_capacity(new_len);
            if sep == "##" {
                for a in &combos {
                    if !next.iter().any(|x| x.term == a.term) {
                        next.push(ExpandedTerm {
                            term: a.term.clone(),
                            from_dh: true,
                            bare_b_flags: a.bare_b_flags.clone(),
                        });
                    }
                }
                for b in &piece_list {
                    if !next.iter().any(|x| x.term == b.term) {
                        next.push(ExpandedTerm {
                            term: b.term.clone(),
                            from_dh: true,
                            bare_b_flags: b.bare_b_flags.clone(),
                        });
                    }
                }
            }
            for a in &combos {
                for b in &piece_list {
                    let item = format!("{}#{}", a.term, b.term);
                    if sep != "##" || !next.iter().any(|x| x.term == item) {
                        let mut bare_b_flags =
                            Vec::with_capacity(a.bare_b_flags.len() + b.bare_b_flags.len());
                        bare_b_flags.extend_from_slice(&a.bare_b_flags);
                        bare_b_flags.extend_from_slice(&b.bare_b_flags);
                        next.push(ExpandedTerm {
                            term: item,
                            from_dh: false,
                            bare_b_flags,
                        });
                    }
                }
            }
            combos = next;
            if rules.fv
                && let Some(state) = fv_state.as_deref_mut()
            {
                for item in &combos {
                    state.validate_term(item)?;
                }
            }
        }
        return Ok(combos);
    }
    expand_single_piece_inner(
        session,
        tok,
        rules,
        in_interaction,
        bare_defaults_to_cat,
        outer_cat,
        fv_state,
    )
}

fn expand_single_piece_inner(
    session: &StataSession,
    piece: &str,
    rules: VarlistRules,
    in_interaction: bool,
    bare_defaults_to_cat: bool,
    outer_cat: Option<&ParsedCatFvOp>,
    mut fv_state: Option<&mut FvCheckState>,
) -> Result<Vec<ExpandedTerm>, SessionError> {
    // Parenthesized varlist group `(a b c)` (with no operator before `(`).
    if piece.starts_with('(') && balanced_paren_end(piece) == Some(piece.len() - 1) {
        return expand_varlist_tagged_inner(
            session,
            &piece[1..piece.len() - 1],
            rules,
            in_interaction,
            bare_defaults_to_cat,
            outer_cat,
            fv_state,
        );
    }
    let Some(dot) = last_top_dot(piece) else {
        let plain = expand_plain_token(session, piece)?;
        let mut out = Vec::with_capacity(plain.len());
        for v in plain {
            if let Some(outer) = outer_cat {
                reject_cat_fv_string(session, &v)?;
                let item = ExpandedTerm::single(
                    format!("{}.{v}", render_parsed_cat_fv_op(outer)),
                    outer.bare_b_base,
                );
                if rules.fv
                    && let Some(state) = fv_state.as_deref_mut()
                {
                    state.validate_term(&item)?;
                }
                out.push(item);
            } else if bare_defaults_to_cat {
                let item = ExpandedTerm::plain(ensure_fv_component(session, &v)?);
                if rules.fv
                    && let Some(state) = fv_state.as_deref_mut()
                {
                    state.validate_term(&item)?;
                }
                out.push(item);
            } else {
                out.push(ExpandedTerm::plain(v));
            }
        }
        return Ok(out);
    };
    let (ops, rhs) = (&piece[..dot], &piece[dot + 1..]);
    let parsed = parse_piece_ops_detailed(ops, piece, Some(rules), outer_cat, outer_cat.is_some())?;
    let is_group = rhs.starts_with('(') && balanced_paren_end(rhs) == Some(rhs.len() - 1);

    if is_group {
        let mut out = Vec::new();
        let inner_text = crate::commands::join_range_spacing(&rhs[1..rhs.len() - 1]);
        for word in split_top_level_words(&inner_text) {
            expand_op_group_single_word(
                session,
                &parsed,
                outer_cat,
                &word,
                rules,
                in_interaction,
                &mut fv_state,
                &mut out,
            )?;
        }
        return Ok(out);
    }

    let vars = expand_plain_token(session, rhs)?;
    let mut out = Vec::with_capacity(vars.len());
    for var in vars {
        match (&parsed.fv_op, outer_cat) {
            (None, Some(outer)) => {
                // Pure TS leaf inside `<cat_op>.(...)` (e.g. `o2.(L.g)`, `o2.(D.g)`):
                if parsed.ts_has_ds {
                    return Err(SessionError::runtime(
                        198,
                        format!(
                            "{piece}: factor-variable and time-series operators may not be combined"
                        ),
                    ));
                }
                reject_cat_fv_string(session, &var)?;
                let cat_str = render_parsed_cat_fv_op(outer);
                for ts in &parsed.ts_list {
                    let item =
                        ExpandedTerm::single(format!("{cat_str}{ts}.{var}"), outer.bare_b_base);
                    if rules.fv
                        && let Some(state) = fv_state.as_deref_mut()
                    {
                        state.validate_term(&item)?;
                    }
                    out.push(item);
                }
            }
            (None, None) => {
                // Pure TS leaf (`L.x`, `L(1/2).x`):
                for ts in &parsed.ts_list {
                    out.push(ExpandedTerm::plain(apply_op_to_term(ts, &var)));
                }
            }
            (Some(ParsedFvOp::NonCat { has_c, has_o }), Some(outer)) => {
                let outer_has_lvls_or_omits = !outer.levels.is_empty() || !outer.omits.is_empty();
                if !*has_o {
                    // Inner pure `c.` stays continuous under any categorical outer op (`i.(c.s g)`,
                    // `o2.(c.s g)`, `1b.(c.s g)`, `o2.(c.D.x2)`).
                    if parsed.has_ts() {
                        for ts in &parsed.ts_list {
                            let term = if in_interaction {
                                format!("c{ts}.{var}")
                            } else {
                                apply_op_to_term(ts, &var)
                            };
                            out.push(ExpandedTerm::plain(term));
                        }
                    } else {
                        out.push(ExpandedTerm::plain(format!("c.{var}")));
                    }
                } else if !outer_has_lvls_or_omits {
                    // Outer `i.` / `ib1.` / `ibn.` / `ib(first).`: inner `o.`/`co.` stays continuous.
                    if parsed.has_ts() {
                        for ts in &parsed.ts_list {
                            let term = if in_interaction {
                                format!("co{ts}.{var}")
                            } else {
                                apply_op_to_term(ts, &var)
                            };
                            out.push(ExpandedTerm::plain(term));
                        }
                    } else {
                        let pfx = if in_interaction { "co" } else { "c" };
                        out.push(ExpandedTerm::plain(format!("{pfx}.{var}")));
                    }
                } else if *has_c {
                    // Outer has explicit levels/omits + inner `co.`/`oc.`/`c.o.`/`o.c.` -> r(198).
                    return Err(SessionError::runtime(
                        198,
                        format!("{piece}: invalid factor-variable operator"),
                    ));
                } else {
                    // Outer has explicit levels/omits + inner bare `o.`: categorical!
                    if parsed.ts_has_ds {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "{piece}: factor-variable and time-series operators may not be combined"
                            ),
                        ));
                    }
                    reject_cat_fv_string(session, &var)?;
                    let merged = merge_outer_cat_with_bare_o(outer);
                    let cat_str = render_parsed_cat_fv_op(&merged);
                    if parsed.has_ts() {
                        for ts in &parsed.ts_list {
                            let item = ExpandedTerm::single(
                                format!("{cat_str}{ts}.{var}"),
                                merged.bare_b_base,
                            );
                            if rules.fv
                                && let Some(state) = fv_state.as_deref_mut()
                            {
                                state.validate_term(&item)?;
                            }
                            out.push(item);
                        }
                    } else {
                        let item =
                            ExpandedTerm::single(format!("{cat_str}.{var}"), merged.bare_b_base);
                        if rules.fv
                            && let Some(state) = fv_state.as_deref_mut()
                        {
                            state.validate_term(&item)?;
                        }
                        out.push(item);
                    }
                }
            }
            (Some(ParsedFvOp::NonCat { has_c, has_o }), None) => {
                let pfx = parsed
                    .fv_op
                    .as_ref()
                    .and_then(ParsedFvOp::noncat_prefix)
                    .unwrap_or("c");
                if parsed.has_ts() {
                    for ts in &parsed.ts_list {
                        let term = if *has_o {
                            if in_interaction {
                                format!("co{ts}.{var}")
                            } else {
                                format!("o{ts}.{var}")
                            }
                        } else if in_interaction {
                            format!("c{ts}.{var}")
                        } else {
                            apply_op_to_term(ts, &var)
                        };
                        out.push(ExpandedTerm::plain(term));
                    }
                } else {
                    let term = if ops.contains('.') {
                        let _ = (has_c, has_o);
                        format!("{pfx}.{var}")
                    } else {
                        apply_op_to_term(ops, &var)
                    };
                    out.push(ExpandedTerm::plain(term));
                }
            }
            (Some(ParsedFvOp::Cat(cat)), _) => {
                // `parsed` already merged `outer_cat` (if any) + `ops` and checked `ts_has_ds`.
                reject_cat_fv_string(session, &var)?;
                if parsed.has_ts() {
                    let cat_str = if in_interaction {
                        render_parsed_cat_fv_op(cat)
                    } else {
                        render_parsed_cat_fv_op_merged_omits(cat)
                    };
                    for ts in &parsed.ts_list {
                        let item =
                            ExpandedTerm::single(format!("{cat_str}{ts}.{var}"), cat.bare_b_base);
                        if rules.fv
                            && let Some(state) = fv_state.as_deref_mut()
                        {
                            state.validate_term(&item)?;
                        }
                        out.push(item);
                    }
                } else {
                    let term = if outer_cat.is_some() || ops.contains('.') {
                        format!("{}.{var}", render_parsed_cat_fv_op(cat))
                    } else {
                        apply_op_to_term(ops, &var)
                    };
                    let item = ExpandedTerm::single(term, cat.bare_b_base);
                    if rules.fv
                        && let Some(state) = fv_state.as_deref_mut()
                    {
                        state.validate_term(&item)?;
                    }
                    out.push(item);
                }
            }
        }
    }
    Ok(out)
}

/// Variables referenced by a varlist term (`L.y` -> `y`; `i.w#c.x` -> `w`, `x`).
pub(crate) fn term_base_vars(term: &str) -> Vec<String> {
    split_top_hash_pieces(term)
        .into_iter()
        .map(|p| {
            let var = match last_top_dot(p) {
                Some(dot) => &p[dot + 1..],
                None => p,
            };
            var.to_string()
        })
        .collect()
}

/// Expand a Stata numlist (`1/3`, `1(2)7`, `10(-2)4`, `1 2 3`).
///
/// The whole expanded list holds at most
/// [`NUMLIST_MAX_ELEMENTS`](crate::runtime::control_flow::NUMLIST_MAX_ELEMENTS) (2500) elements:
/// the cardinality of every slash / stepped range is computed BEFORE a single element of it is
/// materialized, so `20001(2)1` or `1/1e12` stops with r(123) instead of allocating.
pub(crate) fn expand_numlist(text: &str) -> Result<Vec<f64>, SessionError> {
    use crate::runtime::control_flow::{
        NUMLIST_MAX_ELEMENTS, numlist_too_many, push_numlist_range,
    };
    let bad = || SessionError::runtime(121, format!("invalid numlist `{text}`"));
    let parse_num = |s: &str| -> Result<f64, SessionError> {
        let s = s.trim();
        if s == "." {
            return Ok(f64::NAN);
        }
        // Rust also accepts `inf` / `nan` / `infinity`; a Stata numlist number never is one.
        if !s.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | '.')) {
            return Err(bad());
        }
        s.parse::<f64>().map_err(|_| bad())
    };
    let mut out = Vec::new();
    for tok in text.replace(',', " ").split_whitespace() {
        if let Some((a, b)) = tok.split_once('/') {
            let (a, b) = (parse_num(a)?, parse_num(b)?);
            if a.is_nan() || b.is_nan() {
                // `./5` / `1/.`: a missing endpoint expands to nothing (as before).
                continue;
            }
            let step = if a <= b { 1.0 } else { -1.0 };
            push_numlist_range(text, &mut out, NUMLIST_MAX_ELEMENTS, a, step, b)?;
        } else if let Some(open) = tok.find('(') {
            let close = tok.find(')').ok_or_else(bad)?;
            let a = parse_num(&tok[..open])?;
            let step = parse_num(&tok[open + 1..close])?;
            let b = parse_num(&tok[close + 1..])?;
            if !step.is_finite() || (step == 0.0 && a != b) {
                return Err(bad());
            }
            // `a(d)b` steps by |d| TOWARD `b` (`5(2)1` is 5 3 1; Stata 19.5 black-box).
            let step = if (b - a) * step < 0.0 { -step } else { step };
            push_numlist_range(text, &mut out, NUMLIST_MAX_ELEMENTS, a, step, b)?;
        } else {
            if out.len() >= NUMLIST_MAX_ELEMENTS {
                return Err(numlist_too_many(text, NUMLIST_MAX_ELEMENTS));
            }
            out.push(parse_num(tok)?);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// The standalone `numlist` command
// ---------------------------------------------------------------------------------------------

/// One `range(...)` bound: the value and whether the comparison is strict (`>` / `<`).
type NumlistBound = Option<(f64, bool)>;

/// Options of the standalone `numlist` command, and the rules of the option type `numlist` of
/// `syntax` (Stata 19.5 black-box). The names in the command are case-sensitive; `min` / `max` /
/// `sort` admit no abbreviation, `range` abbreviates to `r`, `integer` and `ascending` to three
/// letters, `descending` and `missingokay` to four.
#[derive(Debug, Clone, PartialEq)]
struct NumlistOptions {
    min: usize,
    max: usize,
    integer: bool,
    lower: NumlistBound,
    upper: NumlistBound,
    ascending: bool,
    descending: bool,
    sort: bool,
    missingokay: bool,
}

impl Default for NumlistOptions {
    fn default() -> Self {
        Self {
            min: 1,
            max: crate::runtime::control_flow::NUMLIST_MAX_ELEMENTS,
            integer: false,
            lower: None,
            upper: None,
            ascending: false,
            descending: false,
            sort: false,
            missingokay: false,
        }
    }
}

fn numlist_option_error(detail: impl std::fmt::Display) -> SessionError {
    SessionError::syntax(format!("numlist: {detail}"))
}

/// Byte offset of the first `,` outside `"..."` and compound `` `"..."' `` quotes.
fn top_level_comma(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let (mut simple, mut compound) = (false, 0usize);
    let mut i = 0usize;
    while i < bytes.len() {
        if !simple && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        match bytes[i] {
            b'"' if compound == 0 => simple = !simple,
            b',' if !simple && compound == 0 => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// The numlist text of `numlist <arg>`: a `"..."` or compound-quoted string (nothing may
/// follow it), a single unsigned number token (`5`, `1.5`, `1.`, `.5`, `1e5`) or a missing
/// value token (`.`, `.a`). Anything else (`1/3`, `-3`, `1 2`, `"1 2" "3"`) is r(101).
fn numlist_argument(arg: &str) -> Result<String, SessionError> {
    let arg = arg.trim();
    let not_allowed = || SessionError::runtime(101, format!("numlist: `{arg}` not allowed"));
    if arg.is_empty() {
        return Ok(String::new());
    }
    let (inner, after) = if let Some(body) = arg.strip_prefix("`\"") {
        let bytes = body.as_bytes();
        let (mut depth, mut i) = (1usize, 0usize);
        loop {
            if i >= bytes.len() {
                return Err(SessionError::runtime(132, "numlist: too few quotes"));
            }
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"\"'") {
                depth -= 1;
                if depth == 0 {
                    break (&body[..i], &body[i + 2..]);
                }
                i += 2;
            } else {
                i += 1;
            }
        }
    } else if let Some(body) = arg.strip_prefix('"') {
        let close = body
            .find('"')
            .ok_or_else(|| SessionError::runtime(132, "numlist: too few quotes"))?;
        (&body[..close], &body[close + 1..])
    } else {
        let bytes = arg.as_bytes();
        let missing = bytes[0] == b'.'
            && (bytes.len() == 1 || (bytes.len() == 2 && bytes[1].is_ascii_lowercase()));
        let mantissa_end = bytes
            .iter()
            .position(|b| !(b.is_ascii_digit() || *b == b'.'))
            .unwrap_or(bytes.len());
        let mantissa = &arg[..mantissa_end];
        let exponent = &arg[mantissa_end..];
        let number = mantissa.bytes().filter(|b| *b == b'.').count() <= 1
            && mantissa.bytes().any(|b| b.is_ascii_digit())
            && (exponent.is_empty()
                || exponent
                    .strip_prefix(['e', 'E'])
                    .map(|e| e.strip_prefix(['+', '-']).unwrap_or(e))
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())));
        return if missing || number {
            Ok(arg.to_string())
        } else {
            Err(not_allowed())
        };
    };
    if !after.trim().is_empty() {
        return Err(not_allowed());
    }
    Ok(inner.to_string())
}

/// Parse `range(...)`: at most one lower (`>=#`, `>#`) and one upper (`<=#`, `<#`) bound, in
/// either order, blanks optional (`>=1<=3`); an empty `range()` restricts nothing.
fn parse_numlist_range(text: &str) -> Result<(NumlistBound, NumlistBound), SessionError> {
    let bad = || numlist_option_error(format!("invalid range({text})"));
    let (mut lower, mut upper): (NumlistBound, NumlistBound) = (None, None);
    let mut rest = text.trim_start();
    while !rest.is_empty() {
        let (op_len, is_lower, strict) = if rest.starts_with(">=") {
            (2, true, false)
        } else if rest.starts_with("<=") {
            (2, false, false)
        } else if rest.starts_with('>') {
            (1, true, true)
        } else if rest.starts_with('<') {
            (1, false, true)
        } else {
            return Err(bad());
        };
        rest = rest[op_len..].trim_start();
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-')))
            .unwrap_or(rest.len());
        let literal = &rest[..end];
        // Digits are required (`.` and `inf` are not bounds); a literal beyond the double range
        // is an infinite bound.
        if !literal.bytes().any(|b| b.is_ascii_digit()) {
            return Err(bad());
        }
        let value: f64 = literal.parse().map_err(|_| bad())?;
        let slot = if is_lower { &mut lower } else { &mut upper };
        if slot.is_some() {
            return Err(bad());
        }
        *slot = Some((value, strict));
        rest = rest[end..].trim_start();
    }
    Ok((lower, upper))
}

/// An integer option argument (`min(#)` / `max(#)`) within `lo..=hi`.
fn numlist_count_option(
    name: &str,
    arg: &str,
    lo: usize,
    hi: usize,
) -> Result<usize, SessionError> {
    let value: f64 = arg
        .trim()
        .parse()
        .map_err(|_| numlist_option_error(format!("invalid {name}({arg})")))?;
    if !value.is_finite() || value.fract() != 0.0 || value < lo as f64 || value > hi as f64 {
        return Err(numlist_option_error(format!("invalid {name}({arg})")));
    }
    Ok(value as usize)
}

/// Parse the options of `numlist` (r(198) on any unknown, repeated, malformed or
/// contradictory option).
fn parse_numlist_options(text: &str) -> Result<NumlistOptions, SessionError> {
    use crate::runtime::control_flow::NUMLIST_MAX_ELEMENTS;
    let mut opts = NumlistOptions::default();
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() || bytes[i] == b',' {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let name = &text[start..i];
        if name.is_empty() {
            return Err(numlist_option_error(format!(
                "invalid option `{}`",
                &text[start..]
            )));
        }
        // Blanks may separate the name from its `(` (`max (2)`, `range (>0)`, `max\t(2)`).
        let paren = (i..bytes.len())
            .find(|&j| !bytes[j].is_ascii_whitespace())
            .filter(|&j| bytes[j] == b'(');
        let arg = if let Some(open) = paren {
            let mut depth = 0usize;
            i = open;
            loop {
                match bytes.get(i) {
                    // An unbalanced `max(2` is r(100) in Stata 19.5 (r() untouched).
                    None => {
                        return Err(SessionError::runtime(
                            100,
                            "numlist: unmatched parenthesis in options",
                        ));
                    }
                    Some(b'(') => depth += 1,
                    Some(b')') => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    Some(_) => {}
                }
                i += 1;
            }
            i += 1;
            Some(&text[open + 1..i - 1])
        } else {
            None
        };
        let abbrev = |full: &str, min_len: usize| name.len() >= min_len && full.starts_with(name);
        let key: &'static str = if name == "min" {
            "min"
        } else if name == "max" {
            "max"
        } else if name == "sort" {
            "sort"
        } else if abbrev("integer", 3) {
            "integer"
        } else if abbrev("range", 1) {
            "range"
        } else if abbrev("ascending", 3) {
            "ascending"
        } else if abbrev("descending", 4) {
            "descending"
        } else if abbrev("missingokay", 4) {
            "missingokay"
        } else {
            return Err(numlist_option_error(format!("option {name} not allowed")));
        };
        if !seen.insert(key) {
            return Err(numlist_option_error(format!(
                "option {key} specified twice"
            )));
        }
        let takes_arg = matches!(key, "min" | "max" | "range");
        let arg = match (takes_arg, arg) {
            (true, Some(arg)) => arg,
            (false, None) => "",
            _ => return Err(numlist_option_error(format!("invalid option {name}"))),
        };
        match key {
            "min" => opts.min = numlist_count_option("min", arg, 0, NUMLIST_MAX_ELEMENTS)?,
            "max" => opts.max = numlist_count_option("max", arg, 1, NUMLIST_MAX_ELEMENTS)?,
            "range" => (opts.lower, opts.upper) = parse_numlist_range(arg)?,
            "integer" => opts.integer = true,
            "ascending" => opts.ascending = true,
            "descending" => opts.descending = true,
            "sort" => opts.sort = true,
            _ => opts.missingokay = true,
        }
    }
    if opts.ascending && opts.descending {
        return Err(numlist_option_error(
            "options ascending and descending may not be combined",
        ));
    }
    if opts.min > opts.max {
        return Err(numlist_option_error("min() may not exceed max()"));
    }
    Ok(opts)
}

/// Whether `item` satisfies the `range(...)` bounds (a missing value lies above every number:
/// it passes any lower bound and fails any upper bound).
fn numlist_in_range(
    item: crate::runtime::control_flow::NumlistItem,
    opts: &NumlistOptions,
) -> bool {
    use crate::runtime::control_flow::NumlistItem;
    let NumlistItem::Num(v) = item else {
        return opts.upper.is_none();
    };
    let lower_ok = opts
        .lower
        .is_none_or(|(bound, strict)| if strict { v > bound } else { v >= bound });
    let upper_ok = opts
        .upper
        .is_none_or(|(bound, strict)| if strict { v < bound } else { v <= bound });
    lower_ok && upper_ok
}

/// `numlist "<numlist>" [, min(#) max(#) integer range(operator# [operator#]) ascending
/// descending sort missingokay]`: expand and validate a numlist into `r(numlist)`.
///
/// Black-box verified against Stata 19.5:
///
/// - a malformed argument is r(101) and a malformed option r(198); both leave `r()` untouched;
/// - otherwise `r()` is cleared, then the elements are produced in order and EACH is checked
///   as it is produced: beyond `max(#)` (default and cap 2500) r(123), a missing value without
///   `missingokay` r(127), not strictly ascending / descending (missing values sort above
///   every number, `.` < `.a` < ... < `.z`) r(124), outside `range()` r(125), not an integer
///   r(126); a malformed list is r(121); fewer than `min(#)` (default 1) elements is r(122);
/// - `sort` orders the validated list (missing values last), and `r(numlist)` renders numbers
///   with `%15.0g`.
pub(crate) fn exec_numlist_command(
    session: &mut StataSession,
    rest: &str,
) -> Result<(), SessionError> {
    let (arg, options) = match top_level_comma(rest) {
        Some(comma) => (&rest[..comma], &rest[comma + 1..]),
        None => (rest, ""),
    };
    let spec = numlist_argument(arg)?;
    let opts = parse_numlist_options(options)?;
    session.r_returns_mut().clear();
    let numbers = checked_numlist(&spec, &opts)?;
    session.r_returns_mut().set_macro("numlist", numbers);
    Ok(())
}

/// The numbers of an option that takes a `numlist, ascending`. Stata reads them from the text of
/// the list, so that `-1(.1)2` has .7 itself in it and not a sum of steps.
pub(crate) fn ascending_numlist(spec: &str) -> Result<Vec<f64>, SessionError> {
    let ascending = NumlistOptions {
        ascending: true,
        ..NumlistOptions::default()
    };
    let text = checked_numlist(spec, &ascending)?;
    Ok(text.split(' ').filter_map(|n| n.parse().ok()).collect())
}

/// The number of an option that takes a `numlist` of one number above 0, `None` for an empty one.
///
/// Black-box Stata 19.5: the numbers are checked one by one. A missing or too large one is r(127),
/// one of 0 or less r(125), any other text r(121) and what follows the second number r(123). Texts
/// in quotes are pieces of the list (`"1" "0"`), but not behind a word (`5""` is r(121)); a single
/// `""` is an empty list.
pub(crate) fn positive_number_option(arg: &str) -> Result<Option<f64>, SessionError> {
    use crate::dataset::{MAX_STATA_DOUBLE, StataNum};
    use crate::runtime::control_flow::{
        NUMLIST_MAX_ELEMENTS, NumlistEvent, NumlistItem, visit_numlist_events,
    };
    if strip_enclosing_quotes(arg.trim()).is_empty() {
        return Ok(None);
    }
    let mut list = String::new();
    let mut rest = arg.trim();
    while !rest.is_empty() {
        let quoted = rest.starts_with('"') || rest.starts_with("`\"");
        let len = if quoted {
            closed_string_end(rest.as_bytes(), 0)
        } else {
            let len = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let quotes = rest[..len].matches('"').count();
            quotes.is_multiple_of(2).then_some(len)
        };
        let len = len.ok_or_else(|| SessionError::syntax("too few quotes"))?;
        let (piece, after) = rest.split_at(len);
        for word in strip_enclosing_quotes(piece).split_whitespace() {
            // Spellings a number list does not know: `1d3`, `1.0X+003`, `1e400`.
            match crate::runtime::expr_ext::stata_number(word.as_bytes()) {
                Some(StataNum::Finite(number)) => list.push_str(&format!("{number:e}")),
                Some(StataNum::Missing(_)) if word.starts_with('-') => list.push_str("-1"),
                Some(StataNum::Missing(_)) => list.push('.'),
                None => list.push_str(word),
            }
            list.push(' ');
        }
        rest = after.trim_start();
    }
    let error = |rc| SessionError::runtime(rc, format!("invalid number `{arg}`"));
    let mut numbers = Vec::new();
    visit_numlist_events(&list, NUMLIST_MAX_ELEMENTS, &mut |event| {
        let (number, is_element) = match event {
            NumlistEvent::CheckStart(value) | NumlistEvent::CheckEndpoint { value, .. } => {
                (NumlistItem::Num(value), false)
            }
            NumlistEvent::EmitRangeItem(item) | NumlistEvent::Emit(item) => (item, true),
        };
        match number {
            _ if numbers.len() > 1 => return Err(error(123)),
            NumlistItem::Num(value) if value <= 0.0 => return Err(error(125)),
            NumlistItem::Num(value) if value <= MAX_STATA_DOUBLE => {
                numbers.extend(is_element.then_some(value));
            }
            _ => return Err(error(127)),
        }
        Ok(())
    })
    .map_err(|wrong| if numbers.len() > 1 { error(123) } else { wrong })?;
    match numbers[..] {
        [number] => Ok(Some(number)),
        [] => Err(error(122)),
        _ => Err(error(123)),
    }
}

/// The numbers of the list `spec` with a blank between them, if they obey `opts`.
fn checked_numlist(spec: &str, opts: &NumlistOptions) -> Result<String, SessionError> {
    use crate::runtime::control_flow::{
        NUMLIST_MAX_ELEMENTS, NumlistEvent, NumlistItem, visit_numlist_events,
    };
    let mut items: Vec<NumlistItem> = Vec::new();
    let check_order = |item: NumlistItem, prev: Option<NumlistItem>| -> Result<(), SessionError> {
        if let Some(prev) = prev {
            let order = item.stata_cmp(prev);
            if (opts.ascending && order != std::cmp::Ordering::Greater)
                || (opts.descending && order != std::cmp::Ordering::Less)
            {
                return Err(SessionError::runtime(
                    124,
                    format!("numlist `{spec}`: invalid order of numbers"),
                ));
            }
        }
        Ok(())
    };
    let check_range = |item: NumlistItem| -> Result<(), SessionError> {
        if !numlist_in_range(item, opts) {
            return Err(SessionError::runtime(
                125,
                format!("numlist `{spec}`: number out of range"),
            ));
        }
        Ok(())
    };
    visit_numlist_events(spec, NUMLIST_MAX_ELEMENTS, &mut |event| match event {
        NumlistEvent::CheckStart(value) => {
            let item = NumlistItem::Num(value);
            check_order(item, items.last().copied())?;
            check_range(item)
        }
        NumlistEvent::CheckEndpoint { value, start } => {
            let item = NumlistItem::Num(value);
            check_range(item)?;
            if value != start {
                check_order(item, Some(NumlistItem::Num(start)))?;
            }
            Ok(())
        }
        NumlistEvent::EmitRangeItem(item) => {
            if items.len() >= opts.max {
                return Err(SessionError::runtime(
                    123,
                    format!("numlist `{spec}`: too many numbers (max {})", opts.max),
                ));
            }
            if opts.integer && matches!(item, NumlistItem::Num(v) if v.fract() != 0.0) {
                return Err(SessionError::runtime(
                    126,
                    format!("numlist `{spec}`: noninteger number not allowed"),
                ));
            }
            items.push(item);
            Ok(())
        }
        NumlistEvent::Emit(item) => {
            if items.len() >= opts.max {
                return Err(SessionError::runtime(
                    123,
                    format!("numlist `{spec}`: too many numbers (max {})", opts.max),
                ));
            }
            if matches!(item, NumlistItem::Missing(_)) && !opts.missingokay {
                return Err(SessionError::runtime(
                    127,
                    format!("numlist `{spec}`: missing values not allowed"),
                ));
            }
            check_order(item, items.last().copied())?;
            check_range(item)?;
            if opts.integer && matches!(item, NumlistItem::Num(v) if v.fract() != 0.0) {
                return Err(SessionError::runtime(
                    126,
                    format!("numlist `{spec}`: noninteger number not allowed"),
                ));
            }
            items.push(item);
            Ok(())
        }
    })?;
    if items.len() < opts.min {
        return Err(SessionError::runtime(
            122,
            format!("numlist `{spec}`: too few numbers (min {})", opts.min),
        ));
    }
    if opts.sort {
        items.sort_by(|a, b| a.stata_cmp(*b));
    }
    let rendered: Vec<String> = items.into_iter().map(NumlistItem::render).collect();
    Ok(rendered.join(" "))
}

/// A number typed as an option argument: decimal digits with an optional `e` or `d` exponent or
/// the form of `%21x`, not the words `inf` and `nan` that Rust also reads.
pub(crate) fn typed_number(text: &str) -> Option<f64> {
    if text.contains(['x', 'X']) {
        let number = crate::runtime::expr_ext::parse_stata_hex_float(text, true)?;
        return number.finite();
    }
    let numeric = |c: char| c.is_ascii_digit() || "+-.eEdD".contains(c);
    if !text.chars().all(numeric) {
        return None;
    }
    text.replace(['d', 'D'], "e").parse().ok()
}

/// The number `v` as `syntax` stores it in the local of a `real` option (black-box Stata 19.5).
fn fmt_num(v: f64) -> String {
    /// The smallest number that is missing in Stata: 2^1023. The codes `.a` to `.z` are 2^1011 apart.
    const MISSING: f64 = 8.98846567431158e307;
    if v == f64::NEG_INFINITY {
        return "-".to_string();
    }
    if v.is_nan() || v.is_infinite() {
        return ".".to_string();
    }
    if v >= MISSING {
        let steps = (v / MISSING - 1.0) * 4096.0;
        let code = steps.min(26.0) as u8;
        // A number between two codes shows as the lower one with a mark.
        let mark = if steps > f64::from(code) { "_" } else { "" };
        return match code {
            0 => ".".to_string(),
            code => format!(".{}{mark}", char::from(b'a' + code - 1)),
        };
    }
    // An exponent of three digits leaves one decimal less.
    if v != 0.0 && !(1e-99..1e100).contains(&v.abs()) {
        let text = format!("{v:.10e}");
        if let Some((mantissa, exponent)) = text.split_once('e') {
            let (sign, digits) = match exponent.strip_prefix('-') {
                Some(digits) => ('-', digits),
                None => ('+', exponent),
            };
            return format!("{mantissa}e{sign}{digits:0>2}");
        }
    }
    StataScalar::from_f64(v).to_macro_string()
}

// =============================================================================================
// syntax
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MainKind {
    /// `varlist` and `varname`.
    Varlist,
    /// `newvarlist` and `newvarname`.
    NewVarlist,
    /// `namelist` and `name`.
    Namelist,
    Anything,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ListRules {
    min: Option<usize>,
    max: Option<usize>,
    numeric: bool,
    string: bool,
    ts: bool,
    fv: bool,
    default_none: bool,
    /// `newvarlist(generate)`: create the variables.
    generate: bool,
    /// `anything(everything)`: `if` / `in` / `using` qualifiers stay part of the main element.
    everything: bool,
    /// `anything(equalok)`: so does `=`.
    equalok: bool,
    /// `namelist(local)`: names that a local can have, such as `1`.
    names_locals: bool,
    /// The local to set in place of the default one.
    local: Option<String>,
}

#[derive(Debug, Clone)]
struct MainSpec {
    kind: MainKind,
    optional: bool,
    rules: ListRules,
}

#[derive(Debug, Clone, PartialEq)]
enum OptType {
    Real,
    Integer,
    Str {
        asis: bool,
    },
    /// `name` and `namelist`.
    Namelist(ListRules),
    /// `varname` and `varlist`.
    Varlist(ListRules),
    Numlist(NumlistOptions),
    Cilevel,
    Passthru,
}

#[derive(Debug, Clone)]
enum OptKind {
    /// `CONStant`.
    Flag,
    /// `noCONStant`; its [`OptSpec::name`] is `constant`.
    NegFlag,
    Typed {
        ty: OptType,
        default: Option<String>,
    },
}

#[derive(Debug, Clone)]
struct OptSpec {
    /// The option in full, which is also the local it sets.
    name: String,
    min_len: usize,
    kind: OptKind,
    required: bool,
}

#[derive(Debug, Clone, Default)]
struct SyntaxSpec {
    main: Option<MainSpec>,
    if_spec: Option<(bool, bool)>,
    in_spec: Option<(bool, bool)>,
    using_spec: Option<(bool, bool)>,
    exp_spec: Option<(bool, bool)>,
    weights: Option<Vec<&'static str>>,
    /// `[fweight ... /]`: `exp` holds the weight expression without its leading `=`.
    weight_bare_exp: bool,
    options: Vec<OptSpec>,
    star: bool,
    /// Whether an option is described wrongly, which shows after the locals are emptied.
    has_invalid_option: bool,
    /// Whether the description has more than commas behind the first one.
    has_option_text: bool,
}

/// One element in front of the options of a `syntax` description.
enum SyntaxElement {
    Main(MainKind, ListRules),
    /// `if`, `in`, `using` or, for `=exp`, `exp`; and whether a `/` asks for its contents alone.
    Part(&'static str, bool),
}

/// The element that `text` starts with, and the text after it (black-box Stata 19.5). Elements may
/// touch, as in `varname=exp[if]`, and blanks may stand before the `(` of `varlist (fv)`, before
/// the `/` of `if /` and around the `/` of `= / exp`.
fn read_element(text: &str, max_vars: usize) -> Option<(SyntaxElement, &str)> {
    let name_len = |text: &str| text.bytes().take_while(|b| is_name_byte(*b)).count();
    if let Some(exp) = text.strip_prefix('=') {
        let exp = exp.trim_start();
        let bare = exp.strip_prefix('/').map(str::trim_start);
        let (word, rest) = bare.unwrap_or(exp).split_at(name_len(bare.unwrap_or(exp)));
        return (word == "exp").then_some((SyntaxElement::Part("exp", bare.is_some()), rest));
    }
    let (word, rest) = text.split_at(name_len(text));
    let next = rest.trim_start();
    if let Some(part) = ["if", "in", "using"].into_iter().find(|part| *part == word) {
        let bare = next.strip_prefix('/');
        let element = SyntaxElement::Part(part, bare.is_some());
        return Some((element, bare.unwrap_or(rest)));
    }
    let kind = match word {
        "varlist" | "varname" => MainKind::Varlist,
        "newvarlist" | "newvarname" => MainKind::NewVarlist,
        "namelist" | "name" => MainKind::Namelist,
        "anything" => MainKind::Anything,
        _ => return None,
    };
    let (words, rest) = match next.starts_with('(') {
        true => {
            let end = bracket_end(next.as_bytes(), 0)?;
            (&next[1..end - 1], &next[end..])
        }
        false => ("", rest),
    };
    let rules = ListRules::read(word, false, words, max_vars)?;
    Some((SyntaxElement::Main(kind, rules), rest))
}

/// The types in `[fweight aweight/]` and whether it ends in a `/`. `None`: `text` is no list of
/// weights, as `fweights`, `freq`, `weight` and `fw fw` are not (black-box Stata 19.5).
fn weight_types(text: &str) -> Option<(Vec<&'static str>, bool)> {
    let bare = text.strip_suffix('/');
    let mut kinds = Vec::new();
    for word in bare.unwrap_or(text).split_whitespace() {
        let kind = ["fweight", "aweight", "pweight", "iweight"]
            .into_iter()
            .find(|kind| word.len() >= 2 && kind.starts_with(word))?;
        if kinds.contains(&kind) {
            return None;
        }
        kinds.push(kind);
    }
    (!kinds.is_empty()).then_some((kinds, bare.is_some()))
}

/// The first word in the parentheses of a `syntax` element, the value behind its `=`, and the text
/// after them (black-box Stata 19.5): blanks may surround the `=`, and a quoted value ends there.
/// One of `marks` ends the word or the value, too.
fn element_word<'a>(text: &'a str, marks: &[char]) -> (&'a str, Option<&'a str>, &'a str) {
    let ends_value = |c: char| c.is_whitespace() || marks.contains(&c);
    let ends_word = |c: char| ends_value(c) || c == '=';
    let (word, rest) = text.split_at(text.find(ends_word).unwrap_or(text.len()));
    let rest = rest.trim_start();
    let Some(value) = rest.strip_prefix('=').map(str::trim_start) else {
        return (word, None, rest);
    };
    let end = match value.starts_with('"') || value.starts_with("`\"") {
        true => quoted_end(value.as_bytes(), 0),
        false => value.find(ends_value).unwrap_or(value.len()),
    };
    (word, Some(&value[..end]), value[end..].trim_start())
}

/// The number of `min=` or `max=`. The counts of an option may have a `+` (black-box Stata 19.5).
fn element_count(value: Option<&str>, is_option: bool) -> Option<usize> {
    let value = value?;
    let digits = value.strip_prefix('+').filter(|_| is_option);
    let digits = digits.unwrap_or(value);
    let count: i32 = Some(digits)
        .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))?
        .parse()
        .ok()?;
    usize::try_from(count).ok()
}

/// `c(maxvar)`, the largest number of variables or names that `min=` and `max=` of a list may ask
/// for (black-box StataNow/SE 19.5).
fn max_variables(session: &StataSession) -> usize {
    match crate::commands::data_glue::c_setting(session, "maxvar") {
        Some(StataValue::Numeric(StataNum::Finite(max))) => max as usize,
        _ => 5000,
    }
}

impl ListRules {
    /// The rules in the parentheses of `element`, the main element or the type of an option.
    /// `None` when Stata 19.5 (black-box) does not know a word there or `min=` exceeds `max=`.
    fn read(element: &str, is_option: bool, words: &str, max_vars: usize) -> Option<Self> {
        let of_names = matches!(element, "namelist" | "name");
        let of_variables = !of_names && element != "anything";
        // The main element `name` is one name, whatever its number of names would be.
        let has_count = of_variables || of_names && (is_option || element == "namelist");
        let least = usize::from(is_option || of_names);
        let mut rules = Self::default();
        if element.ends_with("name") {
            rules.max = Some(1);
        }
        let mut rest = words.trim_start();
        while !rest.is_empty() {
            let (word, value, after) = element_word(rest, &[]);
            rest = after;
            let abbreviates = |name: &str| word.len() >= 3 && name.starts_with(word);
            match (word, value) {
                ("min" | "max", _) if has_count => {
                    // A larger `max=` of the variables of the command says nothing.
                    let is_open = of_variables && !is_option && word == "max";
                    let count = element_count(value, is_option)?;
                    if count < least || count > max_vars && !is_open {
                        return None;
                    }
                    match word {
                        "min" => rules.min = Some(count),
                        _ => rules.max = Some(count),
                    }
                    // An option keeps this rule after each word: `varname min=2 max=2` breaks it.
                    if is_option && !rules.has_range(least, max_vars) {
                        return None;
                    }
                }
                // What an optional list holds when no variable is typed.
                (_, Some(value @ ("none" | "empty" | "all")))
                    if of_variables && !is_option && abbreviates("default") =>
                {
                    rules.default_none |= value != "all";
                }
                ("name", Some(name)) if !of_variables && !is_option && is_local_name(name) => {
                    rules.local = Some(name.to_string());
                }
                // What Stata calls the element in its messages.
                ("id", Some(id)) if !of_variables && !is_option && is_message_word(id) => {}
                ("local", None) if of_names => rules.names_locals = true,
                ("everything", None) if element == "anything" => rules.everything = true,
                ("equalok", None) if element == "anything" => rules.equalok = true,
                ("fv", None) if of_variables => rules.fv = true,
                ("ts", None) if of_variables => rules.ts = true,
                (_, None) if of_variables && abbreviates("numeric") => rules.numeric = true,
                (_, None) if of_variables && abbreviates("string") => rules.string = true,
                (_, None) if of_variables && !is_option && abbreviates("generate") => {
                    rules.generate = true;
                }
                _ => return None,
            }
        }
        rules.has_range(least, max_vars).then_some(rules)
    }

    /// Whether `name` may stand in the list of names.
    fn has_name(&self, name: &str) -> bool {
        match self.names_locals {
            true => is_local_name(name),
            false => is_stata_name(name),
        }
    }

    /// Whether `min=`, which is `least` by default, is at most `max=`.
    fn has_range(&self, least: usize, max_vars: usize) -> bool {
        let max = self.max.unwrap_or(max_vars).min(max_vars);
        self.min.unwrap_or(least) <= max
    }
}

/// Whether `text` may be the value of `id=`: a string or one word.
fn is_message_word(text: &str) -> bool {
    match text.bytes().next() {
        None => false,
        Some(b'"' | b'`') => true,
        Some(_) => !text.contains(['-', ',', '=', '(', '"']),
    }
}

/// The locals of `syntax` that `anything(name=)` and `namelist(name=)` cannot have, which shows
/// when `syntax` stores what is typed (black-box Stata 19.5). An element of the description with
/// that name is not read, see [`parse_syntax_spec`].
const OWN_LOCALS: [&str; 6] = ["varlist", "if", "in", "using", "weight", "exp"];

/// Whether `c` separates two options of a `syntax` description.
fn is_option_mark(c: char) -> bool {
    c.is_ascii_punctuation() && !"_().[]\"`$".contains(c)
}

/// Split one blank-delimited word of a `syntax` options description into the declarations glued
/// together in it (black-box Stata 19.5): a declaration ends at its closing `)` and at a mark that
/// no name has, and `*` is always a declaration of its own, so `a(string)b(real 1)`, `a-b`, `smcl*`
/// and `*reps(int 999)` are two declarations each. A `)` that closes nothing is ignored
/// (`xscale(string)) name(string)`). See [`parse_syntax_spec`] for what the marks do.
fn split_glued_option_specs(word: &str) -> Vec<String> {
    let mut depth = 0usize;
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in word.chars() {
        match ch {
            ')' if depth == 0 => continue,
            _ if depth == 0 && is_option_mark(ch) => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.push(ch.to_string());
                continue;
            }
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        cur.push(ch);
        if ch == ')' && depth == 0 {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The option name declared by `name` and its shortest abbreviation (black-box Stata 19.5): a
/// leading run of capitals and digits (after any `_`), up to its last capital, is lowercased and
/// is the abbreviation; the rest keeps its case, and without that run the name must be typed in
/// full. `MyOpt` declares `myOpt` (`m`), `A1B` declares `a1b` (`a1b`), `saveFE` only `saveFE`.
fn declared_option_name(name: &str) -> (String, usize) {
    let start = name.len() - name.trim_start_matches('_').len();
    let run = name[start..]
        .bytes()
        .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        .count();
    let caps = match name.as_bytes().get(start) {
        Some(first) if first.is_ascii_uppercase() => name[start..start + run]
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .len(),
        _ => return (name.to_string(), name.len()),
    };
    let (abbrev, rest) = name.split_at(start + caps);
    (
        format!("{}{rest}", abbrev.to_ascii_lowercase()),
        start + caps,
    )
}

/// The default of an option with a number, as its local holds it: `integer` takes a sign and digits,
/// `real` any number (black-box Stata 19.5).
fn default_number(ty: &OptType, text: &str) -> Option<String> {
    let value = typed_number(text)?;
    if matches!(ty, OptType::Real) {
        return Some(fmt_num(value));
    }
    let digits = text.trim_start_matches(['+', '-']);
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // It is cut to 64 bits and what is left to 32: `4294967297` is 1.
    let largest = if value < 0.0 { i64::MIN } else { i64::MAX };
    let number = text.parse::<i64>().unwrap_or(largest);
    Some(number.to_le_bytes())
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .map(|number| number.to_string())
}

/// The rules in `numlist(...)`; `None` when Stata 19.5 (black-box) does not know a word there.
fn read_numlist_rules(words: &str) -> Option<OptType> {
    let mut rules = NumlistOptions::default();
    let mut rest = words.trim_start();
    while !rest.is_empty() {
        if let Some(bound) = rest.strip_prefix(['<', '>']) {
            let or_equal = bound.strip_prefix('=');
            let number = or_equal.unwrap_or(bound).trim_start();
            let ends = |c: char| c.is_whitespace() || matches!(c, '<' | '>');
            let (number, after) = number.split_at(number.find(ends).unwrap_or(number.len()));
            let bound = Some((typed_number(number)?, or_equal.is_none()));
            match rest.starts_with('>') {
                true => rules.lower = bound,
                false => rules.upper = bound,
            }
            rest = after.trim_start();
            continue;
        }
        // A bound may touch the word before it, as in `integer>0`.
        let (word, value, after) = element_word(rest, &['<', '>']);
        rest = after;
        let abbreviates = |name: &str, min| word.len() >= min && name.starts_with(word);
        match (word, value) {
            ("min", _) => rules.min = element_count(value, true)?,
            ("max", _) => {
                let most = NumlistOptions::default().max;
                rules.max = element_count(value, true).filter(|max| *max <= most)?;
            }
            ("sort", None) => rules.sort = true,
            (_, None) if abbreviates("ascending", 3) => rules.ascending = true,
            (_, None) if abbreviates("descending", 4) => rules.descending = true,
            (_, None) if abbreviates("integer", 3) => rules.integer = true,
            (_, None) if abbreviates("missingokay", 4) => rules.missingokay = true,
            _ => return None,
        }
        if rules.min > rules.max {
            return None;
        }
    }
    (!(rules.ascending && rules.descending)).then_some(OptType::Numlist(rules))
}

fn parse_option_spec(
    token: &str,
    mut required: bool,
    max_vars: usize,
) -> Result<Option<OptSpec>, SessionError> {
    let invalid = || SessionError::runtime(197, "invalid syntax specification");
    if token == "*" {
        return Ok(None);
    }
    let (name, inner) = match token.find('(') {
        Some(open) if token.ends_with(')') => {
            (&token[..open], Some(&token[open + 1..token.len() - 1]))
        }
        _ => (token, None),
    };
    if name == "no" {
        return Err(invalid());
    }
    // A flag spelled with a lowercase `no` prefix is the negation of the rest (black-box Stata
    // 19.5: `notyet` binds local `tyet`, `noisily` binds `isily`, `noCONStant` binds
    // `constant`); its local holds the `no` form when given and is empty for the positive form.
    // An uppercase `NO` (`NOCONStant`) is an ordinary option.
    if inner.is_none() && name.starts_with("no") && name.len() > 2 {
        let (name, min_len) = declared_option_name(&name[2..]);
        return Ok(Some(OptSpec {
            name,
            min_len,
            kind: OptKind::NegFlag,
            required,
        }));
    }
    let (name, min_len) = declared_option_name(name);
    let kind = match inner {
        None => OptKind::Flag,
        Some(inner) => {
            let mut inner = inner.trim();
            // `[, foo(+string)]` must be typed.
            if let Some(ty) = inner.strip_prefix('+').filter(|_| !required) {
                inner = ty.trim_start();
                required = true;
            }
            // The first number or bound may touch the type: `real-1`, `numlist>0`.
            let letters = |c: char| !c.is_ascii_alphabetic();
            let word_len = inner.find(letters).unwrap_or(inner.len());
            let (word, rest) = inner.split_at(word_len);
            let marks: &[char] = match word {
                "numlist" => &['<', '>'],
                _ if word.starts_with(['r', 'i']) => &['+', '-'],
                _ => &[],
            };
            if !rest.is_empty()
                && !rest.starts_with(|c: char| c.is_whitespace() || marks.contains(&c))
            {
                return Err(invalid());
            }
            let rest = rest.trim_start();
            let abbreviates = |name: &str, min| word.len() >= min && name.starts_with(word);
            let no_words = |ty| rest.is_empty().then_some(ty);
            let mut default = None;
            let ty = match word {
                "name" | "namelist" => {
                    ListRules::read(word, true, rest, max_vars).map(OptType::Namelist)
                }
                "varname" | "varlist" => {
                    ListRules::read(word, true, rest, max_vars).map(OptType::Varlist)
                }
                "numlist" => read_numlist_rules(rest),
                "cilevel" => no_words(OptType::Cilevel),
                _ if abbreviates("passthru", 4) => no_words(OptType::Passthru),
                _ if abbreviates("string", 3) => match rest {
                    "" => Some(OptType::Str { asis: false }),
                    "asis" => Some(OptType::Str { asis: true }),
                    _ => None,
                },
                _ if abbreviates("real", 3) || abbreviates("integer", 3) => {
                    let ty = match word.starts_with('r') {
                        true => OptType::Real,
                        false => OptType::Integer,
                    };
                    // One number is the default exactly when the option may be left out.
                    default = default_number(&ty, rest);
                    (default.is_some() != required && rest.is_empty() == required).then_some(ty)
                }
                _ => None,
            };
            let ty = ty.ok_or_else(invalid)?;
            OptKind::Typed { ty, default }
        }
    };
    Ok(Some(OptSpec {
        name,
        min_len,
        kind,
        required,
    }))
}

/// The description of a command line, with the `c(maxvar)` that it was read under.
#[derive(Debug, Clone)]
pub(crate) struct Description {
    spec: Arc<SyntaxSpec>,
    max_vars: usize,
}

impl Description {
    /// The description `text`. A program asks for the same one on every call, so it is read once.
    pub(crate) fn read(session: &StataSession, text: &str) -> Result<Self, SessionError> {
        const MOST: usize = 256;
        thread_local! {
            /// The descriptions that were read.
            static READ: RefCell<HashMap<String, Description>> = RefCell::default();
        }
        READ.with_borrow_mut(|read| {
            if let Some(known) = read.get(text).filter(|known| known.is_valid(session)) {
                return Ok(known.clone());
            }
            let max_vars = max_variables(session);
            let spec = Arc::new(parse_syntax_spec(text, max_vars)?);
            if read.len() >= MOST {
                read.clear();
            }
            let new = Self { spec, max_vars };
            read.insert(text.to_string(), new.clone());
            Ok(new)
        })
    }

    /// Whether the text would be read the same way now.
    pub(crate) fn is_valid(&self, session: &StataSession) -> bool {
        self.max_vars == max_variables(session)
    }
}

/// Read the description of a command line; `max_vars` is `c(maxvar)`.
fn parse_syntax_spec(spec_text: &str, max_vars: usize) -> Result<SyntaxSpec, SessionError> {
    let mut spec = SyntaxSpec::default();
    let trimmed = spec_text.trim();
    if trimmed.is_empty() {
        return Ok(spec);
    }
    // Split pre-comma main/qualifier elements from the post-comma options section.
    // The options section begins at the FIRST comma outside quotes and parentheses, either:
    // - at top level (`, req_opt [opt_opt]`), where options start required; or
    // - immediately after `[` (`[, opt_opt] [opt_opt2] req_opt` or `[,] MEDiate(varname)`),
    //   where options start inside an optional bracket group until its matching `]`, and any
    //   following options outside brackets are required (black-box Stata 19.5).
    let mut text = trimmed;
    let mut options_part: Option<(&str, bool)> = None;
    {
        let bytes = trimmed.as_bytes();
        let mut paren_depth = 0usize;
        let mut brack_depth = 0usize;
        let mut open_brack_pos: Option<usize> = None;
        let mut compound = 0usize;
        let mut in_quote = false;
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i..].starts_with(b"`\"") {
                compound += 1;
                i += 2;
                continue;
            }
            if compound > 0 {
                if bytes[i..].starts_with(b"\"'") {
                    compound -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if bytes[i] == b'"' {
                in_quote = !in_quote;
                i += 1;
                continue;
            }
            if in_quote {
                i += 1;
                continue;
            }
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' if paren_depth == 0 => {
                    if brack_depth == 0 {
                        open_brack_pos = Some(i);
                    }
                    brack_depth += 1;
                }
                b']' if paren_depth == 0 => {
                    brack_depth = brack_depth.saturating_sub(1);
                    if brack_depth == 0 {
                        open_brack_pos = None;
                    }
                }
                b',' if paren_depth == 0 => {
                    if brack_depth == 0 {
                        options_part = Some((&trimmed[i + 1..], false));
                        text = trimmed[..i].trim_end();
                        break;
                    }
                    if brack_depth == 1
                        && let Some(ob) = open_brack_pos
                        && trimmed[ob + 1..i].trim().is_empty()
                    {
                        options_part = Some((&trimmed[i + 1..], true));
                        text = trimmed[..ob].trim_end();
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }

    // Black-box Stata 19.5: a description has each element once, the main element first, and no
    // weights after `=exp`. (Weights before it are refused later, see [`bind_syntax`].)
    let invalid = || SessionError::runtime(197, "invalid syntax specification");
    let mut rest = text.trim_start();
    while !rest.is_empty() {
        let optional = rest.starts_with('[');
        let element = if optional {
            let end = bracket_end(rest.as_bytes(), 0).ok_or_else(invalid)?;
            let inner = rest[1..end - 1].trim();
            rest = rest[end..].trim_start();
            if let Some((kinds, is_bare)) = weight_types(inner) {
                if spec.weights.is_some() || spec.exp_spec.is_some() {
                    return Err(invalid());
                }
                spec.weights = Some(kinds);
                spec.weight_bare_exp = is_bare;
                continue;
            }
            let element =
                read_element(inner, max_vars).filter(|(_, after)| after.trim().is_empty());
            element.ok_or_else(invalid)?.0
        } else {
            let (element, after) = read_element(rest, max_vars).ok_or_else(invalid)?;
            rest = after.trim_start();
            element
        };
        match element {
            SyntaxElement::Main(kind, rules) => {
                let is_first = spec.main.is_none()
                    && spec.weights.is_none()
                    && [spec.if_spec, spec.in_spec, spec.using_spec, spec.exp_spec] == [None; 4];
                if !is_first {
                    return Err(invalid());
                }
                spec.main = Some(MainSpec {
                    kind,
                    optional,
                    rules,
                });
            }
            SyntaxElement::Part(name, is_bare) => {
                let part = match name {
                    "if" => &mut spec.if_spec,
                    "in" => &mut spec.in_spec,
                    "using" => &mut spec.using_spec,
                    _ => &mut spec.exp_spec,
                };
                if part.replace((optional, is_bare)).is_some() {
                    return Err(invalid());
                }
            }
        }
    }

    // What goes into the local of an element replaces that element: with `anything(name=if)` no
    // `[if]` is read (black-box Stata 19.5).
    let own_name = spec.main.as_ref().map(|main| main.rules.local.as_deref());
    match own_name.flatten() {
        Some("if") => spec.if_spec = None,
        Some("in") => spec.in_spec = None,
        Some("using") => spec.using_spec = None,
        Some("weight") => spec.weights = None,
        Some("exp") => spec.exp_spec = None,
        Some("options") => options_part = None,
        _ => {}
    }

    if let Some((opts_src, starts_in_bracket)) = options_part {
        // Walk options character-by-character so glued brackets (`Opt1(varname)[Opt2(str)]`,
        // `[Opt1]Opt2`), empty `[,]`, multiple bracket groups (`[, Opt1] [, Opt2]`,
        // `[, Opt1] Opt2 [Opt3]`), and spaced option parens (`EStimates (string)`) all parse
        // identically to Stata 19.5.
        let mut raw_opt_tokens: Vec<(String, bool)> = Vec::new();
        let ob = opts_src.as_bytes();
        let mut brack_depth: usize = usize::from(starts_in_bracket);
        let mut paren_depth: usize = 0;
        let mut compound: usize = 0;
        let mut in_quote = false;
        let mut tok_start: Option<usize> = None;
        let mut k = 0usize;
        while k < ob.len() {
            if ob[k..].starts_with(b"`\"") {
                compound += 1;
                tok_start.get_or_insert(k);
                k += 2;
                continue;
            }
            if compound > 0 {
                if ob[k..].starts_with(b"\"'") {
                    compound -= 1;
                    k += 2;
                } else {
                    k += 1;
                }
                continue;
            }
            if ob[k] == b'"' {
                in_quote = !in_quote;
                tok_start.get_or_insert(k);
                k += 1;
                continue;
            }
            if in_quote {
                k += 1;
                continue;
            }
            match ob[k] {
                b'(' => {
                    paren_depth += 1;
                    tok_start.get_or_insert(k);
                }
                b')' => {
                    paren_depth = paren_depth.saturating_sub(1);
                    tok_start.get_or_insert(k);
                }
                b'[' if paren_depth == 0 => {
                    if let Some(s) = tok_start.take() {
                        raw_opt_tokens.push((opts_src[s..k].to_string(), brack_depth == 0));
                    }
                    raw_opt_tokens.push(("[".to_string(), false));
                    brack_depth += 1;
                    if brack_depth > 1 {
                        return Err(SessionError::runtime(
                            197,
                            "invalid syntax specification: nested brackets in options",
                        ));
                    }
                }
                b']' if paren_depth == 0 => {
                    if let Some(s) = tok_start.take() {
                        raw_opt_tokens.push((opts_src[s..k].to_string(), brack_depth == 0));
                    }
                    if brack_depth == 0 {
                        return Err(SessionError::runtime(
                            197,
                            "invalid syntax specification: unmatched `]` in options",
                        ));
                    }
                    raw_opt_tokens.push(("]".to_string(), false));
                    brack_depth -= 1;
                }
                b',' if paren_depth == 0 && brack_depth > 0 => {
                    // Between brackets a comma only separates: `[, Opt1] [, Opt2, *]`.
                    if let Some(s) = tok_start.take() {
                        raw_opt_tokens.push((opts_src[s..k].to_string(), false));
                    }
                    raw_opt_tokens.push((",".to_string(), false));
                }
                b if b.is_ascii_whitespace() && paren_depth == 0 => {
                    if let Some(s) = tok_start.take() {
                        raw_opt_tokens.push((opts_src[s..k].to_string(), brack_depth == 0));
                    }
                }
                _ => {
                    tok_start.get_or_insert(k);
                }
            }
            k += 1;
        }
        if let Some(s) = tok_start {
            raw_opt_tokens.push((opts_src[s..].to_string(), brack_depth == 0));
        }
        // Each text with whether it stands outside brackets and whether a bracket is in front of it.
        let mut elements = Vec::new();
        let mut is_behind_bracket = false;
        for (word, required) in &raw_opt_tokens {
            if word == "[" || word == "]" {
                is_behind_bracket = true;
                continue;
            }
            for single in split_glued_option_specs(word) {
                elements.push((single, *required, is_behind_bracket));
                is_behind_bracket = false;
            }
        }
        // Black-box Stata 19.5, every sequence of up to four elements: the description is a list of
        // items. An item is a name, a mark, a string or a type, with the type or, between brackets,
        // the `+` behind it. Outside brackets nobody can type an item that is no name; between them
        // it is nothing, but its type must be right.
        spec.has_option_text = !elements.is_empty();
        let mut elements = elements.into_iter().peekable();
        let mut is_in_string = false;
        while let Some((mut item, mut required, _)) = elements.next() {
            // Everything from a string to the next one is ignored.
            is_in_string ^= item.starts_with(['"', '`']);
            if is_in_string {
                continue;
            }
            if item == "*" {
                spec.star = true;
                // It has no type, but behind `* [` the first item cannot start with one.
                if !required || elements.peek().is_none_or(|(_, _, bracket)| !bracket) {
                    continue;
                }
                required = false;
            }
            let is_name = !item.starts_with(is_option_mark) && !item.starts_with(['(', '"', '`']);
            let is_forced = item.starts_with('(') && item[1..].trim_ascii_start().starts_with('+');
            let has_type = is_name && item.contains('(');
            // An item outside brackets ends at a bracket.
            let behind = elements.next_if(|(next, _, bracket)| {
                let is_ended = has_type || required && *bracket;
                !is_ended && (next.starts_with('(') || next == "+" && !required)
            });
            let mut ty = String::new();
            match behind {
                Some((next, _, _)) if next == "+" => required = true,
                Some((next, is_outside, _)) => {
                    // `[, foo] (string)` is wrong.
                    spec.has_invalid_option |= is_outside && !required;
                    ty = next;
                }
                None => {}
            }
            let name = if is_name { &*item } else { "x" };
            match parse_option_spec(&format!("{name}{ty}"), required, max_vars) {
                Ok(Some(option)) if is_name => spec.options.push(option),
                Ok(Some(option)) if option.required || is_forced => spec.options.push(OptSpec {
                    name: std::mem::take(&mut item),
                    min_len: 1,
                    kind: OptKind::Flag,
                    required: true,
                }),
                Ok(_) => {}
                Err(_) => spec.has_invalid_option = true,
            }
        }
    }
    Ok(spec)
}

/// The qualifiers of a command line.
#[derive(Default)]
struct Qualifiers {
    /// The expression after `if`.
    if_exp: Option<String>,
    /// The range `a/b` after `in`, in observation numbers.
    in_range: Option<String>,
    /// The file name after `using`, without quotes.
    using_file: Option<String>,
    /// The expression after `=`.
    exp: Option<String>,
    weight: Option<WeightClause>,
    /// Whether no option follows the text that is read.
    is_last: bool,
}

/// A typed `[weight=exp]`.
struct WeightClause {
    /// `fweight`, ..., or `weight` when only `[w=exp]` was typed.
    kind: &'static str,
    /// The text after `=`, without leading blanks.
    exp: String,
}

/// The weight clause in the brackets around `inner` (black-box Stata 19.5): an abbreviated type
/// in lower case and a single `=`, with ASCII blanks around them. `[fw=x]`, `[fwei = x]`, `[freq=x]` and `[w=x]` are weights;
/// `[fweights=x]`, `[FW=x]`, `[fw==x]` and `[1]` are not.
fn weight_clause(inner: &str) -> Option<WeightClause> {
    const TYPES: [(&str, usize, &str); 7] = [
        ("weight", 1, "weight"),
        ("fweight", 2, "fweight"),
        ("frequency", 4, "fweight"),
        ("aweight", 2, "aweight"),
        ("cellsize", 4, "aweight"),
        ("pweight", 2, "pweight"),
        ("iweight", 2, "iweight"),
    ];
    let (word, exp) = inner.split_once('=')?;
    let word = word.trim_ascii();
    let (_, _, kind) = TYPES
        .into_iter()
        .find(|(name, min, _)| word.len() >= *min && name.starts_with(word))?;
    (!exp.starts_with('=')).then(|| WeightClause {
        kind,
        exp: exp.trim_ascii_start().to_string(),
    })
}

/// The end (exclusive) of the bracket that opens at `start`, or `None` when it is not closed.
/// Quotes hide brackets (black-box Stata 19.5: `[aw=cond(s=="a]b",1,2)]`).
fn bracket_end(bytes: &[u8], start: usize) -> Option<usize> {
    let open = *bytes.get(start)?;
    let close = if open == b'(' { b')' } else { b']' };
    crate::estimation::postest::matching_close(bytes, start, open, close).map(|at| at + 1)
}

/// `exp` with the references that the expression parser does not read itself (`A[1,2]`,
/// `rowsof(A)`, ...) replaced as in the expression of a native command.
fn native_expression<'a>(
    session: &StataSession,
    exp: &'a str,
) -> Result<Cow<'a, str>, SessionError> {
    const HEAD: &str = "count if ";
    if !crate::estimation::postest::has_matrix_ref_candidate(session, exp) {
        return Ok(Cow::Borrowed(exp));
    }
    let statement = format!("{HEAD}{exp}");
    let rewritten = crate::estimation::postest::rewrite_statement_refs(session, &statement)?;
    Ok(
        match rewritten.as_deref().and_then(|r| r.strip_prefix(HEAD)) {
            Some(text) => Cow::Owned(text.to_string()),
            None => Cow::Borrowed(exp),
        },
    )
}

/// A byte of a name, whose letters may be of any script.
fn is_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

fn is_name_start(b: u8) -> bool {
    is_name_byte(b) && !b.is_ascii_digit()
}

/// The end of the name or number at `start`, with the operators of a variable (`L.x`, `1.b`).
fn word_end(bytes: &[u8], start: usize) -> usize {
    let word = |b: &u8| is_name_byte(*b) || *b == b'.';
    let len = bytes.iter().skip(start).take_while(|b| word(b)).count();
    let end = start + len;
    // `1e-5`
    if len > 1
        && !is_name_start(bytes[start])
        && matches!(bytes[end - 1], b'e' | b'E')
        && matches!(bytes.get(end), Some(b'-' | b'+'))
        && bytes.get(end + 1).is_some_and(u8::is_ascii_digit)
    {
        let digits = bytes[end + 1..].iter().take_while(|b| word(b)).count();
        return end + 1 + digits;
    }
    end
}

/// The end of the string at `start` of an expression with the text glued to it.
fn string_end(bytes: &[u8], start: usize, in_brackets: bool) -> usize {
    glued_end(bytes, quoted_end(bytes, start), in_brackets).unwrap_or(bytes.len())
}

/// The end of the text glued to a string that ends at `end`, which counts for nothing (black-box
/// Stata 19.5): up to a blank, a binary operator, a comma, a closing bracket, a brace that no
/// bracket has around it, or `:`, which starts a value label. Brackets and strings are skipped,
/// too: `s=="a"z`, `s=="a"!z`, `s=="a"[aw=x]` and `s=="a""b c"` are `s=="a"`. `None`: a bracket or
/// a string is not closed.
pub(super) fn glued_end(bytes: &[u8], start: usize, in_brackets: bool) -> Option<usize> {
    let is_not = |at: usize| {
        b"!~".contains(&bytes[at]) && !is_single_equal(&bytes[blanks_end(bytes, at + 1)..])
    };
    let mut open = OpenBrackets::default();
    let mut end = start;
    while let Some(&b) = bytes.get(end) {
        let is_open = !open.is_empty();
        let ends = b.is_ascii_whitespace()
            || !is_not(end) && b"+-*/^&|<>=!~)],:".contains(&b)
            || !in_brackets && b"{}".contains(&b);
        if ends && !is_open {
            break;
        }
        if b == b'"' || bytes[end..].starts_with(b"`\"") {
            end = closed_string_end(bytes, end)?;
        } else if open.read(b) {
            end += 1;
        } else {
            return None;
        }
    }
    if !open.is_empty() {
        return None;
    }
    // An operator at the end of the text has no operand.
    let is_operator = end > start && end == bytes.len() && b"!~#".contains(&bytes[end - 1]);
    Some(end - usize::from(is_operator))
}

/// How many parentheses and how many square brackets are open. Stata 19.5 counts each kind on its
/// own (black-box): `"a"([1)]` is `"a"`, `"a"(1])` is r(132).
#[derive(Default)]
pub(super) struct OpenBrackets {
    round: usize,
    square: usize,
}

impl OpenBrackets {
    pub(super) fn is_empty(&self) -> bool {
        self.round == 0 && self.square == 0
    }

    /// Count `b` if it is a bracket. `false`: it closes one that is not open.
    pub(super) fn read(&mut self, b: u8) -> bool {
        let (count, opens) = match b {
            b'(' | b')' => (&mut self.round, b == b'('),
            b'[' | b']' => (&mut self.square, b == b'['),
            _ => return true,
        };
        if !opens && *count == 0 {
            return false;
        }
        *count = if opens { *count + 1 } else { *count - 1 };
        true
    }
}

/// Where the blanks at `at` end.
fn blanks_end(bytes: &[u8], at: usize) -> usize {
    let blank = |b: &&u8| b.is_ascii_whitespace();
    at + bytes.iter().skip(at).take_while(blank).count()
}

/// The precedence of the operator at the start of `text` and its length. `#`, `:` and a `!` behind
/// an operand continue an expression too, but no expression has them.
fn binary_operator(text: &[u8]) -> Option<(u8, usize)> {
    let first = *text.first()?;
    let doubled = text.get(1) == Some(&first);
    let equal = blanks_end(text, 1);
    if b"<>!~".contains(&first) && text.get(equal) == Some(&b'=') {
        let binds = match first {
            b'>' => 3,
            b'<' => 4,
            b'!' => 7,
            _ => 8,
        };
        return Some((binds, equal + 1));
    }
    Some(match first {
        b'|' => (0, 1 + usize::from(doubled)),
        b'&' => (1, 1 + usize::from(doubled)),
        b'=' if doubled => (2, 2),
        b'!' | b'~' | b'#' | b':' => (2, 1),
        b'<' => (5, 1),
        b'>' => (6, 1),
        b'+' => (9, 1),
        b'-' => (10, 1),
        b'*' => (11, 1),
        b'/' => (12, 1),
        b'^' => (POWER, 1),
        _ => return None,
    })
}

/// The precedence of `^`, and of the signs `-` and `!`.
const POWER: u8 = 13;

/// r(133), an unknown function, when a call follows an operator that takes no operand, else
/// r(198).
fn call_or_syntax_rc(text: &[u8], at: usize) -> i32 {
    match text.get(word_end(text, blanks_end(text, at))) {
        Some(b'(') => 133,
        _ => 198,
    }
}

/// The error for the sign at `at` in front of an operand (black-box Stata 19.5): `-` may not
/// follow `!`, and `+` takes only a number, not right behind another `+`. `+f(x)` is read as an
/// unknown function.
fn check_sign(text: &[u8], at: usize) -> Result<(), SessionError> {
    let before = text[..at].trim_ascii_end().last();
    let mut next = blanks_end(text, at + 1);
    let digits = next + usize::from(text.get(next) == Some(&b'.'));
    let rc = match text[at] {
        b'-' | b'+' if matches!(before, Some(b'!' | b'~')) => 198,
        b'+' if before == Some(&b'+') => 198,
        b'+' if text.get(digits).is_some_and(u8::is_ascii_digit) => return Ok(()),
        b'+' => {
            while matches!(text.get(next), Some(b'!' | b'~')) {
                next = blanks_end(text, next + 1);
            }
            call_or_syntax_rc(text, next)
        }
        _ => return Ok(()),
    };
    Err(SessionError::runtime(rc, "invalid sign"))
}

/// Whether `text` has a sign that [`check_sign`] refuses, at any depth. Text glued to a string does
/// not count: `s == "a"(+x)`.
fn has_wrong_sign(text: &[u8]) -> bool {
    let (mut at, mut operand_due) = (0, true);
    let mut open = OpenBrackets::default();
    while let Some(&b) = text.get(at) {
        let is_quote = b == b'"' || (b == b'`' && text.get(at + 1) == Some(&b'"'));
        if operand_due && matches!(b, b'-' | b'+') && check_sign(text, at).is_err() {
            return true;
        }
        operand_due = match b {
            b' ' | b'\t' => operand_due,
            _ => b"+-*/^&|<>=!~([,".contains(&b),
        };
        open.read(b);
        at = if is_quote {
            string_end(text, at, !open.is_empty())
        } else {
            at + 1
        };
    }
    false
}

/// Whether Stata refuses the operator at `at` as soon as it is read: one character with nothing
/// behind it or typed twice (`(x + )`, `x && y`).
fn is_refused_operator(text: &[u8], at: usize) -> bool {
    let at = blanks_end(text, at);
    let next = blanks_end(text, at + 1);
    let third = blanks_end(text, next + 1);
    let is_end = |at: usize| matches!(text.get(at), None | Some(b')' | b']'));
    let Some(operator) = text.get(at) else {
        return false;
    };
    let is_twice = b"+*/^&|<>~".contains(operator)
        && text.get(next) == Some(operator)
        && text.get(third) != Some(operator)
        && !is_end(third);
    b"+-*/^&|<>~!#:".contains(operator) && (is_end(next) || is_twice)
}

/// The length of the expression at the start of `text`, including the blanks behind it
/// (black-box Stata 19.5): after an operand it goes on only with an operator, after an operator
/// with any word (`if y + in` reads a variable `in`). `None`: text is glued to an operand or
/// where one is due, which is an error.
fn expression_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = 0;
    loop {
        at = blanks_end(bytes, at);
        while matches!(bytes.get(at), Some(b'-' | b'+' | b'!' | b'~')) {
            at = blanks_end(bytes, at + 1);
        }
        let mut end = match *bytes.get(at)? {
            b'"' => string_end(bytes, at, false),
            b'`' if bytes.get(at + 1) == Some(&b'"') => string_end(bytes, at, false),
            b'(' => bracket_end(bytes, at)?,
            // `[eq]x`, `[eq]_b[x]`
            b'[' => match bracket_end(bytes, at)? {
                end if end < bytes.len() => word_end(bytes, end),
                end => end,
            },
            b if is_name_byte(b) || b == b'.' => word_end(bytes, at),
            _ => return None,
        };
        // `f(x)`, `x[1]`, `e(b)[1,1]`
        if is_name_byte(bytes[end - 1]) {
            for open in [b'(', b'['] {
                if bytes.get(end) == Some(&open) {
                    end = bracket_end(bytes, end)?;
                }
            }
        }
        at = blanks_end(bytes, end);
        match binary_operator(&bytes[at..]) {
            Some((_, len)) => at += len,
            None => {
                let ends = at > end || matches!(bytes.get(at), None | Some(b'=' | b'{'));
                return ends.then_some(at);
            }
        }
    }
}

/// Check the expression of an `if` qualifier, a weight or `= exp` at the start of `text`, as
/// `syntax` and `mark` do even when no observation is going to use it, and return its length with
/// the blanks behind it (black-box Stata 19.5): r(132) for parentheses that do not match, r(111)
/// and r(133) for unknown names and functions, r(109) for a string or a matrix and r(198) for any
/// other text that is no expression. `is_last`: the command line ends with `text`.
pub(super) fn check_expression(
    session: &StataSession,
    text: &str,
    is_last: bool,
) -> Result<usize, SessionError> {
    let len = expression_len(text);
    let exp = &text[..len.unwrap_or(text.len())];
    check_expression_brackets(exp)?;
    // One observation shows the errors that do not depend on the values. The random-number
    // functions must not advance, and `regexs()` and `sum()` must not see it.
    let captures = session.last_regex_captures();
    let checked = session.without_drawing(|| {
        let value = match len {
            Some(_) if !has_wrong_sign(exp.as_bytes()) => expression_value(session, exp),
            _ => Err(SessionError::syntax("invalid expression")),
        };
        match value {
            Ok(ValueKind::Number) => Ok(exp.len()),
            Ok(kind) => Err(kind.refused_as_number()),
            Err(error) => Err(first_expression_error(session, exp, is_last).unwrap_or(error)),
        }
    });
    session.set_last_regex_captures(captures);
    super::expr_ext::reset_running_sums();
    checked
}

/// [`check_expression`] for a text that must be one expression.
pub(super) fn check_whole_expression(
    session: &StataSession,
    text: &str,
    is_last: bool,
) -> Result<(), SessionError> {
    if check_expression(session, text, is_last)? < text.len() {
        return Err(SessionError::syntax("invalid text after the expression"));
    }
    Ok(())
}

/// r(132) when the quotes of an expression do not match, or when its brackets do not, see
/// [`OpenBrackets`].
fn check_expression_brackets(exp: &str) -> Result<(), SessionError> {
    let mut open = OpenBrackets::default();
    read_brackets(exp, |b| open.read(b))?;
    if open.is_empty() {
        Ok(())
    } else {
        Err(too_few_brackets())
    }
}

/// r(132) when the quotes or the brackets of command arguments do not match. Unlike those of an
/// expression, these brackets must nest: Stata 19.5 refuses `([1)]` (black-box).
pub(super) fn check_brackets(text: &str) -> Result<(), SessionError> {
    let mut open = Vec::new();
    read_brackets(text, |b| {
        match b {
            b'(' => open.push(b')'),
            b'[' => open.push(b']'),
            _ => return open.pop() == Some(b),
        }
        true
    })?;
    if open.is_empty() {
        Ok(())
    } else {
        Err(too_few_brackets())
    }
}

/// Give `read` every bracket of `text` outside of quotes until it refuses one.
fn read_brackets(text: &str, mut read: impl FnMut(u8) -> bool) -> Result<(), SessionError> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = closed_string_end(bytes, i)
                .ok_or_else(|| SessionError::runtime(132, "too few quotes"))?;
            continue;
        }
        if b"()[]".contains(&bytes[i]) && !read(bytes[i]) {
            return Err(SessionError::runtime(132, "too many ')' or ']'"));
        }
        i += 1;
    }
    Ok(())
}

fn too_few_brackets() -> SessionError {
    SessionError::runtime(132, "too few ')' or ']'")
}

/// What an expression, or a part of one, stands for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueKind {
    Number,
    Text,
    /// A whole matrix, which no operator takes.
    Matrix,
}

impl ValueKind {
    fn refused_as_number(self) -> SessionError {
        SessionError::runtime(109, "type mismatch")
    }
}

/// Evaluate an expression in the first observation.
fn expression_value(session: &StataSession, exp: &str) -> Result<ValueKind, SessionError> {
    let ast = parse_expr(&native_expression(session, exp)?)?;
    if let Some(error) = refused_name(session, &ast) {
        return Err(error);
    }
    let row = (session.dataset().n_obs() > 0).then_some(0);
    Ok(match eval_expr(&ast, session, row)?.as_num() {
        Ok(_) => ValueKind::Number,
        Err(_) => ValueKind::Text,
    })
}

/// The error for a name in an expression for which evaluation gives a missing value: a whole matrix
/// `e(name)` or `r(name)`, which only matrix functions take, or `scalar(name)` without a scalar.
fn refused_name(session: &StataSession, expr: &Expr) -> Option<SessionError> {
    match expr {
        Expr::Call { name, args } => match (name.as_str(), args.as_slice()) {
            ("e" | "r", [Expr::Ident(result)]) => {
                super::ado_support::named_matrix(session, &format!("{name}({result})"))
                    .map(|_| ValueKind::Matrix.refused_as_number())
            }
            ("scalar", args) => super::expr::scalar_name_error(session, args),
            (function, _) if MATRIX_SCALAR_FUNCS.contains(&function) => None,
            (_, args) => args.iter().find_map(|arg| refused_name(session, arg)),
        },
        Expr::Unary { expr, .. } => refused_name(session, expr),
        Expr::Binary { left, right, .. } => {
            refused_name(session, left).or_else(|| refused_name(session, right))
        }
        Expr::Subscript { index, .. } => refused_name(session, index),
        _ => None,
    }
}

/// The error that Stata reports for an expression that cannot be evaluated (see
/// [`ExpressionErrors`]).
fn first_expression_error(
    session: &StataSession,
    exp: &str,
    is_last: bool,
) -> Option<SessionError> {
    // An operator at the end of the line is found before anything else.
    let last = exp.trim_ascii_end().bytes().last();
    if is_last && last.is_some_and(|b| b"+-*/^&|<>=!~#:".contains(&b)) {
        return Some(SessionError::syntax("operand missing"));
    }
    let text = super::expr::compact_parenthesized_whitespace(exp);
    // A comma that no bracket has around it ends the expression.
    let text = split_top_commas(&text).swap_remove(0);
    let mut reader = ExpressionErrors {
        session,
        text: &text,
        at: 0,
        in_brackets: false,
    };
    match reader.expression(0) {
        Ok(ValueKind::Number) => None,
        Ok(kind) => Some(kind.refused_as_number()),
        Err(error) if error.rc() == 199 => Some(SessionError::runtime(133, "unknown function")),
        Err(error) => Some(error),
    }
}

/// Reads an expression in the order of Stata, to find the first of its errors.
///
/// Black-box Stata 19.5: each operand is looked up as it is read, from left to right, and an
/// operator is applied as soon as the next one does not bind tighter (`M + nosuch` is r(111),
/// `M + 1 + nosuch` r(509)). The arguments of a function go from right to left, after its name and
/// their number.
struct ExpressionErrors<'a> {
    session: &'a StataSession,
    text: &'a str,
    at: usize,
    in_brackets: bool,
}

impl<'a> ExpressionErrors<'a> {
    /// Read operands and operators that bind at least as tight as `level`.
    fn expression(&mut self, level: u8) -> Result<ValueKind, SessionError> {
        use ValueKind::{Matrix, Number, Text};
        let bytes = self.text.as_bytes();
        let mut left = self.operand()?;
        loop {
            let at = blanks_end(bytes, self.at);
            let Some((binds, len)) = binary_operator(&bytes[at..]) else {
                return Ok(left);
            };
            if binds < level {
                return Ok(left);
            }
            let operator = &bytes[at..at + len];
            if matches!(operator, b"!" | b"~" | b"#" | b":") {
                let rc = call_or_syntax_rc(bytes, at + len);
                return Err(SessionError::runtime(rc, "invalid operator"));
            }
            self.at = at + len;
            let right = self.expression(binds + 1)?;
            left = match (operator[0], left, right) {
                (_, Number, Number) | (b'<' | b'>' | b'=' | b'!' | b'~', Text, Text) => Number,
                (b'+', Text, Text) | (b'*', Text, Number) | (b'*', Number, Text) => Text,
                (b'^', Matrix, _) | (b'^', _, Matrix) => {
                    return Err(Matrix.refused_as_number());
                }
                (_, Matrix, _) | (_, _, Matrix) => return Err(no_matrix_operators()),
                _ => return Err(SessionError::runtime(109, "type mismatch")),
            };
        }
    }

    /// Read the expression between the brackets at `open` and `end - 1`.
    fn inside(&self, open: usize, end: usize) -> Result<ValueKind, SessionError> {
        self.whole(&self.text[open + 1..end - 1])
    }

    fn whole(&self, text: &str) -> Result<ValueKind, SessionError> {
        let mut inner = ExpressionErrors {
            session: self.session,
            text,
            at: 0,
            in_brackets: true,
        };
        let kind = inner.expression(0)?;
        match kind {
            _ if text[inner.at..].trim_ascii().is_empty() => Ok(kind),
            ValueKind::Text => Err(kind.refused_as_number()),
            _ => Err(SessionError::syntax("invalid expression")),
        }
    }

    /// The character at `at` when no expression goes on with it: a single `=`, `{` or `,`.
    fn stray(&self, at: usize) -> Option<u8> {
        let bytes = self.text.as_bytes();
        let at = blanks_end(bytes, at);
        let stray = *bytes.get(at)?;
        let is_stray = b"{,".contains(&stray) || is_single_equal(&bytes[at..]);
        is_stray.then_some(stray)
    }

    /// The error `rc` when another operand starts at `at`, right after one.
    fn refuse_glued(&self, at: usize, rc: i32) -> Result<(), SessionError> {
        let bytes = self.text.as_bytes();
        let is_operand = |b: &u8| is_name_byte(*b) || b".([\"`".contains(b);
        let next = &bytes[blanks_end(bytes, at)..];
        let is_unary = next.first().is_some_and(|b| b"!~#:".contains(b))
            && binary_operator(next).is_some_and(|(_, len)| len == 1);
        if bytes.get(at).is_some_and(is_operand)
            || is_unary
            || is_refused_operator(bytes, at)
            || self.stray(at).is_some()
        {
            return Err(SessionError::runtime(rc, "operator missing"));
        }
        Ok(())
    }

    fn value(&self, text: &str) -> Result<ValueKind, SessionError> {
        if self.is_matrix(text) {
            return Ok(ValueKind::Matrix);
        }
        expression_value(self.session, text)
    }

    /// Whether `name`, `e(name)` or `r(name)` is a matrix. A variable or a scalar hides one.
    fn is_matrix(&self, name: &str) -> bool {
        self.session.scalar(name).is_none()
            && !self.is_variable(name)
            && super::ado_support::named_matrix(self.session, name).is_some()
    }

    fn is_variable(&self, name: &str) -> bool {
        crate::estimation::postest::resolve_dataset_var_is_string(self.session, name).is_some()
    }

    /// Where the bracket at `open` ends. The brackets match, see [`check_expression_brackets`].
    fn end_of(&self, open: usize) -> Result<usize, SessionError> {
        let bytes = self.text.as_bytes();
        bracket_end(bytes, open).ok_or_else(|| {
            // Brackets that cross each other: `([x)]` is r(133), `[(x])` r(303).
            let rc = if bytes[open] == b'[' { 133 } else { 303 };
            SessionError::runtime(rc, "unmatched bracket")
        })
    }

    fn operand(&mut self) -> Result<ValueKind, SessionError> {
        let bytes = self.text.as_bytes();
        let start = blanks_end(bytes, self.at);
        match bytes.get(start) {
            Some(b'-' | b'+' | b'!' | b'~') => {
                check_sign(bytes, start)?;
                self.at = start + 1;
                match self.expression(POWER)? {
                    ValueKind::Number => Ok(ValueKind::Number),
                    ValueKind::Matrix if b"-+".contains(&bytes[start]) => {
                        Err(no_matrix_operators())
                    }
                    kind => Err(kind.refused_as_number()),
                }
            }
            Some(b'"' | b'`') => {
                self.at = string_end(bytes, start, self.in_brackets);
                // `"one":label` is a number.
                let is_label = bytes.get(self.at) == Some(&b':');
                let operator = bytes.get(blanks_end(bytes, self.at));
                let is_logical = operator.is_some_and(|b| b"&|".contains(b));
                if is_label || !is_logical && is_refused_operator(bytes, self.at) {
                    return Err(ValueKind::Text.refused_as_number());
                }
                Ok(ValueKind::Text)
            }
            Some(b'(') => {
                self.at = self.end_of(start)?;
                self.refuse_glued(self.at, 133)?;
                self.inside(start, self.at)
            }
            Some(b'[') => self.bracket(start),
            // `/x` is a name that nothing has.
            Some(b'/') => match bytes.get(blanks_end(bytes, start + 1)) {
                Some(b'(') => Err(SessionError::runtime(133, "unknown function /()")),
                Some(&b) if is_name_byte(b) => Err(not_found("/")),
                _ => Err(SessionError::syntax("operand missing")),
            },
            Some(&b) if is_name_byte(b) || b == b'.' => self.word(start),
            Some(b'{' | b'}') => Err(SessionError::syntax("invalid expression")),
            _ => {
                let rc = call_or_syntax_rc(bytes, start + 1);
                Err(SessionError::runtime(rc, "invalid expression"))
            }
        }
    }

    /// Read `[eq]x`, `[eq]_b[x]`, or `[exp]`, which is the same as `(exp)`.
    fn bracket(&mut self, start: usize) -> Result<ValueKind, SessionError> {
        let bytes = self.text.as_bytes();
        let close = self.end_of(start)?;
        if self.refuse_glued(close, 303).is_ok() {
            self.at = close;
            return self.inside(start, close);
        }
        let eq = &self.text[start..close];
        let suffix = |b: &u8| is_name_byte(*b) || b".#@".contains(b);
        let name_len = bytes[close..].iter().take_while(|b| suffix(b)).count();
        let mut end = close + name_len;
        let name = &self.text[close..end];
        let mut needs_coefficient = false;
        let is_short = !matches!(name, "_b" | "_se" | "_coef");
        let reference = if !is_short {
            if bytes.get(end) == Some(&b'[') {
                end = self.end_of(end)?;
                self.text[start..end].to_string()
            } else {
                needs_coefficient = true;
                format!("{eq}_b[_cons]")
            }
        } else {
            format!("{eq}_b[{name}]")
        };
        let kind = match self.value(&reference) {
            Err(error) if error.rc() == 303 => return Err(error),
            _ if needs_coefficient => {
                return Err(SessionError::syntax("no coefficient after the equation"));
            }
            kind => kind,
        };
        self.refuse_glued(end, if is_short { 111 } else { 198 })?;
        self.at = end;
        kind
    }

    /// Read a name or a number, with the arguments or the subscripts behind it.
    fn word(&mut self, start: usize) -> Result<ValueKind, SessionError> {
        let bytes = self.text.as_bytes();
        let end = word_end(bytes, start);
        let word = &self.text[start..end];
        let is_number = !is_name_start(bytes[start]);
        // Whether a matrix has the name, whatever else has it.
        let names_matrix =
            |name: &str| super::ado_support::named_matrix(self.session, name).is_some();
        if is_refused_operator(bytes, end) {
            return Err(SessionError::syntax("invalid operator"));
        }
        if self.stray(end).is_some() {
            let rc = call_or_syntax_rc(bytes, blanks_end(bytes, end) + 1);
            return Err(SessionError::runtime(rc, "invalid operator"));
        }
        match bytes.get(end) {
            Some(b'(') => {
                let is_result = matches!(word, "e" | "r" | "s" | "return");
                self.at = self.end_of(end)?;
                let name = &self.text[start..self.at];
                if is_result && bytes.get(self.at) == Some(&b'[') {
                    let open = self.at;
                    self.at = self.end_of(open)?;
                    self.refuse_glued(self.at, 198)?;
                    if self.text[open + 1..self.at - 1].is_empty() {
                        return match self.is_matrix(name) {
                            true => Ok(ValueKind::Matrix),
                            false => Err(SessionError::syntax("no matrix")),
                        };
                    }
                    return self.value(&self.text[start..self.at]);
                }
                let is_matrix_function = MATRIX_SCALAR_FUNCS.contains(&word);
                let has_comma = self.stray(self.at) == Some(b',');
                let is_syntax_error = is_result || is_matrix_function && has_comma;
                self.refuse_glued(self.at, if is_syntax_error { 198 } else { 133 })?;
                if is_number {
                    return Err(SessionError::runtime(133, "unknown function"));
                }
                let inner = &self.text[end + 1..self.at - 1];
                if matches!(word, "scalar" | "matrix")
                    && self.session.scalar(inner).is_none()
                    && names_matrix(inner)
                {
                    return Ok(ValueKind::Matrix);
                }
                self.value(name)
                    .map_err(|error| self.call_error(word, end, error))
            }
            Some(b'[') if is_number || matches!(word, "_n" | "_N" | "_pi" | "_rc") => {
                Err(SessionError::syntax("a number has no subscript"))
            }
            Some(b'[') => {
                self.at = self.end_of(end)?;
                let reference = &self.text[start..self.at];
                if matches!(word, "_b" | "_se" | "_coef") {
                    let is_subscript = bytes.get(self.at) == Some(&b'[');
                    self.refuse_glued(self.at, if is_subscript { 111 } else { 198 })?;
                    return self.value(reference);
                }
                let inner = &self.text[end + 1..self.at - 1];
                let has_observations = self.is_variable(word)
                    && !inner.is_empty()
                    && split_top_commas(inner).len() == 1;
                let has_comma = self.stray(self.at) == Some(b',');
                let glued = match (has_observations, has_comma) {
                    (true, false) => 303,
                    (false, true) if self.is_matrix(word) => 198,
                    _ => 111,
                };
                self.refuse_glued(self.at, glued)?;
                if inner.is_empty() {
                    let matrix = names_matrix(word).then_some(ValueKind::Matrix);
                    return matrix.ok_or_else(|| not_found(word));
                }
                if !self.is_variable(word) && split_top_commas(inner).len() == 1 {
                    return Err(not_found(word));
                }
                if has_observations {
                    match self.whole(inner)? {
                        ValueKind::Number => {}
                        kind => return Err(kind.refused_as_number()),
                    }
                }
                self.value(reference)
            }
            Some(b) if !b.is_ascii_whitespace() && !b"+-*/^&|<>!~#:)],{".contains(b) => {
                let is_equality = *b == b'=' && bytes.get(end + 1) == Some(b);
                if !is_equality {
                    return Err(SessionError::syntax("operator missing"));
                }
                self.at = end;
                self.value(word)
            }
            _ => {
                self.at = end;
                self.value(word)
            }
        }
    }

    /// The first error of the call of `function` with the arguments in the brackets at `open`,
    /// which cannot be evaluated because of `error`.
    fn call_error(&self, function: &str, open: usize, error: SessionError) -> SessionError {
        if MATRIX_SCALAR_FUNCS.contains(&function) || matches!(function, "scalar" | "matrix") {
            return error;
        }
        let inner = &self.text[open + 1..self.at - 1];
        let args = match inner {
            "" => Vec::new(),
            inner => split_top_commas(inner),
        };
        // The name and the number of arguments are wrong whatever the arguments are.
        let refused = |arg: &str, rc: i32| {
            let args = vec![arg; args.len()].join(",");
            let value = expression_value(self.session, &format!("{function}({args})"));
            value.is_err_and(|error| error.rc() == rc)
        };
        if refused(".", 199) || refused(".", 133) {
            return SessionError::runtime(133, format!("unknown function {function}()"));
        }
        if refused(".", 198) && refused("\"\"", 198) {
            return SessionError::syntax("invalid number of arguments");
        }
        if args.iter().any(|arg| arg.trim().is_empty()) {
            return error;
        }
        let kinds = args.iter().rev().map(|arg| self.whole(arg));
        match kinds.collect::<Result<Vec<_>, _>>() {
            Ok(kinds) if kinds.contains(&ValueKind::Matrix) => {
                ValueKind::Matrix.refused_as_number()
            }
            Ok(_) => error,
            Err(error) => error,
        }
    }
}

fn not_found(name: &str) -> SessionError {
    SessionError::runtime(111, format!("{name} not found"))
}

/// The error for an operator with a whole matrix.
fn no_matrix_operators() -> SessionError {
    SessionError::runtime(
        509,
        "matrix operators that return matrices not allowed here",
    )
}

/// The keyword at the start of `text`, which a name does not continue: `if(x)` and `in-3/l` have
/// one, `if1` and `using.dta` are names.
fn qualifier_keyword(text: &str) -> Option<&'static str> {
    let mut keywords = ["if", "in", "using"].into_iter();
    keywords.find(|keyword| starts_with_word(text, keyword))
}

/// Whether the word at the start of `text` is `word`.
fn starts_with_word(text: &str, word: &str) -> bool {
    let after = text.strip_prefix(word).map(|after| after.bytes().next());
    after.is_some_and(|b| b.is_none_or(|b| !is_name_byte(b) && b != b'.'))
}

/// Whether `word` ends a variable list wherever it stands, also in brackets (black-box Stata
/// 19.5).
fn ends_list(word: &str) -> bool {
    ["if", "in", "using", "with"].contains(&word)
}

/// The keyword at the start of `text` when a character of a name pattern follows it (`in*2`).
fn pattern_keyword(text: &str) -> Option<&'static str> {
    qualifier_keyword(text).filter(|word| text[word.len()..].starts_with(['*', '?', '~']))
}

fn is_single_equal(text: &[u8]) -> bool {
    text.first() == Some(&b'=') && text.get(1) != Some(&b'=')
}

impl Qualifiers {
    /// Read the qualifiers in `text`, each of which Stata 19.5 checks before it goes on to the
    /// next one: whether `spec` declares it, whether it is typed twice, and its contents.
    ///
    /// An empty `[]`, as in `` [`weight'`exp'] `` without a weight, is no qualifier. Where weights
    /// are declared `= exp` is not allowed, which shows once both are typed, or at the end (see
    /// [`bind_syntax`]).
    fn read(
        &mut self,
        session: &StataSession,
        spec: &SyntaxSpec,
        text: &str,
    ) -> Result<(), SessionError> {
        let not_allowed = |what| SessionError::runtime(101, format!("{what} not allowed"));
        let twice = |what| SessionError::syntax(format!("{what} specified more than once"));
        let mut rest = text.trim_ascii_start();
        while !rest.is_empty() {
            let bytes = rest.as_bytes();
            if bytes[0] == b'[' {
                rest = rest[self.read_weight(session, spec, rest)?..].trim_ascii_start();
                continue;
            }
            let len = if bytes[0] == b'=' {
                if spec.exp_spec.is_none() && spec.weights.is_none() {
                    return Err(not_allowed("=exp"));
                }
                if self.exp.is_some() {
                    return Err(twice("=exp"));
                }
                if self.weight.is_some() {
                    return Err(SessionError::syntax("=exp not allowed"));
                }
                // `==` starts an expression too.
                let exp = rest[1..].strip_prefix('=').unwrap_or(&rest[1..]);
                let exp = exp.trim_ascii_start();
                let len = check_expression(session, exp, self.is_last)?;
                self.exp = Some(exp[..len].to_string());
                rest.len() - exp.len() + len
            } else {
                match qualifier_keyword(rest) {
                    Some("if") => {
                        if spec.if_spec.is_none() {
                            return Err(not_allowed("if"));
                        }
                        if self.if_exp.is_some() {
                            return Err(twice("if"));
                        }
                        let exp = rest[2..].trim_ascii_start();
                        let len = check_expression(session, exp, self.is_last)?;
                        self.if_exp = Some(exp[..len].to_string());
                        rest.len() - exp.len() + len
                    }
                    Some("in") => {
                        if spec.in_spec.is_none() {
                            return Err(not_allowed("in"));
                        }
                        if self.in_range.is_some() {
                            return Err(twice("in"));
                        }
                        let len = 2 + range_len(&rest[2..]);
                        self.in_range = Some(typed_range(session, &rest[2..len])?);
                        len
                    }
                    Some(_) => {
                        if spec.using_spec.is_none() {
                            return Err(not_allowed("using"));
                        }
                        if self.using_file.is_some() {
                            return Err(twice("using"));
                        }
                        let (file, len) = file_name(&rest[5..])?;
                        self.using_file = Some(file.to_string());
                        if file.is_empty() {
                            return Err(self.left_over(spec));
                        }
                        5 + len
                    }
                    None => return Err(self.left_over(spec)),
                }
            };
            rest = rest[len..].trim_ascii_start();
        }
        Ok(())
    }

    /// Read the brackets at the start of `text` and return their length.
    fn read_weight(
        &mut self,
        session: &StataSession,
        spec: &SyntaxSpec,
        text: &str,
    ) -> Result<usize, SessionError> {
        let end = bracket_end(text.as_bytes(), 0);
        let inner = &text[1..end.map_or(text.len(), |end| end - 1)];
        if let Some(end) = end
            && inner.trim_ascii().is_empty()
        {
            return Ok(end);
        }
        let Some(kinds) = &spec.weights else {
            return Err(SessionError::runtime(101, "weights not allowed"));
        };
        if self.weight.is_some() {
            return Err(SessionError::syntax("weight specified more than once"));
        }
        if self.exp.is_some() {
            return Err(SessionError::syntax("=exp not allowed"));
        }
        let invalid = || SessionError::syntax("invalid weight specification");
        let clause = weight_clause(inner).ok_or_else(invalid)?;
        if clause.kind != "weight" && !kinds.contains(&clause.kind) {
            let message = format!("{}s not allowed", clause.kind);
            return Err(SessionError::runtime(101, message));
        }
        check_whole_expression(session, &clause.exp, false)?;
        self.weight = Some(clause);
        end.ok_or_else(invalid)
    }

    /// The error for text that starts no qualifier. Black-box Stata 19.5 reads no further, so a
    /// required part that is not typed yet is missing, except `if`.
    fn left_over(&self, spec: &SyntaxSpec) -> SessionError {
        match self.missing(spec) {
            Some(name) if name != "if" => SessionError::runtime(100, format!("{name} required")),
            _ => SessionError::syntax("invalid syntax"),
        }
    }

    /// A part that `spec` requires and that is not typed; `if` comes last.
    fn missing(&self, spec: &SyntaxSpec) -> Option<&'static str> {
        [
            ("in", &spec.in_spec, self.in_range.is_some()),
            ("using", &spec.using_spec, self.using_file.is_some()),
            ("=exp", &spec.exp_spec, self.exp.is_some()),
            ("if", &spec.if_spec, self.if_exp.is_some()),
        ]
        .into_iter()
        .find(|(_, part, is_typed)| matches!(part, Some((false, _))) && !is_typed)
        .map(|(name, ..)| name)
    }
}

/// The length of the range that follows `in`: one or two bounds with a `/` between them.
fn range_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let bound_end = |at: usize| {
        let is_bound = |b: &&u8| !b.is_ascii_whitespace() && !b"/[=".contains(b);
        at + bytes[at..].iter().take_while(is_bound).count()
    };
    let start = blanks_end(bytes, 0);
    let first = bound_end(start);
    let slash = blanks_end(bytes, first);
    if bytes.get(slash) == Some(&b'/') {
        bound_end(blanks_end(bytes, slash + 1))
    } else {
        first
    }
}

/// The range `a/b` in observation numbers of an `in`: `1/60` for `in f/l`, `5/5` for `in 5`.
fn typed_range(session: &StataSession, range: &str) -> Result<String, SessionError> {
    if !range.is_ascii() {
        return Err(SessionError::syntax("invalid observation number"));
    }
    let rows = crate::commands::parse_in_range(range)?.resolve(session.dataset().n_obs())?;
    Ok(format!("{}/{}", rows.start() + 1, rows.end() + 1))
}

/// The file name after `using`, without its quotes, and the length of what holds it.
///
/// Black-box Stata 19.5: it is a quoted string, whose last quote may be missing, or runs to the
/// next blank or special character, whatever words and brackets are in it (`using if-1.dta`,
/// `using data[1].dta`).
fn file_name(text: &str) -> Result<(&str, usize), SessionError> {
    let rest = text.trim_ascii_start();
    let quotes = [("`\"", "\"'"), ("\"", "\"")];
    let quote = quotes.into_iter().find(|(open, _)| rest.starts_with(open));
    let (file, len) = if let Some((open, close)) = quote {
        let end = quoted_end(rest.as_bytes(), 0);
        let name = &rest[open.len()..end];
        let name = name.strip_suffix(close).unwrap_or(name);
        if name.is_empty() {
            return Err(SessionError::syntax("invalid file specification"));
        }
        (name, end)
    } else {
        let end = rest.find(ends_file_name).unwrap_or(rest.len());
        if rest.is_empty() {
            return Err(SessionError::syntax("file name required after using"));
        }
        (&rest[..end], end)
    };
    Ok((file, text.len() - rest.len() + len))
}

/// Whether a file name without quotes ends before `c`.
fn ends_file_name(c: char) -> bool {
    c.is_ascii_whitespace() || "()<>{}|;'\",=".contains(c)
}

/// Where the main element of a command line ends and its qualifiers start, and the keyword at their
/// start if it is refused.
///
/// Black-box Stata 19.5: it goes up to `if`, `in`, `using`, a single `=` or `[`, whether `spec`
/// declares them or not.
///
/// - In a variable list `if*`, `in?` and `using~x` are name patterns. Elsewhere, unless new
///   variables are named, they end the element, and are not allowed.
/// - `anything` has brackets of its own (`y[1]`, `[eq]x`, `[]`), and only `[weight=exp]` is a
///   weight. With `equalok` a `=`, and with `everything` the words, belong to it.
/// - A list of names takes no brackets.
fn main_element_end(text: &str, spec: &SyntaxSpec) -> (usize, Option<&'static str>) {
    let rules = spec.main.as_ref().map(|main| &main.rules);
    let everything = rules.is_some_and(|rules| rules.everything);
    let equalok = rules.is_some_and(|rules| rules.equalok);
    let kind = spec
        .main
        .as_ref()
        .map_or(MainKind::Varlist, |main| main.kind);
    let has_patterns = kind == MainKind::Varlist;
    // `w*if` is one word of a variable list.
    let is_word_end = |b: u8| match kind {
        MainKind::Anything => !is_name_byte(b) && b != b'.',
        _ => b" \t\n\r)]\"'".contains(&b),
    };
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i = quoted_end(bytes, i);
                continue;
            }
            b'`' if bytes.get(i + 1) == Some(&b'"') => {
                i = quoted_end(bytes, i);
                continue;
            }
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'[' if depth == 0 => match kind {
                MainKind::Namelist => {}
                MainKind::Anything => {
                    let end = bracket_end(bytes, i);
                    let inner = &text[i + 1..end.map_or(text.len(), |end| end - 1)];
                    if weight_clause(inner).is_some() {
                        return (i, None);
                    }
                    i = end.unwrap_or(text.len());
                    continue;
                }
                _ => return (i, None),
            },
            // `x~==1` has the operator `~=`. In a variable list `~` belongs to the word before.
            b @ (b'=' | b'!' | b'~' | b'<' | b'>')
                if bytes.get(i + 1) == Some(&b'=') && (b != b'~' || !has_patterns) =>
            {
                i += 1;
            }
            b'=' if depth == 0 && !equalok => return (i, None),
            _ if depth == 0 && !everything && (i == 0 || is_word_end(bytes[i - 1])) => {
                if qualifier_keyword(&text[i..]).is_some() {
                    match (pattern_keyword(&text[i..]), kind) {
                        (Some(_), MainKind::Varlist) => {}
                        (Some(_), MainKind::NewVarlist) => return (i, None),
                        (refused, _) => return (i, refused),
                    }
                }
                // No part of a command line starts with `with`, which ends a list all the same.
                let is_with = kind != MainKind::Anything && starts_with_word(&text[i..], "with");
                if is_with && !text[i + 4..].starts_with(['*', '?', '~']) {
                    return (i, None);
                }
            }
            _ => {}
        }
        i += 1;
    }
    (bytes.len(), None)
}

/// The parts of a command line between its commas (black-box Stata 19.5): the main element with
/// its qualifiers, options, more qualifiers, more options, and so on. Square brackets hide a comma
/// only outside options and, where `takes_file` allows them, file names (`using a[1, replace`).
fn command_segments(input: &str, takes_file: bool) -> Vec<&str> {
    let bytes = input.as_bytes();
    let mut segments = Vec::new();
    let (mut parens, mut brackets) = (0usize, 0usize);
    let (mut start, mut i) = (0, 0);
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i = quoted_end(bytes, i);
                continue;
            }
            b'`' if bytes.get(i + 1) == Some(&b'"') => {
                i = quoted_end(bytes, i);
                continue;
            }
            b'(' => parens += 1,
            b')' => parens = parens.saturating_sub(1),
            b'[' if segments.len() % 2 == 0
                && !(takes_file && ends_with_file_name(&input[start..i])) =>
            {
                brackets += 1;
            }
            b']' => brackets = brackets.saturating_sub(1),
            b',' if parens == 0 && brackets == 0 => {
                segments.push(&input[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    segments.push(&input[start..]);
    segments
}

/// Whether `text` ends with a file name without quotes, or with the blank before one.
fn ends_with_file_name(text: &str) -> bool {
    let before = text.trim_end_matches(|c| !ends_file_name(c));
    let keyword = before.trim_ascii_end().strip_suffix("using");
    let is_inside_word = |b: u8| b == b'.' || is_name_byte(b);
    keyword.is_some_and(|head| !head.bytes().last().is_some_and(is_inside_word))
}

/// Execute classic Stata `parse "string" [, parse("chars")]`.
///
/// - With `, parse("chars")`: behaves like `tokenize "string", parse("chars")`.
/// - Without `, parse(...)`: builds a `syntax` specification from caller locals
///   `varlist`, `exp`, `weight`, `if`, `in`, `using`, `options`, runs `syntax` against the
///   unquoted string argument, and assigns the parsed locals.
pub fn exec_parse_legacy(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(rest);
    if !opts_raw.trim().is_empty() {
        // Check if `, parse(...)` is present -> delegate to `tokenize`.
        let opts = crate::commands::parse_options(opts_raw)?;
        let is_tok = opts.iter().all(|o| {
            let l = o.name.to_ascii_lowercase();
            !l.is_empty() && "parse".starts_with(&l)
        });
        if is_tok {
            return exec_tokenize(session, rest);
        }
        return Err(SessionError::syntax(format!(
            "option {} not allowed on parse",
            opts[0].name
        )));
    }
    let trimmed = main.trim();
    let arg_str = strip_enclosing_quotes(trimmed).to_string();

    let mut spec_parts: Vec<String> = Vec::new();
    let get_loc = |k: &str| -> Option<String> {
        session
            .local_macro(k)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    if let Some(vl) = get_loc("varlist") {
        let lower = vl.to_ascii_lowercase();
        let is_opt = lower
            .split_whitespace()
            .any(|w| w == "opt" || w == "optional");
        let is_new = lower.split_whitespace().any(|w| w == "new");
        let mut mods = Vec::new();
        for tok in vl.split_whitespace() {
            let tl = tok.to_ascii_lowercase();
            if matches!(
                tl.as_str(),
                "req" | "required" | "opt" | "optional" | "ex" | "existing" | "new"
            ) {
                continue;
            }
            if tl == "none" {
                continue;
            }
            if let Some(inner) = tok.strip_prefix("min(").and_then(|s| s.strip_suffix(')')) {
                mods.push(format!("min={inner}"));
            } else if let Some(inner) = tok.strip_prefix("max(").and_then(|s| s.strip_suffix(')')) {
                mods.push(format!("max={inner}"));
            } else if matches!(tl.as_str(), "numeric" | "string" | "ts" | "fv") {
                mods.push(tok.to_string());
            }
        }
        let kind = if is_new { "newvarlist" } else { "varlist" };
        let body = if mods.is_empty() {
            kind.to_string()
        } else {
            format!("{kind}({})", mods.join(" "))
        };
        if is_opt {
            spec_parts.push(format!("[{body}]"));
        } else {
            spec_parts.push(body);
        }
    }
    if let Some(wt) = get_loc("weight") {
        let wt_clean = wt.trim().to_string();
        spec_parts.push(format!("[{wt_clean}]"));
    }
    if let Some(ex) = get_loc("exp") {
        let is_opt = ex
            .to_ascii_lowercase()
            .split_whitespace()
            .any(|w| w == "opt" || w == "optional");
        if is_opt {
            spec_parts.push("[=exp]".to_string());
        } else {
            spec_parts.push("=exp".to_string());
        }
    }
    if let Some(if_loc) = get_loc("if") {
        let is_opt = if_loc
            .to_ascii_lowercase()
            .split_whitespace()
            .any(|w| w == "opt" || w == "optional");
        if is_opt {
            spec_parts.push("[if]".to_string());
        } else {
            spec_parts.push("if".to_string());
        }
    }
    if let Some(in_loc) = get_loc("in") {
        let is_opt = in_loc
            .to_ascii_lowercase()
            .split_whitespace()
            .any(|w| w == "opt" || w == "optional");
        if is_opt {
            spec_parts.push("[in]".to_string());
        } else {
            spec_parts.push("in".to_string());
        }
    }
    if let Some(us) = get_loc("using") {
        let is_opt = us
            .to_ascii_lowercase()
            .split_whitespace()
            .any(|w| w == "opt" || w == "optional");
        if is_opt {
            spec_parts.push("[using]".to_string());
        } else {
            spec_parts.push("using".to_string());
        }
    }
    if let Some(opts) = get_loc("options") {
        spec_parts.push(format!("[, {opts}]"));
    }
    let syntax_str = spec_parts.join(" ");
    let saved_0 = session.local_macro("0").map(str::to_string);
    session.set_local_macro("0", arg_str);
    let res = exec_syntax(session, &syntax_str);
    match saved_0 {
        Some(prev) => session.set_local_macro("0", prev),
        None => session.remove_local_macro("0"),
    }
    res
}

/// Command words, in order, that `dispatch_command` and the prefixes before it handle by name. The
/// other native commands answer to the predicates in [`runs_natively`].
#[rustfmt::skip]
const NATIVE_WORDS: &[&str] = &[
    "_crcslbl", "_parsewt", "_pred_se", "_predict", "_qreg", "_regress", "_robust", "_ts", "ac", "ado", "adopath",
    "adoupdate", "alpha", "ameans", "an", "ano", "anov", "ap", "app", "appe", "appen",
    "areg", "args", "as", "ass", "asse", "asser", "assert", "avar", "avplot",
    "avplots", "binscatter", "bitest", "bitesti", "bootstrap", "break", "bs", "bsample", "bstrap",
    "by", "bys", "byso", "bysor", "bysort", "c_local", "cap", "capt", "captu", "captur", "capture",
    "cd", "char", "ci", "clear", "cnsreg", "coefplot", "compress", "condivreg", "conf", "confi", "confir",
    "confirm", "connected", "continue", "corrgram", "cou", "coun", "count", "cwf", "d", "de", "des",
    "desc", "descr", "descri", "describ", "describe", "dfbeta", "dfgls", "dfuller", "di", "dis",
    "discard",
    "disp", "displ", "displa", "display", "do", "dprobit", "drop", "e", "eivreg", "else", "erase", "eret",
    "eretu", "eretur", "ereturn", "err", "erro", "error", "esize", "esizei", "est", "estadd",
    "estat", "esti", "estim", "estima", "estimat", "estimate", "estimates", "estout", "estpost",
    "eststo", "esttab", "ex", "exi", "exit", "exp", "expo", "expor", "export", "fac", "fact",
    "facto", "factor", "file", "fit", "for", "form", "forma", "format", "frame", "frames", "frget",
    "frlink", "frmttable", "fvset", "g", "ge", "gen", "gene", "gener", "genera", "generat",
    "generate", "getmata", "gettoken", "gl", "glm", "glo", "glob", "globa", "global", "gmeans",
    "gr", "gr_current", "gr_edit", "gr_setscheme", "gra", "grap", "graph", "grc1leg", "hausman",
    "hettest", "hist", "histo", "histog", "histogr", "histogra", "histogram", "hmeans", "if", "iis",
    "imp", "impo", "impor", "import", "include", "ineqdeco", "inf", "infi", "infil", "infile", "infix",
    "inp", "inpu", "input", "ivreg", "ivreg2", "ivreghdfe", "ivregress", "jackknife", "jknife",
    "kdensity", "keep", "kwallis", "l", "levels", "levelsof", "li", "lincom", "line", "linktest", "lis", "list", "loc",
    "loca", "local", "log", "logi", "logistic", "logit", "lowess", "lpoly", "lroc", "lrtest", "m",
    "ma", "mac", "macr", "macro", "margins", "marginsplot", "mark", "markout", "marksample", "mat",
    "mata", "matlist", "matr", "matri", "matrix", "mean", "means", "median", "mfx", "mi", "mkdir", "ml",
    "mleval", "mlmatbysum", "mlmatsum", "mlog", "mlogi", "mlogit", "mlsum", "mlvecsum", "net",
    "newey", "nlcom", "noi", "nois", "noisi", "noisil", "noisily", "novarabbrev", "numlist", "olo",
    "olog", "ologi", "ologit", "oneway", "opr", "opro", "oprob", "oprobi", "oprobit", "order",
    "outreg", "outreg2", "ovtest", "pac", "parse", "pca", "pcorr", "permute", "pl", "plo", "plot",
    "poisson",
    "power", "pperron", "ppmlhdfe", "pr", "prais", "pred", "predi", "predic", "predict",
    "predictnl", "preserve", "pro", "prob", "probi", "probit", "prog", "progr", "progra", "program",
    "prop", "propo", "propor", "proport", "proporti", "proportio", "proportion", "prtest",
    "prtesti", "putexcel", "putmata", "pwcompare", "pwd", "pwf", "qby", "qbys", "qreg", "qui", "quie", "quiet", "quietl",
    "quietly", "ranksum", "rcof", "rdbwselect", "rdplot", "rdrobust", "recast", "reg", "reghdfe",
    "regr", "regre", "regres", "regress", "ren", "rena", "renam", "rename", "replace", "restore",
    "ret", "retu", "retur", "return", "rm", "rolling", "rot", "rota", "rotat", "rotate", "rreg",
    "ru", "run", "sa", "sav", "save", "sc", "sca", "scal", "scala", "scalar", "scatter",
    "screeplot", "sdtest", "sdtesti", "sep", "sepa", "separ", "separa", "separat", "separate",
    "serrbar", "set", "sh", "she", "shel", "shell", "shp2dta", "signtest", "simul", "simulate", "so", "sor", "sort",
    "spearman", "spmap", "spshape2dta", "sret", "sretu", "sretur", "sreturn", "ssc", "stack",
    "statsby", "stcox", "stcurve", "stdes", "stdescribe", "stepwise", "stphtest", "streg", "sts",
    "stset", "stsum", "su", "suest", "sum", "summ", "summa", "summar", "summari", "summariz", "summarize",
    "svy", "svyset", "sw", "swilk", "syntax", "sysdir", "te", "tebalance", "teffects", "tempfile",
    "tempname", "tempvar", "tes", "test", "testparm", "timer", "tis", "token", "tokeni", "tokeniz",
    "tokenize", "total", "tset", "tsline", "tsreport", "tsrline", "tsset", "tssmooth", "ttest", "ttesti",
    "tw", "two",
    "twow", "twowa", "twoway", "type", "u", "us", "use", "var", "varabbrev", "vargranger", "varsoc",
    "vce", "vecrank", "vers", "versi", "versio", "version", "vif", "which", "wntestq", "xi", "xsh", "xshe",
    "xshel", "xshell", "xtdes", "xtdesc", "xtdescr", "xtdescri", "xtdescrib", "xtdescribe",
    "xtivreg2", "xtline", "xtpois", "xtreg", "xtset", "xtsum", "xttest0", "xtunitroot",
];

/// Native commands that the dispatcher knows only in lowercase. It also takes the others with
/// capitals when there is no such program in memory.
#[rustfmt::skip]
const LOWERCASE_ONLY: &[&str] = &[
    "_diparm", "_matrix_table", "_rmdcoll", "_vce_parse", "_xt", "ac", "an", "ano", "anov", "ap", "app",
    "appe", "appen", "break", "cc", "cci",
    "checkestimationsample", "cii", "cs", "csi", "e", "eststo", "ex", "exi", "exit", "fit",
    "foreach", "forv", "forva", "forval", "forvalu", "forvalue", "forvalues", "getmata", "if",
    "jackknife", "jknife", "kap", "kappa", "logi", "m", "mata", "mlog", "mlogi", "olo", "olog", "ologi", "opr", "opro", "oprob", "oprobi",
    "pac", "power", "pr", "pro", "prog", "progr", "progra", "program", "q", "qby", "qbys", "qu", "que", "quer",
    "query", "range", "roccomp", "roctab", "signestimationsample", "snapspan", "stsum", "te", "tes",
    "twoway__histogram_gen", "vers", "versi", "versio", "version", "wh", "whi", "whil", "while", "xtpois",
];

/// Whether an arm of the dispatcher runs `command` with native code. An `.ado` file of the same
/// name is then never loaded.
pub(crate) fn runs_natively(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    let word = lower.as_str();
    if word != command && LOWERCASE_ONLY.contains(&word) {
        return false;
    }
    NATIVE_WORDS.binary_search(&word).is_ok()
        || super::is_native_community_command(word)
        || super::control_flow::is_block_only_command(word)
        || crate::estimation::heavy_dispatch::is_heavy_command(word)
        || crate::commands::data_glue::is_data_glue_command(word)
        || crate::commands::vars_egen::is_vars_command(word)
        || crate::commands::stats::is_stats_command(word)
        || crate::commands::wrangle::is_wrangle_command(word)
        || crate::commands::constraints::handles(word)
        || crate::estimation::fvcmd::handles(word)
        || crate::dataset::ts_ops::is_ts_command(word)
        || super::ado_spine::handles(word)
        || super::ado_support::handles(word)
}

/// Whether `command` is a community command that Rustata also has natively. The session's
/// [`crate::session::CommunityDispatchPolicy`] decides which one runs.
fn follows_dispatch_policy(command: &str) -> bool {
    super::is_native_community_command(command) || command == "ranktest"
}

/// Whether the dispatcher runs `command` as a program: one in memory, or one that it is going to
/// load from an `.ado` file. This repeats the decisions of `dispatch_command` and, for a community
/// command, of `resolve_community_dispatch` without loading anything;
/// `programs_are_told_from_native_commands` compares the two.
pub(crate) fn runs_as_program(session: &StataSession, command: &str) -> bool {
    use crate::session::CommunityDispatchPolicy as Policy;

    // Expressions come here too, one observation at a time (`_b[x]`): only a name can be a
    // program, and the search below reads the folders of the ado path.
    if !super::source::is_valid_stata_name(command) {
        return false;
    }
    let in_memory = super::visible_program(session, command).is_some();
    if !super::is_native_community_command(command) {
        if in_memory || super::is_builtin_command(command) {
            return !super::is_builtin_command(command);
        }
        if !follows_dispatch_policy(command) {
            return !runs_natively(command) && find_ado_file(session, command).is_some();
        }
    }
    let defined = session.program(command).is_some();
    let provenance = session.ado_provenance(command);
    if defined && provenance.is_none() {
        return in_memory;
    }
    let on_disk = |scope| find_non_stub_ado_path(session, command, scope).is_some();
    let is_helper = crate::commands::community_helpers::is_community_helper(command);
    match session.community_dispatch_policy() {
        Policy::PreferNative => false,
        Policy::PreferAdo => defined || on_disk(AdoSearchScope::All),
        Policy::Auto if super::is_native_replacement_only_in_auto(command) => false,
        Policy::Auto => match provenance {
            Some(loaded) if is_helper || loaded.project_local => true,
            _ if is_helper => on_disk(AdoSearchScope::All),
            _ => on_disk(AdoSearchScope::ProjectLocal),
        },
    }
}

/// Whether `estat` hands its arguments to the program named in `e(estat_cmd)`.
pub(crate) fn estat_runs_program(session: &StataSession) -> bool {
    session
        .e_returns()
        .get_macro("estat_cmd")
        .is_some_and(|name| keeps_reference_text(session, name.trim()))
}

/// Whether `command` gets references such as `_b[x]` in its arguments as typed: the helpers that
/// read command lines, names and text, and every program. Other native commands get their values.
pub(crate) fn keeps_reference_text(session: &StataSession, command: &str) -> bool {
    ["_prefix_", "_ms_", "_get_"]
        .iter()
        .any(|family| command.starts_with(family))
        || super::ado_spine::handles(command)
        || matches!(
            command,
            "_copy_mat_stripes"
                | "_dots"
                | "_evlist"
                | "_fv_check_depvar"
                | "_getfilename"
                | "_on_colon_parse"
                | "_parsewt"
                | "about"
                | "checkestimationsample"
                | "mark"
                | "mlopts"
                | "numlist"
                | "opts_exclusive"
                | "query"
                | "ssd"
                | "unab"
                | "unabcmd"
        )
        || runs_as_program(session, command)
}

/// Execute `syntax <description>` against local macro `0`.
pub fn exec_syntax(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let description = Description::read(session, rest)?;
    exec_description(session, &description)
}

/// [`exec_syntax`] with a description that was read.
pub(crate) fn exec_description(
    session: &mut StataSession,
    description: &Description,
) -> Result<(), SessionError> {
    let spec = &*description.spec;
    let mut locals = Vec::new();
    let input = session.local_macro("0").unwrap_or_default();
    let bound = bind_syntax(session, spec, input, &mut locals);
    // `newvarlist(generate)` creates the variables once the whole line is right.
    let generates = |main: &MainSpec| main.rules.generate;
    if bound.is_ok() && spec.main.as_ref().is_some_and(generates) {
        let words = |local: &str| {
            let bound = locals.iter().rev().find(|(name, _)| name == local);
            bound.map_or("", |(_, value)| value).split_whitespace()
        };
        let had_output = session.output_enabled();
        session.set_output_enabled(false);
        let mut new_variables = words("varlist").zip(words("typlist"));
        let created = new_variables.try_for_each(|(name, storage)| {
            let blank = if storage.starts_with("str") {
                "\"\""
            } else {
                "."
            };
            let new = format!("{storage} {name} = {blank}");
            crate::commands::data::exec_generate(session, &new)
        });
        session.set_output_enabled(had_output);
        created?;
    }
    for (name, value) in locals {
        session.set_local_macro(name, value);
    }
    bound
}

/// The locals that `syntax <description>` sets for the command line `input`, in the order it
/// sets them. Native commands that mirror an `.ado` helper parse their arguments with it.
pub(crate) fn bind_command_line(
    session: &StataSession,
    description: &str,
    input: &str,
) -> Result<Vec<(String, String)>, SessionError> {
    let description = Description::read(session, description)?;
    let mut locals = Vec::new();
    bind_syntax(session, &description.spec, input, &mut locals)?;
    let locals = locals.into_iter();
    Ok(locals
        .map(|(name, value)| (name.into_owned(), value))
        .collect())
}

/// The name of a local and its new text.
type Assignment<'a> = (Cow<'a, str>, String);

/// The locals that hold the parts of a command line. `syntax` empties all of them, whatever it
/// declares (black-box Stata 19.5).
const SYNTAX_LOCALS: [&str; 7] = ["varlist", "if", "in", "using", "weight", "exp", "options"];

/// Bind `input` to the parts of `spec`. After an error `assignments` has the locals that Stata
/// has set by then: names and `anything` at once, the variables, the qualifiers and the options
/// when all qualifiers are valid.
fn bind_syntax<'a>(
    session: &StataSession,
    spec: &'a SyntaxSpec,
    input: &str,
    assignments: &mut Vec<Assignment<'a>>,
) -> Result<(), SessionError> {
    let everything = spec.main.as_ref().is_some_and(|main| main.rules.everything);
    let segments = command_segments(input, !everything);
    assignments.extend(SYNTAX_LOCALS.map(|name| (name.into(), String::new())));

    // Black-box Stata 19.5 reads the line from left to right and stops at the first error. Only
    // what is missing and the number and types of the variables wait for its end.
    let main = segments[0];
    let (end, refused) = main_element_end(main, spec);
    let main_text = main[..end].trim_ascii();
    let mut deferred = None;
    let mut variables = Vec::new();
    let names_local = |kind: MainKind| match kind {
        MainKind::Anything => Some("anything"),
        MainKind::Namelist => Some("namelist"),
        _ => None,
    };
    if let Some(main) = &spec.main
        && let Some(default) = names_local(main.kind)
    {
        let local = main.rules.local.as_deref().unwrap_or(default);
        assignments.push((local.into(), String::new()));
        assignments.extend(syntax_main(session, main, main_text, &mut deferred)?);
        if local == "options" {
            assignments.push((local.into(), String::new()));
        }
    }
    // Both would set the local `exp`.
    if spec.weights.is_some() && spec.exp_spec.is_some() {
        return Err(SessionError::syntax(
            "weights and =exp not allowed together",
        ));
    }
    if spec.has_invalid_option {
        return Err(SessionError::runtime(197, "invalid syntax specification"));
    }
    match &spec.main {
        Some(main) if names_local(main.kind).is_some() => {}
        Some(main) => variables = syntax_main(session, main, main_text, &mut deferred)?,
        None if main_text.is_empty() => {}
        None => {
            return Err(SessionError::runtime(
                101,
                format!("varlist not allowed: `{main_text}`"),
            ));
        }
    }
    if let Some(word) = refused {
        return Err(SessionError::runtime(101, format!("{word} not allowed")));
    }
    let mut q = Qualifiers {
        is_last: segments.len() == 1,
        ..Qualifiers::default()
    };
    q.read(session, spec, &main[end..])?;
    // With a text for the local `options` they are read and not allowed, see below.
    let takes_options = |main: &MainSpec| main.rules.local.as_deref() == Some("options");
    let is_taken = !main_text.is_empty() && spec.main.as_ref().is_some_and(takes_options);
    if segments.len() > 1
        && spec.options.is_empty()
        && !spec.star
        && !spec.has_option_text
        && !is_taken
    {
        return Err(SessionError::runtime(101, "options not allowed"));
    }
    for segment in segments.iter().skip(2).step_by(2) {
        q.read(session, spec, segment.trim_ascii())?;
    }
    // A missing `if` comes after the other errors of the line, except wrong types of variables.
    let missing = q.missing(spec);
    let required = |name: &str| SessionError::runtime(100, format!("{name} required"));
    if let Some(name) = missing.filter(|name| *name != "if") {
        return Err(required(name));
    }
    if spec.exp_spec.is_none() && q.exp.is_some() {
        return Err(SessionError::syntax("=exp not allowed"));
    }
    match (deferred, missing) {
        (Some(error), missing) if missing.is_none() || matches!(error.rc(), 102 | 103) => {
            return Err(error);
        }
        (_, Some(name)) => return Err(required(name)),
        _ => {}
    }
    assignments.extend(variables);

    // The local of a part, with the word that starts it unless it is declared with a slash. Stata
    // stores exactly one blank after `if`, whatever is typed, and the file name in quotes.
    let mut post = |name: &'static str, part: Option<(bool, bool)>, value: Option<String>| {
        if let Some((_, slash)) = part {
            let value = match value {
                Some(value) if !slash => format!("{name} {value}"),
                value => value.unwrap_or_default(),
            };
            assignments.push((name.into(), value));
        }
    };
    post("if", spec.if_spec, q.if_exp);
    post("in", spec.in_spec, q.in_range);
    let quoted = |file: String| match spec.using_spec {
        Some((_, false)) => format!("`\"{file}\"'"),
        _ => file,
    };
    post("using", spec.using_spec, q.using_file.map(quoted));

    // --- weights and =exp ----------------------------------------------------------------------
    let with_sign = |exp: String, bare: bool| if bare { exp } else { format!("= {exp}") };
    let bare_exp = spec.exp_spec.is_some_and(|(_, slash)| slash);
    let mut exp_value = q.exp.map(|exp| with_sign(exp, bare_exp));
    if let Some(kinds) = &spec.weights {
        let mut weight = "";
        if let Some(WeightClause { kind, exp }) = q.weight {
            weight = if kind == "weight" { kinds[0] } else { kind };
            exp_value = Some(with_sign(exp, spec.weight_bare_exp));
        }
        assignments.push(("weight".into(), weight.to_string()));
    }
    if spec.weights.is_some() || spec.exp_spec.is_some() {
        assignments.push(("exp".into(), exp_value.unwrap_or_default()));
    }

    // --- options -------------------------------------------------------------------------------
    let typed: Vec<&str> = segments.iter().skip(1).step_by(2).copied().collect();
    let mut typed_options = scan_syntax_options(&typed.join(" "))?;
    let mut invalid = None;
    for opt in &spec.options {
        assignments.push((opt.name.as_str().into(), String::new()));
        let value = bind_syntax_option(session, opt, &mut typed_options, &mut invalid)?;
        assignments.push((opt.name.as_str().into(), value));
    }
    if spec.star {
        let left_over: Vec<&str> = typed_options.iter().map(|tok| tok.raw.as_str()).collect();
        assignments.push(("options".into(), left_over.join(" ")));
    } else if let Some(first) = typed_options.first() {
        let not_allowed = || SessionError::option_not_allowed(&first.name);
        return Err(invalid.unwrap_or_else(not_allowed));
    }
    Ok(())
}

/// The value of the local that `opt` declares, removing the typed option it takes from `typed`.
///
/// Black-box Stata 19.5: the declarations bind in the order they are written. Each takes the first
/// typed option left that abbreviates its name (see [`declared_option_name`]) and has an argument
/// exactly when the declaration has a type, so an option declared twice (`touse(varname ts) ...
/// touse(varname)`) binds twice and its local ends with the last value. A flag also takes its
/// negation when its positive form is not there: `CONStant` holds `constant` for `constant` and
/// nothing for `noconstant`, a flag declared as `noCONStant` the reverse. A value that is no
/// number for `real` or `integer` stays in `typed` for a later declaration or for `*`, and the
/// option keeps its default; its error goes to `invalid`. Any other invalid value stops.
fn bind_syntax_option(
    session: &StataSession,
    opt: &OptSpec,
    typed: &mut Vec<OptionToken>,
    invalid: &mut Option<SessionError>,
) -> Result<String, SessionError> {
    let find = |typed: &[OptionToken], name: &str, min_len: usize, has_arg: bool| {
        typed.iter().position(|tok| {
            tok.arg.is_some() == has_arg
                && tok.name.len() >= min_len
                && name.starts_with(tok.name.as_str())
        })
    };
    let missing = || SessionError::runtime(198, format!("option {}() required", opt.name));
    let OptKind::Typed { ty, default } = &opt.kind else {
        if typed.is_empty() && !opt.required {
            return Ok(String::new());
        }
        let negative = format!("no{}", opt.name);
        let positive_at = find(typed, &opt.name, opt.min_len, false);
        let at = positive_at.or_else(|| find(typed, &negative, opt.min_len + 2, false));
        if let Some(at) = at {
            typed.remove(at);
        }
        // The local holds the declared form if that is the one given.
        let value = match (&opt.kind, positive_at, at) {
            (OptKind::Flag, Some(_), _) => opt.name.clone(),
            (OptKind::NegFlag, None, Some(_)) => negative,
            _ if opt.required => return Err(missing()),
            _ => String::new(),
        };
        return Ok(value);
    };
    if let Some(at) = find(typed, &opt.name, opt.min_len, true) {
        let arg = typed[at].arg.as_deref().unwrap_or_default();
        match convert_typed_option(session, opt, ty, arg) {
            Ok(value) if opt.required && value.is_empty() => {
                // The variable with the numbers of the groups may have been the only one in it.
                let takes_variables = matches!(ty, OptType::Varlist(_));
                if !takes_variables || requote_string_option(arg).is_empty() {
                    return Err(missing());
                }
                typed.remove(at);
                return Ok(value);
            }
            Ok(value) => {
                typed.remove(at);
                return Ok(value);
            }
            Err(err) if matches!(ty, OptType::Real | OptType::Integer) => *invalid = Some(err),
            Err(err) => return Err(err),
        }
    }
    match (ty, default) {
        (OptType::Cilevel, _) => Ok(session.spine_settings().level_str.to_string()),
        _ if opt.required => Err(missing()),
        (_, default) => Ok(default.clone().unwrap_or_default()),
    }
}

/// Whether `name` is a name of at most 32 characters.
fn is_stata_name(name: &str) -> bool {
    is_valid_stata_name(name) && name.chars().count() <= 32
}

/// Whether a local may be called `name`, such as `1`.
fn is_local_name(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(is_name_byte) && name.chars().count() <= 31
}

fn convert_typed_option(
    session: &StataSession,
    opt: &OptSpec,
    ty: &OptType,
    arg: &str,
) -> Result<String, SessionError> {
    let bad = || SessionError::runtime(198, format!("option {}() incorrectly specified", opt.name));
    // Quotes around names, variables and numbers in a list are dropped as for `string`
    // (`by("a b")` names two variables).
    let unquoted = match ty {
        OptType::Real | OptType::Integer | OptType::Cilevel => String::new(),
        _ => requote_string_option(arg),
    };
    let trimmed = match ty {
        OptType::Namelist(_) | OptType::Varlist(_) | OptType::Numlist(_) => unquoted.trim_ascii(),
        _ => arg.trim_ascii(),
    };
    match ty {
        OptType::Real => {
            // A missing value (`.`, `.a`, ..., `.z`) is a valid real: `p(.)` stores `.`
            // (black-box verified; `integer` options still reject it with r(198)).
            if is_missing_literal(trimmed) {
                return Ok(trimmed.to_string());
            }
            let v = typed_number(trimmed).ok_or_else(bad)?;
            // Black-box Stata 19.5: `-1e309` leaves its sign.
            Ok(match v == f64::NEG_INFINITY {
                true => "-".to_string(),
                false => fmt_num(v),
            })
        }
        OptType::Integer => {
            let v = typed_number(trimmed).ok_or_else(bad)?;
            if v.fract() != 0.0 || i32::try_from(v as i64).is_err() {
                return Err(bad());
            }
            Ok(format!("{}", v as i64))
        }
        // `level()` is the current level, `level( )` is r(198).
        OptType::Cilevel if arg.is_empty() => Ok(session.spine_settings().level_str.to_string()),
        OptType::Cilevel => {
            // At most two decimals and no exponent (black-box Stata 19.5). The value is stored
            // in short form: `90.50` is `90.5`.
            let decimals = trimmed.split_once('.').map_or("", |(_, digits)| digits);
            let plain = !trimmed.contains(['e', 'E', 'd', 'D']) && decimals.len() <= 2;
            let v = typed_number(trimmed).filter(|_| plain).ok_or_else(bad)?;
            if !(10.0..=99.99).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
            Ok(format!("{v}"))
        }
        OptType::Str { asis } => Ok(if *asis { arg.to_string() } else { unquoted }),
        // Black-box Stata 19.5: an empty `stub()` or `stub("")` leaves the option unset. Blanks in
        // quotes, as in `stub(" ")`, are a list without a name, number or variable, and a list of
        // variables like that stands for all of them.
        OptType::Namelist(_) | OptType::Varlist(_) | OptType::Numlist(_) if unquoted.is_empty() => {
            Ok(String::new())
        }
        OptType::Namelist(rules) => {
            let names: Vec<&str> = trimmed.split_ascii_whitespace().collect();
            if !names.iter().all(|name| rules.has_name(name)) {
                return Err(bad());
            }
            if names.len() < rules.min.unwrap_or(1) {
                return Err(SessionError::runtime(102, "too few names specified"));
            }
            if rules.max.is_some_and(|max| names.len() > max) {
                return Err(SessionError::runtime(103, "too many names specified"));
            }
            Ok(unquoted)
        }
        OptType::Varlist(rules) => {
            let listed = match trimmed.is_empty() {
                true => None,
                false => Some(listed_variables(session, trimmed, rules)?),
            };
            let vars = listed
                .filter(|vars| !(rules.fv && vars.terms.is_empty()))
                .unwrap_or_else(|| all_variables(session));
            let mut stored = syntax_fv_terms(&vars)?;
            if stored.len() < rules.min.unwrap_or(1) {
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            if let Some(max) = rules.max
                && stored.len() > max
            {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            if finish_list(session, rules, &mut stored) {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            Ok(stored.join(" "))
        }
        OptType::Numlist(rules) => checked_numlist(trimmed, rules),
        // `opt()` leaves a `passthru` option unset, `opt( )` does not.
        OptType::Passthru if arg.is_empty() => Ok(String::new()),
        OptType::Passthru => Ok(format!("{}({arg})", opt.name)),
    }
}

/// `.` or `.a` ... `.z`.
fn is_missing_literal(text: &str) -> bool {
    match text.as_bytes() {
        [b'.'] => true,
        [b'.', c] => c.is_ascii_lowercase(),
        _ => false,
    }
}

/// Leave the variables with the numbers of the groups under `by` and with the old places of
/// `sortpreserve` out of a list that `syntax` has counted. Returns whether what is left has a
/// variable of a type that `rules` refuse.
///
/// Black-box Stata 19.5 goes by the locals `_byindex` and `_sortindex`, which a program may
/// change. It leaves a variable out also where it has time-series operators. In a list that has
/// any term with factor-variable operators, it leaves out what follows the variable, too, and
/// `string` refuses nothing.
fn finish_list(session: &StataSession, rules: &ListRules, stored: &mut Vec<String>) -> bool {
    let has_factors = stored.iter().any(|term| is_factor_term(term));
    for local in ["_byindex", "_sortindex"] {
        let hidden = session.local_macro(local).unwrap_or_default();
        if has_factors {
            let at = stored.iter().position(|term| term == hidden);
            stored.truncate(at.unwrap_or(stored.len()));
        } else if !hidden.is_empty() {
            stored.retain(|term| term_base_vars(term) != [hidden]);
        }
    }
    let is_wrong = |name: &String| {
        let var = session.dataset().variable(name);
        var.is_some_and(|var| var.storage_type().is_string() == rules.numeric)
    };
    (rules.numeric || rules.string && !has_factors)
        && stored
            .iter()
            .any(|term| term_base_vars(term).iter().any(is_wrong))
}

/// Whether a term of [`syntax_fv_terms`] has factor-variable operators, as `i.g` and `c.x#c.x`.
/// `c.` alone is gone there.
fn is_factor_term(term: &str) -> bool {
    let operators = last_top_dot(term).map_or("", |dot| &term[..dot]);
    term.contains('#') || !split_fv_ts_ops(operators).0.is_empty()
}

/// The locals of the main element. An error in the number or the types of the variables goes to
/// `deferred`, as Stata checks the rest of the line first (black-box Stata 19.5).
fn syntax_main<'a>(
    session: &StataSession,
    spec: &'a MainSpec,
    text: &str,
    deferred: &mut Option<SessionError>,
) -> Result<Vec<Assignment<'a>>, SessionError> {
    let rules = &spec.rules;
    let count_error = |len: usize| {
        if rules.min.is_some_and(|min| len < min) {
            Some(SessionError::runtime(102, "too few variables specified"))
        } else if rules.max.is_some_and(|max| len > max) {
            Some(SessionError::runtime(103, "too many variables specified"))
        } else {
            None
        }
    };
    let local = |default: &'static str| Cow::from(rules.local.as_deref().unwrap_or(default));
    let named_local = |default: &'static str| match local(default) {
        name if !text.is_empty() && OWN_LOCALS.contains(&&*name) => {
            Err(SessionError::runtime(197, "invalid syntax specification"))
        }
        name => Ok(name),
    };
    match spec.kind {
        MainKind::Varlist => {
            // Every variable of the data stands for a missing list. A group of nothing is an empty
            // list, but with factor variables it is a missing one, and `max=` does not count what
            // stands for it (black-box Stata 19.5).
            let mut vars = match text.is_empty() {
                true => VariableList::default(),
                false => listed_variables(session, text, rules)?,
            };
            let is_missing = text.is_empty() || rules.fv && vars.terms.is_empty();
            if is_missing && !spec.optional {
                return Err(SessionError::runtime(100, "varlist required"));
            }
            if is_missing && !rules.default_none {
                vars = all_variables(session);
            }
            let mut stored = syntax_fv_terms(&vars)?;
            let n_listed = stored.len();
            let wrong_type = finish_list(session, rules, &mut stored);
            let is_counted = |error: &SessionError| !(is_missing && rules.fv && error.rc() == 103);
            *deferred = count_error(n_listed)
                .filter(is_counted)
                .or_else(|| wrong_type.then(|| SessionError::runtime(109, "type mismatch")));
            Ok(vec![(local("varlist"), stored.join(" "))])
        }
        MainKind::NewVarlist => {
            if text.is_empty() && !spec.optional {
                return Err(SessionError::runtime(100, "varlist required"));
            }
            let is_refused = |storage: &String| match storage.starts_with("str") {
                true => rules.numeric,
                false => rules.string,
            };
            let (names, types, wrong_type);
            if rules.fv {
                // With `fv`, which has no use here, Stata looks for variables.
                let mut stored = syntax_fv_terms(&listed_variables(session, text, rules)?)?;
                let type_of = |term: &String| {
                    let name = term_base_vars(term).swap_remove(0);
                    let var = session.dataset().variable(&name);
                    var.map_or_else(|| "float".into(), |var| var.storage_type().to_string())
                };
                types = stored.iter().map(type_of).collect::<Vec<String>>();
                wrong_type = finish_list(session, rules, &mut stored);
                names = stored;
            } else {
                (names, types) = new_variables(session, text)?;
                wrong_type = types.iter().any(is_refused);
            }
            *deferred = count_error(types.len())
                .or_else(|| wrong_type.then(|| SessionError::runtime(109, "type mismatch")));
            let mut locals = vec![(local("varlist"), names.join(" "))];
            if !types.is_empty() {
                locals.push(("typlist".into(), types.join(" ")));
            }
            Ok(locals)
        }
        MainKind::Namelist => {
            if text.is_empty() && !spec.optional {
                return Err(SessionError::runtime(100, "namelist required"));
            }
            let names: Vec<&str> = text.split_ascii_whitespace().collect();
            if !names.iter().all(|name| rules.has_name(name)) {
                return Err(SessionError::syntax(format!("{text} invalid name")));
            }
            // An optional list may be empty whatever its minimum is.
            if !names.is_empty()
                && let Some(error) = count_error(names.len())
            {
                return Err(error);
            }
            Ok(vec![(named_local("namelist")?, names.join(" "))])
        }
        MainKind::Anything => {
            if text.is_empty() && !spec.optional {
                return Err(SessionError::runtime(100, "something required"));
            }
            if !is_balanced(text) {
                return Err(SessionError::syntax("unmatched quote or bracket"));
            }
            Ok(vec![(named_local("anything")?, text.to_string())])
        }
    }
}

/// The storage type that `word` names in a list of new variables, as `syntax` stores it. `None`:
/// `word` is a name, as `Double`, `strl` and `str0` are (black-box Stata 19.5).
fn new_variable_type(word: &str) -> Result<Option<String>, SessionError> {
    if ["byte", "int", "long", "float", "double", "strL"].contains(&word) {
        return Ok(Some(word.to_string()));
    }
    let digits = word.strip_prefix("str").map(|n| n.trim_start_matches('0'));
    match digits {
        Some(n) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => match n.parse() {
            Ok(1..=2045) => Ok(Some(format!("str{n}"))),
            _ => Err(SessionError::syntax(format!("{word} invalid type"))),
        },
        _ => Ok(None),
    }
}

/// The names of a list of new variables and their storage types (black-box Stata 19.5): `x`,
/// `x1-x3`, `byte x` or `byte x1-x3` for one name or range, and `byte(x y)` for several.
fn new_variables(
    session: &StataSession,
    text: &str,
) -> Result<(Vec<String>, Vec<String>), SessionError> {
    let bytes = text.as_bytes();
    let invalid = || SessionError::syntax("invalid name");
    let not_allowed = |what: &str| SessionError::runtime(101, format!("{what} not allowed"));
    let word_at = |at: usize| {
        let start = blanks_end(bytes, at);
        let len = bytes[start..].iter().take_while(|b| is_name_byte(**b));
        let end = start + len.count();
        (&text[start..end], blanks_end(bytes, end))
    };
    let exists = |name: &str| session.dataset().variable(name).is_some();
    let default_type = match session.default_numeric_type() {
        StataStorageType::Double => "double",
        _ => "float",
    };
    let max_vars = max_variables(session);
    let mut names = Vec::new();
    let mut types = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut storage = None;
    let mut in_group = false;
    let mut at = blanks_end(bytes, 0);
    while at < bytes.len() {
        if in_group && bytes[at] == b')' {
            (in_group, storage) = (false, None);
            at = blanks_end(bytes, at + 1);
            continue;
        }
        let (word, end) = word_at(at);
        if word.is_empty() {
            return Err(if bytes[at] == b')' {
                not_allowed(")")
            } else {
                invalid()
            });
        }
        at = end;
        if let Some(named) = new_variable_type(word)? {
            if in_group {
                return Err(not_allowed(word));
            }
            storage = Some(named);
            in_group = bytes.get(at) == Some(&b'(');
            at = blanks_end(bytes, at + usize::from(in_group));
            continue;
        }
        if word == "_all" {
            return Err(not_allowed(word));
        }
        if bytes.get(at) == Some(&b'.') {
            return Err(invalid());
        }
        let first = names.len();
        names.push(word.to_string());
        if bytes.get(at) == Some(&b'-') && !exists(word) {
            let (last, end) = word_at(at + 1);
            at = end;
            let (stem, from) = split_number(word).ok_or_else(invalid)?;
            let to = split_number(last).filter(|(other, to)| *other == stem && *to > from);
            let (_, to) = to.ok_or_else(invalid)?;
            let n_vars = session.dataset().n_vars() + names.len();
            if n_vars as f64 + f64::from(to - from) > max_vars as f64 {
                return Err(SessionError::runtime(900, "no room to add more variables"));
            }
            names.extend((from + 1..=to).map(|number| format!("{stem}{number}")));
        }
        for name in &names[first..] {
            if !is_stata_name(name) || crate::commands::is_reserved_stata_name(name) {
                return Err(SessionError::syntax(format!("{name} invalid name")));
            }
            if exists(name) || !seen.insert(name.clone()) {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {name} already defined"),
                ));
            }
        }
        types.resize_with(names.len(), || {
            storage.clone().unwrap_or_else(|| default_type.to_string())
        });
        if !in_group {
            storage = None;
        }
    }
    if in_group {
        return Err(invalid());
    }
    Ok((names, types))
}

/// A name that ends in a number, and that number: `x` and 3 for `x03`.
fn split_number(name: &str) -> Option<(&str, u32)> {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    Some((stem, name[stem.len()..].parse().ok()?)).filter(|_| !stem.is_empty())
}

/// Whether the quotes and brackets of `anything` match.
pub(super) fn is_balanced(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'"' && !bytes[i..].starts_with(b"`\"") {
            i += 1;
            continue;
        }
        let Some(end) = closed_string_end(bytes, i) else {
            return false;
        };
        i = end;
    }
    check_brackets(text).is_ok()
}

/// The terms of a list of all variables.
fn all_variables(session: &StataSession) -> VariableList {
    let all = session.dataset().variables().iter();
    VariableList {
        terms: all.map(|var| (var.name.clone(), false)).collect(),
        ..Default::default()
    }
}

/// The terms of the variable list `text`, or the error of the first word in it that names nothing
/// (black-box Stata 19.5).
fn listed_variables(
    session: &StataSession,
    text: &str,
    rules: &ListRules,
) -> Result<VariableList, SessionError> {
    let (ts, fv) = (rules.ts, rules.fv);
    // `x - y` is one word, `L(1 -1).x` has two numbers.
    let mut bounds = text.split('-');
    let mut text = bounds.next().unwrap_or_default().to_string();
    for bound in bounds {
        let name = bound.trim_ascii_start();
        if name.starts_with(|c: char| c.is_ascii_digit()) {
            text.push('-');
            text.push_str(bound);
        } else {
            text.truncate(text.trim_ascii_end().len());
            text.push('-');
            text.push_str(name);
        }
    }
    if ts || fv {
        text = with_operator_points(&text, fv);
    }
    let fifth = fifth_group_end(&text);
    let text = &text[..fifth.unwrap_or(text.len())];
    check_nesting(text, ts && fv)?;
    let expand = |text: &str| expand_varlist_tagged(session, text, VarlistRules { ts, fv });
    let vars = match fv {
        true => read_factor_list(session, text, ts, &expand)?,
        false => {
            let vars = expand(&read_list(session, text, ts, &|name| expand(name).is_ok())?)?;
            // `x(y)` is no list of two variables, but `x-y(z)` is one.
            let is_glued = |open: usize| {
                let name = name_before(text, open, b"*?~");
                !name.is_empty() && !is_own_name(text, open - name.len(), false)
            };
            if !ts && text.match_indices('(').any(|(open, _)| is_glued(open)) {
                return Err(SessionError::runtime(101, "operators not allowed"));
            }
            VariableList {
                terms: vars,
                ..Default::default()
            }
        }
    };
    if fifth.is_some() {
        return Err(SessionError::syntax("too many groups"));
    }
    if ts && session.dataset().ts_var().is_none() && vars.terms.iter().any(has_ts_operator) {
        return Err(SessionError::runtime(111, "time variable not set"));
    }
    Ok(vars)
}

/// The end of the fifth group of the list `text`, which is one too many (black-box Stata 19.5).
/// Those of `L.(x)`, `i(1 2).g` and `(i.g)#(i.h)` do not count.
fn fifth_group_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let (mut at, mut n_groups) = (0, 0);
    while let Some(open) = text[at..].find('(').map(|open| at + open) {
        if let Some(end) = operator_group_end(text, open) {
            at = end;
            continue;
        }
        at = bracket_end(bytes, open)?;
        // Those in `L.((x) (y))` are counted for themselves.
        if text[..open].ends_with('.') && fifth_group_end(&text[open + 1..at - 1]).is_some() {
            return Some(at);
        }
        let is_joined = text[..open].ends_with(['.', '#'])
            || text[at..].starts_with('#')
            || is_operator_name(name_before(text, open, b""));
        n_groups += usize::from(!is_joined);
        if n_groups == 5 {
            return Some(at);
        }
    }
    None
}

/// The terms of the list `text`, which takes factor variables, or the error of the first word that
/// is none (black-box Stata 19.5).
fn read_factor_list(
    session: &StataSession,
    text: &str,
    ts: bool,
    expand: &impl Fn(&str) -> Result<Vec<(String, bool)>, SessionError>,
) -> Result<VariableList, SessionError> {
    let text = separate_groups(text, ts);
    let words = split_top_level_words(&text);
    // A group has its own base levels, which `syntax_fv_terms` compares.
    let expand_words = |words: &[String]| match expand(&words.join(" ")) {
        Err(_) if words.iter().skip(1).any(|word| word.starts_with('(')) => {
            let terms: Result<Vec<_>, _> = words.iter().map(|word| expand(word)).collect();
            Ok(terms?.concat())
        }
        terms => terms,
    };
    let vars = expand_words(&words);
    let mut errors = words.iter().enumerate().filter_map(|(at, word)| {
        let error = factor_word_error(session, word, ts, vars.is_ok(), expand)?;
        Some((at, error))
    });
    let Some((at, error)) = errors.next() else {
        let terms = vars?;
        let (mut groups, mut word_ends) = (Vec::new(), Vec::new());
        if terms.iter().any(|(term, _)| term.contains('.'))
            && words.iter().skip(1).any(|word| word.starts_with('('))
        {
            for word in &words {
                let start = word_ends.last().copied().unwrap_or(0);
                push_word_ends(word, expand, &mut word_ends)?;
                if bracket_end(word.as_bytes(), 0) == Some(word.len()) {
                    groups.push(start..word_ends.last().copied().unwrap_or(0));
                }
            }
        }
        return Ok(VariableList {
            terms,
            groups,
            word_ends,
        });
    };
    // The words in front of it may not go together (`ib1.g ib2.g nosuch`).
    if vars.is_err() {
        expand_words(&words[..at])?;
    }
    Err(error)
}

/// Adds where the terms of `word` end, or those of each word in a group, to `ends`.
fn push_word_ends(
    word: &str,
    expand: &impl Fn(&str) -> Result<Vec<(String, bool)>, SessionError>,
    ends: &mut Vec<usize>,
) -> Result<(), SessionError> {
    let is_group = bracket_end(word.as_bytes(), 0) == Some(word.len());
    if let Some(words) = group_words(word).filter(|_| is_group) {
        let mut words = words.iter();
        return words.try_for_each(|word| push_word_ends(word, expand, ends));
    }
    let start = ends.last().copied().unwrap_or(0);
    ends.push(start + expand(word)?.len());
    Ok(())
}

/// The error of `word` in a list that takes factor variables, if any (black-box Stata 19.5).
/// `is_valid`: its names are known to be right.
fn factor_word_error(
    session: &StataSession,
    word: &str,
    ts: bool,
    is_valid: bool,
    expand: &impl Fn(&str) -> Result<Vec<(String, bool)>, SessionError>,
) -> Option<SessionError> {
    let is_found = |name: &str| expand(name).is_ok();
    for (open, _) in word.match_indices('(') {
        let name = name_before(word, open, b"");
        let end = bracket_end(word.as_bytes(), open);
        let is_lag = is_operator_name(name)
            && !is_own_name(word, open - name.len(), true)
            && parse_piece_ops(name, word).is_ok();
        // Without lags `L(1).x` is r(101), but not `bs(1).x`, which has no operator.
        if !ts && !is_lag && end.is_some() && is_operator_name(name) {
            return Some(invalid_word(198, word));
        }
        if operator_group_end(word, open).is_some() {
            continue;
        }
        let words = end.and_then(|end| group_words(&word[open..end]));
        let words = words.unwrap_or_default();
        if !ts && is_lag && end.is_some() && words.is_empty() {
            return Some(invalid_word(101, word));
        }
        if is_refused_group(word, open, ts) {
            // `L(nosuch).x` has a name that is not found, `x(nosuch).(y)` is wrong before that.
            let mut words = words.iter().filter(|_| is_lag);
            let rc = words.find_map(|word| malformed_term_rc(word, &is_found));
            return Some(invalid_word(rc.unwrap_or(198), word));
        }
    }
    // What is in a group without an end comes before the end that is missing, and the names before
    // a `)` that ends nothing before that.
    let mut depth = 0usize;
    let mut open = 0;
    for (at, b) in word.bytes().enumerate() {
        match b {
            b'(' => {
                open = if depth == 0 { at } else { open };
                depth += 1;
            }
            b')' if depth == 0 => {
                let error = factor_word_error(session, &word[..at], ts, is_valid, expand);
                return Some(error.unwrap_or_else(|| match at {
                    0 => SessionError::runtime(100, "varlist required"),
                    _ => invalid_word(198, word),
                }));
            }
            b')' => depth -= 1,
            _ => {}
        }
    }
    if depth > 0 {
        let operator = word[..open].chars().next_back();
        if operator.is_some_and(|c| "LFDS".contains(c.to_ascii_uppercase())) {
            let numbers = &word[open + 1..];
            let name = name_before(word, open, b"");
            // Without lags `L(x` is r(101), but `L(x.y` is not.
            let is_refused = ts || numbers.contains('.') || parse_piece_ops(name, word).is_err();
            if numbers.starts_with(char::is_alphabetic) && is_refused {
                return Some(invalid_word(198, word));
            }
            if !ts {
                return Some(invalid_word(101, word));
            }
            let names = numbers.split_once('.').map_or("", |(_, names)| names);
            let error = factor_word_error(session, names, ts, is_valid, expand);
            return Some(error.unwrap_or_else(|| invalid_word(132, word)));
        }
        let whole = format!("{word}{}", ")".repeat(depth));
        let error = factor_word_error(session, &whole, ts, is_valid, expand);
        return Some(error.unwrap_or_else(|| invalid_word(132, word)));
    }
    let has_string = |name: &str| {
        expand(name).is_ok_and(|names| {
            let mut names = names.iter();
            names.any(|(name, _)| is_string_variable(session, name))
        })
    };
    if let Some(names) = word.strip_suffix('#') {
        let error = factor_word_error(session, names, ts, is_valid, expand);
        return Some(error.unwrap_or_else(|| {
            let name = names.trim_end_matches('#');
            let words = group_words(name).unwrap_or_else(|| vec![name.to_string()]);
            let is_name = |word: &&String| !word.contains(['.', '#', '-', '(']);
            let mut names = words.iter().filter(is_name);
            match names.any(|name| has_string(name)) {
                true => SessionError::runtime(109, "string variables not allowed"),
                false => invalid_word(198, word),
            }
        }));
    }
    if !is_valid && let Err(rc) = factor_operators_rc(word, ts, &is_found) {
        return Some(invalid_word(rc, word));
    }
    // A range is r(198) in front of a `#` where a word starts, whatever is behind it.
    let starts_with_range = |word: &str| match split_top_hash_pieces(word).as_slice() {
        [first, _, ..] => {
            let name = base_name(first);
            !name.starts_with('(') && name.contains('-')
        }
        _ => false,
    };
    if any_nested_word(word, &starts_with_range) {
        let rc = malformed_term_rc(word, &is_found).unwrap_or(198);
        return Some(invalid_word(rc, word));
    }
    if !is_valid && let Err(error) = expand(word) {
        let rc = match error.rc() {
            111 => malformed_term_rc(word, &is_found).or_else(|| {
                // `b(1 2).x` is a variable `b` with numbers behind it, if there is one.
                let open = word.find('(')?;
                let end = bracket_end(word.as_bytes(), open)?;
                let name = name_before(word, open, b"");
                let has_numbers = is_ts_number_list(&word[open + 1..end - 1]);
                (has_numbers && !name.is_empty() && is_found(name)).then_some(198)
            }),
            // The name in front of a hyphen is looked up before what is behind it is read.
            198 if word.contains('-') => malformed_term_rc(word, &is_found),
            _ => None,
        };
        return Some(rc.map_or(error, |rc| invalid_word(rc, word)));
    }
    let has_refused_pattern = |word: &str| {
        let mut names = split_top_hash_pieces(word).into_iter().map(base_name);
        names.any(|name| !name.starts_with('(') && is_refused_pattern(name))
    };
    if word.contains('~') && any_nested_word(word, &has_refused_pattern) {
        return Some(invalid_word(198, word));
    }
    // `L.s` with a string variable is r(109), `L.(x s)` and `L(0).s` are not.
    let has_lagged_string = |word: &str| {
        split_top_hash_pieces(word).into_iter().any(|piece| {
            let name = base_name(piece);
            let operators = ts_operators(&piece[..piece.len() - name.len()]);
            let has_lag = |lags: Vec<String>| lags.iter().any(|lag| !lag.is_empty());
            !name.starts_with('(')
                && !operators.is_empty()
                && expand_ts_ops(&operators).is_none_or(has_lag)
                && has_string(name)
        })
    };
    (ts && any_nested_word(word, &has_lagged_string))
        .then(|| SessionError::runtime(109, "string variables not allowed"))
}

/// Whether `is` holds for `word` or for a word in its groups.
fn any_nested_word(word: &str, is: &impl Fn(&str) -> bool) -> bool {
    let groups = |piece| group_words(base_name(piece));
    let pieces = split_top_hash_pieces(word).into_iter();
    is(word)
        || pieces
            .filter_map(groups)
            .flatten()
            .any(|word| any_nested_word(&word, is))
}

/// The return code of the first operators in `word` that cannot be read, in a list that takes
/// factor variables (black-box Stata 19.5), or else whether the names are found; it stops at one
/// that is not. A hyphen makes a range: `x-L(1).y` and `L-1.x` have no variable `L`.
fn factor_operators_rc(
    word: &str,
    ts: bool,
    is_found: &impl Fn(&str) -> bool,
) -> Result<bool, i32> {
    for piece in split_top_hash_pieces(word) {
        let name = base_name(piece);
        let group = group_words(name);
        let operators = &piece[..piece.len() - name.len()];
        let mut depth = 0usize;
        let hyphen = operators.bytes().position(|b| {
            match b {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                _ => {}
            }
            depth == 0 && b == b'-'
        });
        if let Some(hyphen) = hyphen {
            let start = operators[..hyphen].rfind('.').map_or(0, |point| point + 1);
            return Err(listed_name_len(&piece[start..], is_found)
                .err()
                .unwrap_or(198));
        }
        // The names in a group with a point behind it are looked up before the point is wrong.
        let groups = operators.char_indices().filter(|(_, c)| *c == '(');
        for (open, _) in groups.collect::<Vec<_>>() {
            let end = bracket_end(operators.as_bytes(), open);
            if let Some(end) = end.filter(|end| operators[*end..].starts_with('.'))
                && (open == 0 || operators[..open].ends_with('.'))
            {
                if !ts && !split_fv_ts_ops(&operators[..open]).1.is_empty() {
                    return Err(101);
                }
                let group = &operators[open..end];
                let mut words = group_words(group).unwrap_or_default().into_iter();
                let rc = words.find_map(|word| malformed_term_rc(&word, is_found));
                return Err(rc.unwrap_or(198));
            }
        }
        let typed = operators;
        let operators = ts_operators(operators);
        if let Some(open) = operators.find('(') {
            let letters = operators[..open].trim_end_matches(|c: char| c.is_ascii_digit());
            if letters.len() < open {
                // `L2(1/2).x` starts with the name `L2`.
                let first = &typed[..name_len(typed, b"")];
                return Err(match group.is_some() || is_found(first) {
                    true => 198,
                    false => 111,
                });
            }
            if !ts {
                return Err(101);
            }
            let mut rest = &*operators;
            while let Some(open) = rest.find('(') {
                rest = &rest[open..];
                let Some(end) = bracket_end(rest.as_bytes(), 0) else {
                    return Ok(false);
                };
                let list = &rest[1..end - 1];
                let first = &list[..name_len(list, b"")];
                if first.starts_with(|c: char| c.is_alphabetic() || c == '_') {
                    return Err(if is_found(first) { 198 } else { 111 });
                }
                let behind = &rest[end..];
                let next = behind.bytes().next();
                if !list.bytes().all(is_ts_number_byte)
                    || next.is_some_and(|b| b.is_ascii_digit() || b == b'(')
                {
                    return Err(198);
                }
                rest = behind;
            }
            // The names come before what else is wrong with the numbers.
            if n_ts_number_lists(&operators) > 1 || expand_ts_ops(&operators).is_none() {
                let rc = malformed_term_rc(name, is_found);
                return Err(rc.unwrap_or(if is_found(name) { 198 } else { 111 }));
            }
        }
        match &group {
            Some(words) => {
                for word in words {
                    if !factor_operators_rc(word, ts, is_found)? {
                        return Ok(false);
                    }
                }
            }
            None if !is_found(name) => return Ok(false),
            None => {}
        }
    }
    // The names in a group are looked up one by one above, not at each level again.
    Ok(word.contains('(') || is_found(word))
}

/// The words of the group `text`, which has its brackets.
fn group_words(text: &str) -> Option<Vec<String>> {
    let group = text.strip_prefix('(')?.strip_suffix(')')?;
    Some(split_top_level_words(group))
}

/// The name, name pattern, range or group behind the operators of `piece`.
fn base_name(piece: &str) -> &str {
    &piece[last_top_dot(piece).map_or(0, |point| point + 1)..]
}

fn invalid_word(rc: i32, word: &str) -> SessionError {
    SessionError::runtime(rc, format!("{word} invalid"))
}

fn is_string_variable(session: &StataSession, name: &str) -> bool {
    let var = session.dataset().variable(name);
    var.is_some_and(|var| var.storage_type().is_string())
}

/// The name that ends at `at` in `text`, with the characters of `marks`.
fn name_before<'a>(text: &'a str, at: usize, marks: &[u8]) -> &'a str {
    let bytes = text.as_bytes()[..at].iter().rev();
    let len = bytes
        .take_while(|b| is_name_byte(**b) || marks.contains(b))
        .count();
    &text[at - len..at]
}

/// The length of the name at the start of `text`, with the characters of `marks`.
fn name_len(text: &str, marks: &[u8]) -> usize {
    let bytes = text.bytes();
    bytes
        .take_while(|b| is_name_byte(*b) || marks.contains(b))
        .count()
}

/// Whether `name`, directly in front of a `(`, is operators in a list that takes factor variables
/// (black-box Stata 19.5): it has only their letters and numbers and ends in a time-series
/// operator. `lcd(x)` is `LD.x`, and `obs(x)` is wrong whatever variable has that name.
fn is_operator_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(['l', 'f', 'd', 's']) && has_operator_letters(&name)
}

/// Whether the name at `start` is one of a variable whatever its letters are (black-box Stata 19.5):
/// it stands behind the `-` of a range or, where factor variables go (`fv`), behind an operator
/// and a blank, as in `i. id(x)`.
fn is_own_name(text: &str, start: usize, fv: bool) -> bool {
    let before = text[..start].trim_ascii_end();
    before.ends_with('-') || fv && before.len() < start && before.ends_with('.')
}

/// `text` with the lags of an operator behind its factor-variable operators, when such operators
/// are on both sides of a lag: Stata 19.5 (black-box) reads `i(1)Lo(2).g` as `i(1)o(2)L.g`.
fn with_lags_last(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    let mut at = 0;
    while at < bytes.len() {
        if !is_name_byte(bytes[at]) {
            at += 1;
            continue;
        }
        let (mut factors, mut lags) = (String::new(), String::new());
        // Whether factor operators are in front of a lag, and behind one.
        let (mut is_in_front, mut is_behind) = (false, false);
        let mut was_lag = false;
        let mut end = at;
        while let Some(&b) = bytes.get(end).filter(|b| b.is_ascii_alphanumeric()) {
            let letter = usize::from(!b.is_ascii_digit());
            let digits = bytes[end + letter..].iter();
            let mut len = letter + digits.take_while(|b| b.is_ascii_digit()).count();
            if len == 1 && letter == 1 && bytes.get(end + 1) == Some(&b'(') {
                match bracket_end(bytes, end + 1) {
                    Some(close)
                        if is_operator_group(&text[end..=end], &text[end + 2..close - 1]) =>
                    {
                        len = close - end;
                    }
                    _ => break,
                }
            }
            let part = &text[end..end + len];
            let letter = b.to_ascii_lowercase();
            match letter {
                b'l' | b'f' | b'd' | b's' => {
                    is_in_front |= !factors.is_empty();
                    lags.push_str(part);
                }
                // `L(1)b(2)`, `iL(1)2` and `iLn` are wrong.
                b'b' if factors.is_empty() && !lags.is_empty() && part.len() > 1 => break,
                b'n' | b'0'..=b'9' if was_lag => break,
                b'i' | b'b' | b'c' | b'o' | b'n' | b'0'..=b'9' => {
                    is_behind |= !lags.is_empty();
                    factors.push_str(part);
                }
                _ => break,
            }
            was_lag = b"lfds".contains(&letter);
            end += len;
        }
        if is_in_front && is_behind && bytes.get(end) == Some(&b'.') {
            out.push_str(&text[copied..at]);
            out.push_str(&factors);
            out.push_str(&lags);
            copied = end;
        }
        // The rest of a name is no operator.
        at = end + name_len(&text[end..], b"");
    }
    out.push_str(&text[copied..]);
    out
}

/// The level at the start of the group with the text `inner`: `2` in `(2.g h)`, `2b` in `(2b.g h)`.
fn leading_level(inner: &str) -> Option<&str> {
    let (level, _) = inner.trim_ascii_start().split_once('.')?;
    let letters = level.trim_start_matches(|c: char| c.is_ascii_digit());
    let is_level = letters.len() < level.len()
        && has_operator_letters(&letters.to_ascii_lowercase())
        && !letters.contains(['l', 'L', 'f', 'F', 'd', 'D', 's', 'S']);
    is_level.then_some(level)
}

/// Whether the lower-case `name` has only the letters and numbers of operators.
fn has_operator_letters(name: &str) -> bool {
    let mut before = b' ';
    name.bytes().all(|b| {
        let is_in_bn = b == b'n' && before == b'b';
        before = b;
        is_in_bn || b"ibcolfds".contains(&b) || b.is_ascii_digit()
    })
}

/// Whether the lower-case `name` has only the letters and numbers of operators, those of contrasts
/// (`gw.`, `ar.`, `p.`) included, which Stata 19.5 (black-box) reads in every list.
fn has_contrast_letters(name: &str) -> bool {
    let mut before = b' ';
    name.bytes().all(|b| {
        let is_letter = match b {
            b'n' => before == b'b',
            b'w' => b"aghjpqru".contains(&before),
            b'0'..=b'9' => before != b'e',
            _ => b"abcdefghijlopqrsu".contains(&b),
        };
        before = b;
        is_letter
    })
}

/// Whether Stata 19.5 (black-box) takes `name`, directly in front of a group, for the operators of
/// a contrast, as `gdp`, `pop` and `hour`: with them `gdp()` and `gdp(1.x)` are wrong, although
/// `gdp(x)` is two variables.
fn reads_as_contrast(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(['a', 'g', 'h', 'i', 'j', 'o', 'p', 'q', 'r', 'u', 'w'])
        && has_contrast_letters(&name)
}

/// The same for operators that end in one with a lag, as in `hours`, `sales` and `grad`, behind
/// which every group is wrong unless they are real ones, as in `old(x)`.
fn reads_as_lags(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(['l', 'f', 'd', 's']) && has_contrast_letters(&name)
}

/// The list `text` with the point behind an operator that Stata 19.5 (black-box) does not need: in
/// front of a group, `L(x y)` and `L(1/2)(x y)` are `L.(x y)` and `L(1/2).(x y)`, and where factor
/// variables go (`fv`) also behind numbers, `i(1 2)g` is `i(1 2).g`. There `L2(x)` starts with the
/// name `L2`; elsewhere it is `L2.x`.
fn with_operator_points(text: &str, fv: bool) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 8);
    let mut copied = 0;
    // Where the operator goes on behind its numbers, as in `i(1 2)b(first).g`.
    let mut goes_on_at = None;
    let mut read_to = 0;
    for open in (0..bytes.len()).filter(|at| bytes[*at] == b'(') {
        let Some(end) = bracket_end(bytes, open).filter(|_| open >= read_to) else {
            continue;
        };
        let typed = name_before(text, open, b"");
        if is_own_name(text, open - typed.len(), fv) {
            continue;
        }
        let name = typed.to_ascii_lowercase();
        let inner = &text[open + 1..end - 1];
        let has_numbers = is_ts_number_list(inner);
        let behind = &text[end..];
        let next = &behind[..name_len(behind, b"")];
        let after = behind.as_bytes().get(next.len());
        let goes_on = goes_on_at == Some(open - name.len());
        let point = if !fv {
            let lag = name.trim_start_matches(['i', 'c', 'o']);
            let is_lag = lag.starts_with(['l', 'f', 'd', 's'])
                && lag
                    .bytes()
                    .all(|b| b"lfds".contains(&b) || b.is_ascii_digit());
            let is_in_front = || {
                let group_end = bracket_end(bytes, end).filter(|_| behind.starts_with('('));
                group_end.is_some_and(|at| !matches!(bytes.get(at), Some(b'.' | b'(')))
            };
            match has_numbers {
                true if is_lag
                    || has_operator_letters(&name) && refused_operators_rc(&name) == Some(101) =>
                {
                    is_in_front().then_some(end)
                }
                false if is_lag => Some(open),
                _ => None,
            }
        } else if !has_operator_letters(&name) || name.is_empty() {
            None
        } else if has_numbers || goes_on && is_operator_group(&name, inner) {
            // `b(1)x` and `b(1)x(y)` start with the name `b`, but `b(1)i(x)` does not.
            let takes_numbers = goes_on
                || name.ends_with(['i', 'o', 'l', 'f', 'd', 's'])
                || name.ends_with('b')
                    && after == Some(&b'(')
                    && (reads_as_contrast(next) || reads_as_lags(next));
            read_to = end;
            let goes_on = match after {
                // `iL(1 2)i.g` is `iL(1 2).i.g`.
                Some(b'.') => {
                    let is_other = next.starts_with(['i', 'b', 'c', 'o'])
                        && !next.contains(['l', 'L', 'f', 'F', 'd', 'D', 's', 'S']);
                    !(is_other && name.len() > 1 && is_operator_name(&name))
                }
                Some(b'(') if !next.is_empty() => {
                    let next_end = bracket_end(bytes, end + next.len());
                    is_operator_name(next)
                        || next_end.is_some_and(|at| {
                            is_operator_group(next, &text[end + next.len() + 1..at - 1])
                        })
                }
                _ => false,
            };
            goes_on_at = goes_on.then_some(end);
            (takes_numbers && !goes_on).then_some(end)
        } else {
            let has_names = !inner.bytes().all(is_ts_number_byte);
            (is_operator_name(&name) && has_names && !behind.starts_with('.')).then_some(open)
        };
        if let Some(point) = point {
            out.push_str(&text[copied..point]);
            // A level or one letter in front of the first name is an operator of the whole group
            // too: with `L(L.x y)` in such a list Stata 19.5 (black-box) stores `L3.x L2.y`.
            if fv && point == open {
                let first = inner.trim_ascii_start();
                match first.as_bytes() {
                    [digit, ..] if digit.is_ascii_digit() => {
                        let level = leading_level(inner).unwrap_or_default();
                        let start = out.len() - name.len();
                        if first.len() < inner.len() {
                            // `L( 2.g)` is `L2.(2.g)`.
                            let is_number = level.bytes().all(|b| b.is_ascii_digit());
                            out.push_str(if is_number { level } else { "" });
                        } else if !level.is_empty() {
                            // `iL(2b.g h)` is `2bL.(2b.g h)`, and `obL(2.g)` is `2bL.(2.g)`.
                            let letters = level.trim_start_matches(|c: char| c.is_ascii_digit());
                            let has_base = letters.eq_ignore_ascii_case("b");
                            let operators = out.split_off(start);
                            // `cL(2bn.g h)` is `L.(2bn.g h)`: the level is that of `g` only.
                            let is_own = letters.len() > 1 && name.contains(['l', 'f', 'd', 's']);
                            if !is_own {
                                out.push_str(level);
                            }
                            out.push_str(match has_base || name[1..].starts_with('b') {
                                _ if is_own && !name[1..].starts_with('i') => {
                                    operators.trim_start_matches(['c', 'C', 'o', 'O'])
                                }
                                true => Some(operators.trim_start_matches(['i', 'I', 'o', 'O']))
                                    .filter(|lags| !lags.starts_with(|c: char| c.is_ascii_digit()))
                                    .unwrap_or(&operators),
                                false => &operators,
                            });
                            if out[..start].ends_with(')') {
                                out.insert(start, 'i');
                            }
                        }
                    }
                    [b'o' | b'O', b'.', ..] => out.push('c'),
                    [letter, b'.', ..] => out.push(char::from(*letter)),
                    _ => {}
                }
            }
            out.push('.');
            copied = point;
        }
    }
    out.push_str(&text[copied..]);
    if fv { with_lags_last(&out) } else { out }
}

/// The most groups the list reader takes inside each other.
const MAX_GROUP_DEPTH: usize = 3000;

/// Whether the groups of `text` are not nested too deeply: where factor variables and lags go
/// (`fv_ts`), 15 groups with a lag operator may be inside each other (black-box Stata 19.5).
fn check_nesting(text: &str, fv_ts: bool) -> Result<(), SessionError> {
    // Whether each open group counts, and whether it is one of an operator with a lag, `L(1 2)`.
    let mut open: Vec<(bool, bool)> = Vec::new();
    let mut lags = 0;
    // The end of the last group, and whether it belongs to an operator with a lag.
    let mut closed = (0, false);
    for (at, b) in text.bytes().enumerate() {
        if b == b'(' {
            // The operator of `L.(`, `L(` and `L(1 2)i(1).(`.
            let end = at - usize::from(text[..at].ends_with('.'));
            let name = name_before(text, end, b"").to_ascii_lowercase();
            let start = end - name.len();
            let goes_on = closed.1 && [".", ""].contains(&&text[closed.0..start]);
            let has_lag =
                has_operator_letters(&name) && (name.contains(['l', 'f', 'd', 's']) || goes_on);
            let counts = has_lag && operator_group_end(text, at).is_none();
            lags += usize::from(counts);
            open.push((counts, has_lag && !counts));
            if fv_ts && lags > 15 {
                return Err(SessionError::runtime(103, "too many operators"));
            }
            if open.len() > MAX_GROUP_DEPTH {
                return Err(SessionError::runtime(1000, "system limit exceeded"));
            }
        } else if b == b')'
            && let Some((counts, has_lag)) = open.pop()
        {
            lags -= usize::from(counts);
            closed = (at + 1, has_lag);
        }
    }
    Ok(())
}

/// Whether `text` is a list of numbers, as in `L(1 2/4)`.
fn is_ts_number_list(text: &str) -> bool {
    text.bytes().all(is_ts_number_byte) && text.contains(|c: char| c.is_ascii_digit())
}

/// Whether the group behind `name` with the text `inner` is one of an operator, as in `i(1 2).g`
/// and `ib(last).g`, and not a word of its own, as in `x(y)i.g` (black-box Stata 19.5).
fn is_operator_group(name: &str, inner: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let inner = inner.trim_ascii();
    let is_level = matches!(inner, "first" | "last" | "freq" | "none") && name.ends_with('b');
    // `o1(2)` starts with a name, `1(2)` cannot.
    let is_name = name.ends_with(|c: char| c.is_ascii_digit())
        && name.starts_with(|c: char| c.is_ascii_alphabetic());
    // `ib(1)` and `ib(#2)` have a level, `ib(1 2)` and `ic(1)` start with a name.
    let is_number = |b: u8| is_ts_number_byte(b) || b == b'#';
    let takes_numbers = match name.bytes().last() {
        Some(b'b') => !inner.contains([' ', '/']),
        last => !matches!(last, Some(b'c' | b'n')),
    };
    has_operator_letters(&name)
        && !is_name
        && (is_level || takes_numbers && inner.bytes().all(is_number))
}

/// Where the operator with the group at `open` ends, as in `i(1 2)b1.g`, if it is one.
fn operator_group_end(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = bracket_end(bytes, open)?;
    if !is_operator_group(name_before(text, open, b""), &text[open + 1..at - 1]) {
        return None;
    }
    loop {
        at += name_len(&text[at..], b"");
        match bytes.get(at) {
            Some(b'(') => at = bracket_end(bytes, at)?,
            Some(b'.') => return Some(at),
            _ => return None,
        }
    }
}

/// Whether the word with the group at `open` is refused whatever its names are (black-box Stata
/// 19.5): `x(y)(z)`, although `x-y(z)(w)` is not, `x(y).(z)`, `i()`, and with lags (`ts`) `L()` and
/// `L(x).y`.
fn is_refused_group(text: &str, open: usize, ts: bool) -> bool {
    let bytes = text.as_bytes();
    let name = name_before(text, open, b"*?~");
    let Some(end) = bracket_end(bytes, open).filter(|_| !name.is_empty()) else {
        return false;
    };
    let is_operator = operator_group_end(text, open).is_some();
    let is_empty = text[open + 1..end - 1].trim_ascii().is_empty();
    let behind = &text[end..];
    let start = open - name.len();
    let is_own = is_own_name(text, start, true);
    // `i. id()` and `x-id()` are `i.id` and `x-id`.
    if is_empty && is_own {
        return false;
    }
    if !is_own && reads_as_lags(name) && !is_operator_name(name) {
        return true;
    }
    if is_operator_name(name) && (is_empty || behind.starts_with('.')) {
        return ts && (is_empty || !is_operator);
    }
    // The number in `i(2.g h)` is read as one of the operator `i`.
    let level = leading_level(&text[open + 1..end - 1]);
    let has_number = level.is_some_and(|level| level.bytes().all(|b| b.is_ascii_digit()));
    let is_contrast = !is_own && reads_as_contrast(name);
    let is_base = || {
        let lower = name.to_ascii_lowercase();
        !is_own && lower.ends_with('b') && has_operator_letters(&lower)
    };
    if is_contrast && (is_empty || has_number)
        || has_number && text[..start].ends_with('.') && is_base()
    {
        return true;
    }
    let is_range = text[..start].ends_with('-');
    behind.starts_with('(') && !is_range || behind.starts_with(".(") && !is_operator
}

/// `word`, the first of several that Stata 19.5 (black-box) reads as one because a `#` follows in
/// them: `x(y)i.g#c.z` is `i.x y i.g#c.z` and `L.(c.x y)i.g#h` is `L.x iL.y i.g#i.h`. Omitted
/// levels count for nothing in it: `o1.x(y)#z` is `i.x i.y#i.z`.
fn as_factor(word: &str) -> String {
    let name = base_name(word);
    let operators = &word[..word.len() - name.len()];
    if has_top_level_hash(word)
        || !operators.is_empty() && parse_piece_ops(operators, word).is_err()
    {
        return word.to_string();
    }
    let (factor, lags) = split_fv_ts_ops(operators);
    let factor = factor.trim_end_matches('.');
    // `Lo.x` is `L.x` here, and `Lo1.x` is `iL.x`.
    let is_plain = |c: char| "coCO".contains(c);
    if let Some(at) = lags.find(is_plain) {
        let has_level = lags[at + 1..].starts_with(|c: char| c.is_ascii_digit());
        let behind = lags[at + 1..].trim_start_matches(|c: char| c.is_ascii_digit());
        let lags = format!("{}{}", &lags[..at], behind.replace(is_plain, ""));
        let operator = if has_level { "i" } else { "c" };
        return format!("{operator}.{lags}{name}");
    }
    let without_points = |text: &str| text.replace('.', "");
    match group_words(name) {
        Some(words) if factor.is_empty() => {
            let words: Vec<String> = words.iter().map(|word| as_factor(word)).collect();
            return format!("{operators}({})", words.join(" "));
        }
        None if factor.is_empty() => return format!("i.{word}"),
        _ => {}
    }
    if is_non_cat_fv_op(&without_points(factor)) {
        return format!("c.{lags}{name}");
    }
    if !factor.bytes().any(|b| b.eq_ignore_ascii_case(&b'o')) {
        return word.to_string();
    }
    let mut kept = String::with_capacity(word.len());
    let (mut has_levels, mut has_omitted) = (false, false);
    let mut rest = factor;
    while let Some(first) = rest.chars().next() {
        let argument = &rest[first.len_utf8()..];
        let len = match argument.starts_with('(') {
            true => bracket_end(argument.as_bytes(), 0).unwrap_or(argument.len()),
            false => argument.bytes().take_while(u8::is_ascii_digit).count(),
        };
        let item = &rest[..first.len_utf8() + len];
        has_levels |= first.is_ascii_digit() || first.eq_ignore_ascii_case(&'i') && len > 0;
        match first {
            'o' | 'O' if has_levels && len > 0 => {
                kept.push('i');
                kept.push_str(&argument[..len]);
            }
            'o' | 'O' => has_omitted = true,
            _ => kept.push_str(item),
        }
        rest = &rest[item.len()..];
    }
    let parts: Vec<&str> = kept.split('.').filter(|part| !part.is_empty()).collect();
    let factor = match parts.is_empty() && has_omitted {
        true => "i".to_string(),
        false => parts.join("."),
    };
    format!("{factor}.{lags}{name}")
}

/// `text`, a list that takes factor variables, with a blank where Stata 19.5 (black-box) starts a
/// new word without one: behind a group, as in `(x)y`, and in front of a group that is not part of
/// an operator, as in `x-y(z)`. The operator before a blank is one of the name behind it, `i. x`,
/// and of nothing else: `i. (x y)` and `i. g#h` have an operator without a name, which
/// `i.g#c. h` has not.
fn separate_groups(text: &str, ts: bool) -> String {
    let bytes = text.as_bytes();
    // Whether a `#` follows in the glued words behind the group at `at`.
    let has_interaction = |at: usize| {
        let mut depth = 0usize;
        for b in &bytes[at..] {
            match b {
                b'(' => depth += 1,
                b')' if depth == 0 => return false,
                b')' => depth -= 1,
                b'#' if depth == 0 => return true,
                _ if depth == 0 && b.is_ascii_whitespace() => return false,
                _ => {}
            }
        }
        false
    };
    let mut out = String::with_capacity(text.len() + 8);
    // Where the word starts in `out`, and those of the groups around it; whether its operator has
    // a blank behind it.
    let mut word = 0;
    let mut outer = Vec::new();
    let mut has_blank = false;
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let before = at.checked_sub(1).map(|at| bytes[at]);
        let ends_name = before.is_some_and(|b| is_name_byte(b) || b"*?~".contains(&b));
        let starts_word = before == Some(b')') && (is_name_byte(bytes[at]) || "(*?~".contains(c))
            || c == '(' && ends_name;
        if c.is_ascii_whitespace() {
            at = blanks_end(bytes, at);
            let is_joined = match out.bytes().last() {
                Some(b'#') => true,
                Some(b'.') if has_top_level_hash(&out[word..]) => true,
                // `g#h # x` is one interaction, `g # h` is none.
                _ if bytes.get(at) == Some(&b'#') => has_top_level_hash(&out[word..]),
                Some(b'.') => {
                    let len = name_len(&text[at..], b"*?~-");
                    has_blank = len > 0 && !matches!(bytes.get(at + len), Some(b'.' | b'#'));
                    has_blank
                }
                _ => false,
            };
            if !is_joined {
                out.push(' ');
                (word, has_blank) = (out.len(), false);
            }
            continue;
        }
        if c == '(' && ends_name {
            let name = name_before(text, at, b"");
            let is_own = has_blank || is_own_name(text, at - name.len(), true);
            // `L(q).x` is r(101) where no lags go.
            let lag_end = || {
                let end = bracket_end(bytes, at)?;
                let is_lag = is_operator_name(name);
                let is_empty = text[at + 1..end - 1].trim_ascii().is_empty();
                (!ts && is_lag && (is_empty || bytes.get(end) == Some(&b'.'))).then_some(end)
            };
            let end = operator_group_end(text, at).or_else(lag_end);
            if let Some(end) = end.filter(|_| !is_own) {
                out.push_str(&text[at..end]);
                at = end;
                continue;
            }
            // `L(1.x` is one word too, and so is `obs(x`, which has no operator Stata knows.
            let starts_name = text[at + 1..].starts_with(|c: char| c.is_alphabetic() || c == '_');
            let is_open = bracket_end(bytes, at).is_none()
                && !is_own
                && reads_as_lags(name)
                && (text[at..].contains('.')
                    || starts_name && (!ts || parse_piece_ops(name, name).is_err()));
            if is_open || is_refused_group(text, at, ts) {
                out.push_str(&text[at..]);
                break;
            }
            if !has_blank && !out[word..].contains('-') && has_interaction(at) {
                let factor = as_factor(&out[word..]);
                out.replace_range(word.., &factor);
            }
        }
        if c == '('
            && before == Some(b'.')
            && let Some(end) = bracket_end(bytes, at)
            && bytes.get(end) != Some(&b'#')
            && has_interaction(at)
        {
            let group = separate_groups(&text[at + 1..end - 1], ts);
            let factor = as_factor(&format!("{}({group})", &out[word..]));
            out.replace_range(word.., &factor);
            at = end;
            continue;
        }
        if starts_word {
            out.push(' ');
            (word, has_blank) = (out.len(), false);
        }
        out.push(c);
        match c {
            '(' => {
                outer.push(word);
                (word, has_blank) = (out.len(), false);
            }
            ')' => (word, has_blank) = (outer.pop().unwrap_or(word), false),
            _ => {}
        }
        at += c.len_utf8();
    }
    out
}

/// The words of the list `text`, which takes no factor variables, with a blank between them, or
/// the error of the first that is none (black-box Stata 19.5): `(x y)z` and `x-y(z)` are `x y z`,
/// and a word that is only an operator (`i.`) counts for nothing. r(101): not in such a list.
fn read_list(
    session: &StataSession,
    text: &str,
    ts: bool,
    is_found: &impl Fn(&str) -> bool,
) -> Result<String, SessionError> {
    let bytes = text.as_bytes();
    let mut words = String::with_capacity(text.len());
    let mut in_group = false;
    let mut at = 0;
    loop {
        at = blanks_end(bytes, at);
        let Some(&first) = bytes.get(at) else {
            break;
        };
        let rest = &text[at..];
        let refused = |rc| Err(invalid_word(rc, rest));
        if matches!(first, b'(' | b')') {
            if in_group == (first == b'(') {
                return refused(101);
            }
            in_group = !in_group;
            at += 1;
            continue;
        }
        let len = name_len(rest, b"*?~");
        let has_operator = match rest.as_bytes().get(len) {
            Some(b'(') => len > 0,
            Some(b'.') => len > 0 || rest.starts_with(".."),
            _ => false,
        };
        if has_operator && !ts || rest.starts_with('#') {
            return refused(101);
        }
        let (len, names_nothing) = if has_operator {
            time_series_word_len(session, rest)?
        } else {
            let (len, is_range) =
                listed_name_len(rest, is_found).map_err(|rc| invalid_word(rc, rest))?;
            match rest.as_bytes().get(len) {
                None | Some(b' ' | b'\t' | b'\r' | b'\n' | b')') => {}
                Some(b'(') if is_range => {}
                Some(b'#') => return refused(101),
                Some(_) => return refused(198),
            }
            (len, false)
        };
        if !names_nothing {
            words.push(' ');
            words.push_str(&rest[..len]);
        }
        at += len;
    }
    match in_group {
        true => Err(invalid_word(198, text)),
        false => Ok(words),
    }
}

/// The length of the name, the name pattern or the range at the start of `text`, and whether it is
/// a range, or the return code when there is none (black-box Stata 19.5). The bounds of a range
/// are looked up one after the other, each before the text behind it is read: `nosuch--y`, `x-1`.
fn listed_name_len(text: &str, is_found: &impl Fn(&str) -> bool) -> Result<(usize, bool), i32> {
    let starts_name = |c: char| c.is_alphabetic() || "_*?~".contains(c);
    let len = name_len(text, b"*?~");
    let first = &text[..len];
    if !first.starts_with(starts_name) || is_refused_pattern(first) || ends_list(first) {
        return Err(198);
    }
    let missing_rc = || match new_variable_type(first) {
        // `int x` is for new variables.
        Ok(Some(_)) => 101,
        _ if ["alias", "_skip"].contains(&first) => 101,
        _ => 111,
    };
    if !is_found(first) {
        return Err(missing_rc());
    }
    let Some(behind) = text[len..].strip_prefix('-') else {
        return Ok((len, false));
    };
    let last = &behind[..name_len(behind, b"*?~")];
    let len = len + 1 + last.len();
    let range = &text[..len];
    if !last.starts_with(starts_name) || is_refused_pattern(range) || text[len..].starts_with('.') {
        return Err(198);
    }
    if !is_found(range) {
        return Err(111);
    }
    Ok((len, true))
}

/// Whether `word` mixes name patterns that Stata 19.5 does not take together (black-box): a range
/// has no `*`, `?` or `~` in its bounds and does not start at `_all`, and `~` does not go with the
/// others.
fn is_refused_pattern(word: &str) -> bool {
    let has = |pattern: &str| word.bytes().any(|b| pattern.as_bytes().contains(&b));
    has("-") && has("*?~") || has("~") && has("*?") || word.starts_with("_all-")
}

/// The length of the word with operators at the start of `text` in a list that takes time-series
/// operators only, and whether it is only operators, as `i.` and `L.()` are (black-box Stata
/// 19.5). The names behind the last point are read first: one that is not found is r(111) and a
/// string variable r(109). Then factor variables are r(101) for `i.x`, `o.x` and `b1.x`, and r(198)
/// for `c.x`, `1.x`, `L.x#c.y` and `x(y)`.
fn time_series_word_len(session: &StataSession, text: &str) -> Result<(usize, bool), SessionError> {
    let bytes = text.as_bytes();
    let is_end = |at: usize| {
        let b = bytes.get(at);
        b.is_none_or(|b| b.is_ascii_whitespace() || *b == b')')
    };
    let mut depth = 0usize;
    let mut names_at = name_len(text, b"*?~");
    let mut word_end = text.len();
    for (at, b) in bytes.iter().enumerate() {
        match b {
            _ if depth == 0 && is_end(at) => {
                word_end = at;
                break;
            }
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'.' if depth == 0 => names_at = at + 1,
            _ => {}
        }
    }
    if depth > 0 {
        return Err(invalid_word(198, text));
    }
    let in_group = bytes.get(names_at) == Some(&b'(');
    // `i.g(y)c.x` goes wrong at its first bracket and `L.(x)y` behind it, whatever the names are.
    // Numbers in the first brackets are read, and what is behind them later.
    // `i(1 2)x(y)` is r(101) once the names in its last brackets are found.
    if in_group
        && let Some(end) = bracket_end(bytes, names_at)
        && is_ts_number_list(&text[names_at + 1..end - 1])
        && let Some(open) = text[end..word_end].rfind('(')
        && text[..word_end].ends_with(')')
    {
        let names = text[end + open..word_end].trim_matches(['(', ')']);
        for name in names.split_ascii_whitespace() {
            resolve_var_abbrev(session, name)?;
        }
        let rc = refused_operators_rc(&text[..names_at]).unwrap_or(198);
        return Err(invalid_word(rc, text));
    }
    let has_names = match text[..names_at].find('(') {
        Some(open) => {
            bracket_end(bytes, open).is_some_and(|end| !is_ts_number_list(&text[open + 1..end - 1]))
        }
        None => in_group && bracket_end(bytes, names_at).is_some_and(|end| !is_end(end)),
    };
    if has_names {
        return Err(invalid_word(198, text));
    }
    let mut refused_rc = refused_operators_rc(&text[..names_at]);
    let operators = ts_operators(&text[..names_at]);
    let mut rest = split_fv_ts_ops(&text[..names_at]).1;
    while let Some(open) = rest.find('(') {
        let Some(end) = bracket_end(rest.as_bytes(), open) else {
            break;
        };
        // The numbers are read before the name, and whether they suit the operator behind it.
        let is_ts = rest[..open].ends_with(|c: char| "LFDS".contains(c.to_ascii_uppercase()));
        if is_ts && ts_numbers(&rest[open + 1..end - 1]).is_none() {
            return Err(invalid_word(198, text));
        }
        rest = &rest[end..];
    }
    if refused_rc.is_none()
        && operators.contains('(')
        && (n_ts_number_lists(&operators) > 1 || expand_ts_ops(&operators).is_none())
    {
        if in_group {
            return Err(invalid_word(198, text));
        }
        refused_rc = Some(198);
    }
    let mut at = names_at + usize::from(in_group);
    let mut names_nothing = true;
    loop {
        if in_group {
            at = blanks_end(bytes, at);
        }
        if is_end(at) {
            let end = at + usize::from(in_group);
            return match in_group && !is_end(end) {
                true => Err(invalid_word(refused_rc.unwrap_or(198), text)),
                false => Ok((end, names_nothing)),
            };
        }
        // A name in the group may have operators of its own.
        let own = &text[at..at + name_len(&text[at..], b".")];
        let own = &own[..own.rfind('.').map_or(0, |point| point + 1)];
        at += own.len();
        let refused_rc = refused_rc.or_else(|| refused_operators_rc(own));
        let len = name_len(&text[at..], b"~");
        let name = &text[at..at + len];
        // It has one point, and no numbers in brackets: `L.(L2D.x)`, not `L.(L2.D.x)`.
        let is_name = name.starts_with(|c: char| c.is_alphabetic() || c == '_' || c == '~');
        let has_more_points = own.matches('.').count() > 1;
        let has_numbers = bytes.get(at + len) == Some(&b'(') && ts_only(name);
        if !is_name || has_more_points || in_group && has_numbers {
            let is_pattern = is_name && name.contains('~');
            return Err(invalid_word(if is_pattern { 111 } else { 198 }, text));
        }
        let name = match name.contains('~') {
            true => {
                let rules = VarlistRules {
                    ts: false,
                    fv: false,
                };
                let mut names = expand_varlist_tagged(session, name, rules)?;
                names.pop().map(|(name, _)| name).unwrap_or_default()
            }
            false => resolve_var_abbrev(session, name)?,
        };
        if is_string_variable(session, &name) {
            return Err(SessionError::runtime(109, "string variables not allowed"));
        }
        if let Some(rc) = refused_rc.or((!is_end(at + len)).then_some(198)) {
            return Err(invalid_word(rc, text));
        }
        at += len;
        names_nothing = false;
        if !in_group {
            return Ok((at, names_nothing));
        }
    }
}

/// Whether `name` could be time-series operators, as `L` and `L2D`.
fn ts_only(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.all(|b| b.is_ascii_digit() || b"LFDS".contains(&b.to_ascii_uppercase()))
}

/// The return code of the operators `text` where only time-series operators may stand, which are
/// `None`.
fn refused_operators_rc(text: &str) -> Option<i32> {
    let mut rest = text;
    while rest.starts_with(['L', 'l', 'F', 'f', 'D', 'd', 'S', 's']) {
        let numbers = &rest[1..];
        rest = match numbers.starts_with('(') {
            true => &numbers[bracket_end(numbers.as_bytes(), 0).unwrap_or(numbers.len())..],
            false => numbers,
        };
        rest = rest.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
    }
    match rest.bytes().next() {
        None => None,
        Some(b'i' | b'I' | b'b' | b'B' | b'o' | b'O') => Some(101),
        Some(b'.') if rest.bytes().all(|b| b == b'.') => None,
        Some(_) => Some(198),
    }
}

/// The return code for `term`, whose name is not found, in a list that takes factor variables
/// (black-box Stata 19.5): r(198) where no name can stand. `None`: it is just not found.
fn malformed_term_rc(term: &str, is_found: &impl Fn(&str) -> bool) -> Option<i32> {
    let pieces = split_top_hash_pieces(term);
    for (i, piece) in pieces.iter().enumerate() {
        let name = base_name(piece);
        if let Some(words) = group_words(name) {
            let mut errors = words.iter().filter_map(|word| {
                match ends_list(word) || word.starts_with(['=', '[']) {
                    true => Some(132),
                    false => malformed_term_rc(word, is_found),
                }
            });
            if let Some(rc) = errors.next() {
                return Some(rc);
            }
            continue;
        }
        match listed_name_len(name, is_found) {
            Err(rc) => return Some(rc),
            Ok((len, is_range)) if len < name.len() || is_range && i + 1 < pieces.len() => {
                return Some(198);
            }
            Ok(_) => {}
        }
    }
    None
}

// =============================================================================================
// marksample / markout / mark
// =============================================================================================

fn strip_keyword<'a>(text: &'a str, keyword: &str) -> &'a str {
    let t = text.trim();
    t.strip_prefix(keyword).map_or(t, str::trim)
}

/// Per-observation `if`/`in`/weight selection (`zeroweight` keeps zero weights), intersected with
/// the rows of the current `byable(recall)` group when `apply_by_range == true`.
pub(crate) fn base_mark_selection(
    session: &StataSession,
    if_text: &str,
    in_text: &str,
    weight: &str,
    exp_text: &str,
    zeroweight: bool,
    apply_by_range: bool,
) -> Result<crate::commands::RowSelection, SessionError> {
    let if_expr = strip_keyword(if_text, "if");
    let in_range = strip_keyword(in_text, "in");
    let range = if in_range.is_empty() {
        None
    } else {
        Some(crate::commands::parse_in_range(in_range)?)
    };
    let if_ast = if if_expr.is_empty() {
        None
    } else {
        check_whole_expression(session, if_expr, true)?;
        Some(parse_expr(&native_expression(session, if_expr)?)?)
    };
    // Black-box Stata 19.5: a caller may have abbreviated the type, as in `local weight fw`, and
    // left out the `=` of `exp`.
    let weight = weight.trim();
    let clause = match exp_text.trim_start().starts_with('=') {
        true => format!("{weight}{exp_text}"),
        false => format!("{weight}={exp_text}"),
    };
    let clause = weight_clause(&clause).filter(|clause| !clause.exp.trim().is_empty());
    if clause.is_none() && !weight.is_empty() {
        return Err(SessionError::syntax(format!("{weight} invalid weight")));
    }
    let weight = clause.as_ref().map_or("", |clause| clause.kind);
    let wexp = clause.as_ref().map_or("", |clause| clause.exp.trim());
    let weight_ast = if wexp.is_empty() {
        None
    } else {
        check_whole_expression(session, wexp, false)?;
        Some(parse_expr(&native_expression(session, wexp)?)?)
    };
    let group = match apply_by_range {
        true => crate::runtime::ado_spine::rows_of_by_group(session)?,
        false => None,
    };
    let n = session.dataset().n_obs();
    if n == 0 && range.is_none() {
        return Ok(crate::commands::RowSelection::Range(0, 0));
    }
    let sel = crate::commands::eval_row_selection_in_group(
        session,
        if_ast.as_ref(),
        range.as_ref(),
        group,
    )?;
    if let Some(ast) = weight_ast {
        // The whole column at once, unless only a small `by` group is asked for.
        let weights = (sel.count() > n / 8)
            .then(|| eval_numeric_bound(&ast, session))
            .flatten();
        let mut kept = Vec::new();
        let mut err: Option<SessionError> = None;
        sel.for_each_row(|row| {
            if err.is_some() {
                return;
            }
            // Black-box Stata 19.5: only importance weights may be negative, and frequency
            // weights are whole numbers.
            let weight_of_row = match &weights {
                Some(weights) => Ok(weights[row]),
                None => eval_expr(&ast, session, Some(row)).and_then(|v| v.as_num()),
            };
            match weight_of_row {
                Ok(StataNum::Finite(w)) if w < 0.0 && weight != "iweight" => {
                    let message = "negative weights encountered";
                    err = Some(SessionError::runtime(402, message));
                }
                Ok(StataNum::Finite(w)) if w.fract() != 0.0 && weight == "fweight" => {
                    let message = "may not use noninteger frequency weights";
                    err = Some(SessionError::runtime(401, message));
                }
                Ok(StataNum::Finite(w)) if w != 0.0 || zeroweight => kept.push(row),
                Ok(_) => {}
                Err(e) => err = Some(e),
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        return Ok(if kept.is_empty() {
            crate::commands::RowSelection::Range(0, 0)
        } else {
            crate::commands::RowSelection::Vec(kept)
        });
    }
    Ok(sel)
}

/// `true` when `value` marks an observation out: any missing value, or with `sysmissok` only
/// an extended missing value (`.a`-`.z`; system missing `.` is acceptable).
fn marks_out(value: &StataValue, sysmissok: bool) -> bool {
    match value {
        StataValue::Numeric(number) => number_marks_out(*number, sysmissok),
        other => other.is_missing(),
    }
}

/// [`marks_out`] for a number.
fn number_marks_out(number: StataNum, sysmissok: bool) -> bool {
    match number {
        StataNum::Missing(tag) => !sysmissok || tag != crate::session::StataMissing::Dot,
        StataNum::Finite(_) => false,
    }
}

/// Hand the cells of `$column` to `$numbers` or, where they are strings, to `$strings`, which gets
/// whether the string of a row is empty.
macro_rules! with_cells {
    ($column:expr, $numbers:expr, $strings:expr) => {
        match $column {
            ColumnData::Byte(cells) => $numbers(cells),
            ColumnData::Int(cells) => $numbers(cells),
            ColumnData::Long(cells) => $numbers(cells),
            ColumnData::Float(cells) => $numbers(cells),
            ColumnData::Double(cells) => $numbers(cells),
            ColumnData::Str(cells) => $strings(&|row| cells.is_row_empty(row)),
            ColumnData::StrL(cells) => $strings(&|row| cells[row].is_empty()),
        }
    };
}

/// Clear `mask` where the value of `column` marks out. `mask[0]` belongs to observation `first`.
fn unmark_missing_cells(column: &ColumnData, mask: &mut [bool], first: usize, sysmissok: bool) {
    fn numbers<P: PackedNum>(
        cells: &PackedCol<P>,
        mask: &mut [bool],
        first: usize,
        sysmissok: bool,
    ) {
        if !cells.has_missing() {
            return;
        }
        let cells = mask.iter_mut().zip(&cells.as_slice()[first..]);
        if sysmissok {
            cells.for_each(|(on, cell)| *on = *on && !number_marks_out(cell.to_stata_num(), true));
        } else {
            cells.for_each(|(on, cell)| *on &= !cell.is_missing());
        }
    }
    fn strings(mask: &mut [bool], first: usize, is_empty: &dyn Fn(usize) -> bool) {
        for (row, on) in mask.iter_mut().enumerate() {
            *on = *on && !is_empty(first + row);
        }
    }
    with_cells!(
        column,
        |cells| numbers(cells, mask, first, sysmissok),
        |is_empty| strings(mask, first, is_empty)
    );
}

/// Remove the `rows` where the value of `column` marks out.
fn remove_missing_cells(column: &ColumnData, rows: &mut Vec<usize>, sysmissok: bool) {
    fn numbers<P: PackedNum>(cells: &PackedCol<P>, rows: &mut Vec<usize>, sysmissok: bool) {
        if cells.has_missing() {
            rows.retain(|&row| !number_marks_out(cells[row].to_stata_num(), sysmissok));
        }
    }
    with_cells!(
        column,
        |cells| numbers(cells, rows, sysmissok),
        |is_empty: &dyn Fn(usize) -> bool| rows.retain(|&row| !is_empty(row))
    );
}

/// Whether each of the observations `rows` holds a number other than 0 and missing.
fn nonzero_cells(column: &ColumnData, rows: std::ops::Range<usize>) -> Vec<bool> {
    fn numbers<P: PackedNum>(cells: &PackedCol<P>, rows: std::ops::Range<usize>) -> Vec<bool> {
        let is_on = |cell: &P| matches!(cell.to_stata_num(), StataNum::Finite(x) if x != 0.0);
        cells.as_slice()[rows].iter().map(is_on).collect()
    }
    with_cells!(
        column,
        |cells| numbers(cells, rows.clone()),
        |_: &dyn Fn(usize) -> bool| vec![false; rows.len()]
    )
}

/// Resolve markout terms into the plain / time-series terms to evaluate, BEFORE anything is
/// evaluated or written: factor-variable operators (including numeric levels `2001b.yr`,
/// `1.g`, `0bL.g`, `co.x`, `L.i.g`, `L(1/2).c.x`) are stripped while keeping/expanding all
/// time-series operators, categorical FV or TS operators on string variables are rejected
/// with `r(109)`, and malformed operators are `r(198)` with the marker untouched.
fn has_balanced_parens(text: &str) -> bool {
    let mut depth = 0usize;
    for c in text.chars() {
        match c {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    depth == 0
}

fn resolve_markout_terms_opt(
    session: Option<&StataSession>,
    terms: &[String],
) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::new();
    for term in terms {
        if !has_balanced_parens(term) {
            return Err(SessionError::runtime(
                198,
                format!("{term}: invalid time-series operator"),
            ));
        }
        for piece in split_top_hash_pieces(term) {
            if !has_balanced_parens(piece) {
                return Err(SessionError::runtime(
                    198,
                    format!("{piece}: invalid time-series operator"),
                ));
            }
            let Some(dot) = last_top_dot(piece) else {
                if let Some(sess) = session
                    && sess.dataset().variable(piece).is_none()
                {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {piece} not found"),
                    ));
                }
                out.push(piece.to_string());
                continue;
            };
            let (ops, var) = (&piece[..dot], &piece[dot + 1..]);
            let (_has_fv, has_cat_fv, has_ts, ts_list) = parse_piece_ops(ops, piece)?;
            if let Some(sess) = session {
                let var_meta = sess.dataset().variable(var).ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {var} not found"))
                })?;
                if var_meta.storage_type().is_string() {
                    if has_cat_fv {
                        return Err(SessionError::runtime(
                            109,
                            format!(
                                "{var}: factor-variable operators not allowed on string variables"
                            ),
                        ));
                    }
                    if has_ts {
                        return Err(SessionError::runtime(
                            109,
                            format!("{var}: time-series operators not allowed on string variables"),
                        ));
                    }
                }
                // Black-box Stata 19.5: needs `tsset` also if no observation is marked.
                if has_ts {
                    crate::dataset::ts_ops::resolve_layout(sess.dataset())?;
                }
            }
            if !has_ts {
                out.push(var.to_string());
            } else {
                for ts in ts_list {
                    if ts.is_empty() {
                        out.push(var.to_string());
                    } else {
                        out.push(format!("{ts}.{var}"));
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
fn resolve_markout_terms(terms: &[String]) -> Result<Vec<String>, SessionError> {
    resolve_markout_terms_opt(None, terms)
}

fn resolve_markout_terms_checked(
    session: &StataSession,
    terms: &[String],
) -> Result<Vec<String>, SessionError> {
    resolve_markout_terms_opt(Some(session), terms)
}

/// Clear `mask` rows where any term of `terms` is missing (`strok`: empty strings are missing;
/// otherwise any string variable marks every observation out; `sysmissok`: only extended
/// missing values mark out numeric terms). Time-series operators inside factor-variable
/// interactions (`c.L.x#c.z`) are evaluated, so a lag across a calendar gap marks out.
///
/// `mask[0]` belongs to observation `first`.
fn markout_terms(
    session: &StataSession,
    mask: &mut [bool],
    first: usize,
    terms: &[String],
    strok: bool,
    sysmissok: bool,
) -> Result<(), SessionError> {
    for term in terms {
        let plain = !term.contains('.') && !term.contains('#');
        if plain {
            let var = session
                .dataset()
                .variable(term)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {term} not found")))?;
            if var.storage_type().is_string() && !strok {
                mask.fill(false);
            } else {
                unmark_missing_cells(var.data(), mask, first, sysmissok);
            }
            continue;
        }
        if term.contains('#')
            || last_top_dot(term)
                .is_some_and(|d| parse_piece_ops(&term[..d], term).is_ok_and(|(fv, _, _, _)| fv))
        {
            let pieces = resolve_markout_terms_checked(session, std::slice::from_ref(term))?;
            markout_terms(session, mask, first, &pieces, strok, sysmissok)?;
            continue;
        }
        let ast = parse_expr(term)?;
        // Without a marked observation nothing is evaluated, so nothing fails either.
        if !mask.contains(&true) {
            continue;
        }
        if let Expr::TsVar { chain, var } = &ast {
            let shifted = BoundTsRef::bind(session.dataset(), chain, var)?;
            let shifted = shifted_reader(session, &shifted);
            let mut values = [0.0; 64];
            for (block, marks) in mask.chunks_mut(64).enumerate() {
                let values = &mut values[..marks.len()];
                shifted.fill(first + block * 64, values);
                for (slot, value) in marks.iter_mut().zip(values) {
                    let value = PackedDouble::from_raw(*value).to_stata_num();
                    *slot = *slot && !number_marks_out(value, sysmissok);
                }
            }
            continue;
        }
        for (row, slot) in mask.iter_mut().enumerate() {
            if *slot && marks_out(&eval_expr(&ast, session, Some(first + row))?, sysmissok) {
                *slot = false;
            }
        }
    }
    Ok(())
}

/// The reader of `shifted` on the current data.
fn shifted_reader<'a>(session: &'a StataSession, shifted: &'a BoundTsRef) -> TsReader<'a> {
    let dataset = session.dataset();
    shifted.reader(dataset.n_obs(), |column| dataset.variables()[column].data())
}

/// Filter `rows` in-place removing any row where a term of `terms` is missing (`O(|rows|)`
/// instead of `O(N)` when restricted to a `by:` group).
fn markout_rows(
    session: &StataSession,
    rows: &mut Vec<usize>,
    terms: &[String],
    strok: bool,
    sysmissok: bool,
) -> Result<(), SessionError> {
    for term in terms {
        let plain = !term.contains('.') && !term.contains('#');
        if plain {
            let var = session
                .dataset()
                .variable(term)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {term} not found")))?;
            if var.storage_type().is_string() && !strok {
                rows.clear();
                continue;
            }
            remove_missing_cells(var.data(), rows, sysmissok);
            continue;
        }
        if term.contains('#')
            || last_top_dot(term)
                .is_some_and(|d| parse_piece_ops(&term[..d], term).is_ok_and(|(fv, _, _, _)| fv))
        {
            let pieces = resolve_markout_terms_checked(session, std::slice::from_ref(term))?;
            markout_rows(session, rows, &pieces, strok, sysmissok)?;
            continue;
        }
        let ast = parse_expr(term)?;
        if rows.is_empty() {
            continue;
        }
        if let Expr::TsVar { chain, var } = &ast {
            let shifted = BoundTsRef::bind(session.dataset(), chain, var)?;
            let shifted = shifted_reader(session, &shifted);
            rows.retain(|&row| !number_marks_out(shifted.eval(row), sysmissok));
            continue;
        }
        let mut kept = Vec::with_capacity(rows.len());
        for &row in rows.iter() {
            if !marks_out(&eval_expr(&ast, session, Some(row))?, sysmissok) {
                kept.push(row);
            }
        }
        *rows = kept;
    }
    Ok(())
}

fn write_byte_marker(
    session: &mut StataSession,
    name: &str,
    mask: &[bool],
) -> Result<(), SessionError> {
    debug_assert_eq!(mask.len(), session.dataset().n_obs());
    let marks = mask.iter().map(|&on| PackedByte::finite(i8::from(on)));
    let buf: Vec<PackedByte> = marks.collect();
    let col = ColumnData::Byte(PackedCol::from_vec_with_hint(buf, Some(false)));
    if session.dataset().variable(name).is_some() {
        session
            .dataset_mut()
            .replace_variable_data_unchecked_valid(name, col)
    } else {
        session
            .dataset_mut()
            .add_variable_unchecked_valid(StataVariable::new(name, col))
    }
}

fn write_byte_marker_selection(
    session: &mut StataSession,
    name: &str,
    sel: &crate::commands::RowSelection,
) -> Result<(), SessionError> {
    use crate::commands::RowSelection;
    let n = session.dataset().n_obs();
    let mut buf = session.take_zero_byte_buf(n);
    let bound: Option<std::ops::Range<usize>> = match sel {
        RowSelection::Range(a, b) => {
            let lo = (*a).min(n);
            let hi = (*b).min(n).max(lo);
            buf[lo..hi].fill(PackedByte::finite(1));
            Some(lo..hi)
        }
        RowSelection::Vec(rows) => {
            let mut min_r = usize::MAX;
            let mut max_r = 0usize;
            for &row in rows {
                if row < n {
                    buf[row] = PackedByte::finite(1);
                    if row < min_r {
                        min_r = row;
                    }
                    if row > max_r {
                        max_r = row;
                    }
                }
            }
            if min_r <= max_r {
                Some(min_r..max_r + 1)
            } else {
                Some(0..0)
            }
        }
        _ => {
            sel.for_each_row(|row| {
                if row < n {
                    buf[row] = PackedByte::finite(1);
                }
            });
            None
        }
    };
    let col = ColumnData::Byte(PackedCol::from_vec_with_hint(buf, Some(false)));
    let data = session.dataset_mut();
    if data.variable(name).is_some() {
        data.replace_variable_data_unchecked_valid(name, col)?;
    } else {
        data.add_variable_unchecked_valid(StataVariable::new(name, col))?;
    }
    // The bound belongs to the cells of the variable in the data.
    data.set_variable_nonzero_bound(name, bound);
    Ok(())
}

fn flag_set(opts_text: &str, names: &[&str]) -> Result<Vec<bool>, SessionError> {
    // Black-box Stata 19.5 minimum abbreviations of the `mark` / `markout` / `marksample`
    // options: `nov`arlist, `s`trok, `zero`weight, `sysmiss`ok; `noby` is not abbreviable.
    let min_len = |name: &str| match name {
        "novarlist" => 3,
        "strok" => 1,
        "zeroweight" => 4,
        "sysmissok" => 7,
        _ => name.len(),
    };
    let mut out = vec![false; names.len()];
    for tok in split_option_tokens(opts_text) {
        let typed = tok.name.as_str();
        match names
            .iter()
            .position(|n| typed.len() >= min_len(n) && n.starts_with(typed))
        {
            Some(idx) => out[idx] = true,
            None => {
                return Err(SessionError::option_not_allowed(typed));
            }
        }
    }
    Ok(out)
}

/// Execute `_parsewt <weight types> <command line>`.
///
/// Black-box Stata 19.5: the command line becomes `s(newcmd)`. When its first brackets, outside
/// parentheses and strings and before the first or behind the second comma, hold a weight, the
/// type (r(101)) and the expression are checked, and the weight goes from there to `s(weight)`.
pub fn exec_parsewt(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let types = next_token(rest, &TokenizeOpts::default())?;
    let text = &rest[types.rest_start..];
    let s = session.s_returns_mut();
    s.clear();
    s.set_macro("newcmd", text);
    let Some((open, starts)) = weight_bracket(text) else {
        return Ok(());
    };
    let close = bracket_end(text.as_bytes(), open)
        .ok_or_else(|| SessionError::syntax("too few ']' in the weight"))?;
    let Some(clause) = weight_clause(&text[open + 1..close - 1]) else {
        return Ok(());
    };
    let Some((allowed, is_bare)) = weight_types(types.token.trim()) else {
        return Err(SessionError::runtime(197, "invalid weight types"));
    };
    let kind = match clause.kind {
        "weight" => allowed[0],
        kind => kind,
    };
    if !allowed.contains(&kind) {
        return Err(SessionError::runtime(101, format!("{kind}s not allowed")));
    }
    check_whole_expression(session, &clause.exp, false)?;
    let s = session.s_returns_mut();
    let equals = if is_bare { "" } else { "= " };
    s.set_macro("weight", format!("[{kind}{equals}{}]", clause.exp));
    let ends = starts[1..].iter().copied().chain([open]);
    let pieces = starts
        .iter()
        .zip(ends)
        .map(|(&start, end)| text[start..end].trim_start());
    let before: String = pieces.collect();
    s.set_macro("newcmd", format!("{before}{}", &text[close..]));
    Ok(())
}

/// The `[` in which `_parsewt` looks for a weight, and where the text and what follows each comma
/// before it start. A comma inside parentheses counts as one, too.
fn weight_bracket(text: &str) -> Option<(usize, Vec<usize>)> {
    let bytes = text.as_bytes();
    let mut starts = vec![0];
    let (mut at, mut depth) = (0usize, 0usize);
    while starts.len() <= 3 {
        match bytes.get(at)? {
            b'[' if depth == 0 && starts.len() != 2 => return Some((at, starts)),
            b',' => starts.push(at + 1),
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'"' => {
                at = quoted_end(bytes, at);
                continue;
            }
            b'`' if bytes.get(at + 1) == Some(&b'"') => {
                at = quoted_end(bytes, at);
                continue;
            }
            _ => {}
        }
        at += 1;
    }
    None
}

/// Execute `marksample lmacname [, novarlist strok zeroweight noby]`.
pub fn exec_marksample(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_text) = crate::commands::split_options(rest);
    let lmac = main.trim();
    let rc = match lmac.split_whitespace().count() {
        0 => 198,
        1 => 0,
        _ => 101,
    };
    if rc != 0 {
        let text = "marksample: one local macro name required";
        return Err(SessionError::runtime(rc, text));
    }
    let flags = flag_set(opts_text, &["novarlist", "strok", "zeroweight", "noby"])?;
    let (novarlist, strok, zeroweight) = (flags[0], flags[1], flags[2]);
    let get = |name: &str| session.local_macro(name).unwrap_or_default().to_string();
    let (if_text, in_text, weight, exp_text, varlist) = (
        get("if"),
        get("in"),
        get("weight"),
        get("exp"),
        get("varlist"),
    );
    // Black-box Stata 19.5: the local has the new name also if the program ends here with an
    // error. Only an error in the list comes after the marks of the other qualifiers.
    let name = session.allocate_tempvar();
    session.set_local_macro(lmac, name.clone());
    let sel = base_mark_selection(
        session, &if_text, &in_text, &weight, &exp_text, zeroweight, !flags[3],
    )?;
    let terms = if novarlist || varlist.trim().is_empty() {
        Ok(Vec::new())
    } else {
        expand_varlist(session, &varlist, VarlistRules { ts: true, fv: true })
    };
    let terms = match terms.and_then(|terms| resolve_markout_terms_checked(session, &terms)) {
        Ok(terms) => terms,
        Err(err) => {
            write_byte_marker_selection(session, &name, &sel)?;
            return Err(err);
        }
    };
    let n = session.dataset().n_obs();
    if terms.is_empty() {
        write_byte_marker_selection(session, &name, &sel)?;
    } else if matches!(
        sel,
        crate::commands::RowSelection::All(_) | crate::commands::RowSelection::Mask(_)
    ) {
        let mut mask = match sel {
            crate::commands::RowSelection::Mask(m) => m,
            other => other.to_mask(n),
        };
        markout_terms(session, &mut mask, 0, &terms, strok, false)?;
        write_byte_marker(session, &name, &mask)?;
    } else {
        let mut rows = Vec::new();
        sel.for_each_row(|row| rows.push(row));
        markout_rows(session, &mut rows, &terms, strok, false)?;
        let filtered = if rows.is_empty() {
            crate::commands::RowSelection::Range(0, 0)
        } else {
            crate::commands::RowSelection::Vec(rows)
        };
        write_byte_marker_selection(session, &name, &filtered)?;
    }
    Ok(())
}

/// Execute `markout marker [varlist] [, strok sysmissok]`.
pub fn exec_markout(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_text) = crate::commands::split_options(rest);
    let flags = flag_set(opts_text, &["strok", "sysmissok"])?;
    let mut words = main.split_whitespace();
    let Some(marker) = words.next() else {
        return Err(SessionError::syntax("markout: marker variable required"));
    };
    let marker = resolve_var_abbrev(session, marker)?;
    let terms_text: Vec<&str> = words.collect();
    let terms = expand_varlist(
        session,
        &terms_text.join(" "),
        VarlistRules { ts: true, fv: true },
    )?;
    // Resolve (and validate) every term before the marker is read or written.
    let terms = resolve_markout_terms_checked(session, &terms)?;
    let var = session.dataset().variable(&marker).expect("resolved");
    if let Some(bound) = var.nonzero_bound() {
        let n_obs = session.dataset().n_obs();
        let lo = bound.start.min(n_obs);
        let hi = bound.end.min(n_obs);
        let mut mask = nonzero_cells(var.data(), lo..hi);
        markout_terms(session, &mut mask, lo, &terms, flags[0], flags[1])?;
        let rows: Vec<usize> = (lo..hi).filter(|&row| mask[row - lo]).collect();
        if session
            .dataset_mut()
            .update_byte_marker_in_bound(&marker, lo..hi, &rows)?
        {
            return Ok(());
        }
        let filtered = if rows.is_empty() {
            crate::commands::RowSelection::Range(0, 0)
        } else {
            crate::commands::RowSelection::Vec(rows)
        };
        return write_byte_marker_selection(session, &marker, &filtered);
    }
    let mut mask = nonzero_cells(var.data(), 0..session.dataset().n_obs());
    markout_terms(session, &mut mask, 0, &terms, flags[0], flags[1])?;
    write_byte_marker(session, &marker, &mask)
}

/// Execute `mark newvar [if] [in] [weight] [, zeroweight noby]`.
pub fn exec_mark(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let spec = SyntaxSpec {
        if_spec: Some((true, false)),
        in_spec: Some((true, false)),
        weights: Some(vec!["fweight", "aweight", "pweight", "iweight"]),
        ..SyntaxSpec::default()
    };
    let segments = command_segments(rest, true);
    // Black-box Stata 19.5: the name ends where a name can, `mark touse[fw=w]` has a weight.
    let main = segments[0].trim_ascii();
    let (name, rest) = main.split_at(main.bytes().take_while(|b| is_name_byte(*b)).count());
    let is_name = is_valid_stata_name(name) && name.chars().count() <= 32;
    if !is_name || crate::commands::is_reserved_stata_name(name) || rest.starts_with(['.', '%']) {
        return Err(SessionError::syntax("mark: new variable name required"));
    }
    if session.dataset().variable(name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {name} already defined"),
        ));
    }
    let rest = rest.trim_ascii_start();
    let is_qualifier = rest.starts_with('[')
        || is_single_equal(rest.as_bytes())
        || (qualifier_keyword(rest).is_some() && pattern_keyword(rest).is_none());
    if !rest.is_empty() && !is_qualifier {
        return Err(SessionError::runtime(101, "one new variable name expected"));
    }
    let mut q = Qualifiers {
        is_last: segments.len() == 1,
        ..Qualifiers::default()
    };
    q.read(session, &spec, rest)?;
    for segment in segments.iter().skip(2).step_by(2) {
        q.read(session, &spec, segment.trim_ascii())?;
    }
    if q.exp.is_some() {
        return Err(SessionError::syntax("=exp not allowed"));
    }
    let options: Vec<&str> = segments.iter().skip(1).step_by(2).copied().collect();
    let flags = flag_set(&options.join(" "), &["zeroweight", "noby"])?;
    let (weight, exp_text) = q.weight.map_or(("", String::new()), |w| (w.kind, w.exp));
    let sel = base_mark_selection(
        session,
        &q.if_exp.map_or_else(String::new, |exp| format!("if {exp}")),
        &q.in_range.unwrap_or_default(),
        weight,
        &exp_text,
        flags[0],
        !flags[1],
    )?;
    write_byte_marker_selection(session, name, &sel)
}

// =============================================================================================
// confirm
// =============================================================================================

fn is_variable_word(w: &str) -> bool {
    !w.is_empty() && "variable".starts_with(w)
}

/// Parse a case-sensitive Stata `confirm` variable-type qualifier (`new`, `numeric`,
/// `str[i[n[g]]]`, `str#`, `strL`, `str1`..`str2045`, `byte`, `int`, `long`, `float`, `double`).
/// Returns `Ok(Some(qualifier))` when recognized, `Ok(None)` when `token` is not a type qualifier,
/// or `Err(r(198))` for malformed `str0`/`str2046`/`strl`-style prefixes followed by `variable`.
fn parse_confirm_var_qualifier(token: &str) -> Result<Option<String>, SessionError> {
    if matches!(
        token,
        "new"
            | "numeric"
            | "str"
            | "stri"
            | "strin"
            | "string"
            | "str#"
            | "strL"
            | "byte"
            | "int"
            | "long"
            | "float"
            | "double"
    ) {
        return Ok(Some(token.to_string()));
    }
    if let Some(digits) = token.strip_prefix("str")
        && !digits.is_empty()
    {
        if digits.bytes().all(|b| b.is_ascii_digit()) {
            let n: usize = digits.parse().unwrap_or(0);
            if (1..=2045).contains(&n) {
                return Ok(Some(format!("str{n}")));
            }
        }
        return Err(SessionError::runtime(
            198,
            format!("{token} invalid storage type"),
        ));
    }
    Ok(None)
}

/// Whether every name of `list` is a scalar, or a matrix if `matrix`, and at least one is there.
///
/// Black-box Stata 19.5: a name may be a stored result `r(name)`, `e(name)` or `return(name)`, which
/// ends at its `)` (`r(N)e(N)` are two). One that is missing counts, a macro does not.
fn confirm_stored(session: &StataSession, list: &str, matrix: bool) -> Result<(), SessionError> {
    let kind = if matrix { "matrix" } else { "scalar" };
    let mut rest = list.trim_start();
    if rest.is_empty() {
        return Err(SessionError::runtime(
            6,
            format!("nothing found where {kind} expected"),
        ));
    }
    while !rest.is_empty() {
        let stores = [
            ("r(", Some(session.r_returns())),
            ("e(", Some(session.e_returns())),
            ("return(", session.pending_r_returns()),
        ];
        let result = stores.into_iter().find_map(|(open, store)| {
            let (name, after) = rest.strip_prefix(open)?.split_once(')')?;
            Some((store, name.trim(), after))
        });
        let (found, after) = if let Some((store, name, after)) = result {
            let found = store.is_some_and(|store| {
                if matrix {
                    store.get_matrix(name).is_some()
                } else {
                    store.get_scalar(name).is_some()
                }
            });
            (found, after)
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let (name, after) = rest.split_at(end);
            let found = if matrix {
                session.matrix(name).is_some()
            } else {
                session.scalar(name).is_some()
            };
            (found, after)
        };
        if !found {
            let name = &rest[..rest.len() - after.len()];
            return Err(SessionError::runtime(
                111,
                format!("{kind} {name} not found"),
            ));
        }
        rest = after.trim_start();
    }
    Ok(())
}

/// Whether `text` is a number for `confirm number`, or a whole one for `confirm integer number`.
/// Black-box Stata 19.5: quotes and missing values are none, `1e400` is one, and only digits
/// behind a sign make a whole number (`5.0` and `1e3` do not).
fn is_confirmed_number(text: &str, integer: bool) -> bool {
    if integer {
        let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
        return !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
    }
    let has_digit = text.contains(|c: char| c.is_ascii_digit());
    has_digit && crate::runtime::expr_ext::stata_number(text.as_bytes()).is_some()
}

/// What `confirm` looks for. Black-box Stata 19.5: the words are in small letters, `f` to `file` is
/// a file and `fo` to `format` a format; `frame`, `name` and `names` have no short form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfirmKind {
    Existence,
    File,
    Format,
    Frame,
    Matrix,
    Name,
    Number,
    Scalar,
    Variable,
}

impl ConfirmKind {
    fn of(word: &str) -> Option<Self> {
        let is = |full: &str, least: usize| word.len() >= least && full.starts_with(word);
        [
            (Self::Existence, "existence", 1),
            (Self::File, "file", 1),
            (Self::Format, "format", 2),
            (Self::Frame, "frame", 5),
            (Self::Matrix, "matrix", 3),
            (Self::Name, "names", 4),
            (Self::Number, "number", 1),
            (Self::Scalar, "scalar", 3),
            (Self::Variable, "variable", 1),
        ]
        .into_iter()
        .find_map(|(kind, full, least)| is(full, least).then_some(kind))
    }
}

/// The first word of `text` and the text behind it, both without blanks around them.
fn first_word(text: &str) -> (&str, &str) {
    let text = text.trim();
    let (word, after) = text.split_at(text.find(char::is_whitespace).unwrap_or(text.len()));
    (word, after.trim_start())
}

/// The file name `text` stands for, in quotes or as one word. Black-box Stata 19.5: anything
/// behind it, a quote or a parenthesis inside a word are r(7).
fn confirmed_file_name(text: &str) -> Option<&str> {
    if text.starts_with('"') || text.starts_with("`\"") {
        let name = strip_enclosing_quotes(text);
        return (name.len() < text.len()).then_some(name);
    }
    let is_word = !text.contains(|c: char| c.is_whitespace() || "\"',()=".contains(c));
    is_word.then_some(text)
}

/// `confirm [new] file`. Black-box Stata 19.5: a folder counts as a file, except for the bare `.`;
/// a name with a `/` at its end is a folder; and a new file needs a folder to go into.
fn confirm_file(session: &StataSession, raw: &str, new: bool) -> Result<(), SessionError> {
    let working = session.working_directory();
    let builtin = canonical_virtual_builtin_path(working, Path::new(raw));
    let (exists, has_folder) = if let Some(path) = builtin {
        (builtin_color_style_bytes_for_path(&path).is_some(), false)
    } else {
        let path = session.resolve_read_path(raw)?;
        let is_folder = session.fs_is_dir(&path);
        let must_be_folder = raw.ends_with('/') || raw.ends_with("/.") || raw == ".";
        let folder = path.parent().filter(|_| !session.is_virtual_fs());
        (
            raw != "." && (is_folder || !must_be_folder && session.fs_exists(&path)),
            !must_be_folder && folder.is_none_or(|folder| session.fs_is_dir(folder)),
        )
    };
    match (new, exists) {
        (false, true) => Ok(()),
        (false, false) => Err(SessionError::runtime(601, format!("file {raw} not found"))),
        (true, true) => Err(SessionError::runtime(
            602,
            format!("file {raw} already exists"),
        )),
        (true, false) if has_folder => Ok(()),
        (true, false) => Err(SessionError::runtime(
            603,
            format!("file {raw} could not be opened"),
        )),
    }
}

/// Execute `confirm ...` (variable / number / matrix / scalar / file / names / existence).
pub fn exec_confirm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // Split off `, <opts>` only when the subcommand is `[type] variable` (handling both
    // `confirm variable, exact` with an attached comma and `confirm variable , exact` with a
    // space) while keeping commas inside quoted filenames or numbers intact.
    let (head_for_var, tail_comma_opts) = match crate::commands::split_options(rest) {
        (m, o) if rest.len() > m.len() => (m, Some(o)),
        (m, _) => (m, None),
    };
    let head_words: Vec<&str> = head_for_var.split_whitespace().collect();
    if let Some(&h0) = head_words.first() {
        // A word that is no kind of variable is refused behind the errors of the list.
        let has_qualifier =
            ConfirmKind::of(h0).is_none() && head_words.get(1).is_some_and(|w| is_variable_word(w));
        let (var_q, var_sub_idx) = if has_qualifier {
            let known = parse_confirm_var_qualifier(h0).ok().flatten();
            (Some(known.unwrap_or_default()), 1usize)
        } else {
            (None, 0usize)
        };
        if head_words
            .get(var_sub_idx)
            .is_some_and(|w| is_variable_word(w))
        {
            // `confirm [type] variable [varlist] [, ex[act]]`: `exact` forbids abbreviations.
            // Black-box Stata 19.5:
            // - With a comma and empty varlist (`confirm [type] variable, [ex[act]]` or
            //   `confirm [type] variable , [ex[act]]`), Stata validates options (for non-`new`)
            //   and vacuously succeeds (`rc = 0`).
            // - Without a comma and empty varlist (`confirm [type] variable`), Stata returns r(7).
            // - `exact` is case-sensitive lowercase (`ex`..`exact`) and allowed at most once;
            //   `confirm new variable` ignores options after `,`.
            let has_comma = tail_comma_opts.is_some();
            let mut exact = false;
            if let Some(opts) = tail_comma_opts
                && var_q.as_deref() != Some("new")
            {
                for opt in opts.split_whitespace() {
                    if !exact && opt.len() >= 2 && "exact".starts_with(opt) {
                        exact = true;
                    } else {
                        return Err(SessionError::option_not_allowed(opt));
                    }
                }
            }
            let var_args = &head_words[var_sub_idx + 1..];
            if var_args.is_empty() {
                return match (&var_q, has_comma) {
                    (_, false) => Err(SessionError::runtime(7, "varlist required")),
                    (Some(q), _) if q.is_empty() => {
                        Err(SessionError::syntax(format!("confirm {h0} variable")))
                    }
                    _ => Ok(()),
                };
            }
            if var_q.as_deref() == Some("new") {
                for name in var_args {
                    if !crate::commands::is_valid_stata_name_syntax(name) {
                        return Err(SessionError::runtime(198, format!("{name} invalid name")));
                    }
                    if session.dataset().variable(name).is_some() {
                        return Err(SessionError::runtime(
                            110,
                            format!("variable {name} already defined"),
                        ));
                    }
                }
                return Ok(());
            }
            let vars: Vec<String> = if exact {
                // Black-box Stata 19.5:
                // Pass 1 (left-to-right): invalid identifier syntax (`123`) is r(198) while
                // missing variables/wildcards (`nosuch`, `nomatch*`) are r(111).
                for &name in var_args {
                    if !name.contains(['*', '?', '~', '-'])
                        && !crate::commands::is_valid_stata_name_syntax(name)
                    {
                        return Err(SessionError::runtime(198, format!("{name} invalid name")));
                    }
                    expand_varlist(session, name, VarlistRules::default())?;
                }
                // Pass 2: enforce that every raw token is an exact variable name without
                // wildcards/ranges (r(198)) or abbreviations (r(111)).
                let mut out = Vec::with_capacity(var_args.len());
                for &name in var_args {
                    if name.contains(['*', '?', '~', '-']) {
                        return Err(SessionError::runtime(198, format!("{name} invalid name")));
                    }
                    if session.dataset().variable(name).is_none() {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {name} not found"),
                        ));
                    }
                    out.push(name.to_string());
                }
                out
            } else {
                // Black-box Stata 19.5: the first word that is wrong counts.
                let mut vars = Vec::new();
                for name in var_args {
                    let is_part = |c: char| c.is_alphanumeric() || "_*?~-".contains(c);
                    let starts = name.starts_with(|c: char| is_part(c) && !c.is_ascii_digit());
                    if let Some(at) = name.find(|c| !is_part(c)).or((!starts).then_some(0)) {
                        let is_factor = at > 0 && name[at..].starts_with(['.', '#', ')', '[']);
                        let rc = if is_factor { 101 } else { 198 };
                        return Err(SessionError::runtime(rc, format!("{name} invalid name")));
                    }
                    if *name == "_all" {
                        let rc = if var_q.as_deref() == Some("") {
                            198
                        } else {
                            111
                        };
                        return Err(SessionError::runtime(rc, "variable _all not found"));
                    }
                    vars.extend(expand_varlist(session, name, VarlistRules::default())?);
                }
                // A pattern or a range is no name, also when it finds some.
                if let Some(name) = var_args.iter().find(|a| a.contains(['*', '?', '~', '-'])) {
                    return Err(SessionError::runtime(198, format!("{name} invalid name")));
                }
                vars
            };
            if let Some(q) = var_q {
                if q.is_empty() {
                    return Err(SessionError::syntax(format!("confirm {h0} variable")));
                }
                for var in &vars {
                    let ty = session
                        .dataset()
                        .variable(var)
                        .expect("resolved")
                        .storage_type();
                    let ok = match q.as_str() {
                        "numeric" => ty.is_numeric(),
                        "str" | "stri" | "strin" | "string" => ty.is_string(),
                        "str#" => matches!(ty, StataStorageType::Str(_)),
                        "strL" => ty == StataStorageType::StrL,
                        "byte" => ty == StataStorageType::Byte,
                        "int" => ty == StataStorageType::Int,
                        "long" => ty == StataStorageType::Long,
                        "float" => ty == StataStorageType::Float,
                        "double" => ty == StataStorageType::Double,
                        other => other
                            .strip_prefix("str")
                            .and_then(|d| d.parse::<u16>().ok())
                            .map_or_else(|| ty.is_string(), |n| ty == StataStorageType::Str(n)),
                    };
                    if !ok {
                        return Err(SessionError::runtime(
                            7,
                            format!("'{var}' found where {q} variable expected"),
                        ));
                    }
                }
            }
            return Ok(());
        }
    }

    let (first, after) = first_word(rest);
    let (qualifier, kind, list) = if let Some(kind) = ConfirmKind::of(first) {
        (None, kind, after)
    } else {
        let (second, after) = first_word(after);
        let kind = ConfirmKind::of(second)
            .ok_or_else(|| SessionError::syntax(format!("confirm {first}: invalid subcommand")))?;
        (Some(first), kind, after)
    };
    let not_allowed = || SessionError::syntax(format!("confirm {}", rest.trim()));
    match (kind, qualifier) {
        (ConfirmKind::Number, _) if list.is_empty() => Err(SessionError::runtime(
            7,
            "nothing found where number expected",
        )),
        (ConfirmKind::Number, None | Some("integer")) => {
            if is_confirmed_number(list, qualifier.is_some()) {
                Ok(())
            } else {
                Err(SessionError::runtime(
                    7,
                    format!("'{list}' found where number expected"),
                ))
            }
        }
        (ConfirmKind::Matrix, None) => confirm_stored(session, list, true),
        (ConfirmKind::Scalar, None) => confirm_stored(session, list, false),
        (ConfirmKind::Name | ConfirmKind::Existence, None) if list.is_empty() => Err(
            SessionError::runtime(6, "nothing found where something expected"),
        ),
        (ConfirmKind::Existence, None) => Ok(()),
        (ConfirmKind::Name, None) => {
            for name in list.split_whitespace() {
                if !crate::commands::is_confirmed_name(name) {
                    return Err(SessionError::runtime(7, format!("{name} invalid name")));
                }
            }
            Ok(())
        }
        (ConfirmKind::File, _) => {
            let name = confirmed_file_name(list);
            let bad_name = || SessionError::runtime(7, format!("{list} invalid file name"));
            match (name, qualifier) {
                (Some(""), _) => Err(bad_name()),
                (_, Some(word)) if word != "new" => Err(not_allowed()),
                (Some(name), _) => confirm_file(session, name, qualifier.is_some()),
                (None, _) => Err(bad_name()),
            }
        }
        (ConfirmKind::Format, _) => {
            use crate::mata_host::{
                is_valid_numeric_display_format as is_numeric,
                is_valid_string_display_format as is_string,
            };
            let ok = match qualifier {
                None => is_numeric(list) || is_string(list),
                Some("numeric") => is_numeric(list),
                Some("str" | "stri" | "strin" | "string") => is_string(list),
                Some("date") => {
                    let body = list.strip_prefix('%').unwrap_or_default();
                    is_numeric(list) && body.trim_start_matches('-').starts_with(['t', 'd'])
                }
                Some(_) => return Err(not_allowed()),
            };
            if ok && !list.contains(char::is_whitespace) {
                Ok(())
            } else {
                Err(SessionError::runtime(
                    7,
                    format!("invalid %format `{list}`"),
                ))
            }
        }
        (ConfirmKind::Frame, _) => {
            // One word of letters, digits and dots; a text in quotes is no name.
            let is_word = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.');
            let is_known = matches!(qualifier, None | Some("new"));
            let is_one = list.starts_with('"') || list.chars().all(is_word);
            if list.is_empty() || is_known && !is_one {
                return Err(SessionError::runtime(
                    7,
                    format!("'{list}' found where frame name expected"),
                ));
            }
            if !is_known || !crate::commands::is_valid_stata_name_syntax(list) {
                return Err(not_allowed());
            }
            match (session.frame_exists(list), qualifier.is_some()) {
                (true, true) => Err(SessionError::runtime(
                    110,
                    format!("frame {list} already defined"),
                )),
                (false, false) => Err(SessionError::runtime(
                    111,
                    format!("frame {list} not found"),
                )),
                _ => Ok(()),
            }
        }
        _ => Err(not_allowed()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_folders_at_the_front_of_a_path_stay() {
        for (path, expected) in [
            ("../x.do", "../x.do"),
            ("../../x.do", "../../x.do"),
            ("./../../../../x.do", "../../../../x.do"),
            ("a/../../../x.do", "../../x.do"),
            ("a/b/../x.do", "a/x.do"),
            ("/a/b/../../x.do", "/x.do"),
        ] {
            let normal = safe_open::lexical_normalize(Path::new(path));
            assert_eq!(normal, Path::new(expected), "{path}");
        }
    }

    #[test]
    fn numlist_forms_expand() {
        assert_eq!(expand_numlist("1/3 5").unwrap(), vec![1.0, 2.0, 3.0, 5.0]);
        assert_eq!(expand_numlist("1(2)7").unwrap(), vec![1.0, 3.0, 5.0, 7.0]);
        assert_eq!(
            expand_numlist("10(-2)4").unwrap(),
            vec![10.0, 8.0, 6.0, 4.0]
        );
        // A step pointing away from the end steps TOWARD it (Stata 19.5 black-box:
        // `numlist "5(2)1"` is 5 3 1; `1(3)6` is 1 4); both expanders agree.
        for (spec, expected) in [
            ("5(2)1", vec![5.0, 3.0, 1.0]),
            ("1(-3)6", vec![1.0, 4.0]),
            ("1(3)6", vec![1.0, 4.0]),
            ("5(2)5", vec![5.0]),
        ] {
            assert_eq!(expand_numlist(spec).unwrap(), expected, "{spec}");
            assert_eq!(
                crate::runtime::control_flow::expand_numlist(spec).unwrap(),
                expected,
                "{spec}"
            );
        }
        assert!(expand_numlist("1(0)5").is_err());
        assert!(crate::runtime::control_flow::expand_numlist("1(0)5").is_err());
    }

    /// An expanded numlist holds at most 2500 elements (Stata 19.5
    /// black-box: `1/2500` expands, `1/2501` is r(123)); the cap covers ascending and descending
    /// slash / stepped ranges and the combined list, and is enforced BEFORE materializing.
    #[test]
    fn numlist_cardinality_is_capped_before_materializing() {
        use crate::runtime::control_flow::{
            NUMLIST_MAX_ELEMENTS, expand_numlist as cf_expand_numlist,
        };
        assert_eq!(NUMLIST_MAX_ELEMENTS, 2500);
        let rc = |result: Result<Vec<f64>, SessionError>| match result {
            Ok(values) => Ok(values.len()),
            Err(err) => Err(err.rc()),
        };
        for expand in [
            expand_numlist as fn(&str) -> _,
            cf_expand_numlist as fn(&str) -> _,
        ] {
            assert_eq!(rc(expand("5(2)1")), Ok(3));
            assert_eq!(rc(expand("1/2500")), Ok(2500));
            assert_eq!(rc(expand("2500/1")), Ok(2500));
            assert_eq!(rc(expand("1(1)2500")), Ok(2500));
            assert_eq!(rc(expand("2500(-1)1")), Ok(2500));
            assert_eq!(rc(expand("1/2499 7")), Ok(2500));
            for too_many in [
                "1/2501",
                "2501/1",
                "1(1)2501",
                "2501(-1)1",
                "20001(2)1",
                "1(2)20001",
                "1/1000 1/1000 1/1000",
                "1/2500 7",
                "1/1e12",
                "1(1e-300)2",
            ] {
                assert_eq!(rc(expand(too_many)), Err(123), "{too_many}");
            }
        }
        // `inf` / `nan` are not Stata numbers (Rust's `f64::from_str` accepts them).
        assert_eq!(rc(expand_numlist("1/inf")), Err(121));
        assert_eq!(rc(expand_numlist("nan")), Err(121));
    }

    #[test]
    fn ts_ops_expand() {
        assert_eq!(expand_ts_ops("L(1/2)").unwrap(), vec!["L", "L2"]);
        assert_eq!(expand_ts_ops("L1").unwrap(), vec!["L"]);
        assert_eq!(expand_ts_ops("LD").unwrap(), vec!["LD"]);
        // Chained operators combine with ranges, in order.
        assert_eq!(expand_ts_ops("L(1/2)D").unwrap(), vec!["LD", "L2D"]);
        assert_eq!(expand_ts_ops("DL(1/2)").unwrap(), vec!["DL", "DL2"]);
        assert_eq!(expand_ts_ops("l(0/1)d2").unwrap(), vec!["D2", "LD2"]);
        assert_eq!(
            expand_ts_ops("L(1/2)F(1/2)").unwrap(),
            vec!["LF", "LF2", "L2F", "L2F2"]
        );
        assert_eq!(expand_ts_ops("L(-1/1)").unwrap(), vec!["F", "", "L"]);
        assert_eq!(expand_ts_ops("F(-2)D").unwrap(), vec!["L2D"]);
        // Empty / malformed ranges are r(198) (`None`), never an empty expansion.
        for bad in [
            "L()", "L( )", "L(1/q)", "L2(1/2)", "L(1/2", "D(-1)", "L(1e0)", "L(+1)", "X", "",
        ] {
            assert_eq!(expand_ts_ops(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn ts_ops_are_stored_in_order() {
        for (typed, stored) in [
            ("DL.x", "LD.x"),
            ("LF.x", "x"),
            ("i.g#cFL3D0.x", "i.g#cL2.x"),
            ("i(0 1)LL.g", "i(0 1)L2.g"),
            ("S12DS2SFD.x", "FD2SS2S12.x"),
            ("ib(last).g", "ib(last).g"),
            ("c.x#c.y", "c.x#c.y"),
        ] {
            assert_eq!(with_ordered_ts_ops(typed), stored);
        }
    }

    #[test]
    fn gettoken_rules() {
        let opts = TokenizeOpts::default();
        let next_token = |s: &str, opts: &TokenizeOpts| next_token(s, opts).unwrap();
        let t = next_token("alpha \"beta gamma\" delta  ", &opts);
        assert_eq!(t.token, "alpha");
        let rest = &"alpha \"beta gamma\" delta  "[t.rest_start..];
        assert_eq!(rest, " \"beta gamma\" delta  ");
        let t2 = next_token(rest, &opts);
        assert_eq!(t2.token, "beta gamma");
        assert_eq!(&rest[t2.rest_start..], " delta  ");
        let comma = TokenizeOpts {
            parse: Some(vec![',']),
            ..TokenizeOpts::default()
        };
        let t3 = next_token("x1 x2, opt(3) other", &comma);
        assert_eq!(t3.token, "x1 x2");
        let bind = TokenizeOpts {
            bind: true,
            ..TokenizeOpts::default()
        };
        assert_eq!(next_token("fn(a b) c", &bind).token, "fn(a b)");
        assert_eq!(next_token("(a b) c", &opts).token, "(a");
        assert_eq!(next_token("a\"b c\"d e", &opts).token, "a\"b c\"d");
        assert_eq!(next_token("\"b c", &opts).token, "b c");
    }

    #[test]
    fn ado_program_parse_handles_mata_and_helpers() {
        let src = "*! version 1\nversion 16\nprogram define foo, rclass byable(recall) properties(svyb)\n  syntax varlist\n  mata: f()\n  Helper\nend\nprogram Helper\n  di 1\nend\nmata:\nvoid f() {}\nend\n";
        let programs = parse_ado_programs("foo.ado", src).unwrap();
        assert_eq!(programs.len(), 2);
        assert_eq!(programs[0].name, "foo");
        assert_eq!(programs[0].class, ProgramClass::RClass);
        // `byable(recall)` is recorded as a leading option-marker line before the 3 body lines.
        assert_eq!(programs[0].lines.len(), 4);
        assert_eq!(
            programs[0].lines[0].raw_source,
            "*! rustata: byable(recall)"
        );
        // Program names keep their case: Stata program lookup is case-sensitive.
        assert_eq!(programs[1].name, "Helper");
    }

    #[test]
    fn syntax_spec_parses_options() {
        let spec = parse_syntax_spec(
            "varlist(min=1 max=2 numeric) [if] [in] [aw fw] [, DETail Level(cilevel) RHO(real 0.5) noCONstant *]",
            5000,
        )
        .unwrap();
        assert!(spec.star);
        assert_eq!(spec.options.len(), 4);
        assert_eq!(spec.options[0].min_len, 3);
        assert_eq!(spec.options[3].name, "constant");
        assert_eq!(spec.options[3].min_len, 3);
        assert!(matches!(spec.options[3].kind, OptKind::NegFlag));
        assert_eq!(spec.weights.unwrap(), vec!["aweight", "fweight"]);
    }

    /// `c(maxvar)` limits how many variables a description may ask for.
    #[test]
    fn a_description_that_was_read_before_is_the_same_one() {
        let mut session = StataSession::new(std::env::temp_dir());
        let text = "varlist(min=6000) [, Level(real 95)]";
        let syntax_spec = |session: &StataSession, text: &str| {
            Description::read(session, text).map(|read| read.spec)
        };
        for _ in 0..2 {
            assert!(syntax_spec(&session, "varlist [if").is_err());
            let first = syntax_spec(&session, text).map(|spec| format!("{spec:?}"));
            let again = syntax_spec(&session, text).map(|spec| format!("{spec:?}"));
            let read = parse_syntax_spec(text, max_variables(&session));
            let read = read.map(|spec| format!("{spec:?}"));
            assert_eq!(first.as_ref().ok(), read.as_ref().ok());
            assert_eq!(again.as_ref().ok(), read.as_ref().ok());
            assert_eq!(first.err().map(|e| e.rc()), read.err().map(|e| e.rc()));
            session.run_script("set maxvar 7000").expect("set maxvar");
        }
        for i in 0..600 {
            let text = format!("varlist [, Option{i}]");
            assert_eq!(syntax_spec(&session, &text).unwrap().options.len(), 1);
        }
    }

    #[cfg(unix)]
    #[test]
    fn safe_open_refuses_symlinks_traversal_and_escapes() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.do"), b"secret").unwrap();
        std::fs::create_dir(root.path().join("real")).unwrap();
        std::fs::write(root.path().join("real/ok.do"), b"ok").unwrap();
        symlink(
            outside.path().join("secret.do"),
            root.path().join("file_link.do"),
        )
        .unwrap();
        symlink(outside.path(), root.path().join("dir_link")).unwrap();

        let read = |rel: &str| safe_open::read_beneath(root.path(), Path::new(rel));
        assert_eq!(read("real/ok.do").unwrap(), b"ok");
        for rel in [
            "file_link.do",
            "dir_link/secret.do",
            "../x.do",
            "/etc/passwd",
            "",
        ] {
            assert!(read(rel).is_err(), "{rel:?} must be refused");
        }
        assert!(safe_open::read_in_dir(root.path(), "file_link.do").is_err());
        assert!(
            safe_open::open_in_dir(root.path(), "real").is_err(),
            "directories are not files"
        );

        let beneath = |rel: &str| {
            safe_open::has_symlink_component_beneath(root.path(), &root.path().join(rel))
        };
        assert!(beneath("dir_link"));
        assert!(beneath("dir_link/secret.do"));
        assert!(beneath("file_link.do"));
        assert!(!beneath("real/ok.do"));
        assert!(!beneath("real/missing.do"));
        assert!(!safe_open::has_symlink_component_beneath(
            root.path(),
            &outside.path().join("secret.do")
        ));
        assert_eq!(
            safe_open::relative_beneath(root.path(), &root.path().join("real/./ok.do")),
            Some(PathBuf::from("real/ok.do"))
        );
        assert_eq!(
            safe_open::relative_beneath(root.path(), &root.path().join("real/../../x")),
            None
        );
    }

    /// Executable sources behind a link are read, as in Stata, but not in a confined session,
    /// where the descriptor-relative walk never follows a symlink (beneath the working directory
    /// every component is checked; outside it the leaf is opened `O_NOFOLLOW` from its parent).
    /// The opened descriptor's real path is inspected BEFORE any byte is read, and a source inside
    /// a StataCorp installation directory is refused (clean room), also behind a link.
    #[cfg(unix)]
    #[test]
    fn executable_sources_follow_links_except_in_a_confined_session() {
        use std::os::unix::fs::symlink;
        let wd = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.do"), b"secret").unwrap();
        std::fs::create_dir(wd.path().join("real")).unwrap();
        std::fs::write(wd.path().join("real/ok.do"), b"ok").unwrap();
        symlink(outside.path(), wd.path().join("linkdir")).unwrap();
        symlink(
            outside.path().join("secret.do"),
            wd.path().join("real/leaf.do"),
        )
        .unwrap();
        let session = StataSession::new(wd.path());
        assert_eq!(
            read_executable_source(&session, &wd.path().join("real/ok.do")).unwrap(),
            b"ok"
        );
        let mut confined = StataSession::new(wd.path());
        let policy = crate::session::WorkspaceRootPolicy::confined(wd.path()).unwrap();
        confined.set_workspace_policy(policy);
        for rel in ["linkdir/secret.do", "real/leaf.do"] {
            let path = wd.path().join(rel);
            assert_eq!(read_executable_source(&session, &path).unwrap(), b"secret");
            let err = read_executable_source(&confined, &path).unwrap_err();
            assert!(err.contains("refusing"), "{rel}: {err}");
        }
        // Outside the working directory.
        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join("plain.do"), b"plain").unwrap();
        symlink(
            outside.path().join("secret.do"),
            other.path().join("leaf.do"),
        )
        .unwrap();
        assert_eq!(
            read_executable_source(&session, &other.path().join("plain.do")).unwrap(),
            b"plain"
        );
        let leaf = other.path().join("leaf.do");
        assert_eq!(read_executable_source(&session, &leaf).unwrap(), b"secret");
        assert!(read_executable_source(&confined, &leaf).is_err());
        // The inspection sees the descriptor's real path before reading, and can refuse it.
        let seen = std::cell::RefCell::new(None);
        safe_open::read_beneath_checked(wd.path(), Path::new("real/ok.do"), &|real| {
            *seen.borrow_mut() = Some(real.to_path_buf());
            Ok(())
        })
        .unwrap();
        assert_eq!(
            seen.into_inner(),
            Some(std::fs::canonicalize(wd.path().join("real/ok.do")).unwrap())
        );
        assert!(
            safe_open::read_beneath_checked(wd.path(), Path::new("real/ok.do"), &|_| {
                Err(std::io::Error::other("inspection refused"))
            })
            .is_err()
        );
        // Clean room: nothing inside a directory holding a Stata licence marker is read.
        std::fs::create_dir(wd.path().join("inst")).unwrap();
        std::fs::write(wd.path().join("inst/stata.lic"), b"").unwrap();
        std::fs::write(wd.path().join("inst/x.do"), b"display 1").unwrap();
        symlink(wd.path().join("inst"), wd.path().join("instdir")).unwrap();
        symlink(wd.path().join("inst/x.do"), wd.path().join("inst.do")).unwrap();
        for rel in ["inst/x.do", "instdir/x.do", "inst.do"] {
            let err = read_executable_source(&session, &wd.path().join(rel)).unwrap_err();
            assert!(err.contains("clean-room"), "{rel}: {err}");
        }
        // A FIFO is never opened for reading (no hang, not a regular file).
        let fifo = wd.path().join("pipe.do");
        if std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|s| s.success())
        {
            assert!(read_executable_source(&session, &fifo).is_err());
        }
    }

    /// `.ado` autoloading reads `(search dir, rel)` descriptor-relative:
    /// a symlinked `.ado` or a symlinked letter directory is never loaded.
    #[cfg(unix)]
    #[test]
    fn autoload_never_follows_symlinked_ado_files_or_letter_dirs() {
        use crate::session::AdoPathEntry;
        use std::os::unix::fs::symlink;
        let wd = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let program = |name: &str| format!("program define {name}\n    display 1\nend\n");
        std::fs::write(outside.path().join("evil.ado"), program("evil")).unwrap();
        std::fs::create_dir(outside.path().join("w")).unwrap();
        std::fs::write(outside.path().join("w/wicked.ado"), program("wicked")).unwrap();
        let ado = wd.path().join("ado");
        std::fs::create_dir(&ado).unwrap();
        std::fs::write(ado.join("good.ado"), program("good")).unwrap();
        symlink(outside.path().join("evil.ado"), ado.join("evil.ado")).unwrap();
        symlink(outside.path().join("w"), ado.join("w")).unwrap();
        let mut session = StataSession::new(wd.path());
        session.set_ado_path(vec![AdoPathEntry::Dir("ado".to_string())]);
        assert_eq!(
            find_ado_source(&session, "good"),
            Some((ado.clone(), PathBuf::from("good.ado")))
        );
        assert!(try_autoload(&mut session, "good").unwrap());
        assert!(!try_autoload(&mut session, "evil").unwrap());
        assert!(!try_autoload(&mut session, "wicked").unwrap());
        assert!(find_ado_file(&session, "evil").is_none());
    }

    /// The words in quotes in the kernel's sources that some arm of the dispatcher runs.
    fn native_command_words() -> Vec<String> {
        let mut folders = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")];
        let mut words = std::collections::BTreeSet::new();
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                    continue;
                }
                let source = std::fs::read_to_string(&path).unwrap_or_default();
                // Every word that the dispatcher itself names, known here or not.
                let is_dispatcher = source.contains("\nfn dispatch_command(");
                for word in source.split('"') {
                    if word.len() <= 32
                        && crate::runtime::source::is_valid_stata_name(word)
                        && word == word.to_ascii_lowercase()
                        && (is_dispatcher || runs_natively(word))
                    {
                        words.insert(word.to_string());
                    }
                }
            }
        }
        words.into_iter().collect()
    }

    /// [`runs_as_program`] tells what the dispatcher is going to do. Each command word is defined
    /// as a program (in memory, in an `.ado` file, as a subprogram of the running `.ado` file; in
    /// lowercase and with a capital) and run: exactly the predicted programs must run, and they
    /// must get `M[1,1]` as typed.
    // Good test, 2026-12-24: merged word lists ran capitalised loop and version words as built-ins,
    // not as user programs.
    #[test]
    fn programs_are_told_from_native_commands() {
        use crate::session::CommunityDispatchPolicy as Policy;

        assert!(NATIVE_WORDS.is_sorted());
        let mut words = native_command_words();
        assert!(words.len() > 600, "{}", words.len());
        words.extend(["myprog", "v", "ve", "nestreg", "ritest"].map(String::from));
        let ctx = crate::runtime::ExecCtx {
            source_name: "test",
            depth: 0,
            loop_depth: 0,
        };
        let mut problems = Vec::new();
        let mut programs = 0;
        for word in &words {
            // Prefixes are taken off before a command is dispatched.
            if (word.len() >= 2 && "bysort".starts_with(word.as_str()))
                || crate::runtime::classify_prefix_word(word).is_some()
            {
                continue;
            }
            // Not run natively: they start another process or ask a server.
            let outside = ["ado", "adoupdate", "net", "ssc"].contains(&word.as_str())
                || (word.len() > 1 && ("shell".starts_with(word) || "xshell".starts_with(word)));
            let mut capital = word.clone();
            if let Some(at) = word.find(|c: char| c.is_ascii_lowercase()) {
                capital[at..=at].make_ascii_uppercase();
            }
            for name in [word, &capital] {
                let program = |name: &str| {
                    let zero = "`0'";
                    format!("program define {name}\n    global got `\"{zero}\"'\nend\n")
                };
                for place in ["memory", "file", "subprogram"] {
                    let wd = tempfile::tempdir().unwrap();
                    let mut session = StataSession::new(wd.path());
                    session.set_output_enabled(false);
                    session.run_script("matrix M = (4.5, 1)\n").unwrap();
                    match place {
                        // Stata reserves the names of its built-in commands.
                        "memory" => {
                            if session.run_script(&program(name)).is_err() {
                                continue;
                            }
                        }
                        "file" => {
                            let file = wd.path().join(format!("{name}.ado"));
                            std::fs::write(file, program(name)).unwrap();
                        }
                        _ => {
                            let main = program("zz_main") + &program(name);
                            std::fs::write(wd.path().join("zz_main.ado"), main).unwrap();
                            assert!(try_autoload(&mut session, "zz_main").unwrap(), "{name}");
                            let file = session.ado_provenance("zz_main").unwrap().file_key();
                            session.push_ado_context(Some(file));
                        }
                    }
                    let policies: &[Policy] = if follows_dispatch_policy(word) {
                        &[Policy::PreferNative, Policy::Auto, Policy::PreferAdo]
                    } else {
                        &[Policy::Auto]
                    };
                    for policy in policies {
                        session.set_community_dispatch_policy(*policy);
                        let expected = runs_as_program(&session, name);
                        if outside && !expected {
                            continue;
                        }
                        programs += usize::from(expected);
                        let line = format!("{name} M[1,1] zz");
                        let _ = crate::runtime::execute_statement(&mut session, ctx, 1, &line);
                        let got = session.global_macro("got").map(str::to_string);
                        if got.as_deref() != expected.then_some("M[1,1] zz") {
                            problems.push(format!("{name} ({place}, {policy:?}): {got:?}"));
                        }
                        session.remove_global_macro("got");
                    }
                }
            }
        }
        assert!(
            problems.is_empty(),
            "a new native command belongs in NATIVE_WORDS: {problems:#?}"
        );
        assert!(programs > 1000, "{programs}");
    }

    /// Only the name of a program is searched on the ado path. The rewrite of `_b[x]` runs once per
    /// observation in some commands, and each search reads every folder.
    #[test]
    fn expressions_are_not_searched_as_programs() {
        let wd = tempfile::tempdir().unwrap();
        for name in ["_b[x]", "[eq]_b[x]", "-1.5", "myprog", "replace"] {
            let program = "program define myprog\nend\n";
            std::fs::write(wd.path().join(format!("{name}.ado")), program).unwrap();
        }
        let session = StataSession::new(wd.path());
        for (word, kept) in [
            ("myprog", true),
            ("_prefix_command", true),
            ("replace", false),
            ("nosuchprog", false),
            ("_b[x]", false),
            ("[eq]_b[x]", false),
            ("-1.5", false),
        ] {
            assert_eq!(keeps_reference_text(&session, word), kept, "{word}");
        }
    }

    /// Unrestricted autoload walks project-local ado-path directories
    /// component by component from ONE working-directory descriptor with `O_NOFOLLOW`; nothing
    /// is validated by pathname and then reopened. A relative `adopath` subdirectory that is (or
    /// is later replaced by) a symlink to a directory outside the project or to a fake StataCorp
    /// installation is never searched, also when it is a nested component (`sub/ado`) or is
    /// spelled as an absolute path beneath the working directory.
    #[cfg(unix)]
    #[test]
    fn autoload_walks_project_adopath_dirs_from_the_working_directory_descriptor() {
        use crate::session::AdoPathEntry;
        use std::os::unix::fs::symlink;
        let wd = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let program = |name: &str| format!("program define {name}\n    display 1\nend\n");
        // A plain outside directory and a fake StataCorp installation (licence marker), each
        // holding `.ado` files that must never be loaded through a project-local symlink.
        std::fs::create_dir(outside.path().join("plain")).unwrap();
        std::fs::write(outside.path().join("plain/w2swap.ado"), program("w2swap")).unwrap();
        std::fs::write(outside.path().join("plain/w2out.ado"), program("w2out")).unwrap();
        let fake = outside.path().join("fakestata");
        std::fs::create_dir_all(fake.join("ado")).unwrap();
        std::fs::write(fake.join("stata.lic"), b"").unwrap();
        std::fs::write(fake.join("ado/w2inst.ado"), program("w2inst")).unwrap();
        // Project layout: a real `ado/` (loads), `sub/` -> outside/plain, `inst` -> fake ado.
        std::fs::create_dir(wd.path().join("ado")).unwrap();
        std::fs::write(wd.path().join("ado/w2real.ado"), program("w2real")).unwrap();
        std::fs::write(wd.path().join("ado/w2swap.ado"), program("w2swap")).unwrap();
        symlink(outside.path().join("plain"), wd.path().join("sub")).unwrap();
        symlink(fake.join("ado"), wd.path().join("inst")).unwrap();
        std::fs::create_dir(wd.path().join("nest")).unwrap();
        symlink(outside.path().join("plain"), wd.path().join("nest/ado")).unwrap();

        let mut session = StataSession::new(wd.path());
        session.set_ado_path(vec![
            AdoPathEntry::Dir("ado".to_string()),
            AdoPathEntry::Dir("sub".to_string()),
            AdoPathEntry::Dir("inst".to_string()),
            AdoPathEntry::Dir("nest/ado".to_string()),
            AdoPathEntry::Dir("./nest/../sub".to_string()),
            AdoPathEntry::Dir(wd.path().join("sub").display().to_string()),
        ]);
        assert_eq!(ado_search_dirs(&session), vec![wd.path().join("ado")]);
        assert!(try_autoload(&mut session, "w2real").unwrap());
        for refused in ["w2out", "w2inst"] {
            assert!(!try_autoload(&mut session, refused).unwrap(), "{refused}");
            assert!(find_ado_source(&session, refused).is_none(), "{refused}");
        }

        // Swap: the real relative `adopath` directory is replaced by a symlink to the outside
        // directory after it was searched once; the next autoload refuses it (it re-walks from
        // the working-directory descriptor with `O_NOFOLLOW`, never trusting the old check).
        assert!(find_ado_source(&session, "w2swap").is_some());
        std::fs::rename(wd.path().join("ado"), wd.path().join("ado_old")).unwrap();
        symlink(outside.path().join("plain"), wd.path().join("ado")).unwrap();
        let mut session = StataSession::new(wd.path());
        session.set_ado_path(vec![AdoPathEntry::Dir("ado".to_string())]);
        assert!(ado_search_dirs(&session).is_empty());
        assert!(!try_autoload(&mut session, "w2swap").unwrap());

        // The walk inspects every opened directory descriptor: a REAL project directory inside
        // a (fake) StataCorp installation is never searched either.
        std::fs::create_dir_all(wd.path().join("vendor/ado")).unwrap();
        std::fs::write(wd.path().join("vendor/stata.lic"), b"").unwrap();
        std::fs::write(wd.path().join("vendor/ado/w2vend.ado"), program("w2vend")).unwrap();
        session.set_ado_path(vec![AdoPathEntry::Dir("vendor/ado".to_string())]);
        assert!(!try_autoload(&mut session, "w2vend").unwrap());
    }

    /// A time-series operator range inside an
    /// interaction expands like Stata (`c.L(1/2).x#c.z` -> `L.x`, `L2.x`, `z`); a malformed range
    /// is r(198) before anything is evaluated.
    #[test]
    fn markout_terms_expand_ts_ranges_and_reject_malformed_ranges() {
        let resolved = resolve_markout_terms(&["c.L(1/2).x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["L.x", "L2.x", "z"]);
        let resolved = resolve_markout_terms(&["cL(0/1).x#i.g".to_string()]).unwrap();
        assert_eq!(resolved, vec!["x", "L.x", "g"]);
        let resolved = resolve_markout_terms(&["L(1/2).x".to_string(), "y".to_string()]).unwrap();
        assert_eq!(resolved, vec!["L.x", "L2.x", "y"]);
        let err = resolve_markout_terms(&["c.L(1/q).x#c.z".to_string()]).unwrap_err();
        assert!(
            err.to_string().contains("invalid time-series operator"),
            "{err}"
        );
        // Chained operators after a range, and an empty range.
        let resolved = resolve_markout_terms(&["c.L(1/2)D.x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["LD.x", "L2D.x", "z"]);
        let resolved = resolve_markout_terms(&["c.DL(1/2).x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["DL.x", "DL2.x", "z"]);
        let err = resolve_markout_terms(&["c.L().x#c.z".to_string()]).unwrap_err();
        assert_eq!(err.rc(), 198, "{err}");
        // Balanced parentheses — a stepped numlist nests its own `(...)`.
        let resolved = resolve_markout_terms(&["c.L(1(2)5).x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["L.x", "L3.x", "L5.x", "z"]);
        let resolved = resolve_markout_terms(&["c.L(1(2)5)D.x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["LD.x", "L3D.x", "L5D.x", "z"]);
        let resolved = resolve_markout_terms(&["c.L(5(-2)1).x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["L5.x", "L3.x", "L.x", "z"]);
        let resolved = resolve_markout_terms(&["L(0(2)4).x".to_string()]).unwrap();
        assert_eq!(resolved, vec!["x", "L2.x", "L4.x"]);
        let resolved = resolve_markout_terms(&["cL( 1 (2) 3 ).x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["L.x", "L3.x", "z"]);
        // A step pointing away from the end steps toward it (Stata: `L(5(2)1)` = L5 L3 L).
        let resolved = resolve_markout_terms(&["c.L(5(2)1).x#c.z".to_string()]).unwrap();
        assert_eq!(resolved, vec!["L5.x", "L3.x", "L.x", "z"]);
        // Unbalanced, zero-step and oversized ranges are r(198) in Stata 19.5 as well.
        for bad in [
            "c.L(1(2)5.x#c.z",
            "c.L(1(2)5))D.x#c.z",
            "c.L(1(0)5).x#c.z",
            "c.L(1/20000).x#c.z",
            "c.L(1/200)F(1/200).x#c.z",
        ] {
            let err = resolve_markout_terms(&[bad.to_string()]).unwrap_err();
            assert_eq!(err.rc(), 198, "{bad}: {err}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn restricted_policy_admits_only_hash_matching_sources() {
        use crate::session::RestrictedExecutionPolicy;
        use std::collections::BTreeMap;
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("main.do"), b"display 1\n").unwrap();
        std::fs::write(root.path().join("other.do"), b"display 2\n").unwrap();
        std::fs::write(root.path().join("tampered.do"), b"display 3\n").unwrap();
        let admitted = BTreeMap::from([
            (
                "main.do".to_string(),
                source_sha256_hex(b"display 1\n").to_ascii_uppercase(),
            ),
            (
                "tampered.do".to_string(),
                source_sha256_hex(b"something else"),
            ),
        ]);
        let policy = RestrictedExecutionPolicy::new(root.path(), admitted);
        assert_eq!(
            policy.read_admitted(&root.path().join("main.do")).unwrap(),
            b"display 1\n"
        );
        let err = policy
            .read_admitted(&root.path().join("other.do"))
            .unwrap_err();
        assert!(err.contains("not an admitted source"), "{err}");
        let err = policy
            .read_admitted(&root.path().join("tampered.do"))
            .unwrap_err();
        assert!(err.contains("hashes to"), "{err}");
        let err = policy.read_admitted(Path::new("/etc/passwd")).unwrap_err();
        assert!(err.contains("outside"), "{err}");
    }
    /// An absolute `adopath` entry (or sysdir) is walked VERBATIM with
    /// `openat(..., O_NOFOLLOW)`, literal `..` included, never lexically normalised:
    /// `missing/../existing` is not a search directory when `missing` is absent, nor when it is
    /// a symlink (whose `..` would be the parent of the link TARGET). Only a real directory
    /// before the `..` lets the walk through. The same holds for an entry beneath the working
    /// directory, for executable sources that a confined session reads by path, and under the
    /// restricted policy. An open session finds a source where the system finds it.
    #[test]
    fn absolute_adopath_entries_and_sources_resolve_dotdot_verbatim() {
        use crate::session::{AdoPathEntry, RestrictedExecutionPolicy};
        use std::collections::BTreeMap;
        use std::os::unix::fs::symlink;
        let program = |name: &str| format!("program define {name}\n    display 1\nend\n");
        let wd = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        for root in [outside.path(), wd.path()] {
            std::fs::create_dir_all(root.join("existing")).unwrap();
            std::fs::write(root.join("existing/w2verb.ado"), program("w2verb")).unwrap();
            std::fs::write(root.join("existing/x.do"), b"display 1\n").unwrap();
            std::fs::create_dir_all(root.join("real")).unwrap();
            // `elsewhere/deep` is the symlink target: `link/..` is `elsewhere`, which ALSO
            // holds an `existing/` with a loadable `.ado` (what an OS resolution would reach).
            std::fs::create_dir_all(root.join("elsewhere/deep")).unwrap();
            std::fs::create_dir_all(root.join("elsewhere/existing")).unwrap();
            std::fs::write(
                root.join("elsewhere/existing/w2verb.ado"),
                program("w2verb"),
            )
            .unwrap();
            std::fs::write(root.join("elsewhere/existing/x.do"), b"display 2\n").unwrap();
            symlink(root.join("elsewhere/deep"), root.join("link")).unwrap();
        }
        // Lexical prefix split: only components no later `..` pops are the stable prefix.
        assert_eq!(
            safe_open::split_stable_prefix(Path::new("/a/b/missing/../existing")),
            (PathBuf::from("/a/b"), PathBuf::from("missing/../existing"))
        );
        assert_eq!(
            safe_open::split_stable_prefix(Path::new("/a/b/c/d/../../e")),
            (PathBuf::from("/a/b"), PathBuf::from("c/d/../../e"))
        );
        assert_eq!(
            safe_open::split_stable_prefix(Path::new("/a/./b")),
            (PathBuf::from("/a/b"), PathBuf::new())
        );
        assert_eq!(
            safe_open::split_stable_prefix(Path::new("/../a")),
            (PathBuf::from("/"), PathBuf::from("../a"))
        );

        for (root, label) in [(outside.path(), "outside"), (wd.path(), "beneath wd")] {
            let entry = |via: &str| root.join(via).join("..").join("existing");
            let searched = |entries: Vec<AdoPathEntry>| {
                let mut session = StataSession::new(wd.path());
                session.set_ado_path(entries);
                (
                    ado_search_dirs(&session),
                    find_ado_source(&session, "w2verb").is_some(),
                )
            };
            // `missing` absent: the entry is not a search directory (ENOENT on `missing`).
            let missing = entry("missing");
            assert!(!root.join("missing").exists());
            let (dirs, found) = searched(vec![AdoPathEntry::Dir(missing.display().to_string())]);
            assert!(dirs.is_empty() && !found, "{label}: {dirs:?}");
            // `link` is a symlink: refused (`O_NOFOLLOW`), never resolved to `elsewhere/existing`.
            let linked = entry("link");
            let (dirs, found) = searched(vec![AdoPathEntry::Dir(linked.display().to_string())]);
            assert!(dirs.is_empty() && !found, "{label}: {dirs:?}");
            // Control: a REAL directory before the `..` walks through to `existing`.
            let real = entry("real");
            let (dirs, found) = searched(vec![AdoPathEntry::Dir(real.display().to_string())]);
            assert_eq!(dirs, vec![root.join("existing")], "{label}");
            assert!(found, "{label}");

            // Executable sources read by path.
            let session = StataSession::new(wd.path());
            let source = |session: &StataSession, via: &str| {
                read_executable_source(session, &entry(via).join("x.do"))
            };
            assert!(source(&session, "missing").is_err(), "{label}");
            assert_eq!(source(&session, "link").unwrap(), b"display 2\n", "{label}");
            let mut confined = StataSession::new(wd.path());
            let policy = crate::session::WorkspaceRootPolicy::confined(wd.path()).unwrap();
            confined.set_workspace_policy(policy);
            for via in ["missing", "link"] {
                assert!(source(&confined, via).is_err(), "{label}: {via}");
            }
            assert_eq!(
                read_executable_source(&session, &entry("real").join("x.do")).unwrap(),
                b"display 1\n",
                "{label}"
            );
        }
        // Sysdirs (`PLUS`) are classified by the same verbatim rule.
        let mut session = StataSession::new(wd.path());
        session.set_ado_path(vec![AdoPathEntry::Plus]);
        let mut sysdirs = session.ado_sysdirs().clone();
        sysdirs.plus = Some(outside.path().join("link/../existing"));
        session.set_ado_sysdirs(sysdirs.clone());
        assert!(ado_search_dirs(&session).is_empty());
        sysdirs.plus = Some(outside.path().join("real/../existing"));
        session.set_ado_sysdirs(sysdirs);
        assert_eq!(
            ado_search_dirs(&session),
            vec![outside.path().join("existing")]
        );

        // Restricted policy: `missing/..` and `link/..` are refused before the lexical key is
        // formed; a real directory before the `..` reads the admitted source.
        let admitted = BTreeMap::from([(
            "existing/x.do".to_string(),
            source_sha256_hex(b"display 1\n"),
        )]);
        let policy = RestrictedExecutionPolicy::new(wd.path(), admitted);
        for via in ["missing", "link"] {
            let err = policy
                .read_admitted(&wd.path().join(via).join("../existing/x.do"))
                .unwrap_err();
            assert!(err.contains("does not resolve verbatim"), "{via}: {err}");
        }
        assert_eq!(
            policy
                .read_admitted(&wd.path().join("real/../existing/x.do"))
                .unwrap(),
            b"display 1\n"
        );
    }

    // -----------------------------------------------------------------------------------------
    // Standalone `numlist`, the 1600-element `foreach` cap, `if(` dispatch.
    // -----------------------------------------------------------------------------------------

    /// Run `script`, returning `(rc of the last captured statement, r(numlist))` per probe.
    fn numlist_probe(args: &str) -> (i32, Option<String>) {
        let wd = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(wd.path());
        session.run_script("numlist \"7 8 9\"\n").unwrap();
        let rc = match session.run_script(&format!("numlist {args}\n")) {
            Ok(_) => 0,
            Err(err) => err.rc(),
        };
        (rc, session.r_returns().macros.get("numlist").cloned())
    }

    /// Stata 19.5 black-box behaviour of the standalone `numlist` command.
    #[test]
    fn standalone_numlist_command_matches_stata() {
        let ok = |args: &str, expected: &str| {
            assert_eq!(
                numlist_probe(args),
                (0, Some(expected.to_string())),
                "numlist {args}"
            );
        };
        ok("\"5(2)1\"", "5 3 1");
        ok("\"3 1 2\", sort", "1 2 3");
        ok("\"1 . 3\", missingokay", "1 . 3");
        ok("\"3 . 1\", missingokay sort", "1 3 .");
        ok("\"2 .b .a 1\", missingokay sort", "1 2 .a .b");
        ok("\"0.5(0.25)1.5\"", ".5 .75 1 1.25 1.5");
        ok("\"1 3 to 9\"", "1 3 5 7 9");
        ok("`\"1 2 3\"'", "1 2 3");
        ok("\"1,2,3\"", "1 2 3");
        ok("\"1/3\",", "1 2 3");
        ok("5", "5");
        ok("1e5", "100000");
        ok("\"1e400\", missingokay", ".");
        ok("\"-0 1e-400\"", "0 0");
        ok("\"1 2 3\", min(3) max(3)", "1 2 3");
        ok("\"1 2\", range(<=3 >=1)", "1 2");
        ok("\"1 2\", range()", "1 2");
        ok("\"3 1 2\", r(>0) int miss", "3 1 2");
        ok("\"1 2 3\", asc", "1 2 3");
        ok("\"3 2 1\", desc", "3 2 1");
        let (rc, list) = numlist_probe("\"1/2500\"");
        assert_eq!((rc, list.map(|l| l.split(' ').count())), (0, Some(2500)));
        // r(123): the 2500 cap and max(#).
        for args in [
            "\"1/2501\"",
            "\"20001(2)1\"",
            "\"1/1e12\"",
            "\"1/1000 1/1000 1/1000\"",
            "\"1 2 3\", max(2)",
            "\"1/10\", max(5) integer",
        ] {
            assert_eq!(numlist_probe(args), (123, None), "numlist {args}");
        }
        // Per-element checks in production order (the first failing element decides; within
        // an element: count > max, missing, order, range, integer).
        for (args, rc) in [
            ("\"\"", 122),
            ("\"1 2 3\", min(4)", 122),
            ("\"1.5 . 3\", integer", 126),
            ("\"1 . 1.5\", integer", 127),
            ("\"9 1.5\", integer range(<=5)", 125),
            ("\"9.5\", integer range(<=5)", 125),
            ("\"5 1\", range(>=2) ascending", 124),
            ("\"5 1.5\", integer ascending", 124),
            ("\"1.5 2 3\", max(2) integer", 126),
            ("\"1 2 1.5\", max(2) integer", 123),
            ("\". 1\", min(3)", 127),
            ("\". 1/2501\"", 127),
            ("\"1/2501\", range(<=5)", 125),
            ("\"1/10\", max(5) range(<=3)", 125),
            ("\"1 . 3\", missingokay range(<=5)", 125),
            ("\"1 . 3\", missingokay ascending", 124),
            ("\".a .\", missingokay ascending", 124),
            ("\"1 2 2\", ascending", 124),
            ("\"3 1 2\", sort ascending", 124),
            ("\"abc\"", 121),
            ("\"1(0)5\"", 121),
        ] {
            assert_eq!(numlist_probe(args), (rc, None), "numlist {args}");
        }
        // r(101) / r(198) leave r() untouched.
        for (args, rc) in [
            ("1/3", 101),
            ("-3", 101),
            ("1 2", 101),
            ("\"1 2\" \"3\"", 101),
            ("\"1/3\" if 1", 101),
            ("\"1 2\", max(0)", 198),
            ("\"1 2\", min(-1)", 198),
            ("\"1 2\", max(1.5)", 198),
            ("\"1 2\", max(2501)", 198),
            ("\"1 2\", min(2501)", 198),
            ("\"1 2\", min(3) max(2)", 198),
            ("\"1 2\", ascending descending", 198),
            ("\"1 2\", sort sort", 198),
            ("\"1 2\", sor", 198),
            ("\"1 2\", as", 198),
            ("\"1 2\", des", 198),
            ("\"1 2\", in", 198),
            ("\"1 2\", mis", 198),
            ("\"1 2\", mi(1)", 198),
            ("\"1 2\", MIN(1)", 198),
            ("\"1 2\", range(1 5)", 198),
            ("\"1 2\", range(>=1 >=2)", 198),
            ("\"1 2\", range(==1)", 198),
            ("\"1 2\", range(>=.)", 198),
            ("\"1 2\", range(>=1,<=3)", 198),
            ("\"1 2\", range(<=5)range(>=0)", 198),
        ] {
            assert_eq!(
                numlist_probe(args),
                (rc, Some("7 8 9".to_string())),
                "numlist {args}"
            );
        }
    }

    /// `foreach ... of numlist` holds at most 1600 elements (checked before iteration 1);
    /// `syntax ..., v(numlist)` and the standalone `numlist` keep 2500. Elements are produced
    /// (and checked) one at a time, so a later range never hides an earlier element's error.
    #[test]
    fn foreach_numlist_cap_is_1600_and_numlists_stream() {
        use crate::runtime::control_flow::{
            FOREACH_NUMLIST_MAX_ELEMENTS, NumlistItem, expand_numlist as cf_expand_numlist,
            expand_numlist_capped, visit_numlist,
        };
        assert_eq!(FOREACH_NUMLIST_MAX_ELEMENTS, 1600);
        let rc =
            |result: Result<Vec<f64>, SessionError>| result.map(|v| v.len()).map_err(|e| e.rc());
        assert_eq!(rc(expand_numlist_capped("1/1600", 1600)), Ok(1600));
        assert_eq!(
            rc(expand_numlist_capped("1/1000 1001/1600", 1600)),
            Ok(1600)
        );
        for spec in [
            "1/1601",
            "1/800 1/801",
            "1/2500",
            "1/1599 1600 1601",
            "1/1e12",
        ] {
            assert_eq!(rc(expand_numlist_capped(spec, 1600)), Err(123), "{spec}");
        }
        assert_eq!(rc(cf_expand_numlist("1/2500")), Ok(2500));
        // Missing values are numlist tokens; the plain expanders still refuse them (r(121)).
        let mut items = Vec::new();
        visit_numlist("1 . .a .z 1e400", 2500, &mut |item| {
            items.push(item);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            items,
            vec![
                NumlistItem::Num(1.0),
                NumlistItem::Missing(0),
                NumlistItem::Missing(1),
                NumlistItem::Missing(26),
                NumlistItem::Missing(0),
            ]
        );
        for spec in ["1 . 3", "./5", "1/.", ".ab", ".A"] {
            assert_eq!(rc(cf_expand_numlist(spec)), Err(121), "{spec}");
        }
        // Streaming: an element error inside an over-long range comes before the cap.
        let mut seen = 0usize;
        let err = visit_numlist("1/2501", 2500, &mut |_| {
            seen += 1;
            if seen == 6 {
                Err(SessionError::runtime(125, "out of range"))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!((err.rc(), seen), (125, 6));

        // End to end through `foreach`: 1600 iterations, or r(123) before the first one.
        let wd = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(wd.path());
        session
            .run_script("scalar n = 0\nforeach i of numlist 1/1600 {\n    scalar n = n + 1\n}\n")
            .unwrap();
        assert_eq!(session.scalar("n"), Some(&StataScalar::Float(1600.0)));
        session.run_script("scalar n = 0\n").unwrap();
        let err = session
            .run_script("foreach i of numlist 1/1601 {\n    scalar n = n + 1\n}\n")
            .unwrap_err();
        assert_eq!(err.rc(), 123);
        assert_eq!(session.scalar("n"), Some(&StataScalar::Float(0.0)));
    }

    /// Single-line `if(` / `else if(` without a blank dispatch like `if (` (Stata 19.5
    /// black-box): `if(1) cmd` runs, `if(0) cmd` skips, a juxtaposed `if(1)cmd` is r(133), a
    /// condition with no command r(100), and `IF(1)` is not a command (r(199)).
    #[test]
    fn single_line_if_paren_dispatches_like_stata() {
        let run = |script: &str| {
            let wd = tempfile::tempdir().unwrap();
            let mut session = StataSession::new(wd.path());
            let rc = session.run_script(script).map_or_else(|e| e.rc(), |_| 0);
            let x = match session.scalar("x") {
                Some(StataScalar::Float(v)) => *v,
                other => panic!("{script:?}: {other:?}"),
            };
            (rc, x)
        };
        for (script, expected) in [
            ("scalar x = 0\nif(1) scalar x = 7\n", (0, 7.0)),
            ("scalar x = 0\nif(0) scalar x = 9\n", (0, 0.0)),
            ("scalar x = 0\nif(2>1) scalar x = 8\n", (0, 8.0)),
            ("scalar x = 0\nif(1)==1 scalar x = 5\n", (0, 5.0)),
            ("scalar x = 0\nif(1)-1 scalar x = 7\n", (0, 0.0)),
            ("scalar x = 0\nif(1)& 1 scalar x = 7\n", (0, 7.0)),
            ("scalar x = 0\nif(1) if(1) scalar x = 7\n", (0, 7.0)),
            ("scalar x = 0\nquietly if(1) scalar x = 7\n", (0, 7.0)),
            (
                "scalar x = 0\nif 0 scalar x = 1\nelse if(1) scalar x = 3\n",
                (0, 3.0),
            ),
            (
                "scalar x = 0\nif 0 scalar x = 1\nelse if(0) scalar x = 3\n",
                (0, 0.0),
            ),
            (
                "scalar x = 0\nif 1 scalar x = 1\nelse if(1)scalar x = 3\n",
                (0, 1.0),
            ),
            ("scalar x = 0\nif(1)scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif(0)scalar x = 9\n", (133, 0.0)),
            ("scalar x = 0\nif (1)scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif((1))scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif(1)(1) scalar x = 6\n", (133, 0.0)),
            ("scalar x = 0\nif(1)x scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif(1)1 scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif(1).5 scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif(1)\"a\" scalar x = 7\n", (133, 0.0)),
            ("scalar x = 0\nif 2(1) scalar x = 7\n", (133, 0.0)),
            (
                "scalar x = 0\nif 0 scalar x = 1\nelse if(1)scalar x = 3\n",
                (133, 0.0),
            ),
            ("scalar x = 0\nif 1scalar x = 7\n", (198, 0.0)),
            ("scalar x = 0\nif(1)\n", (100, 0.0)),
            ("scalar x = 0\nif 1\n", (100, 0.0)),
            ("scalar x = 0\nif (1)\n", (100, 0.0)),
            ("scalar x = 0\nIF(1) scalar x = 7\n", (199, 0.0)),
        ] {
            assert_eq!(run(script), expected, "{script:?}");
        }
    }

    /// ONE endpoint rule (`numlist_range_len`) for `foreach`,
    /// the standalone `numlist` and `syntax ..., v(numlist)`; the incremental standalone-numlist
    /// lexer (`1-2` is one malformed word, `1 -2` two numbers, each element checked before the
    /// next word is read); blanks before option parentheses; and compound `if` conditions whose
    /// LAST operand is glued to the command word (r(133)).
    #[test]
    fn review7_numlist_endpoints_lexing_and_compound_if() {
        use crate::runtime::control_flow::{expand_numlist_capped, numlist_range_len};
        for (start, step, end, len) in [
            (1.0, 1.0, 1600.999999995, Some(1600.0)),
            (1.0, 1.0, 1600.99999999, Some(1600.0)),
            (1.0, 1.0, 2500.9999999995, Some(2500.0)),
            (1.0, 1.0, 2500.99999999995, Some(2500.0)),
            (0.0, 0.1, 1.0, Some(11.0)),
            (1.0, 0.2, 2.0, Some(6.0)),
            (0.0, 0.1, 0.3, Some(4.0)),
            (0.1, 0.1, 0.3, Some(3.0)),
            (0.0, 0.07, 7.0, Some(101.0)),
            (0.0, 0.1, 3.0, Some(31.0)),
            (0.0, 0.25, 2.4999999999999734, Some(11.0)),
            (0.0, 0.25, 2.4999999999999725, Some(10.0)),
            (1.0, 1.0, 1.0, Some(1.0)),
            (2.0, 1.0, 1.0, None),
            (1.0, 0.0, 2.0, None),
        ] {
            assert_eq!(
                numlist_range_len(start, step, end),
                len,
                "{start}({step}){end}"
            );
        }
        let len =
            |result: Result<Vec<f64>, SessionError>| result.map(|v| v.len()).map_err(|e| e.rc());
        // `foreach ... of numlist` (1600 cap).
        for (spec, expected) in [
            ("1/1600.999999995", Ok(1600)),
            ("1/1600.99999999", Ok(1600)),
            ("1/1600.9999999999999", Err(123)),
            ("0(0.1)1", Ok(11)),
            ("1(0.2)2", Ok(6)),
            ("1-2", Err(121)),
        ] {
            assert_eq!(
                len(expand_numlist_capped(spec, 1600)),
                expected,
                "foreach {spec}"
            );
        }
        // `syntax ..., v(numlist)` (2500 cap).
        for (spec, expected) in [
            ("1/2500.9999999995", Ok(2500)),
            ("1/2500.99999999995", Ok(2500)),
            ("1/2500.9999999999999", Err(123)),
            ("0(0.1)1", Ok(11)),
            ("1(0.2)2", Ok(6)),
            ("1 -2", Ok(2)),
            ("1-2", Err(121)),
        ] {
            assert_eq!(len(expand_numlist(spec)), expected, "syntax v({spec})");
        }
        // The standalone `numlist` command.
        for (args, expected) in [
            ("\"1 2\", max (2)", "1 2"),
            ("\"1 2\", min (1)", "1 2"),
            ("\"1 2\", range (>0)", "1 2"),
            ("\"1 2\", max\t(2)", "1 2"),
            ("\"1 -2\"", "1 -2"),
            ("\"1/-2\"", "1 0 -1 -2"),
            ("\"1 / 3\"", "1 2 3"),
            ("\"1 (1) 3\"", "1 2 3"),
            ("\"1/3 5 to 9\"", "1 2 3 5 7 9"),
            ("\"1 3 to 4\"", "1 3"),
            ("\"1,3 to 9\"", "1 3 5 7 9"),
            ("\"0(0.1)1\"", "0 .1 .2 .3 .4 .5 .6 .7 .8 .9 1"),
            ("\"1(0.2)2\"", "1 1.2 1.4 1.6 1.8 2"),
        ] {
            assert_eq!(
                numlist_probe(args),
                (0, Some(expected.to_string())),
                "numlist {args}"
            );
        }
        let (rc, list) = numlist_probe("\"1/2500.9999999995\"");
        assert_eq!((rc, list.map(|l| l.split(' ').count())), (0, Some(2500)));
        for (args, rc) in [
            ("\"1-2\"", 121),
            ("\"1+2\"", 121),
            ("\"1.5-2\"", 121),
            ("\"1/3-5\"", 121),
            ("\"1e5-2\"", 121),
            ("\"1 3to9\"", 121),
            ("\"1 3 to9\"", 121),
            ("\"1 3 To 9\"", 121),
            ("\"1 3 to 3\"", 121),
            ("\"1.2 bad\", integer", 126),
            ("\"1.2-3\", integer", 121),
            ("\"1 2-3\", max(1)", 121),
            ("\"./3\"", 127),
            ("\"1/2500.9999999999999\"", 123),
            ("\"1 2 3\", max (2)", 123),
        ] {
            assert_eq!(numlist_probe(args), (rc, None), "numlist {args}");
        }
        // An unbalanced option parenthesis is r(100) and leaves r() untouched.
        for args in ["\"1 2\", max(2", "\"1 2\", min (1", "\"1 2\", range(>0"] {
            assert_eq!(
                numlist_probe(args),
                (100, Some("7 8 9".to_string())),
                "numlist {args}"
            );
        }
        // Compound conditions: an operator continues the expression across blanks, so a
        // parenthesized last operand glued to the command word is juxtaposition (r(133)).
        let run = |body: &str| {
            let wd = tempfile::tempdir().unwrap();
            let mut session = StataSession::new(wd.path());
            let rc = session
                .run_script(&format!("scalar x = 0\n{body}"))
                .map_or_else(|e| e.rc(), |_| 0);
            let x = match session.scalar("x") {
                Some(StataScalar::Float(v)) => *v,
                other => panic!("{body:?}: {other:?}"),
            };
            (rc, x)
        };
        for (body, expected) in [
            ("if(1) & (1)scalar x = 1\n", (133, 0.0)),
            (
                "if 0 scalar x = 2\nelse if(1) & (1)scalar x = 1\n",
                (133, 0.0),
            ),
            ("if (1) & (1)scalar x = 1\n", (133, 0.0)),
            ("if(0) | (1)scalar x = 1\n", (133, 0.0)),
            ("if 1 & (1)scalar x = 1\n", (133, 0.0)),
            ("if (1) + 1 > (1)scalar x = 1\n", (133, 0.0)),
            ("if(1)&(1)scalar x = 1\n", (133, 0.0)),
            ("if (1) & (1) & (1)scalar x = 1\n", (133, 0.0)),
            ("if (1) == (1)scalar x = 1\n", (133, 0.0)),
            ("if(1) & (1) scalar x = 1\n", (0, 1.0)),
            ("if(1) & 1 scalar x = 1\n", (0, 1.0)),
            ("if(0) | (1) scalar x = 1\n", (0, 1.0)),
            ("if(1) & (0) scalar x = 1\n", (0, 0.0)),
            (
                "if 0 scalar x = 2\nelse if(1) & (1) scalar x = 1\n",
                (0, 1.0),
            ),
        ] {
            assert_eq!(run(body), expected, "{body:?}");
        }
    }

    #[test]
    fn wave2e_m13_virtual_builtin_color_styles_contract() {
        // 1. Table invariant: strictly sorted, 90 documented entries, valid `set rgb` payload.
        assert_eq!(BUILTIN_COLOR_STYLES.len(), 90);
        assert!(
            BUILTIN_COLOR_STYLES.windows(2).all(|w| w[0].0 < w[1].0),
            "BUILTIN_COLOR_STYLES must stay strictly sorted for binary search"
        );
        for (name, body) in BUILTIN_COLOR_STYLES {
            assert!(name.starts_with("color-") && name.ends_with(".style"));
            assert!(body.starts_with("set rgb \"") && body.ends_with("\"\n"));
            assert_eq!(builtin_color_style(name), Some(*body));
        }
        assert_eq!(builtin_color_style("color-White.style"), None);
        assert_eq!(builtin_color_style("color-nosuch.style"), None);

        // 2. Virtual path matching rejects traversal, leading slash, and unknown subdirs.
        assert_eq!(
            builtin_color_style_bytes_for_path(Path::new(
                "__rustata_builtin__/style/color-white.style"
            )),
            Some(b"set rgb \"255 255 255\"\n".as_slice())
        );
        assert_eq!(
            builtin_color_style_bytes_for_path(Path::new("__rustata_builtin__/c/color-navy.style")),
            Some(b"set rgb \"26 71 111\"\n".as_slice())
        );
        assert_eq!(
            builtin_color_style_bytes_for_path(Path::new(
                "/__rustata_builtin__/style/color-white.style"
            )),
            None
        );
        assert_eq!(
            builtin_color_style_bytes_for_path(Path::new(
                "__rustata_builtin__/../style/color-white.style"
            )),
            None
        );
        assert_eq!(
            builtin_color_style_bytes_for_path(Path::new(
                "__rustata_builtin__/other/color-white.style"
            )),
            None
        );
        assert!(is_virtual_builtin_root(Path::new("__rustata_builtin__")));
        assert!(is_virtual_builtin_root(Path::new("__rustata_builtin__/")));
        assert!(is_virtual_builtin_style_dir(Path::new(
            "__rustata_builtin__/style"
        )));
        assert!(is_virtual_builtin_style_dir(Path::new(
            "__rustata_builtin__/style/"
        )));
        assert!(!is_virtual_builtin_style_dir(Path::new(
            "__rustata_builtin__/c"
        )));
        assert_eq!(
            list_virtual_builtin_dir(Path::new("__rustata_builtin__"), "dirs"),
            Some(vec!["style"])
        );
        assert_eq!(
            list_virtual_builtin_dir(Path::new("__rustata_builtin__/style"), "files")
                .map(|v| v.len()),
            Some(90)
        );

        // 3. `ado_search_dirs` never leaks the synthetic virtual root, while `findfile` / Mata
        //    `findfile` / `dir` / `cat` / `fopen` / `adopath ++` override / `adopath - BASE` /
        //    confined workspace policy / write-refusal all hold without touching disk.
        let wd = tempfile::tempdir().unwrap();
        let override_dir = wd.path().join("override");
        std::fs::create_dir_all(override_dir.join("style")).unwrap();
        std::fs::write(
            override_dir.join("style").join("color-white.style"),
            "set rgb \"1 2 3\"\n",
        )
        .unwrap();

        let mut session = StataSession::new(wd.path());
        session.set_workspace_policy(
            crate::session::WorkspaceRootPolicy::confined(wd.path()).unwrap(),
        );
        assert!(
            ado_search_dirs(&session)
                .iter()
                .all(|p| p != Path::new(VIRTUAL_BUILTIN_ROOT_DIR)),
            "ado_search_dirs must exclude synthetic virtual root"
        );
        session
            .run_script(
                r#"
mata:
p = findfile("color-white.style")
st_strscalar("p_cat", cat(p))
fh = fopen(p, "r")
st_strscalar("p_fget", fget(fh))
fclose(fh)
st_numscalar("rc_w", _fopen(p, "w"))
st_numscalar("rc_rw", _fopen(p, "rw"))
st_numscalar("rc_a", _fopen(p, "a"))
st_numscalar("rc_root_w", _fopen("__rustata_builtin__", "w"))
st_numscalar("rc_dir_w", _fopen("__rustata_builtin__/style", "w"))
st_numscalar("rc_miss_w", _fopen("__rustata_builtin__/style/nope.style", "w"))
st_numscalar("rc_unlink", _unlink(p))
st_numscalar("rc_mkdir", _mkdir("__rustata_builtin__/extra"))
st_numscalar("rc_rmdir", _rmdir("__rustata_builtin__/style"))
st_numscalar("rc_chdir", _chdir("__rustata_builtin__"))
st_numscalar("n_virtual", rows(dir(pathjoin(pathsubsysdir("BASE"), "style"), "files", "color-*.style")))
end
"#,
            )
            .unwrap();
        assert_eq!(
            session.scalar("p_cat"),
            Some(&StataScalar::String("set rgb \"255 255 255\"".to_string()))
        );
        assert_eq!(
            session.scalar("p_fget"),
            Some(&StataScalar::String("set rgb \"255 255 255\"".to_string()))
        );
        assert_eq!(session.scalar("rc_w"), Some(&StataScalar::Float(-602.0)));
        assert_eq!(session.scalar("rc_rw"), Some(&StataScalar::Float(-603.0)));
        assert_eq!(session.scalar("rc_a"), Some(&StataScalar::Float(-603.0)));
        assert_eq!(
            session.scalar("rc_root_w"),
            Some(&StataScalar::Float(-602.0))
        );
        assert_eq!(
            session.scalar("rc_dir_w"),
            Some(&StataScalar::Float(-602.0))
        );
        assert_eq!(
            session.scalar("rc_miss_w"),
            Some(&StataScalar::Float(-603.0))
        );
        assert_eq!(
            session.scalar("rc_unlink"),
            Some(&StataScalar::Float(-693.0))
        );
        assert_eq!(session.scalar("rc_mkdir"), Some(&StataScalar::Float(693.0)));
        assert_eq!(session.scalar("rc_rmdir"), Some(&StataScalar::Float(693.0)));
        assert_eq!(session.scalar("rc_chdir"), Some(&StataScalar::Float(170.0)));
        assert_eq!(session.scalar("n_virtual"), Some(&StataScalar::Float(90.0)));
        assert!(
            !wd.path().join(VIRTUAL_BUILTIN_ROOT_DIR).exists(),
            "virtual namespace must never materialize on disk"
        );

        // `adopath ++` shadows built-in `BASE`, and `adopath - BASE` removes built-in lookup.
        session
            .run_script(&format!(
                r#"
adopath ++ "{}"
mata:
st_strscalar("ov_cat", cat(findfile("color-white.style")))
end
adopath - "{}"
adopath - BASE
mata:
st_numscalar("dropped_len", strlen(findfile("color-white.style")))
end
"#,
                override_dir.display(),
                override_dir.display()
            ))
            .unwrap();
        assert_eq!(
            session.scalar("ov_cat"),
            Some(&StataScalar::String("set rgb \"1 2 3\"".to_string()))
        );
        assert_eq!(
            session.scalar("dropped_len"),
            Some(&StataScalar::Float(0.0))
        );

        // 4. R2 security & hygiene regressions:
        //    - `./__rustata_builtin__`, `sub/../__rustata_builtin__`, and `<wd>/__rustata_builtin__`
        //      never materialize on disk.
        //    - `__rustata_builtin__/../../outside_secret.txt` never bypasses `WorkspaceRootPolicy`
        //      confinement (`cat` fails r(603), `fileexists`/`direxists`/`dir` return 0/empty).
        //    - `confirm file` / `confirm new file` recognize virtual `findfile` `r(fn)` paths and
        //      enforce confinement on `..` traversals.
        //    - Dangling symlinks are skipped by `dir(..., "other", "*")` (Stata 19.5 parity).
        let outer = tempfile::tempdir().unwrap();
        let outside_secret = outer.path().join("outside_secret.txt");
        std::fs::write(&outside_secret, "SECRET_OUTSIDE_WORKSPACE_ROOT\n").unwrap();
        let inner_work = outer.path().join("work");
        std::fs::create_dir_all(inner_work.join("sub")).unwrap();
        let sym_dir = inner_work.join("dtest");
        std::fs::create_dir_all(&sym_dir).unwrap();
        std::fs::write(sym_dir.join("real.txt"), "ok\n").unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(sym_dir.join("real.txt"), sym_dir.join("sym_good.txt"))
                .unwrap();
            std::os::unix::fs::symlink(
                sym_dir.join("does_not_exist.txt"),
                sym_dir.join("sym_dangling"),
            )
            .unwrap();
        }
        let mut confined = StataSession::new(&inner_work);
        confined.set_workspace_policy(
            crate::session::WorkspaceRootPolicy::confined(&inner_work).unwrap(),
        );
        let abs_v_file = inner_work.join("__rustata_builtin__").join("on_disk.txt");
        confined
            .run_script(&format!(
                r#"
quietly findfile color-white.style
local vfn "`r(fn)'"
capture confirm file "`vfn'"
scalar cf_ok = _rc
capture confirm new file "`vfn'"
scalar cf_new_exists = _rc
capture confirm file "__rustata_builtin__/style"
scalar cf_dir = _rc
capture confirm new file "__rustata_builtin__/style/nope.style"
scalar cf_new_ro = _rc
capture confirm file "__rustata_builtin__/../../outside_secret.txt"
scalar cf_escape = _rc

capture mata: _ = cat("__rustata_builtin__/../../outside_secret.txt")
scalar rc_cat_escape = _rc
capture mata: _ = cat("./__rustata_builtin__/../../outside_secret.txt")
scalar rc_cat_dot_escape = _rc
capture mata: _ = cat("__rustata_builtin__/style/nope.style")
scalar rc_cat_virt_miss = _rc

mata:
st_numscalar("rc_mk_dot", _mkdir("./__rustata_builtin__"))
st_numscalar("rc_mk_sub", _mkdir("sub/../__rustata_builtin__"))
st_numscalar("rc_mk_abs", _mkdir("{abs_v_dir}"))
st_numscalar("rc_fw_dot", _fopen("./__rustata_builtin__/on_disk.txt", "w"))
st_numscalar("rc_fw_sub", _fopen("sub/../__rustata_builtin__/on_disk.txt", "w"))
st_numscalar("rc_fw_abs", _fopen("{abs_v_file}", "w"))
st_numscalar("rc_cd_dot", _chdir("./__rustata_builtin__"))
st_numscalar("fex_escape", fileexists("__rustata_builtin__/../../outside_secret.txt"))
st_numscalar("dex_escape", direxists("__rustata_builtin__/../.."))
st_numscalar("dir_escape", rows(dir("__rustata_builtin__/../..", "files", "outside_*.txt")))
st_numscalar("fex_virt_miss", fileexists("__rustata_builtin__/style/nope.style"))
st_numscalar("dex_virt_c", direxists("__rustata_builtin__/c"))
st_numscalar("dir_virt_c", rows(dir("__rustata_builtin__/c", "files", "*")))
st_numscalar("sym_dang_other", anyof(dir("dtest", "other", "*"), "sym_dangling"))
st_numscalar("sym_dang_files", anyof(dir("dtest", "files", "*"), "sym_dangling"))
st_numscalar("sym_good_files", anyof(dir("dtest", "files", "*"), "sym_good.txt"))
end
"#,
                abs_v_dir = inner_work.join("__rustata_builtin__").display(),
                abs_v_file = abs_v_file.display(),
            ))
            .unwrap();
        assert_eq!(confined.scalar("cf_ok"), Some(&StataScalar::Float(0.0)));
        assert_eq!(
            confined.scalar("cf_new_exists"),
            Some(&StataScalar::Float(602.0))
        );
        assert_eq!(confined.scalar("cf_dir"), Some(&StataScalar::Float(601.0)));
        assert_eq!(
            confined.scalar("cf_new_ro"),
            Some(&StataScalar::Float(603.0))
        );
        assert_eq!(
            confined.scalar("cf_escape"),
            Some(&StataScalar::Float(603.0))
        );
        assert_eq!(
            confined.scalar("rc_cat_escape"),
            Some(&StataScalar::Float(603.0))
        );
        assert_eq!(
            confined.scalar("rc_cat_dot_escape"),
            Some(&StataScalar::Float(603.0))
        );
        assert_eq!(
            confined.scalar("rc_cat_virt_miss"),
            Some(&StataScalar::Float(601.0))
        );
        assert_eq!(
            confined.scalar("rc_mk_dot"),
            Some(&StataScalar::Float(693.0))
        );
        assert_eq!(
            confined.scalar("rc_mk_sub"),
            Some(&StataScalar::Float(693.0))
        );
        assert_eq!(
            confined.scalar("rc_mk_abs"),
            Some(&StataScalar::Float(693.0))
        );
        assert_eq!(
            confined.scalar("rc_fw_dot"),
            Some(&StataScalar::Float(-603.0))
        );
        assert_eq!(
            confined.scalar("rc_fw_sub"),
            Some(&StataScalar::Float(-603.0))
        );
        assert_eq!(
            confined.scalar("rc_fw_abs"),
            Some(&StataScalar::Float(-603.0))
        );
        assert_eq!(
            confined.scalar("rc_cd_dot"),
            Some(&StataScalar::Float(170.0))
        );
        assert_eq!(
            confined.scalar("fex_escape"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("dex_escape"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("dir_escape"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("fex_virt_miss"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("dex_virt_c"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("dir_virt_c"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("sym_dang_other"),
            Some(&StataScalar::Float(0.0))
        );
        assert_eq!(
            confined.scalar("sym_dang_files"),
            Some(&StataScalar::Float(0.0))
        );
        #[cfg(unix)]
        assert_eq!(
            confined.scalar("sym_good_files"),
            Some(&StataScalar::Float(1.0))
        );
        assert!(
            !inner_work.join(VIRTUAL_BUILTIN_ROOT_DIR).exists(),
            "virtual namespace must never materialize on disk via ./ or relative/absolute paths"
        );
    }

    #[test]
    fn aie279_m4_dir_marker_cache_detects_live_marker_creation() {
        let td = tempfile::tempdir().unwrap();
        let sub = td.path().join("pkg/sub");
        std::fs::create_dir_all(&sub).unwrap();
        assert!(!is_stata_installation_dir(&sub));
        // Creating a marker immediately (same jiffy) in an ancestor must be detected immediately.
        std::fs::write(td.path().join("pkg/stata.lic"), b"").unwrap();
        assert!(is_stata_installation_dir(&sub));
        assert!(is_stata_corp_dir_for_site(&sub));
        // Case-insensitive ado/{base,site,updates} checks.
        assert!(is_stata_installation_dir(&td.path().join("ADO/Base")));
        assert!(is_stata_installation_dir(&td.path().join("ado/site")));
        assert!(!is_stata_corp_dir_for_site(&td.path().join("ado/site")));
        assert!(is_stata_corp_dir_for_site(&td.path().join("ado/UPDATES")));
    }

    /// One search looks at each folder once; the next search looks again.
    #[test]
    fn a_search_looks_at_each_folder_once() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("pkg/sub")).unwrap();
        std::fs::create_dir_all(root.join("other")).unwrap();
        let search = MarkerSearch::start();
        assert!(!any_ancestor_has_stata_marker(&root.join("pkg/sub")));
        std::fs::write(root.join("pkg/stata.lic"), b"").unwrap();
        std::fs::write(root.join("other/stata.lic"), b"").unwrap();
        assert!(!any_ancestor_has_stata_marker(&root.join("pkg/sub")));
        assert!(!any_ancestor_has_stata_marker(&root.join("pkg")));
        // A folder that was not looked at yet, also beside one that was.
        assert!(any_ancestor_has_stata_marker(&root.join("other")));
        assert!(any_ancestor_has_stata_marker(&root.join("other")));
        drop(search);
        assert!(any_ancestor_has_stata_marker(&root.join("pkg/sub")));
        assert!(!any_ancestor_has_stata_marker(&root));
    }

    /// The kept answer counts for the same text and the same command only.
    #[test]
    fn the_answer_for_an_ado_file_follows_its_text() {
        let path = Path::new("ado/zz_a.ado");
        let ask = |command: &str, text: &str| defines_command(path, command, text.into());
        let (a, b) = ("program define zz_a\nend\n", "program define zz_b\nend\n");
        for _ in 0..2 {
            assert!(ask("zz_a", a));
            assert!(!ask("zz_a", b));
            assert!(ask("zz_b", b));
            assert!(!ask("zz_a", ""));
            assert!(!ask("zz_a", "/* program define zz_a\nend */\n"));
        }
        // An unchanged text is not parsed again: a planted answer comes back.
        assert!(ask("zz_a", a));
        ANSWERS.with_borrow_mut(|answers| answers.get_mut(path).unwrap().defines = false);
        assert!(!ask("zz_a", a));
        assert!(ask("zz_a", "program define zz_a\n\nend\n"));
        // Many files do not pile up.
        for k in 0..200 {
            defines_command(Path::new(&format!("ado/{k}.ado")), "zz_a", a.into());
        }
        assert!(ANSWERS.with_borrow(std::collections::HashMap::len) <= 64);
    }
}
