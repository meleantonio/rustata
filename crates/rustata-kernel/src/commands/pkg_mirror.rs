//! Deterministic `ssc` / `net` / `ado` package installation from a pinned local mirror, built-in
//! native companions, or live HTTPS / Boston College RePEc SSC.
//!
//! Package resolution follows strict deterministic precedence:
//!
//! 1. **Local mirror override (`RUSTATA_PKG_MIRROR`)**: session global macro `RUSTATA_PKG_MIRROR`,
//!    else environment variable `RUSTATA_PKG_MIRROR`. When configured, `ssc` stays 100% offline
//!    and resolves against `<mirror>/manifest.json` and the built-in pinned catalog
//!    ([`builtin_manifest`]), verifying every member's SHA-256 before writing anything.
//! 2. **Built-in native companion packages** (`reghdfe`, `ivreghdfe`, `ivreg2`, `ppmlhdfe`,
//!    `estout`, `gtools`, `outreg2`, `outreg`, `rdrobust`, `xtivreg2`, `avar`, `condivreg`,
//!    `shp2dta`, `spmap`, `ineqdeco`, `coefplot`, `grc1leg`, `cem`): clean-room
//!    version-probe headers generated here with zero third-party bytes; native Rust dispatch in
//!    `runtime::dispatch_command` takes priority over companion stubs.
//! 3. **Live HTTPS fetch** (when online and permitted by [`crate::session::NetworkPolicy`]):
//!    Boston College RePEc SSC (`https://fmwww.bc.edu/repec/bocode/<letter>/`, with explicit
//!    built-in fallback to `http://fmwww.bc.edu/repec/bocode/<letter>/` only when Boston College's
//!    port 443 refuses TLS) or explicit `https://` URLs via `net from` / `net install ..., from()`.
//!    Disabled when `--offline`, `RUSTATA_OFFLINE=1`, inside confined `serve` sessions (unless
//!    opted in), under `RestrictedExecutionPolicy`, in `MemoryFs`, or on `wasm32` (`r(631)`).
//!
//! **Security & clean-room invariants (mandatory):**
//! - Opaque binary members (`.plugin`, `.dll`, `.so`, `.dylib`, `.mlib`, `.mo`, `.jar`, `.exe`,
//!   `.pkg` `g`/`G`/`h` lines, or ELF/Mach-O/PE/NUL payloads disguised as `.ado`/`.mata`) are
//!   refused with `r(199)` before any file is written, leaving `PLUS` untouched.
//! - Path traversal (`..`, absolute paths, NULs, control chars) and symlinks are rejected before
//!   writing; remote payloads are bounded in member count, per-file size, total size, redirect
//!   count, and timeouts; StataCorp hosts (`stata.com`, `stata-press.com`) are blocked (`r(199)`).
//! - Files stage into a temporary staging directory, record SHA-256 digests in the deterministic
//!   `stata.trk` ledger, and commit atomically into managed `PLUS` (`$RUSTATA_ADO_HOME` /
//!   `~/.rustata/ado/plus`, never host Stata `~/ado/plus`), with full rollback on any I/O failure.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::collections::btree_map::{BTreeMap, Entry};
use std::ffi::OsStr;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::commands::{ParsedOption, parse_options, split_options, unquote_stata_string};
use crate::runtime::ado_loader::{
    clean_room_source_check, is_stata_installation_dir, safe_open, source_sha256_hex,
};
use crate::session::{
    AdoSysdirs, CancelToken, ConfinedDir, ConfinedOpenError, INTERRUPTED_MESSAGE, INTERRUPTED_RC,
    PathAccess, SessionError, StataSession, WorkspaceRootPolicy, workspace::canonical_form,
};

/// Environment variable naming the local package mirror root.
pub const MIRROR_ENV: &str = "RUSTATA_PKG_MIRROR";
/// Session global macro naming the local package mirror root (takes precedence over
/// [`MIRROR_ENV`]).
pub const MIRROR_GLOBAL: &str = "RUSTATA_PKG_MIRROR";
/// Environment variable overriding the live SSC archive base URL (e.g. for institutional mirrors
/// or loopback test servers). Environment-only so untrusted `.do` scripts cannot redirect `ssc`.
pub const SSC_BASE_URL_ENV: &str = "RUSTATA_SSC_BASE_URL";
/// Environment variable overriding the GitHub raw base URL used by verified pure-source GitHub
/// fallbacks (e.g. for institutional mirrors or loopback test servers). Environment-only so
/// untrusted `.do` scripts cannot redirect GitHub pure-source pins.
pub const GITHUB_RAW_BASE_URL_ENV: &str = "RUSTATA_GITHUB_RAW_BASE_URL";
/// Default GitHub raw base URL for immutable commit-pinned pure-source fallbacks.
pub const DEFAULT_GITHUB_RAW_BASE_URL: &str = "https://raw.githubusercontent.com";
/// Environment variable permitting loopback `http://127.0.0.1` / `http://localhost` `net` URLs in
/// unrestricted sessions (for local test servers; always ignored in confined sessions).
pub const ALLOW_LOOPBACK_HTTP_ENV: &str = "RUSTATA_ALLOW_LOOPBACK_HTTP";
/// Default Boston College RePEc SSC base URL (HTTPS attempted first).
pub const DEFAULT_SSC_BASE_URL: &str = "https://fmwww.bc.edu/repec/bocode";
/// Canonical Boston College RePEc SSC HTTP fallback used only when `fmwww.bc.edu:443` fails TLS
/// handshake (Boston College's Apache host currently serves RePEc over plain HTTP).
pub const SSC_FALLBACK_HTTP_BASE_URL: &str = "http://fmwww.bc.edu/repec/bocode";
/// Session global macro recording the directory or URL of the last `net from <source>`.
pub const NET_FROM_GLOBAL: &str = "RUSTATA_NET_FROM";
/// Session global macro recording the `net set ado` install target (codeword or directory).
pub const NET_ADO_GLOBAL: &str = "RUSTATA_NET_ADO";
/// Pinned mirror manifest file name (in a mirror root or a `from()` directory).
pub const MANIFEST_FILE: &str = "manifest.json";
/// Schema identifier every mirror manifest must declare.
pub const MANIFEST_SCHEMA: &str = "rustata-pkg-mirror/1";
/// Package ledger file name in an install directory.
pub const LEDGER_FILE: &str = "stata.trk";
/// Extensions of opaque binary members (never installed: they cannot be verified clean-room).
pub const OPAQUE_BINARY_EXTENSIONS: &[&str] =
    &["plugin", "dll", "so", "dylib", "mlib", "mo", "jar", "exe"];
/// Extensions of compiled native-code / platform binaries (always refused; cannot be replaced by
/// `.mata` sources).
pub const HARD_NATIVE_BINARY_EXTENSIONS: &[&str] = &["plugin", "dll", "so", "dylib", "jar", "exe"];
/// Extensions of Stata-compiled Mata binary libraries (never downloaded or written; eligible for
/// clean-room source-only `.mata` replacement when pure `.mata` source is available).
pub const MATA_BINARY_EXTENSIONS: &[&str] = &["mlib", "mo"];
/// Maximum size in bytes of a remote `.pkg` metadata file (512 KiB).
pub const MAX_PKG_FILE_BYTES: usize = 512 * 1024;
/// Maximum size in bytes of one remote package member file (16 MiB).
pub const MAX_MEMBER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum cumulative size in bytes across all members of one remote package (64 MiB).
pub const MAX_PACKAGE_TOTAL_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of member files permitted in a single `.pkg`.
pub const MAX_PACKAGE_MEMBERS: usize = 512;
/// Maximum number of HTTP redirects followed for a remote package fetch.
pub const MAX_REDIRECTS: usize = 5;
/// Diagnostic suffix for still-unimplemented auxiliary `ssc`/`net` subcommands.
pub const LIVE_NETWORK_DEFERRED: &str = "subcommand is not implemented in this build";
/// `bundle_license` / `dependency_license` text of Rustata's own companion headers.
pub const COMPANION_LICENSE: &str =
    "MIT OR Apache-2.0 (Rustata clean-room companion header; no third-party bytes)";

/// The pure-source packages the pinned catalog must cover (frozen gauntlet slots `#11`-`#30`
/// plus their shared Mata/utility dependencies; `cem` and `grc1leg` are native companions).
pub const REQUIRED_WAVE2_PACKAGES: &[&str] = &[
    "iebaltab",
    "rwolf2",
    "mhtreg",
    "did_multiplegt_dyn",
    "did_imputation",
    "csdid",
    "drdid",
    "eventstudyinteract",
    "boottest",
    "sdid",
    "weakivtest",
    "regsensitivity",
    "rdperm",
    "sreg",
    "ivcrc",
    "ftools",
    "moremata",
];

/// Commands dispatched natively by `runtime::dispatch_command` ahead of any disk `.ado`
/// (native companion families plus built-in data-management helpers).
pub const NATIVE_DISPATCH_COMMANDS: &[&str] = &[
    "reghdfe",
    "ivreghdfe",
    "ivreg2",
    "ranktest",
    "ppmlhdfe",
    "estout",
    "esttab",
    "eststo",
    "estadd",
    "estpost",
    "fasterxtile",
    "gcollapse",
    "gegen",
    "gisid",
    "gduplicates",
    "gdistinct",
    "glevelsof",
    "gstats",
    "gunique",
    "greshape",
    "outreg2",
    "outreg",
    "frmttable",
    "rdrobust",
    "rdbwselect",
    "rdplot",
    "xtivreg2",
    "avar",
    "condivreg",
    "shp2dta",
    "spmap",
    "ineqdeco",
    "coefplot",
    "grc1leg",
    "cem",
    "unique",
    "distinct",
    "ereplace",
    "winsor",
    "winsor2",
    "renvars",
    "mat2txt",
];

const RC_NOT_INSTALLED: i32 = 111;
const RC_SYNTAX: i32 = 198;
const RC_UNSUPPORTED: i32 = 199;
const RC_NOT_FOUND: i32 = 601;
const RC_EXISTS: i32 = 602;
const RC_IO: i32 = 603;
const RC_FORMAT: i32 = 610;
const RC_NET_HOST_NOT_FOUND: i32 = 631;
const RC_CHECKSUM: i32 = 639;
#[cfg(not(target_arch = "wasm32"))]
const RC_NET_REMOTE_FAILED: i32 = 677;

fn fail(rc: i32, message: impl Into<String>) -> SessionError {
    SessionError::runtime(rc, message)
}

// =============================================================================================
// Manifest schema
// =============================================================================================

/// What a package's members are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageKind {
    /// Plain-text `.ado` / `.mata` / `.sthlp` / ... sources, verified by SHA-256.
    PureSource,
    /// Rustata-generated version-probe companion headers for natively dispatched commands.
    NativeCompanion,
    /// Requires compiled plugins / shared libraries / `.mlib`: never installed (`r(199)`).
    OpaqueBinary,
}

impl PackageKind {
    /// Manifest spelling (`pure_source`, `native_companion`, `opaque_binary`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PureSource => "pure_source",
            Self::NativeCompanion => "native_companion",
            Self::OpaqueBinary => "opaque_binary",
        }
    }
}

/// One member file of a mirror package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MirrorMember {
    /// Installed file name (one path component, e.g. `ftools.ado`).
    pub file: String,
    /// Location relative to the mirror root (`/`-separated); defaults to `<package>/<file>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Expected lowercase hex SHA-256 of the member bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Ancillary file: copied into the working directory, and only with the `all` option.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ancillary: bool,
}

/// One pinned Stata dependency package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MirrorPackage {
    /// Package name (`ssc install <name>`).
    pub name: String,
    /// One-line description.
    #[serde(default)]
    pub title: String,
    /// Exact upstream version (or a description of the pinned snapshot).
    pub version: String,
    /// Pinned upstream Git commit, when the package comes from a Git repository.
    #[serde(default)]
    pub git_sha: Option<String>,
    /// Upstream `Distribution-Date`, when known.
    #[serde(default)]
    pub distribution_date: Option<String>,
    /// Upstream origin (repository, deposit DOI, or archive).
    pub source: String,
    /// Licence of the replication bundle the package was vendored from (`None` when it comes
    /// from its own upstream rather than from a replication bundle).
    pub bundle_license: Option<String>,
    /// Licence of the Stata dependency package itself.
    pub dependency_license: String,
    /// Member kind.
    pub kind: PackageKind,
    /// Member files.
    pub members: Vec<MirrorMember>,
}

/// A pinned package mirror manifest (`manifest.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MirrorManifest {
    /// Must equal [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// Pinned packages.
    pub packages: Vec<MirrorPackage>,
}

impl MirrorManifest {
    /// Parse and validate a manifest.
    pub fn from_json(text: &str) -> Result<Self, String> {
        Self::from_json_with_rc(text).map_err(|(_, msg)| msg)
    }

    /// Parse and validate a manifest, preserving `r(199)` for unsupported/reserved members.
    fn from_json_with_rc(text: &str) -> Result<Self, (i32, String)> {
        let manifest: Self = serde_json::from_str(text)
            .map_err(|err| (RC_FORMAT, format!("invalid manifest JSON: {err}")))?;
        manifest.validate_with_rc()?;
        Ok(manifest)
    }

    /// Pretty JSON (the `manifest.json` form).
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("manifest serializes")
    }

    /// Check the schema identifier, every package, and package-name uniqueness.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_rc().map_err(|(_, msg)| msg)
    }

    fn validate_with_rc(&self) -> Result<(), (i32, String)> {
        if self.schema != MANIFEST_SCHEMA {
            return Err((
                RC_FORMAT,
                format!(
                    "manifest schema {:?} is not {MANIFEST_SCHEMA:?}",
                    self.schema
                ),
            ));
        }
        let mut names = BTreeSet::new();
        for package in &self.packages {
            package.validate_with_rc()?;
            if !names.insert(package.name.to_ascii_lowercase()) {
                return Err((
                    RC_FORMAT,
                    format!("package {} is listed twice", package.name),
                ));
            }
        }
        Ok(())
    }

    /// The package named `name` (case-insensitive).
    #[must_use]
    pub fn package(&self, name: &str) -> Option<&MirrorPackage> {
        self.packages
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }
}

impl MirrorPackage {
    /// Check names, member paths, digests, licences and install-target uniqueness.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_rc().map_err(|(_, msg)| msg)
    }

    fn validate_with_rc(&self) -> Result<(), (i32, String)> {
        let name = &self.name;
        if !is_valid_package_name(name) {
            return Err((RC_FORMAT, format!("invalid package name {name:?}")));
        }
        if self.version.trim().is_empty() {
            return Err((RC_FORMAT, format!("package {name}: version is empty")));
        }
        if self.source.trim().is_empty() {
            return Err((RC_FORMAT, format!("package {name}: source is empty")));
        }
        if self.dependency_license.trim().is_empty() {
            return Err((
                RC_FORMAT,
                format!("package {name}: dependency_license is empty"),
            ));
        }
        if self
            .bundle_license
            .as_ref()
            .is_some_and(|l| l.trim().is_empty())
        {
            return Err((
                RC_FORMAT,
                format!("package {name}: bundle_license must be null or non-empty"),
            ));
        }
        if let Some(sha) = &self.git_sha
            && !(sha.len() >= 7 && sha.len() <= 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err((
                RC_FORMAT,
                format!("package {name}: invalid git_sha {sha:?}"),
            ));
        }
        if self.members.is_empty() {
            return Err((RC_FORMAT, format!("package {name}: no members")));
        }
        let mut targets = BTreeSet::new();
        for member in &self.members {
            if !is_valid_member_file(&member.file) {
                return Err((
                    RC_FORMAT,
                    format!("package {name}: invalid member file name {:?}", member.file),
                ));
            }
            if is_reserved_source_library_file(&member.file) {
                return Err((
                    RC_UNSUPPORTED,
                    format!(
                        "package {name}: member {:?} uses reserved Rustata source-library extension",
                        member.file
                    ),
                ));
            }
            if let Some(path) = &member.path {
                check_relative_path(path).map_err(|why| {
                    (
                        RC_FORMAT,
                        format!("package {name}: member path {path:?} {why}"),
                    )
                })?;
                if is_reserved_source_library_file(path) {
                    return Err((
                        RC_UNSUPPORTED,
                        format!(
                            "package {name}: member path {path:?} uses reserved Rustata source-library extension"
                        ),
                    ));
                }
            }
            if let Some(sha) = &member.sha256
                && !is_sha256_hex(sha)
            {
                return Err((
                    RC_FORMAT,
                    format!(
                        "package {name}: member {} has an invalid sha256 {sha:?}",
                        member.file
                    ),
                ));
            }
            if self.kind == PackageKind::NativeCompanion
                && (member.ancillary || !member.file.ends_with(".ado"))
            {
                return Err((
                    RC_FORMAT,
                    format!(
                        "package {name}: native companion member {} must be a non-ancillary .ado",
                        member.file
                    ),
                ));
            }
            let key = (member.ancillary, member.file.to_ascii_lowercase());
            if !targets.insert(key) {
                return Err((
                    RC_FORMAT,
                    format!("package {name}: member {} is listed twice", member.file),
                ));
            }
        }
        Ok(())
    }

    /// Mirror-relative location of `member` (`<package>/<file>` unless set explicitly).
    #[must_use]
    pub fn member_path(&self, member: &MirrorMember) -> String {
        member
            .path
            .clone()
            .unwrap_or_else(|| format!("{}/{}", self.name, member.file))
    }

    /// Members that are opaque binaries (by installed filename or source path extension).
    #[must_use]
    pub fn opaque_binary_members(&self) -> Vec<&str> {
        self.members
            .iter()
            .filter(|m| {
                is_opaque_binary(&m.file) || m.path.as_deref().is_some_and(is_opaque_binary)
            })
            .map(|m| m.file.as_str())
            .collect()
    }

    /// Whether this package includes at least one non-ancillary `.mata` file.
    #[must_use]
    fn has_dot_mata_member(&self) -> bool {
        self.members.iter().any(|m| {
            !m.ancillary
                && Path::new(&m.file)
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("mata"))
        })
    }

    /// Classify this package's binary posture: pure source, clean-room `.mata` source-only
    /// fallback (skipping `.mlib`/`.mo` with zero hard native plugins), or refused (`r(199)`).
    ///
    /// Inspects BOTH `member.file` and `member.path` before any file is opened so a manifest can
    /// never point a benign `.ado`/`.mata` target at a compiled binary source path.
    #[must_use]
    fn classify_binaries(&self) -> BinaryDisposition {
        let mut binaries = Vec::new();
        let mut has_hard_native = self.kind == PackageKind::OpaqueBinary;
        for m in &self.members {
            let file_bin = is_opaque_binary(&m.file);
            let file_hard = is_hard_native_binary(&m.file);
            let file_mata = is_mata_binary(&m.file);
            let path_opt = m.path.as_deref();
            let path_bin = path_opt.is_some_and(is_opaque_binary);
            let path_hard = path_opt.is_some_and(is_hard_native_binary);

            if file_hard || path_hard {
                has_hard_native = true;
            }
            // Disguised manifest mapping: benign filename pointing at a binary source path,
            // or Mata binary filename pointing at a non-Mata source path.
            if (!file_bin && path_bin)
                || (file_mata && path_opt.is_some_and(|p| !is_mata_binary(p)))
            {
                has_hard_native = true;
            }
            if file_bin {
                binaries.push(m.file.clone());
            } else if let Some(path) = path_opt
                && path_bin
            {
                binaries.push(path.to_string());
            }
        }
        if has_hard_native {
            return BinaryDisposition::Refused {
                binaries,
                has_hard_native: true,
            };
        }
        if binaries.is_empty() {
            return BinaryDisposition::PureSource;
        }
        let has_mata_source = self.members.iter().any(|m| {
            !m.ancillary
                && is_mata_source_member(&m.file)
                && !m.path.as_deref().is_some_and(is_opaque_binary)
        });
        if has_mata_source {
            BinaryDisposition::MataSourceOnlyFallback {
                skipped_mata_binaries: binaries,
            }
        } else {
            BinaryDisposition::Refused {
                binaries,
                has_hard_native: false,
            }
        }
    }
}

/// Binary-member disposition for an installable package.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BinaryDisposition {
    /// Zero opaque binary members.
    PureSource,
    /// Only compiled Mata binaries (`.mlib`/`.mo`), zero native C/platform plugins, and at least
    /// one non-ancillary `.mata` (or `*_source.sthlp`) source member is bundled.
    MataSourceOnlyFallback { skipped_mata_binaries: Vec<String> },
    /// Genuinely binary-only or requires compiled native plugins (`r(199)`).
    Refused {
        binaries: Vec<String>,
        has_hard_native: bool,
    },
}

/// Wire discriminator for [`BinaryPackageDiagnostic`].
pub const BINARY_PACKAGE_DIAGNOSTIC_KIND: &str = "binary_only_package";
/// Context tag for a refused `ssc install` / `net install` of a binary-only package.
pub const BINARY_PACKAGE_CONTEXT_INSTALL: &str = "install";
/// Context tag for a runtime refusal to load or overwrite a compiled `.mlib`/`.mo` library.
pub const BINARY_PACKAGE_CONTEXT_RUNTIME: &str = "runtime_library";

/// Curated native Rustata equivalent for a binary-only community package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeEquivalentHint {
    /// Built-in Rustata commands covering the package's functionality.
    pub commands: Vec<String>,
    /// Concise factual note describing the native equivalent.
    pub note: String,
}

/// Structured, privacy-safe diagnostic for a binary-only SSC/net package or compiled Mata
/// library refused under Rustata's clean-room pure-Rust architecture (`r(199)`).
///
/// Privacy invariant: every string field contains only normalized package/command names and
/// binary basenames — never host paths, usernames, workspace directories, or dataset values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BinaryPackageDiagnostic {
    /// Wire discriminator (`"binary_only_package"`).
    pub kind: String,
    /// Origin of the refusal: `"install"` (`ssc`/`net install`) or `"runtime_library"` (loading
    /// or replacing a compiled `.mlib`/`.mo` library at runtime).
    pub context: String,
    /// Normalized package name (for `"install"`) or compiled library stem (for `"runtime_library"`).
    pub package: String,
    /// Unresolved Mata function name when a runtime compiled-library lookup triggered the refusal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<String>,
    /// Sanitized basenames of the refused compiled members (e.g. `["lfoo.mlib"]`).
    pub binary_members: Vec<String>,
    /// `"mlib"` (compiled Mata bytecode), `"plugin"` (compiled native plugin/library), or `"mixed"`.
    pub binary_kind: String,
    /// Plain-language clean-room explanation of why compiled binaries cannot be loaded.
    pub reason: String,
    /// Actionable `net install` command when the author publishes `.mata`/`.ado` source.
    pub source_install_hint: String,
    /// Built-in Rustata equivalent when one exists.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_equivalent: Option<NativeEquivalentHint>,
    /// Lightweight, strictly privacy-safe text snippet for flagging a package request.
    pub request_snippet: String,
}

/// Sanitize a binary member filename to a conservative ASCII basename (up to 255 bytes), stripping
/// directory prefixes, commas, whitespace, control characters, and Unicode format/bidi characters.
fn sanitize_binary_member_basename(raw: &str) -> Option<String> {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    if base.is_empty() || base == "." || base == ".." {
        return None;
    }
    let clean: String = base
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
        .take(255)
        .collect();
    let trimmed = clean.trim_matches('.');
    (!trimmed.is_empty()).then_some(clean)
}

fn sanitize_mata_identifier(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    (first_ok && rest_ok && trimmed.len() <= 64).then(|| trimmed.to_string())
}

fn sanitize_package_label(raw: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    let stem = base
        .rsplit_once('.')
        .map_or(base, |(s, ext)| {
            if OPAQUE_BINARY_EXTENSIONS
                .iter()
                .any(|e| ext.eq_ignore_ascii_case(e))
            {
                s
            } else {
                base
            }
        })
        .trim();
    let clean: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .take(64)
        .collect();
    if clean.is_empty() {
        "unknown_package".to_string()
    } else {
        clean
    }
}

/// Curated native Rustata equivalents for binary-only community packages (only commands verified
/// to dispatch natively in Rustata).
#[must_use]
pub fn native_equivalent_for_binary_package(package: &str) -> Option<NativeEquivalentHint> {
    native_equivalent_lookup(package, false)
}

fn native_equivalent_lookup(
    package: &str,
    allow_l_prefix_strip: bool,
) -> Option<NativeEquivalentHint> {
    let lower = package.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    let mut candidates = vec![lower.as_str()];
    if allow_l_prefix_strip
        && let Some(stripped) = lower.strip_prefix('l')
        && stripped.len() >= 2
    {
        candidates.push(stripped);
    }
    for cand in candidates {
        if let Some(comp) = NATIVE_COMPANIONS.iter().find(|c| {
            c.package.eq_ignore_ascii_case(cand)
                || c.commands
                    .iter()
                    .any(|cmd| is_native_dispatch(cmd) && cmd.eq_ignore_ascii_case(cand))
        }) {
            let verified_commands: Vec<String> = comp
                .commands
                .iter()
                .copied()
                .filter(|cmd| is_native_dispatch(cmd))
                .map(str::to_string)
                .collect();
            if !verified_commands.is_empty() {
                return Some(NativeEquivalentHint {
                    commands: verified_commands,
                    note: format!(
                        "Built into Rustata natively; run `ssc install {}` or invoke the command directly.",
                        comp.package
                    ),
                });
            }
        }
        let curated: Option<(&[&str], &str)> = match cand {
            "fastgini" => Some((
                &["ineqdeco"],
                "ineqdeco computes Gini and inequality indices natively in Rustata.",
            )),
            "fastreshape" => Some((
                &["greshape", "reshape"],
                "greshape and reshape are built into Rustata natively.",
            )),
            "fcollapse" => Some((
                &["gcollapse", "collapse"],
                "gcollapse and collapse are built into Rustata natively.",
            )),
            "xtregfe" | "reg2hdfe" | "felsdvreg" => Some((
                &["reghdfe", "areg", "xtreg"],
                "reghdfe, areg, and xtreg absorb fixed effects natively in Rustata.",
            )),
            "ppml" | "poi2hdfe" => Some((
                &["ppmlhdfe", "poisson"],
                "ppmlhdfe and poisson provide Poisson and PPML estimation natively in Rustata.",
            )),
            _ => None,
        };
        if let Some((cmds, note)) = curated {
            return Some(NativeEquivalentHint {
                commands: cmds.iter().map(|c| (*c).to_string()).collect(),
                note: note.to_string(),
            });
        }
    }
    None
}

impl BinaryPackageDiagnostic {
    /// Construct a structured, privacy-safe diagnostic for a refused binary-only package install.
    #[must_use]
    pub fn for_refused_package(
        package: &str,
        raw_binaries: &[String],
        has_hard_native: bool,
    ) -> Self {
        let pkg = sanitize_package_label(package);
        let mut binary_members = Vec::new();
        for raw in raw_binaries {
            if let Some(base) = sanitize_binary_member_basename(raw)
                && !binary_members.contains(&base)
            {
                binary_members.push(base);
            }
        }
        let has_mata = binary_members.iter().any(|m| is_mata_binary(m));
        let has_plugin = has_hard_native || binary_members.iter().any(|m| is_hard_native_binary(m));
        let binary_kind = if has_mata && has_plugin {
            "mixed"
        } else if has_plugin || binary_members.is_empty() {
            "plugin"
        } else {
            "mlib"
        };
        let reason = match binary_kind {
            "mlib" => {
                "Rustata is a clean-room pure-Rust engine that executes Mata source (.mata) only. Compiled Stata Mata libraries (.mlib/.mo) cannot be loaded without readable source."
            }
            "plugin" => {
                "Rustata is a clean-room pure-Rust engine and never loads compiled native Stata plugins or shared libraries (.plugin/.so/.dll/.dylib)."
            }
            _ => {
                "Rustata is a clean-room pure-Rust engine and never loads compiled Stata Mata libraries (.mlib/.mo) or native plugins (.plugin/.so/.dll/.dylib)."
            }
        };
        let source_install_hint = format!("net install {pkg}, from(\"<source_url>\")");
        let native_equivalent = native_equivalent_lookup(&pkg, false);
        let members_summary = if binary_members.is_empty() {
            "compiled plugin members".to_string()
        } else {
            binary_members.join(", ")
        };
        let request_snippet = format!(
            "Rustata package request: {pkg}\nBlocked binary members: {members_summary} ({binary_kind})\nRequested support: pure-source .mata pin or clean-room native equivalent"
        );
        Self {
            kind: BINARY_PACKAGE_DIAGNOSTIC_KIND.to_string(),
            context: BINARY_PACKAGE_CONTEXT_INSTALL.to_string(),
            package: pkg,
            function: None,
            binary_members,
            binary_kind: binary_kind.to_string(),
            reason: reason.to_string(),
            source_install_hint,
            native_equivalent,
            request_snippet,
        }
    }

    /// Construct a structured, privacy-safe diagnostic for a runtime compiled `.mlib`/`.mo`
    /// refusal (never misrepresenting the failure as a failed package install or inferring an SSC
    /// package name from a function/library stem).
    #[must_use]
    pub fn for_runtime_library(raw_basename: &str, function: Option<&str>) -> Self {
        let basename = sanitize_binary_member_basename(raw_basename)
            .unwrap_or_else(|| "unknown.mlib".to_string());
        let stem = sanitize_package_label(&basename);
        let fn_name = function.and_then(sanitize_mata_identifier);
        let reason = "Rustata is a clean-room pure-Rust engine that executes Mata source (.mata) only. Compiled Stata Mata libraries (.mlib/.mo) cannot be loaded without readable source.";
        let source_install_hint = "net install <package>, from(\"<source_url>\")".to_string();
        let native_equivalent = native_equivalent_lookup(&stem, true);
        let header = match &fn_name {
            Some(f) => format!("Rustata compiled library request: {basename} (providing {f}())"),
            None => format!("Rustata compiled library request: {basename}"),
        };
        let request_snippet = format!(
            "{header}\nBlocked binary members: {basename} (mlib)\nRequested support: pure-source .mata pin or clean-room native equivalent"
        );
        Self {
            kind: BINARY_PACKAGE_DIAGNOSTIC_KIND.to_string(),
            context: BINARY_PACKAGE_CONTEXT_RUNTIME.to_string(),
            package: stem,
            function: fn_name,
            binary_members: vec![basename],
            binary_kind: "mlib".to_string(),
            reason: reason.to_string(),
            source_install_hint,
            native_equivalent,
            request_snippet,
        }
    }

    /// Render a readable, scannable multi-line CLI diagnostic message (preserving `r(199)`).
    #[must_use]
    pub fn format_cli_message(&self) -> String {
        let members_label = if self.binary_members.is_empty() {
            "compiled plugin members".to_string()
        } else {
            self.binary_members.join(", ")
        };
        let mut lines = if self.context == BINARY_PACKAGE_CONTEXT_RUNTIME {
            let lead = match &self.function {
                Some(f) => format!(
                    "compiled Mata library {members_label} (providing {f}()) cannot be loaded by Rustata."
                ),
                None => {
                    format!("compiled Mata library {members_label} cannot be loaded by Rustata.")
                }
            };
            vec![lead, format!("Why: {}", self.reason)]
        } else {
            vec![
                format!(
                    "{}: cannot install binary-only package (compiled binaries: {members_label}) — nothing was installed.",
                    self.package
                ),
                format!("Why: {}", self.reason),
            ]
        };
        if let Some(native) = &self.native_equivalent {
            lines.push(format!(
                "Native equivalent: {} — {}",
                native.commands.join(", "),
                native.note
            ));
        }
        if self.context == BINARY_PACKAGE_CONTEXT_RUNTIME {
            lines.push(format!(
                "Install from source: if the package author publishes pure .mata source, reinstall from source: {}",
                self.source_install_hint
            ));
        } else {
            lines.push(format!(
                "Install from source: if the author publishes pure source (.ado/.mata), run: {}",
                self.source_install_hint
            ));
        }
        lines.push(format!(
            "Request support: {}",
            self.request_snippet.replace('\n', " | ")
        ));
        lines.join("\n")
    }
}

/// Strip an optional trailing ` (r(<code>))` appended by `SessionError::Display`.
#[must_use]
pub fn strip_rc_suffix(rc: i32, message: &str) -> &str {
    let trimmed = message.trim_end();
    let suffix = format!(" (r({rc}))");
    trimmed.strip_suffix(&suffix).unwrap_or(trimmed)
}

/// Parse a structured [`BinaryPackageDiagnostic`] from a Rustata `r(199)` error message produced
/// either by `ssc`/`net install` binary-only package refusal or by runtime compiled `.mlib`/`.mo`
/// refusal (`MataError::UnsupportedBinaryMlib`).
///
/// Tolerates an optional trailing ` (r(199))` appended by `SessionError::Display`, and returns
/// `None` for ordinary `r(199)` errors so existing wire formats stay unchanged.
#[must_use]
pub fn parse_binary_package_diagnostic(rc: i32, message: &str) -> Option<BinaryPackageDiagnostic> {
    if rc != RC_UNSUPPORTED {
        return None;
    }
    let normalized = strip_rc_suffix(rc, message);

    // 1. Structured CLI refusal emitted by `pkg_mirror::install`.
    let mut lines = normalized.lines();
    if let (Some(first), Some(second)) = (lines.next(), lines.next())
        && let Some((pkg, rest)) =
            first.split_once(": cannot install binary-only package (compiled binaries: ")
        && let Some(members_str) = rest.strip_suffix(") — nothing was installed.")
        && let Some(why) = second.strip_prefix("Why: ")
        && is_valid_package_name(pkg)
    {
        let raw_members: Vec<String> = if members_str == "compiled plugin members" {
            Vec::new()
        } else {
            members_str
                .split(", ")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        };
        let has_hard_native =
            why.contains("native Stata plugins") || why.contains("or native plugins");
        return Some(BinaryPackageDiagnostic::for_refused_package(
            pkg,
            &raw_members,
            has_hard_native,
        ));
    }

    // 2. Raw runtime compiled Mata library refusal (`MataError::UnsupportedBinaryMlib`) for an
    //    actual `.mlib` / `.mo` file (excluding VM directive messages like `` `mata matsave` ``).
    if let Some(rest) = normalized.strip_prefix("compiled Mata library ")
        && let Some(what) =
            rest.strip_suffix(" is not supported: Rustata executes Mata source only")
    {
        let (path_part, fn_name) = parse_runtime_library_subject(what);
        let basename = sanitize_binary_member_basename(path_part)?;
        if !is_mata_binary(&basename) {
            return None;
        }
        return Some(BinaryPackageDiagnostic::for_runtime_library(
            &basename,
            fn_name.as_deref(),
        ));
    }

    None
}

/// Split a `MataError::UnsupportedBinaryMlib` payload (`<path>`, `<path> (providing <fn>())`, or
/// `<path> (refusing to replace a compiled library)`) into `(raw_path, optional_function)`.
fn parse_runtime_library_subject(what: &str) -> (&str, Option<String>) {
    if let Some((path, rest)) = what.split_once(" (providing ") {
        let fn_name = rest.strip_suffix("())").and_then(sanitize_mata_identifier);
        return (path.trim(), fn_name);
    }
    if let Some((path, _)) = what.split_once(" (refusing to replace a compiled library)") {
        return (path.trim(), None);
    }
    (what.trim(), None)
}

/// Whether `name` is a valid package name (ASCII letters, digits, `_`; at most 64 bytes).
#[must_use]
pub fn is_valid_package_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn is_valid_member_file(file: &str) -> bool {
    !file.is_empty()
        && file.len() <= 255
        && !file.starts_with('.')
        && !file.contains(['/', '\\', '\0', ':'])
        && !file.chars().any(char::is_control)
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A relative, `/`-separated path with only plain components (no `.`/`..`, no root).
fn check_relative_path(path: &str) -> Result<(), &'static str> {
    if path.is_empty() || path.starts_with('/') || path.contains(['\\', '\0']) {
        return Err("must be a relative /-separated path");
    }
    for part in path.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err("must not contain empty, `.` or `..` components");
        }
    }
    Ok(())
}

/// Normalized extension of `file`, stripping trailing dots and spaces so Windows-style
/// `x.mlib.` or `lfoo.rustata-mlib ` suffixes cannot bypass binary/reserved guards.
fn normalized_extension(file: &str) -> Option<&str> {
    let trimmed = file.trim_end_matches(['.', ' ']);
    Path::new(trimmed).extension().and_then(|ext| ext.to_str())
}

/// Whether `file` is an opaque binary member (see [`OPAQUE_BINARY_EXTENSIONS`]).
#[must_use]
pub fn is_opaque_binary(file: &str) -> bool {
    normalized_extension(file).is_some_and(|ext| {
        OPAQUE_BINARY_EXTENSIONS
            .iter()
            .any(|bin| bin.eq_ignore_ascii_case(ext))
    })
}

/// Whether `file` is a compiled native-code / platform binary (`.plugin`, `.dll`, `.so`, `.dylib`,
/// `.jar`, `.exe`).
#[must_use]
pub fn is_hard_native_binary(file: &str) -> bool {
    normalized_extension(file).is_some_and(|ext| {
        HARD_NATIVE_BINARY_EXTENSIONS
            .iter()
            .any(|bin| bin.eq_ignore_ascii_case(ext))
    })
}

/// Whether `file` is a compiled Mata binary library (`.mlib`, `.mo`).
#[must_use]
pub fn is_mata_binary(file: &str) -> bool {
    normalized_extension(file).is_some_and(|ext| {
        MATA_BINARY_EXTENSIONS
            .iter()
            .any(|bin| bin.eq_ignore_ascii_case(ext))
    })
}

/// Whether `file` is a plain-text Mata source member eligible for static clean-room library
/// building (`.mata` or `*_source.sthlp`, as used by Ben Jann's Mata libraries).
#[must_use]
pub fn is_mata_source_member(file: &str) -> bool {
    let lower = file.to_ascii_lowercase();
    lower.ends_with(".mata") || lower.ends_with("_source.sthlp")
}

/// Whether `file` uses Rustata's internal source-library extension (`.rustata-mlib`), which
/// untrusted packages may never declare as a member.
#[must_use]
pub fn is_reserved_source_library_file(file: &str) -> bool {
    normalized_extension(file).is_some_and(|ext| {
        ext.eq_ignore_ascii_case(crate::runtime::mata_runtime::SOURCE_LIBRARY_EXT)
    })
}

/// Stata's letter subdirectory for `file`: its lowercase first letter, or `_`.
#[must_use]
pub fn letter_dir(file: &str) -> String {
    file.chars()
        .next()
        .filter(char::is_ascii_alphabetic)
        .map_or_else(|| "_".to_string(), |c| c.to_ascii_lowercase().to_string())
}

// =============================================================================================
// Native companion headers
// =============================================================================================

/// A native command family and the compatibility version its companion header advertises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeCompanion {
    /// Package name (`ssc install <package>`).
    pub package: &'static str,
    /// Commands receiving a companion header (`<letter>/<command>.ado`).
    pub commands: &'static [&'static str],
    /// Version advertised in the `*! version` header (the upstream release the native Rust
    /// implementation targets, so version probes such as `min_version()` checks pass).
    pub version: &'static str,
    /// One-line description.
    pub title: &'static str,
}

/// The native command families with companion headers.
pub const NATIVE_COMPANIONS: &[NativeCompanion] = &[
    NativeCompanion {
        package: "reghdfe",
        commands: &["reghdfe"],
        version: "6.12.3",
        title: "linear regression absorbing multiple fixed effects (native Rust)",
    },
    NativeCompanion {
        package: "ivreghdfe",
        commands: &["ivreghdfe"],
        version: "1.1.3",
        title: "IV regression absorbing multiple fixed effects (native Rust)",
    },
    NativeCompanion {
        package: "ivreg2",
        commands: &["ivreg2"],
        version: "4.1.11",
        title: "extended IV/2SLS, GMM and AC/HAC estimation (native Rust)",
    },
    NativeCompanion {
        package: "ranktest",
        commands: &["ranktest"],
        version: "02.0.04",
        title: "rank tests for matrices (native Rust)",
    },
    NativeCompanion {
        package: "ppmlhdfe",
        commands: &["ppmlhdfe"],
        version: "2.3.0",
        title: "Poisson pseudo-likelihood regression with fixed effects (native Rust)",
    },
    NativeCompanion {
        package: "estout",
        commands: &["estout", "esttab", "eststo", "estadd", "estpost"],
        version: "3.31",
        title: "regression table output (native Rust)",
    },
    NativeCompanion {
        package: "gtools",
        commands: &[
            "gtools",
            "fasterxtile",
            "gcollapse",
            "gegen",
            "gisid",
            "gduplicates",
            "gdistinct",
            "gquantiles",
            "glevelsof",
            "gstats",
            "gunique",
            "gcontract",
            "greshape",
            "gtoplevelsof",
            "hashsort",
        ],
        version: "1.11.8",
        title: "fast group-by commands (native Rust gtools suite)",
    },
    NativeCompanion {
        package: "outreg2",
        commands: &["outreg2"],
        version: "2.3.2",
        title: "regression output tables (native Rust)",
    },
    NativeCompanion {
        package: "outreg",
        commands: &["outreg", "frmttable"],
        version: "4.32",
        title: "formatted regression output tables (native Rust)",
    },
    NativeCompanion {
        package: "rdrobust",
        commands: &["rdrobust", "rdbwselect", "rdplot"],
        version: "9.1.0",
        title: "robust regression-discontinuity inference (native Rust)",
    },
    NativeCompanion {
        package: "xtivreg2",
        commands: &["xtivreg2"],
        version: "1.0.17",
        title: "extended panel IV/2SLS and GMM estimation (native Rust)",
    },
    NativeCompanion {
        package: "avar",
        commands: &["avar"],
        version: "1.0.06",
        title: "asymptotic covariance estimation (native Rust)",
    },
    NativeCompanion {
        package: "condivreg",
        commands: &["condivreg"],
        version: "2.0.0",
        title: "conditional inference for IV regression (native Rust)",
    },
    NativeCompanion {
        package: "shp2dta",
        commands: &["shp2dta"],
        version: "1.0.0",
        title: "ESRI shapefile conversion to Stata datasets (native Rust)",
    },
    NativeCompanion {
        package: "spmap",
        commands: &["spmap"],
        version: "1.3.2",
        title: "thematic choropleth map rendering (native Rust)",
    },
    NativeCompanion {
        package: "ineqdeco",
        commands: &["ineqdeco"],
        version: "2.0.2",
        title: "inequality decomposition indices (native Rust)",
    },
    NativeCompanion {
        package: "coefplot",
        commands: &["coefplot"],
        version: "1.8.8",
        title: "plotting regression coefficients and other results (native Rust)",
    },
    NativeCompanion {
        package: "grc1leg",
        commands: &["grc1leg"],
        version: "1.0.5",
        title: "combine graphs with one common legend (native Rust)",
    },
    NativeCompanion {
        package: "cem",
        commands: &["cem"],
        version: "1.0.0",
        title: "coarsened exact matching (native Rust)",
    },
];

/// Whether `command` is dispatched natively ahead of any disk `.ado` (see
/// [`NATIVE_DISPATCH_COMMANDS`]).
#[must_use]
pub fn is_native_dispatch(command: &str) -> bool {
    NATIVE_DISPATCH_COMMANDS.contains(&command)
}

/// Marker line embedded in every Rustata-generated version-probe companion header.
pub const COMPANION_STUB_MARKER: &str =
    "*! Clean-room version-probe stub generated by Rustata (AIE-83); no third-party code.";

/// `true` when `bytes` is a Rustata-generated version-probe companion stub (never allowed to
/// shadow native Rust dispatch, even under `--prefer-ado`).
#[must_use]
pub fn is_companion_stub_bytes(bytes: &[u8]) -> bool {
    let needle = COMPANION_STUB_MARKER.as_bytes();
    bytes.windows(needle.len()).any(|window| window == needle)
}

/// Source of the clean-room companion `.ado` header for `command` at `version`: a `*! version`
/// header and a stub `program define` that fails with `r(199)` (Rustata never runs it for a
/// natively dispatched command). Deterministic: the same inputs always give the same bytes.
#[must_use]
pub fn companion_header_source(command: &str, version: &str) -> String {
    let mut text = format!(
        "*! version {version}  Rustata native companion header\n\
         {COMPANION_STUB_MARKER}\n"
    );
    if is_native_dispatch(command) {
        text.push_str(&format!(
            "*! Rustata dispatches {command} natively; native dispatch takes priority over this file.\n"
        ));
    } else {
        text.push_str(&format!(
            "*! Rustata has no native {command} implementation in this build; calling it fails with r(199).\n"
        ));
    }
    text.push_str(&format!("program define {command}\n    version 11\n"));
    if is_native_dispatch(command) {
        text.push_str(&format!(
            "    display as error \"{command}: Rustata version-probe companion header; {command} runs natively\"\n"
        ));
    } else {
        text.push_str(&format!(
            "    display as error \"{command}: no native Rustata implementation in this build (version-probe companion header only)\"\n"
        ));
    }
    text.push_str("    exit 199\nend\n");
    text
}

// =============================================================================================
// Built-in pinned catalog
// =============================================================================================

/// Static description of one pinned pure-source package.
struct PinnedSpec {
    name: &'static str,
    title: &'static str,
    version: &'static str,
    git_sha: Option<&'static str>,
    distribution_date: Option<&'static str>,
    source: &'static str,
    bundle_license: Option<&'static str>,
    dependency_license: &'static str,
    /// `(file, sha256)`; an empty digest marks an identity-only pin (installs fail closed until
    /// a mirror `manifest.json` supplies the digest).
    members: &'static [(&'static str, &'static str)],
}

const SLOT14_LICENSE: &str = "MIT/GPL-3.0 (each package's own licence file is not mirrored)";
const UNVERIFIED_BUNDLED: &str =
    "unverified upstream terms (copy vendored in a replication bundle)";
const UNVERIFIED_SSC: &str = "unverified upstream terms (SSC distribution; author terms)";

const PINNED_SPECS: &[PinnedSpec] = &[
    PinnedSpec {
        name: "ftools",
        title: "fast Stata commands and Mata utilities for large datasets (Correia)",
        version: "2.50.0",
        git_sha: Some("7b3663e49ea5c5b81638c55be29edf416e68e8b7"),
        distribution_date: None,
        source: "github:sergiocorreia/ftools (src/; census snapshot 2026-12-09)",
        bundle_license: None,
        dependency_license: "MIT",
        members: FTOOLS_MEMBERS,
    },
    PinnedSpec {
        name: "moremata",
        title: "Mata function library, pure .mata source (Jann)",
        version: "pure-source snapshot 2026-12-09 (no lmoremata.mlib)",
        git_sha: Some("f2c06a4b9473fc91f89fc90956036101ed333d37"),
        distribution_date: None,
        source: "github:benjann/moremata (source/; census snapshot 2026-12-09)",
        bundle_license: None,
        dependency_license: "MIT",
        members: MOREMATA_MEMBERS,
    },
    PinnedSpec {
        name: "boottest",
        title: "wild bootstrap tests after OLS, IV, ML (Roodman)",
        version: "4.5.5",
        git_sha: Some("13182315c896438ced53d84a9b9be8f8a854a0e6"),
        distribution_date: None,
        source: "github:droodman/boottest",
        bundle_license: None,
        dependency_license: "GPL-3.0-or-later",
        members: BOOTTEST_MEMBERS,
    },
    PinnedSpec {
        name: "csdid",
        title: "Callaway and Sant'Anna difference-in-differences (Rios-Avila et al.)",
        version: "1.71",
        git_sha: Some("e368c107bbb805c6f057dcf7acba1cf21699a5f1"),
        distribution_date: None,
        source: "github:friosavila/csdid_drdid (code/)",
        bundle_license: None,
        dependency_license: SLOT14_LICENSE,
        members: CSDID_MEMBERS,
    },
    PinnedSpec {
        name: "drdid",
        title: "doubly robust difference-in-differences (Rios-Avila et al.)",
        version: "1.71",
        git_sha: Some("e368c107bbb805c6f057dcf7acba1cf21699a5f1"),
        distribution_date: None,
        source: "github:friosavila/csdid_drdid (code/)",
        bundle_license: None,
        dependency_license: SLOT14_LICENSE,
        members: DRDID_MEMBERS,
    },
    PinnedSpec {
        name: "did_imputation",
        title: "imputation difference-in-differences estimator (Borusyak, Jaravel, Spiess)",
        version: "November 22, 2023",
        git_sha: Some("767c8d6670a7"),
        distribution_date: None,
        source: "github:borusyak/did_imputation",
        bundle_license: None,
        dependency_license: SLOT14_LICENSE,
        members: DID_IMPUTATION_MEMBERS,
    },
    PinnedSpec {
        name: "eventstudyinteract",
        title: "interaction-weighted event-study estimator (Sun and Abraham)",
        version: "0.1",
        git_sha: Some("87d16affd23f"),
        distribution_date: None,
        source: "github:lsun20/EventStudyInteract",
        bundle_license: None,
        dependency_license: SLOT14_LICENSE,
        members: EVENTSTUDYINTERACT_MEMBERS,
    },
    PinnedSpec {
        name: "ivcrc",
        title: "IV correlated random coefficients (Masten and Torgovitsky)",
        version: "git 19c781e60627 (no version header)",
        git_sha: Some("19c781e60627"),
        distribution_date: None,
        source: "github:a-torgovitsky/ivcrc",
        bundle_license: None,
        dependency_license: "MIT",
        members: IVCRC_MEMBERS,
    },
    PinnedSpec {
        name: "rdperm",
        title: "approximate permutation test for RD designs (Canay and Kamat)",
        version: "4.0.0",
        git_sha: Some("bca5cc6e523e"),
        distribution_date: None,
        source: "github:iacanay/rdperm-stata (v.4.0.0/rdperm_v400/)",
        bundle_license: None,
        dependency_license: "MIT",
        members: RDPERM_MEMBERS,
    },
    PinnedSpec {
        name: "regsensitivity",
        title: "regression sensitivity analysis (Masten and Poirier)",
        version: "1.2.0",
        git_sha: Some("0ee0fef8d433"),
        distribution_date: None,
        source: "github:mattmasten/regsensitivity (regsensitivityStataPackage/)",
        bundle_license: None,
        dependency_license: "MIT",
        members: REGSENSITIVITY_MEMBERS,
    },
    PinnedSpec {
        name: "sdid",
        title: "synthetic difference-in-differences (Clarke et al.)",
        version: "2.0.6",
        git_sha: Some("ed9410ee0d7f"),
        distribution_date: None,
        source: "github:damiancclarke/sdid",
        bundle_license: None,
        dependency_license: "GPL-3.0",
        members: SDID_MEMBERS,
    },
    PinnedSpec {
        name: "sdid_event",
        title: "event-study extension of sdid (Clarke et al.)",
        version: "0.1.0",
        git_sha: Some("ed9410ee0d7f"),
        distribution_date: None,
        source: "github:damiancclarke/sdid (sdid_event/)",
        bundle_license: None,
        dependency_license: "GPL-3.0",
        members: SDID_EVENT_MEMBERS,
    },
    PinnedSpec {
        name: "sreg",
        title: "stratified randomized experiment estimation (Trifonov, Bai, Shaikh, Tabord-Meehan)",
        version: "1.0.0",
        git_sha: Some("0fe56fbf6cf4"),
        distribution_date: None,
        source: "github:jutrifonov/sreg-stata (ado/)",
        bundle_license: None,
        dependency_license: "MIT",
        members: SREG_MEMBERS,
    },
    PinnedSpec {
        name: "did_multiplegt_dyn",
        title: "dynamic difference-in-differences estimators (de Chaisemartin and D'Haultfoeuille)",
        version: "copy bundled in DVN/SQFG9J V1.1 (no version header)",
        git_sha: None,
        distribution_date: None,
        source: "doi:10.7910/DVN/SQFG9J V1.1 (replication package/version of did_multiplegt_dyn ado used in paper/)",
        bundle_license: Some("CC0 1.0"),
        dependency_license: "GPL-3.0",
        members: DID_MULTIPLEGT_DYN_MEMBERS,
    },
    PinnedSpec {
        name: "weakivtest",
        title: "weak-instrument test robust to heteroskedasticity (Pflueger and Wang)",
        version: "copy bundled in DVN/81NHTH V1.0 (no version header)",
        git_sha: None,
        distribution_date: None,
        source: "doi:10.7910/DVN/81NHTH V1.0 (Code/ado/w/)",
        bundle_license: Some("CC0 1.0"),
        dependency_license: UNVERIFIED_BUNDLED,
        members: WEAKIVTEST_MEMBERS,
    },
    PinnedSpec {
        name: "iebaltab",
        title: "balance tables (World Bank DIME ietoolkit)",
        version: "6.4",
        git_sha: None,
        distribution_date: None,
        source: "doi:10.7910/DVN/XVH3US V1.0 (ado/)",
        bundle_license: Some("CC0 1.0"),
        dependency_license: UNVERIFIED_BUNDLED,
        members: IEBALTAB_MEMBERS,
    },
    PinnedSpec {
        name: "rwolf2",
        title: "Romano-Wolf multiple-hypothesis corrected p-values (Clarke)",
        version: "1.0.0",
        git_sha: None,
        distribution_date: None,
        source: "doi:10.7910/DVN/XVH3US V1.0 (ado/)",
        bundle_license: Some("CC0 1.0"),
        dependency_license: UNVERIFIED_BUNDLED,
        members: RWOLF2_MEMBERS,
    },
    PinnedSpec {
        name: "mhtreg",
        title: "multiple-hypothesis testing for regressions (identity-only pin; digests pending mirror population)",
        version: "identity-only pin (SSC; bytes not yet mirrored)",
        git_sha: None,
        distribution_date: None,
        source: "ssc:mhtreg",
        bundle_license: None,
        dependency_license: UNVERIFIED_SSC,
        members: &[("mhtreg.ado", "")],
    },
    // Michael Stepner software suite + binscatter2 + clean US maptile geographies.
    PinnedSpec {
        name: "binscatter",
        title: "binned scatterplots (Michael Stepner)",
        version: "7.02",
        git_sha: Some("077784581848"),
        distribution_date: None,
        source: "github:michaelstepner/binscatter",
        bundle_license: None,
        dependency_license: "CC0-1.0",
        members: &[(
            "binscatter.ado",
            "22fdea36d927459d3b0a470a088479986040ed31c63fb1b7813f9227582d0496",
        )],
    },
    PinnedSpec {
        name: "binscatter2",
        title: "fast binned scatterplots over gtools (Michael Droste)",
        version: "0.24",
        git_sha: Some("d4d5c523ff31"),
        distribution_date: None,
        source: "github:mdroste/stata-binscatter2",
        bundle_license: None,
        dependency_license: "MIT",
        members: &[(
            "binscatter2.ado",
            "28bb98e20b745857b54f0c7632ed87c72689ee558f56a9c1ef95e46b8760447a",
        )],
    },
    PinnedSpec {
        name: "maptile",
        title: "choropleth mapping over spmap (Michael Stepner)",
        version: "1.0.5",
        git_sha: Some("fb5deb1c20df"),
        distribution_date: None,
        source: "github:michaelstepner/maptile",
        bundle_license: None,
        dependency_license: "Unlicense",
        members: &[
            (
                "maptile.ado",
                "43423a224f5e566e80fff95795d5efc05fca7d2b6fef059b4545c552985a9584",
            ),
            (
                "maptile_geohelp.ado",
                "1f8043fb85b1891219bd3cd8cde5d4a0c20db05035298561674c076c2cf4260d",
            ),
            (
                "maptile_geolist.ado",
                "221970136636c41994846c8fe7c67191ecd34c7a8100aff5c22a9a3077826805",
            ),
            (
                "maptile_install.ado",
                "5df715506e21bb392a91c9f155ab3f61f5bca495b932c49680349b23e5da6fc5",
            ),
        ],
    },
    PinnedSpec {
        name: "maptile_geo",
        title: "clean US geography templates for maptile (state, cz, county1990)",
        version: "healthinequality-code@ea86c0d2f876",
        git_sha: Some("ea86c0d2f876"),
        distribution_date: None,
        source: "github:michaelstepner/healthinequality-code (code/ado_maptile_geo/)",
        bundle_license: None,
        dependency_license: "MIT",
        members: &[
            (
                "state_maptile.ado",
                "727b4136c7e1f6b46d06f5ec6f074d4b906eb923a459b99df6b0dd1ce6dee382",
            ),
            (
                "cz_maptile.ado",
                "6636ea3b3251793ec5f48feec45a40863ff27c204e9e0fb55dda7d38e9a34b7a",
            ),
            (
                "county1990_maptile.ado",
                "760ccb4de986c9ee94d05f09dd6dd7d7bb84905b6ca37490007882bbca82d917",
            ),
        ],
    },
    PinnedSpec {
        name: "fastxtile",
        title: "fast quantile categorization (Michael Stepner)",
        version: "1.22",
        git_sha: Some("e7ffd254d8fe"),
        distribution_date: None,
        source: "github:michaelstepner/fastxtile",
        bundle_license: None,
        dependency_license: "CC0-1.0",
        members: &[(
            "fastxtile.ado",
            "9ff703b667f66016174d64b8db8c73fbc967720a42ef30fa8627bd44678cf979",
        )],
    },
    PinnedSpec {
        name: "vam",
        title: "teacher value-added with drift (Chetty, Friedman, Rockoff & Stepner)",
        version: "2.0.1",
        git_sha: None,
        distribution_date: Some("20140729"),
        source: "ssc:vam",
        bundle_license: None,
        dependency_license: UNVERIFIED_SSC,
        members: &[(
            "vam.ado",
            "31b9da4652048f6727dcacd39beefed026a2044a3d3d2e21d92c2d216bc92d6e",
        )],
    },
    PinnedSpec {
        name: "calipmatch",
        title: "caliper matching without replacement (Michael Stepner & Allan Garland)",
        version: "1.0.0",
        git_sha: Some("a1f10e2377f7"),
        distribution_date: None,
        source: "github:michaelstepner/calipmatch",
        bundle_license: None,
        dependency_license: "CC0-1.0",
        members: &[
            (
                "calipmatch.ado",
                "e5c270f3b10dfcd9d25489306af8c824160a8f532b75956cfc30b73d4c952413",
            ),
            (
                "test_calipmatch.do",
                "bb6edfc49728a5484c533b7b88211d4ecd68fc268dcb47782a2dc96b3c67913d",
            ),
        ],
    },
    PinnedSpec {
        name: "mergepoly",
        title: "merge adjacent shapefile polygons (Robert Picard & Michael Stepner)",
        version: "2.0.5",
        git_sha: None,
        distribution_date: Some("20130821"),
        source: "ssc:mergepoly",
        bundle_license: None,
        dependency_license: UNVERIFIED_SSC,
        members: &[(
            "mergepoly.ado",
            "b27efde2e8447172b4b3dc79d364189282e34bcdf87ae1a91d28d84532e27015",
        )],
    },
    PinnedSpec {
        name: "saven",
        title: "save in Stata 12/13 formats (Michael Stepner saveN)",
        version: "1.0.0",
        git_sha: Some("e88eee01c1b8"),
        distribution_date: None,
        source: "github:michaelstepner/saveN",
        bundle_license: None,
        dependency_license: "Unlicense",
        members: &[
            (
                "save12.ado",
                "8a894bf9e7d21ace5a68c8f37855adbf56941ece6a89cc78894ccd54bc2c6841",
            ),
            (
                "save13.ado",
                "be7de95b134eefd1db9ca62bc61013dbd73b08233e7a3ad79353341417431ddf",
            ),
        ],
    },
    // Pure-source GitHub Mata/community pins replacing SSC `.mlib` distributions.
    PinnedSpec {
        name: "colrspace",
        title: "class-based color management system in Mata, pure source (Jann; no lcolrspace.mlib)",
        version: "1.2.2",
        git_sha: Some("910a58dada3c4be28752c45225b333f4d6a28147"),
        distribution_date: Some("20251211"),
        source: "github:benjann/colrspace",
        bundle_license: None,
        dependency_license: "MIT",
        members: COLRSPACE_MEMBERS,
    },
    PinnedSpec {
        name: "xtabond2",
        title: "Arellano-Bond / Blundell-Bond dynamic panel GMM, pure .mata source (Roodman; no lxtabond2.mlib)",
        version: "3.7.2",
        git_sha: Some("a694533e395b0277ee2fffbde00a7111357c524f"),
        distribution_date: Some("20250209"),
        source: "github:droodman/xtabond2",
        bundle_license: None,
        dependency_license: UNVERIFIED_SSC,
        members: XTABOND2_MEMBERS,
    },
    PinnedSpec {
        name: "cmp",
        title: "conditional mixed-process estimator, pure .mata source (Roodman; no lcmp.mlib)",
        version: "8.8.0",
        git_sha: Some("cf62a6c2a2e7e1036ecd3de4b41a31ad50878582"),
        distribution_date: Some("20260426"),
        source: "github:droodman/cmp",
        bundle_license: None,
        dependency_license: "GPL-3.0",
        members: CMP_MEMBERS,
    },
    PinnedSpec {
        name: "palettes",
        title: "color, symbol, and line-pattern palettes (Jann)",
        version: "1.2.8",
        git_sha: Some("7c35f38a4f49096c0d2cb012e00ef5e9256d2f23"),
        distribution_date: Some("20251211"),
        source: "github:benjann/palettes",
        bundle_license: None,
        dependency_license: "MIT",
        members: PALETTES_MEMBERS,
    },
];

/// Immutable commit-pinned GitHub pure-source fallback descriptor for a curated SSC package whose
/// Boston College SSC release ships compiled `.mlib` binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GithubPureSourcePin {
    /// SSC package name (matches an entry in [`PINNED_SPECS`]).
    pub package: &'static str,
    /// GitHub `owner/repo` slug.
    pub repo: &'static str,
    /// Full 40-character hexadecimal Git commit SHA (immutable; never a floating branch name).
    pub full_sha: &'static str,
    /// Repository subdirectory holding the pinned member files (empty or trailing `/`).
    pub subdir: &'static str,
}

/// Curated pure-source GitHub fallbacks verified to contain zero binary artifacts and exact
/// per-file SHA-256 digests in [`PINNED_SPECS`].
pub const GITHUB_PURE_SOURCE_PINS: &[GithubPureSourcePin] = &[
    GithubPureSourcePin {
        package: "moremata",
        repo: "benjann/moremata",
        full_sha: "f2c06a4b9473fc91f89fc90956036101ed333d37",
        subdir: "source/",
    },
    GithubPureSourcePin {
        package: "boottest",
        repo: "droodman/boottest",
        full_sha: "13182315c896438ced53d84a9b9be8f8a854a0e6",
        subdir: "",
    },
    GithubPureSourcePin {
        package: "csdid",
        repo: "friosavila/csdid_drdid",
        full_sha: "e368c107bbb805c6f057dcf7acba1cf21699a5f1",
        subdir: "code/",
    },
    GithubPureSourcePin {
        package: "drdid",
        repo: "friosavila/csdid_drdid",
        full_sha: "e368c107bbb805c6f057dcf7acba1cf21699a5f1",
        subdir: "code/",
    },
    GithubPureSourcePin {
        package: "ftools",
        repo: "sergiocorreia/ftools",
        full_sha: "7b3663e49ea5c5b81638c55be29edf416e68e8b7",
        subdir: "src/",
    },
    GithubPureSourcePin {
        package: "colrspace",
        repo: "benjann/colrspace",
        full_sha: "910a58dada3c4be28752c45225b333f4d6a28147",
        subdir: "",
    },
    GithubPureSourcePin {
        package: "xtabond2",
        repo: "droodman/xtabond2",
        full_sha: "a694533e395b0277ee2fffbde00a7111357c524f",
        subdir: "",
    },
    GithubPureSourcePin {
        package: "cmp",
        repo: "droodman/cmp",
        full_sha: "cf62a6c2a2e7e1036ecd3de4b41a31ad50878582",
        subdir: "",
    },
    GithubPureSourcePin {
        package: "palettes",
        repo: "benjann/palettes",
        full_sha: "7c35f38a4f49096c0d2cb012e00ef5e9256d2f23",
        subdir: "",
    },
];

/// Look up a curated pure-source GitHub fallback pin by package name (case-insensitive).
#[must_use]
pub fn github_pure_source_pin(name: &str) -> Option<&'static GithubPureSourcePin> {
    GITHUB_PURE_SOURCE_PINS
        .iter()
        .find(|pin| pin.package.eq_ignore_ascii_case(name))
}

/// The built-in pinned catalog: every [`PINNED_SPECS`] pure-source package plus one
/// native-companion package per [`NATIVE_COMPANIONS`] family (companion digests are those of
/// the generated headers). Validated once.
#[must_use]
pub fn builtin_manifest() -> &'static MirrorManifest {
    static CATALOG: OnceLock<MirrorManifest> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut packages: Vec<MirrorPackage> = PINNED_SPECS
            .iter()
            .map(|spec| MirrorPackage {
                name: spec.name.to_string(),
                title: spec.title.to_string(),
                version: spec.version.to_string(),
                git_sha: spec.git_sha.map(str::to_string),
                distribution_date: spec.distribution_date.map(str::to_string),
                source: spec.source.to_string(),
                bundle_license: spec.bundle_license.map(str::to_string),
                dependency_license: spec.dependency_license.to_string(),
                kind: PackageKind::PureSource,
                members: spec
                    .members
                    .iter()
                    .map(|(file, sha)| MirrorMember {
                        file: (*file).to_string(),
                        path: None,
                        sha256: (!sha.is_empty()).then(|| (*sha).to_string()),
                        ancillary: false,
                    })
                    .collect(),
            })
            .collect();
        packages.extend(NATIVE_COMPANIONS.iter().map(|companion| {
            MirrorPackage {
                name: companion.package.to_string(),
                title: companion.title.to_string(),
                version: companion.version.to_string(),
                git_sha: None,
                distribution_date: None,
                source: "rustata:native-companion".to_string(),
                bundle_license: None,
                dependency_license: COMPANION_LICENSE.to_string(),
                kind: PackageKind::NativeCompanion,
                members: companion
                    .commands
                    .iter()
                    .map(|command| MirrorMember {
                        file: format!("{command}.ado"),
                        path: None,
                        sha256: Some(source_sha256_hex(
                            companion_header_source(command, companion.version).as_bytes(),
                        )),
                        ancillary: false,
                    })
                    .collect(),
            }
        }));
        let manifest = MirrorManifest {
            schema: MANIFEST_SCHEMA.to_string(),
            packages,
        };
        manifest
            .validate()
            .unwrap_or_else(|err| panic!("built-in pinned catalog is invalid: {err}"));
        manifest
    })
}

// =============================================================================================
// Stata `.pkg` files
// =============================================================================================

/// A parsed Stata `.pkg` package description.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PkgFile {
    /// `d` description lines.
    pub descriptions: Vec<String>,
    /// `Distribution-Date:` found in a `d` line.
    pub distribution_date: Option<String>,
    /// `f` / `F` member paths (relative to the `.pkg` directory).
    pub files: Vec<String>,
    /// `a` ancillary member paths, and those of `f` lines that [`is_installed_kind`] leaves out.
    pub ancillary: Vec<String>,
    /// `g` / `G` / `h` platform-specific (compiled plugin) lines.
    pub platform: Vec<String>,
}

/// Strip ANSI CSI/OSC escape sequences and ASCII/Unicode control characters from remote `.pkg`
/// metadata lines before printing to a terminal or recording into `stata.trk`.
fn sanitize_pkg_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    // ANSI CSI sequence: ESC [ ... <final byte 0x40..=0x7e>
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // ANSI OSC sequence: ESC ] ... (BEL or ESC \)
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        if ch.is_control()
            || matches!(
                ch,
                '\u{2028}' | '\u{2029}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
            )
        {
            continue;
        }
        out.push(ch);
    }
    out
}

/// Parse the text of a Stata `.pkg` file. Comment (`*`), `v`, `p`, `t`, `l` and `n` lines
/// are accepted and ignored; an `e` line ends the package description.
///
/// Every directive tag must be followed by ASCII whitespace or end-of-line so non-`.pkg` bodies
/// (such as HTML error pages starting with `<html>`) are never misclassified as `h` platform
/// binary lines. All `d` descriptions and `Distribution-Date` values are stripped of control
/// characters and terminal escape sequences.
#[must_use]
pub fn parse_pkg_file(text: &str) -> PkgFile {
    let mut pkg = PkgFile::default();
    for raw in text.lines() {
        let line = raw.trim();
        let Some(tag) = line.chars().next() else {
            continue;
        };
        let after_tag = &line[tag.len_utf8()..];
        if !after_tag.is_empty() && !after_tag.starts_with([' ', '\t']) {
            continue;
        }
        let rest = after_tag.trim();
        match tag {
            'e' if rest.is_empty() => break,
            'd' => {
                let clean = sanitize_pkg_text(rest);
                if let Some(date) = clean
                    .strip_prefix("Distribution-Date:")
                    .or_else(|| {
                        clean
                            .get(..18)
                            .filter(|p| p.eq_ignore_ascii_case("distribution-date:"))
                            .map(|_| &clean[18..])
                    })
                    .map(str::trim)
                    .filter(|d| !d.is_empty())
                {
                    pkg.distribution_date = Some(date.to_string());
                }
                pkg.descriptions.push(clean);
            }
            'f' if !rest.is_empty() && !is_installed_kind(rest) => {
                pkg.ancillary.push(rest.to_string());
            }
            'f' | 'F' if !rest.is_empty() => pkg.files.push(rest.to_string()),
            'a' if !rest.is_empty() => pkg.ancillary.push(rest.to_string()),
            'g' | 'G' | 'h' => pkg.platform.push(sanitize_pkg_text(line)),
            _ => {}
        }
    }
    pkg
}

/// Whether a file of an `f` line is installed. All others, such as data, are only copied on
/// request. The upper and lower case of the extension counts.
fn is_installed_kind(path: &str) -> bool {
    const INSTALLED: [&str; 22] = [
        "ado", "class", "dlg", "hlp", "idlg", "ihlp", "jar", "key", "maint", "mata", "mlib", "mnu",
        "mo", "plugin", "png", "py", "scheme", "stbcal", "sthlp", "stjson", "style", "xml",
    ];
    let extension = path.trim_matches('"').rsplit_once('.');
    extension.is_some_and(|(_, extension)| INSTALLED.contains(&extension))
}

/// Validate a single SSC sibling-letter relative path (`../<letter>/<file>`), returning the
/// normalized `<letter>/<file>` path relative to the SSC archive root.
fn parse_ssc_sibling_letter_path(path: &str) -> Option<(String, String)> {
    let after = path.strip_prefix("../")?;
    let (dir, file) = after.split_once('/')?;
    if file.contains('/') || dir.len() != 1 {
        return None;
    }
    let dir_byte = dir.as_bytes()[0];
    if !(dir_byte.is_ascii_alphabetic() || dir_byte == b'_') {
        return None;
    }
    if !is_valid_member_file(file) {
        return None;
    }
    Some((format!("{dir}/{file}"), file.to_string()))
}

impl PkgFile {
    /// The equivalent (unpinned) mirror package named `name`, sourced from `source`.
    /// When `ssc_letter_dir` is `Some(letter)`, member paths are normalized relative to the SSC
    /// archive root and constrained SSC sibling-letter references (`../<L>/<file>`) are permitted.
    fn to_package_with_mode(
        &self,
        name: &str,
        source: &str,
        ssc_letter_dir: Option<&str>,
    ) -> Result<MirrorPackage, SessionError> {
        let mut members = Vec::new();
        let mut seen_exact: BTreeSet<(bool, String)> = BTreeSet::new();
        for (paths, ancillary) in [(&self.files, false), (&self.ancillary, true)] {
            for raw_path in paths {
                if raw_path.chars().any(char::is_control) {
                    return Err(fail(
                        RC_SYNTAX,
                        format!(
                            "{name}.pkg: member {raw_path:?} contains invalid control characters"
                        ),
                    ));
                }
                let normalized = raw_path.trim_matches('"').replace('\\', "/");
                let cleaned = normalized.strip_prefix("./").unwrap_or(&normalized);
                let (member_path, file) = if let Some(pkg_letter) = ssc_letter_dir {
                    if cleaned.starts_with("../") {
                        parse_ssc_sibling_letter_path(cleaned).ok_or_else(|| {
                            fail(
                                RC_SYNTAX,
                                format!(
                                    "{name}.pkg: member {cleaned:?} leaves the package directory (only ../<letter>/<file> SSC sibling paths are allowed)"
                                ),
                            )
                        })?
                    } else {
                        check_relative_path(cleaned).map_err(|why| {
                            fail(
                                RC_SYNTAX,
                                format!(
                                    "{name}.pkg: member {cleaned:?} {why} (it may not leave the package directory)"
                                ),
                            )
                        })?;
                        let file = cleaned.rsplit('/').next().unwrap_or(cleaned).to_string();
                        if !is_valid_member_file(&file) {
                            return Err(fail(
                                RC_SYNTAX,
                                format!("{name}.pkg: invalid member file name {file:?}"),
                            ));
                        }
                        (format!("{pkg_letter}/{cleaned}"), file)
                    }
                } else {
                    check_relative_path(cleaned).map_err(|why| {
                        fail(
                            RC_SYNTAX,
                            format!(
                                "{name}.pkg: member {cleaned:?} {why} (it may not leave the package directory)"
                            ),
                        )
                    })?;
                    let file = cleaned.rsplit('/').next().unwrap_or(cleaned).to_string();
                    if !is_valid_member_file(&file) {
                        return Err(fail(
                            RC_SYNTAX,
                            format!("{name}.pkg: invalid member file name {file:?}"),
                        ));
                    }
                    (cleaned.to_string(), file)
                };
                if is_reserved_source_library_file(&file) {
                    return Err(fail(
                        RC_UNSUPPORTED,
                        format!(
                            "{name}.pkg: member {file:?} uses reserved Rustata source-library extension and is refused"
                        ),
                    ));
                }
                if !seen_exact.insert((ancillary, member_path.clone())) {
                    continue;
                }
                members.push(MirrorMember {
                    file,
                    path: Some(member_path),
                    sha256: None,
                    ancillary,
                });
                if members.len() > MAX_PACKAGE_MEMBERS {
                    return Err(fail(
                        RC_FORMAT,
                        format!(
                            "{name}.pkg lists more than {MAX_PACKAGE_MEMBERS} members (refusing oversized package)"
                        ),
                    ));
                }
            }
        }
        if members.is_empty() && self.platform.is_empty() {
            return Err(fail(RC_FORMAT, format!("{name}.pkg lists no files")));
        }
        let kind = if self.platform.is_empty() {
            PackageKind::PureSource
        } else {
            PackageKind::OpaqueBinary
        };
        if members.is_empty() {
            // Only platform lines (`g <platform> <file> ...`): record sanitized platform basenames
            // so the opaque-binary refusal names the real declared binaries (never fetching them).
            let mut recorded = Vec::new();
            for plat in &self.platform {
                let mut toks = plat.split_whitespace();
                let tag = toks.next().unwrap_or("");
                let raw_file = if tag.eq_ignore_ascii_case("g") {
                    toks.nth(1)
                } else {
                    toks.next()
                };
                if let Some(raw_file) = raw_file
                    && let Some(base) = sanitize_binary_member_basename(raw_file)
                    && is_valid_member_file(&base)
                    && !recorded.contains(&base)
                {
                    recorded.push(base);
                }
            }
            if recorded.is_empty() {
                recorded.push(format!("{name}.plugin"));
            }
            for file in recorded {
                members.push(MirrorMember {
                    file,
                    path: None,
                    sha256: None,
                    ancillary: false,
                });
            }
        }
        Ok(MirrorPackage {
            name: name.to_string(),
            title: self.descriptions.first().cloned().unwrap_or_default(),
            version: self.distribution_date.as_ref().map_or_else(
                || "unspecified (.pkg)".to_string(),
                |d| format!("Distribution-Date {d}"),
            ),
            git_sha: None,
            distribution_date: self.distribution_date.clone(),
            source: source.to_string(),
            bundle_license: None,
            dependency_license: "unspecified (.pkg carries no licence metadata)".to_string(),
            kind,
            members,
        })
    }

    /// The equivalent (unpinned) mirror package named `name`, sourced from `source`.
    fn to_package(&self, name: &str, source: &str) -> Result<MirrorPackage, SessionError> {
        self.to_package_with_mode(name, source, None)
    }
}

// =============================================================================================
// `stata.trk` ledger
// =============================================================================================

/// One installed package recorded in a `stata.trk` ledger.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LedgerEntry {
    /// `S` line: where the package came from.
    pub source: String,
    /// `N` line: `<package>.pkg`.
    pub pkg_file: String,
    /// `D` line.
    pub date: String,
    /// `d` lines (title, version, licences, member digests).
    pub descriptions: Vec<String>,
    /// `f` lines: installed files relative to the install directory.
    pub files: Vec<String>,
    /// Any other line of the entry (preserved verbatim).
    pub other: Vec<String>,
}

impl LedgerEntry {
    /// Package name (the `N` line without `.pkg`).
    #[must_use]
    pub fn name(&self) -> &str {
        self.pkg_file.strip_suffix(".pkg").unwrap_or(&self.pkg_file)
    }
}

/// A `stata.trk` package ledger.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ledger {
    /// Installed packages.
    pub entries: Vec<LedgerEntry>,
}

impl Ledger {
    /// Parse ledger text (entries run from an `S` line to an `e` line; header comments are
    /// dropped and regenerated on render).
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut entries = Vec::new();
        let mut current: Option<LedgerEntry> = None;
        for raw in text.lines() {
            let line = raw.trim_end();
            let (tag, rest) = match line.split_once(' ') {
                Some((tag, rest)) => (tag, rest),
                None => (line, ""),
            };
            match (tag, current.as_mut()) {
                ("S", _) => {
                    if let Some(entry) = current.take() {
                        entries.push(entry);
                    }
                    current = Some(LedgerEntry {
                        source: rest.to_string(),
                        ..LedgerEntry::default()
                    });
                }
                ("e", Some(_)) => entries.extend(current.take()),
                ("N", Some(entry)) => entry.pkg_file = rest.to_string(),
                ("D", Some(entry)) => entry.date = rest.to_string(),
                ("U", Some(_)) => {}
                ("d", Some(entry)) => entry.descriptions.push(rest.to_string()),
                ("f", Some(entry)) => entry.files.push(rest.to_string()),
                (_, Some(entry)) if !line.is_empty() => entry.other.push(line.to_string()),
                _ => {}
            }
        }
        entries.extend(current);
        Self { entries }
    }

    /// Deterministic text: a fixed header, then every entry sorted by package name and
    /// numbered `U 1..n`.
    #[must_use]
    pub fn render(&self) -> String {
        let entries: Vec<&LedgerEntry> = self
            .sorted_indices()
            .into_iter()
            .map(|idx| &self.entries[idx])
            .collect();
        let mut out = format!(
            "* {:08}\n*! version 1.0.0\n* Rustata package ledger: written deterministically by ssc/net install.\n* It records the ado and help files installed into this directory.\n\n",
            entries.len()
        );
        for (idx, entry) in entries.iter().enumerate() {
            out.push_str(&format!(
                "S {}\nN {}\nD {}\nU {}\n",
                entry.source,
                entry.pkg_file,
                entry.date,
                idx + 1
            ));
            for d in &entry.descriptions {
                out.push_str(&format!("d {d}\n"));
            }
            for line in &entry.other {
                out.push_str(line);
                out.push('\n');
            }
            for f in &entry.files {
                out.push_str(&format!("f {f}\n"));
            }
            out.push_str("e\n");
        }
        out
    }

    /// Entry indices in rendered order (package name, then source).
    fn sorted_indices(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by(|&a, &b| {
            let (a, b) = (&self.entries[a], &self.entries[b]);
            a.name()
                .to_ascii_lowercase()
                .cmp(&b.name().to_ascii_lowercase())
                .then_with(|| a.source.cmp(&b.source))
        });
        order
    }

    /// Index of the entry for package `criterion` (case-insensitive) or `[#]` (1-based, in
    /// rendered order).
    fn find(&self, criterion: &str) -> Option<usize> {
        if let Some(number) = criterion
            .strip_prefix('[')
            .and_then(|c| c.strip_suffix(']'))
            .and_then(|n| n.trim().parse::<usize>().ok())
        {
            return self.sorted_indices().get(number.checked_sub(1)?).copied();
        }
        self.entries
            .iter()
            .position(|e| e.name().eq_ignore_ascii_case(criterion))
    }
}

/// Read the ledger of install directory `dir` (empty when it has none).
fn load_ledger(session: &StataSession, dir: &Path) -> Result<Ledger, SessionError> {
    let read = if session.workspace_policy().is_confined() {
        let path = dir.join(LEDGER_FILE);
        clean_room_source_check(&path).and_then(|()| CommitDirs::new(session).read(&path))
    } else {
        safe_open::read_beneath_checked(dir, Path::new(LEDGER_FILE), &clean_room_source_check)
    };
    match read {
        Ok(bytes) => Ok(Ledger::parse(&String::from_utf8_lossy(&bytes))),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Ledger::default()),
        Err(err) => Err(fail(
            RC_IO,
            format!("{}/{LEDGER_FILE} could not be read: {err}", dir.display()),
        )),
    }
}

// =============================================================================================
// Resolution
// =============================================================================================

/// Where a configured mirror root came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirrorRootSetting {
    /// The session global macro [`MIRROR_GLOBAL`] (raw text).
    Global(String),
    /// The environment variable [`MIRROR_ENV`].
    Env(PathBuf),
}

/// Mirror-root precedence: a non-blank session global first, then a non-empty environment
/// variable.
#[must_use]
pub fn mirror_root_setting(
    global: Option<&str>,
    env: Option<&std::ffi::OsStr>,
) -> Option<MirrorRootSetting> {
    if let Some(global) = global.map(str::trim).filter(|g| !g.is_empty()) {
        return Some(MirrorRootSetting::Global(global.to_string()));
    }
    env.filter(|e| !e.is_empty())
        .map(|e| MirrorRootSetting::Env(PathBuf::from(e)))
}

/// The session's configured mirror root (authorized under its workspace policy), if any.
pub fn configured_mirror_root(session: &StataSession) -> Result<Option<PathBuf>, SessionError> {
    let env = if session.ignores_ambient_pkg_env() {
        None
    } else {
        std::env::var_os(MIRROR_ENV)
    };
    let Some(setting) = mirror_root_setting(session.global_macro(MIRROR_GLOBAL), env.as_deref())
    else {
        return Ok(None);
    };
    let raw = match setting {
        MirrorRootSetting::Global(text) => {
            session.lexical_path(unquote_stata_string(&text).unwrap_or(text))
        }
        MirrorRootSetting::Env(path) => session.lexical_path(path),
    };
    let dir = session.authorize_path(&raw, PathAccess::Dir)?;
    if !dir.is_dir() {
        return Err(fail(
            RC_NOT_FOUND,
            format!(
                "package mirror {} not found (not a directory)",
                raw.display()
            ),
        ));
    }
    Ok(Some(dir))
}

/// Load `dir/manifest.json`, if present.
fn load_dir_manifest(dir: &Path) -> Result<Option<MirrorManifest>, SessionError> {
    match safe_open::read_beneath_checked(dir, Path::new(MANIFEST_FILE), &clean_room_source_check) {
        Ok(bytes) => {
            let text = String::from_utf8(bytes).map_err(|_| {
                fail(
                    RC_FORMAT,
                    format!("{}/{MANIFEST_FILE} is not UTF-8", dir.display()),
                )
            })?;
            MirrorManifest::from_json_with_rc(&text)
                .map(Some)
                .map_err(|(rc, err)| fail(rc, format!("{}/{MANIFEST_FILE}: {err}", dir.display())))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(fail(
            RC_IO,
            format!("{}/{MANIFEST_FILE} could not be read: {err}", dir.display()),
        )),
    }
}

/// Where a resolved package's bytes come from.
#[derive(Debug, Clone)]
enum ResolvedSource {
    /// Rustata-generated version-probe companion header (zero disk or network reads).
    NativeCompanion,
    /// Local filesystem directory (mirror root or `net from <dir>`).
    LocalDir(PathBuf),
    /// Remote HTTP(S) package base directory URL (always ends with `/`).
    Remote {
        base_url: String,
        allow_loopback: bool,
    },
}

/// A package resolved for description or installation.
#[derive(Debug, Clone)]
struct Resolved {
    package: MirrorPackage,
    source: ResolvedSource,
    /// Ledger `S` line (deterministic; never the absolute local mirror path).
    origin: String,
    /// Whether every read member must match a pinned SHA-256.
    pinned: bool,
    /// Visible diagnostic note emitted when Boston College SSC fell back from HTTPS to HTTP or
    /// resolved via a verified pure-source GitHub pin.
    fallback_note: Option<String>,
    /// Compiled `.mlib`/`.mo` members that were skipped on SSC when substituting a pure-source
    /// GitHub pin, so `install()` still requires a usable synthesized Mata library.
    skipped_ssc_mata_binaries: Vec<String>,
    /// Whether installation must fail closed (`r(199)`) if static Mata library synthesis yields
    /// zero usable definitions.
    requires_mata_library: bool,
}

fn is_confined_session(session: &StataSession) -> bool {
    matches!(
        session.workspace_policy(),
        WorkspaceRootPolicy::Confined { .. }
    )
}

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
}

/// Whether loopback `http://` targets are permitted for explicit `net` URLs in `session`.
/// Always `false` in confined sessions (`serve --allow-network`).
fn allow_loopback_for_net(session: &StataSession) -> bool {
    if is_confined_session(session) {
        return false;
    }
    session.allows_loopback_http()
        || (!session.ignores_ambient_pkg_env() && env_flag_enabled(ALLOW_LOOPBACK_HTTP_ENV))
}

/// The bytes at a web address, for `copy`, `use` and `webuse`: under the same network policy as packages, and never
/// from a private address.
pub(crate) fn download(session: &StataSession, address: &str) -> Result<Vec<u8>, SessionError> {
    refuse_statacorp(address)?;
    session.check_network_allowed().map_err(|err| {
        let text = err.to_string();
        let why = text.replace("live network package installs", "downloads");
        let why = why.replace("on wasm32", "in the browser version");
        fail(err.rc(), strip_rc_suffix(err.rc(), &why))
    })?;
    remote_http::fetch_data_file(
        address,
        allow_loopback_for_net(session),
        session.cancel_token().clone(),
    )
}

fn is_forbidden_statacorp_host(host: &str) -> bool {
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    lower == "stata.com"
        || lower.ends_with(".stata.com")
        || lower == "stata-press.com"
        || lower.ends_with(".stata-press.com")
}

fn statacorp_refused(host: &str) -> SessionError {
    fail(
        RC_UNSUPPORTED,
        format!("clean-room: refusing to fetch files from StataCorp host {host}"),
    )
}

/// r(199) for the address of a StataCorp host, also where nothing can be fetched and for an
/// address that is no valid one, such as `http://HTTP://host`.
pub(crate) fn refuse_statacorp(address: &str) -> Result<(), SessionError> {
    let mut rest = address.trim_start();
    while let Some((scheme, behind)) = rest.split_once("://")
        && scheme.bytes().all(|byte| byte.is_ascii_alphanumeric())
    {
        rest = behind.trim_start();
    }
    let host = rest.trim_start_matches(['/', '\\']);
    let host = host.split(['/', '\\', '?', '#']).next().unwrap_or("");
    let host = host.rsplit('@').next().unwrap_or("");
    let host = host.split(':').next().unwrap_or("").trim_end();
    if is_forbidden_statacorp_host(host) {
        return Err(statacorp_refused(host));
    }
    // This one knows every other way to write a host.
    #[cfg(not(target_arch = "wasm32"))]
    remote_http::refuse_statacorp(address)?;
    Ok(())
}

/// Operator-configured SSC archive base URL override (strictly environment-only in production,
/// plus test-only session injection — never controllable via Stata global macros).
fn configured_ssc_base_url(session: &StataSession) -> Option<String> {
    if let Some(test_override) = session
        .ssc_base_url_override()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(test_override.to_string());
    }
    if session.ignores_ambient_pkg_env() {
        return None;
    }
    std::env::var(SSC_BASE_URL_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Operator-configured GitHub raw base URL override (strictly environment-only — never
/// controllable via Stata global macros).
fn configured_github_raw_base_url(session: &StataSession) -> Option<String> {
    if session.ignores_ambient_pkg_env() {
        return None;
    }
    std::env::var(GITHUB_RAW_BASE_URL_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Whether `bytes` start with compiled executable magic headers (ELF, Mach-O, or Windows PE),
/// checked across ALL package members regardless of filename extension.
fn is_compiled_executable_magic(bytes: &[u8]) -> bool {
    const MAGIC_PREFIXES: &[&[u8]] = &[
        b"\x7fELF",
        b"\xfe\xed\xfa\xce",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
        b"MZ\x90\x00",
    ];
    if MAGIC_PREFIXES.iter().any(|magic| bytes.starts_with(magic)) {
        return true;
    }
    // Check full DOS/PE header (`MZ` + valid `e_lfanew` pointing to `PE\0\0`).
    if bytes.len() >= 64 && bytes.starts_with(b"MZ") {
        let pe_off = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]) as usize;
        if let Some(sig) = bytes.get(pe_off..pe_off.saturating_add(4))
            && sig == b"PE\0\0"
        {
            return true;
        }
    }
    false
}

/// Whether `bytes` of a package member look like a compiled executable (any extension) or a
/// disguised binary/archive in a plain-text Stata source member (`.ado`, `.mata`, `.sthlp`, ...).
fn is_disguised_binary_member(file: &str, bytes: &[u8]) -> bool {
    if is_compiled_executable_magic(bytes) {
        return true;
    }
    let ext = Path::new(file)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let is_text_source = matches!(
        ext.as_deref(),
        Some(
            "ado"
                | "mata"
                | "do"
                | "sthlp"
                | "hlp"
                | "ihlp"
                | "dlg"
                | "idlg"
                | "scheme"
                | "style"
                | "class"
        )
    );
    if !is_text_source {
        return false;
    }
    bytes.contains(&0) || bytes.starts_with(b"PK\x03\x04")
}

#[cfg(not(target_arch = "wasm32"))]
mod remote_http {
    use std::fmt;
    use std::io::Read as _;
    use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
    use std::time::{Duration, Instant};

    use reqwest::Url;
    use reqwest::blocking::{Client, Response};
    use reqwest::dns::{Addrs, Name, Resolve, Resolving};
    use reqwest::redirect::Policy;

    use super::{
        DEFAULT_SSC_BASE_URL, MAX_MEMBER_BYTES, MAX_PACKAGE_TOTAL_BYTES, MAX_PKG_FILE_BYTES,
        MAX_REDIRECTS, MirrorMember, MirrorPackage, RC_CHECKSUM, RC_IO, RC_NET_HOST_NOT_FOUND,
        RC_NET_REMOTE_FAILED, RC_NOT_FOUND, RC_SYNTAX, RC_UNSUPPORTED, SSC_FALLBACK_HTTP_BASE_URL,
        Staged, fail, is_disguised_binary_member, letter_dir,
    };
    use crate::runtime::ado_loader::source_sha256_hex;
    use crate::session::{CancelToken, INTERRUPTED_MESSAGE, INTERRUPTED_RC, SessionError};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct FetchBudget {
        pub connect_timeout: Duration,
        pub request_timeout: Duration,
        pub package_timeout: Duration,
    }

    pub(super) const DEFAULT_FETCH_BUDGET: FetchBudget = FetchBudget {
        connect_timeout: Duration::from_secs(10),
        request_timeout: Duration::from_secs(30),
        package_timeout: Duration::from_secs(120),
    };

    const USER_AGENT: &str = "rustata-pkg/1";
    const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);
    /// An idle connection is used again for this long. Common servers close theirs after 5 s.
    const KEEP_ALIVE: Duration = Duration::from_secs(4);
    /// Files of a package that may be on their way at once, as many as a browser asks one host for.
    const PARALLEL_FILES: usize = 6;
    /// A longer file is read only when its turn has come: on a slow line, several long files at
    /// once would each take longer than a request may.
    const READ_AHEAD_BYTES: u64 = 64 * 1024;
    /// How long the install waits for a file on a connection that has given no answer yet: the
    /// server may have it in a queue behind the connection of the install, which is idle now.
    const ANSWER_WAIT: Duration = Duration::from_secs(2);
    /// How long the install waits for other requests to end after a refusal.
    const CALM_WAIT: Duration = Duration::from_secs(5);
    /// How long a server that does not like several requests at once gets one at a time.
    const ONE_BY_ONE: Duration = Duration::from_secs(600);
    /// A request that failed after at least `.0` spares other packages the same wait for `.1`.
    const SILENT_HOST: (Duration, Duration) = (Duration::from_secs(1), Duration::from_secs(5));

    /// Typed redirect error distinguishing clean-room StataCorp host blocks from generic redirect
    /// failures without substring matching attacker-controlled URL text.
    #[derive(Debug)]
    struct CleanRoomRedirectError(String);

    impl fmt::Display for CleanRoomRedirectError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for CleanRoomRedirectError {}

    #[derive(Clone)]
    pub(super) enum FetchErr {
        NotFound(String),
        TooLarge {
            limit: usize,
            url: String,
        },
        TlsHandshake(String),
        Connect(String),
        /// No answer in time.
        TimedOut(String),
        /// An answer whose body did not arrive in time.
        TooSlow(String),
        Cancelled,
        RemoteFailed(String),
        Policy(SessionError),
    }

    impl FetchErr {
        fn into_session_error(self, verb: &str, target: &str) -> SessionError {
            match self {
                Self::NotFound(url) => fail(
                    RC_NOT_FOUND,
                    format!("{verb}: {target} not found at {url} (HTTP 404)"),
                ),
                Self::TooLarge { limit, url } => fail(
                    RC_IO,
                    format!(
                        "{verb}: {target} from {url} exceeds maximum permitted size ({limit} bytes); nothing was installed"
                    ),
                ),
                Self::TlsHandshake(msg) | Self::Connect(msg) => fail(
                    RC_NET_HOST_NOT_FOUND,
                    format!("{verb}: host not found or connection failed for {target}: {msg}"),
                ),
                Self::TimedOut(url) | Self::TooSlow(url) => fail(
                    RC_NET_REMOTE_FAILED,
                    format!(
                        "{verb}: download timed out for {target} ({url}); nothing was installed"
                    ),
                ),
                Self::Cancelled => fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE),
                Self::RemoteFailed(msg) => fail(
                    RC_NET_REMOTE_FAILED,
                    format!("{verb}: remote connection failed for {target}: {msg}"),
                ),
                Self::Policy(err) => err,
            }
        }
    }

    fn parse_host_ip(host: &str) -> Option<IpAddr> {
        let stripped = host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host);
        stripped.parse::<IpAddr>().ok()
    }

    fn canonicalize_ip(ip: IpAddr) -> IpAddr {
        match ip {
            IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
            IpAddr::V4(v4) => IpAddr::V4(v4),
        }
    }

    pub(super) fn is_loopback_ip(ip: IpAddr) -> bool {
        match canonicalize_ip(ip) {
            IpAddr::V4(v4) => v4.is_loopback(),
            IpAddr::V6(v6) => v6.is_loopback(),
        }
    }

    pub(super) fn is_non_public_ip(ip: IpAddr) -> bool {
        match canonicalize_ip(ip) {
            IpAddr::V4(v4) => {
                let oct = v4.octets();
                v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.is_unspecified()
                    || v4.is_broadcast()
                    || v4.is_multicast()
                    || v4.is_documentation()
                    // "This network" 0.0.0.0/8
                    || oct[0] == 0
                    // CGNAT 100.64.0.0/10
                    || (oct[0] == 100 && (oct[1] & 0xc0) == 64)
                    // Benchmarking 198.18.0.0/15
                    || (oct[0] == 198 && (oct[1] & 0xfe) == 18)
                    // Reserved 240.0.0.0/4
                    || oct[0] >= 240
            }
            IpAddr::V6(v6) => {
                let seg = v6.segments();
                v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    // Deprecated IPv4-compatible ::a.b.c.d
                    || seg[..6] == [0; 6]
                    // NAT64 well-known (64:ff9b::/96) and local-use (64:ff9b:1::/48)
                    || (seg[0] == 0x0064 && seg[1] == 0xff9b && (seg[2..6] == [0; 4] || seg[2] == 0x0001))
                    // Link-local fe80::/10
                    || (seg[0] & 0xffc0) == 0xfe80
                    // Unique local fc00::/7
                    || (seg[0] & 0xfe00) == 0xfc00
            }
        }
    }

    fn refuse_statacorp_url(url: &Url) -> Result<(), SessionError> {
        match url.host_str() {
            Some(host) if super::is_forbidden_statacorp_host(host) => {
                Err(super::statacorp_refused(host))
            }
            _ => Ok(()),
        }
    }

    pub(super) fn refuse_statacorp(address: &str) -> Result<(), SessionError> {
        Url::parse(address).map_or(Ok(()), |url| refuse_statacorp_url(&url))
    }

    fn is_loopback_url(url: &Url) -> bool {
        let Some(host) = url.host_str() else {
            return false;
        };
        if let Some(ip) = parse_host_ip(host) {
            return is_loopback_ip(ip);
        }
        let d = host.trim_end_matches('.');
        d.eq_ignore_ascii_case("localhost") || d.to_ascii_lowercase().ends_with(".localhost")
    }

    /// Canonical Boston College RePEc SSC HTTP exception (`http://fmwww.bc.edu/repec/bocode/...`,
    /// case-insensitive path, port 80 only).
    fn is_canonical_bc_ssc_url(url: &Url) -> bool {
        if !matches!(url.port(), None | Some(80)) {
            return false;
        }
        let Some(host) = url.host_str() else {
            return false;
        };
        let d = host.trim_end_matches('.').to_ascii_lowercase();
        if d != "fmwww.bc.edu" {
            return false;
        }
        let path_low = url.path().to_ascii_lowercase();
        path_low == "/repec/bocode" || path_low.starts_with("/repec/bocode/")
    }

    /// Which addresses a client may ask for, also after a redirect.
    type UrlCheck = fn(&Url, bool) -> Result<(), SessionError>;

    /// The rules for packages, whose code runs later: no plain `http://` except for two hosts.
    fn validate_parsed_url(url: &Url, allow_loopback: bool) -> Result<(), SessionError> {
        validate_public_url(url, allow_loopback)?;
        let loopback = is_loopback_url(url);
        match url.scheme() {
            "https" => Ok(()),
            "http" if (allow_loopback && loopback) || is_canonical_bc_ssc_url(url) => Ok(()),
            _ => Err(fail(
                RC_NET_HOST_NOT_FOUND,
                format!(
                    "refusing insecure http:// URL {url} (use https://; plaintext http:// is only permitted for Boston College RePEc SSC or unrestricted loopback)"
                ),
            )),
        }
    }

    /// The rules for every address: http or https, no password in it, and a public host.
    fn validate_public_url(url: &Url, allow_loopback: bool) -> Result<(), SessionError> {
        refuse_statacorp_url(url)?;
        let scheme = url.scheme();
        if !matches!(scheme, "https" | "http") {
            return Err(fail(
                RC_UNSUPPORTED,
                format!("unsupported URL scheme {scheme:?} in {url} (use https://)"),
            ));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(fail(
                RC_SYNTAX,
                "remote package URLs may not contain embedded credentials",
            ));
        }
        let Some(host) = url.host_str() else {
            return Err(fail(RC_SYNTAX, format!("remote URL {url} has no host")));
        };
        if let Some(ip) = parse_host_ip(host) {
            if is_loopback_ip(ip) {
                if !allow_loopback {
                    return Err(fail(
                        RC_NET_HOST_NOT_FOUND,
                        format!("refusing loopback address in {url}"),
                    ));
                }
            } else if is_non_public_ip(ip) {
                return Err(fail(
                    RC_NET_HOST_NOT_FOUND,
                    format!("refusing private, link-local, or unspecified address in {url}"),
                ));
            }
        } else {
            let d = host.trim_end_matches('.');
            let is_localhost = d.eq_ignore_ascii_case("localhost")
                || d.to_ascii_lowercase().ends_with(".localhost");
            if is_localhost && !allow_loopback {
                return Err(fail(
                    RC_NET_HOST_NOT_FOUND,
                    format!("refusing loopback host in {url}"),
                ));
            }
        }
        Ok(())
    }

    /// A host name, when it was looked up, and its addresses.
    type LastLookUp = Mutex<Option<(String, Instant, Vec<SocketAddr>)>>;

    /// Connect-time DNS resolver enforcing public-IP-only connections (blocks DNS rebinding and
    /// private/loopback/link-local targets including IPv4-mapped IPv6).
    #[derive(Default)]
    struct PublicOnlyDnsResolver {
        last: Arc<LastLookUp>,
    }

    /// The addresses of `host`. `last` saves the connections that a package opens together a
    /// lookup each.
    fn addresses_of(
        last: &LastLookUp,
        host: &str,
        look_up: impl FnOnce(&str) -> std::io::Result<Vec<SocketAddr>>,
    ) -> std::io::Result<Vec<SocketAddr>> {
        let mut last = lock(last);
        if let Some((name, at, addrs)) = &*last
            && name == host
            && at.elapsed() < KEEP_ALIVE
        {
            return Ok(addrs.clone());
        }
        let addrs = look_up(host)?;
        *last = Some((host.to_string(), Instant::now(), addrs.clone()));
        Ok(addrs)
    }

    impl Resolve for PublicOnlyDnsResolver {
        fn resolve(&self, name: Name) -> Resolving {
            let host = name.as_str().to_string();
            let last = Arc::clone(&self.last);
            Box::pin(async move {
                let addrs = addresses_of(&last, &host, |host| {
                    Ok((host, 0u16).to_socket_addrs()?.collect())
                })
                .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> { Box::new(err) })?;
                if addrs.is_empty() {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("DNS resolution returned no addresses for {host}"),
                    ))
                        as Box<dyn std::error::Error + Send + Sync>);
                }
                if addrs.iter().any(|addr| is_non_public_ip(addr.ip())) {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!("refusing connection to non-public address resolved for {host}"),
                    ))
                        as Box<dyn std::error::Error + Send + Sync>);
                }
                let iter: Addrs = Box::new(addrs.into_iter());
                Ok(iter)
            })
        }
    }

    /// Normalize and validate a remote base directory URL (always returns a URL ending in `/`).
    pub(super) fn normalize_remote_base_url(
        raw: &str,
        allow_loopback: bool,
    ) -> Result<String, SessionError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
            return Err(fail(RC_SYNTAX, format!("invalid remote URL {raw:?}")));
        }
        let candidate = if trimmed.len() >= 4 && trimmed[..4].eq_ignore_ascii_case("www.") {
            format!("https://{trimmed}")
        } else {
            trimmed.to_string()
        };
        let mut url = Url::parse(&candidate)
            .map_err(|err| fail(RC_SYNTAX, format!("invalid remote URL {raw:?}: {err}")))?;
        if url.query().is_some() {
            return Err(fail(
                RC_SYNTAX,
                format!("remote package base URL {raw:?} may not contain a query string"),
            ));
        }
        url.set_fragment(None);
        validate_parsed_url(&url, allow_loopback)?;
        let mut rendered = url.to_string();
        if !rendered.ends_with('/') {
            rendered.push('/');
        }
        Ok(rendered)
    }

    fn join_url_relative(
        base_url: &str,
        rel_path: &str,
        allow_loopback: bool,
    ) -> Result<Url, SessionError> {
        let mut url = Url::parse(base_url)
            .map_err(|err| fail(RC_SYNTAX, format!("invalid base URL {base_url:?}: {err}")))?;
        {
            let mut segments = url.path_segments_mut().map_err(|()| {
                fail(
                    RC_SYNTAX,
                    format!("remote base URL {base_url:?} cannot carry path segments"),
                )
            })?;
            segments.pop_if_empty();
            for part in rel_path.split('/') {
                if part.is_empty() || part == "." || part == ".." {
                    return Err(fail(
                        RC_SYNTAX,
                        format!("invalid relative member path {rel_path:?}"),
                    ));
                }
                segments.push(part);
            }
        }
        validate_parsed_url(&url, allow_loopback)?;
        Ok(url)
    }

    fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whose connections: the install must not end up in a queue behind its helpers.
    #[derive(Clone, Copy)]
    enum User {
        Install,
        Helpers,
    }

    /// The client that fetches `url`, a validated one, with the connections that earlier commands
    /// have opened. Each host has its own: a name lookup that hangs holds up its client.
    fn client_for(
        user: User,
        url: &Url,
        allow_loopback: bool,
        budget: FetchBudget,
    ) -> Result<Client, SessionError> {
        if budget != DEFAULT_FETCH_BUDGET {
            return build_client(url, allow_loopback, budget, validate_parsed_url);
        }
        if let Some(client) = with_notes(url, |notes| notes.clients[user as usize].clone()) {
            return Ok(client);
        }
        let client = build_client(url, allow_loopback, budget, validate_parsed_url)?;
        with_notes(url, |notes| {
            notes.clients[user as usize] = Some(client.clone())
        });
        Ok(client)
    }

    fn build_client(
        initial_url: &Url,
        allow_loopback: bool,
        budget: FetchBudget,
        check: UrlCheck,
    ) -> Result<Client, SessionError> {
        let initial_loopback = allow_loopback && is_loopback_url(initial_url);
        let initial_https = initial_url.scheme() == "https";
        let policy = Policy::custom(move |attempt| {
            // `attempt.previous().len()` is 1 on the first redirect and `N` on the Nth redirect,
            // so `> MAX_REDIRECTS` allows up to `MAX_REDIRECTS` hops and blocks hop `MAX_REDIRECTS + 1`.
            if attempt.previous().len() > MAX_REDIRECTS {
                return attempt.error(format!("exceeded {MAX_REDIRECTS} HTTP redirects"));
            }
            let next = attempt.url().clone();
            if let Some(host) = next.host_str()
                && super::is_forbidden_statacorp_host(host)
            {
                return attempt.error(CleanRoomRedirectError(format!(
                    "clean-room: refusing redirect to StataCorp host {host}"
                )));
            }
            if initial_https && next.scheme() != "https" {
                return attempt.error(format!(
                    "refusing HTTPS-to-HTTP downgrade redirect to {next}"
                ));
            }
            if let Err(err) = check(&next, initial_loopback) {
                return attempt.error(err.to_string());
            }
            attempt.follow()
        });
        let mut builder = Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(budget.connect_timeout)
            .timeout(budget.request_timeout)
            .pool_idle_timeout(KEEP_ALIVE)
            .pool_max_idle_per_host(PARALLEL_FILES)
            .redirect(policy);
        if !initial_loopback {
            builder = builder
                .no_proxy()
                .dns_resolver(Arc::new(PublicOnlyDnsResolver::default()));
        }
        builder.build().map_err(|err| {
            fail(
                RC_NET_REMOTE_FAILED,
                format!("could not initialize HTTPS client: {err}"),
            )
        })
    }

    fn error_chain_string(err: &dyn std::error::Error) -> String {
        let mut out = err.to_string();
        let mut cur = err.source();
        while let Some(src) = cur {
            out.push_str(": ");
            out.push_str(&src.to_string());
            cur = src.source();
        }
        out
    }

    /// Concatenate ONLY the underlying `source()` transport errors (excluding reqwest's top-level
    /// `error sending request for url (...)` message so attacker/package URL text like `dns` or
    /// `tls` can never influence error classification).
    fn error_source_chain_string(err: &dyn std::error::Error) -> String {
        let mut out = String::new();
        let mut cur = err.source();
        while let Some(src) = cur {
            if !out.is_empty() {
                out.push_str(": ");
            }
            out.push_str(&src.to_string());
            cur = src.source();
        }
        out
    }

    fn find_clean_room_redirect_error(err: &dyn std::error::Error) -> Option<String> {
        let mut cur = err.source();
        while let Some(src) = cur {
            if let Some(cr) = src.downcast_ref::<CleanRoomRedirectError>() {
                return Some(cr.0.clone());
            }
            cur = src.source();
        }
        None
    }

    /// Classify whether a reqwest transport error is specifically a TLS handshake/protocol error
    /// (as opposed to DNS failure, connection refused, or timeout).
    pub(super) fn is_tls_handshake_error(full_err: &str) -> bool {
        let lower = full_err.to_ascii_lowercase();
        if lower.contains("dns")
            || lower.contains("connection refused")
            || lower.contains("timed out")
            || lower.contains("network is unreachable")
            || lower.contains("no route to host")
            || lower.contains("permission denied")
        {
            return false;
        }
        lower.contains("corrupt message")
            || lower.contains("corruptmessage")
            || lower.contains("invalidcontenttype")
            || lower.contains("invalid content type")
            || lower.contains("wrong version")
            || lower.contains("tls")
            || lower.contains("ssl")
            || lower.contains("handshake")
            || lower.contains("record overflow")
            || lower.contains("unexpected eof")
            || lower.contains("unsupportedprotocol")
    }

    fn fetch_url_bytes(
        client: &Client,
        url: &Url,
        max_bytes: usize,
        budget: FetchBudget,
        package_deadline: Instant,
        cancel: &CancelToken,
        aborted: &AtomicBool,
    ) -> Result<Vec<u8>, FetchErr> {
        let (response, request_deadline) = open_url(
            client,
            url,
            max_bytes,
            budget,
            package_deadline,
            cancel,
            aborted,
        )?;
        read_body(
            response,
            url,
            max_bytes,
            request_deadline,
            cancel,
            aborted,
            || {},
        )
    }

    /// The answer to a request for `url`, and the time by which its body must be here.
    fn open_url(
        client: &Client,
        url: &Url,
        max_bytes: usize,
        budget: FetchBudget,
        package_deadline: Instant,
        cancel: &CancelToken,
        aborted: &AtomicBool,
    ) -> Result<(Response, Instant), FetchErr> {
        let is_aborted = || aborted.load(Ordering::Acquire) || cancel.is_cancelled();
        if is_aborted() {
            return Err(FetchErr::Cancelled);
        }
        let now = Instant::now();
        let request_deadline = (now + budget.request_timeout).min(package_deadline);
        let Some(remaining) = request_deadline.checked_duration_since(now) else {
            return Err(FetchErr::TimedOut(url.to_string()));
        };
        let send = || client.get(url.clone()).timeout(remaining).send();
        let response = send()
            .or_else(|err| {
                // The server may have closed an idle connection at the moment it was used again.
                if err.is_timeout() || err.is_connect() || err.is_redirect() || is_aborted() {
                    Err(err)
                } else {
                    send()
                }
            })
            .map_err(|err| {
                if is_aborted() {
                    return FetchErr::Cancelled;
                }
                if let Some(clean_room_msg) = find_clean_room_redirect_error(&err) {
                    return FetchErr::Policy(fail(RC_UNSUPPORTED, clean_room_msg));
                }
                let full = error_chain_string(&err);
                if err.is_redirect() {
                    return FetchErr::RemoteFailed(full);
                }
                if err.is_timeout() {
                    return FetchErr::TimedOut(url.to_string());
                }
                let transport_sources = error_source_chain_string(&err);
                if is_tls_handshake_error(&transport_sources) {
                    return FetchErr::TlsHandshake(full);
                }
                if err.is_connect() {
                    return FetchErr::Connect(full);
                }
                FetchErr::RemoteFailed(full)
            })?;
        let status = response.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Err(FetchErr::NotFound(url.to_string()));
        }
        if !status.is_success() {
            return Err(FetchErr::RemoteFailed(format!(
                "HTTP {} for {}",
                status.as_u16(),
                url
            )));
        }
        if let Some(len) = response.content_length()
            && len > max_bytes as u64
        {
            return Err(FetchErr::TooLarge {
                limit: max_bytes,
                url: url.to_string(),
            });
        }
        Ok((response, request_deadline))
    }

    fn read_body(
        mut response: Response,
        url: &Url,
        max_bytes: usize,
        request_deadline: Instant,
        cancel: &CancelToken,
        aborted: &AtomicBool,
        on_bytes: impl Fn(),
    ) -> Result<Vec<u8>, FetchErr> {
        let is_aborted = || aborted.load(Ordering::Acquire) || cancel.is_cancelled();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 16 * 1024];
        loop {
            if is_aborted() {
                return Err(FetchErr::Cancelled);
            }
            if Instant::now() >= request_deadline {
                return Err(FetchErr::TooSlow(url.to_string()));
            }
            let n = response.read(&mut chunk).map_err(|err| {
                if is_aborted() {
                    FetchErr::Cancelled
                } else if err.kind() == std::io::ErrorKind::TimedOut
                    || Instant::now() >= request_deadline
                {
                    FetchErr::TooSlow(url.to_string())
                } else {
                    FetchErr::RemoteFailed(format!("error reading {url}: {err}"))
                }
            })?;
            if n == 0 {
                break;
            }
            on_bytes();
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() > max_bytes {
                return Err(FetchErr::TooLarge {
                    limit: max_bytes,
                    url: url.to_string(),
                });
            }
        }
        Ok(buf)
    }

    /// Execute blocking HTTP work on a dedicated OS thread (safe even if called inside an async
    /// Tokio runtime), polling cooperative cancellation and an absolute wall-clock deadline so
    /// stalled connections abort promptly instead of blocking indefinitely.
    ///
    /// Passes a per-call `Arc<AtomicBool>` (`aborted`) into `work` and sets it before returning on
    /// cancel or timeout so a later reset of the session's shared `CancelToken` can never allow an
    /// orphaned worker thread to resume downloading.
    fn run_blocking_cancellable<T, F>(
        cancel: CancelToken,
        deadline: Instant,
        work: F,
    ) -> Result<T, SessionError>
    where
        T: Send + 'static,
        F: FnOnce(Arc<AtomicBool>) -> Result<T, SessionError> + Send + 'static,
    {
        run_until(cancel, || deadline, work)
    }

    /// [`run_blocking_cancellable`] with a deadline that may move.
    fn run_until<T, F>(
        cancel: CancelToken,
        deadline: impl Fn() -> Instant,
        work: F,
    ) -> Result<T, SessionError>
    where
        T: Send + 'static,
        F: FnOnce(Arc<AtomicBool>) -> Result<T, SessionError> + Send + 'static,
    {
        if cancel.is_cancelled() {
            return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
        }
        let aborted = Arc::new(AtomicBool::new(false));
        let aborted_bg = Arc::clone(&aborted);
        let (tx, rx) = mpsc::sync_channel::<Result<T, SessionError>>(1);
        std::thread::Builder::new()
            .name("rustata-pkg-http".to_string())
            .spawn(move || {
                let outcome = work(aborted_bg);
                let _ = tx.send(outcome);
            })
            .map_err(|err| {
                fail(
                    RC_IO,
                    format!("could not spawn package download thread: {err}"),
                )
            })?;
        loop {
            if cancel.is_cancelled() {
                aborted.store(true, Ordering::Release);
                return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
            }
            let (now, deadline) = (Instant::now(), deadline());
            if now >= deadline {
                aborted.store(true, Ordering::Release);
                return Err(fail(
                    RC_NET_REMOTE_FAILED,
                    "remote package download exceeded overall time budget; nothing was installed",
                ));
            }
            let wait = CANCEL_POLL_INTERVAL.min(deadline.saturating_duration_since(now));
            match rx.recv_timeout(wait) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    aborted.store(true, Ordering::Release);
                    return Err(fail(
                        RC_NET_REMOTE_FAILED,
                        "package download thread terminated unexpectedly",
                    ));
                }
            }
        }
    }

    /// What the downloads of this process have learned about a host.
    #[derive(Default)]
    struct HostNotes {
        host: String,
        /// One for each [`User`].
        clients: [Option<Client>; 2],
        /// Until when it gets one request at a time.
        one_by_one: Option<Instant>,
        /// The last request that got no answer: when it failed, its error, and the paths that
        /// have failed since.
        silent: Option<(Instant, FetchErr, Vec<String>)>,
    }

    static HOSTS: Mutex<Vec<HostNotes>> = Mutex::new(Vec::new());
    /// The oldest notes are dropped then: a client has a thread and open connections.
    const MAX_HOSTS: usize = 32;

    /// Look at or change the notes about the host of `url`.
    fn with_notes<T>(url: &Url, work: impl FnOnce(&mut HostNotes) -> T) -> T {
        work(notes_of(
            &mut lock(&HOSTS),
            url.origin().ascii_serialization(),
        ))
    }

    fn notes_of(hosts: &mut Vec<HostNotes>, host: String) -> &mut HostNotes {
        let at = hosts.iter().position(|notes| notes.host == host);
        let at = at.unwrap_or_else(|| {
            if hosts.len() >= MAX_HOSTS {
                let oldest = hosts.remove(0);
                // On a thread of its own, because this waits for a name lookup that hangs.
                let _ = std::thread::Builder::new().spawn(move || drop(oldest));
            }
            hosts.push(HostNotes {
                host,
                ..HostNotes::default()
            });
            hosts.len() - 1
        });
        &mut hosts[at]
    }

    /// The error for `url` when its host has just let another package wait in vain. Only the first
    /// request for a path fails this way: a do-file that tries a package again gets a real try.
    fn silent_host_error(url: &Url) -> Option<FetchErr> {
        with_notes(url, |notes| {
            let (at, err, paths) = notes.silent.as_mut()?;
            let path = url.path().to_string();
            if at.elapsed() >= SILENT_HOST.1 || paths.contains(&path) {
                return None;
            }
            let renamed = |text: &str| text.replace(paths[0].as_str(), &path);
            let err = match err {
                FetchErr::Connect(text) => FetchErr::Connect(renamed(text)),
                FetchErr::TimedOut(url) => FetchErr::TimedOut(renamed(url)),
                FetchErr::TooSlow(url) => FetchErr::TooSlow(renamed(url)),
                other => other.clone(),
            };
            paths.push(path);
            Some(err)
        })
    }

    /// Fetch the package description at `url` with `work`, unless its host has just shown that it
    /// does not answer: twenty `ssc install` lines then wait for one timeout, not for twenty.
    fn fetch_description<T: Send + 'static>(
        verb: &str,
        label: &str,
        url: &Url,
        budget: FetchBudget,
        cancel: CancelToken,
        work: impl FnOnce(Instant, Arc<AtomicBool>) -> Result<T, FetchErr> + Send + 'static,
    ) -> Result<T, SessionError> {
        if let Some(err) = silent_host_error(url) {
            return Err(err.into_session_error(verb, label));
        }
        let start = Instant::now();
        let deadline = start + budget.request_timeout;
        let result =
            run_blocking_cancellable(cancel, deadline, move |aborted| Ok(work(deadline, aborted)))
                // Out of time before the request noticed it: this error is its own text.
                .unwrap_or_else(|err| Err(FetchErr::Policy(err)));
        let no_answer = match &result {
            Err(FetchErr::Connect(_) | FetchErr::TimedOut(_) | FetchErr::TooSlow(_)) => true,
            Err(FetchErr::Policy(err)) => {
                err.rc() == RC_NET_REMOTE_FAILED && Instant::now() >= deadline
            }
            _ => false,
        };
        with_notes(url, |notes| {
            notes.silent = match &result {
                Err(err) if no_answer && start.elapsed() >= SILENT_HOST.0 => {
                    Some((Instant::now(), err.clone(), vec![url.path().to_string()]))
                }
                _ => None,
            };
        });
        result.map_err(|err| err.into_session_error(verb, label))
    }

    /// The largest data file that is fetched: it is held in memory.
    const MAX_DOWNLOAD_BYTES: usize = 2 * 1024 * 1024 * 1024 - 1;
    /// A download waits this long for the next bytes, and for as long as they keep coming.
    const STALLED: Duration = Duration::from_secs(60);
    const DOWNLOAD_BUDGET: FetchBudget = FetchBudget {
        connect_timeout: Duration::from_secs(30),
        request_timeout: Duration::from_secs(6 * 3600),
        package_timeout: Duration::from_secs(6 * 3600),
    };

    /// Fetch the data file at `address`. Return codes are those of Stata 19.5
    /// (black-box, from a local server).
    pub(super) fn fetch_data_file(
        address: &str,
        allow_loopback: bool,
        cancel: CancelToken,
    ) -> Result<Vec<u8>, SessionError> {
        let invalid = || fail(669, format!("invalid URL {address}"));
        if address.contains(|c: char| c.is_whitespace() || c.is_control()) {
            return Err(invalid());
        }
        let url = Url::parse(address).map_err(|_| invalid())?;
        validate_public_url(&url, allow_loopback)?;
        let last_bytes = Arc::new(Mutex::new(Instant::now()));
        let last_bytes_bg = Arc::clone(&last_bytes);
        let cancel_bg = cancel.clone();
        let deadline = move || *lock(&last_bytes) + STALLED;
        let result = run_until(cancel, deadline, move |aborted| {
            // Not a client of the packages, which refuses plain `http://` after a redirect.
            let client = build_client(&url, allow_loopback, DOWNLOAD_BUDGET, validate_public_url)?;
            let end = Instant::now() + DOWNLOAD_BUDGET.request_timeout;
            Ok(open_url(
                &client,
                &url,
                MAX_DOWNLOAD_BYTES,
                DOWNLOAD_BUDGET,
                end,
                &cancel_bg,
                &aborted,
            )
            .and_then(|(response, end)| {
                let on_bytes = || *lock(&last_bytes_bg) = Instant::now();
                on_bytes();
                read_body(
                    response,
                    &url,
                    MAX_DOWNLOAD_BYTES,
                    end,
                    &cancel_bg,
                    &aborted,
                    on_bytes,
                )
            }))
        });
        let silent = || {
            fail(
                RC_NET_REMOTE_FAILED,
                format!("{address} sent nothing for too long"),
            )
        };
        let err = match result {
            Ok(Ok(bytes)) => return Ok(bytes),
            Ok(Err(err)) => err,
            Err(err) if err.rc() == RC_NET_REMOTE_FAILED => return Err(silent()),
            Err(err) => return Err(err),
        };
        Err(match err {
            FetchErr::NotFound(_) => fail(RC_NOT_FOUND, format!("file {address} not found")),
            FetchErr::TooLarge { limit, .. } => fail(
                RC_IO,
                format!("{address} is larger than {limit} bytes, the most that can be fetched"),
            ),
            // An address in the text has its blanks encoded, so it cannot hold these words.
            FetchErr::Connect(text) if text.contains(": dns error") => {
                fail(RC_NET_HOST_NOT_FOUND, format!("host not found: {text}"))
            }
            FetchErr::Connect(text) => fail(RC_NET_REMOTE_FAILED, text),
            FetchErr::TlsHandshake(text) => fail(RC_IO, text),
            FetchErr::TimedOut(_) | FetchErr::TooSlow(_) => silent(),
            FetchErr::Cancelled => fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE),
            FetchErr::RemoteFailed(text) => fail(679, format!("server refused: {text}")),
            FetchErr::Policy(err) => err,
        })
    }

    /// Fetch `<pkg_filename>` from a validated remote base directory URL.
    pub(super) fn fetch_remote_pkg_file(
        verb: &str,
        base_url: &str,
        name: &str,
        pkg_filename: &str,
        allow_loopback: bool,
        cancel: CancelToken,
        budget: FetchBudget,
    ) -> Result<Vec<u8>, SessionError> {
        let target_url = join_url_relative(base_url, pkg_filename, allow_loopback)?;
        let label = format!("package {name}");
        fetch_pkg_url(verb, &label, &target_url, allow_loopback, budget, cancel)
    }

    fn fetch_pkg_url(
        verb: &str,
        label: &str,
        url: &Url,
        allow_loopback: bool,
        budget: FetchBudget,
        cancel: CancelToken,
    ) -> Result<Vec<u8>, SessionError> {
        let target_url = url.clone();
        let cancel_bg = cancel.clone();
        fetch_description(
            verb,
            label,
            url,
            budget,
            cancel,
            move |deadline, aborted| {
                let client = client_for(User::Install, &target_url, allow_loopback, budget)
                    .map_err(FetchErr::Policy)?;
                fetch_url_bytes(
                    &client,
                    &target_url,
                    MAX_PKG_FILE_BYTES,
                    budget,
                    deadline,
                    &cancel_bg,
                    &aborted,
                )
            },
        )
    }

    /// Try `https_url` first; ONLY on a genuine TLS handshake failure (never on DNS error,
    /// connection refused, timeout, cancellation, or HTTP 4xx/5xx), fall back to `http_url`.
    /// Never caches the fallback decision across calls.
    pub(super) fn fetch_with_tls_handshake_fallback(
        verb: &str,
        label: &str,
        https_url: &Url,
        http_url: &Url,
        allow_loopback: bool,
        budget: FetchBudget,
        cancel: CancelToken,
    ) -> Result<(Vec<u8>, bool), SessionError> {
        let target_url = https_url;
        let https_url = https_url.clone();
        let http_url = http_url.clone();
        let cancel_bg = cancel.clone();
        fetch_description(
            verb,
            label,
            target_url,
            budget,
            cancel,
            move |deadline, aborted| {
                let https_client = client_for(User::Install, &https_url, allow_loopback, budget)
                    .map_err(FetchErr::Policy)?;
                match fetch_url_bytes(
                    &https_client,
                    &https_url,
                    MAX_PKG_FILE_BYTES,
                    budget,
                    deadline,
                    &cancel_bg,
                    &aborted,
                ) {
                    Ok(bytes) => Ok((bytes, false)),
                    // Only fall back on a genuine TLS handshake failure (never on DNS failure,
                    // connection refused, timeout, cancellation, or HTTP 4xx/5xx).
                    Err(FetchErr::TlsHandshake(_)) => {
                        let http_client =
                            client_for(User::Install, &http_url, allow_loopback, budget)
                                .map_err(FetchErr::Policy)?;
                        let bytes = fetch_url_bytes(
                            &http_client,
                            &http_url,
                            MAX_PKG_FILE_BYTES,
                            budget,
                            deadline,
                            &cancel_bg,
                            &aborted,
                        )?;
                        Ok((bytes, true))
                    }
                    Err(other) => Err(other),
                }
            },
        )
    }

    /// Fetch `<name>.pkg` from Boston College RePEc SSC (or an explicit `RUSTATA_SSC_BASE_URL`
    /// override). Returns `(ssc_root_base_url, origin_letter_url, pkg_bytes, used_http_fallback)`.
    pub(super) fn fetch_ssc_pkg_file(
        verb: &str,
        override_base: Option<String>,
        name: &str,
        allow_loopback: bool,
        cancel: CancelToken,
        budget: FetchBudget,
    ) -> Result<(String, String, Vec<u8>, bool), SessionError> {
        let letter = letter_dir(name);
        let rel = format!("{letter}/{}.pkg", name.to_ascii_lowercase());
        if let Some(raw_override) = override_base {
            let base = normalize_remote_base_url(&raw_override, allow_loopback)?;
            let target_url = join_url_relative(&base, &rel, allow_loopback)?;
            let origin = format!("{base}{letter}/");
            let label = format!("package {name}");
            let bytes = fetch_pkg_url(verb, &label, &target_url, allow_loopback, budget, cancel)?;
            return Ok((base, origin, bytes, false));
        }

        let https_base = normalize_remote_base_url(DEFAULT_SSC_BASE_URL, false)?;
        let http_base = normalize_remote_base_url(SSC_FALLBACK_HTTP_BASE_URL, false)?;
        let https_url = join_url_relative(&https_base, &rel, false)?;
        let http_url = join_url_relative(&http_base, &rel, false)?;
        let label = format!("package {name}");
        let (bytes, used_fallback) = fetch_with_tls_handshake_fallback(
            verb, &label, &https_url, &http_url, false, budget, cancel,
        )?;
        let base = if used_fallback { http_base } else { https_base };
        let origin = format!("{base}{letter}/");
        Ok((base, origin, bytes, used_fallback))
    }

    /// Asks for the files of a package while earlier ones still arrive. It only ever hands over
    /// complete files: whatever goes wrong here, the install fetches that file itself, and its
    /// errors are the ones that count.
    struct ReadAhead {
        urls: Vec<Url>,
        budget: FetchBudget,
        deadline: Instant,
        cancel: CancelToken,
        aborted: Arc<AtomicBool>,
        progress: Mutex<Progress>,
        changed: Condvar,
        stopped: AtomicBool,
    }

    struct Progress {
        files: Vec<AheadFile>,
        /// The first file that nobody has asked for.
        next: usize,
        /// The file the install waits for.
        turn: usize,
        /// Helpers that fetch a file at this moment.
        busy: usize,
    }

    #[derive(Clone)]
    enum AheadFile {
        Open,
        /// Since when, and whether this helper has had an answer to an earlier request.
        Asked(Instant, bool),
        Arriving,
        Here(Vec<u8>),
        Failed,
    }

    impl ReadAhead {
        /// Start to fetch `urls`, all but the first, which the install fetches at once itself.
        fn start(
            client: impl FnOnce() -> Option<Client>,
            urls: Vec<Url>,
            budget: FetchBudget,
            deadline: Instant,
            cancel: &CancelToken,
            aborted: &Arc<AtomicBool>,
        ) -> Arc<Self> {
            let one_by_one = urls.first().is_none_or(|url| {
                with_notes(url, |notes| {
                    notes.one_by_one.is_some_and(|until| Instant::now() < until)
                })
            });
            let helpers = PARALLEL_FILES.min(urls.len()).saturating_sub(1);
            let client = if one_by_one || helpers == 0 {
                None
            } else {
                client()
            };
            let ahead = Arc::new(Self {
                progress: Mutex::new(Progress {
                    files: vec![AheadFile::Open; urls.len()],
                    next: 1,
                    turn: 0,
                    busy: 0,
                }),
                urls,
                // A long file waits for its turn, so only the package's time limits it.
                budget: FetchBudget {
                    request_timeout: budget.package_timeout,
                    ..budget
                },
                deadline,
                cancel: cancel.clone(),
                aborted: Arc::clone(aborted),
                changed: Condvar::new(),
                stopped: AtomicBool::new(client.is_none()),
            });
            for client in client.into_iter().cycle().take(helpers) {
                let ahead = Arc::clone(&ahead);
                // Without a thread the install fetches the files itself.
                let _ = std::thread::Builder::new()
                    .name("rustata-pkg-http".to_string())
                    .spawn(move || ahead.fetch_files(&client));
            }
            ahead
        }

        /// Ask for no more files. `false` when that was so before.
        fn stop(&self) -> bool {
            let _progress = lock(&self.progress);
            self.changed.notify_all();
            !self.stopped.swap(true, Ordering::AcqRel)
        }

        /// Stop, and let the requests on their way end: the next one is alone. `false` when the
        /// last one was alone too.
        fn calm_down(&self) -> bool {
            let first = self.stop();
            let progress = lock(&self.progress);
            let crowd = first || progress.busy > 0;
            let _ = self
                .changed
                .wait_timeout_while(progress, CALM_WAIT, |p| p.busy > 0);
            crowd
        }

        fn fetch_files(&self, client: &Client) {
            let mut answered = false;
            loop {
                let at = {
                    let mut progress = lock(&self.progress);
                    let at = progress.next;
                    if at >= self.urls.len()
                        || self.stopped.load(Ordering::Acquire)
                        || self.aborted.load(Ordering::Acquire)
                    {
                        return;
                    }
                    progress.next = at + 1;
                    progress.busy += 1;
                    progress.files[at] = AheadFile::Asked(Instant::now(), answered);
                    at
                };
                let bytes = self.fetch_file(client, at);
                answered = true;
                let mut progress = lock(&self.progress);
                progress.busy -= 1;
                progress.files[at] = bytes.map_or(AheadFile::Failed, AheadFile::Here);
                if matches!(progress.files[at], AheadFile::Failed) {
                    progress.next = self.urls.len();
                }
                self.changed.notify_all();
            }
        }

        fn fetch_file(&self, client: &Client, at: usize) -> Option<Vec<u8>> {
            let url = &self.urls[at];
            let (response, deadline) = open_url(
                client,
                url,
                MAX_MEMBER_BYTES,
                self.budget,
                self.deadline,
                &self.cancel,
                &self.stopped,
            )
            .ok()?;
            let long = response
                .content_length()
                .is_none_or(|len| len > READ_AHEAD_BYTES);
            let mut progress = lock(&self.progress);
            progress.files[at] = AheadFile::Arriving;
            self.changed.notify_all();
            while long && progress.turn != at && !self.stopped.load(Ordering::Acquire) {
                progress = self
                    .changed
                    .wait(progress)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            drop(progress);
            read_body(
                response,
                url,
                MAX_MEMBER_BYTES,
                deadline,
                &self.cancel,
                &self.stopped,
                || {},
            )
            .ok()
        }

        /// File `at`, whose turn it is, when it was asked for ahead. `None`: the install fetches
        /// it itself. An error: it was asked for as long ago as a request may take.
        fn take(&self, at: usize, budget: FetchBudget) -> Result<Option<Vec<u8>>, FetchErr> {
            let start = Instant::now();
            let mut progress = lock(&self.progress);
            progress.turn = at;
            self.changed.notify_all();
            while !self.stopped.load(Ordering::Acquire) {
                if self.aborted.load(Ordering::Acquire) || self.cancel.is_cancelled() {
                    return Err(FetchErr::Cancelled);
                }
                match &mut progress.files[at] {
                    AheadFile::Open => {
                        progress.next = progress.next.max(at + 1);
                        return Ok(None);
                    }
                    AheadFile::Here(bytes) => return Ok(Some(std::mem::take(bytes))),
                    AheadFile::Failed => {
                        drop(progress);
                        self.calm_down();
                        return Ok(None);
                    }
                    AheadFile::Asked(asked, true) if asked.elapsed() >= budget.request_timeout => {
                        return Err(FetchErr::TimedOut(self.urls[at].to_string()));
                    }
                    AheadFile::Asked(_, false) if start.elapsed() >= ANSWER_WAIT => break,
                    AheadFile::Arriving if start.elapsed() >= budget.request_timeout => break,
                    AheadFile::Asked(..) | AheadFile::Arriving => {}
                }
                progress = self
                    .changed
                    .wait_timeout(progress, CANCEL_POLL_INTERVAL)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            drop(progress);
            self.stop();
            Ok(None)
        }
    }

    /// Download, validate, and SHA-256 hash every selected member of a remote package under
    /// bounded per-request and per-package deadlines plus cooperative cancellation. When `pinned`
    /// is true (e.g. a curated pure-source GitHub pin), every member's SHA-256 MUST match its
    /// pinned digest (`r(639)` on mismatch or missing digest).
    pub(super) fn fetch_remote_members(
        base_url: &str,
        package: &MirrorPackage,
        selected: &[MirrorMember],
        pinned: bool,
        allow_loopback: bool,
        cancel: CancelToken,
        budget: FetchBudget,
    ) -> Result<Vec<Staged>, SessionError> {
        let base_parsed = Url::parse(base_url).map_err(|err| {
            fail(
                RC_SYNTAX,
                format!("invalid remote base URL {base_url:?}: {err}"),
            )
        })?;
        let mut plan: Vec<(String, String, Url, Option<String>, bool)> =
            Vec::with_capacity(selected.len());
        for member in selected {
            let rel = package.member_path(member);
            let url = join_url_relative(base_url, &rel, allow_loopback)?;
            plan.push((
                member.file.clone(),
                rel,
                url,
                member.sha256.clone(),
                member.ancillary,
            ));
        }
        let pkg_name = package.name.clone();
        let pkg_deadline = Instant::now() + budget.package_timeout;
        let cancel_bg = cancel.clone();
        run_blocking_cancellable(cancel, pkg_deadline, move |aborted| {
            let client = client_for(User::Install, &base_parsed, allow_loopback, budget)?;
            let urls = plan.iter().map(|(_, _, url, _, _)| url.clone()).collect();
            let helpers = || client_for(User::Helpers, &base_parsed, allow_loopback, budget).ok();
            let ahead = ReadAhead::start(helpers, urls, budget, pkg_deadline, &cancel_bg, &aborted);
            let _stop = StopOnDrop(&ahead);
            let one_by_one = ahead.stopped.load(Ordering::Acquire);
            let mut total_bytes: usize = 0;
            let mut staged = Vec::with_capacity(plan.len());
            for (at, (file, rel, url, expected_sha, ancillary)) in plan.into_iter().enumerate() {
                if aborted.load(Ordering::Acquire) || cancel_bg.is_cancelled() {
                    return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
                }
                let remaining = MAX_PACKAGE_TOTAL_BYTES.saturating_sub(total_bytes);
                let per_file_cap = MAX_MEMBER_BYTES.min(remaining);
                let fetch = || {
                    fetch_url_bytes(
                        &client,
                        &url,
                        per_file_cap,
                        budget,
                        pkg_deadline,
                        &cancel_bg,
                        &aborted,
                    )
                };
                let early = ahead.take(at, budget);
                let bytes = match early {
                    Ok(Some(bytes)) if bytes.len() <= per_file_cap => Ok(bytes),
                    Ok(_) => fetch().or_else(|err| match err {
                        // The other requests may be the reason: once more without them.
                        FetchErr::RemoteFailed(_) | FetchErr::Connect(_) | FetchErr::TooSlow(_)
                            if ahead.calm_down() =>
                        {
                            fetch()
                        }
                        err => Err(err),
                    }),
                    Err(err) => Err(err),
                }
                .map_err(|err| match err {
                    FetchErr::TooLarge { url, .. } => fail(
                        RC_IO,
                        format!(
                            "{pkg_name}: member {rel} from {url} exceeds size limit (max {MAX_MEMBER_BYTES} bytes/file, {MAX_PACKAGE_TOTAL_BYTES} bytes total); nothing was installed"
                        ),
                    ),
                    other => other.into_session_error(&pkg_name, &format!("member {rel}")),
                })?;
                if is_disguised_binary_member(&file, &bytes) {
                    return Err(fail(
                        RC_UNSUPPORTED,
                        format!(
                            "{pkg_name}: downloaded member {rel} contains compiled executable magic or binary/NUL bytes; refusing installation (nothing was installed)"
                        ),
                    ));
                }
                total_bytes = total_bytes.saturating_add(bytes.len());
                if total_bytes > MAX_PACKAGE_TOTAL_BYTES {
                    return Err(fail(
                        RC_IO,
                        format!(
                            "{pkg_name}: total package size exceeds {MAX_PACKAGE_TOTAL_BYTES} bytes; nothing was installed"
                        ),
                    ));
                }
                let sha256 = source_sha256_hex(&bytes);
                match expected_sha.as_deref() {
                    Some(expected) if !expected.eq_ignore_ascii_case(&sha256) => {
                        return Err(fail(
                            RC_CHECKSUM,
                            format!(
                                "{pkg_name}: SHA-256 mismatch for {rel} (pinned {expected}, found {sha256}); nothing was installed"
                            ),
                        ));
                    }
                    None if pinned => {
                        return Err(fail(
                            RC_CHECKSUM,
                            format!(
                                "{pkg_name}: no pinned SHA-256 for {rel}; refusing to install unverified bytes (nothing was installed)"
                            ),
                        ));
                    }
                    _ => {}
                }
                staged.push(Staged {
                    file,
                    sha256,
                    bytes,
                    ancillary,
                });
            }
            if !one_by_one && ahead.stopped.load(Ordering::Acquire) {
                // It only went well one by one.
                with_notes(&base_parsed, |notes| {
                    notes.one_by_one = Some(Instant::now() + ONE_BY_ONE);
                });
            }
            Ok(staged)
        })
    }

    /// Ends the threads of a [`ReadAhead`] with the install that uses it.
    struct StopOnDrop<'a>(&'a ReadAhead);

    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.stop();
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn notes_about_many_hosts_do_not_pile_up() {
            let mut hosts = Vec::new();
            for i in 0..3 * MAX_HOSTS {
                notes_of(&mut hosts, format!("https://{i}.example")).one_by_one =
                    Some(Instant::now());
                assert!(hosts.len() <= MAX_HOSTS);
            }
            let last = format!("https://{}.example", 3 * MAX_HOSTS - 1);
            assert!(notes_of(&mut hosts, last).one_by_one.is_some());
        }

        /// The connections of a package share one lookup, and a new one is made later.
        #[test]
        fn addresses_are_looked_up_once_for_connections_opened_together() {
            let last = Mutex::new(None);
            let look_ups = std::cell::Cell::new(0);
            let look_up = |_: &str| {
                look_ups.set(look_ups.get() + 1);
                Ok(vec![SocketAddr::from(([192, 0, 2, 1], 0))])
            };
            for _ in 0..6 {
                assert_eq!(addresses_of(&last, "a.example", look_up).unwrap().len(), 1);
            }
            assert_eq!(look_ups.get(), 1);
            addresses_of(&last, "b.example", look_up).unwrap();
            assert_eq!(look_ups.get(), 2);
            if let Some(entry) = lock(&last).as_mut() {
                entry.1 = Instant::now().checked_sub(KEEP_ALIVE).unwrap();
            }
            addresses_of(&last, "b.example", look_up).unwrap();
            assert_eq!(look_ups.get(), 3);
            assert!(
                addresses_of(&last, "c.example", |_| Err(
                    std::io::ErrorKind::NotFound.into()
                ))
                .is_err()
            );
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod remote_http {
    use super::{MirrorMember, MirrorPackage, RC_NET_HOST_NOT_FOUND, Staged, fail};
    use crate::session::{CancelToken, SessionError};

    #[derive(Debug, Clone, Copy)]
    pub(super) struct FetchBudget;

    pub(super) const DEFAULT_FETCH_BUDGET: FetchBudget = FetchBudget;

    fn wasm_denied() -> SessionError {
        fail(
            RC_NET_HOST_NOT_FOUND,
            "network policy violation: live network package installs are unavailable on wasm32",
        )
    }

    pub(super) fn normalize_remote_base_url(
        _raw: &str,
        _allow_loopback: bool,
    ) -> Result<String, SessionError> {
        Err(wasm_denied())
    }

    pub(super) fn fetch_data_file(
        _address: &str,
        _allow_loopback: bool,
        _cancel: CancelToken,
    ) -> Result<Vec<u8>, SessionError> {
        Err(wasm_denied())
    }

    pub(super) fn fetch_remote_pkg_file(
        _verb: &str,
        _base_url: &str,
        _name: &str,
        _pkg_filename: &str,
        _allow_loopback: bool,
        _cancel: CancelToken,
        _budget: FetchBudget,
    ) -> Result<Vec<u8>, SessionError> {
        Err(wasm_denied())
    }

    pub(super) fn fetch_ssc_pkg_file(
        _verb: &str,
        _override_base: Option<String>,
        _name: &str,
        _allow_loopback: bool,
        _cancel: CancelToken,
        _budget: FetchBudget,
    ) -> Result<(String, String, Vec<u8>, bool), SessionError> {
        Err(wasm_denied())
    }

    pub(super) fn fetch_remote_members(
        _base_url: &str,
        _package: &MirrorPackage,
        _selected: &[MirrorMember],
        _pinned: bool,
        _allow_loopback: bool,
        _cancel: CancelToken,
        _budget: FetchBudget,
    ) -> Result<Vec<Staged>, SessionError> {
        Err(wasm_denied())
    }
}

fn manifest_package_source(package: &MirrorPackage, dir: PathBuf) -> ResolvedSource {
    if package.kind == PackageKind::NativeCompanion {
        ResolvedSource::NativeCompanion
    } else {
        ResolvedSource::LocalDir(dir)
    }
}

/// Resolve `name` for `ssc install` / `ssc describe` with deterministic precedence:
/// (1) configured local `RUSTATA_PKG_MIRROR` (strictly offline),
/// (2) built-in native companion packages,
/// (3) live HTTPS/RePEc SSC fetch (subject to `NetworkPolicy`).
fn resolve_ssc(session: &StataSession, verb: &str, name: &str) -> Result<Resolved, SessionError> {
    let mirror = configured_mirror_root(session)?;
    if let Some(root) = mirror {
        if let Some(manifest) = load_dir_manifest(&root)?
            && let Some(package) = manifest.package(name)
        {
            return Ok(Resolved {
                source: manifest_package_source(package, root),
                package: package.clone(),
                origin: "rustata-mirror:ssc (manifest.json)".to_string(),
                pinned: true,
                fallback_note: None,
                skipped_ssc_mata_binaries: Vec::new(),
                requires_mata_library: false,
            });
        }
        if let Some(package) = builtin_manifest().package(name) {
            let (source, origin) = if package.kind == PackageKind::NativeCompanion {
                (
                    ResolvedSource::NativeCompanion,
                    "rustata-mirror:ssc (native companion)",
                )
            } else {
                (
                    ResolvedSource::LocalDir(root),
                    "rustata-mirror:ssc (built-in pins)",
                )
            };
            return Ok(Resolved {
                package: package.clone(),
                source,
                origin: origin.to_string(),
                pinned: true,
                fallback_note: None,
                skipped_ssc_mata_binaries: Vec::new(),
                requires_mata_library: false,
            });
        }
        return Err(fail(
            RC_NOT_FOUND,
            format!(
                "{verb}: package {name} not found in the pinned local mirror {} or the built-in catalog",
                root.display()
            ),
        ));
    }

    // Precedence 2: built-in native companions resolve offline without hitting the network.
    if let Some(package) = builtin_manifest().package(name)
        && package.kind == PackageKind::NativeCompanion
    {
        return Ok(Resolved {
            package: package.clone(),
            source: ResolvedSource::NativeCompanion,
            origin: "rustata-mirror:ssc (native companion)".to_string(),
            pinned: true,
            fallback_note: None,
            skipped_ssc_mata_binaries: Vec::new(),
            requires_mata_library: false,
        });
    }

    // Precedence 3: live SSC fetch over HTTPS (with handshake-only BC SSC HTTP fallback and
    // verified pure-source GitHub fallback when SSC ships compiled `.mlib` binaries).
    session.check_network_allowed()?;
    let override_base = configured_ssc_base_url(session);
    let github_raw_override = configured_github_raw_base_url(session);
    // Loopback is allowed only in unrestricted sessions when explicitly opted in via the
    // operator-controlled env overrides.
    let allow_loopback = !is_confined_session(session)
        && (override_base.is_some() || allow_loopback_for_net(session));
    let allow_github_loopback = !is_confined_session(session)
        && (github_raw_override.is_some() || allow_loopback_for_net(session));
    resolve_live_ssc(
        verb,
        override_base,
        github_raw_override,
        name,
        allow_loopback,
        allow_github_loopback,
        true,
        session.cancel_token().clone(),
    )
}

/// Build a SHA-256-pinned remote resolution pointing at an immutable GitHub commit in
/// [`GITHUB_PURE_SOURCE_PINS`].
fn resolve_github_pure_source_fallback(
    pin: &GithubPureSourcePin,
    github_raw_override: Option<&str>,
    allow_github_loopback: bool,
    skipped_ssc_mata_binaries: Vec<String>,
) -> Result<Resolved, SessionError> {
    let mut package = builtin_manifest()
        .package(pin.package)
        .ok_or_else(|| {
            fail(
                RC_FORMAT,
                format!("built-in catalog missing pinned package {}", pin.package),
            )
        })?
        .clone();
    for member in &mut package.members {
        member.path = Some(member.file.clone());
    }
    let requires_mata_library = package
        .members
        .iter()
        .any(|m| !m.ancillary && is_mata_source_member(&m.file));
    let raw_root = github_raw_override.unwrap_or(DEFAULT_GITHUB_RAW_BASE_URL);
    let root = remote_http::normalize_remote_base_url(raw_root, allow_github_loopback)?;
    let subdir = pin.subdir.trim_matches('/');
    let raw_base = if subdir.is_empty() {
        format!("{root}{}/{}/", pin.repo, pin.full_sha)
    } else {
        format!("{root}{}/{}/{subdir}/", pin.repo, pin.full_sha)
    };
    let base_url = remote_http::normalize_remote_base_url(&raw_base, allow_github_loopback)?;
    let short_sha = &pin.full_sha[..pin.full_sha.len().min(12)];
    let origin = format!("github:{}@{short_sha}", pin.repo);
    let fallback_note = Some(format!(
        "note: {} on SSC ships compiled .mlib binaries; using verified pure-source GitHub pin ({origin}).",
        pin.package
    ));
    Ok(Resolved {
        package,
        source: ResolvedSource::Remote {
            base_url,
            allow_loopback: allow_github_loopback,
        },
        origin,
        pinned: true,
        fallback_note,
        skipped_ssc_mata_binaries,
        requires_mata_library,
    })
}

/// Resolve `name` directly against live SSC (bypassing local mirror and native companions).
///
/// When `allow_github_fallback` is true and SSC ships compiled `.mlib`/`.mo` binaries without
/// bundled `.mata` sources and `name` has an immutable pure-source pin in
/// [`GITHUB_PURE_SOURCE_PINS`], transparently resolves to that SHA-256-verified GitHub
/// pure-source pin (only when live default SSC is active or an explicit `github_raw_override` is
/// configured, so isolated SSC mirror overrides never phone out).
#[allow(clippy::too_many_arguments)]
fn resolve_live_ssc(
    verb: &str,
    override_base: Option<String>,
    github_raw_override: Option<String>,
    name: &str,
    allow_loopback: bool,
    allow_github_loopback: bool,
    allow_github_fallback: bool,
    cancel: CancelToken,
) -> Result<Resolved, SessionError> {
    let ssc_overridden = override_base.is_some();
    let (ssc_base, origin, pkg_bytes, used_fallback) = remote_http::fetch_ssc_pkg_file(
        verb,
        override_base,
        name,
        allow_loopback,
        cancel,
        remote_http::DEFAULT_FETCH_BUDGET,
    )?;
    let pkg = parse_pkg_file(&String::from_utf8_lossy(&pkg_bytes));
    let letter = letter_dir(name);
    let package = pkg.to_package_with_mode(name, &origin, Some(&letter))?;
    let disposition = package.classify_binaries();
    let github_fallback_binaries: Option<Vec<String>> = match &disposition {
        BinaryDisposition::Refused {
            binaries,
            has_hard_native: false,
        } => Some(binaries.clone()),
        BinaryDisposition::MataSourceOnlyFallback {
            skipped_mata_binaries,
        } if !package.has_dot_mata_member() => Some(skipped_mata_binaries.clone()),
        BinaryDisposition::PureSource
        | BinaryDisposition::MataSourceOnlyFallback { .. }
        | BinaryDisposition::Refused {
            has_hard_native: true,
            ..
        } => None,
    };
    if allow_github_fallback
        && let Some(skipped_ssc_mata_binaries) = github_fallback_binaries
        && (!ssc_overridden || github_raw_override.is_some())
        && let Some(pin) = github_pure_source_pin(name)
    {
        return resolve_github_pure_source_fallback(
            pin,
            github_raw_override.as_deref(),
            allow_github_loopback,
            skipped_ssc_mata_binaries,
        );
    }
    let fallback_note = used_fallback.then(|| {
        format!(
            "note: {DEFAULT_SSC_BASE_URL} refused TLS handshake; using {SSC_FALLBACK_HTTP_BASE_URL}/{letter}/"
        )
    });
    Ok(Resolved {
        package,
        source: ResolvedSource::Remote {
            base_url: ssc_base,
            allow_loopback,
        },
        origin,
        pinned: false,
        fallback_note,
        skipped_ssc_mata_binaries: Vec::new(),
        requires_mata_library: false,
    })
}

/// Whether `from` names a remote URL.
fn is_remote(from: &str) -> bool {
    let lower = from.trim().to_ascii_lowercase();
    lower.contains("://")
        || ["http:", "https:", "ftp:", "www."]
            .iter()
            .any(|p| lower.starts_with(p))
}

/// Resolve `name` for `net install` / `net describe` from `from` (or `net from`, or SSC/mirror).
///
/// Precedence:
/// 1. Explicit or remembered local directory `from(<dir>)` resolves strictly against that directory.
/// 2. Explicit or remembered remote URL `from(https://...)` checks `RUSTATA_PKG_MIRROR` first when
///    configured (keeping offline mirror setups 100% deterministic with zero network traffic), then
///    fetches `<name>.pkg` live over HTTPS.
/// 3. Without `from`, delegates to [`resolve_ssc`] (local mirror -> native companion -> live SSC).
fn resolve_net(
    session: &StataSession,
    verb: &str,
    name: &str,
    from: Option<String>,
) -> Result<Resolved, SessionError> {
    let from = from.or_else(|| session.global_macro(NET_FROM_GLOBAL).map(str::to_string));
    let Some(raw) = from else {
        return resolve_ssc(session, verb, name);
    };
    if is_remote(&raw) {
        // Precedence 1: local `RUSTATA_PKG_MIRROR` override keeps resolution 100% offline.
        if configured_mirror_root(session)?.is_some() {
            return resolve_ssc(session, verb, name);
        }
        // Precedence 2: built-in native companions resolve offline without hitting the network.
        if let Some(package) = builtin_manifest().package(name)
            && package.kind == PackageKind::NativeCompanion
        {
            return Ok(Resolved {
                package: package.clone(),
                source: ResolvedSource::NativeCompanion,
                origin: "rustata-mirror:ssc (native companion)".to_string(),
                pinned: true,
                fallback_note: None,
                skipped_ssc_mata_binaries: Vec::new(),
                requires_mata_library: false,
            });
        }
        // Precedence 3: live HTTPS fetch from the explicit/remembered remote URL.
        session.check_network_allowed()?;
        let allow_loopback = allow_loopback_for_net(session);
        let base_url = remote_http::normalize_remote_base_url(&raw, allow_loopback)?;
        let pkg_filename = format!("{name}.pkg");
        let pkg_bytes = remote_http::fetch_remote_pkg_file(
            verb,
            &base_url,
            name,
            &pkg_filename,
            allow_loopback,
            session.cancel_token().clone(),
            remote_http::DEFAULT_FETCH_BUDGET,
        )?;
        let pkg = parse_pkg_file(&String::from_utf8_lossy(&pkg_bytes));
        let package = pkg.to_package(name, &base_url)?;
        return Ok(Resolved {
            package,
            source: ResolvedSource::Remote {
                base_url: base_url.clone(),
                allow_loopback,
            },
            origin: base_url,
            pinned: false,
            fallback_note: None,
            skipped_ssc_mata_binaries: Vec::new(),
            requires_mata_library: false,
        });
    }
    let dir = session.authorize_path(&session.lexical_path(&raw), PathAccess::Dir)?;
    if !dir.is_dir() {
        return Err(fail(
            RC_NOT_FOUND,
            format!("{verb}: directory {raw} not found"),
        ));
    }
    let origin = session.lexical_path(&raw).display().to_string();
    if let Some(manifest) = load_dir_manifest(&dir)?
        && let Some(package) = manifest.package(name)
    {
        return Ok(Resolved {
            source: manifest_package_source(package, dir),
            package: package.clone(),
            origin,
            pinned: true,
            fallback_note: None,
            skipped_ssc_mata_binaries: Vec::new(),
            requires_mata_library: false,
        });
    }
    let pkg_name = format!("{name}.pkg");
    match safe_open::read_beneath_checked(&dir, Path::new(&pkg_name), &clean_room_source_check) {
        Ok(bytes) => {
            let pkg = parse_pkg_file(&String::from_utf8_lossy(&bytes));
            return Ok(Resolved {
                package: pkg.to_package(name, &origin)?,
                source: ResolvedSource::LocalDir(dir),
                origin,
                pinned: false,
                fallback_note: None,
                skipped_ssc_mata_binaries: Vec::new(),
                requires_mata_library: false,
            });
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(fail(
                RC_IO,
                format!("{verb}: {raw}/{pkg_name} could not be read: {err}"),
            ));
        }
    }
    if let Some(package) = builtin_manifest().package(name) {
        return Ok(Resolved {
            source: manifest_package_source(package, dir),
            package: package.clone(),
            origin,
            pinned: true,
            fallback_note: None,
            skipped_ssc_mata_binaries: Vec::new(),
            requires_mata_library: false,
        });
    }
    Err(fail(
        RC_NOT_FOUND,
        format!(
            "{verb}: package {name} not found in {raw} (no {MANIFEST_FILE} entry, no {pkg_name}, no built-in pin)"
        ),
    ))
}

// =============================================================================================
// Install / uninstall
// =============================================================================================

/// `install` options.
#[derive(Debug, Clone, Copy, Default)]
struct InstallOptions {
    replace: bool,
    all: bool,
    /// When true (used by Crater's shared `stata-se` + `rustata-cli` cache staging), refuse
    /// packages with any `.mlib`/`.mo` member instead of substituting `.rustata-mlib`.
    strict_no_binary_skip: bool,
}

/// A verified member ready to be written.
struct Staged {
    file: String,
    sha256: String,
    bytes: Vec<u8>,
    ancillary: bool,
}

/// One file write of an install.
struct Planned {
    staged: Staged,
    /// Directory the file goes into (created if missing).
    dir: PathBuf,
    /// Final path.
    path: PathBuf,
    /// Ledger-relative name (`<letter>/<file>`); empty for ancillary files.
    ledger_rel: String,
    /// Existing bytes (when replacing): restored on rollback.
    previous: Option<Vec<u8>>,
    /// The existing file already has exactly these bytes.
    up_to_date: bool,
}

/// The install directory: the `net set ado` target, else `PLUS` (authorized for writing).
fn install_target_dir(session: &StataSession) -> Result<PathBuf, SessionError> {
    let sysdirs = session.ado_sysdirs();
    let setting = session
        .global_macro(NET_ADO_GLOBAL)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("PLUS")
        .to_string();
    let raw = match setting.to_ascii_uppercase().as_str() {
        "PLUS" => sysdirs.plus.clone(),
        "PERSONAL" => sysdirs.personal.clone(),
        "OLDPLACE" => sysdirs.oldplace.clone(),
        _ => Some(session.lexical_path(&setting)),
    };
    let raw = raw.ok_or_else(|| {
        fail(
            RC_IO,
            format!(
                "the {setting} install directory is not set (no HOME and no sysdir set {setting})"
            ),
        )
    })?;
    authorize_package_root(session, &raw)
}

/// Where the install directory `target`, which need not exist yet, really is: links and `..` are
/// resolved as the system will when it is created. An alias and the directory it names get the
/// same lock this way, and a link does not hide what it leads into.
fn real_install_root(target: &Path) -> Result<PathBuf, SessionError> {
    std::path::absolute(target)
        .map_err(|err| err.to_string())
        .and_then(|path| canonical_form(&path))
        .map_err(|reason| fail(RC_IO, format!("cannot use {}: {reason}", target.display())))
}

/// Authorise `raw` as the directory whose ledger and files a package command uses. Every such
/// command passes here before it locks, reads or changes anything: a StataCorp installation is
/// never one, even inside the workspace.
fn authorize_package_root(session: &StataSession, raw: &Path) -> Result<PathBuf, SessionError> {
    let target = session.authorize_package_path(raw, PathAccess::Dir)?;
    let real = match session.memory_fs() {
        Some(_) => target.clone(),
        None => real_install_root(&target)?,
    };
    if is_stata_installation_dir(&real) {
        return Err(fail(
            RC_IO,
            format!(
                "clean-room: refusing to use {}, inside a StataCorp installation",
                target.display()
            ),
        ));
    }
    Ok(target)
}

/// Read and verify every selected member of `resolved` (from companion generator, local mirror,
/// or remote HTTPS/SSC).
fn stage_all_members(
    resolved: &Resolved,
    selected: &[MirrorMember],
    cancel: &CancelToken,
) -> Result<Vec<Staged>, SessionError> {
    if cancel.is_cancelled() {
        return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
    }
    let package = &resolved.package;
    // Defense-in-depth clean-room guard: refuse any opaque binary or reserved source-library
    // filename OR source path before any network request or filesystem read can occur.
    for member in selected {
        let rel = package.member_path(member);
        if is_opaque_binary(&member.file)
            || is_opaque_binary(&rel)
            || is_reserved_source_library_file(&member.file)
            || is_reserved_source_library_file(&rel)
        {
            return Err(fail(
                RC_UNSUPPORTED,
                format!(
                    "{}: refusing to stage forbidden binary or reserved member ({} -> {rel}); nothing was installed",
                    package.name, member.file
                ),
            ));
        }
    }
    match &resolved.source {
        ResolvedSource::Remote {
            base_url,
            allow_loopback,
        } => remote_http::fetch_remote_members(
            base_url,
            package,
            selected,
            resolved.pinned,
            *allow_loopback,
            cancel.clone(),
            remote_http::DEFAULT_FETCH_BUDGET,
        ),
        ResolvedSource::NativeCompanion => selected
            .iter()
            .map(|member| {
                let command = member.file.strip_suffix(".ado").unwrap_or(&member.file);
                let bytes = companion_header_source(command, &package.version).into_bytes();
                let sha256 = source_sha256_hex(&bytes);
                if let Some(expected) = &member.sha256
                    && !expected.eq_ignore_ascii_case(&sha256)
                {
                    return Err(fail(
                        RC_CHECKSUM,
                        format!(
                            "{}: SHA-256 mismatch for {} (pinned {expected}, found {sha256}); nothing was installed",
                            package.name, member.file
                        ),
                    ));
                }
                Ok(Staged {
                    file: member.file.clone(),
                    sha256,
                    bytes,
                    ancillary: member.ancillary,
                })
            })
            .collect(),
        ResolvedSource::LocalDir(root) => selected
            .iter()
            .map(|member| {
                let rel = package.member_path(member);
                let bytes = safe_open::read_beneath_checked(
                    root,
                    Path::new(&rel),
                    &clean_room_source_check,
                )
                .map_err(|err| {
                    if err.kind() == std::io::ErrorKind::NotFound {
                        fail(
                            RC_NOT_FOUND,
                            format!(
                                "{}: member {rel} not found in {}; nothing was installed",
                                package.name,
                                root.display()
                            ),
                        )
                    } else {
                        fail(
                            RC_IO,
                            format!(
                                "{}: member {rel} could not be read from {}: {err}; nothing was installed",
                                package.name,
                                root.display()
                            ),
                        )
                    }
                })?;
                if is_disguised_binary_member(&member.file, &bytes) {
                    return Err(fail(
                        RC_UNSUPPORTED,
                        format!(
                            "{}: member {rel} contains compiled executable magic or binary/NUL bytes; refusing installation (nothing was installed)",
                            package.name
                        ),
                    ));
                }
                let sha256 = source_sha256_hex(&bytes);
                match &member.sha256 {
                    Some(expected) if !expected.eq_ignore_ascii_case(&sha256) => {
                        return Err(fail(
                            RC_CHECKSUM,
                            format!(
                                "{}: SHA-256 mismatch for {rel} (pinned {expected}, found {sha256}); nothing was installed",
                                package.name
                            ),
                        ));
                    }
                    None if resolved.pinned => {
                        return Err(fail(
                            RC_CHECKSUM,
                            format!(
                                "{}: no pinned SHA-256 for {rel}; refusing to install unverified bytes (nothing was installed)",
                                package.name
                            ),
                        ));
                    }
                    _ => {}
                }
                Ok(Staged {
                    file: member.file.clone(),
                    sha256,
                    bytes,
                    ancillary: member.ancillary,
                })
            })
            .collect(),
    }
}

/// Refuse a path that exists as something other than a regular file or real directory.
fn existing_kind(path: &Path) -> Result<Option<fs::FileType>, SessionError> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            let file_type = meta.file_type();
            if file_type.is_symlink() {
                return Err(fail(
                    RC_IO,
                    format!(
                        "refusing {}: it is a symbolic link (nothing was changed)",
                        path.display()
                    ),
                ));
            }
            Ok(Some(file_type))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(fail(
            RC_IO,
            format!("{} could not be inspected: {err}", path.display()),
        )),
    }
}

/// Plan where each staged member goes and compare against existing files.
fn plan_install(
    session: &StataSession,
    target: &Path,
    staged: Vec<Staged>,
) -> Result<Vec<Planned>, SessionError> {
    let dirs = CommitDirs::new(session);
    let mut planned = Vec::new();
    for staged in staged {
        let (dir, path, ledger_rel) = if staged.ancillary {
            let path = session.resolve_write_path(&staged.file)?;
            let dir = path.parent().map_or_else(
                || session.working_directory().to_path_buf(),
                Path::to_path_buf,
            );
            (dir, path, String::new())
        } else {
            let letter = letter_dir(&staged.file);
            // Nothing below the authorised `target` may be a symbolic link, so these paths are
            // not resolved: the checks below and the walk in `CommitDirs` see a link and refuse it.
            let dir = target.join(&letter);
            let path = dir.join(&staged.file);
            (dir, path, format!("{letter}/{}", staged.file))
        };
        if let Some(kind) = existing_kind(&dir)?
            && !kind.is_dir()
        {
            return Err(fail(
                RC_IO,
                format!(
                    "{} is not a directory (nothing was installed)",
                    dir.display()
                ),
            ));
        }
        let (previous, up_to_date) = match existing_kind(&path)? {
            None => (None, false),
            Some(kind) if kind.is_file() => {
                let bytes = dirs.read(&path).map_err(|err| {
                    fail(
                        RC_IO,
                        format!("{} could not be read: {err}", path.display()),
                    )
                })?;
                let same = bytes == staged.bytes;
                (Some(bytes), same)
            }
            Some(_) => {
                return Err(fail(
                    RC_IO,
                    format!(
                        "{} is not a regular file (nothing was installed)",
                        path.display()
                    ),
                ));
            }
        };
        planned.push(Planned {
            staged,
            dir,
            path,
            ledger_rel,
            previous,
            up_to_date,
        });
    }
    Ok(planned)
}

fn temp_sibling(path: &Path) -> PathBuf {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!(".{name}.rustata-install-{pid}-{seq}.tmp"))
}

/// The directories one install changes, each authorised and opened once
/// ([`WorkspaceRootPolicy::open_package_dir`]) and held: every file is read, created, renamed and
/// removed relative to its directory's descriptor, so neither a directory swapped for a symbolic
/// link halfway through nor a link in a file's place can redirect the transaction.
struct CommitDirs<'a> {
    session: &'a StataSession,
    open: RefCell<BTreeMap<PathBuf, ConfinedDir>>,
}

impl<'a> CommitDirs<'a> {
    fn new(session: &'a StataSession) -> Self {
        Self {
            session,
            open: RefCell::default(),
        }
    }

    /// Run `op` on the open directory of `path` and the file name in it.
    fn at<T>(
        &self,
        path: &Path,
        op: impl FnOnce(&ConfinedDir, &OsStr) -> std::io::Result<T>,
    ) -> std::io::Result<T> {
        let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
            return Err(std::io::ErrorKind::InvalidInput.into());
        };
        let mut open = self.open.borrow_mut();
        let dir = match open.entry(parent.to_path_buf()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let policy = self.session.workspace_policy();
                match policy.open_package_dir(parent, false) {
                    Ok(dir) => entry.insert(dir),
                    Err(ConfinedOpenError::Io { error, .. }) => return Err(error),
                    Err(denied) => return Err(std::io::Error::other(denied)),
                }
            }
        };
        op(dir, name)
    }

    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        self.at(path, |dir, name| {
            let mut bytes = Vec::new();
            dir.open_read(name)?.read_to_end(&mut bytes)?;
            Ok(bytes)
        })
    }

    fn write_new_file(&self, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
        self.at(path, |dir, name| {
            match dir.remove_file(name) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
            let mut file = dir.create_new(name)?;
            file.write_all(bytes)?;
            file.sync_all()
        })
    }

    /// Rename `from` to its sibling `to`.
    fn rename(&self, from: &Path, to: &Path) -> std::io::Result<()> {
        match to.file_name() {
            Some(to_name) if to.parent() == from.parent() => {
                self.at(from, |dir, name| dir.rename(name, to_name))
            }
            _ => Err(std::io::ErrorKind::InvalidInput.into()),
        }
    }

    fn remove_file(&self, path: &Path) -> std::io::Result<()> {
        self.at(path, ConfinedDir::remove_file)
    }
}

/// Create `dir` (and missing parents) refusing symbolic links.
fn ensure_dir(session: &StataSession, dir: &Path) -> Result<(), SessionError> {
    match existing_kind(dir)? {
        Some(kind) if !kind.is_dir() => {
            Err(fail(RC_IO, format!("{} is not a directory", dir.display())))
        }
        _ => ensure_root_dir(session, dir),
    }
}

/// Create the install root `dir` if missing. Like the ado-path walk, which opens a sysdir as a
/// trusted base, the root itself may be a symbolic link to a directory (a common `~/ado`
/// setup; a confined session has already canonicalized it); the letter subdirectories below it
/// may not (see [`ensure_dir`]).
fn ensure_root_dir(session: &StataSession, dir: &Path) -> Result<(), SessionError> {
    session
        .workspace_policy()
        .open_package_dir(dir, true)
        .map(drop)
        .map_err(|err| fail(RC_IO, format!("could not create {}: {err}", dir.display())))
}

fn backup_sibling(path: &Path) -> PathBuf {
    static BAK_SEQ: AtomicU64 = AtomicU64::new(0);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let pid = std::process::id();
    let seq = BAK_SEQ.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!(".{name}.rustata-bak-{pid}-{seq}.tmp"))
}

/// Cross-process exclusive advisory lock for one install target directory, derived from the
/// canonical destination path (so real directories and symlink aliases serialize together), placed
/// as a hidden sibling next to the canonical target (or inside it if the parent lies outside
/// workspace confinement or is not writable), and acquired with cooperative cancellation polling.
#[cfg(not(target_arch = "wasm32"))]
struct InstallRootLock {
    _file: fs::File,
}

#[cfg(not(target_arch = "wasm32"))]
fn acquire_install_lock(
    session: &StataSession,
    target: &Path,
) -> Result<InstallRootLock, SessionError> {
    let cancel = session.cancel_token().clone();
    if cancel.is_cancelled() {
        return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
    }
    let canon_target = real_install_root(target)?;
    let policy = session.workspace_policy();
    let lock_error = |path: &Path, err: &dyn std::fmt::Display| {
        fail(
            RC_IO,
            format!(
                "could not open package install lock {}: {err}",
                path.display()
            ),
        )
    };
    let mut lock_path = canon_target.join(".rustata-pkg.lock");
    let mut sibling_lock = None;
    if let (Some(parent), Some(name)) = (canon_target.parent(), canon_target.file_name()) {
        let sibling = format!(".{}.rustata-pkg.lock", name.to_string_lossy());
        match policy.open_package_lock(&canon_target, OsStr::new(&sibling)) {
            Ok(Some(file)) => {
                lock_path = parent.join(sibling);
                sibling_lock = Some(file);
            }
            // Inside the target when a confined session may not use the parent, or, for every
            // session alike, when the system does not let the user write there.
            Ok(None) => {}
            Err(err) if err.io_kind() == Some(std::io::ErrorKind::PermissionDenied) => {}
            Err(err) => return Err(lock_error(&parent.join(sibling), &err)),
        }
    }
    let file = match sibling_lock {
        Some(file) => file,
        None => {
            ensure_root_dir(session, &canon_target)?;
            CommitDirs::new(session)
                .at(&lock_path, ConfinedDir::open_lock)
                .map_err(|err| lock_error(&lock_path, &err))?
        }
    };
    loop {
        if cancel.is_cancelled() {
            return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
        }
        match file.try_lock() {
            Ok(()) => break,
            Err(fs::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(fs::TryLockError::Error(err)) => {
                return Err(fail(
                    RC_IO,
                    format!(
                        "could not acquire package install lock {}: {err}",
                        lock_path.display()
                    ),
                ));
            }
        }
    }
    Ok(InstallRootLock { _file: file })
}

#[cfg(target_arch = "wasm32")]
struct InstallRootLock;

#[cfg(target_arch = "wasm32")]
fn acquire_install_lock(
    _session: &StataSession,
    _target: &Path,
) -> Result<InstallRootLock, SessionError> {
    Ok(InstallRootLock)
}

/// Write every planned file, remove obsolete (`stale_paths`) files from a replaced version, and
/// update the ledger transactionally:
///
/// 1. Stage all new files and the new ledger to unique temporary siblings.
/// 2. Move every replaced target file AND every stale file aside to unique backup siblings via
///    `rename_fn` (so stale removal is part of the same transaction).
/// 3. Rename every new file and then the ledger into place via `rename_fn`.
/// 4. On ANY failure in steps 2–3, remove newly placed files and rename every backup back to its
///    original path; if ANY rollback operation fails, report every recovery error explicitly
///    instead of claiming clean rollback.
/// 5. Only after the ledger rename succeeds, delete the backup siblings.
fn commit_install_with_ops<FRen>(
    dirs: &CommitDirs<'_>,
    planned: &[Planned],
    stale_paths: &[PathBuf],
    ledger_path: &Path,
    ledger_text: &str,
    mut rename_fn: FRen,
) -> Result<(), SessionError>
where
    FRen: FnMut(&Path, &Path) -> std::io::Result<()>,
{
    let mut writes: Vec<(PathBuf, PathBuf, bool)> = Vec::new();
    for item in planned.iter().filter(|p| !p.up_to_date) {
        ensure_dir(dirs.session, &item.dir)?;
        writes.push((
            temp_sibling(&item.path),
            item.path.clone(),
            item.previous.is_some(),
        ));
    }
    let ledger_tmp = temp_sibling(ledger_path);
    let cleanup = |temps: &[PathBuf]| {
        for tmp in temps {
            let _ = dirs.remove_file(tmp);
        }
    };
    let mut temps = Vec::new();
    let to_write = planned.iter().filter(|p| !p.up_to_date);
    for ((tmp, _, _), item) in writes.iter().zip(to_write) {
        if let Err(err) = dirs.write_new_file(tmp, &item.staged.bytes) {
            cleanup(&temps);
            let _ = dirs.remove_file(tmp);
            return Err(fail(
                RC_IO,
                format!(
                    "could not write {}: {err} (nothing was installed)",
                    item.path.display()
                ),
            ));
        }
        temps.push(tmp.clone());
    }
    if let Err(err) = dirs.write_new_file(&ledger_tmp, ledger_text.as_bytes()) {
        cleanup(&temps);
        let _ = dirs.remove_file(&ledger_tmp);
        return Err(fail(
            RC_IO,
            format!(
                "could not write {}: {err} (nothing was installed)",
                ledger_path.display()
            ),
        ));
    }

    let rollback = |placed_new: &[PathBuf],
                    backups: &[(PathBuf, PathBuf)],
                    temps: &[PathBuf],
                    ledger_tmp: &Path|
     -> Vec<String> {
        let mut errors = Vec::new();
        for path in placed_new.iter().rev() {
            if let Err(err) = dirs.remove_file(path)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                errors.push(format!("remove {}: {err}", path.display()));
            }
        }
        for (bak, orig) in backups.iter().rev() {
            if let Err(err) = dirs.rename(bak, orig) {
                errors.push(format!(
                    "restore {} from {}: {err}",
                    orig.display(),
                    bak.display()
                ));
            }
        }
        for tmp in temps {
            let _ = dirs.remove_file(tmp);
        }
        let _ = dirs.remove_file(ledger_tmp);
        errors
    };

    let format_failure = |action: String, rollback_errors: Vec<String>| -> SessionError {
        if rollback_errors.is_empty() {
            fail(RC_IO, format!("{action} (installation rolled back)"))
        } else {
            fail(
                RC_IO,
                format!(
                    "{action} (INCOMPLETE ROLLBACK; manual cleanup required: {})",
                    rollback_errors.join("; ")
                ),
            )
        }
    };

    // Phase A: move existing files being replaced and stale files being removed aside to backups.
    let mut backups: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (_, path, has_prev) in &writes {
        if *has_prev {
            let bak = backup_sibling(path);
            if let Err(err) = rename_fn(path, &bak) {
                let rb = rollback(&[], &backups, &temps, &ledger_tmp);
                return Err(format_failure(
                    format!("could not back up {}: {err}", path.display()),
                    rb,
                ));
            }
            backups.push((bak, path.clone()));
        }
    }
    for stale in stale_paths {
        let bak = backup_sibling(stale);
        if let Err(err) = rename_fn(stale, &bak) {
            let rb = rollback(&[], &backups, &temps, &ledger_tmp);
            return Err(format_failure(
                format!("could not remove obsolete file {}: {err}", stale.display()),
                rb,
            ));
        }
        backups.push((bak, stale.clone()));
    }

    // Phase B: rename new member files and updated ledger into place.
    let mut placed_new: Vec<PathBuf> = Vec::new();
    for (tmp, path, _) in &writes {
        if let Err(err) = rename_fn(tmp, path) {
            let rb = rollback(&placed_new, &backups, &temps, &ledger_tmp);
            return Err(format_failure(
                format!("could not install {}: {err}", path.display()),
                rb,
            ));
        }
        placed_new.push(path.clone());
    }
    if let Err(err) = rename_fn(&ledger_tmp, ledger_path) {
        let rb = rollback(&placed_new, &backups, &temps, &ledger_tmp);
        return Err(format_failure(
            format!("could not update {}: {err}", ledger_path.display()),
            rb,
        ));
    }

    // Phase C: commit succeeded; clean up backup siblings (including moved-aside stale files).
    for (bak, _) in backups {
        let _ = dirs.remove_file(&bak);
    }
    Ok(())
}

/// Write every planned file, remove stale files, and update the ledger transactionally.
fn commit_install(
    session: &StataSession,
    planned: &[Planned],
    stale_paths: &[PathBuf],
    ledger_path: &Path,
    ledger_text: &str,
) -> Result<(), SessionError> {
    let dirs = CommitDirs::new(session);
    commit_install_with_ops(
        &dirs,
        planned,
        stale_paths,
        ledger_path,
        ledger_text,
        |from, to| dirs.rename(from, to),
    )
}

/// The ledger entry recording `package` with its installed files (`D` is the distribution date,
/// else `pinned` / `unpinned`: never the wall clock, so ledgers are reproducible).
fn ledger_entry(package: &MirrorPackage, resolved: &Resolved, planned: &[Planned]) -> LedgerEntry {
    let mut descriptions = vec![format!(
        "'{}': {}",
        package.name.to_ascii_uppercase(),
        package.title
    )];
    descriptions.push(format!("Version: {}", package.version));
    if let Some(sha) = &package.git_sha {
        descriptions.push(format!("Git-SHA: {sha}"));
    }
    if let Some(date) = &package.distribution_date {
        descriptions.push(format!("Distribution-Date: {date}"));
    }
    descriptions.push(format!("Source: {}", package.source));
    descriptions.push(format!(
        "Bundle-License: {}",
        package.bundle_license.as_deref().unwrap_or("none")
    ));
    descriptions.push(format!(
        "Dependency-License: {}",
        package.dependency_license
    ));
    descriptions.push(format!("Kind: {}", package.kind.as_str()));
    let mut files = Vec::new();
    for item in planned.iter().filter(|p| !p.ledger_rel.is_empty()) {
        descriptions.push(format!("SHA256 {} {}", item.ledger_rel, item.staged.sha256));
        files.push(item.ledger_rel.clone());
    }
    let pin_state = if resolved.pinned {
        "pinned"
    } else {
        "unpinned"
    };
    LedgerEntry {
        source: resolved.origin.clone(),
        pkg_file: format!("{}.pkg", package.name),
        date: package
            .distribution_date
            .clone()
            .unwrap_or_else(|| pin_state.to_string()),
        descriptions,
        files,
        other: Vec::new(),
    }
}

/// Install `resolved` (see the module docs for the fail-closed order) and return the installed
/// non-ancillary ledger-relative paths (`<letter>/<file>`).
fn install(
    session: &mut StataSession,
    resolved: &Resolved,
    options: InstallOptions,
) -> Result<Vec<String>, SessionError> {
    let package = &resolved.package;
    package
        .validate_with_rc()
        .map_err(|(rc, err)| fail(rc, err))?;
    let name = package.name.clone();
    // 1. Classify opaque binaries before any byte is read, downloaded, or written.
    let mut skipped_mata_binaries = match package.classify_binaries() {
        BinaryDisposition::PureSource => Vec::new(),
        BinaryDisposition::MataSourceOnlyFallback {
            skipped_mata_binaries,
        } => {
            if options.strict_no_binary_skip {
                return Err(fail(
                    RC_UNSUPPORTED,
                    format!(
                        "{name}: package includes compiled Mata binaries ({}) which cannot be staged in strict pure-source mode (nothing was installed)",
                        skipped_mata_binaries.join(", ")
                    ),
                ));
            }
            skipped_mata_binaries
        }
        BinaryDisposition::Refused {
            binaries,
            has_hard_native,
        } => {
            let diag =
                BinaryPackageDiagnostic::for_refused_package(&name, &binaries, has_hard_native);
            return Err(fail(RC_UNSUPPORTED, diag.format_cli_message()));
        }
    };
    let requires_mata_library = !skipped_mata_binaries.is_empty() || resolved.requires_mata_library;
    skipped_mata_binaries.extend(resolved.skipped_ssc_mata_binaries.iter().cloned());
    if package.members.len() > MAX_PACKAGE_MEMBERS {
        return Err(fail(
            RC_FORMAT,
            format!(
                "{name}: package lists {} members, exceeding maximum {MAX_PACKAGE_MEMBERS} (nothing was installed)",
                package.members.len()
            ),
        ));
    }
    // 2. Authorize the install target BEFORE fetching or reading member bytes.
    let target = install_target_dir(session)?;
    if let Some(note) = &resolved.fallback_note {
        session.write_output_line(note);
    }
    if matches!(resolved.source, ResolvedSource::NativeCompanion) {
        session.write_output_line(&format!(
            "note: {name} is natively supported in Rustata; installing clean-room companion header (no remote binaries downloaded)."
        ));
    }
    // 3. Every selected non-binary member is read/downloaded, staged, and verified before touching
    //    PLUS. Compiled `.mlib`/`.mo` members are strictly filtered out and never fetched or read.
    let selected: Vec<MirrorMember> = package
        .members
        .iter()
        .filter(|m| !is_opaque_binary(&m.file) && !m.path.as_deref().is_some_and(is_opaque_binary))
        .filter(|m| !m.ancillary || options.all)
        .cloned()
        .collect();
    let cancel = session.cancel_token().clone();
    let mut staged = stage_all_members(resolved, &selected, &cancel)?;
    if cancel.is_cancelled() {
        return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
    }

    // 3b. Build a clean-room source-backed Mata library from staged `.mata` (or `*_source.sthlp`)
    //     sources into Rustata's `.rustata-mlib` format (never writing `.mlib`/`.mo` files).
    struct BuiltLibrarySummary {
        lib_file: Option<String>,
        def_count: usize,
        dropped_defs: Vec<String>,
        skipped_dynamic_blocks: usize,
    }
    let built_mata_library: Option<BuiltLibrarySummary> = {
        let mata_sources: Vec<(&str, &[u8])> = staged
            .iter()
            .filter(|s| !s.ancillary && is_mata_source_member(&s.file))
            .map(|s| (s.file.as_str(), s.bytes.as_slice()))
            .collect();
        if mata_sources.is_empty() {
            if requires_mata_library {
                return Err(fail(
                    RC_UNSUPPORTED,
                    format!(
                        "{name}: skipped compiled Mata binaries ({}) but no Mata source files were staged (nothing was installed)",
                        skipped_mata_binaries.join(", ")
                    ),
                ));
            }
            None
        } else {
            let lib_stem = crate::runtime::mata_runtime::source_library_name(&name);
            let lib_file = format!(
                "{lib_stem}.{}",
                crate::runtime::mata_runtime::SOURCE_LIBRARY_EXT
            );
            match crate::runtime::mata_runtime::build_source_library_bytes(
                &lib_stem,
                &mata_sources,
                &cancel,
            ) {
                Ok(build) => {
                    if let Some(lib_bytes) = build.bytes {
                        if staged
                            .iter()
                            .any(|s| s.file.eq_ignore_ascii_case(&lib_file))
                        {
                            return Err(fail(
                                RC_FORMAT,
                                format!(
                                    "{name}: member name collision with generated source library {lib_file} (nothing was installed)"
                                ),
                            ));
                        }
                        let sha256 = source_sha256_hex(&lib_bytes);
                        staged.push(Staged {
                            file: lib_file.clone(),
                            sha256,
                            bytes: lib_bytes,
                            ancillary: false,
                        });
                        Some(BuiltLibrarySummary {
                            lib_file: Some(lib_file),
                            def_count: build.definition_count,
                            dropped_defs: build.dropped_definitions,
                            skipped_dynamic_blocks: build.skipped_dynamic_blocks,
                        })
                    } else if requires_mata_library {
                        let mut details = Vec::new();
                        if !build.dropped_definitions.is_empty() {
                            let sample: Vec<&str> = build
                                .dropped_definitions
                                .iter()
                                .take(5)
                                .map(String::as_str)
                                .collect();
                            details.push(format!("dropped: {}", sample.join(", ")));
                        }
                        if build.skipped_dynamic_blocks > 0 {
                            details.push(format!(
                                "skipped {} dynamic Mata block(s)",
                                build.skipped_dynamic_blocks
                            ));
                        }
                        let hint = if details.is_empty() {
                            String::new()
                        } else {
                            format!("; {}", details.join("; "))
                        };
                        return Err(fail(
                            RC_UNSUPPORTED,
                            format!(
                                "{name}: skipped compiled Mata binaries ({}), but bundled Mata source files produced no usable Mata library definitions{hint} (nothing was installed)",
                                skipped_mata_binaries.join(", ")
                            ),
                        ));
                    } else if !build.dropped_definitions.is_empty()
                        || build.skipped_dynamic_blocks > 0
                    {
                        Some(BuiltLibrarySummary {
                            lib_file: None,
                            def_count: 0,
                            dropped_defs: build.dropped_definitions,
                            skipped_dynamic_blocks: build.skipped_dynamic_blocks,
                        })
                    } else {
                        None
                    }
                }
                Err(crate::runtime::mata_runtime::SourceLibraryError::Cancelled) => {
                    return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
                }
                Err(err) => {
                    return Err(fail(
                        RC_UNSUPPORTED,
                        format!(
                            "{name}: failed to build clean-room source library: {err} (nothing was installed)"
                        ),
                    ));
                }
            }
        }
    };

    // 4. Serialize planning, ledger read-modify-write, and commit per install target across
    //    threads and processes.
    let _install_lock = acquire_install_lock(session, &target)?;
    if cancel.is_cancelled() {
        return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
    }
    let planned = plan_install(session, &target, staged)?;
    let conflicts: Vec<String> = planned
        .iter()
        .filter(|p| p.previous.is_some() && !p.up_to_date)
        .map(|p| p.path.display().to_string())
        .collect();
    session.write_output_line(&format!(
        "checking {name} consistency and verifying not already installed..."
    ));
    if !conflicts.is_empty() && !options.replace {
        session.write_output_line("the following files already exist and are different:");
        for path in &conflicts {
            session.write_output_line(&format!("    {path}"));
        }
        return Err(fail(
            RC_EXISTS,
            format!(
                "{name}: {} file(s) already exist and are different; no files installed or copied (use the replace option)",
                conflicts.len()
            ),
        ));
    }
    // 5. Ledger: replace this package's entry; with `replace`, files the old entry installed
    //    that the new one does not (and no other package lists) are removed inside the same
    //    transaction.
    ensure_root_dir(session, &target)?;
    let mut ledger = load_ledger(session, &target)?;
    let old = ledger.find(&name).map(|idx| ledger.entries.remove(idx));
    let entry = ledger_entry(package, resolved, &planned);
    let installed_files = entry.files.clone();
    let stale_rels: Vec<String> = match (&old, options.replace) {
        (Some(old), true) => old
            .files
            .iter()
            .filter(|f| !entry.files.contains(f))
            .filter(|f| !ledger.entries.iter().any(|e| e.files.contains(f)))
            .cloned()
            .collect(),
        _ => Vec::new(),
    };
    let stale_paths = resolve_removable_paths(&target, &stale_rels)?;
    let removed_mata_library = stale_rels
        .iter()
        .any(|rel| is_reserved_source_library_file(rel) || is_mata_binary(rel));
    ledger.entries.push(entry);
    let ledger_path = target.join(LEDGER_FILE);
    if planned.iter().all(|p| p.up_to_date) && stale_paths.is_empty() {
        session.write_output_line("all files already exist and are up to date.");
    } else {
        session.write_output_line(&format!("installing into {}/...", target.display()));
    }
    commit_install(
        session,
        &planned,
        &stale_paths,
        &ledger_path,
        &ledger.render(),
    )?;
    let wrote_mata_library = built_mata_library
        .as_ref()
        .is_some_and(|summary| summary.lib_file.is_some());
    if wrote_mata_library || removed_mata_library {
        session.mata_libraries_mut().invalidate_index();
    }
    if let Some(summary) = built_mata_library {
        if let Some(lib_file) = summary.lib_file {
            if !skipped_mata_binaries.is_empty() {
                session.write_output_line(&format!(
                    "note: skipped compiled Mata binaries ({}); built clean-room source-backed library l/{lib_file} ({} definitions) from Mata source.",
                    skipped_mata_binaries.join(", "),
                    summary.def_count
                ));
            } else {
                session.write_output_line(&format!(
                    "note: built clean-room source-backed Mata library l/{lib_file} ({} definitions) from Mata source.",
                    summary.def_count
                ));
            }
        }
        if !summary.dropped_defs.is_empty() {
            let preview: Vec<&str> = summary
                .dropped_defs
                .iter()
                .take(6)
                .map(String::as_str)
                .collect();
            let more = if summary.dropped_defs.len() > preview.len() {
                format!(
                    ", ... (+{} more)",
                    summary.dropped_defs.len() - preview.len()
                )
            } else {
                String::new()
            };
            session.write_output_line(&format!(
                "note: omitted {} Mata definition(s) requiring dynamic Stata macros, missing aggregates, or unsupported syntax: {}{more}",
                summary.dropped_defs.len(),
                preview.join(", ")
            ));
        }
        if summary.skipped_dynamic_blocks > 0 {
            session.write_output_line(&format!(
                "note: skipped {} Mata block(s)/include(s) inside dynamic Stata loops, runtime guards, or unresolved includes.",
                summary.skipped_dynamic_blocks
            ));
        }
    }
    for item in planned.iter().filter(|p| p.staged.ancillary) {
        session.write_output_line(&format!(
            "(copying {} into current directory)",
            item.staged.file
        ));
    }
    session.write_output_line("installation complete.");
    Ok(installed_files)
}

/// The existing files `rels` beneath the authorised `target`, for a transaction to remove. They
/// are not resolved: a symbolic link is removed itself, never the file it names, and one on the
/// way below `target` is refused, as when installing.
fn resolve_removable_paths(target: &Path, rels: &[String]) -> Result<Vec<PathBuf>, SessionError> {
    let mut out = Vec::new();
    for rel in rels {
        if check_relative_path(rel).is_err() {
            continue;
        }
        let mut dir = target.to_path_buf();
        for part in Path::new(rel).parent().into_iter().flatten() {
            dir.push(part);
            existing_kind(&dir)?;
        }
        let path = target.join(rel);
        match fs::symlink_metadata(&path) {
            Ok(meta) if !meta.is_dir() => out.push(path),
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(fail(
                    RC_IO,
                    format!("could not inspect {}: {err}", path.display()),
                ));
            }
        }
    }
    Ok(out)
}

/// Uninstall the package matching `criterion` (name or `[#]`) from `target`.
fn uninstall(
    session: &mut StataSession,
    criterion: &str,
    target: &Path,
) -> Result<(), SessionError> {
    let _install_lock = acquire_install_lock(session, target)?;
    if session.cancel_token().is_cancelled() {
        return Err(fail(INTERRUPTED_RC, INTERRUPTED_MESSAGE));
    }
    let mut ledger = load_ledger(session, target)?;
    let Some(idx) = ledger.find(criterion) else {
        return Err(fail(
            RC_NOT_INSTALLED,
            format!(
                "criterion matches no packages ({criterion} is not installed in {})",
                target.display()
            ),
        ));
    };
    let entry = ledger.entries.remove(idx);
    let ledger_path = target.join(LEDGER_FILE);
    let stale_rels: Vec<String> = entry
        .files
        .iter()
        .filter(|rel| !ledger.entries.iter().any(|e| e.files.contains(*rel)))
        .cloned()
        .collect();
    let stale_paths = resolve_removable_paths(target, &stale_rels)?;
    commit_install(session, &[], &stale_paths, &ledger_path, &ledger.render())?;
    if stale_rels
        .iter()
        .any(|rel| is_reserved_source_library_file(rel) || is_mata_binary(rel))
    {
        session.mata_libraries_mut().invalidate_index();
    }
    session.write_output_line(&format!("package {} from {}", entry.name(), entry.source));
    if let Some(title) = entry.descriptions.first() {
        session.write_output_line(&format!("      {title}"));
    }
    session.write_output_line("(package uninstalled)");
    Ok(())
}

// =============================================================================================
// Describe
// =============================================================================================

fn describe(session: &mut StataSession, resolved: &Resolved, verb: &str) {
    if let Some(note) = &resolved.fallback_note {
        session.write_output_line(note);
    }
    let package = &resolved.package;
    let rule = "-".repeat(79);
    let mut lines = vec![
        rule.clone(),
        format!("package {} from {}", package.name, resolved.origin),
        rule.clone(),
        "TITLE".to_string(),
        format!("      {}", package.title),
        String::new(),
        format!("VERSION:             {}", package.version),
    ];
    if let Some(sha) = &package.git_sha {
        lines.push(format!("GIT-SHA:             {sha}"));
    }
    if let Some(date) = &package.distribution_date {
        lines.push(format!("DISTRIBUTION-DATE:   {date}"));
    }
    lines.push(format!("SOURCE:              {}", package.source));
    lines.push(format!(
        "BUNDLE-LICENSE:      {}",
        package
            .bundle_license
            .as_deref()
            .unwrap_or("none (not vendored from a replication bundle)")
    ));
    lines.push(format!(
        "DEPENDENCY-LICENSE:  {}",
        package.dependency_license
    ));
    lines.push(format!("KIND:                {}", package.kind.as_str()));
    match package.classify_binaries() {
        BinaryDisposition::PureSource => {}
        BinaryDisposition::MataSourceOnlyFallback {
            skipped_mata_binaries,
        } => {
            lines.push(format!(
                "NOTE:                compiled Mata binaries ({}) will be skipped; source-backed library will be built from .mata source",
                skipped_mata_binaries.join(", ")
            ));
        }
        BinaryDisposition::Refused { .. } => {
            lines.push(
                "NOTE:                opaque binary members; installation is refused (r(199))"
                    .to_string(),
            );
            if let Some(native) = native_equivalent_for_binary_package(&package.name) {
                lines.push(format!(
                    "NATIVE EQUIVALENT:   {} ({})",
                    native.commands.join(", "),
                    native.note
                ));
            }
        }
    }
    lines.push(String::new());
    lines.push(format!(
        "INSTALLATION FILES                               (type {verb} {})",
        package.name
    ));
    for member in package.members.iter().filter(|m| !m.ancillary) {
        let digest = member.sha256.as_deref().unwrap_or("(unpinned)");
        lines.push(format!(
            "      {}/{}  sha256 {digest}",
            letter_dir(&member.file),
            member.file
        ));
    }
    if package.members.iter().any(|m| m.ancillary) {
        lines.push(String::new());
        lines.push(
            "ANCILLARY FILES                                  (installed with all)".to_string(),
        );
        for member in package.members.iter().filter(|m| m.ancillary) {
            lines.push(format!("      {}", member.file));
        }
    }
    lines.push(rule);
    for line in lines {
        session.write_output_line(&line);
    }
}

// =============================================================================================
// Commands
// =============================================================================================

fn option_error(command: &str, name: &str) -> SessionError {
    fail(RC_SYNTAX, format!("{command}: option {name} not allowed"))
}

fn option_arg(command: &str, opt: &ParsedOption) -> Result<String, SessionError> {
    let arg = opt.arg.as_deref().ok_or_else(|| {
        fail(
            RC_SYNTAX,
            format!("{command}: option {}() requires an argument", opt.name),
        )
    })?;
    let value = unquote_stata_string(arg)?;
    if value.trim().is_empty() {
        return Err(fail(
            RC_SYNTAX,
            format!("{command}: option {}() requires an argument", opt.name),
        ));
    }
    Ok(value)
}

/// Parse `<pkg>` (exactly one valid package name).
fn one_package(command: &str, args: &[String]) -> Result<String, SessionError> {
    match args {
        [name] => {
            let name = unquote_stata_string(name)?;
            if is_valid_package_name(&name) {
                Ok(name)
            } else {
                Err(fail(
                    RC_SYNTAX,
                    format!("{command}: invalid package name {name}"),
                ))
            }
        }
        [] => Err(fail(RC_SYNTAX, format!("{command}: package name required"))),
        _ => Err(fail(
            RC_SYNTAX,
            format!("{command}: one package name expected"),
        )),
    }
}

fn words(main: &str) -> Vec<String> {
    crate::commands::split_quoted_tokens(main)
        .unwrap_or_else(|_| main.split_whitespace().map(str::to_string).collect())
}

fn is_abbrev(word: &str, full: &str, min: usize) -> bool {
    word.len() >= min && full.starts_with(word)
}

/// `ssc install|describe|uninstall <pkg>` against the pinned local mirror, native companions,
/// or live Boston College RePEc SSC.
pub fn exec_ssc(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let mut args = words(main);
    if args.is_empty() {
        return Err(fail(RC_SYNTAX, "ssc: subcommand required"));
    }
    let sub = args.remove(0).to_ascii_lowercase();
    let options = parse_options(opts)?;
    match sub.as_str() {
        s if is_abbrev(s, "install", 4) => {
            let name = one_package("ssc install", &args)?;
            let mut install_options = InstallOptions::default();
            for opt in &options {
                match opt.name.as_str() {
                    "replace" => install_options.replace = true,
                    "all" => install_options.all = true,
                    other => return Err(option_error("ssc install", other)),
                }
            }
            let resolved = resolve_ssc(session, "ssc install", &name)?;
            install(session, &resolved, install_options).map(|_| ())
        }
        s if is_abbrev(s, "describe", 1) => {
            if let Some(opt) = options.first() {
                return Err(option_error("ssc describe", &opt.name));
            }
            let name = one_package("ssc describe", &args)?;
            let resolved = resolve_ssc(session, "ssc describe", &name)?;
            describe(session, &resolved, "ssc install");
            Ok(())
        }
        "uninstall" => {
            if let Some(opt) = options.first() {
                return Err(option_error("ssc uninstall", &opt.name));
            }
            let name = one_package("ssc uninstall", &args)?;
            let target = install_target_dir(session)?;
            uninstall(session, &name, &target)
        }
        "hot" | "new" | "type" | "copy" | "cp" => Err(fail(
            RC_UNSUPPORTED,
            format!("ssc {sub}: {LIVE_NETWORK_DEFERRED}"),
        )),
        other => Err(fail(RC_SYNTAX, format!("ssc: invalid subcommand {other}"))),
    }
}

/// `net install|describe|from|set|query` against local directories, the pinned mirror, or
/// remote `https://` package sites.
pub fn exec_net(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let mut args = words(main);
    if args.is_empty() {
        return Err(fail(RC_SYNTAX, "net: subcommand required"));
    }
    let sub = args.remove(0).to_ascii_lowercase();
    let options = parse_options(opts)?;
    match sub.as_str() {
        "install" | "describe" | "d" | "de" | "des" | "desc" | "descr" | "descri" | "describ" => {
            let install_cmd = sub == "install";
            let command = if install_cmd {
                "net install"
            } else {
                "net describe"
            };
            let name = one_package(command, &args)?;
            let mut install_options = InstallOptions::default();
            let mut from = None;
            for opt in &options {
                match opt.name.as_str() {
                    "from" => from = Some(option_arg(command, opt)?),
                    "replace" if install_cmd => install_options.replace = true,
                    "all" if install_cmd => install_options.all = true,
                    "force" if install_cmd => {}
                    other => return Err(option_error(command, other)),
                }
            }
            let resolved = resolve_net(session, command, &name, from)?;
            if install_cmd {
                install(session, &resolved, install_options).map(|_| ())
            } else {
                describe(session, &resolved, "net install");
                Ok(())
            }
        }
        "from" => {
            if let Some(opt) = options.first() {
                return Err(option_error("net from", &opt.name));
            }
            let [raw] = args.as_slice() else {
                return Err(fail(RC_SYNTAX, "net from: one directory expected"));
            };
            let raw = unquote_stata_string(raw)?;
            if is_remote(&raw) {
                if configured_mirror_root(session)?.is_some() {
                    // When a local mirror override is active, keep resolution 100% offline: record
                    // the URL without making any network requests, and resolve later `net install`
                    // / `net describe` calls against the local mirror.
                    session.set_global_macro(NET_FROM_GLOBAL, raw.clone());
                    session.write_output_line(&format!(
                        "net from {raw} (overridden offline by {MIRROR_ENV})"
                    ));
                    return Ok(());
                }
                session.check_network_allowed()?;
                let normalized =
                    remote_http::normalize_remote_base_url(&raw, allow_loopback_for_net(session))?;
                session.set_global_macro(NET_FROM_GLOBAL, normalized.clone());
                session.write_output_line(&format!("net from {normalized}"));
                return Ok(());
            }
            let lexical = session.lexical_path(&raw);
            let dir = session.authorize_path(&lexical, PathAccess::Dir)?;
            if !dir.is_dir() {
                return Err(fail(
                    RC_NOT_FOUND,
                    format!("net from: directory {raw} not found"),
                ));
            }
            session.set_global_macro(NET_FROM_GLOBAL, lexical.display().to_string());
            session.write_output_line(&format!("net from {}", lexical.display()));
            Ok(())
        }
        "set" => {
            if let Some(opt) = options.first() {
                return Err(option_error("net set", &opt.name));
            }
            let what = args.first().map(|w| w.to_ascii_lowercase());
            let [_, raw] = args.as_slice() else {
                return Err(fail(RC_SYNTAX, "net set: ado <dir> expected"));
            };
            if what.as_deref() != Some("ado") {
                return Err(fail(
                    RC_UNSUPPORTED,
                    format!("net set {}: only net set ado is supported", args[0]),
                ));
            }
            let raw = unquote_stata_string(raw)?;
            let upper = raw.to_ascii_uppercase();
            match upper.as_str() {
                "PLUS" | "PERSONAL" | "OLDPLACE" => {
                    session.set_global_macro(NET_ADO_GLOBAL, upper);
                }
                "SITE" | "BASE" | "STATA" | "UPDATES" => {
                    return Err(fail(
                        RC_UNSUPPORTED,
                        format!(
                            "net set ado {upper}: clean-room: StataCorp directories are never install targets"
                        ),
                    ));
                }
                _ => {
                    let lexical = session.lexical_path(&raw);
                    session.authorize_package_path(&lexical, PathAccess::Dir)?;
                    session.set_global_macro(NET_ADO_GLOBAL, lexical.display().to_string());
                }
            }
            Ok(())
        }
        "query" => {
            let from = session
                .global_macro(NET_FROM_GLOBAL)
                .unwrap_or("(none)")
                .to_string();
            let ado = session
                .global_macro(NET_ADO_GLOBAL)
                .unwrap_or("PLUS")
                .to_string();
            let mirror = configured_mirror_root(session)?
                .map_or_else(|| "(none)".to_string(), |p| p.display().to_string());
            session.write_output_line(&format!("      from:  {from}"));
            session.write_output_line(&format!("       ado:  {ado}"));
            session.write_output_line(&format!("    mirror:  {mirror}"));
            Ok(())
        }
        "get" | "cd" | "link" | "search" | "sj" | "stb" => Err(fail(
            RC_UNSUPPORTED,
            format!("net {sub}: {LIVE_NETWORK_DEFERRED}"),
        )),
        other => Err(fail(RC_SYNTAX, format!("net: invalid subcommand {other}"))),
    }
}

/// `ado [dir|describe] [pkg]`, `ado uninstall <pkg|[#]>` (option `from(<dir>)`).
pub fn exec_ado(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let mut args = words(main);
    let mut from = None;
    for opt in parse_options(opts)? {
        match opt.name.as_str() {
            "from" => from = Some(option_arg("ado", &opt)?),
            other => return Err(option_error("ado", other)),
        }
    }
    let target = match &from {
        Some(raw) => {
            let upper = raw.to_ascii_uppercase();
            let sysdirs = session.ado_sysdirs();
            let dir = match upper.as_str() {
                "PLUS" => sysdirs.plus.clone(),
                "PERSONAL" => sysdirs.personal.clone(),
                "OLDPLACE" => sysdirs.oldplace.clone(),
                _ => Some(session.lexical_path(raw)),
            }
            .ok_or_else(|| fail(RC_IO, format!("ado: {upper} directory is not set")))?;
            authorize_package_root(session, &dir)?
        }
        None => install_target_dir(session)?,
    };
    let sub = if args.is_empty() {
        "dir".to_string()
    } else {
        args.remove(0).to_ascii_lowercase()
    };
    match sub.as_str() {
        "uninstall" => {
            let [criterion] = args.as_slice() else {
                return Err(fail(RC_SYNTAX, "ado uninstall: one package expected"));
            };
            uninstall(session, criterion, &target)
        }
        "dir" | "describe" | "d" | "de" | "des" | "desc" => {
            let ledger = load_ledger(session, &target)?;
            let rendered = Ledger::parse(&ledger.render());
            let criterion = args.first().cloned();
            let mut shown = 0usize;
            for (idx, entry) in rendered.entries.iter().enumerate() {
                if criterion
                    .as_deref()
                    .is_some_and(|c| !entry.name().eq_ignore_ascii_case(c))
                {
                    continue;
                }
                shown += 1;
                session.write_output_line(&format!(
                    "[{}] package {} from {}",
                    idx + 1,
                    entry.name(),
                    entry.source
                ));
                let lines: Vec<String> = if sub == "dir" {
                    entry.descriptions.iter().take(1).cloned().collect()
                } else {
                    entry
                        .descriptions
                        .iter()
                        .cloned()
                        .chain(entry.files.iter().map(|f| format!("INSTALLATION FILE {f}")))
                        .collect()
                };
                for line in lines {
                    session.write_output_line(&format!("      {line}"));
                }
            }
            if let Some(criterion) = criterion
                && shown == 0
            {
                return Err(fail(
                    RC_NOT_INSTALLED,
                    format!("criterion matches no packages ({criterion})"),
                ));
            }
            Ok(())
        }
        other => Err(fail(RC_SYNTAX, format!("ado: invalid subcommand {other}"))),
    }
}

/// `adoupdate`: automatic remote update checking is not yet implemented (`ssc install <pkg>,
/// replace` updates individual packages explicitly).
pub fn exec_adoupdate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let _ = rest;
    session.write_output_line(&format!(
        "(adoupdate: automatic update checking is not yet implemented; use ssc install <pkg>, replace -- {LIVE_NETWORK_DEFERRED})"
    ));
    Ok(())
}

/// Summary returned by [`stage_live_ssc_package`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedSscSummary {
    /// Package name installed.
    pub package: String,
    /// Remote origin URL recorded in `stata.trk`.
    pub origin: String,
    /// Package version / distribution date.
    pub version: String,
    /// Installed member files relative to `target_plus_dir` (`<letter>/<file>`).
    pub files_installed: Vec<String>,
}

/// Fetch and install a real upstream pure-source SSC package directly into `target_plus_dir`,
/// bypassing built-in native companion stubs while enforcing all clean-room, opaque-binary
/// (`r(199)`), path-traversal (`r(198)`), size, atomic-staging, and `stata.trk` ledger invariants.
///
/// Intended for offline SSC cache staging (e.g. `rustata-crater stage-ssc`) where both `stata-se`
/// and `rustata-cli` execute against the staged `PLUS` directory.
pub fn stage_live_ssc_package(
    name: &str,
    target_plus_dir: &Path,
    base_url_override: Option<&str>,
    replace: bool,
) -> Result<StagedSscSummary, SessionError> {
    stage_live_ssc_package_inner(name, target_plus_dir, base_url_override, replace, false)
}

fn stage_live_ssc_package_inner(
    name: &str,
    target_plus_dir: &Path,
    base_url_override: Option<&str>,
    replace: bool,
    #[allow(unused_variables)] ignore_ambient_pkg_env: bool,
) -> Result<StagedSscSummary, SessionError> {
    if !is_valid_package_name(name) {
        return Err(fail(
            RC_SYNTAX,
            format!("stage_live_ssc_package: invalid package name {name}"),
        ));
    }
    let mut session = StataSession::new(target_plus_dir);
    #[cfg(test)]
    session.set_ignore_ambient_pkg_env(ignore_ambient_pkg_env);
    session.set_ado_sysdirs(AdoSysdirs {
        personal: None,
        plus: Some(target_plus_dir.to_path_buf()),
        oldplace: None,
    });
    session.check_network_allowed()?;
    let override_base = base_url_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| configured_ssc_base_url(&session));
    let github_raw_override = configured_github_raw_base_url(&session);
    let allow_loopback = override_base.is_some();
    let allow_github_loopback = github_raw_override.is_some();
    let resolved = resolve_live_ssc(
        "ssc install",
        override_base,
        github_raw_override,
        name,
        allow_loopback,
        allow_github_loopback,
        false,
        session.cancel_token().clone(),
    )?;
    let files_installed = install(
        &mut session,
        &resolved,
        InstallOptions {
            replace,
            all: false,
            strict_no_binary_skip: true,
        },
    )?;
    Ok(StagedSscSummary {
        package: resolved.package.name,
        origin: resolved.origin,
        version: resolved.package.version,
        files_installed,
    })
}

// =============================================================================================
// Pinned member digests (metadata only: file names and SHA-256 of the census-source snapshot;
// no member bytes are committed)
// =============================================================================================

const FTOOLS_MEMBERS: &[(&str, &str)] = &[
    (
        "fcollapse.ado",
        "bec0014c804a413e40451d1a83e5faee7766dd442d812fe9549b2f8f878a2004",
    ),
    (
        "fcollapse_functions.mata",
        "eb282f461a357497508d40a3d2c374e94d5ae4242b99c3b2596f736212614bd5",
    ),
    (
        "fcollapse_main.mata",
        "375eea05d3e412a0fa2f7406c606f0176f993109bf6e0bfcc7ef2975ba74ea11",
    ),
    (
        "fegen.ado",
        "c5d1638f193b142e9c7529b3f36fcf53486d68689b320d21ff7e8cdd93c50e25",
    ),
    (
        "fegen_group.ado",
        "92ca1712b8a2d03574d14529c85d390a5561af0b7217c0f103c2b764d9d0dd6b",
    ),
    (
        "fisid.ado",
        "a889b5fb4c3cd6b0ac90db7500278b8080f0f66b86c71eb992a4477db57232c0",
    ),
    (
        "flevelsof.ado",
        "24cb51b023866abf04420e43d3333abeefd7db66cfcf5beb5f6595b012f53192",
    ),
    (
        "fmerge.ado",
        "1c2d18a8d72a12f68a7f743fb14c7a8186ece35ae05b0f75093ebc0133bcd697",
    ),
    (
        "freshape.ado",
        "29051f47c412d0e4bde2bae86e6db4f8e6787fc47cef4dd2a2c673c8b075f22f",
    ),
    (
        "fsort.ado",
        "a9eeb9312323c7898a715733d2baceb46578f5a1a3f698a87108b4cda053d97c",
    ),
    (
        "ftab.ado",
        "7a6e5d40a7f4beb2cab3b9ff2a96edb725ae5cb1cf6b18098847a81ed3c0f531",
    ),
    (
        "ftools.ado",
        "c7eba3272b5fcd1dfa157e65c37840a051c6e2bf327d5ee31d42df65cf330b00",
    ),
    (
        "ftools.mata",
        "4af859bca19614684d3dd45566e13e17c6cf44df951ecca538bda5a44ebd1744",
    ),
    (
        "ftools_common.mata",
        "ce73eae9f933f0c670e1d58f7200234414c68f5a19419357622d1e0b3887bcab",
    ),
    (
        "ftools_experimental.mata",
        "a087387a4e44847f1c86f965839743150c494975c51bdd03a7896a755d3abfb2",
    ),
    (
        "ftools_hash1.mata",
        "a31bcd5cb93be191bf235cdf1e81f794be0f51cec9a9fb747d615e5c9ee8af0c",
    ),
    (
        "ftools_main.mata",
        "b836c7e21872691d6b9c9da84f8407b82365852911d244561ce4bdb1a26e85af",
    ),
    (
        "ftools_plugin.mata",
        "897146c21a1fc6e899ef19ed01a3251d19e35c7deb5158ddf3c3f0caf6450125",
    ),
    (
        "ftools_type_aliases.mata",
        "27338dcf0d0b5f24795b46aa7fdeab79309bf18c35bacdee2313fce5ef739885",
    ),
    (
        "join.ado",
        "34a6141b43e66a25982f9514bdb8721a167091508a525114449db1648da3b18a",
    ),
    (
        "local_inlist.ado",
        "c4540d6ef1c85d2ea2fdc5e9eefcfaf767f9eb2a2cc40cf3e2e5e019714d71c3",
    ),
    (
        "ms_add_comma.ado",
        "62c404231453f13f968e7780823d3235e7c3695b72ac1dbe28275478f2e6e208",
    ),
    (
        "ms_compile_mata.ado",
        "4a316f4e00e00cef93d5cfe151308e1a128a1551fc908dd47efe6406ff00ab26",
    ),
    (
        "ms_expand_varlist.ado",
        "b862f7ba8f490dc1931b7dda7a37e6d6c9fd6cff9435d378b61da0e353bd91ca",
    ),
    (
        "ms_fvstrip.ado",
        "b272704336522f4ea707948549b542d802ab3eb257c3ad2341a1c543685a51f5",
    ),
    (
        "ms_fvunab.ado",
        "a4f47474e6d4cead0cf05cf75fd4fa6c36156e997fc2a8aa6584c122bc934900",
    ),
    (
        "ms_get_version.ado",
        "c20215fb7583cac63083464ef18b402d8382686c7c4c8cec05caa6b5a6ca9d91",
    ),
    (
        "ms_parse_absvars.ado",
        "98bec7d062b656cfc6818d49b6130af151b76798c33cd7031469fc5125ffe2cc",
    ),
    (
        "ms_parse_depvar.ado",
        "3987003611f401125e66629bd613cd5188e51878b05b6bb72eeb56ed1b17266c",
    ),
    (
        "ms_parse_varlist.ado",
        "bdb27378f1524d332cca571674c4e48c52a3138ee8183aa56bbebadb38cde48f",
    ),
    (
        "ms_parse_vce.ado",
        "99af53ca13f325a917b7377762feab140914a5a6534c0953ea9ce6d55dcfa678",
    ),
    (
        "parallel_map.ado",
        "96bea0da77aa112275134c77cad6f06977ae86f55759a2c7459e16d0eacf34dd",
    ),
    (
        "parallel_map_template.do.ado",
        "d7fe2acbb7b97591b91d55760c7fc80b5ec60f5a432d80f670209647463c3d06",
    ),
];
const MOREMATA_MEMBERS: &[(&str, &str)] = &[
    (
        "_mm_colrunsum10.mata",
        "65241f46332b80090fce8d74b598adad21e2e7c650b65a36fce5b31c021a6a5c",
    ),
    (
        "_mm_pieces14.mata",
        "9f2f470355265bcc33f8120b85f6c67fefcb8737a6594ea23ba13d3aadeef188",
    ),
    (
        "mm__jumble2.mata",
        "c46fe5b1706c63c5508c5d55aa094e6de0bc8c5a74fb411d1e096c4496e9bb88",
    ),
    (
        "mm_aqreg.mata",
        "d6777790043085070c7baa7d2d5532b2247a4b45ee329f41c0479323d3aa82cd",
    ),
    (
        "mm_areg.mata",
        "121f0e7d0c2bdf4c1b8c902a96a77e6a10d100e6a5e88deaf00da190627e787e",
    ),
    (
        "mm_benford.mata",
        "ec519c2cdd6567ea792a4b25d6310f9cd51b8717874e6be5ed6e2d03157df6b1",
    ),
    (
        "mm_bs.mata",
        "4a4e52fa567c00cd5d667e98ed875bb0b7941ccfe745579432718735d5e7acf8",
    ),
    (
        "mm_callf.mata",
        "0110cf89f340a39208a249ba6080a9ea8815f7f04017351ae8bc22672c6ce84d",
    ),
    (
        "mm_cauchy.mata",
        "fa594b3c85e79effc7863db763966abed5601a63d59aec3b6dafc145986e986a",
    ),
    (
        "mm_cebinomial.mata",
        "834e2d5cb8350dff220f1c4b231d8ef910da60f6b4c15ff0cc27761917f79a97",
    ),
    (
        "mm_clip.mata",
        "fcdc11560a81568edb50583ad3f06d350887e5f3cd127050a7425bb6981e32a8",
    ),
    (
        "mm_collapse.mata",
        "ff314e101e60ad4573e9a7db95465c5c45ae33c09ca7c3afb15f9200978fdaf5",
    ),
    (
        "mm_colrunsum.mata",
        "7e87ea33aad3bff4b0bfb42dddfeca2b4e7174e513d7c0a78a4103f38a6b7382",
    ),
    (
        "mm_colvar.mata",
        "2cff384d70c2008b9f1d6b723efe4ff44a75dd9acee9537f9af145508d0c3c91",
    ),
    (
        "mm_cond.mata",
        "4c303192488986809a5e34dbe628a6d68f6d981c485c04e7ddd4ea19fc63b1f7",
    ),
    (
        "mm_crosswalk.mata",
        "a08b0cc01147fad2045a024ca8e8757e9f893d61a708cda3caae0d47f14ffc4c",
    ),
    (
        "mm_cut.mata",
        "1906a3723880fda14bfd630eb5064bc8e207e3d55af81c3701aa7bcc07973f17",
    ),
    (
        "mm_ddens.mata",
        "0123c50efd7d51da01065d5b88a110cef3491af256b5cdecd44711e61c8cac89",
    ),
    (
        "mm_density.mata",
        "cfa659eb25fa9fa4aff32666c11fbf2651890064eb91272fc9a558e19cfd7198",
    ),
    (
        "mm_diff.mata",
        "b009e6ddad7965802628fcb97372e34c336e1ef0e52af03675e7bbee946e76ba",
    ),
    (
        "mm_ebal.mata",
        "7171e760a2e5ffe5f97cb75c135f682287cb342aa01ebbe0e4549ad884a47f9f",
    ),
    (
        "mm_ebalance.mata",
        "2b3403dc285b5be2bbdbf598bf1467e08f63878c4c8e66e47473e5895c02e0e7",
    ),
    (
        "mm_ecdf.mata",
        "366e5e590de4221dc0187b79652ef77764abbc929c3dbfaf6ddcd5f73280ca24",
    ),
    (
        "mm_exactbin.mata",
        "1963b6de326d83917e1f27aee45dda878d377d880763ca6d07e4c9d66153411e",
    ),
    (
        "mm_expand.mata",
        "50f957917fde14d6ff06e23e4de8d1b7135721199892800f348ed230de3d7154",
    ),
    (
        "mm_finvert.mata",
        "af3df4f8ca5244546f832b32d5eb90b8c4ba45725dd9630c51d1b4d381cd2e6c",
    ),
    (
        "mm_freq.mata",
        "c5e45e4d4154f1c7dcccd973b65f07ee0b14ba8d09da708089cbd255ac7f4c66",
    ),
    (
        "mm_gini.mata",
        "8b8133862ee62ee2dd23f47258b9b018eaaf58ba97b096c3f02a4f121e56ca3b",
    ),
    (
        "mm_greedy.mata",
        "02fd7e18fa1caaa99200cf8b6bc0c0e4531f65d85d39c99c2cf802521ce0ab32",
    ),
    (
        "mm_group.mata",
        "87c8fb6ab6c8ea2f838f8ef797d4b93532c1a24f03adf6d8f07610cea8c3f67f",
    ),
    (
        "mm_hdq.mata",
        "917445262984fab72653a43efde405de3dd89626d39c0cc9291cc91486f2aa23",
    ),
    (
        "mm_histogram.mata",
        "1a6dcc980b9fffbbce68f2c2baf139d9bf72dfe83e023188a6260476bbd9d01a",
    ),
    (
        "mm_hl.mata",
        "7d17d09774ac9479f42cfa7d1cfdfb4a65d415ea25e5aaf0ead0e14d601936fd",
    ),
    (
        "mm_infile.mata",
        "f4996ff83fe5de338a8f6902134ae3bb2f89e3468b793401e249a891e50511f7",
    ),
    (
        "mm_insheet.mata",
        "c43b97346fc64f711a8a17b3f489ca6d647b238f856108aa6325dc712f60222b",
    ),
    (
        "mm_integrate.mata",
        "9d5cb41525cfd3fbc73f7b1dc5a6673e632534786947ce7e432787681ecb6fde",
    ),
    (
        "mm_invtokens.mata",
        "a5647876ab02c48d3ccc357fc1d1df4e285aa7ab659857a667ac1502edf2e61c",
    ),
    (
        "mm_ipolate.mata",
        "9ef50c961a53464d808d55535e2f9c90038f669ee8eeffa541367bf88d57d089",
    ),
    (
        "mm_iqrange.mata",
        "4dfa3c3fd6d7cfafb3914f087ecd6fe63a990ac8290021f8a4f2662101808e2d",
    ),
    (
        "mm_isconstant.mata",
        "2efbe9ee262a2086572846c8d1c6f2e1d0d16a4d9be9b4f3605404b760916c2c",
    ),
    (
        "mm_jk.mata",
        "195aac04072a951067131d3a387eb04aa6d5ae0cd5bc597cf80ddb7339a56344",
    ),
    (
        "mm_jumble2.mata",
        "bb8ba9e657c6f9d278364068fcaabe1eb3c892322cc337550c7495dfe5f1403c",
    ),
    (
        "mm_kern.mata",
        "28bb069348daf30fff4ea13b4026f97c748d6885ebd1863273d5c2dc0d316d27",
    ),
    (
        "mm_linbin.mata",
        "20d12477314b0da6493f1759278df3dd43425cc24535aa176bd95050930846a5",
    ),
    (
        "mm_linbin2.mata",
        "a8235acbf6aa4edca07adb5cd9cb3ca2614f6090b35a3074b4e79711528d15bd",
    ),
    (
        "mm_locate.mata",
        "2983e2b75a6b993c9ec1451edfce766e58c0266608cb0abd1828c60a3ebd0ee7",
    ),
    (
        "mm_loclin.mata",
        "43b5298ee6565c6a1fc960693b627b24cf6c6dc48826f28e88b848d9d2f37f79",
    ),
    (
        "mm_ls.mata",
        "754ee702856fb65ba0a12954cf19374664dcd525df93c093231462f7e09d2abe",
    ),
    (
        "mm_makegrid.mata",
        "3b51294ace657cb7e95cad569870597b02884d1eb308f5adbbc93448d5a2000b",
    ),
    (
        "mm_matlist.mata",
        "cf9d59464e6422541f38a7372b941a69cfba04d5c6ebb5824c4f279aafd5a21f",
    ),
    (
        "mm_median.mata",
        "945530be399b69cc3ae921ee81ab6b349dc1b619bd3ec7815d49b6db02ceaf53",
    ),
    (
        "mm_mgof.mata",
        "2cc565f2210302f933fcf9a6a40ae4097a2ccfde4f07ba5aefa5eaf02c8d9929",
    ),
    (
        "mm_minim.mata",
        "4f0a422e5d2305d2323fb5600b11c9c3792767cf3dda3d19573f77e7200569e7",
    ),
    (
        "mm_mloc.mata",
        "3e5d0daa143660aa2399b55d3d57cab7aa528ea5b5d8cbdde807f34f6d222c34",
    ),
    (
        "mm_mse.mata",
        "8a30befd5efb62b4a36b4d7d4db89b4dd1b4a8d7d610b9870cf5f6fd51fb8874",
    ),
    (
        "mm_nobs.mata",
        "ad5b4449d4e53d79c0051a03b91aad964bcba734d2bf2258b1afa40e27da1a34",
    ),
    (
        "mm_nrroot.mata",
        "4c1571052f4498b765a07d8bb5d3381a2737a37957973affafb17ef90497dc67",
    ),
    (
        "mm_nunique.mata",
        "408d2d804847a2d2c6351136fb602e4de938646bcab46671ceb69f9e4d069488",
    ),
    (
        "mm_outsheet.mata",
        "a4b4c9ed61ec0a186467f97ecda9d301ce9f100c84b1df1e6a2df6bc6c006767",
    ),
    (
        "mm_panels.mata",
        "f773537b06c398bc6356a3e6e44728d24e9cec5024bb594b819a54925ff0ef58",
    ),
    (
        "mm_pieces.mata",
        "906b94ed6df323752ee2c14ad2097c08dd65fd9f0010a5d0c8fbc6370a674718",
    ),
    (
        "mm_plot.mata",
        "0c1f26520e928f31cd2ec1ef9d8eda864b67abb7d86d5cf0bef530fd5537d293",
    ),
    (
        "mm_polint.mata",
        "1d5aabf17698484beb0490e88cfb5df67666fa8d9d2535b1ba5126482314d3e2",
    ),
    (
        "mm_posof.mata",
        "e0466f791f1b2b9e271b5f58dffa0a112da0894a093c1021c1f38eabcb8cd1cc",
    ),
    (
        "mm_prod.mata",
        "79621e1047e219a4c6fa309c6af90d4b5c095874cf3f05e2ce2d4fe16ef6869a",
    ),
    (
        "mm_qr.mata",
        "db8c423a6d7e75f2c77dfa49f54a9244ca0d41a2ea4ac7dd959112293c87dfb2",
    ),
    (
        "mm_quantile.mata",
        "17dd062c48ad6bd0ec70df356dbb1ab9ba4a8d036eb35fbc6dc5685b9a086958",
    ),
    (
        "mm_ranks.mata",
        "1249966ad593bec5ac01d7ed330bb08be528bc4e739d16bcb6347d545a564d97",
    ),
    (
        "mm_rbinomial.mata",
        "5170af712b0f1c0fd6c56ce03d9b42b51a5418dae3be2b164ebf5820347208a8",
    ),
    (
        "mm_read_csv.mata",
        "cb1aa9a1692392111900b2e4dbafbee529258ea18b8436493b8b0938f0461de9",
    ),
    (
        "mm_realofstr.mata",
        "ed7ce5a0e4d407875585d7032b177daaaf7459709d429f7f1d0c88fa53bfec86",
    ),
    (
        "mm_regexr.mata",
        "f656c6571ca5b7bbef0dba99b47a1d649ed024b6037ebce5293aaa0d742a3465",
    ),
    (
        "mm_relrank.mata",
        "ba07a886b26f8a28825c61d136a85b2493965aac5068fee65979129d652ac644",
    ),
    (
        "mm_root.mata",
        "72aa7cc86ca2dabe18c9baf8e1162a911a35ef7125c3f267db634ff3c80ed542",
    ),
    (
        "mm_sample.mata",
        "db8bb9625d3cbf2e2a2d9c7e4fd2c69fb6589053b700db8c4de2a267e414c396",
    ),
    (
        "mm_seq.mata",
        "0371db0f2e3e08d404dbd525283f67626cc37737595ba001336433a73b0afde6",
    ),
    (
        "mm_sort.mata",
        "3d07ce24ac067fbf84a2c24e4ddf288d8a5ed72020fe29f87b8e1f274a5dd174",
    ),
    (
        "mm_sqrt.mata",
        "32061ee5eb4754c21ab0c72725551cfd4798eb1bf87ef1e4a05afe89e077447b",
    ),
    (
        "mm_srswor.mata",
        "fd1f176dd91b9174de22ed5cac39291a18a19945b84cd152f656219e84263497",
    ),
    (
        "mm_srswr.mata",
        "3cf2d3e2af3d70f29b4116e0e8c15bdba7b7cc68f4ed16a521de44e27906a664",
    ),
    (
        "mm_strexpand.mata",
        "87fb3b4d48c2c2ca476e93b9542ed65f91b7ab93bde7f752501babde1f1acf02",
    ),
    (
        "mm_subset.mata",
        "ac5a319e1d737785ccb6b09b6535903ddcc88f055d1b93ba8faabaacd1fd9496",
    ),
    (
        "mm_unorder2.mata",
        "687634b75b3b524783abb5edb053b90d3564fc8f90d24c59054cabfca0f26d1b",
    ),
    (
        "mm_upswor.mata",
        "5643dbf4f3cb96b9ae91fdd38a2defc4853d3a7524b3aaddef0bd1d3c15f13ae",
    ),
    (
        "mm_upswr.mata",
        "7eb4f2a1e6b5053b5487e4f45ea66a7250b707a6df9a563786a2cf72c0e97e08",
    ),
    (
        "mm_variance0.mata",
        "edd00dd34265b2b76d035c51b45c3127a38e49304576d28154bdedb0c5b076d8",
    ),
    (
        "mm_version.mata",
        "c64afc24202919e947eac57f724d2f8486b93fd85c12d64cf5d2d53d49346bb7",
    ),
    (
        "mm_wbal.mata",
        "ede959429eb6de9bb97e9adf6ddf23acf02d22265cf2fdf0b92f13716add21d1",
    ),
    (
        "mm_which.mata",
        "6c7bf38f0889b8edae0987e4da7aabda20055c9b78537711d0c38f05ad0d6552",
    ),
];
const BOOTTEST_MEMBERS: &[(&str, &str)] = &[
    (
        "artest.ado",
        "ad2c828dece5adca0fedb2f33829d529e275b75b3fa19aa4aae6a15165dceda9",
    ),
    (
        "boottest.ado",
        "c5a452b60b9c6187a7e811ea582315a07ad6ac4312a1faa636179ea389ec76e2",
    ),
    (
        "boottest.mata",
        "6e22e55e62f4fb909fb129f8d5e496c65d3edf48c8f13430044630356e946be9",
    ),
    (
        "scoretest.ado",
        "99a6d93e29c4ddc511edef97f00feb232455d49c3306eb420675c4ababd83868",
    ),
    (
        "waldtest.ado",
        "5cf0b142d12b99fd68ff18fd0ead96e8caba8843c8d0f450fc4210d28670ea9c",
    ),
];
const CSDID_MEMBERS: &[(&str, &str)] = &[
    (
        "_gcsgvar.ado",
        "a76f772ffe18f0322faa7b491e234b3404f572b74739f0742a465c44777a355d",
    ),
    (
        "csdid.ado",
        "2cd3b036552d837262f8323bb6541658ad5a5bfab5f383c29982be058f66d2b2",
    ),
    (
        "csdid_estat.ado",
        "be037cb115ceb25d16cb3f458764a5a5a1274175207c30d8024362426c1539a4",
    ),
    (
        "csdid_plot.ado",
        "7110521d34b85a675e573818e77400e16916de0107d9478725547df5905f4b72",
    ),
    (
        "csdid_rif.ado",
        "b346448dd6c302aab8c750ad0e708a0e913c364942defd43f4a45bcfa0cd691b",
    ),
    (
        "csdid_stats.ado",
        "48173669480ab6e48f090aa9f112a518161c227e38d9eb65f3e59d18b6b2d4b9",
    ),
    (
        "csdid_table.ado",
        "6efaac3e8aee1092c7033dc97625d41ed605892bd4585f26d626afbe33388a88",
    ),
    (
        "csgvar.ado",
        "2e60efafe102201230e94b459cd8a130fd2c78b125bc72698d7f4c68673819c0",
    ),
    (
        "tsvmat.ado",
        "cdc9476da5809d2a3c31ad8bfc249347949702fbeaf7698fe2c6ab69da72140f",
    ),
];
const DRDID_MEMBERS: &[(&str, &str)] = &[
    (
        "_gmm_dripw.ado",
        "33f38f393b0124eeb5a871e9fbcb1b45a660c85f173d02375771516b1cb64068",
    ),
    (
        "_gmm_regipw.ado",
        "d90e3b0af56ac7c0795e00506ef40549a66db664d81884aa6e75eba3d522f60a",
    ),
    (
        "_gmm_repeated.ado",
        "f7af5faf9ecdfbc47b70a33ece573354e0b8788b2e7587f85fb3b2d181cb1528",
    ),
    (
        "_het_did_gmm.ado",
        "a410955086ccfbec101810964e2cc2c6ff27f337e1d5dcf6274c2805e52d3a56",
    ),
    (
        "drdid.ado",
        "edee33ec399e39f882b3ec5e5a802f73ced4caeaef67c446943dc114b8c2159a",
    ),
    (
        "drdid_display.ado",
        "879952ae087e283313df30abbbe944a01d097cecc9859376b0d90a42afe27bce",
    ),
    (
        "drdid_predict.ado",
        "056ec27bdf271589b474c580843f4318d49528af7e13b473e719d7581102a17c",
    ),
];
const DID_IMPUTATION_MEMBERS: &[(&str, &str)] = &[
    (
        "did_imputation.ado",
        "107d923b53375b88fc88044f7e56fd4853a76e2e3901abcc7277e16138a944e7",
    ),
    (
        "event_plot.ado",
        "35c90de3d74779bf2c33cb224911f2eb3eb9cadbf33ea761c092f0170d92a3d0",
    ),
];
const EVENTSTUDYINTERACT_MEMBERS: &[(&str, &str)] = &[(
    "eventstudyinteract.ado",
    "dcf01a334702e76254527beff4dac522fef8664327fe505121fca8651e7c04e9",
)];
const IVCRC_MEMBERS: &[(&str, &str)] = &[
    (
        "_ivcrc_estimator.ado",
        "6a3709f4882d8a533ae3807456bcd04ee01b2ff3b2b58cd115081f652f5b1e58",
    ),
    (
        "ivcrc.ado",
        "aa8036c177b23445a1b0b68f8ba868d1f83b791eae7157eb7fb91cfaf6b5e107",
    ),
];
const RDPERM_MEMBERS: &[(&str, &str)] = &[(
    "rdperm.ado",
    "5efd620ddbfe0466e0f104597efdc88743520d21014f9110a67df4360d48702f",
)];
const REGSENSITIVITY_MEMBERS: &[(&str, &str)] = &[
    (
        "_regsen_breakfront_plot.ado",
        "feb009d48b5da7bf29ce2648d0e063958f29a7f2c6454657a5e558b85dcb495a",
    ),
    (
        "_regsen_display.ado",
        "3609ec75b6b322fa9db1522473480d08c97429be37182b9805017d5b18ae2366",
    ),
    (
        "_regsen_idset_plot.ado",
        "10ef1f529028d9b465d1c04c7415de09b70613d6bea2c7ff7e1d50821adccbaa",
    ),
    (
        "_regsen_write_scalar_table.ado",
        "98a01278ecaebcfbc3cc00d24c15a49f0416d981678b668f313713097c6bc352",
    ),
    (
        "_regsen_write_table_header.ado",
        "6c73bf5fc122e59ddd3637f5365912b3e1c94254200798986d253447dd9025f5",
    ),
    (
        "_regsen_write_tuples.ado",
        "472dfd2878b985c30b0cdb5e59c83aa37ab215f60fc91a52271f5fae0bb392b2",
    ),
    (
        "regsen.ado",
        "6be11741dac2c3f506e680027fdf137f00d4c707844268b84d864e6010f88c3b",
    ),
    (
        "regsensitivity.ado",
        "be21b17eec346b076e27fc9a04feb61b2c76f8c030ff017d0759d5e0c135c986",
    ),
];
const SDID_MEMBERS: &[(&str, &str)] = &[(
    "sdid.ado",
    "bc3e5097c7d23c3142e0b08fc7024fc87d02a5675f9abb25bc19f2221f40a8a0",
)];
const SDID_EVENT_MEMBERS: &[(&str, &str)] = &[(
    "sdid_event.ado",
    "3fd1047a48c0c6d3d98e2c34a40b7c4e39965c50b78aeb1eb503186c4c81aac5",
)];
const SREG_MEMBERS: &[(&str, &str)] = &[
    (
        "sreg.ado",
        "2efebf5f391dd11c478e92e2b14afe56165991832bdfd890b2f894561550d399",
    ),
    (
        "sreg_mata.mata",
        "84b94d5a0e84a08d8b7b29dd8b2b0f046835513dd293d1b2f48f2e2426c5b981",
    ),
    (
        "sreg_rgen.ado",
        "38e3519a87156d588ac132ab25d0880ec6c5ea031d3c52ce8b3a62aeec15b07f",
    ),
    (
        "sreg_rgen.mata",
        "8c24869dfbf4a02eaafe56e05774aae818d9aa343ae522676a738d3a26b52854",
    ),
    (
        "sregplot.ado",
        "f59ceef5b503f2d3608e1cfb85e21748f03cc3ebbdac59e41980aa3cb5603a8e",
    ),
];
const DID_MULTIPLEGT_DYN_MEMBERS: &[(&str, &str)] = &[(
    "did_multiplegt_dyn.ado",
    "e70c37c17cf1861c57abef8a3c0d371b1275d8b56e69b541809a9f4bd4747486",
)];
const WEAKIVTEST_MEMBERS: &[(&str, &str)] = &[(
    "weakivtest.ado",
    "3481ac568bbd0c8f8ecd29d1e3e7e947459853c44da97def10a7a612112c0bdc",
)];
const IEBALTAB_MEMBERS: &[(&str, &str)] = &[(
    "iebaltab.ado",
    "3c687ab5192dd36f0bc1fb0dd53c0bb44fd5dc969297d1c0a23e0e0c4b6b37af",
)];
const RWOLF2_MEMBERS: &[(&str, &str)] = &[(
    "rwolf2.ado",
    "22bee24be8099b7a3f52b2da431524e082f80364ec8c2f37f233243b4236fe3e",
)];
const COLRSPACE_MEMBERS: &[(&str, &str)] = &[
    (
        "colrspace.sthlp",
        "7206b098487882575836b009c3ea30e1c2a9041285dec628f886456cc7a89054",
    ),
    (
        "colrspace_library_generators.sthlp",
        "e8b0fce54052441ad83cfa4fc91ce1d8d07bfef1cad875aec2e93ee59bc98953",
    ),
    (
        "colrspace_library_lsmaps.sthlp",
        "d456faadce5bf0f741d06186f357518104a335bff5b0c0a9ea7c493ca583b6cc",
    ),
    (
        "colrspace_library_namedcolors.sthlp",
        "a4a37fba4fb2acd7e445ab63d7124af2b6e5ff237818470d35e6e8cc6635d271",
    ),
    (
        "colrspace_library_palettes.sthlp",
        "e32893087947f8af44889a5361af8fc9fe34d66402932e5fddb4a11f9abd3cad",
    ),
    (
        "colrspace_library_rgbmaps.sthlp",
        "dddef3974eb1103cdde801a200a15ff98209560af133439200ba7b9500b07fa2",
    ),
    (
        "colrspace_source.sthlp",
        "0acdc717d60ae716fb4e812506b58eae2a8e1ed5ff554374c0ca4e15e3a30d42",
    ),
];
const XTABOND2_MEMBERS: &[(&str, &str)] = &[
    (
        "xtabond2.ado",
        "96a18e5a541b223ed20edf9301eddc4f6688d15cd38385325d910da13abfa66e",
    ),
    (
        "xtab2_p.ado",
        "f8366e5a906387320451c1c1490d1f8a647772b591a8225cdbba3dbe3979bca3",
    ),
    (
        "xtabond2.mata",
        "2a97bd6bc9e5ae3ca1f9346f7093d9cd16497029bd16b2598cdc8401b9268ba9",
    ),
    (
        "xtabond2.hlp",
        "5e3f02ab31aa177003cf3a42d77c7b7f6218debcd229bfe3eee9ece58c3b81c1",
    ),
];
const CMP_MEMBERS: &[(&str, &str)] = &[
    (
        "cmp.ado",
        "b7f0240a4716cf1789f190a56090da3ac6ec6b2726cbccb56711d8a658c19ad8",
    ),
    (
        "cmp_clear.ado",
        "d62851f1cdfaf31655192b5517cc76a086e32e92ca21a2a474e9db9fb655317f",
    ),
    (
        "cmp_p.ado",
        "9a7111428c498c6a3dde15d3b7672fd0591e434d9b59a8e076fffbc09bcbc672",
    ),
    (
        "cmp.mata",
        "4e27b0bc527904eb6376562985b9f19a8be4e70e6e1a63a55b5f0f17dae726c9",
    ),
    (
        "cmp.sthlp",
        "3db13e4a9a5fa52388c1f87a61a869b4dac313e9fcac6a038d94899cfb07af59",
    ),
];
const PALETTES_MEMBERS: &[(&str, &str)] = &[
    (
        "colorcheck.ado",
        "c61583d61a9bcb807f888da649f978949789ca8eaf03c69a8765775cb66f369d",
    ),
    (
        "colorpalette.ado",
        "ae77fb837573c7547a6f19a9521be9d20f27ef31947694487b05177c3eb7cf63",
    ),
    (
        "colorpalette9.ado",
        "e70e18262a5515ed4f715de0eba25ec48eb26c77d59129090dbcecd7e3335728",
    ),
    (
        "linepalette.ado",
        "8a30f15f6cf5389f6b79c202f7b18334239f7411dd2ec56b0ceb892df751cbd0",
    ),
    (
        "symbolpalette.ado",
        "9b55c3cd37f056d5fa12ee396483a83dac2ccb50315128d848647825823747e5",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// A session confined to `<base>/work` that may use the ado directories beneath `ado`, with
    /// the package `demo` in `work/pkg`.
    #[cfg(unix)]
    fn confined_with_ado(base: &Path, ado: &Path) -> (StataSession, WorkspaceRootPolicy) {
        let pkg = base.join("work/pkg");
        fs::create_dir_all(&pkg).unwrap();
        fs::write(pkg.join("demo.pkg"), "v 3\nd 'DEMO'\nf demo.ado\ne\n").unwrap();
        fs::write(pkg.join("demo.ado"), "program define demo\nend\n").unwrap();
        let sysdirs = AdoSysdirs::from_ado_root(ado);
        let mut policy = WorkspaceRootPolicy::confined(base.join("work")).unwrap();
        policy.grant_ado_dirs(
            [&sysdirs.personal, &sysdirs.plus, &sysdirs.oldplace]
                .into_iter()
                .filter_map(|dir| dir.as_deref()),
        );
        let mut session = StataSession::new(base.join("work"));
        session.set_ignore_ambient_pkg_env(true);
        session.set_ado_sysdirs(sysdirs);
        session.set_workspace_policy(policy.clone());
        (session, policy)
    }

    #[cfg(unix)]
    fn rc(session: &mut StataSession, code: &str) -> i32 {
        session.eval(code).map_or_else(|err| err.rc(), |_| 0)
    }

    #[cfg(unix)]
    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    /// Links inside the ado directory that lead to places the session may otherwise write (a file
    /// the user picked, the workspace) are refused, not installed through.
    #[cfg(unix)]
    #[test]
    fn confined_package_commands_never_change_what_a_link_in_plus_names() {
        use std::os::unix::fs::symlink;

        const INSTALL: &str = "net install demo, from(pkg) replace";
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        let (ado, sub, outside) = (
            base.join("home/ado"),
            base.join("work/sub"),
            base.join("outside"),
        );
        let plus = ado.join("plus");
        for dir in [&sub, &outside, &plus.join("d")] {
            fs::create_dir_all(dir).unwrap();
        }
        let picked = outside.join("picked.do");
        fs::write(&picked, "mine\n").unwrap();
        let (mut session, mut policy) = confined_with_ado(&base, &ado);
        policy.grant_file(&picked).unwrap();
        session.set_workspace_policy(policy);
        let untouched = |what: &str| {
            assert_eq!(fs::read_to_string(&picked).unwrap(), "mine\n", "{what}");
            assert_eq!(names_in(&outside), ["picked.do"], "{what}");
        };

        for link in ["d/demo.ado", LEDGER_FILE, "../.plus.rustata-pkg.lock"] {
            let link = plus.join(link);
            let _ = fs::remove_file(&link);
            symlink(&picked, &link).unwrap();
            assert_eq!(rc(&mut session, INSTALL), 603, "{}", link.display());
            untouched(&link.display().to_string());
            fs::remove_file(&link).unwrap();
        }
        // Uninstalling a file since replaced by a link removes the link.
        assert_eq!(rc(&mut session, INSTALL), 0);
        fs::remove_file(plus.join("d/demo.ado")).unwrap();
        symlink(&picked, plus.join("d/demo.ado")).unwrap();
        assert_eq!(rc(&mut session, "ado uninstall demo"), 0);
        assert!(names_in(&plus.join("d")).is_empty());
        untouched("uninstall");

        // A letter directory linked into the workspace.
        assert_eq!(rc(&mut session, INSTALL), 0);
        fs::rename(plus.join("d/demo.ado"), sub.join("demo.ado")).unwrap();
        fs::remove_dir(plus.join("d")).unwrap();
        symlink(&sub, plus.join("d")).unwrap();
        for code in [INSTALL, "ado uninstall demo"] {
            assert_eq!(rc(&mut session, code), 603, "{code}");
            assert_eq!(names_in(&sub), ["demo.ado"], "{code}");
        }

        // Swapped in after the plan was made.
        fs::remove_file(plus.join("d")).unwrap();
        fs::create_dir(plus.join("d")).unwrap();
        for target in [&sub, &outside] {
            let dirs = CommitDirs::new(&session);
            fs::remove_dir(plus.join("d")).unwrap();
            symlink(target, plus.join("d")).unwrap();
            let raced = dirs.write_new_file(&plus.join("d/raced.ado"), b"x");
            assert!(raced.is_err() && !target.join("raced.ado").exists());
            fs::remove_file(plus.join("d")).unwrap();
            fs::create_dir(plus.join("d")).unwrap();
        }
        untouched("race");
    }

    /// No package command reads, locks or changes a StataCorp installation, even one inside the
    /// workspace, reached by its own name, through a link or as `PLUS`.
    #[cfg(unix)]
    #[test]
    fn package_commands_never_use_a_stata_installation() {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        let ado = base.join("home/ado");
        fs::create_dir_all(ado.join("plus")).unwrap();
        let (mut app, _) = confined_with_ado(&base, &ado);
        let mut cli = StataSession::new(base.join("work"));
        cli.set_ignore_ambient_pkg_env(true);
        cli.set_ado_sysdirs(AdoSysdirs::from_ado_root(&ado));

        // An installed package, moved to where a Stata installation would keep it.
        assert_eq!(rc(&mut app, "net install demo, from(pkg)"), 0);
        let stata = base.join("work/stata19");
        fs::create_dir_all(stata.join("ado")).unwrap();
        fs::write(stata.join("stata-se"), b"").unwrap();
        fs::rename(ado.join("plus"), stata.join("ado/base")).unwrap();
        std::os::unix::fs::symlink(stata.join("ado/base"), base.join("work/linked")).unwrap();
        std::os::unix::fs::symlink(stata.join("ado/new"), base.join("work/dangling")).unwrap();
        let listing = || {
            ["", "ado", "ado/base", "ado/base/d"].map(|dir| {
                let dir = stata.join(dir);
                names_in(&dir)
            })
        };
        let before = listing();
        let ledger = fs::read(stata.join("ado/base").join(LEDGER_FILE)).unwrap();
        for session in [&mut app, &mut cli] {
            for code in [
                r#"ado dir, from("stata19/ado/base")"#,
                r#"ado describe demo, from("stata19/ado/base")"#,
                r#"ado uninstall demo, from("stata19/ado/base")"#,
                r#"ado uninstall demo, from("linked")"#,
                "net set ado \"stata19/ado/base\"\nnet install demo, from(pkg) replace",
                "net set ado \"stata19/ado/new\"\nnet install demo, from(pkg) replace",
                // Directories that do not exist yet, by ways that lead into the installation.
                "net set ado \"linked/new\"\nnet install demo, from(pkg) replace",
                "net set ado \"linked/../new\"\nnet install demo, from(pkg) replace",
                "net set ado \"missing/../linked/new\"\nnet install demo, from(pkg) replace",
                r#"ado uninstall demo, from("linked/new")"#,
                r#"ado dir, from("dangling/")"#,
                "net set ado \"dangling/.\"\nnet install demo, from(pkg) replace",
            ] {
                assert_eq!(rc(session, code), 603, "{code}");
                assert_eq!(listing(), before, "{code}");
            }
            assert!(!base.join("work/.dangling.rustata-pkg.lock").exists());
        }
        let after = fs::read(stata.join("ado/base").join(LEDGER_FILE)).unwrap();
        assert_eq!(after, ledger);
    }

    /// Uninstalling never deletes through a letter directory that is a link, on the command line
    /// either.
    #[cfg(unix)]
    #[test]
    fn unconfined_uninstall_refuses_a_linked_letter_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        let ado = base.join("ado");
        fs::create_dir_all(ado.join("plus")).unwrap();
        // For the package in `work/pkg` alone.
        drop(confined_with_ado(&base, &ado));
        let mut cli = StataSession::new(base.join("work"));
        cli.set_ignore_ambient_pkg_env(true);
        cli.set_ado_sysdirs(AdoSysdirs::from_ado_root(&ado));
        assert_eq!(rc(&mut cli, "net install demo, from(pkg)"), 0);
        let (letter, elsewhere) = (ado.join("plus/d"), base.join("elsewhere"));
        fs::rename(&letter, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &letter).unwrap();
        assert_eq!(rc(&mut cli, "ado uninstall demo"), 603);
        assert_eq!(names_in(&elsewhere), ["demo.ado"]);
    }

    /// The app locks the same file as the command line wherever it installs, so that the two
    /// never change one ledger at the same time.
    #[cfg(unix)]
    #[test]
    fn confined_and_unconfined_sessions_share_the_install_lock() {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        // `PLUS` is the user's link to another disk.
        let (ado, disk) = (base.join("home/ado"), base.join("disk/packages"));
        fs::create_dir_all(&ado).unwrap();
        fs::create_dir_all(&disk).unwrap();
        std::os::unix::fs::symlink(&disk, ado.join("plus")).unwrap();
        let (mut app, _) = confined_with_ado(&base, &ado);
        let mut cli = StataSession::new(base.join("work"));
        cli.set_ignore_ambient_pkg_env(true);
        cli.set_ado_sysdirs(AdoSysdirs::from_ado_root(&ado));

        for (setting, lock) in [
            ("PLUS", "disk/.packages.rustata-pkg.lock"),
            ("OLDPLACE", "home/.ado.rustata-pkg.lock"),
        ] {
            let lock = base.join(lock);
            for session in [&mut app, &mut cli] {
                let _ = fs::remove_file(&lock);
                let code = format!("net set ado {setting}\nnet install demo, from(pkg) replace");
                assert_eq!(rc(session, &code), 0, "{setting}");
                assert!(lock.is_file(), "{setting}");
            }
        }
        assert!(disk.join("d/demo.ado").is_file());
        assert!(!disk.join(".rustata-pkg.lock").exists());
        assert!(!ado.join(".rustata-pkg.lock").exists());
        // Autoloaded through the link, too.
        assert_eq!(rc(&mut app, "demo"), 0);

        // Beside a directory whose parent the user may not write, both lock inside it. (Root may
        // write everywhere, and locks beside it.)
        use std::os::unix::fs::PermissionsExt as _;
        let parent = disk.parent().unwrap();
        let locks = [
            parent.join(".packages.rustata-pkg.lock"),
            disk.join(".rustata-pkg.lock"),
        ];
        let used = [&mut app, &mut cli].map(|session| {
            for lock in &locks {
                let _ = fs::remove_file(lock);
            }
            fs::set_permissions(parent, fs::Permissions::from_mode(0o555)).unwrap();
            let rc = rc(
                session,
                "net set ado PLUS\nnet install demo, from(pkg) replace",
            );
            fs::set_permissions(parent, fs::Permissions::from_mode(0o755)).unwrap();
            (rc, locks.each_ref().map(|lock| lock.is_file()))
        });
        assert_eq!(used[0], used[1]);
        assert!(matches!(used[0], (0, [false, true] | [true, false])));
    }

    #[test]
    fn builtin_catalog_validates_and_round_trips_through_json() {
        let catalog = builtin_manifest();
        catalog.validate().expect("valid catalog");
        for name in REQUIRED_WAVE2_PACKAGES {
            let package = catalog
                .package(name)
                .unwrap_or_else(|| panic!("{name} pinned"));
            assert_eq!(package.kind, PackageKind::PureSource, "{name}");
        }
        for companion in NATIVE_COMPANIONS {
            let package = catalog.package(companion.package).expect("companion");
            assert_eq!(package.kind, PackageKind::NativeCompanion);
            assert_eq!(package.bundle_license, None);
            for (member, command) in package.members.iter().zip(companion.commands) {
                let source = companion_header_source(command, companion.version);
                assert_eq!(
                    member.sha256.as_deref(),
                    Some(source_sha256_hex(source.as_bytes()).as_str())
                );
            }
        }
        let json = catalog.to_json_pretty();
        assert!(json.contains("\"bundle_license\"") && json.contains("\"dependency_license\""));
        assert_eq!(&MirrorManifest::from_json(&json).expect("parses"), catalog);
    }

    #[test]
    fn manifest_validation_rejects_unsafe_or_ambiguous_entries() {
        let base = |member: &str| {
            format!(
                r#"{{"schema":"{MANIFEST_SCHEMA}","packages":[{{"name":"demo","version":"1","source":"s","bundle_license":null,"dependency_license":"MIT","kind":"pure_source","members":[{member}]}}]}}"#
            )
        };
        assert!(MirrorManifest::from_json(&base(r#"{"file":"demo.ado"}"#)).is_ok());
        for bad in [
            r#"{"file":"../demo.ado"}"#,
            r#"{"file":"demo.ado","path":"../x/demo.ado"}"#,
            r#"{"file":"demo.ado","path":"/abs/demo.ado"}"#,
            r#"{"file":"demo.ado","sha256":"xyz"}"#,
            r#"{"file":"demo.ado"},{"file":"demo.ado"}"#,
            r#"{"file":"demo.ado","unknown":1}"#,
        ] {
            assert!(MirrorManifest::from_json(&base(bad)).is_err(), "{bad}");
        }
        assert!(
            MirrorManifest::from_json(r#"{"schema":"other/1","packages":[]}"#).is_err(),
            "schema must match"
        );
    }

    #[test]
    fn pkg_files_parse_members_dates_and_platform_lines() {
        let pkg = parse_pkg_file(
            "v 3\nd 'DEMO': demo package\nd Distribution-Date: 20260101\nf demo.ado\nF sub/demo.sthlp\na demo.dta\ng LINUX64 demo.plugin\ne\n",
        );
        assert_eq!(pkg.files, ["demo.ado", "sub/demo.sthlp"]);
        assert_eq!(pkg.ancillary, ["demo.dta"]);
        assert_eq!(pkg.distribution_date.as_deref(), Some("20260101"));
        assert_eq!(pkg.platform.len(), 1);
        let package = pkg.to_package("demo", "/tmp/x").expect("converts");
        assert_eq!(package.kind, PackageKind::OpaqueBinary);
        assert_eq!(package.member_path(&package.members[1]), "sub/demo.sthlp");
        let escaping = parse_pkg_file("f ../outside.ado\n");
        assert!(escaping.to_package("demo", "/tmp/x").is_err());
    }

    #[test]
    fn ledger_render_is_sorted_deterministic_and_round_trips() {
        let entry = |name: &str| LedgerEntry {
            source: "rustata-mirror:ssc".to_string(),
            pkg_file: format!("{name}.pkg"),
            date: "pinned".to_string(),
            descriptions: vec![format!("'{name}': demo")],
            files: vec![format!("{}/{name}.ado", letter_dir(name))],
            other: Vec::new(),
        };
        let a = Ledger {
            entries: vec![entry("zeta"), entry("alpha")],
        };
        let b = Ledger {
            entries: vec![entry("alpha"), entry("zeta")],
        };
        assert_eq!(a.render(), b.render());
        let text = a.render();
        assert!(text.starts_with("* 00000002\n"));
        assert!(text.find("N alpha.pkg").unwrap() < text.find("N zeta.pkg").unwrap());
        let parsed = Ledger::parse(&text);
        assert_eq!(parsed.render(), text);
        assert_eq!(
            parsed.find("[2]").map(|i| parsed.entries[i].name()),
            Some("zeta")
        );
        assert_eq!(
            parsed.find("ALPHA").map(|i| parsed.entries[i].name()),
            Some("alpha")
        );
    }

    #[test]
    fn mirror_root_precedence_letters_and_binary_detection() {
        use std::ffi::OsStr;
        assert_eq!(
            mirror_root_setting(Some(" /g "), Some(OsStr::new("/e"))),
            Some(MirrorRootSetting::Global("/g".to_string()))
        );
        assert_eq!(
            mirror_root_setting(Some("  "), Some(OsStr::new("/e"))),
            Some(MirrorRootSetting::Env(PathBuf::from("/e")))
        );
        assert_eq!(mirror_root_setting(None, Some(OsStr::new(""))), None);
        assert_eq!(letter_dir("Reghdfe.ado"), "r");
        assert_eq!(letter_dir("_gcsgvar.ado"), "_");
        assert_eq!(letter_dir("2sls.ado"), "_");
        for bin in ["x.plugin", "x.DLL", "x.so", "x.dylib", "lx.mlib", "x.mo"] {
            assert!(is_opaque_binary(bin), "{bin}");
        }
        for text in ["x.ado", "x.mata", "x.sthlp", "x.class", "soft.ado"] {
            assert!(!is_opaque_binary(text), "{text}");
        }
        assert!(is_remote("https://fmwww.bc.edu/repec/bocode/f"));
        assert!(is_remote("www.stata.com/users/vwiggins"));
        assert!(!is_remote("/tmp/mirror"));
    }

    #[test]
    fn companion_headers_parse_as_single_program_files() {
        for companion in NATIVE_COMPANIONS {
            for command in companion.commands {
                let source = companion_header_source(command, companion.version);
                assert!(source.starts_with(&format!("*! version {} ", companion.version)));
                let programs = crate::runtime::ado_loader::parse_ado_programs("companion", &source)
                    .expect("parses");
                assert_eq!(programs.len(), 1);
                assert_eq!(programs[0].name, *command);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    mod live_http_tests {
        use std::collections::BTreeMap;
        use std::io::{Read as _, Write as _};
        use std::net::{SocketAddr, TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};
        use std::thread::JoinHandle;

        use super::*;
        use crate::session::{
            MemoryFs, NETWORK_DENIED_RC, NetworkPolicy, RestrictedExecutionPolicy, StataScalar,
            WorkspaceRootPolicy,
        };

        #[derive(Clone)]
        struct MockResponse {
            status: u16,
            headers: Vec<(String, String)>,
            body: Vec<u8>,
        }

        impl MockResponse {
            fn ok(body: impl Into<Vec<u8>>) -> Self {
                Self {
                    status: 200,
                    headers: Vec::new(),
                    body: body.into(),
                }
            }

            fn redirect(location: impl Into<String>) -> Self {
                Self {
                    status: 302,
                    headers: vec![("Location".to_string(), location.into())],
                    body: Vec::new(),
                }
            }

            fn status(code: u16) -> Self {
                Self {
                    status: code,
                    headers: Vec::new(),
                    body: Vec::new(),
                }
            }
        }

        struct MockHttpServer {
            addr: SocketAddr,
            stop: Arc<AtomicBool>,
            requests: Arc<Mutex<Vec<String>>>,
            thread: Option<JoinHandle<()>>,
        }

        impl MockHttpServer {
            fn start(routes: BTreeMap<String, MockResponse>) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
                let addr = listener.local_addr().expect("local addr");
                let stop = Arc::new(AtomicBool::new(false));
                let requests = Arc::new(Mutex::new(Vec::new()));
                let stop_bg = Arc::clone(&stop);
                let reqs_bg = Arc::clone(&requests);
                let thread = std::thread::spawn(move || {
                    for stream in listener.incoming() {
                        if stop_bg.load(Ordering::Acquire) {
                            break;
                        }
                        let Ok(mut stream) = stream else {
                            continue;
                        };
                        let mut buf = [0u8; 4096];
                        let Ok(n) = stream.read(&mut buf) else {
                            continue;
                        };
                        if n == 0 {
                            continue;
                        }
                        let req_line = String::from_utf8_lossy(&buf[..n]);
                        let path = req_line
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/")
                            .to_string();
                        reqs_bg.lock().unwrap().push(path.clone());
                        let resp = routes
                            .get(&path)
                            .cloned()
                            .unwrap_or_else(|| MockResponse::status(404));
                        let reason = match resp.status {
                            200 => "OK",
                            302 => "Found",
                            404 => "Not Found",
                            500 => "Internal Server Error",
                            _ => "Status",
                        };
                        let has_cl = resp
                            .headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
                        let mut head = format!("HTTP/1.1 {} {reason}\r\n", resp.status);
                        for (k, v) in &resp.headers {
                            head.push_str(&format!("{k}: {v}\r\n"));
                        }
                        if !has_cl {
                            head.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
                        }
                        head.push_str("Connection: close\r\n\r\n");
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&resp.body);
                        let _ = stream.flush();
                    }
                });
                Self {
                    addr,
                    stop,
                    requests,
                    thread: Some(thread),
                }
            }

            fn base_url(&self) -> String {
                format!("http://{}", self.addr)
            }

            fn request_paths(&self) -> Vec<String> {
                self.requests.lock().unwrap().clone()
            }
        }

        impl Drop for MockHttpServer {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::Release);
                let _ = TcpStream::connect(self.addr);
                if let Some(handle) = self.thread.take() {
                    let _ = handle.join();
                }
            }
        }

        fn make_session(base: &Path) -> (StataSession, PathBuf, PathBuf) {
            let work = base.join("work");
            let plus = base.join("rustata_home").join("ado").join("plus");
            fs::create_dir_all(&work).unwrap();
            let mut session = StataSession::new(&work);
            session.set_ignore_ambient_pkg_env(true);
            session.set_ado_sysdirs(AdoSysdirs {
                personal: Some(base.join("rustata_home").join("ado").join("personal")),
                plus: Some(plus.clone()),
                oldplace: Some(base.join("rustata_home").join("ado")),
            });
            (session, work, plus)
        }

        fn rc_of(session: &mut StataSession, line: &str) -> i32 {
            session.eval(line).map_or_else(|err| err.rc(), |_| 0)
        }

        /// Return codes and files are those of Stata 19.5 with the same answers of a local server.
        #[test]
        fn copy_fetches_a_file_from_a_web_address() {
            let mut routes = BTreeMap::new();
            for path in ["/d/data.csv?recent=2", "/d/data.csv", "/moved/there.csv"] {
                routes.insert(path.to_string(), MockResponse::ok(format!("at {path}\r\n")));
            }
            routes.insert(
                "/old".to_string(),
                MockResponse::redirect("/moved/there.csv"),
            );
            routes.insert("/loop".to_string(), MockResponse::redirect("/loop"));
            routes.insert("/broken".to_string(), MockResponse::status(500));
            let mut short = MockResponse::ok("half");
            (short.headers).push(("Content-Length".to_string(), "100".to_string()));
            routes.insert("/short".to_string(), short);
            let server = MockHttpServer::start(routes);
            let url = server.base_url();
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, work, _) = make_session(&base);
            session.set_allow_loopback_http(true);
            fs::create_dir(work.join("sub")).unwrap();
            let read = |name: &str| fs::read_to_string(work.join(name)).ok();
            let mut copy = |args: &str| rc_of(&mut session, &format!("copy {args}"));

            let data = format!("\"{url}/d/data.csv\"");
            assert_eq!(
                copy(&format!("\"{url}/d/data.csv?recent=2\" \"c.csv\", replace")),
                0
            );
            assert_eq!(read("c.csv").unwrap(), "at /d/data.csv?recent=2\r\n");
            // A target that is in the way is refused before the server is asked.
            let asked = server.request_paths().len();
            for (args, rc) in [
                (format!("{data} c.csv"), 602),
                (format!("{data} sub"), 602),
                (format!("{data} sub, replace"), 608),
                (format!("{data} none/c.csv"), 603),
                (format!("\"{url}/\" sub/"), 602),
                (format!("{data} \"\""), 198),
                (format!("{data} new.csv, other"), 198),
                (format!("{data} \"{url}/new.csv\""), 633),
            ] {
                assert_eq!(copy(&args), rc, "{args}");
            }
            assert_eq!(server.request_paths().len(), asked);

            let upper = url.replace("http", "HTTP");
            assert_eq!(copy(&format!("{upper}/d/data.csv c.csv, text replace")), 0);
            assert_eq!(read("c.csv").unwrap(), "at /d/data.csv\n");
            assert_eq!(copy(&format!("{data} \"sub/\", public")), 0);
            assert_eq!(read("sub/data.csv").unwrap(), "at /d/data.csv\r\n");
            assert_eq!(copy(&format!("\"{url}/old\" .")), 0);
            assert_eq!(read("old").unwrap(), "at /moved/there.csv\r\n");
            #[cfg(unix)]
            {
                assert_eq!(copy(&format!("\"{url}/d/data.csv?recent=2\" sub/")), 0);
                assert!(read("sub/data.csv?recent=2").is_some());
            }

            // Unlike in Stata, the old file outlives a failed download, and half a file is none.
            for (path, rc) in [
                ("none", 601),
                ("broken", 679),
                ("loop", 679),
                ("short", 679),
            ] {
                let args = format!("\"{url}/{path}\" c.csv, replace");
                assert_eq!(copy(&args), rc, "{path}");
                assert_eq!(read("c.csv").unwrap(), "at /d/data.csv\n");
                assert_eq!(copy(&format!("\"{url}/{path}\" new.csv")), rc, "{path}");
                assert!(read("new.csv").is_none());
            }
            assert_eq!(copy("\"http://127.0.0.1:1/x.csv\" new.csv"), 677);
            assert_eq!(copy(&format!("\"{url}/a b.csv\" new.csv")), 669);
            assert_eq!(copy("\"http://\" new.csv"), 669);
            assert_eq!(copy("\"ftp://127.0.0.1/x.csv\" new.csv"), 199);
        }

        #[test]
        fn copy_from_the_web_keeps_to_the_network_policy() {
            let mut routes = BTreeMap::new();
            routes.insert("/x.csv".to_string(), MockResponse::ok("x"));
            for (from, to) in [
                ("/private", "http://10.0.0.1/x.csv"),
                ("/metadata", "http://169.254.169.254/x.csv"),
                ("/file", "file:///etc/hostname"),
            ] {
                routes.insert(from.to_string(), MockResponse::redirect(to));
            }
            let server = MockHttpServer::start(routes);
            let url = format!("{}/x.csv", server.base_url());
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, work, _) = make_session(&base);
            let line = format!("copy \"{url}\" x.csv");

            // Loopback only where it is allowed, other private addresses never.
            assert_eq!(rc_of(&mut session, &line), 631);
            for host in [
                "localhost",
                "10.0.0.1",
                "169.254.169.254",
                "[::1]",
                "192.168.1.1",
            ] {
                let line = format!("copy \"http://{host}/x.csv\" x.csv");
                assert_eq!(rc_of(&mut session, &line), 631, "{host}");
            }
            session.set_network_policy(NetworkPolicy::Offline);
            session.set_allow_loopback_http(true);
            let err = session.eval(&line).unwrap_err();
            assert_eq!(err.rc(), NETWORK_DENIED_RC);
            assert!(err.to_string().contains("downloads are disabled"), "{err}");
            assert!(server.request_paths().is_empty());

            session.set_network_policy(NetworkPolicy::Default);
            for path in ["private", "metadata", "file"] {
                let line = format!("copy \"{}/{path}\" x.csv", server.base_url());
                assert_ne!(rc_of(&mut session, &line), 0, "{path}");
            }
            assert!(!work.join("x.csv").exists());
            assert_eq!(rc_of(&mut session, &line), 0);

            // A confined session: off by default, never loopback, and no target outside.
            let asked = server.request_paths().len();
            session.set_workspace_policy(WorkspaceRootPolicy::confined(&work).unwrap());
            let replace = format!("{line}, replace");
            let err = session.eval(&replace).unwrap_err();
            assert!(err.to_string().contains("--allow-network"), "{err}");
            session.set_network_policy(NetworkPolicy::Allowed);
            let err = session.eval(&replace).unwrap_err();
            assert!(err.to_string().contains("refusing loopback"), "{err}");
            let outside = format!("copy \"{url}\" ../outside.csv");
            assert_eq!(rc_of(&mut session, &outside), 603);
            assert_eq!(server.request_paths().len(), asked);
        }

        /// Made-up data as `/d/good.dta`, and what goes wrong on other paths of the same server.
        fn dataset_server(base: &Path) -> MockHttpServer {
            let mut session = StataSession::new(base);
            let script = "set obs 8\ngen id = _n\ngen g = mod(_n, 2)\nlabel define yn 0 no 1 yes\n\
                label values g yn\nsave good.dta";
            session.run_script(script).unwrap();
            let good = fs::read(base.join("good.dta")).unwrap();
            let half = good[..good.len() / 2].to_vec();
            let mut short = MockResponse::ok(half.clone());
            let length = ("Content-Length".to_string(), good.len().to_string());
            short.headers.push(length);
            let whole = MockResponse::ok(good);
            let away = "http://WWW.Stata-Press.com./data/a.dta";
            let routes = [
                ("good.dta", whole.clone()),
                ("good.", whole.clone()),
                ("good.dta?x=1", whole.clone()),
                ("set.dta", whole),
                ("old.dta", MockResponse::redirect("/d/good.dta")),
                ("broken.dta", MockResponse::status(500)),
                ("short.dta", short),
                ("cut.dta", MockResponse::ok(half)),
                ("text.dta", MockResponse::ok("id,g\n1,2\n")),
                ("away.dta", MockResponse::redirect(away)),
            ];
            let routes = routes.map(|(name, answer)| (format!("/d/{name}"), answer));
            MockHttpServer::start(BTreeMap::from(routes))
        }

        /// The data in memory in a few words.
        fn in_memory(session: &StataSession) -> String {
            let data = session.dataset();
            let names = data.variables().iter().map(|var| var.name.as_str());
            format!(
                "{} {} {}",
                data.n_obs(),
                names.collect::<Vec<_>>().join(","),
                data.source_path().unwrap_or("-")
            )
        }

        /// Return codes and data are those of Stata 19.5 with the same answers of a local server,
        /// but for `ftp://`, the host that is refused, and a file that is cut off (r(612) there).
        #[test]
        fn use_opens_a_dataset_at_a_web_address() {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let server = dataset_server(&base);
            let url = server.base_url() + "/d";
            let (mut session, work, _) = make_session(&base);
            session.set_allow_loopback_http(true);
            let own = "clear\nset obs 4\ngen mine = _n\nsave keep, replace\nsummarize mine";
            for (line, rc, left) in [
                ("use \"@/good.dta\"", 0, "8 id,g @/good.dta"),
                ("use @/good, clear", 0, "8 id,g @/good.dta"),
                ("use \"@/good.dta?x=1\", clear", 0, "8 id,g @/good.dta?x=1"),
                ("use \"@/good.\", clear nol", 0, "8 id,g @/good."),
                ("use \"@/old\", replace", 0, "8 id,g @/old.dta"),
                (
                    "use g id using \"@/good\" if id > 6, clear",
                    0,
                    "2 id,g @/good.dta",
                ),
                (
                    "use \"@/good\" in 2/4, clear nolabel",
                    0,
                    "3 id,g @/good.dta",
                ),
                ("use nosuch using \"@/good\", clear", 111, "0  -"),
                ("use \"@/cut\", clear", 610, "0  -"),
                ("use \"@/text\", clear", 610, "0  -"),
                ("use \"@/none\", clear", 601, "4 mine keep.dta"),
                ("use \"@/broken\", clear", 679, "4 mine keep.dta"),
                ("use \"@/short\", clear", 679, "4 mine keep.dta"),
                ("use \"@/a b\", clear", 669, "4 mine keep.dta"),
                ("use \"@/away\", clear", 199, "4 mine keep.dta"),
                (
                    "use \"http://127.0.0.1:1/x\", clear",
                    677,
                    "4 mine keep.dta",
                ),
                ("use \"http://10.0.0.1/x\", clear", 631, "4 mine keep.dta"),
                ("use \"ftp://127.0.0.1/x\", clear", 199, "4 mine keep.dta"),
                ("save \"@/new.dta\", replace", 633, "4 mine keep.dta"),
                ("saveold \"@/new\", replace", 633, "4 mine keep.dta"),
            ] {
                session.run_script(own).unwrap();
                let line = line.replace('@', &url);
                assert_eq!(rc_of(&mut session, &line), rc, "{line}");
                assert_eq!(in_memory(&session), left.replace('@', &url), "{line}");
                let kept = session.r_returns().get_scalar("N");
                assert!(kept.is_some(), "{line}");
                assert!(!session.dataset().is_dirty(), "{line}");
            }

            session.run_script(own).unwrap();
            session.run_script("replace mine = 5 in 1").unwrap();
            let asked = server.request_paths().len();
            assert_eq!(rc_of(&mut session, &format!("use \"{url}/good\"")), 4);
            assert_eq!(server.request_paths().len(), asked);
            // There is no file to save the data to.
            let line = format!("use \"{url}/good\", clear");
            assert_eq!(rc_of(&mut session, &line), 0);
            assert_eq!(rc_of(&mut session, "save, replace"), 633);
            let files: Vec<_> = fs::read_dir(&work).unwrap().collect();
            assert_eq!(files.len(), 1, "{files:?}");
        }

        #[test]
        fn webuse_opens_datasets_from_the_address_that_was_set() {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let server = dataset_server(&base);
            let url = server.base_url() + "/d";
            let (mut session, work, _) = make_session(&base);
            session.set_allow_loopback_http(true);
            let prefix = |session: &StataSession| {
                let prefix = session.r_returns().get_macro("prefix");
                prefix.map(|text| text.to_string().replace(&url, "@"))
            };

            // Nobody is asked as long as no address is set.
            let err = session.eval("webuse good, clear").unwrap_err();
            assert_eq!(err.rc(), 199);
            assert!(err.to_string().contains("webuse set <address>"), "{err}");
            assert_eq!(rc_of(&mut session, "webuse query"), 0);
            assert_eq!(prefix(&session), None);
            for (address, shown) in [
                ("www.example.invalid", "http://www.example.invalid"),
                (
                    "\"https://example.invalid/a//\"",
                    "https://example.invalid/a/",
                ),
                ("ftp://example.invalid", "ftp://example.invalid"),
                ("@/a,b=1", "@/a,b=1"),
                ("@/a,/", "@/a,"),
                ("@/", "@"),
            ] {
                let line = format!("webuse set {}", address.replace('@', &url));
                assert_eq!(rc_of(&mut session, &line), 0, "{line}");
                assert_eq!(prefix(&session).as_deref(), Some(shown), "{line}");
            }
            for (line, rc) in [
                ("webuse set a b", 198),
                ("webuse set a, clear", 198),
                ("webuse set \"a\", clear", 198),
                ("webuse set a if 1", 198),
                ("webuse set https://www.stata-press.com/data", 199),
            ] {
                assert_eq!(rc_of(&mut session, line), rc, "{line}");
                assert_eq!(prefix(&session).as_deref(), Some("@"), "{line}");
            }
            for (line, rc) in [("webuse query x", 101), ("webuse query, clear", 198)] {
                assert_eq!(rc_of(&mut session, line), rc, "{line}");
                assert_eq!(prefix(&session), None, "{line}");
            }

            let own = "clear all\nmacro drop _all\nset obs 4\ngen mine = _n\nsave keep, replace\n\
                summarize mine";
            for (line, rc, left) in [
                ("webuse good", 0, "8 id,g @/good.dta"),
                ("webuse good, clear nolabel", 0, "8 id,g @/good.dta"),
                ("webuse good,nola", 0, "8 id,g @/good.dta"),
                ("webuse good., clear", 0, "8 id,g @/good."),
                ("webuse good, clear no", 198, "4 mine keep.dta"),
                ("webuse good if(id > 1), clear", 101, "4 mine keep.dta"),
                ("webuse good=1, clear", 101, "4 mine keep.dta"),
                ("webuse \"set\", clear", 0, "8 id,g @/set.dta"),
                ("webuse \"good.dta?x=1\"", 0, "8 id,g @/good.dta?x=1"),
                ("webuse none, clear", 601, "4 mine keep.dta"),
                ("webuse away, clear", 199, "4 mine keep.dta"),
                ("webuse \"a b\", clear", 669, "4 mine keep.dta"),
                ("webuse", 198, "4 mine keep.dta"),
                ("webuse \"\", clear", 198, "4 mine keep.dta"),
                ("webuse good id, clear", 198, "4 mine keep.dta"),
                ("webuse id using good, clear", 198, "4 mine keep.dta"),
                ("webuse good if id > 1, clear", 101, "4 mine keep.dta"),
                ("webuse good in 1/2, clear", 101, "4 mine keep.dta"),
                ("webuse good [fw=id], clear", 101, "4 mine keep.dta"),
                ("webuse good = 3, clear", 101, "4 mine keep.dta"),
                ("webuse good, replace", 198, "4 mine keep.dta"),
                ("webuse good, CLEAR", 198, "4 mine keep.dta"),
                ("webuse good, clear clear", 198, "4 mine keep.dta"),
                ("webus good, clear", 199, "4 mine keep.dta"),
            ] {
                session.run_script(own).unwrap();
                assert_eq!(rc_of(&mut session, line), rc, "{line}");
                assert_eq!(in_memory(&session), left.replace('@', &url), "{line}");
                assert!(session.r_returns().get_scalar("N").is_some(), "{line}");
            }
            session.run_script("replace mine = 5 in 1").unwrap();
            let asked = server.request_paths().len();
            assert_eq!(rc_of(&mut session, "webuse good"), 4);
            assert_eq!(server.request_paths().len(), asked);

            // Rustata has no address of its own to go back to.
            assert_eq!(rc_of(&mut session, "webuse set"), 0);
            assert_eq!(prefix(&session), None);
            assert_eq!(rc_of(&mut session, "webuse good, clear"), 199);

            // The user's own `webuse` runs instead, from a file or from a program.
            fs::write(work.join("webuse.ado"), "program webuse\nexit 7\nend\n").unwrap();
            assert_eq!(rc_of(&mut session, "webuse good"), 7);
            let program = "program drop webuse\nprogram webuse\nexit 8\nend";
            session.run_script(program).unwrap();
            assert_eq!(rc_of(&mut session, "webuse set x"), 8);
        }

        /// No dataset comes from StataCorp, however its address is written.
        #[test]
        fn datasets_of_statacorp_are_refused() {
            let hosts = "stata.com|www.stata.com|stata-press.com|www.stata-press.com|a.b.stata.com|\
                WWW.STATA.COM|Stata-Press.Com|www.stata-press.com.|www.stata-press.com:8080|\
                user:word@www.stata.com|www.st%61ta.com";
            let mut routes = BTreeMap::new();
            for (at, host) in hosts.split('|').enumerate() {
                let to = format!("http://{host}/data/x.dta");
                routes.insert(format!("/{at}.dta"), MockResponse::redirect(&to));
            }
            routes.insert("/two.dta".to_string(), MockResponse::redirect("/0.dta"));
            let server = MockHttpServer::start(routes);
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, work, _) = make_session(&base);
            session.set_allow_loopback_http(true);
            session.run_script("set obs 3\ngen mine = _n").unwrap();
            let mut refused = |line: &str| {
                let err = session.eval(line).unwrap_err();
                assert_eq!(err.rc(), 199, "{line}: {err}");
                assert!(err.to_string().contains("StataCorp host"), "{line}: {err}");
                assert_eq!(session.dataset().n_obs(), 3, "{line}");
            };
            for (at, host) in hosts.split('|').enumerate() {
                for scheme in ["http", "https"] {
                    refused(&format!("use \"{scheme}://{host}/data/x.dta\", clear"));
                    refused(&format!("webuse set \"{scheme}://{host}/data\""));
                }
                refused(&format!("webuse set {host}"));
                refused(&format!("use \"{}/{at}\", clear", server.base_url()));
            }
            refused(&format!("use \"{}/two\", clear", server.base_url()));
            let line = format!("webuse set {}", server.base_url());
            session.eval(&line).unwrap();
            for address in [
                "HTTPS://www.stata-press.com/data",
                "FTP://stata.com",
                "\" stata.com\"",
            ] {
                let err = session.eval(&format!("webuse set {address}")).unwrap_err();
                assert_eq!(err.rc(), 199, "{address}: {err}");
            }
            for name in ["1", "two"] {
                assert_eq!(
                    rc_of(&mut session, &format!("webuse {name}, clear")),
                    199,
                    "{name}"
                );
            }
            assert_eq!(fs::read_dir(&work).unwrap().count(), 0);
        }

        #[test]
        fn datasets_from_the_web_keep_to_the_network_policy() {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let server = dataset_server(&base);
            let url = server.base_url() + "/d";
            let (mut session, work, _) = make_session(&base);
            let lines = [
                format!("webuse set {url}"),
                format!("use \"{url}/good\", clear"),
                "webuse good, clear".to_string(),
            ];
            session.eval(&lines[0]).unwrap();
            for line in &lines[1..] {
                assert_eq!(rc_of(&mut session, line), 631);
            }
            session.set_allow_loopback_http(true);
            session.set_network_policy(NetworkPolicy::Offline);
            let refused = |session: &mut StataSession, words: &str| {
                for line in &lines[1..] {
                    let err = session.eval(line).unwrap_err();
                    assert_eq!(err.rc(), NETWORK_DENIED_RC, "{line}");
                    assert!(err.to_string().contains(words), "{err}");
                }
            };
            refused(&mut session, "downloads are disabled");
            session.set_network_policy(NetworkPolicy::Default);
            session.set_workspace_policy(WorkspaceRootPolicy::confined(&work).unwrap());
            refused(&mut session, "--allow-network");
            let mut session = StataSession::with_memory_fs("test", crate::session::MemoryFs::new());
            session.eval(&lines[0]).unwrap();
            refused(&mut session, "downloads are disabled");
            // StataCorp is refused also where nothing is fetched.
            for line in [
                "use \"https://www.stata.com/x\", clear",
                "webuse set stata.com",
            ] {
                assert_eq!(rc_of(&mut session, line), 199, "{line}");
            }
            assert!(server.request_paths().is_empty());
        }

        #[test]
        fn remote_url_validation_and_ssc_sibling_letter_guards() {
            assert_eq!(
                remote_http::normalize_remote_base_url("https://example.org/stata/pkg", false)
                    .unwrap(),
                "https://example.org/stata/pkg/"
            );
            assert_eq!(
                remote_http::normalize_remote_base_url("www.example.org/stata", false).unwrap(),
                "https://www.example.org/stata/"
            );
            // Canonical BC SSC HTTP path is case-insensitive on `/repec/bocode/`.
            assert!(
                remote_http::normalize_remote_base_url("http://fmwww.bc.edu/repec/bocode/u", false)
                    .is_ok()
            );
            assert!(
                remote_http::normalize_remote_base_url("http://fmwww.bc.edu/RePEc/bocode/u", false)
                    .is_ok()
            );
            // Unlisted plaintext `repec.org` is refused; non-80 BC HTTP port is refused.
            assert_eq!(
                remote_http::normalize_remote_base_url("http://repec.org/bocode/u", false)
                    .unwrap_err()
                    .rc(),
                RC_NET_HOST_NOT_FOUND
            );
            assert_eq!(
                remote_http::normalize_remote_base_url(
                    "http://fmwww.bc.edu:8080/repec/bocode/u",
                    false
                )
                .unwrap_err()
                .rc(),
                RC_NET_HOST_NOT_FOUND
            );
            // Loopback allowed ONLY when explicitly opted in (`allow_loopback == true`).
            assert!(
                remote_http::normalize_remote_base_url("http://127.0.0.1:9999/repo", true).is_ok()
            );
            assert_eq!(
                remote_http::normalize_remote_base_url("http://127.0.0.1:9999/repo", false)
                    .unwrap_err()
                    .rc(),
                RC_NET_HOST_NOT_FOUND
            );
            assert_eq!(
                remote_http::normalize_remote_base_url("http://localhost:9999/repo", false)
                    .unwrap_err()
                    .rc(),
                RC_NET_HOST_NOT_FOUND
            );
            assert!(
                remote_http::normalize_remote_base_url(
                    "https://www.stata-journal.com/software",
                    false
                )
                .is_ok()
            );

            // Insecure plaintext HTTP on arbitrary host is refused.
            let err = remote_http::normalize_remote_base_url("http://example.org/stata", false)
                .unwrap_err();
            assert_eq!(err.rc(), RC_NET_HOST_NOT_FOUND);
            // Unsupported schemes refused with r(199).
            assert_eq!(
                remote_http::normalize_remote_base_url("ftp://example.org/pkg", false)
                    .unwrap_err()
                    .rc(),
                RC_UNSUPPORTED
            );
            assert_eq!(
                remote_http::normalize_remote_base_url("file:///etc/passwd", false)
                    .unwrap_err()
                    .rc(),
                RC_UNSUPPORTED
            );
            // Embedded credentials refused with r(198).
            assert_eq!(
                remote_http::normalize_remote_base_url("https://user:pass@example.org/pkg", false)
                    .unwrap_err()
                    .rc(),
                RC_SYNTAX
            );
            // StataCorp hosts blocked clean-room (r(199)).
            for bad_host in [
                "https://www.stata.com/updates",
                "https://stata.com/users/vwiggins",
                "https://www.stata-press.com/data",
            ] {
                assert_eq!(
                    remote_http::normalize_remote_base_url(bad_host, false)
                        .unwrap_err()
                        .rc(),
                    RC_UNSUPPORTED,
                    "{bad_host}"
                );
            }
            // Private, link-local, CGNAT, ULA, and IPv4-mapped IPv6 addresses blocked even with
            // `allow_loopback = true` (except loopback itself, which is blocked when `false`).
            for bad_ip in [
                "https://169.254.169.254/latest",
                "https://10.0.0.1/pkg",
                "https://172.16.0.1/pkg",
                "https://192.168.1.1/pkg",
                "https://100.64.0.1/pkg",
                "https://0.1.2.3/pkg",
                "https://[fc00::1]/pkg",
                "https://[fe80::1]/pkg",
                "https://[::ffff:10.0.0.1]/pkg",
                "https://[64:ff9b::7f00:1]/pkg",
            ] {
                assert_eq!(
                    remote_http::normalize_remote_base_url(bad_ip, true)
                        .unwrap_err()
                        .rc(),
                    RC_NET_HOST_NOT_FOUND,
                    "{bad_ip}"
                );
            }
            assert_eq!(
                remote_http::normalize_remote_base_url("https://[::ffff:127.0.0.1]/pkg", false)
                    .unwrap_err()
                    .rc(),
                RC_NET_HOST_NOT_FOUND
            );

            // SSC sibling-letter paths: ../<L>/<file> accepted in SSC mode only.
            let pkg = parse_pkg_file(
                "d 'PSDEMO': test\nf psdemo.ado\nf ../d/density2.ado\nf ../_/_helper.ado\nf ../p/psdemo.stjson\nF ../f/other.dta\nf ../f/more.dta\ne\nf ignored_after_e.ado\n",
            );
            assert_eq!(pkg.files.len(), 5);
            // Data are only installed on request, except on an `F` line.
            assert_eq!(pkg.ancillary, ["../f/more.dta"]);
            let ssc_pkg = pkg
                .to_package_with_mode("psdemo", "http://127.0.0.1/p/", Some("p"))
                .expect("ssc sibling valid");
            assert_eq!(ssc_pkg.members[0].path.as_deref(), Some("p/psdemo.ado"));
            assert_eq!(ssc_pkg.members[1].path.as_deref(), Some("d/density2.ado"));
            assert_eq!(ssc_pkg.members[2].path.as_deref(), Some("_/_helper.ado"));
            // The archive has files under other letters than their own.
            assert_eq!(ssc_pkg.members[4].path.as_deref(), Some("f/other.dta"));
            // Same `.pkg` refused in non-SSC `net install` mode!
            assert_eq!(
                pkg.to_package("psdemo", "https://example.org/p/")
                    .unwrap_err()
                    .rc(),
                RC_SYNTAX
            );
            // Real traversal refused even in SSC mode.
            for bad in [
                "f ../escape.ado\n",
                "f ../../etc/passwd\n",
                "f ../d/sub/density2.ado\n",
                "f /abs/foo.ado\n",
            ] {
                let p = parse_pkg_file(bad);
                assert_eq!(
                    p.to_package_with_mode("psdemo", "http://127.0.0.1/p/", Some("p"))
                        .unwrap_err()
                        .rc(),
                    RC_SYNTAX,
                    "{bad}"
                );
            }

            // HTML served as `.pkg` must NOT match `h` platform lines -> fails with r(610).
            let html_pkg = parse_pkg_file("<html><body><h1>Not Found</h1></body></html>\n");
            assert!(html_pkg.platform.is_empty());
            assert_eq!(
                html_pkg
                    .to_package("htmlpkg", "https://example.org/")
                    .unwrap_err()
                    .rc(),
                RC_FORMAT
            );

            // Control chars / ANSI CSI & OSC escapes / Unicode bidi & line separators are stripped.
            let esc_pkg = parse_pkg_file(
                "v 3\nd 'ESCPKG': \x1b]0;pwn\x07\x1b[2J\u{202E}clean\u{2028}\rf ../../injected\nd Distribution-Date: 2026\x1b[31m1213\r\nf escpkg.ado\ne\n",
            );
            assert_eq!(esc_pkg.distribution_date.as_deref(), Some("20261213"));
            assert!(!esc_pkg.descriptions[0].contains('\x1b'));
            assert!(!esc_pkg.descriptions[0].contains('\r'));
            assert!(!esc_pkg.descriptions[0].contains('\x07'));
            assert!(!esc_pkg.descriptions[0].contains('\u{202E}'));
            assert!(!esc_pkg.descriptions[0].contains('\u{2028}'));

            // Disguised binary detection: ELF/Mach-O/PE blocked on ALL extensions including `.dta`
            // and extensionless files; NUL/ZIP blocked on text source extensions only.
            assert!(is_disguised_binary_member("bad.ado", b"\x7fELF\x02\x01"));
            assert!(is_disguised_binary_member("binext.dta", b"\x7fELF\x02\x01"));
            assert!(is_disguised_binary_member("binextraw", b"\x7fELF\x02\x01"));
            assert!(is_disguised_binary_member("win.dta", b"MZ\x90\x00\x03\x00"));
            assert!(is_disguised_binary_member("bad.mata", b"mata\0binary"));
            assert!(!is_disguised_binary_member(
                "ok.ado",
                b"program define ok\nend\n"
            ));
            assert!(!is_disguised_binary_member("fre.zip", b"PK\x03\x04zipdata"));
            assert!(!is_disguised_binary_member(
                "ok.dta",
                b"<stata_dta>\0binarydata"
            ));

            // TLS handshake classifier: accepts TLS protocol/handshake errors, rejects DNS/refused/timeout.
            assert!(remote_http::is_tls_handshake_error(
                "invalid peer certificate / invalid content type"
            ));
            assert!(remote_http::is_tls_handshake_error(
                "SSL routines:wrong version number"
            ));
            assert!(!remote_http::is_tls_handshake_error(
                "failed to lookup address information (dns error)"
            ));
            assert!(!remote_http::is_tls_handshake_error(
                "tcp connect error: Connection refused (os error 111)"
            ));
            assert!(!remote_http::is_tls_handshake_error("operation timed out"));
        }

        #[test]
        fn loopback_ssc_and_net_install_describe_replace_all_and_precedence() {
            let v1_ado = "*! version 1.0.0 loopback\nprogram define looppkg\n    scalar loop_val = 11\nend\n";
            let v2_ado = "*! version 2.0.0 loopback\nprogram define looppkg\n    scalar loop_val = 22\nend\n";
            let helper_ado = "*! version 1.0.0 helper\nprogram define dhelper\n    scalar helper_val = 99\nend\n";
            let pkg_text = "v 3\nd 'LOOPPKG': loopback SSC test\nd Distribution-Date: 20261213\nf looppkg.ado\nf ../d/dhelper.ado\nf looppkg.sthlp\na sample.csv\ne\n";

            let mut routes = BTreeMap::new();
            routes.insert("/l/looppkg.pkg".to_string(), MockResponse::ok(pkg_text));
            routes.insert("/l/looppkg.ado".to_string(), MockResponse::ok(v1_ado));
            routes.insert("/d/dhelper.ado".to_string(), MockResponse::ok(helper_ado));
            routes.insert(
                "/l/looppkg.sthlp".to_string(),
                MockResponse::ok("{smcl}\nhelp\n"),
            );
            routes.insert("/l/sample.csv".to_string(), MockResponse::ok("x,y\n1,2\n"));
            // Non-SSC remote repo for `net from` / `net install, from(...)`
            routes.insert(
                "/repo/netlive.pkg".to_string(),
                MockResponse::ok(
                    "d 'NETLIVE': net test\nd Distribution-Date: 20261213\nf netlive.ado\nf sub/netlive.sthlp\na extra.txt\ne\n",
                ),
            );
            routes.insert(
                "/repo/netlive.ado".to_string(),
                MockResponse::ok("program define netlive\n    scalar netlive_ok = 77\nend\n"),
            );
            routes.insert(
                "/repo/sub/netlive.sthlp".to_string(),
                MockResponse::ok("help\n"),
            );
            routes.insert(
                "/repo/extra.txt".to_string(),
                MockResponse::ok("ancillary\n"),
            );
            // Real upstream version for a native companion name (for stage_live_ssc_package test).
            routes.insert(
                "/r/reghdfe.pkg".to_string(),
                MockResponse::ok("d 'REGHDFE': upstream\nf reghdfe.ado\ne\n"),
            );
            routes.insert(
                "/r/reghdfe.ado".to_string(),
                MockResponse::ok("*! version 6.12.3 upstream\nprogram define reghdfe\nend\n"),
            );

            let server = MockHttpServer::start(routes);
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, work, plus) = make_session(&base);
            session.set_ssc_base_url_override(Some(server.base_url()));
            session.set_allow_loopback_http(true);

            // 1. `ssc describe` fetches only `.pkg`.
            session.eval("ssc describe looppkg").expect("ssc describe");
            let desc = session.take_output();
            assert!(desc.contains("package looppkg from http://"), "{desc}");
            assert!(desc.contains("d/dhelper.ado"), "{desc}");
            assert!(desc.contains("ANCILLARY FILES"), "{desc}");
            assert!(!plus.exists(), "describe writes nothing");

            // 2. `ssc install` installs pure-source members + sibling-letter `d/dhelper.ado`
            //    and records SHA-256 digests in `stata.trk`, skipping ancillary without `, all`.
            session.eval("ssc install looppkg").expect("ssc install");
            assert!(plus.join("l").join("looppkg.ado").is_file());
            assert!(plus.join("d").join("dhelper.ado").is_file());
            assert!(plus.join("l").join("looppkg.sthlp").is_file());
            assert!(!work.join("sample.csv").exists());
            let trk = fs::read_to_string(plus.join("stata.trk")).unwrap();
            assert!(trk.contains("N looppkg.pkg\n"), "{trk}");
            assert!(trk.contains(&format!(
                "d SHA256 l/looppkg.ado {}\n",
                source_sha256_hex(v1_ado.as_bytes())
            )));
            assert!(trk.contains(&format!(
                "d SHA256 d/dhelper.ado {}\n",
                source_sha256_hex(helper_ado.as_bytes())
            )));

            // Fresh session executes both `looppkg` and sibling-letter `dhelper`.
            let (mut fresh, _, _) = make_session(&base);
            fresh.eval("looppkg").expect("run looppkg");
            fresh.eval("dhelper").expect("run dhelper");
            assert_eq!(fresh.scalar("loop_val"), Some(&StataScalar::Float(11.0)));
            assert_eq!(fresh.scalar("helper_val"), Some(&StataScalar::Float(99.0)));

            // 3. `, all` copies ancillary file into working directory.
            session
                .eval("ssc install looppkg, all")
                .expect("ssc install, all");
            assert_eq!(
                fs::read_to_string(work.join("sample.csv")).unwrap(),
                "x,y\n1,2\n"
            );

            // 4. Modified file on disk refused without `, replace` (r(602)), then replaced.
            fs::write(plus.join("l").join("looppkg.ado"), v2_ado).unwrap();
            assert_eq!(
                session.eval("ssc install looppkg").unwrap_err().rc(),
                RC_EXISTS
            );
            session
                .eval("ssc install looppkg, replace")
                .expect("replace restores remote");
            assert_eq!(
                fs::read_to_string(plus.join("l").join("looppkg.ado")).unwrap(),
                v1_ado
            );

            // 5. `ssc uninstall` cleans up installed members.
            session.eval("ssc uninstall looppkg").expect("uninstall");
            assert!(!plus.join("l").join("looppkg.ado").exists());
            assert!(!plus.join("d").join("dhelper.ado").exists());

            // 6. `net from <url>` + `net describe` + `net install, all`.
            session
                .eval(&format!("net from \"{}/repo\"", server.base_url()))
                .expect("net from");
            session.eval("net describe netlive").expect("net describe");
            session
                .eval("net install netlive, all")
                .expect("net install");
            assert!(plus.join("n").join("netlive.ado").is_file());
            assert!(plus.join("n").join("netlive.sthlp").is_file());
            assert_eq!(
                fs::read_to_string(work.join("extra.txt")).unwrap(),
                "ancillary\n"
            );
            let (mut fresh2, _, _) = make_session(&base);
            fresh2.eval("netlive").expect("run netlive");
            assert_eq!(fresh2.scalar("netlive_ok"), Some(&StataScalar::Float(77.0)));

            // 7. Precedence: native companion (`reghdfe`) resolves WITHOUT hitting the network
            //    for BOTH `ssc install` AND explicit remote `net install ..., from(url)`!
            let reqs_before = server.request_paths().len();
            session
                .eval("ssc install reghdfe")
                .expect("native companion ssc");
            session
                .eval(&format!(
                    "net install reghdfe, from(\"{}/r\") replace",
                    server.base_url()
                ))
                .expect("native companion net");
            assert_eq!(
                server.request_paths().len(),
                reqs_before,
                "native companion must never hit network"
            );
            assert!(
                fs::read_to_string(plus.join("r").join("reghdfe.ado"))
                    .unwrap()
                    .contains(COMPANION_STUB_MARKER)
            );

            // 8. Precedence: local `RUSTATA_PKG_MIRROR` overrides live SSC AND explicit/remembered
            //    remote `net` sources with ZERO HTTP requests.
            let mirror = base.join("mirror");
            fs::create_dir_all(&mirror).unwrap();
            session.set_global_macro(MIRROR_GLOBAL, mirror.display().to_string());
            let reqs_before_mirror = server.request_paths().len();
            assert_eq!(
                session.eval("ssc install looppkg").unwrap_err().rc(),
                RC_NOT_FOUND
            );
            assert_eq!(
                session
                    .eval(&format!(
                        "net install netlive, from(\"{}/repo\")",
                        server.base_url()
                    ))
                    .unwrap_err()
                    .rc(),
                RC_NOT_FOUND
            );
            session
                .eval(&format!("net from \"{}/repo\"", server.base_url()))
                .expect("net from under mirror stays offline");
            assert_eq!(
                session.eval("net install netlive").unwrap_err().rc(),
                RC_NOT_FOUND
            );
            assert_eq!(
                server.request_paths().len(),
                reqs_before_mirror,
                "configured local mirror must fail closed with zero network requests across ssc and net"
            );

            // 9. `stage_live_ssc_package_inner` bypasses native companion stubs to stage real upstream `.ado`.
            let crater_plus = base.join("crater_plus");
            let summary = stage_live_ssc_package_inner(
                "reghdfe",
                &crater_plus,
                Some(&server.base_url()),
                true,
                true,
            )
            .expect("stage upstream reghdfe");
            assert_eq!(summary.package, "reghdfe");
            let staged_src = fs::read_to_string(crater_plus.join("r").join("reghdfe.ado")).unwrap();
            assert!(staged_src.contains("version 6.12.3 upstream"));
            assert!(!staged_src.contains(COMPANION_STUB_MARKER));
        }

        #[test]
        fn loopback_security_guards_binaries_traversal_oversized_rollback_and_policies() {
            let mut routes = BTreeMap::new();
            // Opaque binary `.plugin` and `.mlib` and `g` platform line.
            routes.insert(
                "/b/binplug.pkg".to_string(),
                MockResponse::ok("d 'BINPLUG'\nf binplug.ado\nf binplug.plugin\ne\n"),
            );
            routes.insert(
                "/b/binmlib.pkg".to_string(),
                MockResponse::ok("d 'BINMLIB'\nf binmlib.ado\nf ../l/lbinmlib.mlib\ne\n"),
            );
            routes.insert(
                "/b/binplat.pkg".to_string(),
                MockResponse::ok("d 'BINPLAT'\nf binplat.ado\ng LINUX64 binplat.plugin\ne\n"),
            );
            // Disguised ELF inside `.ado`, ELF inside `.dta`, PE inside extensionless file.
            routes.insert(
                "/d/disguised.pkg".to_string(),
                MockResponse::ok("d 'DISGUISED'\nf disguised.ado\ne\n"),
            );
            routes.insert(
                "/d/disguised.ado".to_string(),
                MockResponse::ok(b"\x7fELF\x02\x01\x01\x00fake".to_vec()),
            );
            routes.insert(
                "/b/binext.pkg".to_string(),
                MockResponse::ok("d 'BINEXT'\nF binext.dta\ne\n"),
            );
            routes.insert(
                "/b/binext.dta".to_string(),
                MockResponse::ok(b"\x7fELF\x02\x01\x01\x00fake".to_vec()),
            );
            routes.insert(
                "/b/binraw.pkg".to_string(),
                MockResponse::ok("d 'BINRAW'\nF binextraw\ne\n"),
            );
            routes.insert(
                "/b/binextraw".to_string(),
                MockResponse::ok(b"MZ\x90\x00\x03\x00\x00\x00fakepe".to_vec()),
            );
            // HTML served as `.pkg` -> r(610), NOT misleading r(199).
            routes.insert(
                "/h/htmlpkg.pkg".to_string(),
                MockResponse::ok("<html><body><h1>404</h1></body></html>\n"),
            );
            // Control chars & ANSI escapes in `.pkg` description and Distribution-Date.
            routes.insert(
                "/e/escpkg.pkg".to_string(),
                MockResponse::ok(
                    "v 3\nd 'ESCPKG': \x1b]0;title\x07\x1b[2Jsafe\rf ../../injected\nd Distribution-Date: 2026\x1b[31m1213\r\nf escpkg.ado\ne\n",
                ),
            );
            routes.insert(
                "/e/escpkg.ado".to_string(),
                MockResponse::ok("program define escpkg\nend\n"),
            );
            // Path traversal in `.pkg`.
            routes.insert(
                "/e/escape.pkg".to_string(),
                MockResponse::ok("d 'ESCAPE'\nf ../../etc/passwd\ne\n"),
            );
            // Oversized `.pkg` (> MAX_PKG_FILE_BYTES).
            routes.insert(
                "/o/overpkg.pkg".to_string(),
                MockResponse::ok(vec![b'd'; MAX_PKG_FILE_BYTES + 16]),
            );
            // Oversized member via declared Content-Length.
            routes.insert(
                "/o/overmem.pkg".to_string(),
                MockResponse::ok("d 'OVERMEM'\nf overmem.ado\ne\n"),
            );
            routes.insert(
                "/o/overmem.ado".to_string(),
                MockResponse {
                    status: 200,
                    headers: vec![(
                        "Content-Length".to_string(),
                        (MAX_MEMBER_BYTES + 1).to_string(),
                    )],
                    body: Vec::new(),
                },
            );
            // Partial download failure (member 1 succeeds, member 2 is 404 -> zero writes!).
            routes.insert(
                "/p/partial.pkg".to_string(),
                MockResponse::ok("d 'PARTIAL'\nf partial1.ado\nf partial2.ado\ne\n"),
            );
            routes.insert(
                "/p/partial1.ado".to_string(),
                MockResponse::ok("program define partial1\nend\n"),
            );
            // Redirect to forbidden StataCorp host (clean-room blocked r(199)).
            routes.insert(
                "/s/stataredir.pkg".to_string(),
                MockResponse::redirect("https://www.stata.com/updates/bad.pkg"),
            );
            // Redirect to a loop with "clean-room:" in the URL -> must be r(677), NOT r(199)!
            routes.insert(
                "/c/crspoof.pkg".to_string(),
                MockResponse::redirect("/c/clean-room:spoof"),
            );
            routes.insert(
                "/c/clean-room:spoof".to_string(),
                MockResponse::redirect("/c/clean-room:spoof"),
            );
            // Exact redirect limit: 5 hops pass, 6 hops fail.
            routes.insert("/r/r5.pkg".to_string(), MockResponse::redirect("/r/h1"));
            routes.insert("/r/h1".to_string(), MockResponse::redirect("/r/h2"));
            routes.insert("/r/h2".to_string(), MockResponse::redirect("/r/h3"));
            routes.insert("/r/h3".to_string(), MockResponse::redirect("/r/h4"));
            routes.insert("/r/h4".to_string(), MockResponse::redirect("/r/h5"));
            routes.insert(
                "/r/h5".to_string(),
                MockResponse::ok("d 'R5'\nf r5.ado\ne\n"),
            );
            routes.insert("/r/r6.pkg".to_string(), MockResponse::redirect("/r/r5.pkg"));
            // Redirect loop (> MAX_REDIRECTS).
            routes.insert(
                "/l/loopredir.pkg".to_string(),
                MockResponse::redirect("/l/loopredir.pkg"),
            );

            let server = MockHttpServer::start(routes);
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, work, plus) = make_session(&base);
            session.set_ssc_base_url_override(Some(server.base_url()));
            session.set_allow_loopback_http(true);

            // 1. Opaque binaries fail closed with r(199) WITHOUT downloading any member files.
            for pkg in ["binplug", "binmlib", "binplat"] {
                assert_eq!(
                    session
                        .eval(&format!("ssc install {pkg}"))
                        .unwrap_err()
                        .rc(),
                    RC_UNSUPPORTED,
                    "{pkg}"
                );
            }
            assert!(
                server.request_paths().iter().all(|p| p.ends_with(".pkg")),
                "opaque binary check must happen before downloading any member: {:?}",
                server.request_paths()
            );

            // 2. Disguised executables rejected with r(199) regardless of extension.
            for pkg in ["disguised", "binext", "binraw"] {
                assert_eq!(
                    session
                        .eval(&format!("ssc install {pkg}"))
                        .unwrap_err()
                        .rc(),
                    RC_UNSUPPORTED,
                    "{pkg}"
                );
            }

            // 3. HTML served as `.pkg` fails with r(610), not misleading r(199).
            assert_eq!(
                session.eval("ssc install htmlpkg").unwrap_err().rc(),
                RC_FORMAT
            );

            // 4. Path traversal rejected with r(198).
            assert_eq!(
                session.eval("ssc install escape").unwrap_err().rc(),
                RC_SYNTAX
            );

            // 5. Oversized `.pkg` and oversized member rejected with r(603).
            assert_eq!(session.eval("ssc install overpkg").unwrap_err().rc(), RC_IO);
            assert_eq!(session.eval("ssc install overmem").unwrap_err().rc(), RC_IO);

            // 6. Partial download failure (member 2 is 404) returns r(601) and leaves PLUS untouched!
            assert_eq!(
                session.eval("ssc install partial").unwrap_err().rc(),
                RC_NOT_FOUND
            );

            // 7. Redirect guards: StataCorp -> r(199), spoofed URL -> r(677), 5 hops OK, 6 hops fail.
            assert_eq!(
                session.eval("ssc install stataredir").unwrap_err().rc(),
                RC_UNSUPPORTED
            );
            assert_eq!(
                session.eval("ssc install crspoof").unwrap_err().rc(),
                RC_NET_REMOTE_FAILED
            );
            assert_eq!(
                session.eval("ssc install loopredir").unwrap_err().rc(),
                RC_NET_REMOTE_FAILED
            );
            session
                .eval("ssc describe r5")
                .expect("5-hop redirect succeeds");
            assert_eq!(
                session.eval("ssc describe r6").unwrap_err().rc(),
                RC_NET_REMOTE_FAILED
            );

            assert!(
                !plus.exists(),
                "failed installs must leave PLUS completely untouched"
            );

            // 8. Control characters / ANSI escapes stripped from describe output AND stata.trk.
            session.clear_output();
            session
                .eval("ssc describe escpkg")
                .expect("describe escpkg");
            let desc = session.take_output();
            assert!(!desc.contains('\x1b') && !desc.contains('\x07') && !desc.contains('\r'));
            session.eval("ssc install escpkg").expect("install escpkg");
            let trk = fs::read_to_string(plus.join("stata.trk")).unwrap();
            assert!(!trk.contains('\x1b') && !trk.contains('\x07') && !trk.contains('\r'));
            assert!(trk.contains("D 20261213\n"), "{trk}");

            // 9. Policy enforcement: Offline, Confined (Default), Confined+Allowed loopback/SSRF,
            //    Restricted, MemoryFs -> blocked with ZERO requests to loopback server!
            let reqs_before_policy = server.request_paths().len();
            session.set_network_policy(NetworkPolicy::Offline);
            assert_eq!(
                session.eval("ssc install partial").unwrap_err().rc(),
                NETWORK_DENIED_RC
            );
            assert_eq!(
                session
                    .eval(&format!("net from \"{}/repo\"", server.base_url()))
                    .unwrap_err()
                    .rc(),
                NETWORK_DENIED_RC
            );

            // Unrestricted session without loopback opt-in refuses loopback `net` URLs AND ignores
            // Stata global `RUSTATA_SSC_BASE_URL`!
            let (mut no_loopback, _, _) = make_session(&base);
            assert_eq!(
                no_loopback
                    .eval(&format!(
                        "net describe netlive, from(\"{}/repo\")",
                        server.base_url()
                    ))
                    .unwrap_err()
                    .rc(),
                RC_NET_HOST_NOT_FOUND
            );

            // Confined session (default policy -> r(631)).
            let mut confined = StataSession::new(&work);
            confined.set_ignore_ambient_pkg_env(true);
            confined.set_ado_sysdirs(AdoSysdirs {
                personal: None,
                plus: Some(work.join("plus")),
                oldplace: None,
            });
            confined.set_workspace_policy(WorkspaceRootPolicy::confined(&work).unwrap());
            confined.set_ssc_base_url_override(Some(server.base_url()));
            assert_eq!(
                confined.eval("ssc install partial").unwrap_err().rc(),
                NETWORK_DENIED_RC
            );

            // Confined session with `NetworkPolicy::Allowed` still refuses loopback & private IPs
            // AND ignores any Stata global `RUSTATA_SSC_BASE_URL`.
            confined.set_network_policy(NetworkPolicy::Allowed);
            confined.set_global_macro(SSC_BASE_URL_ENV, server.base_url());
            assert_eq!(
                confined
                    .eval(&format!(
                        "net describe partial, from(\"{}/p\")",
                        server.base_url()
                    ))
                    .unwrap_err()
                    .rc(),
                RC_NET_HOST_NOT_FOUND
            );
            assert_eq!(
                confined.eval("ssc install partial").unwrap_err().rc(),
                RC_NET_HOST_NOT_FOUND
            );

            let mut restricted = StataSession::new(&work);
            restricted.set_ignore_ambient_pkg_env(true);
            restricted
                .set_execution_policy(Some(RestrictedExecutionPolicy::new(&work, BTreeMap::new())));
            restricted.set_network_policy(NetworkPolicy::Allowed);
            restricted.set_ssc_base_url_override(Some(server.base_url()));
            assert_eq!(
                restricted.eval("ssc install partial").unwrap_err().rc(),
                NETWORK_DENIED_RC
            );

            let mut vfs = StataSession::with_memory_fs("mem-net", MemoryFs::new());
            vfs.set_ignore_ambient_pkg_env(true);
            vfs.set_network_policy(NetworkPolicy::Allowed);
            vfs.set_ssc_base_url_override(Some(server.base_url()));
            assert_eq!(
                vfs.eval("ssc install partial").unwrap_err().rc(),
                NETWORK_DENIED_RC
            );

            assert_eq!(
                server.request_paths().len(),
                reqs_before_policy,
                "policy-denied and loopback-refused calls must make zero HTTP requests"
            );
        }

        #[test]
        fn slow_drip_timeout_and_cooperative_cancellation_abort_promptly() {
            // 1. Slow-drip server: sends 1 byte every 50ms for 400 bytes (~20s total).
            //    With a 220ms absolute request budget, must abort long before the drip ends
            //    instead of resetting the timer on every chunk!
            const PROMPT: std::time::Duration = std::time::Duration::from_secs(10);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let server = std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let mut req = [0u8; 1024];
                    let _ = stream.read(&mut req);
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 400\r\nConnection: close\r\n\r\n",
                    );
                    let _ = stream.flush();
                    for _ in 0..400 {
                        if stop_bg.load(Ordering::Acquire) {
                            break;
                        }
                        if stream.write_all(b"a").is_err() {
                            break;
                        }
                        let _ = stream.flush();
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                }
            });

            let base_url = format!("http://{addr}/");
            let pkg = MirrorPackage {
                name: "drip".to_string(),
                version: "1".to_string(),
                git_sha: None,
                distribution_date: None,
                source: base_url.clone(),
                bundle_license: None,
                dependency_license: "unverified".to_string(),
                kind: PackageKind::PureSource,
                title: "drip".to_string(),
                members: vec![MirrorMember {
                    file: "drip.ado".to_string(),
                    path: Some("drip.ado".to_string()),
                    sha256: None,
                    ancillary: false,
                }],
            };

            let short_budget = remote_http::FetchBudget {
                connect_timeout: std::time::Duration::from_secs(2),
                request_timeout: std::time::Duration::from_millis(220),
                package_timeout: std::time::Duration::from_millis(450),
            };
            let t0 = std::time::Instant::now();
            let err = remote_http::fetch_remote_members(
                &base_url,
                &pkg,
                &pkg.members,
                false,
                true,
                CancelToken::new(),
                short_budget,
            )
            .err()
            .expect("slow drip must time out");
            let elapsed = t0.elapsed();
            assert_eq!(err.rc(), RC_NET_REMOTE_FAILED);
            assert!(elapsed < PROMPT, "slow drip took too long: {elapsed:?}");

            // 2. Cooperative cancellation aborts promptly with INTERRUPTED_RC (r(1)).
            let cancel = CancelToken::new();
            let cancel_trigger = cancel.clone();
            let canceller = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(120));
                cancel_trigger.cancel();
            });
            let long_budget = remote_http::FetchBudget {
                connect_timeout: std::time::Duration::from_secs(5),
                request_timeout: std::time::Duration::from_secs(60),
                package_timeout: std::time::Duration::from_secs(120),
            };
            let t1 = std::time::Instant::now();
            let err = remote_http::fetch_remote_members(
                &base_url,
                &pkg,
                &pkg.members,
                false,
                true,
                cancel,
                long_budget,
            )
            .err()
            .expect("cancelled fetch must fail");
            let _ = canceller.join();
            assert_eq!(err.rc(), INTERRUPTED_RC);
            assert!(
                t1.elapsed() < PROMPT,
                "cancellation took too long: {:?}",
                t1.elapsed()
            );

            stop.store(true, Ordering::Release);
            let _ = TcpStream::connect(addr);
            let _ = server.join();
        }

        /// A server that keeps connections open and answers each on its own thread. `reply` gets
        /// the path and how many requests wait at this moment; `None` hangs up.
        struct BusyServer {
            addr: SocketAddr,
            connections: Arc<AtomicUsize>,
            requests: Arc<Mutex<Vec<String>>>,
        }

        type Waiting = Arc<(Mutex<usize>, std::sync::Condvar)>;

        impl BusyServer {
            fn start(
                reply: impl Fn(&str, &Waiting) -> Option<MockResponse> + Send + Sync + 'static,
            ) -> Self {
                Self::start_with(false, reply)
            }

            /// `queue`: a connection is accepted when the one before it has ended.
            fn start_with(
                queue: bool,
                reply: impl Fn(&str, &Waiting) -> Option<MockResponse> + Send + Sync + 'static,
            ) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let server = Self {
                    addr: listener.local_addr().unwrap(),
                    connections: Arc::default(),
                    requests: Arc::default(),
                };
                let (connections, requests) = (
                    Arc::clone(&server.connections),
                    Arc::clone(&server.requests),
                );
                let (waiting, reply) = (Waiting::default(), Arc::new(reply));
                // The thread ends with the test process.
                std::thread::spawn(move || {
                    for stream in listener.incoming().flatten() {
                        connections.fetch_add(1, Ordering::AcqRel);
                        let (requests, waiting, reply) = (
                            Arc::clone(&requests),
                            Arc::clone(&waiting),
                            Arc::clone(&reply),
                        );
                        let serve = move || Self::serve(stream, &requests, &waiting, &*reply);
                        if queue {
                            serve();
                        } else {
                            std::thread::spawn(serve);
                        }
                    }
                });
                server
            }

            fn serve(
                mut stream: TcpStream,
                requests: &Mutex<Vec<String>>,
                waiting: &Waiting,
                reply: &dyn Fn(&str, &Waiting) -> Option<MockResponse>,
            ) {
                let mut buf = Vec::new();
                loop {
                    while !buf.ends_with(b"\r\n\r\n") {
                        let mut chunk = [0u8; 1024];
                        match stream.read(&mut chunk) {
                            Ok(n) if n > 0 => buf.extend_from_slice(&chunk[..n]),
                            _ => return,
                        }
                    }
                    let head = String::from_utf8(std::mem::take(&mut buf)).unwrap();
                    let path = head.split(' ').nth(1).unwrap().to_string();
                    requests.lock().unwrap().push(path.clone());
                    *waiting.0.lock().unwrap() += 1;
                    waiting.1.notify_all();
                    let resp = reply(&path, waiting);
                    *waiting.0.lock().unwrap() -= 1;
                    let Some(resp) = resp else { return };
                    let head = format!(
                        "HTTP/1.1 {} x\r\nContent-Length: {}\r\n\r\n",
                        resp.status,
                        resp.body.len()
                    );
                    if stream
                        .write_all(&[head.as_bytes(), &resp.body].concat())
                        .is_err()
                    {
                        return;
                    }
                }
            }

            fn session(&self, base: &Path) -> (StataSession, PathBuf) {
                let (mut session, _, plus) = make_session(base);
                session.set_ssc_base_url_override(Some(format!("http://{}", self.addr)));
                (session, plus)
            }

            fn requests(&self) -> Vec<String> {
                std::mem::take(&mut *self.requests.lock().unwrap())
            }
        }

        /// Package `<name>` with files `<name>_0.ado` to `<name>_11.ado`, some of them long; a
        /// package `solo…` has the first one only.
        fn twelve_files(path: &str) -> MockResponse {
            let name = path.rsplit('/').next().unwrap();
            if let Some(name) = name.strip_suffix(".pkg") {
                let count = if name.starts_with("solo") { 1 } else { 12 };
                let files: String = (0..count).map(|i| format!("f {name}_{i}.ado\n")).collect();
                return MockResponse::ok(format!("v 3\nd '{name}': test\n{files}e\n"));
            }
            MockResponse::ok(file_text(name))
        }

        fn file_text(name: &str) -> String {
            let long = name.ends_with("_0.ado") || name.ends_with("5.ado");
            format!("* {name}\n").repeat(if long { 20_000 } else { 3 })
        }

        fn assert_installed(plus: &Path, name: &str) {
            for i in 0..12 {
                let file = format!("{name}_{i}.ado");
                let text = fs::read_to_string(plus.join(&name[..1]).join(&file)).unwrap();
                assert!(text == file_text(&file), "{file}");
            }
        }

        /// The files of a package are on their way together, and packages share connections. The
        /// server answers a short file only once four requests have waited at the same time: files
        /// that are fetched one by one never get there.
        #[test]
        fn files_of_a_package_arrive_together_on_connections_that_stay() {
            let tmp = tempfile::TempDir::new().unwrap();
            let most = Arc::new(AtomicUsize::new(0));
            let most_bg = Arc::clone(&most);
            let server = BusyServer::start(move |path, waiting| {
                let (count, changed) = &**waiting;
                let now = count.lock().unwrap();
                most_bg.fetch_max(*now, Ordering::AcqRel);
                changed.notify_all();
                let resp = twelve_files(path);
                if path.ends_with(".ado") && resp.body.len() < 1000 {
                    let limit = std::time::Duration::from_secs(20);
                    let (_guard, late) = changed
                        .wait_timeout_while(now, limit, |_| most_bg.load(Ordering::Acquire) < 4)
                        .unwrap();
                    if late.timed_out() {
                        return None;
                    }
                }
                Some(resp)
            });
            let (mut session, plus) = server.session(tmp.path());
            for name in ["together", "again", "third"] {
                session.eval(&format!("ssc install {name}")).unwrap();
                assert_installed(&plus, name);
                assert_eq!(server.requests().len(), 13, "each file is asked for once");
            }
            assert!((4..=6).contains(&most.load(Ordering::Acquire)));
            server.connections.store(0, Ordering::Release);
            for i in 0..8 {
                session.eval(&format!("ssc install solo{i}")).unwrap();
            }
            // Each package once needed two connections of its own.
            assert!(server.connections.load(Ordering::Acquire) < 8);
        }

        /// Connections that wait in a queue of the server do not hold up the install.
        #[test]
        fn a_server_with_one_connection_at_a_time_still_gives_the_package() {
            let tmp = tempfile::TempDir::new().unwrap();
            let server = BusyServer::start_with(true, |path, _| Some(twelve_files(path)));
            let (mut session, plus) = server.session(tmp.path());
            for name in ["queue", "next"] {
                session.eval(&format!("ssc install {name}")).unwrap();
                assert_installed(&plus, name);
            }
        }

        /// A server that refuses or drops requests made at the same time still gives the
        /// whole package, and is asked for one file at a time then.
        #[test]
        fn servers_that_take_one_request_at_a_time_still_give_the_package() {
            let tmp = tempfile::TempDir::new().unwrap();
            for (name, status) in [("busy", Some(503)), ("many", Some(429)), ("hangup", None)] {
                let server = BusyServer::start(move |path, waiting| {
                    let crowd = *waiting.0.lock().unwrap() > 1;
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    if crowd {
                        return status.map(MockResponse::status);
                    }
                    Some(twelve_files(path))
                });
                let (mut session, plus) = server.session(&tmp.path().join(name));
                session.eval(&format!("ssc install {name}")).unwrap();
                assert_installed(&plus, name);
                server.requests();
                let next = format!("{name}2");
                session.eval(&format!("ssc install {next}")).unwrap();
                assert_installed(&plus, &next);
                let mut expected = vec![format!("/{}/{next}.pkg", &name[..1])];
                expected.extend((0..12).map(|i| format!("/{}/{next}_{i}.ado", &name[..1])));
                assert_eq!(server.requests(), expected, "one by one, in order");
            }
        }

        /// The first bad file of the package decides the error, whatever arrives first, and
        /// nothing is installed.
        #[test]
        fn the_first_bad_file_decides_the_error_of_a_package() {
            let tmp = tempfile::TempDir::new().unwrap();
            for (name, status, rc) in [
                ("gone", Some(404), RC_NOT_FOUND),
                ("broken", Some(500), RC_NET_REMOTE_FAILED),
                ("cut", None, RC_NET_REMOTE_FAILED),
            ] {
                let server = BusyServer::start(move |path, _| {
                    if path.ends_with("_3.ado") {
                        std::thread::sleep(std::time::Duration::from_millis(60));
                    }
                    if ["_3.ado", "_4.ado", "_9.ado"]
                        .iter()
                        .any(|f| path.ends_with(f))
                    {
                        return status.map(MockResponse::status);
                    }
                    Some(twelve_files(path))
                });
                let (mut session, plus) = server.session(&tmp.path().join(name));
                let err = session.eval(&format!("ssc install {name}")).unwrap_err();
                assert_eq!(err.rc(), rc, "{err}");
                let first = format!("{name}: ");
                assert!(err.to_string().contains(&first), "{err}");
                assert!(err.to_string().contains(&format!("{name}_3.ado")), "{err}");
                assert!(!plus.join(&name[..1]).exists() && !plus.join(LEDGER_FILE).exists());
            }
        }

        /// A cancel ends the install at once and leaves nothing behind, although the server still
        /// owes an answer to several requests.
        #[test]
        fn a_cancel_does_not_wait_for_the_files_on_their_way() {
            let tmp = tempfile::TempDir::new().unwrap();
            let server = BusyServer::start(|path, _| {
                if path.ends_with(".ado") {
                    std::thread::sleep(std::time::Duration::from_secs(25));
                }
                Some(twelve_files(path))
            });
            let (mut session, plus) = server.session(tmp.path());
            let (cancel, asked) = (session.cancel_token().clone(), Arc::clone(&server.requests));
            let canceller = std::thread::spawn(move || {
                while asked.lock().unwrap().len() < 5 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                cancel.cancel();
            });
            let start = std::time::Instant::now();
            let err = session.eval("ssc install cancelled").unwrap_err();
            canceller.join().unwrap();
            assert_eq!(err.rc(), INTERRUPTED_RC);
            assert!(start.elapsed() < std::time::Duration::from_secs(12));
            assert!(!plus.join("c").exists() && !plus.join(LEDGER_FILE).exists());
            assert!(server.requests().len() <= 7, "no more files are asked for");
        }

        /// After a request that nobody answered, other packages of that host fail at once with
        /// the error they would have had; the same package is tried again, and so is a host that
        /// has answered since.
        #[test]
        fn a_silent_host_is_waited_for_once() {
            let answers = Arc::new(AtomicBool::new(false));
            let answers_bg = Arc::clone(&answers);
            let server = BusyServer::start(move |path, _| {
                while !answers_bg.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Some(twelve_files(path))
            });
            let budget = remote_http::FetchBudget {
                connect_timeout: std::time::Duration::from_secs(1),
                request_timeout: std::time::Duration::from_millis(1200),
                package_timeout: std::time::Duration::from_secs(5),
            };
            let fetch = |name: &str| {
                remote_http::fetch_remote_pkg_file(
                    "net install",
                    &format!("http://{}/", server.addr),
                    name,
                    &format!("{name}.pkg"),
                    true,
                    CancelToken::new(),
                    budget,
                )
            };
            let real = fetch("alpha").unwrap_err();
            assert_eq!(real.rc(), RC_NET_REMOTE_FAILED);
            for name in ["beta", "gamma"] {
                let err = fetch(name).unwrap_err();
                assert_eq!(err.rc(), real.rc());
                assert_eq!(err.to_string(), real.to_string().replace("alpha", name));
            }
            assert_eq!(server.requests(), ["/alpha.pkg"]);
            // A do-file that tries again means it.
            assert!(fetch("beta").is_err());
            assert_eq!(server.requests(), ["/beta.pkg"]);
            answers.store(true, Ordering::Release);
            assert!(fetch("beta").is_ok());
            assert!(fetch("delta").is_ok());
            assert_eq!(server.requests(), ["/beta.pkg", "/delta.pkg"]);
        }

        #[test]
        fn tls_handshake_only_fallback_is_selective_and_non_sticky() {
            // Plaintext server on port A answers non-TLS bytes to an HTTPS ClientHello (simulating
            // `fmwww.bc.edu:443`), while port B serves the valid HTTP fallback response.
            let plain_listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let plain_addr = plain_listener.local_addr().unwrap();
            let plain_hits = Arc::new(Mutex::new(0usize));
            let plain_hits_bg = Arc::clone(&plain_hits);
            let plain_stop = Arc::new(AtomicBool::new(false));
            let plain_stop_bg = Arc::clone(&plain_stop);
            let plain_thread = std::thread::spawn(move || {
                for stream in plain_listener.incoming() {
                    if plain_stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(mut stream) = stream else {
                        continue;
                    };
                    *plain_hits_bg.lock().unwrap() += 1;
                    let mut buf = [0u8; 512];
                    let _ = stream.read(&mut buf);
                    let _ = stream.write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 5\r\nConnection: close\r\n\r\nplain",
                    );
                    let _ = stream.flush();
                }
            });

            let mut fallback_routes = BTreeMap::new();
            fallback_routes.insert(
                "/u/demo.pkg".to_string(),
                MockResponse::ok("v 3\nd 'DEMO'\nf demo.ado\ne\n"),
            );
            fallback_routes.insert(
                "/z/zzdnszz.pkg".to_string(),
                MockResponse::ok("v 3\nd 'ZZDNSZZ'\nf zzdnszz.ado\ne\n"),
            );
            let fallback_server = MockHttpServer::start(fallback_routes);

            let https_url =
                reqwest::Url::parse(&format!("https://{plain_addr}/u/demo.pkg")).unwrap();
            let http_url =
                reqwest::Url::parse(&format!("{}/u/demo.pkg", fallback_server.base_url())).unwrap();
            let budget = remote_http::FetchBudget {
                connect_timeout: std::time::Duration::from_secs(2),
                request_timeout: std::time::Duration::from_secs(3),
                package_timeout: std::time::Duration::from_secs(5),
            };

            // 1. Genuine TLS handshake failure triggers fallback and reports `used_fallback = true`.
            let (bytes, used_fallback) = remote_http::fetch_with_tls_handshake_fallback(
                "ssc install",
                "package demo",
                &https_url,
                &http_url,
                true,
                budget,
                CancelToken::new(),
            )
            .expect("TLS handshake error falls back to HTTP");
            assert!(used_fallback);
            assert!(String::from_utf8_lossy(&bytes).contains("DEMO"));
            assert_eq!(*plain_hits.lock().unwrap(), 1);
            assert_eq!(fallback_server.request_paths().len(), 1);

            // 1b. Package names containing `dns` must NOT suppress TLS handshake fallback!
            let dns_https =
                reqwest::Url::parse(&format!("https://{plain_addr}/z/zzdnszz.pkg")).unwrap();
            let dns_http =
                reqwest::Url::parse(&format!("{}/z/zzdnszz.pkg", fallback_server.base_url()))
                    .unwrap();
            let (dns_bytes, dns_fallback) = remote_http::fetch_with_tls_handshake_fallback(
                "ssc install",
                "package zzdnszz",
                &dns_https,
                &dns_http,
                true,
                budget,
                CancelToken::new(),
            )
            .expect("url containing 'dns' still falls back on TLS handshake error");
            assert!(dns_fallback);
            assert!(String::from_utf8_lossy(&dns_bytes).contains("ZZDNSZZ"));
            assert_eq!(*plain_hits.lock().unwrap(), 2);
            assert_eq!(fallback_server.request_paths().len(), 2);

            // 2. Non-sticky: a subsequent call still attempts HTTPS first.
            let (_, used_fallback_2) = remote_http::fetch_with_tls_handshake_fallback(
                "ssc install",
                "package demo",
                &https_url,
                &http_url,
                true,
                budget,
                CancelToken::new(),
            )
            .expect("second call tries HTTPS first");
            assert!(used_fallback_2);
            assert_eq!(*plain_hits.lock().unwrap(), 3);
            assert_eq!(fallback_server.request_paths().len(), 3);

            // 3. Connection refused (NOT a TLS handshake error) must NOT fall back to HTTP, even
            //    when the URL contains `tls` (`xtlsdvc`)!
            let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let closed_addr = closed_listener.local_addr().unwrap();
            drop(closed_listener);
            let closed_https =
                reqwest::Url::parse(&format!("https://{closed_addr}/x/xtlsdvc.pkg")).unwrap();
            let err = remote_http::fetch_with_tls_handshake_fallback(
                "ssc install",
                "package xtlsdvc",
                &closed_https,
                &http_url,
                true,
                budget,
                CancelToken::new(),
            )
            .unwrap_err();
            assert_eq!(err.rc(), RC_NET_HOST_NOT_FOUND);
            assert_eq!(
                fallback_server.request_paths().len(),
                3,
                "connection refused must never trigger HTTP fallback even if URL contains 'tls'"
            );

            plain_stop.store(true, Ordering::Release);
            let _ = TcpStream::connect(plain_addr);
            let _ = plain_thread.join();
        }

        #[test]
        fn manifest_declared_native_companions_install_without_disk_files() {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let mirror = base.join("mirror");
            fs::create_dir_all(&mirror).unwrap();

            // Write the serialized built-in manifest (containing `native_companion` entries such
            // as `reghdfe`) with ZERO `.ado` files on disk.
            fs::write(
                mirror.join(MANIFEST_FILE),
                builtin_manifest().to_json_pretty(),
            )
            .unwrap();

            let (mut session, _, plus) = make_session(&base);
            session.set_global_macro(MIRROR_GLOBAL, mirror.display().to_string());
            session
                .eval("ssc install reghdfe")
                .expect("ssc install native companion from manifest");
            assert!(
                fs::read_to_string(plus.join("r").join("reghdfe.ado"))
                    .unwrap()
                    .contains(COMPANION_STUB_MARKER)
            );

            // Also verify `net install ..., from(<mirror>)` against the same manifest without files.
            let (mut session2, _, plus2) = make_session(&base.join("s2"));
            session2
                .eval(&format!(
                    "net install ivreg2, from(\"{}\")",
                    mirror.display()
                ))
                .expect("net install native companion from manifest");
            assert!(
                fs::read_to_string(plus2.join("i").join("ivreg2.ado"))
                    .unwrap()
                    .contains(COMPANION_STUB_MARKER)
            );
        }

        #[test]
        fn transactional_commit_fault_injection_and_incomplete_rollback_reporting() {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let plus = base.join("plus");
            let a_dir = plus.join("a");
            let b_dir = plus.join("b");
            fs::create_dir_all(&a_dir).unwrap();
            fs::create_dir_all(&b_dir).unwrap();

            let existing_a = a_dir.join("alpha.ado");
            let stale_b = b_dir.join("beta_old.ado");
            let new_c = b_dir.join("gamma_new.ado");
            let ledger = plus.join(LEDGER_FILE);

            let orig_a = b"*! v1 alpha\n";
            let orig_stale = b"*! v1 stale\n";
            let orig_ledger = b"* 00000001\nS orig\nN alpha.pkg\n";
            let new_a = b"*! v2 alpha\n";
            let new_c_bytes = b"*! v2 gamma\n";
            let new_ledger = "* 00000001\nS new\nN alpha.pkg\n";

            let session = StataSession::new(&base);
            let dirs = CommitDirs::new(&session);
            let reset = || {
                let _ = fs::remove_file(&new_c);
                fs::write(&existing_a, orig_a).unwrap();
                fs::write(&stale_b, orig_stale).unwrap();
                fs::write(&ledger, orig_ledger).unwrap();
            };

            let make_planned = || {
                vec![
                    Planned {
                        staged: Staged {
                            file: "alpha.ado".to_string(),
                            sha256: source_sha256_hex(new_a),
                            bytes: new_a.to_vec(),
                            ancillary: false,
                        },
                        dir: a_dir.clone(),
                        path: existing_a.clone(),
                        ledger_rel: "a/alpha.ado".to_string(),
                        previous: Some(orig_a.to_vec()),
                        up_to_date: false,
                    },
                    Planned {
                        staged: Staged {
                            file: "gamma_new.ado".to_string(),
                            sha256: source_sha256_hex(new_c_bytes),
                            bytes: new_c_bytes.to_vec(),
                            ancillary: false,
                        },
                        dir: b_dir.clone(),
                        path: new_c.clone(),
                        ledger_rel: "b/gamma_new.ado".to_string(),
                        previous: None,
                        up_to_date: false,
                    },
                ]
            };

            let assert_restored = || {
                assert_eq!(fs::read(&existing_a).unwrap(), orig_a);
                assert_eq!(fs::read(&stale_b).unwrap(), orig_stale);
                assert_eq!(fs::read(&ledger).unwrap(), orig_ledger);
                assert!(!new_c.exists(), "newly added file must be rolled back");
            };

            // (a) Fail during stale-file backup rename -> rolls back alpha backup & keeps stale intact.
            reset();
            let err = commit_install_with_ops(
                &dirs,
                &make_planned(),
                std::slice::from_ref(&stale_b),
                &ledger,
                new_ledger,
                |from, to| {
                    if from == stale_b {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "injected stale removal failure",
                        ));
                    }
                    fs::rename(from, to)
                },
            )
            .unwrap_err();
            assert_eq!(err.rc(), RC_IO);
            assert!(err.to_string().contains("installation rolled back"));
            assert_restored();

            // (b) Fail during second member rename (`gamma_new.ado`) -> rolls back alpha & stale.
            reset();
            let err = commit_install_with_ops(
                &dirs,
                &make_planned(),
                std::slice::from_ref(&stale_b),
                &ledger,
                new_ledger,
                |from, to| {
                    if to == new_c {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "injected member rename failure",
                        ));
                    }
                    fs::rename(from, to)
                },
            )
            .unwrap_err();
            assert_eq!(err.rc(), RC_IO);
            assert!(err.to_string().contains("installation rolled back"));
            assert_restored();

            // (c) Fail during ledger rename -> rolls back BOTH members and stale file byte-for-byte.
            reset();
            let err = commit_install_with_ops(
                &dirs,
                &make_planned(),
                std::slice::from_ref(&stale_b),
                &ledger,
                new_ledger,
                |from, to| {
                    if to == ledger {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "injected ledger rename failure",
                        ));
                    }
                    fs::rename(from, to)
                },
            )
            .unwrap_err();
            assert_eq!(err.rc(), RC_IO);
            assert!(err.to_string().contains("installation rolled back"));
            assert_restored();

            // (d) Incomplete rollback: if a backup disappears before rollback, error explicitly
            //     reports `INCOMPLETE ROLLBACK` instead of falsely claiming success.
            reset();
            let mut captured_bak: Option<PathBuf> = None;
            let err = commit_install_with_ops(
                &dirs,
                &make_planned(),
                std::slice::from_ref(&stale_b),
                &ledger,
                new_ledger,
                |from, to| {
                    if from == existing_a {
                        captured_bak = Some(to.to_path_buf());
                    }
                    if to == ledger {
                        if let Some(bak) = captured_bak.take() {
                            let _ = fs::remove_file(bak);
                        }
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "injected ledger rename failure",
                        ));
                    }
                    fs::rename(from, to)
                },
            )
            .unwrap_err();
            assert_eq!(err.rc(), RC_IO);
            assert!(
                err.to_string().contains("INCOMPLETE ROLLBACK"),
                "expected INCOMPLETE ROLLBACK notice, got: {err}"
            );
        }

        #[test]
        fn concurrent_installs_into_same_plus_preserve_all_ledger_entries() {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let plus = base.join("rustata_home").join("ado").join("plus");

            let mut routes = BTreeMap::new();
            let names = ["cpkg1", "cpkg2", "cpkg3", "cpkg4", "cpkg5", "cpkg6"];
            for name in names {
                routes.insert(
                    format!("/c/{name}.pkg"),
                    MockResponse::ok(format!("v 3\nd '{name}'\nf {name}.ado\ne\n")),
                );
                routes.insert(
                    format!("/c/{name}.ado"),
                    MockResponse::ok(format!("program define {name}\nend\n")),
                );
            }
            let server = MockHttpServer::start(routes);
            let server_url = server.base_url();

            let handles: Vec<_> = names
                .iter()
                .map(|&name| {
                    let base_cl = base.clone();
                    let url_cl = server_url.clone();
                    std::thread::spawn(move || {
                        let work = base_cl.join(format!("work_{name}"));
                        fs::create_dir_all(&work).unwrap();
                        let mut session = StataSession::new(&work);
                        session.set_ignore_ambient_pkg_env(true);
                        session.set_ssc_base_url_override(Some(url_cl));
                        session.set_ado_sysdirs(AdoSysdirs {
                            personal: Some(
                                base_cl.join("rustata_home").join("ado").join("personal"),
                            ),
                            plus: Some(base_cl.join("rustata_home").join("ado").join("plus")),
                            oldplace: Some(base_cl.join("rustata_home").join("ado")),
                        });
                        session
                            .eval(&format!("ssc install {name}"))
                            .unwrap_or_else(|err| {
                                panic!("concurrent install {name} failed: {err}")
                            });
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("installer thread panicked");
            }

            let trk = fs::read_to_string(plus.join(LEDGER_FILE)).expect("ledger exists");
            let parsed = Ledger::parse(&trk);
            assert_eq!(
                parsed.entries.len(),
                names.len(),
                "lost concurrent ledger entry:\n{trk}"
            );
            for name in names {
                assert!(
                    plus.join("c").join(format!("{name}.ado")).is_file(),
                    "missing {name}.ado"
                );
                assert!(
                    parsed.find(name).is_some(),
                    "missing {name} in ledger:\n{trk}"
                );
            }
            // Ensure lockfile stays outside `PLUS` so directory listings remain clean.
            assert!(
                !plus.join(".rustata-pkg.lock").exists(),
                "lockfile must sit as hidden sibling outside PLUS"
            );

            // Symlink alias to `PLUS` must resolve to the exact same canonical lockfile, and a
            // cancelled `uninstall` waiting on a held lock must abort promptly with r(1) without
            // deleting any files!
            #[cfg(unix)]
            {
                let alias_dir = base.join("alias_root");
                fs::create_dir_all(&alias_dir).unwrap();
                let plus_alias = alias_dir.join("plus_link");
                std::os::unix::fs::symlink(&plus, &plus_alias).unwrap();

                let (mut holder_sess, _, _) = make_session(&base);
                let held_lock = acquire_install_lock(&holder_sess, &plus).expect("acquire lock");
                holder_sess.set_ado_sysdirs(AdoSysdirs {
                    personal: None,
                    plus: Some(plus_alias.clone()),
                    oldplace: None,
                });

                let mut waiter_sess = StataSession::new(base.join("work_cpkg1"));
                waiter_sess.set_ignore_ambient_pkg_env(true);
                waiter_sess.set_ado_sysdirs(AdoSysdirs {
                    personal: None,
                    plus: Some(plus_alias),
                    oldplace: None,
                });
                let cancel = waiter_sess.cancel_token().clone();
                let canceller = std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    cancel.cancel();
                });
                let err = waiter_sess
                    .eval("ssc uninstall cpkg1")
                    .expect_err("cancelled uninstall must abort while waiting on canonical lock");
                let _ = canceller.join();
                drop(held_lock);
                assert_eq!(err.rc(), INTERRUPTED_RC);
                assert!(
                    plus.join("c").join("cpkg1.ado").is_file(),
                    "cancelled uninstall must not delete files"
                );
            }
        }

        #[test]
        fn github_pure_source_pins_are_immutable_binary_free_and_catalog_backed() {
            let catalog = builtin_manifest();
            let mut seen = BTreeSet::new();
            for pin in GITHUB_PURE_SOURCE_PINS {
                assert!(
                    seen.insert(pin.package),
                    "duplicate GitHub pin {}",
                    pin.package
                );
                assert_eq!(
                    pin.full_sha.len(),
                    40,
                    "{}: full_sha must be 40-char commit SHA",
                    pin.package
                );
                assert!(
                    pin.full_sha.bytes().all(|b| b.is_ascii_hexdigit()),
                    "{}: non-hex full_sha",
                    pin.package
                );
                let pkg = catalog
                    .package(pin.package)
                    .unwrap_or_else(|| panic!("{} missing from builtin_manifest", pin.package));
                assert_eq!(pkg.kind, PackageKind::PureSource, "{}", pin.package);
                assert!(
                    pkg.opaque_binary_members().is_empty(),
                    "{}: pinned package must have zero binary members",
                    pin.package
                );
                assert!(
                    pkg.members
                        .iter()
                        .all(|m| m.sha256.as_deref().is_some_and(is_sha256_hex)),
                    "{}: every member must carry a 64-char SHA-256",
                    pin.package
                );
                assert_eq!(
                    pkg.git_sha.as_deref(),
                    Some(pin.full_sha),
                    "{}: catalog git_sha must match full 40-char pin",
                    pin.package
                );
            }
            for required in [
                "moremata",
                "boottest",
                "csdid",
                "drdid",
                "ftools",
                "colrspace",
                "xtabond2",
                "cmp",
                "palettes",
            ] {
                assert!(
                    github_pure_source_pin(required).is_some(),
                    "missing required GitHub pure-source pin {required}"
                );
            }
        }

        #[test]
        fn reserved_rustata_mlib_extension_is_refused_in_pkg_and_manifest() {
            let bad_pkg = parse_pkg_file("d 'BAD'\nf bad.ado\nf lbad.rustata-mlib\ne\n");
            assert_eq!(
                bad_pkg
                    .to_package("bad", "https://example.org/")
                    .unwrap_err()
                    .rc(),
                RC_UNSUPPORTED
            );
            // Trailing dot/space bypass attempts are refused on both `.mlib` and `.rustata-mlib`.
            assert!(is_opaque_binary("x.mlib."));
            assert!(is_opaque_binary("x.mlib. "));
            assert!(is_reserved_source_library_file("lfoo.rustata-mlib."));
            assert!(is_reserved_source_library_file("lfoo.rustata-mlib "));

            // Manifest declaring `.rustata-mlib` (in `file` or `path`) fails with r(199), not r(610),
            // through both `ssc install` and `net install`, before opening any member file.
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let mirror_reserved = base.join("mirror_reserved");
            fs::create_dir_all(&mirror_reserved).unwrap();
            let bad_manifest = format!(
                r#"{{"schema":"{MANIFEST_SCHEMA}","packages":[{{"name":"bad","version":"1","source":"s","bundle_license":null,"dependency_license":"MIT","kind":"pure_source","members":[{{"file":"lbad.rustata-mlib"}}]}}]}}"#
            );
            assert_eq!(
                MirrorManifest::from_json_with_rc(&bad_manifest)
                    .unwrap_err()
                    .0,
                RC_UNSUPPORTED
            );
            fs::write(mirror_reserved.join(MANIFEST_FILE), &bad_manifest).unwrap();
            let (mut session, _, plus) = make_session(&base);
            assert_eq!(
                session
                    .eval(&format!(
                        "net install bad, from(\"{}\")",
                        mirror_reserved.display()
                    ))
                    .unwrap_err()
                    .rc(),
                RC_UNSUPPORTED
            );
            session.set_global_macro(MIRROR_GLOBAL, mirror_reserved.display().to_string());
            assert_eq!(
                session.eval("ssc install bad").unwrap_err().rc(),
                RC_UNSUPPORTED
            );

            // Clean-room invariant: manifest mapping a benign `.ado` target to a
            // nonexistent `.mlib` / `.plugin` / `.rustata-mlib` source path MUST fail with r(199)
            // BEFORE any filesystem access (never r(601) file-not-found!).
            for (pkg, bad_path) in [
                ("sneakmlib", "sneakmlib/nonexistent.mlib"),
                ("sneakplug", "sneakplug/nonexistent.plugin"),
                ("sneakdot", "sneakdot/nonexistent.mlib."),
                ("sneakrmlib", "sneakrmlib/nonexistent.rustata-mlib"),
            ] {
                let dir = base.join(pkg);
                fs::create_dir_all(&dir).unwrap();
                let manifest = format!(
                    r#"{{"schema":"{MANIFEST_SCHEMA}","packages":[{{"name":"{pkg}","version":"1","source":"s","bundle_license":null,"dependency_license":"MIT","kind":"pure_source","members":[{{"file":"{pkg}.ado","path":"{bad_path}"}}]}}]}}"#
                );
                fs::write(dir.join(MANIFEST_FILE), manifest).unwrap();
                let (mut s, _, _) = make_session(&base);
                let err = s
                    .eval(&format!("net install {pkg}, from(\"{}\")", dir.display()))
                    .expect_err(pkg);
                assert_eq!(
                    err.rc(),
                    RC_UNSUPPORTED,
                    "{pkg} ({bad_path}) must fail r(199) before opening file, got: {err}"
                );
            }
            assert!(!plus.exists(), "refused installs must leave PLUS untouched");
        }

        #[test]
        fn loopback_source_only_mata_fallback_skips_mlib_and_builds_mata_library() {
            let ado = "*! version 1.0.0\nprogram define matapkg\n    mata: st_numscalar(\"m_out\", matapkg_twice(21))\nend\n";
            let mata = "*! version 1.0.0\nversion 14\nlocal RS real scalar\nmata:\n`RS' matapkg_twice(`RS' x)\n{\n    return(x * 2)\n}\nend\n";
            let pkg = "v 3\nd 'MATAPKG': hybrid .mata + .mlib package\nd Distribution-Date: 20261214\nf matapkg.ado\nf matapkg.mata\nf ../l/lmatapkg.mlib\ne\n";

            let mut routes = BTreeMap::new();
            routes.insert("/m/matapkg.pkg".to_string(), MockResponse::ok(pkg));
            routes.insert("/m/matapkg.ado".to_string(), MockResponse::ok(ado));
            routes.insert("/m/matapkg.mata".to_string(), MockResponse::ok(mata));
            // Trap route: must NEVER be fetched!
            routes.insert(
                "/l/lmatapkg.mlib".to_string(),
                MockResponse::ok(b"\x7fELFSHOULD_NEVER_FETCH".to_vec()),
            );

            // Negative controls: hard native plugins, ancillary-only .mata, empty .mata, disguised ELF .mata.
            routes.insert(
                "/h/hardplug.pkg".to_string(),
                MockResponse::ok(
                    "d 'HARDPLUG'\nf hardplug.ado\nf hardplug.mata\nf hardplug.plugin\ne\n",
                ),
            );
            routes.insert(
                "/p/platplug.pkg".to_string(),
                MockResponse::ok(
                    "d 'PLATPLUG'\nf platplug.ado\nf platplug.mata\ng LINUX64 platplug.so\ne\n",
                ),
            );
            routes.insert(
                "/a/ancmata.pkg".to_string(),
                MockResponse::ok(
                    "d 'ANCMATA'\nf ancmata.ado\na ancmata.mata\nf ../l/lancmata.mlib\ne\n",
                ),
            );
            routes.insert(
                "/e/emptymata.pkg".to_string(),
                MockResponse::ok(
                    "d 'EMPTYMATA'\nf emptymata.ado\nf emptymata.mata\nf ../l/lemptymata.mlib\ne\n",
                ),
            );
            routes.insert(
                "/e/emptymata.ado".to_string(),
                MockResponse::ok("program define emptymata\nend\n"),
            );
            routes.insert(
                "/e/emptymata.mata".to_string(),
                MockResponse::ok("* comment only, zero definitions\n"),
            );
            routes.insert(
                "/d/disgmata.pkg".to_string(),
                MockResponse::ok(
                    "d 'DISGMATA'\nf disgmata.ado\nf disgmata.mata\nf ../l/ldisgmata.mlib\ne\n",
                ),
            );
            routes.insert(
                "/d/disgmata.ado".to_string(),
                MockResponse::ok("program define disgmata\nend\n"),
            );
            routes.insert(
                "/d/disgmata.mata".to_string(),
                MockResponse::ok(b"\x7fELF\x02\x01disguised".to_vec()),
            );

            let server = MockHttpServer::start(routes);
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, _, plus) = make_session(&base);
            session.set_ssc_base_url_override(Some(server.base_url()));
            session.set_allow_loopback_http(true);

            // 1. Prime Mata index before install to verify index invalidation after install.
            session.eval("mata: _prime = 1").unwrap();

            // 2. `ssc describe matapkg` notes source-only `.mata` fallback.
            session.clear_output();
            session.eval("ssc describe matapkg").expect("describe");
            let desc = session.take_output();
            assert!(desc.contains("lmatapkg.mlib"), "{desc}");
            assert!(desc.contains("source-backed library"), "{desc}");

            // 3. `ssc install matapkg` skips `.mlib`, builds `.rustata-mlib`, and runs immediately.
            session
                .eval("ssc install matapkg")
                .expect("install matapkg");
            assert!(
                server
                    .request_paths()
                    .iter()
                    .all(|p| !p.ends_with(".mlib") && !p.ends_with(".mo")),
                "must never fetch .mlib/.mo over HTTP: {:?}",
                server.request_paths()
            );
            assert!(plus.join("m").join("matapkg.ado").is_file());
            assert!(plus.join("m").join("matapkg.mata").is_file());
            let rmlib = plus.join("l").join("lmatapkg.rustata-mlib");
            assert!(rmlib.is_file(), "source-backed library written");
            assert!(!plus.join("l").join("lmatapkg.mlib").exists());
            assert!(
                fs::read_to_string(&rmlib)
                    .unwrap()
                    .starts_with(crate::runtime::mata_runtime::LIBRARY_MAGIC)
            );
            // Works immediately in the SAME session (index invalidated).
            session
                .eval("matapkg")
                .expect("run matapkg in same session");
            assert_eq!(session.scalar("m_out"), Some(&StataScalar::Float(42.0)));
            // Works in a FRESH session via MataLibraryState autoload.
            let (mut fresh, _, _) = make_session(&base);
            fresh.eval("matapkg").expect("run matapkg in fresh session");
            assert_eq!(fresh.scalar("m_out"), Some(&StataScalar::Float(42.0)));

            // 4. `ssc uninstall matapkg` removes `.rustata-mlib` and invalidates the disk index
            //    (after `mata clear` or in a fresh session, autoloading no longer finds it).
            session.eval("ssc uninstall matapkg").expect("uninstall");
            assert!(!rmlib.exists());
            assert!(!plus.join("m").join("matapkg.ado").exists());
            session.eval("mata: mata clear").unwrap();
            assert_eq!(
                session
                    .eval("mata: st_numscalar(\"after_uninst\", matapkg_twice(2))")
                    .unwrap_err()
                    .rc(),
                3499
            );
            let (mut after_fresh, _, _) = make_session(&base);
            assert_eq!(
                after_fresh
                    .eval("mata: st_numscalar(\"after_uninst\", matapkg_twice(2))")
                    .unwrap_err()
                    .rc(),
                3499
            );

            // 5. All negative controls fail closed with r(199) and write ZERO files.
            for bad in ["hardplug", "platplug", "ancmata", "emptymata", "disgmata"] {
                let err = session.eval(&format!("ssc install {bad}")).expect_err(bad);
                assert_eq!(err.rc(), RC_UNSUPPORTED, "{bad}: {err}");
            }
            assert!(
                server.request_paths().iter().all(|p| !p.ends_with(".mlib")
                    && !p.ends_with(".plugin")
                    && !p.ends_with(".so")),
                "binaries must never be requested: {:?}",
                server.request_paths()
            );
            for dir in ["h", "p", "a", "e", "d"] {
                assert!(
                    !plus.join(dir).exists(),
                    "failed installs must write nothing under PLUS/{dir}"
                );
            }
        }

        #[test]
        fn github_pure_source_fallback_verifies_pinned_sha_and_stays_isolated_without_override() {
            let mut ssc_routes = BTreeMap::new();
            ssc_routes.insert(
                "/c/colrspace.pkg".to_string(),
                MockResponse::ok(
                    "d 'COLRSPACE': binary-only SSC release\nf colrspace.sthlp\nf lcolrspace.mlib\ne\n",
                ),
            );
            let ssc_server = MockHttpServer::start(ssc_routes);

            // 1. With SSC overridden and NO GitHub raw override, stays isolated (never hits public
            //    GitHub) and fails closed with r(199).
            let resolved_isolated = resolve_live_ssc(
                "ssc install",
                Some(ssc_server.base_url()),
                None,
                "colrspace",
                true,
                false,
                true,
                CancelToken::new(),
            )
            .expect("resolves ssc .pkg");
            assert!(!resolved_isolated.pinned);
            assert_eq!(
                resolved_isolated.package.opaque_binary_members(),
                vec!["lcolrspace.mlib"]
            );

            // 2. With GitHub raw override, resolves to the immutable commit pin and rejects any
            //    tampered byte with r(639) (RC_CHECKSUM) while leaving PLUS untouched.
            let mut gh_routes = BTreeMap::new();
            let pin = github_pure_source_pin("colrspace").unwrap();
            let prefix = format!("/{}/{}", pin.repo, pin.full_sha);
            gh_routes.insert(
                format!("{prefix}/colrspace.sthlp"),
                MockResponse::ok("tampered content"),
            );
            let gh_server = MockHttpServer::start(gh_routes);

            let resolved_gh = resolve_live_ssc(
                "ssc install",
                Some(ssc_server.base_url()),
                Some(gh_server.base_url()),
                "colrspace",
                true,
                true,
                true,
                CancelToken::new(),
            )
            .expect("resolves to GitHub pin");
            assert!(resolved_gh.pinned);
            assert!(resolved_gh.requires_mata_library);
            assert_eq!(
                resolved_gh.skipped_ssc_mata_binaries,
                vec!["lcolrspace.mlib"]
            );
            assert!(resolved_gh.origin.starts_with("github:benjann/colrspace@"));
            assert!(resolved_gh.package.opaque_binary_members().is_empty());

            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, _, plus) = make_session(&base);
            let err = install(&mut session, &resolved_gh, InstallOptions::default())
                .expect_err("tampered GitHub pin must fail SHA-256 verification");
            assert_eq!(err.rc(), RC_CHECKSUM, "{err}");
            assert!(!plus.exists(), "tampered install leaves PLUS untouched");
            assert!(
                ssc_server
                    .request_paths()
                    .iter()
                    .all(|p| !p.ends_with(".mlib")),
                "SSC .mlib must never be requested: {:?}",
                ssc_server.request_paths()
            );

            // 3. Fallback provenance enforces `requires_mata_library`: a pinned fallback whose
            //    source produces zero usable definitions fails closed r(199), while one with valid
            //    `*_source.sthlp` builds and autoloads cleanly.
            let synth_sthlp = b"{smcl}\n{* synthetic pure-source sthlp}\nmata:\nreal scalar sthlp_cube(real scalar x) return(x * x * x)\nend\n";
            let synth_empty = b"{smcl}\n{* no mata defs}\n";
            let sthlp_sha = source_sha256_hex(synth_sthlp);
            let empty_sha = source_sha256_hex(synth_empty);
            let mut synth_routes = BTreeMap::new();
            synth_routes.insert(
                "/synth_ok_source.sthlp".to_string(),
                MockResponse::ok(synth_sthlp.to_vec()),
            );
            synth_routes.insert(
                "/synth_empty_source.sthlp".to_string(),
                MockResponse::ok(synth_empty.to_vec()),
            );
            let synth_server = MockHttpServer::start(synth_routes);
            let make_fallback_resolved = |pkg_name: &str, file: &str, sha: &str| Resolved {
                package: MirrorPackage {
                    name: pkg_name.to_string(),
                    title: "synthetic pinned fallback".to_string(),
                    version: "1.0.0".to_string(),
                    git_sha: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
                    distribution_date: None,
                    source: "github:example/synth".to_string(),
                    bundle_license: None,
                    dependency_license: "MIT".to_string(),
                    kind: PackageKind::PureSource,
                    members: vec![MirrorMember {
                        file: file.to_string(),
                        path: Some(file.to_string()),
                        sha256: Some(sha.to_string()),
                        ancillary: false,
                    }],
                },
                source: ResolvedSource::Remote {
                    base_url: format!("{}/", synth_server.base_url()),
                    allow_loopback: true,
                },
                origin: "github:example/synth@0123456789ab".to_string(),
                pinned: true,
                fallback_note: None,
                skipped_ssc_mata_binaries: vec![format!("l{pkg_name}.mlib")],
                requires_mata_library: true,
            };

            let empty_res =
                make_fallback_resolved("synthempty", "synth_empty_source.sthlp", &empty_sha);
            let err = install(&mut session, &empty_res, InstallOptions::default())
                .expect_err("zero-def fallback must fail closed");
            assert_eq!(err.rc(), RC_UNSUPPORTED, "{err}");
            assert!(!plus.exists());

            let ok_res = make_fallback_resolved("synthok", "synth_ok_source.sthlp", &sthlp_sha);
            install(&mut session, &ok_res, InstallOptions::default()).expect("sthlp fallback");
            session
                .eval("mata: st_numscalar(\"scube\", sthlp_cube(4))")
                .expect("autoload from *_source.sthlp library");
            assert_eq!(session.scalar("scube"), Some(&StataScalar::Float(64.0)));
        }

        #[test]
        fn replace_removing_library_invalidates_index_long_names_disambiguate_and_local_guards_hold()
         {
            let tmp = tempfile::TempDir::new().unwrap();
            let base = fs::canonicalize(tmp.path()).unwrap();
            let (mut session, _, plus) = make_session(&base);

            // 1. Replace dropping a Mata library invalidates the cached index in the SAME session
            //    even for a previously uncalled library function.
            let v1_dir = base.join("repl_v1");
            fs::create_dir_all(&v1_dir).unwrap();
            fs::write(
                v1_dir.join("replpkg.pkg"),
                "d 'REPLPKG v1'\nf replpkg.ado\nf replpkg.mata\nf replpkg.mo\ne\n",
            )
            .unwrap();
            fs::write(v1_dir.join("replpkg.ado"), "program define replpkg\nend\n").unwrap();
            fs::write(
                v1_dir.join("replpkg.mata"),
                "real scalar repl_used() return(1)\nreal scalar repl_unused() return(2)\n",
            )
            .unwrap();
            session
                .eval(&format!(
                    "net install replpkg, from(\"{}\")",
                    v1_dir.display()
                ))
                .expect("install v1 hybrid .mo + .mata");
            // Prime index by calling `repl_used()`, leaving `repl_unused()` only in the disk index.
            session
                .eval("mata: st_numscalar(\"ru\", repl_used())")
                .expect("call repl_used");
            assert_eq!(session.scalar("ru"), Some(&StataScalar::Float(1.0)));

            // Replace with v2 (ado-only, no .mata). The stale `.rustata-mlib` is deleted AND the
            // cached index is invalidated so `repl_unused()` immediately returns r(3499).
            let v2_dir = base.join("repl_v2");
            fs::create_dir_all(&v2_dir).unwrap();
            fs::write(
                v2_dir.join("replpkg.pkg"),
                "d 'REPLPKG v2'\nf replpkg.ado\ne\n",
            )
            .unwrap();
            fs::write(
                v2_dir.join("replpkg.ado"),
                "program define replpkg\n    scalar repl_v2 = 1\nend\n",
            )
            .unwrap();
            session
                .eval(&format!(
                    "net install replpkg, from(\"{}\") replace",
                    v2_dir.display()
                ))
                .expect("replace v1 -> v2");
            assert!(!plus.join("l").join("lreplpkg.rustata-mlib").exists());
            assert_eq!(
                session
                    .eval("mata: st_numscalar(\"runused\", repl_unused())")
                    .unwrap_err()
                    .rc(),
                3499
            );

            // 2. Two long package names (> 31 chars) sharing a 35-char prefix get distinct
            //    `.rustata-mlib` files and can be installed, replaced, and uninstalled independently.
            let long_a = "long_shared_empirical_package_name_alpha";
            let long_b = "long_shared_empirical_package_name_beta";
            for (pkg, fn_name, val) in [(long_a, "long_fn_a", 11), (long_b, "long_fn_b", 22)] {
                let d = base.join(pkg);
                fs::create_dir_all(&d).unwrap();
                fs::write(
                    d.join(format!("{pkg}.pkg")),
                    format!("d '{pkg}'\nf {pkg}.ado\nf {pkg}.mata\ne\n"),
                )
                .unwrap();
                fs::write(
                    d.join(format!("{pkg}.ado")),
                    format!("program define {pkg}\nend\n"),
                )
                .unwrap();
                fs::write(
                    d.join(format!("{pkg}.mata")),
                    format!("real scalar {fn_name}() return({val})\n"),
                )
                .unwrap();
                session
                    .eval(&format!("net install {pkg}, from(\"{}\")", d.display()))
                    .expect("install long pkg");
            }
            let lib_a = plus.join("l").join(format!(
                "{}.{}",
                crate::runtime::mata_runtime::source_library_name(long_a),
                crate::runtime::mata_runtime::SOURCE_LIBRARY_EXT
            ));
            let lib_b = plus.join("l").join(format!(
                "{}.{}",
                crate::runtime::mata_runtime::source_library_name(long_b),
                crate::runtime::mata_runtime::SOURCE_LIBRARY_EXT
            ));
            assert_ne!(lib_a, lib_b);
            assert!(lib_a.is_file() && lib_b.is_file());
            session
                .eval("mata: st_numscalar(\"la\", long_fn_a())")
                .unwrap();
            session
                .eval("mata: st_numscalar(\"lb\", long_fn_b())")
                .unwrap();
            assert_eq!(session.scalar("la"), Some(&StataScalar::Float(11.0)));
            assert_eq!(session.scalar("lb"), Some(&StataScalar::Float(22.0)));
            session
                .eval(&format!("ssc uninstall {long_a}"))
                .expect("uninstall long_a");
            assert!(!lib_a.exists());
            assert!(lib_b.is_file());
            session.eval("mata: mata clear").unwrap();
            session
                .eval("mata: st_numscalar(\"lb2\", long_fn_b())")
                .unwrap();
            assert_eq!(session.scalar("lb2"), Some(&StataScalar::Float(22.0)));

            // 3. Local disguised ELF `.mata` and macro-bomb `.mata` both fail r(199) leaving PLUS clean.
            let disg_dir = base.join("local_disg");
            fs::create_dir_all(&disg_dir).unwrap();
            fs::write(
                disg_dir.join("locdisg.pkg"),
                "d 'LOCDISG'\nf locdisg.ado\nf locdisg.mata\ne\n",
            )
            .unwrap();
            fs::write(
                disg_dir.join("locdisg.ado"),
                "program define locdisg\nend\n",
            )
            .unwrap();
            fs::write(disg_dir.join("locdisg.mata"), b"\x7fELF\x02\x01bad").unwrap();
            assert_eq!(
                session
                    .eval(&format!(
                        "net install locdisg, from(\"{}\")",
                        disg_dir.display()
                    ))
                    .unwrap_err()
                    .rc(),
                RC_UNSUPPORTED
            );
            assert!(!plus.join("l").join("locdisg.ado").exists());

            let bomb_dir = base.join("local_bomb");
            fs::create_dir_all(&bomb_dir).unwrap();
            fs::write(
                bomb_dir.join("locbomb.pkg"),
                "d 'LOCBOMB'\nf locbomb.ado\nf locbomb.mata\ne\n",
            )
            .unwrap();
            fs::write(
                bomb_dir.join("locbomb.ado"),
                "program define locbomb\nend\n",
            )
            .unwrap();
            let mut bomb = String::from("local a XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX\n");
            for (p, n) in [
                ("a", "b"),
                ("b", "c"),
                ("c", "d"),
                ("d", "e"),
                ("e", "f"),
                ("f", "g"),
                ("g", "h"),
                ("h", "i"),
                ("i", "j"),
                ("j", "k"),
                ("k", "l"),
                ("l", "m"),
            ] {
                bomb.push_str(&format!("local {n} `{p}'`{p}'\n"));
            }
            bomb.push_str("mata:\nreal scalar f() return(1) // `m'\nend\n");
            fs::write(bomb_dir.join("locbomb.mata"), bomb).unwrap();
            assert_eq!(
                session
                    .eval(&format!(
                        "net install locbomb, from(\"{}\")",
                        bomb_dir.display()
                    ))
                    .unwrap_err()
                    .rc(),
                RC_UNSUPPORTED
            );
            assert!(!plus.join("l").join("locbomb.ado").exists());

            // 4. Crater's `stage_live_ssc_package_inner` stays strictly pure-source (r(199) on hybrid).
            let mut hyb_routes = BTreeMap::new();
            hyb_routes.insert(
                "/h/hybcrater.pkg".to_string(),
                MockResponse::ok(
                    "d 'H'\nf hybcrater.ado\nf hybcrater.mata\nf lhybcrater.mlib\ne\n",
                ),
            );
            let hyb_server = MockHttpServer::start(hyb_routes);
            let crater_plus = base.join("crater_plus");
            fs::create_dir_all(&crater_plus).unwrap();
            let err = stage_live_ssc_package_inner(
                "hybcrater",
                &crater_plus,
                Some(&hyb_server.base_url()),
                false,
                true,
            )
            .expect_err("Crater staging must stay strictly pure-source");
            assert_eq!(err.rc(), RC_UNSUPPORTED, "{err}");
        }

        #[test]
        fn binary_package_diagnostic_round_trips_and_never_leaks_host_paths() {
            // 1. Plugin package with a native equivalent (`ranktest`).
            let plugin_diag = BinaryPackageDiagnostic::for_refused_package(
                "ranktest",
                &[
                    "/home/alice/secret/ranktest.plugin".to_string(),
                    "C:\\Users\\alice\\ranktest.dll".to_string(),
                ],
                true,
            );
            assert_eq!(plugin_diag.kind, BINARY_PACKAGE_DIAGNOSTIC_KIND);
            assert_eq!(plugin_diag.package, "ranktest");
            assert_eq!(
                plugin_diag.binary_members,
                vec!["ranktest.plugin", "ranktest.dll"]
            );
            assert_eq!(plugin_diag.binary_kind, "plugin");
            let native = plugin_diag
                .native_equivalent
                .as_ref()
                .expect("ranktest has a native equivalent");
            assert_eq!(native.commands, ["ranktest"]);
            let cli_msg = plugin_diag.format_cli_message();
            assert!(
                !cli_msg.contains("alice")
                    && !cli_msg.contains("/home/")
                    && !cli_msg.contains("C:\\")
            );
            assert!(!plugin_diag.request_snippet.contains("alice"));
            assert_eq!(
                parse_binary_package_diagnostic(RC_UNSUPPORTED, &cli_msg),
                Some(plugin_diag)
            );

            // 2. Pure `.mlib` binary-only package without native equivalent.
            let mlib_diag = BinaryPackageDiagnostic::for_refused_package(
                "custompkg",
                &["lcustompkg.mlib".to_string()],
                false,
            );
            assert_eq!(mlib_diag.binary_kind, "mlib");
            assert!(mlib_diag.native_equivalent.is_none());
            assert_eq!(
                mlib_diag.source_install_hint,
                "net install custompkg, from(\"<source_url>\")"
            );
            assert_eq!(
                parse_binary_package_diagnostic(RC_UNSUPPORTED, &mlib_diag.format_cli_message()),
                Some(mlib_diag)
            );

            // 3. Mixed `.mlib` + `.so` and empty-list `OpaqueBinary` manifest.
            let mixed_diag = BinaryPackageDiagnostic::for_refused_package(
                "mixpkg",
                &["lmix.mlib".to_string(), "mix.so".to_string()],
                true,
            );
            assert_eq!(mixed_diag.binary_kind, "mixed");
            assert_eq!(
                parse_binary_package_diagnostic(RC_UNSUPPORTED, &mixed_diag.format_cli_message()),
                Some(mixed_diag)
            );
            let empty_diag = BinaryPackageDiagnostic::for_refused_package("platpkg", &[], true);
            assert_eq!(empty_diag.binary_kind, "plugin");
            assert!(empty_diag.binary_members.is_empty());
            assert_eq!(
                parse_binary_package_diagnostic(RC_UNSUPPORTED, &empty_diag.format_cli_message()),
                Some(empty_diag)
            );

            // 4. Runtime `MataError::UnsupportedBinaryMlib` parses privacy-safely with
            //    `context = "runtime_library"`, preserving `(providing fn())`, handling
            //    `(refusing to replace a compiled library)`, tolerating trailing `(r(199))`,
            //    and never misrepresenting runtime failures as a failed package install.
            let runtime_msg = "compiled Mata library /Users/bob/project/plus/l/lranktest.mlib (providing rk_eval()) is not supported: Rustata executes Mata source only (r(199))";
            let rt_diag = parse_binary_package_diagnostic(RC_UNSUPPORTED, runtime_msg)
                .expect("runtime .mlib error with trailing (r(199)) should parse");
            assert_eq!(rt_diag.context, BINARY_PACKAGE_CONTEXT_RUNTIME);
            assert_eq!(rt_diag.package, "lranktest");
            assert_eq!(rt_diag.function.as_deref(), Some("rk_eval"));
            assert_eq!(rt_diag.binary_members, vec!["lranktest.mlib"]);
            assert_eq!(rt_diag.binary_kind, "mlib");
            assert_eq!(
                rt_diag.source_install_hint,
                "net install <package>, from(\"<source_url>\")"
            );
            assert!(rt_diag.native_equivalent.is_some());
            assert!(!rt_diag.request_snippet.contains("bob"));
            assert!(!rt_diag.request_snippet.contains("/Users/"));
            let rt_cli = rt_diag.format_cli_message();
            assert!(
                !rt_cli
                    .to_ascii_lowercase()
                    .contains("nothing was installed")
            );
            assert!(rt_cli.contains("providing rk_eval()"));

            let replace_msg = "compiled Mata library /home/bob/ws/lfoo.mlib (refusing to replace a compiled library) is not supported: Rustata executes Mata source only";
            let repl_diag = parse_binary_package_diagnostic(RC_UNSUPPORTED, replace_msg)
                .expect("replace refusal must parse");
            assert_eq!(repl_diag.context, BINARY_PACKAGE_CONTEXT_RUNTIME);
            assert_eq!(repl_diag.binary_members, vec!["lfoo.mlib"]);
            assert!(repl_diag.function.is_none());
            assert!(!repl_diag.format_cli_message().contains("bob"));

            // 5. Strict basename sanitization strips Unicode bidi/format chars (e.g. U+202E)
            //    and preserves distinct >128-char basenames without prefix-collision truncation.
            let bidi_diag = BinaryPackageDiagnostic::for_refused_package(
                "bidipkg",
                &["evil\u{202E}name, extra.plugin".to_string()],
                true,
            );
            assert_eq!(bidi_diag.binary_members, vec!["evilnameextra.plugin"]);
            let prefix = "a".repeat(130);
            let long_a = format!("{prefix}.mlib");
            let long_b = format!("{prefix}.plugin");
            let long_diag = BinaryPackageDiagnostic::for_refused_package(
                "longnamepkg",
                &[long_a.clone(), long_b.clone()],
                true,
            );
            assert_eq!(long_diag.binary_kind, "mixed");
            assert_eq!(long_diag.binary_members, vec![long_a, long_b]);

            // 6. Platform-only `.pkg` preserves the real declared platform filename.
            let plat_pkg = parse_pkg_file("v 3\nd 'PLAT'\ng LINUX64 actual_linux.plugin\ne\n")
                .to_package("plat", "/tmp/x")
                .unwrap();
            assert_eq!(plat_pkg.members[0].file, "actual_linux.plugin");

            // 7. `l`-prefix stripping applies ONLY to runtime stems, never install package names,
            //    and every advertised native equivalent command is genuinely supported in Rustata.
            assert!(native_equivalent_for_binary_package("lranktest").is_none());
            let gtools_hint = native_equivalent_for_binary_package("gtools").expect("gtools hint");
            for unsupported in [
                "gtools",
                "gquantiles",
                "gcontract",
                "gtoplevelsof",
                "hashsort",
            ] {
                assert!(
                    !gtools_hint.commands.iter().any(|c| c == unsupported),
                    "unsupported command {unsupported} must never be advertised: {:?}",
                    gtools_hint.commands
                );
            }
            for pkg in [
                "ranktest",
                "fastgini",
                "fastreshape",
                "fcollapse",
                "xtregfe",
                "ppml",
                "ivreg2",
                "reghdfe",
                "gtools",
                "estout",
                "rdrobust",
            ] {
                let hint = native_equivalent_for_binary_package(pkg)
                    .unwrap_or_else(|| panic!("expected native hint for {pkg}"));
                assert!(!hint.commands.is_empty(), "{pkg}");
                for cmd in &hint.commands {
                    let known_core = matches!(
                        cmd.as_str(),
                        "reshape" | "collapse" | "areg" | "xtreg" | "poisson"
                    );
                    assert!(
                        known_core || is_native_dispatch(cmd),
                        "advertised command {cmd} for {pkg} is not verified native"
                    );
                }
            }

            assert!(
                parse_binary_package_diagnostic(
                    RC_UNSUPPORTED,
                    "compiled Mata library `mata matsave` is not supported: Rustata executes Mata source only"
                )
                .is_none()
            );
            assert!(
                parse_binary_package_diagnostic(
                    RC_UNSUPPORTED,
                    "command nosuchcommand is unrecognized"
                )
                .is_none()
            );
            // The same text parses at r(199) (section 4), so only the return code refuses it.
            assert!(parse_binary_package_diagnostic(111, replace_msg).is_none());
        }
    }
}
