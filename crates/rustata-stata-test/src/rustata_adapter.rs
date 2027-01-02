//! Rustata differential engine: runs every case in a fresh, confined `rustata-cli` process via
//! the hidden `__diff-capture` protocol (never in-process), so the binary under test is exactly
//! the shipped CLI and its side effects are confined to the per-run stage.

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use rustata_kernel::runtime::validate::check_source;
use rustata_kernel::{
    ColumnData, ExecutionTraceEntry, PackedNum, StataDataset, StataMissing,
    StataStorageType as KernelStorageType, StrLValue,
};
use serde::{Deserialize, Serialize};

use crate::driver::{
    ConfinedCommand, Sandbox, Stage, analyze_segments, normalize_stage_paths, read_stage_output,
    run_confined, safe_fs,
};
use crate::schema::{
    CapturedObservation, CapturedRun, CellValue, ConfinementEvidence, DatasetSnapshot, DiffCase,
    MissingTag, NumericCell, StataStorageType, VariableSnapshot,
};
use crate::{DifferentialEngine, DifferentialError};

/// Explicit `rustata-cli` binary (skips cargo provisioning).
pub const ENV_CLI_BIN: &str = "RUSTATA_CLI_BIN";
/// Must equal `rustata-cli`'s `DIFF_CAPTURE_PROTOCOL_VERSION` (v2: `checkpoint_capture_refusals`).
const DIFF_CAPTURE_PROTOCOL_VERSION: u32 = 2;
const ENGINE_NAME: &str = "rustata-kernel";
const FILE_REQUEST: &str = "__rustata_diffcap_request.json";
const FILE_RESPONSE: &str = "__rustata_diffcap_response.json";
const FILE_CLI_STDOUT: &str = "__rustata_cli_stdout.txt";
const FILE_CLI_STDERR: &str = "__rustata_cli_stderr.txt";

/// Differential test engine backed by a fresh `rustata-cli __diff-capture` subprocess.
#[derive(Debug, Default, Clone)]
pub struct RustataEngine {
    cli_override: Option<PathBuf>,
    extra_envs: Vec<(OsString, OsString)>,
}

impl RustataEngine {
    /// Engine using `RUSTATA_CLI_BIN` or, if unset, a freshly cargo-provisioned `rustata-cli`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cli_override: None,
            extra_envs: Vec::new(),
        }
    }

    /// Engine pinned to an explicit CLI binary (tests, alternate builds).
    #[must_use]
    pub fn with_cli_binary(path: impl Into<PathBuf>) -> Self {
        Self {
            cli_override: Some(path.into()),
            extra_envs: Vec::new(),
        }
    }

    /// Append an environment variable forwarded to the confined `rustata-cli` subprocess.
    #[must_use]
    pub fn with_env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.extra_envs.push((key.into(), value.into()));
        self
    }

    /// Resolve the CLI binary: explicit override, then `RUSTATA_CLI_BIN`, then provisioning.
    pub fn cli_binary(&self) -> Result<PathBuf, DifferentialError> {
        if let Some(path) = &self.cli_override {
            return Ok(path.clone());
        }
        if let Some(raw) = env::var_os(ENV_CLI_BIN).filter(|v| !v.is_empty()) {
            let path = PathBuf::from(raw);
            if !path.is_file() {
                return Err(DifferentialError::EngineFailure {
                    engine: ENGINE_NAME.to_string(),
                    message: format!("{ENV_CLI_BIN} points to missing binary {}", path.display()),
                });
            }
            return Ok(path);
        }
        provisioned_cli_binary()
    }
}

static PROVISIONED_CLI: OnceLock<Result<PathBuf, String>> = OnceLock::new();

/// Per-process cached [`provision_cli_binary`] for the workspace's default target directory.
pub fn provisioned_cli_binary() -> Result<PathBuf, DifferentialError> {
    PROVISIONED_CLI
        .get_or_init(|| provision_cli_binary(None).map_err(|err| err.to_string()))
        .clone()
        .map_err(|message| DifferentialError::EngineFailure {
            engine: ENGINE_NAME.to_string(),
            message,
        })
}

/// Whether `cargo test` set this variable to describe the package under test, as opposed to a
/// setting of the user such as `CARGO_BUILD_JOBS` or `CARGO_PROFILE_DEV_DEBUG`.
///
/// A cargo started by a test must not inherit these. Build scripts watch some of them: `ring` asks
/// to run again when `CARGO_MANIFEST_DIR` or `CARGO_PKG_NAME` changes. With them, the CLI build
/// inside the suite rebuilt `ring`, `rustls`, `reqwest` and `rustata-kernel`, and so did the next
/// build from a shell, where they are unset again, without any change to the source.
fn describes_the_running_test(name: &str) -> bool {
    matches!(
        name,
        "CARGO_MANIFEST_DIR"
            | "CARGO_MANIFEST_PATH"
            | "CARGO_MANIFEST_LINKS"
            | "CARGO_CRATE_NAME"
            | "CARGO_BIN_NAME"
            | "CARGO_PRIMARY_PACKAGE"
            | "CARGO_TARGET_TMPDIR"
            | "OUT_DIR"
    ) || name.starts_with("CARGO_PKG_")
        || name.starts_with("CARGO_BIN_EXE_")
}

/// Build (or confirm fresh) `rustata-cli` with `cargo build --locked --bin rustata-cli` in the
/// profile matching this test build, returning cargo's reported executable. Omitting `-p`, together
/// with the shared dev-dependency `rustata-test-features`, resolves the same features as every test
/// build, so this never compiles `rustata-kernel` a second time (`one_feature_graph` checks it).
/// Cargo's fingerprinting rebuilds a missing or stale binary, so tests never run an old CLI.
pub fn provision_cli_binary(target_dir: Option<&Path>) -> Result<PathBuf, DifferentialError> {
    let fail = |message: String| DifferentialError::EngineFailure {
        engine: ENGINE_NAME.to_string(),
        message,
    };
    let manifest = crate::bundles::workspace_root().join("Cargo.toml");
    let cargo = env::var_os("CARGO")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| OsString::from("cargo"));
    let mut cmd = Command::new(cargo);
    cmd.args(["build", "--locked", "--manifest-path"])
        .arg(&manifest)
        .args([
            "--bin",
            "rustata-cli",
            "--message-format=json-render-diagnostics",
        ]);
    if !cfg!(debug_assertions) {
        cmd.arg("--release");
    }
    if let Some(dir) = target_dir {
        cmd.arg("--target-dir").arg(dir);
    }
    for (name, _) in env::vars_os() {
        if name.to_str().is_some_and(describes_the_running_test) {
            cmd.env_remove(&name);
        }
    }
    let out = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| fail(format!("cannot run cargo to provision rustata-cli: {err}")))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        let tail: Vec<&str> = stderr.lines().rev().take(20).collect();
        return Err(fail(format!(
            "cargo build -p rustata-cli failed ({}): {}",
            out.status,
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        )));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let executable = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|msg| {
            msg["reason"] == "compiler-artifact" && msg["target"]["name"] == "rustata-cli"
        })
        .find_map(|msg| msg["executable"].as_str().map(PathBuf::from))
        .ok_or_else(|| fail("cargo did not report a rustata-cli executable".to_string()))?;
    if !executable.is_file() {
        return Err(fail(format!(
            "provisioned rustata-cli {} does not exist",
            executable.display()
        )));
    }
    Ok(executable)
}

#[derive(Debug, Serialize)]
struct WireRequest<'a> {
    protocol_version: u32,
    case_id: &'a str,
    working_directory: &'a Path,
    segments: Vec<WireSegment<'a>>,
    capture: WireCaptureSpec<'a>,
    /// Restricted execution: nested `do`/`run`/`include` and `.ado` autoloads may only use
    /// `admitted_sources` beneath `working_directory`, verified by SHA-256 before execution.
    restricted: bool,
    /// Admitted executable sources (stage-relative path -> SHA-256 of the staged bytes).
    admitted_sources: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
struct WireSegment<'a> {
    source: &'a str,
    checkpoint: bool,
    capture_terminal: bool,
    starts_in_semicolon_delimit: bool,
}

#[derive(Debug, Serialize)]
struct WireCaptureSpec<'a> {
    required_scalars: Vec<String>,
    required_matrices: Vec<String>,
    require_sample: bool,
    compare_dataset: bool,
    capture_output_files: &'a [String],
}

#[derive(Debug, Deserialize)]
struct WireResponse {
    protocol_version: u32,
    case_id: String,
    checkpoints: Vec<CapturedObservation>,
    /// Per-checkpoint diagnostic (segment error and / or refused artifact reads). Required:
    /// never silently dropped.
    checkpoint_diagnostics: Vec<Option<String>>,
    /// Per-checkpoint refused / failed output-artifact reads (symlink, non-regular file,
    /// escape, I/O error). Required: any entry fails the run.
    checkpoint_capture_refusals: Vec<Vec<String>>,
    eof_rc: i32,
    eof_completed: bool,
    eof_diagnostic: Option<String>,
    execution_trace: Vec<ExecutionTraceEntry>,
    state_root: PathBuf,
    transcript_path: Option<PathBuf>,
    state_error: Option<String>,
}

impl DifferentialEngine for RustataEngine {
    fn name(&self) -> &str {
        ENGINE_NAME
    }

    fn execute(&self, case: &DiffCase) -> Result<CapturedObservation, DifferentialError> {
        crate::reject_multi_checkpoint_legacy(case)?;
        self.execute_run(case)?
            .checkpoints
            .into_iter()
            .next()
            .ok_or_else(|| {
                DifferentialError::InvalidCase(format!(
                    "case {:?} has no checkpoint to project; use execute_run",
                    case.case_id
                ))
            })
    }

    fn execute_run(&self, case: &DiffCase) -> Result<CapturedRun, DifferentialError> {
        // One verified in-memory snapshot of every input (a case already materialized by the
        // differential runner is reused as-is: no host file is reread).
        let snapshot = crate::driver::VerifiedInputSnapshot::materialize(case)?;
        let case = snapshot.case();
        let plan = case
            .checkpoint_segments()
            .map_err(DifferentialError::InvalidCase)?;
        let fail = |message: String| DifferentialError::EngineFailure {
            engine: ENGINE_NAME.to_string(),
            message,
        };

        let sandbox = Sandbox::resolve_for_mode(ENGINE_NAME)?;
        let cli = self.cli_binary()?;
        let mut stage = Stage::new()?;
        stage.stage_inputs(case)?;
        let admitted_sources: BTreeMap<String, String> = stage
            .staged_inputs()
            .iter()
            .filter(|(rel, _)| crate::clean_room::is_admitted_source(case, rel))
            .map(|(rel, sha)| (rel.clone(), sha.clone()))
            .collect();

        let layouts = analyze_segments(&plan);
        let mut segments: Vec<WireSegment<'_>> = plan
            .segments
            .iter()
            .zip(&layouts)
            .map(|(source, layout)| WireSegment {
                source,
                checkpoint: true,
                capture_terminal: layout.capture_terminal,
                starts_in_semicolon_delimit: layout.starts_semicolon,
            })
            .collect();
        if case.multi_checkpoint {
            let layout = layouts[plan.segments.len()];
            segments.push(WireSegment {
                source: &plan.suffix,
                checkpoint: false,
                capture_terminal: layout.capture_terminal,
                starts_in_semicolon_delimit: layout.starts_semicolon,
            });
        }
        let request = WireRequest {
            protocol_version: DIFF_CAPTURE_PROTOCOL_VERSION,
            case_id: &case.case_id,
            working_directory: stage.path(),
            segments,
            restricted: true,
            admitted_sources,
            capture: WireCaptureSpec {
                // Required, optional and absent observables are all captured; presence rules
                // are enforced by the comparator.
                required_scalars: case.captured_scalars(),
                required_matrices: case.captured_matrices(),
                require_sample: case.require_sample,
                compare_dataset: case.compare_dataset,
                capture_output_files: &case.capture_output_files,
            },
        };
        let request_path = stage.path().join(FILE_REQUEST);
        let response_path = stage.path().join(FILE_RESPONSE);
        safe_fs::write_beneath(
            stage.path(),
            FILE_REQUEST,
            &serde_json::to_vec(&request)?,
            0o444,
        )?;

        let mut envs = vec![
            (
                OsString::from("RUSTATA_STATE_ROOT"),
                stage.state_root().into_os_string(),
            ),
            (OsString::from("TMPDIR"), stage.statatmp().into_os_string()),
            (OsString::from("RUSTATA_THREADS"), OsString::from("1")),
            (OsString::from("RAYON_NUM_THREADS"), OsString::from("1")),
        ];
        envs.extend(self.extra_envs.iter().cloned());
        let mut args = vec![OsString::from("__diff-capture")];
        // Older frozen baseline binaries (e.g. an old `$BASELINE_CLI`) do not accept
        // `--threads` and rely on `RUSTATA_THREADS=1` / `RAYON_NUM_THREADS=1` in `envs`.
        if self.cli_override.is_none() {
            args.push(OsString::from("--threads"));
            args.push(OsString::from("1"));
        }
        args.extend([
            OsString::from("--request"),
            request_path.into_os_string(),
            OsString::from("--response"),
            response_path.clone().into_os_string(),
        ]);
        let command = ConfinedCommand {
            program: cli,
            args,
            envs,
            stdout: Some(stage.path().join(FILE_CLI_STDOUT)),
            stderr: stage.path().join(FILE_CLI_STDERR),
        };
        let status = run_confined(&sandbox, &stage, &command, case.timeout_secs, ENGINE_NAME)?;
        let stderr_text = read_stage_output(stage.path(), FILE_CLI_STDERR)
            .ok()
            .flatten()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        let stderr_lines: Vec<&str> = stderr_text.lines().collect();
        let stderr_tail = crate::driver::bounded_diagnostic(&stderr_lines).unwrap_or_default();

        let raw = match read_stage_output(stage.path(), FILE_RESPONSE) {
            Ok(Some(bytes)) => String::from_utf8(bytes)
                .map_err(|err| fail(format!("non-UTF-8 __diff-capture response: {err}")))?,
            Ok(None) => {
                return Err(fail(format!(
                    "rustata-cli exited with {status} without a response ({}); stderr: {stderr_tail}",
                    response_path.display()
                )));
            }
            Err(err) => return Err(fail(format!("unsafe __diff-capture response: {err}"))),
        };
        let response: WireResponse = serde_json::from_str(&raw)
            .map_err(|err| fail(format!("malformed __diff-capture response: {err}")))?;
        if let Some(state_error) = &response.state_error {
            return Err(fail(format!(
                "rustata-cli session state persistence failed (RUSTATA_STATE_ROOT={}): {state_error}",
                response.state_root.display()
            )));
        }
        if !status.success() {
            return Err(fail(format!(
                "rustata-cli exited with {status}; stderr: {stderr_tail}"
            )));
        }
        if response.protocol_version != DIFF_CAPTURE_PROTOCOL_VERSION
            || response.case_id != case.case_id
            || response.checkpoints.len() != plan.segments.len()
            || response.checkpoint_diagnostics.len() != response.checkpoints.len()
            || response.checkpoint_capture_refusals.len() != response.checkpoints.len()
        {
            return Err(fail(format!(
                "inconsistent __diff-capture response (protocol {}, case {:?}, {} checkpoint(s) / {} diagnostic(s) / {} refusal record(s) for {} marker(s))",
                response.protocol_version,
                response.case_id,
                response.checkpoints.len(),
                response.checkpoint_diagnostics.len(),
                response.checkpoint_capture_refusals.len(),
                plan.segments.len()
            )));
        }
        // A refused / failed output-artifact read (symlink escape, non-regular file, ...) is an
        // engine failure at ANY checkpoint, an expected-error checkpoint included: it is never
        // treated as an absent output.
        if let Some((k, refused)) = response
            .checkpoint_capture_refusals
            .iter()
            .enumerate()
            .find(|(_, refused)| !refused.is_empty())
        {
            let diagnostic = response.checkpoint_diagnostics[k]
                .as_deref()
                .map(|d| normalize_stage_paths(d, stage.path()))
                .unwrap_or_default();
            return Err(fail(format!(
                "checkpoint {k}: output capture refused {} artifact read(s): {} (diagnostic: {diagnostic})",
                refused.len(),
                normalize_stage_paths(&refused.join("; "), stage.path())
            )));
        }

        if response.eof_completed && response.eof_rc == 0 {
            check_validate_accepts(case).map_err(fail)?;
        }
        let checkpoints = response
            .checkpoints
            .into_iter()
            .map(|mut obs| {
                obs.stdout = normalize_stage_paths(&obs.stdout, stage.path());
                obs
            })
            .collect();
        let confinement: ConfinementEvidence = stage.evidence(
            &sandbox,
            Some(response.state_root),
            response.transcript_path,
        );
        Ok(CapturedRun {
            checkpoints,
            eof_rc: response.eof_rc,
            eof_completed: response.eof_completed,
            eof_diagnostic: response
                .eof_diagnostic
                .map(|d| normalize_stage_paths(&d, stage.path())),
            execution_trace: response.execution_trace,
            confinement: Some(confinement),
        })
    }
}

/// `rustata validate` must accept every do-file that ran without an error.
fn check_validate_accepts(case: &DiffCase) -> Result<(), String> {
    let found = match check_source(&case.case_id, case.do_script.as_bytes()) {
        Ok(checked) if checked.problems.is_empty() => return Ok(()),
        Ok(checked) => format!("{:?}", checked.problems),
        Err(err) => err.to_string(),
    };
    Err(format!("`validate` rejects a do-file that runs: {found}"))
}

fn packed_to_cell<P: PackedNum>(c: &P) -> CellValue {
    CellValue::Numeric(match c.missing_tag() {
        Some(m) => NumericCell::Missing(convert_missing(m)),
        None => NumericCell::Finite(c.finite_f64().expect("finite")),
    })
}

/// Convert a live `rustata_kernel::StataDataset` into a differential `DatasetSnapshot`.
#[must_use]
pub fn dataset_to_snapshot(ds: &StataDataset) -> DatasetSnapshot {
    let variables = ds
        .variables()
        .iter()
        .map(|var| {
            let values = match var.data() {
                ColumnData::Byte(col) => col.iter().map(packed_to_cell).collect(),
                ColumnData::Int(col) => col.iter().map(packed_to_cell).collect(),
                ColumnData::Long(col) => col.iter().map(packed_to_cell).collect(),
                ColumnData::Float(col) => col.iter().map(packed_to_cell).collect(),
                ColumnData::Double(col) => col.iter().map(packed_to_cell).collect(),
                ColumnData::Str(col) => col
                    .iter()
                    .map(|b| match std::str::from_utf8(b) {
                        Ok(valid) => CellValue::Str(valid.to_string()),
                        Err(_) => CellValue::StrBytes(b.to_vec()),
                    })
                    .collect(),
                ColumnData::StrL(col) => col
                    .iter()
                    .map(|v| match v {
                        StrLValue::Text(s) => CellValue::StrLText(s.clone()),
                        StrLValue::Binary(b) => CellValue::StrLBinary(b.clone()),
                    })
                    .collect(),
            };
            VariableSnapshot {
                name: var.name.clone(),
                storage_type: convert_storage_type(var.storage_type()),
                label: var.label.clone(),
                display_format: var.display_format.clone(),
                value_label_name: var.value_label_name.clone(),
                values,
            }
        })
        .collect();

    DatasetSnapshot {
        dataset_label: ds.dataset_label().map(str::to_string),
        n_obs: ds.n_obs(),
        variables,
        value_labels: ds.value_labels().clone(),
        characteristics: ds.characteristics().clone(),
        sort_keys: ds.sort_keys().to_vec(),
        unordered_tie_keys: None,
    }
}

const fn convert_storage_type(st: KernelStorageType) -> StataStorageType {
    match st {
        KernelStorageType::Byte => StataStorageType::Byte,
        KernelStorageType::Int => StataStorageType::Int,
        KernelStorageType::Long => StataStorageType::Long,
        KernelStorageType::Float => StataStorageType::Float,
        KernelStorageType::Double => StataStorageType::Double,
        KernelStorageType::Str(w) => StataStorageType::Str(w),
        KernelStorageType::StrL => StataStorageType::StrL,
    }
}

fn convert_missing(m: StataMissing) -> MissingTag {
    MissingTag::parse_tag(m.as_str()).expect("StataMissing and MissingTag share all 27 tags")
}

#[cfg(test)]
mod tests {
    use super::describes_the_running_test;

    #[test]
    fn a_cargo_started_by_a_test_keeps_settings_but_not_the_package_under_test() {
        // `cargo test` sets these for every test program. All that this process has must go, or
        // `ring`'s build script runs again.
        for (name, _) in std::env::vars() {
            if name.starts_with("CARGO_PKG_") || name.starts_with("CARGO_MANIFEST_") {
                assert!(describes_the_running_test(&name), "{name}");
            }
        }
        for name in [
            "CARGO_MANIFEST_DIR",
            "CARGO_MANIFEST_LINKS",
            "CARGO_PKG_NAME",
            "CARGO_PKG_VERSION_PRE",
            "OUT_DIR",
        ] {
            assert!(
                describes_the_running_test(name),
                "{name} is watched by ring"
            );
        }
        for name in [
            "CARGO",
            "CARGO_HOME",
            "CARGO_TARGET_DIR",
            "CARGO_BUILD_JOBS",
            "CARGO_INCREMENTAL",
            "CARGO_PROFILE_DEV_DEBUG",
            "CARGO_NET_OFFLINE",
            "RUSTFLAGS",
            "RUSTC_WRAPPER",
            "RUSTATA_STATA_MODE",
            "PATH",
        ] {
            assert!(!describes_the_running_test(name), "{name} is a setting");
        }
    }
}
