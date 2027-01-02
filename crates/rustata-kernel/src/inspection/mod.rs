mod datasets;

use self::datasets::{NamedFiles, inner_path};
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::fs;
use std::path::{Path, PathBuf};

const IGNORED_DIR_NAMES: &[&str] = &[
    ".git",
    ".beads",
    "target",
    "node_modules",
    ".venv",
    ".venv-delegate",
    "__pycache__",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectAssetKind {
    DoFile,
    StataDataset,
    DelimitedDataset,
    PythonScript,
    RScript,
    PackageManifest,
    Documentation,
    TextData,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntrypointKind {
    DoFile,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateEntrypoint {
    pub path: PathBuf,
    pub kind: EntrypointKind,
    pub confidence: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingKind {
    MissingFile,
    MissingPackage,
    RestrictedData,
    ExternalToolRequired,
    EnvironmentMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectionFinding {
    pub kind: FindingKind,
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub subject: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectInventoryEntry {
    pub relative_path: PathBuf,
    pub kind: ProjectAssetKind,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectInventory {
    pub project_root: PathBuf,
    #[serde(default)]
    pub entries: Vec<ProjectInventoryEntry>,
}

impl ProjectInventory {
    pub fn scan(project_root: impl AsRef<Path>) -> Result<Self, InventoryError> {
        let project_root = project_root.as_ref();
        let mut entries = Vec::new();
        visit_directory(project_root, project_root, &mut entries)?;
        entries.sort_by(|left, right| left.relative_path.cmp(&right.relative_path));

        Ok(Self {
            project_root: project_root.to_path_buf(),
            entries,
        })
    }

    #[must_use]
    pub fn candidate_entrypoints(&self) -> Vec<CandidateEntrypoint> {
        let mut candidates = self
            .entries
            .iter()
            .filter(|entry| entry.kind == ProjectAssetKind::DoFile)
            .map(|entry| CandidateEntrypoint {
                path: self.project_root.join(&entry.relative_path),
                kind: EntrypointKind::DoFile,
                confidence: score_entrypoint(&entry.relative_path),
            })
            .collect::<Vec<_>>();

        candidates.sort_by(|left, right| {
            right
                .confidence
                .cmp(&left.confidence)
                .then_with(|| left.path.cmp(&right.path))
        });
        candidates
    }

    pub fn detect_findings(&self) -> Result<Vec<InspectionFinding>, InventoryError> {
        let mut findings = Vec::new();

        if self
            .entries
            .iter()
            .any(|entry| entry.kind == ProjectAssetKind::PythonScript)
        {
            findings.push(finding(
                FindingKind::ExternalToolRequired,
                "inspection.external_tool.python",
                "project contains Python scripts that require an external tool/runtime",
                Some("python".to_string()),
            ));
        }

        if self
            .entries
            .iter()
            .any(|entry| entry.kind == ProjectAssetKind::RScript)
        {
            findings.push(finding(
                FindingKind::ExternalToolRequired,
                "inspection.external_tool.r",
                "project contains R scripts that require an external tool/runtime",
                Some("r".to_string()),
            ));
        }

        if self
            .entries
            .iter()
            .any(|entry| entry.kind == ProjectAssetKind::PackageManifest)
        {
            findings.push(finding(
                FindingKind::MissingPackage,
                "inspection.install.package_manifest_present",
                "project declares external package dependencies that may need installation",
                None,
            ));
        }

        let (mut files, mut read) = (NamedFiles::default(), Vec::new());
        for entry in &self.entries {
            if entry.kind != ProjectAssetKind::DoFile {
                if looks_restricted_path(&entry.relative_path) {
                    findings.push(finding(
                        FindingKind::RestrictedData,
                        "inspection.data.restricted_path",
                        "project contains paths that suggest restricted or confidential data",
                        Some(entry.relative_path.display().to_string()),
                    ));
                }
                continue;
            }

            let do_path = self.project_root.join(&entry.relative_path);
            let contents =
                fs::read_to_string(&do_path).map_err(|source| InventoryError::ReadDir {
                    path: do_path.clone(),
                    source,
                })?;

            if contents.contains("ssc install") || contents.contains("net install") {
                findings.push(finding(
                    FindingKind::MissingPackage,
                    "inspection.install.stata_package_required",
                    "project contains Stata dependency package install commands",
                    Some(entry.relative_path.display().to_string()),
                ));
            }

            if contents.lines().any(|line| {
                let trimmed = line.trim_start();
                trimmed.starts_with("which ") || trimmed.starts_with("capture which ")
            }) {
                findings.push(finding(
                    FindingKind::MissingPackage,
                    "inspection.install.stata_dependency_check",
                    "project contains Stata dependency package availability checks",
                    Some(entry.relative_path.display().to_string()),
                ));
            }

            if contents.contains("/Users/")
                || contents.contains("/home/")
                || contents.contains("C:\\")
                || contents
                    .lines()
                    .any(|line| line.trim_start().starts_with("cd /"))
            {
                findings.push(finding(
                    FindingKind::EnvironmentMismatch,
                    "inspection.path.absolute_reference",
                    "project contains absolute path assumptions that may not hold in the current environment",
                    Some(entry.relative_path.display().to_string()),
                ));
            }

            if looks_restricted_text(&contents) {
                findings.push(finding(
                    FindingKind::RestrictedData,
                    "inspection.data.restricted_reference",
                    "project text suggests restricted or confidential data dependencies",
                    Some(entry.relative_path.display().to_string()),
                ));
            }

            let first = files.read.len();
            files.add(&contents, false);
            for name in &files.read[first..] {
                read.push((
                    resolve_reference_path(&entry.relative_path, name),
                    name.clone(),
                ));
            }
        }

        for (path, name) in read {
            // A do-file may run from another folder: a file counts wherever its path fits.
            let inner = inner_path(Path::new(&name));
            let in_project = |entry: &ProjectInventoryEntry| entry.relative_path.ends_with(inner);
            if !self.project_root.join(&path).exists()
                && !self.entries.iter().any(in_project)
                && !files.writes(&name)
            {
                findings.push(finding(
                    FindingKind::MissingFile,
                    "inspection.path.missing_dataset",
                    "project references a data input path that does not exist under the project root",
                    Some(path.display().to_string()),
                ));
            }
        }

        Ok(dedupe_findings(findings))
    }
}

#[derive(Debug)]
pub enum InventoryError {
    ReadDir {
        path: PathBuf,
        source: std::io::Error,
    },
    StripPrefix {
        path: PathBuf,
        source: std::path::StripPrefixError,
    },
}

impl Display for InventoryError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReadDir { path, source } => {
                write!(
                    f,
                    "failed to read project path {}: {source}",
                    path.display()
                )
            }
            Self::StripPrefix { path, source } => {
                write!(
                    f,
                    "failed to derive project-relative path for {}: {source}",
                    path.display()
                )
            }
        }
    }
}

impl Error for InventoryError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ReadDir { source, .. } => Some(source),
            Self::StripPrefix { source, .. } => Some(source),
        }
    }
}

fn visit_directory(
    project_root: &Path,
    directory: &Path,
    entries: &mut Vec<ProjectInventoryEntry>,
) -> Result<(), InventoryError> {
    let read_dir = fs::read_dir(directory).map_err(|source| InventoryError::ReadDir {
        path: directory.to_path_buf(),
        source,
    })?;

    for entry in read_dir {
        let entry = entry.map_err(|source| InventoryError::ReadDir {
            path: directory.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|source| InventoryError::ReadDir {
                path: path.clone(),
                source,
            })?;

        if file_type.is_dir() {
            if should_ignore_dir(&path) {
                continue;
            }
            visit_directory(project_root, &path, entries)?;
            continue;
        }

        if !file_type.is_file() {
            continue;
        }

        let relative_path = path
            .strip_prefix(project_root)
            .map_err(|source| InventoryError::StripPrefix {
                path: path.clone(),
                source,
            })?
            .to_path_buf();

        entries.push(ProjectInventoryEntry {
            kind: classify_path(&relative_path),
            relative_path,
            notes: Vec::new(),
        });
    }

    Ok(())
}

fn should_ignore_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(|name| IGNORED_DIR_NAMES.contains(&name))
        .unwrap_or(false)
}

fn classify_path(relative_path: &Path) -> ProjectAssetKind {
    let file_name = relative_path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.to_ascii_lowercase());
    match file_name.as_deref() {
        Some("readme") | Some("readme.md") => return ProjectAssetKind::Documentation,
        Some("requirements.txt")
        | Some("pyproject.toml")
        | Some("setup.py")
        | Some("environment.yml")
        | Some("renv.lock")
        | Some("description") => return ProjectAssetKind::PackageManifest,
        _ => {}
    }

    let extension = relative_path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase());

    match extension.as_deref() {
        Some("do") => ProjectAssetKind::DoFile,
        Some("dta") => ProjectAssetKind::StataDataset,
        Some("csv") | Some("tsv") => ProjectAssetKind::DelimitedDataset,
        Some("py") => ProjectAssetKind::PythonScript,
        Some("r") => ProjectAssetKind::RScript,
        Some("md") => ProjectAssetKind::Documentation,
        Some("txt") => ProjectAssetKind::TextData,
        _ => ProjectAssetKind::Other,
    }
}

fn score_entrypoint(relative_path: &Path) -> u8 {
    let file_name = relative_path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.to_ascii_lowercase())
        .unwrap_or_default();

    let depth = relative_path.components().count().saturating_sub(1);
    let mut score = 60u8;

    if depth == 0 {
        score = score.saturating_add(15);
    }

    if matches!(file_name.as_str(), "master.do" | "main.do" | "run.do") {
        score = score.saturating_add(25);
    } else if file_name.contains("analysis") {
        score = score.saturating_add(15);
    } else if file_name.contains("master") || file_name.contains("main") {
        score = score.saturating_add(10);
    }

    score.min(99)
}

fn resolve_reference_path(do_relative_path: &Path, argument_text: &str) -> PathBuf {
    let argument = PathBuf::from(argument_text);
    if argument.is_absolute() {
        return argument;
    }

    match do_relative_path.parent() {
        Some(parent) => parent.join(argument),
        None => argument,
    }
}

fn looks_restricted_path(path: &Path) -> bool {
    let haystack = path.display().to_string().to_ascii_lowercase();
    haystack.contains("restricted")
        || haystack.contains("confidential")
        || haystack.contains("private")
        || haystack.contains("proprietary")
}

fn looks_restricted_text(text: &str) -> bool {
    let haystack = text.to_ascii_lowercase();
    haystack.contains("restricted data")
        || haystack.contains("confidential")
        || haystack.contains("private data")
        || haystack.contains("proprietary data")
}

fn finding(
    kind: FindingKind,
    code: &str,
    message: &str,
    subject: Option<String>,
) -> InspectionFinding {
    InspectionFinding {
        kind,
        code: code.to_string(),
        message: message.to_string(),
        subject,
    }
}

fn dedupe_findings(mut findings: Vec<InspectionFinding>) -> Vec<InspectionFinding> {
    findings.sort_by(|left, right| {
        left.code
            .cmp(&right.code)
            .then_with(|| left.subject.cmp(&right.subject))
    });
    findings.dedup_by(|left, right| left.code == right.code && left.subject == right.subject);
    findings
}
