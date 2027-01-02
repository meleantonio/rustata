use rustata_kernel::{ProjectAssetKind, ProjectInventory};
use std::fs;
use std::path::PathBuf;
use tempfile::tempdir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn scans_project_assets_with_classification_and_sorting() {
    let tempdir = tempdir().expect("tempdir");
    let root = tempdir.path();

    fs::create_dir_all(root.join("analysis")).expect("analysis dir");
    fs::create_dir_all(root.join("data")).expect("data dir");
    fs::create_dir_all(root.join(".git")).expect("git dir");

    fs::write(root.join("analysis/main.do"), "use auto.dta, clear\n").expect("write do file");
    fs::write(root.join("data/auto.dta"), b"placeholder").expect("write dta");
    fs::write(root.join("data/input.csv"), "x,y\n1,2\n").expect("write csv");
    fs::write(root.join("requirements.txt"), "statsmodels==0.14.4\n").expect("write reqs");
    fs::write(root.join("README.md"), "# Rustata\n").expect("write readme");
    fs::write(root.join(".git/ignored.txt"), "ignore me\n").expect("write ignored");

    let inventory = ProjectInventory::scan(root).expect("scan inventory");

    let kinds = inventory
        .entries
        .iter()
        .map(|entry| {
            (
                entry.relative_path.to_string_lossy().to_string(),
                entry.kind,
            )
        })
        .collect::<Vec<_>>();

    assert!(kinds.contains(&("analysis/main.do".to_string(), ProjectAssetKind::DoFile)));
    assert!(kinds.contains(&("data/auto.dta".to_string(), ProjectAssetKind::StataDataset)));
    assert!(kinds.contains(&(
        "data/input.csv".to_string(),
        ProjectAssetKind::DelimitedDataset
    )));
    assert!(kinds.contains(&(
        "requirements.txt".to_string(),
        ProjectAssetKind::PackageManifest
    )));
    assert!(kinds.contains(&("README.md".to_string(), ProjectAssetKind::Documentation)));
    assert!(!kinds.iter().any(|(path, _)| path.starts_with(".git/")));
}

#[test]
fn ranks_master_style_entrypoints_above_nested_scripts() {
    let tempdir = tempdir().expect("tempdir");
    let root = tempdir.path();

    fs::create_dir_all(root.join("analysis")).expect("dir");
    fs::write(root.join("master.do"), "").expect("write");
    fs::write(root.join("analysis/cleanup.do"), "").expect("write");

    let inventory = ProjectInventory::scan(root).expect("scan inventory");
    let candidates = inventory.candidate_entrypoints();

    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].path, root.join("master.do"));
    assert!(candidates[0].confidence > candidates[1].confidence);
}

#[test]
fn detects_external_tool_and_missing_dataset_findings() {
    let tempdir = tempdir().expect("tempdir");
    let root = tempdir.path();

    fs::create_dir_all(root.join("analysis")).expect("dir");
    fs::write(
        root.join("analysis/main.do"),
        "use data/missing.dta, clear\n",
    )
    .expect("write do");
    fs::write(root.join("helpers.py"), "print('hello')\n").expect("write py");

    let inventory = ProjectInventory::scan(root).expect("scan inventory");
    let findings = inventory.detect_findings().expect("detect findings");
    let codes: Vec<&str> = findings.iter().map(|f| f.code.as_str()).collect();

    assert!(codes.contains(&"inspection.external_tool.python"));
    assert!(codes.contains(&"inspection.path.missing_dataset"));
}

/// What the do-files name and where it lies, or whether they write it, decides which is missing.
#[test]
fn reports_only_datasets_that_are_missing() {
    let tempdir = tempdir().expect("tempdir");
    let root = tempdir.path();
    fs::create_dir_all(root.join("code")).expect("dir");
    fs::create_dir_all(root.join("raw data")).expect("dir");
    for file in ["code/input.csv", "code/panel.dta", "raw data/old file.dta"] {
        fs::write(root.join(file), "").expect("write");
    }
    fs::write(
        root.join("code/main.do"),
        r#"
import delimited using input.csv
import delimited input
import delimited a b using "input.csv", clear
use id using panel.dta
use panel
use id if id > 2 using panel, clear
use "$d/my file.dta"
use `"`path'"', clear
use panel_$year
use "raw data/old file"
use "../raw data/old file.dta"
quietly use "raw data\old file.dta", clear
if 1 use made, clear
use made_too
use drawn
use year_2001
append using lost_a panel "lost b.dta", force
merge 1:1 id using lost_c, keep(match)
quietly merge 1:m id using panel made
import delimited using lost_d
capture use id using lost_e
describe using lost_f
use lost_f if word == "using"
copy lost_g.dta backup.dta
joinby id using lost_g
use id using panel if id > 2, clear
vers 16: use lost_i
log using lost_j, replace
use lost_j
export excel lost_k id using book, replace
use lost_k
import delimited made.csv
file open h using lost_l.dta, r
use lost_l
frame put x if s == "a:use not_a_file", into(other)
input str20 s
use not_a_file
end
use lost_h_with_a_long_name_that_no_macro_can_match.csv
"#,
    )
    .expect("write do");
    fs::write(
        root.join("make.do"),
        r#"
program define makes
    save "out/made.dta", replace
end
postfile h a using made_too, replace
bootstrap r(mean), saving(drawn, replace): summarize x
forvalues y = 2000/2002 {
    save year_`y', replace
}
tempfile t
save `t'
save "`out'.dta"
save "`a'`b'x`c'`d'x`e'`f'x`g'`h'.dta"
"#,
    )
    .expect("write do");

    let inventory = ProjectInventory::scan(root).expect("scan inventory");
    let findings = inventory.detect_findings().expect("detect findings");
    let missing = findings
        .iter()
        .filter(|f| f.code == "inspection.path.missing_dataset")
        .filter_map(|f| f.subject.as_deref())
        .map(|subject| subject.replace('\\', "/"))
        .collect::<Vec<_>>();
    let lost = [
        "code/lost b.dta",
        "code/lost_a.dta",
        "code/lost_c.dta",
        "code/lost_d.csv",
        "code/lost_e.dta",
        "code/lost_f.dta",
        "code/lost_g.dta",
        "code/lost_h_with_a_long_name_that_no_macro_can_match.csv",
        "code/lost_i.dta",
        "code/lost_j.dta",
        "code/lost_k.dta",
        "code/lost_l.dta",
        "code/made.csv",
    ];
    assert_eq!(missing, lost);
}

#[test]
fn inspects_retained_workspace_fixtures_without_support_root() {
    for rel in [
        "tests/fixtures/projects/fe_reporting_workspace",
        "tests/fixtures/projects/fe_reporting_runtime_workspace",
    ] {
        let fixture_root = repo_root().join(rel);
        let inventory = ProjectInventory::scan(&fixture_root).expect("scan fixture");
        assert!(
            !inventory.candidate_entrypoints().is_empty(),
            "expected entrypoints in {rel}"
        );
        let findings = inventory.detect_findings().expect("detect findings");
        assert!(
            findings
                .iter()
                .any(|f| f.code == "inspection.install.stata_package_required"),
            "expected package install finding in {rel}"
        );
    }
}
