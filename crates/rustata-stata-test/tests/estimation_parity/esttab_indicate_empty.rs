//! `esttab, indicate()` with a quoted empty right-hand side, and with a name that matches
//! no coefficient.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn fixture() -> &'static str {
    r#"
clear all
set obs 40
gen double x1 = mod(_n * 7, 13) - 6
gen double x2 = mod(_n * 5, 11) - 5
gen double y = 2.0 + 0.8 * x1 - 0.5 * x2 + 0.3 * sin(_n)
quietly regress y x1 x2
estimates store m1
"#
}

/// Quoted `"label = "` is accepted and prints a No indicator row (Stata 19.5 with estout).
#[test]
fn esttab_indicate_empty_rhs() {
    let script = format!(
        r#"{}
esttab m1 using empty_rhs.txt, replace indicate("X controls = x1 x2" "Candidate FE = ")
* @OBSERVE
"#,
        fixture()
    );
    let case = DiffCase::new("esttab_indicate_empty_rhs", script)
        .with_reference_ssc_packages(["estout"])
        .capture_output_files(["empty_rhs.txt"])
        .compare_stdout(true);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 0);
}

/// A nonempty `indicate()` list that matches no coefficient stays `r(111)`.
#[test]
fn esttab_indicate_unmatched_coefficient() {
    let script = format!(
        r#"{}
capture esttab m1, indicate("Candidate FE = zzz")
* @OBSERVE
"#,
        fixture()
    );
    let case = DiffCase::new("esttab_indicate_unmatched_coefficient", script)
        .with_reference_ssc_packages(["estout"])
        .expected_rc(111);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 111);
}
