//! `esize` / `esizei`: printed tables, `glassdelta`, and the F-statistic immediate form.
//!
//! Numbers asserted below come from Stata's published `[R] esize` manual (Release 19) and
//! from the formulas in that manual, not from Rustata.

use rustata_stata_test::{DiffCase, GoldenStore, ScalarValue, run_case_from_env};

fn run(case: &DiffCase) -> rustata_stata_test::CapturedObservation {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed for {}: {e:?}", case.case_id))
}

fn float_of(seen: &rustata_stata_test::CapturedObservation, name: &str) -> f64 {
    match seen.scalars.get(name) {
        Some(ScalarValue::Float(v)) => *v,
        other => panic!("{name} is {other:?}"),
    }
}

fn assert_close(seen: &rustata_stata_test::CapturedObservation, name: &str, want: f64, tol: f64) {
    let got = float_of(seen, name);
    assert!(
        (got - want).abs() <= tol,
        "{name} is {got}, expected {want} (from the published manual or its formula)"
    );
}

/// Default `esize twosample` stores Cohen's d and Hedges's g and prints the mean-comparison table.
#[test]
fn esize_twosample_prints_mean_comparison_table() {
    let script = r#"
clear all
set obs 60
gen byte grp = (_n > 30)
gen double y = cond(grp == 0, 10 + 0.5 * mod(_n, 7), 13.2 + 0.4 * mod(_n, 11))
quietly summarize y if grp == 0
scalar n1 = r(N)
scalar m1 = r(mean)
scalar sd1 = r(sd)
quietly summarize y if grp == 1
scalar n2 = r(N)
scalar m2 = r(mean)
scalar sd2 = r(sd)
esize twosample y, by(grp)
scalar ts_d = r(d)
scalar ts_g = r(g)
scalar ts_lb_d = r(lb_d)
scalar ts_ub_d = r(ub_d)
scalar ts_n1 = r(N_1)
scalar ts_n2 = r(N_2)
local N1 = n1
local M1 = m1
local SD1 = sd1
local N2 = n2
local M2 = m2
local SD2 = sd2
quietly esizei `N1' `M1' `SD1' `N2' `M2' `SD2'
scalar same_d = (abs(ts_d - r(d)) < 1e-12)
scalar same_g = (abs(ts_g - r(g)) < 1e-12)
* @OBSERVE
"#;
    let case = DiffCase::new("esize_twosample_prints_mean_comparison_table", script)
        .require_scalars([
            "scalar(ts_d)",
            "scalar(ts_g)",
            "scalar(ts_lb_d)",
            "scalar(ts_ub_d)",
            "scalar(ts_n1)",
            "scalar(ts_n2)",
            "scalar(same_d)",
            "scalar(same_g)",
        ])
        .compare_stdout(true);
    let seen = run(&case);
    assert_eq!(seen.observed_rc, 0);
    assert_eq!(float_of(&seen, "scalar(ts_n1)"), 30.0);
    assert_eq!(float_of(&seen, "scalar(ts_n2)"), 30.0);
    assert_eq!(float_of(&seen, "scalar(same_d)"), 1.0);
    assert_eq!(float_of(&seen, "scalar(same_g)"), 1.0);
    assert!(
        seen.stdout.contains("Effect size based on mean comparison"),
        "twosample table title missing: {}",
        seen.stdout
    );
    assert!(
        seen.stdout.contains("Cohen's d") && seen.stdout.contains("Hedges's g"),
        "default measures missing from table: {}",
        seen.stdout
    );
}

/// `esize unpaired` prints the same mean-comparison table.
#[test]
fn esize_unpaired_prints_mean_comparison_table() {
    let script = r#"
clear all
set obs 24
gen double mpg1 = 20 + mod(_n, 5)
gen double mpg2 = 18 + mod(_n, 7)
esize unpaired mpg1 == mpg2
scalar up_d = r(d)
scalar up_g = r(g)
scalar up_n1 = r(N_1)
scalar up_n2 = r(N_2)
* @OBSERVE
"#;
    let case = DiffCase::new("esize_unpaired_prints_mean_comparison_table", script)
        .require_scalars([
            "scalar(up_d)",
            "scalar(up_g)",
            "scalar(up_n1)",
            "scalar(up_n2)",
        ])
        .compare_stdout(true);
    let seen = run(&case);
    assert_eq!(seen.observed_rc, 0);
    assert_eq!(float_of(&seen, "scalar(up_n1)"), 24.0);
    assert_eq!(float_of(&seen, "scalar(up_n2)"), 24.0);
    assert!(
        seen.stdout.contains("Effect size based on mean comparison"),
        "unpaired table title missing: {}",
        seen.stdout
    );
}

/// `glassdelta` and its abbreviations down to `glassd`, plus the existing `glass` alias.
#[test]
fn esize_glassdelta_option_accepted() {
    let script = r#"
clear all
set obs 60
gen byte grp = (_n > 30)
gen double y = cond(grp == 0, 10 + 0.5 * mod(_n, 7), 13.2 + 0.4 * mod(_n, 11))
esize twosample y, by(grp) glassdelta
scalar gd_d1 = r(delta1)
scalar gd_d2 = r(delta2)
scalar gd_rc = 0
foreach opt in glassd glassde glassdel glassdelt glassdelta glass {
    capture esize twosample y, by(grp) `opt'
    scalar gd_rc = gd_rc + (_rc != 0)
}
capture esize twosample y, by(grp) glassx
scalar bad_rc = _rc
quietly summarize y if grp == 0
scalar sd1 = r(sd)
quietly summarize y if grp == 1
scalar sd2 = r(sd)
quietly summarize y if grp == 0
scalar m1 = r(mean)
quietly summarize y if grp == 1
scalar m2 = r(mean)
scalar want_d1 = (m1 - m2) / sd1
scalar want_d2 = (m1 - m2) / sd2
* @OBSERVE
"#;
    let case = DiffCase::new("esize_glassdelta_option_accepted", script).require_scalars([
        "scalar(gd_d1)",
        "scalar(gd_d2)",
        "scalar(gd_rc)",
        "scalar(bad_rc)",
        "scalar(want_d1)",
        "scalar(want_d2)",
    ]);
    let seen = run(&case);
    assert_eq!(seen.observed_rc, 0);
    assert_eq!(float_of(&seen, "scalar(gd_rc)"), 0.0);
    assert_eq!(float_of(&seen, "scalar(bad_rc)"), 198.0);
    assert_close(
        &seen,
        "scalar(gd_d1)",
        float_of(&seen, "scalar(want_d1)"),
        1e-12,
    );
    assert_close(
        &seen,
        "scalar(gd_d2)",
        float_of(&seen, "scalar(want_d2)"),
        1e-12,
    );
}

/// Immediate two-sample form prints, and `glassdelta` is accepted.
#[test]
fn esizei_twosample_prints_and_accepts_glassdelta() {
    let script = r#"
clear all
* [R] esize Example 5: Kline (2013) table 4.2 summary statistics
esizei 30 13 2.74 30 11 2.24
scalar k_d = r(d)
scalar k_g = r(g)
scalar k_n1 = r(N_1)
scalar k_n2 = r(N_2)
esizei 30 13 2.74 30 11 2.24, glassdelta
scalar k_d1 = r(delta1)
scalar k_d2 = r(delta2)
scalar k_gd_rc = _rc
capture esizei 30 1.0 1.0 30 1.8 1.1, glassdelta
scalar issue_gd_rc = _rc
* published formula: Glass's Delta uses each group's own standard deviation
scalar want_d1 = (13 - 11) / 2.74
scalar want_d2 = (13 - 11) / 2.24
* @OBSERVE
"#;
    let case = DiffCase::new("esizei_twosample_prints_and_accepts_glassdelta", script)
        .require_scalars([
            "scalar(k_d)",
            "scalar(k_g)",
            "scalar(k_n1)",
            "scalar(k_n2)",
            "scalar(k_d1)",
            "scalar(k_d2)",
            "scalar(k_gd_rc)",
            "scalar(issue_gd_rc)",
            "scalar(want_d1)",
            "scalar(want_d2)",
        ])
        .compare_stdout(true);
    let seen = run(&case);
    assert_eq!(seen.observed_rc, 0);
    // [R] esize Example 5, Stata 19 manual: Cohen's d .7991948, Hedges's g .7888081
    assert_close(&seen, "scalar(k_d)", 0.7991948, 1e-7);
    assert_close(&seen, "scalar(k_g)", 0.7888081, 1e-7);
    assert_eq!(float_of(&seen, "scalar(k_n1)"), 30.0);
    assert_eq!(float_of(&seen, "scalar(k_n2)"), 30.0);
    assert_eq!(float_of(&seen, "scalar(k_gd_rc)"), 0.0);
    assert_eq!(float_of(&seen, "scalar(issue_gd_rc)"), 0.0);
    assert_close(
        &seen,
        "scalar(k_d1)",
        float_of(&seen, "scalar(want_d1)"),
        1e-12,
    );
    assert_close(
        &seen,
        "scalar(k_d2)",
        float_of(&seen, "scalar(want_d2)"),
        1e-12,
    );
    assert!(
        seen.stdout.contains("Effect size based on mean comparison"),
        "esizei table title missing: {}",
        seen.stdout
    );
}

/// `esizei #df1 #df2 #F` reports eta-, epsilon- and omega-squared.
#[test]
fn esizei_f_statistic_effect_sizes() {
    let script = r#"
clear all
* [R] esize Example 6: Smithson (2001, 623), level(90)
esizei 4 50 4.2317, level(90)
scalar s_eta = r(eta2)
scalar s_lb = r(lb_eta2)
scalar s_ub = r(ub_eta2)
scalar s_eps = r(epsilon2)
scalar s_ome = r(omega2)
scalar s_level = r(level)
* Features overview: F(3, 185) = 4.55
esizei 3 185 4.55
scalar f_eta = r(eta2)
scalar f_lb = r(lb_eta2)
scalar f_ub = r(ub_eta2)
scalar f_eps = r(epsilon2)
scalar f_ome = r(omega2)
* Issue example
esizei 2 57 4
scalar i_eta = r(eta2)
scalar i_eps = r(epsilon2)
scalar i_ome = r(omega2)
scalar i_lb = r(lb_eta2)
scalar i_ub = r(ub_eta2)
scalar i_level = r(level)
* Manual formulas: eta2 = F / (F + df2/df1)
scalar want_eta = 4 / (4 + 57/2)
scalar want_eps = (4 - 1) / (4 + 57/2)
scalar want_ome = (4 - 1) / (4 + 58/2)
* @OBSERVE
"#;
    let case = DiffCase::new("esizei_f_statistic_effect_sizes", script)
        .require_scalars([
            "scalar(s_eta)",
            "scalar(s_lb)",
            "scalar(s_ub)",
            "scalar(s_eps)",
            "scalar(s_ome)",
            "scalar(s_level)",
            "scalar(f_eta)",
            "scalar(f_lb)",
            "scalar(f_ub)",
            "scalar(f_eps)",
            "scalar(f_ome)",
            "scalar(i_eta)",
            "scalar(i_eps)",
            "scalar(i_ome)",
            "scalar(i_lb)",
            "scalar(i_ub)",
            "scalar(i_level)",
            "scalar(want_eta)",
            "scalar(want_eps)",
            "scalar(want_ome)",
        ])
        .compare_stdout(true);
    let seen = run(&case);
    assert_eq!(seen.observed_rc, 0);
    // [R] esize Example 6: Eta-squared .2529151 [.0521585, .3603621], Epsilon-squared .1931483,
    // Omega-squared .1903049, level 90
    assert_close(&seen, "scalar(s_eta)", 0.2529151, 1e-7);
    assert_close(&seen, "scalar(s_lb)", 0.0521585, 1e-6);
    assert_close(&seen, "scalar(s_ub)", 0.3603621, 1e-6);
    assert_close(&seen, "scalar(s_eps)", 0.1931483, 1e-7);
    assert_close(&seen, "scalar(s_ome)", 0.1903049, 1e-7);
    assert_eq!(float_of(&seen, "scalar(s_level)"), 90.0);
    // Stata features page: Eta-squared .0687138 [.0079234, .1364187], Epsilon-squared .0536119,
    // Omega-squared .0533434
    assert_close(&seen, "scalar(f_eta)", 0.0687138, 1e-7);
    assert_close(&seen, "scalar(f_lb)", 0.0079234, 1e-6);
    assert_close(&seen, "scalar(f_ub)", 0.1364187, 1e-6);
    assert_close(&seen, "scalar(f_eps)", 0.0536119, 1e-7);
    assert_close(&seen, "scalar(f_ome)", 0.0533434, 1e-7);
    assert_close(
        &seen,
        "scalar(i_eta)",
        float_of(&seen, "scalar(want_eta)"),
        1e-12,
    );
    assert_close(
        &seen,
        "scalar(i_eps)",
        float_of(&seen, "scalar(want_eps)"),
        1e-12,
    );
    assert_close(
        &seen,
        "scalar(i_ome)",
        float_of(&seen, "scalar(want_ome)"),
        1e-12,
    );
    assert_eq!(float_of(&seen, "scalar(i_level)"), 95.0);
    assert!(
        seen.stdout.contains("Effect sizes for linear models"),
        "F-statistic table title missing: {}",
        seen.stdout
    );
    assert!(
        seen.stdout.contains("Eta-squared"),
        "Eta-squared row missing: {}",
        seen.stdout
    );
}
