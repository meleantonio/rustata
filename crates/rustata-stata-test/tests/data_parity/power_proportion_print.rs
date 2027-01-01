//! Single-scenario `power oneproportion` and `power twoproportions` print their results.
//!
//! Sample-size and power numbers below come from Stata's published [PSS-2] manuals:
//! `power oneproportion` examples 1, 3, 4 and 6, and `power twoproportions` examples 1, 5 and 6.

use rustata_stata_test::{DiffCase, GoldenStore, ScalarValue, run_case_from_env};

/// Capture printed output of one `power` call, then record whether a results line appeared.
const SCAN: &str = r#"
program define scan_power_print
    args tag
    scalar printed_`tag' = 0
    tempname f
    file open `f' using printed_`tag'.txt, read text
    file read `f' line
    while r(eof) == 0 {
        if strpos(`"`line'"', "N =") | strpos(`"`line'"', "N=") | strpos(`"`line'"', "power =") | strpos(`"`line'"', "power=") {
            scalar printed_`tag' = 1
        }
        file read `f' line
    }
    file close `f'
end
"#;

fn float_eq(seen: &rustata_stata_test::CapturedObservation, name: &str, expected: f64, tol: f64) {
    let key = format!("scalar({name})");
    let value = seen
        .scalars
        .get(&key)
        .unwrap_or_else(|| panic!("missing {key}"));
    assert!(
        matches!(value, ScalarValue::Float(v) if (v - expected).abs() < tol),
        "{name} is {value:?}, expected {expected}"
    );
}

fn printed(seen: &rustata_stata_test::CapturedObservation, name: &str) {
    float_eq(seen, name, 1.0, 1e-8);
}

#[test]
fn power_oneproportion_prints_single_scenario() {
    let script = format!(
        r#"
clear all
{SCAN}

* [PSS-2] power oneproportion, example 1: N = 44
quietly log using printed_op_n.txt, text replace
power oneproportion 0.3 0.5
scalar op_N = r(N)
scalar op_power = r(power)
scalar op_power_a = r(power_a)
quietly log close
scan_power_print op_n

* example 3: Wald test, N = 50
quietly log using printed_op_wald.txt, text replace
power oneproportion 0.3 0.5, test(wald)
scalar op_wald_N = r(N)
quietly log close
scan_power_print op_wald

* example 4: n(30), power = 0.6534
quietly log using printed_op_power.txt, text replace
power oneproportion 0.3 0.5, n(30)
scalar op_n30_power = r(power)
quietly log close
scan_power_print op_power

* example 6: binomial onesided, power = 0.7304
quietly log using printed_op_bin.txt, text replace
power oneproportion 0.5 0.7, n(30) test(binomial) onesided
scalar op_bin_power = r(power)
quietly log close
scan_power_print op_bin

* onesided still prints a single-scenario line
quietly log using printed_op_onesided.txt, text replace
power oneproportion 0.3 0.5, onesided
scalar op_onesided_N = r(N)
quietly log close
scan_power_print op_onesided

* quietly stores results and prints nothing
quietly log using printed_op_quiet.txt, text replace
quietly power oneproportion 0.3 0.5
scalar op_quiet_N = r(N)
quietly log close
scan_power_print op_quiet
* @OBSERVE
"#
    );
    let case =
        DiffCase::new("power_oneproportion_prints_single_scenario", script).require_scalars([
            "scalar(op_N)",
            "scalar(op_power)",
            "scalar(op_power_a)",
            "scalar(op_wald_N)",
            "scalar(op_n30_power)",
            "scalar(op_bin_power)",
            "scalar(op_onesided_N)",
            "scalar(op_quiet_N)",
            "scalar(printed_op_n)",
            "scalar(printed_op_wald)",
            "scalar(printed_op_power)",
            "scalar(printed_op_bin)",
            "scalar(printed_op_onesided)",
            "scalar(printed_op_quiet)",
        ]);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 0);
    // [PSS-2] power oneproportion, examples 1, 3, 4 and 6
    float_eq(&seen, "op_N", 44.0, 1e-8);
    float_eq(&seen, "op_power", 0.8, 1e-8);
    float_eq(&seen, "op_wald_N", 50.0, 1e-8);
    // Manual reports power to four decimal places.
    float_eq(&seen, "op_n30_power", 0.6534, 5e-5);
    float_eq(&seen, "op_bin_power", 0.7304, 5e-5);
    printed(&seen, "printed_op_n");
    printed(&seen, "printed_op_wald");
    printed(&seen, "printed_op_power");
    printed(&seen, "printed_op_bin");
    printed(&seen, "printed_op_onesided");
    float_eq(&seen, "printed_op_quiet", 0.0, 1e-8);
}

#[test]
fn power_twoproportions_prints_single_scenario() {
    let script = format!(
        r#"
clear all
{SCAN}

* [PSS-2] power twoproportions, example 1: N = 1270, 635 per group
quietly log using printed_tp_n.txt, text replace
power twoproportions 0.015 0.001
scalar tp_N = r(N)
scalar tp_N1 = r(N1)
scalar tp_N2 = r(N2)
scalar tp_power = r(power)
scalar tp_power_a = r(power_a)
quietly log close
scan_power_print tp_n

* example 5: nratio(2), N = 1236, N1 = 412, N2 = 824
quietly log using printed_tp_nratio.txt, text replace
power twoproportions 0.015 0.001, nratio(2)
scalar tp_nratio_N = r(N)
scalar tp_nratio_N1 = r(N1)
scalar tp_nratio_N2 = r(N2)
quietly log close
scan_power_print tp_nratio

* example 6: n(1100), power = 0.7416
quietly log using printed_tp_power.txt, text replace
power twoproportions 0.015 0.001, n(1100)
scalar tp_n1100_power = r(power)
quietly log close
scan_power_print tp_power

* onesided still prints a single-scenario line
quietly log using printed_tp_onesided.txt, text replace
power twoproportions 0.3 0.5, onesided
scalar tp_onesided_N = r(N)
quietly log close
scan_power_print tp_onesided

* test(fisher) with n() still prints a single-scenario line
quietly log using printed_tp_fisher.txt, text replace
power twoproportions 0.2 0.4, test(fisher) n(60)
scalar tp_fisher_power = r(power)
quietly log close
scan_power_print tp_fisher

* quietly stores results and prints nothing
quietly log using printed_tp_quiet.txt, text replace
quietly power twoproportions 0.015 0.001
scalar tp_quiet_N = r(N)
quietly log close
scan_power_print tp_quiet
* @OBSERVE
"#
    );
    let case = DiffCase::new("power_twoproportions_prints_single_scenario", script)
        .require_scalars([
            "scalar(tp_N)",
            "scalar(tp_N1)",
            "scalar(tp_N2)",
            "scalar(tp_power)",
            "scalar(tp_power_a)",
            "scalar(tp_nratio_N)",
            "scalar(tp_nratio_N1)",
            "scalar(tp_nratio_N2)",
            "scalar(tp_n1100_power)",
            "scalar(tp_onesided_N)",
            "scalar(tp_fisher_power)",
            "scalar(tp_quiet_N)",
            "scalar(printed_tp_n)",
            "scalar(printed_tp_nratio)",
            "scalar(printed_tp_power)",
            "scalar(printed_tp_onesided)",
            "scalar(printed_tp_fisher)",
            "scalar(printed_tp_quiet)",
        ]);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 0);
    // [PSS-2] power twoproportions, examples 1, 5 and 6
    float_eq(&seen, "tp_N", 1270.0, 1e-8);
    float_eq(&seen, "tp_N1", 635.0, 1e-8);
    float_eq(&seen, "tp_N2", 635.0, 1e-8);
    float_eq(&seen, "tp_power", 0.8, 1e-8);
    float_eq(&seen, "tp_nratio_N", 1236.0, 1e-8);
    float_eq(&seen, "tp_nratio_N1", 412.0, 1e-8);
    float_eq(&seen, "tp_nratio_N2", 824.0, 1e-8);
    // Manual reports power to four decimal places.
    float_eq(&seen, "tp_n1100_power", 0.7416, 5e-5);
    printed(&seen, "printed_tp_n");
    printed(&seen, "printed_tp_nratio");
    printed(&seen, "printed_tp_power");
    printed(&seen, "printed_tp_onesided");
    printed(&seen, "printed_tp_fisher");
    float_eq(&seen, "printed_tp_quiet", 0.0, 1e-8);
}
