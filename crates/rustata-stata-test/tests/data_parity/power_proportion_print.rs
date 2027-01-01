//! Single-scenario `power oneproportion` and `power twoproportions` print their results.
//!
//! Sample-size and power numbers below come from Stata's published [PSS-2] manuals:
//! `power oneproportion` examples 1, 3, 4 and 6, and `power twoproportions` examples 1, 5 and 6.
//!
//! `log close` clears `r()` in this engine, so each case copies the needed `r()` values into
//! locals before closing the log, then writes the observed scalars after `quietly log close`.
//! That keeps `scalar ... = r(...)` out of the log window. `scan_power_print` also skips
//! command-echo lines that start with `. `.

use rustata_stata_test::{DiffCase, GoldenStore, ScalarValue, run_case_from_env};

/// Capture printed output of one `power` call, then record whether a results line appeared.
/// Command-echo lines that start with `. ` are ignored so Stata's log of a later command
/// cannot look like a printed result.
const SCAN: &str = r#"
program define scan_power_print
    args tag
    scalar printed_`tag' = 0
    tempname f
    file open `f' using printed_`tag'.txt, read text
    file read `f' line
    while r(eof) == 0 {
        if substr(`"`line'"', 1, 2) != ". " {
            if strpos(`"`line'"', "N =") | strpos(`"`line'"', "N=") | strpos(`"`line'"', "power =") | strpos(`"`line'"', "power=") {
                scalar printed_`tag' = 1
            }
        }
        file read `f' line
    }
    file close `f'
end

program define scan_frac_token
    args filetag scalartag label
    scalar frac_`scalartag' = 0
    tempname f
    file open `f' using printed_`filetag'.txt, read text
    file read `f' line
    while r(eof) == 0 {
        if substr(`"`line'"', 1, 2) != ". " {
            local p = strpos(`"`line'"', "`label'")
            if `p' {
                local rest = substr(`"`line'"', `p' + length("`label'"), .)
                local comma = strpos("`rest'", ",")
                local paren = strpos("`rest'", ")")
                local cut = .
                if `comma' local cut = `comma'
                if `paren' & (`cut' == . | `paren' < `cut') local cut = `paren'
                if `cut' < . local rest = substr("`rest'", 1, `cut' - 1)
                if strpos("`rest'", ".") scalar frac_`scalartag' = 1
            }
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
local op_N = r(N)
local op_power = r(power)
local op_power_a = r(power_a)
quietly log close
scalar op_N = `op_N'
scalar op_power = `op_power'
scalar op_power_a = `op_power_a'
scan_power_print op_n

* example 3: Wald test, N = 50
quietly log using printed_op_wald.txt, text replace
power oneproportion 0.3 0.5, test(wald)
local op_wald_N = r(N)
quietly log close
scalar op_wald_N = `op_wald_N'
scan_power_print op_wald

* example 4: n(30), power = 0.6534
quietly log using printed_op_power.txt, text replace
power oneproportion 0.3 0.5, n(30)
local op_n30_power = r(power)
quietly log close
scalar op_n30_power = `op_n30_power'
scan_power_print op_power

* example 6: binomial onesided, power = 0.7304
quietly log using printed_op_bin.txt, text replace
power oneproportion 0.5 0.7, n(30) test(binomial) onesided
local op_bin_power = r(power)
quietly log close
scalar op_bin_power = `op_bin_power'
scan_power_print op_bin

* onesided still prints a single-scenario line
quietly log using printed_op_onesided.txt, text replace
power oneproportion 0.3 0.5, onesided
local op_onesided_N = r(N)
quietly log close
scalar op_onesided_N = `op_onesided_N'
scan_power_print op_onesided

* nfractional prints a fractional N
quietly log using printed_op_frac.txt, text replace
power oneproportion 0.3 0.5, nfractional
local op_frac_N = r(N)
local op_frac_flag = r(nfractional)
quietly log close
scalar op_frac_N = `op_frac_N'
scalar op_frac_flag = `op_frac_flag'
scalar op_frac_nonint = (`op_frac_N' != round(`op_frac_N'))
scan_power_print op_frac
scan_frac_token op_frac op_frac "N = "

* quietly stores results and prints nothing
quietly log using printed_op_quiet.txt, text replace
quietly power oneproportion 0.3 0.5
local op_quiet_N = r(N)
quietly log close
scalar op_quiet_N = `op_quiet_N'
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
            "scalar(op_frac_N)",
            "scalar(op_frac_flag)",
            "scalar(op_frac_nonint)",
            "scalar(op_quiet_N)",
            "scalar(printed_op_n)",
            "scalar(printed_op_wald)",
            "scalar(printed_op_power)",
            "scalar(printed_op_bin)",
            "scalar(printed_op_onesided)",
            "scalar(printed_op_frac)",
            "scalar(frac_op_frac)",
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
    printed(&seen, "printed_op_frac");
    float_eq(&seen, "op_frac_flag", 1.0, 1e-8);
    float_eq(&seen, "op_frac_nonint", 1.0, 1e-8);
    float_eq(&seen, "frac_op_frac", 1.0, 1e-8);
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
local tp_N = r(N)
local tp_N1 = r(N1)
local tp_N2 = r(N2)
local tp_power = r(power)
local tp_power_a = r(power_a)
quietly log close
scalar tp_N = `tp_N'
scalar tp_N1 = `tp_N1'
scalar tp_N2 = `tp_N2'
scalar tp_power = `tp_power'
scalar tp_power_a = `tp_power_a'
scan_power_print tp_n

* example 5: nratio(2), N = 1236, N1 = 412, N2 = 824
quietly log using printed_tp_nratio.txt, text replace
power twoproportions 0.015 0.001, nratio(2)
local tp_nratio_N = r(N)
local tp_nratio_N1 = r(N1)
local tp_nratio_N2 = r(N2)
quietly log close
scalar tp_nratio_N = `tp_nratio_N'
scalar tp_nratio_N1 = `tp_nratio_N1'
scalar tp_nratio_N2 = `tp_nratio_N2'
scan_power_print tp_nratio

* example 6: n(1100), power = 0.7416
quietly log using printed_tp_power.txt, text replace
power twoproportions 0.015 0.001, n(1100)
local tp_n1100_power = r(power)
quietly log close
scalar tp_n1100_power = `tp_n1100_power'
scan_power_print tp_power

* onesided still prints a single-scenario line
quietly log using printed_tp_onesided.txt, text replace
power twoproportions 0.3 0.5, onesided
local tp_onesided_N = r(N)
quietly log close
scalar tp_onesided_N = `tp_onesided_N'
scan_power_print tp_onesided

* test(fisher) with n() still prints a single-scenario line
quietly log using printed_tp_fisher.txt, text replace
power twoproportions 0.2 0.4, test(fisher) n(60)
local tp_fisher_power = r(power)
quietly log close
scalar tp_fisher_power = `tp_fisher_power'
scan_power_print tp_fisher

* Unbalanced nfractional so both programs print N1 and N2, not N per group
quietly log using printed_tp_frac.txt, text replace
power twoproportions 0.3 0.5, nratio(2) nfractional
local tp_frac_N = r(N)
local tp_frac_N1 = r(N1)
local tp_frac_N2 = r(N2)
local tp_frac_flag = r(nfractional)
quietly log close
scalar tp_frac_N = `tp_frac_N'
scalar tp_frac_N1 = `tp_frac_N1'
scalar tp_frac_N2 = `tp_frac_N2'
scalar tp_frac_flag = `tp_frac_flag'
scalar tp_frac_nonint = (`tp_frac_N' != round(`tp_frac_N'))
scalar tp_frac_n1_nonint = (`tp_frac_N1' != round(`tp_frac_N1'))
scalar tp_frac_n2_nonint = (`tp_frac_N2' != round(`tp_frac_N2'))
scan_power_print tp_frac
scan_frac_token tp_frac tp_frac_n "N = "
scan_frac_token tp_frac tp_frac_n1 "N1 = "
scan_frac_token tp_frac tp_frac_n2 "N2 = "

* quietly stores results and prints nothing
quietly log using printed_tp_quiet.txt, text replace
quietly power twoproportions 0.015 0.001
local tp_quiet_N = r(N)
quietly log close
scalar tp_quiet_N = `tp_quiet_N'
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
            "scalar(tp_frac_N)",
            "scalar(tp_frac_N1)",
            "scalar(tp_frac_N2)",
            "scalar(tp_frac_flag)",
            "scalar(tp_frac_nonint)",
            "scalar(tp_frac_n1_nonint)",
            "scalar(tp_frac_n2_nonint)",
            "scalar(tp_quiet_N)",
            "scalar(printed_tp_n)",
            "scalar(printed_tp_nratio)",
            "scalar(printed_tp_power)",
            "scalar(printed_tp_onesided)",
            "scalar(printed_tp_fisher)",
            "scalar(printed_tp_frac)",
            "scalar(frac_tp_frac_n)",
            "scalar(frac_tp_frac_n1)",
            "scalar(frac_tp_frac_n2)",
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
    printed(&seen, "printed_tp_frac");
    float_eq(&seen, "tp_frac_flag", 1.0, 1e-8);
    float_eq(&seen, "tp_frac_nonint", 1.0, 1e-8);
    float_eq(&seen, "tp_frac_n1_nonint", 1.0, 1e-8);
    float_eq(&seen, "tp_frac_n2_nonint", 1.0, 1e-8);
    float_eq(&seen, "frac_tp_frac_n", 1.0, 1e-8);
    float_eq(&seen, "frac_tp_frac_n1", 1.0, 1e-8);
    float_eq(&seen, "frac_tp_frac_n2", 1.0, 1e-8);
    float_eq(&seen, "printed_tp_quiet", 0.0, 1e-8);
}
