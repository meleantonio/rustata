//! Single-scenario `power oneproportion` and `power twoproportions` print Stata's
//! multi-line `[PSS-2]` report.
//!
//! Sample-size and power numbers below come from Stata's published [PSS-2] manuals:
//! `power oneproportion` examples 1, 3, 4, 6 and 8, and `power twoproportions`
//! examples 1, 3, 5, 6 and 9. The `power oneproportion .3 .5` block also follows
//! the maintainer's public GitHub comment on Issue #97 (Stata 19.5 layout).
//!
//! `log close` clears `r()` in this engine, so each case copies the needed `r()` values into
//! locals before closing the log, then writes the observed scalars after `quietly log close`.
//! That keeps `scalar ... = r(...)` out of the log window. Scanners skip command-echo lines
//! that start with `. `.

use rustata_stata_test::{DiffCase, GoldenStore, ScalarValue, run_case_from_env};

/// Capture printed output of one `power` call, then record layout flags.
/// Command-echo lines that start with `. ` are ignored so Stata's log of a later command
/// cannot look like a printed result.
const SCAN: &str = r#"
program define scan_has
    args tag needle
    scalar has_`tag' = 0
    tempname f
    file open `f' using printed_`tag'.txt, read text
    file read `f' line
    while r(eof) == 0 {
        if substr(`"`line'"', 1, 2) != ". " {
            if strpos(`"`line'"', `"`needle'"') {
                scalar has_`tag' = 1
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
                local boundary = (`p' == 1) | (substr(`"`line'"', `p' - 1, 1) == " ")
                if `boundary' {
                    local rest = substr(`"`line'"', `p' + length("`label'"), .)
                    if strpos("`rest'", ".") scalar frac_`scalartag' = 1
                }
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

fn flag(seen: &rustata_stata_test::CapturedObservation, name: &str, expected: f64) {
    float_eq(seen, name, expected, 1e-8);
}

#[test]
fn power_oneproportion_prints_single_scenario() {
    let script = format!(
        r#"
clear all
{SCAN}

* [PSS-2] power oneproportion, example 1 and the Issue #97 Stata 19.5 block: N = 44
quietly log using printed_op_n.txt, text replace
power oneproportion 0.3 0.5
local op_N = r(N)
local op_power = r(power)
local op_power_a = r(power_a)
quietly log close
scalar op_N = `op_N'
scalar op_power = `op_power'
scalar op_power_a = `op_power_a'
scan_has op_n "Performing iteration ..."
scalar iter_op_n = has_op_n
scan_has op_n "Estimated sample size for a one-sample proportion test"
scalar title_op_n = has_op_n
scan_has op_n "Score z test"
scalar test_op_n = has_op_n
scan_has op_n "H0: p = p0  versus  Ha: p != p0"
scalar ha_op_n = has_op_n
scan_has op_n "Study parameters:"
scalar study_op_n = has_op_n
scan_has op_n "        alpha =    0.0500"
scalar alpha_op_n = has_op_n
scan_has op_n "        power =    0.8000"
scalar power_op_n = has_op_n
scan_has op_n "        delta =    0.2000"
scalar delta_op_n = has_op_n
scan_has op_n "           p0 =    0.3000"
scalar p0_op_n = has_op_n
scan_has op_n "           pa =    0.5000"
scalar pa_op_n = has_op_n
scan_has op_n "Estimated sample size:"
scalar est_op_n = has_op_n
scan_has op_n "            N =        44"
scalar nline_op_n = has_op_n
scan_has op_n "Estimated power for a one-sample proportion test"
scalar wrong_op_n = has_op_n

* example 3: Wald test, N = 50
quietly log using printed_op_wald.txt, text replace
power oneproportion 0.3 0.5, test(wald)
local op_wald_N = r(N)
quietly log close
scalar op_wald_N = `op_wald_N'
scan_has op_wald "Wald z test"
scalar test_op_wald = has_op_wald
scan_has op_wald "            N =        50"
scalar nline_op_wald = has_op_wald
scan_has op_wald "Performing iteration ..."
scalar iter_op_wald = has_op_wald

* example 4: n(30), power = 0.6534; no Performing iteration
quietly log using printed_op_power.txt, text replace
power oneproportion 0.3 0.5, n(30)
local op_n30_power = r(power)
quietly log close
scalar op_n30_power = `op_n30_power'
scan_has op_power "Estimated power for a one-sample proportion test"
scalar title_op_power = has_op_power
scan_has op_power "Estimated power:"
scalar est_op_power = has_op_power
scan_has op_power "            N =        30"
scalar nline_op_power = has_op_power
scan_has op_power "        power =    0.6534"
scalar pline_op_power = has_op_power
scan_has op_power "Performing iteration ..."
scalar iter_op_power = has_op_power
scan_has op_power "Estimated sample size for a one-sample proportion test"
scalar wrong_op_power = has_op_power

* example 6: binomial onesided, power = 0.7304, actual alpha = 0.0494
quietly log using printed_op_bin.txt, text replace
power oneproportion 0.5 0.7, n(30) test(binomial) onesided
local op_bin_power = r(power)
quietly log close
scalar op_bin_power = `op_bin_power'
scan_has op_bin "Binomial test"
scalar test_op_bin = has_op_bin
scan_has op_bin "H0: p = p0  versus  Ha: p > p0"
scalar ha_op_bin = has_op_bin
scan_has op_bin "Estimated power and alpha:"
scalar est_op_bin = has_op_bin
scan_has op_bin "        power =    0.7304"
scalar pline_op_bin = has_op_bin
scan_has op_bin " actual alpha =    0.0494"
scalar aa_op_bin = has_op_bin
scan_has op_bin "Performing iteration ..."
scalar iter_op_bin = has_op_bin

* onesided sample size uses Ha: p > p0
quietly log using printed_op_onesided.txt, text replace
power oneproportion 0.3 0.5, onesided
local op_onesided_N = r(N)
quietly log close
scalar op_onesided_N = `op_onesided_N'
scan_has op_onesided "H0: p = p0  versus  Ha: p > p0"
scalar ha_op_onesided = has_op_onesided
scan_has op_onesided "Estimated sample size for a one-sample proportion test"
scalar title_op_onesided = has_op_onesided
scan_has op_onesided "Performing iteration ..."
scalar iter_op_onesided = has_op_onesided

* example 8: target proportion
quietly log using printed_op_pa.txt, text replace
power oneproportion 0.3, n(30) power(0.8)
local op_pa = r(pa)
quietly log close
scalar op_pa = `op_pa'
scan_has op_pa "Performing iteration ..."
scalar iter_op_pa = has_op_pa
scan_has op_pa "Estimated target proportion for a one-sample proportion test"
scalar title_op_pa = has_op_pa
scan_has op_pa "H0: p = p0  versus  Ha: p != p0; pa > p0"
scalar ha_op_pa = has_op_pa
scan_has op_pa "Estimated effect size and target proportion:"
scalar est_op_pa = has_op_pa

* nfractional prints a fractional N with four decimals
quietly log using printed_op_frac.txt, text replace
power oneproportion 0.3 0.5, nfractional
local op_frac_N = r(N)
local op_frac_flag = r(nfractional)
quietly log close
scalar op_frac_N = `op_frac_N'
scalar op_frac_flag = `op_frac_flag'
scalar op_frac_nonint = (`op_frac_N' != round(`op_frac_N'))
scan_frac_token op_frac op_frac "N = "
scan_has op_frac "Estimated sample size:"
scalar title_op_frac = has_op_frac

* quietly stores results and prints nothing
quietly log using printed_op_quiet.txt, text replace
quietly power oneproportion 0.3 0.5
local op_quiet_N = r(N)
quietly log close
scalar op_quiet_N = `op_quiet_N'
scan_has op_quiet "Estimated sample size"
scalar printed_op_quiet = has_op_quiet
scan_has op_quiet "N ="
scalar n_op_quiet = has_op_quiet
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
            "scalar(op_pa)",
            "scalar(op_frac_N)",
            "scalar(op_frac_flag)",
            "scalar(op_frac_nonint)",
            "scalar(op_quiet_N)",
            "scalar(iter_op_n)",
            "scalar(title_op_n)",
            "scalar(test_op_n)",
            "scalar(ha_op_n)",
            "scalar(study_op_n)",
            "scalar(alpha_op_n)",
            "scalar(power_op_n)",
            "scalar(delta_op_n)",
            "scalar(p0_op_n)",
            "scalar(pa_op_n)",
            "scalar(est_op_n)",
            "scalar(nline_op_n)",
            "scalar(wrong_op_n)",
            "scalar(test_op_wald)",
            "scalar(nline_op_wald)",
            "scalar(iter_op_wald)",
            "scalar(title_op_power)",
            "scalar(est_op_power)",
            "scalar(nline_op_power)",
            "scalar(pline_op_power)",
            "scalar(iter_op_power)",
            "scalar(wrong_op_power)",
            "scalar(test_op_bin)",
            "scalar(ha_op_bin)",
            "scalar(est_op_bin)",
            "scalar(pline_op_bin)",
            "scalar(aa_op_bin)",
            "scalar(iter_op_bin)",
            "scalar(ha_op_onesided)",
            "scalar(title_op_onesided)",
            "scalar(iter_op_onesided)",
            "scalar(iter_op_pa)",
            "scalar(title_op_pa)",
            "scalar(ha_op_pa)",
            "scalar(est_op_pa)",
            "scalar(frac_op_frac)",
            "scalar(title_op_frac)",
            "scalar(printed_op_quiet)",
            "scalar(n_op_quiet)",
        ]);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 0);
    // [PSS-2] power oneproportion, examples 1, 3, 4, 6 and 8
    float_eq(&seen, "op_N", 44.0, 1e-8);
    float_eq(&seen, "op_power", 0.8, 1e-8);
    float_eq(&seen, "op_wald_N", 50.0, 1e-8);
    // Manual reports power to four decimal places.
    float_eq(&seen, "op_n30_power", 0.6534, 5e-5);
    float_eq(&seen, "op_bin_power", 0.7304, 5e-5);
    // Manual reports the target proportion to four decimal places.
    float_eq(&seen, "op_pa", 0.5406, 5e-5);
    flag(&seen, "iter_op_n", 1.0);
    flag(&seen, "title_op_n", 1.0);
    flag(&seen, "test_op_n", 1.0);
    flag(&seen, "ha_op_n", 1.0);
    flag(&seen, "study_op_n", 1.0);
    flag(&seen, "alpha_op_n", 1.0);
    flag(&seen, "power_op_n", 1.0);
    flag(&seen, "delta_op_n", 1.0);
    flag(&seen, "p0_op_n", 1.0);
    flag(&seen, "pa_op_n", 1.0);
    flag(&seen, "est_op_n", 1.0);
    flag(&seen, "nline_op_n", 1.0);
    flag(&seen, "wrong_op_n", 0.0);
    flag(&seen, "test_op_wald", 1.0);
    flag(&seen, "nline_op_wald", 1.0);
    flag(&seen, "iter_op_wald", 1.0);
    flag(&seen, "title_op_power", 1.0);
    flag(&seen, "est_op_power", 1.0);
    flag(&seen, "nline_op_power", 1.0);
    flag(&seen, "pline_op_power", 1.0);
    flag(&seen, "iter_op_power", 0.0);
    flag(&seen, "wrong_op_power", 0.0);
    flag(&seen, "test_op_bin", 1.0);
    flag(&seen, "ha_op_bin", 1.0);
    flag(&seen, "est_op_bin", 1.0);
    flag(&seen, "pline_op_bin", 1.0);
    flag(&seen, "aa_op_bin", 1.0);
    flag(&seen, "iter_op_bin", 0.0);
    flag(&seen, "ha_op_onesided", 1.0);
    flag(&seen, "title_op_onesided", 1.0);
    flag(&seen, "iter_op_onesided", 0.0);
    flag(&seen, "iter_op_pa", 1.0);
    flag(&seen, "title_op_pa", 1.0);
    flag(&seen, "ha_op_pa", 1.0);
    flag(&seen, "est_op_pa", 1.0);
    float_eq(&seen, "op_frac_flag", 1.0, 1e-8);
    float_eq(&seen, "op_frac_nonint", 1.0, 1e-8);
    float_eq(&seen, "frac_op_frac", 1.0, 1e-8);
    flag(&seen, "title_op_frac", 1.0);
    flag(&seen, "printed_op_quiet", 0.0);
    flag(&seen, "n_op_quiet", 0.0);
}

#[test]
fn power_twoproportions_prints_single_scenario() {
    let script = format!(
        r#"
clear all
{SCAN}

* [PSS-2] power twoproportions, example 1: N = 1,270, 635 per group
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
scan_has tp_n "Performing iteration ..."
scalar iter_tp_n = has_tp_n
scan_has tp_n "Estimated sample sizes for a two-sample proportions test"
scalar title_tp_n = has_tp_n
scan_has tp_n "Pearson's chi-squared test"
scalar test_tp_n = has_tp_n
scan_has tp_n "H0: p2 = p1  versus  Ha: p2 != p1"
scalar ha_tp_n = has_tp_n
scan_has tp_n "Study parameters:"
scalar study_tp_n = has_tp_n
scan_has tp_n "delta =   -0.0140  (difference)"
scalar delta_tp_n = has_tp_n
scan_has tp_n "Estimated sample sizes:"
scalar est_tp_n = has_tp_n
scan_has tp_n "            N =     1,270"
scalar nline_tp_n = has_tp_n
scan_has tp_n "  N per group =       635"
scalar npg_tp_n = has_tp_n
scan_has tp_n "           N1 ="
scalar n1_tp_n = has_tp_n

* example 3: likelihood-ratio test
quietly log using printed_tp_lr.txt, text replace
power twoproportions 0.015 0.001, test(lrchi2)
local tp_lr_N = r(N)
quietly log close
scalar tp_lr_N = `tp_lr_N'
scan_has tp_lr "Likelihood-ratio test"
scalar test_tp_lr = has_tp_lr
scan_has tp_lr "            N =     1,062"
scalar nline_tp_lr = has_tp_lr
scan_has tp_lr "  N per group =       531"
scalar npg_tp_lr = has_tp_lr

* example 5: nratio(2), N = 1,236, N1 = 412, N2 = 824
quietly log using printed_tp_nratio.txt, text replace
power twoproportions 0.015 0.001, nratio(2)
local tp_nratio_N = r(N)
local tp_nratio_N1 = r(N1)
local tp_nratio_N2 = r(N2)
quietly log close
scalar tp_nratio_N = `tp_nratio_N'
scalar tp_nratio_N1 = `tp_nratio_N1'
scalar tp_nratio_N2 = `tp_nratio_N2'
scan_has tp_nratio "        N2/N1 =    2.0000"
scalar nr_tp_nratio = has_tp_nratio
scan_has tp_nratio "            N =     1,236"
scalar nline_tp_nratio = has_tp_nratio
scan_has tp_nratio "           N1 =       412"
scalar n1_tp_nratio = has_tp_nratio
scan_has tp_nratio "           N2 =       824"
scalar n2_tp_nratio = has_tp_nratio
scan_has tp_nratio "N per group"
scalar npg_tp_nratio = has_tp_nratio

* example 6: n(1100), power = 0.7416; no Performing iteration
quietly log using printed_tp_power.txt, text replace
power twoproportions 0.015 0.001, n(1100)
local tp_n1100_power = r(power)
quietly log close
scalar tp_n1100_power = `tp_n1100_power'
scan_has tp_power "Estimated power for a two-sample proportions test"
scalar title_tp_power = has_tp_power
scan_has tp_power "Estimated power:"
scalar est_tp_power = has_tp_power
scan_has tp_power "            N =     1,100"
scalar nline_tp_power = has_tp_power
scan_has tp_power "  N per group =       550"
scalar npg_tp_power = has_tp_power
scan_has tp_power "        power =    0.7416"
scalar pline_tp_power = has_tp_power
scan_has tp_power "Performing iteration ..."
scalar iter_tp_power = has_tp_power

* onesided uses Ha: p2 > p1
quietly log using printed_tp_onesided.txt, text replace
power twoproportions 0.3 0.5, onesided
local tp_onesided_N = r(N)
quietly log close
scalar tp_onesided_N = `tp_onesided_N'
scan_has tp_onesided "H0: p2 = p1  versus  Ha: p2 > p1"
scalar ha_tp_onesided = has_tp_onesided
scan_has tp_onesided "Estimated sample sizes for a two-sample proportions test"
scalar title_tp_onesided = has_tp_onesided
scan_has tp_onesided "Performing iteration ..."
scalar iter_tp_onesided = has_tp_onesided

* test(fisher) with n() prints Fisher's exact test, power, and actual alpha
quietly log using printed_tp_fisher.txt, text replace
power twoproportions 0.2 0.4, test(fisher) n(60)
local tp_fisher_power = r(power)
quietly log close
scalar tp_fisher_power = `tp_fisher_power'
scan_has tp_fisher "Fisher's exact test"
scalar test_tp_fisher = has_tp_fisher
scan_has tp_fisher "Estimated power for a two-sample proportions test"
scalar title_tp_fisher = has_tp_fisher
scan_has tp_fisher "Performing iteration ..."
scalar iter_tp_fisher = has_tp_fisher
scan_has tp_fisher "Estimated power and alpha:"
scalar est_tp_fisher = has_tp_fisher
scan_has tp_fisher "        power =    0.2978"
scalar pline_tp_fisher = has_tp_fisher
scan_has tp_fisher " actual alpha =    0.0222"
scalar aa_tp_fisher = has_tp_fisher
scan_has tp_fisher "delta =    0.2000  (difference)"
scalar delta_tp_fisher = has_tp_fisher

* n1() and nratio() that round to a different N2/N1 print Actual sample sizes
quietly log using printed_tp_actual.txt, text replace
power twoproportions 0.15 0.45, n1(19) nratio(1.4)
local tp_actual_power = r(power)
quietly log close
scalar tp_actual_power = `tp_actual_power'
scan_has tp_actual "           N1 =        19"
scalar n1_tp_actual = has_tp_actual
scan_has tp_actual "        N2/N1 =    1.4000"
scalar req_tp_actual = has_tp_actual
scan_has tp_actual "Actual sample sizes:"
scalar act_tp_actual = has_tp_actual
scan_has tp_actual "            N =        45"
scalar n_tp_actual = has_tp_actual
scan_has tp_actual "           N2 =        26"
scalar n2_tp_actual = has_tp_actual
scan_has tp_actual "        N2/N1 =    1.3684"
scalar got_tp_actual = has_tp_actual
scan_has tp_actual "        power =    0.5726"
scalar pline_tp_actual = has_tp_actual

* example 9: target experimental-group proportion, lower direction
quietly log using printed_tp_p2.txt, text replace
power twoproportions 0.015, n(1100) power(0.8) direction(lower)
local tp_p2 = r(p2)
quietly log close
scalar tp_p2 = `tp_p2'
scan_has tp_p2 "Performing iteration ..."
scalar iter_tp_p2 = has_tp_p2
scan_has tp_p2 "Estimated experimental-group proportion for a two-sample proportions test"
scalar title_tp_p2 = has_tp_p2
scan_has tp_p2 "H0: p2 = p1  versus  Ha: p2 != p1; p2 < p1"
scalar ha_tp_p2 = has_tp_p2
scan_has tp_p2 "Estimated effect size and experimental-group proportion:"
scalar est_tp_p2 = has_tp_p2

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
scan_frac_token tp_frac tp_frac_n "N = "
scan_frac_token tp_frac tp_frac_n1 "N1 = "
scan_frac_token tp_frac tp_frac_n2 "N2 = "
scan_has tp_frac "N per group"
scalar npg_tp_frac = has_tp_frac
scan_has tp_frac "        N2/N1 =    2.0000"
scalar nr_tp_frac = has_tp_frac

* quietly stores results and prints nothing
quietly log using printed_tp_quiet.txt, text replace
quietly power twoproportions 0.015 0.001
local tp_quiet_N = r(N)
quietly log close
scalar tp_quiet_N = `tp_quiet_N'
scan_has tp_quiet "Estimated sample sizes"
scalar printed_tp_quiet = has_tp_quiet
scan_has tp_quiet "N ="
scalar n_tp_quiet = has_tp_quiet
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
            "scalar(tp_lr_N)",
            "scalar(tp_nratio_N)",
            "scalar(tp_nratio_N1)",
            "scalar(tp_nratio_N2)",
            "scalar(tp_n1100_power)",
            "scalar(tp_onesided_N)",
            "scalar(tp_fisher_power)",
            "scalar(tp_actual_power)",
            "scalar(tp_fisher_power)",
            "scalar(tp_p2)",
            "scalar(tp_frac_N)",
            "scalar(tp_frac_N1)",
            "scalar(tp_frac_N2)",
            "scalar(tp_frac_flag)",
            "scalar(tp_frac_nonint)",
            "scalar(tp_frac_n1_nonint)",
            "scalar(tp_frac_n2_nonint)",
            "scalar(tp_quiet_N)",
            "scalar(iter_tp_n)",
            "scalar(title_tp_n)",
            "scalar(test_tp_n)",
            "scalar(ha_tp_n)",
            "scalar(study_tp_n)",
            "scalar(delta_tp_n)",
            "scalar(est_tp_n)",
            "scalar(nline_tp_n)",
            "scalar(npg_tp_n)",
            "scalar(n1_tp_n)",
            "scalar(test_tp_lr)",
            "scalar(nline_tp_lr)",
            "scalar(npg_tp_lr)",
            "scalar(nr_tp_nratio)",
            "scalar(nline_tp_nratio)",
            "scalar(n1_tp_nratio)",
            "scalar(n2_tp_nratio)",
            "scalar(npg_tp_nratio)",
            "scalar(title_tp_power)",
            "scalar(est_tp_power)",
            "scalar(nline_tp_power)",
            "scalar(npg_tp_power)",
            "scalar(pline_tp_power)",
            "scalar(iter_tp_power)",
            "scalar(ha_tp_onesided)",
            "scalar(title_tp_onesided)",
            "scalar(iter_tp_onesided)",
            "scalar(test_tp_fisher)",
            "scalar(title_tp_fisher)",
            "scalar(iter_tp_fisher)",
            "scalar(est_tp_fisher)",
            "scalar(pline_tp_fisher)",
            "scalar(aa_tp_fisher)",
            "scalar(delta_tp_fisher)",
            "scalar(n1_tp_actual)",
            "scalar(req_tp_actual)",
            "scalar(act_tp_actual)",
            "scalar(n_tp_actual)",
            "scalar(n2_tp_actual)",
            "scalar(got_tp_actual)",
            "scalar(pline_tp_actual)",
            "scalar(iter_tp_p2)",
            "scalar(title_tp_p2)",
            "scalar(ha_tp_p2)",
            "scalar(est_tp_p2)",
            "scalar(frac_tp_frac_n)",
            "scalar(frac_tp_frac_n1)",
            "scalar(frac_tp_frac_n2)",
            "scalar(npg_tp_frac)",
            "scalar(nr_tp_frac)",
            "scalar(printed_tp_quiet)",
            "scalar(n_tp_quiet)",
        ]);
    let seen = run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
    assert_eq!(seen.observed_rc, 0);
    // [PSS-2] power twoproportions, examples 1, 3, 5, 6 and 9
    float_eq(&seen, "tp_N", 1270.0, 1e-8);
    float_eq(&seen, "tp_N1", 635.0, 1e-8);
    float_eq(&seen, "tp_N2", 635.0, 1e-8);
    float_eq(&seen, "tp_power", 0.8, 1e-8);
    float_eq(&seen, "tp_lr_N", 1062.0, 1e-8);
    float_eq(&seen, "tp_nratio_N", 1236.0, 1e-8);
    float_eq(&seen, "tp_nratio_N1", 412.0, 1e-8);
    float_eq(&seen, "tp_nratio_N2", 824.0, 1e-8);
    // Manual reports power to four decimal places.
    float_eq(&seen, "tp_n1100_power", 0.7416, 5e-5);
    // Manual reports the experimental-group proportion to four decimal places.
    float_eq(&seen, "tp_p2", 0.0003, 5e-5);
    flag(&seen, "iter_tp_n", 1.0);
    flag(&seen, "title_tp_n", 1.0);
    flag(&seen, "test_tp_n", 1.0);
    flag(&seen, "ha_tp_n", 1.0);
    flag(&seen, "study_tp_n", 1.0);
    flag(&seen, "delta_tp_n", 1.0);
    flag(&seen, "est_tp_n", 1.0);
    flag(&seen, "nline_tp_n", 1.0);
    flag(&seen, "npg_tp_n", 1.0);
    flag(&seen, "n1_tp_n", 0.0);
    flag(&seen, "test_tp_lr", 1.0);
    flag(&seen, "nline_tp_lr", 1.0);
    flag(&seen, "npg_tp_lr", 1.0);
    flag(&seen, "nr_tp_nratio", 1.0);
    flag(&seen, "nline_tp_nratio", 1.0);
    flag(&seen, "n1_tp_nratio", 1.0);
    flag(&seen, "n2_tp_nratio", 1.0);
    flag(&seen, "npg_tp_nratio", 0.0);
    flag(&seen, "title_tp_power", 1.0);
    flag(&seen, "est_tp_power", 1.0);
    flag(&seen, "nline_tp_power", 1.0);
    flag(&seen, "npg_tp_power", 1.0);
    flag(&seen, "pline_tp_power", 1.0);
    flag(&seen, "iter_tp_power", 0.0);
    flag(&seen, "ha_tp_onesided", 1.0);
    flag(&seen, "title_tp_onesided", 1.0);
    flag(&seen, "iter_tp_onesided", 0.0);
    flag(&seen, "test_tp_fisher", 1.0);
    flag(&seen, "title_tp_fisher", 1.0);
    flag(&seen, "iter_tp_fisher", 0.0);
    flag(&seen, "est_tp_fisher", 1.0);
    flag(&seen, "pline_tp_fisher", 1.0);
    flag(&seen, "aa_tp_fisher", 1.0);
    flag(&seen, "delta_tp_fisher", 1.0);
    flag(&seen, "n1_tp_actual", 1.0);
    flag(&seen, "req_tp_actual", 1.0);
    flag(&seen, "act_tp_actual", 1.0);
    flag(&seen, "n_tp_actual", 1.0);
    flag(&seen, "n2_tp_actual", 1.0);
    flag(&seen, "got_tp_actual", 1.0);
    flag(&seen, "pline_tp_actual", 1.0);
    float_eq(&seen, "tp_fisher_power", 0.2978, 5e-5);
    float_eq(&seen, "tp_actual_power", 0.5726, 5e-5);
    flag(&seen, "iter_tp_p2", 1.0);
    flag(&seen, "title_tp_p2", 1.0);
    flag(&seen, "ha_tp_p2", 1.0);
    flag(&seen, "est_tp_p2", 1.0);
    float_eq(&seen, "tp_frac_flag", 1.0, 1e-8);
    float_eq(&seen, "tp_frac_nonint", 1.0, 1e-8);
    float_eq(&seen, "tp_frac_n1_nonint", 1.0, 1e-8);
    float_eq(&seen, "tp_frac_n2_nonint", 1.0, 1e-8);
    float_eq(&seen, "frac_tp_frac_n", 1.0, 1e-8);
    float_eq(&seen, "frac_tp_frac_n1", 1.0, 1e-8);
    float_eq(&seen, "frac_tp_frac_n2", 1.0, 1e-8);
    flag(&seen, "npg_tp_frac", 0.0);
    flag(&seen, "nr_tp_frac", 1.0);
    flag(&seen, "printed_tp_quiet", 0.0);
    flag(&seen, "n_tp_quiet", 0.0);
}
