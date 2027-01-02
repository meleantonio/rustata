//! Clean-room synthetic parity tests for `tnbreg` with calendar years as regressors and limits from 0
//! to 250, and for the variances of `heckman, twostep` with a correlation far beyond 1.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn compare(name: &str, tolerance: f64, commands: String) {
    let case = DiffCase::new(name, commands)
        .require_matrices(["FITS"])
        .tolerances(tolerance, tolerance);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} parity failed: {e:?}"));
}

fn compare_counts(name: &str, tolerance: f64, fits: &str) {
    let commands = format!("{COUNTS}{}", RUN.replace("FITS_HERE", fits));
    compare(name, tolerance, commands);
}

/// `tnbreg` starts from a truncated Poisson model or from its model without regressors.
#[test]
fn truncated_negative_binomial_takes_the_steps_of_stata() {
    compare_counts(
        "tnbreg_calendar_years",
        1e-6,
        r#""tnbreg c x year" "tnbreg c x year, iterate(0)" "tnbreg c x year, iterate(1)" "tnbreg c x year i.g, vce(cluster id)" "tnbreg c x year [pw=w]" "tnbreg c x year [fw=w]" "tnbreg c x year [fw=w], iterate(1)" "tnbreg c x year, offset(o)" "tnbreg c x year, dispersion(constant)" "tnbreg c x year, dispersion(constant) iterate(1)" "tnbreg c x z, noconstant" "tnbreg c" "tnbreg c x year, tol(.1) ltol(.1) nrtol(.1)""#,
    );
}

/// Stata compares the two starts without the limit. Its second derivatives are approximate there.
#[test]
fn truncated_negative_binomial_above_other_limits() {
    compare_counts(
        "tnbreg_other_limits",
        1e-4,
        r#""tnbreg above x year, ll(1)" "tnbreg above x year, ll(1) vce(robust)" "tnbreg above x year i.g, ll(1)" "tnbreg above x year, ll(1) dispersion(constant)" "tnbreg above x year, ll(limit)" "tnbreg many x year if many > 50, ll(50)" "tnbreg many x year if many > 50, ll(50) dispersion(constant)" "tnbreg many x year if many > 250, ll(250)" "tnbreg many x if many > 250, ll(250) dispersion(constant)""#,
    );
}

/// With `rhoforce`, one covariance that its two variances do not allow makes the variances of the
/// outcome equation 0, and the test leaves out what the inverse of `e(V)` leaves out.
#[test]
fn variances_with_a_correlation_far_beyond_one() {
    compare(
        "heckman_two_step_impossible_variances",
        1e-5,
        SELECTED.to_string(),
    );
}

const COUNTS: &str = r#"
clear all
set seed 2024
quietly set obs 600
generate double x = rnormal()
generate double z = rnormal()
generate double o = rnormal() / 3
generate g = 1 + mod(_n, 4)
generate w = 1 + mod(_n, 3)
generate id = ceil(_n / 8)
generate year = 1998 + mod(_n * 7, 23)
generate c = rpoisson(exp(.6 + .5 * x + .03 * (year - 2009)) * rgamma(1, 1))
quietly replace c = . if c == 0
generate above = c + 2
generate limit = g > 2
generate many = rpoisson(exp(5.5 + .5 * x + .05 * (year - 2009)) * rgamma(2, .5))
"#;

/// Small samples: their number and size, the constant of the selection, and the sign and the slope
/// of the error in the outcome. One row for each fit: `_rc`, what the command keeps of the
/// correlation and the test, and parts of `e(V)`.
const SELECTED: &str = r#"
clear all
matrix FITS = J(42, 13, .)
local at 0
quietly foreach sample in "109 45 -0.8 1 0.5" "132 30 0.3 1 1.5" "137 60 -0.8 1 0.5" "143 60 -0.8 -1 1.5" "174 30 0.3 -1 1" "298 45 0.3 -1 0.5" "334 45 0.3 -1 0.5" {
    tokenize `sample'
    drop _all
    set seed `1'
    set obs `2'
    generate double x = rnormal()
    generate double x2 = rnormal()
    generate double z = rnormal()
    generate double u = rnormal()
    generate byte s = `3' + .4 * z + .3 * x + u > 0
    generate double y = 1 + x + `4' * exp(`5' * u) if s
    generate double small = x2 / 1000
    foreach list in "" "x" "x x2" "x2 x" "x small" "z x2 x" {
        local ++at
        ereturn clear
        capture heckman y `list', select(s = x) twostep rhoforce
        matrix FITS[`at', 1] = _rc
        if _rc continue
        matrix v = e(V)
        local last = colsof(v)
        local own : word count `list' constant
        matrix FITS[`at', 2] = e(rho), e(sigma), e(selambda), e(chi2), e(p), e(df_m), e(rank)
        matrix FITS[`at', 9] = v[1, 1], v[`own', `own'], v[1, `own'], v[1, `last'], v[`last', `last']
    }
}
clear
"#;

/// One row for each fit: `_rc`, the steps, the likelihoods, the sum of the coefficients over the
/// largest one, and the largest and the smallest t ratio.
const RUN: &str = r#"
local count : word count FITS_HERE
matrix FITS = J(`count', 12, .)
local at 0
quietly foreach fit in FITS_HERE {
    local ++at
    ereturn clear
    capture `fit'
    matrix FITS[`at', 1] = _rc
    if _rc continue
    matrix b = e(b)
    matrix v = e(V)
    local last = colsof(b)
    matrix FITS[`at', 2] = e(ic), e(converged), e(ll), e(ll_0), e(ll_c), e(N)
    local large = 0
    local sum = 0
    local low = 0
    local high = 0
    forvalues i = 1/`last' {
        local large = max(`large', abs(b[1, `i']))
        local sum = `sum' + b[1, `i']
        if v[`i', `i'] > 0 & v[`i', `i'] < . {
            local low = min(`low', b[1, `i'] / sqrt(v[`i', `i']))
            local high = max(`high', b[1, `i'] / sqrt(v[`i', `i']))
        }
    }
    matrix FITS[`at', 8] = `sum' / `large', `low', `high', b[1, 1] / `large', b[1, `last'] / `large'
}
clear
"#;
