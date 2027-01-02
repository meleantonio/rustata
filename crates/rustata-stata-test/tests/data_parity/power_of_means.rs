//! Sample sizes and powers of `t` tests of one or two means, in designs far from the usual ones: large levels, a
//! power of nearly one, and large effects in tiny samples.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[test]
fn power_of_t_tests_far_from_usual_designs() {
    let script = r#"
matrix SIZES = J(48, 3, .)
matrix POWERS = J(56, 1, .)
local row 0
foreach alpha in .05 .2 .38 .49 {
    foreach power in .8 .99 .99999 .9999999 {
        foreach kind in "onemean 0 .4, sd(1) onesided" "twomeans 0 .9, sd1(1) sd2(2) onesided" "onemean 0 -.7, sd(1)" {
            local ++row
            quietly power `kind' alpha(`alpha') power(`power')
            matrix SIZES[`row', 1] = r(N)
            matrix SIZES[`row', 2] = r(power_a)
            quietly power `kind' alpha(`alpha') power(`power') nfractional
            matrix SIZES[`row', 3] = r(N)
        }
    }
}
local row 0
foreach alpha in .005 .05 .38 .9 {
    foreach n in 2 7 124 125 137 138 400 {
        local ++row
        quietly power onemean 0 .4, sd(1) alpha(`alpha') n(`n')
        matrix POWERS[`row', 1] = r(power)
        local ++row
        quietly power onemean 0 `=8 / sqrt(`n')', sd(1) alpha(`=`alpha' / 2') n(`n') onesided
        matrix POWERS[`row', 1] = r(power)
    }
}
* @OBSERVE
"#;
    let case = DiffCase::new("power_of_t_tests_far_from_usual_designs", script)
        .require_matrices(["SIZES", "POWERS"])
        .tolerances(1e-10, 1e-10);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}
