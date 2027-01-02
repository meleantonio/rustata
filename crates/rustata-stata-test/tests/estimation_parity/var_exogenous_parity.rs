//! Clean-room parity test on made-up data: the exogenous variables that `var` and `varsoc` leave out
//! or refuse.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Collinear variables of `exog()` are left out. Those that repeat a dependent variable or its
/// lags are refused.
#[test]
fn exogenous_variables_of_autoregressions() {
    let mut calls = String::new();
    for exog in [
        "x",
        "x x",
        "w x w",
        "one x",
        "c1 x",
        "one",
        "zero",
        "zero x",
        "y",
        "y7",
        "D.y",
        "L2.y",
        "L3.y",
        "xpy",
        "x xpy",
        "level",
        "near",
        "nearer",
        "apart",
        "L(0/2).x",
        "L.(x w)",
        "L(1/2).y x",
    ] {
        for constant in ["", "noconstant"] {
            calls += &format!("see varsoc y z, maxlag(2) exog({exog}) {constant}\n");
            calls += &format!("see var y z, lags(1/2) exog({exog}) {constant}\n");
        }
    }
    calls += "see var y z, lags(1 3) exog(L2.y)\n";
    calls += "see varsoc y z if _n > 48, maxlag(3) exog(x) noconstant\n";
    calls += "see var y z in 1/3, lags(1/2) exog(x)\n";
    calls += "see varsoc y z in 1/3, maxlag(2) exog(x) noconstant\n";
    let case = DiffCase::new(
        "var_exogenous_collinear",
        "quietly run calls.do\ntype seen.txt\n",
    )
    .with_input_file(
        "calls.do",
        format!("{DATA}\n{calls}\nfile close seen\n").into_bytes(),
    )
    .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("Stata and Rustata must give the same: {err}"));
}

const DATA: &str = r#"
clear all
set obs 60
gen int t = _n
tsset t
scalar n_calls = 0
file open seen using seen.txt, write text
gen double e1 = mod(_n*7, 11) - 5
gen double e2 = mod(_n*13, 17)/3 - 2
gen double x = mod(_n*5, 23)/4 + sin(_n)
gen double w = mod(_n*11, 13)
gen double y = e1 + .5*e2
replace y = .6*y[_n-1] + e1 + .2*e2 if _n > 1
gen double z = e2 + .3*x
replace z = .4*z[_n-1] + .3*y[_n-1] + e2 if _n > 1
gen byte zero = 0
gen byte one = 1
gen double c1 = 100 + .002*x
gen double y7 = y + 7
gen double xpy = x + y
gen double level = 1e5 + x
gen double near = 50 + y + 1e-4*x
gen double nearer = y + 1e-5*x
gen double apart = y + 1e-3*x

program see
    return clear
    capture `0'
    local rc = _rc
    scalar n_calls = n_calls + 1
    file write seen (n_calls) " rc " (`rc') _n
    if `rc' == 0 & "`1'" == "varsoc" {
        tempname S
        matrix `S' = r(stats)
        local last = rowsof(`S')
        file write seen "`r(exog)' `r(constant)'"
        foreach c in 2 3 6 7 9 {
            file write seen " " %9.6g (`S'[`last',`c'])
        }
        file write seen _n
    }
    else if `rc' == 0 {
        local names : colnames e(b)
        file write seen "`e(exog)' | `names' | `e(nocons)'" _n
        foreach k in ll aic df_eq k tparms N chi2_1 {
            file write seen " " %9.6g (e(`k'))
        }
        file write seen _n
    }
end
"#;
