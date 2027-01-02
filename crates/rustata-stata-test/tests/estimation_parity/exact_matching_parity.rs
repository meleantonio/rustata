//! `teffects nnmatch` that matches on the variables of `ematch()` alone, against StataNow/SE 19.5.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn check(name: &'static str, script: &str) {
    let case = DiffCase::new(name, format!("{script}\n* @OBSERVE\n")).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{name}: {err}"));
}

/// The effect, its standard error and the numbers of matches for each set of exact variables and
/// options. `rare` has one row without a match.
#[test]
fn matches_on_exact_variables_alone() {
    check(
        "matches_on_exact_variables_alone",
        r#"
clear all
set seed 5
set obs 240
generate byte k1 = floor(3 * runiform())
generate byte k2 = floor(2 * runiform())
generate double c1 = floor(3 * runiform()) / 3
generate double x = rnormal()
generate double z = rnormal()
generate byte t = runiform() < .35 + .1 * k1
generate double y = rnormal() + t * k1 + c1
generate w = 1 + floor(3 * runiform())
generate byte rare = _n == 1
generate double near = k1 + cond(mod(_n, 2), 1e-7, 0)
tempname all
tempfile results
postfile `all' str12 exact str2045 lines using "`results'"
foreach exact in "k1" "k1 k2" "k1 k2 c1" "i.k1#i.k2" "rare" {
    local lines ""
    foreach options in "" "atet" "vce(iid)" "atet vce(iid) nneighbor(2)" "nneighbor(3) vce(robust, nn(3))" "biasadj(x z)" "atet vce(iid) biasadj(x)" "[fw=w]" "[fw=w] atet vce(robust, nn(4)) biasadj(z)" "metric(maha)" "if x > -1" "control(1)" {
        gettoken first rest : options
        local before ""
        if inlist("`first'", "[fw=w]", "if") {
            local before "`options'"
            local after ""
            if "`first'" == "[fw=w]" local before "`first'"
            if "`first'" == "[fw=w]" local after "`rest'"
        }
        else local after "`options'"
        capture teffects nnmatch (y) (t) `before', ematch(`exact') `after'
        local line = _rc
        if `line' == 0 {
            matrix b = e(b)
            matrix V = e(V)
            local matrices : e(matrices)
            local matrices : list sort matrices
            local line = string(b[1,1], "%11.0g") + " " + string(sqrt(V[1,1]), "%11.0g")
            local line "`line' `e(N)' `e(k_nnmax)' `e(k_nnmin)' `e(metric)' `e(mvarlist)'`e(dvarlist)'`e(fvdvarlist)'/`e(datasignaturevars)' `matrices'"
        }
        local lines "`lines'`options': `line'; "
    }
    post `all' ("`exact'") ("`lines'")
}
* What is refused, with the same return code, and other spellings.
local lines ""
foreach call in "(y) (t)" "(y) (t), atet" "(y) (t), biasadj(x)" "() (t), ematch(k1)" "(y) (t), ematch(k1) metric(eucl)" "(y) (t), ematch(k1) metric(ivar)" "(y) (t), ematch(x)" "(y) (t), ematch(nosuch)" "( y ) (t ), ematch( k1 )" "(y) (t), ematch(near) dtolerance(1e-5)" "(y) (t), ematch(k1) caliper(.1)" "(y k1) (t), ematch(k1)" "(y x) (t), ematch(k1)" "(y) (t), ematch(k1) biasadj(y)" "(y x) (t), biasadj(x t)" "(y x) (t), biasadj(i.t)" "(y) (t), ematch(k1) biasadj(c.(x y))" "(y) (t), ematch(k1) biasadj(c.y#c.x)" "(y) (t), ematch(c.t)" "(y) (t), ematch(t)" "(y) (t), ematch(k1 y)" "(y) (t), ematch(k1) caliper(1e-9)" "(y) (t), ematch(k1) caliper(1e-8) dtolerance(1e-9)" {
    capture teffects nnmatch `call'
    local line = _rc
    if `line' == 0 {
        matrix b = e(b)
        matrix V = e(V)
        local line = string(b[1,1], "%11.0g") + " " + string(sqrt(V[1,1]), "%11.0g")
    }
    local lines "`lines'`call': `line'; "
}
post `all' ("") ("`lines'")
postclose `all'
use "`results'", clear
"#,
    );
}

/// `osample()`, `generate()`, `predict` and `tebalance summarize` after it.
#[test]
fn after_matches_on_exact_variables_alone() {
    check(
        "after_matches_on_exact_variables_alone",
        r#"
clear all
set obs 40
generate byte t = mod(_n, 3) == 0
generate byte k = mod(_n, 4)
generate double x = mod(_n * 13, 29) / 7
generate double y = k + t + x / 3 + mod(_n * 7, 11) / 9
generate lone = cond(_n == 7, 99, k)
generate rc = .
generate double balance = .
capture teffects nnmatch (y) (t), ematch(lone) osample(alone)
replace rc = _rc in 1
teffects nnmatch (y) (t), ematch(k) osample(none) generate(match)
predict double te
predict double po*, po
capture predict far*, distance
replace rc = _rc in 2
tebalance summarize x
matrix T = r(table)
forvalues j = 1/4 {
    replace balance = T[1, `j'] in `j'
}
teffects nnmatch (y) (t), ematch(k) atet biasadj(x) generate(treated)
predict double te_treated
teffects nnmatch (y) (t), ematch(k)
capture predict double late
replace rc = _rc in 3
tebalance summarize x
matrix T = r(table)
forvalues j = 1/4 {
    replace balance = T[1, `j'] in `=4 + `j''
}
capture tebalance summarize
replace rc = _rc in 4
* One line for each variable: where it is present, its sum and its sum weighted by the row.
capture drop __*
unab all : *
generate str80 line = ""
local row 0
foreach name of local all {
    local ++row
    mata: v = st_data(., "`name'")
    mata: st_local("line", "`name' " + strofreal(nonmissing(v)) + " " + strofreal(sum(v), "%11.0g") + " " + strofreal(sum(v :* (1::rows(v))), "%11.0g"))
    quietly replace line = "`line'" in `row'
}
keep line
"#,
    );
}
