//! Lists of stored results with wildcards, against StataNow/SE 19.5.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn check(name: &'static str, script: &str) {
    let case = DiffCase::new(name, format!("{script}\n* @OBSERVE\n")).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{name}: {err}"));
}

const RESULTS: &str = r#"
clear all
set obs 90
generate double x = mod(_n * 13, 29) / 7
generate double z = mod(_n * 17, 31) / 5
generate g = mod(_n, 9)
generate byte d = mod(_n * 7, 11) > 4 + x / 2
generate double y = 1 + x - z / 3 + mod(_n * 37, 101) / 40
quietly logit d x
estimates store lp2
quietly logit d x z
estimates store lp1
quietly logit d z
estimates store lp10
quietly regress y x
estimates store ols1
quietly regress y x z
estimates store ols2
"#;

/// The order of the results, names listed twice, `.` for a result with and without a name, and
/// patterns that find nothing or a result that cannot be combined.
#[test]
fn suest_takes_patterns() {
    check(
        "suest_takes_patterns",
        &format!(
            r#"{RESULTS}
tempname all
tempfile results
postfile `all' str30 list str244 line using "`results'"
forvalues round = 1/2 {{
    foreach list in "lp1 lp2" "lp*" "lp?" "lp1 lp*" "lp* lp1" "lp10 lp?" "l*2 o*1" "_all" "*" "lp1 _all" "lp1 ." ". lp*" "lp1 lp1" "l*1" "nosuch*" "lp1 nosuch*" "lp1-lp10" "LP*" "lp*, vce(cluster g)" "ols?" {{
        if `round' == 1 quietly estimates restore lp2
        else quietly logit d x
        capture suest `list'
        local rc = _rc
        local equations ""
        local b .
        local V .
        if `rc' == 0 {{
            local equations : coleq e(b)
            local equations : list uniq equations
            mata: st_local("b", strofreal(sum(st_matrix("e(b)")), "%10.0g"))
            mata: st_local("V", strofreal(sum(st_matrix("e(V)")), "%10.0g"))
        }}
        post `all' ("`list'") ("`rc' `e(names)' / `equations' `b' `V'")
    }}
}}
quietly regress y x, vce(robust)
estimates store r1
foreach list in "ols1 r1" "_all" "r*" {{
    capture suest `list'
    post `all' ("`list'") ("`=_rc'")
}}
quietly estimates drop _all
foreach list in "_all" "*" {{
    capture suest `list'
    post `all' ("`list'") ("`=_rc'")
}}
postclose `all'
use "`results'", clear
"#
        ),
    );
}

/// `estimates stats` has a row for every name that the list gives, also twice. The commands that
/// need one result take a pattern that stands for one.
#[test]
fn other_commands_take_patterns() {
    check(
        "other_commands_take_patterns",
        &format!(
            r#"{RESULTS}
tempname all
tempfile results
postfile `all' str50 command str160 line using "`results'"
foreach command in "stats lp*" "stats lp?" "stats lp1 lp*" "stats lp* lp1" "stats _all" "stats *" "stats nosuch*" "stats lp1 nosuch*" "stats lp1 lp1" "stats ." "stats . lp*" "stats" "stats * ." "stats o* l*, n(50)" "dir lp*" "dir lp1 lp*" "dir _all" "dir *" "dir nosuch*" "table lp*" "table lp1 lp*" "table _all" "table nosuch*" "replay lp*" "replay _all" "replay nosuch*" "restore l*2" "restore lp1*" "restore nosuch*" "restore lp10" {{
    quietly estimates restore lp2
    return clear
    capture estimates `command'
    local rc = _rc
    local names "`r(names)'"
    capture matrix drop S
    capture matrix S = r(S)
    local rows ""
    local S .
    if rowsof(S) * colsof(S) > 1 {{
        local rows : rownames S
        mata: st_local("S", strofreal(sum(st_matrix("S")), "%10.0g"))
    }}
    post `all' ("estimates `command'") ("`rc' `names' / `rows' `S'")
}}
quietly estimates restore lp2
foreach command in "lrtest lp1 lp2" "lrtest l*1 lp2" "lrtest lp1 l*2" "lrtest lp1 ." "lrtest l*1" "lrtest lp1 lp?" "lrtest nosuch* lp1" "hausman ols1 ols2, force" "hausman o*1 o*2, force" "hausman ols? ols2, force" "hausman nosuch* ols2, force" {{
    return clear
    capture `command'
    post `all' ("`command'") ("`=_rc' `=string(r(chi2), "%10.0g")'")
}}
* `_all` is every result also where one has that name.
quietly estimates drop _all
quietly regress y z
quietly estimates store _all
quietly regress y x z
quietly estimates store late
foreach command in "estimates dir" "estimates dir _all" "estimates table _all" "suest _all" "suest late _all" "estimates restore _all" "lrtest _all late" {{
    return clear
    capture `command'
    post `all' ("named: `command'") ("`=_rc' `r(names)' `e(names)'")
}}
capture estimates drop _all
quietly regress y x
estimates store lp1
* An unnamed result has the row name `.`.
quietly regress y z
estimates stats lp1 .
matrix S = r(S)
local rows : rownames S
post `all' ("stats lp1 .") ("`rows' `=string(S[2, 5], "%10.0g")'")
quietly estimates drop _all
foreach command in "stats _all" "stats *" "dir _all" "dir *" "table _all" "table *" "replay _all" {{
    capture estimates `command'
    post `all' ("none: `command'") ("`=_rc'")
}}
postclose `all'
use "`results'", clear
"#
        ),
    );
}
