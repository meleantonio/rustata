//! The two syntaxes of `ci` and `cii`, and intervals of Poisson means, against StataNow/SE 19.5.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Runs each of the `commands` under each of the `versions`, and keeps for each command one line with
/// the return codes, the names of the results and their values.
fn check(name: &'static str, versions: &str, commands: &[&str]) {
    let commands: String = commands.iter().map(|c| format!("\"{c}\" ")).collect();
    let script = format!(
        r#"
clear all
set obs 12
generate byte gr = mod(_n, 2)
generate byte b = mod(_n * 7, 11) > 4
generate c = mod(_n * 5, 7)
generate double half = cond(_n == 1, .5, 0)
generate double low = cond(_n == 1, .4, 0)
generate double x = mod(_n * 13, 29) / 7
generate neg = c - 1
generate allm = .
generate byte early = b if !gr
generate byte late = b if gr
generate double e = 1 + mod(_n, 4) / 2
generate double em = cond(mod(_n, 3) == 0, ., e)
generate double e0 = mod(_n, 4)
generate fw = mod(_n, 3)
generate str1 s = "a"
tempname all
tempfile results
postfile `all' str50 command str1000 line using "`results'"
foreach command in {commands} {{
    local line ""
    foreach v in {versions} {{
        return clear
        capture version `v': `command'
        local line "`line'`v': `=_rc' `r(citype)' `r(exposure)'"
        local names : r(scalars)
        local names : list sort names
        foreach name of local names {{
            local line "`line' `name' `=string(r(`name'), "%10.0g")'"
        }}
        local line "`line'; "
    }}
    post `all' ("`command'") ("`line'")
}}
postclose `all'
use "`results'", clear
* @OBSERVE
"#
    );
    let case = DiffCase::new(name, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{name}: {err}"));
}

/// The old syntax runs up to version 14, the new one from 14.1 on.
#[test]
fn old_and_new_syntax_of_cii() {
    check(
        "old_and_new_syntax_of_cii",
        "13 14 14.05 14.1 15 19",
        &[
            "cii 1000 827",
            "cii 1000 827, level(90) wilson",
            "cii 1000 827, agresti",
            "cii 1000 827, wald",
            "cii 1000 827, jeffreys",
            "cii 1000 827, exact",
            "cii 166 19509 4379",
            "cii 40 10, poisson",
            "cii 50 0",
            "cii 1000 .827",
            "cii means 166 19509 4379",
            "cii proportions 1000 827, wilson",
        ],
    );
}

#[test]
fn old_and_new_syntax_of_ci() {
    check(
        "old_and_new_syntax_of_ci",
        "13 14 14.1 19",
        &[
            "ci x",
            "ci x c",
            "ci x, level(90)",
            "ci x if gr [fw=fw]",
            "ci x [aw=e]",
            "ci b, b",
            "ci b, binomial w",
            "ci b, binomial wa",
            "ci b, b wilson wald",
            "ci b, wilson",
            "ci c, binomial",
            "ci c allm",
            "ci b allm, b",
            "ci x if 0",
            "ci s",
            "ci nosuch",
            "ci means x",
            "ci means x, l(90)",
            "ci means x if 0",
            "ci means s",
            "ci means x, binomial",
            "ci proportions b",
            "ci prop b, wilson",
            "ci prop b, wil",
            "ci prop b, a",
            "ci prop c",
            "ci prop allm",
            "ci prop b allm",
            "by gr, sort: ci prop early",
            "by gr, sort: ci prop late",
            "by gr, sort: ci early, b",
            "ci variances x",
        ],
    );
}

/// The count is the rounded sum, a variable with a negative number is skipped, and an exposure of 0
/// is an error also where the count is missing.
#[test]
fn poisson_intervals_of_ci() {
    let forms = [
        "c, poisson",
        "c, p level(90)",
        "x, poisson",
        "half, poisson",
        "low, poisson",
        "neg, poisson",
        "c neg, poisson",
        "neg c, poisson",
        "allm, poisson",
        "c s, poisson",
        "c, poisson exposure(e)",
        "c, e(e)",
        "c, poisson exposure(em)",
        "c, poisson exposure(e0)",
        "allm, poisson exposure(e0)",
        "c if e0 > 0, poisson exposure(e0)",
        "c, poisson exposure(allm)",
        "c, poisson exposure(s)",
        "c, poisson exposure(nosuch)",
        "c, poisson exposure(e em)",
        "c [fw=fw], poisson",
        "c [fw=fw] if gr, poisson exposure(em)",
        "c [aw=e], poisson",
        "b, exposure(e) exact",
        "c, poisson p",
        "c, e(e) e(em)",
        "c, poisson e",
        "c, poisson(1)",
        "c, poisson t",
        "c, t",
        "x, level(90) level(80)",
        "b, wilson wilson",
    ];
    for (name, versions, before) in [
        ("poisson_intervals_of_old_ci", "13 14", "ci "),
        ("poisson_intervals_of_ci_means", "14.1 19", "ci means "),
    ] {
        let commands: Vec<String> = forms.iter().map(|form| format!("{before}{form}")).collect();
        let commands: Vec<&str> = commands.iter().map(String::as_str).collect();
        check(name, versions, &commands);
    }
}

/// The version of a program and of a prefix, and a user version, which does not count.
#[test]
fn versions_that_ci_follows() {
    let script = r#"
clear all
capture ci means
local without_variables = _rc
set obs 20
generate double x = mod(_n * 13, 29) / 7
generate rc = .
program define old
    args row
    version 14
    capture cii 50 10
    replace rc = _rc in `row'
    capture ci x
    replace rc = _rc in `=`row' + 1'
    capture version 15: cii 50 10
    replace rc = _rc in `=`row' + 2'
    capture cii prop 50 10
    replace rc = _rc in `=`row' + 3'
end
program define new
    args row
    version 14.1
    capture cii 50 10
    replace rc = _rc in `row'
    capture ci x
    replace rc = _rc in `=`row' + 1'
    capture version 14: cii 50 10
    replace rc = _rc in `=`row' + 2'
    capture ci means x
    replace rc = _rc in `=`row' + 3'
end
program define user
    args row
    version 15, user
    capture cii 50 10
    replace rc = _rc in `row'
end
old 1
new 5
version 14
user 9
version 19
user 10
capture cii 50 10
replace rc = _rc in 11
replace rc = `without_variables' in 12
keep rc
keep in 1/12
* @OBSERVE
"#;
    let case = DiffCase::new("versions_that_ci_follows", script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{err}"));
}
