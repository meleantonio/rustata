//! Small tests whose statistic is undefined, and input they refuse: `sdtest`, `prtest`, `kwallis`,
//! `signtest` and their immediate forms. A statistic that does not exist has no p-value.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

const HEAD: &str = r#"clear all
set linesize 200
quietly set obs 14
generate g = mod(_n, 2)
generate g3 = mod(_n, 3)
generate x = mod(_n * 7, 11) + 0.25
generate y = mod(_n * 5, 13) - 2
generate b = mod(_n * 3, 5) > 2
generate b2 = mod(_n * 4, 7) > 2
generate none = 0
generate all = 1
generate c5 = 5
generate c7 = 7
generate m = .
generate half = cond(g == 1, 5, x)
generate half2 = cond(g == 0, 5, x)
generate first = _n == 1
generate early = _n <= 2
generate last = _n > 7
generate str2 s = "ab"
generate str4 slong = "abcd"
generate str4 _name = "a"
generate w = mod(_n, 3) + 1
generate some = cond(g3 > 0, 1, 0)
generate group = g if g3 > 0
program stale, rclass
    return scalar stale = 1
end
program trytest
    stale
    capture `0'
    local rc = _rc
    local names : r(scalars)
    local names : list sort names
    display `"`0': `rc'"'
    local line
    local shown 0
    foreach name of local names {
        local line "`line' `name'=`=string(r(`name'), "%7.0g")'"
        local ++shown
        if mod(`shown', 6) == 0 {
            display "   `line'"
            local line
        }
    }
    display "   `line'"
end
"#;

#[track_caller]
fn check(name: &str, calls: &[&str]) {
    check_with(&[], name, calls);
}

#[track_caller]
fn check_with(addons: &[&str], name: &str, calls: &[&str]) {
    let calls: String = calls.iter().map(|c| format!("    trytest {c}\n")).collect();
    let show = format!("{HEAD}program show\n{calls}end\n");
    let case = DiffCase::new(name, "run show.do\nshow\nclear\n* @OBSERVE\n")
        .with_input_file("show.do", show.into_bytes())
        .require_addons(addons.iter().copied())
        .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// Constant samples, single rows and no rows at all in the tests of variances.
#[test]
fn variance_tests_without_a_statistic_parity() {
    check(
        "variance_tests_without_a_statistic",
        &[
            "sdtest c5, by(g)",
            "sdtest half, by(g)",
            "sdtest half2, by(g)",
            "sdtest x, by(g)",
            "sdtest x, by(first)",
            "sdtest c5, by(early)",
            "sdtest m, by(g)",
            "sdtest x == c5",
            "sdtest c5 == x",
            "sdtest c5 == c7",
            "sdtest x == y in 1",
            "sdtest x == y if 0",
            "sdtest x == 0",
            "sdtest c5 == 0",
            "sdtest c5 == 2",
            "sdtest x == 2 in 1",
            "sdtest x == 2 if 0",
            "sdtest x == 2",
            "sdtest x == -1",
            "sdtesti 10 5 0 10 5 0",
            "sdtesti 10 5 1 10 5 0",
            "sdtesti 10 5 0 10 5 1",
            "sdtesti 10 . 1 10 . 2",
            "sdtesti 1 5 . 10 5 1",
            "sdtesti 1 5 . 1.5",
            "sdtesti 20 5 0 1.5",
            "sdtesti 20 5 2 0",
            "sdtesti 20 . 2 1.5",
            "sdtesti 20 5 1e200 1.5",
            "sdtesti 10 5 1e200 10 5 2e200",
            "sdtesti 10 5 0 10 5 1e-200",
            "sdtesti 1 5 0 10 5 1",
            "sdtesti 10 5 1 1e500",
            "sdtesti 10 5 1 1e200",
            "sdtest c5 == 1e200",
        ],
    );
}

/// Numbers, counts and options that `sdtest` and `sdtesti` refuse, and short forms of `level()`.
#[test]
fn variance_tests_refuse_wrong_input_parity() {
    check(
        "variance_tests_refuse_wrong_input",
        &[
            "sdtesti 20 notanumber 2 1.5",
            "sdtesti 20 nan 2 1.5",
            "sdtesti 20 5 inf 1.5",
            "sdtesti 20 5 2 a",
            "sdtesti 10 a 1 10 5 1",
            "sdtesti 10 5 1 10 5 a",
            "sdtesti 20 5 . 1.5",
            "sdtesti . 5 2 1.5",
            "sdtesti 20 5 2 .",
            "sdtesti 10 5 1 10 5 .",
            "sdtesti 20 5 -2 1.5",
            "sdtesti 20 5 2 -1",
            "sdtesti -4 5 2 1.5",
            "sdtesti 10 5 -2 10 5 1",
            "sdtesti 10 5 2 10 5 -1",
            "sdtesti 20.5 5 2 1.5",
            "sdtesti 10 5 1 10.5 5 1",
            "sdtesti 0 5 2 1.5",
            "sdtesti 1 5 2 1.5",
            "sdtesti 10 5 1 1 5 1",
            "sdtesti 20 5 2",
            "sdtesti 20 5 2 1.5 3",
            "sdtesti 20 5 2 1.5 3 4 5",
            "sdtesti 10 5 2 1.5, bogusoption",
            "sdtesti 10 5 2 10 5 1, bogusoption",
            "sdtesti 10 5 2 1.5, level(999)",
            "sdtesti 10 5 2 1.5, level(notanum)",
            "sdtesti 10 5 2 1.5, level",
            "sdtesti 10 5 2 1.5, LEVEL(90)",
            "sdtesti 10 5 2 1.5, level(95) level(90)",
            "sdtesti 10 5 2 1.5, l(90)",
            "sdtesti 10 5 2 10 5 1, le(90)",
            "sdtest x == 1, level(999)",
            "sdtest x == 1, level(notanum)",
            "sdtest x == 1, level",
            "sdtest x == 1, level()",
            "sdtest x == 1, lev(90)",
            "sdtest x == y, level(9)",
            "sdtest x, by(g) level(100)",
            "sdtest x, by(g) level(90)",
            "sdtest x, by(g) bogusoption",
            "sdtest x, by(g) by(g3)",
        ],
    );
}

/// Proportions of 0 and 1, hypotheses at the ends, single rows and no rows.
#[test]
fn proportion_tests_without_a_statistic_parity() {
    check(
        "proportion_tests_without_a_statistic",
        &[
            "prtest none, by(g)",
            "prtest all, by(g)",
            "prtest b if b == 1, by(g)",
            "prtest some, by(group)",
            "prtest some if g3 > 0, by(group)",
            "prtest b, by(g3)",
            "prtest b if g, by(g)",
            "prtest b if 0, by(g)",
            "prtest m, by(g)",
            "prtest b in 1/2, by(g)",
            "prtest b, by(first)",
            "prtest b in 7/9, by(last)",
            "prtest b, by(g)",
            "prtest none == none",
            "prtest all == none",
            "prtest b == b2 if b == 1 & b2 == 1",
            "prtest b == b2 in 1",
            "prtest none == .3",
            "prtest all = .3",
            "prtest b == .3 in 1",
            "prtest b == .3 if 0",
            "prtest b == 0",
            "prtest b == hal",
            "prtest b == al",
            "prtest b == all*",
            "prtest b == b?",
            "prtest b == *",
            "prtest b == _all",
            "prtest b == 1",
            "prtest all == 1",
            "prtest b == -1",
            "prtest b == .",
            "prtest b == .3, level()",
            "prtest b == .3, level(999)",
            "prtest b == .3, level(90) level(90)",
            "prtesti 10 0.2 0",
            "prtesti 10 1 1",
            "prtesti 10 0 .5",
            "prtesti 10 0 10 0",
            "prtesti 10 10 10 10, count",
            "prtesti 10 2 0, count",
            "prtesti 10 2 .5, cou",
            "prtesti 10 2 .5, count count",
            "prtesti 10 1 10 0",
            "prtesti 10 nan .5",
            "prtesti 1 0 .5",
            "prtesti 1 1 10 .5",
            "prtesti 2 .5 1 1",
            "prtesti 10.5 .2 .5",
            "prtesti 10 2.5 .5, count",
            "prtesti 10 .2 .5, LEVEL(90)",
        ],
    );
}

/// Tied values in `kwallis`, and its neighbors that were right before.
#[test]
fn rank_tests_without_a_statistic_parity() {
    check(
        "rank_tests_without_a_statistic",
        &[
            "kwallis c5, by(g3)",
            "kwallis half, by(g3)",
            "kwallis x, by(g3)",
            "ranksum c5, by(g)",
            "ranksum c5 in 1/2, by(g)",
            "signrank c5 = 5",
            "signrank x = y if 0",
            "signrank x = m",
            "median c5, by(g)",
            "ttest c5, by(g)",
            "ttest x == y in 1",
            "ttesti 10 5 0 10 4 0, unequal",
            "bitest none == .5",
            "bitest b == 1",
        ],
    );
}

/// The expression of `signtest` may compare, and the command has no options.
#[test]
fn signtest_with_comparisons_parity() {
    check(
        "signtest_with_comparisons",
        &[
            "signtest g3 = (g == 1)",
            "signtest g3 = g == 1",
            "signtest g3=(g==1)",
            "signtest g3 = (g >= 1)",
            "signtest g3 = (g != 1)",
            "signtest x = (y == 1)*2 if g == 0",
            "signtest x = (g == 1) in 2/8",
            "signtest x = s == \"ab\"",
            "signtest x = s",
            "signtest x = s if 0",
            "signtest s = 1 if 0",
            "signtest x = slon if 0",
            "signtest x = \"ab\" if 0",
            "signtest x = s + \"c\" if 0",
            "signtest x = string(x) if 0",
            "signtest x = (s == \"ab\") if 0",
            "signtest x = (s == 1) if 0",
            "signtest m = (s == 1)",
            "signtest x = 1 + \"a\" if 0",
            "signtest x = cond(1, 1, \"a\") if 0",
            "signtest x = c(os) if 0",
            "signtest x = nosuch if 0",
            "signtest x = y + runiform() if 0",
            "signtest x = _n",
            "signtest x = _n if 0",
            "signtest x = m",
            "signtest x = y if x == y",
            "signtest c5 = 5",
            "signtest x = -5",
            "signtest g3 == g",
            "signtest g3 == (g == 1)",
            "signtest x = == y",
            "signtest g3 = g, bogusoption",
            "signtest g3 = g, exact",
            "signtest g3 = g",
        ],
    );
}

/// `ttesti` reads its numbers as `sdtesti` does.
#[test]
fn ttesti_refuses_wrong_numbers_parity() {
    check(
        "ttesti_refuses_wrong_numbers",
        &[
            "ttesti 20 5 inf 1",
            "ttesti 20 nan 2 1",
            "ttesti 10 5 2 a",
            "ttesti 10 5 . 1",
            "ttesti 10 5 2 10 4 a",
            "ttesti 10 5 2 10 inf 1",
            "ttesti 10 5 2 10 4 .",
            "ttesti 10 5 2 1",
            "ttesti 10 5 2 10 4 1",
            "ttesti 1 5 . 4",
            "ttesti 1 5 1 4",
            "ttesti 10 5 1 1 5 0",
            "ttesti 10 5 1 1 5 0, unequal",
            "ttesti 1 5 . 10 4 1, welch",
            "ttesti 10 5 1 1 4 1",
            "ttesti 10 5 1e500 1",
            "ttesti 10 5 1e200 10 4 1",
            "ttesti 10 5 1e200 10 4 2e200, unequal",
            "ttesti 10 5 1e200 10 4 1, welch",
            "ttesti 10 . 2 1",
            "ttesti 0 5 2 1",
        ],
    );
}

/// `estpost prtest` stops where `prtest` does.
#[test]
fn estpost_prtest_without_a_statistic_parity() {
    check_with(
        &["estout"],
        "estpost_prtest_without_a_statistic",
        &[
            "estpost prtest none, by(g)",
            "estpost prtest all, by(g)",
            "estpost prtest b none, by(g)",
            "estpost prtest b m, by(g)",
            "estpost prtest m, by(g)",
            "estpost prtest b if 0, by(g)",
            "estpost prtest b, by(g3)",
            "estpost prtest b in 1/2, by(g)",
            "estpost prtest some, by(group)",
            "quietly estpost prtest b b2, by(g)",
            "estpost ttest nosuch, by(g)",
            "estpost summarize nosuch",
        ],
    );
}

/// `oneway` is built in: the command runs although a program has its name, and leaves nothing in `r()`
/// when it stops. A program named `robvar` runs instead of the command and keeps `r()`.
#[test]
fn programs_named_like_tests_parity() {
    let show = format!(
        "{HEAD}program show\n    trytest robvar x\n    trytest oneway x g, bogusoption\nend\n\
         program robvar\n    exit 7\nend\nprogram oneway\n    display \"mine\"\nend\n"
    );
    let name = "programs_named_like_tests";
    let case = DiffCase::new(name, "run show.do\nshow\nclear\n* @OBSERVE\n")
        .with_input_file("show.do", show.into_bytes())
        .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// The same for a private program of an ado-file. Black-box Stata 19.5 keeps `r()` here.
#[test]
fn private_program_named_like_a_test_keeps_results() {
    let dir = tempfile::tempdir().unwrap();
    let helper = "program callshelper\n    capture median\n    assert _rc == 7\nend\n\
                  program median\n    exit 7\nend\n";
    std::fs::write(dir.path().join("callshelper.ado"), helper).unwrap();
    let mut session = rustata_kernel::StataSession::new(dir.path());
    session.set_output_enabled(false);
    let script = "program stale, rclass\n    return scalar stale = 1\nend\nstale\ncallshelper\n\
                  assert r(stale) == 1\ncapture median\nassert _rc != 0 & missing(r(stale))\n";
    session.run_script(script).unwrap();
}

/// One variable is the whole dataset: `_all` and `*` are still no name of a second variable.
#[test]
fn proportion_test_against_all_variables_parity() {
    let script = r#"clear all
quietly set obs 14
generate b = mod(_n * 3, 5) > 2
foreach other in _all * b {
    capture prtest b == `other'
    display "`other' " _rc " " r(p)
}
clear
* @OBSERVE
"#;
    let name = "proportion_test_against_all_variables";
    let case = DiffCase::new(name, script).compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// The square of these numbers is too large for a number: no standard error, no statistic.
#[test]
fn paired_t_test_of_huge_numbers_parity() {
    let script = r#"clear all
quietly set obs 6
generate double a = cond(mod(_n, 2) == 0, 1e200, -1e200)
generate double b = _n
capture ttest a == b
display _rc " " r(t) " " r(p) " " r(p_l) " " r(p_u) " " r(se)
clear
* @OBSERVE
"#;
    let name = "paired_t_test_of_huge_numbers";
    let case = DiffCase::new(name, script).compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// A short name that only one variable has, in `by()` and on the right of `prtest`.
#[test]
fn short_names_of_groups_and_second_variables_parity() {
    check(
        "short_names_of_groups_and_second_variables",
        &[
            "kwallis x, by(gro)",
            "kwallis x if x > 2, by(gro)",
            "kwallis x, by(g)",
            "kwallis x, by(nosuch)",
            "kwallis x, by(ha)",
            "median x, by(gro)",
            "median x, by(gro) exact",
            "median x if x > 2, by(gro) medianties(split)",
            "median x, by(nosuch)",
            "median x, by(ha)",
            "prtest b, by(gro)",
            "prtest b if x > 1, by(gro)",
            "prtest b, by(nosuch)",
            "prtest b, by(ha)",
            "prtest b == som",
            "prtest b == som if x > 2",
            "prtest b == som in 1/9",
            "prtest b == ha",
            "novarabbrev prtest b == som",
            "novarabbrev prtest b, by(gro)",
            "novarabbrev median x, by(gro)",
            "novarabbrev kwallis x, by(gro)",
        ],
    );
}
