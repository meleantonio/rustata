//! Calls of programs in long loops: arguments that change their kind from pass to pass, programs that
//! are replaced and dropped on the way, and `replace` in one row.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Compares the data that `script` leaves.
fn check(case_id: &str, script: &str) {
    let case = DiffCase::new(case_id, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

/// `args` and `syntax` get every kind of line, and leave the same as in the first pass.
#[test]
fn calls_with_arguments_of_every_kind() {
    let script = r###"clear
set obs 12
generate x = _n / 2
generate y = x^2
generate byte g = 1 + (_n > 7)
generate str4 s = char(96 + _n)
program taker
    args post pass a b c
    local all `"`*'"'
    local first `"`3'"'
    macro shift 2
    post `post' (`pass') (`"`a'"') (`"`b'"') (`"`c'"') (`"`first'"') (`"`1'|`2'|`3'"') (`"`*'"') (strlen(`"`all'"')) (0) ("")
end
program chooser, rclass
    syntax [varlist(default=none)] [if] [in] [, Number(integer 3) Text(string) FLAG noLOG *]
    return local text `"`varlist'|`if'|`in'|`number'|`text'|`flag'|`log'|`options'"'
    if "`varlist'" != "" {
        marksample touse, novarlist
        quietly count if `touse'
        return scalar rows = r(N)
    }
    else return scalar rows = -1
end
tempname out
tempfile posted
postfile `out' int pass str40 (a b c first shifted star) int length double rows str100 parts using `posted'
local lines `"`"x"' `"x y in 1/3"' `"x if y > 2, number(7)"' `"1 2 3"' `""a b" c"' `""' `"x, text(q r) flag"' `"g if g == 2 in 5/l, nolog other(5)"' `"x, number(z)"' `"nosuch"' `"a, b c"' `"`"in "quotes""' x"' `"s if s > "c""' `"x in 20/30"' `", flag flag"' `"é  ñ	tab"' `"x-g, n(2) t(u v) more"' `"y in 2"' `"1 2 3 4 5 6 7 8 9 10 11 12"' `"x if"' `"'"' `"x, nolog log"'"'
local pass = 0
forvalues round = 1/2 {
    foreach line of local lines {
        local ++pass
        capture taker `out' `pass' `line'
        local code = _rc
        capture chooser `line'
        local code2 = _rc
        local rows = cond(_rc, -2, r(rows))
        local text
        if `code2' == 0 local text `"`r(text)'"'
        post `out' (`pass') ("chooser") ("`code'") ("`code2'") ("") ("") ("") (0) (`rows') (`"`text'"')
    }
}
postclose `out'
use `posted', clear
* @OBSERVE
"###;
    check("program_calls_with_arguments_of_every_kind", script);
}

/// The next call finds the program that has the name by then, and leaves the version of its caller
/// alone. The lines of `caller` and `step` stay the same all the time.
#[test]
fn programs_that_change_between_their_calls() {
    let script = r###"clear
tempname out
tempfile posted
postfile `out' int (pass step) str20 (who version) double (value code) using `posted'
program worker, rclass
    args n
    return scalar value = `n'
    return local who first `c(version)'
end
program caller, rclass
    args n
    worker `n'
    return add
    return scalar calls = `n'
end
program step
    args post i
    local from_worker = -1
    capture caller `i'
    local code = _rc
    local who
    local value .
    if `code' == 0 local who `r(who)'
    if `code' == 0 local value = r(value)
    post `post' (`i') (1) ("`who'") ("`c(version)'") (`value') (`code')
    capture quietly worker `i'
    post `post' (`i') (2) ("") ("`c(version)'") (`from_worker') (_rc)
end
forvalues i = 1/9 {
    step `out' `i'
}
program drop worker
program worker, rclass
    version 14
    args n
    return scalar value = 100 + `n'
    return local who second `c(version)'
end
forvalues i = 10/18 {
    step `out' `i'
}
program drop worker
forvalues i = 19/21 {
    step `out' `i'
}
program worker
    args n
    local n = `n' * 2
    c_local from_worker `n'
    error 10 + `n'
end
forvalues i = 22/30 {
    step `out' `i'
}
* From the sixth pass on there is no program of this name.
program inner_one
    args post n
    post `post' (`n') (3) ("old") ("") (.) (.)
end
program changes
    args post
    forvalues j = 1/9 {
        if `j' == 6 program drop inner_one
        capture inner_one `post' `j'
        post `post' (`j') (4) ("loop") ("") (.) (_rc)
    }
end
changes `out'
postclose `out'
use `posted', clear
* @OBSERVE
"###;
    check("program_calls_of_programs_that_change", script);
}

/// `replace` in one row, `tokenize`, `macro shift`, `args` with fewer texts than names, and a program
/// that calls itself.
#[test]
fn rows_and_positional_arguments() {
    let script = r###"clear
set obs 10
generate byte small = 1
generate str1 text = "a"
generate double number = .
generate int codes = 0
generate str60 words = ""
program down, rclass
    args n sum
    if `n' == 0 {
        return scalar sum = `sum'
        exit
    }
    down `=`n' - 1' `=`sum' + `n''
    return add
end
program shifter
    local seen
    while "`1'" != "" {
        local seen `seen'<`1'>
        macro shift
    }
    c_local seen `seen'
end
program turner
    local old text
    args b old
    args 1 b
    c_local turned `1'/`2'/`b'/`old'/`*'
end
forvalues i = 1/36 {
    local row = mod(`i', 10) + 1
    if `i' == 32 local row 11
    if `i' == 33 local row 0
    if `i' == 34 local row -2
    if `i' == 35 local row l
    if `i' == 36 local row
    capture replace small = `i' * 5 in `row'
    local code = _rc
    capture replace text = "`i'" + text in `row'
    local code = `code' + 1000 * _rc
    capture replace codes = `code' in `row'
    capture replace number = number[_n - 1] + `i' / 3 in 5
    local n : word count `code' `i' 3
    local w : word `=mod(`i', 4) + 1' of a "b c" d
    tokenize "w`i' x`w' y"
    if mod(`i', 3) == 0 tokenize z`i'
    shifter `1' `2' `3' `n'
    turner `w' `i'
    if `i' == 30 {
        drop text
        generate double text = 0
    }
    capture replace words = "`seen' `turned' `4'" in `=mod(`i', 10) + 1'
}
down 20 0
replace number = r(sum) in 1
* @OBSERVE
"###;
    check("program_calls_rows_and_positional_arguments", script);
}
