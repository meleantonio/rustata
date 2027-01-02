//! `byable(recall)` programs that sort, drop, add or load rows when `by` runs them: which rows
//! `mark` and `marksample` take for the later groups, which groups are still there, and the
//! temporary variable with the number of the group.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// The data of each case, and `note`, which keeps a line of text in the frame `notes`.
const PROGRAMS: &str = r#"
clear all
frame create notes str500 line
program note
    frame post notes (`"`0'"')
end
program fresh
    clear
    set obs 16
    generate g = ceil(_n / 4)
    generate x = _n
    sort g
end
"#;

const NOTES: &str = "
frame change notes
* @OBSERVE
";

fn run(case: &DiffCase) {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

/// Compares the notes that `script` takes.
fn check(case_id: &str, script: &str) {
    let script = format!("{PROGRAMS}{script}{NOTES}");
    run(&DiffCase::new(case_id, script).compare_dataset(true));
}

#[test]
fn marks_follow_the_rows_of_a_group() {
    let script = r#"
program change, byable(recall)
    args what at
    local group = _byindex()
    marksample touse, novarlist
    summarize x if `touse'
    local line "`group' marks `r(N)' `r(min)' `r(max)' n1 `=_byn1()' n2 `=_byn2()' last `=_bylastcall()'"
    if `group' == `at' {
        if "`what'" == "drop second" drop if g == 2
        if "`what'" == "drop third" drop if g == 3
        if "`what'" == "drop two" drop if g < 3
        if "`what'" == "drop odd" drop if g == 2 & mod(x, 2)
        if "`what'" == "drop marked" drop if `touse'
        if "`what'" == "drop by number" drop if `_byindex' == _byindex()
        if "`what'" == "drop first row" drop in 1
        if "`what'" == "drop last row" drop in l
        if "`what'" == "falling" gsort -x
        if "`what'" == "shuffle" {
            generate double u = mod(x * 5, 13)
            sort u
        }
        if "`what'" == "shuffle and drop" {
            generate double u = mod(x * 7, 17)
            sort u
            drop in 3/6
        }
        if "`what'" == "add" {
            set obs `=_N + 2'
            replace g = 2 if missing(g)
            replace x = 100 + _n if missing(x)
        }
        if "`what'" == "relabel" replace g = 5 - g
        if "`what'" == "expand" expand 2
        if "`what'" == "append" append using base
        if "`what'" == "sort again" sort g x
        if "`what'" == "preserve" {
            preserve
            drop if g > 1
        }
        if "`what'" == "keep x" keep x
        if "`what'" == "load" use base, clear
        if "`what'" == "collapse" collapse x, by(g)
        if "`what'" == "empty" drop _all
        if "`what'" == "drop g" drop g
        if "`what'" == "rename g" rename g h
        if "`what'" == "new g" {
            drop g
            generate str2 g = "ab"
        }
        if "`what'" == "own numbers" replace `_byindex' = 5 - `_byindex'
        if "`what'" == "numbers as doubles" {
            recast double `_byindex'
            replace `_byindex' = `_byindex' + .5 if x == 9
        }
        if "`what'" == "missing numbers" replace `_byindex' = .a if x > 13
    }
    marksample after, novarlist
    summarize x if `after'
    note `line' then `r(N)' `r(min)' `r(max)' of `=_N'
end
fresh
save base, replace
foreach what in "nothing" "drop second" "drop third" "drop two" "drop odd" "drop marked" "drop by number" "drop first row" "drop last row" "falling" "shuffle" "shuffle and drop" "add" "relabel" "expand" "append" "sort again" "preserve" "keep x" "load" "collapse" "empty" "drop g" "rename g" "new g" "own numbers" "numbers as doubles" "missing numbers" {
    forvalues at = 1/3 {
        fresh
        capture by g: change "`what'" `at'
        local rc = _rc
        capture summarize x
        note `what' `at': rc `rc' N `=_N' sum `r(sum)' sorted `: sortedby' k `c(k)'
    }
}
"#;
    check("by_programs_marks_follow_the_rows", script);
}

#[test]
fn the_temporary_variable_of_a_by_call() {
    let script = r#"
program inner
    note inner by `=_by()' index `=_byindex()' last `=_bylastcall()' name <`_byindex'>
    marksample touse, novarlist
    count if `touse'
    note inner marks `r(N)'
end
program peek, byable(recall)
    tempvar a
    tempname b
    note `_byindex' `a' `b' by `_byvars' <`_byrc0'>
    capture confirm variable `_byindex'
    note confirm `=_rc'
    if "`_byindex'" != "" {
        local type : type `_byindex'
        local format : format `_byindex'
        local label : variable label `_byindex'
        summarize `_byindex'
        note `type' `format' <`label'> `r(min)' `r(max)' `r(sum)'
    }
    unab all : _all
    note `all' sorted `: sortedby' k `c(k)' changed `c(changed)'
    inner
end
program once, byable(onecall)
    tempvar a
    note once <`_byindex'> `a' k `c(k)'
end
program lists, byable(recall)
    syntax [varlist] [if] [in]
    marksample touse
    count if `touse'
    note `varlist' marks `r(N)' n1 `=_byn1()' n2 `=_byn2()'
end
program outer, byable(recall)
    marksample touse, novarlist
    note outer `=_byindex()' `_byindex'
    by g: lists x
    count if `touse'
    note outer marks `r(N)'
end
program saves, byable(recall)
    if _byindex() == 1 save inside, replace
end
fresh
save base, replace
by g: peek
note after k `c(k)' changed `c(changed)' sorted `: sortedby'
peek
tempvar next
note `next'
by g: once
by g: lists
by g: lists x if x > 5
by g: lists _all
capture by g: lists in 3/7
note in `=_rc'
replace g = . in 1/2
sort g
by g: lists x if x > 5
fresh
by g: outer
by g: saves
describe using inside, varlist
note saved `r(k)' `r(varlist)'
clear
set obs 0
generate g = 1
capture by g: peek
note empty `=_rc' k `c(k)'
"#;
    check("by_programs_temporary_variable", script);
}

#[test]
fn marks_without_the_temporary_variable() {
    let script = r#"
program change, byable(recall, noheader)
    args what
    if "`what'" == "keep x g" keep x g
    if "`what'" == "drop it" drop `_byindex'
    if "`what'" == "rename it" rename `_byindex' number
    if "`what'" == "preserve, keep" {
        preserve
        keep x g
    }
    if "`what'" == "preserve, clear" {
        preserve
        clear
        set obs 5
    }
    if "`what'" == "preserve, drop all" {
        preserve
        drop _all
    }
    if "`what'" == "preserve, no rows" {
        preserve
        keep if x > 100
    }
    if "`what'" == "preserve, other rows" {
        preserve
        drop if g != _byindex()
    }
    if "`what'" == "some variables in a frame" {
        tempname f
        frame put x g, into(`f')
        frame change `f'
    }
    if "`what'" == "copy of the frame" {
        tempname f
        frame copy default `f'
        frame change `f'
        drop in 1
    }
    local line `=_byindex()'
    capture marksample a, novarlist
    local line `line' marksample `=_rc'
    capture count if `a'
    local line `line' `r(N)'
    capture marksample b, novarlist noby
    local line `line' noby `=_rc'
    tempvar c d
    capture mark `c'
    local line `line' mark `=_rc'
    capture mark `d' if absent == 1
    local line `line' bad `=_rc'
    note `line'
    frame change default
end
foreach what in "nothing" "keep x g" "drop it" "rename it" "preserve, keep" "preserve, clear" "preserve, drop all" "preserve, no rows" "preserve, other rows" "some variables in a frame" "copy of the frame" {
    foreach option in "" ", rc0" {
        fresh
        capture by g`option': change "`what'"
        note `what'`option': rc `=_rc' N `=_N' k `c(k)'
    }
}
program fails, byable(recall)
    note `=_byindex()' of `=_N'
    if _byindex() == 2 error 459
end
foreach option in "" ", rc0" {
    fresh
    capture by g`option': fails
    note fails`option': rc `=_rc' N `=_N' k `c(k)'
}
"#;
    check("by_programs_without_the_temporary_variable", script);
}

#[test]
fn headers_of_groups_that_moved() {
    let script = format!(
        r#"{PROGRAMS}
program show, byable(recall)
    args what
    if "`what'" == "falling" quietly gsort -x
    if "`what'" == "new values" quietly replace g = 10 * x
    display "program " _byindex() " of " _N
end
quietly fresh
foreach what in "falling" "new values" {{
    quietly fresh
    by g: show "`what'"
}}
"#
    );
    run(&DiffCase::new("by_programs_headers", script).compare_stdout(true));
}

#[test]
fn headers_show_values_as_list_does() {
    let script = r#"
clear all
program show, byable(recall)
    display "rows " _N
end
quietly set obs 6
quietly generate g = ceil(_n / 2)
quietly generate byte labelled = mod(_n, 3)
label define names 0 "none" 1 "one of them" 2 "a (third) word"
label values labelled names
quietly generate day = 21000 + g
format day %td
quietly generate half = g / 3
quietly generate double third = g / 3
quietly generate money = 1000000 * g / 7
format money %12.2fc
quietly generate str text = "text " + string(g) + " "
quietly replace text = "" in 1/2
quietly generate gap = cond(g == 1, ., cond(g == 2, .b, 3))
label variable gap "A label"
quietly generate long big = 1234567890 + g
quietly generate long name = g
quietly generate strL long_text = "x" * 90
quietly generate this_is_a_very_long_name_of_it = g
foreach by in "g" "labelled" "day" "half" "third" "money" "text" "gap" "big" "long_text" "g labelled" "text day half third money gap big labelled this_is_a_very_long_name_of_it" {
    bysort `by': show
}
foreach width in 40 63 80 100 {
    set linesize `width'
    by g, sort: show
    by g: count
}
quietly by g: show
by g (labelled), sort: show
by g, rc0: show
"#;
    run(&DiffCase::new("by_headers", script).compare_stdout(true));
}

#[test]
fn temporary_variables_in_other_frames() {
    let script = r#"
program copied
    tempvar t
    generate `t' = 1
    frame copy default other
end
program copy_and_change
    tempvar t
    generate `t' = 1
    frame copy default other
    frame change other
end
program inside
    frame other {
        tempvar t
        generate `t' = 1
    }
end
program temporary
    tempvar t
    generate `t' = 1
    tempname f
    frame copy default `f'
    frame change `f'
end
program renamed
    tempvar t
    generate `t' = 1
    frame rename default other
end
program callee
    inner_copy
    unab all : _all
    global lines "$lines | after the callee `all'"
end
program inner_copy
    tempvar t
    generate `t' = 1
    frame copy default other
    frame change other
end
program preserved
    tempvar t
    generate `t' = 1
    frame copy default other
    preserve
    drop x
end
foreach what in copied copy_and_change inside temporary renamed callee preserved {
    frames reset
    fresh
    if "`what'" == "inside" frame copy default other
    capture `what'
    local rc = _rc
    local frame `c(frame)'
    unab all : _all
    local line `what' `rc' in `frame': `all'
    frame dir
    foreach f in `r(frames)' {
        capture frame `f': unab all : _all
        local line `line' `f' `=_rc' `all'
    }
    global lines "$lines | `line'"
}
"#;
    // `frames reset` also drops the notes, so the lines are kept in a global.
    let end = r#"
frame create results strL line
frame results {
    set obs 1
    replace line = `"$lines"'
}
frame change results
* @OBSERVE
"#;
    let script = format!("{PROGRAMS}{script}{end}");
    run(&DiffCase::new("temporary_variables_in_frames", script).compare_dataset(true));
}

/// Black-box Stata 19.5: `by` goes on after r(2000) and r(2001), also without `rc0`, and stops at
/// r(1), also with it.
#[test]
fn groups_without_observations() {
    let script = r#"
program recall, byable(recall) rclass
    args code
    global seen "$seen `=_byindex()'"
    return scalar here = _byindex()
    if _byindex() == 2 error `code'
end
program once, byable(onecall) rclass
    args code
    global seen "$seen o"
    return scalar here = 9
    error `code'
end
program inside, byable(recall)
    args code
    global seen "$seen `=_byindex()'"
    if _byindex() == 2 error `code'
    global seen "$seen end"
end
program outside, byable(onecall)
    args code
    global seen "$seen ["
    by g: inside `code'
    global seen "$seen ]"
end
program sorts, byable(recall) sortpreserve
    args code
    global seen "$seen `=_byindex()'"
    gsort -x
    if _byindex() == 2 error `code'
end
program fits, byable(recall) eclass
    syntax [varlist] [if] [in]
    marksample touse
    global seen "$seen `=_byindex()'"
    regress `varlist' if `touse'
end
program drops, byable(recall)
    global seen "$seen `=_byindex()'"
    if _byindex() == 2 {
        drop if g > 1
        error 2000
    }
end
fresh
foreach code in 1 198 1999 2000 2001 2002 {
    foreach options in "" ", rc0" {
        foreach what in recall once outside sorts {
            global seen
            quietly count
            capture by g`options': `what' `code'
            note `what' `code'`options': `=_rc' seen $seen here `r(here)' sorted `: sortedby'
        }
    }
}
generate y = cond(g == 2, ., x^2)
replace y = . if g == 3 & x > 9
global seen
capture by g: fits y x
note fits `=_rc' seen $seen N `e(N)' in `e(cmd)'
count if e(sample)
note sample `r(N)'
foreach options in "" ", rc0" {
    fresh
    global seen
    capture by g`options': drops
    note drops`options' `=_rc' seen $seen N `=_N'
}
"#;
    check("by_programs_groups_without_observations", script);
}

/// The messages of such groups, which `quietly` and `capture` hide.
#[test]
fn messages_of_groups_without_observations() {
    let script = r#"
clear all
program stops, byable(recall)
    display "group " _byindex()
    if _byindex() == 2 error `1'
end
program once, byable(onecall)
    error `1'
end
program fits, byable(recall)
    syntax [varlist] [if] [in]
    marksample touse
    regress `varlist' if `touse'
end
quietly set obs 9
quietly generate g = ceil(_n / 3)
quietly generate x = _n
quietly generate y = cond(g == 2, ., x^2)
sort g
by g: stops 2000
by g: stops 2001
by g, rc0: stops 2000
by g, rc0: stops 2001
by g: once 2000
by g: once 2001
quietly replace y = .
by g: fits y x
by g, rc0: fits y x
by g: regress y x
by g, rc0: regress y x
quietly by g: stops 2000
capture by g: stops 2000
capture noisily by g: stops 2001
"#;
    run(&DiffCase::new("by_programs_messages_without_observations", script).compare_stdout(true));
}

/// Black-box Stata 19.5: what an `rclass` program has returned is in `r()` also when it ends with
/// an error; the results of the commands inside are not.
#[test]
fn results_of_programs_that_end_with_an_error() {
    let script = r#"
program returns, rclass
    return scalar before = 1
    return local text "some text"
    matrix A = (1, 2)
    return matrix A = A
    quietly summarize x
    return scalar mean = r(mean)
    error `1'
    return scalar after = 1
end
program plain
    quietly summarize x
    error `1'
end
program parses, rclass
    syntax anything
    return scalar before = 2
    error `anything'
end
program exits, rclass
    return scalar before = 3
    exit `1'
end
program nothing, rclass
    quietly summarize x
    error `1'
end
program outer, rclass
    return scalar outer = 5
    returns `1'
end
program captures, rclass
    return scalar outer = 5
    capture returns `1'
    return scalar code = _rc
    return scalar seen = r(before)
end
program strings, sclass
    sreturn local word "kept"
    error `1'
end
fresh
foreach what in returns plain parses exits nothing outer captures strings {
    foreach code in 2000 198 1 0 {
        sreturn clear
        quietly count
        capture `what' `code'
        local rc = _rc
        local columns
        capture local columns = colsof(r(A))
        note `what' `code': `rc' before <`r(before)'> text <`r(text)'> mean <`r(mean)'> N <`r(N)'> outer <`r(outer)'> code <`r(code)'> seen <`r(seen)'> after <`r(after)'> columns <`columns'> word <`s(word)'>
    }
}
foreach code in .4 .5 1.5 2000.9 -.5 -5 . .a 99999 100000 100001 3e9 "198 199" "198, x" "198 if 1" nosuch _pi {
    capture error `code'
    note error `code': `=_rc'
}
capture error
note error without a code `=_rc'
quietly count
capture returns
note without a code `=_rc' <`r(before)'> <`r(N)'>
quietly count
capture parses
note without an argument `=_rc' <`r(before)'> <`r(N)'>
"#;
    check("programs_that_end_with_an_error", script);
}

/// Black-box Stata 19.5: `sum()` and random numbers in the condition of `marksample` step with the
/// rows of the group only, also when these do not stand side by side.
#[test]
fn conditions_step_with_the_rows_of_the_group() {
    let script = r#"
program stepping, byable(recall)
    syntax [if]
    if _byindex() == 1 {
        generate double place = mod(x * 5, 17)
        sort place
    }
    marksample touse, novarlist
    summarize x if `touse'
    local line "`r(N)' `r(sum)'"
    tempvar again
    mark `again' `if' [fw = x]
    summarize x if `again'
    note `=_byindex()' `line' again `r(N)' `r(sum)'
end
foreach cond in "sum(1) <= 3" "sum(x) < 30" "runiform() < .5" "x > 3 & sum(1) > 2" "sum(1) <= 2 | _n < 5" "sum(g == 2) > 1" "_n > 6" "x[_n - 1] < x" "1" "0" "g == 2" {
    fresh
    sort g x
    set seed 12345
    note `cond'
    by g: stepping if `cond'
    note next `=runiform()'
}
"#;
    check("by_programs_conditions_that_step", script);
}

/// Black-box Stata 19.5: `mark` and `marksample` go by the variable that the local `_byindex`
/// names, which has to be a `long` or a `double`; `by` itself goes by its own.
#[test]
fn marks_by_numbers_of_the_program() {
    let script = r#"
program own, byable(recall)
    gettoken what 0 : 0
    if "`what'" == "empty" local _byindex
    else if "`what'" == "compress" compress `_byindex'
    else if "`what'" == "recast" recast double `_byindex'
    else if "`what'" == "tostring" tostring `_byindex', replace
    else if "`what'" == "drop" drop `_byindex'
    else if "`what'" == "rename" rename `_byindex' number
    else if "`what'" == "rename both" {
        rename `_byindex' number
        local _byindex number
    }
    else if "`what'" != "nothing" local _byindex `"`what'"'
    syntax [if]
    local line `=_byindex()'
    foreach noby in "" noby {
        capture marksample touse, novarlist `noby'
        local line `line' `=_rc'
        capture summarize x if `touse'
        if _rc == 0 local line `line' `r(N)' `r(sum)'
        capture drop `touse'
        tempvar other
        capture mark `other' `if', `noby'
        local line `line' mark `=_rc'
        capture summarize x if `other'
        if _rc == 0 local line `line' `r(N)' `r(sum)'
    }
    note `line'
end
program inner
    args _byindex
    capture marksample touse, novarlist
    local line `=_rc'
    count if `touse'
    note inner `line' `r(N)'
end
program outer, byable(recall)
    inner whole
    inner
    inner `_byindex'
end
foreach what in nothing empty whole exact single short tiny decimals missing text x g compress recast tostring drop rename "rename both" "whole exact" "whole + 0" " whole" who nosuch {
    fresh
    generate long whole = 1 + mod(_n, 4)
    generate double exact = 1 + mod(_n, 4)
    generate float single = 1 + mod(_n, 4)
    generate int short = 1 + mod(_n, 4)
    generate byte tiny = 1 + mod(_n, 4)
    generate double decimals = 1.7
    generate long missing = .
    generate str1 text = "1"
    note `what'
    capture by g: own "`what'" if x > 1
    note rc `=_rc'
}
fresh
generate long whole = 1 + mod(_n, 4)
by g: outer
"#;
    check("by_programs_numbers_of_the_program", script);
}

/// Black-box Stata 19.5: `syntax` leaves the variable that the local `_byindex` names out of its
/// lists after counting, also behind `c.` and time-series operators, and a required option with
/// nothing else in it is there. `string` does not look at terms with factor-variable operators.
#[test]
fn lists_without_the_numbers_of_the_groups() {
    let script = r#"
program take
    gettoken what 0 : 0, parse(";")
    gettoken semicolon 0 : 0, parse(";")
    gettoken _byindex 0 : 0, parse(";")
    gettoken semicolon 0 : 0, parse(";")
    if "`_byindex'" == "-" local _byindex
    capture syntax `what'
    note `what';`0': `=_rc' <`varlist'> v <`v'> w <`w'> n <`n'>
end
fresh
generate double y = _n^2
generate str5 s = "a"
generate strL s2 = "b"
generate long idx = g
tsset x
foreach i in - idx s {
    note _byindex `i'
    take varlist;`i';x idx
    take varlist;`i';idx
    take varlist;`i';idx idx
    take varlist;`i';x-idx
    take varlist;`i';id*
    take varlist(min=2);`i';x idx
    take varlist(max=1);`i';x idx
    take varlist(string);`i';s idx
    take varlist(numeric);`i';x s
    take varname;`i';idx
    take varname(string);`i';idx
    take varlist(ts);`i';L.idx F2.idx D2.x
    take varlist(ts);`i';L(0/2).idx x
    take varlist(ts string);`i';L.x s
    take varlist(fv);`i';x i.idx idx
    take varlist(fv);`i';x c.idx#c.x
    take varlist(fv);`i';c.(idx x)
    take varlist(fv);`i';o.idx 1.idx
    take varlist(fv numeric);`i';x c.s
    take varlist(fv numeric);`i';i.x s2
    take varlist(fv string);`i';c.idx s
    take varlist(fv string);`i';s i.x
    take varlist(fv string);`i';i.x y
    take varlist(fv string);`i';i.x##c.y s
    take varlist(fv string);`i';s x
    take varlist(fv ts);`i';cL.idx x
    take varlist(fv ts string);`i';iL.x s
    take newvarlist;`i';first second
    take newvarlist(fv);`i';x idx
    take newvarlist(fv);`i';c.idx i.idx x
    take newvarlist(fv max=1);`i';x idx
    take newvarlist(fv numeric);`i';x s2
    take newvarlist(fv string);`i';s i.x
    take [varlist];`i';
    take [varlist(fv)];`i';
    take [varlist(string)];`i';
    take , v(varname);`i';, v(idx)
    take , v(varname);`i';, v(x)
    take , v(varname string);`i';, v(idx)
    take , v(varname string);`i';, v(s)
    take , v(varname fv);`i';, v(i.idx)
    take , v(varname fv);`i';, v(c.idx)
    take , v(varname fv string);`i';, v(i.x)
    take , v(varname);`i';, v()
    take , v(varlist);`i';, v(idx)
    take , v(varlist);`i';, v(idx idx)
    take , v(varlist);`i';, v(x idx)
    take , v(varlist);`i';, v( )
    take , v(varlist);`i';, v(())
    take , v(varlist fv);`i';, v(())
    take , v(varlist fv);`i';, v((idx))
    take , v(varlist min=2);`i';, v(x idx)
    take , v(varlist max=1);`i';, v(x idx)
    take , v(varlist fv string);`i';, v(c.idx s)
    take , v(varlist fv numeric);`i';, v(x s2)
    take , [v(varname)];`i';, v(idx)
    take , [v(varlist)];`i';, v(idx)
    take , v(varlist) [w(varname)];`i';, v(idx) w(idx)
    take , v(varlist) [n];`i';, v(idx) n
    take , v(varname) v(varname);`i';, v(x) v(idx)
    take [varlist], v(varname);`i';, v(idx)
    take , v(string);`i';, v()
    take , v(string);`i';, v(" ")
}
"#;
    check("lists_without_the_numbers_of_the_groups", script);
}

/// Black-box Stata 19.5: `syntax` leaves the variable that the local `_sortindex` names, which has
/// the old places of the rows in a program with `sortpreserve`, out of its lists like the one of
/// `by`. Other commands list it.
#[test]
fn lists_without_the_old_places_of_the_rows() {
    let mut script = r#"
program inside
    syntax [varlist]
    unab all : _all
    note inside <`varlist'> all <`all'>
end
program lists, byable(recall) sortpreserve
    syntax [varlist] [, v(varlist) f(varlist fv)]
    unab all : _all
    note <`varlist'> v <`v'> f <`f'> all <`all'>
    foreach wanted in _all * x-`_sortindex' "x `_sortindex'" `_sortindex' "`_sortindex' x" {
        foreach kind in varlist varlist(fv) varlist(min=2) varlist(max=1) "varlist(ts fv)" {
            local 0 `wanted'
            capture syntax `kind'
            note `kind' `wanted': `=_rc' <`varlist'>
        }
        foreach kind in "v(varlist)" "[v(varlist)]" "v(varlist fv)" {
            local 0 , v(`wanted')
            local v
            capture syntax , `kind'
            note `kind' `wanted': `=_rc' <`v'>
        }
    }
    inside
    local 0
    local _sortindex
    syntax [varlist]
    note without a name <`varlist'>
    local _sortindex x
    syntax [varlist]
    note x <`varlist'>
end
program names_it
    local _sortindex x
    syntax [varlist]
    note names_it <`varlist'>
end
fresh
lists
lists x, v(_all) f(_all)
names_it
bysort g: lists
program take
    gettoken what 0 : 0, parse(";")
    gettoken semicolon 0 : 0, parse(";")
    gettoken _byindex 0 : 0, parse(";")
    gettoken semicolon 0 : 0, parse(";")
    if "`_byindex'" == "-" local _byindex
    local _sortindex s
    capture syntax `what'
    note `what';`0': `=_rc' <`varlist'>
end
clear
set obs 4
foreach name in t x y b s w {
    generate `name' = _n
}
tsset t
"#
    .to_string();
    let lists = [
        "x s y",
        "x s b y",
        "x b s y",
        "s",
        "b s",
        "i.x s y b w",
        "i.x b y s w",
        "s i.x y",
        "i.b s y",
        "c.s x",
        "c.s i.x y",
        "i.x c.s y",
        "L.s i.x y",
        "i.x L.s y s w",
        "i.x#i.s y",
        "s#x y",
        "x-w",
    ];
    for kind in ["varlist", "varlist(fv)", "varlist(ts fv)", "varlist(min=2)"] {
        for numbers in ["-", "b"] {
            for list in lists {
                script += &format!("take {kind};{numbers};{list}\n");
            }
        }
    }
    check("lists_without_the_old_places_of_the_rows", &script);
}

/// Black-box Stata 19.5: the end of a program drops the names of its `tempvar`s from all data
/// frames, and with three of them also what starts with such a name, if it or a program that it
/// called made a variable with two underscores in front. The variable of `by` is one of them.
#[test]
fn temporary_names_of_other_frames() {
    let script = r#"
program next_names
    tempvar a b c
    c_local a `a'
    c_local b `b'
    c_local c `c'
end
program nothing
    tempvar a
end
program name_of_a_scalar
    tempname a
    scalar `a' = 7
end
program name_of_a_matrix
    tempname a
    matrix `a' = (1, 2)
end
program made_here
    tempvar a
    generate `a' = 1
end
program made_and_dropped
    tempvar a
    generate `a' = 1
    drop `a'
end
program made_there
    tempvar a b c
    frame other: generate `c' = 1
end
program an_own_variable
    tempvar a
    generate first = 1
end
program an_underscored_variable
    tempvar a
    generate __first = 1
end
program renamed
    tempvar a
    rename x `a'
end
program renamed_underscored
    tempvar a
    rename x __first
end
program three_names
    tempvar a b c
end
program three_names_one_made
    tempvar a b c
    generate `b' = 1
end
program three_names_longer_one
    tempvar a b c
    generate `a'1 = 1
end
program three_names_longer_there
    tempvar a b c
    frame other: generate `a'2 = 1
end
program two_names_longer_there
    tempvar a b
    frame other: generate `a'2 = 1
end
program made_by_a_callee
    made_here
    tempvar a b c
end
program made_before_a_callee
    tempvar a
    generate `a' = 1
    nothing
end
program callee_makes_nothing
    nothing
    tempvar a
end
program restored
    tempvar a
    preserve
    generate `a' = 1
    restore
end
program only_restored
    tempvar a
    preserve
    restore
end
program saved_and_loaded
    tempvar a
    generate `a' = 1
    save with_temporary, replace
    use with_temporary, clear
end
program loaded
    tempvar a
    use with_temporary, clear
end
program in_a_frame_that_goes
    tempvar a
    frame create short
    frame short {
        set obs 2
        generate `a' = 1
    }
    frame drop short
end
program copied
    tempvar a b c
    generate `a'1 = 1
    frame copy default copy
end
program copied_two
    tempvar a b
    generate `a'1 = 1
    frame copy default copy
end
program changed
    tempvar a
    frame change other
end
program grouped, byable(recall)
    args what
    if "`what'" == "copy" & _byindex() == 2 frame copy default copy
    if "`what'" == "change" & _byindex() == 2 {
        frame copy default copy
        frame change copy
    }
end
program by_copy
    by g: grouped copy
end
program by_change
    by g: grouped change
end
program by_and_two
    tempvar a b
    by g: grouped
    generate `a'1 = 1
end
program by_and_one
    tempvar a
    by g: grouped
    generate `a'1 = 1
end
program by_twice_and_one
    by g: grouped
    by g: grouped
    tempvar a
    generate `a'1 = 1
end
foreach what in nothing name_of_a_scalar name_of_a_matrix made_here made_and_dropped made_there an_own_variable an_underscored_variable renamed renamed_underscored three_names three_names_one_made three_names_longer_one three_names_longer_there two_names_longer_there made_by_a_callee made_before_a_callee callee_makes_nothing restored only_restored saved_and_loaded loaded in_a_frame_that_goes copied copied_two changed by_copy by_change by_and_two by_and_one by_twice_and_one {
    frames reset
    fresh
    keep if g < 3
    next_names
    frame create other
    frame other {
        set obs 2
        generate y = _n
        if "`what'" != "made_there" generate `c' = 5
        generate `a' = 5
        generate `b' = 5
        generate `a'1 = 5
    }
    capture `what'
    local line `what' `=_rc' in `c(frame)'
    foreach f in default other copy {
        capture frame `f': describe, varlist
        if _rc == 0 {
            local names `r(varlist)'
            foreach k in a b c {
                local names : subinstr local names "``k''" "<`k'>", all
            }
            local line `line' `f' [`names']
        }
    }
    global lines "$lines | `line'"
}
"#;
    let end = r#"
frame create results strL line
frame results {
    set obs 1
    replace line = `"$lines"'
}
frame change results
* @OBSERVE
"#;
    let script = format!("{PROGRAMS}{script}{end}");
    let case = DiffCase::new("temporary_names_of_other_frames", script);
    run(&case.compare_dataset(true));
}

#[test]
fn headers_cut_long_texts() {
    let script = r#"
clear all
program show, byable(recall)
    display "rows " _N
end
quietly set obs 1
quietly generate g = 1
foreach n in 37 38 39 40 41 80 90 244 {
    quietly generate str s`n' = "x" * (`n' - 3) + "end"
    quietly generate strL l`n' = "y" * (`n' - 3) + "end"
    quietly generate str e`n' = ustrunescape("\u00e9") * (`n' - 1) + "z"
    quietly generate str w`n' = ustrunescape("\u4e2d") * (`n' - 1) + "z"
}
foreach n in 18 19 20 21 {
    quietly generate str w`n' = ustrunescape("\u4e2d") * `n'
    quietly generate str a`n' = ustrunescape("\u4e2d") * `n' + "z"
    quietly generate str b`n' = "z" + ustrunescape("\u4e2d") * `n'
}
quietly generate str marks = ("e" + ustrunescape("\u0301")) * 30
quietly generate str icons = ustrunescape("\U0001F600") * 25
quietly generate str spaces = "  two  " + " " * 40 + "end "
quietly generate str tab = "a" + char(9) + "b"
quietly generate str quotes = `"a "quoted" text"'
quietly generate str braces = "{bf:bold} {c |} text"
quietly generate str dollar = "a" + char(36) + "b" + char(96) + "c"
quietly generate str latin = "caf" + char(233) + " au lait"
foreach n in 40 41 79 80 81 200 {
    quietly generate byte v`n' = 1
    local long = "x" * (`n' - 3) + "end"
    label define v`n' 1 "`long'"
    label values v`n' v`n'
}
quietly generate byte accents = 1
local long = ustrunescape("\u00e9") * 50
label define accents 1 "`long'"
label values accents accents
quietly generate byte wide = 1
local long = ustrunescape("\u4e2d") * 50
label define wide 1 "`long'"
label values wide wide
quietly generate byte smcl = 1
label define smcl 1 "{bf:bold} text"
label values smcl smcl
quietly generate byte spaced = 1
label define spaced 1 "  a  b  "
label values spaced spaced
quietly generate byte empty = 1
label define empty 1 " "
label values empty empty
unab all : _all
foreach by of local all {
    by `by', sort: show
}
by s41 w41 v81 e41, sort: show
by w20 v41 g, sort: show
"#;
    run(&DiffCase::new("by_headers_cut_long_texts", script).compare_stdout(true));
}

/// Black-box Stata 19.5: `marksample` names its variable before it looks at the qualifiers, so after
/// an error the local no longer names the marks from before. Only an unknown variable in the list
/// comes after the variable is there.
#[test]
fn a_failing_marksample_names_a_new_variable() {
    let script = r#"
program state
    args what old new
    local code = _rc
    capture confirm variable `new'
    note `what' `code' same `="`old'" == "`new'"' there `=_rc == 0' k `=c(k)'
end
program fails
    syntax [varlist] [if] [in]
    marksample t, novarlist
    local old `t'
    capture marksample t, nosuch
    state option `old' `t'
    capture marksample t other
    state "two names" `old' `t'
    capture marksample
    state "no name" `old' `t'
    local if "if nosuch > 1"
    capture marksample t, novarlist
    state "unknown name" `old' `t'
    local old `t'
    local if if x > "a"
    capture marksample t, novarlist
    state types `old' `t'
    local old `t'
    local if
    local in in 3/99
    capture marksample t, novarlist
    state range `old' `t'
    local old `t'
    local in
    local weight fweight
    local exp = x / 2
    capture marksample t, novarlist
    state weight `old' `t'
    local old `t'
    local weight
    local exp
    local varlist nosuch
    capture marksample t
    state list `old' `t'
    summarize `t'
    note marks `r(sum)'
    tempvar next
    note next `next'
end
program numbers, byable(recall)
    marksample t, novarlist
    local old `t'
    local _byindex nosuch
    capture marksample t, novarlist
    state "unknown numbers" `old' `t'
    local old `t'
    local _byindex g
    capture marksample t, novarlist
    state "numbers in float" `old' `t'
    capture summarize x if `t'
    note marks `=_rc'
end
fresh
fails
fails x if x > 3
by g: numbers
"#;
    check("a_failing_marksample_names_a_new_variable", script);
}

/// Black-box Stata 19.5: the variable of `sortpreserve`, the names that `rename` needs for a moment
/// and a weight with random numbers are not made by the program. A program that made nothing leaves
/// older variables with the names of its `tempvar`s alone.
#[test]
fn columns_that_commands_make_for_themselves() {
    let script = r#"
program first_names
    tempvar t0 t1 t2 t3 t4 t5
    forvalues i = 0/5 {
        global n`i' "`t`i''"
    }
end
first_names
program two_frames
    frame change default
    capture frame drop other
    clear
    set obs 8
    generate x = _n
    generate y = 2 * x + mod(_n, 3)
    generate g = mod(_n, 2)
    sort x
    frame create other
    frame other {
        set obs 2
        generate keep = 1
        forvalues i = 0/5 {
            generate ${n`i'} = `i'
        }
    }
end
program nothing, sortpreserve
    local z = 1
end
program only_a_name, sortpreserve
    tempvar a
end
program makes_one, sortpreserve
    tempvar a
    generate `a' = 1
end
program copies, sortpreserve
    frame copy default other, replace
end
program makes_one_and_copies, sortpreserve
    tempvar a
    generate `a' = 1
    frame copy default other, replace
end
program makes_another, sortpreserve
    generate __z = 1
    drop __z
end
program many_names, sortpreserve
    tempname a b c
end
program calls_nothing
    tempvar u
    nothing
end
program calls_makes_one
    tempvar u
    makes_one
end
program makes_and_calls
    tempvar u v
    nothing
    generate `v' = 1
end
program renames
    tempvar u
    rename (x y) (x1 y1)
end
program renames_all
    tempvar u
    rename *, upper
end
program renames_to_a_name
    tempvar u
    rename x `u'
end
program weighs
    tempvar u
    set seed 11
    quietly regress y x [aw = runiform() + 1]
    quietly summarize y [aw = runiform() + 1]
    tempvar next
    note next `next'
end
foreach p in nothing only_a_name makes_one copies makes_one_and_copies makes_another many_names calls_nothing calls_makes_one makes_and_calls renames renames_all renames_to_a_name weighs {
    two_frames
    capture `p'
    local code = _rc
    frame other: unab there : _all
    unab here : _all
    note `p' `code' other `there' here `here'
}
"#;
    check("columns_that_commands_make_for_themselves", script);
}

/// Black-box Stata 19.5: an argument without anything, also in quotes, is no list. Blanks in quotes
/// are one: of every variable, or without a name or number.
#[test]
fn empty_lists_in_options() {
    let kinds = [
        "varlist",
        "varname",
        "varlist numeric",
        "varlist string",
        "varlist fv",
        "varlist ts fv",
        "varlist min=2",
        "varlist max=1",
        "varname ts",
        "numlist",
        "numlist min=2",
        "name",
        "namelist",
        "namelist min=2",
        "namelist max=1",
        "string",
        "string asis",
    ];
    let arguments = [
        "",
        " ",
        r#""""#,
        r#"" ""#,
        r#""   ""#,
        "`\"\"'",
        r#""" """#,
        r#""x""#,
        r#""x" "y""#,
        r#""x   y""#,
        "x   y",
        r#"" 1  2 ""#,
    ];
    let mut script = "
generate y = _n
generate s = string(g)
"
    .to_string();
    for (number, kind) in kinds.iter().enumerate() {
        script += &format!(
            "program needs{number}
    syntax, V({kind})
    global got `\"`v'\"'
end
program takes{number}
    syntax [, V({kind})]
    global got `\"`v'\"'
end
"
        );
        for argument in arguments {
            for program in ["needs", "takes"] {
                script += &format!(
                    "global got none
capture {program}{number}, v({argument})
local code = _rc
frame post notes (`\"{program} {kind} `code' [\"' + `\"$got\"' + \"]\")
"
                );
            }
        }
    }
    check("empty_lists_in_options", &format!("fresh\n{script}"));
}

/// Black-box Stata 19.5: a lag of data without `tsset` is an error also if no observation is marked,
/// and `marksample` has made its variable by then.
#[test]
fn marks_with_lags_without_tsset() {
    let script = r#"
program lags
    args condition list
    local varlist `"`list'"'
    local if `"`condition'"'
    capture marksample t, strok
    local code = _rc
    capture confirm variable `t'
    local there = _rc == 0
    local sum
    if `there' {
        quietly count if `t' == 1
        local sum = r(N)
    }
    note marksample `condition' `list' `code' `there' `sum'
    tempvar u
    capture mark `u' `condition'
    capture markout `u' `list', strok
    local code = _rc
    quietly count if `u' == 1
    note markout `code' `r(N)'
end
program lists
    foreach condition in "" "if x > 20" "if x > 2" {
        foreach list in "L.x" "x L.x" "L.s" "L.nosuch" "i.x" "x#L.g" "L2.g F.x" "iL.x" {
            lags `"`condition'"' `"`list'"'
        }
    }
end
fresh
generate s = "a"
lists
generate t = _n
tsset t
lists
drop if 1
lists
fresh
generate s = "a"
drop if 1
lists
"#;
    check("marks_with_lags_without_tsset", script);
}
