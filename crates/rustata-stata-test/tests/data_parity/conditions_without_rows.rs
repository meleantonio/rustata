//! Conditions on data without observations: Stata checks their names and types all the same.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Return codes of commands with unknown names and with text in `if`, with three observations, with
/// none, and without variables.
#[test]
fn conditions_are_checked_without_observations() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program try
quietly count if 1
capture `0'
file write o `"`0': `=_rc'"' _n
end
program round
file write o "`0'" _n
try count if nosuch == 1
try count if x == 1
try count if __000009 == 2
try count in 1
try count if nosuch == 1 in 1/2
try count if x == 1 in 1/2
try count if s == "a"
try count if s == 1
try count if s
try count if x == "a"
try count if x & s
try count if (x == 1) + (nosuch == 1)
try count if x == 1 | nosuch == 1
try count if x == 1 & nosuch == 1
try count if nosuch[1] == 1
try count if x[nosuch] == 1
try count if L.x == 1
try count if L.nosuch == 1
try count if sum(x) > 1
try count if sum(nosuch) > 1
try count if runiform() > .5
try count if e(sample)
try count if e(sample) & nosuch == 1
try count if inlist(s, "a", "b")
try count if inlist(s, 1, 2)
try count if missing(x, s)
try count if missing(nosuch)
try count if regexm(s, "a")
try count if regexm(x, "a")
try count if strlen(x) > 1
try count if 1/0
try count if .
try count if mynumber == 7
try count if nomatrix[1, 1] == 7
try count if x == "label":lab
try count if 2 > "a"
try count if "a" == "a"
try count if "a"
try count if xl == 1
try count if x1 == 1
try summarize x if nosuch == 1
try summarize x if x == "a"
try generate a1 = 1 if nosuch == 1
capture drop a1
try generate a1 = nosuch if nosuch2
try generate a1 = "a" if s == 1
capture drop a1
try replace x = 1 if nosuch == 1
try replace x = 1 if s == 1
try replace s = "a" if nosuch == 1
try replace s = 1 if s == 1
try drop if nosuch == 1
try drop if s == 1
try keep if nosuch == 1
try keep if s == 1
try list x if nosuch == 1
try list x if s == 1
try egen a2 = mean(x) if nosuch == 1
capture drop a2
try egen a2 = mean(nosuch)
try egen a2 = mean(x) if s == 1
capture drop a2
try egen a2 = group(nosuch)
try tabulate x if nosuch == 1
try tabulate x if s == 1
try regress x xlong if nosuch == 1
try regress x nosuch
try regress x xlong if s == 1
try regress x xlong
try logit x xlong if nosuch == 1
try correlate x xlong if nosuch == 1
try correlate x nosuch
try mean x if nosuch == 1
try tabstat x if nosuch == 1
try tabstat nosuch
try preserve
try collapse x if nosuch == 1
try collapse nosuch
try collapse x if x == 1
capture restore
try by g: count if nosuch == 1
try by g: count if g == 1
try by g, sort: count if nosuch == 1
try by g, sort: generate a3 = 1 if nosuch == 1
capture drop a3
try by g: summarize x if nosuch == 1
try assert x == 1 if nosuch == 1
try assert x == 1 if s == 1
try sort x
try levelsof x if nosuch == 1
try recode x (1 = 2) if nosuch == 1, generate(a4)
capture drop a4
try tab1 x if nosuch == 1
try histogram x if nosuch == 1, nodraw
try contract x if nosuch == 1
try outfile x using none.txt if nosuch == 1, replace
try export delimited x using none.csv if nosuch == 1, replace
try inspect x if nosuch == 1
try codebook x if nosuch == 1
try duplicates report x if nosuch == 1
try egen a5 = rowtotal(x xlong) if nosuch == 1
capture drop a5
try xtile a6 = x if nosuch == 1
capture drop a6
try mark a7 if nosuch == 1
capture drop a7
try ttest x == 1 if nosuch == 1
try sample 10 if nosuch == 1
try expand 2 if nosuch == 1
try tabulate x s if nosuch == 1
try pwcorr x xlong if nosuch == 1
try centile x if nosuch == 1
end
program data
clear
set obs 3
generate x = _n
generate xlong = _n
generate str2 s = "a"
generate g = 1
sort g
label define lab 1 "label", replace
scalar mynumber = 7
end
data
round three rows
data
drop if 1
round no rows
data
quietly keep if x > 5
set seed 5
local before `c(rngstate)'
quietly count if runiform() > .5
file write o "state `=("`before'" == "`c(rngstate)'")'" _n
clear
round no variables
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    let case_id = "conditions_are_checked_without_observations";
    let case = DiffCase::new(case_id, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{case_id}: {err}"));
}

/// Black-box Stata 19.5: `by` has no group then, and built-in commands are not even read.
#[test]
fn by_runs_nothing_without_observations() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program showme, byable(recall)
file write o "ran" _n
end
program onecall, byable(onecall)
file write o "ran once" _n
end
program try
capture noisily `0'
local rc = _rc
capture unab names : _all
file write o `"`0': `rc' [`names'] r(N) `r(N)'"' _n
end
foreach how in "set obs 0" "set obs 3" {
foreach c in "generate a3 = 1" "generate a3 = 1 if nosuch == 1" "generate a3 = nosuch" "generate a3 = 1 if s == 1" "generate x = 1" "replace x = nosuch" "replace nosuch = 1" "drop if nosuch" "count if nosuch == 1" "count" "summarize x" "summarize nosuch" "regress x y" "egen m = mean(nosuch)" "egen m = mean(x)" "nosuchcommand" "showme" "onecall" "list nosuch" "generate" "generate a3 = 1 +" "tabulate nosuch" "display 1" "set obs 5" "gsort x" "assert nosuch == 1" "assert 0" "keep in 1" "sort x" "merge" "drop x" "drop x in 1" "describe" "egen m = nofcn(x)" "list x" "mean x" "correlate x y" {
foreach p in "by g:" "by nosuch:" "bysort g:" {
clear
quietly set obs 3
generate g = _n
generate x = _n
generate y = 1
generate s = "a"
sort g
if "`how'" == "set obs 0" quietly drop if 1
quietly return list
if "`how'" == "set obs 0" try `p' `c'
if "`how'" != "set obs 0" & "`p'" == "by g:" try `p' `c'
}
}
}
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    let case_id = "by_runs_nothing_without_observations";
    let case = DiffCase::new(case_id, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{case_id}: {err}"));
}

/// Black-box Stata 19.5: `egen` is a program that runs all the same; most functions make no variable in groups.
#[test]
fn egen_reads_its_argument_without_observations() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program try
capture noisily `0'
local rc = _rc
capture unab names : _all
file write o `"`0': `rc' [`names']"' _n
end
foreach p in "" "by g: " {
foreach c in "mean(x)" "mean(nosuch)" "mean(x) if nosuch == 1" "mean(x) if s == 1" "mean(s)" "mean(x + )" "total(x)" "total(nosuch)" "sum(nosuch)" "max(x)" "max(nosuch)" "min(x)" "count(x)" "count(nosuch)" "sd(x)" "sd(nosuch)" "median(x)" "median(nosuch)" "pctile(x), p(10)" "pctile(nosuch)" "mode(x)" "mode(nosuch)" "rank(x)" "rank(nosuch)" "std(x)" "std(nosuch)" "group(x)" "seq()" "seq() if nosuch == 1" "rowtotal(x y)" "rowmean(x y)" "rowmax(x y)" "rownonmiss(x y)" "rowmiss(x y)" "anymatch(x), values(1)" "anyvalue(x), values(1)" "concat(x y)" "cut(x), at(1 2)" "fill(1 2)" "mean(x), by(g)" "mean(nosuch), by(g)" "mean(x), by(nosuch)" "total(x), by(g)" "nofcn(x)" {
clear
quietly set obs 3
generate g = _n
generate x = _n
generate y = 1
generate s = "a"
sort g
quietly drop if 1
if strpos("`c'", "by(") == 0 | "`p'" == "" try `p'egen m = `c'
}
}
local p
foreach c in "group(nosuch)" "rowtotal(x nosuch)" "rowmiss(nosuch)" "anymatch(nosuch), values(1)" "concat(x nosuch)" "cut(nosuch), at(1 2)" {
clear
quietly set obs 3
generate g = _n
generate x = _n
generate y = 1
generate s = "a"
sort g
quietly drop if 1
if strpos("`c'", "by(") == 0 | "`p'" == "" try `p'egen m = `c'
}
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    let case_id = "egen_reads_its_argument_without_observations";
    let case = DiffCase::new(case_id, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{case_id}: {err}"));
}

/// Black-box Stata 19.5: `use` checks the condition also if the file has no observations.
#[test]
fn use_checks_its_condition_without_observations() {
    let script = r#"
clear all
set obs 0
generate x = .
generate str5 s = ""
save none.dta, replace
clear
set obs 4
generate x = _n
generate str5 s = "a"
save four.dta, replace
file open o using out.txt, write text replace
program try
clear
quietly set obs 2
generate old = 1
capture `0'
file write o `"`0': `=_rc' `=c(k)' `=_N' `c(filename)' `c(changed)'"' _n
end
foreach f in none four {
try use `f'.dta if nosuch == 1, clear
try use `f'.dta if nosuch == 1
try use `f'.dta if s, clear
try use `f'.dta if x == 1, clear
try use `f'.dta if x == "a", clear
try use `f'.dta if x ==, clear
try use s using `f'.dta if x == 1, clear
try use s using `f'.dta if s == "a", clear
try use s using `f'.dta if nosuch == 1, clear
try use `f'.dta if old == 1, clear
try use `f'.dta in 1, clear
try use `f'.dta if nosuch[1] == 1, clear
try use `f'.dta if x[1] == 1, clear
}
foreach command in "replace x = 1" `"replace s = "b""' `"replace x = regexm(s, "a")"' "generate z = 1" "count" {
foreach condition in "nosuch[1] == 1" "x == 1 & nosuch[2]" "x[nosuch] == 1" `"x[1] == "a""' "x[s] == 1" "x[1] == 1" `"regexm(nosuch, "a")"' "sum(x[2]) > x" {
clear
quietly set obs 1
generate x = 1
generate str1 s = "a"
quietly drop in 1
capture `command' if `condition'
file write o `"`command' if `condition': `=_rc' `=_N' `=c(k)'"' _n
}
}
file close o
clear
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    let case = DiffCase::new("use_checks_its_condition_without_observations", script)
        .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default()).unwrap();
}

/// Black-box Stata 19.5: `drop _all` empties data that have observations and no variables, too.
#[test]
fn drop_all_without_variables() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program try
clear
quietly set obs 9
if `2' generate x = _n
label data "a label"
char _dta[a] b
label define lab 1 "one"
capture `1'
local code = _rc
local label : data label
local char : char _dta[a]
capture label list lab
file write o `"`1' `2': `code' `=_N' `=c(k)' [`label'] [`char'] `c(changed)' `=_rc'"' _n
end
foreach k in 0 1 {
foreach c in "drop _all" "drop *" "drop x*" "drop _all *" "drop x" "drop _all x" "drop (_all)" "drop if 1" "drop in 1/3" "keep _all" "frame default: drop _all" {
try "`c'" `k'
}
}
file close o
clear
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    let case = DiffCase::new("drop_all_without_variables", script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default()).unwrap();
}

/// Black-box Stata 19.5: `generate` with random numbers or `regexm()` in the value and in the
/// condition, and `marksample` with `in`.
#[test]
fn random_numbers_on_both_sides_without_observations() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program marks
local varlist x
local in `0'
capture noisily marksample t
local rc = _rc
capture confirm variable `t'
global there = _rc
exit `rc'
end
foreach n in 0 5 {
clear
quietly set obs 5
generate x = _n
generate str4 s = "a"
if `n' == 0 quietly drop in 1/5
foreach line in "generate z = runiform() if runiform() > s" "generate z = s * runiform() if runiform() > nosuch" `"generate z = regexm(s, "a") if regexm(nosuch, "a")"' "generate z = runiform() if x < runiform()" "generate z = runiform() if runiform() < nosuch[1]" "generate double z = sum(x) + runiform() if sum(x) > runiform()" {
set seed 5
capture drop z
capture `line'
file write o `"`n' `=_rc' `line' `=runiform()' `c(k)'"' _n
}
foreach in in "in 1" "in 1/2" "in f/l" "in 9" "" {
capture marks `in'
file write o "`n' marksample `in': `=_rc' variable $there" _n
}
}
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    let case = DiffCase::new("random_numbers_on_both_sides_without_observations", script)
        .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default()).unwrap();
}
