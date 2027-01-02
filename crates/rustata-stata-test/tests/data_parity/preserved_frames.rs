//! `preserve` and `restore` with several data frames: each snapshot belongs to the data frame that
//! was the current one, and comes back there at the end of the program.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn check(case_id: &str, script: &str) {
    let do_file = "preserve\nquietly replace x = 9\nframe change b\nquietly replace y = 8\n";
    let case = DiffCase::new(case_id, script)
        .with_input_file("sub.do", do_file.into())
        .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{case_id}: {err}"));
}

/// Black-box Stata 19.5: programs that end in another data frame, `restore` there, frames that are
/// renamed, replaced, dropped or made again, and the same outside of programs.
#[test]
fn snapshots_belong_to_their_data_frame() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program say
file write o `"`0'"' _n
end
* every frame: names, rows, sum of the first variable, changed flag
program all
local now `c(frame)'
local text `0' now `now'
foreach f in default b c {
capture confirm frame `f'
if _rc {
local text `text' | `f' none
continue
}
frame `f' {
local n = _N
local names
capture unab names : _all
local first : word 1 of `names'
local s .
if "`first'" != "" & `n' > 0 {
quietly summarize `first'
local s = r(sum)
}
local text `text' | `f' `n' <`names'> `s' `=c(changed)'
}
}
file write o `"`text'"' _n
end
program fresh
frame change default
capture restore, not
capture frame drop b
capture frame drop c
clear
quietly set obs 6
generate x = _n
frame create b
frame b: quietly set obs 2
frame b: generate y = 1
end

program g1
preserve
generate new = 1
frame change b
end
fresh
g1
all g1
program g2
frame change b
preserve
drop y
generate z = 3
frame change default
drop x
end
fresh
g2
all g2
program g3
preserve
generate new = 1
frame change b
capture restore
say g3 restore in the other `=_rc'
all g3 inside
frame change default
capture restore
say g3 restore at home `=_rc'
all g3 home
end
fresh
g3
all g3
program g4
preserve
quietly replace x = 5
frame change b
preserve
quietly replace y = 5
frame change default
all g4 inside
end
fresh
g4
all g4
program g5
frame create c
frame change c
quietly set obs 3
generate w = 2
preserve
quietly replace w = 7
frame change default
frame drop c
end
fresh
capture g5
say g5 `=_rc'
all g5
program g6
frame b: preserve
frame b: quietly replace y = 9
quietly replace x = 9
all g6 inside
frame b: capture restore
say g6 `=_rc'
all g6 after
capture restore
say g6 other `=_rc'
end
fresh
capture noisily g6
all g6
program g7
preserve
quietly replace x = 9
capture frame rename default d2
say g7 rename `=_rc' `c(frame)'
end
fresh
frame change b
program g8
preserve
quietly replace y = 9
frame rename b c
say g8 `c(frame)'
end
g8
all g8
* the frame is replaced or dropped and made again
program g9
frame b: preserve
frame copy default b, replace
all g9 inside
end
fresh
capture noisily g9
say g9 `=_rc'
all g9
program g10
frame change b
preserve
frame change default
frame drop b
frame create b
frame b: quietly set obs 4
frame b: generate q = 1
all g10 inside
end
fresh
capture noisily g10
say g10 `=_rc'
all g10
* restore options and the program around it
program inner
capture restore
say inner restore `=_rc'
capture preserve
say inner preserve `=_rc'
quietly replace x = -1
end
program g11
preserve
quietly replace x = 9
inner
all g11 after inner
end
fresh
g11
all g11
program g12
preserve
quietly replace x = 9
frame change b
capture restore, not
say g12 not in the other `=_rc'
capture restore, preserve
say g12 preserve in the other `=_rc'
frame change default
quietly replace x = 8
restore, preserve
quietly replace x = 7
all g12 inside
end
fresh
g12
all g12
program g13
preserve
frame change b
quietly replace y = 4
restore, not
end
fresh
capture g13
say g13 `=_rc'
all g13
program g14
preserve
quietly replace x = 9
frame change b
error 7
end
fresh
capture g14
say g14 `=_rc'
all g14
* outside of programs
fresh
preserve
quietly replace x = 9
frame change b
capture restore
say top `=_rc'
capture preserve
say top second `=_rc'
quietly replace y = 9
all top
frame change default
restore
all top restored
frame change b
restore
all top both
* clear and frames reset
fresh
preserve
quietly replace x = 9
frame change b
clear
capture frames reset
say reset `=_rc'
capture restore
say restore after reset `=_rc' `c(frame)' `=_N'
fresh
preserve
capture clear frames
say clear frames `=_rc'
capture restore
say then `=_rc'
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("snapshots_belong_to_their_data_frame", script);
}

/// Black-box Stata 19.5: temporary data frames, `sortpreserve`, do-files, programs of each other,
/// `preserve, changed`, `e(sample)`, `clear` and programs under `by`.
#[test]
fn snapshots_of_data_frames_at_the_end_of_programs() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program say
file write o `"`0'"' _n
end
program all
local now `c(frame)'
local text `0' now `now'
quietly frame dir
local every `r(frames)'
foreach f of local every {
frame `f' {
local n = _N
local names
capture unab names : _all
local first : word 1 of `names'
local s .
if "`first'" != "" & `n' > 0 {
quietly summarize `first'
local s = r(sum)
}
local text `text' | `f' `n' <`names'> `s' `: sortedby'
}
}
file write o `"`text'"' _n
end
program fresh
frame change default
capture restore, not
capture frame drop b
capture frame drop c
clear
quietly set obs 6
generate x = _n
frame create b
frame b: quietly set obs 2
frame b: generate y = 1
end
* a frame with a temporary name
program h1
tempname f
frame copy default `f'
frame change `f'
preserve
quietly drop in 1/2
frame change default
end
fresh
capture noisily h1
say h1 `=_rc'
all h1
program h2
tempname f
frame copy default `f'
frame change `f'
preserve
quietly drop in 1/2
end
fresh
capture noisily h2
say h2 `=_rc'
all h2
program h3
tempname f
preserve
quietly drop in 1/2
frame copy default `f'
frame change `f'
quietly drop in 1/2
end
fresh
capture noisily h3
say h3 `=_rc'
all h3
program h4
tempname f
frame create `f'
frame `f' {
quietly set obs 3
generate q = 1
preserve
quietly replace q = 2
}
error 9
end
fresh
capture noisily h4
say h4 `=_rc'
all h4
* frames made again, current frame afterwards
program h5
frame change b
preserve
quietly replace y = 3
frame change default
frame drop b
end
fresh
h5
all h5
program h6
frame create c
frame change c
quietly set obs 3
generate w = 2
preserve
quietly replace w = 7
frame change default
frame rename c d
frame d: preserve
frame change d
end
fresh
capture noisily h6
say h6 `=_rc'
all h6
capture frame drop d
program h7
preserve
quietly replace x = 9
frame rename default zz
frame rename b default
end
fresh
capture noisily h7
say h7 `=_rc'
all h7
capture frame change default
capture frame drop zz
* sortpreserve and another frame
program h8, sortpreserve
gsort -x
frame change b
gsort -y
end
fresh
sort x
frame b: quietly replace y = _n
frame b: sort y
h8
all h8
program h9, sortpreserve
gsort -x
preserve
quietly drop in 1/2
frame change b
end
fresh
sort x
h9
all h9
* do-files
fresh
run sub
all h10
* programs of each other
program inner
frame change b
preserve
quietly replace y = 5
end
program h11
preserve
quietly replace x = 9
inner
all h11 inside
frame change default
inner
frame change b
preserve
quietly replace y = 6
frame b: capture preserve
say h11 twice `=_rc'
end
fresh
h11
all h11
* changed only
program h12
frame b: preserve, changed
frame b: quietly replace y = 5
frame b: capture preserve
say h12 second `=_rc'
preserve
quietly replace x = 5
end
fresh
h12
all h12
* the sample of a fit
program h13
preserve
quietly regress x in 1/4
quietly replace x = 9
frame change b
end
fresh
generate z = mod(_n, 3)
h13
frame default: count if e(sample)
say h13 `r(N)' of default
frame b: capture count if e(sample)
say h13 `=_rc' `r(N)' of b
all h13
program h14
quietly regress x in 1/4
preserve
quietly replace x = 9
frame change b
end
fresh
h14
frame default: count if e(sample)
say h14 `r(N)' of default
* clear in between
program h15
preserve
clear
frame change b
preserve
clear
end
fresh
h15
all h15
program h16
preserve
quietly replace x = 9
clear frames
say h16 `c(frame)' `=_N'
end
fresh
capture noisily h16
say h16 `=_rc'
all h16
program h17
preserve
frame change b
frames reset
say h17 `c(frame)' `=_N'
capture restore
say h17 restore `=_rc' `=_N'
end
fresh
capture noisily h17
say h17 `=_rc'
all h17
program h18
frame b: preserve
quietly replace x = 9
frames reset
end
fresh
capture noisily h18
say h18 `=_rc'
all h18
* by and frames
program h19, byable(recall)
marksample t
preserve
quietly keep if `t'
frame b: quietly replace y = y + _byindex()
end
fresh
generate g = ceil(_n / 2)
bysort g: h19
all h19
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("snapshots_of_data_frames_at_the_end_of_programs", script);
}

/// Black-box Stata 19.5: `e(sample)` marks rows only in the data frame where the last fit ran.
#[test]
fn samples_of_fits_in_data_frames() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program say
local text
foreach f in default b c {
capture frame `f': count if e(sample)
local n = cond(_rc, -_rc, r(N))
local text `text' `f' `n'
}
file write o `"`0':`text' | e(N) `e(N)' e(cmd) `e(cmd)'"' _n
end
program fresh
clear all
frames reset
quietly set obs 10
generate x = _n
generate y = x^2
frame create b
frame b {
quietly set obs 6
generate x = _n
generate y = x^2
}
frame create c
frame c {
quietly set obs 5
generate x = _n
generate y = x^2
}
end
program again
ereturn clear
frames reset
quietly set obs 10
generate x = _n
generate y = x^2
frame create b
frame b {
quietly set obs 6
generate x = _n
generate y = x^2
}
frame create c
frame c {
quietly set obs 5
generate x = _n
generate y = x^2
}
end
again
say nothing
regress y x
say one fit
frame b: regress y x
say a fit in b
frame c: regress y x if x > 1
say a fit in c
ereturn clear
say cleared
again
regress y x
frame b: ereturn clear
say cleared in b
again
regress y x
frame b: capture regress y nosuch
say failed name in b `=_rc'
again
regress y x
estimates store m1
frame b: regress y x
estimates store m2
say stored both
estimates restore m1
say restored m1
frame b: estimates restore m1
say restored m1 in b
frame b: estimates restore m2
say restored m2 in b
again
regress y x
frame copy default d, replace
say copied
frame d: count if e(sample)
say in the copy `r(N)'
frame b: regress y x
frame d: count if e(sample)
say in the copy then `r(N)'
frame drop d
again
regress y x
frame put x y if x > 3, into(d)
frame d: count if e(sample)
say put `r(N)'
frame drop d
again
regress y x
frame b: mean x
say mean in b
again
regress y x
frame b: quietly summarize x
say summarize in b
again
program own, eclass
tempname b V
matrix `b' = (1, 2)
matrix `V' = I(2)
matrix rownames `V' = c1 c2
matrix colnames `V' = c1 c2
ereturn post `b' `V', obs(3)
end
regress y x
frame b: own
say own without esample in b
again
program own2, eclass
tempvar t
generate byte `t' = _n > 2
tempname b V
matrix `b' = (1, 2)
matrix `V' = I(2)
matrix rownames `V' = c1 c2
matrix colnames `V' = c1 c2
ereturn post `b' `V', obs(3) esample(`t')
end
regress y x
frame b: own2
say own with esample in b
again
regress y x
frame change b
capture logit x y if x < 0
say nothing possible in b
regress y x
frame change default
say a fit after the change
again
regress y x
frame b: estimates clear
say estimates clear in b
again
regress y x
preserve
frame b: regress y x
restore
say preserved
again
regress y x
frame rename default e
frame change b
regress y x
frame e: count if e(sample)
say renamed `r(N)'
frame change e
frame rename e default
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("samples_of_fits_in_data_frames", script);
}

/// Black-box Stata 19.5: Snapshots of data frames that are dropped or renamed when the program ends.
#[test]
fn dropped_data_frames_come_back() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program say
local text `c(frame)'
foreach f in default f1 f2 {
capture confirm frame `f'
if _rc == 0 {
frame `f' {
local names
capture unab names : _all
local text `text' `f'[`names' `=_N']
}
}
}
file write o `"`0': `text'"' _n
end
program fresh
frames reset
quietly set obs 5
generate x = _n
generate y = x^2
frame create f1
frame f1: quietly set obs 2
frame f1: generate x = _n
frame f1: generate y = 2
end
program a1
preserve
frame change f1
frame drop default
say in a1
end
program a2
preserve, changed
frame change f1
frame drop default
say in a2
end
program a3
preserve
frame change f1
frame drop default
frame create default
say in a3
end
program a4
frame change f1
preserve
frame change default
frame drop f1
say in a4
end
program a5
preserve
frame change f1
preserve
frame drop default
say in a5
end
program a6
preserve
frame change f1
frame rename default f2
say in a6
end
program a7
preserve
frame change f1
frame drop default
restore, not
end
program inner
preserve
frame change f1
end
program a8
preserve
inner
frame change f1
frame drop default
say in a8
end
program inner9
frame change f1
frame drop default
end
program a9
preserve
inner9
say in a9
end
program b1
preserve
drop y
frame change f1
frame drop default
end
program b2
preserve, changed
drop y
frame change f1
frame drop default
end
program b3
preserve, changed
frame change f1
end
foreach p in a1 a2 a3 a4 a5 a6 a7 a8 a9 b1 b2 b3 {
fresh
capture noisily `p'
say `p' `=_rc'
capture frame change default
capture noisily restore
say `p' restore `=_rc'
capture frame change f1
}
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("dropped_data_frames_come_back", script);
}

/// Black-box Stata 19.5: which commands take the marks of `e(sample)` from another data frame.
#[test]
fn samples_of_fits_beside_other_commands() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program say
local text
foreach f in default b {
capture frame `f': count if e(sample)
local n = cond(_rc, -_rc, r(N))
local text `text' `f' `n'
}
file write o `"`0':`text' | e(N) `e(N)'"' _n
end
program again
ereturn clear
frames reset
quietly set obs 10
generate x = _n
generate y = x^2
frame create b
frame b {
quietly set obs 6
generate x = _n
generate y = x^2
}
quietly regress y x
end
program zero, eclass
tempvar t
quietly generate byte `t' = 0
tempname b V
matrix `b' = (1, 2)
matrix `V' = I(2)
ereturn post `b' `V', esample(`t')
end
program noobs, eclass
tempname b
matrix `b' = (1, 2)
ereturn post `b'
end
program renamed, eclass
tempname b
matrix `b' = (3, 4)
ereturn repost b = `b'
end
program prepare
again
capture estimates drop _all
quietly regress y x if x > 1
estimates store m1
frame b {
quietly regress y x
estimates store m2
quietly regress y x if x > 2
estimates store m3
estimates restore m2
estimates save m2file, replace
}
quietly regress y x if x > 3
end
prepare
capture noisily frame b: estimates replay m2
local code `=_rc'
say frame b: estimates replay m2 code `code'
prepare
capture noisily estimates replay m2
local code `=_rc'
say estimates replay m2 code `code'
prepare
capture noisily frame b: estimates replay
local code `=_rc'
say frame b: estimates replay code `code'
prepare
capture noisily estimates replay
local code `=_rc'
say estimates replay code `code'
prepare
capture noisily frame b: estimates table
local code `=_rc'
say frame b: estimates table code `code'
prepare
capture noisily estimates table
local code `=_rc'
say estimates table code `code'
prepare
capture noisily frame b: estimates stats
local code `=_rc'
say frame b: estimates stats code `code'
prepare
capture noisily estimates stats
local code `=_rc'
say estimates stats code `code'
prepare
capture noisily frame b: estimates use m2file
local code `=_rc'
say frame b: estimates use m2file code `code'
prepare
capture noisily estimates use m2file
local code `=_rc'
say estimates use m2file code `code'
prepare
capture noisily frame b: estimates save m1file, replace
local code `=_rc'
say frame b: estimates save m1file, replace code `code'
prepare
capture noisily estimates save m1file, replace
local code `=_rc'
say estimates save m1file, replace code `code'
prepare
capture noisily frame b: estimates restore m1
local code `=_rc'
say frame b: estimates restore m1 code `code'
prepare
capture noisily estimates restore m1
local code `=_rc'
say estimates restore m1 code `code'
prepare
capture noisily frame b: estimates restore m2
local code `=_rc'
say frame b: estimates restore m2 code `code'
prepare
capture noisily estimates restore m2
local code `=_rc'
say estimates restore m2 code `code'
prepare
capture noisily frame b: estimates restore m3
local code `=_rc'
say frame b: estimates restore m3 code `code'
prepare
capture noisily estimates restore m3
local code `=_rc'
say estimates restore m3 code `code'
prepare
capture noisily frame b: estimates store m9
local code `=_rc'
say frame b: estimates store m9 code `code'
prepare
capture noisily estimates store m9
local code `=_rc'
say estimates store m9 code `code'
prepare
capture noisily frame b: estimates drop m1
local code `=_rc'
say frame b: estimates drop m1 code `code'
prepare
capture noisily estimates drop m1
local code `=_rc'
say estimates drop m1 code `code'
prepare
capture noisily frame b: estimates clear
local code `=_rc'
say frame b: estimates clear code `code'
prepare
capture noisily estimates clear
local code `=_rc'
say estimates clear code `code'
prepare
capture noisily frame b: estat ic
local code `=_rc'
say frame b: estat ic code `code'
prepare
capture noisily estat ic
local code `=_rc'
say estat ic code `code'
prepare
capture noisily frame b: test x
local code `=_rc'
say frame b: test x code `code'
prepare
capture noisily test x
local code `=_rc'
say test x code `code'
prepare
capture noisily frame b: lincom x
local code `=_rc'
say frame b: lincom x code `code'
prepare
capture noisily lincom x
local code `=_rc'
say lincom x code `code'
prepare
capture noisily frame b: predict double p
local code `=_rc'
say frame b: predict double p code `code'
prepare
capture noisily predict double p
local code `=_rc'
say predict double p code `code'
prepare
capture noisily frame b: regress
local code `=_rc'
say frame b: regress code `code'
prepare
capture noisily regress
local code `=_rc'
say regress code `code'
prepare
capture noisily frame b: noobs
local code `=_rc'
say frame b: noobs code `code'
prepare
capture noisily noobs
local code `=_rc'
say noobs code `code'
prepare
capture noisily frame b: renamed
local code `=_rc'
say frame b: renamed code `code'
prepare
capture noisily renamed
local code `=_rc'
say renamed code `code'
prepare
capture noisily frame b: stepwise, pr(.9): regress y x
local code `=_rc'
say frame b: stepwise, pr(.9): regress y x code `code'
prepare
capture noisily stepwise, pr(.9): regress y x
local code `=_rc'
say stepwise, pr(.9): regress y x code `code'
prepare
capture noisily frame b: jackknife r(mean), nodots: summarize x
local code `=_rc'
say frame b: jackknife r(mean), nodots: summarize x code `code'
prepare
capture noisily jackknife r(mean), nodots: summarize x
local code `=_rc'
say jackknife r(mean), nodots: summarize x code `code'
prepare
capture noisily frame b: mean x
local code `=_rc'
say frame b: mean x code `code'
prepare
capture noisily mean x
local code `=_rc'
say mean x code `code'
prepare
capture noisily frame b: proportion x
local code `=_rc'
say frame b: proportion x code `code'
prepare
capture noisily proportion x
local code `=_rc'
say proportion x code `code'
prepare
capture noisily frame b: xtile q = x, nquantiles(2)
local code `=_rc'
say frame b: xtile q = x, nquantiles(2) code `code'
prepare
capture noisily xtile q = x, nquantiles(2)
local code `=_rc'
say xtile q = x, nquantiles(2) code `code'
prepare
capture noisily frame b: quietly regress y nosuch
local code `=_rc'
say frame b: quietly regress y nosuch code `code'
prepare
capture noisily quietly regress y nosuch
local code `=_rc'
say quietly regress y nosuch code `code'
prepare
capture noisily frame b: quietly logit y x if x > 9
local code `=_rc'
say frame b: quietly logit y x if x > 9 code `code'
prepare
capture noisily quietly logit y x if x > 9
local code `=_rc'
say quietly logit y x if x > 9 code `code'
prepare
capture noisily frame b: quietly logit y x
local code `=_rc'
say frame b: quietly logit y x code `code'
prepare
capture noisily quietly logit y x
local code `=_rc'
say quietly logit y x code `code'
prepare
capture noisily frame b: quietly poisson y x
local code `=_rc'
say frame b: quietly poisson y x code `code'
prepare
capture noisily quietly poisson y x
local code `=_rc'
say quietly poisson y x code `code'
prepare
capture noisily frame b: quietly glm y x
local code `=_rc'
say frame b: quietly glm y x code `code'
prepare
capture noisily quietly glm y x
local code `=_rc'
say quietly glm y x code `code'
prepare
capture noisily frame b: quietly margins, at(x = 1)
local code `=_rc'
say frame b: quietly margins, at(x = 1) code `code'
prepare
capture noisily quietly margins, at(x = 1)
local code `=_rc'
say quietly margins, at(x = 1) code `code'
prepare
capture noisily frame b: clear results
local code `=_rc'
say frame b: clear results code `code'
prepare
capture noisily frame b: discard
local code `=_rc'
say frame b: discard code `code'
prepare
capture noisily frame b: _prefix_clear, e
local code `=_rc'
say frame b: _prefix_clear, e code `code'
prepare
capture noisily frame b: clear
local code `=_rc'
say frame b: clear code `code'
prepare
capture noisily frame b: drop _all
local code `=_rc'
say frame b: drop _all code `code'
prepare
capture noisily frame b: estimates store m8, nocopy
local code `=_rc'
say frame b: estimates store m8, nocopy code `code'
prepare
capture noisily frame b: _estimates hold h2
local code `=_rc'
say frame b: _estimates hold h2 code `code'
prepare
capture noisily frame b: quietly regress y x if x > 9
local code `=_rc'
say frame b: quietly regress y x if x > 9 code `code'
prepare
capture noisily frame b: ereturn clear
local code `=_rc'
say frame b: ereturn clear code `code'
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("samples_of_fits_beside_other_commands", script);
}

/// Black-box Stata 19.5: `frame drop` takes several names and patterns, and refuses the current frame.
#[test]
fn frames_dropped_by_lists() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program try
capture noisily `0'
local rc = _rc
local there
foreach f in default a b c d a1 {
capture confirm frame `f'
if _rc == 0 local there `there' `f'
}
file write o `"`0': `rc' in `c(frame)' of `there'"' _n
end
program again
frames reset
frame create a
frame create b
end
again
try frame drop a b
again
try frame drop a nosuch
again
try frame drop nosuch a
again
try frame drop a default
again
try frame drop a a
again
try frame drop a*
again
try frame drop _all
again
try frames drop a b
again
try frame drop a, replace
again
try frame copy default default
try frame copy default default, replace
try frame rename a a
try frame copy a a, replace
try frame copy a b, replace
try frame copy b default, replace
program afresh
frames reset
frame create a
frame create b
frame create a1
end
foreach c in "d*" "a d*" "*" "a?" "a-b" "a x*" "x*" "x* y" "A" "a b c" "a," "a if 1" "a in 1" "b a1 a" "_all a" "1a" "a 1a" "a b," "(a b)" "a,b" "~a" {
afresh
try frame drop `c'
}
afresh
frame change a
try frame drop default b
try frame drop a*
try frame drop a1
again
capture frame drop a b
try frame drop default
try frame drop nosuch
try frame drop
frame create b
try frame drop default
try frame drop nosuch default
try frame drop b default
try frame drop b
frame change default
capture frame create b
frame change b
try frame drop b
try frame drop default
try frame drop default
try frame drop b
set obs 3
try frame drop b
try frame rename b b
try frame rename b c
try frame rename nosuch d
try frame create c
try frame change nosuch
try frame copy nosuch d
try frame copy c d
try frame copy c d
try frame copy c d, replace
try frame copy c c, replace
try frame copy c c
try frame rename c d
try frames drop c
try frames drop _all
try frames reset
try frame drop default
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("frames_dropped_by_lists", script);
}

/// Black-box Stata 19.5: a program that ends in its temporary data frame goes back to `default`, and
/// to an empty one if that is gone.
#[test]
fn programs_that_end_in_a_temporary_data_frame() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program where
local text `0' now `c(frame)'
quietly frames dir
foreach f in `r(frames)' {
frame `f': local k = c(k)
frame `f': local n = _N
local text `text' | `f' `k' `n'
}
file write o "`text'" _n
end
program fresh
frame change default
frames reset
quietly set obs 5
generate x = _n
frame create b
frame b: quietly set obs 2
frame create a
frame a: quietly set obs 3
end
program stays
tempname t
frame copy default `t'
frame change `t'
end
program drops
tempname t
frame create `t'
frame change `t'
frame drop default
end
program fails
tempname t
frame copy default `t'
frame change `t'
frame drop default
error 9
end
program renames
frame rename default mine
tempname t
frame create `t'
frame change `t'
end
program hides
tempname t
frame rename default `t'
end
program clears
tempname t
frame create `t'
frame change `t'
frame drop default
frame drop a b
end
program keeps
preserve
tempname t
frame create `t'
frame change `t'
frame drop default
end
program other
tempname t u
frame create `t'
frame rename default `u'
end
foreach p in stays drops fails renames hides clears keeps other {
fresh
capture `p'
where `p' `=_rc'
quietly set obs 7
where rows
}
file close o
clear
frames reset
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("programs_that_end_in_a_temporary_data_frame", script);
}

/// Black-box Stata 19.5: `frame drop` takes names with quotes, and neither a condition, weight,
/// file nor expression.
#[test]
fn lists_of_frames_with_quotes_and_qualifiers() {
    let lists = [
        "a [fw=x]",
        "a = 2",
        "a=2",
        "a == 2",
        "a \"b\"",
        "\"a\"",
        "\"a b\"",
        "`\"a\"' b",
        "\"a*\"",
        "\"\"",
        "a \"\"",
        "a if",
        "if",
        "a using b",
        "a using",
        "a (b)",
        "a - b",
        "a $",
        "a [",
        "a ]",
        "a[12]",
        "nosuch [fw=x]",
        "\"a\" [fw=x]",
        "\"a\"b",
        "a\"b\"",
        "a , replace",
        "a IF 1",
    ];
    let mut script = "clear all
file open o using out.txt, write text replace
"
    .to_string();
    for list in lists {
        script += &format!(
            "frames reset
frame create a
frame create b
frame create a1
capture frame drop {list}
local code = _rc
local there
foreach f in default a b a1 {{
capture confirm frame `f'
if _rc == 0 local there `there' `f'
}}
file write o \"`code' of `there'\" _n
"
        );
    }
    script += "file close o
clear all
import delimited using out.txt, delimiters(\"^\") varnames(nonames) stringcols(_all)
* @OBSERVE
";
    check("lists_of_frames_with_quotes_and_qualifiers", &script);
}

/// Black-box Stata 19.5: a `sortpreserve` program that ends in a copy of its data frame puts the rows
/// of the copy back, also behind `drop`, `sort` and a changed key, and draws for ties as usual.
#[test]
fn copies_are_sorted_back_at_the_end_of_programs() {
    let script = r#"
clear all
file open o using out.txt, write text replace
program says
local all
foreach v of varlist _all {
local one
forvalues i = 1/`=_N' {
local one `one' `=`v'[`i']'
}
local all `all' `v' `one'
}
local s = substr("`c(sortseed)'", 1, strpos("`c(sortseed)'", "X") - 1)
file write o "`0' k `c(k)' sorted `: sortedby' draws `s' `all'" _n
end
program ends, byable(recall) sortpreserve
syntax [varlist] [if] [in] [, step(string)]
capture frame drop other
frame copy default other
frame change other
`step'
end
program goes, sortpreserve
syntax [, step(string) home(string)]
frame copy default other
frame copy default third
frame change other
`step'
frame change third
`step'
frame change `home'
end
local a
local b sort x
local c drop if mod(x, 5) == 0
local d drop g
local e replace g = -g
local f keep if x > 3
local h gsort -x
local i clear
foreach step in a b c d e f h i {
foreach home in default other third {
frames reset
quietly set obs 9
generate g = 1 + mod(_n * _n, 5)
generate x = _n
set sortseed 7
sort g
capture goes, step(``step'') home(`home')
local rc = _rc
says `step' `home' rc `rc' frame `c(frame)'
}
frames reset
quietly set obs 9
generate g = 1 + mod(_n * _n, 3)
generate x = _n
set sortseed 7
capture bysort g: ends x, step(``step'')
local rc = _rc
says `step' by rc `rc' frame `c(frame)'
capture frame change other
says `step' by rc `rc' frame `c(frame)'
}
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("copies_sorted_back_at_program_end", script);
}

/// Black-box Stata 19.5: a variable of the user that has the name of the hidden one of `sortpreserve`
/// stays, in data that the program read, renamed or copied to where it was called.
#[test]
fn namesakes_of_the_variable_of_sortpreserve_stay() {
    let script = r#"
clear all
file open o using out.txt, write text replace
set obs 2
generate z = _n
generate __000000 = 99
save has.dta, replace
program uses, sortpreserve
use has.dta, clear
frame change other
end
program swaps, sortpreserve
sort x
frame rename default moved
frame rename hold default
end
program swapsp, sortpreserve
sort x
frame rename default moved
frame rename hold default
frame default: preserve
frame default: replace z = 777
end
program copies, sortpreserve
frame copy hold default, replace
frame change hold
end
program stays, sortpreserve
sort x
frame rename default moved
end
foreach p in uses swaps swapsp copies stays {
frames reset
quietly {
set obs 4
generate x = _n
generate y = 5 - _n
sort y
frame create other
frame other: set obs 2
frame other: generate a = _n
frame create hold
frame hold: set obs 2
frame hold: generate z = _n
frame hold: generate __000000 = 99
}
capture `p'
local rc = _rc
local now `c(frame)'
foreach f in default other hold moved {
capture frame change `f'
if _rc continue
unab all : _all
local first : word 1 of `all'
file write o "`p' rc `rc' in `now': `f' N `=_N' `all' | `=`first'[1]' sorted `: sortedby'" _n
}
}
file close o
clear all
import delimited using out.txt, delimiters("^") varnames(nonames) stringcols(_all)
* @OBSERVE
"#;
    check("namesakes_of_the_variable_of_sortpreserve", script);
}
