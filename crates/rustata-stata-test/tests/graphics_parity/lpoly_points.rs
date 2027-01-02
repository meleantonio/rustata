//! `lpoly` with a bandwidth or a variance for each point: variables in `bwidth()` and `var()`.

use rustata_stata_test::{DiffCase, GoldenStore, run_workflow_from_env};
use std::fmt::Write as _;

const DATA: &str = "\
set varabbrev off
set obs 80
generate double x = _n / 10
generate double y = sin(x) + mod(_n * 7, 5) / 10 if _n <= 60
generate fw = 1 + mod(_n, 3)
generate double at = x if _n <= 6
generate double atx = x if _n <= 60
generate double far = 6 + _n / 2 if _n <= 12
generate double atgap = cond(_n == 3, ., x) if _n <= 6
generate double g = 0.3 + x / 8
generate double gap = cond(_n == 3, ., g)
generate double gext = cond(_n == 3, .a, g)
generate double tiny = cond(_n == 3, 1e-9, g)
generate double zero = cond(_n == 3, 0, g)
generate double neg = cond(_n == 3, -1, g)
generate double later = cond(_n > 6, -1, g)
generate double same = cond(_n > 6, 2, .7)
generate double none = .
generate double v = .02 + x / 100
generate double vgap = cond(_n == 3, ., v)
generate double vzero = cond(_n == 3, 0, v)
generate str1 s = \"a\"
generate double almost = cond(_n == 2, .1 + .2 + .4, .7)
generate double apart = cond(_n == 2, .7 + 1e-10, .7)
generate double cancel = cond(_n == 2, .5, cond(_n == 3, .9, .7))
generate byte one = 1
foreach what in rc listed bwidth pwidth ngrid N f f_points e e_points {
    generate double r_`what' = .
}
";

/// What stands after `lpoly y x`, with the new variables `f` and `e`.
const FITS: &str = "\
, at(at) bwidth(g)
, at(at) bwidth(g) degree(1)
, at(at) bwidth(g) degree(2) kernel(gaussian)
, at(at) bwidth(g) degree(3) kernel(rectangle)
, at(at) bwidth(g) degree(1) kernel(cosine)
, at(at) bwidth(g) degree(1) kernel(parzen)
, at(at) bwidth(g) pwidth(1.1)
, at(atx) bwidth(g) degree(1)
[fw=fw], at(at) bwidth(g) degree(1)
[aw=fw] if mod(_n, 4), at(atx) bwidth(g) kernel(biweight)
, at(at) bwidth(gap)
, at(at) bwidth(gext)
, at(at) bwidth(tiny)
, at(at) bwidth(later)
, at(at) bwidth(same)
, at(atgap) bwidth(g)
, at(at) bwidth()
, at(at) bwidth(zero)
, at(at) bwidth(neg)
, at(at) bwidth(none)
, at(at) bwidth(s)
, at(at) bwidth(nosuch)
, at(at) bwidth(g gap)
, at(at) bwidth(L.g)
, at(none) bwidth(.5)
if x < 0, at(at) bwidth(nosuch)
, at(at) bwidth(g) var(.04)
, at(at) bwidth(.5) var(v)
, at(at) bwidth(.5) var(vgap)
, at(at) bwidth(g) var(vgap) degree(1) kernel(rectangle)
[fw=fw], at(at) bwidth(g) v(v) degree(1)
, at(at) var(v) pwidth(.9)
, at(at) bwidth(.5) var(vzero)
, at(at) bwidth(.5) var(0)
, at(at) bwidth(.5) var()
, at(at) bwidth(g) adoonly
, at(at) bwidth(\"g\") var(\" .04 \")
, at(at) bwidth(g*)
, at(none)
, at(at) at(atgap) bwidth(.5) bwidth(.9) var(.04) var(v)
, at(at) degree(1) degree(2) kernel(gau) kernel(rec) pwidth(.7) pwidth(.9)
, at(at) kernel(gau) rectangle
, at(at) gaussian gaussian
, at(at) epan gaussian
, at(at) bwidth(\" \")
, at(at) var(\" \")
, at(at) bwidth(almost)
, at(at) bwidth(apart)
, at(at) bwidth(cancel)
if mod(_n, 4) != 1, at(at) bwidth(.5) var(.04) pwidth(.05)
if mod(_n, 4) != 1, at(at) bwidth(g) var(v) pwidth(.1) kernel(rectangle)
[fw=fw] if mod(_n, 4) != 1, at(at) bwidth(g) var(v) pwidth(.05) degree(1)
if _n <= 15, at(atx) bwidth(g) var(v)
if _n <= 15, at(atx) bwidth(g) var(v) kernel(gaussian)
, at(far) bwidth(.3) var(.04) pwidth(.2) kernel(gaussian)
, at(far) bwidth(g) var(.04) pwidth(.2) kernel(gaussian) degree(1)
[fw=fw], at(far) bwidth(.2) var(.04) pwidth(.4) kernel(gaussian)
, at(far) bwidth(.2) var(.04) pwidth(.4) kernel(triangle)
";

/// Forms without `at()` or without standard errors.
const OTHERS: &str = "\
lpoly y x, bwidth(g) nograph
lpoly y x, bwidth(nosuch) nograph
lpoly y x, bwidth(.5) var(v) nograph
lpoly y x, bwidth(.5) var(.04) nograph
lpoly y x, at(at) bwidth(g) nograph
lpoly y x, at(at) bwidth(g) ci
lpoly y x, at(at) bwidth(same)
lpoly y x, at(at) bwidth(.5) bwidth(.9)
lpoly y x, n(5) n(7) nograph
lpoly y x, n(5) n(7)
lpoly y x, gaussian gaussian
lpoly y x, pwidth(.9) nograph
lpoly y x, bwidth
lpoly y one, at(one) var(.04) generate(f) se(e) nograph
lpoly y one, at(one) bwidth(1) var(.04) generate(f) se(e) nograph
lpoly y one, at(one) bwidth(1) var(.04) kernel(rectangle) generate(f) se(e) nograph
lpoly y one, at(one) pwidth(1) generate(f) se(e) nograph
twoway lpoly y x, bwidth(g)
";

#[test]
fn every_point_has_its_own_bandwidth() {
    let fits = FITS
        .lines()
        .map(|rest| format!("lpoly y x {rest} generate(f) se(e) nograph"));
    let mut script = DATA.to_string();
    for (row, command) in (1..).zip(fits.chain(OTHERS.lines().map(String::from))) {
        let _ = write!(
            script,
            "capture drop f\ncapture drop e\nreturn clear\ncapture {command}\n\
             quietly replace r_rc = _rc in {row}\n"
        );
        // The results are there only after a command that ran.
        script.push_str("if _rc == 0 {\n");
        for what in ["bwidth", "pwidth", "ngrid", "N"] {
            let _ = writeln!(script, "quietly replace r_{what} = r({what}) in {row}");
        }
        let _ = write!(
            script,
            "local names : r(scalars)\nlocal place : list posof \"bwidth\" in names\n\
             quietly replace r_listed = `place' > 0 in {row}\n}}\n"
        );
        // Sums in which every point has a weight of its own.
        for new in ["f", "e"] {
            let _ = write!(
                script,
                "capture confirm variable {new}\nif _rc == 0 {{\n\
                 quietly generate double total = sum({new} * sqrt(_n))\n\
                 quietly replace r_{new} = total[_N] in {row}\n\
                 quietly replace total = sum(!missing({new}) * sqrt(_n))\n\
                 quietly replace r_{new}_points = total[_N] in {row}\ndrop total\n}}\n"
            );
        }
    }
    script.push_str("quietly lpoly y x, at(at) bwidth(g) generate(f) se(e) nograph\n");
    script.push_str("keep r_* f e\n* @OBSERVE\n");
    let case = DiffCase::workflow("lpoly_point_bandwidths", &script)
        .compare_dataset(true)
        .tolerances(1e-9, 1e-9);
    run_workflow_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{err:?}"));
}
