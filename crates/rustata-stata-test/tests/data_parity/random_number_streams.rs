//! `set rngstream` turns on another generator, which Rustata doesn't have: which generator is in
//! force when, and that no command draws from the normal one instead.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[track_caller]
fn check(name: &str, script: &str) {
    let inner = b"set rngstream 7\ncapture tellrng inner\n".to_vec();
    let case = DiffCase::new(name, script)
        .with_input_file("inner.do", inner)
        .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// `tellrng` writes a row: the step, and the generator that is set and in use, and the stream.
const TELL: &str = r#"
clear all
quietly set obs 80
generate str80 told = ""
scalar row = 0
program define tellrng
    scalar row = row + 1
    quietly replace told = "`*': `c(rng)' `c(rng_current)' `c(rngstream)'" in `=row'
end
"#;

#[test]
fn rngstream_and_the_generator_in_use() {
    let script = format!(
        r#"{TELL}
foreach value in 0 1 2 3000 32769 1.5 abc -1 +3 02 1e2 1+1 "2, permanently" "2 3" {{
    set rng default
    capture set rngstream `value'
    tellrng `value' gives `=_rc'
}}
foreach name in default mt64 kiss32 mt64s {{
    set rng `name'
    tellrng `name'
    set rngstream 5
    tellrng `name' and a stream
    set rng `name'
    tellrng `name' after a stream
}}
set rngstream 6
set seed 123
tellrng seed
local state = c(rngstate)
capture set rngstate `state'
tellrng own state gives `=_rc'
set rng default
capture set rngstate `state'
tellrng state of a stream gives `=_rc'
local state = c(rngstate)
set rngstream 7
capture set rngstate `state'
tellrng state of mt64 gives `=_rc'
set rng default
version 13: set rngstream 8
tellrng set by version 13
set rng default
version 15: set rngstream 9
tellrng set by version 15
version 13
tellrng version 13
set rng default
tellrng version 13 and the default
set rngstream 10
tellrng version 13 and a stream
version 19
tellrng version 19
* @OBSERVE
"#
    );
    check("rngstream_and_the_generator_in_use", &script);
}

#[test]
fn a_generator_holds_until_the_program_ends() {
    let script = format!(
        r#"{TELL}
program define usestream
    set rngstream 2
    tellrng within
end
program define usestream13
    version 13
    usestream
    tellrng within 13
end
program define usemt64
    set rng mt64
    tellrng within
end
program define stopsearly
    set rngstream 3
    exit 459
end
program define nestedones
    set rng kiss32
    usestream
    tellrng between
end
program define forgroups, byable(recall)
    set rngstream 4
end
program define keepsorted, sortpreserve
    set rngstream 5
end
program define returns, rclass
    set rngstream 6
    return scalar a = 1
end
foreach command in usestream usestream13 usemt64 stopsearly nestedones keepsorted returns {{
    foreach before in "rng default" "rng kiss32" "rngstream 9" {{
        set `before'
        capture `command'
        tellrng `command' after `before'
    }}
}}
set rng default
generate byte half = _n > 40
bysort half: forgroups
tellrng by
version 13: usestream
tellrng version 13
capture noisily quietly usestream
tellrng prefixes
do inner.do
tellrng do
quietly run inner.do
tellrng run
include inner.do
tellrng include
set rng default
if 1 {{
    capture {{
        set rngstream 8
        error 5
    }}
}}
tellrng blocks
set rng default
mata: stata("set rngstream 11")
tellrng mata
clear programs
scalar cleared = "`c(rng)' `c(rngstream)'" == "mt64s 11"
quietly replace told = string(cleared) in 80
* @OBSERVE
"#
    );
    check("a_generator_holds_until_the_program_ends", &script);
}

/// The normal generators go on where they were, whatever the seed of the streams.
#[test]
fn draws_before_and_after_a_stream() {
    let script = r#"
clear all
program define setstream
    set rngstream 2
    set seed 77
end
program define setmt64
    set rng mt64
    set seed 5
end
quietly set obs 12
generate double u = .
local i = 0
foreach name in default mt64 kiss32 {
    set rng `name'
    set seed 123
    quietly replace u = runiform() in `=`i' + 1'
    set rngstream 2
    set seed 99
    set rng `name'
    quietly replace u = rnormal() in `=`i' + 2'
    setstream
    quietly replace u = runiform() in `=`i' + 3'
    mata: st_store(`i' + 4, "u", runiform(1, 1))
    local i = `i' + 4
}
set rng default
set rngstream 3
setmt64
generate str8 now = c(rng)
generate g = mod(_n, 3)
set sortseed 5
generate id = _n
sort g
bysort g: generate at = _n
set rng default
generate z = runiform()
* @OBSERVE
"#;
    check("draws_before_and_after_a_stream", script);
}

/// Every way to draw stops instead of taking the numbers of the normal generator, and the data
/// stay as they were.
#[test]
fn draws_from_a_stream_are_refused() {
    let commands = [
        "generate z = runiform()",
        "generate z = uniform()",
        "generate double z = rnormal()",
        "generate z = rnormal(1, 2)",
        "generate z = runiform(2, 3)",
        "generate z = runiformint(1, 9)",
        "generate z = rgamma(2, 1)",
        "generate z = rbinomial(9, .3)",
        "generate z = rpoisson(3)",
        "generate z = x + 2 * runiform()",
        "generate z = cond(x > 0, runiform(), 0)",
        "generate z = sum(runiform())",
        "generate z = 1 if runiform() < .5",
        "generate str9 z = string(runiform())",
        "bysort g: generate z = runiform()",
        "by g, sort: generate z = 1 if runiform() < .5",
        "replace x = runiform()",
        "replace x = runiform() if g == 1",
        "replace x = 1 if rnormal() > 0",
        "forvalues i = 1/3 {\nreplace x = runiform()\n}",
        "local v x\nforeach i in 1 2 {\nquietly replace `v' = runiform()\n}",
        "drop if runiform() < .5",
        "keep if rnormal() < .5",
        "count if runiform() < .5",
        "summarize x if runiform() < .5",
        "regress y x if runiform() < .9",
        "display runiform()",
        "scalar s = rnormal()",
        "local u = runiform()",
        "display `=runiform()'",
        "matrix M = J(2, 2, runiform())",
        "matrix M = matuniform(2, 2)",
        "if runiform() < .5 display 1",
        "while runiform() < .5 {\ndisplay 1\n}",
        "assert runiform() < .5",
        "egen z = mean(runiform())",
        "egen z = rank(runiform())",
        "mata: runiform(2, 1)",
        "mata: rnormal(2, 1, 0, 1)",
        "mata: runiformint(2, 1, 1, 9)",
        "mata: rgamma(2, 1, 2, 1)",
        "mata: rdiscrete(2, 1, (.5 \\ .5))",
        "mata: jumble(1::9)",
        "mata: unorder(9)",
        "mata: uniform(2, 1)",
        "mata:\nrseed(5)\nfor (i = 1; i <= 3000; i++) u = runiform(1, 1)\nend",
        "bsample",
        "bsample, strata(g)",
        "sample 50",
        "sample 2, count by(g)",
        "drawnorm z",
        "drawnorm z, n(20) clear",
        "bootstrap r(mean), reps(3): summarize y",
        "bootstrap, reps(3) seed(5): regress y x",
        "regress y x, vce(bootstrap, reps(3))",
        "logit b x, vce(bootstrap, reps(3))",
        "bsqreg y x, reps(3)",
        "permute y _b, reps(3): regress y x",
        "simulate r(a), reps(3): onedraw",
        "simulate r(a), reps(3) seed(5): onedraw",
        "onedraw",
        // Only a later run draws.
        "simulate r(a), reps(4): latedraw",
        "jackknife r(a): latedraw",
        "statsby r(a), by(g) clear: latedraw",
        "permute y r(a), reps(3): latedraw",
        "statsby r(n_matched), by(late) clear: cem one, treatment(t) k2k",
        "onlyif if runiform() < .5",
        "cem x, treatment(b) k2k",
        "mi impute regress m x, add(1)",
        "mi impute pmm m x, add(1) knn(3)",
        "mi impute logit mb x, add(1) force",
        "mi impute ologit mb x, add(1) force",
        "mi impute mlogit mb x, add(1) force",
        "mi impute mvn m mb = x, add(1) force",
        "mi impute chained (regress) m (logit) mb = x, add(1) force",
    ];
    for version in ["19", "13"] {
        for command in commands {
            let mi = match command.starts_with("mi ") {
                true => "mi set wide\nmi register imputed m mb\n",
                false => "",
            };
            let setup = format!(
                "program define onedraw, rclass\nreturn scalar a = runiform()\nend\n\
                 scalar calls = 0\nprogram define latedraw, rclass\nsyntax [if] [in]\n\
                 scalar calls = calls + 1\nif calls < 3 return scalar a = calls\n\
                 else return scalar a = runiform()\nend\n\
                 program define onlyif\nsyntax [if]\ncount `if'\nend\n\
                 version {version}\nset obs 40\ngenerate g = mod(_n, 4)\ngenerate b = _n > 15\n\
                 generate x = mod(_n * 7, 11)\ngenerate late = _n > 20\n\
                 generate one = 1\ngenerate t = mod(_n, 2) | late & _n > 30\ngenerate y = x + mod(_n * 5, 13)\n\
                 generate m = y if g\ngenerate byte mb = mod(_n, 3) == 1 if g\n{mi}"
            );
            let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
            // It works from the normal generator, so it is the stream that stops it.
            let normal = session.run_script(&format!("{setup}{command}\n"));
            assert!(
                normal.as_ref().map_or_else(|e| e.rc() == 9, |_| true),
                "{version} {command}: {normal:?}"
            );
            let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
            session
                .run_script(&format!("{setup}set rngstream 2\nset seed 5\n"))
                .unwrap();
            let rows = session.dataset().n_obs();
            let error = session.run_script(&format!("{command}\n")).unwrap_err();
            assert_eq!(error.rc(), 199, "{version} {command}: {error}");
            let text = error.to_string();
            assert!(text.contains("set rng default"), "{command}: {text}");
            assert_eq!(session.dataset().n_obs(), rows, "{command}");
            assert!(session.dataset().variable("y").is_some(), "{command}");
            session.run_script("set rng default\n").unwrap();
            session.run_script("display runiform()\n").unwrap();
        }
    }
}

/// A do-file that sets a stream and draws nothing runs to its end. `sort` has random numbers of its
/// own, which don't depend on the stream.
#[test]
fn a_stream_without_draws() {
    let script = r#"
clear all
set rngstream 12
set seed 4
quietly set obs 16
generate g = mod(_n * 7, 3)
generate x = mod(_n * 13, 7)
generate y = x + mod(_n * 11, 7)
generate id = _n
generate byte high = y > 5
set sortseed 3
sort g
generate first = id
bysort x: generate second = _n
gsort -g
generate third = id
jackknife _b, nodots: regress y x
generate double se = _se[x]
probit high x
generate double b = _b[x]
duplicates drop g x, force
mata: st_numscalar("total", sum(st_data(., "x")))
generate total = total
* @OBSERVE
"#;
    check("a_stream_without_draws", script);
}

/// Stata reads these expressions without drawing from them, or draws from the normal generator.
#[test]
fn expressions_without_draws_under_a_stream() {
    let script = r#"
clear all
program define switches
    syntax [if]
    set rng default
    count `if'
end
quietly set obs 8
generate x = _n
generate m = 2 * x + 1
set seed 5
set rngstream 2
replace x = runiform() if 0
generate none = runiform() if x < 0
egen ranked = rank(runiform()) if 0
egen middle = median(runiform()) if x < 0
switches if runiform() < .5
generate counted = r(N)
preserve
drop if x > 0
generate z = rnormal()
replace x = runiform()
restore
mi set wide
mi register imputed m
foreach method in "regress m x" "pmm m x, knn(3)" "mvn m = x" "chained (regress) m = x" {
    mi impute `method' `=cond(strpos("`method'", ","), "", ",")' add(1)
}
generate imputations = `_dta[_mi_M]'
set rng default
generate after = runiform()
char _dta[_mi_update]
* @OBSERVE
"#;
    check("expressions_without_draws_under_a_stream", script);
}
