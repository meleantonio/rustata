//! Clean-room synthetic parity tests for the base levels of lists with single levels (`2.g`,
//! `2.g##i.h`), above all those that `fvset base` names.
//!
//! In Stata 19.5 `fvrevar` and what calls it (`xtreg`, `mixed`, `tobit`, `margins`) change the rule
//! for the rest of the session: a base of `fvset` that no term lists is forgotten. The cases here
//! have such a command only as their last one, and so compare the rule of a fresh session.

use std::fmt::Write as _;

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

const DATA: &str = r#"clear all
set obs 120
gen byte g = 1 + mod(_n, 4)
replace g = 3 if mod(_n, 11) == 0
gen byte h = 1 + mod(_n, 3)
replace h = 2 if mod(_n, 7) == 0
gen double x = mod(11 * _n, 23) + 0.1 * _n
gen double z = mod(7 * _n, 19) + 0.05 * _n
gen double w = mod(5 * _n, 17) + 0.3 * mod(_n, 4)
gen double y = 2 + 1.3 * x + 3 * (g == 2) + 1.7 * (g == 3) * x - 2 * (h == 2) + 0.2 * mod(_n, 7)
gen byte d = mod(7 * _n + 3 * g, 5) < 2
gen byte t = ceil(_n / 10)
gen byte s = 1 + mod(_n - 1, 10)
quietly xtset t s
quietly svyset t
generate double error = 1 + mod(_n, 3) / 4
quietly meta set y error
generate byte half = _n > 60
sort half t s
program define bias, eclass
    quietly meta bias `0', egger
    tempname b V
    matrix `b' = r(beta1)
    matrix `V' = r(se)^2
    foreach side in "colnames `b'" "colnames `V'" "rownames `V'" {
        matrix `side' = x
    }
    ereturn post `b' `V'
end
tempname fits
tempfile found
postfile `fits' str244 names double x using `found'
"#;

/// Fit each list with each base, and keep the names in `e(b)` and the slope of `x` with its error.
fn compare(name: &str, bases: &[&str], commands: &[&str], lists: &[&str]) {
    let mut script = DATA.to_string();
    for base in bases {
        for list in lists {
            for command in commands {
                script.push_str("fvset clear g h\n");
                for one in base.split_terminator(',') {
                    let _ = writeln!(script, "fvset base {one}");
                }
                let line = command.replace('@', list);
                let _ = write!(
                    script,
                    "capture {line}
if _rc post `fits' (\"`=_rc'\") (.)
else {{
    local names : colfullnames e(b)
    post `fits' (\"`e(df_m)': `names'\") (_b[x] + _se[x])
}}
"
                );
            }
        }
    }
    script.push_str("postclose `fits'\nuse `found', clear\nereturn clear\n");
    let case = DiffCase::new(name, script)
        .compare_dataset(true)
        .tolerances(1e-7, 1e-6);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} parity failed: {e:?}"));
}

const LISTS: &[&str] = &[
    "2.g x",
    "1.g 3.g x",
    "2.g##i.h x",
    "x 1.g#c.x 2.g#c.x",
    "2.g ib(first).g#c.x x",
    "2.g i.g#c.x x",
    "3.g i.g#i.h x",
    "2.g x 1.g#c.x",
    "i.g x 2.g#c.x",
    "2.g#i.h 3.g#1.h x",
    "2.g 3.g ib(last).g#c.x x",
];

/// `fvset base #` adds its level to a main effect of single levels, whether it is there or not.
#[test]
fn fvset_base_beside_single_levels() {
    let bases = ["", "2 g", "7 g"];
    compare("single_levels_fvset_base", &bases, &["regress y @"], LISTS);
    let lists = ["2.g##i.h x", "2.g i.g#c.x x", "1.g 3.g x"];
    compare(
        "single_levels_fvset_last",
        &["last g", "2 g,2 h"],
        &["regress y @"],
        &lists,
    );
}

/// Below version 15 of the user all terms run through the levels that any of them lists.
#[test]
fn single_levels_below_version_15() {
    let commands = ["version 14.2: regress y @"];
    compare(
        "single_levels_old_version",
        &["", "2 g", "7 g"],
        &commands,
        &[LISTS, &["ib3.g##c.x 2.g", "i.g ib3.g#c.x 2.g x"]].concat(),
    );
}

/// `2b.g##i.h` has a cell of the base only where another term came first, and for `regress` only.
/// Two bases for one variable are an error, also where they are the same level.
#[test]
fn typed_bases_beside_single_levels() {
    let lists = [
        "2b.g##i.h x",
        "2b.g i.h 2b.g#i.h x",
        "i.g##c.x 2b.g##i.h",
        "3.g 2b.g##i.h x",
        "ib(first).g ib1.g#c.x x",
        "4.g ib2.g ib3.g#c.x x",
        "4.g o2.g ib(last).g#c.x x",
    ];
    let commands = ["regress y @", "logit d @", "version 14: regress y @"];
    compare("single_levels_typed_base", &[""], &commands, &lists);
}

/// The base that `ib(last).g` chooses has no cells in interactions where the sample lacks it.
/// `svy: regress`, `meta regress` and `stepwise` take `2b.g##i.h` as `regress` does, but
/// `meta bias` does not, nor does `regress` with `by`, `vce(jackknife)` or `vce(bootstrap)`. The fits of `stepwise` do not get the base of `fvset`.
#[test]
fn absent_bases_and_commands_like_regress() {
    compare(
        "single_levels_absent_base",
        &["", "2 g"],
        &["regress y @ if g != 4"],
        &["2.g 4.g ib(last).g#c.x x", "2.g 4.g ib(freq).g#i.h x"],
    );
    let commands = [
        "stepwise, pr(.9): regress y (@)",
        "stepwise, pr(.9): poisson t (@)",
        "svy: regress y @",
        "svy: logit d @",
        "meta regress @",
        "bias @",
        "by half: regress y @",
        "regress y @, vce(jackknife)",
        "regress y @, vce(bootstrap, reps(4) seed(1))",
    ];
    compare(
        "single_levels_like_regress",
        &["2 g"],
        &commands,
        &["2.g##i.h x", "o2.g##i.h 2b.g##i.h x", "2.g 3.g x"],
    );
}

#[test]
fn single_levels_in_other_commands() {
    let commands = [
        "areg y @, absorb(d)",
        "logit d @",
        "glm y @",
        "poisson t @",
        "ivregress 2sls y @ (z = w)",
        "qreg y @",
        "version 14: areg y @, absorb(d)",
    ];
    let lists = ["1.g 3.g x", "2.g##i.h x", "2.g i.g#c.x x"];
    compare("single_levels_commands", &["2 g"], &commands, &lists);
    for (name, command) in [
        ("single_levels_xtreg", "xtreg y @, fe"),
        ("single_levels_tobit", "tobit y @, ll(8)"),
        ("single_levels_mixed", "mixed y @ || t:"),
    ] {
        compare(name, &["2 g"], &[command], &["1.g 3.g x"]);
    }
    let command = "stepwise, pr(.9) lockterm1: regress y (c.z#c.z) (@)";
    compare("single_levels_locked", &["2 g"], &[command], &["2.g 3.g x"]);
}

/// A fit that `stepwise` has made has no base of `fvset`. The same words outside of it have one.
#[test]
fn fits_after_those_of_stepwise() {
    let commands = [
        "stepwise, pr(.9999): regress y (@)",
        "quietly regress y @",
        "stepwise, pr(.9999): logit d (@)",
        "quietly logit d @",
    ];
    let lists = ["3.g x", "1.g 3.g x"];
    compare("single_levels_after_stepwise", &["2 g"], &commands, &lists);
}

/// A level swallows a base of its own variable (`2.g#ib3.g`, `ib(last).(2.g)`). For Stata the list
/// names that base all the same: `fvset base` changes nothing, and another base is r(198).
#[test]
fn bases_that_a_level_swallows() {
    let lists = "2.g#ib3.g x; ib(last).(2.g) x; ibn.(2.g) x; 2.(ib3.g) x; 2.(ib2.g) x; 2.(ib3.g##c.x); \
        2.(ib3.g#h) x; ib(last).(2.g 3.g) x; ib(last).(2.g##h) x; ib(last).(2b.g) x; o3.(2.g) x; \
        o1.(2.g) x; 2.g#ib3.g 4.g x; 2.g#ib(last).g 3.g x; 2.g#ib3.g i.g#c.x x; \
        2.g#ib3.g 3.g 4.g x; 2.g#ib3.g#2.h 3.h x; 2.g#ib3.g ib2.g x; ibn.(g#c.x 2.g) x; \
        ib(last).(2.g) i.g#c.x x; ib(last).(2.g) 3b.g x; ib(last).(2.g) ib(last).(3.g) x; \
        ibn.(2.g) 3.g 4.g x; ib(last).(2.g#c.x) 3.g 4.g x; ib(last).(2.g#c.x) 3.g#c.x x; \
        2.g#ib3.g#c.x 3.g#c.x x; 2.g#ib(last).g o3.g 4.g x; ib(last).(2.g) o4.g x; \
        ib(last).(2.g#c.x) i.g#c.x x; ib3.(2.g#h) x; ib3.(2.g#2.h) x; ib3.g#2.g x; \
        ib3.g#2.g 4.g x; ib3.g#2.g 4.g#c.x x";
    let lists: Vec<&str> = lists.split("; ").collect();
    let (fit, old) = (["regress y @"], ["version 14: regress y @"]);
    compare("single_levels_swallowed", &["2 g"], &fit, &lists);
    compare("single_levels_swallowed_old", &["2 g"], &old, &lists);
    let run = "ib3.g##(2.g#c.x) x; ib3.g##2.g##c.x; i.(3b.g ib3.g#2.g 4.g#c.x) x";
    let run: Vec<&str> = run.split("; ").collect();
    compare("single_levels_grouped", &[""], &fit, &run);
    // Stata adds cells of level 3 to these interactions, or drops cells that are kept here.
    let mut session = rustata_kernel::session::StataSession::new(std::env::temp_dir());
    let data = "set obs 60\ngenerate g = 1 + mod(_n, 4)\ngenerate x = mod(_n * 7, 11)\n";
    session.run_script(data).unwrap();
    let stop = "ib3.g#2.g#c.x; (ib3.g#2.g)##c.x; 2.(ib3.g#o2.x); 2o.g#ib3.g; 2.g##(ib3.g#c.x)";
    for list in stop.split("; ") {
        let refusal = session.run_script(&format!("fvset base 2 g\nregress x {list}\n"));
        assert_eq!(refusal.unwrap_err().rc(), 199, "{list}");
    }
}
