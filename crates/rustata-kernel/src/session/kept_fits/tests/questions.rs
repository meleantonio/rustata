//! Everything that an expression in a fit, or in `margins`, can ask the session: the answer changes
//! between two runs of the same command, and the second one must not get the results of the first.
//!
//! Each fit that is put back is computed as well and compared, so these tests only have to run them.

use std::collections::BTreeSet;
use std::path::Path;

use super::{finds, run, session, why_not};
use crate::runtime::expr::eval_scalar_expr;
use crate::session::{StataScalar, StataSession};

/// What changes a value of `c()`. The names stand together if the same statements change them all.
const CHANGED_BY: [(&str, &str); 58] = [
    ("N", "drop in 400"),
    ("obs_t", "drop in 51/400"),
    ("k width", "generate extra = 1"),
    ("version", "version 14"),
    ("userversion", "version 14, user"),
    ("seed rngstate", "set seed 1"),
    ("matsize", "set matsize 500"),
    ("maxvar", "set maxvar 6000"),
    ("maxiter", "set maxiter 77"),
    ("emptycells", "set emptycells drop"),
    ("niceness", "set niceness 6"),
    ("segmentsize", "set segmentsize 64m"),
    ("max_memory", "set max_memory 9g"),
    ("rmsg", "set rmsg on"),
    ("trace", "set trace on"),
    ("matastrict", "set matastrict on"),
    ("matadebug", "set matadebug on"),
    ("matafavor", "set matafavor speed"),
    ("cformat", "set cformat %9.2f"),
    ("pformat", "set pformat %5.2f"),
    ("sformat", "set sformat %7.1f"),
    ("logtype", "set logtype text"),
    ("rustata_prefer_ado", "set rustata_prefer_ado on"),
    (
        "rustata_native_community",
        "set rustata_native_community on",
    ),
    ("processors", "set processors 1"),
    ("frame frames", "frame rename default other"),
    ("frames", "frame create another"),
    ("level", "set level 80"),
    ("type", "set type double"),
    ("sysdir_plus", "sysdir set PLUS \"/tmp/one\""),
    ("sysdir_personal", "sysdir set PERSONAL \"/tmp/one\""),
    ("sysdir_oldplace", "sysdir set OLDPLACE \"/tmp/one\""),
    ("adopath", "adopath + \"/tmp/one\""),
    ("varabbrev", "set varabbrev off"),
    ("checksum", "set checksum on"),
    ("graphics", "set graphics off"),
    ("changed", "replace z = 7 in 1"),
    ("filename filedate", "save other, replace"),
    ("rc", "capture error 77"),
    ("pwd", "capture mkdir below\ncd below"),
    ("linesize", "set linesize 100"),
    ("sortseed sortrngstate", "set sortseed 48"),
    ("sortseed", "sort g"),
    ("rng rng_current", "set rng kiss32"),
    (
        "macrolen cmdlen max_k_theory max_k_current",
        "set maxvar 6000",
    ),
    ("scheme", "set scheme s2mono"),
    ("httpproxy", "set httpproxy on"),
    ("matalnum", "set matalnum on"),
    ("matamofirst", "set matamofirst on"),
    ("mataoptimize", "set mataoptimize off"),
    ("matacache", "set matacache 3000"),
    ("rngstream", "set rngstream 2"),
    ("timeout1", "set timeout1 31"),
    ("timeout2", "set timeout2 181"),
    ("tracedepth", "set tracedepth 5"),
    ("rmsg_time", "set rmsg on"),
    ("noisily", QUIETLY),
    ("seed rngstate", "generate double drawn = runiform()"),
];

/// In place of a statement: the second run is a quiet one.
const QUIETLY: &str = "<quietly>";

/// The values of `c()` that no statement changes, and at the end the two that change by themselves.
const THE_SAME: &str = "pi maxbyte minbyte maxint minint maxlong minlong maxfloat minfloat \
    maxdouble mindouble processors_max processors_lic processors_mach MP stata_version born_date \
    flavor edition edition_real SE bit os osdtl machine_type byteorder hostname username mode \
    console more alpha ALPHA Mons Months Wdays Weekdays epsdouble smallestdouble epsfloat \
    max_N_theory dp dirsep tmpdir version_rng copycolor locale_ui lstretch showbaselevels \
    maxstrvarlen maxstrlvarlen maxvlabellen namelenchar namelenbyte eqlen max_macrolen max_cmdlen \
    max_N_current max_width_theory max_width_current min_matsize max_matsize max_matdim \
    max_it_cvars max_it_fvars min_memory max_preservemem maxdb virtual linegap scrollbufsize \
    varlabelpos adosize clevel docx_maxtable dtascomplevel dyndoc_version fvwrap httpproxyport \
    coeftabresults collect_double collect_warn dots fvbase fvlabel iterlog logmsg traceexpand \
    traceindent tracesep docx_hardbreak docx_paramode httpproxyauth netdebug tracenumber charset \
    collect_label sortmethod fvtrack fvwrapon printcolor \
    showemptycells showomitted tracehilite pagesize searchdefault sysdir_stata sysdir_base sysdir_site current_date current_time";

/// Other questions: what has to be there, the question, and what changes the answer.
const QUESTIONS: [[&str; 3]; 48] = [
    ["", "_rc", "capture error 77"],
    ["", "_N", "drop in 400"],
    ["", "_caller()", "version 14"],
    ["scalar s = 1", "s", "scalar s = 0"],
    ["scalar s = 1", "scalar(s)", "scalar s = 0"],
    ["scalar s = \"a\"", "(s == \"a\")", "scalar s = \"b\""],
    ["matrix M = (1, 1)", "el(M, 1, 1)", "matrix M = (0, 1)"],
    [
        "matrix M = (1, 1)",
        "el(M, 1, 1 + (_n > 200))",
        "matrix M = (0, 1)",
    ],
    ["matrix M = (1, 1)", "M[1, 1]", "matrix M = (0, 1)"],
    ["matrix M = (1)", "rowsof(M)", "matrix M = (1 \\ 1)"],
    ["matrix M = (1)", "det(M)", "matrix M = (2)"],
    ["matrix M = (1)", "trace(M)", "matrix M = (2)"],
    ["matrix M = (1)", "diag0cnt(M)", "matrix M = (0)"],
    [
        "matrix M = (1)",
        "issymmetric(M)",
        "matrix M = (1, 2 \\ 3, 4)",
    ],
    ["matrix M = (1)", "matmissing(M)", "matrix M = (.)"],
    [
        "matrix M = (1)\nmatrix colnames M = a",
        "colnumb(M, \"a\")",
        "matrix colnames M = b",
    ],
    ["summarize x1", "(r(mean) < 1)", "summarize year"],
    ["summarize x1", "r(N)", "summarize x1 in 1/9"],
    ["", "e(N)", "change_e"],
    ["", "(e(vce) == \"oim\")", "change_e"],
    ["", "(e(rmse) < .)", "add_to_e"],
    ["", "has_eprop(V)", "add_to_e"],
    ["", "e(sample)", "replace d = 1 - d in 1/9"],
    ["", "_b[x1]", "change_e"],
    ["", "_se[x1]", "change_e"],
    ["", "_b[_cons]", "change_e"],
    ["", "(colsof(e(b)) > 5)", "regress y x1"],
    ["", "el(e(b), 1, 1 + (_n > 200))", "regress y x1"],
    [
        "logit d x1 x2 i.g\nmargins",
        "(el(r(table), 1, 1) < 1)",
        "margins, predict(xb)",
    ],
    ["", "(\"`e(cmd)'\" == \"logit\")", "regress y x1"],
    ["set_s 1", "(s(a) == \"1\")", "set_s 2"],
    [
        "capture erase new.dta",
        "fileexists(\"new.dta\")",
        "save new, replace",
    ],
    ["", "strlen(regexs(1))", "display regexm(\"ab\", \"(b)\")"],
    [
        "",
        "regexm(name, \"n[12]\")",
        "display regexm(\"ab\", \"(b)\")",
    ],
    ["", "runiform()", "set seed 1"],
    ["", "rnormal()", "set seed 1"],
    ["", "runiform()", "set rng kiss32"],
    ["", "runiform()", "set rngstream 2"],
    ["set rngstream 2", "runiform()", "set rng default"],
    ["", "(date(\"3/2/1999\", \"mdy\") < .)", "version 9"],
    [
        "version 9",
        "(date(\"3/2/1999\", \"mdy\") < .)",
        "version 10",
    ],
    ["", "now()", ""],
    ["", "today()", ""],
    ["", "_by()", ""],
    ["", "_byindex()", ""],
    ["", "_byn1()", ""],
    ["", "_byn2()", ""],
    ["", "_bylastcall()", ""],
];

/// Where a question can stand, with `?` in its place.
const IN_FITS: [&str; 5] = [
    "logit d x1 x2 if x2 > (?) / 2",
    "logit d x1 x2 [iw = 1 + (x2 > (?))]",
    "logit d x1 x2 [fw = 1 + (x2 > (?))] if g > 1",
    "xtreg y x1 if x2 > (?) / 2, fe",
    "stcox x1 if x2 > (?) / 2",
];
const IN_MARGINS: [&str; 5] = [
    "margins if x2 > (?) / 2, dydx(x1)",
    "margins [aw = 1 + (x2 > (?))]",
    "margins, expression(predict(xb) + (?) / 2)",
    "margins, exp(predict(pr) * (1 + (x2 > (?))))",
    "margins g if x2 > (?) / 2, subpop(if x1 > (?) - 3)",
];
const FIT: &str = "logit d x1 x2 i.g";

/// The names that a `match` in `source` knows after `start`, whose arms have `margin` before them.
fn names_of(source: &str, start: &str, margin: &str) -> BTreeSet<String> {
    let (_, body) = source.split_once(start).expect(start);
    let arms = body.lines().skip(1);
    let end = format!("{margin}_ =>");
    let other = format!("{margin}other =>");
    let arms = arms.take_while(|line| !line.starts_with(&end) && !line.starts_with(&other));
    let heads = arms.filter_map(|line| {
        let head = line.strip_prefix(margin)?;
        // Long patterns go on in the next line.
        head.starts_with(['"', '|'])
            .then(|| head.split("=>").next())?
    });
    let names = heads.flat_map(|head| head.split('|'));
    let names = names.map(|name| name.trim().trim_matches('"').to_string());
    names.filter(|name| !name.is_empty()).collect()
}

/// A session with what the questions need, and a folder that goes with it.
fn with_folder(folder: &Path, before: &str) -> StataSession {
    let mut session = session();
    session.set_working_directory(folder);
    run(
        &mut session,
        "program add_to_e, eclass\nereturn scalar rmse = 1\nereturn local properties b\nend\n\
        program set_s, sclass\nsreturn local a `1'\nend\n\
        matrix M = (1, 1)\nscalar s = 1\nsave start, replace\nuse start, clear\nxtset firm year\n\
        stset t, failure(fail)\nsave start, replace",
    );
    run(&mut session, before);
    session
}

/// Runs `fit`, `change`, and `fit` again, and `margins` with the estimates of both.
fn ask(folder: &Path, before: &str, question: &str, change: &str) {
    let places = IN_FITS.iter().chain(&IN_MARGINS);
    for place in places {
        let command = place.replace('?', question);
        let mut session = with_folder(folder, before);
        // `d` is another one after some changes, and then the fit is, too.
        run(&mut session, FIT);
        run(&mut session, before);
        // An error is one with both ways.
        let _ = session.run_script(&command);
        if change == QUIETLY {
            let _ = session.run_script(&format!("quietly {{\n{command}\n}}"));
            continue;
        }
        run(&mut session, change);
        let _ = session.run_script(&command);
        run(&mut session, FIT);
        let _ = session.run_script(&command);
    }
}

fn answer(session: &StataSession, question: &str) -> StataScalar {
    eval_scalar_expr(session, question).unwrap_or_else(|error| panic!("{question}: {error}"))
}

#[test]
fn the_places_of_the_questions_are_read() {
    let folder = tempfile::tempdir().unwrap();
    for place in IN_FITS.iter().chain(&IN_MARGINS) {
        let mut results = BTreeSet::new();
        for number in ["0", "1"] {
            let mut session = with_folder(folder.path(), "");
            run(&mut session, FIT);
            let command = place.replace('?', number);
            run(&mut session, &command);
            assert!(finds(&mut session, &command), "{command}");
            let results_of = match command.starts_with("margins") {
                true => session.r_returns(),
                false => session.e_returns(),
            };
            results.insert(format!("{:?}", results_of.get_matrix("b")));
        }
        assert_eq!(results.len(), 2, "{place}");
    }
}

/// Each value of `c()` that the source knows is changed between two runs.
#[test]
fn no_value_of_c_is_too_old() {
    let glue = include_str!("../../../commands/data_glue/misc.rs");
    let spine = include_str!("../../../runtime/ado_spine.rs");
    let expr = include_str!("../../../runtime/expr.rs");
    let settings = include_str!("../../../runtime/system_settings.rs");
    let mut names = names_of(glue, "fn c_setting(", "        ");
    names.append(&mut names_of(spine, "fn c_value(", "        "));
    names.append(&mut names_of(settings, "Some(match name {", "        "));
    names.append(&mut names_of(
        expr,
        "\"c\" => {\n            let val = match inner {",
        "                ",
    ));
    let known = CHANGED_BY.iter().flat_map(|(names, _)| names.split(' '));
    let known: BTreeSet<String> = (known.chain(THE_SAME.split_whitespace()))
        .map(str::to_string)
        .collect();
    assert_eq!(names, known, "each value needs a change here");

    std::thread::scope(|scope| {
        for part in CHANGED_BY.chunks(CHANGED_BY.len().div_ceil(8)) {
            scope.spawn(move || {
                for (names, change) in part {
                    for name in names.split(' ') {
                        let folder = tempfile::tempdir().unwrap();
                        let mut session = with_folder(folder.path(), "");
                        let of_c = format!("c({name})");
                        let before = answer(&session, &of_c);
                        let question = match &before {
                            StataScalar::String(text) => format!("({of_c} == \"{text}\")"),
                            StataScalar::Float(number) => format!("({of_c} == {number})"),
                            StataScalar::Missing(_) => format!("({of_c} >= .)"),
                        };
                        if *change == QUIETLY {
                            session.set_output_enabled(false);
                        } else {
                            run(&mut session, change);
                        }
                        // The date of a file has no seconds.
                        let is_new = answer(&session, &of_c) != before;
                        assert!(is_new || *name == *"filedate", "{of_c}: {change}");
                        ask(folder.path(), "", &question, change);
                    }
                }
            });
        }
    });
}

#[test]
fn no_other_answer_is_too_old() {
    std::thread::scope(|scope| {
        for questions in QUESTIONS.chunks(QUESTIONS.len().div_ceil(8)) {
            scope.spawn(move || {
                for [before, question, change] in questions {
                    let folder = tempfile::tempdir().unwrap();
                    ask(folder.path(), before, question, change);
                }
            });
        }
    });
}

/// The clock goes on by itself.
#[test]
fn a_fit_that_asks_for_the_time_is_not_kept() {
    let folder = tempfile::tempdir().unwrap();
    for question in [
        "(c(current_time) != \"\")",
        "(c(current_date) != \"\")",
        "(now() > 0)",
        "(today() > 0)",
    ] {
        for place in IN_FITS.iter().chain(&IN_MARGINS) {
            let mut session = with_folder(folder.path(), "");
            run(&mut session, FIT);
            let command = place.replace('?', question);
            for _ in 0..2 {
                assert!(!finds(&mut session, &command), "{command}");
                assert!(why_not(&session).is_some(), "{command}");
            }
        }
    }
}

/// A program knows whether it runs with `by`, and for which group.
#[test]
fn a_program_that_is_called_by_groups_fits_anew() {
    for question in ["_by()", "_byindex()", "_byn1()", "_byn2()", "_bylastcall()"] {
        for place in IN_FITS.iter().chain(&IN_MARGINS) {
            let command = place.replace('?', &format!("mod({question}, 3)"));
            for kind in ["onecall", "recall"] {
                let mut session = session();
                run(
                    &mut session,
                    &format!(
                        "sort g firm year\nprogram own, byable({kind})\nquietly {FIT}\n\
                        capture noisily quietly {command}\nend\n"
                    ),
                );
                for call in ["own", "by g: own", "own", "by g: own"] {
                    run(&mut session, call);
                }
            }
        }
    }
}
