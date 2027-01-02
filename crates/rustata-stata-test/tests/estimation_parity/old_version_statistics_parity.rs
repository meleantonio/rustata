//! p-values and limits that Stata still computes by its old rules under an old `version`: `nlcom`,
//! `predictnl`, `margins` and `proportion` below version 13, `spearman` below version 18. Every
//! command runs on both sides of its boundary, and under version 19, which must not change.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// `each` runs a command under every version in `$versions`. `line` runs it under the version in
/// force and prints its return code, then for each column of its table the statistic, the p-value,
/// the limits, the degrees of freedom and the critical value.
const TOOLS: &str = r#"
clear
set obs 60
generate byte g = mod(_n, 3) + 1
generate byte h = mod(_n, 2)
generate byte part = cond(h, 1 + (g == 2), 1 + 2 * (g == 3))
generate int firm = ceil(_n / 6)
generate int stratum = ceil(_n / 20)
generate int psu = ceil(_n / 4)
generate double w = 1 + mod(_n, 4)
generate double x = mod(_n * 7, 11) + .25
generate double z = mod(_n * 5, 13) / 3
generate double y = 1 + .3 * x - .2 * z + .5 * (g == 2) + mod(_n * 17, 23) / 6
generate byte d = mod(_n * 13, 17) + x > 12
generate byte cat = mod(_n * 11, 7) > 4
generate byte one = 1
program columns
    args name
    capture confirm matrix r(`name')
    if _rc {
        exit
    }
    tempname T
    matrix `T' = r(`name')
    local rows : rownames `T'
    forvalues j = 1/`=min(4, colsof(`T'))' {
        display "  `: word 3 of `rows''" %10.5f `T'[3, `j'] %9.5f `T'[4, `j'] _continue
        display %11.5f `T'[5, `j'] %11.5f `T'[6, `j'] _continue
        display %5.0f `T'[7, `j'] %8.4f `T'[8, `j']
    }
end
program line
    capture `0'
    display "[" c(version) "] r(" _rc ") df_r " r(df_r)
    if _rc {
        exit
    }
    columns table
    columns table_vs
    capture confirm matrix r(p)
    if !_rc {
        tempname P
        matrix `P' = r(p)
        display "  p" %10.6f `P'[1, colsof(`P')]
        capture confirm matrix r(F)
        display "  F " _rc
        capture confirm matrix r(chi2)
        display "  chi2 " _rc
    }
end
program each
    display `"`0'"'
    foreach v in $versions {
        version `v': line `0'
    }
end
global versions 9 12.1 13 19
"#;

/// Compares what the `commands` print.
fn check(case_id: &str, commands: &str) {
    let script = format!("quietly {{\n{TOOLS}}}\n{commands}\n* @OBSERVE\n");
    let case = DiffCase::new(case_id, script).compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed for {case_id}: {e:?}"));
}

#[test]
fn old_version_nlcom() {
    check(
        "old_version_nlcom",
        r#"
quietly regress y x z i.g
each nlcom _b[x] / _b[z]
each nlcom (a: _b[x]^2) (b: _b[z] * _b[x]), level(90)
each nlcom _b[x]^2, df()
each nlcom _b[x]^2, df(7)
each nlcom _b[x]^2, df(.)
quietly regress y x z, vce(cluster firm)
each nlcom _b[x] / _b[z]
quietly areg y x z, absorb(g)
each nlcom _b[x] / _b[z]
quietly logit d x z
each nlcom _b[x] / _b[z]
quietly svyset psu [pweight = w], strata(stratum)
quietly svy: regress y x z
each nlcom _b[x] / _b[z]
"#,
    );
}

/// A program may post any `e(df_r)`: zero leaves no p-value, a negative one or a missing one the
/// normal distribution.
#[test]
fn old_version_nlcom_after_a_program() {
    check(
        "old_version_nlcom_after_a_program",
        r#"
quietly {
    program own, eclass
        args df
        tempname b V
        matrix `b' = (1.5, 2.5)
        matrix `V' = (.4, .1 \ .1, .3)
        matrix colnames `b' = p q
        matrix colnames `V' = p q
        matrix rownames `V' = p q
        ereturn post `b' `V'
        if "`df'" != "" {
            ereturn scalar df_r = `df'
        }
    end
    program after
        args df
        own `df'
        display "df `df'"
        each nlcom _b[p] / _b[q]
        foreach v in 12.1 13 {
            own `df'
            version `v': line nlcom (r: _b[p] / _b[q]), post
            display "  e(df_r) " e(df_r)
            if "`df'" != "2.5" {
                quietly lincom r
                display "  lincom " %9.6f r(p) " " r(df)
            }
            line nlcom _b[r]^2
        }
    end
}
after 5
after 2.5
after 0
after -2
after .
after
"#,
    );
}

#[test]
fn old_version_predictnl() {
    check(
        "old_version_predictnl",
        r#"
quietly {
    program lines
        display `"`0'"'
        foreach v in $versions {
            capture drop q_*
            version `v': quietly predictnl double q_a = _b[x]^2 * z, p(q_p) ci(q_l q_u) wald(q_w) `0'
            display "`v'" %9.5f q_a[5] %9.5f q_p[5] %9.5f q_l[5] %9.5f q_u[5] %9.4f q_w[5]
        }
    end
}
quietly regress y x z i.g
lines
lines level(90)
drop q_*
version 12: predictnl double q_a = _b[x] * z, p(q_p) ci(q_l q_u)
quietly svyset psu [pweight = w], strata(stratum)
quietly svy: regress y x z
lines
quietly logit d x z
lines
quietly {
    program own, eclass
        args df
        tempname b V
        matrix `b' = (1.5, 2.5)
        matrix `V' = (.4, .1 \ .1, .3)
        matrix colnames `b' = p q
        matrix colnames `V' = p q
        matrix rownames `V' = p q
        ereturn post `b' `V'
        ereturn local cmd own
        ereturn scalar df_r = `df'
    end
    program after
        capture drop q_*
        `0' double q_a = _b[p] * x + _b[q], p(q_p) ci(q_l q_u)
        display %9.5f q_a[5] %9.5f q_p[5] %9.5f q_l[5] %9.5f q_u[5]
    end
}
foreach df in 2.5 0 -2 . .a {
    own `df'
    display "df `df'"
    after version 12.1: predictnl
    after version 13: predictnl
}
"#,
    );
}

#[test]
fn old_version_margins() {
    check(
        "old_version_margins",
        r#"
global versions 12.1 13 19
quietly regress y x z i.g i.h, vce(robust)
each margins, dydx(x)
each margins, dydx(x) level(90)
each margins, dydx(x) df(7)
each margins, dydx(x) df(.)
each margins, eyex(z) at(x = (1 2))
each margins g
each margins r.g
each margins g, contrast(effects)
each margins g, pwcompare(effects)
each margins g, pwcompare(effects) mcompare(bonferroni)
each margins r.g, contrast(effects) mcompare(scheffe)
each margins g, vce(unconditional)
each margins g, nose
each margins, expression(predict(xb)^2)
"#,
    );
}

/// Survey results keep the design degrees of freedom in every version.
#[test]
fn old_version_margins_after_other_models() {
    check(
        "old_version_margins_after_other_models",
        r#"
global versions 12.1 13
quietly areg y x z, absorb(g)
each margins, dydx(x)
quietly tobit y x z, ll(3)
each margins, dydx(x)
quietly xtreg y x z, fe i(firm)
each margins, dydx(x)
each margins, dydx(x) predict(xb)
quietly logit d x z, vce(jackknife)
each margins, dydx(x)
each margins, dydx(x) predict(xb)
quietly svyset psu [pweight = w], strata(stratum)
quietly svy: regress y x z i.g
each margins, dydx(x)
each margins g, vce(unconditional)
each margins g, nose
quietly svy: logit d x z
each margins, dydx(x)
"#,
    );
}

/// What `margins` leaves for others: posted results, a saved data set and the plot.
#[test]
fn old_version_margins_for_later_commands() {
    check(
        "old_version_margins_for_later_commands",
        r#"
quietly {
    program readers
        foreach v in 12.1 13 {
            version 19: quietly regress y x z i.g
            version `v': line margins g, post
            display "  e(df_r) " e(df_r)
            foreach later in 12.1 13 {
                version `later': quietly lincom 1.g - 2.g
                display "  lincom" %10.6f r(p) " " r(df)
                version `later': quietly test 1.g = 2.g
                display "  test" %10.6f r(p) " " r(df_r)
                version `later': line nlcom _b[1.g] / _b[2.g]
                version `later': line margins
            }
        }
    end
    program saved
        foreach v in 12.1 13 {
            foreach what in g "g, pwcompare" r.g {
                preserve
                version 19: quietly regress y x z i.g
                local comma = cond(strpos("`what'", ","), "", ",")
                tempfile file
                version `v': quietly margins `what' `comma' saving(`file')
                quietly use `file', clear
                display "`v' `what'" %9.5f _ci_lb[2] %9.5f _ci_ub[2] %9.5f _pvalue[2]
                restore
            }
            version 19: quietly regress y x z i.g
            version `v': quietly margins g
            line version 13: marginsplot
        }
    end
}
readers
saved
"#,
    );
}

/// The limits follow the version under which the table is shown, not that of the fit.
#[test]
fn old_version_proportion() {
    check(
        "old_version_proportion",
        r#"
global versions 9 12.1 13 19
each proportion cat
each proportion cat, over(h)
global versions 12.1 13
each proportion part, over(h)
each proportion cat, vce(cluster firm)
each proportion cat [fweight = w], level(90)
each proportion cat, percent
each proportion cat, citype(logit)
each proportion cat, citype(normal)
each proportion cat, citype()
each proportion one
each proportion g if _n < 4
foreach v in $versions {
    version `v': quietly bootstrap, reps(5) seed(1): proportion part, over(h)
    display "bootstrap `v'"
    matrix T = r(table)
    forvalues j = 1/`=colsof(T)' {
        display %9.5f T[1, `j'] %9.5f T[2, `j'] %9.5f T[5, `j'] %9.5f T[6, `j']
    }
}
each jackknife: proportion cat
quietly svyset psu [pweight = w], strata(stratum)
each svy: proportion cat
each proportion
quietly version 19: proportion cat, over(h)
each proportion
each proportion, level(80)
each estimates replay
quietly version 9: proportion cat, over(h)
version 19: line proportion
"#,
    );
}

/// Limits with a standard error of zero: the proportion, but missing in surveys and for a group of one
/// row, whatever its weight. The version next to the command under a prefix decides, and a program there always shows the old limits.
#[test]
fn old_version_proportion_under_prefixes() {
    check(
        "old_version_proportion_under_prefixes",
        r#"
quietly {
    generate byte sure = cond(h, cat, 1)
    generate byte never = cond(h, cat, 0)
    generate byte few = cond(_n == 1, 1, cond(_n <= 3, 2, cond(_n <= 8, 3, 4)))
    generate byte most = few < 4 | h
    program limits
        display `"`0'"'
        `0'
        matrix T = r(table)
        forvalues j = 1/`=colsof(T)' {
            display "  " %9.5f T[1, `j'] %9.5f T[5, `j'] %9.5f T[6, `j']
        }
    end
    program show
        version 19: quietly svyset psu [pweight = w], strata(stratum)
        limits quietly `0'
        foreach v in 12.1 13 {
            limits quietly version `v': proportion
            limits quietly version `v': estimates replay
        }
        estimates store kept
        limits quietly version 12.1: estimates replay kept
    end
    program inner
        version 12.1
        proportion `0'
    end
}
show version 12.1: proportion sure, over(h)
show version 12.1: svy: proportion one
show version 13: svy, subpop(if h == 0): proportion sure
show version 12.1: bootstrap, reps(5) seed(1): proportion sure, over(h)
show version 12.1: bootstrap, reps(5) seed(1): proportion never, over(h)
show version 13: jackknife: proportion sure, over(h)
show version 12.1: proportion most, over(few)
show version 13: proportion most [fweight = w], over(few) vce(cluster psu) percent
show version 12.1: jackknife: proportion most if few < 3, over(few)
show version 12.1: bootstrap, reps(5) seed(1) strata(few): proportion most if few < 4, over(few)
show version 12.1: proportion one [fweight = w] in 1
show version 12.1: proportion one in 1/3, vce(cluster psu)
foreach v in 12.1 19 {
    foreach prefix in "jackknife" "bootstrap, reps(5) seed(1)" {
        limits quietly version `v': `prefix': version 19: proportion cat
        limits quietly version `v': `prefix': version 12.1: proportion cat
        limits quietly version `v': `prefix': version 9: version 19: proportion cat
        limits quietly version `v': `prefix': quietly vers 12.1: proportion sure, over(h)
        limits quietly version `v': `prefix': version 12.1: proportion cat, citype(logit)
        limits quietly version `v': `prefix': version 12.1: inner cat
    }
    limits quietly version `v': jackknife: version 12.1, user: proportion cat
    limits quietly version `v': jackknife: version 12.1, user: version 19: proportion cat
    limits quietly version `v': jackknife: version 12.1: version 19, (user): proportion cat
    limits quietly version `v': jackknife: version 12.1: version 19, missing (user): proportion cat
    limits quietly version `v': jackknife: capture version 12.1: version 19,user : prop cat
}
limits quietly version 12.1: jackknife: inner cat
limits quietly version 12.1: jackknife: proportion cat, citype(logit) citype()
generate byte half = mod(_n, 4) < 2
limits quietly version 12.1: proportion half, vce(cluster psu)
limits quietly version 12.1: jackknife: version 19: inner cat
"#,
    );
}

/// The kind of limits that Word tables name, as `StataNow/SE` 19.5 writes it for these commands.
#[test]
fn old_version_limits_in_word_tables() {
    let commands = [
        ("version 12.1: proportion cat", "Normal"),
        ("version 12.1: proportion cat, citype(logit)", "Logit"),
        ("version 12.1: estimates replay", "Normal"),
        ("version 13: estimates replay", "Logit"),
        ("version 12.1: svy: proportion cat", "Normal"),
        ("version 13: estimates replay", "Logit"),
        ("version 13: svy: proportion cat", "Logit"),
        ("version 12.1: estimates replay", "Normal"),
        ("estimates store m", "Normal"),
        ("version 12.1: estimates replay m", "Normal"),
        ("version 12.1: estimates replay m .", "Normal"),
        ("version 13: estimates replay m", "Logit"),
    ];
    let dir = tempfile::tempdir().unwrap();
    let mut script = format!("quietly {{\n{TOOLS}}}\nsvyset psu [pweight = w], strata(stratum)\n");
    script += "putdocx begin\n";
    for (n, (command, _)) in commands.iter().enumerate() {
        script += &format!("{command}\nputdocx table t{n} = etable\n");
    }
    script += "putdocx save tables.docx\n";
    let mut session = rustata_kernel::session::StataSession::new(dir.path());
    let run = session.run_script(&script).expect("the script runs");
    assert_eq!(run.rc, 0, "{}", run.output);
    let document = std::fs::File::open(dir.path().join("tables.docx")).unwrap();
    let mut document = zip::ZipArchive::new(document).unwrap();
    let mut document = document.by_name("word/document.xml").unwrap();
    let document = std::io::read_to_string(&mut document).unwrap();
    let words = document.split(['<', '>']);
    let named: Vec<&str> = words.filter(|w| ["Normal", "Logit"].contains(w)).collect();
    let expected: Vec<&str> = commands.iter().map(|(_, kind)| *kind).collect();
    assert_eq!(named, expected);
}

#[test]
fn old_version_spearman() {
    check(
        "old_version_spearman",
        r#"
quietly {
    program ranks
        capture spearman `0'
        display "[" c(version) "] r(" _rc ") " r(N) %9.5f r(rho) %11.7f r(p) %11.7f r(p_tdist)
        foreach kind in scalars macros matrices {
            local names : r(`kind')
            display "  `: list sort names'"
        }
        capture confirm matrix r(P)
        if _rc {
            exit
        }
        tempname P
        matrix `P' = r(P)
        display "  " %11.7f `P'[2, 1] %11.7f `P'[3, 1] %11.7f `P'[3, 2]
    end
    program all
        display `"`0'"'
        foreach v in $versions {
            version `v': ranks `0'
        }
    end
}
global versions 9 17 18 19
all x y
all x y z
all x y z, pw bonferroni
all x y z, sidak
all x y if _n < 13, bonferroni
all x x
global versions 9 17
all x y if _n < 3
all x y if _n < 4
all x y if _n < 2
"#,
    );
}

/// The version in force where the command runs decides: a prefix, a line in the do-file, or the
/// line of the program that calls it. A program without one follows its caller.
#[test]
fn old_version_in_programs() {
    check(
        "old_version_in_programs",
        r#"
quietly {
    program follows
        display "`0'"
        version 19: quietly regress y x z i.g
        line nlcom _b[x] / _b[z]
        line margins, dydx(x)
        quietly spearman x y
        display "  " %11.8f r(p) " " r(p_tdist)
        line proportion cat
    end
    program old
        version 9
        follows `0'
    end
    program new
        version 19
        follows `0'
    end
    program between
        version 12.1
        capture noisily new inside old
        follows after new
    end
    program by_caller
        version 19
        version 19: quietly regress y x z i.g
        version `=_caller()': line nlcom _b[x] / _b[z]
    end
}
follows no version
capture noisily old an old program
new a new program
between
version 9: follows prefix
version 9: new prefix of a new program
version 9: by_caller
by_caller
version 9, user: follows user version
version 12.1
follows line of the do-file
new
version 13
follows line of the do-file
version 19
follows line of the do-file
"#,
    );
}
