//! In these tests every fit is kept that can be, and each one that is put back is computed all the
//! same and compared ([`super::check`]). So a test only has to run a fit again, and to count.

mod questions;

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

use super::{
    Fit, Kind, MANY_VARIABLES, MOST_BYTES, MOST_OF_ONE_TEXT, Sample, are_long_labels,
    is_long_beside, most_bytes,
};
use crate::estimation::factor::{OmittedTermsSkipped, WithoutFvsetBase};
use crate::session::{SessionError, StataSession};

thread_local! {
    static OVERLOOKED: Cell<&'static [&'static str]> = const { Cell::new(&[]) };
    /// All parts that this thread has compared.
    static COMPARED: RefCell<BTreeSet<&'static str>> = const { RefCell::new(BTreeSet::new()) };
}

pub(super) fn is_overlooked(part: &'static str) -> bool {
    COMPARED.with_borrow_mut(|compared| compared.insert(part));
    OVERLOOKED.get().contains(&part)
}

/// Runs `work` while the comparisons leave out `parts`.
fn overlooking<T>(parts: &'static [&'static str], work: impl FnOnce() -> T) -> T {
    struct Again;
    impl Drop for Again {
        fn drop(&mut self) {
            OVERLOOKED.set(&[]);
        }
    }
    let _again = Again;
    OVERLOOKED.set(parts);
    work()
}

const DATA: &str = "\
    set obs 400\nset seed 7\ngenerate long firm = ceil(_n / 10)\n\
    generate int year = 2000 + mod(_n, 10)\ngenerate byte g = 1 + mod(_n, 4)\n\
    generate double x1 = rnormal()\ngenerate double x2 = rnormal() + g / 5\n\
    generate double z = rnormal() + x1\ngenerate float w = 1 + mod(_n, 3)\n\
    generate double y = x1 - x2 + rnormal() + mod(firm, 5)\ngenerate byte d = y > 0\n\
    generate int c = rpoisson(exp(0.3 * x1))\ngenerate byte o = 1 + (y > -1) + (y > 1)\n\
    generate double t = 1 + runiform() * 9\ngenerate byte fail = mod(_n, 5) > 0\n\
    generate str6 name = \"n\" + string(g)\n\
    label define g 1 \"one\" 2 \"two\" 3 \"three\" 4 \"four\"\nlabel values g g\n";

/// One of each command that can be kept.
const FITS: [&str; 50] = [
    "regress y x1 x2",
    "regress y x1 x2 i.g if x1 < 1 [aw=w], vce(cluster firm)",
    "regress y x1 c.x2##i.g, vce(robust) level(90)",
    "areg y x1 x2, absorb(firm)",
    "areg y x1 i.year, absorb(firm) vce(cluster firm)",
    "reghdfe y x1 x2, absorb(firm year)",
    "reghdfe y x1 i.g, absorb(firm year) vce(cluster firm)",
    "xtreg y x1 x2, fe",
    "xtreg y x1 x2 i.g, re",
    "xtreg y x1 x2, be",
    "xtreg y x1 i.year, fe vce(cluster firm)",
    "ivregress 2sls y x2 (x1 = z), vce(robust)",
    "ivregress gmm y x2 i.g (x1 = z)",
    "logit d x1 i.g",
    "logistic d x1 x2, vce(cluster firm)",
    "probit d x1 i.g [fw=w]",
    "cloglog d x1 x2",
    "ologit o x1 x2",
    "oprobit o x1 i.g",
    "poisson c x1 x2, exposure(t) vce(robust)",
    "nbreg c x1",
    "mlogit o x1 x2, baseoutcome(1)",
    "glm c x1 x2, family(poisson)",
    "qreg y x1 x2",
    "tobit y x1 x2, ll(-1)",
    "clogit d x1 x2, group(g)",
    "ppmlhdfe c x1 x2, absorb(firm year)",
    "ivreg2 y x2 (x1 = z), robust",
    "ivreghdfe y x2 (x1 = z), absorb(year) cluster(firm)",
    "xtivreg y x2 (x1 = z), fe",
    "newey y x1 x2 if firm == 1, lag(1)",
    "prais y x1 if firm == 1",
    "cnsreg y x1 x2 z, constraints(1)",
    "eivreg y x1 x2, reliab(x1 .9)",
    "rreg y x1 x2",
    "zip c x1, inflate(x2)",
    "zinb c x1, inflate(x2)",
    "tnbreg c x1 if c > 0, ll(0)",
    "mprobit o x1",
    "truncreg y x1 x2, ll(-1)",
    "heckman y x1, select(d = x2 z) twostep",
    "biprobit d fail x1",
    "sureg (y x1) (z x2)",
    "streg x1 x2, distribution(weibull)",
    "mixed y x1 || firm:, reml",
    "melogit d x1 || firm:",
    "xtlogit d x1 x2, fe",
    "xtprobit d x1 x2",
    "xtgee y x1 x2, corr(exchangeable)",
    "xtpcse y x1 x2",
];

fn session() -> StataSession {
    let mut session = StataSession::new(std::env::temp_dir());
    run(&mut session, DATA);
    run(
        &mut session,
        "program change_e, eclass\nereturn scalar N = 3\nereturn local vce \"other\"\nend\n",
    );
    run(
        &mut session,
        "xtset firm year\nstset t, failure(fail)\nconstraint 1 x1 = x2",
    );
    session
}

fn run(session: &mut StataSession, source: &str) {
    if let Err(error) = session.run_script(source) {
        panic!("{source}: {error}");
    }
}

/// Runs `source`. Whether a fit in it was put back.
fn finds(session: &mut StataSession, source: &str) -> bool {
    let before = session.kept_fits.found;
    run(session, source);
    session.kept_fits.found > before
}

/// Why the last fit that ran was not kept.
fn why_not(session: &StataSession) -> Option<String> {
    let reason = session.kept_fits.refused?;
    Some(format!("{reason} {:?}", session.kept_fits.refused_at))
}

/// What keeps the last fit with the text `fit` from being put back.
fn what_differs(session: &mut StataSession, fit: &str) -> String {
    let fits = session.kept_fits.fits();
    let Some(kept) = fits.iter().rev().find(|kept| kept.text == fit) else {
        return format!("not there: {:?}", why_not(session));
    };
    let Some((settings, _)) = session.fit_settings() else {
        return "the state".to_string();
    };
    let is_dirty = session.dataset.is_dirty_unnoted();
    let stream = session.sort_stream.unnoted().get();
    let parts = [
        ("the old table", !session.old_table_matters()),
        ("settings", kept.settings.is_same(&settings)),
        ("sort", kept.stream.is_none_or(|before| before == stream)),
        ("sample", session.has_sample_of(kept)),
        (
            "changed",
            kept.changed.is_none_or(|before| before == is_dirty),
        ),
        ("shape", session.has_shape(&kept.shape)),
        ("cells", session.has_columns_of(kept)),
    ];
    let others = parts.iter().filter(|(_, is_same)| !is_same);
    format!("{:?}", others.map(|(part, _)| part).collect::<Vec<_>>())
}

#[test]
fn the_same_fit_is_found_again() {
    let mut lost = Vec::new();
    for fit in FITS.iter().chain(&[
        "stcox x1 x2",
        "stcox x1 i.g, vce(cluster firm)",
        "mean y x1",
    ]) {
        let mut session = session();
        if let Err(error) = session.run_script(fit) {
            lost.push(format!("{fit}: {error}"));
            continue;
        }
        if let Some(reason) = why_not(&session) {
            lost.push(format!("{fit}: {reason}"));
            continue;
        }
        for _ in 0..2 {
            assert!(finds(&mut session, fit), "{fit}");
        }
        // Something else in between, with other rows, and what reads the results.
        run(&mut session, "regress z x1 if x1 < 1");
        if !finds(&mut session, fit) {
            lost.push(format!("{fit}: not found after another fit"));
        }
        run(&mut session, "estimates store again\nereturn list\ntest x1");
    }
    assert!(lost.is_empty(), "{lost:#?}");
}

/// A fit that draws no random numbers and sorts nothing is the same after others have done so.
#[test]
fn random_numbers_of_others_do_not_matter() {
    let fits = [
        "regress y x1 x2, vce(cluster firm)",
        "logit d x1 i.g",
        "probit d x1 i.g [fw=w]",
        "ologit o x1 x2",
        "oprobit o x1 i.g",
        "poisson c x1 x2, exposure(t) vce(robust)",
        "nbreg c x1",
        "glm c x1 x2, family(poisson)",
        "tobit y x1 x2, ll(-1)",
    ];
    for fit in fits {
        let mut session = session();
        run(&mut session, fit);
        run(
            &mut session,
            "display runiform()\nset sortseed 77\nscalar m = regexm(\"ab\", \"(b)\")",
        );
        let others = what_differs(&mut session, fit);
        assert!(finds(&mut session, fit), "{fit}: {others}");
        // And it leaves the matches alone.
        run(&mut session, "assert regexs(1) == \"b\"");
    }
    let mut session = session();
    let fit = "logit d x1 if runiform() < .9";
    run(&mut session, fit);
    assert!(!finds(&mut session, fit));
}

/// Only the names of the options count, not how they are written.
#[test]
fn other_spellings_of_options_are_kept_too() {
    for fit in [
        "regress y x1, cluster (firm)",
        "regress y x1 x2, robust  level (90)",
        "regress y x1, vce (cluster firm)",
        "probit d x1, cluster (firm) nolog",
        "xtreg y x1, fe cluster (firm)",
        "areg y x1, absorb (firm) cl (firm)",
        "logit d x1, cluster(fir*)",
        "ivreg2 y x2 (x1 = z), cluster (firm)",
    ] {
        let mut session = session();
        run(&mut session, fit);
        assert_eq!(why_not(&session), None, "{fit}");
        assert!(finds(&mut session, fit), "{fit}");
        // The option may mean another variable now.
        run(
            &mut session,
            "rename firm old\ngenerate firm = 1 + mod(_n, 40)",
        );
        assert!(
            session.run_script(fit).is_ok() || fit.starts_with("xtreg"),
            "{fit}"
        );
    }
    // The names behind `*` can be others.
    let mut session = session();
    run(
        &mut session,
        "generate cl1 = firm\nregress y x1, cluster(cl*)",
    );
    assert!(finds(&mut session, "regress y x1, cluster(cl*)"));
    run(&mut session, "rename cl1 other1\ngenerate cl9 = g");
    assert!(!finds(&mut session, "regress y x1, cluster(cl*)"));
}

/// A fit that omits a regressor takes the columns with it for `margins`. `L.x1` is one of them although
/// the data do not have it.
#[test]
fn lagged_columns_are_made_again() {
    for fit in [
        "regress y L.x1 x1 same",
        "regress y L(0/2).x1 D.x2 LD.x2 same i.year",
        "xtreg y L.x1 x1 same, fe",
        "xtreg y F.x1 S2.x1 x1 same, re",
        "logit d L.x1 x1 same",
        "areg y L.x1 x1 same i.year, absorb(firm)",
        "mlogit o L.x1 same x1",
    ] {
        let mut session = session();
        run(&mut session, "generate double same = x1");
        run(&mut session, fit);
        assert_eq!(why_not(&session), None, "{fit}");
        let margins = "margins, dydx(x1)";
        // It makes the columns once more, and is not kept then, but its results have to be the same.
        let has_margins = session.run_script(margins).is_ok();
        let results = format!("{:?}", session.r_returns);
        for _ in 0..2 {
            let others = what_differs(&mut session, fit);
            assert!(finds(&mut session, fit), "{fit}: {others}");
            assert_eq!(session.run_script(margins).is_ok(), has_margins, "{fit}");
            assert!(!has_margins || format!("{:?}", session.r_returns) == results);
        }
        let has_lags = |fit: &Fit| {
            let left = fit.left.as_ref().unwrap();
            let snapshot = left.snapshot.as_ref();
            snapshot.is_some_and(|kept| kept.columns.iter().any(|name| name.contains('.')))
        };
        assert!(has_lags(&session.kept_fits.fits()[0]), "{fit}");
        // The same names, but other lags.
        for change in [
            "generate int back = 3000 - year\nxtset firm back",
            "bysort g: generate int row = _n\nxtset g row",
            "replace x1 = 1 in 3",
        ] {
            run(&mut session, change);
            assert!(!finds(&mut session, fit), "{fit} after {change}");
        }
    }
}

/// With many variables their shape is noted after the fit, or from the second fit on if the first one
/// has sorted the data and put them back.
#[test]
fn a_fit_is_found_again_in_wide_data() {
    let mut second_run = 0;
    for fit in FITS {
        let mut session = session();
        let many = format!("forvalues i = 1/{MANY_VARIABLES} {{\ngenerate byte v`i' = 0\n}}");
        run(&mut session, &many);
        run(&mut session, fit);
        if finds(&mut session, fit) {
            second_run += 1;
        } else {
            assert_eq!(why_not(&session), None, "{fit}");
        }
        assert!(finds(&mut session, fit), "{fit}");
        run(&mut session, "label variable v7 \"new\"");
        assert!(!finds(&mut session, fit), "{fit}");
        assert!(finds(&mut session, fit), "{fit}");
    }
    assert!(second_run > FITS.len() / 2, "only {second_run}");
}

/// After each change the fit is another one, and after the way back the first one is found again.
#[test]
fn whatever_a_fit_depends_on_is_compared() {
    let fit = "regress y x1 x2 i.g if firm < 38, vce(cluster firm)";
    for (change, back) in [
        ("replace x1 = 5 in 3", "replace x1 = keep in 3"),
        ("replace x1 = .a in 3", "replace x1 = keep in 3"),
        (
            "replace firm = 2 in 200",
            "replace firm = 20 in 200\nsort firm year",
        ),
        (
            "replace firm = 39 in 1",
            "replace firm = 1 in 1\nsort firm year",
        ),
        ("estimates store a", "drop _est_a"),
        (
            "recast float x1, force",
            "recast double x1\nreplace x1 = keep",
        ),
        ("drop in 400", ""),
        ("sort x1", "sort firm year"),
        (
            "label define g 1 \"other\", modify",
            "label define g 1 \"one\", modify",
        ),
        ("fvset base 3 g", "fvset clear g"),
        ("rename x2 x3\nrename z x2", "rename x2 z\nrename x3 x2"),
        ("generate extra = 1", "drop extra"),
        ("set level 90", "set level 95"),
        ("set linesize 100", "set linesize 80"),
        ("set varabbrev off", "set varabbrev on"),
        ("constraint 2 x1 = x2", "constraint drop 2"),
        ("set maxiter 99", "set maxiter 300"),
        ("version 14", "version 19.5"),
        ("set type double", "set type float"),
    ] {
        let mut session = session();
        run(
            &mut session,
            "sort firm year\ngenerate double keep = x1\nset maxiter 300\nset level 95",
        );
        run(&mut session, fit);
        assert!(finds(&mut session, fit), "{change}");
        run(&mut session, change);
        assert!(!finds(&mut session, fit), "after {change}");
        assert!(finds(&mut session, fit), "again after {change}");
        if !back.is_empty() {
            run(&mut session, back);
            assert!(finds(&mut session, fit), "after {change} and back");
        }
    }
}

#[test]
fn what_a_fit_does_not_read_may_change() {
    let fit = "regress y x1 x2, vce(robust)";
    for change in [
        "replace z = 1",
        "replace x1 = x1",
        "replace x1 = 1\nreplace x1 = keep",
        "scalar s = 1",
        "matrix M = (1, 2)",
        "global a b",
        "local a b",
        "set seed 1",
        "set sortseed 1",
        "summarize y",
        "logit d x1",
        "xtset firm year",
        "estimates clear",
        "ereturn clear",
        "return clear",
        "test x1",
        "margins, dydx(x1)",
        "predict double e, residuals\ndrop e",
        "capture regress y nosuch",
        "capture error 5",
        "program own\nend",
        "preserve\ndrop in 1/99\nrestore",
        "frame create other",
        "tempname a\ntempvar b",
    ] {
        let mut session = session();
        run(&mut session, "generate double keep = x1");
        run(&mut session, fit);
        run(&mut session, change);
        assert!(finds(&mut session, fit), "after {change}");
        run(
            &mut session,
            "test x1 = x2\nlincom x1 + x2\npredict double e2\ndrop e2",
        );
    }
}

#[test]
fn margins_after_a_kept_fit_are_found_again() {
    let fit = "logit d x1 x2 i.g";
    for margins in [
        "margins, dydx(x1)",
        "margins, dydx(*)",
        "margins g",
        "margins g, at(x1 = (-1 0 1))",
        "margins, dydx(x1) over(g)",
        "margins r.g",
        "margins, dydx(x2) atmeans level(90)",
        "margins g, predict(xb)",
        "margins, expression(exp(predict(xb)))",
        "margins g, pwcompare",
        "margins if x1 > 0",
    ] {
        let mut session = session();
        run(&mut session, fit);
        assert!(!finds(&mut session, margins), "{margins}");
        assert_eq!(why_not(&session), None, "{margins}");
        assert!(finds(&mut session, margins), "{margins}");
        // Another fit in between, other results in r(), and the way back.
        run(&mut session, "regress y x1 x2 i.g\nsummarize y");
        assert!(!finds(&mut session, "margins, dydx(x1) level(80)"));
        assert!(finds(&mut session, fit) && finds(&mut session, margins));
        // `estimates store` leaves a name in e(), and the first time a variable.
        run(&mut session, "estimates store a");
        let all = format!("{fit}\nestimates store a\n{margins}");
        run(&mut session, &all);
        let before = session.kept_fits.found;
        run(&mut session, &all);
        assert_eq!(session.kept_fits.found, before + 2, "{margins}");
        // Under another title `margins` could say something else.
        let other = format!("{fit}\nestimates store a, title(other)");
        run(&mut session, &other);
        assert!(!finds(&mut session, margins), "{margins}");
        run(&mut session, &other);
        assert!(finds(&mut session, margins), "{margins}");
        run(&mut session, "test x1\nestimates table a\nlincom x1");
    }
}

/// `_marg_save` writes the file of a `margins` that was only put back.
#[test]
fn margins_that_are_put_back_can_be_saved() {
    let folder = tempfile::tempdir().unwrap();
    let saved = |session: &mut StataSession, name: &str| {
        let file = folder.path().join(name);
        run(
            session,
            &format!("_marg_save, saving(\"{}\", replace)", file.display()),
        );
        std::fs::read(file).unwrap()
    };
    for margins in ["margins g, at(x1 = (0 1))", "margins g, pwcompare"] {
        let mut session = session();
        run(&mut session, "logit d x1 x2 i.g");
        assert!(!finds(&mut session, margins), "{margins}");
        let first = saved(&mut session, "first.dta");
        // Nothing is left of the run beside the kept one.
        run(&mut session, "summarize y");
        session.margins_runs.clear();
        assert!(session.run_script("_marg_save, saving(none)").is_err());
        assert!(finds(&mut session, margins), "{margins}");
        let second = saved(&mut session, "second.dta");
        // The header has the time, and is as long in both.
        assert_eq!(first.len(), second.len(), "{margins}");
        assert!(first[1000..] == second[1000..], "{margins}");
    }
}

/// After each change `margins` has something else to read, or could have.
#[test]
fn margins_after_other_estimates_or_data_are_others() {
    let margins = "margins, dydx(x1) at(x2 = (0 1))";
    for (change, is_found_after_the_fit) in [
        ("replace x1 = 5 in 3", false),
        ("replace z = 5 in 3", true),
        ("sort x1", false),
        ("set level 90", false),
        ("change_e", true),
        ("logit d x1 x2 if x1 < 1", true),
        (
            // It leaves a variable.
            "estimates store a\nregress y x1 x2\nestimates restore a",
            false,
        ),
        ("ereturn clear", true),
        ("drop in 7", false),
    ] {
        let mut session = session();
        let fit = "logit d x1 x2";
        run(&mut session, &format!("{fit}\n{margins}"));
        assert!(finds(&mut session, margins), "{change}");
        run(&mut session, change);
        if change.starts_with("replace z") {
            assert!(finds(&mut session, margins), "after {change}");
        } else {
            let before = session.kept_fits.found;
            let _ = session.run_script(margins);
            assert_eq!(session.kept_fits.found, before, "after {change}");
        }
        run(&mut session, fit);
        assert_eq!(
            finds(&mut session, margins),
            is_found_after_the_fit,
            "after {change} and the fit"
        );
    }
}

/// `margins, post` leaves new estimates: neither it nor what follows belongs to the fit.
#[test]
fn margins_that_posts_is_not_kept() {
    let mut session = session();
    for _ in 0..2 {
        run(&mut session, "logit d x1 x2");
        assert!(!finds(&mut session, "margins, dydx(x1) post"));
        assert!(session.kept_fits.refused.is_some());
        run(&mut session, "test x1");
        let before = session.kept_fits.found;
        assert!(!session.has_kept_estimates());
        assert!(session.run_script("margins, dydx(x1)").is_err());
        assert_eq!(session.kept_fits.found, before);
    }
}

/// A command after a fit goes when the fit goes: nothing could find it.
#[test]
fn margins_go_with_their_fit() {
    let mut session = session();
    run(
        &mut session,
        "logit d x1 x2\nmargins, dydx(x1)\nregress y x1",
    );
    assert_eq!(session.kept_fits.fits().len(), 3);
    let first = session.kept_fits.fits()[0].number;
    session.kept_fits.shelf.lock().remove(first);
    let fits = session.kept_fits.fits();
    let texts: Vec<_> = fits.iter().map(|fit| &fit.text).collect();
    assert_eq!(texts, ["regress y x1"]);
}

#[test]
fn a_fit_of_the_last_sample_is_found_again() {
    let mut session = session();
    let program = "regress y x1 if x2 < 1\nregress y x1 x2 if e(sample)";
    run(&mut session, program);
    assert_eq!(why_not(&session), None);
    let before = session.kept_fits.found;
    run(&mut session, program);
    assert_eq!(session.kept_fits.found, before + 2);
    run(&mut session, "regress y x1 if x2 < 0.5");
    assert!(!finds(&mut session, "regress y x1 x2 if e(sample)"));
}

#[test]
fn a_fit_that_reads_something_else_is_not_kept() {
    for (before, fit, reason) in [
        ("scalar s = 0", "regress y x1 if x1 > s", "a scalar"),
        (
            "matrix M = (0, 1)",
            // With the same element for all rows the number stands in the text of the command.
            "regress y x1 if x1 > el(M, 1, 1 + (_n > 200))",
            "a matrix",
        ),
        ("summarize x1", "regress y x1 if x1 > r(mean)", "r()"),
        ("regress z x1", "regress y x1 if x1 > e(rmse) - 2", "e()"),
        ("", "regress y x1 if runiform() < 0.9", ""),
        (
            "",
            "areg y x1 if runiform() < 0.9, absorb(firm)",
            "random numbers",
        ),
        ("capture error 5", "regress y x1 if x1 < _rc", "_rc"),
        ("", "regress y x1 if regexm(name, \"n[12]\")", ""),
    ] {
        let mut session = session();
        run(&mut session, before);
        run(&mut session, fit);
        let refused = session.kept_fits.refused;
        if reason.is_empty() {
            assert!(refused.is_some(), "{fit}");
        } else {
            assert_eq!(refused, Some(reason), "{fit}");
        }
        assert!(session.kept_fits.fits().iter().all(|kept| kept.text != fit));
    }
}

/// What stands for one number in a condition is written into the command as that number before it runs.
#[test]
fn numbers_in_a_condition_are_part_of_the_text() {
    for (before, fit, after) in [
        (
            "matrix M = (0)",
            "regress y x1 if x1 > el(M, 1, 1)",
            "matrix M = (1)",
        ),
        (
            "regress z x1",
            "regress y x1 if x1 > _b[x1]",
            "regress t x1",
        ),
    ] {
        let mut session = session();
        run(&mut session, before);
        run(&mut session, fit);
        run(&mut session, after);
        assert!(!finds(&mut session, fit), "{fit}");
        run(&mut session, before);
        assert!(finds(&mut session, fit), "{fit}");
    }
}

/// Parts that are compared although leaving them out changes no fit of the list today: either another
/// part would find the change, or no listed command reads them.
const TO_BE_SURE: [&str; 19] = [
    "ado files",
    "caller version",
    "changed",
    "constraints",
    "frame",
    "label of the data",
    "line size",
    "matsize",
    "processors",
    "programs",
    "random state",
    "rows",
    "rule of dates",
    "sort order",
    "stream",
    "type",
    "types",
    "user version",
    "working directory",
];

/// A part of the comparisons is left out, and the check has to find out: `fit` runs, then `change`,
/// then `fit` again.
#[test]
fn every_part_of_the_comparison_is_needed() {
    let all = "regress y x1 x2 i.g";
    let parts: [(&'static [&'static str], _, _); 12] = [
        (&["cells"], all, "replace x1 = 5 in 3"),
        (
            &["names and labels"],
            "regress y x1",
            "rename (x1 x2) (x2 x1)",
        ),
        (
            &["value labels"],
            "mlogit g x1 x2",
            "label define g 2 \"second\", modify",
        ),
        (&["characteristics"], all, "fvset base 3 g"),
        (&["quietly"], "regress y x1", "quietly regress y x1"),
        (&["level"], all, "set level 90"),
        (&["options"], "logit d x1 x2", "set maxiter 2"),
        (&["varabbrev"], "regress y x1 fir", "set varabbrev off"),
        (
            &["rules of terms"],
            "fvset base 2 g\nquietly regress y 3.g x1",
            "stepwise, pr(.9): regress y 3.g x1",
        ),
        // In a loop it is not the version of the user.
        (
            &["version"],
            "mean y x1",
            "forvalues i = 1/1 {\nversion 14\n}",
        ),
        (
            &["e(sample)"],
            "regress y x1 if e(sample)",
            "regress z x1 if x1 > 0",
        ),
        (&["e()"], "margins, dydx(x1)", "change_e"),
    ];
    let mut unnoticed = Vec::new();
    for (part, fit, change) in parts {
        let mut session = session();
        run(&mut session, "logit d x1 if x1 < 1");
        run(&mut session, fit);
        assert_eq!(why_not(&session), None, "{fit}");
        let result = overlooking(part, || {
            catch_unwind(AssertUnwindSafe(|| {
                run(&mut session, change);
                run(&mut session, fit);
            }))
        });
        if result.is_ok() {
            unnoticed.push(part);
        }
    }
    assert!(
        unnoticed.is_empty(),
        "nobody finds out that these are left out: {unnoticed:?}"
    );
    // Nobody adds a part without a word about it. The parts of commands after a fit are asked for as
    // well, whatever the command.
    let mut session = session();
    run(&mut session, all);
    // The same shape under another token, so that it is compared by its parts.
    run(&mut session, "generate extra = 1\ndrop extra");
    COMPARED.with_borrow_mut(BTreeSet::clear);
    assert!(session.find_fit(all, Kind::Fit).is_some());
    let compared = COMPARED.with_borrow(BTreeSet::clone);
    let known = parts.iter().map(|part| part.0[0]).chain(TO_BE_SURE);
    assert_eq!(compared, known.collect());
}

/// `stepwise` fits without the base of `fvset base`, and omitted terms give nothing a base there.
#[test]
fn fits_of_stepwise_are_not_those_of_others() {
    let fit = "quietly regress y 3.g x1";
    let alone = "assert colsof(e(b)) == 4 & _b[2b.g] == 0";
    for stepwise in ["pr(.9)", "pe(.9)", "pr(.9) lr", "pr(.9) pe(.8) forward"] {
        let mut session = session();
        run(&mut session, "fvset base 2 g");
        let command = if stepwise.ends_with("lr") {
            "logit d"
        } else {
            "regress y"
        };
        let stepwise = format!("stepwise, {stepwise}: {command} 3.g x1");
        let fit = fit.replace("regress y", command);
        run(&mut session, &format!("{stepwise}\n{fit}\n{alone}"));
        run(&mut session, &format!("{stepwise}\n{fit}\n{alone}"));
    }
    let mut session = session();
    run(&mut session, &format!("fvset base 2 g\n{fit}"));
    {
        let _rule = WithoutFvsetBase::new();
        assert!(!finds(&mut session, fit) && finds(&mut session, fit));
    }
    {
        let _rule = OmittedTermsSkipped::start();
        assert!(!finds(&mut session, fit) && finds(&mut session, fit));
    }
    assert!(finds(&mut session, fit));
    run(&mut session, alone);
}

/// A session that goes back to a copy of itself has the estimates of the copy.
#[test]
fn margins_know_when_the_session_went_back() {
    let (fit, margins) = ("logit d x1 x2", "margins, dydx(x1)");
    let mut session = session();
    run(&mut session, fit);
    let base = session.copy_for_runs();
    run(&mut session, "regress y x1 z");
    assert!(session.kept_fits.standing.is_some());
    session.put_back(base);
    assert!(session.kept_fits.standing.is_none());
    run(&mut session, margins);
    assert!(finds(&mut session, fit));
    run(&mut session, margins);
    assert!(finds(&mut session, margins));
}

/// Mata can take away what is known about the names of `e(b)`.
#[test]
fn notes_on_names_are_part_of_the_results() {
    let margins = "margins g";
    let mut session = session();
    run(&mut session, "regress y x1 i.g");
    run(&mut session, margins);
    assert!(finds(&mut session, margins));
    let before = session.e_returns().get_matrix("b").unwrap().notes.clone();
    run(
        &mut session,
        "mata: st_matrixcolstripe(\"e(b)\", st_matrixcolstripe(\"e(b)\"))",
    );
    let after = session.e_returns().get_matrix("b").unwrap().notes.clone();
    assert_ne!(before, after);
    assert!(!finds(&mut session, margins));
    assert!(finds(&mut session, margins));
}

/// The same for the reasons not to keep a fit: `before` runs, `fit`, `after`, and `fit` again.
#[test]
fn every_reason_not_to_keep_a_fit_is_needed() {
    let reasons: [(&'static [&'static str], [&str; 3]); 6] = [
        (
            &["a scalar"],
            ["scalar s = 0", "regress y x1 if x1 > s", "scalar s = 1"],
        ),
        (
            &["a matrix"],
            [
                "matrix M = (0, 1)",
                "regress y x1 if x1 > el(M, 1, 1 + (_n > 200))",
                "matrix M = (1, 1)",
            ],
        ),
        (
            &["r()"],
            [
                "summarize x1",
                "regress y x1 if x1 > r(mean)",
                "summarize z if z > 1",
            ],
        ),
        (
            &["e()"],
            [
                "regress z x1",
                "regress y x1 if x1 > e(rmse) - 2",
                "regress t x1",
            ],
        ),
        (
            &["_rc"],
            [
                "capture error 1",
                "regress y x1 if x1 < _rc",
                "capture error 2",
            ],
        ),
        (
            &["random numbers"],
            ["", "areg y x1 if runiform() < 0.9, absorb(firm)", ""],
        ),
    ];
    let mut unnoticed = Vec::new();
    for (left_out, [before, fit, after]) in reasons {
        let runs = |left_out| {
            let mut session = session();
            overlooking(left_out, || {
                catch_unwind(AssertUnwindSafe(|| {
                    for source in [before, fit, after, fit] {
                        run(&mut session, source);
                    }
                }))
            })
        };
        if runs(left_out).is_ok() {
            unnoticed.push(left_out);
        }
    }
    assert!(
        unnoticed.is_empty(),
        "nobody finds out that these are left out: {unnoticed:?}"
    );
}

#[test]
fn a_do_file_that_runs_again_finds_its_fits() {
    let folder = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(folder.path());
    run(&mut session, DATA);
    run(&mut session, "save data, replace");
    let program = "clear all\nuse data\ngenerate double lx = ln(1 + x1^2)\nreplace c = c + 1\n\
        generate byte late = year > 2005\nxtset firm year\nregress y x1 lx\nestimates store a\n\
        xtreg y x1 lx late, fe\nestimates store b\nreghdfe y x1 lx, absorb(firm year)\n\
        estimates store c\npoisson c x1 lx i.g\nmargins, dydx(x1)\nestimates table a b c, se\n";
    run(&mut session, program);
    session.take_output();
    let first = session.kept_fits.found;
    run(&mut session, program);
    let second = session.take_output();
    assert_eq!(session.kept_fits.found, first + 5);
    run(&mut session, program);
    assert_eq!(session.take_output(), second);
    assert_eq!(session.kept_fits.found, first + 10);
    // In another frame, and with other data in between.
    run(&mut session, "frames reset\nclear\nset obs 5");
    assert!(finds(&mut session, program));
}

/// The token of all data tells nobody which cells were read. Something that is remembered under it,
/// and found again by a fit, would leave the fit without a note of those cells: such a memory needs
/// the tokens of its columns, or the notes of its own (`StataDataset::column_unnoted`).
#[test]
fn nobody_remembers_cells_under_the_token_of_all_data() {
    fn look(folder: &std::path::Path, wrong: &mut Vec<String>) {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            let is_owner = ["session", "dataset"]
                .iter()
                .any(|part| path.ends_with(part));
            if path.is_dir() {
                if !is_owner {
                    look(&path, wrong);
                }
            } else if path.extension().is_some_and(|kind| kind == "rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                let source = source.split("#[cfg(test)]\nmod ").next().unwrap();
                let source: String = source.split_whitespace().collect();
                let uses = source.split(".epochs()").skip(1);
                let others = uses.filter(|after| !after.starts_with(".schema()"));
                wrong.extend(others.map(|_| path.display().to_string()));
            }
        }
    }
    let mut wrong = Vec::new();
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    look(&source, &mut wrong);
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn logs_and_quiet_fits_are_as_they_were() {
    let folder = tempfile::tempdir().unwrap();
    let mut session = StataSession::new(folder.path());
    run(&mut session, DATA);
    for (log, fit) in [
        ("one", "regress y x1 i.g"),
        ("two", "regress y x1 i.g"),
        ("three", "quietly regress y x1 i.g"),
        ("four", "quietly regress y x1 i.g"),
    ] {
        run(
            &mut session,
            &format!("log using {log}, text replace\n{fit}\nlog close\n"),
        );
    }
    assert_eq!(session.kept_fits.found, 2);
    let text = |log: &str| {
        let text = std::fs::read_to_string(folder.path().join(format!("{log}.log"))).unwrap();
        // Without the heading and the end of the log: they name the file and the time.
        let of_log = ["name:", "log:", "log type:", "opened on:", "closed on:"];
        let is_of_log = |line: &str| of_log.iter().any(|word| line.trim().starts_with(word));
        let lines = text.lines().filter(|line| !is_of_log(line));
        lines.collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text("one"), text("two"));
    assert_eq!(text("three"), text("four"));
    assert!(text("one").contains(" three  |") && !text("three").contains(" three  |"));
}

#[test]
fn the_columns_are_not_kept() {
    let mut session = session();
    for fit in FITS {
        run(&mut session, fit);
    }
    assert!(session.kept_fits.fits().len() > 20);
    run(&mut session, "clear\nestimates clear");
    for fit in &session.kept_fits.fits() {
        for (_, column) in &fit.columns {
            assert_eq!(column.cells.strong_count(), 0, "{}", fit.text);
            assert!(column.fingerprint.get().is_some());
        }
    }
}

#[test]
fn a_number_for_later_is_shared() {
    let mut session = session();
    let waits = |session: &StataSession| {
        let (_, number) = session.e_returns.scalars.later().expect("e(ic)");
        !number.is_known()
    };
    let fit = "reghdfe y x1 x2, absorb(firm year)";
    // The first `store` makes a variable, so the fit is another one after it.
    for _ in 0..2 {
        run(&mut session, &format!("{fit}\nestimates store a"));
    }
    assert!(finds(&mut session, fit) && waits(&session));
    run(&mut session, "display e(ic)");
    assert!(!waits(&session));
    // The first one has it now, too, and so has whoever comes later.
    run(&mut session, "estimates restore a");
    assert!(!waits(&session));
    assert!(finds(&mut session, fit) && !waits(&session));
}

/// A fit moves the random numbers of `sort` as far as when it ran, wherever they stand.
#[test]
fn the_numbers_of_sort_move_on_from_any_seed() {
    let seeds = [
        1001_u32,
        1,
        2,
        3,
        48,
        777,
        1 << 20,
        12_345_678,
        1 << 30,
        u32::MAX >> 1,
    ];
    let fits = [
        "regress y x1 i.g, vce(cluster g)",
        "xtreg y x1 x2, fe",
        "reghdfe y x1, absorb(g year)",
        "qreg y x1 x2",
        // It looks at the numbers.
        "regress y x1 if strlen(c(sortseed)) > 9, vce(cluster g)",
    ];
    for fit in fits {
        for first in seeds {
            let mut session = session();
            run(&mut session, &format!("set sortseed {first}\n{fit}"));
            for (at, second) in [first].into_iter().chain(seeds).enumerate() {
                run(&mut session, &format!("set sortseed {second}"));
                let is_found = finds(&mut session, fit);
                // Later the first run of the one that looks may have made room for others.
                if at == 0 || first != second {
                    let is_kept = at == 0 || !fit.contains("c(sortseed)");
                    assert_eq!(is_found, is_kept, "{first} {second} {fit}");
                }
                // From where it stands now, too.
                run(&mut session, fit);
            }
        }
    }
}

/// `e(ic)` may still have to be worked out. A missing value in its place is another one.
#[test]
fn a_number_for_later_is_compared() {
    let mut session = session();
    run(
        &mut session,
        "program own_ic, eclass\nereturn scalar ic = `1'\nend\n",
    );
    const FIT_AGAIN: &str = "reghdfe y x1 x2, absorb(firm year)\nown_ic e(ic)";
    let fit = "reghdfe y x1 x2, absorb(firm year)";
    let margins = "margins, expression(e(ic) + predict(xb))";
    for (look, changes) in [
        // The last one is the same number, but nobody knows that it is.
        ("", ["own_ic .", "own_ic 5", FIT_AGAIN]),
        ("display e(ic)", ["own_ic 6", "own_ic .a", "own_ic 7"]),
    ] {
        run(&mut session, &format!("{fit}\n{look}\n{margins}"));
        for change in changes {
            run(&mut session, change);
            assert!(!finds(&mut session, margins), "{change}");
        }
        // The same number of another fit is no longer the one of this fit.
        run(
            &mut session,
            "reghdfe y x1, absorb(firm year)\nreghdfe z x1, absorb(firm)",
        );
        run(&mut session, fit);
        assert!(finds(&mut session, margins));
    }
}

/// What a command has left as it was stays as it is.
#[test]
fn only_what_a_command_replaces_is_put_back() {
    const BEFORE: [&str; 9] = [
        "capture error 77",
        "capture display 1",
        "summarize y",
        "regress z x1",
        "regress z x1\nregress, level(90)",
        "logit d x1 x2\nmargins, dydx(x1) level(80)",
        "regress z x1\ntest x1",
        "sreturn clear",
        "mean y",
    ];
    for fit in FITS.iter().chain(&["mean y x1"]) {
        let mut session = session();
        for before in BEFORE {
            for _ in 0..2 {
                run(&mut session, before);
                run(&mut session, fit);
            }
        }
        assert!(session.kept_fits.found > BEFORE.len(), "{fit}");
    }
    const AFTER_A_FIT: [&str; 6] = [
        "capture error 77",
        "capture display 1",
        "summarize y",
        "test x1",
        "estimates store a\nestimates table a, se",
        "capture noisily estat vce",
    ];
    for margins in [
        "margins, dydx(x1)",
        "margins g",
        "margins g, pwcompare level(90)",
    ] {
        let mut session = session();
        run(&mut session, "logit d x1 x2 i.g\nestimates store a");
        for before in AFTER_A_FIT.iter().chain(&AFTER_A_FIT) {
            run(&mut session, "logit d x1 x2 i.g");
            run(&mut session, before);
            run(&mut session, margins);
        }
        assert!(session.kept_fits.found > AFTER_A_FIT.len(), "{margins}");
    }
}

/// What is found out about lags and equal rows is thrown away when its columns are gone. Whoever
/// looks for them reads no other variable.
#[test]
fn other_variables_than_those_of_a_fit_may_change() {
    for (fit, others) in [
        ("regress y L.x1 D.x2", "z w c o t fail g d"),
        ("xtreg y L(1/2).x1, fe", "z w c o t fail g d x2"),
        ("regress y x1 if g == 2", "z w c o t fail d x2"),
    ] {
        let mut session = session();
        run(
            &mut session,
            "expand 4\nbysort firm year: replace year = year + 10 * (_n - 1)\nxtset firm year\n\
            order z w c o t fail\nforvalues i = 1/6 {\nsummarize y if g == 2\n}",
        );
        run(&mut session, fit);
        assert_eq!(why_not(&session), None, "{fit}");
        for other in others.split(' ') {
            run(&mut session, &format!("replace {other} = {other} + 1 in 3"));
            assert!(finds(&mut session, fit), "{fit} after a change of {other}");
        }
        run(&mut session, "replace y = 1 in 3");
        assert!(!finds(&mut session, fit), "{fit}");
    }
}

/// A fit with lags needs a look at all variables before it, and the other ones do not. So this only
/// goes on for a while.
#[test]
fn many_variables_are_not_looked_at_for_ever() {
    let mut session = session();
    let many = format!("forvalues i = 1/{MANY_VARIABLES} {{\ngenerate byte v`i' = 0\n}}");
    run(&mut session, &many);
    let (lags, other) = ("regress y L.x1 x1", "regress y x1");
    let is_looking = |session: &StataSession| !session.kept_fits.for_looks.is_zero();
    finds_after(&mut session, other, 10);
    assert!(!is_looking(&session));
    for _ in 0..2 {
        // The looks after it may take 0.1 ms.
        assert!(!finds_after(&mut session, lags, 1));
        assert!(is_looking(&session), "{:?}", why_not(&session));
        assert!(!finds_after(&mut session, lags, 1) && finds_after(&mut session, lags, 1));
        let mut count = 0;
        while is_looking(&session) {
            let fit = format!("{other} if _n > {count}");
            finds_after(&mut session, &fit, 10);
            count += 1;
            assert!(count < 300);
        }
        run(&mut session, "replace x1 = 1 in 7");
    }
}

/// Labels, notes and characteristics of other data are part of what the fits keep.
#[test]
fn labels_of_other_data_count() {
    let long = "x".repeat(3000);
    for (first, change) in [
        (
            format!("forvalues v = 1/400 {{\nlabel define g `v' \"{long}\", modify\n}}"),
            "label define g 9999 \"`i'\", modify",
        ),
        (
            format!("forvalues v = 1/400 {{\nchar g[n`v'] {long}\n}}"),
            "char g[last] `i'",
        ),
    ] {
        let mut session = session();
        session.kept_fits.limit = Some(4 << 20);
        run(&mut session, &first);
        for i in 0..20 {
            run(
                &mut session,
                &format!("local i {i}\n{change}\nregress y x1"),
            );
        }
        // Each of them has 1.2 million letters of its own.
        let kept = session.kept_fits.fits().len();
        assert!((1..=4).contains(&kept), "{kept} after {change}");
    }
}

/// The columns that are looked up do not pile up while no fit is kept.
#[test]
fn columns_do_not_pile_up() {
    let mut session = session();
    let fit = "regress y x1";
    run(&mut session, fit);
    for i in 0..600 {
        run(
            &mut session,
            &format!("replace x1 = .\nreplace x1 = {i} in 1"),
        );
        assert!(session.run_script(fit).is_err());
    }
    let kept = &session.kept_fits;
    let (columns, waiting) = (kept.columns.len(), kept.waiting.len());
    assert!(
        columns < 200 && waiting < 200,
        "{columns} columns, {waiting} wait"
    );
}

/// A column can be asked for before its rows are copied out of another one.
#[test]
fn a_column_gets_its_cells_when_they_are_there() {
    let mut session = session();
    let place = session.dataset.variable_index("x1").unwrap();
    let cells = session.dataset.column_unnoted(place).1.cloned().unwrap();
    let kept = &mut session.kept_fits;
    assert_eq!(kept.column(7, None).fingerprint(), None);
    assert_eq!(
        kept.column(7, Some(&cells)).fingerprint(),
        Some(cells.fingerprint())
    );
    // Gone again, but the number is known.
    assert_eq!(
        kept.column(7, None).fingerprint(),
        Some(cells.fingerprint())
    );
}

#[test]
fn errors_breaks_and_panics_leave_an_ordinary_session() {
    let mut session = session();
    for _ in 0..2 {
        assert!(session.run_script("regress y x1 nosuch").is_err());
        assert!(session.run_script("regress y x1 if x1 > 99").is_err());
        assert!(session.watch.is_none() && session.kept_fits.fits().is_empty());
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        session.record_fit("regress y x1", Kind::Fit, |_| panic!("on purpose"))
    }));
    assert!(result.is_err());
    assert!(session.watch.is_none());
    for results in [&session.r_returns, &session.e_returns, &session.s_returns] {
        assert!(!results.is_from_before());
    }
    let result = session.record_fit("regress y x1", Kind::Fit, |session| {
        assert!(session.watch.is_some() && !session.is_watched());
        Err(SessionError::interrupted())
    });
    assert!(result.is_err() && session.watch.is_none());
    assert!(session.kept_fits.fits().is_empty());
    let fit = "regress y x1";
    assert!(!finds(&mut session, fit) && finds(&mut session, fit));
}

/// Runs `fit` as one that takes `milliseconds`. Whether it was put back.
fn finds_after(session: &mut StataSession, fit: &str, milliseconds: u64) -> bool {
    session.kept_fits.took = Some(Duration::from_millis(milliseconds));
    let before = session.kept_fits.found;
    let is_found = finds(session, fit);
    check_shelf(session, session.kept_fits.found == before, fit);
    is_found
}

/// The shelf counts as if it was filled anew, and after a fit that ran it is within its limit.
fn check_shelf(session: &StataSession, has_run: bool, statement: &str) {
    let shelf = session.kept_fits.shelf.lock();
    assert_eq!(shelf.bytes(), shelf.bytes_from_the_start(), "{statement}");
    if let Some(limit) = session.kept_fits.limit.filter(|_| has_run) {
        let bytes = shelf.bytes();
        assert!(bytes <= limit, "{statement}: {bytes} of {limit}");
    }
}

/// What all fits of the session take.
fn bytes(session: &StataSession) -> usize {
    session.kept_fits.shelf.lock().bytes()
}

/// A do-file whose fits need three times the memory that they may have finds a third of them when it
/// runs again, and these are the ones that took the longest.
#[test]
fn the_dearest_fits_stay() {
    let fits: Vec<(String, u64)> = (0..100)
        .map(|i| {
            (
                format!("quietly regress y i.firm x1 if _n != {}", 100 + i),
                1 + i * 37 % 100,
            )
        })
        .collect();
    let mut all = session();
    for (fit, took) in &fits {
        assert!(!finds_after(&mut all, fit, *took));
    }
    assert_eq!(all.kept_fits.fits().len(), 100);
    let limit = bytes(&all) / 3;

    let mut some = session();
    some.kept_fits.limit = Some(limit);
    let mut found = Vec::new();
    for run in 0..3 {
        for (fit, took) in &fits {
            if finds_after(&mut some, fit, *took) {
                found.push((run, *took));
            }
        }
    }
    // None in the first run, and in the others the same ones.
    let count = found.len() / 2;
    assert!((25..=40).contains(&count), "{count} of 100");
    let dearest = |run: usize| (0..100).rev().take(count).map(move |i| (run, i + 1));
    let mut expected: Vec<(usize, u64)> = dearest(1).chain(dearest(2)).collect();
    found.sort_unstable();
    expected.sort_unstable();
    assert_eq!(found, expected);
}

/// A new fit only takes the place of those that are worth less, and of no more than it needs.
#[test]
fn a_fit_that_is_worth_less_is_not_kept() {
    let mut session = session();
    let fit = |i: usize| format!("regress y x1 if _n > {}", 100 + i);
    for i in 0..5 {
        finds_after(&mut session, &fit(i), 10);
    }
    let full = bytes(&session);
    session.kept_fits.limit = Some(full);
    finds_after(&mut session, &fit(5), 9);
    assert_eq!(why_not(&session).unwrap(), "others, worth more None");
    assert_eq!((session.kept_fits.fits().len(), bytes(&session)), (5, full));
    finds_after(&mut session, &fit(6), 11);
    assert_eq!(session.kept_fits.fits().len(), 5);
    assert!(finds_after(&mut session, &fit(6), 11));
    // When there is less memory, the next fit makes the others go.
    session.kept_fits.limit = Some(full / 2);
    finds_after(&mut session, &fit(7), 1);
    let texts = session.kept_fits.fits();
    assert!(texts.iter().any(|kept| *kept.text == fit(6)));
}

/// If all that are worth less would not make room, then none of them goes.
#[test]
fn nobody_goes_in_vain() {
    let large = "regress y x1 i.firm##i.year";
    let mut other = session();
    run(&mut other, large);
    let mut session = session();
    let fit = |i: usize| format!("regress y x1 if _n != {}", 100 + i);
    finds_after(&mut session, &fit(0), 10);
    let one = bytes(&session);
    finds_after(&mut session, &fit(1), 10);
    let each = bytes(&session) - one;
    // Both have the names of the variables in common.
    let needed = other.kept_fits.fits()[0].bytes + one - each;
    let mut count = 2;
    while bytes(&session) + 3 * each / 2 < needed {
        finds_after(&mut session, &fit(count), 10);
        count += 1;
    }
    // One of them is worth much more, and with it the large one does not fit.
    finds_after(&mut session, &fit(count), 1000);
    session.kept_fits.limit = Some(needed + 3 * each / 4);
    let took = 20 * count as u64;
    finds_after(&mut session, large, took);
    assert_eq!(why_not(&session).unwrap(), "others, worth more None");
    assert_eq!(session.kept_fits.fits().len(), count + 1);
    // With a little more memory all but that one go.
    session.kept_fits.limit = Some(needed + 2 * each);
    finds_after(&mut session, large, took);
    assert_eq!(why_not(&session), None);
    assert!(finds_after(&mut session, &fit(count), 1000));
}

/// A fit that is over at once stays for a `margins` that takes long.
#[test]
fn a_fit_stays_for_what_comes_after_it() {
    let mut session = session();
    let other = |i: usize| format!("logit d x1 if _n > {}", 100 + i);
    let (fit, margins) = ("logit d x1 x2", "margins, dydx(*)");
    finds_after(&mut session, fit, 1);
    finds_after(&mut session, margins, 1000);
    let limit = 3 * bytes(&session);
    session.kept_fits.limit = Some(limit);
    for i in 0..20 {
        finds_after(&mut session, &other(i), 10);
    }
    let kept = session.kept_fits.fits().len();
    assert!((3..15).contains(&kept), "{kept}");
    assert!(finds_after(&mut session, fit, 1) && finds_after(&mut session, margins, 1000));
    // Without it the next fit of its worth has to go.
    let last = session.kept_fits.fits().last().unwrap().number;
    session.kept_fits.shelf.lock().remove(last);
    finds_after(&mut session, fit, 1);
    finds_after(&mut session, &other(30), 10);
    assert!(finds_after(&mut session, &other(30), 10));
}

/// Cheap fits that alone still have the large labels of data that are gone fill the shelf. A dear fit
/// gets in all the same, and is found.
#[test]
fn labels_of_data_that_are_gone_make_room() {
    let long = "x".repeat(3000);
    for (first, change) in [
        (
            format!("forvalues v = 1/100 {{\nlabel define g `v' \"{long}\", modify\n}}"),
            "label define g 9999",
        ),
        (
            format!("forvalues v = 1/100 {{\nchar g[n`v'] {long}\n}}"),
            "char g[last]",
        ),
    ] {
        let mut session = session();
        session.kept_fits.limit = Some(4 << 20);
        run(&mut session, &first);
        let change = |session: &mut StataSession, i: i32| {
            let modify = if change.contains("define") {
                ", modify"
            } else {
                ""
            };
            run(session, &format!("{change} \"{i}\"{modify}"));
        };
        for i in 0..30 {
            change(&mut session, i);
            finds_after(&mut session, &format!("regress y x1 if _n > {i}"), 3);
        }
        // Each has 300,000 letters of its own.
        let count = session.kept_fits.fits().len();
        assert!((10..=13).contains(&count), "{count} after {first:.40}");
        change(&mut session, 30);
        let dear = "regress y x1 i.firm";
        assert!(!finds_after(&mut session, dear, 55), "{first:.40}");
        assert_eq!(why_not(&session), None, "{first:.40}");
        // And of the others none went that did not have to.
        assert!(session.kept_fits.fits().len() + 1 >= count);
        assert!(finds_after(&mut session, dear, 55), "{first:.40}");
    }
}

/// Whoever changes labels after a fit that is kept copies all of them. For a short fit that is not
/// worth it, unless another one has them already.
#[test]
fn a_short_fit_with_many_labels_is_not_kept() {
    let mut session = session();
    session.kept_fits.is_choosy = true;
    let long = "x".repeat(3000);
    run(
        &mut session,
        &format!("forvalues v = 1/800 {{\nchar g[n`v'] {long}\n}}"),
    );
    // To copy 2.5 million letters takes 1.9 ms.
    let fit = |i: usize| format!("regress y x1 if _n > {i}");
    let has_shape = |session: &StataSession| session.kept_fits.shelf.lock().last_shape().is_some();
    for (i, took) in [(1, 0), (2, 1), (3, 3), (4, 3)] {
        finds_after(&mut session, &fit(i), took);
        assert!(session.kept_fits.fits().is_empty(), "{took} ms");
        assert!(!has_shape(&session), "{took} ms");
        if took > 0 {
            assert_eq!(why_not(&session).unwrap(), "its many labels None");
        }
        if i == 3 {
            run(&mut session, "char g[n7] other");
        }
    }
    finds_after(&mut session, &fit(5), 5);
    assert!(finds_after(&mut session, &fit(5), 5));
    for (i, took) in [(6, 0), (7, 1)] {
        finds_after(&mut session, &fit(i), took);
        assert!(has_shape(&session));
        assert_eq!(finds_after(&mut session, &fit(i), took), took > 0);
    }
    // With other labels nothing is found, and nobody has them yet.
    run(&mut session, "char g[n8] other");
    finds_after(&mut session, &fit(7), 1);
    assert_eq!(why_not(&session).unwrap(), "its many labels None");
    // Few labels are no reason.
    run(&mut session, "forvalues v = 1/800 {\nchar g[n`v']\n}");
    finds_after(&mut session, &fit(7), 1);
    assert!(finds_after(&mut session, &fit(7), 1));
    assert!(!are_long_labels(Duration::from_millis(3), 2_000_000));
    assert!(are_long_labels(Duration::from_millis(3), 2_001_000));
}

/// However a fit ends, nobody has to copy large labels because of it unless it is kept, and what it
/// leaves on the shelf goes when memory runs out, also if no fit was ever kept.
#[test]
fn a_fit_that_is_not_kept_leaves_no_labels() {
    let has_shape = |session: &StataSession| session.kept_fits.shelf.lock().last_shape().is_some();
    let characteristics = |letters: usize| {
        let long = "x".repeat(letters / 100);
        format!("forvalues v = 1/100 {{\nchar g[n`v'] {long}\n}}")
    };
    let mut session = session();
    session.kept_fits.is_choosy = true;
    run(&mut session, &characteristics(200_000));
    let run_as = |session: &mut StataSession, fit: &str, milliseconds: u64| {
        session.kept_fits.took = Some(Duration::from_millis(milliseconds));
        drop(session.run_script(fit));
        assert!(session.kept_fits.fits().is_empty(), "{fit}");
    };
    // One that fails, one that is over at once, and one that is refused however long it took.
    let refused = "scalar low = 0\nregress y x1 if x1 > low";
    let fits = [
        ("regress y x1 nosuch", 1000),
        ("regress y x1 if x1 > 99", 1000),
        ("regress y x1", 0),
        (refused, 1000),
    ];
    for (fit, milliseconds) in fits {
        run_as(&mut session, fit, milliseconds);
        assert!(!has_shape(&session), "{fit}");
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        session.record_fit("regress y x1", Kind::Fit, |_| panic!("on purpose"))
    }));
    assert!(result.is_err() && !has_shape(&session));

    // Few labels may stay for the next fit, within the limit, and until memory runs out.
    run(&mut session, &characteristics(50_000));
    for (fit, milliseconds) in fits {
        run_as(&mut session, fit, milliseconds);
        assert!(has_shape(&session), "{fit}");
        let bytes = session.kept_fits.shelf.release();
        assert!((50_000..100_000).contains(&bytes), "{bytes} after {fit}");
        assert!(!has_shape(&session));
    }
    for (limit, stays) in [(100_000, true), (50_000, false)] {
        session.kept_fits.limit = Some(limit);
        run_as(&mut session, refused, 1000);
        assert_eq!(has_shape(&session), stays, "{limit}");
    }
    // It has no labels of its own beside a fit that has the same ones.
    session.kept_fits.limit = None;
    assert!(!finds_after(&mut session, "regress y x1", 1000));
    assert!(has_shape(&session));
    let of_fit = bytes(&session);
    assert_eq!(session.kept_fits.shelf.release(), of_fit);
}

/// The third fit with the same large labels has a third of them, also when it is decided whether it
/// gets in.
#[test]
fn a_new_fit_shares_what_others_have() {
    let mut session = session();
    let fit = |i: usize| format!("regress y x1 if _n > {i}");
    for i in 0..20 {
        finds_after(&mut session, &fit(i), 10);
    }
    let long = "x".repeat(3000);
    run(
        &mut session,
        &format!("forvalues v = 1/100 {{\nchar g[n`v'] {long}\n}}"),
    );
    finds_after(&mut session, &fit(20), 1000);
    finds_after(&mut session, &fit(21), 1000);
    // For 110 KB these are as much for each byte as 16 ms for one of the first 20, for 310 KB they
    // would be 6 ms.
    session.kept_fits.limit = Some(bytes(&session));
    let each = session.kept_fits.fits()[0].bytes as u64;
    let took = 16 * (each + 100_000) / each;
    finds_after(&mut session, "regress y x2", took);
    assert_eq!(why_not(&session), None);
    assert!(finds_after(&mut session, "regress y x2", took));
}

/// As long as many fits have the same large labels, each has a small part of them. The last one has all.
#[test]
fn the_last_fit_with_large_labels_goes() {
    let mut session = session();
    let long = "x".repeat(3000);
    run(
        &mut session,
        &format!("forvalues v = 1/100 {{\nchar g[n`v'] {long}\n}}"),
    );
    let fit = |i: usize| format!("regress y x1 if _n > {i}");
    for i in 0..20 {
        finds_after(&mut session, &fit(i), 5);
    }
    let full = bytes(&session);
    // Now nobody else has them.
    run(&mut session, "forvalues v = 1/100 {\nchar g[n`v']\n}");
    let fits = session.kept_fits.fits();
    for fit in &fits[..19] {
        session.kept_fits.shelf.lock().remove(fit.number);
        check_shelf(&session, false, &fit.text);
    }
    let last = bytes(&session);
    assert!(
        last > 300_000 && last < full - 19 * 5000,
        "{last} of {full}"
    );
    session.kept_fits.limit = Some(last);
    // It took less time, but for its memory it saves much more.
    finds_after(&mut session, "regress y x2", 2);
    assert_eq!(why_not(&session), None);
    assert!(finds_after(&mut session, "regress y x2", 2));
    assert!(bytes(&session) < 100_000);
}

/// A fit that reads `e(sample)` and leaves the same one has it once: with the fit it goes.
#[test]
fn a_sample_that_is_read_and_left_makes_room() {
    let mut session = session();
    run(&mut session, "expand 400");
    let (first, second) = ("regress y x1 if _n > 9", "regress y x1 x2 if e(sample)");
    finds_after(&mut session, first, 1);
    let one = bytes(&session);
    finds_after(&mut session, second, 1);
    // 160,000 rows are 20 KB.
    assert!(bytes(&session) < one + 20_000);
    let of_first = session.kept_fits.fits()[0].number;
    session.kept_fits.shelf.lock().remove(of_first);
    session.kept_fits.limit = Some(bytes(&session));
    let other = "regress y x1 if _n > 5";
    finds_after(&mut session, other, 10);
    assert_eq!(why_not(&session), None);
    let texts: Vec<String> = (session.kept_fits.fits().iter())
        .map(|fit| fit.text.clone())
        .collect();
    assert_eq!(texts, [other]);
}

/// When there is less memory than before, a `margins` may come whose fit would be the next one to go.
/// Either both are there afterwards, or it is not kept.
#[test]
fn margins_do_not_come_without_their_fit() {
    let (fit, other, margins) = ("logit d x1 x2", "regress y x1", "margins, dydx(*)");
    let mut kept = 0;
    for took in [1, 100, 10_000] {
        for limit in (10..120).step_by(5) {
            let mut session = session();
            finds_after(&mut session, fit, 1);
            finds_after(&mut session, other, 100);
            assert!(finds_after(&mut session, fit, 1));
            session.kept_fits.limit = Some(limit * 1000);
            finds_after(&mut session, margins, took);
            let is_kept = why_not(&session).is_none();
            let fits = session.kept_fits.fits();
            let is_there = |text: &str| fits.iter().any(|fit| fit.text == text);
            assert_eq!(is_there(margins), is_kept, "{took} {limit}");
            assert!(!is_kept || is_there(fit), "{took} {limit}");
            // The session goes on with these estimates, whether the fit is there or not.
            finds_after(&mut session, margins, took);
            assert!(finds_after(&mut session, margins, took) || !is_kept);
            kept += usize::from(is_kept);
        }
    }
    assert!((20..60).contains(&kept), "{kept}");
}

#[test]
fn only_some_fits_of_one_text_stay() {
    let mut session = session();
    let fit = "regress y x1";
    for i in 0..30 {
        run(&mut session, &format!("replace x1 = {i} in 1\n{fit}"));
    }
    let numbers = |session: &StataSession| -> Vec<u64> {
        let fits = session.kept_fits.fits();
        fits.iter().map(|fit| fit.number).collect()
    };
    let (first, last) = (30 - MOST_OF_ONE_TEXT, 29);
    assert_eq!(numbers(&session).len(), MOST_OF_ONE_TEXT);
    // The one that was used last is the last one to go.
    assert!(finds(
        &mut session,
        &format!("replace x1 = {first} in 1\n{fit}")
    ));
    let before = numbers(&session);
    run(&mut session, &format!("replace x1 = 77 in 1\n{fit}"));
    let after = numbers(&session);
    assert_eq!(after[0], before[0]);
    assert_eq!(after[1..7], before[2..]);
    assert!(finds(
        &mut session,
        &format!("replace x1 = {last} in 1\n{fit}")
    ));
    assert!(!finds(
        &mut session,
        &format!("replace x1 = {} in 1\n{fit}", first + 1)
    ));
}

/// An eighth of what is free, but never more than [`MOST_BYTES`], whatever the data take.
#[test]
fn the_limit_does_not_depend_on_the_data() {
    let mut session = session();
    let few = most_bytes(&session.dataset);
    assert!((1 << 20..=MOST_BYTES).contains(&few), "{few}");
    if let Some(free) = crate::heap::free_memory().filter(|free| *free > 32 * MOST_BYTES) {
        run(&mut session, "expand 50");
        let many = most_bytes(&session.dataset);
        assert_eq!(
            (few, many),
            (MOST_BYTES, MOST_BYTES),
            "{free} bytes are free"
        );
    }
}

/// With many regressors nearly all that a fit leaves is its variance matrix, which is there once, and
/// of which only one half is needed.
#[test]
fn a_fit_has_its_variance_once() {
    for (fit, is_half) in [
        ("regress y i.firm##c.x1", true),
        ("quietly regress y i.firm##c.x1", true),
        ("regress y i.firm##c.x1 i.year, vce(robust)", true),
        ("regress y i.firm##c.x1##c.x2, vce(cluster firm)", true),
        ("areg y i.year##i.g x1, absorb(firm)", true),
        ("xtreg y i.year##i.g x1, fe", true),
        ("logit d i.year##i.g x1", true),
        ("poisson c i.year##i.g x1, vce(robust)", true),
        ("ivregress 2sls y i.year##i.g (x1 = z)", true),
    ] {
        let mut session = session();
        run(&mut session, fit);
        let fits = session.kept_fits.fits();
        let [kept] = &fits[..] else {
            panic!("{fit}: {:?}", why_not(&session))
        };
        let left = kept.left.as_ref().unwrap();
        let v = left.estimates.v();
        assert!(left.e_returns.has(v), "{fit}: two different matrices");
        let table = kept.displayed_etable.as_ref().unwrap().as_ref().unwrap();
        let shown = table.estimates.as_ref();
        assert_eq!(shown.is_none(), fit.starts_with("quietly"), "{fit}");
        assert!(shown.is_none_or(|shown| std::sync::Arc::ptr_eq(shown.v(), v)));
        let columns = session.e_returns.matrices["V"].cols;
        assert_eq!(v.is_half(), is_half, "{fit}");
        // The names of the columns are there more than once.
        let half = columns * (columns + 1) / 2 * size_of::<f64>();
        let most = 2 * half + 3000 * columns + 20_000;
        assert!(
            columns > 40 && kept.bytes < most,
            "{fit}: {columns} {}",
            kept.bytes
        );
    }
}

/// Fits share samples, shapes, and the labels of different shapes. Each of these counts once, as long
/// as anybody has it.
#[test]
fn what_fits_share_counts_once() {
    let mut session = session();
    let mut most = 0;
    for (i, change) in [
        "",
        "label variable z \"new\"",
        "label define g 1 \"first\", modify",
        "char g[note] some text",
        "generate extra = 1",
        "sort x1",
        "label define g 1 \"one\", modify",
        "drop extra",
        "",
    ]
    .into_iter()
    .enumerate()
    {
        run(&mut session, change);
        run(
            &mut session,
            "regress y x1\nregress y x1 if x2 < 1\nregress y x2 if e(sample)\nmargins, dydx(x2)",
        );
        let fits = session.kept_fits.fits();
        let mut shelf = session.kept_fits.shelf.lock();
        assert_eq!(shelf.bytes(), shelf.bytes_from_the_start(), "{change}");
        most = most.max(shelf.bytes());
        // One of the first, of the last, and of those between.
        let place = [0, fits.len() - 1, i % fits.len()][i % 3];
        shelf.remove(fits[place].number);
        assert_eq!(shelf.bytes(), shelf.bytes_from_the_start(), "{change}");
        assert!(shelf.bytes() < most);
    }
    let mut fits = session.kept_fits.fits();
    let mut shelf = session.kept_fits.shelf.lock();
    while !fits.is_empty() {
        // Some have gone with their fit already.
        shelf.remove(fits.remove(fits.len() / 2).number);
        assert_eq!(shelf.bytes(), shelf.bytes_from_the_start());
    }
    assert_eq!((shelf.bytes(), shelf.fits().count()), (0, 0));
}

/// When memory runs out the allocator lets go of all fits, at any time. Then they are computed again.
#[test]
fn a_session_may_lose_its_fits_at_any_time() {
    let mut session = session();
    let (fit, margins) = ("logit d x1 x2", "margins, dydx(x1)");
    assert_eq!(session.kept_fits.shelf.release(), 0, "it has none");
    for _ in 0..2 {
        run(&mut session, &format!("{fit}\n{margins}"));
        assert!(finds(&mut session, fit) && finds(&mut session, margins));
        // Whoever looks at the fits keeps them.
        let shelf = session.kept_fits.shelf.lock();
        assert_eq!(session.kept_fits.shelf.release(), 0);
        assert_eq!(shelf.fits().count(), 2);
        let bytes = shelf.bytes();
        drop(shelf);
        assert_eq!(session.kept_fits.shelf.release(), bytes);
        assert!(session.kept_fits.fits().is_empty());
        assert_eq!(session.kept_fits.shelf.release(), 0);
        // The estimates are those of a fit that is gone.
        assert!(!finds(&mut session, margins));
        assert!(!finds(&mut session, fit) && !finds(&mut session, margins));
    }
}

#[test]
fn a_sample_keeps_every_row() {
    for rows in [0, 1, 63, 64, 65, 200] {
        for used in [
            (0..rows).map(|_| true).collect::<Vec<_>>(),
            (0..rows).map(|row| row % 3 > 0).collect(),
            (0..rows).map(|row| row + 1 != rows).collect(),
            vec![false; rows],
        ] {
            let sample = Sample::new(&used);
            assert_eq!(sample.rows(), used, "{rows}");
            assert!(sample.is(&used), "{rows}");
            for row in 0..rows {
                let mut other = used.clone();
                other[row] = !other[row];
                assert!(!sample.is(&other), "{row} of {rows}");
            }
            assert!(!sample.is(&[&used[..], &[true]].concat()));
        }
    }
}

/// What makes the shelf work: large labels that several fits share until they change, the same sample
/// read and left, and what reads a fit that is over sooner than itself.
const FOR_THE_SHELF: [&str; 14] = [
    "char x2[a] `large'",
    "char x2[a] `=reverse(\"`large'\")'",
    "char x2[b] `large'",
    "char x2[a]",
    "char x2[b]",
    "label define g 3 \"`large'\", modify",
    "label define g 3 \"three\", modify",
    "regress y x1 if e(sample)",
    "regress y x1 if e(sample)",
    "logit d x1 x2 if e(sample)",
    "margins",
    "margins, dydx(x1)",
    "margins if x1 < 1",
    "margins if e(sample) & x2 < 1",
];

/// Fits, changes and what comes after a fit, in an order that nobody has thought of.
#[test]
fn random_programs_find_what_they_would_compute() {
    const CHANGES: [&str; 44] = [
        "replace x1 = keep",
        "replace x1 = -keep if mod(_n, 7) == 0",
        "replace x1 = x1",
        "replace x1 = . in 5",
        "replace y = y + 1e-9 in 9",
        "replace g = 5 - g in 11/13",
        "replace w = 2 in 40",
        "replace firm = 7 in 100",
        "replace firm = 10 in 100",
        "sort x1",
        "sort firm year",
        "gsort -y",
        "order z",
        "order firm year g",
        "recast float x2",
        "recast double x2",
        "set level 90",
        "set level 95",
        "fvset base 2 g",
        "fvset clear g",
        "label values g",
        "label values g g",
        "xtset firm year",
        "xtset firm",
        "xtset, clear",
        "set varabbrev off",
        "set varabbrev on",
        "set maxiter 3",
        "set maxiter 300",
        "generate new = 1",
        "capture drop new",
        "ereturn clear",
        "summarize y if e(sample)",
        "set linesize 90",
        "capture error 77",
        "capture display 1",
        "set sortseed 2",
        "set sortseed 1073741824",
        "set sortseed 1001",
        "label define g 2 \"b\", modify",
        "label variable x1 \"first\"",
        "char y[note] some",
        "change_e",
        "set checksum on",
    ];
    const LOOKS: [&str; 20] = [
        "test x1",
        "margins, dydx(x1)",
        "predict double p\ndrop p",
        "estimates store a",
        "estimates restore a",
        "estimates table a, se",
        "ereturn list",
        "return list",
        "lincom x1 + x2",
        "estat vce",
        "display e(ic) e(N)",
        "ereturn display",
        "test x2, accumulate",
        "estimates replay a",
        "margins if x1 < (_rc == 0) + (c(checksum) == \"on\")",
        "margins, expression(predict(xb) + (e(ic) < 9))",
        "margins if x1 < 1 + c(changed), dydx(x1)",
        "own",
        "by firm: own",
        "display c(sortseed) _rc",
    ];
    // Each seed is one session, on a thread of its own.
    let found: Vec<usize> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..10u64)
            .map(|seed| scope.spawn(move || random_program(seed, &CHANGES, &LOOKS)))
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    });
    assert!(
        found.iter().sum::<usize>() > 100,
        "only {found:?} fits were put back"
    );
}

fn random_program(seed: u64, changes: &[&str], looks: &[&str]) -> usize {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) + 1;
    let mut below = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % n
    };
    let mut session = session();
    run(
        &mut session,
        "sort firm year\ngenerate double keep = x1\nregress y x1\nestimates store a\n\
        program own, byable(onecall)\nregress y x1 if x2 < _by() + 1\nmargins if x2 < _byn1()\nend",
    );
    // Few fits, so that they come again.
    let fits: Vec<&str> = (0..5).map(|_| FITS[below(FITS.len())]).collect();
    let large = "abcdefghij".repeat(1500 << (seed % 3));
    run(&mut session, &format!("local large {large}"));
    let is_for_shelf = seed >= 4;
    for _ in 0..if is_for_shelf { 200 } else { 120 } {
        let statement = match below(12) {
            0..=3 if is_for_shelf => FOR_THE_SHELF[below(FOR_THE_SHELF.len())],
            0..=1 => changes[below(changes.len())],
            2..=3 => looks[below(looks.len())],
            _ => fits[below(fits.len())],
        };
        if is_for_shelf {
            // Little memory, sometimes less than before, and fits of all durations.
            let kept = &mut session.kept_fits;
            kept.took = Some(Duration::from_micros(1 << below(12)));
            // Now and then as in a program that nobody checks: short fits are not kept.
            kept.is_choosy = below(6) == 0;
            if below(8) == 0 {
                kept.limit = Some([20_000, 40_000, 80_000, 200_000][below(4)]);
            }
            if below(40) == 0 {
                kept.shelf.release();
            }
        }
        // Some do not go together: that is no matter as long as both ways agree.
        let before = session.kept_fits.last_number;
        let _ = session.run_script(statement);
        session.take_output();
        check_shelf(&session, session.kept_fits.last_number > before, statement);
    }
    session.kept_fits.found
}

/// The other tests keep every fit, however long that takes.
#[test]
fn a_tenth_of_the_time_is_the_most_for_keeping() {
    let took = Duration::from_millis(1);
    assert!(!is_long_beside(took, 100_000) && is_long_beside(took, 100_001));
}
