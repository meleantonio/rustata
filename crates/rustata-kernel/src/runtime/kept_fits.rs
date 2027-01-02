//! Which commands the session may keep the results of (`session::kept_fits`), and the way to them.
//!
//! The list decides about time, not about results: whatever a command reads or leaves beside what
//! can be compared later is noted while it runs, and then nothing is kept.

use std::collections::HashMap;
use std::sync::LazyLock;

use super::repetitions::{are_options_by_name, in_two};
use super::{Flow, all_spellings};
use crate::session::kept_fits::{self, Kind};
use crate::session::{SessionError, StataSession};

/// Rows times words of a command from which on it can take a millisecond.
const LEAST_WORK: usize = 10_000;

/// Options that most of [`FITS`] know. Those that say how the table looks make no difference: the text
/// of the command is compared, and the table is kept as it was shown.
const COMMON: &str = "r*obust cl*uster(n) vce(v) l*evel(#) nocons*tant nolog log iter*ate(#) \
    dif*ficult nohead*er notab*le ef*orm ef*orm(t) base*levels allbase*levels noomit*ted noempty*cells \
    vsquish nofvlab*el fvwrap(#) cformat(t) pformat(t) sformat(t) coefl*egend";

const OF_COUNTS: &str = "off*set(n) exp*osure(n) irr or c*onstraints(t)";

/// The commands that fit a model, each with the options that it knows beside [`COMMON`], written like
/// those of `repetitions::plain`. Options that make a variable or read a matrix have no place here:
/// such a fit would not be kept in any case.
const FITS: [(&str, &str); 57] = [
    ("reg*ress", "b*eta hasc*ons tssc*ons"),
    ("areg", "a*bsorb(n)"),
    (
        "reghdfe",
        "a*bsorb(n) noa*bsorb keepsin*gletons nofoot*note tol*erance(t) dof*adjustments(t)",
    ),
    (
        "xtreg",
        "fe re be mle pa i(n) theta sa nonest dfadj c*orr(t)",
    ),
    ("ivregress", "small first per*fect"),
    (
        "ivreg2",
        "gmm2s liml cue sm*all first ffirst partial(n) bw(#) kernel(t) noid center orthog(n)",
    ),
    (
        "ivreghdfe",
        "a*bsorb(n) gmm2s liml cue sm*all first ffirst partial(n) bw(#) kernel(t) keepsin*gletons",
    ),
    ("xtivreg", "fe re be fd ec2sls small first i(n)"),
    ("newey", "lag(#) force"),
    ("prais", "cor*c twostep two rhotype(t) ssesearch"),
    ("cnsreg", "c*onstraints(t) col*linear mse1"),
    ("eivreg", "r*eliab(t)"),
    ("rreg", "tune(#)"),
    ("logi*t", OF_COUNTS),
    ("logistic", OF_COUNTS),
    ("probit", OF_COUNTS),
    ("cloglog", OF_COUNTS),
    ("olo*git", OF_COUNTS),
    ("opr*obit", OF_COUNTS),
    ("poisson", OF_COUNTS),
    (
        "nbreg",
        "off*set(n) exp*osure(n) irr d*ispersion(t) nolr*test",
    ),
    (
        "zip",
        "inf*late(t) off*set(n) exp*osure(n) irr probit vuong forcevuong",
    ),
    (
        "zinb",
        "inf*late(t) off*set(n) exp*osure(n) irr probit vuong forcevuong zip",
    ),
    ("tnbreg", "ll(t) off*set(n) exp*osure(n) irr d*ispersion(t)"),
    ("mlog*it", "b*aseoutcome(#) rrr c*onstraints(t)"),
    ("mprobit", "b*aseoutcome(#) intp*oints(#)"),
    (
        "glm",
        "f*amily(t) l*ink(t) off*set(n) exp*osure(n) irls sca*le(t)",
    ),
    ("qreg", "q*uantile(#)"),
    ("tob*it", "ll ll(t) ul ul(t) off*set(n)"),
    ("intreg", "off*set(n) het(t)"),
    ("truncreg", "ll(t) ul(t) off*set(n)"),
    ("heckman", "sel*ect(t) two*step fir*st rhos*igma"),
    ("heckprob*it", "sel*ect(t) fir*st"),
    ("biprobit", "noskip"),
    ("sureg", "small dfk dfk2 corr isure"),
    ("clog*it", "gr*oup(n) str*ata(n) or off*set(n)"),
    (
        "stcox",
        "bre*slow efr*on exactp exactm str*ata(n) hr nohr nosh*ow",
    ),
    (
        "streg",
        "d*istribution(t) hr nohr tr time nosh*ow anc*illary(t)",
    ),
    (
        "ppmlhdfe",
        "a*bsorb(n) exp*osure(n) off*set(n) irr nofoot*note",
    ),
    (
        "mixed",
        "reml mle ml var*iance stddev*iations cov*ariance(t) noret*able nogr*oup nolr*test",
    ),
    (
        "melogit",
        "or intp*oints(#) intm*ethod(t) cov*ariance(t) noret*able nogr*oup nolr*test",
    ),
    (
        "mepoisson",
        "irr exp*osure(n) off*set(n) intp*oints(#) intm*ethod(t) cov*ariance(t) noret*able",
    ),
    (
        "xtlogit",
        "fe re pa i(n) or intp*oints(#) intm*ethod(t) off*set(n) noskip nolr*test",
    ),
    (
        "xtprobit",
        "re pa i(n) intp*oints(#) intm*ethod(t) off*set(n) noskip nolr*test",
    ),
    (
        "xttobit",
        "ll ll(t) ul ul(t) intp*oints(#) intm*ethod(t) tobit",
    ),
    (
        "xtpcse",
        "c*orrelation(t) het*only indep*endent p*airwise nmk np1",
    ),
    (
        "xtgee",
        "f*amily(t) l*ink(t) c*orr(t) i(n) t(n) nmk ef*orm sca*le(t)",
    ),
    ("mean", "over(n)"),
    ("etr*egress", "tr*eat(t) two*step fir*st"),
    ("gnbreg", "lna*lpha(n) exp*osure(n) off*set(n) irr"),
    ("reg3", "ols sure 2sls 3sls small dfk corr"),
    (
        "meologit",
        "or intp*oints(#) intm*ethod(t) cov*ariance(t) noret*able nogr*oup nolr*test",
    ),
    (
        "meoprobit",
        "intp*oints(#) intm*ethod(t) cov*ariance(t) noret*able nogr*oup nolr*test",
    ),
    (
        "menbreg",
        "irr exp*osure(n) off*set(n) intp*oints(#) intm*ethod(t) cov*ariance(t) noret*able",
    ),
    (
        "xtpoisson",
        "fe re pa i(n) irr normal exp*osure(n) off*set(n) intp*oints(#) intm*ethod(t)",
    ),
    ("xtnbreg", "fe re pa i(n) irr exp*osure(n) off*set(n)"),
    ("xtregar", "fe re rhot*ype(t) two*step lbi"),
];

/// The options that the fit `word` knows, `None` if it is none.
fn options_of(word: &str) -> Option<&'static str> {
    static OPTIONS: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
        let commands = FITS.iter().flat_map(|(command, own)| {
            let words = all_spellings(command).into_iter();
            words.map(move |word| (word, format!("{COMMON} {own}")))
        });
        commands.collect()
    });
    OPTIONS.get(word).map(String::as_str)
}

/// Whether what this command leaves may be put back when it comes again. No program of the user has
/// taken its place.
pub(super) fn may_be_kept(session: &StataSession, word: &str, rest: &str) -> Option<Kind> {
    let known = options_of(word);
    let kind = match known {
        Some(_) => Kind::Fit,
        None if word == "margins" => Kind::After,
        None => return None,
    };
    if !session.may_keep_fit() {
        return None;
    }
    let work = session.dataset_unwatched().n_obs() * (1 + rest.split_whitespace().count());
    if work < LEAST_WORK && !kept_fits::are_checked() {
        return None;
    }
    let may = match kind {
        Kind::Fit => {
            let shows_the_last_fit = rest.trim_start().starts_with(',') || rest.trim().is_empty();
            !shows_the_last_fit
                && in_two(rest.trim())
                    .zip(known)
                    .is_some_and(|((_, options), known)| are_options_by_name(options, known))
        }
        // A program with the name of the fit has its own `predict`: `program_of_predict`.
        Kind::After => {
            let fit = session.active_estimation_unnoted();
            session.has_kept_estimates()
                && !session.has_program_for(word)
                && fit.is_some_and(|fit| !session.has_program_for(&fit.cmd))
        }
    };
    may.then_some(kind)
}

/// Puts back what the fit `text` has left when it ran the last time, or runs it.
pub(super) fn run(
    session: &mut StataSession,
    text: &str,
    kind: Kind,
    fit: impl FnOnce(&mut StataSession) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    if let Some(kept) = session.find_fit(text, kind) {
        #[cfg(any(test, debug_assertions))]
        if kept_fits::are_checked() {
            session.put_back_and_check(&kept, |session| fit(session).map(|_| ()))?;
            return Ok(Flow::Normal);
        }
        session.put_back_fit(&kept)?;
        return Ok(Flow::Normal);
    }
    let mut flow = Flow::Normal;
    let run = |session: &mut StataSession| {
        flow = fit(session)?;
        if !matches!(flow, Flow::Normal) {
            session.note_refused();
        }
        Ok(())
    };
    #[cfg(any(test, debug_assertions))]
    if kept_fits::are_checked() {
        session.record_and_check_fit(text, kind, run)?;
        return Ok(flow);
    }
    session.record_fit(text, kind, run)?;
    Ok(flow)
}
