//! The `c()` settings that nothing else in the kernel computes: limits, and what `set` starts
//! with. Macros, expressions and Mata all read them here.
//!
//! The values are those of StataNow/SE 19.5 (black-box), as long as they are also true here.
//! Rustata has no fixed limit on variables, row width, macros or command lines, so there it gives
//! Stata's limit: a do-file that stays within it runs in both programs.

use crate::dataset::{StataNum, StataValue, types::MAX_FIXED_STR_WIDTH};
use crate::session::{StataMissing, StataSession};

/// The longest macro in bytes with the largest `maxvar`, 32,767.
const MAX_MACRO_LEN: f64 = macro_len(32_767.0);
/// What a command line may hold beyond the longest macro.
const COMMAND_EXTRA: f64 = 16.0;

/// The longest macro in bytes for a `maxvar`.
const fn macro_len(maxvar: f64) -> f64 {
    129.0 * maxvar + 200.0
}

/// The settings that have a value in Stata and none here. A macro and an expression give `.`.
///
/// - `java_*`, `lapack_*` and `odbc*` describe parts that Rustata doesn't have.
/// - `matalibs` lists the files of Stata's own Mata library.
/// - `locale_*` depend on the computer, and Rustata's Unicode functions don't read them.
/// - `memory` is what Stata has allocated so far. A do-file that compares it with the size of its
///   data would stop for no reason.
/// - `rngseed_mt64s` belongs to a generator that Rustata refuses to draw from.
/// - `matasolvetol` can be set, but Rustata's Mata solvers don't use it.
/// - `sort_current` names Stata's sort routine, which also depends on more than the version.
const WITHOUT_VALUE: &str = "java_heapmax java_home lapack_mkl lapack_mkl_cnr locale_functions \
    locale_icudflt matalibs matasolvetol memory odbcdriver odbcmgr rngseed_mt64s sort_current";

/// The settings that `set` takes as a number or a switch, to no effect but that `c()` shows them.
const KEPT: &str =
    "httpproxy matacache matalnum matamofirst mataoptimize timeout1 timeout2 tracedepth";

/// Whether [`KEPT`] has `name`.
pub(super) fn is_kept(name: &str) -> bool {
    KEPT.split_whitespace().any(|kept| kept == name)
}

/// Whether a setting `name` that evaluates to missing is one, and not an unknown name.
pub(crate) fn has_value(session: &StataSession, name: &str) -> bool {
    crate::commands::data_glue::c_setting(session, name).is_some()
        || super::ado_spine::c_value(session, name).is_some()
}

/// Whether Stata has a setting `name`, though it may have no value here.
pub(super) fn is_known(session: &StataSession, name: &str) -> bool {
    has_value(session, name) || WITHOUT_VALUE.split_whitespace().any(|known| known == name)
}

/// Keep what `set` made of a setting, for `c()`.
pub(super) fn store(session: &mut StataSession, name: &str, value: &str) {
    let settings = &mut session.data_glue_state_mut().settings;
    settings.insert(name.to_string(), value.to_string());
}

/// `c(name)`, or `None` for a name that this module doesn't have.
pub(super) fn value(session: &StataSession, name: &str) -> Option<StataValue> {
    let number = |v: f64| StataValue::Numeric(StataNum::Finite(v));
    let text = |v: &str| StataValue::Str(v.to_string());
    let missing = || StataValue::Numeric(StataNum::Missing(StataMissing::Dot));
    let settings = session.set_options();
    let stored_text = |start: &str| text(settings.get(name).map_or(start, String::as_str));
    let stored_number = |start: f64| {
        let stored = settings.get(name).and_then(|v| v.parse().ok());
        number(stored.unwrap_or(start))
    };
    let maxvar = || match crate::commands::data_glue::c_setting(session, "maxvar") {
        Some(StataValue::Numeric(StataNum::Finite(maxvar))) => maxvar,
        _ => 5000.0,
    };
    Some(match name {
        // Limits.
        "maxstrvarlen" => number(f64::from(MAX_FIXED_STR_WIDTH)),
        "maxstrlvarlen" => number(2_000_000_000.0),
        "maxvlabellen" => number(32_000.0),
        "namelenchar" => number(32.0),
        "namelenbyte" => number(128.0),
        "eqlen" => number(1337.0),
        "macrolen" => number(macro_len(maxvar())),
        "max_macrolen" => number(MAX_MACRO_LEN),
        "cmdlen" => number(macro_len(maxvar()) + COMMAND_EXTRA),
        "max_cmdlen" => number(MAX_MACRO_LEN + COMMAND_EXTRA),
        "max_k_theory" | "max_k_current" => number(maxvar()),
        "max_N_current" => number(2_147_483_620.0),
        "max_width_theory" | "max_width_current" => number(1_048_576.0),
        "min_matsize" => number(10.0),
        "max_matsize" | "max_matdim" => number(11_000.0),
        "max_it_cvars" => number(64.0),
        "max_it_fvars" => number(8.0),
        "min_memory" => number(0.0),
        "max_preservemem" => missing(),
        // `set` changes these, see [`store`].
        "scheme" => stored_text("stcolor"),
        "httpproxy" | "matalnum" | "matamofirst" => stored_text("off"),
        "mataoptimize" => stored_text("on"),
        "matacache" => stored_number(2000.0),
        "rngstream" => stored_number(1.0),
        "timeout1" => stored_number(30.0),
        "timeout2" => stored_number(180.0),
        "tracedepth" => stored_number(32_000.0),
        // `set` accepts these in a do-file, but they keep their value.
        "maxdb" => number(50.0),
        "virtual" => text("off"),
        "linegap" | "scrollbufsize" | "varlabelpos" => missing(),
        // Rustata doesn't time commands: 0 is right only while nothing asks for the time.
        "rmsg_time" => match settings.get("rmsg").map(String::as_str) {
            Some("on") => missing(),
            _ => number(0.0),
        },
        // `set` refuses these here, so they stay as they start.
        "adosize" => number(1000.0),
        "clevel" => number(95.0),
        "docx_maxtable" => number(500.0),
        "dtascomplevel" => number(1.0),
        "dyndoc_version" => number(2.0),
        "fvwrap" => number(1.0),
        "httpproxyport" => number(80.0),
        "coeftabresults" | "collect_double" | "collect_warn" | "dots" | "fvbase" | "fvlabel"
        | "iterlog" | "logmsg" | "traceexpand" | "traceindent" | "tracesep" => text("on"),
        "docx_hardbreak" | "docx_paramode" | "httpproxyauth" | "netdebug" | "tracenumber" => {
            text("off")
        }
        "charset" => text("latin1"),
        "collect_label" | "sortmethod" => text("default"),
        "fvtrack" => text("term"),
        "fvwrapon" => text("word"),
        "printcolor" => text("asis"),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use crate::session::StataSession;

    /// Stata has these settings and Rustata no value for them: `.` as a macro, nothing in Mata.
    #[test]
    fn settings_without_a_value() {
        let mut session = StataSession::new(".");
        let mut run = |line: &str| {
            let result = session.eval(line);
            result.unwrap_or_else(|e| panic!("{line}: {e}"));
        };
        for name in super::WITHOUT_VALUE.split_whitespace() {
            run(&format!("assert \"`c({name})'\" == \".\""));
            run(&format!(
                "mata: assert(rows(st_numscalar(\"c({name})\")) == 0)"
            ));
            run(&format!("mata: assert(st_global(\"c({name})\") == \"\")"));
        }
        // The time of a command is known only as long as nobody asks for it.
        run("set rmsg on");
        run("assert c(rmsg_time) == .");
        run("set rmsg off");
        run("assert c(rmsg_time) == 0");
    }
}
