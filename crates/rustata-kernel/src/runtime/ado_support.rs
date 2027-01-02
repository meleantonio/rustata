//! Utility commands that community `.ado` packages call from their program bodies.
//!
//! Third-party `.ado` files (SSC packages and replication-deposit helpers) lean on a set of
//! small Stata utilities: `gsort`, `unab`, `_pctile`, `kdensity` (`at()` / `generate()`
//! evaluation), and friends. Each is implemented here natively, matching the observable
//! results (`r()` values, generated variables, sort order) that StataNow/SE 19.5 produces,
//! established by black-box differential execution (`crates/rustata-stata-test/tests/
//! community_ado.rs`).

use std::borrow::Cow;
use std::cell::OnceCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::commands::graphics::histogram_weights;
use crate::commands::inspect::{abbreviated_name, fit_cell, screen_width};
use crate::commands::{
    ParsedOption, eval_row_mask, eval_row_selection, extract_if_in, is_reserved_stata_name,
    is_valid_stata_varname, parse_in_range, parse_options, split_options,
};
use crate::dataset::ts_ops::{parse_ts_varname, ts_column};
use crate::dataset::{
    ColumnData, FxBuildHasher, PackedCol, PackedDouble, SortStream, StataDataset, StataNum,
    StataStorageType, StataVariable,
};
use crate::estimation::result::{
    EstimationResult, FactorNote, MatrixNotes, NameNotes, cell_and_levels, has_level, note_key,
};
use crate::runtime::ado_loader::{
    OpenBrackets, OptionToken, ParsedCatFvOp, VarlistRules, base_mark_selection, bind_command_line,
    check_brackets, check_expression, expand_numlist, expand_varlist, expand_varlist_tagged,
    is_non_cat_fv_op, lagged_factor, parse_cat_fv_op, quoted_end, requote_string_option,
    resolve_var_abbrev, scan_syntax_options, split_top_hash_pieces, split_top_level_words,
    strip_enclosing_quotes, typed_number,
};
use crate::runtime::expr::{eval_expr, eval_inline_expr, eval_scalar_expr, parse_expr};
use crate::runtime::expr_ext::{
    DisplayFormat, display_width, format_display, parse_display_format,
};
use crate::runtime::source::is_valid_stata_name;
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// Whether `cmd_lower` is a utility command implemented by [`exec`].
#[must_use]
pub(crate) fn handles(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "gsort"
            | "unab"
            | "_pctile"
            | "kdensity"
            | "which"
            | "_rmcollright"
            | "orthog"
            | "q"
            | "qu"
            | "que"
            | "quer"
            | "query"
            | "range"
            | "snapspan"
            | "twoway__histogram_gen"
            | "_dots"
            | "_ms_findomitte"
            | "_ms_findomitted"
            | "_ms_lf_info"
            | "_ms_omit_info"
            | "_ms_parse_parts"
            | "_on_colon_parse"
            | "_getfilename"
            | "est_expand"
            | "mat_capp"
            | "mat_rapp"
            | "svmat"
            | "_fv_check_depvar"
            | "mlopts"
            | "opts_exclusive"
            | "xt_iis"
            | "xt_tis"
            | "_xt"
            | "_nobs"
            | "_evlist"
            | "_get_gropts"
            | "about"
            | "unabcmd"
            | "signestimationsample"
            | "checkestimationsample"
            | "ssd"
            | "_prefix_command"
            | "_prefix_clear"
            | "_prefix_note"
            | "_prefix_saving"
            | "_prefix_legend"
            | "_prefix_explist"
            | "_prefix_expand"
            | "_get_eformopts"
            | "_copy_mat_stripes"
            | "_matrix_table"
            | "_ms_display"
            | "_ms_element_info"
            | "_ms_extract_varlist"
            | "loneway"
            | "tabd"
            | "tabdi"
            | "tabdis"
            | "tabdisp"
            | "is_svy"
            | "_labels2names"
            | "ins"
            | "insp"
            | "inspe"
            | "inspec"
            | "inspect"
            | "kap"
            | "kappa"
            | "roccomp"
            | "roctab"
    )
}

/// Run utility command `cmd_lower` (see [`handles`]).
pub(crate) fn exec(
    session: &mut StataSession,
    cmd_lower: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match cmd_lower {
        "gsort" => exec_gsort(session, rest),
        "unab" => exec_unab(session, rest),
        "_pctile" => exec_pctile(session, rest),
        "kdensity" => exec_kdensity(session, rest),
        "which" => exec_which(session, rest),
        "_rmcollright" => exec_rmcollright(session, rest),
        "orthog" => exec_orthog(session, rest),
        "q" | "qu" | "que" | "quer" | "query" => exec_query(session, rest),
        "range" => exec_range(session, rest),
        "snapspan" => exec_snapspan(session, rest),
        "twoway__histogram_gen" => exec_histogram_gen(session, rest),
        "_dots" => exec_dots(rest),
        "_ms_findomitte" | "_ms_findomitted" => exec_ms_findomitted(session, rest),
        "_ms_lf_info" => exec_ms_lf_info(session, rest),
        "_ms_omit_info" => exec_ms_omit_info(session, rest),
        "_ms_parse_parts" => exec_ms_parse_parts(session, rest),
        "_on_colon_parse" => exec_on_colon_parse(session, rest),
        "_getfilename" => exec_getfilename(session, rest),
        "est_expand" => exec_est_expand(session, rest),
        "mat_capp" => exec_mat_app(session, rest, true),
        "mat_rapp" => exec_mat_app(session, rest, false),
        "svmat" => exec_svmat(session, rest),
        "_fv_check_depvar" => exec_fv_check_depvar(session, rest),
        "mlopts" => exec_mlopts(session, rest),
        "opts_exclusive" => exec_opts_exclusive(rest),
        "xt_iis" => exec_xt_iis(session, rest),
        "xt_tis" => exec_xt_tis(session, rest),
        "_xt" => exec_xt(session, rest),
        "_nobs" => exec_nobs(session, rest),
        "_evlist" => exec_evlist(session, rest),
        "_get_gropts" => exec_get_gropts(session, rest),
        "about" => exec_about(session),
        "unabcmd" => exec_unabcmd(session, rest),
        "signestimationsample" => exec_signestimationsample(session, rest),
        "checkestimationsample" => exec_checkestimationsample(session, rest),
        "ssd" => exec_ssd(session, rest),
        "_prefix_command" => exec_prefix_command(session, rest),
        "_prefix_clear" => exec_prefix_clear(session, rest),
        "_prefix_note" => exec_prefix_note(session, rest),
        "_prefix_saving" => exec_prefix_saving(session, rest),
        "_prefix_legend" => exec_prefix_legend(session, rest),
        "_prefix_explist" => exec_prefix_explist(session, rest),
        "_prefix_expand" => exec_prefix_expand(session, rest),
        "_get_eformopts" => exec_get_eformopts(session, rest),
        "_copy_mat_stripes" => exec_copy_mat_stripes(session, rest),
        "_matrix_table" => exec_matrix_table(session, rest),
        "_ms_display" => exec_ms_display(session, rest),
        "_ms_element_info" => exec_ms_element_info(session, rest),
        "_ms_extract_varlist" => exec_ms_extract_varlist(session, rest),
        "loneway" => exec_loneway(session, rest),
        "tabd" | "tabdi" | "tabdis" | "tabdisp" => {
            crate::commands::tabdisp::exec_tabdisp(session, rest)
        }
        "is_svy" => exec_is_svy(session, rest),
        "_labels2names" => exec_labels2names(session, rest),
        "ins" | "insp" | "inspe" | "inspec" | "inspect" => {
            crate::commands::inspect::exec_inspect(session, rest)
        }
        "kap" | "kappa" | "roccomp" | "roctab" => {
            crate::estimation::agreement_roc::exec(session, cmd_lower, rest)
        }
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

// ---------------------------------------------------------------------------------------------
// is_svy, _labels2names
// ---------------------------------------------------------------------------------------------

/// `is_svy`: `r(is_svy)` is 1 when the active estimates are survey results. Black-box Stata 19.5
/// goes by `e(prefix)`, which must be `svy`, or by an `e(N_psu)` of any kind.
fn exec_is_svy(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (main, options) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            101,
            "varlist, if, in, and using not allowed",
        ));
    }
    if !options.trim().is_empty() {
        return Err(opt_err(format!("option {} not allowed", options.trim())));
    }
    let e = session.e_returns();
    let survey = e.get_macro("prefix") == Some("svy")
        || e.get_scalar("N_psu").is_some()
        || e.get_macro("N_psu").is_some_and(|text| !text.is_empty())
        || e.get_matrix("N_psu").is_some();
    let r = session.r_returns_mut();
    r.set_scalar("is_svy", StataScalar::Float(f64::from(u8::from(survey))));
    Ok(())
}

/// Whether `text` opens more or fewer compound quotes than it closes, or begins a macro without its
/// end.
fn has_uneven_quotes(text: &str) -> bool {
    let marked = text.replace("`\"", "\u{1}");
    let closed = marked.matches("\"'").count();
    let is_open = |at| !marked[at..].contains('\'');
    marked.matches('\u{1}').count() != closed || marked.rfind('`').is_some_and(is_open)
}

/// `_labels2names varname [if] [in] [, options]`: a name for each distinct value of a variable,
/// made from its value label, for the columns of tables such as those of `proportion`.
///
/// Rules from black-box Stata 19.5, in ascending order of the values:
/// - The text of a value is the first 32 characters of its label. Without one it is the value in
///   `%18.0g` when the variable has a value label, else in `%9.0g`.
/// - The name is the text when that is the value in `%9.0g` and has only digits, or a valid name.
///   With `renumber` it can be any whole number, which may have a sign and blanks in front. Else,
///   and when the name is taken, it is the stub and the running number, which skips the names
///   that are taken.
/// - `name()` comes first in `s(namelist)`, and its words are taken.
/// - A label with uneven compound quotes is an error, which leaves `s()` as it is.
fn exec_labels2names(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(
        session,
        "varname(numeric) [if] [in] [, Indexfrom(integer 1) stub(name) Name(string asis) noLABel \
         Missing RENUMber noINTegers]",
        rest,
    )?;
    let given = |name: &str| !bound(&args, name).is_empty();
    let mut index: i64 = bound(&args, "indexfrom").parse().unwrap_or(1);
    let stub = match bound(&args, "stub") {
        "" => "_name_",
        stub => stub,
    };
    let variable = bound(&args, "varlist");

    let selection = base_mark_selection(
        session,
        bound(&args, "if"),
        bound(&args, "in"),
        "",
        "",
        false,
        false,
    )?;
    let column = session
        .dataset()
        .variable(variable)
        .map(StataVariable::data);
    let column = column
        .ok_or_else(|| SessionError::runtime(111, format!("variable {variable} not found")))?;
    let mut values: Vec<StataNum> = Vec::new();
    selection.try_for_each_row(|row| {
        let value = column
            .get_num(row)
            .filter(|v| given("missing") || !v.is_missing());
        values.extend(value);
        Ok::<(), SessionError>(())
    })?;
    values.sort_unstable_by(|a, b| a.cmp_stata(*b));
    values.dedup_by(|a, b| a.cmp_stata(*b) == Ordering::Equal);
    let count = values.len();
    let r = session.r_returns_mut();
    r.clear();
    if given("label") || count == 0 {
        r.set_scalar("N", StataScalar::Float(count as f64));
    }
    if count == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let labels = if given("label") {
        None
    } else {
        let name = session.dataset().variable(variable);
        let name = name.and_then(|v| v.value_label_name.clone());
        // `r()` is that of `label list`.
        let had_output = session.output_enabled();
        session.set_output_enabled(false);
        let list = format!("list {}", name.as_deref().unwrap_or_default());
        let listed = crate::commands::vars_egen::exec_vars_command(session, "label", &list);
        session.set_output_enabled(had_output);
        let known = listed.is_ok().then_some(name).flatten();
        known.and_then(|name| session.dataset().value_labels().get(&name))
    };
    let given_names = super::macros::unquoted_elements(bound(&args, "name"))?.join(" ");
    let given_names = given_names.trim_start();
    let mut names: Vec<String> = Vec::new();
    let taken = super::macros::unquoted_elements(given_names)?;
    let mut taken: std::collections::HashSet<String> = taken.into_iter().collect();
    let mut texts: Vec<String> = Vec::new();
    for value in &values {
        let label =
            labels.and_then(|labels| labels.get(&crate::commands::vars_egen::label_key(*value)?));
        let shown = |format| crate::runtime::expr_ext::format_display(*value, format);
        let number = shown("%9.0g").unwrap_or_default();
        let text: String = match label {
            Some(label) => {
                let start: String = label.chars().take(32).collect();
                start.trim_end_matches(' ').to_string()
            }
            None if labels.is_some() => shown("%18.0g").unwrap_or_default(),
            None => number.clone(),
        };
        if has_uneven_quotes(&text) {
            return Err(SessionError::runtime(132, "too few quotes"));
        }
        let mut start = text.as_str();
        if given("renumber") {
            start = start.trim_start_matches(' ');
        }
        let unsigned = start.strip_prefix(['+', '-']).filter(|_| given("renumber"));
        let digits = unsigned.unwrap_or(start);
        let is_zero = digits.bytes().all(|b| b == b'0');
        let usable = if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            let is_negative = start.starts_with('-') && !is_zero;
            !given("integers") && !is_negative && (given("renumber") || text == number)
        } else {
            // `_cons` and names such as `str5` are fine here.
            crate::commands::is_valid_stata_name_syntax(&text)
                && (!is_reserved_stata_name(&text)
                    || text == "_cons"
                    || (text.starts_with("str") && text != "strL"))
        };
        let name = if usable && !taken.contains(start) {
            start.to_string()
        } else {
            while taken.contains(&format!("{stub}{index}")) {
                index += 1;
            }
            format!("{stub}{index}")
        };
        index += 1;
        taken.insert(name.clone());
        names.push(name);
        if text.contains(' ') {
            texts.push(format!("`\"{text}\"'"));
        } else if !text.is_empty() {
            texts.push(text);
        }
    }

    let s = session.s_returns_mut();
    s.clear();
    s.set_macro("labels", retokenize(&texts.join(" "), true));
    let names = names.join(" ");
    let namelist = format!("{given_names} {names}");
    s.set_macro("namelist", namelist.trim_start());
    s.set_macro("names", names);
    s.set_macro("indexfrom", index.to_string());
    s.set_macro("n_cat", count.to_string());
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// set matsize / set seed <statecode>, query memory
// ---------------------------------------------------------------------------------------------

/// Stata/SE `set matsize` bounds.
const MATSIZE_RANGE: std::ops::RangeInclusive<u32> = 10..=11_000;

/// The most observations a dataset of Stata/SE can have (`help limits`).
const MAX_OBS: u64 = 2_147_483_619;

/// Whether `set obs` takes `text`: digits, which a `+` may precede (black-box Stata 19.5).
fn is_obs_count(text: &str) -> bool {
    let digits = text.strip_prefix('+').unwrap_or(text);
    digits.bytes().all(|b| b.is_ascii_digit()) && digits.parse::<u64>().is_ok_and(|n| n <= MAX_OBS)
}

/// The `set` forms handled here: `set matsize #` and `set seed` / `set rngstate` with a state
/// code from `c(seed)` (`X...`). Returns `false` for every other setting (the caller runs the
/// generic `set`).
pub(crate) fn exec_set(session: &mut StataSession, rest: &str) -> Result<bool, SessionError> {
    let (main, _) = split_options(rest);
    let main = main.trim();
    let Some(setting) = main.split_whitespace().next() else {
        return Ok(false);
    };
    let value = main[setting.len()..].trim();
    // With the comma and the text behind it, which only some settings take.
    let typed_value = rest.trim_start()[setting.len()..].trim();
    match setting.to_ascii_lowercase().as_str() {
        "mat" | "mats" | "matsi" | "matsiz" | "matsize" => {
            let n = match crate::runtime::expr::eval_scalar_expr(session, value) {
                Ok(StataScalar::Float(v)) if v.fract() == 0.0 => v,
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        "set matsize requires an integer",
                    ));
                }
            };
            let (lo, hi) = (*MATSIZE_RANGE.start(), *MATSIZE_RANGE.end());
            if n < f64::from(lo) || n > f64::from(hi) {
                return Err(SessionError::runtime(
                    198,
                    format!("matsize must be between {lo} and {hi}"),
                ));
            }
            session.set_matsize(n as u32);
            Ok(true)
        }
        "se" | "see" | "seed" | "rngstate" | "rng" if setting.contains(char::is_uppercase) => Err(
            // Black-box Stata 19.5: these names are case-sensitive.
            SessionError::runtime(199, format!("set {setting} not recognized")),
        ),
        name @ ("se" | "see" | "seed" | "rngstate") => {
            // Black-box Stata 19.5: a state code of the generator in use or, for `seed`, a number
            // written out, of which the sign and the fraction do not count. No options.
            let value = rest.trim()[setting.len()..].trim();
            let number = || {
                let literal = value.bytes().all(|b| b"0123456789+-.eEdD".contains(&b));
                let v: f64 = value.replace(['d', 'D'], "e").parse().ok()?;
                (name != "rngstate" && literal && (-2_147_483_648.0..=2_147_483_647.0).contains(&v))
                    .then(|| (v as i32).wrapping_abs() as u64)
            };
            if let Some(seed) = number() {
                session.reseed_rng(seed);
            } else {
                let state = session.rng_state().with_state_code(value).ok_or_else(|| {
                    SessionError::runtime(198, format!("set {setting}: invalid value"))
                })?;
                session.set_rng_state(state);
            }
            Ok(true)
        }
        // Black-box Stata 19.5: this takes a number as typed, so malformed expressions have no
        // return codes of their own.
        "obs" if !typed_value.is_empty() && !is_obs_count(typed_value) => {
            // Whether text follows a complete number: `3 4`, `-3]`, `3, clear`.
            let digits = typed_value.strip_prefix(['+', '-']).unwrap_or(typed_value);
            let len = digits.bytes().take_while(u8::is_ascii_digit).count();
            let (number, rest) = digits.split_at(len);
            let ends_number =
                |c: char| c.is_ascii() && !c.is_alphanumeric() && !"+-._%".contains(c);
            let is_count = !number.is_empty() && is_obs_count(number);
            let rc = if is_count && rest.starts_with(ends_number) {
                101
            } else {
                198
            };
            let message = format!("'{typed_value}' found where number expected");
            Err(SessionError::runtime(rc, message))
        }
        "level" => {
            crate::runtime::ado_spine::exec_set_level(session, value)?;
            Ok(true)
        }
        // No effect on results, but `c()` shows the name of a scheme.
        "scheme" if setting == "scheme" => {
            let in_name = |c: char| c.is_alphanumeric() || "_-.".contains(c);
            if !value.is_empty() && value.chars().all(in_name) {
                super::system_settings::store(session, "scheme", value);
            }
            Ok(true)
        }
        // With a capital letter Stata doesn't know them.
        name if name == setting && super::system_settings::is_kept(name) => {
            super::system_settings::store(session, name, value);
            Ok(true)
        }
        "checksum" if setting == "checksum" => {
            let (_, options) = split_options(rest);
            let error = |rc, message: &str| Err(SessionError::runtime(rc, message));
            match value.split_whitespace().collect::<Vec<_>>()[..] {
                ["on" | "off"] => {}
                ["on" | "off", ..] => return error(101, "varlist not allowed"),
                [] if typed_value.is_empty() => return error(100, "on or off required"),
                _ => return error(198, "set checksum: on or off expected"),
            }
            let options = parse_options(options)?;
            let known = |name: &str| name.len() > 3 && "permanently".starts_with(name);
            let taken = options
                .iter()
                .all(|o| o.arg.is_none() && known(&o.raw_name));
            if options.len() > 1 || !taken {
                return error(198, "set checksum: only permanently is allowed");
            }
            session.ado_spine_mut().checksum_on = value == "on";
            Ok(true)
        }
        _ if "graphics".starts_with(setting) => {
            let end = typed_value.find([' ', '\t', ',']);
            let (word, extra) = typed_value.split_at(end.unwrap_or(typed_value.len()));
            let error = |rc, message: &str| Err(SessionError::runtime(rc, message));
            match (word, extra) {
                ("on" | "off", "") => {}
                ("on" | "off", _) => return error(101, "options not allowed"),
                ("", "") => return error(100, "set graphics: on or off required"),
                _ => return error(198, "set graphics: on or off expected"),
            }
            session.ado_spine_mut().graphics_off = word == "off";
            Ok(true)
        }
        "sortseed" | "sortrngstate" => {
            let stream =
                SortStream::from_code(value).or_else(
                    || match crate::runtime::expr::eval_scalar_expr(session, value) {
                        Ok(StataScalar::Float(v)) => SortStream::from_seed(v),
                        _ => None,
                    },
                );
            let invalid = || SessionError::syntax(format!("set {setting}: invalid number"));
            session.set_sort_stream(stream.ok_or_else(invalid)?);
            Ok(true)
        }
        // Black-box Stata 19.5: a number written out, from 1 to 32,768. It turns on the stream
        // generator, whatever the version and the generator before; `set rng` turns it off.
        "rngstream" if setting == "rngstream" => match typed_value.parse::<u32>() {
            Ok(stream @ 1..=32_768) => {
                super::system_settings::store(session, "rngstream", &stream.to_string());
                session.select_rng(crate::runtime::rng::RngSetting::Mt64s);
                Ok(true)
            }
            _ => Err(SessionError::runtime(
                198,
                format!("set {setting}: invalid number"),
            )),
        },
        "rng" => {
            let value = rest.trim()[setting.len()..].trim();
            let (name, extra) = value.split_at(value.find([' ', '\t', ',']).unwrap_or(value.len()));
            let rng = crate::runtime::rng::RngSetting::from_name(name)
                .ok_or_else(|| SessionError::runtime(198, format!("rng {name} invalid")))?;
            if !extra.is_empty() {
                return Err(SessionError::runtime(101, "options not allowed"));
            }
            session.select_rng(rng);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The groups of settings `query` shows. The letters after the dot may be left off.
const QUERY_GROUPS: &str = "mem.ory out.put inter.face graph.ics net.work up.date trace. mata. \
    java. lapack. putdocx. putpdf. python. rng. sort. unicode. random. oth.er eff.iciency born. \
    pagesize.";

/// `query [group]`: shows settings. Only what it saves is reproduced (black-box Stata 19.5):
/// `memory` fills `r()`, `graphics` and `pagesize` empty it, and `born` leaves the build date of the executable
/// as a `%td` number in `$S_1`. The other groups change nothing.
fn exec_query(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let word = rest.trim();
    let group = QUERY_GROUPS.split_whitespace().find_map(|group| {
        let (short, _) = group.split_once('.')?;
        let known = word.starts_with(short) && group.replace('.', "").starts_with(word);
        known.then_some(short)
    });
    match group {
        None if !word.is_empty() => return Err(opt_err("invalid syntax")),
        Some("born") => {
            session.write_output_line(&format!("    {}", super::ado_spine::BORN_DATE));
            session.set_global_macro("S_1", super::ado_spine::BORN_DATE_TD.to_string());
        }
        Some("graph" | "pagesize") => session.r_returns_mut().clear(),
        Some("mem") => {
            let matsize = f64::from(session.matsize());
            session.write_output_line(&format!("    matsize       {matsize}"));
            // Rustata has no `set maxvar`.
            let (maxvar, segment) = (5000.0, 33_554_432.0);
            let results = session.r_returns_mut();
            results.clear();
            for (name, value) in [
                ("maxvar", maxvar),
                ("memory", segment / 1024.0),
                ("matsize", matsize),
                ("m_memory", segment),
                ("m_maxvar", 927.0 * maxvar + 1521.0),
                ("m_matsize", 8.0 * matsize * (matsize + 11.0)),
                ("niceness", 5.0),
                ("min_memory", 0.0),
                ("max_memory", f64::NAN),
                ("segmentsize", segment),
            ] {
                results.set_scalar(name, StataScalar::from_f64(value));
            }
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// range, snapspan, twoway__histogram_gen
// ---------------------------------------------------------------------------------------------

fn already_defined(name: &str) -> SessionError {
    SessionError::runtime(110, format!("variable {name} already defined"))
}

/// `range newvar first last [#]`: `#` values (or one for each observation) from `first` to `last`
/// at equal distances. The data grow to `#` observations, also when an error follows.
fn exec_range(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let words = super::tokenize_program_args(rest);
    // Only the fifth word is looked at: when it is empty, more may follow.
    let (name, first, last, count) = match words.as_slice() {
        [name, first, last] => (name, first, last, ""),
        [name, first, last, count] => (name, first, last, count.as_str()),
        [name, first, last, count, fifth, ..] if fifth.is_empty() => {
            (name, first, last, count.as_str())
        }
        _ => return Err(opt_err("invalid syntax")),
    };
    if !is_valid_stata_varname(name) {
        return Err(opt_err(format!("{name} invalid name")));
    }
    if session.dataset().variable(name).is_some() {
        return Err(already_defined(name));
    }
    let present = session.dataset().n_obs();
    let count = match count.trim_matches(' ') {
        _ if count.is_empty() => present,
        count if is_obs_count(count) => count.parse().unwrap_or_default(),
        _ => 0,
    };
    if count == 0 {
        return Err(opt_err("the number of observations must be positive"));
    }
    if count > present {
        let changed = session.dataset().is_dirty();
        session.dataset_mut().set_obs(count)?;
        // New rows alone do not make the data count as changed.
        if !changed {
            session.dataset_mut().mark_clean();
        }
    }
    let steps = count - 1;
    let values = format!("({first}) + (({last}) - ({first})) * ((_n - 1) / {steps})");
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    let line = format!("{name} = {values} in 1/{count}");
    let result = crate::commands::data::exec_generate(session, &line);
    session.set_output_enabled(shown);
    result
}

/// `snapspan idvar timevar events [, generate(newvar) replace]`: turns snapshots, which describe a
/// subject at a time, into spans, which end at that time. The events stay where they are, and every
/// other variable takes its value from the row before of the same subject. So does `e(sample)`.
fn exec_snapspan(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(session, "varlist(min=3) [, Generate(string) replace]", rest)?;
    let names = bound(&args, "varlist").split_whitespace();
    let names: Vec<String> = names.map(String::from).collect();
    let [id, time, events @ ..] = names.as_slice() else {
        return Err(SessionError::runtime(102, "too few variables specified"));
    };
    let replace = !bound(&args, "replace").is_empty();
    let generate = Some(bound(&args, "generate").trim()).filter(|name| !name.is_empty());
    if let Some(name) = generate {
        if !is_valid_stata_varname(name) {
            return Err(opt_err(format!("{name} invalid name")));
        }
        if session.dataset().variable(name).is_some() {
            return Err(already_defined(name));
        }
    }

    let set_count = |session: &mut StataSession, count: usize| {
        let results = session.r_returns_mut();
        results.clear();
        results.set_scalar("N", StataScalar::from_f64(count as f64));
    };
    let column = |session: &StataSession, name: &str| {
        let variable = session.dataset().variable(name);
        let missing = || SessionError::runtime(111, format!("variable {name} not found"));
        variable.map(StataVariable::data_arc).ok_or_else(missing)
    };
    let rows = session.dataset().n_obs();
    for name in [id, time] {
        let data = column(session, name)?;
        if name == time && !data.is_numeric() {
            let message = format!("{name} is a string variable");
            return Err(SessionError::runtime(109, message));
        }
        let missing = |row: &usize| data.get(*row).is_some_and(|value| value.is_missing());
        let missing = (0..rows).filter(missing).count();
        set_count(session, missing);
        if missing > 0 {
            let message = format!("{name} has missing values");
            return Err(SessionError::runtime(459, message));
        }
    }
    let changed = session.dataset().is_dirty();
    crate::commands::data::exec_sort(session, &format!("{id} {time}"))?;
    let (ids, times) = (column(session, id)?, column(session, time)?);
    let follows = |row: usize| row > 0 && ids.cmp_rows(row - 1, row) == Ordering::Equal;
    let ties = |row: usize| follows(row) && times.cmp_rows(row - 1, row) == Ordering::Equal;
    // Rows that all have the same time count once.
    let ties = (0..rows).filter(|&row| ties(row) && !ties(row - 1)).count();
    set_count(session, ties);
    if ties > 0 {
        let message = format!("{id} has several observations at the same {time}");
        return Err(SessionError::runtime(459, message));
    }
    if rows == 0 {
        return Err(SessionError::runtime(111, "no observations"));
    }
    if changed && !replace {
        set_count(session, rows);
        // Stata counts a helper variable of its own.
        let variables = StataScalar::from_f64(session.dataset().n_vars() as f64 + 1.0);
        session.r_returns_mut().set_scalar("k", variables);
        let message = "no; dataset in memory has changed since last saved";
        return Err(SessionError::runtime(4, message));
    }
    // The first and the last row of the subject of each row.
    let starts: Vec<usize> = (0..rows).filter(|&row| !follows(row)).collect();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(rows);
    for (at, &start) in starts.iter().enumerate() {
        let end = starts.get(at + 1).copied().unwrap_or(rows);
        spans.extend(std::iter::repeat_n((start, end - 1), end - start));
    }
    if spans.iter().any(|(start, end)| start == end) {
        set_count(session, starts.len());
    }
    if starts.len() == rows {
        let message = "every subject has a single observation";
        return Err(SessionError::runtime(2000, message));
    }
    if events.contains(id) {
        return Err(SessionError::runtime(5, "not sorted"));
    }
    // The row `rows` stands for a missing value.
    let gather = |data: &ColumnData, source: &dyn Fn(usize) -> usize| {
        let mut data = data.clone();
        data.extend_missing(1);
        data.gather_rows(&(0..rows).map(source).collect::<Vec<usize>>())
    };
    let before = |row: usize| if spans[row].0 == row { rows } else { row - 1 };
    // A variable named among the events stays, and named again it moves up. The time counts as
    // named once.
    let variables = session.dataset().variables().iter();
    let names: Vec<String> = variables.map(|variable| variable.name.clone()).collect();
    if let Some(name) = generate {
        let mut entry = StataVariable::new(name, gather(&times, &before));
        entry.label = Some("Entry time".to_string());
        if let Some(time) = session.dataset().variable(time) {
            entry.display_format.clone_from(&time.display_format);
        }
        session.dataset_mut().add_variable(entry)?;
    }
    for name in names.iter().filter(|name| *name != id) {
        let mentions = events.iter().filter(|event| *event == name).count();
        let data = column(session, name)?;
        let data = match mentions + usize::from(name == time) {
            0 => gather(&data, &before),
            1 => continue,
            mentions => gather(&data, &|row| match spans[row] {
                (start, _) if start == row => row,
                (_, end) if row + mentions - 1 <= end => row + mentions - 1,
                _ => rows,
            }),
        };
        session.dataset_mut().replace_variable_data(name, data)?;
    }
    let order = vec![id.clone(), time.clone()];
    let data = session.dataset_mut();
    if let Some(sample) = data.active_sample() {
        let moved = (0..rows).map(|row| spans[row].0 != row && sample[row - 1]);
        let moved = moved.collect();
        data.set_active_sample(Some(moved))?;
    }
    data.set_sort_keys(order);
    data.mark_dirty();
    Ok(())
}

/// The names of `generate(height x [, replace])`.
fn histogram_targets(
    session: &StataSession,
    text: &str,
) -> Result<Option<[String; 2]>, SessionError> {
    let args = bind_command_line(session, "[namelist] [, replace]", text)?;
    let replace = !bound(&args, "replace").is_empty();
    let names: Vec<&str> = bound(&args, "namelist").split_whitespace().collect();
    if names.is_empty() && !replace {
        return Ok(None);
    }
    let [height, x] = names.as_slice() else {
        return Err(opt_err("generate() needs two new variables"));
    };
    for name in [height, x] {
        if !is_valid_stata_varname(name) {
            return Err(opt_err(format!("{name} invalid name")));
        }
        if height == x || (!replace && session.dataset().variable(name).is_some()) {
            return Err(already_defined(name));
        }
    }
    Ok(Some([height.to_string(), x.to_string()]))
}

/// A call of `twoway__histogram_gen` that has something to do.
struct HistogramCall {
    args: Vec<(String, String)>,
    scale: &'static str,
    /// The weight of every row, 0 outside the sample.
    weights: Vec<f64>,
    generate: Option<[String; 2]>,
}

/// Reads the call. `if` and the weight still see the `r()` of the caller.
fn histogram_call(
    session: &StataSession,
    rest: &str,
) -> Result<Option<HistogramCall>, SessionError> {
    let args = bind_command_line(
        session,
        "varname(numeric) [if/] [in/] [fweight/] [, display RETurn GENerate(string asis) \
         bin(numlist max=1 integer >0) Width(numlist max=1 >0) start(numlist max=1) DISCrete \
         DENsity FRACtion percent FREQuency]",
        rest,
    )?;
    let text = |name: &str| Some(bound(&args, name)).filter(|value| !value.is_empty());
    if text("bin").is_some() && text("width").or(text("discrete")).is_some() {
        let message = "bin() may not be combined with width() or discrete";
        return Err(opt_err(message));
    }
    let mut scales = ["Density", "Fraction", "Percent", "Frequency"]
        .into_iter()
        .filter(|scale| text(&scale.to_lowercase()).is_some());
    let scale = scales.next().unwrap_or("Density");
    if let Some(second) = scales.next() {
        return Err(SessionError::option_not_allowed(&second.to_lowercase()));
    }
    let range = text("in").map(parse_in_range).transpose()?;
    let mask = eval_row_mask(session, text("if"), range.as_ref())?;
    let weight = text("weight").map(|kind| (kind.to_string(), bound(&args, "exp").to_string()));
    // The names of `generate()` are read before the values of the weight.
    let weights = match histogram_weights(session, weight.as_ref(), &mask) {
        Err(error) if !matches!(error.rc(), 401 | 402) => return Err(error),
        weights => weights,
    };
    let generate = histogram_targets(session, bound(&args, "generate"))?;
    if generate.is_none() && text("display").or(text("return")).is_none() {
        return Ok(None);
    }
    let weights = weights?;
    let reads_r = |exp: &str| {
        let mut calls = exp.match_indices("r(");
        calls.any(|(at, _)| !exp[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_'))
    };
    if generate.is_some()
        && reads_r(bound(&args, "exp"))
        && weights.iter().any(|weight| *weight > 0.0)
    {
        // Stata reads the weight again for the heights, from the `r()` of its own steps.
        let what = "twoway__histogram_gen: r() in the weight with generate()";
        return Err(SessionError::not_implemented(what));
    }
    Ok(Some(HistogramCall {
        scale,
        weights,
        generate,
        args,
    }))
}

/// `twoway__histogram_gen varname [if] [in] [fweight] [, generate(height x [, replace]) display …]`:
/// the bars of a histogram. `generate()` stores the height and the middle of every bar that is not
/// empty in the first rows, and with `start()` also the start, as a bar without a height. It,
/// `display` and `return` fill `r()`. The arithmetic gives every bit of Stata 19.5.
fn exec_histogram_gen(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let call = histogram_call(session, rest);
    session.r_returns_mut().clear();
    let Some(HistogramCall {
        args,
        scale,
        weights,
        generate,
    }) = call?
    else {
        return Ok(());
    };
    let text = |name: &str| Some(bound(&args, name)).filter(|value| !value.is_empty());
    let number = |name: &str| text(name).and_then(|value| value.parse::<f64>().ok());
    let discrete = text("discrete").is_some();
    let source = session.dataset().variable(bound(&args, "varlist")).cloned();
    let source = source.ok_or_else(|| SessionError::runtime(111, "variable not found"))?;

    // The variables Stata makes on the way and in the end have the type of `set type`. A number
    // that is too large for a `float` is missing there.
    let double = session.default_numeric_type() == StataStorageType::Double;
    let typed = |value: f64| match StataNum::from_f64(value) {
        number if double => number.finite().unwrap_or(f64::NAN),
        number => {
            let single = number.to_packed_float();
            if single.is_missing() {
                f64::NAN
            } else {
                f64::from(single.raw())
            }
        }
    };
    let value = |(row, &weight): (usize, &f64)| {
        let value = source.data().get_num(row).filter(|_| weight > 0.0)?;
        Some((value.finite()?, weight))
    };
    let sample: Vec<(f64, f64)> = weights.iter().enumerate().filter_map(value).collect();
    let mut bars: Vec<(StataNum, f64)> = Vec::new();
    // Without observations Stata returns one bar of nothing, and `n_x` also for `display`.
    let mut results = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    if !sample.is_empty() {
        let low = sample.iter().fold(f64::INFINITY, |low, x| low.min(x.0));
        let high = sample
            .iter()
            .fold(f64::NEG_INFINITY, |high, x| high.max(x.0));
        let count: f64 = sample.iter().map(|value| value.1).sum();
        let start = number("start").unwrap_or(low);
        if start > low && (start - low) / (start.abs() + 1.0) > 1e-5 {
            return Err(opt_err("start() must not be above the smallest value"));
        }
        let (edge, width, bins) = if discrete {
            // The smallest distance between two values.
            let mut values: Vec<f64> = sample.iter().map(|x| typed(x.0)).collect();
            values.sort_by(f64::total_cmp);
            let steps = values.windows(2).map(|pair| typed(pair[1] - pair[0]));
            let step = steps.filter(|step| *step > 0.0).reduce(f64::min);
            let width = number("width").or(step).unwrap_or(1.0);
            let edge = low - width / 2.0;
            (edge, width, ((high - edge) / width + 0.5).floor())
        } else if text("width").is_some() || low == high {
            let width = number("width").unwrap_or(1.0);
            (start, width, ((high - start) / width).ceil().max(1.0))
        } else {
            let default = count.sqrt().min(10.0 * count.ln() / 10f64.ln());
            let bins = number("bin").unwrap_or_else(|| default.floor().max(1.0));
            (start, (high - start) / bins, bins)
        };
        let height = |filled: f64| match scale {
            "Density" => match StataNum::from_f64(count * width).finite() {
                Some(area) => filled / area,
                None => f64::NAN,
            },
            "Fraction" => filled / count,
            "Percent" => 100.0 * (filled / count),
            _ => filled,
        };
        // The bits of numbers that are not negative have the order of the numbers.
        let mut counts: BTreeMap<u64, f64> = BTreeMap::new();
        for (value, weight) in &sample {
            // The end of the last bar belongs to it. With a start above all values the width is
            // negative, and there are bars behind the last one.
            let bar = match typed(((value - edge) / width).floor()) {
                bar if bar == bins => typed(bins - 1.0),
                // A bar whose number does not fit is left out.
                bar if bar.is_nan() => continue,
                bar if bar > 0.0 => bar,
                _ => 0.0,
            };
            *counts.entry(bar.to_bits()).or_default() += weight;
        }
        bars.extend(counts.into_iter().map(|(bar, filled)| {
            let middle = edge + width / 2.0 + f64::from_bits(bar) * width;
            (StataNum::from_f64(height(typed(filled))), middle)
        }));
        if let Some(start) = number("start") {
            bars.push((StataNum::Missing(StataMissing::Dot), start));
        }
        bars.truncate(weights.len());
        let density = scale == "Density";
        let area = if density { 1.0 } else { height(count) * width };
        let (rows, end) = (bars.len() as f64, edge + bins * width);
        results = [rows, count, bins, width, start, edge, end, area];
    }
    // With a start at the maximum, as far as the tolerance allows it, no bar has a width.
    let flat = results[3] == 0.0 && !sample.is_empty();
    let names = ["n_x", "N", "bin", "width", "start", "min", "max", "area"];
    let returned = session.r_returns_mut();
    for (name, value) in names.into_iter().zip(results) {
        if name != "n_x" || (generate.is_some() && !flat) || sample.is_empty() {
            returned.set_scalar(name, StataScalar::from_f64(value));
        }
    }
    returned.set_macro("type", scale.to_lowercase());

    let Some([height, x]) = generate else {
        return Ok(());
    };
    if flat {
        return Err(SessionError::runtime(111, "the bars have no width"));
    }
    let column = |value: &dyn Fn(&(StataNum, f64)) -> StataNum| {
        let missing = StataNum::Missing(StataMissing::Dot);
        let values = (0..weights.len()).map(|row| bars.get(row).map_or(missing, value));
        if double {
            return ColumnData::Double(values.map(StataNum::to_packed_double).collect());
        }
        ColumnData::Float(values.map(StataNum::to_packed_float).collect())
    };
    let mut heights = StataVariable::new(height, column(&|bar| bar.0));
    heights.label = Some(scale.to_string());
    let mut middles = StataVariable::new(x, column(&|bar| StataNum::from_f64(bar.1)));
    let made = if sample.is_empty() {
        [heights, middles]
    } else {
        let name = || source.name.clone();
        middles.label = Some(source.label.clone().unwrap_or_else(name));
        middles.display_format = source.display_format.clone();
        [middles, heights]
    };
    let data = session.dataset_mut();
    let order = data.sort_keys().to_vec();
    for mut variable in made {
        // Added before the old one goes, because data without a variable lose their rows. The `__`
        // of a temporary variable leaves it to `name` whether the data count as changed.
        let name = std::mem::replace(&mut variable.name, "__ ".to_string());
        data.add_variable(variable)?;
        if data.variable(&name).is_some() {
            data.remove_variable(&name)?;
        }
        data.rename_variable("__ ", &name)?;
    }
    // The data are sorted as before, also by a variable that has other values now.
    if data.sort_keys() != order {
        session.without_sort_numbers(|session| {
            crate::commands::data::exec_sort(session, &format!("{}, stable", order.join(" ")))
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _dots
// ---------------------------------------------------------------------------------------------

/// `_dots 0 [, title(str) reps(#) nodots]` / `_dots i rc`: the replication progress display
/// (`i` and `rc` may be numbers or scalar names). The progress output itself is not
/// reproduced.
fn exec_dots(rest: &str) -> Result<(), SessionError> {
    let (main, _) = split_options(rest);
    if (1..=2).contains(&main.split_whitespace().count()) {
        Ok(())
    } else {
        Err(SessionError::syntax("_dots # [rc]"))
    }
}

// ---------------------------------------------------------------------------------------------
// _ms_omit_info / _ms_parse_parts
// ---------------------------------------------------------------------------------------------

/// One parsed component of a matrix-stripe term (`x`, `o.x`, `c.x`, `co.L2.x`, `e.y`, `L2e.y`,
/// `o./cut1`, `1b.g`, `1bno.g`, `1obn.g`, `i1b.g`, `i2vs1b.g`, `r2vs1o.g`, `u2o.g`, `rr2vs1.g`,
/// `b.1.g`, `bn.x`, `1.L.g`, `_cons`, etc.).
#[derive(Debug, Clone)]
struct StripeComponent {
    name: String,
    /// Canonical factor level (`"0"`, `"1"`, `"2"`, ...) without leading zeros.
    level: Option<String>,
    /// Canonical time-series operator (`L`, `L2DS2S4`, ...), `None` when empty/cancelled.
    ts_op: Option<String>,
    /// True if this component is omitted (`o`, `b`, `bno`, `obn`). Note: `bn` is NOT omitted.
    omitted: bool,
    /// True if this component is an omitted base level (`b` without `n`).
    base: bool,
    /// True if this component is an error/residual term (`e.y`, `L2e.y`).
    is_error: bool,
    /// True if this component fell back to a literal because a factor-level operator targeted a
    /// non-identifier segment (`1.5`, `o.1.5`, `1b./cut1`), which `@`/`|` rejects as LHS.
    fell_back_from_factor: bool,
}

#[derive(Debug, Clone)]
struct StripeFunction {
    name: String,
    omitted: bool,
}

#[derive(Debug, Clone)]
enum InteractionPart {
    Function(StripeFunction),
    Component(StripeComponent),
}

impl InteractionPart {
    fn is_omitted(&self) -> bool {
        match self {
            Self::Function(f) => f.omitted,
            Self::Component(c) => c.omitted,
        }
    }
}

/// Result of parsing a full matrix stripe term (`_ms_parse_parts` / `_ms_omit_info`).
#[derive(Debug, Clone)]
enum ParsedStripe {
    /// Single variable, factor, error term, literal (`1.5`, `.x`), or opaque name (`/cut1`, `a b`).
    Single {
        comp: StripeComponent,
        /// Empty quoted / bare-colon inputs (`""`, `"  "`, `"/"`, `":"`, `"eq1:"`) report
        /// `r(k_var) = 1` in StataNow/SE 19.5 while unquoted empty / `eq1:` report `0`.
        empty_k_var: f64,
    },
    /// Function-shaped stripe such as `var(e.y)`, `cov(e.x,e.y)`, or `foo()`.
    Function(StripeFunction),
    /// `#` / `@` / `|`-delimited interaction of 2 or more components, stably partitioned into
    /// functions (`k_func`), factors (`k_fac`), then continuous/error variables (`k_var`).
    Interaction {
        parts: Vec<InteractionPart>,
        /// Black-box Stata 19.5: an interaction is omitted iff EVERY component is omitted/base.
        omitted: bool,
    },
}

impl ParsedStripe {
    fn is_omitted(&self) -> bool {
        match self {
            Self::Single { comp, .. } => comp.omitted,
            Self::Function(f) => f.omitted,
            Self::Interaction { omitted, .. } => *omitted,
        }
    }
}

/// Extract the first Stata quoted string token (`"..."` or nested `` `"..."' ``) starting at the
/// beginning of `s`, returning `Some((inner, remainder_after_closing_quote))`.
fn split_first_quoted_token(s: &str) -> Option<(&str, &str)> {
    if let Some(rest) = s.strip_prefix("`\"") {
        let bytes = rest.as_bytes();
        let mut depth = 1usize;
        let mut i = 0usize;
        while i + 1 < bytes.len() {
            if bytes[i] == b'`' && bytes[i + 1] == b'"' {
                depth += 1;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' && bytes[i + 1] == b'\'' {
                depth -= 1;
                if depth == 0 {
                    return Some((&rest[..i], &rest[i + 2..]));
                }
                i += 2;
                continue;
            }
            i += 1;
        }
        return Some((rest, ""));
    }
    if let Some(rest) = s.strip_prefix('"') {
        return match rest.find('"') {
            Some(end) => Some((&rest[..end], &rest[end + 1..])),
            None => Some((rest, "")),
        };
    }
    None
}

/// Normalize leading zeros on a factor level string (`"00"` -> `"0"`, `"01"` -> `"1"`).
fn normalize_factor_level(digits: &str) -> String {
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Try to parse a prefixed factor/contrast level starting at `s` (`i2`, `i2vs1`, `r2`, `r2vs1`,
/// `ar2`, `ar2vs1`, `rr2`, `rr2vs1`, `j2`, `j2vs1`, `jw2`, `jw2vs1`, `a2`, `g2`, `gw2`, `h2`,
/// `hw2`, `p1`, `pw1`, `q1`, `qw1`, `u2` — case-insensitive).
/// Returns `Some((normalized_level, is_contrast, consumed_bytes))`.
fn parse_prefixed_factor_level(s: &str) -> Option<(String, bool, usize)> {
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let b0 = bytes[0].to_ascii_lowercase();
    let b1 = bytes[1].to_ascii_lowercase();
    let (prefix_len, is_contrast, allows_vs) = if bytes[1].is_ascii_digit() {
        match b0 {
            b'i' => (1, false, true),
            b'r' | b'j' => (1, true, true),
            b'a' | b'g' | b'h' | b'p' | b'q' | b'u' => (1, true, false),
            _ => return None,
        }
    } else if bytes.len() >= 3 && bytes[2].is_ascii_digit() {
        match (b0, b1) {
            (b'a' | b'r', b'r') | (b'j', b'w') => (2, true, true),
            (b'g' | b'h' | b'p' | b'q', b'w') => (2, true, false),
            _ => return None,
        }
    } else {
        return None;
    };

    let mut i = prefix_len;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let level = normalize_factor_level(&s[prefix_len..i]);
    if allows_vs
        && i + 2 < bytes.len()
        && bytes[i].eq_ignore_ascii_case(&b'v')
        && bytes[i + 1].eq_ignore_ascii_case(&b's')
        && bytes[i + 2].is_ascii_digit()
    {
        i += 2;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    Some((level, is_contrast, i))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpParseErr {
    /// Syntactically valid operators that conflict (`c.1.5`, `D.1.5`, `1bo.5`, `o.e./cut1`,
    /// `b.123`): always `r(198)` regardless of whether the target segment is a Stata identifier.
    Conflict,
    /// Unrecognized operator character (`z.5`, `z./cut1` vs `z.x`): `r(198)` when targeting a
    /// valid Stata identifier, literal fallback when targeting a non-identifier.
    Unknown,
}

/// Parse one component (`x`, `o.x`, `c.x`, `co.L2.x`, `e.y`, `L2e.y`, `o./cut1`, `o.123`,
/// `1b.L.g`, `b.1.g`, `bn.x`, `1bno.g`, `1obn.g`, `i1b.g`, `i2vs1b.g`, `bi2.g`, `oi2.g`,
/// `Li2.g`, `r2vs1o.g`, `u2o.g`, `rr2vs1.g`, `1.5`, `/cut1`, `.x`, etc.).
/// When `allow_leading_dot` is true (top-level single terms, not inside `#`/`@`/`|`), leading-dot
/// literals (`.`, `.x`, `.1.g`, `...x`) pass through as `variable` while `..x` still fails `r(198)`.
fn parse_stripe_component(raw: &str, allow_leading_dot: bool) -> Option<StripeComponent> {
    let literal = |s: &str, fell_back_from_factor: bool| StripeComponent {
        name: s.to_string(),
        level: None,
        ts_op: None,
        omitted: false,
        base: false,
        is_error: false,
        fell_back_from_factor,
    };
    if raw.is_empty() {
        return allow_leading_dot.then(|| literal("", false));
    }
    if let Some(after_dot) = raw.strip_prefix('.') {
        // Black-box Stata 19.5: `..x` (two dots + valid Stata ident) is `r(198)`, while `.`,
        // `.x`, `.1.g`, `.o.x`, `...x` pass through as literal `variable` outside interactions.
        if let Some(after_two) = after_dot.strip_prefix('.')
            && !after_two.is_empty()
            && is_valid_stata_name(after_two)
        {
            return None;
        }
        return allow_leading_dot.then(|| literal(raw, false));
    }
    let segments: Vec<&str> = raw.split('.').collect();
    if segments.len() == 1 {
        return Some(literal(raw, false));
    }
    let name = *segments.last()?;
    if name.is_empty() {
        return allow_leading_dot.then(|| literal(raw, false));
    }
    let name_is_ident = is_valid_stata_name(name);
    let op_segs = &segments[..segments.len() - 1];

    let mut level: Option<String> = None;
    let mut is_contrast = false;
    let mut is_cont = false;
    let mut is_error = false;
    let mut has_omit = false;
    let mut has_base = false;
    let mut saw_d_or_s = false;
    let mut ts_chain = MsTsChain::default();

    let mut parse_ops = || -> Result<(), OpParseErr> {
        for &seg in op_segs {
            // Empty interior dot segments (`1..g`, `o..x`, `c..x`) are skipped in Stata 19.5.
            if seg.is_empty() {
                continue;
            }
            let bytes = seg.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                // 1. Bare factor digits are valid only at the start of a dot segment (`1b.g`,
                //    `01.g`); glued digits after `o`/`b`/`bn` without `i` (`o1.g`, `b1.g`) are
                //    rejected, and digits after `L`/`F`/`D`/`S` belong to the TS operator.
                if i == 0 && bytes[0].is_ascii_digit() {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let norm_lvl = normalize_factor_level(&seg[start..i]);
                    if let Some(existing) = &level {
                        if existing != &norm_lvl {
                            return Err(OpParseErr::Conflict);
                        }
                    } else {
                        level = Some(norm_lvl);
                    }
                    continue;
                }

                // 2. Prefixed factor / contrast level (`i2`, `i2vs1`, `r2vs1`, `ar2vs1`, `rr2vs1`,
                //    `j2vs1`, `jw2vs1`, `a2`, `g2`, `gw2`, `h2`, `hw2`, `p1`, `pw1`, `q1`, `qw1`,
                //    `u2`), allowed anywhere in the segment (e.g. `bi2`, `oi2`, `Li2`, `L2r2vs1`).
                if let Some((lvl, contrast, consumed)) = parse_prefixed_factor_level(&seg[i..]) {
                    if let Some(existing) = &level {
                        if existing != &lvl {
                            return Err(OpParseErr::Conflict);
                        }
                    } else {
                        level = Some(lvl);
                    }
                    is_contrast |= contrast;
                    i += consumed;
                    continue;
                }

                let b = bytes[i].to_ascii_lowercase();
                match b {
                    b'c' => {
                        is_cont = true;
                        i += 1;
                    }
                    b'o' => {
                        has_omit = true;
                        i += 1;
                    }
                    b'b' => {
                        if bytes.get(i + 1).map(u8::to_ascii_lowercase) == Some(b'n') {
                            // `bn` clears any earlier `b` flag (even after `o`, e.g. `1b.o.bn.g`
                            // -> `1o`, `b.bn.1.g` -> `1`, `bn.x` -> `x`).
                            has_base = false;
                            i += 2;
                        } else {
                            has_base = true;
                            i += 1;
                        }
                    }
                    b'e' => {
                        if bytes.get(i + 1).is_some_and(u8::is_ascii_digit) {
                            return Err(OpParseErr::Unknown);
                        }
                        is_error = true;
                        i += 1;
                    }
                    b'l' | b'f' | b'd' | b's' => {
                        if matches!(b, b'd' | b's') {
                            saw_d_or_s = true;
                        }
                        let start = i;
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        if !ts_chain.push_raw(&seg[start..i]) {
                            return Err(OpParseErr::Unknown);
                        }
                    }
                    _ => return Err(OpParseErr::Unknown),
                }
            }
        }

        // Validate operator combinations (applied BEFORE target-identifier literal fallback, so
        // `c.1.5`, `co.1.5`, `D.1.5`, `1bo.5`, `c.1./cut1`, `o.e./cut1`, `b.123` fail `r(198)`).
        if is_cont && level.is_some() {
            return Err(OpParseErr::Conflict);
        }
        if is_error && (level.is_some() || has_omit || has_base) {
            return Err(OpParseErr::Conflict);
        }
        if level.is_some() && saw_d_or_s {
            return Err(OpParseErr::Conflict);
        }
        if has_base && (has_omit || is_contrast || level.is_none()) {
            return Err(OpParseErr::Conflict);
        }
        Ok(())
    };

    match parse_ops() {
        Ok(()) => {}
        Err(OpParseErr::Conflict) => return None,
        Err(OpParseErr::Unknown) => {
            return (!name_is_ident).then(|| literal(raw, false));
        }
    }

    // Factor-level operators require a valid Stata identifier as target; targeting a non-ident
    // (`1.5`, `o.1.5`, `L.1.5`, `1b.5`, `1./cut1`, `1b./cut1`) falls back to a literal `variable`.
    // Non-factor operators (`o./cut1`, `co./cut1`, `L./cut1`, `e./cut1`, `o.123`, `bn./cut1`)
    // succeed directly on any non-empty target name.
    if level.is_some() && !name_is_ident {
        return Some(literal(raw, true));
    }

    let ts_rendered = ts_chain.render();
    Some(StripeComponent {
        name: name.to_string(),
        level,
        ts_op: (!ts_rendered.is_empty()).then_some(ts_rendered),
        omitted: has_omit || has_base,
        base: has_base,
        is_error,
        fell_back_from_factor: false,
    })
}

/// Format one component as a canonical stripe string, optionally dropping non-base `o` flags
/// (used when formatting arguments of a non-omitted function stripe like `foo(o.x, y)` -> `foo(x,y)`).
fn format_stripe_component(c: &StripeComponent, keep_omit: bool) -> String {
    let ts = c.ts_op.as_deref().unwrap_or("");
    if let Some(level) = &c.level {
        let flag = if c.base {
            "b"
        } else if keep_omit && c.omitted {
            "o"
        } else {
            ""
        };
        format!("{level}{flag}{ts}.{}", c.name)
    } else if c.is_error {
        format!("{ts}e.{}", c.name)
    } else {
        let mut op = String::new();
        if keep_omit && c.omitted {
            op.push('o');
        }
        op.push_str(ts);
        if op.is_empty() {
            c.name.clone()
        } else {
            format!("{op}.{}", c.name)
        }
    }
}

/// Parse a function stripe (`var(e.y)`, `cov(e.x, e.y)`, `foo()`, `foo(o.x, y)`).
/// Black-box Stata 19.5 rules:
/// - `fn_name` before `(` must be a valid Stata identifier and term must end with `)`.
/// - Empty `fn_name()` is a function with `omit = 1`.
/// - Comma-separated arguments allow leading spaces after `(` / `,`, but reject trailing spaces
///   before `,` / `)`, internal whitespace, or empty arguments (falling back to `variable`).
/// - Function is omitted iff every argument is omitted; when non-omitted, non-base `o.` prefixes
///   are stripped from arguments (`foo(o.x, y)` -> `foo(x,y)`).
fn parse_stripe_function(term: &str) -> Option<StripeFunction> {
    let open = term.find('(')?;
    if open == 0 || !term.ends_with(')') {
        return None;
    }
    let fn_name = &term[..open];
    if !is_valid_stata_name(fn_name) {
        return None;
    }
    let inner = &term[open + 1..term.len() - 1];
    if inner.is_empty() {
        return Some(StripeFunction {
            name: format!("{fn_name}()"),
            omitted: true,
        });
    }
    if inner.contains('(') || inner.contains(')') {
        return None;
    }

    let mut parsed_args: Vec<(String, String, bool)> = Vec::new();
    for raw_arg in inner.split(',') {
        let arg = raw_arg.trim_start();
        if arg.is_empty()
            || arg.chars().any(char::is_whitespace)
            || arg.contains('@')
            || arg.contains('|')
        {
            return None;
        }
        if arg.contains('#') {
            let mut sub_comps = Vec::new();
            for seg in arg.split('#') {
                if seg.is_empty() {
                    return None;
                }
                sub_comps.push(parse_stripe_component(seg, false)?);
            }
            if sub_comps.len() < 2 {
                return None;
            }
            let all_sub_om = sub_comps.iter().all(|c| c.omitted);
            let keep = sub_comps
                .iter()
                .map(|c| format_stripe_component(c, all_sub_om))
                .collect::<Vec<_>>()
                .join("#");
            let stripped = sub_comps
                .iter()
                .map(|c| format_stripe_component(c, false))
                .collect::<Vec<_>>()
                .join("#");
            parsed_args.push((keep, stripped, all_sub_om));
            continue;
        }
        let comp = parse_stripe_component(arg, true)?;
        let keep = format_stripe_component(&comp, true);
        let stripped = format_stripe_component(&comp, false);
        parsed_args.push((keep, stripped, comp.omitted));
    }
    let all_omitted = parsed_args.iter().all(|(_, _, om)| *om);
    let rendered_args: Vec<&str> = parsed_args
        .iter()
        .map(|(keep, stripped, _)| {
            if all_omitted {
                keep.as_str()
            } else {
                stripped.as_str()
            }
        })
        .collect();
    Some(StripeFunction {
        name: format!("{fn_name}({})", rendered_args.join(",")),
        omitted: all_omitted,
    })
}

/// Find top-level interaction separators (`#`, `@`, `|` outside parentheses) and whether any
/// whitespace appears outside parentheses.
fn scan_top_level_interaction(term: &str) -> (Vec<(usize, char)>, bool) {
    let mut seps = Vec::new();
    let mut depth = 0usize;
    let mut ws_outside = false;
    for (idx, ch) in term.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '#' | '@' | '|' if depth == 0 => seps.push((idx, ch)),
            c if depth == 0 && c.is_whitespace() => ws_outside = true,
            _ => {}
        }
    }
    (seps, ws_outside)
}

/// Parse an already-tokenized stripe body (after outer quote / equation stripping).
fn parse_stripe_body(term: &str, empty_k_var: f64) -> Option<ParsedStripe> {
    let literal_single = |s: &str| ParsedStripe::Single {
        comp: StripeComponent {
            name: s.to_string(),
            level: None,
            ts_op: None,
            omitted: false,
            base: false,
            is_error: false,
            fell_back_from_factor: false,
        },
        empty_k_var,
    };

    if term.is_empty() {
        return Some(literal_single(""));
    }

    let (seps, ws_outside) = scan_top_level_interaction(term);
    if !seps.is_empty() && !ws_outside {
        // Bare `x@y` / `x|y` (no `#`, no `.`, no `(`) are literal variable names in Stata 19.5.
        let has_hash = seps.iter().any(|(_, ch)| *ch == '#');
        if !has_hash && !term.contains('.') && !term.contains('(') {
            return Some(literal_single(term));
        }

        let mut raw_parts: Vec<(Option<char>, Option<char>, &str)> =
            Vec::with_capacity(seps.len() + 1);
        let mut start = 0usize;
        let mut prev_sep: Option<char> = None;
        for &(idx, ch) in &seps {
            raw_parts.push((prev_sep, Some(ch), &term[start..idx]));
            start = idx + 1;
            prev_sep = Some(ch);
        }
        raw_parts.push((prev_sep, None, &term[start..]));

        let mut funcs: Vec<InteractionPart> = Vec::new();
        let mut facs: Vec<InteractionPart> = Vec::new();
        let mut vars: Vec<InteractionPart> = Vec::new();
        for (prev_sep, next_sep, seg) in raw_parts {
            if seg.is_empty() {
                return None;
            }
            if let Some(func) = parse_stripe_function(seg) {
                if matches!(prev_sep, Some('@' | '|')) || matches!(next_sep, Some('@' | '|')) {
                    return None;
                }
                funcs.push(InteractionPart::Function(func));
                continue;
            }
            let comp = parse_stripe_component(seg, false)?;
            // Black-box Stata 19.5: the RHS of `@` or `|` must be a factor (`level.is_some()`),
            // and a factor-with-non-ident literal fallback (`1.5`, `o.1.5`) cannot precede `@`/`|`.
            if matches!(prev_sep, Some('@' | '|')) && comp.level.is_none() {
                return None;
            }
            if matches!(next_sep, Some('@' | '|')) && comp.fell_back_from_factor {
                return None;
            }
            if comp.level.is_some() {
                // Black-box Stata 19.5: duplicate factor `(name, ts_op)` in one interaction is r(198).
                if facs.iter().any(|existing| {
                    matches!(
                        existing,
                        InteractionPart::Component(e)
                            if e.name == comp.name && e.ts_op == comp.ts_op
                    )
                }) {
                    return None;
                }
                facs.push(InteractionPart::Component(comp));
            } else {
                vars.push(InteractionPart::Component(comp));
            }
        }
        let mut parts = Vec::with_capacity(funcs.len() + facs.len() + vars.len());
        parts.extend(funcs);
        parts.extend(facs);
        parts.extend(vars);
        if parts.len() < 2 {
            return None;
        }
        let omitted = parts.iter().all(InteractionPart::is_omitted);
        return Some(ParsedStripe::Interaction { parts, omitted });
    }

    if !ws_outside && let Some(func) = parse_stripe_function(term) {
        return Some(ParsedStripe::Function(func));
    }

    if term.chars().any(char::is_whitespace) {
        return Some(literal_single(term));
    }

    parse_stripe_component(term, true).map(|comp| ParsedStripe::Single { comp, empty_k_var })
}

/// Strip an unparenthesized `eq:` prefix from `s`, returning `Some((eq, after_colon))`.
fn split_unparenthesized_eq(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ':' if depth == 0 => return Some((&s[..idx], &s[idx + 1..])),
            _ => {}
        }
    }
    None
}

/// Parse the term following an equation `:` prefix (`1b.g`, `"1b.g"`, `"1b.g" extra`, `""`).
/// When `after_colon` (trimmed of leading spaces) is a single complete quoted token with no
/// trailing characters, Stata returns the unquoted content verbatim as a literal `variable`.
fn parse_post_eq_term(after_colon: &str, empty_k_var: f64) -> Option<ParsedStripe> {
    let after = after_colon.trim_start();
    if let Some((lit, tail)) = split_first_quoted_token(after)
        && tail.is_empty()
    {
        return Some(ParsedStripe::Single {
            comp: StripeComponent {
                name: lit.to_string(),
                level: None,
                ts_op: None,
                omitted: false,
                base: false,
                is_error: false,
                fell_back_from_factor: false,
            },
            empty_k_var: 1.0,
        });
    }
    parse_stripe_body(after, empty_k_var)
}

/// Parse one `_ms_parse_parts` command-line argument, mirroring StataNow/SE 19.5's quoting and
/// equation-prefix rules:
/// - A single wrapping compound-quote token (`` `"..."' ``) unwraps one level and re-enters the
///   same parser (with quoted leading `/` stripping and `empty_k_var = 1`).
/// - A quoted prefix immediately followed by `:` (`"eq1":1b.g`, `"eq1":"1b.g"`, `` `"eq1"':1b.g ``)
///   is an equation prefix, not a standalone quoted stripe.
/// - Any other leading quoted token (`"1b.g"#"2o.h"`, `"/cut1"`, `"  x  "`, `""x""`) extracts only
///   the first quoted token, strips a leading `/` if present at byte 0, trims leading spaces only,
///   and handles an inner `eq:` (including `eq:"literal"`).
fn parse_ms_parse_parts_arg(raw: &str) -> Option<ParsedStripe> {
    parse_ms_parse_parts_inner(raw, false)
}

fn parse_ms_parse_parts_inner(raw: &str, from_compound: bool) -> Option<ParsedStripe> {
    let trimmed_start = raw.trim_start();
    if let Some((tok, tail)) = split_first_quoted_token(trimmed_start) {
        // Quoted equation prefix: `"eq1":1b.g`, `"eq1":"1b.g"`, `"":1b.g`, `` `"eq1"':1b.g ``.
        if let Some(after_colon) = tail.strip_prefix(':') {
            let after_trimmed = if from_compound {
                after_colon
            } else {
                after_colon.trim_end()
            };
            return parse_post_eq_term(after_trimmed, 1.0);
        }
        // Inside an already-unwrapped compound quote (e.g. `` `""1b.g""' `` -> `"1b.g"`), a
        // leading double-quoted token NOT followed by `:` yields empty `type="variable"` (`k_var=1`)
        // when nothing trails it, and `r(198)` when extra tokens trail (`"1b.g" extra`).
        if from_compound {
            return if tail.trim().is_empty() {
                parse_stripe_body("", 1.0)
            } else {
                None
            };
        }
        // Full-argument compound quote `` `"..."' `` (standard `` _ms_parse_parts `"`stripe'"' ``
        // idiom): unwrap one level and parse the inner stripe text while preserving quoted
        // leading `/` stripping and `empty_k_var = 1`.
        if trimmed_start.starts_with("`\"") && tail.trim().is_empty() {
            let after_slash = tok.strip_prefix('/').unwrap_or(tok);
            let inner = after_slash.trim_start();
            if inner.starts_with('"') || inner.starts_with("`\"") {
                return parse_ms_parse_parts_inner(inner, true);
            }
            if let Some((_, after_colon)) = split_unparenthesized_eq(inner) {
                return parse_post_eq_term(after_colon, 1.0);
            }
            return parse_stripe_body(inner, 1.0);
        }
        // Ordinary leading quoted token (`"1b.g"#"2o.h"`, `"  x  "`, `"/cut1"`, `""x""`):
        let after_slash = tok.strip_prefix('/').unwrap_or(tok);
        let body = after_slash.trim_start();
        if let Some((_, after_colon)) = split_unparenthesized_eq(body) {
            return parse_post_eq_term(after_colon, 1.0);
        }
        return parse_stripe_body(body, 1.0);
    }

    let trimmed = if from_compound {
        trimmed_start
    } else {
        trimmed_start.trim_end()
    };
    let default_empty = if from_compound { 1.0 } else { 0.0 };
    if trimmed.is_empty() {
        return parse_stripe_body("", default_empty);
    }
    if let Some((eq, after_colon)) = split_unparenthesized_eq(trimmed) {
        let empty_k_var = if from_compound || eq.is_empty() {
            1.0
        } else {
            0.0
        };
        return parse_post_eq_term(after_colon, empty_k_var);
    }
    parse_stripe_body(trimmed, default_empty)
}

/// Parse one raw matrix stripe `(eq, term)` for `_ms_omit_info`.
fn parse_matrix_stripe_term(eq: &str, term: &str) -> Option<ParsedStripe> {
    let bare = if eq.is_empty() || eq == "_" {
        term.strip_prefix('/').unwrap_or(term)
    } else {
        term
    };
    let bare = match split_unparenthesized_eq(bare) {
        Some((_, after)) => after.trim_start(),
        None => bare,
    };
    parse_stripe_body(bare, 0.0)
}

/// `_ms_omit_info matname [, row]`: `r(omit)` (1 x k, 1 for omitted stripes) and `r(k_omit)`.
/// Accepts regular matrices as well as `e(name)` and `r(name)` returned matrices.
fn exec_ms_omit_info(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut use_row = false;
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if opt.arg.is_none() && !lower.is_empty() && "row".starts_with(&lower) {
            use_row = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let name = main.trim();
    let m = if let Some(inner) = name.strip_prefix("e(").and_then(|s| s.strip_suffix(')')) {
        session.e_returns().get_matrix(inner.trim()).cloned()
    } else if let Some(inner) = name.strip_prefix("r(").and_then(|s| s.strip_suffix(')')) {
        session.r_returns().get_matrix(inner.trim()).cloned()
    } else {
        session.matrix(name).cloned()
    }
    .ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))?;
    let stripes = if use_row {
        &m.row_stripes
    } else {
        &m.col_stripes
    };
    let flags: Vec<f64> = stripes
        .iter()
        .map(|(eq, term)| {
            if parse_matrix_stripe_term(eq, term).is_some_and(|t| t.is_omitted()) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let k_omit = flags.iter().sum::<f64>();
    let omit = StataMatrix::new(
        1,
        flags.len(),
        vec![(String::new(), "r1".to_string())],
        (1..=flags.len())
            .map(|j| (String::new(), format!("c{j}")))
            .collect(),
        flags.into_iter().map(MatrixCell::Finite).collect(),
    );
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("omit", omit);
    r.set_scalar("k_omit", StataScalar::from_f64(k_omit));
    Ok(())
}

/// `_ms_parse_parts term`: Stata 19.5 stripe parser supporting variables, error terms (`e.y`),
/// factors (`b`/`bn`/`o`/`bno`/`obn`, `i#`, contrasts), continuous (`c.`/`co.`), canonicalized
/// time-series operators, `#`/`@`/`|` interactions (functions -> factors -> continuous), quoted
/// names, and function stripes.
fn exec_ms_parse_parts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let parsed = parse_ms_parse_parts_arg(rest).ok_or_else(|| {
        SessionError::runtime(198, format!("{} invalid matrix stripe", rest.trim()))
    })?;
    let flag = |b: bool| StataScalar::from_f64(if b { 1.0 } else { 0.0 });
    let r = session.r_returns_mut();
    r.clear();
    match parsed {
        ParsedStripe::Single {
            comp: c,
            empty_k_var,
        } => {
            if !c.name.is_empty() {
                r.set_macro("name", c.name.clone());
            }
            r.set_scalar("omit", flag(c.omitted));
            r.set_scalar("k_Lvar", StataScalar::from_f64(0.0));
            r.set_scalar("k_func", StataScalar::from_f64(0.0));
            if let Some(level) = &c.level {
                r.set_macro("type", "factor");
                r.set_scalar("k_fac", StataScalar::from_f64(1.0));
                r.set_scalar("k_var", StataScalar::from_f64(0.0));
                r.set_scalar(
                    "level",
                    StataScalar::from_f64(level.parse::<f64>().unwrap_or(0.0)),
                );
                r.set_scalar("base", flag(c.base));
                let mut op = level.clone();
                if c.base {
                    op.push('b');
                } else if c.omitted {
                    op.push('o');
                }
                if let Some(ts) = &c.ts_op {
                    op.push_str(ts);
                }
                r.set_macro("op", op);
            } else if c.is_error {
                r.set_macro("type", "error");
                r.set_scalar("k_fac", StataScalar::from_f64(0.0));
                r.set_scalar("k_var", StataScalar::from_f64(1.0));
                let mut op = c.ts_op.clone().unwrap_or_default();
                op.push('e');
                r.set_macro("op", op);
            } else {
                r.set_macro("type", "variable");
                r.set_scalar("k_fac", StataScalar::from_f64(0.0));
                r.set_scalar(
                    "k_var",
                    StataScalar::from_f64(if c.name.is_empty() { empty_k_var } else { 1.0 }),
                );
                let mut op = String::new();
                if c.omitted {
                    op.push('o');
                }
                if let Some(ts) = &c.ts_op {
                    op.push_str(ts);
                }
                if !op.is_empty() {
                    r.set_macro("op", op);
                }
            }
            if let Some(ts_op) = c.ts_op {
                r.set_macro("ts_op", ts_op);
            }
        }
        ParsedStripe::Function(func) => {
            r.set_macro("type", "function");
            r.set_macro("name", func.name);
            r.set_scalar("omit", flag(func.omitted));
            r.set_scalar("k_names", StataScalar::from_f64(1.0));
            r.set_scalar("k_fac", StataScalar::from_f64(0.0));
            r.set_scalar("k_var", StataScalar::from_f64(0.0));
            r.set_scalar("k_Lvar", StataScalar::from_f64(0.0));
            r.set_scalar("k_func", StataScalar::from_f64(1.0));
        }
        ParsedStripe::Interaction { parts, omitted } => {
            let k_names = parts.len();
            let k_func = parts
                .iter()
                .filter(|p| matches!(p, InteractionPart::Function(_)))
                .count();
            let k_fac = parts
                .iter()
                .filter(|p| matches!(p, InteractionPart::Component(c) if c.level.is_some()))
                .count();
            let k_var = k_names - k_func - k_fac;
            r.set_macro("type", "interaction");
            r.set_scalar("omit", flag(omitted));
            r.set_scalar("k_names", StataScalar::from_f64(k_names as f64));
            r.set_scalar("k_fac", StataScalar::from_f64(k_fac as f64));
            r.set_scalar("k_var", StataScalar::from_f64(k_var as f64));
            r.set_scalar("k_Lvar", StataScalar::from_f64(0.0));
            r.set_scalar("k_func", StataScalar::from_f64(k_func as f64));
            for (idx, part) in parts.into_iter().enumerate() {
                let n = idx + 1;
                match part {
                    InteractionPart::Function(func) => {
                        r.set_macro(format!("name{n}"), func.name);
                    }
                    InteractionPart::Component(comp) => {
                        r.set_macro(format!("name{n}"), comp.name);
                        if let Some(level) = comp.level {
                            r.set_scalar(
                                format!("level{n}"),
                                StataScalar::from_f64(level.parse::<f64>().unwrap_or(0.0)),
                            );
                            r.set_scalar(format!("base{n}"), flag(comp.base));
                            let mut op = level;
                            if comp.base {
                                op.push('b');
                            } else if omitted && comp.omitted {
                                op.push('o');
                            }
                            if let Some(ts) = &comp.ts_op {
                                op.push_str(ts);
                            }
                            r.set_macro(format!("op{n}"), op);
                        } else {
                            let mut op = String::from("c");
                            if omitted && comp.omitted {
                                op.push('o');
                            }
                            if let Some(ts) = &comp.ts_op {
                                op.push_str(ts);
                            }
                            if comp.is_error {
                                op.push('e');
                            }
                            r.set_macro(format!("op{n}"), op);
                        }
                        if let Some(ts) = comp.ts_op {
                            r.set_macro(format!("ts_op{n}"), ts);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _ms_findomitted
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum MsFactorKind {
    Continuous,
    Factor {
        level: String,
        /// `b` without `n` (base-omitted; rank 2, never rewritten to `o`).
        is_base: bool,
        /// `bn` (non-omitted base; rank 0 unless also `o`, rewritten to `bno` when omitted).
        has_bn: bool,
    },
    /// Non-function dotted literal (`1.5`, `1.2`): omitted as `o.<raw>` while matching only itself.
    Literal(String),
    /// Function-shaped expression (`var(e.y)`, `ln(x)`): never rewritten to `o.` and matches only itself.
    Opaque(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MsFactor {
    name: String,
    ts_op: String,
    omitted: bool,
    kind: MsFactorKind,
}

impl MsFactor {
    /// `1.g` for `1b.g` and `1L2.g` for `1bL2.g`, as [`note_key`] has it.
    fn level_key(&self) -> Option<String> {
        match &self.kind {
            MsFactorKind::Factor { level, .. } => {
                Some(format!("{level}{}.{}", self.ts_op, self.name))
            }
            _ => None,
        }
    }

    /// Omission/base subsumption rank (black-box Stata 19.5 `_ms_findomitted` `r(507)` contract):
    /// `base (2) >= omitted (1) >= active (0)`.
    fn status_rank(&self) -> u8 {
        match self.kind {
            MsFactorKind::Factor { is_base: true, .. } => 2,
            _ if self.omitted => 1,
            _ => 0,
        }
    }

    /// Order-independent sort key for `#`/`@`/`|`-interaction components (`1.g#2.h` vs `2.h#1.g`
    /// and duplicate continuous terms like `c.x#co.x`).
    fn sort_key(&self) -> (u8, &str, &str, &str, u8) {
        match &self.kind {
            MsFactorKind::Opaque(raw) => (0, raw.as_str(), "", "", 0),
            MsFactorKind::Literal(raw) => (1, raw.as_str(), "", "", 0),
            MsFactorKind::Continuous => (
                2,
                self.name.as_str(),
                self.ts_op.as_str(),
                "",
                self.status_rank(),
            ),
            MsFactorKind::Factor { level, .. } => (
                3,
                self.name.as_str(),
                self.ts_op.as_str(),
                level.as_str(),
                self.status_rank(),
            ),
        }
    }

    /// True if `self` (from `b`) subsumes `other` (from `V` row or col) without `r(507)`.
    fn subsumes(&self, other: &Self) -> bool {
        match (&self.kind, &other.kind) {
            (MsFactorKind::Opaque(a), MsFactorKind::Opaque(b))
            | (MsFactorKind::Literal(a), MsFactorKind::Literal(b)) => a == b,
            (MsFactorKind::Continuous, MsFactorKind::Continuous) => {
                self.name == other.name
                    && self.ts_op == other.ts_op
                    && self.status_rank() >= other.status_rank()
            }
            (MsFactorKind::Factor { level: lb, .. }, MsFactorKind::Factor { level: lv, .. }) => {
                self.name == other.name
                    && self.ts_op == other.ts_op
                    && lb == lv
                    && self.status_rank() >= other.status_rank()
            }
            _ => false,
        }
    }

    /// Render this factor component as omitted (preserving `b.` base levels and opaque function terms).
    fn render_omitted(&self, in_interaction: bool) -> String {
        match &self.kind {
            MsFactorKind::Opaque(raw) => raw.clone(),
            MsFactorKind::Literal(raw) => {
                if raw.starts_with("o.") {
                    raw.clone()
                } else {
                    format!("o.{raw}")
                }
            }
            MsFactorKind::Factor {
                level,
                is_base,
                has_bn,
            } => {
                if *is_base {
                    format!("{level}b{}.{}", self.ts_op, self.name)
                } else {
                    let bn = if *has_bn { "bn" } else { "" };
                    format!("{level}{bn}o{}.{}", self.ts_op, self.name)
                }
            }
            MsFactorKind::Continuous => {
                if in_interaction {
                    format!("co{}.{}", self.ts_op, self.name)
                } else {
                    format!("o{}.{}", self.ts_op, self.name)
                }
            }
        }
    }
}

/// Canonical Stata time-series operator accumulator (`L`/`F` cancel and combine, `D` combines,
/// `S` lags stay distinct and sort ascending, ordered `L`/`F` -> `D` -> `S`).
#[derive(Default, Clone)]
struct MsTsChain {
    net_lag: i64,
    diff_order: u64,
    seasonal: Vec<u64>,
}

impl MsTsChain {
    fn is_empty(&self) -> bool {
        self.net_lag == 0 && self.diff_order == 0 && self.seasonal.is_empty()
    }

    /// Parse and append `raw` atomically: `self` is unchanged if any character fails.
    fn push_raw(&mut self, raw: &str) -> bool {
        if raw.is_empty() {
            return false;
        }
        let mut next = self.clone();
        let bytes = raw.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let letter = (bytes[i] as char).to_ascii_uppercase();
            if !matches!(letter, 'L' | 'F' | 'D' | 'S') {
                return false;
            }
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let k: u64 = if start == i {
                1
            } else {
                let Ok(parsed) = raw[start..i].parse::<u64>() else {
                    return false;
                };
                parsed
            };
            match letter {
                'L' => {
                    let Ok(ki) = i64::try_from(k) else {
                        return false;
                    };
                    let Some(v) = next.net_lag.checked_add(ki) else {
                        return false;
                    };
                    next.net_lag = v;
                }
                'F' => {
                    let Ok(ki) = i64::try_from(k) else {
                        return false;
                    };
                    let Some(v) = next.net_lag.checked_sub(ki) else {
                        return false;
                    };
                    next.net_lag = v;
                }
                'D' => {
                    let Some(v) = next.diff_order.checked_add(k) else {
                        return false;
                    };
                    next.diff_order = v;
                }
                'S' => {
                    if k > 0 {
                        next.seasonal.push(k);
                    }
                }
                _ => unreachable!(),
            }
        }
        *self = next;
        true
    }

    fn render(&self) -> String {
        let mut out = String::new();
        match self.net_lag.cmp(&0) {
            Ordering::Greater => {
                out.push('L');
                if self.net_lag > 1 {
                    out.push_str(&self.net_lag.to_string());
                }
            }
            Ordering::Less => {
                out.push('F');
                let mag = self.net_lag.unsigned_abs();
                if mag > 1 {
                    out.push_str(&mag.to_string());
                }
            }
            Ordering::Equal => {}
        }
        if self.diff_order == 1 {
            out.push('D');
        } else if self.diff_order > 1 {
            out.push('D');
            out.push_str(&self.diff_order.to_string());
        }
        let mut seasonal = self.seasonal.clone();
        seasonal.sort_unstable();
        for s in seasonal {
            out.push('S');
            if s > 1 {
                out.push_str(&s.to_string());
            }
        }
        out
    }
}

/// True if `s` has Stata's free-parameter function-call shape (`var(e.y)`, `ln(x)`, `foo(1)`),
/// which `_ms_findomitted` leaves untouched rather than prefixing with `o.`.
fn is_ms_function_call(s: &str) -> bool {
    let Some(open) = s.find('(') else {
        return false;
    };
    open > 0 && s.ends_with(')')
}

/// Parse a Stata contrast operator level prefix (`r2vs1`, `ar2`, `g2`, `h2`, `j2`, `p3`, `q2`, `a2`),
/// returning `(normalized_contrast_level, remainder)` when matched.
fn parse_ms_contrast_prefix(seg: &str) -> Option<(String, &str)> {
    let bytes = seg.as_bytes();
    let prefix_len = if bytes.len() >= 3
        && bytes[0].eq_ignore_ascii_case(&b'a')
        && bytes[1].eq_ignore_ascii_case(&b'r')
        && bytes[2].is_ascii_digit()
    {
        2
    } else if bytes.len() >= 2
        && matches!(
            bytes[0].to_ascii_lowercase(),
            b'r' | b'a' | b'g' | b'h' | b'j' | b'p' | b'q'
        )
        && bytes[1].is_ascii_digit()
    {
        1
    } else {
        return None;
    };
    let mut i = prefix_len;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i + 2 < bytes.len()
        && bytes[i].eq_ignore_ascii_case(&b'v')
        && bytes[i + 1].eq_ignore_ascii_case(&b's')
        && bytes[i + 2].is_ascii_digit()
    {
        i += 2;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    Some((seg[..i].to_ascii_lowercase(), &seg[i..]))
}

/// Parse one `#`/`@`/`|`-separated component of a matrix stripe (`x`, `o.x`, `0b.g`, `1bn.g`,
/// `1oL2.g`, `r2vs1.g`, `cL.x`, `coL.x`, `L2D.x`, `1.L.g`, `_cons`, `25%`, `a-b`, `1.5`, or
/// opaque function `var(e.y)`).
fn parse_ms_factor(comp: &str) -> MsFactor {
    let fallback = || {
        let kind = if is_ms_function_call(comp) {
            MsFactorKind::Opaque(comp.to_string())
        } else {
            MsFactorKind::Literal(comp.to_string())
        };
        MsFactor {
            name: String::new(),
            ts_op: String::new(),
            omitted: false,
            kind,
        }
    };
    if is_ms_function_call(comp) {
        return fallback();
    }
    let Some((ops, var_name)) = comp.rsplit_once('.') else {
        return if !comp.is_empty() {
            MsFactor {
                name: comp.to_string(),
                ts_op: String::new(),
                omitted: false,
                kind: MsFactorKind::Continuous,
            }
        } else {
            fallback()
        };
    };
    let is_ident = is_valid_stata_name(var_name);
    if ops.is_empty() || var_name.is_empty() || is_ms_function_call(var_name) {
        return fallback();
    }

    let mut level: Option<String> = None;
    let mut is_base = false;
    let mut has_bn = false;
    let mut omitted = false;
    let mut ts_chain = MsTsChain::default();

    for seg in ops.split('.') {
        if seg.is_empty() {
            return fallback();
        }
        let seg_no_i = seg
            .strip_prefix(['i', 'I'])
            .filter(|r| r.as_bytes().first().is_some_and(u8::is_ascii_digit))
            .unwrap_or(seg);
        let dlen = seg_no_i.bytes().take_while(u8::is_ascii_digit).count();
        if dlen > 0 {
            if !is_ident || level.is_some() {
                return fallback();
            }
            let raw_lvl = &seg_no_i[..dlen];
            let trimmed = raw_lvl.trim_start_matches('0');
            level = Some(if trimmed.is_empty() {
                "0".to_string()
            } else {
                trimmed.to_string()
            });
            let mut rest = &seg_no_i[dlen..];
            loop {
                let bytes = rest.as_bytes();
                match bytes.first().map(u8::to_ascii_lowercase) {
                    Some(b'b') => {
                        if bytes.get(1).map(u8::to_ascii_lowercase) == Some(b'n') {
                            has_bn = true;
                            rest = &rest[2..];
                        } else {
                            is_base = true;
                            rest = &rest[1..];
                        }
                    }
                    Some(b'o') => {
                        omitted = true;
                        rest = &rest[1..];
                    }
                    _ => break,
                }
            }
            if !rest.is_empty() && !ts_chain.push_raw(rest) {
                return fallback();
            }
            continue;
        }

        if is_ident
            && level.is_none()
            && let Some((contrast_lvl, mut rest)) = parse_ms_contrast_prefix(seg)
        {
            level = Some(contrast_lvl);
            loop {
                let bytes = rest.as_bytes();
                match bytes.first().map(u8::to_ascii_lowercase) {
                    Some(b'b') if bytes.get(1).map(u8::to_ascii_lowercase) == Some(b'n') => {
                        has_bn = true;
                        rest = &rest[2..];
                    }
                    Some(b'o') => {
                        omitted = true;
                        rest = &rest[1..];
                    }
                    _ => break,
                }
            }
            if !rest.is_empty() && !ts_chain.push_raw(rest) {
                return fallback();
            }
            continue;
        }

        if let Some(ts_prefix) = seg.strip_suffix(['e', 'E'])
            && (ts_prefix.is_empty() || {
                let mut probe = MsTsChain::default();
                probe.push_raw(ts_prefix)
            })
        {
            // Black-box Stata 19.5: residual/error-term operators (`e.y`, `L2e.y`, `Fe.y`,
            // `e.25%`) are left unmarked by `_ms_findomitted`.
            return MsFactor {
                name: String::new(),
                ts_op: String::new(),
                omitted: false,
                kind: MsFactorKind::Opaque(comp.to_string()),
            };
        }

        // Non-factor segment: optional leading `c`/`o` flags + optional TS op, or TS op + trailing `c`/`o`.
        let mut rest = seg;
        let mut saw_flag = false;
        while let Some(b) = rest.as_bytes().first().map(u8::to_ascii_lowercase) {
            match b {
                b'c' => {
                    saw_flag = true;
                    rest = &rest[1..];
                }
                b'o' => {
                    saw_flag = true;
                    omitted = true;
                    rest = &rest[1..];
                }
                _ => break,
            }
        }
        if rest.is_empty() {
            if !saw_flag {
                return fallback();
            }
        } else if is_ident && ts_chain.push_raw(rest) {
            // Parsed valid TS operator chain.
        } else if is_ident && !saw_flag {
            // Handle trailing `o`/`c` after a TS op (`L2o`, `L2c`, `L2co`).
            let mut trim = seg;
            let mut trail_o = false;
            let mut trail_flag = false;
            while let Some(b) = trim.as_bytes().last().map(u8::to_ascii_lowercase) {
                match b {
                    b'c' => {
                        trail_flag = true;
                        trim = &trim[..trim.len() - 1];
                    }
                    b'o' => {
                        trail_flag = true;
                        trail_o = true;
                        trim = &trim[..trim.len() - 1];
                    }
                    _ => break,
                }
            }
            if !trail_flag || trim.is_empty() || !ts_chain.push_raw(trim) {
                return fallback();
            }
            omitted |= trail_o;
        } else {
            return fallback();
        }
    }

    if !is_ident && !ts_chain.is_empty() {
        return fallback();
    }

    let kind = match level {
        Some(lvl) => MsFactorKind::Factor {
            level: lvl,
            is_base,
            has_bn: has_bn && !is_base,
        },
        None => MsFactorKind::Continuous,
    };
    MsFactor {
        name: var_name.to_string(),
        ts_op: ts_chain.render(),
        omitted,
        kind,
    }
}

/// Split a `(eq, term)` matrix stripe into `(normalized_eq, bare_term, term_had_leading_slash)`.
/// Normalizes `"_"` to `""` (empty equation) and treats `("", "/cut1")` as `("/", "cut1")`.
fn normalize_ms_stripe<'a>(eq: &'a str, term: &'a str) -> (&'a str, &'a str, bool) {
    let eq_norm = if eq == "_" { "" } else { eq };
    if eq_norm.is_empty()
        && let Some(stripped) = term.strip_prefix('/')
    {
        ("/", stripped, true)
    } else {
        (eq_norm, term, false)
    }
}

/// Split an interaction stripe on top-level `#` separators, plus `@` / `|` separators when the
/// immediately following component contains a `.` operator (black-box Stata 19.5: `c.x@1.g` and
/// `1.g|2.h` are interactions, while bare unqualified `x@x` and `x|x` are single plain names).
fn parse_ms_stripe_factors(term: &str) -> (Vec<MsFactor>, Vec<char>) {
    let mut parts = Vec::new();
    let mut seps = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let bytes = term.as_bytes();
    for (idx, ch) in term.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '#' if depth == 0 => {
                parts.push(parse_ms_factor(&term[start..idx]));
                seps.push(ch);
                start = idx + 1;
            }
            '@' | '|' if depth == 0 => {
                let next_start = idx + 1;
                let mut d = 0usize;
                let mut next_end = bytes.len();
                let mut k = next_start;
                while k < bytes.len() {
                    match bytes[k] {
                        b'(' => d += 1,
                        b')' => d = d.saturating_sub(1),
                        b'#' | b'@' | b'|' if d == 0 => {
                            next_end = k;
                            break;
                        }
                        _ => {}
                    }
                    k += 1;
                }
                if term[next_start..next_end].contains('.') {
                    parts.push(parse_ms_factor(&term[start..idx]));
                    seps.push(ch);
                    start = next_start;
                }
            }
            _ => {}
        }
    }
    parts.push(parse_ms_factor(&term[start..]));
    (parts, seps)
}

fn ms_stripe_subsumes(b_stripe: &(String, String), v_stripe: &(String, String)) -> bool {
    let (b_eq, b_term, _) = normalize_ms_stripe(&b_stripe.0, &b_stripe.1);
    let (v_eq, v_term, _) = normalize_ms_stripe(&v_stripe.0, &v_stripe.1);
    if b_eq != v_eq {
        return false;
    }
    let (mut b_parts, _) = parse_ms_stripe_factors(b_term);
    let (mut v_parts, _) = parse_ms_stripe_factors(v_term);
    if b_parts.len() != v_parts.len() {
        return false;
    }
    if b_parts.len() > 1 {
        b_parts.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
        v_parts.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
    }
    b_parts.iter().zip(&v_parts).all(|(bf, vf)| bf.subsumes(vf))
}

fn omit_ms_stripe(stripe: &(String, String)) -> (String, String) {
    let (_, bare_term, leading_slash) = normalize_ms_stripe(&stripe.0, &stripe.1);
    let (parts, seps) = parse_ms_stripe_factors(bare_term);
    let in_interaction = parts.len() > 1;
    let mut rendered = String::new();
    for (idx, f) in parts.iter().enumerate() {
        if idx > 0 {
            rendered.push(seps[idx - 1]);
        }
        rendered.push_str(&f.render_omitted(in_interaction));
    }
    let new_term = if leading_slash {
        format!("/{rendered}")
    } else {
        rendered
    };
    (stripe.0.clone(), new_term)
}

/// `_ms_findomitted b V`: inspect paired `1 x k` coefficient vector `b` and `k x k` covariance
/// matrix `V`, validate stripe compatibility (`r(507)`), and mark every column `j` with exact
/// `b[1,j] == 0` and `V[j,j] == 0` as omitted (`o.` / `oL.` / `#o.` / `co.`) in `b`'s column
/// stripes and `V`'s row and column stripes without modifying matrix values or `r()`.
fn exec_ms_findomitted(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let words: Vec<&str> = main.split_whitespace().collect();
    if words.len() < 2 {
        return Err(SessionError::runtime(
            100,
            "_ms_findomitted: two matrix names required",
        ));
    }
    if words.len() > 2 {
        return Err(SessionError::runtime(
            101,
            "_ms_findomitted: too many arguments",
        ));
    }
    let trimmed_opts = opts_raw.trim_matches(|c: char| c.is_ascii_whitespace() || c == ',');
    if !trimmed_opts.is_empty() {
        let parsed = parse_options(trimmed_opts)?;
        if let Some(opt) = parsed.into_iter().next() {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
        return Err(SessionError::syntax("options not allowed"));
    }
    let (b_name, v_name) = (words[0], words[1]);
    let b = session
        .matrix(b_name)
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {b_name} not found")))?;
    let v = session
        .matrix(v_name)
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {v_name} not found")))?;
    if b.rows != 1 || v.rows != b.cols || v.cols != b.cols {
        return Err(SessionError::runtime(503, "conformability error"));
    }
    let k = b.cols;
    // Validate every column against both V's row and column stripes before any mutation (r(507)).
    for j in 0..k {
        if !ms_stripe_subsumes(&b.col_stripes[j], &v.row_stripes[j])
            || !ms_stripe_subsumes(&b.col_stripes[j], &v.col_stripes[j])
        {
            return Err(SessionError::runtime(507, "name conflict"));
        }
    }

    let is_exact_zero = |cell: &MatrixCell| matches!(cell, MatrixCell::Finite(x) if *x == 0.0);
    let mut new_b_cols = b.col_stripes.clone();
    let mut new_v_rows = v.row_stripes.clone();
    let mut new_v_cols = v.col_stripes.clone();
    for j in 0..k {
        if is_exact_zero(&b.values[j]) && is_exact_zero(&v.values[j * k + j]) {
            new_b_cols[j] = omit_ms_stripe(&b.col_stripes[j]);
            new_v_rows[j] = omit_ms_stripe(&v.row_stripes[j]);
            new_v_cols[j] = omit_ms_stripe(&v.col_stripes[j]);
        }
    }

    if b_name == v_name {
        if let Some(m) = session.matrix_mut(b_name) {
            m.row_stripes = new_v_rows;
            m.col_stripes = new_b_cols;
        }
    } else {
        if let Some(bm) = session.matrix_mut(b_name) {
            bm.col_stripes = new_b_cols;
        }
        if let Some(vm) = session.matrix_mut(v_name) {
            vm.row_stripes = new_v_rows;
            vm.col_stripes = new_v_cols;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// svmat
// ---------------------------------------------------------------------------------------------

/// `svmat [type] A [, names(col | eqcol | matcol | stub)]`: store the columns of
/// matrix `A` as new variables (default names `A1`, `A2`, ...; default type `float`, whatever
/// `set type` says), extending the dataset when `A` has more rows than there are observations.
fn exec_svmat(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let words: Vec<&str> = main.split_whitespace().collect();
    let (storage, matname) = match words.as_slice() {
        [name] => (StataStorageType::Float, *name),
        [ty, name] => {
            let storage = match *ty {
                "byte" => StataStorageType::Byte,
                "int" => StataStorageType::Int,
                "long" => StataStorageType::Long,
                "float" => StataStorageType::Float,
                "double" => StataStorageType::Double,
                other => return Err(SessionError::syntax(format!("{other} invalid type"))),
            };
            (storage, *name)
        }
        _ => return Err(SessionError::syntax("svmat [type] matname [, names()]")),
    };
    let m = session
        .matrix(matname)
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {matname} not found")))?;
    let mut naming = String::new();
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        if !name.is_empty() && "names".starts_with(name.as_str()) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            naming = crate::runtime::macros::unquote_stata_literal(arg).to_string();
        } else {
            return Err(opt_err(format!("option {} not allowed", opt.name)));
        }
    }
    let names: Vec<String> = m
        .col_stripes
        .iter()
        .enumerate()
        .map(
            |(j, (eq, term))| match naming.to_ascii_lowercase().as_str() {
                "" => format!("{matname}{}", j + 1),
                "col" => term.clone(),
                "eqcol" => format!("{eq}{term}"),
                "matcol" => format!("{matname}{term}"),
                _ => format!("{naming}{}", j + 1),
            },
        )
        .collect();
    for name in &names {
        if !is_valid_stata_name(name) {
            return Err(SessionError::runtime(198, format!("{name} invalid name")));
        }
        if session.dataset().variable(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("{name} already defined"),
            ));
        }
    }
    if session.dataset().n_obs() < m.rows {
        session.dataset_mut().set_obs(m.rows)?;
    }
    let n_obs = session.dataset().n_obs();
    for (j, name) in names.into_iter().enumerate() {
        let cell = |i: usize| match m.values.get(i * m.cols + j).filter(|_| i < m.rows) {
            Some(MatrixCell::Finite(v)) => StataNum::from_f64(*v),
            Some(MatrixCell::Missing(tag)) => StataNum::Missing(*tag),
            None => StataNum::Missing(StataMissing::Dot),
        };
        let cells = (0..n_obs).map(|i| cell(i).to_packed_double()).collect();
        let data = crate::dataset::cast_column(&ColumnData::Double(cells), storage)?;
        session
            .dataset_mut()
            .add_variable(StataVariable::new(name, data))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// which
// ---------------------------------------------------------------------------------------------

/// `which name`: show where command `name` comes from: the `.ado` file found on the ado path
/// (the same search autoloading uses), or `r(111)` when there is none.
fn exec_which(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, _) = split_options(rest);
    let name = main.trim();
    if name.is_empty() || name.contains(char::is_whitespace) {
        return Err(SessionError::syntax("which: one command name required"));
    }
    match crate::runtime::ado_loader::find_ado_file(session, name) {
        Some(path) => {
            session.write_output_line(&path.display().to_string());
            Ok(())
        }
        None => Err(SessionError::runtime(
            111,
            format!("command {name} not found as either built-in or ado-file"),
        )),
    }
}

// ---------------------------------------------------------------------------------------------
// _rmcollright
// ---------------------------------------------------------------------------------------------

/// `_rmcollright varlist [if] [in] [, noconstant]`: drop variables collinear with the constant
/// and the variables kept to their left, scanning left to right (so the rightmost member of a
/// collinear set goes). Saves `r(varlist)` (kept), `r(dropped)`, and `r(k_omitted)`.
fn exec_rmcollright(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut constant = true;
    for opt in parse_options(opts_raw)? {
        match opt.name.to_ascii_lowercase().as_str() {
            "nocons" | "noconst" | "noconsta" | "noconstan" | "noconstant" => constant = false,
            other => return Err(opt_err(format!("option {other} not allowed"))),
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let vars = expand_varlist(session, &varlist, VarlistRules::default())?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let columns: Vec<&ColumnData> = vars
        .iter()
        .map(|name| {
            session
                .dataset()
                .variable(name)
                .expect("expanded variable")
                .data()
        })
        .collect();
    for (row, keep) in mask.iter_mut().enumerate() {
        if *keep {
            *keep = columns
                .iter()
                .all(|col| matches!(col.get_num(row), Some(StataNum::Finite(_))));
        }
    }
    let rows: Vec<usize> = (0..mask.len()).filter(|&r| mask[r]).collect();
    // Modified Gram-Schmidt against an orthonormal basis of the kept columns.
    let mut basis: Vec<Vec<f64>> = Vec::new();
    if constant && !rows.is_empty() {
        let c = 1.0 / (rows.len() as f64).sqrt();
        basis.push(vec![c; rows.len()]);
    }
    let mut kept = Vec::new();
    let mut dropped = Vec::new();
    for (name, col) in vars.iter().zip(&columns) {
        let mut v: Vec<f64> = rows
            .iter()
            .map(|&r| match col.get_num(r) {
                Some(StataNum::Finite(x)) => x,
                _ => 0.0,
            })
            .collect();
        let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for q in &basis {
            let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            for (a, b) in v.iter_mut().zip(q) {
                *a -= dot * b;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm0 == 0.0 || norm <= 1e-10 * norm0 {
            dropped.push(name.clone());
        } else {
            for a in &mut v {
                *a /= norm;
            }
            basis.push(v);
            kept.push(name.clone());
        }
    }
    for name in &dropped {
        session.write_output_line(&format!("note: {name} omitted because of collinearity."));
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("k_omitted", StataScalar::from_f64(dropped.len() as f64));
    r.set_macro("varlist", kept.join(" "));
    if !dropped.is_empty() {
        r.set_macro("dropped", dropped.join(" "));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// orthog
// ---------------------------------------------------------------------------------------------

/// `orthog varlist [if] [in] [weight], generate(newvarlist | stub*) [matrix(name)]`: replace
/// the variables by an orthogonal set of `double`s, in order, by weighted modified Gram-Schmidt
/// against the constant and the earlier variables. Black-box Stata 19.5: each new variable has
/// weighted mean 0 and `sum(w q^2) = sum(w)` (so every weight type gives the same result),
/// observations outside the sample are missing, and `matrix()` holds the `(k+1) x (k+1)` `R`
/// of `X = Q R` with rows `newvars _cons` and columns `varlist _cons` (its `_cons` row holds
/// the weighted means and `R[_cons,_cons] = 1`). `generate()` is required (r(198)); too few or
/// too many new names are r(102) / r(103).
fn exec_orthog(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::estimation::sample::{
        SampleRoleSpec, build_estimation_sample, extract_weight_clause,
    };
    let (main, opts_raw) = split_options(rest);
    let mut generate: Option<String> = None;
    let mut matrix: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().unwrap_or("").trim().to_string();
        if name.len() >= 3 && "generate".starts_with(name.as_str()) && !arg.is_empty() {
            generate = Some(arg);
        } else if name.len() >= 3 && "matrix".starts_with(name.as_str()) && !arg.is_empty() {
            matrix = Some(arg);
        } else {
            return Err(opt_err(format!("option {} not allowed", opt.name)));
        }
    }
    let Some(generate) = generate else {
        return Err(opt_err("option generate() required"));
    };
    let (body, weight) = extract_weight_clause(main)?;
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    let vars = expand_varlist(session, &varlist, VarlistRules::default())?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let k = vars.len();
    let gen_words: Vec<&str> = generate.split_whitespace().collect();
    let new_names: Vec<String> = match gen_words.as_slice() {
        [stub] if stub.ends_with('*') => {
            let stub = &stub[..stub.len() - 1];
            (1..=k).map(|j| format!("{stub}{j}")).collect()
        }
        words => words.iter().map(|w| (*w).to_string()).collect(),
    };
    if new_names.len() < k {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if new_names.len() > k {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    for name in &new_names {
        if !is_valid_stata_name(name) {
            return Err(SessionError::runtime(198, format!("{name} invalid name")));
        }
        if session.dataset().variable(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars: vars.clone(),
            required_any_type_vars: Vec::new(),
            weight,
        },
    )?;
    let rows = sample.kept_rows().to_vec();
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let w: Vec<f64> = sample
        .weights()
        .map_or_else(|| vec![1.0; rows.len()], <[f64]>::to_vec);
    let sw: f64 = w.iter().sum();
    let dot = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .zip(&w)
            .map(|((x, y), wi)| wi * x * y)
            .sum::<f64>()
    };
    let ones = vec![1.0; rows.len()];
    // r[i][j]: row i (new variable i, or `_cons` at k) of column j (variable j, or `_cons`).
    let mut r = vec![vec![0.0; k + 1]; k + 1];
    r[k][k] = 1.0;
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);
    for (j, name) in vars.iter().enumerate() {
        let col = session
            .dataset()
            .variable(name)
            .expect("expanded variable")
            .data();
        let mut v: Vec<f64> = rows
            .iter()
            .map(|&row| match col.get_num(row) {
                Some(StataNum::Finite(x)) => x,
                _ => 0.0,
            })
            .collect();
        let mean = dot(&ones, &v) / sw;
        r[k][j] = mean;
        for a in &mut v {
            *a -= mean;
        }
        for (i, q) in basis.iter().enumerate() {
            let c = dot(q, &v) / sw;
            r[i][j] = c;
            for (a, b) in v.iter_mut().zip(q) {
                *a -= c * b;
            }
        }
        let norm = (dot(&v, &v) / sw).sqrt();
        r[j][j] = norm;
        for a in &mut v {
            *a /= norm;
        }
        basis.push(v);
    }
    let n_obs = session.dataset().n_obs();
    for (name, q) in new_names.iter().zip(&basis) {
        let mut data = PackedCol::filled_missing(n_obs);
        for (&row, &value) in rows.iter().zip(q) {
            if value.is_finite() {
                data.set(row, PackedDouble::from_f64_lossy(value));
            }
        }
        session
            .dataset_mut()
            .add_variable(StataVariable::new(name, ColumnData::Double(data)))?;
    }
    if let Some(matrix) = matrix {
        let stripes = |names: &[String]| -> Vec<(String, String)> {
            names
                .iter()
                .map(|n| (String::new(), n.clone()))
                .chain(std::iter::once((String::new(), "_cons".to_string())))
                .collect()
        };
        let values = r.iter().flatten().map(|&v| MatrixCell::Finite(v)).collect();
        session.set_matrix(
            matrix,
            StataMatrix::new(k + 1, k + 1, stripes(&new_names), stripes(&vars), values),
        );
    }
    Ok(())
}

/// `rest` with every top-level option word in `names` (exact, no argument) replaced by
/// `replacement` (dropped when `None`, or when the replacement is already present).
#[must_use]
pub(crate) fn rename_option<'a>(
    rest: &'a str,
    names: &[&str],
    replacement: Option<&str>,
) -> std::borrow::Cow<'a, str> {
    let (main, opts) = split_options(rest);
    if opts.trim().is_empty() {
        return rest.into();
    }
    let tokens = crate::runtime::ado_loader::split_top_level_words(opts);
    if !tokens.iter().any(|t| names.contains(&t.as_str())) {
        return rest.into();
    }
    let mut out: Vec<String> = Vec::new();
    for tok in tokens {
        let word = if names.contains(&tok.as_str()) {
            match replacement {
                Some(r) => r.to_string(),
                None => continue,
            }
        } else {
            tok
        };
        if !out.contains(&word) {
            out.push(word);
        }
    }
    if out.is_empty() {
        main.to_string().into()
    } else {
        format!("{main}, {}", out.join(" ")).into()
    }
}

fn opt_err(msg: impl Into<String>) -> SessionError {
    SessionError::runtime(198, msg)
}

// ---------------------------------------------------------------------------------------------
// gsort
// ---------------------------------------------------------------------------------------------

/// `gsort [+|-]varname [[+|-]varname ...] [, mfirst generate(newvar)]`: sort ascending (`+`, the default) or
/// descending (`-`) on each key. Black-box Stata 19.5: missing values sort last in both
/// directions, a descending numeric key ordering them descending too (`.z .m .a .`); `mfirst`
/// moves them first in a descending numeric key only (ascending keys and strings, whose empty
/// string sorts last when descending, ignore it). The leading run of ascending keys is
/// declared as the sort order (`gsort +s -id` is sorted by `s`; a first descending key leaves
/// the data unsorted). `generate()` numbers the groups of equal keys in the new order, and the data
/// is then sorted by that variable.
fn exec_gsort(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut mfirst = false;
    let mut generate = String::new();
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            (name, None) if "mfirst".starts_with(name) => mfirst = true,
            (name, Some(arg)) if "generate".starts_with(name) => generate = arg.trim().to_string(),
            _ => return Err(opt_err(format!("option {} not allowed", opt.name))),
        }
    }
    let mut keys: Vec<(String, bool)> = Vec::new();
    let mut pending_desc: Option<bool> = None;
    for tok in main.split_whitespace() {
        let (desc, name) = match tok.as_bytes()[0] {
            b'-' => (true, &tok[1..]),
            b'+' => (false, &tok[1..]),
            _ => (pending_desc.take().unwrap_or(false), tok),
        };
        if name.is_empty() {
            pending_desc = Some(desc);
            continue;
        }
        keys.push((resolve_var_abbrev(session, name)?, desc));
    }
    if keys.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if generate.contains(char::is_whitespace) {
        return Err(SessionError::runtime(101, "generate(): too many names"));
    }
    if session.dataset().variable(&generate).is_some() {
        return Err(already_defined(&generate));
    }
    if !generate.is_empty() && !is_valid_stata_name(&generate) {
        return Err(SessionError::syntax(format!("{generate} invalid name")));
    }
    let ds = session.dataset();
    let threads = session.processors();
    let n_obs = ds.n_obs();
    let all_asc = keys.iter().all(|(_, desc)| !desc);
    let perm_opt = if all_asc {
        let key_indices: Vec<usize> = keys
            .iter()
            .map(|(name, _)| ds.variable_index(name).expect("resolved variable"))
            .collect();
        session.sort_order(&key_indices, 0, n_obs, false)
    } else {
        falling_order(session, &keys, mfirst)?
    };
    if let Some(perm) = perm_opt {
        session
            .dataset_mut()
            .permute_rows_unchecked_with_threads(&perm, threads);
    } else {
        session.dataset_mut().mark_identity_sort();
    }
    if !generate.is_empty() {
        let ds = session.dataset();
        let columns = keys.iter().filter_map(|(name, _)| ds.variable(name));
        let columns: Vec<&ColumnData> = columns.map(StataVariable::data).collect();
        let mut group = 0.0;
        let groups = (0..n_obs).map(|row| {
            let is_new = |col: &&ColumnData| row == 0 || col.cmp_rows(row - 1, row).is_ne();
            group += f64::from(u8::from(columns.iter().any(is_new)));
            StataNum::from_f64(group)
        });
        let groups: Vec<StataNum> = groups.collect();
        let storage = crate::commands::vars_egen::smallest_integer_type(&groups);
        let storage = storage.unwrap_or(StataStorageType::Double);
        let label = Some("Unique group ID from gsort".to_string());
        crate::commands::vars_egen::add_numeric_var(session, &generate, storage, &groups, label)?;
        session.dataset_mut().set_sort_keys(vec![generate]);
        return Ok(());
    }
    let ascending = keys.into_iter().take_while(|(_, desc)| !desc);
    let names = ascending.map(|(name, _)| name).collect();
    session.dataset_mut().set_sort_keys(names);
    Ok(())
}

/// The new order of the rows when one of the keys of `gsort` falls (`true`), or `None` where they
/// are in order already.
///
/// Black-box Stata 19.5: from the first falling variable on, `gsort` sorts by each variable alone,
/// and by all of them after that. The first sorts show in the order of equal rows.
fn falling_order(
    session: &StataSession,
    keys: &[(String, bool)],
    mfirst: bool,
) -> Result<Option<Vec<usize>>, SessionError> {
    let n = session.dataset().n_obs();
    let threads = session.processors();
    let mut data = StataDataset::with_obs(n);
    let mut columns = Vec::with_capacity(keys.len());
    for (name, _) in keys {
        if data.variable_index(name).is_none() {
            let key = session.dataset().variable(name);
            data.add_variable(key.expect("resolved variable").clone())?;
        }
        columns.push(data.variable_index(name).expect("added above"));
    }
    let mut order: Option<Vec<usize>> = None;
    let mut follow = |next: Vec<usize>| {
        order = Some(match &order {
            Some(before) => next.iter().map(|&row| before[row]).collect(),
            None => next,
        });
    };
    let first = keys.iter().position(|(_, falling)| *falling).unwrap_or(0);
    for &column in &columns[first..] {
        if let Some(next) = session.sort_order_of(&data, &[column], 0, n, false) {
            data.permute_rows_unchecked_with_threads(&next, threads);
            follow(next);
        }
    }
    // The same keys, but all of them rise.
    let mut rising = StataDataset::with_obs(n);
    for (place, ((_, falling), &column)) in keys.iter().zip(&columns).enumerate() {
        let name = format!("key{place}");
        let key = if *falling {
            StataVariable::new(name, data.falling_key(column, mfirst, threads))
        } else {
            let mut key = data.variables()[column].clone();
            key.name = name;
            key
        };
        rising.add_unchecked(key)?;
    }
    let all: Vec<usize> = (0..keys.len()).collect();
    if let Some(mut next) = rising.sort_order_for_keys_with_threads(&all, 0, n, threads) {
        session.place_ties(&data, &mut next, &columns);
        follow(next);
    }
    Ok(order)
}

// ---------------------------------------------------------------------------------------------
// unab
// ---------------------------------------------------------------------------------------------

/// `unab lmacname : varlist [, min(#) max(#) name(string)]`: store the expanded (unabbreviated)
/// varlist in local `lmacname`.
fn exec_unab(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some((target, list)) = rest.split_once(':') else {
        return Err(SessionError::syntax("unab: colon required"));
    };
    let target = target.trim();
    if !is_valid_stata_name(target) && !target.starts_with('_') {
        return Err(opt_err(format!("{target} invalid name")));
    }
    let (list, opts_raw) = split_options(list);
    let mut min: Option<usize> = None;
    let mut max: Option<usize> = None;
    for opt in parse_options(opts_raw)? {
        let value = || -> Result<usize, SessionError> {
            opt.arg
                .as_deref()
                .and_then(|a| a.trim().parse::<usize>().ok())
                .ok_or_else(|| opt_err(format!("option {}() incorrectly specified", opt.name)))
        };
        match opt.name.as_str() {
            "min" => min = Some(value()?),
            "max" => max = Some(value()?),
            "name" => {}
            other => return Err(opt_err(format!("option {other} not allowed"))),
        }
    }
    if list.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let vars = expand_varlist(session, list, VarlistRules::default())?;
    if min.is_some_and(|m| vars.len() < m) {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if max.is_some_and(|m| vars.len() > m) {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    session.set_local_macro(target, vars.join(" "));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------
// _pctile
// ---------------------------------------------------------------------------------------------

/// `_pctile exp [if] [in] [weight] [, percentiles(numlist) nquantiles(#) altdef]`:
/// computes quantiles and stores them in `r(r1)`, `r(r2)`, ... (default: median `p50`).
fn exec_pctile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::commands::data_glue::{altdef_cuts, eval_numeric_in, pctile_cuts, weight_values};
    use crate::estimation::sample::{WeightKind, extract_weight_clause};

    let (main, opts_raw) = split_options(rest);
    let (main_no_wt, weight_spec) = extract_weight_clause(main)?;
    let (var_expr, if_expr, in_range) = extract_if_in(&main_no_wt)?;
    let mut percentiles: Option<Vec<f64>> = None;
    let mut nquantiles: Option<usize> = None;
    let mut altdef = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().unwrap_or("");
        if !name.is_empty() && "percentiles".starts_with(&name) {
            let list = expand_numlist(arg)?;
            if list.iter().any(|p| !(*p > 0.0 && *p < 100.0)) {
                return Err(opt_err("percentiles() must be between 0 and 100"));
            }
            percentiles = Some(list);
        } else if name.len() >= 2 && "nquantiles".starts_with(&name) {
            let n = arg
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|n| *n >= 2)
                .ok_or_else(|| opt_err("nquantiles() must be greater than or equal to 2"))?;
            nquantiles = Some(n);
        } else if name == "altdef" {
            altdef = true;
        } else {
            return Err(opt_err(format!("option {} not allowed", opt.name)));
        }
    }
    if altdef && weight_spec.is_some() {
        return Err(opt_err("altdef may not be combined with weights"));
    }
    let ps: Vec<f64> = match (percentiles, nquantiles) {
        (Some(_), Some(_)) => {
            return Err(opt_err(
                "may not specify both percentiles() and nquantiles()",
            ));
        }
        (Some(list), None) => list,
        (None, Some(n)) => (1..n).map(|k| 100.0 * k as f64 / n as f64).collect(),
        (None, None) => vec![50.0],
    };
    let expr_trimmed = var_expr.trim();
    if expr_trimmed.is_empty() {
        return Err(SessionError::runtime(100, "_pctile takes one expression"));
    }
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = weight_values(
        session,
        weight_spec.as_ref(),
        &[
            WeightKind::Analytic,
            WeightKind::Frequency,
            WeightKind::Probability,
        ],
    )?;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    eval_numeric_in(session, expr_trimmed, &sample)?.for_each(|row, val| {
        let weight = weights.as_ref().map_or(Some(1.0), |ws| ws[row]);
        if let (Some(x), Some(w)) = (val.finite(), weight.filter(|&w| w > 0.0)) {
            pairs.push((x, w));
        }
    });
    session.r_returns_mut().clear();
    if pairs.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    session.inner_value_sort(pairs.iter().map(|pair| pair.0));
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cuts = match nquantiles {
        _ if !altdef => pctile_cuts(&pairs, &ps, weights.is_some()),
        Some(n) => altdef_cuts(&pairs, (1..n).map(|k| k as f64), n as f64),
        None => altdef_cuts(&pairs, ps.into_iter(), 100.0),
    };
    for (k, value) in cuts.into_iter().enumerate() {
        session
            .r_returns_mut()
            .set_scalar(format!("r{}", k + 1), StataScalar::from_f64(value));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// kdensity
// ---------------------------------------------------------------------------------------------

/// `kdensity`: delegates to the unified implementation in `commands::graphics` so `at()` and
/// non-`at()` invocations share all 8 kernels, `generate()`, `n()`, weights, and `N <= 1`
/// validation.
fn exec_kdensity(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::commands::graphics::exec_kdensity_graph(session, rest)
}

// ---------------------------------------------------------------------------------------------
// _on_colon_parse
// ---------------------------------------------------------------------------------------------

/// `_on_colon_parse <anything>`: split at the first top-level `:` (outside quotes, compound
/// quotes, parentheses, and brackets), storing `s(before)` and `s(after)`. If no top-level `:`
/// is present, clears `s()` and returns `r(198)`.
fn exec_on_colon_parse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim_start();
    session.s_returns_mut().clear();
    let Some(idx) = top_level_colon(trimmed) else {
        return Err(SessionError::runtime(198, "colon expected"));
    };
    let before = &trimmed[..idx];
    let after = &trimmed[idx + 1..];
    session.s_returns_mut().set_macro("before", before);
    session.s_returns_mut().set_macro("after", after);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _getfilename
// ---------------------------------------------------------------------------------------------

/// Strip one outer layer of Stata compound quotes (`"..."'`) or double quotes (`"..."`) when
/// the entire trimmed string is a single quoted literal; returns `None` if unclosed or followed
/// by extra text.
fn parse_single_stata_arg(input: &str) -> Result<Option<String>, SessionError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let bytes = trimmed.as_bytes();
    if bytes.starts_with(b"`\"") {
        let mut depth = 1usize;
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
                continue;
            }
            if bytes[i..].starts_with(b"\"'") {
                depth -= 1;
                if depth == 0 {
                    let inner = &trimmed[2..i];
                    if trimmed[i + 2..].trim().is_empty() {
                        return Ok(Some(inner.to_string()));
                    }
                    return Err(SessionError::syntax("invalid syntax"));
                }
                i += 2;
                continue;
            }
            i += 1;
        }
        return Err(SessionError::syntax("unclosed compound quote"));
    }
    if bytes[0] == b'"' {
        let Some(end) = trimmed[1..].find('"') else {
            return Err(SessionError::syntax("unclosed quote"));
        };
        let inner = &trimmed[1..1 + end];
        if trimmed[2 + end..].trim().is_empty() {
            return Ok(Some(inner.to_string()));
        }
        return Err(SessionError::syntax("invalid syntax"));
    }
    if trimmed.contains(|c: char| c.is_whitespace() || c == ',') {
        return Err(SessionError::syntax("invalid syntax"));
    }
    Ok(Some(trimmed.to_string()))
}

/// `_getfilename <filename>`: return the basename (after the last `/` or `\`) in `r(filename)`.
/// Empty input or `""` succeeds with an empty `r()`; a trailing separator (`a/b/`, `/`) or extra
/// tokens/options returns `r(198)` (black-box verified against Stata 19.5).
fn exec_getfilename(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let Some(path) = parse_single_stata_arg(rest)? else {
        return Ok(());
    };
    if path.trim().is_empty() {
        return Ok(());
    }
    let basename = match path.rfind(['/', '\\']) {
        Some(idx) => &path[idx + 1..],
        None => path.as_str(),
    };
    if basename.is_empty() {
        return Err(SessionError::runtime(198, "invalid filename"));
    }
    session.r_returns_mut().set_macro("filename", basename);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// est_expand
// ---------------------------------------------------------------------------------------------

/// Strip outer Stata compound or double quotes from an argument string when fully wrapped.
fn strip_outer_stata_quotes(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix("`\"")
        .and_then(|s| s.strip_suffix("\"'"))
    {
        return inner.to_string();
    }
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return inner.to_string();
    }
    trimmed.to_string()
}

/// `est_expand "<namelist>" [, min(#) max(#) default(string)]`: expand stored estimation-set
/// names (`.` for active, `*`/`_all` for all stored sets in insertion order, `*`/`?` wildcards)
/// into `r(names)` (black-box verified against Stata 19.5).
fn exec_est_expand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut min_n: Option<usize> = None;
    let mut max_n: Option<usize> = None;
    let mut default_list: Option<String> = None;

    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        match lower.as_str() {
            "min" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .map(str::trim)
                    .ok_or_else(|| SessionError::syntax("min() requires an integer"))?;
                min_n = Some(
                    raw.parse::<usize>()
                        .map_err(|_| SessionError::syntax(format!("invalid min({raw})")))?,
                );
            }
            "max" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .map(str::trim)
                    .ok_or_else(|| SessionError::syntax("max() requires an integer"))?;
                max_n = Some(
                    raw.parse::<usize>()
                        .map_err(|_| SessionError::syntax(format!("invalid max({raw})")))?,
                );
            }
            "default" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .ok_or_else(|| SessionError::syntax("default() requires an argument"))?;
                default_list = Some(strip_outer_stata_quotes(raw));
            }
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed",
                    opt.name
                )));
            }
        }
    }

    let main_unquoted = strip_outer_stata_quotes(main);
    let mut tokens: Vec<&str> = main_unquoted.split_whitespace().collect();
    if tokens.is_empty()
        && let Some(ref def) = default_list
    {
        tokens = def.split_whitespace().collect();
    }

    session.r_returns_mut().clear();
    if tokens.is_empty() {
        return Ok(());
    }

    let has_active = session
        .e_returns()
        .macros
        .get("cmd")
        .is_some_and(|c| !c.is_empty())
        || session
            .active_estimation()
            .is_some_and(|est| !est.cmd.is_empty());

    let mut expanded: Vec<String> = Vec::new();
    for tok in tokens {
        if tok == "." {
            if !has_active {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
            if let Some(name) = session.e_returns().get_macro("_estimates_name")
                && session.stored_estimates().contains_key(name)
            {
                expanded.push(name.to_string());
            } else {
                expanded.push(".".to_string());
            }
        } else if tok == "*" || tok == "_all" {
            let stored = session.stored_estimate_names();
            if stored.is_empty() {
                return Err(SessionError::runtime(111, "no estimation results found"));
            }
            expanded.extend(stored.iter().cloned());
        } else if tok.contains('*') || tok.contains('?') {
            let matched: Vec<String> = session
                .stored_estimate_names()
                .iter()
                .filter(|name| crate::commands::wildcard_match(tok, name))
                .cloned()
                .collect();
            if matched.is_empty() {
                return Err(SessionError::runtime(
                    111,
                    format!("estimation result {tok} not found"),
                ));
            }
            expanded.extend(matched);
        } else if session.stored_estimates().contains_key(tok) {
            expanded.push(tok.to_string());
        } else {
            return Err(SessionError::runtime(
                111,
                format!("estimation result {tok} not found"),
            ));
        }
    }

    if let Some(min_req) = min_n
        && expanded.len() < min_req
    {
        return Err(SessionError::runtime(
            198,
            format!("too few estimation results specified; at least {min_req} required"),
        ));
    }
    if let Some(max_allow) = max_n
        && expanded.len() > max_allow
    {
        return Err(SessionError::runtime(
            198,
            format!("too many estimation results specified; at most {max_allow} allowed"),
        ));
    }

    session
        .r_returns_mut()
        .set_macro("names", expanded.join(" "));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// mat_capp / mat_rapp
// ---------------------------------------------------------------------------------------------

fn parse_matrix_cell_literal(raw: &str) -> Result<MatrixCell, SessionError> {
    let trimmed = raw.trim();
    if let Some(tag) = StataMissing::parse_tag(trimmed) {
        return Ok(MatrixCell::Missing(tag));
    }
    let val = trimmed
        .parse::<f64>()
        .map_err(|_| SessionError::syntax(format!("invalid miss({raw})")))?;
    if !val.is_finite() {
        return Ok(MatrixCell::Missing(StataMissing::Dot));
    }
    Ok(MatrixCell::Finite(val))
}

fn stripe_base_var(term: &str) -> &str {
    match term.rsplit_once('.') {
        Some((ops, base))
            if !ops.is_empty()
                && ops.chars().all(|c| {
                    matches!(c.to_ascii_uppercase(), 'L' | 'F' | 'D' | 'S') || c.is_ascii_digit()
                }) =>
        {
            base
        }
        _ => term,
    }
}

fn transpose_matrix(m: &StataMatrix) -> StataMatrix {
    let mut vals = vec![MatrixCell::Missing(StataMissing::Dot); m.rows * m.cols];
    for r in 0..m.rows {
        for c in 0..m.cols {
            vals[c * m.rows + r] = m.values[r * m.cols + c];
        }
    }
    StataMatrix::new(
        m.cols,
        m.rows,
        m.col_stripes.clone(),
        m.row_stripes.clone(),
        vals,
    )
}

/// `mat_capp dest : mat1 mat2 [, miss(#) cons ts]` (when `col_append == true`) and
/// `mat_rapp dest : mat1 mat2 [, miss(#) cons ts]` (when `col_append == false`):
/// append columns (or rows) aligning row (or column) stripes by `(equation, name)`.
fn exec_mat_app(
    session: &mut StataSession,
    rest: &str,
    col_append: bool,
) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut miss_fill: Option<MatrixCell> = None;
    let mut cons = false;
    let mut ts = false;

    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        match lower.as_str() {
            "miss" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .ok_or_else(|| SessionError::syntax("miss() requires an argument"))?;
                miss_fill = Some(parse_matrix_cell_literal(raw)?);
            }
            "cons" if opt.arg.is_none() => cons = true,
            "ts" if opt.arg.is_none() => ts = true,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed",
                    opt.name
                )));
            }
        }
    }

    let Some((lhs_raw, rhs_raw)) = main.split_once(':') else {
        return Err(SessionError::syntax("colon required"));
    };
    let dest = lhs_raw.trim();
    if !is_valid_stata_name(dest) || dest.len() > 32 {
        return Err(SessionError::syntax(format!("{dest} invalid matrix name")));
    }
    let rhs_names: Vec<&str> = rhs_raw.split_whitespace().collect();
    if rhs_names.len() != 2 {
        return Err(SessionError::syntax(
            "two source matrix names required after `:`",
        ));
    }
    let m1_orig = session
        .matrix(rhs_names[0])
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {} not found", rhs_names[0])))?;
    let m2_orig = session
        .matrix(rhs_names[1])
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {} not found", rhs_names[1])))?;

    let (m1, m2) = if col_append {
        (m1_orig, m2_orig)
    } else {
        (transpose_matrix(&m1_orig), transpose_matrix(&m2_orig))
    };

    fn norm_eq(eq: &str) -> &str {
        if eq == "_" { "" } else { eq }
    }

    let Some(fill) = miss_fill else {
        // Without `miss()`, row stripes must match identically in order (else r(503)).
        let same_stripes = m1.rows == m2.rows
            && m1
                .row_stripes
                .iter()
                .zip(&m2.row_stripes)
                .all(|((e1, n1), (e2, n2))| norm_eq(e1) == norm_eq(e2) && n1 == n2);
        if !same_stripes {
            return Err(SessionError::runtime(503, "conformability error"));
        }
        let cols = m1.cols + m2.cols;
        let mut vals = Vec::with_capacity(m1.rows * cols);
        for r in 0..m1.rows {
            vals.extend_from_slice(&m1.values[r * m1.cols..(r + 1) * m1.cols]);
            vals.extend_from_slice(&m2.values[r * m2.cols..(r + 1) * m2.cols]);
        }
        let mut col_stripes = m1.col_stripes.clone();
        col_stripes.extend(m2.col_stripes.clone());
        let out = StataMatrix::new(m1.rows, cols, m1.row_stripes.clone(), col_stripes, vals);
        let final_mat = if col_append {
            out
        } else {
            transpose_matrix(&out)
        };
        session.set_matrix(dest, final_mat);
        return Ok(());
    };

    struct MergedRowSlot {
        eq: String,
        name: String,
        occ: usize,
        r1: Option<usize>,
        r2: Option<usize>,
    }

    // Group rows by equation (preserving equation order from m1, then new equations from m2)
    // and track occurrence index for duplicate `(eq, name)` stripes within each matrix.
    let mut eq_order: Vec<String> = Vec::new();
    let mut eq_rows: Vec<Vec<MergedRowSlot>> = Vec::new();
    let mut occ1: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();

    for (r1, (eq, name)) in m1.row_stripes.iter().enumerate() {
        let neq = norm_eq(eq).to_string();
        let occ = *occ1
            .entry((neq.clone(), name.clone()))
            .and_modify(|c| *c += 1)
            .or_insert(0);
        let eq_idx = match eq_order.iter().position(|e| e == &neq) {
            Some(i) => i,
            None => {
                eq_order.push(neq.clone());
                eq_rows.push(Vec::new());
                eq_order.len() - 1
            }
        };
        eq_rows[eq_idx].push(MergedRowSlot {
            eq: eq.clone(),
            name: name.clone(),
            occ,
            r1: Some(r1),
            r2: None,
        });
    }

    let mut occ2: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();
    for (r2, (eq, name)) in m2.row_stripes.iter().enumerate() {
        let neq = norm_eq(eq).to_string();
        let occ = *occ2
            .entry((neq.clone(), name.clone()))
            .and_modify(|c| *c += 1)
            .or_insert(0);
        let eq_idx = match eq_order.iter().position(|e| e == &neq) {
            Some(i) => i,
            None => {
                eq_order.push(neq.clone());
                eq_rows.push(Vec::new());
                eq_order.len() - 1
            }
        };
        let group = &mut eq_rows[eq_idx];
        if let Some(existing) = group
            .iter_mut()
            .find(|slot| slot.name == *name && slot.occ == occ && slot.r2.is_none())
        {
            existing.r2 = Some(r2);
            continue;
        }
        let entry = MergedRowSlot {
            eq: eq.clone(),
            name: name.clone(),
            occ,
            r1: None,
            r2: Some(r2),
        };
        if ts {
            let base = stripe_base_var(name);
            if let Some(last_same) = group
                .iter()
                .rposition(|slot| stripe_base_var(&slot.name) == base)
            {
                group.insert(last_same + 1, entry);
                continue;
            }
        }
        if cons
            && name != "_cons"
            && let Some(cons_pos) = group.iter().rposition(|slot| slot.name == "_cons")
        {
            group.insert(cons_pos, entry);
            continue;
        }
        group.push(entry);
    }

    let merged: Vec<MergedRowSlot> = eq_rows.into_iter().flatten().collect();
    let total_rows = merged.len();
    let total_cols = m1.cols + m2.cols;
    let mut vals = vec![fill; total_rows * total_cols];
    let mut row_stripes = Vec::with_capacity(total_rows);
    for (out_r, slot) in merged.into_iter().enumerate() {
        row_stripes.push((slot.eq, slot.name));
        if let Some(r1) = slot.r1 {
            vals[out_r * total_cols..out_r * total_cols + m1.cols]
                .copy_from_slice(&m1.values[r1 * m1.cols..(r1 + 1) * m1.cols]);
        }
        if let Some(r2) = slot.r2 {
            vals[out_r * total_cols + m1.cols..(out_r + 1) * total_cols]
                .copy_from_slice(&m2.values[r2 * m2.cols..(r2 + 1) * m2.cols]);
        }
    }
    let mut col_stripes = m1.col_stripes.clone();
    col_stripes.extend(m2.col_stripes.clone());
    let out = StataMatrix::new(total_rows, total_cols, row_stripes, col_stripes, vals);
    let final_mat = if col_append {
        out
    } else {
        transpose_matrix(&out)
    };
    session.set_matrix(dest, final_mat);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _fv_check_depvar / mlopts / opts_exclusive / xt_iis / about / unabcmd / checkestimator
// ---------------------------------------------------------------------------------------------

fn is_ts_op_segment(seg: &str) -> bool {
    if seg.is_empty() {
        return false;
    }
    let bytes = seg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !matches!(bytes[i].to_ascii_uppercase(), b'L' | b'F' | b'D' | b'S') {
            return false;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    true
}

/// `_fv_check_depvar varname [, depname(string)]`: verify that a dependent variable has no
/// factor-variable or interaction operators (plain variables, `c.var`, and valid TS-operated
/// variables when `tsset`/`xtset` is active succeed; factor/interaction terms return r(198);
/// unset time variables or missing variables return r(111)).
fn exec_fv_check_depvar(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut depname = "depvar".to_string();
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if lower == "depname" {
            if let Some(a) = opt.arg.as_deref() {
                let t = a.trim().trim_matches('"');
                if !t.is_empty() {
                    depname = t.to_string();
                }
            }
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }
    let vars: Vec<&str> = main.split_whitespace().collect();
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    for term in vars {
        if term.contains('#') {
            return Err(SessionError::runtime(
                198,
                format!("{depname} may not contain factor variables"),
            ));
        }
        let parts: Vec<&str> = term.split('.').collect();
        let base = *parts.last().expect("non-empty split");
        if base.is_empty() {
            return Err(SessionError::runtime(198, format!("invalid {depname}")));
        }
        let mut needs_ts = false;
        for &prefix in &parts[..parts.len() - 1] {
            if prefix.eq_ignore_ascii_case("c") {
                continue;
            }
            if is_ts_op_segment(prefix) {
                needs_ts = true;
                continue;
            }
            return Err(SessionError::runtime(
                198,
                format!("{depname} may not contain factor variables"),
            ));
        }
        if needs_ts
            && session
                .dataset()
                .characteristic("_dta", "_TStvar")
                .is_none()
        {
            return Err(SessionError::runtime(111, "time variable not set"));
        }
        resolve_var_abbrev(session, base)?;
    }
    Ok(())
}

/// `opts_exclusive "optlist" [optname [rc]]`: error if more than one option in `optlist` is set.
fn exec_opts_exclusive(rest: &str) -> Result<(), SessionError> {
    let tokens = crate::commands::split_quoted_tokens(rest)?;
    if tokens.is_empty() {
        return Ok(());
    }
    let optlist = crate::commands::unquote_stata_string(&tokens[0])?;
    let words: Vec<&str> = optlist.split_whitespace().collect();
    if words.len() <= 1 {
        return Ok(());
    }
    let rc: i32 = tokens
        .get(2)
        .and_then(|s| s.trim().trim_matches('"').parse::<i32>().ok())
        .unwrap_or(198);
    let context = tokens
        .get(1)
        .and_then(|s| crate::commands::unquote_stata_string(s).ok())
        .unwrap_or_default();
    let msg = if context.trim().is_empty() {
        format!("options {} may not be combined", words.join(" and "))
    } else {
        format!(
            "option {context}(): options {} may not be combined",
            words.join(" and ")
        )
    };
    Err(SessionError::runtime(rc, msg))
}

fn opt_abbrev(name: &str, full: &str, min_len: usize) -> bool {
    name.len() >= min_len && name.len() <= full.len() && full.starts_with(name)
}

/// `mlopts mlopts_mac [rest_mac] [, options]`: separate Stata ML maximization options from
/// remaining options and populate `s(collinear)`, `s(constraints)`, `s(technique)`, `s(vce)`.
fn exec_mlopts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let targets: Vec<&str> = main.split_whitespace().collect();
    if targets.is_empty() || targets.len() > 2 {
        return Err(SessionError::runtime(
            198,
            "mlopts requires one or two local macro names",
        ));
    }
    let ml_mac = targets[0];
    let rest_mac = targets.get(1).copied();
    let mut ml_items: Vec<String> = Vec::new();
    let mut rest_items: Vec<String> = Vec::new();
    let mut s_collinear: Option<String> = None;
    let mut s_constraints: Option<String> = None;
    let mut s_technique: Option<String> = None;
    let mut s_vce: Option<String> = None;

    for tok in crate::runtime::ado_loader::split_option_tokens(opts_raw) {
        if crate::runtime::ado_loader::has_unquoted_comma(&tok.name)
            || (tok.arg.is_none() && crate::runtime::ado_loader::has_unquoted_comma(&tok.raw))
        {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", tok.name),
            ));
        }
        let lower = tok.name.to_ascii_lowercase();
        let arg = tok.arg.as_deref().map(str::trim);
        if opt_abbrev(&lower, "difficult", 4) && arg.is_none() {
            ml_items.push("difficult".to_string());
        } else if opt_abbrev(&lower, "trace", 2) && arg.is_none() {
            ml_items.push("trace".to_string());
        } else if opt_abbrev(&lower, "gradient", 4) && arg.is_none() {
            ml_items.push("gradient".to_string());
        } else if lower == "showstep" && arg.is_none() {
            ml_items.push("showstep".to_string());
        } else if opt_abbrev(&lower, "hessian", 4) && arg.is_none() {
            ml_items.push("hessian".to_string());
        } else if opt_abbrev(&lower, "showtolerance", 7) && arg.is_none() {
            ml_items.push("showtolerance".to_string());
        } else if opt_abbrev(&lower, "nonrtolerance", 7) && arg.is_none() {
            ml_items.push("nonrtolerance".to_string());
        } else if opt_abbrev(&lower, "collinear", 4) && arg.is_none() {
            ml_items.push("collinear".to_string());
            s_collinear = Some("collinear".to_string());
        } else if opt_abbrev(&lower, "nolog", 4) && arg.is_none() {
            ml_items.push("nolog".to_string());
        } else if opt_abbrev(&lower, "log", 2) && arg.is_none() {
            ml_items.push("log".to_string());
        } else if lower == "noskip" && arg.is_none() {
            ml_items.push(lower);
        } else if opt_abbrev(&lower, "iterate", 4)
            && let Some(a) = arg
        {
            ml_items.push(format!("iterate({a})"));
        } else if opt_abbrev(&lower, "technique", 4)
            && let Some(a) = arg
        {
            let formatted = format!("technique({a})");
            s_technique = Some(formatted.clone());
            ml_items.push(formatted);
        } else if opt_abbrev(&lower, "tolerance", 3)
            && let Some(a) = arg
        {
            ml_items.push(format!("tolerance({a})"));
        } else if opt_abbrev(&lower, "ltolerance", 4)
            && let Some(a) = arg
        {
            ml_items.push(format!("ltolerance({a})"));
        } else if opt_abbrev(&lower, "gtolerance", 4)
            && let Some(a) = arg
        {
            ml_items.push(format!("gtolerance({a})"));
        } else if opt_abbrev(&lower, "nrtolerance", 5)
            && let Some(a) = arg
        {
            ml_items.push(format!("nrtolerance({a})"));
        } else if opt_abbrev(&lower, "qtolerance", 4)
            && let Some(a) = arg
        {
            ml_items.push(format!("qtolerance({a})"));
        } else if opt_abbrev(&lower, "constraints", 5)
            && let Some(a) = arg
        {
            s_constraints = Some(a.to_string());
            ml_items.push(format!("constraints({a})"));
        } else if lower == "vce"
            && let Some(a) = arg
        {
            let formatted = format!("vce({a})");
            s_vce = Some(formatted.clone());
            ml_items.push(formatted);
        } else {
            rest_items.push(tok.raw);
        }
    }
    if rest_mac.is_none() && !rest_items.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("option {} not allowed", rest_items[0]),
        ));
    }
    session.set_local_macro(ml_mac.to_string(), ml_items.join(" "));
    if let Some(rm) = rest_mac {
        session.set_local_macro(rm.to_string(), rest_items.join(" "));
    }
    let s = session.s_returns_mut();
    s.clear();
    if let Some(v) = s_collinear {
        s.set_macro("collinear", v);
    }
    if let Some(v) = s_constraints {
        s.set_macro("constraints", v);
    }
    if let Some(v) = s_technique {
        s.set_macro("technique", v);
    }
    if let Some(v) = s_vce {
        s.set_macro("vce", v);
    }
    Ok(())
}

/// `xt_iis [varname]`: resolve panel identifier (explicit or from `xtset`/`iis`) into `s(ivar)`.
fn exec_xt_iis(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::runtime(198, "options not allowed on xt_iis"));
    }
    session.s_returns_mut().clear();
    let trimmed = main.trim();
    let chars = session.dataset().characteristics();
    let cur_panel = chars
        .get(&(
            "_dta".to_string(),
            crate::dataset::CHAR_TS_PANEL.to_string(),
        ))
        .or_else(|| chars.get(&("_dta".to_string(), "iis".to_string())))
        .cloned();
    let has_tvar = chars.contains_key(&("_dta".to_string(), "_TStvar".to_string()));
    let var_name = if trimmed.is_empty() {
        cur_panel.ok_or_else(|| SessionError::runtime(198, "panel variable not set"))?
    } else {
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        if words.len() != 1 {
            return Err(SessionError::runtime(198, "invalid panel variable"));
        }
        let resolved = resolve_var_abbrev(session, words[0])?;
        if has_tvar
            && let Some(ref cur) = cur_panel
            && cur != &resolved
        {
            return Err(SessionError::runtime(
                198,
                format!("panel variable {resolved} conflicts with xtset panelvar {cur}"),
            ));
        }
        resolved
    };
    let Some(var) = session.dataset().variable(&var_name) else {
        return Err(SessionError::runtime(
            111,
            format!("variable {var_name} not found"),
        ));
    };
    if var.storage_type().is_string() {
        return Err(SessionError::runtime(
            198,
            format!("panel variable {var_name} may not be string"),
        ));
    }
    session.s_returns_mut().set_macro("ivar", var_name);
    Ok(())
}

/// `xt_tis [varname]`: validate and return the time variable in `s(timevar)`.
///
/// Black-box Stata 19.5 semantics:
/// - Empty reads `_dta[_TStvar]` (or `_dta[tis]`); `r(198)` if unset.
/// - String variable -> `r(198)`.
/// - When `_dta[_TStvar]` is already set (e.g. via `xtset id tm`), passing a different var -> `r(198)`.
/// - When only `_dta[_TSpanel]` is set (`xtset id`), `xt_tis tm` succeeds with `s(timevar) = tm`.
fn exec_xt_tis(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::runtime(198, "options not allowed on xt_tis"));
    }
    session.s_returns_mut().clear();
    let trimmed = main.trim();
    let chars = session.dataset().characteristics();
    let cur_tvar = chars
        .get(&("_dta".to_string(), "_TStvar".to_string()))
        .or_else(|| chars.get(&("_dta".to_string(), "tis".to_string())))
        .cloned();
    let var_name = if trimmed.is_empty() {
        cur_tvar.ok_or_else(|| SessionError::runtime(198, "time variable not set"))?
    } else {
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        if words.len() != 1 {
            return Err(SessionError::runtime(198, "invalid time variable"));
        }
        let resolved = resolve_var_abbrev(session, words[0])?;
        if let Some(ref cur) = cur_tvar
            && cur != &resolved
        {
            return Err(SessionError::runtime(
                198,
                format!("time variable {resolved} conflicts with xtset timevar {cur}"),
            ));
        }
        resolved
    };
    let Some(var) = session.dataset().variable(&var_name) else {
        return Err(SessionError::runtime(
            111,
            format!("variable {var_name} not found"),
        ));
    };
    if var.storage_type().is_string() {
        return Err(SessionError::runtime(
            198,
            format!("time variable {var_name} may not be string"),
        ));
    }
    session.s_returns_mut().set_macro("timevar", var_name);
    Ok(())
}

/// `_xt [, i(varlist) t(varname) trequired]`: validate panel (`ivar`) and optional/required time
/// (`tvar`) variables from options or `xtset`/`tsset`/`iis`/`tis` metadata, returning `r(ivar)`,
/// optional `r(tvar)`, and `r(tdelta) = 1` when `t()` is passed explicitly.
fn exec_xt(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist/if/in not allowed"));
    }

    let mut i_opt: Option<String> = None;
    let mut t_opt: Option<String> = None;
    let mut trequired = false;
    for opt in parse_options(opts_raw)? {
        let raw = opt.raw_name.as_str();
        match raw {
            "i" => {
                if i_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option i() specified more than once",
                    ));
                }
                let Some(arg) = opt.arg else {
                    return Err(SessionError::runtime(198, "option i() requires argument"));
                };
                i_opt = Some(arg);
            }
            "t" => {
                if t_opt.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option t() specified more than once",
                    ));
                }
                let Some(arg) = opt.arg else {
                    return Err(SessionError::runtime(198, "option t() requires argument"));
                };
                t_opt = Some(arg);
            }
            n if n.len() >= 4 && "trequired".starts_with(n) => {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option trequired takes no argument",
                    ));
                }
                if trequired {
                    return Err(SessionError::runtime(
                        198,
                        "option trequired specified more than once",
                    ));
                }
                trequired = true;
            }
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("option {other} not allowed"),
                ));
            }
        }
    }

    let chars = session.dataset().characteristics();
    let cur_panel = chars
        .get(&(
            "_dta".to_string(),
            crate::dataset::CHAR_TS_PANEL.to_string(),
        ))
        .or_else(|| chars.get(&("_dta".to_string(), "iis".to_string())))
        .cloned()
        .filter(|s| !s.trim().is_empty());
    let cur_tvar = chars
        .get(&("_dta".to_string(), "_TStvar".to_string()))
        .or_else(|| chars.get(&("_dta".to_string(), "tis".to_string())))
        .cloned()
        .filter(|s| !s.trim().is_empty());

    let cur_delta = chars
        .get(&("_dta".to_string(), "_TSdelta".to_string()))
        .cloned();
    let i_passed = i_opt.is_some();
    let t_passed = t_opt.is_some();

    let ivar = if let Some(raw_i) = i_opt {
        let toks: Vec<&str> = raw_i.split_whitespace().collect();
        if toks.is_empty() {
            return Err(SessionError::runtime(198, "panel variable required in i()"));
        }
        let mut names = Vec::with_capacity(toks.len());
        for tok in toks {
            let resolved = resolve_var_abbrev(session, tok)?;
            let var = session.dataset().variable(&resolved).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {resolved} not found"))
            })?;
            if var.storage_type().is_string() {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            names.push(resolved);
        }
        names.join(" ")
    } else {
        let Some(panel) = cur_panel else {
            return Err(SessionError::runtime(
                459,
                "must specify panelvar; use xtset",
            ));
        };
        let var = session
            .dataset()
            .variable(&panel)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {panel} not found")))?;
        if var.storage_type().is_string() {
            return Err(SessionError::runtime(109, "type mismatch"));
        }
        panel
    };

    let tvar = if let Some(raw_t) = t_opt {
        let toks: Vec<&str> = raw_t.split_whitespace().collect();
        if toks.len() != 1 {
            return Err(SessionError::runtime(198, "invalid time variable in t()"));
        }
        let resolved = resolve_var_abbrev(session, toks[0])?;
        let var = session
            .dataset()
            .variable(&resolved)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {resolved} not found")))?;
        if var.storage_type().is_string() {
            return Err(SessionError::runtime(
                7,
                format!("'{resolved}' found where integer expected"),
            ));
        }
        Some(resolved)
    } else if let Some(tv) = cur_tvar {
        let var = session
            .dataset()
            .variable(&tv)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {tv} not found")))?;
        if var.storage_type().is_string() {
            return Err(SessionError::runtime(
                7,
                format!("'{tv}' found where integer expected"),
            ));
        }
        Some(tv)
    } else if trequired {
        return Err(SessionError::runtime(
            459,
            "must specify timevar; use xtset",
        ));
    } else {
        None
    };

    // Black-box Stata 19.5:
    // - Bare `_xt` (none of `i()`, `t()`, `trequired`) only validates metadata and does not
    //   re-declare or re-sort the dataset, leaving `r(tdelta)` unset.
    // - With `i()`, `t()`, or `trequired`, `_xt` delegates to `xtset` so panel/time sorting,
    //   characteristics (`_TSpanel`, `_TStvar`, `_TSdelta`, `_TSitrvl`, `iis`, `tis`), and
    //   `r(tdelta)` match `xtset` (including `i(id t)` -> `xtset id t`).
    // - If `xtset` rejects the time variable (e.g. repeated times `r(451)`) and `trequired` is
    //   NOT set, `_xt` catches the failure, keeps the panel variable (`_TSpanel`/`iis` = first
    //   token of `ivar`), clears the time characteristics, and returns `rc = 0` without
    //   `r(tdelta)`. With `trequired`, the `xtset` error propagates.
    let mut tdelta_val: Option<f64> = None;
    if i_passed || t_passed || trequired {
        let parsed_cur_delta = cur_delta.as_deref().and_then(|raw| {
            let t = raw.trim();
            t.parse::<f64>().ok().or_else(|| {
                match super::expr_ext::parse_stata_hex_float(t, true) {
                    Some(StataNum::Finite(v)) => Some(v),
                    _ => None,
                }
            })
        });
        let xtset_arg = if !i_passed
            && !t_passed
            && session.dataset().ts_panel().is_some()
            && session.dataset().ts_var().is_some()
        {
            String::new()
        } else if let Some(ref tv) = tvar {
            let delta_suffix = if !t_passed
                && let Some(d) = parsed_cur_delta.filter(|v| v.is_finite() && *v > 0.0)
                && (d - 1.0).abs() > 0.0
            {
                format!(", delta({d})")
            } else {
                String::new()
            };
            format!("{ivar} {tv}{delta_suffix}")
        } else {
            ivar.clone()
        };

        let prev_out = session.output_enabled();
        session.set_output_enabled(false);
        let xtset_res = crate::commands::panel::exec_xtset(session, &xtset_arg);
        session.set_output_enabled(prev_out);

        match xtset_res {
            Ok(()) => {
                tdelta_val = match session.r_returns().get_scalar("tdelta") {
                    Some(StataScalar::Float(v)) => Some(*v),
                    _ => None,
                };
                session.r_returns_mut().clear();
            }
            Err(err) => {
                session.r_returns_mut().clear();
                if trequired {
                    return Err(err);
                }
                let panel_first = ivar.split_whitespace().next().unwrap_or(&ivar);
                session
                    .dataset_mut()
                    .set_ts_panel(Some(panel_first.to_string()));
                session.dataset_mut().set_ts_var(None);
            }
        }
    }

    let r = session.r_returns_mut();
    r.set_macro("ivar", ivar);
    if let Some(tv) = tvar {
        r.set_macro("tvar", tv);
    }
    if let Some(td) = tdelta_val {
        r.set_scalar("tdelta", StataScalar::from_f64(td));
    }
    Ok(())
}

/// `_nobs touse [weight] [, min(#)]`: count observations marked by `touse`, validate `>= min`,
/// and store `r(N)` (r(2000) if 0, r(2001) if below `min`). Black-box Stata 19.5: any error
/// clears `r()`, `min(0)` accepts an empty sample (`r(N)` = 0), and an empty weight `[]` is no
/// weight.
fn exec_nobs(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let counted = count_nobs(session, rest);
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::Float(counted?));
    Ok(())
}

fn count_nobs(session: &StataSession, rest: &str) -> Result<f64, SessionError> {
    use crate::commands::data_glue::weight_values;
    use crate::estimation::sample::{WeightKind, extract_weight_clause};

    let (main, opts_raw) = split_options(rest);
    // The weight may be glued to the marker variable: `touse[]`, `touse[fw=w]`.
    let main = main.trim_start();
    let marker_end = main
        .find(|c: char| c == '[' || c.is_whitespace())
        .unwrap_or(main.len());
    let (marker, clauses) = main.split_at(marker_end);
    let (main_no_wt, weight_spec) = extract_weight_clause(&format!("{marker} {clauses}"))?;
    let (var_part, if_expr, in_range) = extract_if_in(&main_no_wt)?;
    let mut min_obs: Option<i64> = None;
    for opt in parse_options(opts_raw)? {
        if opt.name != "min" || min_obs.is_some() {
            return Err(opt_err(format!("option {} not allowed", opt.name)));
        }
        let min = opt.arg.as_deref().and_then(|s| s.trim().parse().ok());
        min_obs = Some(min.ok_or_else(|| opt_err("invalid min()"))?);
    }
    let min_obs = min_obs.unwrap_or(1);
    let var_tok = var_part.trim();
    if var_tok.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if var_tok.contains(char::is_whitespace) {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let touse_name = resolve_var_abbrev(session, var_tok)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = weight_values(
        session,
        weight_spec.as_ref(),
        &[
            WeightKind::Frequency,
            WeightKind::Analytic,
            WeightKind::Probability,
            WeightKind::Importance,
        ],
    )?;
    let col = session
        .dataset()
        .variable(&touse_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {touse_name} not found")))?
        .data();
    let mut n_obs: f64 = 0.0;
    let is_fw = weight_spec
        .as_ref()
        .is_some_and(|w| matches!(w.kind, WeightKind::Frequency));
    for (row, &keep) in mask.iter().enumerate() {
        if !keep {
            continue;
        }
        let marked = matches!(col.get_num(row), Some(StataNum::Finite(v)) if v != 0.0);
        if !marked {
            continue;
        }
        if let Some(ref wv) = weights {
            let Some(w) = wv[row] else {
                continue;
            };
            if w <= 0.0 {
                continue;
            }
            if is_fw {
                n_obs += w;
            } else {
                n_obs += 1.0;
            }
        } else {
            n_obs += 1.0;
        }
    }
    if n_obs == 0.0 && min_obs > 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if (n_obs as i64) < min_obs {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    Ok(n_obs)
}

/// `ssd query` (`q`, `que`, ...): whether the data in memory are summary statistics data
/// (black-box Stata 19.5: `r(isSSD)` is the only result). Rustata never holds such data, so it is
/// always 0; the subcommands that build or use summary statistics data are not implemented.
fn exec_ssd(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, options) = split_options(rest);
    let mut words = main.split_whitespace();
    let subcommand = words.next().unwrap_or_default();
    if subcommand.is_empty() || !"query".starts_with(subcommand) {
        return Err(SessionError::not_implemented(format!("ssd {subcommand}")));
    }
    let r = session.r_returns_mut();
    r.clear();
    if words.next().is_some() || !options.trim().is_empty() {
        return Err(SessionError::runtime(101, "ssd query takes no arguments"));
    }
    r.set_scalar("isSSD", StataScalar::Float(0.0));
    Ok(())
}

/// `_evlist`: return the RHS covariates of the active `e(b)` in `s(varlist)`.
fn exec_evlist(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, _) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            "unexpected arguments on _evlist",
        ));
    }
    let Some(b) = session.e_returns().get_matrix("b") else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let first_eq = b
        .col_stripes
        .first()
        .map(|(eq, _)| eq.clone())
        .unwrap_or_default();
    let mut vars = Vec::new();
    for (eq, name) in &b.col_stripes {
        if *eq != first_eq {
            continue;
        }
        if name == "_cons" {
            continue;
        }
        vars.push(name.clone());
    }
    session.s_returns_mut().clear();
    session.s_returns_mut().set_macro("varlist", vars.join(" "));
    Ok(())
}

/// The options of a list, whose arguments keep their blanks. A comma ends no list here.
fn options_as_typed(text: &str) -> Result<Vec<ParsedOption>, SessionError> {
    let mut opts = parse_options(text)?;
    if opts.iter().any(|opt| opt.raw_name.contains(',')) {
        return Err(SessionError::syntax("a comma is not allowed here"));
    }
    for opt in &mut opts {
        opt.arg = opt.raw_arg.take();
    }
    Ok(opts)
}

/// An option as it was typed.
fn option_text(opt: &ParsedOption) -> String {
    match &opt.arg {
        Some(arg) => format!("{}({arg})", opt.raw_name),
        None => opt.raw_name.clone(),
    }
}

/// Take the first option with an argument for each name of `wanted` out of `opts`. In a name such as
/// `LEGend`, the capitals at its start are the shortest form. Empty arguments are not returned.
fn take_wanted_options(opts: &mut Vec<ParsedOption>, wanted: &str) -> Vec<(String, String)> {
    let mut taken = Vec::new();
    for name in wanted.split_whitespace() {
        let capitals = name.bytes().take_while(u8::is_ascii_uppercase).count();
        let shortest = if capitals == 0 { name.len() } else { capitals };
        let name = name[..capitals].to_ascii_lowercase() + &name[capitals..];
        let found = opts.iter().position(|opt| {
            opt.arg.is_some()
                && opt.raw_name.len() >= shortest
                && name.starts_with(&opt.raw_name)
                && (opt.raw_name != "by" || name == "by")
        });
        let arg = found.and_then(|at| opts.remove(at).arg);
        if let Some(arg) = arg.filter(|arg| !arg.is_empty()) {
            taken.push((name, arg));
        }
    }
    taken
}

/// Take the first `by(varlist, ...)` out of `opts` and return what `_get_gropts` stores of it. Black-box
/// Stata 19.5: without `grbyable` it is r(191), and so are `total` and `missing` without
/// `totalallowed` and `missingallowed`. `flags` has the options of `_get_gropts` without arguments.
fn take_by_option(
    session: &StataSession,
    opts: &mut Vec<ParsedOption>,
    flags: &[&'static str],
    getbyallowed: &str,
) -> Result<Vec<(String, String)>, SessionError> {
    let found = opts
        .iter()
        .position(|o| o.raw_name == "by" && o.arg.is_some());
    let Some(by) = found.map(|at| opts.remove(at)) else {
        return Ok(Vec::new());
    };
    let arg = by.arg.unwrap_or_default();
    if arg.trim().is_empty() {
        return Ok(Vec::new());
    }
    let not_allowed = |what: &str| SessionError::runtime(191, format!("{what} not allowed"));
    if !flags.contains(&"grbyable") {
        return Err(not_allowed("option by()"));
    }
    let (names, by_opts) = split_options(&arg);
    if names.trim().is_empty() {
        return Err(SessionError::syntax("option by() needs a varlist"));
    }
    if names.trim_start().starts_with(char::is_numeric) {
        return Err(SessionError::syntax("by() needs names"));
    }
    if names.contains(['.', '=', '#', '('])
        || names.split_whitespace().any(|w| matches!(w, "if" | "in"))
    {
        return Err(SessionError::runtime(
            101,
            "only variables are allowed in by()",
        ));
    }
    let names = crate::commands::resolve_varlist_repeats(session.dataset(), names)?;
    let mut by_opts = options_as_typed(by_opts)?;
    let mut stored = vec![("varlist".to_string(), names.join(" "))];
    for (flag, shortest, allowed) in [
        ("missing", 4, "missingallowed"),
        ("total", 5, "totalallowed"),
    ] {
        let is_flag = |opt: &ParsedOption| {
            let name = &opt.raw_name;
            opt.arg.is_none() && name.len() >= shortest && flag.starts_with(name.as_str())
        };
        if let Some(at) = by_opts.iter().position(is_flag) {
            if !flags.contains(&allowed) {
                return Err(not_allowed(&format!("by(, {flag})")));
            }
            by_opts.remove(at);
            stored.push((flag.to_string(), flag.to_string()));
        } else if let Some(at) = by_opts.iter().position(|opt| {
            let positive = opt.raw_name.strip_prefix("no").unwrap_or_default();
            opt.arg.is_none() && positive.len() >= shortest && flag.starts_with(positive)
        }) {
            // `nomissing` and `nototal` are what Stata does anyway.
            by_opts.remove(at);
        }
    }
    for (name, arg) in take_wanted_options(&mut by_opts, getbyallowed) {
        stored.push((format!("by_{name}"), format!("{name}({arg})")));
    }
    let rest: Vec<String> = by_opts.iter().map(option_text).collect();
    if !rest.is_empty() {
        stored.push(("byopts".to_string(), rest.join(" ")));
    }
    Ok(stored)
}

/// The options that `_get_gropts` takes once, with their shortest forms, in the order in which it
/// returns them. All lists here are what black-box Stata 19.5 returns.
const COMBINE_ONCE: &[(&str, usize)] = &[
    ("rows", 1),
    ("cols", 1),
    ("holes", 3),
    ("imargins", 2),
    ("scale", 5),
    ("iscale", 6),
    ("scheme", 3),
    ("name", 4),
    ("saving", 3),
    ("colfirst", 4),
    ("altshrink", 9),
    ("ycommon", 4),
    ("xcommon", 4),
    ("commonscheme", 3),
    ("nodraw", 6),
];
const TWOWAY_ONCE: &[(&str, usize)] = &[
    ("scale", 5),
    ("scheme", 3),
    ("name", 4),
    ("saving", 3),
    ("nodraw", 6),
];
/// The options that may be repeated. `graph combine` has only the first `COMBINE_REPEATED`.
const COMBINE_REPEATED: usize = 16;
const TWOWAY_REPEATED: &[(&str, usize)] = &[
    ("r1title", 1),
    ("r2title", 1),
    ("l1title", 1),
    ("l2title", 1),
    ("t1title", 1),
    ("t2title", 1),
    ("b1title", 1),
    ("b2title", 1),
    ("note", 4),
    ("caption", 3),
    ("subtitle", 3),
    ("title", 1),
    ("ysize", 4),
    ("xsize", 4),
    ("graphregion", 6),
    ("plotregion", 5),
    ("aspectratio", 6),
    ("yline", 2),
    ("xline", 2),
    ("tline", 2),
    ("text", 4),
    ("ttext", 5),
    ("yscale", 3),
    ("xscale", 3),
    ("tscale", 3),
    ("ylabel", 4),
    ("xlabel", 4),
    ("tlabel", 4),
    ("ytick", 4),
    ("xtick", 4),
    ("ttick", 4),
    ("ymlabel", 5),
    ("xmlabel", 5),
    ("tmlabel", 5),
    ("ymtick", 5),
    ("xmtick", 5),
    ("tmtick", 5),
    ("ytitle", 3),
    ("xtitle", 3),
    ("ttitle", 3),
];

/// Take the options of `twoway`, or else of `graph combine`, out of `opts` and return them with
/// their full names. A second `name()` and the like stay in `opts`.
fn take_figure_options(opts: &mut Vec<ParsedOption>, twoway: bool) -> String {
    let mut take = |&(name, shortest): &(&str, usize)| {
        let flag = matches!(
            name,
            "colfirst" | "altshrink" | "ycommon" | "xcommon" | "commonscheme" | "nodraw"
        );
        let at = opts.iter().position(|opt| {
            opt.arg.is_none() == flag
                && opt.raw_name.len() >= shortest
                && name.starts_with(&opt.raw_name)
        });
        let Some(at) = at else {
            // `noycommon` and the like are taken too, and returned nowhere.
            let is_negated = |opt: &ParsedOption| {
                let positive = opt.raw_name.strip_prefix("no").unwrap_or_default();
                opt.arg.is_none() && positive.len() >= shortest && name.starts_with(positive)
            };
            let at = opts.iter().position(is_negated).filter(|_| flag)?;
            opts.remove(at);
            return None;
        };
        Some(match opts.remove(at).arg {
            None => format!(" {name}"),
            Some(arg) if arg.is_empty() => String::new(),
            Some(arg) => format!(" {name}({arg})"),
        })
    };
    let (once, repeated) = match twoway {
        true => (TWOWAY_ONCE, TWOWAY_REPEATED),
        false => (COMBINE_ONCE, &TWOWAY_REPEATED[..COMBINE_REPEATED]),
    };
    let first: String = once.iter().filter_map(&mut take).collect();
    // A round of only empty options is the last one, whatever follows.
    let mut rounds = String::new();
    loop {
        let round: String = repeated.iter().filter_map(&mut take).collect();
        if round.is_empty() {
            break;
        }
        rounds += &round;
    }
    let gap = if first.is_empty() || rounds.is_empty() {
        ""
    } else {
        " "
    };
    first + gap + &rounds
}

/// `_get_gropts , graphopts(string) [getallowed(string) grbyable getbyallowed(string)
/// missingallowed totalallowed gettwoway getcombine]`: partition graph options into `s(graphopts)`,
/// `s(twowayopts)` or `s(combineopts)`, the variables and options of `by()`, and requested `s(<opt>)` macros.
fn exec_get_gropts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let mut graphopts_raw = None;
    let mut getallowed = None;
    let mut getbyallowed = None;
    let mut flags = Vec::new();
    for opt in parse_options(opts_raw)? {
        let refused = || opt_err(format!("option {} not allowed", opt.raw_name));
        // Every option is given once at most, and in small letters.
        let is_new = match (opt.raw_name.as_str(), &opt.arg) {
            ("graphopts", Some(arg)) => graphopts_raw.replace(arg.clone()).is_none(),
            ("getallowed", Some(arg)) => getallowed.replace(arg.clone()).is_none(),
            ("getbyallowed", Some(arg)) => getbyallowed.replace(arg.clone()).is_none(),
            (name, None) => {
                let known = [("gettwoway", 9), ("grbyable", 8), ("getcombine", 10)];
                let known = known
                    .iter()
                    .chain(&[("missingallowed", 7), ("totalallowed", 5)]);
                let flag = (known.copied())
                    .find(|(flag, shortest)| name.len() >= *shortest && flag.starts_with(name));
                let (flag, _) = flag.ok_or_else(refused)?;
                let is_new = !flags.contains(&flag);
                flags.push(flag);
                is_new
            }
            _ => false,
        };
        if !is_new {
            return Err(refused());
        }
    }
    let twoway = flags.contains(&"gettwoway");
    let combine = flags.contains(&"getcombine");
    if twoway && combine {
        return Err(opt_err(
            "options gettwoway and getcombine exclude each other",
        ));
    }
    let is_list = |names: &Option<String>| {
        let names = names.as_deref().unwrap_or_default();
        !names.contains(['*', ','])
    };
    if !is_list(&getallowed) || !is_list(&getbyallowed) {
        return Err(opt_err("getallowed() and getbyallowed() need names"));
    }
    let mut parsed = options_as_typed(&graphopts_raw.unwrap_or_default())?;
    let mut extracted = Vec::new();
    let mut allows_by = false;
    for (name, arg) in take_wanted_options(&mut parsed, &getallowed.unwrap_or_default()) {
        // Stata uses `s(by)` for the `by()` that remains.
        if name == "by" {
            allows_by = true;
        } else if !name.contains(|c: char| c.is_ascii_uppercase()) {
            extracted.push((name, arg));
        }
    }
    let by = parsed.iter().find(|opt| opt.raw_name == "by");
    if let Some(arg) = by.filter(|_| allows_by).and_then(|opt| opt.arg.clone()) {
        extracted.push(("by".to_string(), arg));
    }
    extracted.extend(take_by_option(
        session,
        &mut parsed,
        &flags,
        &getbyallowed.unwrap_or_default(),
    )?);
    if twoway || combine {
        let kind = if twoway { "twowayopts" } else { "combineopts" };
        extracted.push((kind.to_string(), take_figure_options(&mut parsed, twoway)));
    }
    let rest: Vec<String> = parsed.iter().map(option_text).collect();
    extracted.push(("graphopts".to_string(), rest.join(" ")));
    let s = session.s_returns_mut();
    s.clear();
    for (name, value) in extracted.iter().filter(|(_, value)| !value.is_empty()) {
        s.set_macro(name, value);
    }
    Ok(())
}

/// `about`: display version/edition banner without altering `r()`.
fn exec_about(session: &mut StataSession) -> Result<(), SessionError> {
    session.write_output_line(&format!(
        "Rustata (Stata 19.5 compatible) born {}",
        super::ado_spine::BORN_DATE
    ));
    Ok(())
}

/// Canonical command unabbreviation table for `unabcmd`.
const CANONICAL_COMMANDS: &[(&str, usize)] = &[
    // Programmer's helpers that ado-files look up by name
    ("_copy_mat_stripes", 17),
    ("_get_eformopts", 14),
    ("_matrix_table", 13),
    ("_ms_display", 11),
    ("_ms_element_info", 16),
    ("_ms_extract_varlist", 19),
    ("_ms_lf_info", 11),
    ("_on_colon_parse", 15),
    ("_prefix_clear", 13),
    ("_prefix_command", 15),
    ("_prefix_expand", 14),
    ("_prefix_explist", 15),
    ("_prefix_legend", 14),
    ("_prefix_note", 12),
    ("_prefix_saving", 14),
    ("_ts", 3),
    // Core language / flow / macros / IO / data
    ("about", 5),
    ("adopath", 7),
    ("append", 6),
    ("args", 4),
    ("assert", 2),
    ("break", 5),
    ("by", 2),
    ("bysort", 3),
    ("capture", 3),
    ("cd", 2),
    ("chdir", 5),
    ("cf", 2),
    ("char", 4),
    ("clear", 5),
    ("clonevar", 8),
    ("cmdlog", 6),
    ("collapse", 8),
    ("compare", 4),
    ("compress", 8),
    ("confirm", 4),
    ("continue", 8),
    ("contract", 8),
    ("copy", 4),
    ("corr2data", 9),
    ("count", 3),
    ("creturn", 4),
    ("cross", 5),
    ("cwf", 3),
    ("decode", 6),
    ("describe", 1),
    ("destring", 8),
    ("dir", 3),
    ("discard", 7),
    ("display", 2),
    ("do", 2),
    ("drawnorm", 8),
    ("drop", 4),
    ("ds", 2),
    ("duplicates", 10),
    ("egen", 4),
    ("encode", 6),
    ("erase", 5),
    ("ereturn", 4),
    ("error", 3),
    ("exit", 4),
    ("expand", 6),
    ("export", 6),
    ("file", 4),
    ("fillin", 6),
    ("findfile", 8),
    ("foreach", 7),
    ("format", 4),
    ("forvalues", 4),
    ("frame", 5),
    ("frames", 6),
    ("generate", 1),
    ("gettoken", 8),
    ("global", 2),
    ("gsort", 5),
    ("if", 2),
    ("import", 6),
    ("include", 7),
    ("infile", 6),
    ("infix", 5),
    ("input", 5),
    ("insheet", 7),
    ("insobs", 6),
    ("inspect", 3),
    ("ipolate", 7),
    ("isid", 4),
    ("joinby", 6),
    ("keep", 4),
    ("label", 2),
    ("labelbook", 9),
    ("levelsof", 8),
    ("list", 1),
    ("local", 3),
    ("log", 3),
    ("lookfor", 7),
    ("ls", 2),
    ("macro", 2),
    ("mark", 4),
    ("markout", 7),
    ("marksample", 10),
    ("mata", 4),
    ("matrix", 3),
    ("memory", 6),
    ("merge", 3),
    ("mkdir", 5),
    ("mkspline", 8),
    ("more", 3),
    ("move", 4),
    ("mvdecode", 8),
    ("mvencode", 8),
    ("noisily", 1),
    ("notes", 4),
    ("numlabel", 8),
    ("order", 5),
    ("aorder", 6),
    ("orthog", 6),
    ("outsheet", 8),
    ("parse", 5),
    ("pctile", 6),
    ("_pctile", 7),
    ("post", 4),
    ("postclose", 9),
    ("postfile", 8),
    ("preserve", 8),
    ("program", 4),
    ("putdocx", 7),
    ("putexcel", 8),
    ("putpdf", 6),
    ("pwd", 3),
    ("pwf", 3),
    ("query", 1),
    ("quietly", 3),
    ("range", 5),
    ("recast", 6),
    ("recode", 6),
    ("rename", 3),
    ("replace", 7),
    ("reshape", 7),
    ("restore", 7),
    ("return", 3),
    ("rm", 2),
    ("rmdir", 5),
    ("run", 2),
    ("sample", 6),
    ("save", 2),
    ("scalar", 3),
    ("separate", 8),
    ("set", 3),
    ("shell", 2),
    ("sleep", 5),
    ("sort", 2),
    ("split", 5),
    ("sreturn", 4),
    ("stack", 5),
    ("syntax", 6),
    ("sysdir", 6),
    ("sysuse", 6),
    ("tempfile", 8),
    ("tempname", 8),
    ("tempvar", 7),
    ("timer", 5),
    ("tokenize", 5),
    ("tostring", 8),
    ("type", 2),
    ("unab", 4),
    ("unabcmd", 7),
    ("unopvarlist", 7),
    ("use", 1),
    ("uselabel", 8),
    ("version", 4),
    ("webuse", 6),
    ("which", 5),
    ("while", 5),
    ("xpose", 5),
    ("xtile", 5),
    // Descriptive / nonparametric / hypothesis tests / panel utilities
    ("alpha", 5),
    ("ameans", 6),
    ("anova", 5),
    ("bitest", 6),
    ("bitesti", 7),
    ("centile", 7),
    ("ci", 2),
    ("cii", 3),
    ("codebook", 8),
    ("correlate", 3),
    ("esize", 5),
    ("esizei", 6),
    ("gmeans", 6),
    ("hmeans", 6),
    ("kwallis", 7),
    ("manova", 6),
    ("mean", 4),
    ("means", 5),
    ("median", 6),
    ("misstable", 9),
    ("loneway", 7),
    ("oneway", 6),
    ("pcorr", 5),
    ("power", 5),
    ("proportion", 4),
    ("prtest", 6),
    ("prtesti", 7),
    ("pwcorr", 6),
    ("pwmean", 6),
    ("ranksum", 7),
    ("ratio", 5),
    ("robvar", 6),
    ("sdtest", 6),
    ("sdtesti", 7),
    ("sfrancia", 8),
    ("signrank", 8),
    ("signtest", 8),
    ("sktest", 6),
    ("spearman", 8),
    ("ktau", 4),
    ("kap", 3),
    ("kappa", 5),
    ("roccomp", 7),
    ("roctab", 6),
    ("summarize", 2),
    ("swilk", 5),
    ("tab1", 4),
    ("tab2", 4),
    ("tabdisp", 4),
    ("tabi", 4),
    ("table", 5),
    ("tabstat", 7),
    ("tabulate", 2),
    ("total", 5),
    ("ttest", 5),
    ("ttesti", 6),
    ("ztest", 5),
    ("ztesti", 6),
    ("cci", 3),
    ("csi", 3),
    ("cc", 2),
    ("cs", 2),
    ("iis", 3),
    ("tis", 3),
    ("tsset", 5),
    ("xtset", 5),
    ("_xt", 3),
    ("_rmdcoll", 8),
    ("_vce_parse", 10),
    ("_diparm", 7),
    ("xtdescribe", 5),
    ("xtsum", 5),
    ("xttab", 5),
    ("xttrans", 7),
    ("xttest0", 7),
    ("dfuller", 7),
    ("pperron", 7),
    ("dfgls", 5),
    ("corrgram", 8),
    ("wntestq", 7),
    // Estimators & prefixes
    ("arch", 4),
    ("areg", 4),
    ("arima", 5),
    ("asclogit", 8),
    ("asmprobit", 9),
    ("betareg", 7),
    ("binreg", 6),
    ("biprobit", 8),
    ("bootstrap", 2),
    ("bsqreg", 6),
    ("canon", 5),
    ("clogit", 6),
    ("cloglog", 7),
    ("cluster", 7),
    ("cnreg", 5),
    ("cnsreg", 6),
    ("didregress", 10),
    ("dprobit", 7),
    ("eivreg", 6),
    ("etregress", 9),
    ("factor", 3),
    ("fit", 3),
    ("fp", 2),
    ("fracreg", 7),
    ("glm", 3),
    ("gmm", 3),
    ("gnbreg", 6),
    ("gsem", 4),
    ("heckman", 7),
    ("heckoprobit", 11),
    ("heckprobit", 10),
    ("intreg", 6),
    ("iqreg", 5),
    ("ivprobit", 8),
    ("ivreg", 5),
    ("ivreg2", 6),
    ("ivreghdfe", 9),
    ("ivregress", 5),
    ("ivtobit", 7),
    ("jackknife", 5),
    ("lasso", 5),
    ("logistic", 8),
    ("logit", 4),
    ("mca", 3),
    ("mds", 3),
    ("meglm", 5),
    ("melogit", 7),
    ("menbreg", 7),
    ("meologit", 8),
    ("meoprobit", 9),
    ("mepoisson", 9),
    ("meprobit", 8),
    ("meta", 4),
    ("metobit", 7),
    ("mi", 2),
    ("mixed", 5),
    ("mlexp", 5),
    ("mlogit", 4),
    ("mprobit", 7),
    ("mvreg", 5),
    ("nbreg", 5),
    ("newey", 5),
    ("nl", 2),
    ("nlsur", 5),
    ("npregress", 9),
    ("ologit", 3),
    ("oprobit", 3),
    ("pca", 3),
    ("permute", 7),
    ("poisson", 5),
    ("ppmlhdfe", 8),
    ("prais", 5),
    ("probit", 4),
    ("qreg", 4),
    ("reg3", 4),
    ("reghdfe", 7),
    ("regress", 3),
    ("rolling", 7),
    ("rologit", 7),
    ("rotate", 3),
    ("rreg", 4),
    ("scobit", 6),
    ("sem", 3),
    ("simulate", 8),
    ("sqreg", 5),
    ("statsby", 7),
    ("stcox", 5),
    ("stdes", 5),
    ("stepwise", 8),
    ("stjoin", 6),
    ("streg", 5),
    ("sts", 3),
    ("stset", 5),
    ("stsplit", 7),
    ("sureg", 5),
    ("svar", 4),
    ("svy", 3),
    ("svyset", 6),
    ("teffects", 8),
    ("tnbreg", 6),
    ("tobit", 5),
    ("tpoisson", 8),
    ("truncreg", 8),
    ("var", 3),
    ("vec", 3),
    ("xi", 2),
    ("xtabond", 7),
    ("xtdidregress", 12),
    ("xtgee", 5),
    ("xtgls", 5),
    ("xtivreg", 7),
    ("xtlogit", 7),
    ("xtmixed", 7),
    ("xtnbreg", 7),
    ("xtpcse", 6),
    ("xtpoisson", 9),
    ("xtprobit", 8),
    ("xtreg", 5),
    ("xtregar", 7),
    ("zinb", 4),
    ("zip", 3),
    // Postestimation & tables
    ("contrast", 8),
    ("estat", 5),
    ("estadd", 6),
    ("estimates", 4),
    ("estout", 6),
    ("estpost", 7),
    ("eststo", 6),
    ("esttab", 6),
    ("hausman", 7),
    ("hettest", 7),
    ("imtest", 6),
    ("lincom", 6),
    ("lrtest", 6),
    ("margins", 7),
    ("marginsplot", 11),
    ("mfx", 3),
    ("nlcom", 5),
    ("outreg", 6),
    ("outreg2", 7),
    ("ovtest", 6),
    ("predict", 4),
    ("predictnl", 9),
    ("pwcompare", 9),
    ("suest", 5),
    ("test", 4),
    ("testnl", 6),
    ("testparm", 8),
    ("vif", 3),
    // Graphics
    ("ac", 2),
    ("area", 4),
    ("avplot", 6),
    ("bar", 3),
    ("binscatter", 10),
    ("coefplot", 8),
    ("connected", 4),
    ("gr_current", 10),
    ("graph", 2),
    ("histogram", 4),
    ("kdensity", 5),
    ("line", 4),
    ("lowess", 6),
    ("lpoly", 5),
    ("pac", 3),
    ("plot", 2),
    ("pnorm", 5),
    ("qnorm", 5),
    ("scatter", 2),
    ("screeplot", 9),
    ("serrbar", 7),
    ("spmap", 5),
    ("tsline", 6),
    ("tsrline", 7),
    ("twoway", 2),
    ("xtline", 6),
    // Community / native companions
    ("boottest", 8),
    ("collect", 7),
    ("csdid", 5),
    ("distinct", 8),
    ("dtable", 6),
    ("etable", 6),
    ("fcollapse", 9),
    ("gcollapse", 9),
    ("gdistinct", 9),
    ("gegen", 5),
    ("glevelsof", 9),
    ("gquantiles", 10),
    ("greshape", 8),
    ("gstats", 6),
    ("gunique", 7),
    ("hashsort", 8),
    ("ineqdeco", 8),
    ("rdrobust", 8),
    ("shp2dta", 7),
    ("spmatrix", 8),
    ("spshape2dta", 11),
    ("unique", 6),
    ("renpfix", 7),
    ("unabbrev", 8),
];

/// Other commands that Stata 19.5 finds by their full names only (black-box: `unabcmd`), most of
/// which Rustata does not run.
const COMMANDS_BY_FULL_NAME: &str = "
acprplot ado arfima asmixlogit asroprobit assertnested bayesgraph bayespredict bayesstats
bayestest bcal bcskew0 blogit bmaregress bmastats boxcox brier bs bstat bstrap ca camat
candisc cate cchart checksum churdle ciwidth cmchoiceset cmclogit cmmixlogit cmmprobit
cmrologit cmroprobit cmsample cmset cmsummarize cmtab cmxtmixlogit cpoisson cprplot cttost
cumsp cumul cusum cvplot datasignature db demandsys dfactor diflogistic difmh discrim
docx2pdf dotplot dsge dsgenl dslogit dspoisson dsregress dstdize dtaverify dydx dyndoc
dyntext eintreg elasticnet eoprobit eprobit eregress eteffects etpoisson exlogistic
expoisson fcast filefilter findit fmm forecast fracgen fracplot fracpoly fracpred fralias
frget frlink frontier frunalias fvexpand fvrevar fvset fvunab gladder glogit grmeanby h2oml
hdidregress heckpoisson help hetoprobit hetprobit hetregress hexdump hotelling hsearch
html2docx icc icd10 icd9 integ ir irf iri irt istdize ivpoisson ivqregress ivsvar java jdbc
jknife kap kappa kapwgt ksm ksmirnov ladder lassogof lassoknots lfit linktest lnskew0 lookup
lpirf lroc lsens lstat ltable lv lvr2plot makespline markdown mcc mcci mdsmat mecloglog
mediate meintreg menl meqrlogit meqrpoisson mestreg mfp mgarch mhodds ml mleval mlmatsum
mlsum mlvecsum mswitch mvtest nestreg news nlogit nptrend odbc pchart pkcollapse pkcross
pkequiv pkexamine pkshape pksumm poisgof poivregress pologit popoisson poregress python
qladder qqplot quantile rchart rcof roccomp rocfit rocreg rocregplot roctab runtest rvfplot
rvpplot sampsi saveold search shewhart slogit snapspan spbalance spcompress spdistance
spgenerate spikeplot spivregress splitsample spregress spset spxtregress sqrtlasso ssc
sspace stbase stci stcoxkm stcrreg stcurve stem stfill stgen stintcox stintphplot stintreg
stir stmc stmgintcox stmh stphplot stphtest stpower stptime strate stteffects sttocc sttoct
stvary sunflower svmat svymean svyratio svytab svytotal sw symmetry symmi symplot tabodds
telasso tetrachoric threshold translate translator treatreg tsappend tsfill tsfilter
tsreport tsrevar tssmooth tsunab ucm unicode unzipfile update varbasic vargranger varlmar
varnorm varsoc varstable varwle vce veclmar vecnorm vecrank vecstable view viewsource vl
vwls wntestb xchart xcorr xmlsave xmluse xpoivregress xpologit xpopoisson xporegress
xtcloglog xtcointtest xtdata xtdes xtdpd xtdpdsys xteregress xtfrontier xthdidregress
xtheckman xthtaylor xtintreg xtmelogit xtmepoisson xtmlogit xtologit xtoprobit xtrc xtstreg
xttobit xtunitroot xtvar ziologit zioprobit zipfile ztnb ztp
";

/// The full name of the command that `word` names or shortens, from the two lists above.
fn listed_command(word: &str) -> Option<&'static str> {
    let mut full_names = CANONICAL_COMMANDS.iter().map(|&(full, _)| full);
    full_names
        .find(|&full| full == word)
        .or_else(|| {
            let mut names = COMMANDS_BY_FULL_NAME.split_ascii_whitespace();
            names.find(|&full| full == word)
        })
        .or_else(|| {
            CANONICAL_COMMANDS
                .iter()
                .find(|&&(full, min_len)| word.len() >= min_len && full.starts_with(word))
                .map(|&(full, _)| full)
        })
}

/// What Rustata knows about a command that is not a program of the user.
pub(crate) struct KnownCommand<'a> {
    /// The full name, or the word as typed when no list has it.
    pub name: &'a str,
    /// Rustata runs it with its own code.
    pub runs: bool,
    /// It comes from a package and not with Stata.
    pub community: bool,
}

/// Looks `word` up in the lists that the dispatcher and `unabcmd` go by.
pub(crate) fn known_command<'a>(session: &StataSession, word: &'a str) -> Option<KnownCommand<'a>> {
    let listed = match word {
        "exp" | "expo" | "expor" => Some("export"),
        "imp" | "impo" | "impor" => Some("import"),
        _ => listed_command(word),
    };
    let name = listed.unwrap_or(word);
    let runs = super::full_command(session, word).is_some()
        || [word, name].iter().any(|&word| {
            super::ado_loader::runs_natively(word)
                || word != "." && super::classify_prefix_word(word).is_some()
                || crate::commands::data_glue::windows::opens_window(word)
                || crate::commands::help::handles(word)
                || word == "webuse"
        });
    // `area` and `bar` are listed as plots of `twoway`, not as commands.
    let known = runs || listed.is_some() || super::is_builtin_command(word);
    if !known || matches!(name, "area" | "bar") {
        return None;
    }
    Some(KnownCommand {
        name,
        // The dispatcher knows these two only to say that they are missing.
        runs: runs && !matches!(name, "adoupdate" | "gquantiles"),
        // Four more on the lists above are from packages.
        community: super::is_native_community_command(name)
            || matches!(name, "boottest" | "csdid" | "fcollapse" | "hashsort"),
    })
}

fn resolve_command_name(session: &StataSession, raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(char::is_whitespace) {
        return None;
    }
    // Program names are case-sensitive. A subprogram of the running `.ado` file is not found
    // (black-box Stata 19.5: `unabcmd` and `_prefix_command` give r(111)).
    if session
        .program(trimmed)
        .is_some_and(|program| program.name == trimmed)
    {
        return Some(trimmed.to_string());
    }
    if let Some(full) = listed_command(trimmed) {
        return Some(full.to_string());
    }
    if crate::runtime::ado_loader::has_ado_on_path(session, trimmed) {
        return Some(trimmed.to_string());
    }
    None
}

/// `unabcmd cmdname`: unabbreviate a command name into `r(cmd)`.
fn exec_unabcmd(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let name = rest.trim();
    if !is_valid_stata_name(name) {
        return Err(SessionError::runtime(198, "command name required"));
    }
    let Some(resolved) = resolve_command_name(session, name) else {
        return Err(SessionError::runtime(
            111,
            format!("command {name} not found as either built-in or ado-file"),
        ));
    };
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro("cmd", resolved);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _prefix_* / _get_eformopts: helpers of commands that run another command over and over
// ---------------------------------------------------------------------------------------------

/// The first `:` of `text` outside quotes, parentheses and brackets.
fn top_level_colon(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b':' if paren_depth == 0 && bracket_depth == 0 => return Some(i),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// `text` with single blanks between its words. A word that starts with a quote ends at the
/// closing quote, so blanks inside it stay. An open quote can be closed at the end.
fn retokenize(text: &str, close: bool) -> String {
    let bytes = text.as_bytes();
    let mut words: Vec<&str> = Vec::new();
    let mut open_quote = "";
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = super::ado_loader::closed_string_end(bytes, i).unwrap_or_else(|| {
                open_quote = if close { "\"" } else { "" };
                bytes.len()
            });
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        }
        words.push(&text[start..i]);
    }
    words.join(" ") + open_quote
}

/// The value `syntax` stored for `name` (see [`bind_command_line`]).
pub(crate) fn bound<'a>(locals: &'a [(String, String)], name: &str) -> &'a str {
    locals
        .iter()
        .rev()
        .find(|(n, _)| n == name)
        .map_or("", |(_, v)| v.as_str())
}

/// How an option that exponentiates coefficients is typed, posted and labeled.
struct EformLabel {
    typed: &'static str,
    opt: &'static str,
    title: &'static str,
    cons_title: &'static str,
    cons_note: &'static str,
    cons_title2: &'static str,
}

const fn eform_label(
    typed: &'static str,
    opt: &'static str,
    title: &'static str,
    cons: [&'static str; 3],
) -> EformLabel {
    EformLabel {
        typed,
        opt,
        title,
        cons_title: cons[0],
        cons_note: cons[1],
        cons_title2: cons[2],
    }
}

const RISK_LABELS: [&str; 3] = ["Rel. risk", "relative-risk ratios", "relative risk"];

const EFORM_LABELS: &[EformLabel] = &[
    eform_label("or", "or", "Odds ratio", ["Odds", "odds ratios", ""]),
    eform_label("hr", "hr", "Haz. ratio", ["Hazard", "hazard ratios", ""]),
    eform_label("shr", "shr", "SHR", ["Subhazard", "subhazard ratios", ""]),
    eform_label(
        "irr",
        "irr",
        "IRR",
        ["Inc. rate", "incidence-rate ratios", "incidence rate"],
    ),
    eform_label("rrr", "rrr", "RRR", RISK_LABELS),
    eform_label("rr", "rrr", "RRR", RISK_LABELS),
    eform_label("tr", "tr", "Time ratio", ["Time", "time ratios", ""]),
    eform_label(
        "tratio",
        "tratio",
        "Time ratio",
        ["Time", "time ratios", ""],
    ),
    eform_label("nohr", "nohr", "", ["", "", ""]),
    eform_label("noshr", "noshr", "", ["", "", ""]),
];

/// `binreg` labels its options its own way; `rd` reports differences, not ratios. The options
/// without a title are never allowed.
const BINREG_LABELS: &[EformLabel] = &[
    eform_label("or", "or", "Odds ratio", ["", "", ""]),
    eform_label("hr", "hr", "HR", ["", "", ""]),
    eform_label("rr", "rr", "Risk ratio", ["", "", ""]),
    eform_label("rd", "rd", "Risk diff.", ["", "", ""]),
    eform_label("nohr", "nohr", "", ["", "", ""]),
    eform_label("shr", "shr", "", ["", "", ""]),
    eform_label("noshr", "noshr", "", ["", "", ""]),
    eform_label("irr", "irr", "", ["", "", ""]),
    eform_label("rrr", "rrr", "", ["", "", ""]),
    eform_label("tr", "tr", "", ["", "", ""]),
];

/// An `eform`-type option.
#[derive(Clone, Default)]
struct EformChoice {
    /// The option as a command line repeats it: `or`, `eform`, `` eform(`"title"') ``.
    option: String,
    /// Column title, empty for `nohr` and `noshr`.
    title: String,
    label: Option<&'static EformLabel>,
}

impl EformChoice {
    /// `eform(title)`.
    fn titled(title: String) -> Self {
        Self {
            option: format!("eform(`\"{title}\"')"),
            title,
            label: None,
        }
    }

    /// `eform`, an option of `labels`, or any other name, which is its own title in capitals.
    fn named(option: &str, labels: &'static [EformLabel]) -> Self {
        let label = labels.iter().find(|l| l.opt == option);
        Self {
            option: option.to_string(),
            title: match label {
                Some(label) => label.title.to_string(),
                None if option == "eform" => "exp(b)".to_string(),
                None => option.to_uppercase(),
            },
            label,
        }
    }

    /// The option that makes a coefficient table show this choice. `rd` is a title only for
    /// `binreg`, which alone has a label for it.
    fn display_option(&self) -> String {
        let title = &self.title;
        match self.label {
            _ if title.is_empty() => String::new(),
            Some(label) if label.opt == "rd" => format!("coeftitle(`\"{title}\"')"),
            _ => format!("eform(`\"{title}\"')"),
        }
    }

    /// Post the choice in `s()`, with the other options of the command line.
    fn post(&self, session: &mut StataSession, rest: &str) {
        let label = |field: fn(&EformLabel) -> &'static str| self.label.map_or("", field);
        let is_titled = self.option.contains('(');
        post_s_macros(
            session,
            &[
                ("options", rest),
                ("opt", if is_titled { "" } else { &self.option }),
                ("str", &self.title),
                ("eform", &self.display_option()),
                ("eform_cons_ti", label(|l| l.cons_title)),
                ("eform_cons_note", label(|l| l.cons_note)),
                ("eform_cons_ti2", label(|l| l.cons_title2)),
            ],
        );
    }
}

/// r(198): two `eform`-type options, or one of them and `coef`.
fn two_display_options() -> SessionError {
    SessionError::runtime(198, "only one display option is allowed")
}

/// Separate the `eform`-type options of `text` from the others, which keep their order.
///
/// Black-box StataNow/SE 19.5: a repeated option stays with the others. So does the negation
/// (`noor`) of an option that is there too, and a repeated one; a single one disappears.
fn split_eform_options(
    text: &str,
    labels: &'static [EformLabel],
) -> Result<(Vec<EformChoice>, Vec<String>), SessionError> {
    // What a token stands for: an option by its unabbreviated name, or its negation.
    let read = |tok: &OptionToken| -> Option<(&'static str, bool)> {
        if opt_abbrev(&tok.name, "eform", 2) {
            return Some((
                if tok.arg.is_some() {
                    "eform()"
                } else {
                    "eform"
                },
                true,
            ));
        }
        let find = |name: &str| labels.iter().find(|l| l.typed == name).map(|l| l.opt);
        if tok.arg.is_some() {
            None
        } else if let Some(option) = find(&tok.name) {
            Some((option, true))
        } else {
            let name = tok.name.strip_prefix("no")?;
            let option = if name == "eform" {
                "eform"
            } else {
                find(name)?
            };
            Some((option, false))
        }
    };
    let toks = scan_syntax_options(text)?;
    let given: Vec<_> = toks.iter().filter_map(&read).collect();
    let mut seen: Vec<(&str, bool)> = Vec::new();
    let (mut choices, mut rest) = (Vec::new(), Vec::new());
    for tok in toks {
        let Some((option, positive)) = read(&tok) else {
            rest.push(tok.raw);
            continue;
        };
        let title = tok.arg.as_deref().map(requote_string_option);
        if title.as_deref() == Some("") {
            continue;
        }
        let repeated = seen.contains(&(option, positive));
        seen.push((option, positive));
        if positive && !repeated {
            choices.push(match title {
                Some(title) => EformChoice::titled(title),
                None => EformChoice::named(option, labels),
            });
        } else if (repeated || given.contains(&(option, true))) && !option.starts_with("no") {
            rest.push(tok.raw);
        }
    }
    Ok((choices, rest))
}

/// `choices` for `binreg`: `nohr` only keeps `hr` out, and the options without a title are r(198).
fn binreg_choices(mut choices: Vec<EformChoice>) -> Result<Vec<EformChoice>, SessionError> {
    if !choices.iter().any(|c| c.option == "hr") {
        choices.retain(|c| c.option != "nohr");
    }
    match choices.iter().find(|c| c.title.is_empty()) {
        Some(choice) => Err(SessionError::runtime(
            198,
            format!("option {} not allowed", choice.option),
        )),
        None => Ok(choices),
    }
}

/// The one option of `choices` when `allowed` has it. The negation of an allowed option (`nohr`
/// for `hr`, and the reverse) is none; for any other one the result is its choice.
fn allowed_choice(
    mut choices: Vec<EformChoice>,
    allowed: impl Fn(&str) -> bool,
) -> Result<EformChoice, EformChoice> {
    let Some(choice) = choices.pop() else {
        return Ok(EformChoice::default());
    };
    let option = choice.option.as_str();
    if option.starts_with("eform") || allowed(option) {
        return Ok(choice);
    }
    let opposite = option
        .strip_prefix("no")
        .map_or_else(|| format!("no{option}"), str::to_string);
    if allowed(&opposite) {
        Ok(EformChoice::default())
    } else {
        Err(choice)
    }
}

/// `_get_eformopts [, eformopts(options) allowed(names) soptions]`: post the `eform`-type option
/// of `eformopts()` in `s()`. `allowed(__all__)` allows every one of them; `soptions` posts the
/// other options in `s(options)` instead of refusing them.
///
/// Black-box StataNow/SE 19.5 declares the names of `allowed()` as `syntax` does, one after the
/// other: `allowed(or or)` never finds an `or`, and `allowed(hr nohr)` finds `nohr` only when
/// `hr` is typed as well. With `soptions` a `nohr` or `noshr` in `allowed()` is always found.
fn exec_get_eformopts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(
        session,
        "[, eformopts(string asis) allowed(string) soptions]",
        rest,
    )?;
    let allowed = bound(&args, "allowed");
    let keeps_others = !bound(&args, "soptions").is_empty();
    let typed = bound(&args, "eformopts");
    let (mut choices, mut others) = (Vec::new(), Vec::new());
    if keeps_others || allowed == "__all__" {
        (choices, others) = split_eform_options(typed, EFORM_LABELS)?;
    }
    if !keeps_others && let Some(option) = others.first() {
        return Err(SessionError::runtime(
            198,
            format!("option {option} not allowed"),
        ));
    }
    if allowed != "__all__" {
        let found: Vec<&str> = choices.iter().map(|c| c.option.as_str()).collect();
        let line = if keeps_others {
            found.join(" ")
        } else {
            typed.to_string()
        };
        let locals = bind_command_line(
            session,
            &format!("[, EForm EForm1(string) {allowed}]"),
            &format!(", {line}"),
        )?;
        let mut names: Vec<String> = Vec::new();
        for name in allowed.split_whitespace().map(str::to_lowercase) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let mut chosen: Vec<EformChoice> = ["nohr", "noshr"]
            .into_iter()
            .filter(|name| found.contains(name) && names.iter().any(|n| n == name))
            .map(|name| EformChoice::named(name, EFORM_LABELS))
            .collect();
        if !bound(&locals, "eform1").is_empty() {
            chosen.push(EformChoice::titled(bound(&locals, "eform1").to_string()));
        }
        for name in std::iter::once("eform").chain(names.iter().map(String::as_str)) {
            let option = bound(&locals, name);
            if !option.is_empty() {
                chosen.push(EformChoice::named(option, EFORM_LABELS));
            }
        }
        choices = chosen;
    }
    if choices.len() > 1 {
        return Err(two_display_options());
    }
    choices
        .pop()
        .unwrap_or_default()
        .post(session, &others.join(" "));
    Ok(())
}

/// Replace `s()` by the nonempty macros of `values`.
fn post_s_macros(session: &mut StataSession, values: &[(&str, &str)]) {
    let s = session.s_returns_mut();
    s.clear();
    for (name, value) in values.iter().filter(|(_, value)| !value.is_empty()) {
        s.set_macro(*name, *value);
    }
}

/// Whether the official command `cmd` declares the `eform`-type option `opt` among its program
/// properties (black-box `: properties <cmd>`, StataNow/SE 19.5).
fn has_eform_property(cmd: &str, opt: &str) -> bool {
    if cmd == "svy" {
        return true;
    }
    match opt {
        "or" => matches!(
            cmd,
            "logit"
                | "logistic"
                | "ologit"
                | "clogit"
                | "binreg"
                | "ivregress"
                | "xtlogit"
                | "xtologit"
                | "melogit"
                | "meologit"
                | "meglm"
                | "metobit"
                | "meintreg"
                | "xtmelogit"
                | "fracreg"
                | "ziologit"
                | "irt"
                | "blogit"
                | "glogit"
                | "lincom"
        ),
        "irr" => matches!(
            cmd,
            "poisson"
                | "nbreg"
                | "gnbreg"
                | "zip"
                | "zinb"
                | "tpoisson"
                | "tnbreg"
                | "ztp"
                | "ztnb"
                | "cpoisson"
                | "heckpoisson"
                | "ivpoisson"
                | "xtpoisson"
                | "xtnbreg"
                | "mepoisson"
                | "menbreg"
                | "meglm"
                | "xtmepoisson"
                | "irt"
                | "lincom"
        ),
        "rrr" => matches!(cmd, "mlogit" | "lincom"),
        "hr" => matches!(
            cmd,
            "stcox" | "streg" | "mestreg" | "stcrreg" | "stintreg" | "stintcox" | "lincom"
        ),
        "nohr" => matches!(
            cmd,
            "stcox" | "streg" | "mestreg" | "stcrreg" | "stintreg" | "stintcox"
        ),
        "shr" => matches!(cmd, "stcrreg" | "lincom"),
        "noshr" => cmd == "stcrreg",
        "tr" => matches!(cmd, "streg" | "mestreg"),
        "tratio" => matches!(cmd, "streg" | "mestreg" | "stintreg"),
        _ => false,
    }
}

/// What stands behind a prefix command: the command itself, and the last `version #:` before it.
struct PeeledCommand<'a> {
    command: &'a str,
    /// The text between `version` and `:`, and the text behind it.
    version: Option<(&'a str, &'a str)>,
}

/// Drop leading `quietly`, `noisily`, `capture` (each with or without `:`) and `version #:` from
/// a command line. `Err`: r(198), where `version` is already the refused one.
fn peel_command_prefixes(text: &str) -> Result<PeeledCommand<'_>, PeeledCommand<'_>> {
    let mut peeled = PeeledCommand {
        command: text.trim_start(),
        version: None,
    };
    loop {
        let end = peeled
            .command
            .find(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(peeled.command.len());
        let (word, after) = peeled.command.split_at(end);
        let after = after.trim_start();
        if opt_abbrev(word, "quietly", 3)
            || opt_abbrev(word, "noisily", 1)
            || opt_abbrev(word, "capture", 3)
        {
            peeled.command = after.strip_prefix(':').unwrap_or(after).trim_start();
        } else if opt_abbrev(word, "version", 4) {
            let Some(colon) = top_level_colon(after) else {
                return Err(peeled);
            };
            let (version, after) = (&after[..colon], &after[colon + 1..]);
            peeled.version = Some((version, after));
            if !is_stata_version(version) {
                return Err(peeled);
            }
            peeled.command = after.trim_start();
        } else {
            return Ok(peeled);
        }
    }
}

/// Whether `text` is a version that `version #:` takes, from 1 to 19.5 with at most two decimals
/// and any options. Black-box Stata 19.5: `01`, `+1.5` and `9.` are versions, but a third character
/// before the point (`012`, `+10.0`) and the point of `12.` are r(198).
fn is_stata_version(text: &str) -> bool {
    let number = text.split_once(',').map_or(text, |(number, _)| number);
    let number = number.trim();
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let (whole, decimals) = number.split_once('.').unwrap_or((number, "0"));
    let longest = if decimals.is_empty() { 1 } else { 2 };
    digits(whole.strip_prefix('+').unwrap_or(whole))
        && whole.len() <= longest
        && (decimals.is_empty() || digits(decimals))
        && decimals.len() <= 2
        && number
            .parse()
            .is_ok_and(|version: f64| (1.0..=19.5).contains(&version))
}

/// Split `text` at every top-level `||`.
fn split_level_bars(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut parts = Vec::new();
    let (mut start, mut depth, mut i) = (0usize, 0usize, 0usize);
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = quoted_end(bytes, i);
            continue;
        }
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b'|' if depth == 0 && bytes.get(i + 1) == Some(&b'|') => {
                parts.push(&text[start..i]);
                i += 2;
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&text[start..]);
    parts
}

/// The equations of `(y1 x) (y2 x) y3 x`: the parenthesized ones (`true`), and all the text behind
/// them, which is one equation (`false`; black-box Stata 19.5: also `y3 (x)` and `f(x) (y4 x)`).
/// `None` unless the text starts with a group and has more after it. Its brackets match.
fn equation_groups(text: &str) -> Option<Vec<(bool, &str)>> {
    let mut groups = Vec::new();
    let mut rest = text.trim();
    while rest.starts_with('(') {
        let end = bracketed_end(rest.as_bytes(), 0).ok()?;
        groups.push((true, rest[1..end - 1].trim()));
        rest = rest[end..].trim_start();
    }
    if !rest.is_empty() && !groups.is_empty() {
        groups.push((false, rest));
    }
    groups.retain(|(_, piece)| !piece.is_empty());
    (groups.len() > 1).then_some(groups)
}

/// `if`, `in` and the weight of a command.
#[derive(Clone, Default)]
struct CommandQualifiers {
    if_text: String,
    in_text: String,
    weight: String,
    exp: String,
}

impl CommandQualifiers {
    fn from_locals(locals: &[(String, String)]) -> Self {
        let text = |name| bound(locals, name).trim_end().to_string();
        Self {
            if_text: text("if"),
            in_text: text("in"),
            weight: text("weight"),
            // The blank of `[fw=x ]` stays, and makes it another weight than `[fw=x]` (black-box
            // Stata 19.5).
            exp: bound(locals, "exp").to_string(),
        }
    }

    fn is_empty(&self) -> bool {
        self.if_text.is_empty() && self.in_text.is_empty() && self.weight.is_empty()
    }

    /// Add the qualifiers of `other`, another part of the command. Each may be given once; twice is
    /// r(198).
    fn merge(&mut self, other: Self) -> Result<(), SessionError> {
        if !other.weight.is_empty() {
            if !self.weight.is_empty() {
                return Err(SessionError::runtime(198, "weights given twice"));
            }
            self.weight = other.weight;
            self.exp = other.exp;
        }
        for (slot, value, what) in [
            (&mut self.if_text, other.if_text, "if"),
            (&mut self.in_text, other.in_text, "in"),
        ] {
            if !value.is_empty() {
                if !slot.is_empty() {
                    return Err(SessionError::runtime(198, format!("{what} given twice")));
                }
                *slot = value;
            }
        }
        Ok(())
    }

    /// `[type= exp]`, or nothing without a weight.
    fn weight_clause(&self) -> String {
        if self.weight.is_empty() {
            String::new()
        } else {
            format!("[{}{}]", self.weight, self.exp)
        }
    }
}

const QUALIFIER_SYNTAX: &str = "[if] [in] [fweight aweight pweight iweight]";

/// The level of `option`, a `level()` as typed, as `syntax`'s `cilevel` stores it. Nothing for an
/// empty `level()` and, black-box StataNow/SE 19.5, for the level that applies without the option.
fn confidence_level(session: &StataSession, option: &str) -> Result<String, SessionError> {
    if option.is_empty() {
        return Ok(String::new());
    }
    let level = bind_command_line(session, "[, level(cilevel)]", &format!(", {option}"))?;
    let current = bind_command_line(session, "[, level(cilevel)]", "")?;
    let (level, current) = (bound(&level, "level"), bound(&current, "level"));
    Ok(if level == current { "" } else { level }.to_string())
}

/// The value given to the prefix or to the command; r(198) when they differ.
fn same_or_either(prefix: String, command: String, what: &str) -> Result<String, SessionError> {
    if prefix.is_empty() || prefix == command {
        Ok(command)
    } else if command.is_empty() {
        Ok(prefix)
    } else {
        Err(SessionError::runtime(
            198,
            format!("{what} of the prefix and of the command differ"),
        ))
    }
}

/// Options that shape the output of a command, with their shortest abbreviations.
const DISPLAY_FLAGS: [(&str, usize); 4] = [
    ("nolegend", 3),
    ("noheader", 3),
    ("notable", 3),
    ("nodots", 6),
];

/// r(198) for a quote between options, for parentheses that do not match and for a `[` that stays
/// open. A `]` without a `[` is refused in the options of multilevel commands only (black-box
/// Stata 19.5).
fn refuse_unmatched(options: &str, multilevel: bool) -> Result<(), SessionError> {
    let refused = |text: &str| Err(SessionError::runtime(198, format!("{text} invalid option")));
    let tokens = scan_syntax_options(options)?;
    let is_quote = |tok: &&OptionToken| tok.arg.is_none() && tok.name.starts_with('"');
    if let Some(tok) = tokens.iter().find(is_quote) {
        return refused(&tok.raw);
    }
    let bytes = options.as_bytes();
    let mut open = OpenBrackets::default();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = quoted_end(bytes, i);
            continue;
        }
        if !open.read(bytes[i]) && (bytes[i] == b')' || multilevel) {
            return refused(options);
        }
        i += 1;
    }
    if open.is_empty() {
        Ok(())
    } else {
        refused(options)
    }
}

/// Take the options that apply to the whole command wherever they are typed out of `options`,
/// the ones of an equation or a level, and add them to `common`.
fn take_common_options(
    options: &str,
    common: &mut Vec<String>,
    is_eform: impl Fn(&OptionToken) -> bool,
) -> Result<String, SessionError> {
    let mut rest = Vec::new();
    for tok in scan_syntax_options(options)? {
        let is_common = match (&tok.arg, tok.name.as_str()) {
            (Some(_), name) => name == "vce" || opt_abbrev(name, "level", 1),
            (None, name) => {
                name == "coef"
                    || DISPLAY_FLAGS
                        .iter()
                        .any(|&(f, min)| opt_abbrev(name, f, min))
            }
        };
        if is_common || is_eform(&tok) {
            common.push(tok.raw);
        } else {
            rest.push(tok.raw);
        }
    }
    Ok(rest.join(" "))
}

/// The command of `_prefix_command`, taken apart.
struct PrefixedCommand<'a> {
    /// Text before the options, the qualifiers and the `||` of levels, as typed.
    typed_main: String,
    /// The same without the common options inside `(...)`.
    main: String,
    qualifiers: CommandQualifiers,
    /// Options that stay behind the first equation, and the levels: `, noconstant || g: x`.
    levels: String,
    /// Whether options may follow `levels` without a comma.
    in_options: bool,
    /// `|| ...` as typed.
    typed_levels: &'a str,
    /// `: ...` as typed.
    after_colon: &'a str,
    level: String,
    vce: String,
    /// `noheader`, `notable`, ... unabbreviated.
    display: [&'static str; 4],
    has_coef: bool,
    eform: Vec<EformChoice>,
    options: Vec<String>,
}

impl<'a> PrefixedCommand<'a> {
    fn parse(
        session: &StataSession,
        name: &str,
        args: &'a str,
        labels: &'static [EformLabel],
        allowed: impl Fn(&str) -> bool,
    ) -> Result<Self, SessionError> {
        let is_eform = |tok: &OptionToken| {
            tok.arg.is_none() && labels.iter().any(|l| l.typed == tok.name && allowed(l.opt))
        };
        let mut common = Vec::new();
        let mut qualifiers = CommandQualifiers::default();
        let (mut levels, mut in_options) = (String::new(), false);
        let (mut typed_levels, mut after_colon) = ("", "");
        let segments = split_level_bars(args);
        let (line, first) = if let [first, others @ ..] = segments.as_slice()
            && !others.is_empty()
        {
            typed_levels = args[first.len()..].trim();
            for (i, segment) in segments.iter().enumerate() {
                let (main, options) = split_options(segment);
                refuse_unmatched(options, true)?;
                check_brackets(options).map_err(|_| opt_err("unmatched parentheses or quotes"))?;
                let rest = take_common_options(options, &mut common, is_eform)?;
                if i > 0 {
                    let level = bind_command_line(
                        session,
                        &format!("[anything(equalok)] {QUALIFIER_SYNTAX}"),
                        main,
                    )?;
                    qualifiers.merge(CommandQualifiers::from_locals(&level))?;
                    let main = bound(&level, "anything");
                    if main.is_empty() && rest.is_empty() {
                        continue;
                    }
                    levels.push_str(&format!(" || {main}"));
                }
                in_options = !rest.is_empty();
                if in_options {
                    levels.push_str(&format!(", {rest}"));
                }
            }
            (split_options(first).0.to_string(), Some(first.trim()))
        } else {
            let end = top_level_colon(args).unwrap_or(args.len());
            after_colon = &args[end..];
            (args[..end].to_string(), None)
        };
        let parts = bind_command_line(
            session,
            &format!("[anything(equalok)] {QUALIFIER_SYNTAX} [using] [, *]"),
            &line,
        )?;
        qualifiers.merge(CommandQualifiers::from_locals(&parts))?;
        let mut typed_main = bound(&parts, "anything").to_string();
        if let Some(file) = bound(&parts, "using").strip_prefix("using") {
            typed_main.push_str(&format!(
                " using `\"{}\"'",
                strip_enclosing_quotes(file.trim())
            ));
        }
        let mut options = bound(&parts, "options").to_string();
        refuse_unmatched(&options, false)?;
        if check_brackets(&typed_main).is_err() {
            return Err(SessionError::runtime(
                198,
                "unmatched parentheses or quotes",
            ));
        }
        let mut main = typed_main.clone();
        if let Some(groups) = equation_groups(&typed_main) {
            main.clear();
            let last = groups.len() - 1;
            for (i, (parenthesized, piece)) in groups.into_iter().enumerate() {
                let mut piece = piece.to_string();
                let mut own = String::new();
                if parenthesized {
                    let inner = bind_command_line(
                        session,
                        &format!("[anything(equalok)] {QUALIFIER_SYNTAX} [, *]"),
                        &piece,
                    )?;
                    qualifiers.merge(CommandQualifiers::from_locals(&inner))?;
                    piece = bound(&inner, "anything").to_string();
                    own = bound(&inner, "options").to_string();
                } else if i == last {
                    // The options after an equation without parentheses belong to that equation.
                    own = std::mem::take(&mut options);
                }
                let own = take_common_options(&own, &mut common, |_| false)?;
                if !own.is_empty() {
                    piece.push_str(&format!(", {own}"));
                }
                main.push_str(&format!(" ({piece})"));
            }
        }
        common.push(options);

        let global = bind_command_line(
            session,
            "[, Level(passthru) vce(passthru) *]",
            &format!(", {}", common.join(" ")),
        )?;
        let mut options = bound(&global, "options").to_string();
        // `logistic` reports odds ratios unless told otherwise.
        let mut has_coef = false;
        if name == "logistic" {
            let bound_options = bind_command_line(session, "[, coef *]", &format!(", {options}"))?;
            has_coef = !bound(&bound_options, "coef").is_empty();
            options = bound(&bound_options, "options").to_string();
        }
        let (mut eform, mut options) = split_eform_options(&options, labels)?;
        if name == "binreg" {
            eform = binreg_choices(eform)?;
        }
        if eform.len() > 1 {
            return Err(two_display_options());
        }
        let display = DISPLAY_FLAGS.map(|(flag, min)| {
            let given = options.iter().position(|o| opt_abbrev(o, flag, min));
            given.map_or("", |i| {
                options.remove(i);
                flag
            })
        });
        Ok(Self {
            typed_main: first.map_or(typed_main, str::to_string),
            main,
            qualifiers,
            levels,
            in_options,
            typed_levels,
            after_colon,
            level: confidence_level(session, bound(&global, "level"))?,
            vce: bound(&global, "vce").to_string(),
            display,
            has_coef,
            eform,
            options,
        })
    }
}

/// Whether a left quote of `text` stays open: `"'` closes a compound quote and `'` any other
/// (black-box Stata 19.5: `` `"it's `` is open).
fn has_open_quote(text: &str) -> bool {
    let mut open = Vec::new();
    let mut chars = text.chars().peekable();
    let mut before = ' ';
    while let Some(c) = chars.next() {
        match c {
            '`' => open.push(chars.next_if_eq(&'"').is_some()),
            '\'' if open
                .last()
                .is_some_and(|is_compound| !is_compound || before == '"') =>
            {
                open.pop();
            }
            _ => {}
        }
        before = c;
    }
    !open.is_empty()
}

/// `_prefix_command name [if] [in] [weight] [, level(#) eform_option] : command`: take apart the
/// command that a prefix such as `ritest` or `permute` runs, and post it in `s()`.
///
/// Black-box StataNow/SE 19.5:
/// - `quietly`, `noisily` and `capture` before the command are dropped and `version #:` goes to
///   `s(version)`, which otherwise holds the version of the caller;
/// - the command name is unabbreviated; one that is not found is r(111), and `by`, `xi`, `mi`,
///   `bayes` and `collect` are r(199);
/// - `level()` and `eform` leave the options of the command, `noheader`, `notable`, `nolegend` and
///   `nodots` (also in `s(prefix_options)`) come after the others, then `vce()`, then `or`,
///   `irr`, ... The prefix may have `level()` and the `eform` options too, but not two that differ;
/// - qualifiers, `level()`, `vce()`, `coef` and the display options inside the groups of
///   `(y1 x) (y2 x)` and behind the levels of `y x || g:` apply to the whole command;
/// - `s()` after an error is as Stata leaves it.
///
/// Rustata keeps the `||` of multilevel commands as typed, where Stata writes `(y x) (g:)`.
fn exec_prefix_command(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let syntax_error = |msg: &str| SessionError::runtime(198, msg);
    if has_open_quote(rest) {
        return Err(SessionError::runtime(132, "too few quotes"));
    }
    let colon = top_level_colon(rest).ok_or_else(|| syntax_error("colon expected"))?;
    let (before, after) = (rest[..colon].trim_start(), &rest[colon + 1..]);
    let post_split = |session: &mut StataSession, (before, after): (&str, &str)| {
        for (name, text) in [("before", before), ("after", after)] {
            if !text.is_empty() {
                session.s_returns_mut().set_macro(name, text);
            }
        }
    };
    // Black-box Stata 19.5 reads the part before the colon first, and its level before its names.
    let bound_prefix = bind_command_line(
        session,
        &format!("anything {QUALIFIER_SYNTAX} [, Level(passthru) coef checkvce *]"),
        before,
    );
    let bound_prefix = bound_prefix.and_then(|prefix| {
        let level = confidence_level(session, bound(&prefix, "level"))?;
        let mut names = bound(&prefix, "anything").split_whitespace();
        match names.find(|name| !is_expression_name(name)) {
            Some(name) => Err(SessionError::runtime(7, format!("{name} invalid name"))),
            None => Ok((prefix, level)),
        }
    });
    let (prefix, prefix_level) =
        bound_prefix.inspect_err(|_| post_split(session, (before, after)))?;
    let peeled = peel_command_prefixes(after);
    // The last text that was split at a colon.
    let (Ok(split) | Err(split)) = &peeled;
    let split = match split.version {
        Some((version, after)) => (version.trim_start(), after),
        None => (before, after),
    };
    let PeeledCommand { command, version } = peeled.map_err(|refused| {
        if refused.version.is_some() {
            post_split(session, split);
        }
        syntax_error("invalid version")
    })?;
    let name_end = if command.starts_with('"') || command.starts_with("`\"") {
        quoted_end(command.as_bytes(), 0)
    } else {
        command
            .find(|c: char| c.is_whitespace() || matches!(c, ',' | ':'))
            .unwrap_or(command.len())
    };
    let (typed_name, args) = command.split_at(name_end);
    let typed_name = strip_enclosing_quotes(typed_name);
    let resolved = resolve_command_name(session, typed_name);
    let name = resolved.clone().unwrap_or_else(|| typed_name.to_string());
    let binreg = name == "binreg";
    let labels = if binreg { BINREG_LABELS } else { EFORM_LABELS };
    // Rustata does not record `properties()`, so a user program gets the benefit of the doubt.
    let user_program = super::ado_loader::runs_as_program(session, &name);
    let allowed = |opt: &str| {
        user_program
            || has_eform_property(&name, opt)
            || (binreg && matches!(opt, "hr" | "rr" | "rd"))
    };
    let not_after_prefix = matches!(
        name.as_str(),
        "by" | "bysort" | "xi" | "mi" | "bayes" | "collect"
    );
    if not_after_prefix {
        if name == "xi" {
            session.s_returns_mut().clear();
        } else {
            post_split(session, split);
        }
        let message = format!("{name} is not supported after a prefix command");
        return Err(SessionError::runtime(199, message));
    }
    if typed_name == "if" {
        return Err(SessionError::runtime(101, "if not allowed"));
    }
    if resolved.is_none() {
        post_split(session, split);
        // `, foo` has a command without a name.
        if typed_name.is_empty() && !command.starts_with(',') {
            return Err(syntax_error("command required"));
        }
        let message = format!("command {typed_name} not found as either built-in or ado-file");
        return Err(SessionError::runtime(111, message));
    }
    let own = PrefixedCommand::parse(session, &name, args, labels, allowed);
    if own.is_err() && split_level_bars(args).len() > 1 {
        post_split(session, split);
    }
    let own = own?;

    // One option that exponentiates coefficients on either side, or `coef`.
    let own_options = own.options.join(" ");
    let choices =
        split_eform_options(bound(&prefix, "options"), labels).and_then(|(choices, others)| {
            if binreg {
                // What it does not know is ignored.
                return binreg_choices(choices);
            }
            match others.first() {
                Some(option) => Err(syntax_error(&format!("option {option} not allowed"))),
                None => Ok(choices),
            }
        });
    let choices = choices
        .and_then(|choices| {
            if choices.len() > 1 {
                Err(two_display_options())
            } else {
                Ok(choices)
            }
        })
        .inspect_err(|_| {
            let own = own.eform.last().cloned().unwrap_or_default();
            own.post(session, &own_options);
        })?;
    let mut accept = |choices: Vec<EformChoice>, options: &str| {
        allowed_choice(choices, allowed).map_err(|choice| {
            choice.post(session, options);
            syntax_error(&format!("option {} not allowed", choice.option))
        })
    };
    let eform = accept(own.eform, &own_options)?;
    let prefix_eform = accept(choices, "")?.option;
    let eform_display = eform.display_option();
    let has_coef = own.has_coef || !bound(&prefix, "coef").is_empty();
    let typed_eform = if eform.option.is_empty() {
        &prefix_eform
    } else {
        &eform.option
    };
    let efopt = if has_coef { "coef" } else { typed_eform };
    let typed_version = version.map(|(text, _)| format!("version {}:", text.trim_start()));
    let (level, one_level) = match same_or_either(prefix_level.clone(), own.level.clone(), "levels")
    {
        Ok(level) => (level, Ok(())),
        Err(error) => (String::new(), Err(error)),
    };
    // What is known when the two parts turn out not to go together.
    let post_found = |session: &mut StataSession, q: &CommandQualifiers, efopt: &str| {
        let found = [
            ("version", typed_version.as_deref().unwrap_or_default()),
            ("cmdname", name.as_str()),
            ("anything", &own.main),
            ("anything0", &own.typed_main),
            ("eform", &eform_display),
            ("efopt", efopt),
            ("level", &level),
            ("if", &q.if_text),
            ("in", &q.in_text),
            ("wtype", &q.weight),
            ("wexp", &q.exp),
            ("wgt", &q.weight_clause()),
        ];
        post_s_macros(session, &found);
    };
    let mut qualifiers = own.qualifiers.clone();
    one_level.inspect_err(|_| post_found(session, &qualifiers, &eform.option))?;
    // The prefix may repeat the weight of the command.
    let mut of_prefix = CommandQualifiers::from_locals(&prefix);
    if (&of_prefix.weight, &of_prefix.exp) == (&qualifiers.weight, &qualifiers.exp) {
        of_prefix.weight.clear();
    }
    let merged = qualifiers.merge(of_prefix);
    merged.inspect_err(|_| post_found(session, &qualifiers, &eform.option))?;
    // `coef` and the `eform(title)` of the command go together, and `logistic` needs `coef` with
    // it, as its own display option is `or`.
    let conflict =
        !prefix_eform.is_empty() && !eform.option.is_empty() && prefix_eform != eform.option
            || has_coef
                && !typed_eform.is_empty()
                && (eform.label.is_some() || eform.option == "eform" || eform.option.is_empty())
            || name == "logistic" && efopt.starts_with("eform");
    if conflict {
        post_found(session, &qualifiers, typed_eform);
        return Err(two_display_options());
    }
    let is_unqualified = own.qualifiers.is_empty();

    let mut words = own.options;
    words.extend(own.display.iter().map(|flag| flag.to_string()));
    // With `checkvce` the caller gets the contents of `vce()` in `s(vce)`.
    let mut vce = own.vce.as_str();
    if bound(&prefix, "checkvce").is_empty() {
        words.push(vce.to_string());
        vce = "";
    }
    let vce = vce
        .strip_prefix("vce(")
        .and_then(|v| v.strip_suffix(')'))
        .unwrap_or_default();
    if !efopt.starts_with("eform") {
        words.push(efopt.to_string());
    }
    let options = retokenize(&words.join(" "), false);

    let replay = own.typed_main.is_empty()
        && own.typed_levels.is_empty()
        && is_unqualified
        && !name.starts_with("st");
    let weight = qualifiers.weight_clause();
    let mut full = format!(
        "{name} {} {weight} {} {}",
        own.main, qualifiers.if_text, qualifiers.in_text
    )
    .trim_end()
    .to_string();
    full.push_str(&own.levels);
    if !options.is_empty() {
        full.push_str(if own.in_options { " " } else { ", " });
        full.push_str(&options);
    }
    full.push_str(own.after_colon);
    let version = typed_version.unwrap_or_else(|| format!("version {}:", session.version_num()));
    post_s_macros(
        session,
        &[
            ("cmdname", &name),
            ("anything", &own.main),
            ("anything0", &own.typed_main),
            ("if", &qualifiers.if_text),
            ("in", &qualifiers.in_text),
            ("wtype", &qualifiers.weight),
            ("wexp", &qualifiers.exp),
            ("wgt", &weight),
            ("options", &options),
            ("prefix_options", own.display.join(" ").trim()),
            ("level", &level),
            ("eform", &eform_display),
            ("efopt", efopt),
            ("vce", vce),
            ("rest", own.after_colon),
            ("rest0", own.typed_levels),
            ("replay", if replay { "replay" } else { "" }),
            ("version", &version),
            ("command", &retokenize(&full, false)),
        ],
    );
    session.r_returns_mut().clear();
    Ok(())
}

/// `_prefix_clear [, e r]`: clear `e()`, `r()` or both.
fn exec_prefix_clear(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(session, "[, e r]", rest)?;
    if !bound(&args, "e").is_empty() {
        session.clear_estimation();
    }
    if !bound(&args, "r").is_empty() {
        session.r_returns_mut().clear();
    }
    Ok(())
}

/// `_prefix_note name [, nodots]`: say that the command runs on the whole sample first.
fn exec_prefix_note(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(session, "name [, nodots]", rest)?;
    let name = bound(&args, "namelist");
    session.write_output_line(&format!("(running {name} on estimation sample)"));
    Ok(())
}

/// `_prefix_saving filename [, double every(#) replace]`: the parts of a `saving()` option. A
/// file that is there already needs `replace`.
fn exec_prefix_saving(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let syntax = "anything(everything) [, DOUBle EVery(integer 0) replace]";
    let args = bind_command_line(session, syntax, rest)?;
    let filename = super::macros::unquote_stata_literal(bound(&args, "anything"));
    let replace = bound(&args, "replace");
    if replace.is_empty() {
        // Black-box Stata 19.5: the first `.dta` goes and one is added, so `a.DTA` is `a.DTA.dta`
        // and `a.dta.gz` is `a.gz.dta`.
        let stem = filename.replacen(".dta", "", 1);
        super::ado_loader::exec_confirm(session, &format!("new file `\"{stem}.dta\"'"))?;
    }
    let every = match bound(&args, "every").parse::<i64>() {
        Ok(0) | Err(_) => String::new(),
        Ok(every) if every < 0 => return Err(opt_err("option every() incorrectly specified")),
        Ok(every) => format!("every({every})"),
    };
    let macros = [
        ("filename", filename),
        ("replace", replace),
        ("double", bound(&args, "double")),
        ("every", &every),
    ];
    // An option that is not given clears its result; `every()` keeps the last one, as all other
    // `s()` results do (black-box Stata 19.5).
    let returns = session.s_returns_mut();
    for (name, value) in macros {
        if !value.is_empty() {
            returns.set_macro(name, value);
        } else if name != "every" {
            returns.macros.remove(name);
        }
    }
    Ok(())
}

/// `_prefix_legend [name] [, rclass noisily verbose]`: list the command and the expressions that
/// a prefix command left in `e()`, or in `r()` with `rclass`.
fn exec_prefix_legend(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(session, "[name] [, rclass noisily verbose]", rest);
    // The width of the label column, for lines that the caller adds. Errors leave it too, but for
    // the one of two names (black-box Stata 19.5).
    if !args.as_ref().is_err_and(|error| error.rc() == 103) {
        session.s_returns_mut().set_macro("col1", "13");
    }
    let args = args?;
    let store = if bound(&args, "rclass").is_empty() {
        session.e_returns()
    } else {
        session.r_returns()
    };
    let names = &store
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(111, "matrix b not found"))?
        .col_stripes;
    let mut lines = Vec::new();
    if let Some(command) = store.get_macro("command") {
        lines.push(format!("{:>13}: {command}", "Command"));
    }
    for (i, (_, name)) in names.iter().enumerate() {
        if let Some(text) = store.get_macro(&format!("exp{}", i + 1)) {
            lines.push(format!("{name:>13}: {text}"));
        }
    }
    for line in lines {
        session.write_output_line(&line);
    }
    Ok(())
}

/// One element of the expression list of a prefix command.
struct ListedExp {
    eq: Option<String>,
    name: Option<String>,
    text: String,
}

/// Expressions and `_b` / `_se` requests of an expression list.
#[derive(Default)]
struct ExpList {
    exps: Vec<ListedExp>,
    /// `_b`, `_se`, or with equations `_b y x`.
    all_coefs: Vec<String>,
}

impl ExpList {
    /// Read `[name=]exp ...` (black-box StataNow/SE 19.5). An expression with operators needs
    /// parentheses (see [`bare_expression_end`]). `(eq: ...)` names the equation of the
    /// expressions inside it. Quotes around an expression only hold it together for the command
    /// line: `m="a b"` is `m=a b`.
    fn read(&mut self, text: &str, eq: Option<&str>) -> Result<(), SessionError> {
        let text = &without_item_quotes(text, eq.is_some())?;
        let invalid_name = |name: &str| SessionError::runtime(7, format!("{name} invalid name"));
        let bytes = text.as_bytes();
        let mut i = 0usize;
        loop {
            while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            if i == bytes.len() {
                return Ok(());
            }
            let mut name = None;
            if let Some(eq_sign) = name_before_equals(text, i) {
                let typed = text[i..eq_sign].trim();
                if !is_expression_name(typed) {
                    return Err(invalid_name(typed));
                }
                name = Some(typed.to_string());
                i = eq_sign + 1;
                while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
                    i += 1;
                }
                if i == bytes.len() {
                    return Err(SessionError::runtime(7, "expression required after ="));
                }
            }
            let end = bare_expression_end(text, i, name.is_some())?;
            let exp = text[i..end].trim_end();
            i = end;
            let inner = exp
                .strip_prefix('(')
                .and_then(|e| e.strip_suffix(')'))
                .map(str::trim);
            let group = inner
                .filter(|_| name.is_none() && eq.is_none())
                .and_then(|t| {
                    let at = top_level_colon(t)?;
                    Some((t[..at].trim(), t[at + 1..].trim()))
                });
            if let Some((group_eq, body)) = group {
                if !is_expression_name(group_eq) || body.is_empty() {
                    return Err(invalid_name(group_eq));
                }
                if self.exps.iter().any(|e| e.eq.as_deref() == Some(group_eq)) {
                    return Err(SessionError::runtime(
                        110,
                        format!("equation {group_eq} already defined"),
                    ));
                }
                self.read(body, Some(group_eq))?;
                continue;
            }
            if let Some(all) = all_coefficients(exp) {
                if eq.is_some() || name.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        format!("{exp} not allowed here"),
                    ));
                }
                let kind = |request: &str| request.split(' ').next().map(str::len);
                let listed = |old: &String| {
                    *old == all
                        || (kind(old) == kind(&all) && (!old.contains(' ') || !all.contains(' ')))
                };
                if self.all_coefs.iter().any(listed) {
                    return Err(SessionError::runtime(110, format!("{exp} already listed")));
                }
                self.all_coefs.push(all);
                continue;
            }
            if let Some(inner) = inner
                && (inner.is_empty() || name_before_equals(inner, 0).is_some())
            {
                return Err(invalid_name(inner));
            }
            self.exps.push(ListedExp {
                eq: eq.map(str::to_string),
                name,
                text: respelled_expression(exp)?,
            });
        }
    }
}

/// The expression `exp` as `s(explist)` has it, without the parentheses around it (black-box Stata
/// 19.5): it is read word by word, where only a string at the start of a word may have blanks.
/// `(x == "a b")` is `x == "a b" `, `("a"=="b")` is `"a" =="b"`, and `strlen("a ")` has a word that
/// starts with a quote and does not end.
fn respelled_expression(exp: &str) -> Result<String, SessionError> {
    if !exp.contains('"') {
        let inner = exp.strip_prefix('(').and_then(|exp| exp.strip_suffix(')'));
        return Ok(inner.unwrap_or(exp).trim().to_string());
    }
    let bytes = exp.as_bytes();
    let mut words = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = match super::ado_loader::closed_string_end(bytes, i) {
                None if exp.ends_with(')') => {
                    return Err(SessionError::runtime(198, format!("{exp} invalid")));
                }
                end => end.unwrap_or(exp.len()),
            };
        } else {
            let blank = exp[i..].find(|c: char| c.is_ascii_whitespace());
            i = blank.map_or(exp.len(), |len| i + len);
        }
        words.push(&exp[start..i]);
    }
    let words = words.join(" ");
    if exp.ends_with(')') && !super::ado_loader::is_balanced(&words) {
        return Err(SessionError::runtime(132, format!("{exp} invalid")));
    }
    let Some(inner) = words
        .strip_prefix('(')
        .and_then(|exp| exp.strip_suffix(')'))
    else {
        return Ok(words);
    };
    let inner = inner.trim_start();
    if !inner.starts_with('"') && !inner.starts_with("`\"") {
        return Ok(inner.to_string());
    }
    let (first, rest) = inner.split_at(quoted_end(inner.as_bytes(), 0));
    Ok(match rest.trim_start() {
        "" => first.to_string(),
        rest => format!("{first} {rest}"),
    })
}

/// `text` without the quotes around its items (those outside parentheses and brackets), and around
/// the items in them. Black-box Stata 19.5: one of blanks is r(7), and so is an empty one in a group
/// or in other quotes (`is_inner`); `"_b"` asks for all coefficients, and `" _b"` is r(198).
fn without_item_quotes(text: &str, is_inner: bool) -> Result<String, SessionError> {
    let bytes = text.as_bytes();
    let mut out = String::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            let end = quoted_end(bytes, i);
            let starts_item = i == start
                || bytes[i - 1].is_ascii_whitespace()
                || matches!(bytes[i - 1], b'=' | b')');
            if depth == 0 && starts_item {
                out.push_str(&text[start..i]);
                let inner = strip_enclosing_quotes(&text[i..end]);
                if inner.trim().is_empty() && (is_inner || !inner.is_empty()) {
                    return Err(SessionError::runtime(7, "expression expected"));
                }
                let mut words = inner.split_whitespace();
                if !matches!(inner, "_b" | "_se") && words.any(|w| all_coefficients(w).is_some()) {
                    return Err(SessionError::runtime(
                        198,
                        format!("{inner} not allowed here"),
                    ));
                }
                match inner.strip_prefix('"') {
                    _ if !inner.contains('"') => out.push_str(inner),
                    Some(open) if !open.contains('"') => out.push_str(open),
                    _ => out.push_str(&without_item_quotes(inner, true)?),
                }
                if out.trim_end().ends_with('=') {
                    // `m="" (1)` does not take the next expression.
                    out.push_str("()");
                }
                if !text[end..].starts_with(char::is_whitespace) {
                    out.push(' ');
                }
                start = end;
            }
            i = end;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    out.push_str(&text[start..]);
    Ok(out)
}

/// `_b`, `_se`, `[eq]_b` and `[eq]_se` ask for every coefficient or standard error, or for those
/// of one equation; the last two are listed as `_b eq` and `_se eq`. Blanks may surround the
/// quotes of `["eq"]_b`, which may even be empty. `[]_b`, `[a][b]_b` and `["a",b]_b` are ordinary
/// expressions.
fn all_coefficients(exp: &str) -> Option<String> {
    let (eq, name) = if exp.starts_with('[') {
        let (eq, name) = exp.split_at(bracketed_end(exp.as_bytes(), 0).ok()?);
        let eq = eq[1..eq.len() - 1].trim_start();
        let eq = if eq.starts_with('"') || eq.starts_with("`\"") {
            let (eq, rest) = eq.split_at(quoted_end(eq.as_bytes(), 0));
            Some(strip_enclosing_quotes(eq).trim_start()).filter(|_| rest.trim().is_empty())
        } else {
            Some(eq).filter(|eq| !eq.is_empty() && !eq.contains('['))
        };
        (Some(eq?), name)
    } else {
        (None, exp)
    };
    let name = name.trim();
    matches!(name, "_b" | "_se").then(|| eq.map_or(name.to_string(), |eq| format!("{name} {eq}")))
}

/// The position of the `=` of `name = exp` when `text[start..]` starts that way.
fn name_before_equals(text: &str, start: usize) -> Option<usize> {
    let name_len = text[start..]
        .find(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_')
        .unwrap_or(text.len() - start);
    let at = start + name_len;
    let blanks = text[at..].len() - text[at..].trim_start().len();
    let bytes = text.as_bytes();
    let eq = at + blanks;
    (name_len > 0 && bytes.get(eq) == Some(&b'=') && bytes.get(eq + 1) != Some(&b'=')).then_some(eq)
}

/// The end of the `(...)` or `[...]` that starts at `open`; quotes hide brackets.
fn bracketed_end(bytes: &[u8], open: usize) -> Result<usize, SessionError> {
    let mut depth = 0usize;
    let mut i = open;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = quoted_end(bytes, i);
            continue;
        }
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    Err(SessionError::runtime(132, "unmatched parenthesis"))
}

/// Whether an expression or an equation of an expression list may have this name. Of the
/// reserved words, `_cons`, `_se` and `str8` are allowed (black-box StataNow/SE 19.5).
fn is_expression_name(name: &str) -> bool {
    let reserved = name == "_uniform"
        || (is_reserved_stata_name(name) && name != "_cons" && !name.starts_with("str"))
        || name == "strL";
    is_valid_stata_name(name) && name.chars().count() <= 32 && !reserved
}

/// The end of the expression that starts at `start`: `(...)`, `name(...)`, or everything up to
/// the next blank or `(`, where `[...]` may hold anything and an operator is r(198). Characters
/// such as `:` and `!` are no operators here. `named` expressions follow a `name=`.
fn bare_expression_end(text: &str, start: usize, named: bool) -> Result<usize, SessionError> {
    let bytes = text.as_bytes();
    let mut i = start;
    // Whether only a name has been read, which `(` turns into a function call.
    let mut is_name = true;
    if bytes[i] == b'[' {
        // Blanks may follow the equation of `[eq]_b` and `[eq]_se`, of nothing else.
        i = bracketed_end(bytes, i)?;
        let rest = text[i..].trim_start();
        let word = rest.split_whitespace().next().unwrap_or_default();
        let request = format!("{}{word}", &text[start..i]);
        if !named && all_coefficients(&request).is_some() {
            i = text.len() - rest.len();
        }
        is_name = false;
    }
    let invalid = || {
        let typed = text[start..].trim();
        SessionError::runtime(198, format!("{typed} invalid: put it in parentheses"))
    };
    while let Some(&byte) = bytes.get(i) {
        match byte {
            b'(' if text[start..i] == *"_b" => return Err(invalid()),
            b'(' if matches!(&text[start..i], "in" | "using") => {
                let message = format!("{} not allowed", &text[start..i]);
                return Err(SessionError::runtime(101, message));
            }
            // `_n(x)` are two expressions.
            b'(' if i == start || (is_name && is_expression_name(&text[start..i])) => {
                return bracketed_end(bytes, i);
            }
            b'(' if ["]_b", "]_se"].iter().any(|r| text[start..i].ends_with(r)) => {
                return Err(invalid());
            }
            b'(' => break,
            b'[' => {
                i = bracketed_end(bytes, i)?;
                is_name = false;
            }
            b'"' => i = quoted_end(bytes, i),
            b'=' if bytes.get(i + 1) != Some(&b'=') => {
                let name = &text[start..i];
                return Err(SessionError::runtime(7, format!("{name} invalid name")));
            }
            b'+' | b'-' | b'*' | b'^' | b'<' | b'>' | b'&' | b'|' | b'~' | b'=' | b')' | b']' => {
                return Err(invalid());
            }
            _ if byte.is_ascii_whitespace() => break,
            _ => {
                is_name &=
                    byte.is_ascii_alphanumeric() || !byte.is_ascii() || b"_.".contains(&byte);
                i += 1;
            }
        }
    }
    Ok(i)
}

/// `_prefix_explist [explist], stub(name) [edefault]`: split an expression list into expressions,
/// names and equations. An expression without a name is `<stub><position in its equation>`.
/// `edefault` reads an empty list as `_b`, which needs `e(b)`.
fn exec_prefix_explist(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(session, "[anything(equalok)], stub(name) [EDEFault]", rest)?;
    let text = bound(&args, "anything");
    let mut list = ExpList::default();
    list.read(text, None)?;
    if text.is_empty() && !bound(&args, "edefault").is_empty() {
        if session.e_returns().get_matrix("b").is_none() {
            return Err(SessionError::runtime(
                100,
                "'' found where expression expected",
            ));
        }
        list.all_coefs.push("_b".to_string());
    }
    // Every `_b` comes before every `_se`.
    list.all_coefs
        .sort_by_key(|request| request.starts_with("_se"));

    // Expressions outside `(eq: ...)` groups come last, in an equation of their own.
    let mut eqs: Vec<String> = Vec::new();
    for eq in list.exps.iter().filter_map(|e| e.eq.as_ref()) {
        if !eqs.contains(eq) {
            eqs.push(eq.clone());
        }
    }
    let loose_eq = if !eqs.is_empty() {
        format!("_eq{}", eqs.len() + 1)
    } else if !list.all_coefs.is_empty() {
        "_eq".to_string()
    } else {
        String::new()
    };
    list.exps.sort_by_key(|e| e.eq.is_none());
    let stub = bound(&args, "stub");
    let mut names: Vec<(String, String)> = Vec::new();
    let mut in_eq = 0usize;
    // A group may have the name that the last equation gets; it still is another equation.
    let mut own_names = 0usize;
    for (i, exp) in list.exps.iter().enumerate() {
        let eq = exp.eq.clone().unwrap_or_else(|| loose_eq.clone());
        if exp.eq.is_none() && list.exps[..i].last().is_some_and(|last| last.eq.is_some()) {
            own_names = i;
        }
        in_eq = match names[own_names..].last() {
            Some((last, _)) if *last == eq => in_eq + 1,
            _ => 1,
        };
        let name = exp.name.clone().unwrap_or_else(|| format!("{stub}{in_eq}"));
        if names[own_names..].contains(&(eq.clone(), name.clone())) {
            return Err(SessionError::runtime(
                110,
                format!("{name} already defined"),
            ));
        }
        names.push((eq, name));
    }
    let in_parens = |texts: Vec<&str>| {
        let texts: Vec<String> = texts.iter().map(|t| format!("({t})")).collect();
        texts.join(" ")
    };
    let join = |part: fn(&(String, String)) -> &str| {
        let parts: Vec<&str> = names.iter().map(part).collect();
        parts.join(" ").trim().to_string()
    };
    post_s_macros(
        session,
        &[
            ("k_exp", &list.exps.len().to_string()),
            ("k_eexp", &list.all_coefs.len().to_string()),
            ("eqlist", &join(|n| &n.0)),
            ("idlist", &join(|n| &n.1)),
            (
                "explist",
                &in_parens(list.exps.iter().map(|e| e.text.as_str()).collect()),
            ),
            (
                "eexplist",
                &in_parens(list.all_coefs.iter().map(String::as_str).collect()),
            ),
        ],
    );
    Ok(())
}

/// `eq` and `name` as one variable name: `y_b_x`, `e1_pm_1`, `e1_u`.
fn joined_name(eq: &str, name: &str) -> String {
    let blank = if name.starts_with('_') { "" } else { "_" };
    format!("{eq}{blank}{name}")
}

/// The columns of `b` in the equations `eqs` names (all of them when it names none). `#2` is the
/// second equation, `_` the unnamed one. Black-box StataNow/SE 19.5: an unknown or repeated
/// equation is r(111), equations out of order are r(303).
fn columns_of_equations(b: &StataMatrix, eqs: &str) -> Result<Vec<usize>, SessionError> {
    let mut names: Vec<&str> = b.col_stripes.iter().map(|(eq, _)| eq.as_str()).collect();
    names.dedup();
    let typed: Vec<&str> = eqs.split_whitespace().collect();
    if typed.is_empty() {
        return Ok((0..b.cols).collect());
    }
    let position = |eq: &str| {
        let index = match eq.strip_prefix('#') {
            Some(number) if typed.len() == 1 => {
                number.parse::<usize>().ok().and_then(|n| n.checked_sub(1))
            }
            _ => names
                .iter()
                .position(|name| *name == eq || (name.is_empty() && eq == "_")),
        };
        index
            .filter(|index| *index < names.len())
            .ok_or_else(|| SessionError::runtime(111, format!("equation {eq} not found")))
    };
    let mut wanted: Vec<usize> = Vec::new();
    for eq in &typed {
        let index = position(eq)?;
        if wanted.contains(&index) {
            return Err(SessionError::runtime(
                111,
                format!("equation {eq} repeated"),
            ));
        }
        wanted.push(index);
    }
    if !wanted.is_sorted() {
        return Err(SessionError::runtime(303, "equations out of order"));
    }
    let in_wanted = |(eq, _): &(String, String)| wanted.iter().any(|&index| names[index] == eq);
    Ok((0..b.cols)
        .filter(|&j| in_wanted(&b.col_stripes[j]))
        .collect())
}

/// The matrix `name`, `e(name)` or `r(name)`.
pub(super) fn named_matrix<'s>(session: &'s StataSession, name: &str) -> Option<&'s StataMatrix> {
    let returned = |prefix: &str| Some(name.strip_prefix(prefix)?.strip_suffix(')')?.trim());
    if let Some(name) = returned("e(") {
        session.e_returns().get_matrix(name)
    } else if let Some(name) = returned("r(") {
        session.r_returns().get_matrix(name)
    } else {
        session.matrix(name)
    }
}

/// A column name as `matrix colnames` stores it: `1.g` for `1bn.g`, `1.g#c.x` for `x#1.g`. `None`
/// for what it refuses (black-box StataNow/SE 19.5): an unknown operator (`a.b`) and a name of more
/// than 32 characters. Names with `@`, `|` or a contrast (`r1vs0.g`) stay as typed.
fn column_name(typed: &str) -> Option<String> {
    let mut names = typed.split(['.', '#', '@', '|', '(', ')', ',']);
    if names.any(|name| name.chars().count() > 32) {
        return None;
    }
    let is_contrast = |part: &str| {
        let part = part.strip_prefix(['a', 'A']).unwrap_or(part);
        let level = part.strip_prefix(|c: char| "rghjpq".contains(c.to_ascii_lowercase()));
        part.contains('.')
            && level.is_some_and(|level| level.starts_with(|c: char| c.is_ascii_digit()))
    };
    let (parts, omitted) = match parse_stripe_body(typed, 0.0)? {
        _ if typed.contains(['@', '|']) || typed.split('#').any(is_contrast) => {
            return Some(typed.to_string());
        }
        ParsedStripe::Single { comp, .. } => return Some(format_stripe_component(&comp, true)),
        ParsedStripe::Function(function) => return Some(function.name),
        ParsedStripe::Interaction { parts, omitted } => (parts, omitted),
    };
    let names = parts.iter().map(|part| match part {
        InteractionPart::Function(function) => function.name.clone(),
        InteractionPart::Component(comp) => {
            let name = format_stripe_component(comp, omitted);
            match name.contains('.') {
                _ if comp.level.is_some() || comp.is_error => name,
                true => format!("c{name}"),
                false => format!("c.{name}"),
            }
        }
    });
    Some(names.collect::<Vec<_>>().join("#"))
}

/// The equations and names of the `n` columns that `colna()` and `coleq()` of `_prefix_expand`
/// describe. As in `matrix colnames` the last one serves the columns after it, and a name may have
/// an equation (`eq:x`, `/cut1`; the `/` serves one column only). That of `coleq()` goes first,
/// and so does its name.
fn expression_stripes(
    n: usize,
    colna: &[&str],
    coleq: &[&str],
) -> Result<Vec<(String, String)>, SessionError> {
    let equation = |eq: &str| match eq {
        "" => Err(SessionError::runtime(101, "equation name expected")),
        "_" => Ok(String::new()),
        _ => Ok(column_name(eq).unwrap_or_else(|| eq.to_string())),
    };
    let column = |name: &str| {
        column_name(name).ok_or_else(|| SessionError::syntax(format!("{name} invalid name")))
    };
    let mut stripes = Vec::with_capacity(n);
    for j in 0..n {
        let mut stripe = (String::new(), format!("c{}", j + 1));
        if let Some(typed) = colna.get(j).or(colna.last()) {
            let (eq, name) = match (typed.split_once(':'), typed.strip_prefix('/')) {
                (Some((eq, name)), _) => (Some(eq), Some(name).filter(|name| !name.is_empty())),
                (None, Some(name)) => (Some("/").filter(|_| j < colna.len()), Some(name)),
                (None, None) => (None, Some(*typed)),
            };
            if let Some(name) = name {
                stripe.1 = column(name)?;
            }
            if let Some(eq) = eq.filter(|_| coleq.is_empty()) {
                stripe.0 = equation(eq)?;
            }
        }
        if let Some(typed) = coleq.get(j).or(coleq.last()) {
            let (eq, name) = typed.split_once(':').unwrap_or((typed, ""));
            stripe.0 = equation(eq)?;
            if j < coleq.len() && !name.is_empty() {
                stripe.1 = column(name)?;
            }
        }
        stripes.push(stripe);
    }
    Ok(stripes)
}

/// `_prefix_expand matname explist, stub(name) [eexp() colna() coleq()]`: evaluate the
/// expressions into the row vector `matname`, `_b` / `_se` requests of `eexp()` first, and post
/// their texts, column names and variable names in `s()`.
///
/// Black-box StataNow/SE 19.5: a variable name joins equation, `_b` or `_se`, and column
/// (`y_b_x`, `_b_cons`). One that would be longer than 32 characters or no name at all is
/// `<stub><position>`. An equation that is no name counts as `_eq<number>`.
fn exec_prefix_expand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(
        session,
        "anything(equalok), stub(name) [eexp(string asis) colna(string) coleq(string)]",
        rest,
    )?;
    let anything = bound(&args, "anything");
    let mat_end = if anything.starts_with(['"', '`']) {
        quoted_end(anything.as_bytes(), 0)
    } else {
        anything.find(char::is_whitespace).unwrap_or(anything.len())
    };
    let (matname, explist) = anything.split_at(mat_end);
    let matname = strip_enclosing_quotes(matname);
    if !crate::commands::is_valid_stata_varname(matname) {
        session.s_returns_mut().clear();
        return Err(SessionError::runtime(100, "matrix name required"));
    }
    let stub = bound(&args, "stub");
    // Without parentheses an expression ends at a blank, and a request at the next `(`.
    let texts = |list: &str, ends: fn(char) -> bool| -> Result<Vec<String>, SessionError> {
        let mut out = Vec::new();
        let mut i = 0usize;
        loop {
            i += list[i..].len() - list[i..].trim_start().len();
            let rest = &list[i..];
            let (text, len) = if rest.is_empty() {
                return Ok(out);
            } else if rest.starts_with('(') {
                let len = bracketed_end(rest.as_bytes(), 0)?;
                (&rest[1..len - 1], len)
            } else if rest.starts_with(['"', '`']) {
                let len = quoted_end(rest.as_bytes(), 0);
                (strip_enclosing_quotes(&rest[..len]), len)
            } else {
                let len = rest.find(ends).unwrap_or(rest.len());
                (&rest[..len], len)
            };
            out.push(text.trim().to_string());
            i += len;
        }
    };
    let exps = texts(explist, |c| c.is_whitespace() || c == '(')?;
    let requests = without_item_quotes(bound(&args, "eexp"), false)?;
    let all_coefs = texts(&requests, |c| c == '(')?;
    session.s_returns_mut().clear();

    let mut stripes: Vec<(String, String)> = Vec::new();
    let mut values: Vec<MatrixCell> = Vec::new();
    let mut exp_texts: Vec<String> = Vec::new();
    let mut enames: Vec<String> = Vec::new();

    // Every coefficient, or its standard error, of the active estimates or of some equations.
    let mut eq_number = 0usize;
    let mut last_eq = String::new();
    let mut requests: Vec<String> = Vec::new();
    let mut taken: Vec<(bool, usize)> = Vec::new();
    let mut read_request = |request: &String| {
        let bad = || SessionError::runtime(198, format!("{request} not allowed"));
        let (name, eqs) = request
            .split_once(char::is_whitespace)
            .unwrap_or((request, ""));
        let name = strip_enclosing_quotes(name);
        let se = match name {
            "_b" => false,
            "_se" => true,
            _ => return Err(bad()),
        };
        let e = session.e_returns();
        let b = e.get_matrix("b").ok_or_else(bad)?;
        let blank = |eq: &str| eq.is_empty() || eq == "_";
        let single = b.col_stripes.iter().all(|(eq, _)| blank(eq));
        // Quotes may surround all equations or each of them.
        let eqs = ["`\"", "\"'", "\""]
            .into_iter()
            .fold(eqs.to_string(), |eqs, quote| eqs.replace(quote, " "));
        let columns = columns_of_equations(b, &eqs)?;
        let mut shown = name.to_string();
        if columns.len() < b.cols {
            let mut eqs: Vec<&str> = columns
                .iter()
                .map(|&j| b.col_stripes[j].0.as_str())
                .collect();
            eqs.dedup();
            shown = format!("{name} {}", eqs.join(" "));
        }
        requests.push(shown);
        for j in columns {
            let (eq, col) = &b.col_stripes[j];
            exp_texts.push(if single {
                format!("{name}[{col}]")
            } else {
                format!("[{eq}]{name}[{col}]")
            });
            if taken.contains(&(se, j)) {
                return Err(SessionError::runtime(322, format!("{request} repeated")));
            }
            taken.push((se, j));
            if eq_number == 0 || last_eq != *eq {
                eq_number += 1;
                last_eq.clone_from(eq);
            }
            let eq_name = if single {
                String::new()
            } else if is_valid_stata_name(eq) {
                eq.clone()
            } else {
                format!("_eq{eq_number}")
            };
            let label = match (single, se) {
                (true, false) if all_coefs.len() > 1 => "b".to_string(),
                (true, false) if !exps.is_empty() => "_eq1".to_string(),
                (true, false) => String::new(),
                (true, true) => "se".to_string(),
                (false, false) => eq.clone(),
                (false, true) => format!("{eq_name}_se"),
            };
            values.push(if se {
                match e.get_matrix("V").and_then(|v| v.values.get(j * v.cols + j)) {
                    Some(MatrixCell::Finite(var)) if *var >= 0.0 => MatrixCell::Finite(var.sqrt()),
                    _ => MatrixCell::Missing(StataMissing::Dot),
                }
            } else {
                b.values[j]
            });
            stripes.push((label, col.clone()));
            let joined = format!("{eq_name}{}", joined_name(name, col));
            enames.push(
                if is_valid_stata_name(&joined) && joined.chars().count() <= 32 {
                    joined
                } else {
                    format!("{stub}{}", enames.len() + 1)
                },
            );
        }
        Ok(())
    };
    let requested = all_coefs.iter().try_for_each(&mut read_request);
    let post_text = |session: &mut StataSession, i: usize, text: &str| {
        let macro_name = format!("exp{}", i + 1);
        session.s_returns_mut().set_macro(macro_name, text);
    };
    // The texts stay in `s()` when a later one is wrong.
    for (i, text) in exp_texts.iter().enumerate() {
        post_text(session, i, text);
    }
    requested?;
    let k_eexp = stripes.len();

    // The expressions, named by `colna()` and `coleq()`. As in `matrix colnames`, the last name
    // serves the columns after it, but only the typed ones make the names of the expressions.
    let colna: Vec<&str> = bound(&args, "colna").split_whitespace().collect();
    let coleq: Vec<&str> = bound(&args, "coleq").split_whitespace().collect();
    let mut names: Vec<String> = Vec::new();
    for (j, text) in exps.iter().enumerate() {
        let mismatch = || SessionError::runtime(109, "type mismatch");
        let len = check_expression(session, text, true).map_err(|error| {
            // There are no names such as `(name: exp)` here.
            match error.rc() == 111 && top_level_colon(text).is_some() {
                true => SessionError::syntax(format!("{text} invalid expression")),
                false => error,
            }
        })?;
        match text[len..].bytes().next() {
            None => {}
            Some(b'[') => return Err(SessionError::runtime(101, "weights not allowed")),
            Some(_) => return Err(SessionError::syntax("invalid text after the expression")),
        }
        values.push(match eval_inline_expr(session, text)? {
            StataScalar::Float(v) if v.is_finite() => MatrixCell::Finite(v),
            StataScalar::Float(_) => MatrixCell::Missing(StataMissing::Dot),
            StataScalar::Missing(m) => MatrixCell::Missing(m),
            StataScalar::String(_) => return Err(mismatch()),
        });
        exp_texts.push(text.clone());
        post_text(session, k_eexp + j, text);
        let numbered = format!("{stub}{}", k_eexp + j + 1);
        let typed_col = colna.get(j).copied().unwrap_or_default();
        let mut name = match coleq.get(j) {
            Some(eq) => {
                let name = joined_name(eq, typed_col);
                if name.chars().count() > 32 {
                    let head = |text: &str, n: usize| text.chars().take(n).collect::<String>();
                    joined_name(&head(eq, 12), &head(typed_col, 11))
                } else {
                    name
                }
            }
            None if typed_col.chars().count() > 32 => typed_col.chars().take(12).collect(),
            None => typed_col.to_string(),
        };
        if !is_expression_name(&name) {
            name.clone_from(&numbered);
        }
        if names.contains(&name) {
            let suffixed = format!("{name}{}", k_eexp + j + 1);
            name = if name.starts_with(stub) || suffixed.chars().count() > 32 {
                numbered
            } else {
                suffixed
            };
        }
        names.push(name);
    }
    if !exps.is_empty() {
        let named = expression_stripes(exps.len(), &colna, &coleq)?;
        if colna.len() > exps.len() {
            return Err(SessionError::runtime(503, "conformability error"));
        }
        stripes.extend(named);
    }

    let mut k_eq = 0usize;
    for (j, (eq, _)) in stripes.iter().enumerate() {
        // Every free parameter (`/cut1`, `/cut2`) is an equation of its own.
        k_eq += usize::from(j == 0 || eq.starts_with('/') || stripes[j - 1].0 != *eq);
    }
    let mut extra = coleq;
    extra.sort_unstable();
    extra.dedup();
    let (coef_stripes, exp_stripes) = stripes.split_at(k_eexp);
    let columns = |part: &[(String, String)]| {
        let cols: Vec<&str> = part.iter().map(|(_, col)| col.as_str()).collect();
        cols.join(" ")
    };
    let shown_eq = |eq: &str| if eq.is_empty() { "_" } else { eq }.to_string();
    let coef_eqs: Vec<String> = coef_stripes.iter().map(|(eq, _)| shown_eq(eq)).collect();
    let exp_eqs: Vec<String> = exp_stripes
        .iter()
        .map(|(eq, _)| format!("\"{}\"", shown_eq(eq)))
        .collect();
    let in_parens = |texts: &[String]| {
        let texts: Vec<String> = texts.iter().map(|t| format!("({t})")).collect();
        texts.join(" ")
    };
    post_s_macros(
        session,
        &[
            ("k_exp", &exps.len().to_string()),
            ("k_eexp", &k_eexp.to_string()),
            ("k_eq", &k_eq.to_string()),
            ("k_extra", &extra.len().to_string()),
            ("explist", &in_parens(&exp_texts)),
            ("eexplist", &in_parens(&requests)),
            ("names", &names.join(" ")),
            ("enames", &enames.join(" ")),
            ("colna", &columns(exp_stripes)),
            ("coleq", &exp_eqs.join(" ")),
            ("ecolna", &columns(coef_stripes)),
            ("ecoleq", &coef_eqs.join(" ")),
        ],
    );
    for (i, text) in exp_texts.iter().enumerate() {
        post_text(session, i, text);
    }
    if !values.is_empty() {
        let row = vec![(String::new(), "y1".to_string())];
        let matrix = StataMatrix::new(1, values.len(), row, stripes, values);
        session.set_matrix(matname, matrix);
    }
    Ok(())
}

/// `_copy_mat_stripes names : source [, norow novar]`: put the column names of matrix `source`
/// on every matrix in `names`.
///
/// Black-box StataNow/SE 19.5: a square target gets the same names on its rows, any other
/// target `y1` on every row (`novar`: always `y1`; `norow`: the rows stay as they are).
fn exec_copy_mat_stripes(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let colon = rest
        .find(':')
        .ok_or_else(|| SessionError::runtime(198, "':' expected"))?;
    let targets: Vec<&str> = rest[..colon].split_whitespace().collect();
    let (source, options) = split_options(&rest[colon + 1..]);
    let (mut keep_rows, mut one_row_name) = (false, false);
    for option in options.split_whitespace() {
        match option {
            "norow" => keep_rows = true,
            "novar" => one_row_name = true,
            _ => return Err(opt_err(format!("option {option} not allowed"))),
        }
    }
    let source = source.trim();
    let not_found = |name: &str| SessionError::runtime(111, format!("matrix {name} not found"));
    let matrix = named_matrix(session, source);
    if matrix.is_none()
        && !source.ends_with(')')
        && source.contains(|c: char| c.is_whitespace() || c == '[')
    {
        return Err(SessionError::runtime(101, format!("{source} not allowed")));
    }
    let stripe = matrix.ok_or_else(|| not_found(source))?.col_stripes.clone();
    for name in targets {
        let target = session.matrix_mut(name).ok_or_else(|| not_found(name))?;
        if target.cols != stripe.len() {
            return Err(SessionError::runtime(503, "conformability error"));
        }
        target.notes.cols = NameNotes::by_hand(&stripe);
        if !keep_rows {
            target.row_stripes = if target.rows == target.cols && !one_row_name {
                stripe.clone()
            } else {
                vec![(String::new(), "y1".to_string()); target.rows]
            };
            target.notes.rows = NameNotes::by_hand(&target.row_stripes);
        }
        target.col_stripes.clone_from(&stripe);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// _ms_display
// ---------------------------------------------------------------------------------------------

/// `_ms_extract_varlist [varlist] [, matrix(name) equation(name) row noomitted nofatal]`: leave the
/// columns of a coefficient vector that belong to the terms of `varlist` in `r(varlist)`, in the
/// order of the vector and without base marks.
fn exec_ms_extract_varlist(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // Only a term that is not there clears `r()`, the errors before that leave it alone.
    let found = extract_ms_columns(session, rest)?;
    session.r_returns_mut().clear();
    let names = found?;
    if !names.is_empty() {
        session.r_returns_mut().set_macro("varlist", names);
    }
    Ok(())
}

/// `_ms_lf_info [, matrix(name) row]`: the linear forms of a coefficient vector, by default `e(b)`,
/// or of the columns or rows of a matrix. Their number is `r(k_lf)`.
///
/// Black-box StataNow/SE 19.5: neighbours with the same equation make one form, but in an equation
/// that starts with `/`, for free parameters, each column is one. Form `i` has its name in
/// `r(lf<i>)`, the number of its columns in `r(k<i>)` and their names in `r(varlist<i>)`, except for
/// the constant if it is the last one, which `r(cons<i>)` counts. In `r(varlist)` a blank stands
/// before every name but that of the first column of the matrix, so that the list can begin with one.
fn exec_ms_lf_info(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(session, "[, MATrix(string) row]", rest)?;
    let source = bound(&args, "matrix").trim();
    let by_row = !bound(&args, "row").is_empty();
    if source.contains(char::is_whitespace) {
        return Err(opt_err("option matrix() incorrectly specified"));
    }
    let from_estimates = matches!(source, "" | "e(b)" | "e(V)");
    if by_row && from_estimates {
        return Err(opt_err("option row not allowed with estimation results"));
    }
    if is_other_result(source) || source == "e(Cns)" {
        return Err(opt_err("option matrix() invalid"));
    }
    let matrix = named_matrix(session, if from_estimates { "e(b)" } else { source })
        .ok_or_else(|| SessionError::runtime(111, "matrix not found"))?;
    if source.starts_with("r(") {
        // Stata clears `r()` before it reads the matrix, and its results are random.
        return Err(SessionError::not_implemented("_ms_lf_info, matrix(r())"));
    }
    let stripes = match by_row {
        true => &matrix.row_stripes,
        false => &matrix.col_stripes,
    };
    fn equation((equation, _): &(String, String)) -> &str {
        match equation.as_str() {
            "" => "_",
            equation => equation,
        }
    }
    // `o._cons` too, but not `1._cons` or `e._cons`.
    let is_constant = |stripe: &(String, String)| {
        let factors = MsColumn::new(stripe).factors;
        let is_variable = |f: &MsFactor| f.kind == MsFactorKind::Continuous && f.name == "_cons";
        factors.len() == 1 && is_variable(&factors[0])
    };
    let mut results = ReturnStore::default();
    let mut all = String::new();
    let mut count = 0;
    for form in stripes.chunk_by(|a, b| !equation(a).starts_with('/') && equation(a) == equation(b))
    {
        count += 1;
        let equation = equation(&form[0]);
        let is_free = equation.starts_with('/');
        let has_constant = is_free || form.last().is_some_and(is_constant);
        let name = match is_free {
            true => {
                if form[0].1.contains(['|', '@']) {
                    let command = "_ms_lf_info with a nested free parameter";
                    return Err(SessionError::not_implemented(command));
                }
                let colon = if equation == "/" { "" } else { ":" };
                format!("{equation}{colon}{}", MsColumn::new(&form[0]).plain_name())
            }
            false => equation.to_string(),
        };
        results.set_macro(format!("lf{count}"), name);
        let variables = &form[..form.len() - usize::from(has_constant)];
        if !variables.is_empty() {
            let names: Vec<&str> = variables.iter().map(|(_, name)| name.as_str()).collect();
            let names = names.join(" ");
            all = all + if count == 1 { "" } else { " " } + &names;
            results.set_macro(format!("varlist{count}"), names);
        }
        for (result, value) in [
            ("k", form.len()),
            ("freeparm", usize::from(is_free)),
            ("cons", usize::from(has_constant)),
        ] {
            let value = StataScalar::from_f64(value as f64);
            results.set_scalar(format!("{result}{count}"), value);
        }
    }
    results.set_scalar("k_lf", StataScalar::from_f64(f64::from(count)));
    if !all.is_empty() {
        results.set_macro("varlist", all);
    }
    *session.r_returns_mut() = results;
    Ok(())
}

/// The names of the columns, or the error r(111) for a term that is not in the equation.
///
/// Black-box StataNow/SE 19.5: `i.g` stands for the levels that the matrix has. A level of a main
/// effect has to be somewhere in the matrix (`2.g#c.x` will do), the levels of an interaction need
/// not. `o.x` is a term only when `x` was omitted.
fn extract_ms_columns(
    session: &StataSession,
    rest: &str,
) -> Result<Result<String, SessionError>, SessionError> {
    let args = bind_command_line(
        session,
        "[varlist(default=none fv ts)] \
         [, EQuation(string) noFATAL noOMITted MATrix(string) row]",
        rest,
    )?;
    let given = |name: &str| !bound(&args, name).is_empty();
    let (terms, source) = (bound(&args, "varlist"), bound(&args, "matrix").trim());
    let wanted = bound(&args, "equation").trim();
    if wanted.contains(char::is_whitespace) {
        return Err(opt_err("equation() invalid"));
    }
    let is_result = source.contains('(') && !source.starts_with("e(") && !source.starts_with("r(");
    if source.contains(char::is_whitespace) || is_result {
        return Err(opt_err("option matrix() invalid"));
    }
    let matrix = match source {
        "" | "e(b)" => (session.e_returns().get_matrix("b"))
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?,
        name => named_matrix(session, name)
            .ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))?,
    };
    let stripes = if given("row") && !matches!(source, "" | "e(b)") {
        &matrix.row_stripes
    } else {
        &matrix.col_stripes
    };
    let (number, equation) = ms_equation_option(stripes, wanted)?;
    let all: Vec<MsColumn> = stripes.iter().map(MsColumn::new).collect();
    // No term is in `#0`, the matrix as a whole.
    let in_equation = |i: &usize| number != Some(0) && ms_equation(&stripes[*i]) == equation;
    let columns: Vec<usize> = (0..all.len()).filter(in_equation).collect();

    /// The variable of a factor, and whether it is a factor variable.
    type Key = (bool, String);
    let column_key = |f: &MsFactor| -> Key {
        let is_factor = matches!(f.kind, MsFactorKind::Factor { .. });
        let lags = if f.ts_op.is_empty() { "" } else { "." };
        (is_factor, format!("{}{lags}{}", f.ts_op, f.name))
    };
    let sorted = |mut keys: Vec<Key>| {
        keys.sort_unstable();
        keys
    };
    let level_of = |f: &MsFactor| match &f.kind {
        MsFactorKind::Factor { level, .. } => level.parse::<i64>().ok(),
        _ => None,
    };
    let mut chosen = vec![false; all.len()];
    let words = split_top_level_words(terms);
    // The levels that main effects list.
    let mains = words.iter().filter_map(|word| lagged_factor(word));
    let mains = mains.map(|(name, op)| (name, op.lead_levels));
    let mains: HashMap<_, _> = mains.filter(|(_, levels)| !levels.is_empty()).collect();
    for term in &words {
        // The levels that the term lists, none for all of them.
        let mut wanted: Vec<(Key, Vec<i64>)> = Vec::new();
        let mut is_omitted = false;
        let pieces = split_top_hash_pieces(term);
        let mut is_bare = pieces.len() > 1;
        for piece in &pieces {
            let Some((variable, listed)) = lagged_factor(piece) else {
                let factor = parse_ms_factor(piece);
                is_omitted |= factor.omitted && pieces.len() == 1;
                is_bare = false;
                wanted.push((column_key(&factor), Vec::new()));
                continue;
            };
            let is_listed = !listed.lead_levels.is_empty();
            let mut levels = [listed.lead_levels, listed.omits].concat();
            is_bare &= levels.is_empty() && listed.base.is_none();
            let base = listed.base.and_then(|base| base.parse().ok());
            if let Some(base) = base.filter(|_| pieces.len() == 1) {
                // `ib2.g` is level 2, unless something else with `g` comes before it.
                if !is_listed && starts_with_base(session, rest, &variable) {
                    levels.push(base);
                }
                if given("omitted") && levels == [base] {
                    levels.clear();
                }
            }
            wanted.push(((true, variable), levels));
        }
        // `2.g i.g#i.h` is about level 2 of `g`, if the main effects list no levels of `h`.
        let factors = wanted.iter_mut();
        let mut listed = factors.filter(|((_, name), _)| mains.contains_key(name));
        if let (true, Some(((_, name), levels)), None) = (is_bare, listed.next(), listed.next()) {
            levels.clone_from(&mains[name]);
        }
        let keys = sorted(wanted.iter().map(|(key, _)| key.clone()).collect());
        let is_term = |i: &&usize| {
            let column = &all[**i];
            sorted(column.factors.iter().map(column_key).collect()) == keys
                && (!is_omitted || column.is_omitted)
        };
        let mut matches: Vec<usize> = columns.iter().filter(is_term).copied().collect();
        let ((is_factor, _), levels) = &wanted[0];
        let is_known = |level: &i64| {
            let mut factors = all.iter().flat_map(|column| &column.factors);
            factors.any(|f| column_key(f) == wanted[0].0 && level_of(f) == Some(*level))
        };
        if matches.is_empty() || wanted.len() == 1 && !levels.iter().all(is_known) {
            if given("fatal") {
                continue;
            }
            let message = format!("{term} not found in the list of coefficients");
            return Ok(Err(SessionError::runtime(111, message)));
        }
        if wanted.len() == 1 && !is_factor {
            matches.truncate(1);
        }
        for i in matches {
            chosen[i] |= all[i].factors.iter().all(|f| {
                let key = column_key(f);
                let mut lists = wanted.iter().filter(|(name, _)| *name == key);
                lists.any(|(_, levels)| {
                    levels.is_empty() || level_of(f).is_some_and(|level| levels.contains(&level))
                })
            });
        }
    }
    let shown = |i: &usize| chosen[*i] && !(given("omitted") && all[*i].is_omitted);
    let names = (0..all.len()).filter(shown).map(|i| all[i].plain_name());
    Ok(Ok(names.collect::<Vec<_>>().join(" ")))
}

/// Whether the first word of the command line `typed` with the factor variable `variable` is only a
/// main effect that says what its base is: `ib2.g` or `ib2.(g h)`, not `c.x##ib2.g`.
fn starts_with_base(session: &StataSession, typed: &str, variable: &str) -> bool {
    let typed = split_options(typed).0.replace("# ", "#");
    let has_base = |word: &String| {
        let args = bind_command_line(session, "varlist(fv ts)", word).ok()?;
        let terms = split_top_level_words(bound(&args, "varlist"));
        let bases = terms.iter().flat_map(|term| {
            let pieces = split_top_hash_pieces(term);
            let is_main = pieces.len() == 1;
            let factors = pieces.into_iter().filter_map(lagged_factor);
            let factors = factors.filter(|(name, _)| name == variable);
            factors.map(move |(_, op)| is_main && op.base.is_some())
        });
        bases.reduce(|a, b| a && b)
    };
    (split_top_level_words(&typed).iter().find_map(has_base)).unwrap_or(false)
}

/// One column of a coefficient vector as `_ms_display` shows it.
struct MsColumn {
    equation: String,
    /// As the matrix has it, without the equation.
    name: String,
    factors: Vec<MsFactor>,
    /// The heading: variable names without levels, base marks and (for one variable) operators.
    term: String,
    /// `L1.`, `LD.`: the time-series operator of a single variable.
    operator: String,
    is_base: bool,
    is_omitted: bool,
    /// Whether a column of `e(b)` has a value or a variance. If not, it is omitted, with or without
    /// a mark.
    is_estimated: Option<bool>,
    /// Its place among the columns of [`MsTitles`].
    place: usize,
}

impl MsColumn {
    fn new((eq, name): &(String, String)) -> Self {
        let (factors, separators) = parse_ms_stripe_factors(name);
        let single = factors.len() == 1;
        let levels = |f: &MsFactor| matches!(f.kind, MsFactorKind::Factor { .. });
        let mut pieces: Vec<String> = Vec::new();
        for (i, factor) in factors.iter().enumerate() {
            let shown = match &factor.kind {
                MsFactorKind::Literal(raw) | MsFactorKind::Opaque(raw) => raw.clone(),
                MsFactorKind::Factor { .. } if factor.ts_op.is_empty() => factor.name.clone(),
                MsFactorKind::Factor { .. } => format!("{}.{}", factor.ts_op, factor.name),
                MsFactorKind::Continuous if single => factor.name.clone(),
                MsFactorKind::Continuous => format!("c{}.{}", factor.ts_op, factor.name),
            };
            let separator = separators.get(i).map(char::to_string).unwrap_or_default();
            pieces.push(shown + &separator);
        }
        // `/lnsig`, but `var(e.y)`.
        let bare = pieces[0].trim_start_matches('/');
        if single && is_statistic(bare) {
            pieces[0] = bare.to_string();
        } else if eq == "/" && single && !pieces[0].starts_with('/') {
            pieces[0].insert(0, '/');
        }
        let operator = match factors[0].ts_op.as_str() {
            _ if !single || levels(&factors[0]) => String::new(),
            "" => String::new(),
            one if one.len() == 1 => format!("{one}1."),
            several => format!("{several}."),
        };
        let ranks = || factors.iter().map(MsFactor::status_rank);
        Self {
            equation: eq.clone(),
            name: name.clone(),
            term: pieces.concat(),
            is_base: ranks().all(|rank| rank > 0) && ranks().any(|rank| rank == 2),
            is_omitted: ranks().all(|rank| rank > 0),
            is_estimated: None,
            place: 0,
            factors,
            operator,
        }
    }

    fn is_factor(&self) -> bool {
        self.factors.len() == 1 && matches!(self.factors[0].kind, MsFactorKind::Factor { .. })
    }

    fn is_variable(&self) -> bool {
        self.factors.len() == 1 && !self.is_factor()
    }

    /// Whether it is in one group with the column before it: a level or cell of the same term, or the
    /// same variable if one of the two has a time-series operator.
    fn joins(&self, before: &MsColumn) -> bool {
        let has_operator = !self.operator.is_empty() || !before.operator.is_empty();
        self.is_factor() == before.is_factor()
            && self.term == before.term
            && (has_operator || !self.is_variable())
    }

    /// The name without marks for bases and omitted terms: `2.g#c.x` for `2o.g#co.x`.
    fn plain_name(&self) -> String {
        let name = |f: &MsFactor| {
            let continuous = if self.factors.len() > 1 { "c" } else { "" };
            let operator = match &f.kind {
                MsFactorKind::Literal(raw) | MsFactorKind::Opaque(raw) => return raw.clone(),
                MsFactorKind::Factor { level, .. } => format!("{level}{}", f.ts_op),
                MsFactorKind::Continuous => format!("{continuous}{}", f.ts_op),
            };
            let dot = if operator.is_empty() { "" } else { "." };
            format!("{operator}{dot}{}", f.name)
        };
        self.factors.iter().map(name).collect::<Vec<_>>().join("#")
    }

    /// Whether it compares levels: `r2vs1.g` or, not taken for a factor variable, `2vs1.g`.
    fn is_contrast(&self) -> bool {
        self.factors.iter().any(|f| match &f.kind {
            MsFactorKind::Factor { level, .. } => !level.bytes().all(|c| c.is_ascii_digit()),
            MsFactorKind::Literal(raw) | MsFactorKind::Opaque(raw) => is_contrast_name(raw),
            MsFactorKind::Continuous => is_contrast_name(&f.name),
        })
    }

    /// Whether all of its factors are factor variables at their base levels.
    fn is_all_base(&self) -> bool {
        self.factors.iter().all(|f| f.status_rank() == 2)
    }

    /// The levels of the factor variables, with their variables.
    fn levels(&self) -> impl Iterator<Item = (&MsFactor, &str)> {
        self.factors.iter().filter_map(|f| match &f.kind {
            MsFactorKind::Factor { level, .. } => Some((f, level.as_str())),
            _ => None,
        })
    }
}

/// Whether an operator with letters and numbers is before the variable: `2vs1.g` or `gw1.g`, but not
/// `var(1.g)` or the `L2e.y` of an error.
fn is_contrast_name(name: &str) -> bool {
    let operator = name.split_once('.').map_or("", |(operator, _)| operator);
    let has = |what: fn(&char) -> bool| operator.chars().any(|c| what(&c));
    has(char::is_ascii_digit)
        && has(char::is_ascii_alphabetic)
        && !operator.contains('(')
        && !operator.starts_with(['L', 'F', 'D', 'S'])
}

/// Whether the name is that of a statistic of the model like `var(e.y)`.
fn is_statistic(name: &str) -> bool {
    let parts = name.strip_suffix(')').and_then(|name| name.split_once('('));
    parts.is_some_and(|(name, inner)| is_valid_stata_name(name) && !inner.contains(')'))
}

/// The equation of a column; `/cut1` is in the equation `/`.
fn ms_equation((eq, name): &(String, String)) -> &str {
    if eq.is_empty() && name.starts_with('/') {
        "/"
    } else {
        eq
    }
}

/// The equation that the option `equation(wanted)` selects, by default the first, and its number if
/// it is given as `#n`.
fn ms_equation_option<'a>(
    stripes: &'a [(String, String)],
    wanted: &str,
) -> Result<(Option<usize>, &'a str), SessionError> {
    let mut equations: Vec<&str> = stripes.iter().map(ms_equation).collect();
    equations.dedup();
    // Without named equations any `equation()` is the only one.
    let is_single = equations == [""];
    // `#0` stands for the whole matrix.
    let number = wanted.strip_prefix('#').map(str::parse::<usize>);
    let number = match number.transpose() {
        Err(_) if !is_single => return Err(opt_err("equation() invalid")),
        number => number.unwrap_or_default(),
    };
    let equation = match number {
        _ if wanted.is_empty() || is_single => equations.first(),
        Some(n) => equations.get(n.saturating_sub(1)),
        // `_` is the equation without a name.
        None => (equations.iter()).find(|eq| **eq == wanted || (wanted == "_" && eq.is_empty())),
    };
    if wanted.contains(char::is_whitespace) {
        return Err(opt_err("equation() invalid"));
    }
    let unknown = || SessionError::runtime(303, format!("equation {wanted} not found"));
    Ok((number.filter(|_| !is_single), equation.ok_or_else(unknown)?))
}

/// The levels of a column of `e(b)`, with the data of their variables.
type MsCell<'a> = Vec<(&'a ColumnData, f64)>;

/// Whether none of the observations `used` has all levels of a cell, for each of the `cells`.
fn unseen_cells(cells: &[Option<MsCell>], used: &[bool]) -> Vec<bool> {
    let mut unseen = vec![false; cells.len()];
    let mut groups: BTreeMap<Vec<*const ColumnData>, Vec<usize>> = BTreeMap::new();
    for (i, cell) in cells.iter().enumerate() {
        if let Some(cell) = cell.as_ref().filter(|cell| !cell.is_empty()) {
            let variables = cell.iter().map(|(data, _)| std::ptr::from_ref(*data));
            groups.entry(variables.collect()).or_default().push(i);
        }
    }
    for group in groups.into_values() {
        // A tree of the levels: a step leads from the levels of the first variables to one more.
        let mut steps: HashMap<(u64, u64), u64, FxBuildHasher> = HashMap::default();
        let mut ends = Vec::new();
        for &i in &group {
            let levels = cells[i].iter().flatten().map(|(_, level)| level.to_bits());
            ends.push(levels.fold(0, |node, level| {
                let next = steps.len() as u64 + 1;
                *steps.entry((node, level)).or_insert(next)
            }));
        }
        let mut is_seen = vec![true; steps.len() + 1];
        ends.iter().for_each(|&end| is_seen[end as usize] = false);
        let mut left = is_seen.iter().filter(|seen| !**seen).count();
        let variables = || cells[group[0]].iter().flatten().map(|(data, _)| *data);
        let variables: Vec<&ColumnData> = variables().collect();
        for (row, _) in used.iter().enumerate().filter(|(_, used)| **used) {
            let end = variables
                .iter()
                .try_fold(0, |node, data| match data.get_num(row) {
                    Some(StataNum::Finite(level)) => {
                        steps.get(&(node, (level + 0.0).to_bits())).copied()
                    }
                    _ => None,
                });
            if let Some(end) = end.filter(|&end| !is_seen[end as usize]) {
                is_seen[end as usize] = true;
                left -= 1;
                if left == 0 {
                    break;
                }
            }
        }
        for (&i, &end) in group.iter().zip(&ends) {
            unseen[i] = !is_seen[end as usize];
        }
    }
    unseen
}

/// `name` cut to `width` characters around a `~` (`verylongva~x`).
fn squeeze(name: &str, width: usize) -> String {
    let chars: Vec<char> = name.chars().collect();
    if chars.len() <= width {
        return name.to_string();
    }
    let head: String = chars[..width - 2].iter().collect();
    format!("{head}~{}", chars[chars.len() - 1])
}

/// The label of `level` of the variable `name`, if it has one.
fn level_label(session: &StataSession, name: &str, level: &str) -> Option<String> {
    let dataset = session.dataset();
    let labels = dataset.variable(name)?.value_label_name.as_deref()?;
    dataset
        .value_labels()
        .get(labels)?
        .get(&level.parse().ok()?)
        .cloned()
}

/// `_ms_display, element(#) [matrix(name) equation(name) width(#) ...]`: write the row title of
/// one coefficient and describe it in `r()`, for commands that draw their own tables.
///
/// Black-box StataNow/SE 19.5: `element()` counts within the equation, the first one by default
/// (`equation(#0)`: among all columns); past its end is r(125), an unknown equation r(303). Base levels are recognized, and hidden,
/// only in `e(b)` and copies of it. Value labels show only while there are estimates. A factor
/// variable that shows one unlabeled level has no heading of its own (`1.group`).
fn exec_ms_display(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // An error leaves `r()` alone.
    let (scalars, macros, lines) = describe_ms_column(session, rest)?;
    set_ms_results(session, scalars, macros);
    session.write_output_text(&lines.join("\n"));
    Ok(())
}

fn set_ms_results(
    session: &mut StataSession,
    scalars: Vec<(&'static str, f64)>,
    macros: Vec<(String, String)>,
) {
    let r = session.r_returns_mut();
    r.clear();
    for (name, value) in scalars {
        r.set_scalar(name, StataScalar::from_f64(value));
    }
    for (name, value) in macros.into_iter().filter(|(_, value)| !value.is_empty()) {
        r.set_macro(name, value);
    }
}

/// Which columns have levels that no observation had.
///
/// With `used` the data in memory tell. Without, the fit counts, with its own data and `e(sample)`,
/// and nothing that has happened to them since. For results that do not keep their data, today's have
/// to tell, but only of interactions.
fn empty_columns(session: &StataSession, all: &[MsColumn], used: Option<&[bool]>) -> Vec<bool> {
    fn cell<'a>(
        c: &MsColumn,
        data_of: impl Fn(&MsFactor) -> Option<&'a ColumnData>,
    ) -> Option<MsCell<'a>> {
        let levels = c.levels().filter(|_| c.is_omitted);
        let level = |(f, level): (&MsFactor, &str)| Some((data_of(f)?, level.parse().ok()?));
        levels.map(level).collect()
    }
    let snapshot = session.active_estimation().filter(|_| used.is_none());
    let snapshot = snapshot.and_then(|fit| fit.design.alias_snapshot.as_deref());
    let fitted: Vec<Option<MsCell>> = snapshot.map_or_else(Vec::new, |snapshot| {
        let data_of = |f: &MsFactor| {
            let is_it = |name: &str| match name.rsplit_once('.') {
                Some((operator, name)) => operator == f.ts_op && name == f.name,
                None => f.ts_op.is_empty() && name == f.name,
            };
            let column = snapshot.columns.iter().find(|(name, _)| is_it(name));
            column.map(|(_, data)| data.as_ref())
        };
        all.iter().map(|c| cell(c, data_of)).collect()
    });
    let mut empty = match snapshot {
        Some(snapshot) => unseen_cells(&fitted, &snapshot.esample),
        None => vec![false; all.len()],
    };
    if let Some(sample) = used.or_else(|| session.e_sample()) {
        let lagged = lagged_columns(session, all).unwrap_or_default();
        let data_of = |f: &MsFactor| data_of_factor(session.dataset(), &lagged, f);
        let is_open = |c: &MsColumn| {
            fitted.get(c.place).is_none_or(Option::is_none)
                && (used.is_some() || c.factors.len() > 1)
        };
        let today = |c: &MsColumn| cell(c, data_of).filter(|_| is_open(c));
        let today: Vec<Option<MsCell>> = all.iter().map(today).collect();
        let unseen = unseen_cells(&today, sample);
        (empty.iter_mut().zip(unseen)).for_each(|(empty, unseen)| *empty |= unseen);
    }
    empty
}

type LaggedColumns = HashMap<String, ColumnData>;

/// The variables like `L.g` among the levels of `all` that the data in memory do not have as columns.
fn lagged_columns(session: &StataSession, all: &[MsColumn]) -> Result<LaggedColumns, SessionError> {
    let dataset = session.dataset();
    let mut columns = HashMap::new();
    for f in all.iter().flat_map(|c| &c.factors) {
        let name = format!("{}.{}", f.ts_op, f.name);
        let is_open = !f.ts_op.is_empty() && dataset.variable(&f.name).is_some();
        if !is_open || columns.contains_key(&name) || dataset.variable(&name).is_some() {
            continue;
        }
        if let Some(lagged) = parse_ts_varname(&name) {
            columns.insert(name, ts_column(dataset, &lagged)?);
        }
    }
    Ok(columns)
}

fn data_of_factor<'a>(
    dataset: &'a StataDataset,
    lagged: &'a LaggedColumns,
    f: &MsFactor,
) -> Option<&'a ColumnData> {
    if f.ts_op.is_empty() {
        return dataset.variable(&f.name).map(StataVariable::data);
    }
    let name = format!("{}.{}", f.ts_op, f.name);
    let column = dataset.variable(&name).map(StataVariable::data);
    column.or_else(|| lagged.get(&name))
}

/// The notes that `buildfvinfo` builds for the names `stripes` of results, and why it stops: it does
/// so after the results have been posted.
///
/// Black-box StataNow/SE 19.5: each equation needs observations of its own, unless it has no factor.
/// Variables that are gone do not matter. A string counts as missing. The old notes stay when a
/// level is no level.
pub(crate) fn build_notes(
    session: &StataSession,
    stripes: &[(String, String)],
    used: &[bool],
) -> (Option<NameNotes>, Result<(), SessionError>) {
    let all = ms_columns(stripes);
    if all.iter().all(|c| c.levels().next().is_none()) {
        return (None, Ok(()));
    }
    let lagged = match lagged_columns(session, &all) {
        Ok(lagged) => lagged,
        Err(error) => return (None, Err(error)),
    };
    // The variables of each equation with a factor: each once, and whether it has levels.
    type Variables<'a> = HashMap<(&'a str, &'a str), (&'a ColumnData, bool)>;
    let mut equations: Vec<(&str, Variables)> = Vec::new();
    for c in &all {
        let is_new = equations.iter().all(|(name, _)| *name != c.equation);
        if is_new && c.levels().next().is_some() {
            equations.push((&c.equation, HashMap::new()));
        }
    }
    for c in &all {
        let Some((_, columns)) = (equations.iter_mut()).find(|(name, _)| *name == c.equation)
        else {
            continue;
        };
        for f in &c.factors {
            if let Some(data) = data_of_factor(session.dataset(), &lagged, f) {
                let has_levels = matches!(f.kind, MsFactorKind::Factor { .. });
                let column = columns.entry((&f.ts_op, &f.name)).or_insert((data, false));
                column.1 |= has_levels;
            }
        }
    }
    let mut result = Ok(());
    for (_, columns) in &equations {
        let mut n = 0_usize;
        for (row, _) in used.iter().enumerate().filter(|(_, used)| **used) {
            let mut is_complete = true;
            for (data, has_levels) in columns.values() {
                match data.get_num(row) {
                    Some(StataNum::Finite(v)) if *has_levels && (v < 0.0 || v.fract() != 0.0) => {
                        let message =
                            "factor variables may not contain negative or noninteger values";
                        return (None, Err(SessionError::runtime(452, message)));
                    }
                    Some(StataNum::Finite(_)) => {}
                    _ => is_complete = false,
                }
            }
            n += usize::from(is_complete);
        }
        if result.is_ok() && n < 2 {
            result = Err(match n {
                0 => SessionError::runtime(2000, "no observations"),
                _ => SessionError::runtime(2001, "insufficient observations"),
            });
        }
    }
    (Some(find_notes(session, stripes, Some(used))), result)
}

/// Whether a cell without some of its base levels is a term, too: `1b.g#0b.h#co.x` is a base next to
/// `x`, `g#c.x` or `h#c.x`, and else it is just omitted. The names of the matrix that is shown
/// count, not those of the model, and only those of the same equation.
fn is_base_cell(all: &[MsColumn], c: &MsColumn, is_base: impl Fn(&MsFactor) -> bool) -> bool {
    let is_level = |f: &MsFactor| matches!(f.kind, MsFactorKind::Factor { .. });
    let is_same = |a: &MsFactor, b: &MsFactor| {
        a.name == b.name && a.ts_op == b.ts_op && is_level(a) == is_level(b)
    };
    let is_margin = |other: &MsColumn| {
        let mut rest: Vec<&MsFactor> = c.factors.iter().collect();
        let mut is_found = |f: &MsFactor| {
            let place = rest.iter().position(|one| is_same(one, f));
            place.map(|place| rest.remove(place)).is_some()
        };
        other.factors.len() < c.factors.len()
            && other.equation == c.equation
            && other.factors.iter().all(&mut is_found)
            && rest.iter().all(|f| is_base(f))
    };
    c.factors.iter().all(&is_base) || c.factors.iter().any(&is_base) && all.iter().any(is_margin)
}

/// The notes of the levels and cells among `stripes`, the names of a model: from its fit, or from the
/// observations `used` of the data in memory.
pub(crate) fn find_notes(
    session: &StataSession,
    stripes: &[(String, String)],
    used: Option<&[bool]>,
) -> NameNotes {
    let whole: HashSet<&str> = stripes.iter().map(|(_, name)| &**name).collect();
    let mut known: HashSet<&str> = HashSet::new();
    let mut cells: Vec<(String, String)> = Vec::new();
    for (_, name) in stripes {
        // Many cells share a level.
        let new = cell_and_levels(name).filter(|name| known.insert(*name));
        cells.extend(new.map(|name| (String::new(), name.to_string())));
    }
    if cells.is_empty() {
        return NameNotes::Unknown;
    }
    let all = ms_columns(&cells);
    let empty = empty_columns(session, &all, used);
    // No observation has levels of a variable that is gone, like `_at` of `margins`.
    let is_gone = |f: &MsFactor| {
        (used.is_some() || f.name == "_at") && session.dataset().variable(&f.name).is_none()
    };
    // Black-box Stata 19.5: without the `x` of `g#h#c.x` all of its cells are empty if one is.
    let is_undone = |c: &&MsColumn| empty[c.place] && c.factors.iter().any(is_gone);
    let undone: HashSet<&str> = all.iter().filter(is_undone).map(|c| &*c.term).collect();
    let mut notes = BTreeMap::new();
    for c in &all {
        let is_empty = empty[c.place]
            || c.levels().any(|(f, _)| is_gone(f))
            || c.is_omitted && undone.contains(&*c.term);
        let note = if is_empty {
            FactorNote::Empty
        } else if c.is_base {
            FactorNote::Base
        } else {
            FactorNote::Omitted
        };
        // The last of the names counts. A level may be in cells with other marks, too.
        let known = notes.entry(note_key(&c.name)).or_insert(note);
        let is_name = whole.contains(&*c.name);
        if is_empty || is_name || c.is_base && *known == FactorNote::Omitted {
            *known = note;
        }
    }
    NameNotes::Known(Arc::new(notes))
}

/// The notes of the names of `e(b)`, and of `others` that a command like `margins` has made of them.
pub(crate) fn fit_notes(session: &StataSession, others: &[(String, String)]) -> NameNotes {
    let estimates = session.e_returns();
    let Some(b) = estimates.get_matrix("b") else {
        return NameNotes::Lost;
    };
    if !b.notes.cols.is_unknown() {
        return b.notes.cols.clone();
    }
    let look_up = || find_notes(session, &b.col_stripes, None);
    let notes = estimates.fit_notes.get_or_init(look_up);
    if others.is_empty() || others == b.col_stripes {
        return notes.clone();
    }
    let known: HashSet<&str> = b.col_stripes.iter().map(|(_, name)| &**name).collect();
    let is_new = |(_, name): &&(String, String)| has_level(name) && !known.contains(&**name);
    let new: Vec<_> = others.iter().filter(is_new).cloned().collect();
    if new.is_empty() {
        return notes.clone();
    }
    // The notes of the last names count.
    find_notes(session, &[&b.col_stripes[..], &new].concat(), None)
}

/// The notes of `names` for a table on screen. They are not kept, since a look at results must not
/// change them.
pub(crate) fn shown_notes(session: &StataSession, names: &[(String, String)]) -> NameNotes {
    let estimates = session.e_returns();
    let settled = |b: &StataMatrix| !b.notes.cols.is_unknown();
    let is_settled = estimates.get_matrix("b").is_some_and(settled);
    match is_settled || estimates.fit_notes.get().is_some() {
        true => fit_notes(session, names),
        false => find_notes(session, names, None),
    }
}

/// The notes of `names`, some of those of the matrix `whole`, which is `source` like `r(table)`.
fn result_notes(
    session: &StataSession,
    source: &str,
    whole: &StataMatrix,
    names: &[(String, String)],
) -> NameNotes {
    let is_ancillary = |(eq, _): &(String, String)| eq.starts_with("_diparm");
    match source {
        // Black-box Stata 19.5: `margins` and `bootstrap` set the names of these by hand, and so
        // does every table with a row like `alpha` of `nbreg`.
        "r(V)" | "e(b_bs)" | "e(b_jk)" => NameNotes::by_hand(names),
        _ if whole.col_stripes.iter().any(is_ancillary) => NameNotes::by_hand(names),
        _ => fit_notes(session, names),
    }
}

/// The matrix `whole` of `e()` or `r()`, or a part of it, with the notes of its names, as it goes into
/// an expression.
pub(crate) fn with_fit_notes<'a>(
    session: &StataSession,
    source: &str,
    whole: &StataMatrix,
    matrix: Cow<'a, StataMatrix>,
) -> Cow<'a, StataMatrix> {
    let is_open = |notes: &NameNotes, names: &[(String, String)]| {
        notes.is_unknown() && names.iter().any(|(_, name)| has_level(name))
    };
    let rows = is_open(&matrix.notes.rows, &matrix.row_stripes);
    let cols = is_open(&matrix.notes.cols, &matrix.col_stripes);
    if !rows && !cols {
        return matrix;
    }
    let mut matrix = matrix.into_owned();
    if rows {
        matrix.notes.rows = result_notes(session, source, whole, &matrix.row_stripes);
    }
    if cols {
        matrix.notes.cols = result_notes(session, source, whole, &matrix.col_stripes);
    }
    Cow::Owned(matrix)
}

/// Looks up the notes of all matrices in `r()`, before the estimates that they belong to go away.
pub(crate) fn settle_result_notes(session: &mut StataSession) {
    let results = session.r_returns();
    let has_levels = |m: &StataMatrix| {
        let mut names = m.col_stripes.iter().chain(&m.row_stripes);
        m.notes.is_unknown() && names.any(|(_, name)| has_level(name))
    };
    let open = results.matrices.iter().filter(|(_, m)| has_levels(m));
    let settled: Vec<(String, MatrixNotes)> = open
        .map(|(name, m)| {
            let source = format!("r({name})");
            let settled = with_fit_notes(session, &source, m, Cow::Borrowed(m));
            (name.clone(), settled.into_owned().notes)
        })
        .collect();
    for (name, notes) in settled {
        session.set_result_notes(&name, notes);
    }
}

fn ms_columns(stripes: &[(String, String)]) -> Vec<MsColumn> {
    let mut all: Vec<MsColumn> = stripes.iter().map(MsColumn::new).collect();
    (all.iter_mut().enumerate()).for_each(|(place, column)| column.place = place);
    all
}

type MsDescription<Line> = (Vec<(&'static str, f64)>, Vec<(String, String)>, Vec<Line>);

/// The columns, or the rows, of a matrix that need titles.
struct MsTitles<'a> {
    session: &'a StataSession,
    /// The options, as [`bind_command_line`] returns them.
    args: &'a [(String, String)],
    all: Vec<MsColumn>,
    names: NameNotes,
    /// The levels with a base mark in any of the names.
    base_levels: HashSet<String>,
    /// Whether they are the names of `e(b)` itself, and `estimates use` has read it.
    is_from_file: bool,
    /// Whether they are the rows of one table, not columns that a caller asks for one by one.
    is_table: bool,
    /// Whether a table in parts shows base levels, empty cells and omitted interactions: it does
    /// unless there is `noemptycells`, and the other options have no say.
    shows_all: Option<bool>,
    /// The factor variables of the estimates: only they have labels.
    model: HashSet<String>,
    notes: Vec<OnceCell<&'static str>>,
}

/// One line of a title, and what stands between it and the bar: a blank behind names, two behind
/// levels, nothing behind functions, and the `#` of a term in parts.
type MsLine = (String, &'static str);

fn ms_line(text: &str, is_last: bool, [plain, crossed]: [&'static str; 2]) -> MsLine {
    match text.strip_suffix('#').filter(|_| !is_last) {
        Some(text) => (text.to_string(), crossed),
        None => (text.to_string(), plain),
    }
}

impl<'a> MsTitles<'a> {
    fn new(
        session: &'a StataSession,
        args: &'a [(String, String)],
        (stripes, names): (&[(String, String)], NameNotes),
        is_table: bool,
    ) -> Self {
        let all = ms_columns(stripes);
        let b = session.e_returns().get_matrix("b");
        let model = b.into_iter().flat_map(|b| &b.col_stripes);
        let model: Vec<MsColumn> = model.map(MsColumn::new).collect();
        let model = model.iter().flat_map(MsColumn::levels);
        Self {
            session,
            args,
            notes: vec![OnceCell::new(); all.len()],
            base_levels: (all.iter().flat_map(|c| &c.factors))
                .filter(|f| f.status_rank() == 2)
                .filter_map(MsFactor::level_key)
                .collect(),
            all,
            names,
            is_from_file: false,
            is_table,
            shows_all: (is_table && !bound(args, "linesize").is_empty())
                .then(|| bound(args, "emptycells").is_empty()),
            model: model.map(|(factor, _)| factor.name.clone()).collect(),
        }
    }

    fn has_main_effect(&self, factor: &MsFactor) -> bool {
        let is_main = |c: &MsColumn| c.is_factor() && c.factors[0].name == factor.name;
        self.all.iter().any(is_main)
    }

    /// Why a column has no estimate: `(base)`, `(empty)` or `(omitted)`.
    fn note(&self, c: &MsColumn) -> &'static str {
        self.notes[c.place].get_or_init(|| self.find_note(c))
    }

    /// Whether a level is the base of its variable. Black-box Stata 19.5: `1o.g#2o.h` is a base cell
    /// next to the `1b.g` of a joined matrix.
    fn is_base(&self, factor: &MsFactor) -> bool {
        let is_known = |key: String| {
            self.base_levels.contains(&key) || self.names.get(&key) == Some(FactorNote::Base)
        };
        factor.level_key().is_some_and(is_known)
    }

    fn find_note(&self, c: &MsColumn) -> &'static str {
        if c.is_estimated.unwrap_or(!c.is_omitted) {
            return "";
        }
        if !c.is_omitted || c.levels().next().is_none() {
            return "(omitted)";
        }
        if matches!(self.names.get(&c.name), None | Some(FactorNote::Empty)) {
            return "(empty)";
        }
        let hides_base = self.is_from_file && c.factors.len() > 1;
        if !hides_base && is_base_cell(&self.all, c, |f| self.is_base(f)) {
            "(base)"
        } else {
            "(omitted)"
        }
    }

    /// The label of a level, which only a factor variable of the estimates has.
    fn label(&self, factor: &MsFactor, level: &str) -> Option<String> {
        let name = factor.name.as_str();
        let has_labels = bound(self.args, "fvlabel").is_empty() && self.model.contains(name);
        has_labels.then(|| level_label(self.session, name, level))?
    }

    /// A level without a label: in an interaction it takes the width of the widest level.
    fn aligned(&self, column: &MsColumn, factor: &MsFactor, level: &str) -> String {
        let widths = (self.all.iter().flat_map(MsColumn::levels))
            .filter(|(other, _)| other.name == factor.name && other.ts_op == factor.ts_op)
            .map(|(_, level)| level.len());
        let width = widths.max().filter(|_| !column.is_factor()).unwrap_or(0);
        format!("{level:>width$}")
    }
}

/// `s(b)` or `c(b)`: results that cannot be a matrix.
fn is_other_result(source: &str) -> bool {
    let is_class = |b: &u8| b.is_ascii_alphabetic() && !matches!(b, b'e' | b'r');
    matches!(source.as_bytes(), [b, b'(', ..] if is_class(b))
}

/// The number of blanks that an option asks for, at least `least`.
fn blanks_option(
    args: &[(String, String)],
    name: &str,
    least: usize,
) -> Result<usize, SessionError> {
    // Black-box StataNow/SE 19.5 draws a column 2,500 wide, and stops working at 3,000.
    match bound(args, name).parse::<i64>() {
        Ok(v) if v > 2_500 => Err(opt_err(format!("option {name}() too large"))),
        Ok(v) => Ok(usize::try_from(v).unwrap_or(0).max(least)),
        Err(_) => Ok(least),
    }
}

/// The column of a matrix that `element()`, `matrix()`, `row` and `equation()` choose.
struct MsChoice<'a> {
    titles: MsTitles<'a>,
    /// Where the columns of its equation are in the matrix.
    columns: Vec<usize>,
    /// Its place among them.
    index: usize,
    width: usize,
    /// `r(b)`, `r(se)` and `r(beta)` of a column of `e(b)`.
    results: Vec<(&'static str, f64)>,
}

impl<'a> MsChoice<'a> {
    fn new(session: &'a StataSession, args: &'a [(String, String)]) -> Result<Self, SessionError> {
        let estimates = session.e_returns();
        let source = bound(args, "matrix").trim();
        let from_estimates = matches!(source, "" | "e(b)" | "e(V)");
        let is_row = !bound(args, "row").is_empty();
        if from_estimates && is_row {
            return Err(opt_err("option row not allowed with estimation results"));
        }
        // Black-box Stata 19.5: two words, `s(b)` and `c(b)` are r(198), other names just not found.
        if source.contains(char::is_whitespace) || is_other_result(source) {
            return Err(opt_err("option matrix() invalid"));
        }
        let matrix = if from_estimates {
            estimates.get_matrix("b")
        } else {
            named_matrix(session, source)
        };
        let matrix = matrix.ok_or_else(|| SessionError::runtime(111, "matrix not found"))?;
        let stripes = if is_row {
            &matrix.row_stripes
        } else {
            &matrix.col_stripes
        };
        let element = match typed_number(bound(args, "element").trim()) {
            Some(v) if v != 0.0 && v == f64::from(v as i32) => v as i32,
            _ => return Err(opt_err("option element() incorrectly specified")),
        };
        let width = blanks_option(args, "width", 7)?;
        let (number, equation) = ms_equation_option(stripes, bound(args, "equation").trim())?;
        let is_result = source.is_empty() || source.starts_with("e(") || source.starts_with("r(");
        let notes = if from_estimates {
            &matrix.notes.cols
        } else if is_row {
            &matrix.notes.rows
        } else {
            &matrix.notes.cols
        };
        let notes = match notes {
            NameNotes::Unknown if is_result => result_notes(session, source, matrix, stripes),
            notes => notes.clone(),
        };
        let mut titles = MsTitles::new(session, args, (stripes, notes), false);
        titles.is_from_file = from_estimates && estimates.is_from_file;
        let in_equation = |i: &usize| number == Some(0) || ms_equation(&stripes[*i]) == equation;
        let columns: Vec<usize> = (0..stripes.len()).filter(in_equation).collect();
        // A negative number is out of range like one past the end.
        let index = usize::try_from(i64::from(element) - 1).unwrap_or(usize::MAX);
        let &position = columns
            .get(index)
            .ok_or_else(|| SessionError::runtime(125, "element() out of range"))?;
        let cell = |matrix: &StataMatrix, i: usize| match matrix.values.get(i) {
            Some(MatrixCell::Finite(value)) => *value,
            _ => f64::NAN,
        };
        let mut results = Vec::new();
        if from_estimates {
            let variances = estimates.get_matrix("V");
            let variance = |i: usize| variances.map(|v| cell(v, i * (v.cols + 1)));
            for (i, column) in titles.all.iter_mut().enumerate() {
                let is_zero = variance(i).map(|variance| variance == 0.0);
                let has_value = cell(matrix, i) != 0.0 || is_zero == Some(false);
                column.is_estimated = if has_value {
                    Some(true)
                } else {
                    is_zero.map(|_| false)
                };
            }
            results.push(("b", cell(matrix, position)));
            results.extend(variance(position).map(|variance| ("se", variance.sqrt())));
            // Black-box Stata 19.5 keeps them with these fits, whatever is in `e(beta)`. `xtreg, be`
            // has that matrix, too, but no such results.
            let is_resampled =
                matches!(estimates.get_macro("vce"), Some("bootstrap" | "jackknife"));
            let has_betas = |fit: &&EstimationResult| {
                matches!(fit.cmd.as_str(), "regress" | "rreg" | "prais" | "qreg") && !is_resampled
            };
            let fit = session.active_estimation().filter(has_betas);
            let beta = fit.and_then(|fit| fit.extra_matrices.get("beta"));
            if let Some(MatrixCell::Finite(beta)) = beta.and_then(|m| m.values.get(position)) {
                results.push(("beta", *beta));
            }
        }
        Ok(Self {
            results,
            titles,
            columns,
            index,
            width,
        })
    }
}

/// `_ms_element_info, element(#) [matrix(name) row equation(name) width(#) nofvlabel nolevel]`:
/// describe one coefficient in `r()`, for commands that draw their own tables.
///
/// Black-box StataNow/SE 19.5: what is wider than `width()` comes in parts, too. The options of
/// tables like `noomitted` or `vsquish` are allowed and change nothing.
fn exec_ms_element_info(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let args = bind_command_line(
        session,
        "[, ELement(string) MATrix(string) EQuation(string) row Width(integer 12) noFVLABel \
         NOLEVel FVWRAP(integer 1) FVWRAPON(string) INDENT(integer 0) noOMITted noEMPTYcells \
         BASElevels ALLBASElevels noVBAR first VSQUISH noLSTRetch NOABBREV CFORMAT(string) \
         NOPVALues markdown compare]",
        rest,
    )?;
    if !matches!(bound(&args, "fvwrapon"), "" | "word" | "width") {
        return Err(opt_err("option fvwrapon() invalid"));
    }
    let chosen = MsChoice::new(session, &args)?;
    let MsChoice {
        titles,
        columns,
        index,
        width,
        results,
        ..
    } = &chosen;
    let (index, width) = (*index, *width);
    let at = |i: usize| &titles.all[columns[i]];
    let column = at(index);
    let refused = |what: &str| {
        let message = format!("_ms_element_info: {what} not supported");
        Err(SessionError::not_implemented(message))
    };
    let is_crossed = column.factors.len() > 1;
    if !bound(&args, "compare").is_empty() {
        return refused("option compare is");
    }
    if column.operator.len() > width {
        return refused("an operator wider than width() is");
    }
    if is_crossed && column.term.contains(['@', '|', '(']) {
        return refused("terms with @, | or functions are");
    }
    let term_pieces = split_ms_term(&column.term, width);
    if column.term.contains('(') && !term_pieces.is_empty() {
        return refused("a function wider than width() is");
    }
    // `r2vs1.g` and `2vs1.g`, which could be in one group with the column.
    let mut near = index.saturating_sub(1)..columns.len().min(index + 2);
    if near.any(|i| at(i).is_contrast()) {
        return refused("contrasts are");
    }

    let follows = index > 0 && column.joins(at(index - 1));
    let is_grouped = follows || index + 1 < columns.len() && at(index + 1).joins(column);
    let operator = match column.operator.as_str() {
        "" if is_grouped && column.is_variable() => "--.",
        operator => operator,
    };
    let note = titles.note(column);

    let labels: Vec<Option<String>> = (column.levels())
        .map(|(factor, level)| titles.label(factor, level))
        .collect();
    let levels: Vec<String> = (column.levels().zip(&labels))
        .map(|((factor, level), label)| {
            (label.clone()).unwrap_or_else(|| titles.aligned(column, factor, level))
        })
        .collect();
    let has_labels = labels.iter().any(Option::is_some);
    let mut level = levels.join(if has_labels { "#" } else { " " });
    let mut level_pieces = split_ms_levels(&levels, has_labels, width);
    if !bound(&args, "nolevel").is_empty() {
        level.clear();
        level_pieces.clear();
    }
    let has_wraps = typed_number(bound(&args, "fvwrap")).is_some_and(|lines| lines > 1.0);
    if has_wraps && has_labels && !level_pieces.is_empty() {
        return refused("labels in several lines are");
    }

    let kind = if is_statistic(&column.term) {
        "function"
    } else if is_crossed {
        "interaction"
    } else if column.is_factor() {
        "factor"
    } else {
        "variable"
    };
    let mut scalars = vec![
        ("skip", 0.0),
        ("first", f64::from(u8::from(!follows))),
        ("k_term", term_pieces.len() as f64),
        ("k_operator", 0.0),
        ("k", levels.len() as f64),
        ("k_level", level_pieces.len() as f64),
        ("k_di", 0.0),
    ];
    if is_crossed {
        scalars.push(("fullfactorial", 0.0));
    }
    scalars.extend(results);
    let mut macros: Vec<(String, String)> = [
        ("type", kind),
        ("note", note),
        ("operator", operator),
        ("level", &level),
        ("term", &column.term),
    ]
    .map(|(name, value)| (name.to_string(), value.to_string()))
    .into();
    for (name, pieces) in [("level", level_pieces), ("term", term_pieces)] {
        let numbered = pieces.into_iter().enumerate();
        macros.extend(numbered.map(|(i, piece)| (format!("{name}{}", i + 1), piece)));
    }
    set_ms_results(session, scalars, macros);
    Ok(())
}

/// A value label in at most `width` columns: a word is cut like a name.
fn cut_label(label: &str, width: usize) -> String {
    if screen_width(label) <= width {
        label.to_string()
    } else if label.contains(' ') || label.chars().count() > 32 {
        fit_cell(label, width, true)
    } else {
        abbreviated_name(label, width)
    }
}

/// The levels of a column if they take `width` columns or more: a label a part, cut to fit, and as
/// many numbers as fit, which are never cut.
fn split_ms_levels(levels: &[String], has_labels: bool, width: usize) -> Vec<String> {
    let total = levels
        .iter()
        .map(|level| screen_width(level) + 1)
        .sum::<usize>();
    if total <= width || !has_labels && levels.len() == 1 {
        return Vec::new();
    }
    if has_labels {
        let mut pieces: Vec<String> = levels
            .iter()
            .map(|level| cut_label(level, width - 1) + "#")
            .collect();
        pieces.last_mut().expect("a level").pop();
        return pieces;
    }
    let mut lines: Vec<String> = Vec::new();
    for level in levels {
        match lines.last_mut() {
            Some(line) if line.len() + 1 + level.len() < width => {
                line.push(' ');
                line.push_str(level);
            }
            _ => lines.push(level.clone()),
        }
    }
    lines
}

/// The parts of a term that is wider than `width`: as many of its variables as fit, or else one of
/// them, and a time-series operator or `c.` before a variable that does not fit is on its own.
/// Black-box Stata 19.5 measures terms in columns of the screen, but finds the marks by bytes.
fn split_ms_term(term: &str, width: usize) -> Vec<String> {
    let is_mark = |c: char| matches!(c, '#' | '@' | '|');
    let mut pieces = Vec::new();
    // No blank follows a function.
    if is_statistic(term) && screen_width(term) == width + 1 {
        return pieces;
    }
    let mut rest = term;
    while screen_width(rest) > width {
        let marks = rest.char_indices().take_while(|(at, _)| *at <= width);
        let last = marks.filter(|(_, c)| is_mark(*c)).last();
        // If the last mark alone is too much, only the first variable goes.
        if let Some((at, _)) = last.filter(|(at, _)| screen_width(&rest[..*at]) < width) {
            pieces.push(rest[..=at].to_string());
            rest = &rest[at + 1..];
            continue;
        }
        let (first, others) = rest.split_at(rest.find(is_mark).unwrap_or(rest.len()));
        let (mark, others) = others.split_at(usize::from(!others.is_empty()));
        rest = others;
        let is_whole = last.is_none() && screen_width(first) < width;
        let dot = first.find('.').filter(|_| !is_whole);
        let (operator, name) = first.split_at(dot.map_or(0, |dot| dot + 1));
        if !operator.is_empty() {
            pieces.push(operator.to_string());
        }
        pieces.push(abbreviated_name(name, width) + mark);
    }
    if !pieces.is_empty() && !rest.is_empty() {
        pieces.push(rest.to_string());
    }
    pieces
}

fn describe_ms_column(
    session: &StataSession,
    rest: &str,
) -> Result<MsDescription<String>, SessionError> {
    let args = bind_command_line(
        session,
        "[, ELement(string) MATrix(string) EQuation(string) row Width(integer 12) \
         INDENT(integer 0) noOMITted noEMPTYcells BASElevels ALLBASElevels noVBAR noLEV first \
         VSQUISH noFVLABEL FVWRAP(string) FVWRAPON(string) noLSTRETCH]",
        rest,
    )?;
    let chosen = MsChoice::new(session, &args)?;
    let indent = " ".repeat(blanks_option(&args, "indent", 0)?);
    let columns = chosen.columns.iter().map(|&i| (i, &chosen.titles.all[i]));
    let columns: Vec<(usize, &MsColumn)> = columns.collect();
    let (mut scalars, macros, lines) =
        describe_ms_title(&chosen.titles, &columns, chosen.index, chosen.width);
    // They come behind the seven counts.
    scalars.splice(7..7, chosen.results);
    let has_no_bar = !bound(&args, "vbar").is_empty();
    let count = lines.len();
    let lines = lines.into_iter().enumerate().map(|(i, (line, end))| {
        // `novbar` is only about the last line.
        let bar = if has_no_bar && i + 1 == count {
            ""
        } else {
            "|"
        };
        format!("{indent}{line:>0$}{end}{bar}", chosen.width + 1 - end.len())
    });
    Ok((scalars, macros, lines.collect()))
}

/// The title of `columns[index]`, one of the `columns` of an equation with their positions, with
/// names of at most `width` characters.
fn describe_ms_title(
    titles: &MsTitles,
    columns: &[(usize, &MsColumn)],
    index: usize,
    width: usize,
) -> MsDescription<MsLine> {
    let &MsTitles {
        session,
        args,
        ref all,
        ref names,
        shows_all,
        ref model,
        ..
    } = titles;
    let given = |name: &str| !bound(args, name).is_empty();
    let knows_bases = || matches!(names, NameNotes::Known(_));
    let column = columns[index].1;
    let show_bases = given("allbaselevels") || given("baselevels");
    let note = |c: &MsColumn| titles.note(c);
    let shows_level = |c: &MsColumn| shows_all.filter(|_| c.levels().next().is_some());
    let hidden = |c: &MsColumn| match note(c) {
        note if shows_level(c).is_some() => shows_level(c) == Some(false) && !note.is_empty(),
        "(base)" => {
            // `baselevels` shows the base cell of an interaction without main effects.
            let is_alone =
                || c.is_all_base() && !c.factors.iter().any(|f| titles.has_main_effect(f));
            !(given("allbaselevels") || given("baselevels") && (c.is_factor() || is_alone()))
        }
        "(omitted)" => !c.is_factor() && given("omitted"),
        "(empty)" => !c.is_factor() && given("emptycells"),
        _ => false,
    };
    let label = |factor: &MsFactor, level: &str| titles.label(factor, level);
    let has_labels = |c: &MsColumn| c.levels().any(|(name, level)| label(name, level).is_some());
    let is_labeled = |c: &MsColumn| {
        let dataset = session.dataset();
        let variable = dataset.variable(&c.factors[0].name);
        let labels = variable.and_then(|v| v.value_label_name.as_ref());
        labels.is_some_and(|labels| dataset.value_labels().contains_key(labels))
            && model.contains(&c.factors[0].name)
            && !given("fvlabel")
    };

    // A factor variable with a single level to show, here or in interactions, and whether that
    // takes one line.
    let shows_one = |c: &MsColumn| {
        if !c.is_factor() || show_bases {
            return false;
        }
        let MsFactor { name, ts_op, .. } = &c.factors[0];
        let mut levels: Vec<&str> = Vec::new();
        for other in all
            .iter()
            .filter(|other| !other.is_factor() || shows_all.is_some() || !hidden(other))
        {
            let same = |f: &&MsFactor| f.name == *name && f.ts_op == *ts_op;
            for factor in other.factors.iter().filter(same) {
                if let MsFactorKind::Factor { level, .. } = &factor.kind
                    && (other.is_factor() || factor.status_rank() != 2 || !knows_bases())
                    && !levels.contains(&level.as_str())
                {
                    levels.push(level);
                }
            }
            if levels.len() > 1 {
                return false;
            }
        }
        // `2015.year` is too long for that.
        levels.iter().all(|level| level.len() <= 3)
    };
    let is_wide = width >= 12;
    // `L.group` always has a heading.
    let one_line =
        |c: &MsColumn| is_wide && c.factors[0].ts_op.is_empty() && shows_one(c) && !is_labeled(c);
    let same_term = |c: &MsColumn| c.is_factor() == column.is_factor() && c.term == column.term;
    let before = &columns[..index];
    let is_joined = |i: usize| i > 0 && i < columns.len() && columns[i].1.joins(columns[i - 1].1);
    let is_grouped = is_joined(index) || is_joined(index + 1);
    let neighbor_has_operator = is_grouped && column.is_variable();
    let has_heading = |c: &MsColumn| {
        c.factors.len() > 1 || (c.is_factor() && !one_line(c)) || !c.operator.is_empty()
    };
    let is_dropped = |c: &MsColumn| match note(c) {
        _ if shows_level(c).is_some() => hidden(c),
        "(omitted)" => given("omitted"),
        "(empty)" => given("emptycells"),
        _ => false,
    };
    // In a table a heading that was hidden with its row comes with the next one.
    let is_absent = |c: &MsColumn| hidden(c) || (titles.is_table && is_dropped(c));
    let term_before = before.iter().rev().take_while(|(_, c)| same_term(c));
    let mut shown_before = term_before.map(|(_, c)| !titles.is_table || !is_absent(c));
    let follows = is_joined(index) && shown_before.any(|is_shown| is_shown);
    let single = is_wide && shows_one(column);
    let starts = if follows {
        single && !hidden(column) && (one_line(column) || index > 1)
    } else {
        true
    };
    let last_shown = (before.iter().rev()).map(|(_, c)| *c).find(|c| {
        // In the parts of a table a hidden level still counts for the blank line.
        let is_absent = is_absent(c) && shows_level(c).is_none();
        !(is_absent || (follows && starts && same_term(c)))
    });
    // `var(e.y)` follows without a blank line. What comes behind it has one, but not `/lnsig`.
    let is_behind =
        |c: &MsColumn| is_statistic(&c.term) && !column.term.starts_with('/') && !one_line(column);
    let is_apart = !is_statistic(&column.term)
        && last_shown.is_some_and(|c| {
            has_heading(column)
                || (neighbor_has_operator && !same_term(c))
                || is_behind(c)
                || (has_heading(c) && !shows_one(c))
        });
    let note = note(column);
    let is_hidden = hidden(column) || is_dropped(column);
    let skip =
        !given("vsquish") && (starts && is_apart || given("first") && index > 0 && !is_hidden);
    let first = starts && !(index > 0 && hidden(column) && one_line(column));

    let one_line = one_line(column);
    let labels: Vec<Option<String>> = (column.levels())
        .map(|(factor, level)| label(factor, level))
        .collect();
    let levels: Vec<String> = (column.levels().zip(&labels))
        .map(|((factor, level), label)| {
            (label.clone()).unwrap_or_else(|| titles.aligned(column, factor, level))
        })
        .collect();
    let separator = if has_labels(column) { "#" } else { "" };
    let (level, term) = if one_line {
        (
            String::new(),
            format!("{}.{}", levels.concat(), column.term),
        )
    } else if given("lev") {
        (String::new(), column.term.clone())
    } else {
        let between = if separator.is_empty() { " " } else { separator };
        (levels.join(between), column.term.clone())
    };
    let operator = if column.operator.is_empty() && neighbor_has_operator && !column.is_factor() {
        "--.".to_string()
    } else {
        column.operator.clone()
    };

    // Names and labels that are too wide for the title column.
    let pieces = match one_line {
        true if screen_width(&term) > width => vec![abbreviated_name(&term, width)],
        true => Vec::new(),
        false => split_ms_term(&term, width),
    };
    let level_pieces = match level.is_empty() {
        true => Vec::new(),
        false => split_ms_levels(&levels, has_labels(column), width),
    };

    let mut scalars = vec![
        ("skip", f64::from(u8::from(skip))),
        ("first", f64::from(u8::from(first))),
        ("k_term", pieces.len() as f64),
        ("k_operator", 0.0),
        ("k", if one_line { 0.0 } else { levels.len() as f64 }),
        ("k_level", level_pieces.len() as f64),
        ("k_di", 0.0),
    ];
    let kind = if is_statistic(&column.term) {
        "function"
    } else if column.factors.len() > 1 {
        scalars.push(("fullfactorial", 0.0));
        "interaction"
    } else if column.is_factor() {
        "factor"
    } else {
        "variable"
    };
    scalars.push(("output", f64::from(u8::from(!is_hidden))));

    let mut lines: Vec<MsLine> = Vec::new();
    if !is_hidden {
        let heading = if pieces.is_empty() {
            &[term.clone()][..]
        } else {
            &pieces
        };
        if skip {
            lines.push((String::new(), " "));
        }
        let ends = if is_statistic(&column.term) {
            ["", ""]
        } else {
            [" ", "#"]
        };
        let has_level = !one_line && column.levels().next().is_some();
        if first || (!has_level && operator.is_empty()) {
            let count = heading.len();
            let heading = heading.iter().enumerate();
            lines.extend(heading.map(|(i, line)| ms_line(line, i + 1 == count, ends)));
        }
        let whole_level = if level_pieces.is_empty() {
            std::slice::from_ref(&level)
        } else {
            &level_pieces
        };
        let count = whole_level.len();
        let whole_level = whole_level
            .iter()
            .enumerate()
            .filter(|(_, line)| !line.is_empty());
        lines.extend(whole_level.map(|(i, line)| ms_line(line, i + 1 == count, ["  ", " #"])));
        if !operator.is_empty() {
            lines.push((operator.clone(), " "));
        }
    }

    let mut macros: Vec<(String, String)> = vec![
        ("type".into(), kind.into()),
        ("note".into(), note.into()),
        ("operator".into(), operator),
        ("level".into(), level),
        ("term".into(), term),
    ];
    for (name, pieces) in [("level", level_pieces), ("term", pieces)] {
        let numbered = pieces.into_iter().enumerate();
        macros.extend(numbered.map(|(i, piece)| (format!("{name}{}", i + 1), piece)));
    }
    (scalars, macros, lines)
}

/// `_matrix_table A [, formats(fmtlist) notitles linesize(#) center ...]`: draw the matrix `A`
/// like a table of coefficients, for commands that draw their own tables.
///
/// Black-box StataNow/SE 19.5: `s()` has the widths of the first column and of the last part of
/// the table; an error leaves it alone. A column is as wide as its format and its title. The first
/// one is as wide as the longest row title if the table then fits, or else 12 characters wide, as
/// with `nolstretch`.
fn exec_matrix_table(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (lines, widths) = matrix_table(session, rest)?;
    for line in lines {
        session.write_smcl(&(line + "\n"), false);
    }
    let s = session.s_returns_mut();
    s.clear();
    for (name, width) in widths {
        s.set_macro(name, width.to_string());
    }
    Ok(())
}

type MatrixTable = (Vec<String>, [(&'static str, usize); 2]);

/// A row title of `_matrix_table`, `None` for a rule: the text, what follows it up to the bar
/// (nothing is known for equations, which stand on the left), and the row of the matrix whose
/// values, or the note instead of them, are on the line.
type TableRow = Option<(String, Option<&'static str>, Option<(usize, String)>)>;

/// The row titles of a matrix, with names of at most `width` characters.
fn matrix_table_rows(
    titles: &MsTitles,
    stripes: &[(String, String)],
    width: usize,
) -> Result<Vec<TableRow>, SessionError> {
    let args = titles.args;
    let lines = whole_number(bound(args, "fvwrap")).unwrap_or(1);
    let wraps = bound(args, "fvwrapon").starts_with("wi") || lines > 1;
    let all: Vec<(usize, &MsColumn)> = titles.all.iter().enumerate().collect();
    let mut rows = Vec::new();
    for block in all.chunk_by(|a, b| ms_equation(&stripes[a.0]) == ms_equation(&stripes[b.0])) {
        if !rows.is_empty() {
            rows.push(None);
        }
        let equation = ms_equation(&stripes[block[0].0]);
        if !equation.is_empty() {
            rows.push(Some((equation.to_string(), None, None)));
        }
        // A row that is not shown leaves its blank line to the next one, but not to the first.
        let (mut is_first, mut is_owed) = (true, false);
        for (index, &(row, column)) in block.iter().enumerate() {
            let (scalars, macros, mut lines) = describe_ms_title(titles, block, index, width);
            if lines.is_empty() {
                let is_part = titles.shows_all.is_some() && column.levels().next().is_some();
                is_owed |= !is_first && !is_part && scalars.contains(&("first", 1.0));
                continue;
            }
            let is_blank = lines[0].0.is_empty();
            if is_first && is_blank {
                lines.remove(0);
            } else if is_owed && !is_blank && bound(args, "vsquish").is_empty() {
                lines.insert(0, (String::new(), " "));
            }
            (is_first, is_owed) = (false, false);
            if wraps && macros.iter().any(|(name, _)| name == "level1") {
                let message = "fvwrap() and fvwrapon() are not supported for labels that are cut";
                return Err(opt_err(message));
            }
            let count = lines.len();
            let note = macros.into_iter().find(|(name, _)| name == "note");
            let note = note.map(|(_, note)| note).unwrap_or_default();
            for (i, (line, end)) in lines.into_iter().enumerate() {
                let values = (i + 1 == count).then(|| (row, note.clone()));
                rows.push(Some((line, Some(end), values)));
            }
        }
    }
    Ok(rows)
}

/// A number without a fraction, also typed as `80.0` or `8e1`.
fn whole_number(typed: &str) -> Option<usize> {
    let number: f64 = typed.trim().parse().ok()?;
    (number >= 0.0 && number.fract() == 0.0).then_some(number as usize)
}

fn matrix_table(session: &StataSession, rest: &str) -> Result<MatrixTable, SessionError> {
    let args = bind_command_line(
        session,
        "[anything] [, FORMATs(string asis) noTITLEs LINESIZE(string) CENTER CMDEXTRAS \
         noOMITted noEMPTYcells BASElevels ALLBASElevels VSQUISH noFVLABel FVWRAP(string) \
         FVWRAPON(string) noLSTRETCH CNSReport]",
        rest,
    )?;
    let linesize = match bound(&args, "linesize").trim() {
        "" => None,
        typed => {
            let fail = |rc, why| SessionError::runtime(rc, format!("linesize() invalid -- {why}"));
            let size: Result<f64, _> = typed.parse();
            let size = size.map_err(|_| fail(121, "invalid numlist"))?;
            if !(40.0..=255.0).contains(&size) {
                return Err(fail(125, "invalid number, outside of allowed range"));
            }
            Some(whole_number(typed).ok_or_else(|| fail(126, "invalid numlist has a fraction"))?)
        }
    };
    let given = |name: &str| !bound(&args, name).is_empty();
    let lines = bound(&args, "fvwrap");
    if !lines.is_empty() && whole_number(lines).is_none() {
        return Err(opt_err("option fvwrap() invalid"));
    }
    let on = bound(&args, "fvwrapon");
    if !on.is_empty() && (on.len() < 2 || !["word", "width"].iter().any(|w| w.starts_with(on))) {
        return Err(opt_err("option fvwrapon() invalid"));
    }

    let name = bound(&args, "anything").trim();
    if name.is_empty() {
        return Err(SessionError::runtime(100, "matrix name required"));
    }
    if name.starts_with("e(") || name.starts_with("r(") {
        return Err(opt_err(format!("matrix {name} not allowed")));
    }
    if !name.split_whitespace().all(is_valid_stata_name) {
        return Err(SessionError::runtime(3300, format!("{name} invalid name")));
    }
    let matrix = (session
        .matrix(name)
        .filter(|matrix| matrix.rows * matrix.cols > 0))
    .ok_or_else(|| opt_err("matrix required"))?;
    let mut formats = Vec::new();
    for typed in split_top_level_words(bound(&args, "formats")) {
        let format = match strip_enclosing_quotes(&typed) {
            "" => "%9.0g",
            format => format,
        };
        let parsed = parse_display_format(format)
            .filter(|parsed| !matches!(parsed, DisplayFormat::Str { .. }))
            .ok_or_else(|| opt_err("invalid numeric format"))?;
        formats.push((format.to_string(), display_width(&parsed)));
    }
    formats.resize_with(matrix.cols.max(formats.len()), || ("%9.0g".to_string(), 9));
    let length = |text: &str| text.chars().count();

    let column_titles: Vec<(&str, &str)> = (matrix.col_stripes.iter())
        .map(|stripe| match (ms_equation(stripe), stripe.1.as_str()) {
            ("/", name) => ("/", name.trim_start_matches('/')),
            title => title,
        })
        .collect();
    // Every part of a table starts with the first format.
    let widths_from = |start: usize| -> Vec<usize> {
        (column_titles[start..].iter().zip(&formats))
            .map(|((equation, name), format)| length(equation).max(length(name)).max(format.1) + 2)
            .collect()
    };

    let (narrow, wide) = (13, 2_501);
    let stripes = &matrix.row_stripes[..];
    let titles = MsTitles::new(session, &args, (stripes, matrix.notes.rows.clone()), true);
    let all_rows = matrix_table_rows(&titles, stripes, wide - 1)?;
    // With one of these options Stata does not count the names of equations.
    let row_options = [
        "omitted",
        "emptycells",
        "baselevels",
        "allbaselevels",
        "vsquish",
    ];
    let counts_equations = !row_options.into_iter().any(given);
    let needed = |rows: &[TableRow]| {
        let titles = (rows.iter().flatten()).filter(|title| counts_equations || title.1.is_some());
        let widths =
            titles.map(|(text, end, _)| length(text) + end.unwrap_or_default().len().max(1));
        widths.max().unwrap_or(0).max(narrow)
    };
    let needed_width = needed(&all_rows);
    // Stata makes the first column narrower for a table that then fits in the line, but never for
    // one that fits in 80 characters.
    let space = match linesize.unwrap_or(session.linesize()) {
        ..80 => 78,
        space => space - 1,
    };
    let limit = |total: usize| match given("lstretch") {
        true => narrow,
        false => space.saturating_sub(total).max(narrow),
    };
    let linesize = linesize.unwrap_or(usize::MAX);
    let cut_rows = |limit: usize| {
        let rows = matrix_table_rows(&titles, stripes, limit - 1)?;
        let width = needed(&rows).min(limit);
        Ok::<_, SessionError>((rows, width))
    };

    let center = |text: &str, width: usize| {
        let spare = width.saturating_sub(length(text));
        let (left, right) = (spare.div_ceil(2), spare / 2);
        format!("{:left$}{text}{:right$}", "", "")
    };
    let mut lines = Vec::new();
    let mut start = 0;
    let (mut width_col1, mut width) = (0, 0);
    while start < matrix.cols {
        let widths = widths_from(start);
        let total = |count: usize| widths[..count].iter().sum::<usize>();
        let most = (1..=widths.len()).take_while(|&count| narrow + total(count) <= linesize);
        let fits = |&count: &usize| {
            let total = total(count);
            let limit = limit(total);
            needed_width.min(limit) + total <= linesize
                || needed_width > limit
                    && cut_rows(limit).is_ok_and(|(_, width)| width + total <= linesize)
        };
        let fits = (1..=most.count()).rev().find(fits).unwrap_or(0);
        // Stata shows at least two columns, and starts again at the second of them if they are
        // too wide.
        let end = start + fits.max(2);
        if end > matrix.cols && fits == 0 {
            return Err(SessionError::runtime(3300, "linesize() too small"));
        }
        let end = end.min(matrix.cols);
        let columns = start..end;
        let total = total(end - start);
        let widths = &widths[..end - start];
        let cut;
        let mut rows = &all_rows;
        width_col1 = needed_width;
        if needed_width > limit(total) {
            cut = cut_rows(limit(total))?;
            (rows, width_col1) = (&cut.0, cut.1);
        }
        width = width_col1 + total;
        if start > 0 {
            lines.push(String::new());
        }
        let rule = format!(
            "{}+{}",
            "-".repeat(width_col1),
            "-".repeat(width - width_col1 - 1)
        );
        if !given("titles") {
            lines.push("-".repeat(width));
            let heading = |titles: &[(&str, &str)], pick: fn(&(&str, &str)) -> String| {
                let cells = titles.iter().zip(widths).enumerate();
                let cells = cells.map(|(j, (title, width))| {
                    let width = width - usize::from(j == 0);
                    if given("center") {
                        center(&pick(title), width)
                    } else {
                        format!("{:>width$}", pick(title))
                    }
                });
                format!("{:width_col1$}|{}", "", cells.collect::<String>())
            };
            let titles = &column_titles[columns.clone()];
            if let Some(last) = titles.iter().rposition(|title| !title.0.is_empty()) {
                lines.push(heading(&titles[..=last], |title| title.0.to_string()));
            }
            lines.push(heading(titles, |title| title.1.to_string()));
        }
        lines.push(rule.clone());
        for row in rows {
            let Some((text, end, values)) = row else {
                lines.push(rule.clone());
                continue;
            };
            let title = match end {
                Some(end) => format!("{text:>0$}{end}", width_col1 - end.len()),
                None => format!("{:width_col1$}", squeeze(text, width_col1 - 1)),
            };
            let mut line = format!("{title}|");
            // The marks of SMCL count for the widths, and the values stay in their columns, but for
            // the first one.
            let is_marked = title.contains('{');
            if values.is_some() && is_marked {
                line += &format!("{{col {}}}", width_col1 + 1);
            }
            match values {
                Some((row, note)) if note.is_empty() => {
                    let (mut place, mut is_behind_gap) = (width_col1 + 1, false);
                    for (j, column) in columns.clone().enumerate() {
                        let (format, format_width) = &formats[j];
                        let start = place;
                        place += widths[j] - usize::from(j == 0);
                        let value = match matrix.values[row * matrix.cols + column] {
                            MatrixCell::Finite(value) => StataNum::Finite(value),
                            // `r(table)` has it where a statistic does not apply.
                            MatrixCell::Missing(StataMissing::B) => {
                                is_behind_gap = true;
                                continue;
                            }
                            MatrixCell::Missing(tag) => StataNum::Missing(tag),
                        };
                        let mut value = format_display(value, format).unwrap_or_default();
                        // `1.0e+12` has a place for its sign, as `display` shows it in Stata.
                        if value.len() >= *format_width
                            && value.starts_with(|c: char| c.is_ascii_digit())
                            && value.contains('e')
                            && !format.starts_with("%-")
                            && !format.starts_with("%t")
                        {
                            value.insert(0, ' ');
                        }
                        let mut blanks = widths[j] - format_width - usize::from(j == 0);
                        // Behind a gap a value is in its place, however wide those before it are.
                        match std::mem::take(&mut is_behind_gap) {
                            true if is_marked => line += &format!("{{col {}}}", start + 1),
                            true => line = format!("{line:start$}"),
                            false => blanks += usize::from(is_marked && j == 1),
                        }
                        line += &format!("{:blanks$}{value:>format_width$}", "");
                    }
                }
                Some((_, note)) if given("center") => {
                    line += &format!("  {}", center(note, widths[0] - 3));
                }
                Some((_, note)) => line += &format!("  {note}"),
                None => {}
            }
            lines.push(line);
        }
        lines.push("-".repeat(width));
        start = if fits < 2 { start + 1 } else { end };
    }
    Ok((lines, [("width", width), ("width_col1", width_col1)]))
}

// ---------------------------------------------------------------------------------------------
// loneway
// ---------------------------------------------------------------------------------------------

/// One-way analysis of variance of `y` over groups, as `loneway` reports it.
struct OneWay {
    /// Observations, sum of weights, groups.
    n: f64,
    sum_w: f64,
    k: f64,
    /// Sums of squares, squared weights and cubed weights of the groups.
    ss_between: f64,
    ss_within: f64,
    w2: f64,
    w3: f64,
    balanced: bool,
}

impl OneWay {
    fn new(rows: &[(usize, f64, f64)], k: usize) -> Self {
        let mut groups = vec![(0.0f64, 0.0f64, 0usize); k];
        for &(g, y, w) in rows {
            let group = &mut groups[g];
            group.0 += w;
            group.1 += w * y;
            group.2 += 1;
        }
        let sum_w: f64 = groups.iter().map(|g| g.0).sum();
        let mean = groups.iter().map(|g| g.1).sum::<f64>() / sum_w;
        let squared = |d: f64| d * d;
        Self {
            n: rows.len() as f64,
            sum_w,
            k: k as f64,
            ss_between: groups.iter().map(|g| g.0 * squared(g.1 / g.0 - mean)).sum(),
            ss_within: rows
                .iter()
                .map(|&(g, y, w)| w * squared(y - groups[g].1 / groups[g].0))
                .sum(),
            w2: groups.iter().map(|g| g.0.powi(2)).sum(),
            w3: groups.iter().map(|g| g.0.powi(3)).sum(),
            balanced: groups.iter().all(|g| g.2 == groups[0].2),
        }
    }

    fn df_between(&self) -> f64 {
        self.k - 1.0
    }

    fn df_within(&self) -> f64 {
        self.n - self.k
    }

    /// Mean squares, scaled so that the weights sum to the number of observations.
    fn ms_between(&self) -> f64 {
        self.ss_between * (self.n / self.sum_w) / self.df_between()
    }

    fn ms_within(&self) -> f64 {
        self.ss_within * (self.n / self.sum_w) / self.df_within()
    }

    /// The group size that stands for unequal groups.
    fn group_size(&self) -> f64 {
        (self.sum_w - self.w2 / self.sum_w) / self.df_between()
    }

    /// Intraclass correlation when the F statistic is judged against `reference`.
    fn correlation(&self, reference: f64) -> f64 {
        let f = self.ms_between() / self.ms_within();
        (f - reference) / (self.group_size().mul_add(reference, f) - reference)
    }

    /// Asymptotic standard error of the intraclass correlation `rho`.
    fn correlation_se(&self, rho: f64) -> f64 {
        let g = self.group_size();
        let within = (rho * (g - 1.0) + 1.0).powi(2) / self.df_within();
        let unequal = self.w2 - 2.0 * self.w3 / self.n + (self.w2 / self.n).powi(2);
        let between = (self.df_between() * (1.0 - rho) * (rho * (2.0 * g - 1.0) + 1.0)
            + rho * rho * unequal)
            / self.df_between().powi(2);
        (2.0 * ((1.0 - rho) / g).powi(2) * (within + between)).sqrt()
    }
}

/// `loneway y group [if] [in] [aweight] [, mean median exact level(#)]`: one-way analysis of
/// variance with the intraclass correlation, its standard error and confidence interval, and
/// the estimated reliability of a group mean.
///
/// Black-box StataNow/SE 19.5: `exact` needs equal group sizes (r(105), with every result but
/// the interval in `r()`), and weights, `mean` and `median` leave the asymptotic standard error
/// and interval missing. Any other error leaves `r()` empty.
fn exec_loneway(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let unequal =
        analyze_one_way(session, rest).inspect_err(|_| session.r_returns_mut().clear())?;
    if unequal {
        let message = "exact confidence intervals require equal group sizes";
        return Err(SessionError::runtime(105, message));
    }
    Ok(())
}

/// The work of [`exec_loneway`]: `true` when unequal groups ruled out the `exact` interval.
fn analyze_one_way(session: &mut StataSession, rest: &str) -> Result<bool, SessionError> {
    let args = bind_command_line(
        session,
        "varlist(min=2 max=2) [if] [in] [aweight] \
         [, MEAn MEDian EXact Level(cilevel) Quiet Long]",
        rest,
    )?;
    let given = |name: &str| !bound(&args, name).is_empty();
    let (mean, median, exact) = (given("mean"), given("median"), given("exact"));
    let weighted = given("weight");
    if mean && median {
        let message = "options mean and median may not be combined";
        return Err(SessionError::runtime(105, message));
    }
    if exact && weighted {
        return Err(SessionError::runtime(135, "weights not allowed with exact"));
    }
    let level: f64 = bound(&args, "level").parse().unwrap_or(95.0);
    let mut names = bound(&args, "varlist").split_whitespace();
    let (y_name, group_name) = (
        names.next().unwrap_or_default(),
        names.next().unwrap_or_default(),
    );

    // The observations in use: (group, y, weight).
    let mut group_ids: std::collections::HashMap<Vec<u8>, usize> = std::collections::HashMap::new();
    let mut rows: Vec<(usize, f64, f64)> = Vec::new();
    {
        let selection = base_mark_selection(
            session,
            bound(&args, "if"),
            bound(&args, "in"),
            "",
            "",
            false,
            false,
        )?;
        let weight = weighted
            .then(|| parse_expr(bound(&args, "exp").trim().trim_start_matches('=')))
            .transpose()?;
        let column = |name: &str| {
            session
                .dataset()
                .variable(name)
                .map(StataVariable::data)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
        };
        let (y, group) = (column(y_name)?, column(group_name)?);
        if y.storage_type().is_string() {
            let message = format!("'{y_name}' found where numeric variable expected");
            return Err(SessionError::runtime(7, message));
        }
        selection.try_for_each_row(|row| {
            let weight = match &weight {
                None => 1.0,
                Some(exp) => match eval_expr(exp, session, Some(row))?.as_num()? {
                    StataNum::Finite(w) if w > 0.0 => w,
                    _ => return Ok(()),
                },
            };
            let (Some(StataNum::Finite(y)), Some(value)) = (y.get_num(row), group.get(row)) else {
                return Ok(());
            };
            if value.is_missing() {
                return Ok(());
            }
            let key = match (value.as_bytes_if_string(), group.get_num(row)) {
                (Some(bytes), _) => bytes.to_vec(),
                (None, Some(StataNum::Finite(v))) => (v + 0.0).to_le_bytes().to_vec(),
                _ => return Ok(()),
            };
            let next = group_ids.len();
            let id = *group_ids.entry(key).or_insert(next);
            rows.push((id, y, weight));
            Ok::<(), SessionError>(())
        })?;
    }

    let quantile = |function: &str, args: &[f64]| -> Result<f64, SessionError> {
        let args: Vec<String> = args.iter().map(|a| format!("{a:?}")).collect();
        match eval_scalar_expr(session, &format!("{function}({})", args.join(",")))? {
            StataScalar::Float(value) => Ok(value),
            _ => Ok(f64::NAN),
        }
    };
    let anova = OneWay::new(&rows, group_ids.len());
    let (df_b, df_w) = (anova.df_between(), anova.df_within());
    let (ms_b, ms_w) = (anova.ms_between(), anova.ms_within());
    let size = anova.group_size();
    let defined = df_b > 0.0 && df_w > 0.0;
    let nan = f64::NAN;
    let reference = if mean {
        df_w / (df_w - 2.0)
    } else if median && defined {
        quantile("invFtail", &[df_b, df_w, 0.5])?
    } else {
        1.0
    };
    let missing_or_zero = |v: f64| if v < 0.0 { 0.0 } else { v };
    // Black-box Stata 19.5: both are 0 when F is below its reference value. That value is
    // negative for `mean` with one degree of freedom, and then the correlation may be too.
    let f = ms_b / ms_w;
    let (rho, reliability) = if !defined || ms_w <= 0.0 || !reference.is_finite() {
        (nan, nan)
    } else if f < reference {
        (0.0, 0.0)
    } else {
        (anova.correlation(reference), (f - reference) / f)
    };
    let sd_within = ms_w.sqrt();
    let sd_between = if defined {
        ((ms_b - ms_w) / size).sqrt()
    } else {
        nan
    };
    let adjusted = mean || median;
    let se = if weighted || adjusted {
        nan
    } else {
        anova.correlation_se(rho)
    };
    let tail = (1.0 - level / 100.0) / 2.0;
    let (mut lb, mut ub) = (nan, nan);
    if exact && defined && anova.balanced {
        let upper = quantile("invFtail", &[df_b, df_w, tail])?;
        let lower = quantile("invFtail", &[df_b, df_w, 1.0 - tail])?;
        lb = missing_or_zero(anova.correlation(upper * reference));
        ub = anova.correlation(lower * reference);
    } else if !exact {
        let half = quantile("invnormal", &[1.0 - tail])? * se;
        lb = missing_or_zero(rho - half);
        ub = rho + half;
    }

    if !given("quiet") {
        let p = if defined && ms_w > 0.0 {
            quantile("Ftail", &[df_b, df_w, ms_b / ms_w])?
        } else {
            nan
        };
        for line in loneway_table(&anova, [y_name, group_name], p, level, [rho, se, lb, ub]) {
            session.write_output_line(&line);
        }
        for (label, value) in [
            (format!("Estimated SD of {group_name} effect"), sd_between),
            (format!("Estimated SD within {group_name}"), sd_within),
            (
                format!("Est. reliability of a {group_name} mean"),
                reliability,
            ),
        ] {
            session.write_output_line(&format!("{label:>49} {}", shown(value, 11, 5)));
        }
        session.write_output_line(&format!("{:>42}{size:.2})", "(evaluated at n="));
    }

    let unequal = exact && !anova.balanced;
    let r = session.r_returns_mut();
    r.clear();
    let interval = [("lb", lb), ("ub", ub)];
    let results = [
        ("se", se),
        ("sd_w", sd_within),
        ("sd_b", sd_between),
        ("rho_t", reliability),
        ("rho", rho),
        ("N", if rows.is_empty() { nan } else { anova.n }),
    ];
    for (name, value) in interval
        .iter()
        .skip(if unequal { 2 } else { 0 })
        .chain(&results)
    {
        r.set_scalar(*name, StataScalar::from_f64(*value));
    }
    Ok(unequal)
}

/// `value` in `width` columns with `decimals` decimals, or `.` when it is missing.
fn shown(value: f64, width: usize, decimals: usize) -> String {
    if value.is_finite() {
        format!("{value:>width$.decimals$}")
    } else {
        format!("{:>width$}", ".")
    }
}

/// The analysis-of-variance table and the intraclass correlation line of [`exec_loneway`].
fn loneway_table(
    anova: &OneWay,
    [y, group]: [&str; 2],
    p: f64,
    level: f64,
    correlation: [f64; 4],
) -> Vec<String> {
    let scale = anova.n / anova.sum_w;
    let (between, within) = (anova.ss_between * scale, anova.ss_within * scale);
    let (df_b, df_w) = (anova.df_between(), anova.df_within());
    let rule = "-".repeat(73);
    let row = |source: String, ss: f64, df: f64, tail: String| {
        let ms = shown(ss / df, 13, 5);
        format!("{source:<17}{} {df:>9.0} {ms}{tail}", shown(ss, 14, 5))
    };
    let f = anova.ms_between() / anova.ms_within();
    let ratio = format!("{}{}", shown(f, 11, 2), shown(p, 11, 4));
    let [rho, se, lb, ub] = correlation;
    vec![
        format!("{:>40} {y}", "One-way Analysis of Variance for"),
        String::new(),
        format!("{:>62}{:>11.0}", "Number of obs =", anova.n),
        format!(
            "{:>62}{}",
            "R-squared =",
            shown(between / (between + within), 11, 4)
        ),
        String::new(),
        "    Source                SS         df      MS            F     Prob > F".to_string(),
        rule.clone(),
        row(format!("Between {group}"), between, df_b, ratio),
        row(format!("Within {group}"), within, df_w, String::new()),
        rule,
        row(
            "Total".to_string(),
            between + within,
            df_b + df_w,
            String::new(),
        ),
        String::new(),
        "         Intraclass       Asy.".to_string(),
        format!("         correlation      S.E.       [{level}% conf. interval]"),
        format!("         {}", "-".repeat(48)),
        format!(
            "       {}{}  {} {}",
            shown(rho, 11, 5),
            shown(se, 12, 5),
            shown(lb, 11, 5),
            shown(ub, 11, 5)
        ),
        String::new(),
    ]
}

// ---------------------------------------------------------------------------------------------
// signestimationsample / checkestimationsample
// ---------------------------------------------------------------------------------------------

#[inline]
const fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn fnv1a_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn storage_type_seed(storage: StataStorageType) -> u64 {
    let (tag, width): (u64, u64) = match storage {
        StataStorageType::Byte => (1, 0),
        StataStorageType::Int => (2, 0),
        StataStorageType::Long => (3, 0),
        StataStorageType::Float => (4, 0),
        StataStorageType::Double => (5, 0),
        StataStorageType::Str(w) => (6, u64::from(w)),
        StataStorageType::StrL => (7, 0),
    };
    splitmix64((tag << 24) ^ width ^ 0xcbf2_9ce4_8422_2325)
}

/// Compute an observation-order- and variable-order-independent signature over the rows where
/// `esample` is true for the listed variables, formatted as `"{n}:{k}:{h1}:{h2}"` matching
/// Stata's `signestimationsample` / `checkestimationsample` invariants (value- and
/// storage-type-sensitive, name- and order-invariant, `0:{k}:0:0` when `n == 0`).
fn compute_estimation_signature(
    session: &StataSession,
    esample: &[bool],
    vars: &[String],
) -> Result<String, SessionError> {
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    let active_rows = esample.len().min(n_obs);
    let n_sample = esample[..active_rows].iter().filter(|&&b| b).count();
    let k = vars.len();
    if n_sample == 0 {
        return Ok(format!("0:{k}:0:0"));
    }

    let mut h1: u32 = 0;
    let mut h2: u32 = 0;
    let mut type_seq_hash: u64 = 0x517c_c1b7_2722_0a95;
    for name in vars {
        let Some(var) = ds.variable(name) else {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found"),
            ));
        };
        let col = var.data();
        let type_seed = storage_type_seed(col.storage_type());
        type_seq_hash = splitmix64(type_seq_hash.rotate_left(13) ^ type_seed);
        for (row, &in_sample) in esample[..active_rows].iter().enumerate() {
            if !in_sample {
                continue;
            }
            let cell_hash = match col {
                ColumnData::Byte(_)
                | ColumnData::Int(_)
                | ColumnData::Long(_)
                | ColumnData::Float(_)
                | ColumnData::Double(_) => match col.get_num(row) {
                    Some(StataNum::Finite(v)) => {
                        let bits = if v == 0.0 {
                            0.0f64.to_bits()
                        } else {
                            v.to_bits()
                        };
                        splitmix64(type_seed ^ splitmix64(bits ^ 0x1111_2222_3333_4444))
                    }
                    Some(StataNum::Missing(tag)) => {
                        splitmix64(type_seed ^ splitmix64((tag as u64) ^ 0x5555_6666_7777_8888))
                    }
                    None => splitmix64(type_seed ^ 0x9999_aaaa_bbbb_cccc),
                },
                ColumnData::Str(fixed) => {
                    let bytes = fixed.bytes_at(row);
                    let h = fnv1a_bytes(type_seed ^ (bytes.len() as u64), bytes);
                    splitmix64(h ^ 0x243f_6a88_85a3_08d3)
                }
                ColumnData::StrL(vec) => {
                    let item = &vec[row];
                    let bytes = item.as_bytes();
                    let kind_salt = if item.is_binary() {
                        0x1319_8a2e_0370_7344
                    } else {
                        0xa409_3822_299f_31d0
                    };
                    let h = fnv1a_bytes(type_seed ^ kind_salt ^ (bytes.len() as u64), bytes);
                    splitmix64(h)
                }
            };
            h1 = h1.wrapping_add(cell_hash as u32);
            h2 = h2.wrapping_add((cell_hash >> 32) as u32);
        }
    }
    h1 = h1.wrapping_add(type_seq_hash as u32);
    h2 = h2.wrapping_add((type_seq_hash >> 32) as u32);
    Ok(format!("{n_sample}:{k}:{h1}:{h2}"))
}

fn has_disallowed_sign_qualifier(main: &str) -> bool {
    if main.contains('[') {
        return true;
    }
    if let Ok((_, if_expr, in_range)) = extract_if_in(main)
        && (if_expr.is_some() || in_range.is_some())
    {
        return true;
    }
    for tok in main.split_whitespace() {
        if matches!(tok, "if" | "in" | "using")
            || tok.starts_with("using\"")
            || tok.starts_with("using`\"")
            || tok.starts_with("if(")
            || tok.starts_with("if!")
            || tok.starts_with("if~")
        {
            return true;
        }
    }
    false
}

/// Split `e(datasignaturevars)` on ASCII whitespace ONLY at parenthesis depth 0 so
/// parenthesized multi-level factor specifications such as `i(0 1).g` stay intact.
fn split_top_level_sig_tokens(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in input.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c.is_ascii_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Split an FV token on top-level `#` (outside parentheses so `ib(#2).g` is kept intact).
fn split_fv_hash_pieces(tok: &str) -> Vec<&str> {
    let bytes = tok.as_bytes();
    let mut pieces = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'#' if depth == 0 => {
                if start < i {
                    pieces.push(&tok[start..i]);
                }
                while i < bytes.len() && bytes[i] == b'#' {
                    i += 1;
                }
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if start < bytes.len() {
        pieces.push(&tok[start..]);
    }
    pieces
}

/// Return the `(prefix, varname)` split at the last top-level `.` (outside parentheses) of one
/// FV piece, or `(None, piece)` for a plain variable name.
fn split_fv_piece_dot(piece: &str) -> (Option<&str>, &str) {
    let bytes = piece.as_bytes();
    let mut depth = 0usize;
    let mut last_dot = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 => last_dot = Some(i),
            _ => {}
        }
    }
    match last_dot {
        Some(dot) => (Some(&piece[..dot]), &piece[dot + 1..]),
        None => (None, piece),
    }
}

fn fmt_fv_int_set(set: &std::collections::BTreeSet<i64>) -> String {
    if set.len() == 1 {
        set.iter().next().unwrap().to_string()
    } else {
        let joined = set
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        format!("({joined})")
    }
}

/// Normalize a parsed base for display: Stata suppresses the default positional base `(#1)` when
/// rendering `e(datasignaturevars)` while still retaining `(#1)` during base-conflict checks.
fn display_fv_base(base: Option<&str>) -> Option<&str> {
    base.filter(|b| *b != "(#1)")
}

/// Per-variable merged standalone categorical FV state matching StataNow/SE 19.5
/// `signestimationsample` rendering (`i[levels][b<base>][o<omits>].<var>`).
#[derive(Default)]
struct StandaloneCatState {
    levels: std::collections::BTreeSet<i64>,
    base: Option<String>,
    omits: std::collections::BTreeSet<i64>,
    base_from_first_token: bool,
    seen_any: bool,
}

impl StandaloneCatState {
    fn merge(&mut self, op: &ParsedCatFvOp, var_seen_before_standalone: bool) {
        // Black-box StataNow/SE 19.5: numeric base `bk` joins `self.levels` only when the
        // first token on this factor variable in the varlist carried `bk` (`i2b1.g 3.g` ->
        // `i(1 2 3)b1.g`, `ib1.g 2.g` -> `i(1 2)b1.g`). Later tokens (`2.g i2b1.g`, `i.g ib1.g 2.g`,
        // `2.g#i.h i2b1.g`, `3.g i2b1.g`, `o3.g i2b1.g`) merge `op.lead_levels` without injecting
        // implicit `bk`.
        if !self.seen_any {
            self.seen_any = true;
            if !var_seen_before_standalone {
                self.base_from_first_token = op.base.is_some();
                self.levels.extend(op.levels.iter().copied());
            } else {
                let first_lvls = if !op.lead_levels.is_empty() {
                    &op.lead_levels
                } else {
                    &op.levels
                };
                self.levels.extend(first_lvls.iter().copied());
            }
        } else {
            let next_lvls = if !op.lead_levels.is_empty() {
                &op.lead_levels
            } else {
                &op.levels
            };
            if self.levels.is_empty()
                && !next_lvls.is_empty()
                && self.base_from_first_token
                && let Some(bk) = self.base.as_deref().and_then(|b| b.parse::<i64>().ok())
            {
                self.levels.insert(bk);
            }
            self.levels.extend(next_lvls.iter().copied());
        }
        if let Some(b) = &op.base {
            self.base = Some(b.clone());
        }
        self.omits.extend(op.omits.iter().copied());
    }

    fn render(&self, var_name: &str, propagated_base: Option<&str>) -> String {
        let raw_base = self.base.as_deref().or(propagated_base);
        let effective_base = display_fv_base(raw_base);
        let mut omits = self.omits.clone();
        if let Some(bk) = effective_base.and_then(|b| b.parse::<i64>().ok()) {
            omits.remove(&bk);
        }
        let mut levels = self.levels.clone();
        if !levels.is_empty() {
            levels.extend(omits.iter().copied());
        }
        let mut out = String::from("i");
        if !levels.is_empty() {
            out.push_str(&fmt_fv_int_set(&levels));
        }
        if let Some(b) = effective_base {
            out.push('b');
            out.push_str(b);
        }
        if !omits.is_empty() {
            out.push('o');
            out.push_str(&fmt_fv_int_set(&omits));
        }
        out.push('.');
        out.push_str(var_name);
        out
    }
}

/// Per-variable merged categorical FV state inside one `#` interaction (preserves raw omit
/// order for pairwise zipping and detects Stata's same-variable `#` omit conflicts).
#[derive(Clone)]
struct InteractionCatState {
    levels: std::collections::BTreeSet<i64>,
    base: Option<String>,
    base_from_first_piece: bool,
    omits: std::collections::BTreeSet<i64>,
    omit_raw: Vec<i64>,
}

impl InteractionCatState {
    fn from_op(op: &ParsedCatFvOp) -> Self {
        let levels: std::collections::BTreeSet<i64> = op.levels.iter().copied().collect();
        let omits: std::collections::BTreeSet<i64> = op.omits.iter().copied().collect();
        Self {
            levels,
            base_from_first_piece: op.base.is_some(),
            base: op.base.clone(),
            omits,
            omit_raw: op.last_omit_clause.clone(),
        }
    }

    fn merge_same_var(&mut self, next: &ParsedCatFvOp, var_name: &str) -> Result<(), SessionError> {
        // Black-box StataNow/SE 19.5: inside a `#` interaction on the same variable, any numeric
        // base or omit on LHS marks `prev_marked = true`, and any omit or bare-`b` base on RHS
        // marks `next_marked = true` (`i2b1.g#2o.g` -> r(198), `2o.g#1b1.g` -> ok).
        let prev_marked = !self.omit_raw.is_empty()
            || !self.omits.is_empty()
            || self
                .base
                .as_deref()
                .is_some_and(|b| b.parse::<i64>().is_ok());
        let next_marked = !next.omits.is_empty() || next.bare_b_base;
        if prev_marked && next_marked {
            return Err(SessionError::runtime(
                198,
                format!("invalid interaction on factor variable {var_name}"),
            ));
        }
        let next_lvls = if !next.lead_levels.is_empty() {
            &next.lead_levels
        } else {
            &next.levels
        };
        if self.levels.is_empty()
            && !next_lvls.is_empty()
            && self.base_from_first_piece
            && let Some(bk) = self.base.as_deref().and_then(|b| b.parse::<i64>().ok())
        {
            self.levels.insert(bk);
        }
        if self.levels.is_empty() && !next_lvls.is_empty() && !self.omits.is_empty() {
            self.levels.extend(self.omits.iter().copied());
        }
        self.levels.extend(next_lvls.iter().copied());
        if !self.levels.is_empty() && !next.omits.is_empty() {
            self.levels.extend(next.omits.iter().copied());
        }
        if let Some(b) = &next.base {
            self.base = Some(b.clone());
        }
        // Preserve omits & marked state across unmarked pieces (`i.g#2o.g#2o.g` -> r(198),
        // `i.g#2o.g#1o.h` -> `2o.g#1o.h`, `1.g#2o.g#o7.h` -> `1.g#io7.h 2o.g#io7.h`,
        // `o(0 2).g#i.g#c.x1` -> `i.g#c.x1 i.g#c.x1`). Pure single-variable standalone
        // self-interactions strip omits when reduced to `StandaloneCatState`.
        if !next.omits.is_empty() {
            self.omits.extend(next.omits.iter().copied());
            self.omit_raw = next.last_omit_clause.clone();
        }
        Ok(())
    }

    fn is_whole_factor_omit(&self) -> bool {
        self.levels.is_empty() && !self.omit_raw.is_empty()
    }

    /// Unified omit-cell slot vector for StataNow/SE 19.5 `#` length matching & diagonal zipping:
    /// - Factors with explicit omits (`o2`, `o(5 7)`, `i(1 2)o2`, `i(1 2)o(1 2)`, `2o`) yield their
    ///   raw omit list (`omit_raw`).
    /// - Factors with an explicit numeric base on this token (`ib7`, `1b`, `i(1 2)b2`) yield a
    ///   1-element slot `[bk]`.
    /// - Unmarked factors (`i`, `1`, `i(1 2)`, `ibn`, `ib(first)`, `ib(#2)`) yield `None`.
    fn omit_slots(&self) -> Option<Vec<i64>> {
        if !self.omit_raw.is_empty() {
            Some(self.omit_raw.clone())
        } else {
            self.base
                .as_deref()
                .and_then(|b| b.parse::<i64>().ok())
                .map(|bk| vec![bk])
        }
    }

    fn to_parsed_op(&self) -> ParsedCatFvOp {
        let levels: Vec<i64> = self.levels.iter().copied().collect();
        ParsedCatFvOp {
            lead_levels: levels.clone(),
            levels,
            base: self.base.clone(),
            bare_b_base: false,
            omits: self.omits.iter().copied().collect(),
            last_omit_clause: self.omit_raw.clone(),
        }
    }
}

/// Resolve each token of an estimation-sample varlist (plain vars or factor-variable terms such
/// as `i.g`, `c.x1#i.g`, `i(0 1).g`, `o.g`) into the list of dataset variable names hashed by
/// `compute_estimation_signature`.
///
/// Black-box StataNow/SE 19.5 behavior:
/// - When NO factor-variable term is present, all plain variables are kept verbatim (preserving
///   duplicates such as `y x1 x1` and `y g g`).
/// - When ANY factor-variable term is present, plain/continuous (`c.`/`co.`/`oc.`/`o.`) variables
///   and categorical FV base variables are deduplicated independently in two separate buckets
///   (never cross-deduplicated), with `plain_vars` preceding `cat_vars`.
fn resolve_signature_vars(
    session: &StataSession,
    tokens: &[String],
    reject_fv_string: bool,
) -> Result<Vec<String>, SessionError> {
    let has_any_fv = tokens.iter().any(|t| t.contains('#') || t.contains('.'));
    if !has_any_fv {
        let mut out = Vec::with_capacity(tokens.len());
        for tok in tokens {
            out.push(resolve_var_abbrev(session, tok)?);
        }
        return Ok(out);
    }

    let mut plain_vars = Vec::new();
    let mut cat_vars = Vec::new();
    for tok in tokens {
        let pieces = split_fv_hash_pieces(tok);
        for piece in pieces {
            let (op, raw_name) = split_fv_piece_dot(piece);
            let resolved = resolve_var_abbrev(session, raw_name)?;
            // In StataNow/SE 19.5, only categorical FV pieces reject string variables (r(109));
            // continuous/non-categorical FV pieces (`c.s#i.g`, `o.s`, `co.s`, `oc.s`, `o.s#i.g`)
            // succeed and hash `s` in `plain_vars`.
            let is_categorical_fv = op.is_some_and(|o| !is_non_cat_fv_op(o));
            if reject_fv_string
                && is_categorical_fv
                && session
                    .dataset()
                    .variable(&resolved)
                    .is_some_and(|v| v.data().storage_type().is_string())
            {
                return Err(SessionError::runtime(
                    109,
                    format!("{resolved}: factor variables may not contain string variables"),
                ));
            }
            if is_categorical_fv {
                if !cat_vars.contains(&resolved) {
                    cat_vars.push(resolved);
                }
            } else if !plain_vars.contains(&resolved) {
                plain_vars.push(resolved);
            }
        }
    }
    plain_vars.extend(cat_vars);
    Ok(plain_vars)
}

/// The text Stata 19.5 (black-box) stores for the terms `raw_vars` of a variable list with factor
/// variables, in `e(datasignaturevars)` and in the macros of `syntax`: `1b.g 2.g` is
/// `i(1 2)b1.g`. A term comes with whether it is a main effect of `##`, or an interaction with a
/// base level as its last omitted level. `explicit_bases` are base levels that no term has.
pub(super) fn stored_factor_terms(
    raw_vars: Vec<(String, bool)>,
    mut explicit_bases: std::collections::HashMap<String, String>,
) -> Result<Vec<String>, SessionError> {
    // Two-pass canonicalization matching StataNow/SE 19.5:
    // Pass 1: collect each variable's single agreed explicit base across all standalone and `#`
    // pieces (rejecting conflicting bases with r(198)), and merge standalone categorical tokens
    // per variable into one `StandaloneCatState` at first occurrence.
    for (tok, _) in &raw_vars {
        for piece in split_fv_hash_pieces(tok) {
            if let (Some(op), var_name) = split_fv_piece_dot(piece)
                && let Ok(Some(cat)) = parse_cat_fv_op(op)
                && let Some(base_str) = cat.base
            {
                let key = var_name.to_string();
                if let Some(prev) = explicit_bases.get(&key) {
                    if prev != &base_str {
                        return Err(SessionError::runtime(
                            198,
                            format!("factor variable {var_name} has conflicting base levels"),
                        ));
                    }
                } else {
                    explicit_bases.insert(key, base_str);
                }
            }
        }
    }

    // Canonical factor-tuple key `(sorted_cat_vars, sorted_cont_vars)` for unified interaction
    // cell-set grouping across tokens regardless of factor ordering (`1.g#0.h 0.h#1.g` ->
    // `1.g#0.h`, `c.x2#c.x1#1.g c.x1#c.x2#2.g` -> `1.g#c.x2#c.x1 2.g#c.x2#c.x1`).
    type TupleKey = (Vec<String>, Vec<String>);
    type TupleCell = (Vec<i64>, bool, Vec<bool>);

    struct TupleGroup {
        display_cat_vars: Vec<String>,
        /// `(var_name, raw_fallback)` in first-seen continuous factor order.
        display_cont: Vec<(String, Option<String>)>,
        factor_has_explicit: Vec<bool>,
        factor_has_io_omit: Vec<bool>,
        /// Leading pure whole-factor omit (`i.g#co.x1`) if first token in group.
        leading_whole_omit: Option<Vec<bool>>,
        /// Per-token cell batches `(levels, diag_omitted, whole_omit_factors)`: flattened raw when
        /// `!canonicalize` (preserving single-token duplicates such as `o(2 2).g#co.x1`), and
        /// deduplicated intra-token before cross-token positional `omit_stream` pairing when
        /// `canonicalize` holds (`o(2 2).g#co.x1 o1.g#c.x1` -> `io1.g#c.x1 io2.g#co.x1`).
        token_batches: Vec<Vec<TupleCell>>,
        has_any_token: bool,
        seen_leading_pure_whole: bool,
        whole_cont_omitted: bool,
        first_cell_tok_id: Option<usize>,
        multi_cell_token: bool,
        emitted: bool,
    }

    enum Slot {
        Literal(String),
        /// Pure continuous `#` interaction (`c.x1#c.x2`, `co.x1#co.x2`), deduplicated by sorted
        /// variable multiset with first-seen omit precedence.
        PureCont {
            rendered: String,
            sorted_vars: Vec<String>,
        },
        StandaloneCat(String),
        /// Unified categorical (+ optional continuous) `#` interaction group slot.
        TupleGroupRef(TupleKey),
    }

    let mut standalone_cats: std::collections::HashMap<String, StandaloneCatState> =
        std::collections::HashMap::new();
    let mut seen_cat_vars: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut tuple_groups: std::collections::HashMap<TupleKey, TupleGroup> =
        std::collections::HashMap::new();
    let mut slots: Vec<Slot> = Vec::with_capacity(raw_vars.len());
    for (tok_idx, (tok, from_dh_main)) in raw_vars.into_iter().enumerate() {
        let pieces = split_fv_hash_pieces(&tok);
        if pieces.len() == 1 {
            let (op_opt, var_name) = split_fv_piece_dot(&tok);
            if let Some(op) = op_opt {
                let lower = op.to_ascii_lowercase();
                if is_non_cat_fv_op(op) {
                    let has_omit = lower.contains('o');
                    let rendered = if has_omit && !from_dh_main {
                        format!("o.{var_name}")
                    } else {
                        var_name.to_string()
                    };
                    slots.push(Slot::Literal(rendered));
                } else if let Ok(Some(mut cat)) = parse_cat_fv_op(op) {
                    // Black-box Stata 19.5: `##` strips omits from generated main effects
                    // (`o2.g##c.x1` -> `i.g x1 i.g#c.x1`, `2o.g##c.x1` -> `i2.g x1 2.g#c.x1`).
                    if from_dh_main {
                        cat.omits.clear();
                    }
                    let key = var_name.to_string();
                    let seen_before = !seen_cat_vars.insert(key.clone());
                    if let Some(state) = standalone_cats.get_mut(&key) {
                        state.merge(&cat, seen_before);
                    } else {
                        let mut state = StandaloneCatState::default();
                        state.merge(&cat, seen_before);
                        standalone_cats.insert(key.clone(), state);
                        slots.push(Slot::StandaloneCat(key));
                    }
                } else {
                    slots.push(Slot::Literal(format!("{lower}.{var_name}")));
                }
            } else {
                slots.push(Slot::Literal(tok));
            }
        } else {
            let mut merged_cats: Vec<(String, InteractionCatState)> = Vec::new();
            // `(var_name, piece_had_omit_flag, fallback_raw)` for continuous pieces.
            let mut cont: Vec<(String, bool, Option<String>)> = Vec::new();
            let mut last_piece_was_cont = false;
            for piece in pieces {
                let (op_opt, var_name) = split_fv_piece_dot(piece);
                if let Some(op) = op_opt {
                    if is_non_cat_fv_op(op) {
                        let has_o = op.bytes().any(|b| matches!(b, b'o' | b'O'));
                        cont.push((var_name.to_string(), has_o, None));
                        last_piece_was_cont = true;
                        continue;
                    }
                    if let Ok(Some(parsed)) = parse_cat_fv_op(op) {
                        if let Some((_, existing)) =
                            merged_cats.iter_mut().find(|(vn, _)| vn == var_name)
                        {
                            existing.merge_same_var(&parsed, var_name)?;
                        } else {
                            merged_cats.push((
                                var_name.to_string(),
                                InteractionCatState::from_op(&parsed),
                            ));
                        }
                        last_piece_was_cont = false;
                        continue;
                    }
                }
                cont.push((String::new(), false, Some(piece.to_string())));
                last_piece_was_cont = true;
            }

            // Pure single-variable categorical self-interaction (`i.g#i.g`, `0.g#0.g`,
            // `i(0 1).g#ib2.g`, `ib2.g#i(0 1).g`, `1.g#2.g`, `1.g#o2.g`, `o2.g#ib1.g`, `o(0 2).g#i.g`).
            if cont.is_empty() && merged_cats.len() == 1 {
                let (key, merged) = merged_cats.pop().unwrap();
                let mut as_op = merged.to_parsed_op();
                // Standalone pure self-interactions drop omits (`o2.g#i.g` -> `i.g`, `o(0 2).g#i.g` -> `i.g`).
                as_op.omits.clear();
                as_op.last_omit_clause.clear();
                let seen_before = !seen_cat_vars.insert(key.clone());
                if let Some(state) = standalone_cats.get_mut(&key) {
                    state.merge(&as_op, seen_before);
                } else {
                    let mut state = StandaloneCatState::default();
                    state.merge(&as_op, seen_before);
                    standalone_cats.insert(key.clone(), state);
                    slots.push(Slot::StandaloneCat(key));
                }
                continue;
            }
            for (vn, _) in &merged_cats {
                seen_cat_vars.insert(vn.clone());
            }

            let all_cont_omitted = cont.is_empty()
                || (cont.iter().all(|(_, _, raw)| raw.is_none())
                    && cont.iter().all(|(vn, _, _)| {
                        cont.iter()
                            .any(|(other_vn, has_o, _)| other_vn == vn && *has_o)
                    }));

            // Pure continuous `#` interaction (`c.x1#c.x2`, `co.x1#co.x2`, `c.x1#o.x1`).
            if merged_cats.is_empty() {
                let rendered = cont
                    .iter()
                    .map(|(vn, _, raw)| {
                        if let Some(r) = raw {
                            r.clone()
                        } else if all_cont_omitted {
                            format!("co.{vn}")
                        } else {
                            format!("c.{vn}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("#");
                let mut sorted_vars: Vec<String> = cont
                    .iter()
                    .map(|(vn, _, raw)| raw.clone().unwrap_or_else(|| vn.clone()))
                    .collect();
                sorted_vars.sort();
                slots.push(Slot::PureCont {
                    rendered,
                    sorted_vars,
                });
                continue;
            }

            // Unified omit-slot length check across ALL categorical factors in the `#`
            // interaction (`o(0 2).g#o1.h`, `i(1 2)o2.g#o(5 7).h#c.x1`, `i(1 2)o(1 2).g#ib7.h#c.x1`,
            // `i(1 2)o(1 2).g#2o.h`, `i(1 2)o(1 2).g#i(0 1)o1.h`, `i(1 2)b2.g#o(5 7).h`,
            // `i(1 2)b2.g#i(0 1)o(0 1).h` -> all r(198)).
            let raw_slots_per_cat: Vec<Option<Vec<i64>>> =
                merged_cats.iter().map(|(_, st)| st.omit_slots()).collect();
            let mut omit_slot_len: usize = 0;
            for v in raw_slots_per_cat.iter().flatten() {
                let len = v.len();
                if omit_slot_len == 0 {
                    omit_slot_len = len;
                } else if omit_slot_len.abs_diff(len) > usize::from(from_dh_main) {
                    return Err(SessionError::runtime(
                        198,
                        "factor-variable omit lists must have equal length in interaction",
                    ));
                }
                omit_slot_len = omit_slot_len.min(len);
            }

            // Build order-independent canonical key `(sorted_cat_vars, sorted_cont_vars)` and
            // look up (or create) the unified `TupleGroup`, preserving first-seen display order.
            let mut sorted_cat_vars: Vec<String> =
                merged_cats.iter().map(|(vn, _)| vn.clone()).collect();
            sorted_cat_vars.sort();
            let mut sorted_cont_vars: Vec<String> = cont
                .iter()
                .map(|(vn, _, raw)| raw.clone().unwrap_or_else(|| vn.clone()))
                .collect();
            sorted_cont_vars.sort();
            let tuple_key: TupleKey = (sorted_cat_vars, sorted_cont_vars);

            let is_new_group = !tuple_groups.contains_key(&tuple_key);
            if is_new_group {
                let display_cat_vars: Vec<String> =
                    merged_cats.iter().map(|(vn, _)| vn.clone()).collect();
                let display_cont: Vec<(String, Option<String>)> = cont
                    .iter()
                    .map(|(vn, _, raw)| (vn.clone(), raw.clone()))
                    .collect();
                let k = display_cat_vars.len();
                tuple_groups.insert(
                    tuple_key.clone(),
                    TupleGroup {
                        display_cat_vars,
                        display_cont,
                        factor_has_explicit: vec![false; k],
                        factor_has_io_omit: vec![false; k],
                        leading_whole_omit: None,
                        token_batches: Vec::new(),
                        has_any_token: false,
                        seen_leading_pure_whole: false,
                        whole_cont_omitted: false,
                        first_cell_tok_id: None,
                        multi_cell_token: false,
                        emitted: false,
                    },
                );
                slots.push(Slot::TupleGroupRef(tuple_key.clone()));
            }
            let grp = tuple_groups.get_mut(&tuple_key).unwrap();

            // Permute `merged_cats` and `raw_slots_per_cat` into `grp.display_cat_vars` order.
            let mut ordered_cats: Vec<InteractionCatState> =
                Vec::with_capacity(grp.display_cat_vars.len());
            let mut slots_per_cat: Vec<Option<Vec<i64>>> =
                Vec::with_capacity(grp.display_cat_vars.len());
            for target_var in &grp.display_cat_vars {
                let pos = merged_cats
                    .iter()
                    .position(|(vn, _)| vn == target_var)
                    .unwrap();
                ordered_cats.push(merged_cats[pos].1.clone());
                slots_per_cat.push(raw_slots_per_cat[pos].clone());
            }

            let all_cat_slotted = slots_per_cat.iter().all(Option::is_some);
            let cell_omit_active = all_cont_omitted && all_cat_slotted;
            let any_explicit_level = ordered_cats.iter().any(|st| !st.levels.is_empty());
            let any_slotted = slots_per_cat.iter().any(Option::is_some);

            for (i, st) in ordered_cats.iter().enumerate() {
                if !st.levels.is_empty() {
                    grp.factor_has_explicit[i] = true;
                }
            }

            // Pure whole-factor token (no factor has explicit levels or omit/numeric-base slots,
            // e.g. `i.g#i.h`, `ib(first).g#i.h`, `ibn.g#i.h`, `i.g#c.x1`, `i.g#co.x1`,
            // `i.g#i.h#co.x1`): contributes 0 cells when other tokens supply cells, and records
            // trailing-single-omitted-continuous status + leading-token status when `cells` is empty.
            if !any_explicit_level && !any_slotted {
                let trailing_single_omitted_cont =
                    cont.len() == 1 && all_cont_omitted && last_piece_was_cont;
                if !grp.has_any_token {
                    grp.whole_cont_omitted = trailing_single_omitted_cont;
                    if trailing_single_omitted_cont {
                        grp.leading_whole_omit = Some(vec![true; grp.display_cat_vars.len()]);
                    }
                }
                if grp.token_batches.is_empty() {
                    grp.seen_leading_pure_whole = true;
                }
                grp.has_any_token = true;
                continue;
            }
            grp.has_any_token = true;

            // Build each categorical factor's level list: explicit levels (sorted ascending),
            // else when `any_explicit_level` and a whole-factor has multiple omit clauses
            // (`o2.(b.g#o1.h)`, `2o.g#o2o1.h`, `2.g#o2o1.h`) its sorted union `st.omits`, else
            // omit/numeric-base slots (preserving raw order), else Stata's `0` placeholder.
            let factor_lists: Vec<Vec<i64>> = ordered_cats
                .iter()
                .zip(slots_per_cat.iter())
                .map(|(st, sl)| {
                    if !st.levels.is_empty() {
                        let mut sorted = st.levels.clone();
                        sorted.extend(st.omits.iter().copied());
                        sorted.into_iter().collect()
                    } else if any_explicit_level && !st.omits.is_empty() {
                        st.omits.iter().copied().collect()
                    } else if let Some(sv) = sl {
                        sv.clone()
                    } else {
                        vec![0]
                    }
                })
                .collect();

            // Whole-factor tokens zip pairwise across omit slots; tokens with any explicit level
            // expand a full left-to-right Cartesian product across all categorical factors.
            let rows: Vec<Vec<i64>> = if !any_explicit_level {
                let n = factor_lists.iter().map(Vec::len).max().unwrap_or(1);
                (0..n)
                    .map(|k| {
                        factor_lists
                            .iter()
                            .map(|fl| *fl.get(k).unwrap_or(&fl[0]))
                            .collect()
                    })
                    .collect()
            } else {
                let mut grid: Vec<Vec<i64>> = vec![Vec::new()];
                for fl in &factor_lists {
                    let mut next = Vec::with_capacity(grid.len().saturating_mul(fl.len()));
                    for prefix in &grid {
                        for &lvl in fl {
                            let mut row = prefix.clone();
                            row.push(lvl);
                            next.push(row);
                        }
                    }
                    grid = next;
                }
                grid
            };

            if grp.seen_leading_pure_whole {
                grp.multi_cell_token = true;
            }
            if let Some(first_id) = grp.first_cell_tok_id {
                if first_id != tok_idx {
                    grp.multi_cell_token = true;
                }
            } else {
                grp.first_cell_tok_id = Some(tok_idx);
            }

            let whole_omit_factors: Vec<bool> = ordered_cats
                .iter()
                .map(InteractionCatState::is_whole_factor_omit)
                .collect();
            let mut batch = Vec::with_capacity(rows.len());
            for row in rows {
                let diag_omitted = cell_omit_active
                    && omit_slot_len > 0
                    && (0..omit_slot_len).any(|k| {
                        row.iter()
                            .zip(slots_per_cat.iter())
                            .all(|(&lvl, sl)| matches!(sl, Some(sv) if sv[k] == lvl))
                    });
                batch.push((row, diag_omitted, whole_omit_factors.clone()));
            }
            grp.token_batches.push(batch);
        }
    }

    // Pass 2: render merged standalone categorical states, emit unified factor-tuple cell groups,
    // preserve plain & standalone `o.<var>` duplicates, and deduplicate pure-continuous `#` terms.
    let mut stored_vars: Vec<String> = Vec::with_capacity(slots.len());
    let mut seen_pure_cont: std::collections::HashSet<Vec<String>> =
        std::collections::HashSet::new();
    for slot in slots {
        match slot {
            Slot::StandaloneCat(var_name) => {
                if let Some(state) = standalone_cats.get(&var_name) {
                    let rendered =
                        state.render(&var_name, explicit_bases.get(&var_name).map(String::as_str));
                    stored_vars.push(rendered);
                }
            }
            Slot::PureCont {
                rendered,
                sorted_vars,
            } => {
                if seen_pure_cont.insert(sorted_vars) {
                    stored_vars.push(rendered);
                }
            }
            Slot::TupleGroupRef(tuple_key) => {
                let Some(grp) = tuple_groups.get_mut(&tuple_key) else {
                    continue;
                };
                if grp.emitted {
                    continue;
                }
                grp.emitted = true;
                if grp.token_batches.is_empty() {
                    let mut parts =
                        Vec::with_capacity(grp.display_cat_vars.len() + grp.display_cont.len());
                    for var in &grp.display_cat_vars {
                        let eff_base = explicit_bases.get(var).map(String::as_str);
                        match display_fv_base(eff_base) {
                            Some(b) => parts.push(format!("ib{b}.{var}")),
                            None => parts.push(format!("i.{var}")),
                        }
                    }
                    for (cv, raw_opt) in &grp.display_cont {
                        if let Some(r) = raw_opt {
                            parts.push(r.clone());
                        } else if grp.whole_cont_omitted {
                            parts.push(format!("co.{cv}"));
                        } else {
                            parts.push(format!("c.{cv}"));
                        }
                    }
                    stored_vars.push(parts.join("#"));
                } else {
                    let canonicalize =
                        grp.factor_has_explicit.iter().any(|&x| x) || grp.multi_cell_token;
                    let mut paired: Vec<(Vec<i64>, bool)> = Vec::new();
                    if !canonicalize {
                        for batch in grp.token_batches.drain(..) {
                            for (lvls, is_omitted, whole_omit_factors) in batch {
                                if is_omitted {
                                    for (i, &is_wo) in whole_omit_factors.iter().enumerate() {
                                        if is_wo {
                                            grp.factor_has_io_omit[i] = true;
                                        }
                                    }
                                }
                                paired.push((lvls, is_omitted));
                            }
                        }
                    } else {
                        let mut omit_stream: Vec<(bool, Vec<bool>)> = Vec::new();
                        if let Some(wf) = grp.leading_whole_omit.take() {
                            omit_stream.push((true, wf));
                        }
                        let mut global_seen: std::collections::HashSet<Vec<i64>> =
                            std::collections::HashSet::new();
                        let mut surviving_levels: Vec<Vec<i64>> = Vec::new();
                        for batch in grp.token_batches.drain(..) {
                            let mut batch_seen: std::collections::HashSet<Vec<i64>> =
                                std::collections::HashSet::with_capacity(batch.len());
                            for (lvls, diag_omitted, wf) in batch {
                                if batch_seen.insert(lvls.clone()) {
                                    omit_stream.push((diag_omitted, wf));
                                    if global_seen.insert(lvls.clone()) {
                                        surviving_levels.push(lvls);
                                    }
                                }
                            }
                        }
                        for (idx, lvls) in surviving_levels.into_iter().enumerate() {
                            let (is_omitted, whole_omit_factors) = omit_stream
                                .get(idx)
                                .map(|(o, wf)| (*o, wf.as_slice()))
                                .unwrap_or((false, &[]));
                            if is_omitted {
                                for (i, &is_wo) in whole_omit_factors.iter().enumerate() {
                                    if is_wo {
                                        grp.factor_has_io_omit[i] = true;
                                    }
                                }
                            }
                            paired.push((lvls, is_omitted));
                        }
                        paired.sort_by(|a, b| a.0.cmp(&b.0));
                    }
                    let multi_cell = paired.len() > 1;
                    for (cell_levels, cell_is_omitted) in &paired {
                        let mut parts =
                            Vec::with_capacity(grp.display_cat_vars.len() + grp.display_cont.len());
                        for (i, (var, &lvl)) in grp
                            .display_cat_vars
                            .iter()
                            .zip(cell_levels.iter())
                            .enumerate()
                        {
                            let eff_base = explicit_bases.get(var).map(String::as_str);
                            let num_base = eff_base.and_then(|b| b.parse::<i64>().ok());
                            let base_is_none = eff_base == Some("n");
                            if grp.factor_has_explicit[i] {
                                if multi_cell && num_base == Some(lvl) {
                                    parts.push(format!("{lvl}b.{var}"));
                                } else if multi_cell && base_is_none && *cell_is_omitted {
                                    parts.push(format!("{lvl}bno.{var}"));
                                } else if multi_cell && base_is_none {
                                    parts.push(format!("{lvl}bn.{var}"));
                                } else if *cell_is_omitted {
                                    parts.push(format!("{lvl}o.{var}"));
                                } else {
                                    parts.push(format!("{lvl}.{var}"));
                                }
                            } else if grp.factor_has_io_omit[i] {
                                if num_base == Some(lvl) {
                                    parts.push(format!("ib{lvl}.{var}"));
                                } else if let Some(b) = display_fv_base(eff_base) {
                                    parts.push(format!("io{lvl}b{b}.{var}"));
                                } else {
                                    parts.push(format!("io{lvl}.{var}"));
                                }
                            } else {
                                match display_fv_base(eff_base) {
                                    Some(b) => parts.push(format!("ib{b}.{var}")),
                                    None => parts.push(format!("i.{var}")),
                                }
                            }
                        }
                        for (cv, raw_opt) in &grp.display_cont {
                            if let Some(r) = raw_opt {
                                parts.push(r.clone());
                            } else if *cell_is_omitted {
                                parts.push(format!("co.{cv}"));
                            } else {
                                parts.push(format!("c.{cv}"));
                            }
                        }
                        stored_vars.push(parts.join("#"));
                    }
                }
            }
            Slot::Literal(tok) => {
                stored_vars.push(tok);
            }
        }
    }
    Ok(stored_vars)
}

/// `signestimationsample varlist`: record `e(datasignature)` and `e(datasignaturevars)` for the
/// current estimation sample `e(sample)` (black-box verified against StataNow/SE 19.5).
fn exec_signestimationsample(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let main = main.trim();
    if main.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if has_disallowed_sign_qualifier(main) {
        return Err(SessionError::runtime(
            101,
            "if, in, using, and weights not allowed",
        ));
    }
    let raw_vars = expand_varlist_tagged(
        session,
        main,
        VarlistRules {
            ts: false,
            fv: true,
        },
    )?;
    let opts = opts.trim();
    if !opts.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("option {opts} not allowed"),
        ));
    }
    let stored_vars = stored_factor_terms(raw_vars, Default::default())?;
    let base_vars = resolve_signature_vars(session, &stored_vars, true)?;
    session.materialize_deferred_esample();
    let Some(esample) = session.e_sample().map(<[bool]>::to_vec) else {
        return Err(SessionError::runtime(
            111,
            "estimation sample e(sample) not found",
        ));
    };
    let sig = compute_estimation_signature(session, &esample, &base_vars)?;
    session.r_returns_mut().clear();
    let e = session.e_returns_mut();
    e.set_macro("datasignature", sig);
    e.set_macro("datasignaturevars", stored_vars.join(" "));
    Ok(())
}

/// `checkestimationsample`: verify that the active `e(sample)` and `e(datasignaturevars)` match
/// `e(datasignature)`, returning `r(459)` on mismatch (black-box verified against StataNow/SE 19.5).
fn exec_checkestimationsample(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            101,
            "varlist, if, in, and using not allowed",
        ));
    }
    let opts = opts.trim();
    if !opts.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("option {opts} not allowed"),
        ));
    }
    session.materialize_deferred_esample();
    let Some(esample) = session.e_sample().map(<[bool]>::to_vec) else {
        return Err(SessionError::runtime(
            111,
            "estimation sample e(sample) not found",
        ));
    };
    let Some(expected) = session
        .e_returns()
        .get_macro("datasignature")
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    else {
        return Err(SessionError::runtime(109, "e(datasignature) not found"));
    };
    let raw_tokens = split_top_level_sig_tokens(
        session
            .e_returns()
            .get_macro("datasignaturevars")
            .unwrap_or(""),
    );
    let base_vars = resolve_signature_vars(session, &raw_tokens, false)?;
    session.r_returns_mut().clear();
    let actual = compute_estimation_signature(session, &esample, &base_vars)?;
    if actual != expected {
        return Err(SessionError::runtime(
            459,
            "something that should be true of your estimation sample is not",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::session::StataSession;

    /// `Q.ado` or `Range.ado` of the user runs, and the native command has the lowercase name only.
    #[test]
    fn capitals_run_the_program_of_the_user() {
        for name in ["Q", "Query", "Range", "Snapspan", "Twoway__histogram_gen"] {
            let folder = tempfile::tempdir().unwrap();
            let program = format!("program define {name}\n    global got `0'\nend\n");
            std::fs::write(folder.path().join(format!("{name}.ado")), program).unwrap();
            let mut session = StataSession::new(folder.path());
            session.set_output_enabled(false);
            session.run_script(&format!("{name} a b\n")).unwrap();
            assert_eq!(session.global_macro("got"), Some("a b"), "{name}");
        }
        let mut session = StataSession::new(".");
        let error = session.run_script("Range z 0 1\n").unwrap_err();
        assert_eq!(error.rc(), 199);
    }

    /// Stata cuts the name inside `var(e.long_name)`, by rules of its own.
    #[test]
    fn a_function_wider_than_the_width_is_refused() {
        let mut session = StataSession::new(".");
        let names = "/var(e.long_name) /var(e.y) /cov(e.first,e.second)";
        let matrix = format!("matrix M = J(1, 3, 1)\nmatrix colnames M = {names}\n");
        session.run_script(&matrix).unwrap();
        for (element, width, rc) in [(1, 14, 199), (1, 15, 0), (2, 7, 0), (3, 12, 199)] {
            let options = format!("matrix(M) equation(/) element({element}) width({width})");
            let result = session.run_script(&format!("_ms_element_info, {options}\n"));
            assert_eq!(result.map_or_else(|e| e.rc(), |_| 0), rc, "{options}");
        }
    }

    /// Stata computes the heights with another `r()` than the total.
    #[test]
    fn histogram_weight_with_r_is_refused_for_new_variables() {
        let mut session = StataSession::new(".");
        session.set_output_enabled(false);
        let data = "set obs 9\ngenerate x = _n\nsummarize x\n";
        let call = "twoway__histogram_gen x [fw=round(r(N))]";
        session
            .run_script(&format!("{data}{call}, return\n"))
            .unwrap();
        let script = format!("summarize x\n{call}, gen(h c)\n");
        assert_eq!(session.run_script(&script).unwrap_err().rc(), 199);
        let script =
            "summarize x\ntwoway__histogram_gen x [fw=floor(x)] if x > r(mean), gen(h c)\n";
        session.run_script(script).unwrap();
    }
}
