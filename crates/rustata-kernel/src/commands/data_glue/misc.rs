//! Session and small data-management commands of the data glue:
//!
//! - `set maxvar|memory|mem|max_memory|trace|rmsg|logtype|matastrict|matadebug|matafavor|
//!   niceness|segmentsize|processors` (validated and reflected in `c()`);
//! - `timer clear|on|off|list` (`r(t#)`, `r(nt#)` of each used timer), `sleep` (cancel-aware),
//!   `pause`, `cls`;
//! - `note`/`notes` (`_dta[note0]` counts, `note1...` hold the text), `ds` (`r(varlist)`,
//!   `has()`/`not()`), `clonevar`, `split` (`r(nvars)`, `r(varlist)` macros), `mkmat`,
//!   `tsfill [, full]`, and the classic `table` (`version 16:` and earlier, with `replace`).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use super::{mean_one_percentile, opt_is, select_percentile};
use crate::byte_text::text_to_bytes;
use crate::commands::destring::{Ignored, TextNumbers};
use crate::commands::vars_egen::parse_numlist;
use crate::commands::{
    RowSelection, eval_row_mask, eval_row_selection, extract_if_in, is_reserved_stata_name,
    is_valid_stata_name_syntax, parse_options, resolve_varlist, split_options, split_quoted_tokens,
    unquote_stata_string,
};
use crate::dataset::{
    ColumnData, StataDataset, StataNum, StataStorageType, StataValue, StataVariable,
};
use crate::runtime::expr::{BoundEvalCtx, BoundNumExpr, eval_expr, eval_scalar_expr, parse_expr};
use crate::session::column_summary::compensated_sum;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

fn missing() -> StataValue {
    StataValue::Numeric(StataNum::Missing(StataMissing::Dot))
}

fn text_of(value: &StataValue) -> String {
    match value {
        StataValue::Str(s) => s.clone(),
        StataValue::StrBytes(b) => crate::byte_text::bytes_to_text(b).into_owned(),
        StataValue::StrL(v) => match v {
            crate::dataset::StrLValue::Text(s) => s.clone(),
            crate::dataset::StrLValue::Binary(b) => crate::byte_text::bytes_to_text(b).into_owned(),
        },
        StataValue::Numeric(StataNum::Finite(v)) => crate::session::format_macro_number(*v),
        StataValue::Numeric(StataNum::Missing(m)) => m.to_string(),
    }
}

// =============================================================================================
// set options and c()
// =============================================================================================

/// `#[b|k|m|g]` as bytes.
fn parse_byte_size(text: &str) -> Option<f64> {
    let t = text.trim().to_ascii_lowercase();
    let (digits, scale) = match t.as_bytes().last()? {
        b'b' => (&t[..t.len() - 1], 1.0),
        b'k' => (&t[..t.len() - 1], 1024.0),
        b'm' => (&t[..t.len() - 1], 1024.0 * 1024.0),
        b'g' => (&t[..t.len() - 1], 1024.0 * 1024.0 * 1024.0),
        _ => (t.as_str(), 1.0),
    };
    let value: f64 = digits.parse().ok()?;
    (value.is_finite() && value > 0.0).then_some((value * scale).floor())
}

fn on_off(setting: &str, value: &str) -> Result<String, SessionError> {
    match value.to_ascii_lowercase().as_str() {
        "on" => Ok("on".to_string()),
        "off" => Ok("off".to_string()),
        _ => Err(SessionError::syntax(format!(
            "set {setting}: {value} invalid; specify on or off"
        ))),
    }
}

/// The `set` settings of this module; `Ok(false)` for every other setting.
pub(crate) fn exec_set_option(
    session: &mut StataSession,
    rest: &str,
) -> Result<bool, SessionError> {
    let (main, opts_raw) = split_options(rest);
    let parsed_opts = parse_options(opts_raw)?;
    for opt in &parsed_opts {
        if !opt_is(&opt.name, "permanently", 4) {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let main = main.trim();
    let Some(setting) = main.split_whitespace().next() else {
        return Ok(false);
    };
    let value = main[setting.len()..].trim();
    let key = setting.to_ascii_lowercase();
    let stored = match key.as_str() {
        "maxvar" => {
            let n: f64 = value
                .parse()
                .map_err(|_| SessionError::syntax(format!("set maxvar: {value} invalid")))?;
            if n.fract() != 0.0 || !(2048.0..=32_767.0).contains(&n) {
                return Err(SessionError::syntax(
                    "set maxvar: must be between 2048 and 32767",
                ));
            }
            format!("{n}")
        }
        k if opt_is(k, "memory", 3) => return Ok(true),
        // `set curscm [scheme]`: internal current-scheme setter (black-box Stata 19.5 accepts
        // empty or any scheme name without altering `c(scheme)`).
        "curscm" => return Ok(true),
        // `set prefix <text>`: requires a non-empty prefix and rejects options like `permanently`.
        "prefix" => {
            if !parsed_opts.is_empty() {
                return Err(SessionError::option_not_allowed(&parsed_opts[0].name));
            }
            if value.is_empty() {
                return Err(SessionError::syntax("set prefix: prefix required"));
            }
            value.to_string()
        }
        "maxiter" => {
            let n = match eval_scalar_expr(session, value) {
                Ok(StataScalar::Float(v)) if v.is_finite() && v.fract() == 0.0 => v,
                _ => {
                    return Err(SessionError::syntax(format!(
                        "set maxiter: {value} invalid"
                    )));
                }
            };
            if !(0.0..=16_000.0).contains(&n) {
                return Err(SessionError::syntax(
                    "set maxiter: must be between 0 and 16000",
                ));
            }
            format!("{}", n as i64)
        }
        "emptycells" => match value.to_ascii_lowercase().as_str() {
            "keep" | "drop" => value.to_ascii_lowercase(),
            _ => {
                return Err(SessionError::syntax(format!(
                    "set emptycells: {value} invalid; specify keep or drop"
                )));
            }
        },
        "max_memory" => {
            if value == "." {
                ".".to_string()
            } else {
                let bytes = parse_byte_size(value).ok_or_else(|| {
                    SessionError::syntax(format!("set max_memory: {value} invalid"))
                })?;
                format!("{bytes}")
            }
        }
        "trace" | "rmsg" | "matastrict" | "matadebug" => on_off(&key, value)?,
        "cformat" | "pformat" | "sformat" => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                String::new()
            } else if crate::runtime::ado_spine::is_numeric_display_format(trimmed) {
                trimmed.to_string()
            } else {
                return Err(SessionError::syntax(format!(
                    "set {key}: invalid numeric format `{trimmed}`"
                )));
            }
        }
        "logtype" => match value.to_ascii_lowercase().as_str() {
            "text" | "smcl" => value.to_ascii_lowercase(),
            _ => {
                return Err(SessionError::syntax(format!(
                    "set logtype: {value} invalid"
                )));
            }
        },
        // Mata's `favorspeed()` reads it (black-box Stata 19.5: 0 under the default `space`).
        "matafavor" => match value.to_ascii_lowercase().as_str() {
            "space" | "speed" => value.to_ascii_lowercase(),
            _ => {
                return Err(SessionError::syntax(format!(
                    "set matafavor: {value} invalid; specify space or speed"
                )));
            }
        },
        "niceness" => match value.parse::<u8>() {
            Ok(n) if n <= 10 => n.to_string(),
            _ => {
                return Err(SessionError::syntax(
                    "set niceness: must be an integer between 0 and 10",
                ));
            }
        },
        "segmentsize" => {
            let bytes = parse_byte_size(value)
                .ok_or_else(|| SessionError::syntax(format!("set segmentsize: {value} invalid")))?;
            format!("{bytes}")
        }
        "rustata_prefer_ado" => {
            let choice = on_off(&key, value)?;
            let policy = if choice == "on" {
                crate::session::CommunityDispatchPolicy::PreferAdo
            } else {
                crate::session::CommunityDispatchPolicy::Auto
            };
            session.set_community_dispatch_policy(policy);
            return Ok(true);
        }
        "rustata_native_community" => {
            let policy = match value.to_ascii_lowercase().as_str() {
                "on" => crate::session::CommunityDispatchPolicy::PreferNative,
                "off" => crate::session::CommunityDispatchPolicy::PreferAdo,
                "auto" => crate::session::CommunityDispatchPolicy::Auto,
                _ => {
                    return Err(SessionError::syntax(format!(
                        "set rustata_native_community: {value} invalid; specify on, off, or auto"
                    )));
                }
            };
            session.set_community_dispatch_policy(policy);
            return Ok(true);
        }
        k if opt_is(k, "processors", 4) => {
            let trimmed = value.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SessionError::syntax(format!(
                    "set processors: {value} invalid; specify a positive integer"
                )));
            }
            let max = session.processors_max();
            let parsed: usize = trimmed
                .parse::<u128>()
                .map_or(usize::MAX, |v| usize::try_from(v).unwrap_or(usize::MAX));
            if parsed == 0 {
                return Err(SessionError::syntax(
                    "set processors: must be a positive integer",
                ));
            }
            let clamped = session.set_processors(parsed)?;
            if parsed > max {
                session.write_output_line(&format!(
                    "(note: maximum number of processors is {max}; processors set to {clamped})"
                ));
            }
            return Ok(true);
        }
        _ => return Ok(false),
    };
    session.data_glue_state_mut().settings.insert(key, stored);
    Ok(true)
}

/// `c(name)` of the settings of [`exec_set_option`] (their defaults before any `set`).
pub(crate) fn c_setting(session: &StataSession, name: &str) -> Option<StataValue> {
    let numeric = |text: &str| {
        text.parse::<f64>()
            .map_or_else(|_| missing(), |v| StataValue::Numeric(StataNum::Finite(v)))
    };
    let stored = session.set_options().get(name).cloned();
    Some(match name {
        "maxvar" => numeric(stored.as_deref().unwrap_or("5000")),
        "maxiter" => numeric(stored.as_deref().unwrap_or("300")),
        "emptycells" => StataValue::Str(stored.unwrap_or_else(|| "keep".to_string())),
        "niceness" => numeric(stored.as_deref().unwrap_or("5")),
        "segmentsize" => numeric(stored.as_deref().unwrap_or("33554432")),
        "max_memory" => numeric(stored.as_deref().unwrap_or(".")),
        "trace" | "rmsg" | "matastrict" | "matadebug" => {
            StataValue::Str(stored.unwrap_or_else(|| "off".to_string()))
        }
        "cformat" | "pformat" | "sformat" => StataValue::Str(stored.unwrap_or_default()),
        "logtype" => StataValue::Str(stored.unwrap_or_else(|| "smcl".to_string())),
        "matafavor" => StataValue::Str(stored.unwrap_or_else(|| "space".to_string())),
        "rustata_prefer_ado" => StataValue::Str(
            match session.community_dispatch_policy() {
                crate::session::CommunityDispatchPolicy::PreferAdo => "on",
                crate::session::CommunityDispatchPolicy::Auto
                | crate::session::CommunityDispatchPolicy::PreferNative => "off",
            }
            .to_string(),
        ),
        "rustata_native_community" => StataValue::Str(
            match session.community_dispatch_policy() {
                crate::session::CommunityDispatchPolicy::PreferNative => "on",
                crate::session::CommunityDispatchPolicy::PreferAdo => "off",
                crate::session::CommunityDispatchPolicy::Auto => "auto",
            }
            .to_string(),
        ),
        "processors" => StataValue::Numeric(StataNum::Finite(session.processors() as f64)),
        "processors_max" => StataValue::Numeric(StataNum::Finite(session.processors_max() as f64)),
        "processors_lic" => StataValue::Numeric(StataNum::Finite(session.processors_lic() as f64)),
        "processors_mach" => StataValue::Numeric(StataNum::Finite(session.processors_max() as f64)),
        "MP" => StataValue::Numeric(StataNum::Finite(if session.is_mp() { 1.0 } else { 0.0 })),
        _ => return None,
    })
}

// =============================================================================================
// sleep / pause / cls (`timer` lives in `mata_host` so Stata and Mata share timers 1..=100)
// =============================================================================================

/// `sleep #` (milliseconds), polling the session's cancellation token.
fn exec_sleep(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let text = rest.trim();
    if text.is_empty() {
        return Err(SessionError::runtime(
            111,
            "nothing found where number expected",
        ));
    }
    let ms = match eval_scalar_expr(session, text)? {
        StataScalar::Float(v) if v.is_finite() => v.max(0.0),
        _ => return Err(SessionError::runtime(111, "number expected")),
    };
    let deadline = Instant::now() + Duration::from_secs_f64(ms / 1000.0);
    loop {
        session.check_cancelled()?;
        let now = Instant::now();
        if now >= deadline {
            return Ok(());
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep((deadline - now).min(Duration::from_millis(10)));
        #[cfg(target_arch = "wasm32")]
        std::hint::spin_loop();
    }
}

/// `pause on|off` and `pause [message]` (a message is shown only while pausing is on; a
/// non-interactive session never waits).
fn exec_pause(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    match rest.trim().to_ascii_lowercase().as_str() {
        "on" => session.data_glue_state_mut().pause_on = true,
        "off" => session.data_glue_state_mut().pause_on = false,
        _ => {
            if session.data_glue_state().pause_on {
                let text = rest.trim();
                session.write_output_line(&format!("pause: {text}"));
            }
        }
    }
    Ok(())
}

// =============================================================================================
// notes
// =============================================================================================

fn note_count(ds: &StataDataset, target: &str) -> usize {
    ds.characteristic(target, "note0")
        .and_then(|n| n.trim().parse().ok())
        .unwrap_or(0)
}

/// Resolve a `notes` target (`_dta` or one variable).
fn note_target(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    let raw = raw.trim();
    if raw.is_empty() || raw == "_dta" {
        return Ok("_dta".to_string());
    }
    let vars = resolve_varlist(session.dataset(), raw, false)?;
    match vars.as_slice() {
        [one] => Ok(one.clone()),
        _ => Err(SessionError::syntax(format!(
            "{raw}: one variable expected"
        ))),
    }
}

fn note_targets(session: &StataSession, raw: &str) -> Result<Vec<String>, SessionError> {
    let raw = raw.trim();
    if matches!(raw, "" | "_all") {
        let mut out = vec!["_dta".to_string()];
        out.extend(session.dataset().variables().iter().map(|v| v.name.clone()));
        return Ok(out);
    }
    let mut out = Vec::new();
    for token in raw.split_whitespace() {
        if token == "_dta" {
            out.push("_dta".to_string());
        } else {
            out.extend(resolve_varlist(session.dataset(), token, false)?);
        }
    }
    Ok(out)
}

/// The number of the last note as the end of a range.
const LAST_NOTE: usize = usize::MAX;

/// Whether note `i` of `count` is in `range`.
fn is_in_notes(range: Option<(usize, usize)>, i: usize, count: usize) -> bool {
    let end = |end| if end == LAST_NOTE { count } else { end };
    range.is_none_or(|(lo, hi)| (end(lo)..=end(hi)).contains(&i))
}

/// `in #[/#]` of `notes drop|list`, where `f` and `l` are the first and the last note.
fn note_range(text: &str) -> Result<(String, Option<(usize, usize)>), SessionError> {
    let lower = text.to_ascii_lowercase();
    let Some(pos) = lower
        .find(" in ")
        .or_else(|| lower.strip_prefix("in ").map(|_| 0))
    else {
        return Ok((text.to_string(), None));
    };
    let (head, range) = text.split_at(pos);
    let range = range.trim_start().trim_start_matches("in").trim();
    let invalid = || SessionError::syntax(format!("in {range} invalid"));
    let parse = |s: &str| match s.trim() {
        "f" | "F" => Ok(1),
        "l" | "L" => Ok(LAST_NOTE),
        number => number.parse().map_err(|_| invalid()),
    };
    let (lo, hi) = range.split_once('/').unwrap_or((range, range));
    let (lo, hi) = (parse(lo)?, parse(hi)?);
    if lo == 0 || lo > hi {
        return Err(invalid());
    }
    Ok((head.to_string(), Some((lo, hi))))
}

fn list_notes(session: &mut StataSession, targets: &[String], range: Option<(usize, usize)>) {
    let mut lines = Vec::new();
    for target in targets {
        let ds = session.dataset();
        let count = note_count(ds, target);
        let entries: Vec<(usize, String)> = (1..=count)
            .filter(|&i| is_in_notes(range, i, count))
            .filter_map(|i| {
                ds.characteristic(target, &format!("note{i}"))
                    .map(|t| (i, t.to_string()))
            })
            .collect();
        if entries.is_empty() {
            continue;
        }
        lines.push(String::new());
        lines.push(format!("{target}:"));
        for (i, text) in entries {
            lines.push(format!("  {i}.  {text}"));
        }
    }
    for line in lines {
        session.write_output_line(&line);
    }
}

/// `note [evarname]: text`, `notes [list] [evarlist] [in #/#]`, `notes drop evarlist [in #/#]`,
/// `notes renumber evarname`, `notes replace evarname in #: text`.
fn exec_notes(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    let (first, tail) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    match first.to_ascii_lowercase().as_str() {
        "drop" => {
            let (vars, range) = note_range(tail)?;
            if vars.trim().is_empty() {
                return Err(SessionError::syntax("varlist required"));
            }
            for target in note_targets(session, &vars)? {
                let count = note_count(session.dataset(), &target);
                let ds = session.dataset_mut();
                for i in 1..=count {
                    if is_in_notes(range, i, count) {
                        ds.remove_characteristic(&target, &format!("note{i}"));
                    }
                }
                // The count is the number of the last note that is left.
                let is_left = |i: &usize| ds.characteristic(&target, &format!("note{i}")).is_some();
                let last = (1..=count).rev().find(is_left);
                let text = last.map_or_else(String::new, |last| last.to_string());
                ds.set_characteristic_bytes(&target, "note0", text.into_bytes());
            }
            return Ok(());
        }
        "renumber" => {
            match tail.split_whitespace().collect::<Vec<_>>()[..] {
                ["_all"] => return Err(SessionError::runtime(111, "variable _all not found")),
                [_] => {}
                _ => return Err(SessionError::syntax("notes renumber needs one name")),
            }
            let target = note_target(session, tail)?;
            let count = note_count(session.dataset(), &target);
            let ds = session.dataset_mut();
            let texts: Vec<Vec<u8>> = (1..=count)
                .filter_map(|i| {
                    let cname = format!("note{i}");
                    let raw = ds
                        .characteristic_raw_bytes(&target, &cname)
                        .map(<[u8]>::to_vec);
                    ds.remove_characteristic(&target, &cname);
                    raw
                })
                .collect();
            ds.remove_characteristic(&target, "note0");
            if !texts.is_empty() {
                ds.set_characteristic(&target, "note0", texts.len().to_string());
                for (i, raw) in texts.into_iter().enumerate() {
                    ds.set_characteristic_bytes(&target, format!("note{}", i + 1), raw);
                }
            }
            return Ok(());
        }
        "list" if !rest.contains(':') => {
            let (vars, range) = note_range(tail)?;
            let targets = note_targets(session, &vars)?;
            list_notes(session, &targets, range);
            return Ok(());
        }
        "search" => return Err(SessionError::not_implemented("notes search")),
        "replace" => {
            let Some((head, text)) = tail.split_once(':') else {
                return Err(SessionError::syntax("notes replace requires `: text`"));
            };
            // Only a plain number is allowed here, and `01` is not the first note.
            let words: Vec<&str> = head.split_whitespace().collect();
            let &[var, "in", number] = &words[..] else {
                return Err(SessionError::syntax(
                    "notes replace requires a name and in #",
                ));
            };
            if !number.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SessionError::syntax(format!("in {number} invalid")));
            }
            let target = note_target(session, var)?;
            let note = format!("note{number}");
            let is_there = session.dataset().characteristic(&target, &note).is_some();
            if !is_there || text.trim().is_empty() {
                session.write_output_line("  (no note replaced)");
                return Ok(());
            }
            let raw = crate::byte_text::text_to_bytes(text.trim()).into_owned();
            session
                .dataset_mut()
                .set_characteristic_bytes(&target, note, raw);
            return Ok(());
        }
        _ => {}
    }
    let Some((head, text)) = rest.split_once(':') else {
        let (vars, range) = note_range(rest)?;
        let targets = note_targets(session, &vars)?;
        list_notes(session, &targets, range);
        return Ok(());
    };
    let target = note_target(session, head)?;
    let text = text.trim();
    if text.is_empty() {
        return Ok(());
    }
    let next = note_count(session.dataset(), &target) + 1;
    let raw = crate::byte_text::text_to_bytes(text).into_owned();
    let ds = session.dataset_mut();
    ds.set_characteristic_bytes(&target, format!("note{next}"), raw);
    ds.set_characteristic(&target, "note0", next.to_string());
    Ok(())
}

// =============================================================================================
// ds
// =============================================================================================

/// Stata `*`/`?` pattern match (`insensitive` folds case).
fn pattern_match(pattern: &str, text: &str, insensitive: bool) -> bool {
    if insensitive {
        crate::commands::wildcard_match(&pattern.to_lowercase(), &text.to_lowercase())
    } else {
        crate::commands::wildcard_match(pattern, text)
    }
}

/// One `ds` `has()`/`not()` specification.
fn ds_spec_matches(
    ds: &StataDataset,
    var: &StataVariable,
    spec: &str,
    insensitive: bool,
) -> Result<bool, SessionError> {
    let mut words = spec.split_whitespace();
    let kind = words.next().unwrap_or("").to_ascii_lowercase();
    let patterns: Vec<&str> = words.collect();
    let any = |text: &str| patterns.iter().any(|p| pattern_match(p, text, insensitive));
    Ok(if opt_is(&kind, "type", 1) {
        let st = var.storage_type();
        patterns.iter().any(|p| {
            let p = p.to_ascii_lowercase();
            match p.as_str() {
                "numeric" => !st.is_string(),
                "string" => st.is_string(),
                "byte" => st == StataStorageType::Byte,
                "int" => st == StataStorageType::Int,
                "long" => st == StataStorageType::Long,
                "float" => st == StataStorageType::Float,
                "double" => st == StataStorageType::Double,
                "strl" => st == StataStorageType::StrL,
                other => match st {
                    StataStorageType::Str(w) => pattern_match(other, &format!("str{w}"), true),
                    _ => false,
                },
            }
        })
    } else if opt_is(&kind, "varlabel", 4) {
        match var.label.as_deref().filter(|l| !l.is_empty()) {
            Some(label) => patterns.is_empty() || any(label),
            None => false,
        }
    } else if opt_is(&kind, "vallabel", 4) {
        match var.value_label_name.as_deref() {
            Some(name) => patterns.is_empty() || any(name),
            None => false,
        }
    } else if opt_is(&kind, "format", 1) {
        any(&var.display_format)
    } else if opt_is(&kind, "char", 1) {
        let names: Vec<&str> = ds
            .characteristics()
            .keys()
            .filter(|(target, _)| target == &var.name)
            .map(|(_, name)| name.as_str())
            .collect();
        !names.is_empty() && (patterns.is_empty() || names.iter().any(|n| any(n)))
    } else {
        return Err(SessionError::syntax(format!("{spec} invalid")));
    })
}

/// `ds [varlist] [, not alpha detail has(spec) not(spec) insensitive skip(#) indent(#)
/// varwidth(#)]`: `r(varlist)`. `r()` is cleared first, so a failing `ds` (no variable
/// matches) leaves it empty, as black-box Stata 19.5 does.
fn exec_ds(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (main, opts_raw) = split_options(rest);
    let (mut negate, mut alpha, mut insensitive) = (false, false, false);
    let (mut has, mut not): (Option<String>, Option<String>) = (None, None);
    for opt in parse_options(opts_raw)? {
        let name = opt.name.as_str();
        match opt.arg {
            None if name == "not" => negate = true,
            None if opt_is(name, "alpha", 1) => alpha = true,
            None if opt_is(name, "insensitive", 3) => insensitive = true,
            None if opt_is(name, "detail", 1) => {}
            Some(arg) if name == "has" => has = Some(arg),
            Some(arg) if name == "not" => not = Some(arg),
            Some(_)
                if opt_is(name, "skip", 1)
                    || opt_is(name, "indent", 3)
                    || opt_is(name, "varwidth", 1) => {}
            _ => return Err(SessionError::option_not_allowed(name)),
        }
    }
    if has.is_some() && not.is_some() {
        return Err(SessionError::syntax("has() and not() may not be combined"));
    }
    let ds = session.dataset();
    let listed = crate::commands::stats::resolve_varlist_as_listed(ds, main.trim(), true)?;
    let mut vars: Vec<String> = if negate {
        ds.variables()
            .iter()
            .map(|v| v.name.clone())
            .filter(|n| !listed.contains(n))
            .collect()
    } else {
        listed
    };
    if let Some(spec) = has.as_deref().or(not.as_deref()) {
        let mut kept = Vec::new();
        for name in vars {
            let var = ds.variable(&name).expect("resolved variable");
            if ds_spec_matches(ds, var, spec, insensitive)? == has.is_some() {
                kept.push(name);
            }
        }
        vars = kept;
    }
    if alpha {
        vars.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()).then(a.cmp(b)));
    }
    for chunk in vars.chunks(8) {
        let line: String = chunk.iter().map(|v| format!("{v:<13}")).collect();
        session.write_output_line(line.trim_end());
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro("varlist", vars.join(" "));
    Ok(())
}

// =============================================================================================
// clonevar
// =============================================================================================

/// `clonevar newvar = varname [if] [in]`: storage type, display format, variable and value
/// labels, characteristics and (within the sample) values of `varname`.
fn exec_clonevar(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let Some((new, source)) = rest.split_once('=') else {
        return Err(SessionError::syntax("clonevar requires newvar = varname"));
    };
    let new = new.trim();
    let (source, if_expr, in_range) = extract_if_in(source)?;
    let source = source.trim();
    if !is_valid_stata_name_syntax(new) {
        return Err(SessionError::syntax(format!("{new} invalid name")));
    }
    if session.dataset().variable_index(new).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {new} already defined"),
        ));
    }
    let resolved = resolve_varlist(session.dataset(), source, false)
        .map_err(|_| SessionError::runtime(111, format!("variable {source} not found")))?;
    let [old] = resolved.as_slice() else {
        return Err(SessionError::runtime(
            111,
            format!("variable {source} not found"),
        ));
    };
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    let var = ds.variable(old).expect("resolved variable");
    let mut clone = if matches!(selection, RowSelection::All(_)) || selection.count() == n_obs {
        StataVariable::with_arc(new, var.data_arc())
    } else {
        let mask = selection.to_mask(n_obs);
        let mut data = var.data().clone();
        let blank = if var.storage_type().is_string() {
            StataValue::Str(String::new())
        } else {
            missing()
        };
        for (row, &keep) in mask.iter().enumerate() {
            if !keep {
                data.set_value(row, blank.clone())?;
            }
        }
        StataVariable::new(new, data)
    };
    clone.copy_label_from(var);
    clone.display_format.clone_from(&var.display_format);
    clone.value_label_name.clone_from(&var.value_label_name);
    let chars: Vec<(String, String)> = ds
        .characteristics()
        .iter()
        .filter(|((target, _), _)| target == old)
        .map(|((_, name), value)| (name.clone(), value.clone()))
        .collect();
    let ds = session.dataset_mut();
    ds.add_variable_unchecked_valid(clone)?;
    for (name, value) in chars {
        ds.set_characteristic(new, name, value);
    }
    Ok(())
}

// =============================================================================================
// split
// =============================================================================================

/// The strings of `parse()`, the last one first: where two begin at the same place, it counts.
struct ParseStrings {
    strings: Vec<Vec<u8>>,
    /// The bytes that one of them begins with.
    begins: [bool; 256],
}

impl ParseStrings {
    /// None of `strings` is empty.
    fn new(strings: &[String]) -> Self {
        let mut begins = [false; 256];
        let bytes = |s: &String| text_to_bytes(s).into_owned();
        let strings: Vec<_> = strings.iter().rev().map(bytes).collect();
        for first in strings.iter().filter_map(|s| s.first()) {
            begins[usize::from(*first)] = true;
        }
        Self { strings, begins }
    }

    /// The first parse string in `text`: where it begins, and its length.
    fn find(&self, text: &[u8]) -> Option<(usize, usize)> {
        let begins = |(at, byte): (usize, &u8)| {
            if !self.begins[usize::from(*byte)] {
                return None;
            }
            let found = self.strings.iter().find(|s| text[at..].starts_with(s))?;
            Some((at, found.len()))
        };
        text.iter().enumerate().find_map(begins)
    }
}

/// `text` without the blanks at its two ends.
fn trimmed(mut text: &[u8]) -> &[u8] {
    while let [b' ', rest @ ..] = text {
        text = rest;
    }
    while let [rest @ .., b' '] = text {
        text = rest;
    }
    text
}

/// Puts the pieces of `text` at the end of `out`; its outer blanks go first unless `notrim`. Without
/// `parse()` they are its words between blanks; with `parse()` the texts between the parse strings,
/// with their blanks. A text of blanks is one empty piece (black-box Stata 19.5).
fn split_pieces<'t>(
    text: &'t [u8],
    parse: Option<&ParseStrings>,
    trim: bool,
    limit: Option<usize>,
    out: &mut Vec<&'t [u8]>,
) {
    if text.is_empty() {
        return;
    }
    let before = out.len();
    let limit = limit.unwrap_or(usize::MAX);
    let mut rest = if trim { trimmed(text) } else { text };
    match parse {
        None => {
            let words = rest.split(|&byte| byte == b' ').filter(|w| !w.is_empty());
            out.extend(words.take(limit));
        }
        Some(parse) => {
            while !rest.is_empty() && out.len() - before < limit {
                let (at, len) = parse.find(rest).unwrap_or((rest.len(), 0));
                out.push(&rest[..at]);
                rest = &rest[at + len..];
            }
        }
    }
    if out.len() == before {
        out.push(&[]);
    }
}

/// The number in `limit()` of `split`: a number list of one integer from 1 on.
fn split_limit(arg: &str) -> Result<Option<usize>, SessionError> {
    let arg = unquote_stata_string(arg.trim())?;
    if arg.trim().is_empty() {
        return Ok(None);
    }
    let invalid = |rc, what: &str| {
        let text = format!("option limit() incorrectly specified: {what}");
        Err(SessionError::runtime(rc, text))
    };
    if arg.trim().starts_with('.') && arg.trim().parse::<f64>().is_err() {
        return invalid(127, "missing value not allowed");
    }
    match parse_numlist(&arg)?.as_slice() {
        [n] if *n < 0.0 => invalid(125, "number out of range"),
        [n] if n.fract() != 0.0 => invalid(126, "integer expected"),
        [n] if *n < 1.0 => invalid(125, "number out of range"),
        [n] => Ok(Some(*n as usize)),
        _ => invalid(123, "too many numbers"),
    }
}

/// `split strvar [if] [in] [, generate(stub) parse(strings) limit(#) notrim destring
/// ignore("chars") force float percent]`: `r(nvars)` and `r(varlist)` (macros), `r(k_new)`; none
/// of the old results are left after an error.
fn exec_split(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let result = split_variable(session, rest);
    if result.is_err() {
        session.r_returns_mut().clear();
    }
    result
}

fn split_variable(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    if varlist.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    let [var] = vars.as_slice() else {
        return Err(SessionError::runtime(103, "too many variables specified"));
    };
    let is_string = |v: &StataVariable| v.storage_type().is_string();
    if !session.dataset().variable(var).is_some_and(is_string) {
        return Err(SessionError::type_mismatch(format!(
            "{var} is not a string variable"
        )));
    }
    let mut stub: Option<String> = None;
    let mut parse: Option<Vec<String>> = None;
    let mut limit: Option<usize> = None;
    let (mut trim, mut destring, mut force, mut float, mut percent) =
        (true, false, false, false, false);
    let mut ignore: Option<String> = None;
    const OPTIONS: [(&str, usize); 9] = [
        ("generate", 1),
        ("parse", 1),
        ("limit", 1),
        ("ignore", 1),
        ("notrim", 3),
        ("destring", 8),
        ("force", 5),
        ("float", 5),
        ("percent", 7),
    ];
    let mut seen: Vec<&str> = Vec::new();
    for opt in parse_options(opts_raw)? {
        let is_this = |o: &&(&str, usize)| opt_is(&opt.name, o.0, o.1);
        let Some(&(name, _)) = OPTIONS.iter().find(is_this) else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if seen.contains(&name) {
            return Err(SessionError::syntax(format!("option {name} repeated")));
        }
        seen.push(name);
        match (name, opt.arg) {
            ("generate", Some(arg)) => {
                stub = Some(unquote_stata_string(arg.trim())?).filter(|s| !s.is_empty());
            }
            ("parse", Some(arg)) => {
                let tokens = split_quoted_tokens(&arg)?;
                let strings: Vec<String> = tokens
                    .iter()
                    .map(|t| unquote_stata_string(t))
                    .collect::<Result<_, _>>()?;
                // Without any text it is no option; an empty one beside others never ends.
                if strings.iter().any(|p| !p.is_empty()) {
                    if strings.iter().any(String::is_empty) {
                        let what = "no room to add more variables";
                        return Err(SessionError::runtime(900, what));
                    }
                    parse = Some(strings);
                }
            }
            ("limit", Some(arg)) => limit = split_limit(&arg)?,
            ("ignore", Some(_)) => ignore = opt.raw_arg.filter(|a| !a.trim().is_empty()),
            ("notrim", None) => trim = false,
            ("destring", None) => destring = true,
            ("force", None) => force = true,
            ("float", None) => float = true,
            ("percent", None) => percent = true,
            _ => return Err(SessionError::option_not_allowed(name)),
        }
    }
    if !destring && (force || float || percent || ignore.is_some()) {
        let what = "options force, float, percent and ignore() require destring";
        return Err(SessionError::syntax(what));
    }
    let ds = session.dataset();
    let source = ds.variable(var).expect("resolved variable");
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let stub = stub.unwrap_or_else(|| var.clone());
    let parse = parse.map(|strings| ParseStrings::new(&strings));
    // The pieces of all rows, and where those of each row begin and end.
    let mut pieces: Vec<&[u8]> = Vec::new();
    let mut ends = Vec::with_capacity(ds.n_obs() + 1);
    ends.push(0);
    let mut k = 0;
    for (row, &used) in mask.iter().enumerate() {
        if used && let Some(text) = source.data().str_bytes_at(row) {
            split_pieces(text, parse.as_ref(), trim, limit, &mut pieces);
        }
        k = k.max(pieces.len() - ends[row]);
        ends.push(pieces.len());
    }
    if k == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if !trim && parse.is_none() {
        return Err(SessionError::syntax("option notrim requires parse()"));
    }
    let names: Vec<String> = (1..=k).map(|i| format!("{stub}{i}")).collect();
    for name in &names {
        // The names of the types `str1` to `str2045`, also with zeros in front.
        let digits = name.strip_prefix("str").filter(|rest| {
            let digit = rest.bytes().all(|b| b.is_ascii_digit());
            digit && !rest.is_empty()
        });
        let reserved = digits.is_some() || is_reserved_stata_name(&stub) && stub != "_cons";
        if reserved || !is_valid_stata_name_syntax(name) {
            let width = digits.map(|digits| digits.parse::<u32>().unwrap_or(u32::MAX));
            let rc = if width
                .is_some_and(|width| width <= u32::from(crate::dataset::MAX_FIXED_STR_WIDTH))
            {
                102
            } else if width.is_some() || stub.contains(' ') || name.chars().count() > 32 {
                198
            } else {
                7
            };
            return Err(SessionError::runtime(rc, format!("{name} invalid name")));
        }
        if ds.variable_index(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let mut new_vars = Vec::with_capacity(k);
    let reading = TextNumbers {
        ignore: match &ignore {
            Some(argument) => Ignored::read(argument)?,
            None => Ignored::default(),
        },
        force,
        float,
        percent,
        dpcomma: false,
    };
    let mut destrung: Vec<(String, String)> = Vec::new();
    for (j, name) in names.iter().enumerate() {
        let values: Vec<&[u8]> = ends
            .windows(2)
            .map(|row| pieces[row[0]..row[1]].get(j).copied().unwrap_or_default())
            .collect();
        let numeric = if destring {
            reading.convert(values.len(), |row| Cow::Borrowed(values[row]))?
        } else {
            None
        };
        let var = match numeric {
            Some(numbers) => {
                destrung.push((name.clone(), numbers.note));
                let mut v = StataVariable::new(name.clone(), numbers.column);
                v.display_format = numbers.format.to_string();
                v
            }
            None => StataVariable::new(name.clone(), ColumnData::of_texts(&values, 1)),
        };
        new_vars.push(var);
    }
    let ds = session.dataset_mut();
    for var in new_vars {
        ds.add_variable(var)?;
    }
    // `destring` records how each converted variable was made.
    let ignore_opt = ignore.map_or_else(String::new, |ignore| format!("ignore({ignore})"));
    let command = format!(
        "destring {} , replace {} {} {} {}",
        names.join(" "),
        if force { "force" } else { "" },
        if float { "float" } else { "" },
        ignore_opt,
        if percent { "percent" } else { "" },
    );
    let command = text_to_bytes(&command).into_owned();
    for (name, note) in destrung {
        ds.set_characteristic(&name, "destring", note);
        ds.set_characteristic_bytes(&name, "destring_cmd", command.clone());
    }
    let varlist: String = names.iter().map(|n| format!("{n} ")).collect();
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro("nvars", k.to_string());
    r.set_macro("varlist", varlist);
    r.set_scalar("k_new", StataScalar::from_f64(k as f64));
    Ok(())
}

// =============================================================================================
// mkmat
// =============================================================================================

/// `mkmat varlist [if] [in] [, matrix(name) nomissing rownames(var) roweq(var) rowprefix(str)
/// obs nochar]`.
fn exec_mkmat(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut matrix: Option<String> = None;
    let (mut rownames, mut roweq): (Option<String>, Option<String>) = (None, None);
    let mut prefix = "r".to_string();
    let (mut nomissing, mut obs) = (false, false);
    for opt in parse_options(opts_raw)? {
        let name = opt.name.as_str();
        match opt.arg {
            Some(arg) if opt_is(name, "matrix", 3) => matrix = Some(arg.trim().to_string()),
            Some(arg) if opt_is(name, "rownames", 4) => rownames = Some(arg.trim().to_string()),
            Some(arg) if opt_is(name, "roweq", 4) => roweq = Some(arg.trim().to_string()),
            Some(arg) if opt_is(name, "rowprefix", 4) => prefix = unquote_stata_string(&arg)?,
            None if opt_is(name, "nomissing", 5) => nomissing = true,
            None if name == "obs" => obs = true,
            None if name == "nochar" => {}
            _ => return Err(SessionError::option_not_allowed(name)),
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let ds = session.dataset();
    let vars = resolve_varlist(ds, &varlist, false)?;
    for v in &vars {
        if ds.variable(v).is_some_and(|x| x.storage_type().is_string()) {
            return Err(SessionError::type_mismatch(format!(
                "{v} is a string variable"
            )));
        }
    }
    let label_var = |raw: &Option<String>| -> Result<Option<String>, SessionError> {
        raw.as_ref()
            .map(|r| {
                let found = resolve_varlist(ds, r, false)?;
                match found.as_slice() {
                    [one] => Ok(one.clone()),
                    _ => Err(SessionError::syntax(format!("{r}: one variable expected"))),
                }
            })
            .transpose()
    };
    let rownames = label_var(&rownames)?;
    let roweq = label_var(&roweq)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let cell_text = |var: &str, row: usize| -> String {
        ds.variable(var)
            .and_then(|v| v.data().get(row))
            .map(|v| text_of(&v))
            .unwrap_or_default()
    };
    let mut rows_used = Vec::new();
    for row in sample.rows() {
        let cells: Vec<MatrixCell> = vars
            .iter()
            .map(
                |v| match ds.variable(v).and_then(|x| x.data().get_num(row)) {
                    Some(StataNum::Finite(x)) => MatrixCell::Finite(x),
                    Some(StataNum::Missing(m)) => MatrixCell::Missing(m),
                    None => MatrixCell::Missing(StataMissing::Dot),
                },
            )
            .collect();
        if nomissing && cells.iter().any(|c| matches!(c, MatrixCell::Missing(_))) {
            continue;
        }
        rows_used.push((row, cells));
    }
    if rows_used.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let sanitize_stripe = |raw: &str, is_eq: bool| -> Result<String, SessionError> {
        if raw.is_empty() {
            return Err(SessionError::syntax(
                "mkmat rownames/roweq variable contains empty string",
            ));
        }
        let part = match raw.split_once(':') {
            Some((eq_part, name_part)) => {
                if is_eq {
                    eq_part
                } else {
                    name_part
                }
            }
            None => raw,
        };
        let mut out = String::with_capacity(part.len().min(32));
        for ch in part.chars() {
            if out.chars().count() >= 32 {
                break;
            }
            match ch {
                '\t' => {
                    for _ in 0..8 {
                        if out.chars().count() >= 32 {
                            break;
                        }
                        out.push('_');
                    }
                }
                ' ' | '.' => out.push('_'),
                other => out.push(other),
            }
        }
        if out.is_empty() {
            return Err(SessionError::syntax(
                "mkmat rownames/roweq variable contains invalid name",
            ));
        }
        Ok(out)
    };
    let mut stripes: Vec<(String, String)> = Vec::with_capacity(rows_used.len());
    for (i, (row, _)) in rows_used.iter().enumerate() {
        let name = match &rownames {
            Some(var) => sanitize_stripe(&cell_text(var, *row), false)?,
            None if obs => format!("{prefix}{}", row + 1),
            None => format!("{prefix}{}", i + 1),
        };
        let eq = match &roweq {
            Some(v) => sanitize_stripe(&cell_text(v, *row), true)?,
            None => String::new(),
        };
        stripes.push((eq, name));
    }
    let n = rows_used.len();
    match matrix {
        Some(name) => {
            let k = vars.len();
            let values: Vec<MatrixCell> = rows_used.into_iter().flat_map(|(_, c)| c).collect();
            let cols = vars.iter().map(|v| (String::new(), v.clone())).collect();
            session.set_matrix(name, StataMatrix::new(n, k, stripes, cols, values));
        }
        None => {
            for (j, v) in vars.iter().enumerate() {
                let values: Vec<MatrixCell> = rows_used.iter().map(|(_, c)| c[j]).collect();
                session.set_matrix(
                    v.clone(),
                    StataMatrix::new(
                        n,
                        1,
                        stripes.clone(),
                        vec![(String::new(), v.clone())],
                        values,
                    ),
                );
            }
        }
    }
    Ok(())
}

// =============================================================================================
// tsfill
// =============================================================================================

/// `tsfill [, full]`: add the missing time points of each panel (between the panel's first and
/// last, or the overall first and last under `full`), sorted by panel and time.
/// The rows behind which `tsfill` adds others, in the order of panel and time.
#[derive(Default)]
struct Gaps {
    rows: Vec<usize>,
    /// Whether several rows are missing in one of them.
    has_wide: bool,
    /// Whether a panel starts too late.
    at_start: bool,
}

impl Gaps {
    /// A row that is missing in front of the row `before` of the panel that starts at `start`.
    fn add(&mut self, start: usize, before: usize) {
        self.at_start |= before == 0;
        let row = start + before.max(1) - 1;
        // The missing rows before the first one and those behind it are two gaps.
        let place = 2 * row + usize::from(before > 0);
        if self.rows.last() == Some(&place) {
            self.has_wide = true;
        } else {
            self.rows.push(place);
        }
    }

    /// `tsfill` sorts the rows with a gap to the front, and then all rows once, once more if a gap
    /// has several rows, and once more if a panel starts too late.
    fn count_sorts(&self, session: &StataSession, before: usize, after: usize) {
        let mut rows: Vec<usize> = self.rows.iter().map(|place| place / 2).collect();
        rows.dedup();
        if rows.iter().enumerate().any(|(k, &row)| k != row) {
            session.skip_sort(before);
        }
        session.skip_sort(after * (1 + usize::from(self.has_wide) + usize::from(self.at_start)));
    }
}

fn exec_tsfill(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut full = false;
    for opt in parse_options(opts_raw)? {
        match opt.name.as_str() {
            "full" if opt.arg.is_none() => full = true,
            other => return Err(SessionError::option_not_allowed(other)),
        }
    }
    if !main.trim().is_empty() {
        return Err(SessionError::syntax(format!("{} invalid", main.trim())));
    }
    let ds = session.dataset();
    let Some(tvar) = ds.ts_var().map(str::to_string) else {
        return Err(SessionError::runtime(111, "time variable not set"));
    };
    let pvar = ds.ts_panel().map(str::to_string);
    if let Some(lost) = (pvar.iter().chain([&tvar])).find(|name| ds.variable(name).is_none()) {
        let what = format!("variable {lost} not found");
        return Err(SessionError::runtime(111, what));
    }
    let delta = crate::dataset::ts_ops::ts_delta(ds);
    let n = ds.n_obs();
    let t_col = ds.variable(&tvar).map(|v| v.data());
    let p_col = pvar
        .as_deref()
        .and_then(|p| ds.variable(p).map(|v| v.data()));
    let mut keys: Vec<(Option<f64>, f64)> = Vec::with_capacity(n);
    if let Some(t_col) = t_col {
        for row in 0..n {
            let Some(StataNum::Finite(t_raw)) = t_col.get_num(row) else {
                continue;
            };
            let t = if t_raw == 0.0 { 0.0 } else { t_raw };
            let p = match &pvar {
                Some(_) => match p_col.and_then(|c| c.get_num(row)) {
                    Some(StataNum::Finite(v)) => Some(if v == 0.0 { 0.0 } else { v }),
                    _ => continue,
                },
                None => None,
            };
            keys.push((p, t));
        }
    }

    // Sort once by (panel, time) in O(N log N); canonicalizing -0.0 -> +0.0 above guarantees
    // `total_cmp` matches `==` / `partial_cmp` on finite values.
    keys.sort_unstable_by(|a, b| {
        let p_ord = match (a.0, b.0) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
        };
        p_ord.then_with(|| a.1.total_cmp(&b.1))
    });

    let global_range = if full && !keys.is_empty() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &(_, t) in &keys {
            lo = lo.min(t);
            hi = hi.max(t);
        }
        Some((lo, hi))
    } else {
        None
    };

    let tol = 1e-9 * delta.max(1.0);
    let mut additions: Vec<(Option<f64>, f64)> = Vec::new();
    let mut gaps = Gaps::default();
    let mut start = 0;
    while start < keys.len() {
        let p = keys[start].0;
        let mut end = start + 1;
        while end < keys.len() && keys[end].0 == p {
            end += 1;
        }
        let slice = &keys[start..end];
        let (lo, hi) = global_range.unwrap_or_else(|| (slice[0].1, slice[slice.len() - 1].1));
        let steps = ((hi - lo) / delta).round();
        if delta > 0.0 && steps.is_finite() && steps >= 0.0 {
            let max_step = steps as u64;
            let mut idx = 0usize;
            for s in 0..=max_step {
                let t = lo + s as f64 * delta;
                // Because `slice` is sorted ascending in `t` and `lo + s * delta` is
                // non-decreasing, any entry with `slice[idx].1 < t && t - slice[idx].1 >= tol`
                // stays >= tol below every subsequent step too.
                while idx < slice.len() && slice[idx].1 < t && (t - slice[idx].1) >= tol {
                    idx += 1;
                }
                let exists = idx < slice.len() && (slice[idx].1 - t).abs() < tol;
                if !exists {
                    additions.push((p, t));
                    gaps.add(start, idx);
                }
            }
        }
        start = end;
    }

    let total = n + additions.len();
    if !additions.is_empty() {
        let declared = [pvar.as_deref(), Some(tvar.as_str())].map(|name| ds.variable_index(name?));
        let declared: Vec<usize> = declared.into_iter().flatten().collect();
        session.inner_sort(&declared);
        gaps.count_sorts(session, n, total);
    }
    let ds = session.dataset_mut();
    if !additions.is_empty() {
        ds.set_obs(total)?;
        let ti = ds
            .variable_index(&tvar)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {tvar} not found")))?;
        ds.mutate_column_in_place(ti, |col| {
            for (i, &(_, t)) in additions.iter().enumerate() {
                col.set_value(n + i, StataValue::Numeric(StataNum::Finite(t)))?;
            }
            Ok(())
        })?;
        if let Some(pv) = &pvar {
            let pi = ds
                .variable_index(pv)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {pv} not found")))?;
            ds.mutate_column_in_place(pi, |col| {
                for (i, &(p, _)) in additions.iter().enumerate() {
                    if let Some(pv_val) = p {
                        col.set_value(n + i, StataValue::Numeric(StataNum::Finite(pv_val)))?;
                    }
                }
                Ok(())
            })?;
        }
    }

    let mut sort_keys: Vec<String> = pvar.into_iter().collect();
    sort_keys.push(tvar);
    let key_indices: Vec<usize> = sort_keys
        .iter()
        .filter_map(|name| ds.variable_index(name))
        .collect();
    let threads = session.processors();
    let order = |session: &mut StataSession| session.sort_order(&key_indices, 0, total, false);
    let perm = match additions.is_empty() {
        true => order(session),
        false => session.without_sort_numbers(order),
    };
    if let Some(perm) = perm {
        session
            .dataset_mut()
            .permute_rows_unchecked_with_threads(&perm, threads);
    } else {
        session.dataset_mut().mark_identity_sort();
    }
    session.dataset_mut().set_sort_keys(sort_keys);
    Ok(())
}

// =============================================================================================
// classic table
// =============================================================================================

#[derive(Debug, Clone)]
enum TableStat {
    Freq,
    Count(String),
    Mean(String),
    Sd(String),
    Sum(String),
    Max(String),
    Min(String),
    Median(String),
    Pct(u32, String),
    Iqr(String),
}

impl TableStat {
    fn label(&self) -> String {
        match self {
            Self::Freq => "Freq.".to_string(),
            Self::Count(v) => format!("N({v})"),
            Self::Mean(v) => format!("mean({v})"),
            Self::Sd(v) => format!("sd({v})"),
            Self::Sum(v) => format!("sum({v})"),
            Self::Max(v) => format!("max({v})"),
            Self::Min(v) => format!("min({v})"),
            Self::Median(v) => format!("med({v})"),
            Self::Pct(p, v) => format!("p{p}({v})"),
            Self::Iqr(v) => format!("iqr({v})"),
        }
    }

    fn var(&self) -> Option<&str> {
        match self {
            Self::Freq => None,
            Self::Count(v)
            | Self::Mean(v)
            | Self::Sd(v)
            | Self::Sum(v)
            | Self::Max(v)
            | Self::Min(v)
            | Self::Median(v)
            | Self::Pct(_, v)
            | Self::Iqr(v) => Some(v),
        }
    }

    fn compute(&self, n_rows: usize, values: &[f64]) -> Option<f64> {
        let n = values.len() as f64;
        let pct = |p: f64| (!values.is_empty()).then(|| select_percentile(&mut values.to_vec(), p));
        match self {
            Self::Freq => Some(n_rows as f64),
            Self::Count(_) => Some(n),
            _ if values.is_empty() => None,
            Self::Mean(_) => Some(values.iter().sum::<f64>() / n),
            Self::Sum(_) => Some(values.iter().sum()),
            Self::Max(_) => values.iter().copied().reduce(f64::max),
            Self::Min(_) => values.iter().copied().reduce(f64::min),
            Self::Sd(_) => (values.len() > 1).then(|| {
                let mean = values.iter().sum::<f64>() / n;
                (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
            }),
            Self::Median(_) => pct(50.0),
            Self::Pct(p, _) => pct(f64::from(*p)),
            Self::Iqr(_) => Some(pct(75.0)? - pct(25.0)?),
        }
    }
}

fn parse_table_contents(
    session: &StataSession,
    text: &str,
) -> Result<Vec<TableStat>, SessionError> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let word = words[i].to_ascii_lowercase();
        if word == "freq" {
            out.push(TableStat::Freq);
            i += 1;
            continue;
        }
        let Some(var) = words.get(i + 1) else {
            return Err(SessionError::syntax(format!("contents({text}) invalid")));
        };
        let resolved = resolve_varlist(session.dataset(), var, false)?;
        let [var] = resolved.as_slice() else {
            return Err(SessionError::syntax(format!("contents({text}) invalid")));
        };
        let var = var.clone();
        out.push(match word.as_str() {
            "count" | "n" => TableStat::Count(var),
            "mean" => TableStat::Mean(var),
            "sd" => TableStat::Sd(var),
            "sum" | "rawsum" => TableStat::Sum(var),
            "max" => TableStat::Max(var),
            "min" => TableStat::Min(var),
            "median" => TableStat::Median(var),
            "iqr" => TableStat::Iqr(var),
            p if p.starts_with('p')
                && p[1..].parse::<u32>().is_ok_and(|v| (1..=99).contains(&v)) =>
            {
                TableStat::Pct(p[1..].parse().expect("checked"), var)
            }
            _ => return Err(SessionError::syntax(format!("{word} invalid statistic"))),
        });
        i += 2;
    }
    if out.is_empty() || out.len() > 5 {
        return Err(SessionError::syntax(
            "contents() takes one to five statistics",
        ));
    }
    Ok(out)
}

/// The groups of `rows` with equal values of `dims`, in the order of the values: the values, and
/// the rows in their order.
fn table_groups(
    ds: &StataDataset,
    dims: &[String],
    rows: &[usize],
) -> Vec<(Vec<StataValue>, Vec<usize>)> {
    let columns: Vec<usize> = dims.iter().filter_map(|v| ds.variable_index(v)).collect();
    let value_at = |column: &usize, row| ds.variables()[*column].data().get(row);
    let mut groups: Vec<(Vec<StataValue>, Vec<usize>)> = ds
        .group_rows_sorted(&columns, rows)
        .iter()
        .map(|group| {
            let key = columns
                .iter()
                .map(|c| value_at(c, group[0]).unwrap_or_else(missing));
            (key.collect(), group.to_vec())
        })
        .collect();
    groups.sort_by(|a, b| {
        a.0.iter()
            .zip(&b.0)
            .map(|(x, y)| cmp_table_value(x, y))
            .find(|o| *o != Ordering::Equal)
            .unwrap_or(Ordering::Equal)
    });
    groups
}

fn cmp_table_value(a: &StataValue, b: &StataValue) -> Ordering {
    match (a, b) {
        (StataValue::Numeric(x), StataValue::Numeric(y)) => x.cmp_stata(*y),
        (StataValue::Str(x), StataValue::Str(y)) => x.cmp(y),
        _ => text_of(a).cmp(&text_of(b)),
    }
}

/// Keep the rows with a value in all `dims`. A `strL` always counts as a value.
fn retain_rows_with_values(ds: &StataDataset, dims: &[String], rows: &mut Vec<usize>) {
    for column in dims.iter().filter_map(|v| ds.variable(v)) {
        match column.data() {
            ColumnData::Str(texts) => rows.retain(|&r| !texts.is_row_empty(r)),
            ColumnData::StrL(_) => {}
            data => rows.retain(|&r| data.get_num(r).is_some_and(|x| !x.is_missing())),
        }
    }
}

/// `table`: supports both classic `version <= 16` syntax (`table row [col], contents(...)`)
/// AND Stata 17+ collection syntax (`table [rows] [cols], statistic(stat varlist) ... nformat() nototals`).
#[allow(clippy::too_many_lines)]
fn exec_table(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.clear_displayed_etable();
    let (main, opts_raw) = split_options(rest);
    let parsed_opts = parse_options(opts_raw)?;
    let classic = session
        .version()
        .split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        .is_some_and(|v| v < 17.0);
    let has_v17_stat = parsed_opts
        .iter()
        .any(|o| opt_is(&o.name.to_ascii_lowercase(), "statistic", 4));
    let has_classic_only = parsed_opts.iter().any(|o| {
        let l = o.name.to_ascii_lowercase();
        opt_is(&l, "contents", 1) || l == "by"
    });
    if has_v17_stat || main.contains('(') || (!classic && !has_classic_only) {
        return exec_table_v17(session, main, &parsed_opts);
    }
    let mut contents: Option<String> = None;
    let mut by: Option<String> = None;
    let (mut replace, mut keep_missing) = (false, false);
    let mut stub = "table".to_string();
    for opt in parsed_opts {
        let name = opt.name.as_str();
        let classic_only = opt_is(name, "contents", 1) || name == "replace" || name == "by";
        if classic_only && !classic {
            return Err(SessionError::option_not_allowed(name));
        }
        match opt.arg {
            Some(arg) if opt_is(name, "contents", 1) => contents = Some(arg),
            Some(arg) if name == "by" => by = Some(arg),
            Some(arg) if name == "name" => stub = arg.trim().to_string(),
            None if name == "replace" => replace = true,
            None if opt_is(name, "missing", 1) => keep_missing = true,
            _ if classic
                && matches!(
                    name,
                    "row" | "col" | "scol" | "center" | "left" | "concise" | "cw"
                )
                || opt_is(name, "format", 1)
                || opt_is(name, "cellwidth", 4)
                || opt_is(name, "csepwidth", 4)
                || opt_is(name, "stubwidth", 4)
                || opt_is(name, "scsepwidth", 5) => {}
            _ => return Err(SessionError::not_implemented(format!("table, {name}"))),
        }
    }
    if main.contains('[') {
        return Err(SessionError::not_implemented("table with weights"));
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let ds = session.dataset();
    let dims = resolve_varlist(ds, &varlist, false)?;
    if dims.is_empty() || dims.len() > 3 {
        return Err(SessionError::syntax("table takes one to three variables"));
    }
    let by_vars = match &by {
        Some(b) => resolve_varlist(ds, b, false)?,
        None => Vec::new(),
    };
    let stats = match &contents {
        Some(text) => parse_table_contents(session, text)?,
        None => vec![TableStat::Freq],
    };
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    // Output variables: row, by..., col, supercol; rows sorted by row, col, supercol, by....
    let mut out_vars: Vec<String> = vec![dims[0].clone()];
    out_vars.extend(by_vars.iter().cloned());
    out_vars.extend(dims[1..].iter().cloned());
    let mut sort_vars: Vec<String> = dims.clone();
    sort_vars.extend(by_vars.iter().cloned());
    let mut rows: Vec<usize> = (0..ds.n_obs()).filter(|&r| mask[r]).collect();
    if !keep_missing {
        retain_rows_with_values(ds, &sort_vars, &mut rows);
    }
    // Without `replace` all that follows is the text.
    if !replace && !session.output_enabled() {
        return Ok(());
    }
    let groups = table_groups(ds, &sort_vars, &rows);
    let results: Vec<Vec<Option<f64>>> = groups
        .iter()
        .map(|(_, rows)| {
            stats
                .iter()
                .map(|stat| {
                    let values: Vec<f64> = match stat.var().and_then(|var| ds.variable(var)) {
                        Some(var) => rows
                            .iter()
                            .filter_map(|&r| var.data().get_num(r)?.finite())
                            .collect(),
                        None => Vec::new(),
                    };
                    stat.compute(rows.len(), &values)
                })
                .collect()
        })
        .collect();
    // Display: one line per group.
    let header: String = sort_vars
        .iter()
        .map(|v| format!("{:>10}", crate::byte_text::display_text(v)))
        .collect::<String>()
        + &stats
            .iter()
            .map(|s| format!(" {:>10}", crate::byte_text::display_text(&s.label())))
            .collect::<String>();
    let mut lines = vec![String::new(), header];
    for ((key, _), result) in groups.iter().zip(&results) {
        let mut line: String = key
            .iter()
            .map(|v| format!("{:>10}", crate::byte_text::display_text(&text_of(v))))
            .collect();
        for value in result {
            line.push_str(&format!(
                " {:>10}",
                value.map_or_else(|| ".".to_string(), crate::session::format_macro_number)
            ));
        }
        lines.push(line);
    }
    if !replace {
        for line in lines {
            session.write_output_line(&line);
        }
        return Ok(());
    }
    let mut out = StataDataset::with_obs(groups.len());
    for var in &out_vars {
        let source = ds.variable(var).expect("resolved variable");
        let pos = sort_vars
            .iter()
            .position(|v| v == var)
            .expect("group variable");
        let mut column = ColumnData::empty_of_type(source.storage_type(), groups.len());
        for (row, (key, _)) in groups.iter().enumerate() {
            column.set_value(row, key[pos].clone())?;
        }
        let mut v = StataVariable::new(var.clone(), column);
        v.copy_label_from(source);
        v.display_format.clone_from(&source.display_format);
        v.value_label_name.clone_from(&source.value_label_name);
        out.add_variable(v)?;
    }
    for (j, stat) in stats.iter().enumerate() {
        let source_var = stat.var().and_then(|name| ds.variable(name));
        let kind = match stat {
            TableStat::Freq | TableStat::Count(_) => StataStorageType::Long,
            TableStat::Sum(_) => StataStorageType::Double,
            TableStat::Min(_) | TableStat::Max(_) => {
                source_var.map_or(StataStorageType::Float, StataVariable::storage_type)
            }
            _ => {
                if source_var.is_some_and(|sv| {
                    matches!(
                        sv.storage_type(),
                        StataStorageType::Double | StataStorageType::Long
                    )
                }) {
                    StataStorageType::Double
                } else {
                    StataStorageType::Float
                }
            }
        };
        let mut column = ColumnData::empty_of_type(kind, groups.len());
        for (row, result) in results.iter().enumerate() {
            if let Some(v) = result[j] {
                column.set_value(row, StataValue::Numeric(StataNum::Finite(v)))?;
            }
        }
        let mut v = StataVariable::new(format!("{stub}{}", j + 1), column);
        v.set_label_bytes(Some(
            crate::byte_text::text_to_bytes(&stat.label()).into_owned(),
        ));
        v.display_format = match stat {
            TableStat::Freq | TableStat::Count(_) => "%9.0gc".to_string(),
            TableStat::Sum(_) | TableStat::Sd(_) | TableStat::Iqr(_) => "%9.0g".to_string(),
            _ => source_var.map_or_else(|| "%9.0g".to_string(), |sv| sv.display_format.clone()),
        };
        out.add_variable(v)?;
    }
    out.set_value_labels(ds.shared_value_labels());
    // Black-box Stata 19.5: `table ..., replace` preserves the dataset label, all `_dta[*]`
    // characteristics, and characteristics of the kept grouping variables.
    out.set_dataset_label_bytes(ds.dataset_label_raw_bytes().map(<[u8]>::to_vec));
    let kept_vars: std::collections::HashSet<&str> = out_vars.iter().map(String::as_str).collect();
    for ((target, name), value) in ds.all_characteristics_raw_bytes() {
        if target == crate::dataset::CHAR_TARGET_DTA || kept_vars.contains(target.as_str()) {
            out.set_characteristic_bytes(target, name, value);
        }
    }
    out.set_sort_keys(sort_vars);
    session.set_dataset(out);
    Ok(())
}

/// The groups of a cell of `table`, and the number of its level in each dimension (none: a margin).
type TableCellParts = (Vec<usize>, Option<Vec<Option<usize>>>);

fn number_or_nan(column: &ColumnData, row: usize) -> f64 {
    let number = column.get_num(row).and_then(StataNum::finite);
    number.unwrap_or(f64::NAN)
}

/// One cell of `table`, with the values of one variable for all statistics of that variable.
#[derive(Default)]
struct TableCell<'a> {
    /// The rows of the cell, in one or more parts.
    rows: Vec<&'a [usize]>,
    n_rows: usize,
    /// The sum of the weights of `rows`.
    weight: f64,
    /// The values of the variable with their weights, in the order of `rows`.
    pairs: Vec<(f64, f64)>,
    pairs_weight: f64,
    mean: f64,
    /// For percentiles with weights: `pairs` by value.
    sorted: Vec<(f64, f64)>,
    /// For percentiles without weights: the values, in the order that earlier percentiles left.
    values: Vec<f64>,
}

impl TableCell<'_> {
    /// Take the values of the next variable; a missing value is NaN.
    fn load(&mut self, weighted: bool, pairs: impl Iterator<Item = (f64, f64)>) {
        self.sorted.clear();
        self.values.clear();
        self.pairs.clear();
        self.pairs.reserve(self.n_rows);
        pairs
            .filter(|(y, _)| !y.is_nan())
            .for_each(|pair| self.pairs.push(pair));
        self.pairs_weight = match weighted {
            true => self.pairs.iter().map(|(_, w)| *w).sum(),
            false => self.pairs.len() as f64,
        };
        self.mean = self.pairs.iter().map(|(y, w)| y * w).sum::<f64>() / self.pairs_weight;
    }
}

/// Stata 17+ `table [rowspec] [colspec] [if] [in] [weight] [, statistic(stat [varlist]) nformat() nototals ...]`.
#[allow(clippy::too_many_lines)]
fn exec_table_v17(
    session: &mut StataSession,
    main: &str,
    opts: &[crate::commands::ParsedOption],
) -> Result<(), SessionError> {
    let canonical_table_stat_name = |s: &str| -> String {
        match s {
            "freq" => "frequency".to_string(),
            "sum" => "total".to_string(),
            "rawsum" => "rawtotal".to_string(),
            "n" => "count".to_string(),
            other => other.to_string(),
        }
    };
    let is_valid_v17_stat = |s: &str| -> (bool, bool) {
        // Returns `(known, requires_var)`.
        match s {
            "freq" | "frequency" | "sumw" | "fvfrequency" | "percent" | "fvpercent"
            | "proportion" | "fvproportion" | "rawpercent" | "rawproportion" | "count" | "n" => {
                (true, false)
            }
            "mean" | "sd" | "variance" | "var" | "semean" | "cv" | "sum" | "total" | "rawsum"
            | "rawtotal" | "min" | "max" | "range" | "median" | "p50" | "iqr" | "q1" | "q2"
            | "q3" | "skewness" | "kurtosis" | "geomean" | "first" | "last" | "firstnm"
            | "lastnm" => (true, true),
            p if p.starts_with('p')
                && p[1..].parse::<u32>().is_ok_and(|k| (1..=99).contains(&k)) =>
            {
                (true, true)
            }
            _ => (false, false),
        }
    };

    let mut stat_specs: Vec<(String, Vec<String>, Vec<Vec<String>>)> = Vec::new();
    let mut showcounts = false;
    let mut nformat: Option<String> = None;
    let mut opt_stat_nformats: Vec<(String, String)> = Vec::new();
    let mut opt_default_sformat: Option<String> = None;
    let mut opt_stat_sformats: Vec<(String, String)> = Vec::new();
    let mut totals_raw: Option<String> = None;
    let mut keep_missing = false;
    let mut nototals = false;
    let mut listwise = false;
    let mut table_name = "Table".to_string();
    for opt in opts {
        let l = opt.name.to_ascii_lowercase();
        if opt_is(&l, "statistic", 4) {
            let raw_arg = opt.arg.as_deref().unwrap_or("").trim();
            let (arg_main, sub_raw) = split_options(raw_arg);
            let arg = arg_main.trim();
            let mut toks = arg.split_whitespace();
            let Some(st_raw) = toks.next() else {
                return Err(SessionError::syntax(
                    "statistic() requires a statistic name",
                ));
            };
            let st_lower = st_raw.to_ascii_lowercase();
            let (known, req_var) = is_valid_v17_stat(&st_lower);
            if !known {
                return Err(SessionError::runtime(
                    198,
                    format!("statistic {st_raw} not allowed"),
                ));
            }
            let rest_vars: String = toks.collect::<Vec<_>>().join(" ");
            let vars = if rest_vars.trim().is_empty() {
                if req_var {
                    return Err(SessionError::runtime(
                        198,
                        format!("statistic {st_raw} requires a variable"),
                    ));
                }
                Vec::new()
            } else {
                if matches!(
                    st_lower.as_str(),
                    "fvfrequency" | "fvpercent" | "fvproportion"
                ) {
                    return Err(SessionError::not_implemented(format!(
                        "table, statistic({st_raw} {rest_vars}) factor-level expansion"
                    )));
                }
                resolve_varlist(session.dataset(), rest_vars.trim(), false)?
            };
            let mut across_groups: Vec<Vec<String>> = Vec::new();
            let mut across_seen = false;
            if !sub_raw.trim().is_empty() {
                for sub in parse_options(sub_raw)? {
                    if sub.name == "across" {
                        if across_seen {
                            return Err(SessionError::runtime(
                                198,
                                "option across() specified more than once",
                            ));
                        }
                        across_seen = true;
                        if !matches!(
                            st_lower.as_str(),
                            "percent"
                                | "proportion"
                                | "rawpercent"
                                | "rawproportion"
                                | "fvpercent"
                                | "fvproportion"
                        ) {
                            return Err(SessionError::runtime(
                                198,
                                format!("option across() not allowed with statistic {st_raw}"),
                            ));
                        }
                        let a_raw = sub
                            .arg
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                SessionError::runtime(198, "across() requires a dimension varlist")
                            })?;
                        // Each whitespace-separated term in `across(...)` yields its own percentage
                        // column (`across(r c)` -> two marginal percentages); `#`-joined terms
                        // (`across(r#c)`) form a single joint denominator across those dimensions.
                        for tok in a_raw.split_whitespace() {
                            if tok.contains('#') {
                                let mut joint = Vec::new();
                                for part in tok.split('#') {
                                    let part = part.trim();
                                    if part.is_empty() {
                                        return Err(SessionError::runtime(
                                            198,
                                            format!("invalid across() specification '{tok}'"),
                                        ));
                                    }
                                    let resolved = resolve_varlist(session.dataset(), part, false)?;
                                    for v in resolved {
                                        if !joint.contains(&v) {
                                            joint.push(v);
                                        }
                                    }
                                }
                                if !across_groups.contains(&joint) {
                                    across_groups.push(joint);
                                }
                            } else {
                                for v in resolve_varlist(session.dataset(), tok, false)? {
                                    let grp = vec![v];
                                    if !across_groups.contains(&grp) {
                                        across_groups.push(grp);
                                    }
                                }
                            }
                        }
                    } else {
                        return Err(SessionError::runtime(
                            198,
                            format!("option {} not allowed in statistic()", sub.name),
                        ));
                    }
                }
            }
            stat_specs.push((canonical_table_stat_name(&st_lower), vars, across_groups));
        } else if l == "nformat" {
            if let Some(a) = opt.arg.as_deref() {
                let toks = split_quoted_tokens(a.trim())?;
                if let Some(first) = toks.first() {
                    let fmt = unquote_stata_string(first).unwrap_or_else(|_| first.clone());
                    let is_hex_fmt = matches!(fmt.as_str(), "%21x" | "%-21x");
                    if !fmt.starts_with('%')
                        || (!is_hex_fmt
                            && crate::runtime::expr_ext::format_display(
                                StataNum::Finite(0.0),
                                &fmt,
                            )
                            .is_none())
                    {
                        return Err(SessionError::runtime(7, format!("invalid format {fmt}")));
                    }
                    if toks.len() > 1 {
                        for st in &toks[1..] {
                            let raw_st = unquote_stata_string(st).unwrap_or_else(|_| st.clone());
                            let sk = canonical_table_stat_name(&raw_st);
                            opt_stat_nformats.push((sk, fmt.clone()));
                        }
                    } else {
                        // A later statistic-less `nformat(%fmt)` overrides earlier stat-specific ones.
                        opt_stat_nformats.clear();
                        nformat = Some(fmt);
                    }
                }
            }
        } else if opt_is(&l, "sformat", 4) {
            if let Some(a) = opt.arg.as_deref() {
                let toks = split_quoted_tokens(a.trim())?;
                if let Some(first) = toks.first() {
                    let fmt = unquote_stata_string(first).unwrap_or_else(|_| first.clone());
                    if toks.len() > 1 {
                        for st in &toks[1..] {
                            let raw_st = unquote_stata_string(st).unwrap_or_else(|_| st.clone());
                            let sk = canonical_table_stat_name(&raw_st);
                            opt_stat_sformats.push((sk, fmt.clone()));
                        }
                    } else {
                        opt_default_sformat = Some(fmt);
                    }
                }
            }
        } else if matches!(l.as_str(), "totals" | "total") {
            if let Some(a) = opt.arg.as_deref() {
                totals_raw = Some(a.trim().to_string());
            }
        } else if opt_is(&l, "missing", 1) {
            keep_missing = true;
        } else if matches!(l.as_str(), "nototals" | "nototal") {
            nototals = true;
        } else if l == "listwise" {
            opt.no_arg()?;
            listwise = true;
        } else if l == "name" {
            let nm = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("name() requires a collection name"))?;
            table_name = nm.to_string();
        } else if matches!(
            l.as_str(),
            "append" | "replace" | "style" | "title" | "note" | "zerocounts"
        ) {
            // Accepted Stata 17+ table options.
        } else if l == "showcounts" && opt.arg.is_none() {
            showcounts = true;
        } else if l == "command" {
            return Err(SessionError::not_implemented("table, command()"));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (body, weight_spec) = crate::estimation::sample::extract_weight_clause(main)?;
    if showcounts {
        // Black-box Stata 19.5: `statistic(count ...)` of all variables, where the first one is or
        // at the end.
        let mut counted: Vec<String> = Vec::new();
        for name in stat_specs.iter().flat_map(|(_, vars, _)| vars) {
            if !counted.contains(name) {
                counted.push(name.clone());
            }
        }
        let is_count = |(stat, _, across): &(String, Vec<String>, Vec<Vec<String>>)| {
            stat == "count" && across.is_empty()
        };
        let place = stat_specs.iter().position(is_count);
        stat_specs.retain(|spec| !is_count(spec));
        if !counted.is_empty() {
            let place = place.unwrap_or(stat_specs.len());
            stat_specs.insert(place, ("count".to_string(), counted, Vec::new()));
        }
    }
    if stat_specs.is_empty() {
        if weight_spec.is_some() {
            stat_specs.push(("sumw".to_string(), Vec::new(), Vec::new()));
        } else {
            stat_specs.push(("frequency".to_string(), Vec::new(), Vec::new()));
        }
    }
    let (dims_raw, if_expr, in_range) = extract_if_in(&body)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();

    // Evaluate optional weights across active rows and validate per weight kind.
    let weight_kind = weight_spec.as_ref().map(|w| w.kind);
    let mut row_weights: Vec<f64> = Vec::new();
    let mut active_rows: Vec<usize> = Vec::new();
    if let Some(ref ws) = weight_spec {
        row_weights = vec![1.0; ds.n_obs()];
        let w_ast = parse_expr(&ws.expr)?;
        let bound = BoundNumExpr::compile(&w_ast, session, None, false)
            .map(|bound| (bound, BoundEvalCtx::from_session(session)));
        for r in sample.rows() {
            let value = match &bound {
                Some((bound, ctx)) => Some(StataValue::Numeric(bound.eval_pure(ctx, r))),
                None => eval_expr(&w_ast, session, Some(r)).ok(),
            };
            let Some(StataValue::Numeric(StataNum::Finite(wv))) = value else {
                continue;
            };
            match ws.kind {
                crate::estimation::sample::WeightKind::Frequency => {
                    if wv < 0.0 || wv.fract() != 0.0 {
                        return Err(SessionError::runtime(
                            401,
                            "may not use noninteger or negative frequency weights",
                        ));
                    }
                    if wv == 0.0 {
                        continue;
                    }
                }
                crate::estimation::sample::WeightKind::Analytic
                | crate::estimation::sample::WeightKind::Probability => {
                    if wv < 0.0 {
                        return Err(SessionError::runtime(402, "negative weights not allowed"));
                    }
                    if wv == 0.0 {
                        continue;
                    }
                }
                crate::estimation::sample::WeightKind::Importance => {
                    if wv == 0.0 {
                        continue;
                    }
                }
            }
            row_weights[r] = wv;
            active_rows.push(r);
        }
    } else {
        active_rows.extend(sample.rows());
    }

    if listwise {
        let mut req_vars: Vec<String> = Vec::new();
        for (_, vars, _) in &stat_specs {
            for v in vars {
                if !req_vars.contains(v) {
                    req_vars.push(v.clone());
                }
            }
        }
        for vn in &req_vars {
            let column = ds.variable(vn).map(StataVariable::data);
            active_rows.retain(|&r| {
                column
                    .and_then(|c| c.get_num(r))
                    .and_then(|n| n.finite())
                    .is_some()
            });
        }
    }

    // Detect `(var) (result)` summary table mode vs grouping-variable mode.
    let cleaned_dims = dims_raw.replace(['(', ')'], " ");
    let dim_tokens: Vec<&str> = cleaned_dims.split_whitespace().collect();
    let var_result_mode = dim_tokens.is_empty()
        || dim_tokens.iter().all(|t| {
            matches!(
                t.to_ascii_lowercase().as_str(),
                "var" | "result" | "colname" | "cmdset"
            )
        });

    let sum_weights = |rows: &[usize]| -> f64 {
        match weight_kind {
            Some(_) => rows.iter().map(|&r| row_weights[r]).sum(),
            None => rows.len() as f64,
        }
    };
    let compute_one = |stat_name: &str,
                       var: Option<&str>,
                       cell: &mut TableCell<'_>,
                       total_w: f64,
                       total_n: usize|
     -> Option<f64> {
        use crate::estimation::sample::WeightKind;
        let (n_rows, row_sum_w) = (cell.n_rows, cell.weight);
        let is_fw = weight_kind == Some(WeightKind::Frequency);
        let is_aw = weight_kind == Some(WeightKind::Analytic);
        let is_pw = weight_kind == Some(WeightKind::Probability);
        let is_iw = weight_kind == Some(WeightKind::Importance);
        match stat_name {
            // Black-box Stata 19.5: `statistic(frequency)` is ALWAYS the unweighted
            // observation count across all weight kinds; `statistic(sumw)` (and the default
            // weighted table) reports the sum of weights.
            "freq" | "frequency" | "fvfrequency" => {
                return Some(n_rows as f64);
            }
            "sumw" => {
                return Some(if weight_kind.is_some() {
                    row_sum_w
                } else {
                    n_rows as f64
                });
            }
            "percent" | "fvpercent" => {
                return (total_w > 0.0).then_some(100.0 * row_sum_w / total_w);
            }
            "proportion" | "fvproportion" => {
                return (total_w > 0.0).then_some(row_sum_w / total_w);
            }
            "rawpercent" => {
                return (total_n > 0).then_some(100.0 * (n_rows as f64) / (total_n as f64));
            }
            "rawproportion" => {
                return (total_n > 0).then_some((n_rows as f64) / (total_n as f64));
            }
            "count" | "n" if var.is_none() => {
                return Some(n_rows as f64);
            }
            _ => {}
        }
        let vn = var?;
        let column = ds.variable(vn)?.data();
        let rows = cell.rows.iter().copied().flatten().copied();
        if stat_name == "first" {
            return rows.min().and_then(|r| column.get_num(r)?.finite());
        }
        if stat_name == "last" {
            return rows.max().and_then(|r| column.get_num(r)?.finite());
        }
        if stat_name == "firstnm" {
            return rows
                .filter_map(|r| column.get_num(r)?.finite().map(|y| (r, y)))
                .min_by_key(|(r, _)| *r)
                .map(|(_, y)| y);
        }
        if stat_name == "lastnm" {
            return rows
                .filter_map(|r| column.get_num(r)?.finite().map(|y| (r, y)))
                .max_by_key(|(r, _)| *r)
                .map(|(_, y)| y);
        }
        let (pairs, sum_w, mean) = (&cell.pairs, cell.pairs_weight, cell.mean);
        let (sorted, values) = (&mut cell.sorted, &mut cell.values);
        if stat_name == "count" || stat_name == "n" {
            // Black-box Stata 19.5: `statistic(count y)` is unweighted across all weight kinds.
            return Some(pairs.len() as f64);
        }
        if pairs.is_empty() {
            return None;
        }
        let n = pairs.len() as f64;
        if sum_w == 0.0 || (!is_iw && sum_w < 0.0) {
            return None;
        }
        // Black-box Stata 19.5: for `[aw]` and `[pw]`, `table` normalizes weights ONCE per
        // cell across all rows in the cell (including rows where `y` is missing):
        // `w_norm_i = w_i * (n_rows / row_sum_w)`. Variance divides by `sum(w_norm_nm) - 1`
        // and `[aw]` total sums `w_norm_i * y_i`. When `y` has no missings, `sum(w_norm_nm) == n`.
        let cell_scale = if (is_aw || is_pw) && row_sum_w > 0.0 {
            (n_rows as f64) / row_sum_w
        } else {
            1.0
        };
        let variance = || -> Option<f64> {
            if is_fw || is_iw {
                (sum_w > 1.0).then(|| {
                    pairs
                        .iter()
                        .map(|(y, w)| w * (y - mean).powi(2))
                        .sum::<f64>()
                        / (sum_w - 1.0)
                })
            } else if is_aw || is_pw {
                let w_norm_sum: f64 = pairs.iter().map(|(_, w)| w * cell_scale).sum();
                (pairs.len() > 1 && w_norm_sum > 1.0).then(|| {
                    pairs
                        .iter()
                        .map(|(y, w)| (w * cell_scale) * (y - mean).powi(2))
                        .sum::<f64>()
                        / (w_norm_sum - 1.0)
                })
            } else {
                (pairs.len() > 1)
                    .then(|| pairs.iter().map(|(y, _)| (y - mean).powi(2)).sum::<f64>() / (n - 1.0))
            }
        };
        let mut pct = |p: f64| {
            if weight_kind.is_none() {
                if values.is_empty() {
                    values.extend(pairs.iter().map(|(y, _)| *y));
                }
                return Some(select_percentile(values, p));
            }
            if sorted.is_empty() {
                sorted.extend_from_slice(pairs);
                sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                // Rows without a value count in a first scaling of the cell's weights.
                if pairs.len() < n_rows {
                    let all = compensated_sum(rows.clone().map(|r| row_weights[r])) / n_rows as f64;
                    for (_, w) in sorted.iter_mut() {
                        *w /= all;
                    }
                }
            }
            // Stata stops with r(3301) when the weights have no mean; here the cell stays blank.
            mean_one_percentile(sorted, p, 0.0)
        };
        match stat_name {
            "mean" => Some(mean),
            "variance" | "var" => variance(),
            "sd" => variance().map(f64::sqrt),
            "semean" => {
                if is_pw {
                    (pairs.len() > 1).then(|| {
                        let s2: f64 = pairs
                            .iter()
                            .map(|(y, w)| (w * (y - mean) / sum_w).powi(2))
                            .sum();
                        ((n / (n - 1.0)) * s2).sqrt()
                    })
                } else {
                    let sd = variance()?.sqrt();
                    let denom = if is_fw || is_iw {
                        sum_w.sqrt()
                    } else {
                        n.sqrt()
                    };
                    Some(sd / denom)
                }
            }
            "cv" => {
                let sd = variance()?.sqrt();
                (mean != 0.0).then_some(sd / mean)
            }
            "sum" | "total" => {
                if is_aw {
                    Some(pairs.iter().map(|(y, w)| (w * cell_scale) * y).sum())
                } else {
                    Some(pairs.iter().map(|(y, w)| y * w).sum())
                }
            }
            "rawsum" | "rawtotal" => Some(pairs.iter().map(|(y, _)| *y).sum()),
            "min" => pairs.iter().map(|(y, _)| *y).reduce(f64::min),
            "max" => pairs.iter().map(|(y, _)| *y).reduce(f64::max),
            "range" => {
                let lo = pairs.iter().map(|(y, _)| *y).reduce(f64::min)?;
                let hi = pairs.iter().map(|(y, _)| *y).reduce(f64::max)?;
                Some(hi - lo)
            }
            "geomean" => {
                if pairs.iter().any(|(y, _)| *y <= 0.0) {
                    None
                } else {
                    let log_mean = pairs.iter().map(|(y, w)| w * y.ln()).sum::<f64>() / sum_w;
                    Some(log_mean.exp())
                }
            }
            "skewness" => {
                let m2 = pairs
                    .iter()
                    .map(|(y, w)| w * (y - mean).powi(2))
                    .sum::<f64>()
                    / sum_w;
                let m3 = pairs
                    .iter()
                    .map(|(y, w)| w * (y - mean).powi(3))
                    .sum::<f64>()
                    / sum_w;
                (m2 > 0.0).then_some(m3 / m2.powf(1.5))
            }
            "kurtosis" => {
                let m2 = pairs
                    .iter()
                    .map(|(y, w)| w * (y - mean).powi(2))
                    .sum::<f64>()
                    / sum_w;
                let m4 = pairs
                    .iter()
                    .map(|(y, w)| w * (y - mean).powi(4))
                    .sum::<f64>()
                    / sum_w;
                (m2 > 0.0).then_some(m4 / (m2 * m2))
            }
            "median" | "p50" | "q2" => pct(50.0),
            "q1" => pct(25.0),
            "q3" => pct(75.0),
            "iqr" => Some(pct(75.0)? - pct(25.0)?),
            p if p.starts_with('p')
                && p[1..].parse::<u32>().is_ok_and(|k| (1..=99).contains(&k)) =>
            {
                pct(f64::from(p[1..].parse::<u32>().expect("checked")))
            }
            _ => None,
        }
    };

    let mut col_headers: Vec<String> = Vec::new();
    let mut col_keys: Vec<String> = Vec::new();
    let mut table_rows: Vec<(String, Vec<Option<f64>>)> = Vec::new();
    let rich_layout: Option<super::putdocx::CollectDocxLayout>;

    if var_result_mode {
        for (_, _, across_groups) in &stat_specs {
            if let Some(av) = across_groups.iter().flatten().next() {
                return Err(SessionError::runtime(
                    198,
                    format!("dimension {av} in across() not found in table"),
                ));
            }
        }
        let total_w = sum_weights(&active_rows);
        let total_n = active_rows.len();
        let mut cell = TableCell {
            rows: vec![&active_rows],
            n_rows: total_n,
            weight: total_w,
            ..TableCell::default()
        };
        let mut loaded = None;
        let mut known = std::collections::HashMap::new();
        let mut value_of = |sname: &str, vn: Option<&str>| -> Option<f64> {
            *known
                .entry((sname.to_string(), vn.map(str::to_string)))
                .or_insert_with(|| {
                    if loaded.as_deref() != vn
                        && let Some(column) = vn.and_then(|v| ds.variable(v))
                    {
                        let pair = |&r: &usize| {
                            let weight = row_weights.get(r).copied().unwrap_or(1.0);
                            (number_or_nan(column.data(), r), weight)
                        };
                        cell.load(weight_kind.is_some(), active_rows.iter().map(pair));
                        loaded = vn.map(str::to_string);
                    }
                    compute_one(sname, vn, &mut cell, total_w, total_n)
                })
        };
        let mut stat_names: Vec<String> = Vec::new();
        let mut all_vars: Vec<String> = Vec::new();
        for (sname, vars, _) in &stat_specs {
            if !stat_names.contains(sname) {
                stat_names.push(sname.clone());
                col_keys.push(sname.clone());
                col_headers.push(default_table_result_label(sname));
            }
            for v in vars {
                if !all_vars.contains(v) {
                    all_vars.push(v.clone());
                }
            }
        }
        if all_vars.is_empty() {
            all_vars.push("Total".to_string());
        }
        for v in &all_vars {
            let mut row_vals = Vec::with_capacity(stat_names.len());
            for sname in &stat_names {
                let vn = (v != "Total").then_some(v.as_str());
                row_vals.push(value_of(sname, vn));
            }
            table_rows.push((v.clone(), row_vals));
        }

        // Build rich `CollectDocxLayout` for totals-only / `(var) (result)` tables.
        let mut layout = super::putdocx::CollectDocxLayout {
            default_nformat: nformat.clone(),
            default_sformat: opt_default_sformat.clone(),
            ..Default::default()
        };
        let mut result_levels = Vec::new();
        for s in &stat_names {
            result_levels.push((s.clone(), default_table_result_label(s)));
            if layout.default_nformat.is_none() {
                if matches!(s.as_str(), "percent" | "fvpercent" | "rawpercent") {
                    layout.stat_nformats.insert(s.clone(), "%9.2f".to_string());
                } else if matches!(s.as_str(), "proportion" | "fvproportion" | "rawproportion") {
                    layout.stat_nformats.insert(s.clone(), "%9.4g".to_string());
                } else if matches!(s.as_str(), "total" | "sum" | "rawtotal" | "rawsum") {
                    layout
                        .stat_nformats
                        .insert(s.clone(), "%12.6gc".to_string());
                }
            }
        }
        for (sk, fmt) in &opt_stat_nformats {
            layout.stat_nformats.insert(sk.clone(), fmt.clone());
        }
        for (sk, fmt) in &opt_stat_sformats {
            layout.stat_sformats.insert(sk.clone(), fmt.clone());
        }
        layout.dims.insert(
            "result".to_string(),
            super::putdocx::CollectDimInfo {
                name: "result".to_string(),
                label: "Result".to_string(),
                levels: result_levels,
                level_override: None,
                title_override: Some(super::putdocx::HeaderTitleMode::Hide),
            },
        );
        let multi_var = all_vars.len() > 1 && all_vars[0] != "Total";
        let has_real_var = all_vars.iter().any(|v| v != "Total");
        let explicit_var = dims_raw
            .replace(['(', ')'], " ")
            .split(|c: char| c.is_whitespace() || c == '#')
            .any(|t| t.eq_ignore_ascii_case("var"));
        let has_pct_or_prop = stat_names.iter().any(|s| {
            matches!(
                s.as_str(),
                "percent" | "proportion" | "rawpercent" | "rawproportion"
            )
        });
        let include_var_dim = multi_var || (has_real_var && (explicit_var || has_pct_or_prop));
        if include_var_dim {
            let vlevels = all_vars
                .iter()
                .map(|v| {
                    let lbl = ds
                        .variable(v)
                        .and_then(|var| var.label.as_deref())
                        .filter(|l| !l.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| v.clone());
                    (v.clone(), lbl)
                })
                .collect();
            layout.dims.insert(
                "var".to_string(),
                super::putdocx::CollectDimInfo {
                    name: "var".to_string(),
                    label: "Variables".to_string(),
                    levels: vlevels,
                    level_override: None,
                    title_override: Some(super::putdocx::HeaderTitleMode::Hide),
                },
            );
        }
        for (spec_idx, (sname, vars, _)) in stat_specs.iter().enumerate() {
            let statcmd_idx = spec_idx + 1;
            if vars.is_empty() {
                if let Some(val) = value_of(sname, None) {
                    let tags = vec![("result".to_string(), sname.clone())];
                    layout.cells.insert(tags.clone(), val);
                    layout.cell_statcmds.insert(tags, statcmd_idx);
                }
            } else {
                for v in vars {
                    if let Some(val) = value_of(sname, Some(v.as_str())) {
                        let mut tags = vec![("result".to_string(), sname.clone())];
                        if include_var_dim {
                            tags.push(("var".to_string(), v.clone()));
                        }
                        tags.sort();
                        layout.cells.insert(tags.clone(), val);
                        layout.cell_statcmds.insert(tags, statcmd_idx);
                    }
                }
            }
        }
        let trimmed_vr = dims_raw.trim();
        if trimmed_vr.is_empty() {
            layout.row_dims = if include_var_dim {
                if stat_names.len() > 1 {
                    vec!["result".to_string(), "var".to_string()]
                } else {
                    vec!["var".to_string()]
                }
            } else {
                vec!["result".to_string()]
            };
            layout.col_dims = Vec::new();
        } else {
            let (raw_r, raw_c, raw_t) = parse_mixed_table_groups(trimmed_vr);
            let mut r_dims: Vec<String> =
                raw_r.into_iter().map(|s| s.to_ascii_lowercase()).collect();
            let mut c_dims: Vec<String> =
                raw_c.into_iter().map(|s| s.to_ascii_lowercase()).collect();
            let t_dims: Vec<String> = raw_t.into_iter().map(|s| s.to_ascii_lowercase()).collect();
            let has_var = r_dims.iter().any(|s| s == "var")
                || c_dims.iter().any(|s| s == "var")
                || t_dims.iter().any(|s| s == "var");
            let has_result = r_dims.iter().any(|s| s == "result")
                || c_dims.iter().any(|s| s == "result")
                || t_dims.iter().any(|s| s == "result");
            if r_dims.is_empty() && c_dims.is_empty() {
                if !has_result && (stat_names.len() > 1 || !include_var_dim) {
                    r_dims.push("result".to_string());
                }
                if include_var_dim && !has_var {
                    r_dims.push("var".to_string());
                }
            } else {
                if include_var_dim && !has_var {
                    if r_dims.is_empty() {
                        r_dims.push("var".to_string());
                    } else if c_dims.is_empty() {
                        c_dims.push("var".to_string());
                    } else {
                        r_dims.push("var".to_string());
                    }
                }
                if !has_result {
                    if r_dims.is_empty() {
                        r_dims.push("result".to_string());
                    } else if c_dims.is_empty() {
                        c_dims.push("result".to_string());
                    } else if stat_names.len() > 1 {
                        r_dims.push("result".to_string());
                    }
                }
            }
            layout.row_dims = r_dims;
            layout.col_dims = c_dims;
            layout.tab_dims = t_dims;
        }
        rich_layout = Some(layout);
    } else {
        // Grouping variables in `dims_raw` (excluding `var`/`result` pseudo-dimensions).
        let real_dim_raw: Vec<&str> = dim_tokens
            .iter()
            .copied()
            .filter(|t| !matches!(t.to_ascii_lowercase().as_str(), "var" | "result"))
            .collect();
        let dims = resolve_varlist(ds, &real_dim_raw.join(" "), false)?;
        for (_, _, across_groups) in &stat_specs {
            for av in across_groups.iter().flatten() {
                if !dims.contains(av) {
                    return Err(SessionError::runtime(
                        198,
                        format!("dimension {av} in across() not found in table"),
                    ));
                }
            }
        }
        let mut included_rows = active_rows;
        if !keep_missing {
            retain_rows_with_values(ds, &dims, &mut included_rows);
        }
        let groups = table_groups(ds, &dims, &included_rows);
        let total_w = sum_weights(&included_rows);
        let total_n = included_rows.len();
        // The values of each dimension in order, and the number of its value for each group.
        let dim_levels: Vec<Vec<StataValue>> = (0..dims.len())
            .map(|d| {
                let mut levels: Vec<StataValue> =
                    groups.iter().map(|(key, _)| key[d].clone()).collect();
                levels.sort_by(cmp_table_value);
                levels.dedup();
                levels
            })
            .collect();
        let level_number = |d: usize, value: &StataValue| -> Option<usize> {
            let below = |level: &StataValue| cmp_table_value(level, value) == Ordering::Less;
            let start = dim_levels[d].partition_point(below);
            let same = dim_levels[d][start..].iter().position(|l| l == value)?;
            Some(start + same)
        };
        let group_levels: Vec<Vec<Option<usize>>> = groups
            .iter()
            .map(|(key, _)| (0..dims.len()).map(|d| level_number(d, &key[d])).collect())
            .collect();
        let mut expanded_stats: Vec<(String, Option<String>, Vec<String>, usize)> = Vec::new();
        for (spec_idx, (sname, vars, across_groups)) in stat_specs.iter().enumerate() {
            let statcmd_idx = spec_idx + 1;
            let group_iter: Vec<Vec<String>> = if across_groups.is_empty() {
                vec![Vec::new()]
            } else {
                across_groups.clone()
            };
            if vars.is_empty() {
                for ag in &group_iter {
                    let hdr = if group_iter.len() > 1 {
                        format!("{sname}({})", ag.join("#"))
                    } else {
                        sname.clone()
                    };
                    col_keys.push(sname.clone());
                    col_headers.push(hdr);
                    expanded_stats.push((sname.clone(), None, ag.clone(), statcmd_idx));
                }
            } else {
                for v in vars {
                    for ag in &group_iter {
                        let hdr = if group_iter.len() > 1 {
                            format!("{sname}({v},{})", ag.join("#"))
                        } else {
                            format!("{sname}({v})")
                        };
                        col_keys.push(sname.clone());
                        col_headers.push(hdr);
                        expanded_stats.push((
                            sname.clone(),
                            Some(v.clone()),
                            ag.clone(),
                            statcmd_idx,
                        ));
                    }
                }
            }
        }
        // The weights and rows of all groups that agree with `cell` outside of `across`. The first
        // question adds up the answers to all questions of its kind, in the order of the groups.
        let mut denominators = std::collections::HashMap::new();
        let mut denominator = |across: &[String], cell: &[Option<usize>]| -> (f64, usize) {
            let fixed: Vec<Option<usize>> = dims
                .iter()
                .zip(cell)
                .map(|(dim, level)| level.filter(|_| !across.contains(dim)))
                .collect();
            if !denominators.contains_key(&fixed) {
                let mut sums = std::collections::HashMap::new();
                for ((_, rows), levels) in groups.iter().zip(&group_levels) {
                    let key: Vec<Option<usize>> =
                        fixed.iter().zip(levels).map(|(f, l)| f.and(*l)).collect();
                    let (dw, dn) = sums.entry(key).or_insert((0.0, 0));
                    *dw += sum_weights(rows);
                    *dn += rows.len();
                }
                denominators.extend(sums);
            }
            denominators.get(&fixed).copied().unwrap_or((0.0, 0))
        };
        // The statistics of one variable follow each other.
        let mut by_variable: Vec<usize> = (0..expanded_stats.len()).collect();
        by_variable.sort_by_key(|&i| {
            let same =
                |stat: &(String, Option<String>, Vec<String>, usize)| stat.1 == expanded_stats[i].1;
            expanded_stats.iter().position(same)
        });
        // The statistics of `cells`, each made of some `parts` of the rows. `part_of` holds the part
        // of each row (empty: there is only one). Each variable is read once, in the order of the
        // data, and written part by part: cells then read neighbouring numbers. Percentages of a
        // cell without levels are shares of the whole table.
        let mut cell_values = |parts: &[&[usize]],
                               part_of: &[u32],
                               cells: &[TableCellParts]|
         -> Vec<Vec<Option<f64>>> {
            let mut results = vec![vec![None; expanded_stats.len()]; cells.len()];
            if cells.is_empty() {
                return results;
            }
            let mut starts = vec![0; parts.len()];
            for part in 1..parts.len() {
                starts[part] = starts[part - 1] + parts[part - 1].len();
            }
            let part_by_part = |read: &dyn Fn(usize) -> f64| -> Vec<f64> {
                let mut next = starts.clone();
                let mut out = vec![0.0; included_rows.len()];
                for &r in &included_rows {
                    let place = &mut next[part_of.get(r).map_or(0, |&part| part as usize)];
                    out[*place] = read(r);
                    *place += 1;
                }
                out
            };
            let weights = match weight_kind {
                Some(_) => part_by_part(&|r| row_weights[r]),
                None => Vec::new(),
            };
            let mut state = TableCell::default();
            for stats in by_variable.chunk_by(|&a, &b| expanded_stats[a].1 == expanded_stats[b].1) {
                let var = expanded_stats[stats[0]].1.as_deref();
                let numbers = var
                    .and_then(|v| ds.variable(v))
                    .map(|column| part_by_part(&|r| number_or_nan(column.data(), r)));
                for ((members, levels), result) in cells.iter().zip(&mut results) {
                    let places = || {
                        let place = |&part: &usize| starts[part]..starts[part] + parts[part].len();
                        members.iter().flat_map(place)
                    };
                    state.rows.clear();
                    state.rows.extend(members.iter().map(|&part| parts[part]));
                    state.n_rows = state.rows.iter().map(|rows| rows.len()).sum();
                    state.weight = match weight_kind {
                        Some(_) => places().map(|i| weights[i]).sum(),
                        None => state.n_rows as f64,
                    };
                    if let Some(numbers) = &numbers {
                        let weight_at = |i: usize| weights.get(i).copied().unwrap_or(1.0);
                        let pairs = places().map(|i| (numbers[i], weight_at(i)));
                        state.load(weight_kind.is_some(), pairs);
                    }
                    for &i in stats {
                        let (s, _, across, _) = &expanded_stats[i];
                        let (denom_w, denom_n) = match levels {
                            Some(levels) if !across.is_empty() => denominator(across, levels),
                            _ => (total_w, total_n),
                        };
                        result[i] = compute_one(s, var, &mut state, denom_w, denom_n);
                    }
                }
            }
            results
        };
        let parts: Vec<&[usize]> = groups.iter().map(|(_, rows)| rows.as_slice()).collect();
        let mut group_of: Vec<u32> = Vec::new();
        if weight_kind.is_some() || expanded_stats.iter().any(|stat| stat.1.is_some()) {
            group_of = vec![0; ds.n_obs()];
            for (group, rows) in (0_u32..).zip(&parts) {
                rows.iter().for_each(|&r| group_of[r] = group);
            }
        }
        let complete: Vec<TableCellParts> = group_levels
            .iter()
            .enumerate()
            .map(|(g, levels)| (vec![g], Some(levels.clone())))
            .collect();
        for ((key, _), values) in groups.iter().zip(cell_values(&parts, &group_of, &complete)) {
            let rlabel = key.iter().map(text_of).collect::<Vec<_>>().join(" / ");
            table_rows.push((rlabel, values));
        }
        if !nototals && !included_rows.is_empty() {
            let mut total = cell_values(&[included_rows.as_slice()], &[], &[(vec![0], None)]);
            table_rows.push(("Total".to_string(), total.remove(0)));
        }

        // Build general multidimensional `CollectDocxLayout` for `putdocx collect`
        // (supports 1-way, 2-way, 3-way, N-way, `() (g)`, `(g result) (h)`, multi-var stats,
        // variable labels, value labels, and later `collect layout`/`label`/`style`/`title`/`notes`).
        let label_for_dim = |dim_name: &str, val: &StataValue| -> String {
            if let StataValue::Numeric(StataNum::Finite(x)) = val
                && x.fract() == 0.0
                && *x >= f64::from(i32::MIN)
                && *x <= f64::from(i32::MAX)
                && let Some(var) = ds.variable(dim_name)
                && let Some(lbl_name) = var.value_label_name.as_deref()
                && let Some(lbl_map) = ds.value_labels().get(lbl_name)
                && let Some(lbl_text) = lbl_map.get(&(*x as i32))
            {
                return lbl_text.clone();
            }
            text_of(val)
        };
        let (raw_r_spec, raw_c_spec, raw_t_spec) = parse_mixed_table_groups(&dims_raw);
        let resolve_spec_toks = |toks: &[String]| -> Vec<String> {
            let mut out = Vec::new();
            for tok in toks {
                let lower = tok.to_ascii_lowercase();
                if matches!(lower.as_str(), "result" | "var") {
                    if !out.contains(&lower) {
                        out.push(lower);
                    }
                } else if let Ok(vars) = resolve_varlist(ds, tok, false) {
                    for v in vars {
                        if !out.contains(&v) {
                            out.push(v);
                        }
                    }
                }
            }
            out
        };
        let spec_r = resolve_spec_toks(&raw_r_spec);
        let spec_c = resolve_spec_toks(&raw_c_spec);
        let spec_t = resolve_spec_toks(&raw_t_spec);

        // Parse optional `totals(dimlist)` margin specs (e.g. `totals(g)` -> margin fixing `g`,
        // summing over all other dims so `h` has Total and `g` does not).
        let totals_margins: Option<Vec<Vec<String>>> = if let Some(ref tr) = totals_raw {
            let mut margins: Vec<Vec<String>> = Vec::new();
            for tok in tr.split_whitespace() {
                if tok.contains('#') {
                    let mut fixed: Vec<String> = Vec::new();
                    for part in tok.split('#') {
                        if let Ok(vs) = resolve_varlist(ds, part.trim(), false) {
                            for v in vs {
                                if dims.contains(&v) && !fixed.contains(&v) {
                                    fixed.push(v);
                                }
                            }
                        }
                    }
                    fixed.sort();
                    if !margins.contains(&fixed) {
                        margins.push(fixed);
                    }
                } else if let Ok(vs) = resolve_varlist(ds, tok, false) {
                    for v in vs {
                        if dims.contains(&v) {
                            let fixed = vec![v];
                            if !margins.contains(&fixed) {
                                margins.push(fixed);
                            }
                        }
                    }
                }
            }
            if margins.is_empty() {
                None
            } else {
                Some(margins)
            }
        } else {
            None
        };

        let mut layout = super::putdocx::CollectDocxLayout {
            default_nformat: nformat.clone(),
            default_sformat: opt_default_sformat.clone(),
            ..Default::default()
        };

        // Collect sorted unique levels per data dimension.
        let mut dim_val_lists: Vec<Vec<Option<StataValue>>> = Vec::with_capacity(dims.len());
        for (dname, vals_u) in dims.iter().zip(&dim_levels) {
            let mut levels: Vec<(String, String)> = vals_u
                .iter()
                .map(|v| (text_of(v), label_for_dim(dname, v)))
                .collect();
            let mut opt_vals: Vec<Option<StataValue>> = vals_u.iter().cloned().map(Some).collect();
            let dim_has_total = !nototals
                && !included_rows.is_empty()
                && match totals_margins {
                    None => true,
                    Some(ref margins) => margins.iter().any(|fixed| !fixed.contains(dname)),
                };
            if dim_has_total {
                levels.push((".m".to_string(), "Total".to_string()));
                opt_vals.push(None);
            }
            let dim_label = ds
                .variable(dname)
                .and_then(|v| v.label.as_deref())
                .filter(|l| !l.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| dname.clone());
            layout.dims.insert(
                dname.clone(),
                super::putdocx::CollectDimInfo {
                    name: dname.clone(),
                    label: dim_label,
                    levels,
                    level_override: None,
                    title_override: None,
                },
            );
            dim_val_lists.push(opt_vals);
        }

        // Collect unique `result` and `var` dimensions from `expanded_stats`.
        let mut unique_stats: Vec<String> = Vec::new();
        let mut unique_vars: Vec<String> = Vec::new();
        for (sname, v_opt, _, _) in &expanded_stats {
            if !unique_stats.contains(sname) {
                unique_stats.push(sname.clone());
            }
            if let Some(vn) = v_opt
                && !unique_vars.contains(vn)
            {
                unique_vars.push(vn.clone());
            }
        }
        let explicit_result = spec_r.iter().any(|s| s == "result")
            || spec_c.iter().any(|s| s == "result")
            || spec_t.iter().any(|s| s == "result");
        let explicit_var = spec_r.iter().any(|s| s == "var")
            || spec_c.iter().any(|s| s == "var")
            || spec_t.iter().any(|s| s == "var");
        let has_pct_or_prop = unique_stats.iter().any(|s| {
            matches!(
                s.as_str(),
                "percent" | "proportion" | "rawpercent" | "rawproportion"
            )
        });
        let has_multi_var = unique_vars.len() > 1;
        let include_var_dim = has_multi_var
            || (!unique_vars.is_empty() && (explicit_var || (!explicit_result && has_pct_or_prop)));
        let result_levels: Vec<(String, String)> = unique_stats
            .iter()
            .map(|s| (s.clone(), default_table_result_label(s)))
            .collect();
        for s in &unique_stats {
            if layout.default_nformat.is_none() {
                if matches!(s.as_str(), "percent" | "fvpercent" | "rawpercent") {
                    layout.stat_nformats.insert(s.clone(), "%9.2f".to_string());
                } else if matches!(s.as_str(), "proportion" | "fvproportion" | "rawproportion") {
                    layout.stat_nformats.insert(s.clone(), "%9.4g".to_string());
                } else if matches!(s.as_str(), "total" | "sum" | "rawtotal" | "rawsum") {
                    layout
                        .stat_nformats
                        .insert(s.clone(), "%12.6gc".to_string());
                }
            }
        }
        for (sk, fmt) in &opt_stat_nformats {
            layout.stat_nformats.insert(sk.clone(), fmt.clone());
        }
        for (sk, fmt) in &opt_stat_sformats {
            layout.stat_sformats.insert(sk.clone(), fmt.clone());
        }
        layout.dims.insert(
            "result".to_string(),
            super::putdocx::CollectDimInfo {
                name: "result".to_string(),
                label: "Result".to_string(),
                levels: result_levels,
                level_override: None,
                title_override: Some(super::putdocx::HeaderTitleMode::Hide),
            },
        );
        if include_var_dim {
            let var_levels: Vec<(String, String)> = unique_vars
                .iter()
                .map(|vn| {
                    let lbl = ds
                        .variable(vn)
                        .and_then(|v| v.label.as_deref())
                        .filter(|l| !l.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| vn.clone());
                    (vn.clone(), lbl)
                })
                .collect();
            layout.dims.insert(
                "var".to_string(),
                super::putdocx::CollectDimInfo {
                    name: "var".to_string(),
                    label: "Variables".to_string(),
                    levels: var_levels,
                    level_override: None,
                    title_override: Some(super::putdocx::HeaderTitleMode::Hide),
                },
            );
        }

        // Populate all joint & marginal cells across `dim_val_lists` (bounded to avoid blowup).
        let total_combos: usize = dim_val_lists
            .iter()
            .try_fold(1usize, |acc, v| acc.checked_mul(v.len()))
            .unwrap_or(usize::MAX);
        if (1..=10_000).contains(&total_combos) {
            let group_at: std::collections::HashMap<&[Option<usize>], usize> = group_levels
                .iter()
                .enumerate()
                .map(|(g, levels)| (levels.as_slice(), g))
                .collect();
            let combo_levels: Vec<Vec<Option<usize>>> = dim_val_lists
                .iter()
                .enumerate()
                .map(|(d, vals)| {
                    let number = |v: &Option<StataValue>| level_number(d, v.as_ref()?);
                    vals.iter().map(number).collect()
                })
                .collect();
            let mut combos: Vec<(Vec<usize>, Option<usize>)> = Vec::new();
            let mut margin_cells: Vec<TableCellParts> = Vec::new();
            let mut combo_idx = vec![0usize; dims.len()];
            loop {
                let include_combo = match totals_margins {
                    None => true,
                    Some(ref margins) => {
                        let any_margin =
                            (0..dims.len()).any(|d| dim_val_lists[d][combo_idx[d]].is_none());
                        if !any_margin {
                            true
                        } else {
                            let mut fixed: Vec<String> = (0..dims.len())
                                .filter(|&d| dim_val_lists[d][combo_idx[d]].is_some())
                                .map(|d| dims[d].clone())
                                .collect();
                            fixed.sort();
                            margins.contains(&fixed)
                        }
                    }
                };
                if include_combo {
                    let cell: Vec<Option<usize>> = (0..dims.len())
                        .map(|d| combo_levels[d][combo_idx[d]])
                        .collect();
                    if cell.contains(&None) {
                        let in_cell = |g: &usize| {
                            let mut pairs = cell.iter().zip(&group_levels[*g]);
                            pairs.all(|(want, have)| want.is_none() || want == have)
                        };
                        let members: Vec<usize> = (0..groups.len()).filter(in_cell).collect();
                        if !members.is_empty() {
                            combos.push((combo_idx.clone(), None));
                            margin_cells.push((members, Some(cell)));
                        }
                    } else if let Some(&g) = group_at.get(cell.as_slice()) {
                        combos.push((combo_idx.clone(), Some(g)));
                    }
                }
                // Increment mixed-radix counter
                let mut carry = true;
                for d in (0..dims.len()).rev() {
                    if carry {
                        combo_idx[d] += 1;
                        if combo_idx[d] >= dim_val_lists[d].len() {
                            combo_idx[d] = 0;
                        } else {
                            carry = false;
                        }
                    }
                }
                if carry {
                    break;
                }
            }
            let mut margins = cell_values(&parts, &group_of, &margin_cells).into_iter();
            for (combo_idx, group) in combos {
                // The rows of `table_rows` start with those of the groups.
                let vals = match group {
                    Some(g) => table_rows[g].1.clone(),
                    None => margins.next().expect("one result for each margin"),
                };
                let mut base_tags: Vec<(String, String)> = Vec::with_capacity(dims.len() + 2);
                for d in 0..dims.len() {
                    let key_str = match &dim_val_lists[d][combo_idx[d]] {
                        None => ".m".to_string(),
                        Some(v) => text_of(v),
                    };
                    base_tags.push((dims[d].clone(), key_str));
                }
                for ((sname, v_opt, _, statcmd_idx), val) in expanded_stats.iter().zip(vals) {
                    if let Some(val) = val {
                        let mut tags = base_tags.clone();
                        tags.push(("result".to_string(), sname.clone()));
                        if include_var_dim && let Some(vn) = v_opt {
                            tags.push(("var".to_string(), vn.clone()));
                        }
                        tags.sort();
                        layout.cells.insert(tags.clone(), val);
                        layout.cell_statcmds.insert(tags, *statcmd_idx);
                    }
                }
            }
        }

        // Determine Stata default row_dims / col_dims layout.
        let (mut r_dims, mut c_dims) = (spec_r, spec_c);
        let var_placed = r_dims.iter().any(|s| s == "var")
            || c_dims.iter().any(|s| s == "var")
            || spec_t.iter().any(|s| s == "var");
        if !explicit_result {
            if r_dims.is_empty() && c_dims.is_empty() {
                // e.g. `table () () (g), statistic(mean y1 y2)` -> place stats/vars on rows
                if unique_stats.len() > 1 || !include_var_dim {
                    r_dims.push("result".to_string());
                }
                if include_var_dim && !var_placed {
                    r_dims.push("var".to_string());
                }
            } else if r_dims.is_empty() && !c_dims.is_empty() {
                // e.g. `table () (g), statistic(mean y)` or `table () (var) (g)` -> result on rows
                if unique_stats.len() > 1 || !include_var_dim || var_placed {
                    r_dims.push("result".to_string());
                }
                if include_var_dim && !var_placed {
                    r_dims.push("var".to_string());
                }
            } else if !r_dims.is_empty() && c_dims.is_empty() {
                // e.g. `table g, statistic(mean y) statistic(sd y)` or `table (var) () (g)`
                if unique_stats.len() > 1 || !include_var_dim || var_placed {
                    c_dims.push("result".to_string());
                }
                if include_var_dim && !var_placed {
                    c_dims.push("var".to_string());
                }
            } else if !r_dims.is_empty() && !c_dims.is_empty() {
                // e.g. `table g h, statistic(mean y) statistic(sd y)` -> multi-stat goes on rows;
                // single-stat multi-var omits the redundant `result` level.
                if unique_stats.len() > 1 {
                    r_dims.push("result".to_string());
                    if include_var_dim && !var_placed {
                        r_dims.push("var".to_string());
                    }
                } else if include_var_dim && !var_placed {
                    r_dims.push("var".to_string());
                }
            }
        } else if include_var_dim && !var_placed {
            if r_dims.is_empty() {
                r_dims.push("var".to_string());
            } else if c_dims.is_empty() {
                c_dims.push("var".to_string());
            } else {
                r_dims.push("var".to_string());
            }
        }
        layout.row_dims = r_dims;
        layout.col_dims = c_dims;
        layout.tab_dims = spec_t;
        rich_layout = Some(layout);
    }

    let fmt_cell = |col_idx: usize, v: Option<f64>| -> String {
        match v {
            None => String::new(),
            Some(x) => {
                let col_nf = col_keys
                    .get(col_idx)
                    .and_then(|ck| {
                        opt_stat_nformats
                            .iter()
                            .rev()
                            .find(|(sk, _)| sk == ck)
                            .map(|(_, f)| f.as_str())
                    })
                    .or(nformat.as_deref());
                if let Some(nf) = col_nf {
                    if matches!(nf, "%21x" | "%-21x") {
                        crate::session::format_stata_hex21(x)
                    } else {
                        crate::runtime::expr_ext::format_display(StataNum::Finite(x), nf)
                            .map(|s| s.trim().to_string())
                            .unwrap_or_else(|| crate::session::format_macro_number(x))
                    }
                } else {
                    crate::session::format_macro_number(x)
                }
            }
        }
    };

    if session.output_enabled() {
        let mut hdr = format!("{:<18}", "");
        for h in &col_headers {
            hdr.push_str(&format!(" {:>12}", crate::byte_text::display_text(h)));
        }
        session.write_output_line(&hdr);
        session.write_output_line(&"-".repeat(hdr.len()));
        for (rlabel, vals) in &table_rows {
            let mut line = format!("{:<18}", crate::byte_text::display_text(rlabel));
            for (ci, &v) in vals.iter().enumerate() {
                line.push_str(&format!(" {:>12}", fmt_cell(ci, v)));
            }
            session.write_output_line(&line);
        }
    }

    // Preserve a uniform stat-specific `nformat(%fmt s1 s2 ...)` onto `CollectedTable.nformat`
    // when every column statistic shares that same format, so flat exporters (like `.xlsx`) also
    // inherit it while `rich_layout` keeps exact per-stat formats.
    let uniform_tbl_nformat = nformat.clone().or_else(|| {
        if col_keys.is_empty() || opt_stat_nformats.is_empty() {
            return None;
        }
        let mut common: Option<&str> = None;
        for ck in &col_keys {
            let matched = opt_stat_nformats
                .iter()
                .rev()
                .find(|(sk, _)| sk == ck)
                .map(|(_, f)| f.as_str())?;
            if let Some(prev) = common {
                if prev != matched {
                    return None;
                }
            } else {
                common = Some(matched);
            }
        }
        common.map(str::to_string)
    });

    let layout_name = table_name.clone();
    session.insert_collected_table(crate::session::CollectedTable {
        name: table_name,
        col_headers,
        col_keys,
        rows: table_rows,
        nformat: uniform_tbl_nformat,
    });
    if let Some(layout) = rich_layout {
        session
            .data_glue_state_mut()
            .collect_layouts
            .insert(layout_name, layout);
    } else {
        session
            .data_glue_state_mut()
            .collect_layouts
            .remove(&layout_name);
    }
    Ok(())
}

/// Parse a Stata 17+ `table` dimension specification supporting pure bare (`g h k`),
/// pure parenthesized (`(g) (h) (k)`), and mixed bare/parenthesized (`g (result)`, `g (h)`,
/// `(g) h`, `g (h) (k)`, `g h (k)`, `(g) h k`, `g (h) k`, `() h`, `g ()`, `() () k`, `g () k`)
/// forms.
fn parse_mixed_table_groups(raw: &str) -> (Vec<String>, Vec<String>, Vec<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if !trimmed.contains('(') {
        let toks: Vec<String> = trimmed
            .split(|c: char| c.is_whitespace() || c == '#')
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        return match toks.len() {
            0 => (Vec::new(), Vec::new(), Vec::new()),
            1 => (vec![toks[0].clone()], Vec::new(), Vec::new()),
            n => (
                toks[..n - 1].to_vec(),
                vec![toks[n - 1].clone()],
                Vec::new(),
            ),
        };
    }
    let mut groups_out: Vec<Vec<String>> = Vec::new();
    let mut bare_buf = String::new();
    let mut paren_buf = String::new();
    let mut in_paren = false;
    let flush_bare = |buf: &mut String, out: &mut Vec<Vec<String>>| {
        let toks: Vec<String> = buf
            .split(|c: char| c.is_whitespace() || c == '#')
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        buf.clear();
        if !toks.is_empty() {
            out.push(toks);
        }
    };
    for ch in trimmed.chars() {
        if ch == '(' && !in_paren {
            flush_bare(&mut bare_buf, &mut groups_out);
            in_paren = true;
            paren_buf.clear();
        } else if ch == ')' && in_paren {
            let toks: Vec<String> = paren_buf
                .split(|c: char| c.is_whitespace() || c == '#')
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect();
            groups_out.push(toks);
            paren_buf.clear();
            in_paren = false;
        } else if in_paren {
            paren_buf.push(ch);
        } else {
            bare_buf.push(ch);
        }
    }
    flush_bare(&mut bare_buf, &mut groups_out);
    (
        groups_out.first().cloned().unwrap_or_default(),
        groups_out.get(1).cloned().unwrap_or_default(),
        groups_out.get(2).cloned().unwrap_or_default(),
    )
}

fn default_table_result_label(sname: &str) -> String {
    let lower = sname.to_ascii_lowercase();
    match lower.as_str() {
        "frequency" | "freq" => "Frequency".to_string(),
        "count" => "Number of nonmissing values".to_string(),
        "mean" => "Mean".to_string(),
        "sd" => "Standard deviation".to_string(),
        "variance" | "var" => "Variance".to_string(),
        "semean" => "Standard error of the mean".to_string(),
        "cv" => "Coefficient of variation".to_string(),
        "min" => "Minimum value".to_string(),
        "max" => "Maximum value".to_string(),
        "range" => "Range".to_string(),
        "median" => "Median".to_string(),
        "iqr" => "Interquartile range".to_string(),
        "sum" | "total" => "Total".to_string(),
        "rawsum" | "rawtotal" => "Unweighted total".to_string(),
        "first" => "First value".to_string(),
        "last" => "Last value".to_string(),
        "firstnm" => "First nonmissing value".to_string(),
        "lastnm" => "Last nonmissing value".to_string(),
        "sumw" => "Sum of weights".to_string(),
        "skewness" => "Skewness".to_string(),
        "kurtosis" => "Kurtosis".to_string(),
        "percent" => "Percent".to_string(),
        "proportion" => "Proportion".to_string(),
        "q1" => "First quartile".to_string(),
        "q2" => "Second quartile".to_string(),
        "q3" => "Third quartile".to_string(),
        p if p.starts_with('p') && p[1..].parse::<u32>().is_ok_and(|k| (1..=99).contains(&k)) => {
            let k = p[1..].parse::<u32>().expect("checked");
            let suffix = match (k % 10, k % 100) {
                (1, n) if n != 11 => "st",
                (2, n) if n != 12 => "nd",
                (3, n) if n != 13 => "rd",
                _ => "th",
            };
            format!("{k}{suffix} percentile")
        }
        _ => sname.to_string(),
    }
}

fn is_valid_excel_cell(raw: &str) -> bool {
    let s = raw.trim().trim_matches('"');
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    if i == 0 || i > 3 || i >= bytes.len() {
        return false;
    }
    let digits = &s[i..];
    digits.bytes().all(|b| b.is_ascii_digit())
        && digits
            .parse::<u32>()
            .is_ok_and(|row| (1..=1_048_576).contains(&row))
}

fn is_valid_collect_sheet_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= 31
        && !name
            .chars()
            .any(|c| matches!(c, ',' | ':' | '\\' | '/' | '?' | '*' | '[' | ']'))
}

fn build_minimal_pdf_table(lines: &[String]) -> Vec<u8> {
    let mut stream = String::from("BT\n/F1 10 Tf\n50 750 Td\n14 TL\n");
    for (idx, line) in lines.iter().enumerate() {
        let escaped = line
            .replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)");
        if idx == 0 {
            stream.push_str(&format!("({escaped}) Tj\n"));
        } else {
            stream.push_str(&format!("T* ({escaped}) Tj\n"));
        }
    }
    stream.push_str("ET\n");
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::new();
    let objs = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_string(),
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_string(),
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n".to_string(),
        "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n".to_string(),
        format!(
            "5 0 obj\n<< /Length {} >>\nstream\n{stream}endstream\nendobj\n",
            stream.len()
        ),
    ];
    for obj in &objs {
        offsets.push(pdf.len());
        pdf.extend_from_slice(obj.as_bytes());
    }
    let xref_pos = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// Parse bracket-aware collect dimension/tag specs such as `g[1 3]`, `result[mean sd]`,
/// `g#h`, or `g[3 1 2] h[1 0]` without splitting on whitespace inside `[...]`.
fn parse_collect_tag_specs(raw: &str) -> Vec<(String, Vec<String>)> {
    let mut specs = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'#') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let dim_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'#'
            && bytes[i] != b'['
        {
            i += 1;
        }
        let dim_raw = raw[dim_start..i].trim();
        let mut lvls = Vec::new();
        if i < bytes.len() && bytes[i] == b'[' {
            i += 1;
            let br_start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                i += 1;
            }
            let inner = &raw[br_start..i];
            if i < bytes.len() && bytes[i] == b']' {
                i += 1;
            }
            for tok in inner.split_whitespace() {
                let cleaned = tok.trim_matches('"');
                if !cleaned.is_empty() {
                    lvls.push(cleaned.to_string());
                }
            }
        }
        if !dim_raw.is_empty() {
            let dim_key = if dim_raw.eq_ignore_ascii_case("result") {
                "result".to_string()
            } else if dim_raw.eq_ignore_ascii_case("var") {
                "var".to_string()
            } else {
                dim_raw.to_string()
            };
            specs.push((dim_key, lvls));
        }
    }
    specs
}

/// Parse bracket-aware `collect style cell` tag clauses into an OR-list of `#`-intersected
/// AND-factors (e.g. `result[mean]#var[y1] result[sd] # var[y2]` -> two OR-clauses, each with
/// two AND-factors; `cell_type[item]` -> one clause with one factor).
fn parse_collect_style_clauses(raw: &str) -> Vec<Vec<(String, Vec<String>)>> {
    enum Atom {
        Tag(String, Vec<String>),
        Hash,
    }
    let mut atoms = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'#' {
            atoms.push(Atom::Hash);
            i += 1;
            continue;
        }
        let dim_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'#'
            && bytes[i] != b'['
        {
            i += 1;
        }
        let dim_raw = raw[dim_start..i].trim();
        let mut lvls = Vec::new();
        if i < bytes.len() && bytes[i] == b'[' {
            i += 1;
            let br_start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                i += 1;
            }
            let inner = &raw[br_start..i];
            if i < bytes.len() && bytes[i] == b']' {
                i += 1;
            }
            for tok in inner.split_whitespace() {
                let cleaned = tok.trim_matches('"');
                if !cleaned.is_empty() {
                    lvls.push(cleaned.to_string());
                }
            }
        }
        if !dim_raw.is_empty() {
            // Stata `collect style cell` tags are case-sensitive (`result[MEAN]`, `RESULT[mean]`,
            // `var[Y1]`, `CELL_TYPE[item]` do not match).
            atoms.push(Atom::Tag(dim_raw.to_string(), lvls));
        }
    }
    let mut clauses: Vec<Vec<(String, Vec<String>)>> = Vec::new();
    let mut join_next = false;
    for atom in atoms {
        match atom {
            Atom::Hash => {
                join_next = true;
            }
            Atom::Tag(dim, lvls) => {
                if join_next && let Some(last) = clauses.last_mut() {
                    last.push((dim, lvls));
                } else {
                    clauses.push(vec![(dim, lvls)]);
                }
                join_next = false;
            }
        }
    }
    clauses
}

/// Stata 17+ `collect clear|dir|create|style|label|layout|preview|export ...`.
#[allow(clippy::too_many_lines)]
pub fn exec_collect(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    let split = trimmed
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(trimmed.len());
    let (sub_raw, tail) = trimmed.split_at(split);
    match sub_raw.to_ascii_lowercase().as_str() {
        "clear" => {
            session.clear_collected_tables();
            session.data_glue_state_mut().collect_layouts.clear();
            Ok(())
        }
        "dir" => {
            for name in session.collected_table_names() {
                session.write_output_line(&name);
            }
            Ok(())
        }
        "create" => {
            let (main, _) = split_options(tail);
            let cname = main
                .split_whitespace()
                .next()
                .unwrap_or("default")
                .trim_matches('"')
                .to_string();
            let cname_key = if cname.is_empty() {
                "default".to_string()
            } else {
                cname
            };
            session
                .data_glue_state_mut()
                .collect_layouts
                .remove(&cname_key);
            session.insert_collected_table(crate::session::CollectedTable {
                name: cname_key,
                ..Default::default()
            });
            Ok(())
        }
        "style" => {
            let (main, opts_raw) = split_options(tail);
            let main_trim = main.trim();
            let first_ws = main_trim
                .find(char::is_whitespace)
                .unwrap_or(main_trim.len());
            let style_kind = main_trim[..first_ws].to_ascii_lowercase();
            let style_rest = main_trim[first_ws..].trim();
            let mut target_name: Option<String> = None;
            let mut nfmt_opt: Option<String> = None;
            let mut sfmt_opt: Option<String> = None;
            let mut min_opt: Option<(f64, Option<String>)> = None;
            let mut max_opt: Option<(f64, Option<String>)> = None;
            let mut halign_opt: Option<String> = None;
            let mut putdocx_halign_opt: Option<String> = None;
            let mut putdocx_layout_opt: Option<String> = None;
            let mut level_mode: Option<String> = None;
            let mut title_mode: Option<String> = None;
            for opt in parse_options(opts_raw)? {
                let l = opt.name.to_ascii_lowercase();
                if l == "name"
                    && let Some(a) = opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    target_name = Some(unquote_stata_string(a)?);
                } else if l == "nformat"
                    && let Some(raw_fmt) =
                        opt.arg.as_deref().and_then(|a| a.split_whitespace().next())
                {
                    let fmt = unquote_stata_string(raw_fmt).unwrap_or_else(|_| raw_fmt.to_string());
                    nfmt_opt = Some(fmt);
                } else if l == "sformat"
                    && let Some(a) = opt.arg.as_deref()
                {
                    let s = unquote_stata_string(a.trim()).unwrap_or_else(|_| a.trim().to_string());
                    sfmt_opt = Some(s);
                } else if opt_is(&l, "minimum", 3) {
                    let raw = opt
                        .arg
                        .as_deref()
                        .ok_or_else(|| SessionError::runtime(198, "minimum() requires a value"))?;
                    min_opt = Some(parse_collect_bound_arg(raw, "minimum")?);
                } else if opt_is(&l, "maximum", 3) {
                    let raw = opt
                        .arg
                        .as_deref()
                        .ok_or_else(|| SessionError::runtime(198, "maximum() requires a value"))?;
                    max_opt = Some(parse_collect_bound_arg(raw, "maximum")?);
                } else if l == "halign" && (style_kind == "cell" || style_kind.is_empty()) {
                    let raw = opt.arg.as_deref().map(str::trim).unwrap_or("");
                    if !raw.is_empty() {
                        let norm = match raw {
                            "left" => "left",
                            "center" => "center",
                            "right" => "right",
                            _ => {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("invalid halign({raw})"),
                                ));
                            }
                        };
                        halign_opt = Some(norm.to_string());
                    }
                } else if l == "halign" && style_kind == "putdocx" {
                    let raw = opt.arg.as_deref().map(str::trim).unwrap_or("");
                    if matches!(raw, "left" | "center" | "right") {
                        putdocx_halign_opt = Some(raw.to_string());
                    }
                } else if l == "layout" && style_kind == "putdocx" {
                    if let Some(a) = opt.arg.as_deref() {
                        putdocx_layout_opt = Some(a.trim().to_ascii_lowercase());
                    }
                } else if l == "level"
                    && let Some(a) = opt.arg.as_deref()
                {
                    level_mode = Some(a.trim().to_ascii_lowercase());
                } else if l == "title"
                    && let Some(a) = opt.arg.as_deref()
                {
                    title_mode = Some(a.trim().to_ascii_lowercase());
                }
            }
            let active_name = target_name
                .clone()
                .or_else(|| session.collected_table().map(|t| t.name.clone()));
            if style_kind == "cell" || style_kind.is_empty() {
                if let Some(ref fmt) = nfmt_opt {
                    validate_collect_nformat(fmt)?;
                }
                // Bracket-aware OR-of-ANDs tag clauses for `collect style cell <taglist>, ...`.
                let clauses = parse_collect_style_clauses(style_rest);
                let has_tags = !clauses.is_empty();
                let matches_all_items = !has_tags
                    || clauses.iter().any(|and_f| {
                        and_f.len() == 1
                            && and_f[0].0 == "cell_type"
                            && (and_f[0].1.is_empty() || and_f[0].1.iter().any(|v| v == "item"))
                    });
                if let Some(ref fmt) = nfmt_opt {
                    if matches_all_items {
                        if let Some(ref nm) = target_name {
                            if let Some(mut tbl) = session.collected_table_by_name(nm).cloned() {
                                tbl.nformat = Some(fmt.clone());
                                session.insert_collected_table(tbl);
                            }
                        } else if let Some(tbl) = session.collected_table_mut() {
                            tbl.nformat = Some(fmt.clone());
                        }
                    }
                    if let Some(ref aname) = active_name
                        && let Some(layout) =
                            session.data_glue_state_mut().collect_layouts.get_mut(aname)
                    {
                        if !has_tags {
                            layout.default_nformat = Some(fmt.clone());
                            layout.stat_nformats.clear();
                            layout.cell_nformats.clear();
                        } else {
                            layout.cell_nformats.push((clauses.clone(), fmt.clone()));
                        }
                    }
                }
                if let Some(ref sf) = sfmt_opt
                    && let Some(ref aname) = active_name
                    && let Some(layout) =
                        session.data_glue_state_mut().collect_layouts.get_mut(aname)
                {
                    if !has_tags {
                        layout.default_sformat = Some(sf.clone());
                        layout.stat_sformats.clear();
                        layout.cell_sformats.clear();
                    } else {
                        layout.cell_sformats.push((clauses.clone(), sf.clone()));
                    }
                }
                if let Some((thr, lbl)) = min_opt
                    && let Some(ref aname) = active_name
                    && let Some(layout) =
                        session.data_glue_state_mut().collect_layouts.get_mut(aname)
                {
                    let rule_clauses = if has_tags {
                        clauses.clone()
                    } else {
                        vec![Vec::new()]
                    };
                    layout.cell_minimums.push((rule_clauses, thr, lbl));
                }
                if let Some((thr, lbl)) = max_opt
                    && let Some(ref aname) = active_name
                    && let Some(layout) =
                        session.data_glue_state_mut().collect_layouts.get_mut(aname)
                {
                    let rule_clauses = if has_tags {
                        clauses.clone()
                    } else {
                        vec![Vec::new()]
                    };
                    layout.cell_maximums.push((rule_clauses, thr, lbl));
                }
                if let Some(ref ha) = halign_opt
                    && let Some(ref aname) = active_name
                    && let Some(layout) =
                        session.data_glue_state_mut().collect_layouts.get_mut(aname)
                {
                    let rule_clauses = if has_tags {
                        clauses.clone()
                    } else {
                        vec![Vec::new()]
                    };
                    layout.cell_haligns.push((rule_clauses, ha.clone()));
                }
            }
            if style_kind == "putdocx"
                && (putdocx_layout_opt.is_some() || putdocx_halign_opt.is_some())
                && let Some(ref aname) = active_name
                && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(aname)
            {
                if let Some(ref lo) = putdocx_layout_opt {
                    layout.putdocx_autofit_contents = lo == "autofitcontents";
                }
                if let Some(ref ha) = putdocx_halign_opt {
                    layout.putdocx_halign = Some(ha.clone());
                }
            }
            if style_kind == "header"
                && (level_mode.is_some() || title_mode.is_some())
                && let Some(ref aname) = active_name
                && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(aname)
            {
                let parsed_level = level_mode.as_deref().and_then(|lm| match lm {
                    "hide" => Some(super::putdocx::HeaderLevelMode::Hide),
                    "label" => Some(super::putdocx::HeaderLevelMode::Label),
                    "value" => Some(super::putdocx::HeaderLevelMode::Value),
                    _ => None,
                });
                let parsed_title = title_mode.as_deref().and_then(|tm| match tm {
                    "hide" => Some(super::putdocx::HeaderTitleMode::Hide),
                    "name" => Some(super::putdocx::HeaderTitleMode::Name),
                    "label" => Some(super::putdocx::HeaderTitleMode::Label),
                    _ => None,
                });
                // Stata `collect style header, ...` (bare) updates ONLY collection defaults;
                // it never overwrites explicit per-dimension header settings (or `table`'s
                // default `title(hide)` on `result` and `var`).
                if style_rest.is_empty() {
                    if let Some(lm) = parsed_level {
                        layout.default_header_level = Some(lm);
                    }
                    if let Some(tm) = parsed_title {
                        layout.default_header_title = Some(tm);
                    }
                } else {
                    for dim_tok in style_rest.split_whitespace() {
                        if let Some(dinfo) = layout.dims.get_mut(dim_tok) {
                            if let Some(lm) = parsed_level {
                                dinfo.level_override = Some(lm);
                            }
                            if let Some(tm) = parsed_title {
                                dinfo.title_override = Some(tm);
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        "label" => {
            // Support `collect label dim <dim> "<label>"`,
            // `collect label levels <dim> <key> "<label>" ... [, modify replace name(...)]`,
            // and `collect label drop <dim> [, name(...)]`.
            let (main, opts_raw) = split_options(tail);
            let mut target_name: Option<String> = None;
            let mut allow_modify = false;
            for opt in parse_options(opts_raw)? {
                if opt.name.eq_ignore_ascii_case("name")
                    && let Some(a) = opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    target_name = Some(unquote_stata_string(a)?);
                } else if opt.name.eq_ignore_ascii_case("modify")
                    || opt.name.eq_ignore_ascii_case("replace")
                {
                    allow_modify = true;
                }
            }
            let toks = split_quoted_tokens(main.trim())?;
            let resolved_name = target_name
                .clone()
                .or_else(|| session.collected_table().map(|t| t.name.clone()));
            if toks.len() >= 3 && toks[0].eq_ignore_ascii_case("dim") {
                let dim_name = unquote_stata_string(&toks[1]).unwrap_or_else(|_| toks[1].clone());
                let new_lbl = unquote_stata_string(&toks[2]).unwrap_or_else(|_| toks[2].clone());
                if let Some(ref anm) = resolved_name
                    && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(anm)
                    && let Some(dinfo) = layout.dims.get_mut(&dim_name)
                {
                    let has_existing = !dinfo.label.is_empty() && dinfo.label != dinfo.name;
                    if allow_modify || !has_existing {
                        dinfo.label = new_lbl;
                    }
                }
            } else if toks.len() >= 4 && toks[0].eq_ignore_ascii_case("levels") {
                let dim_name = unquote_stata_string(&toks[1]).unwrap_or_else(|_| toks[1].clone());
                let pairs: Vec<(String, String)> = toks[2..]
                    .chunks_exact(2)
                    .map(|c| {
                        let k = unquote_stata_string(&c[0]).unwrap_or_else(|_| c[0].clone());
                        let v = unquote_stata_string(&c[1]).unwrap_or_else(|_| c[1].clone());
                        (k, v)
                    })
                    .collect();
                if dim_name.eq_ignore_ascii_case("result") {
                    let apply_pairs = |tbl: &mut crate::session::CollectedTable| {
                        for (k, new_lbl) in &pairs {
                            let default_lbl = default_table_result_label(k);
                            for (idx, hdr) in tbl.col_headers.iter_mut().enumerate() {
                                let key = tbl.col_keys.get(idx).map(String::as_str);
                                let matched = key.is_some_and(|ck| ck.eq_ignore_ascii_case(k))
                                    || hdr.eq_ignore_ascii_case(k)
                                    || *hdr == default_lbl;
                                if matched {
                                    let has_existing_label = key
                                        .map_or(!hdr.is_empty() && hdr != k, |ck| {
                                            !hdr.is_empty() && hdr != ck
                                        });
                                    if allow_modify || !has_existing_label {
                                        *hdr = new_lbl.clone();
                                    }
                                }
                            }
                        }
                    };
                    if let Some(ref nm) = target_name {
                        if let Some(mut tbl) = session.collected_table_by_name(nm).cloned() {
                            apply_pairs(&mut tbl);
                            session.insert_collected_table(tbl);
                        }
                    } else if let Some(tbl) = session.collected_table_mut() {
                        apply_pairs(tbl);
                    }
                }
                if let Some(ref anm) = resolved_name
                    && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(anm)
                    && let Some(dinfo) = layout.dims.get_mut(&dim_name)
                {
                    for (k, new_lbl) in &pairs {
                        let default_lbl = if dim_name.eq_ignore_ascii_case("result") {
                            default_table_result_label(k)
                        } else {
                            String::new()
                        };
                        for (raw_k, disp_lbl) in &mut dinfo.levels {
                            let matched = raw_k.eq_ignore_ascii_case(k)
                                || (!default_lbl.is_empty() && *disp_lbl == default_lbl);
                            if matched {
                                let has_existing = !disp_lbl.is_empty() && *disp_lbl != *raw_k;
                                if allow_modify || !has_existing {
                                    *disp_lbl = new_lbl.clone();
                                }
                            }
                        }
                    }
                }
            } else if toks.len() >= 2 && toks[0].eq_ignore_ascii_case("drop") {
                let dim_name = unquote_stata_string(&toks[1]).unwrap_or_else(|_| toks[1].clone());
                if dim_name.eq_ignore_ascii_case("result") {
                    let clear_labels = |tbl: &mut crate::session::CollectedTable| {
                        for (idx, hdr) in tbl.col_headers.iter_mut().enumerate() {
                            if let Some(key) = tbl.col_keys.get(idx) {
                                *hdr = key.clone();
                            }
                        }
                    };
                    if let Some(ref nm) = target_name {
                        if let Some(mut tbl) = session.collected_table_by_name(nm).cloned() {
                            clear_labels(&mut tbl);
                            session.insert_collected_table(tbl);
                        }
                    } else if let Some(tbl) = session.collected_table_mut() {
                        clear_labels(tbl);
                    }
                }
                if let Some(ref anm) = resolved_name
                    && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(anm)
                    && let Some(dinfo) = layout.dims.get_mut(&dim_name)
                {
                    for (raw_k, disp_lbl) in &mut dinfo.levels {
                        *disp_lbl = raw_k.clone();
                    }
                }
            }
            Ok(())
        }
        "layout" => {
            let (main, opts_raw) = split_options(tail);
            let mut target_name: Option<String> = None;
            for opt in parse_options(opts_raw)? {
                if opt.name.eq_ignore_ascii_case("name")
                    && let Some(a) = opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    target_name = Some(unquote_stata_string(a)?);
                }
            }
            let resolved_name =
                target_name.or_else(|| session.collected_table().map(|t| t.name.clone()));
            let trimmed_main = main.trim();
            if !trimmed_main.is_empty()
                && let Some(ref anm) = resolved_name
                && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(anm)
            {
                let mut groups_out: Vec<Vec<(String, Vec<String>)>> = Vec::new();
                if trimmed_main.contains('(') {
                    let mut cur = String::new();
                    let mut in_paren = false;
                    for ch in trimmed_main.chars() {
                        if ch == '(' {
                            in_paren = true;
                            cur.clear();
                        } else if ch == ')' {
                            if in_paren {
                                groups_out.push(parse_collect_tag_specs(&cur));
                                in_paren = false;
                            }
                        } else if in_paren {
                            cur.push(ch);
                        }
                    }
                } else {
                    let specs = parse_collect_tag_specs(trimmed_main);
                    match specs.len() {
                        0 => {}
                        1 => groups_out.push(specs),
                        n => {
                            groups_out.push(specs[..n - 1].to_vec());
                            groups_out.push(vec![specs[n - 1].clone()]);
                        }
                    }
                }
                if groups_out.iter().all(Vec::is_empty) {
                    return Ok(());
                }
                layout.dim_level_filters.clear();
                let mut collect_group = |idx: usize| -> Vec<String> {
                    let mut dims_out = Vec::new();
                    if let Some(grp) = groups_out.get(idx) {
                        for (dim, lvls) in grp {
                            if !dims_out.contains(dim) {
                                dims_out.push(dim.clone());
                            }
                            if !lvls.is_empty() {
                                layout.dim_level_filters.insert(dim.clone(), lvls.clone());
                            }
                        }
                    }
                    dims_out
                };
                layout.row_dims = collect_group(0);
                layout.col_dims = collect_group(1);
                layout.tab_dims = collect_group(2);
            }
            Ok(())
        }
        "title" => {
            let (main, opts_raw) = split_options(tail);
            let mut target_name: Option<String> = None;
            for opt in parse_options(opts_raw)? {
                if opt.name.eq_ignore_ascii_case("name")
                    && let Some(a) = opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    target_name = Some(unquote_stata_string(a)?);
                }
            }
            let resolved_name =
                target_name.or_else(|| session.collected_table().map(|t| t.name.clone()));
            let txt = unquote_stata_string(main.trim()).unwrap_or_else(|_| main.trim().to_string());
            if let Some(ref anm) = resolved_name
                && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(anm)
            {
                layout.title = if txt.is_empty() { None } else { Some(txt) };
            }
            Ok(())
        }
        "notes" => {
            let (main, opts_raw) = split_options(tail);
            let mut target_name: Option<String> = None;
            for opt in parse_options(opts_raw)? {
                if opt.name.eq_ignore_ascii_case("name")
                    && let Some(a) = opt.arg.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    target_name = Some(unquote_stata_string(a)?);
                }
            }
            let resolved_name =
                target_name.or_else(|| session.collected_table().map(|t| t.name.clone()));
            let txt = unquote_stata_string(main.trim()).unwrap_or_else(|_| main.trim().to_string());
            if !txt.is_empty()
                && let Some(ref anm) = resolved_name
                && let Some(layout) = session.data_glue_state_mut().collect_layouts.get_mut(anm)
            {
                layout.notes.push(txt);
            }
            Ok(())
        }
        "set" => {
            let (main, _) = split_options(tail);
            let nm = main
                .split_whitespace()
                .next()
                .map(|s| s.trim_matches('"'))
                .unwrap_or("");
            if nm.is_empty() {
                return Err(SessionError::syntax(
                    "collect set requires a collection name",
                ));
            }
            let Some(tbl) = session.collected_table_by_name(nm).cloned() else {
                return Err(SessionError::runtime(
                    111,
                    format!("collection {nm} not found"),
                ));
            };
            session.insert_collected_table(tbl);
            Ok(())
        }
        "rename" => {
            let (main, _) = split_options(tail);
            let toks = split_quoted_tokens(main.trim())?;
            if toks.len() != 2 {
                return Err(SessionError::syntax(
                    "collect rename requires oldname newname",
                ));
            }
            let old_nm = unquote_stata_string(&toks[0]).unwrap_or_else(|_| toks[0].clone());
            let new_nm = unquote_stata_string(&toks[1]).unwrap_or_else(|_| toks[1].clone());
            let Some(mut target_tbl) = session.collected_table_by_name(&old_nm).cloned() else {
                return Err(SessionError::runtime(
                    111,
                    format!("collection {old_nm} not found"),
                ));
            };
            let was_active = session.collected_table().is_some_and(|t| t.name == old_nm);
            let prev_active = session.collected_table().map(|t| t.name.clone());
            let others: Vec<crate::session::CollectedTable> = session
                .collected_table_names()
                .into_iter()
                .filter(|n| n != &old_nm && n != &new_nm)
                .filter_map(|n| session.collected_table_by_name(&n).cloned())
                .collect();
            session.clear_collected_tables();
            for ot in others {
                session.insert_collected_table(ot);
            }
            target_tbl.name = new_nm.clone();
            session.insert_collected_table(target_tbl);
            if !was_active
                && let Some(pa) = prev_active
                && let Some(pt) = session.collected_table_by_name(&pa).cloned()
            {
                session.insert_collected_table(pt);
            }
            let maybe_layout = session
                .data_glue_state_mut()
                .collect_layouts
                .remove(&old_nm);
            if let Some(l) = maybe_layout {
                session
                    .data_glue_state_mut()
                    .collect_layouts
                    .insert(new_nm, l);
            }
            Ok(())
        }
        "drop" => {
            let (main, _) = split_options(tail);
            let toks = split_quoted_tokens(main.trim())?;
            if toks.is_empty() {
                return Err(SessionError::syntax(
                    "collect drop requires a collection name",
                ));
            }
            let drop_names: Vec<String> = toks
                .iter()
                .map(|t| unquote_stata_string(t).unwrap_or_else(|_| t.clone()))
                .collect();
            for dn in &drop_names {
                if session.collected_table_by_name(dn).is_none() {
                    return Err(SessionError::runtime(
                        111,
                        format!("collection {dn} not found"),
                    ));
                }
            }
            let prev_active = session.collected_table().map(|t| t.name.clone());
            let remaining: Vec<crate::session::CollectedTable> = session
                .collected_table_names()
                .into_iter()
                .filter(|n| !drop_names.contains(n))
                .filter_map(|n| session.collected_table_by_name(&n).cloned())
                .collect();
            session.clear_collected_tables();
            for rt in remaining {
                session.insert_collected_table(rt);
            }
            if let Some(pa) = prev_active
                && !drop_names.contains(&pa)
                && let Some(pt) = session.collected_table_by_name(&pa).cloned()
            {
                session.insert_collected_table(pt);
            }
            for dn in &drop_names {
                session.data_glue_state_mut().collect_layouts.remove(dn);
            }
            Ok(())
        }
        "preview" | "dims" | "use" | "recodes" | "recode" | "composite" | "stars" | "remap" => {
            Ok(())
        }
        "export" => {
            let (main, opts_raw) = split_options(tail);
            let mut replace = false;
            let mut append = false;
            let mut modify = false;
            let mut tableonly = false;
            let mut noopen = false;
            let mut as_fmt: Option<String> = None;
            let mut name_opt: Option<String> = None;
            let mut sheet_opt: Option<String> = None;
            let mut sheet_replace = false;
            let mut cell_opt: Option<String> = None;
            let mut cssfile_opt: Option<String> = None;
            let mut unknown_opt: Option<String> = None;
            for opt in parse_options(opts_raw)? {
                let raw = opt.raw_name.as_str();
                if raw == "replace" {
                    opt.no_arg()?;
                    if replace {
                        return Err(SessionError::syntax(
                            "option replace specified more than once",
                        ));
                    }
                    replace = true;
                } else if raw == "append" {
                    opt.no_arg()?;
                    if append {
                        return Err(SessionError::syntax(
                            "option append specified more than once",
                        ));
                    }
                    append = true;
                } else if raw == "modify" {
                    opt.no_arg()?;
                    if modify {
                        return Err(SessionError::syntax(
                            "option modify specified more than once",
                        ));
                    }
                    modify = true;
                } else if raw == "tableonly" {
                    opt.no_arg()?;
                    if tableonly {
                        return Err(SessionError::syntax(
                            "option tableonly specified more than once",
                        ));
                    }
                    tableonly = true;
                } else if raw == "as" {
                    if as_fmt.is_some() {
                        return Err(SessionError::syntax("option as() specified more than once"));
                    }
                    let arg = opt
                        .arg
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| SessionError::syntax("as() requires a file format"))?;
                    as_fmt = Some(arg.to_string());
                } else if raw == "name" {
                    if name_opt.is_some() {
                        return Err(SessionError::syntax(
                            "option name() specified more than once",
                        ));
                    }
                    let arg = opt
                        .arg
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| SessionError::syntax("name() requires a collection name"))?;
                    name_opt = Some(arg.to_string());
                } else if raw == "sheet" {
                    if sheet_opt.is_some() {
                        return Err(SessionError::syntax(
                            "option sheet() specified more than once",
                        ));
                    }
                    let arg_raw = opt
                        .arg
                        .as_deref()
                        .map(str::trim)
                        .ok_or_else(|| SessionError::syntax("sheet() requires a sheet name"))?;
                    let (sheet_main, sheet_sub) = split_options(arg_raw);
                    let unquoted = unquote_stata_string(sheet_main.trim())?;
                    if !is_valid_collect_sheet_name(unquoted.trim()) {
                        return Err(SessionError::runtime(
                            604,
                            format!("invalid sheet name {arg_raw}"),
                        ));
                    }
                    if !sheet_sub.trim().is_empty() {
                        for sub in parse_options(sheet_sub)? {
                            if sub.raw_name == "replace" {
                                if sub.arg.is_some() {
                                    return Err(SessionError::syntax(
                                        "sheet(..., replace) takes no argument",
                                    ));
                                }
                                sheet_replace = true;
                            } else {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("option {} not allowed in sheet()", sub.raw_name),
                                ));
                            }
                        }
                    }
                    sheet_opt = Some(unquoted.trim().to_string());
                } else if raw == "cell" {
                    if cell_opt.is_some() {
                        return Err(SessionError::syntax(
                            "option cell() specified more than once",
                        ));
                    }
                    let arg = opt
                        .arg
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| SessionError::syntax("cell() requires a cell reference"))?;
                    if !is_valid_excel_cell(arg) {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid cell reference {arg}"),
                        ));
                    }
                    cell_opt = Some(arg.trim_matches('"').to_string());
                } else if raw == "cssfile" {
                    if cssfile_opt.is_some() {
                        return Err(SessionError::syntax(
                            "option cssfile() specified more than once",
                        ));
                    }
                    let arg = opt
                        .arg
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| SessionError::syntax("cssfile() requires a filename"))?;
                    cssfile_opt = Some(unquote_stata_string(arg)?);
                } else if raw == "noopen" {
                    opt.no_arg()?;
                    if noopen {
                        return Err(SessionError::syntax(
                            "option noopen specified more than once",
                        ));
                    }
                    noopen = true;
                } else if unknown_opt.is_none() {
                    unknown_opt = Some(opt.raw_name);
                }
            }
            if replace && append {
                return Err(SessionError::runtime(
                    198,
                    "options replace and append may not be combined",
                ));
            }
            let path_tokens = split_quoted_tokens(main.trim())?;
            if path_tokens.is_empty() {
                return Err(SessionError::syntax("collect export requires a filename"));
            }
            if path_tokens
                .first()
                .is_some_and(|t| t.eq_ignore_ascii_case("using"))
            {
                return Err(SessionError::runtime(101, "using not allowed"));
            }
            if path_tokens.len() > 1 {
                return Err(SessionError::runtime(
                    198,
                    format!("invalid '{}'", path_tokens[1]),
                ));
            }
            // Black-box Stata 19.5: preserve inner spaces of quoted filenames (`" memo.md"`
            // creates `" memo.md"` and must NOT trim and overwrite `"memo.md"`).
            let raw_path = unquote_stata_string(&path_tokens[0])?;
            if raw_path.trim().is_empty() {
                return Err(SessionError::syntax("collect export requires a filename"));
            }

            let mut path = session.lexical_path(&raw_path);
            let path_ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_string);
            // Black-box Stata 19.5: when an unrecognized option like `REPLACE` is passed against
            // an existing file without lowercase `replace`, Stata reports r(602) and preserves it;
            // against a non-existent file (or with valid `replace` + `AS(...)`), reports r(198).
            if let Some(ref bad) = unknown_opt {
                if !replace && !modify && !append {
                    let probe = session.authorize_path(&path, crate::session::PathAccess::Write)?;
                    if session.fs_exists(&probe) {
                        return Err(SessionError::runtime(
                            602,
                            format!("file {} already exists", probe.display()),
                        ));
                    }
                }
                return Err(SessionError::option_not_allowed(bad));
            }

            // Validate explicit `name()` (case-sensitive) BEFORE checking/touching destination file.
            let tbl = if let Some(ref req_name) = name_opt {
                session
                    .collected_table_by_name(req_name)
                    .cloned()
                    .ok_or_else(|| {
                        SessionError::runtime(111, format!("collection {req_name} not found"))
                    })?
            } else {
                session.collected_table().cloned().unwrap_or_default()
            };

            let valid_fmt = |f: &str| {
                matches!(
                    f,
                    "docx" | "html" | "md" | "markdown" | "pdf" | "smcl" | "tex" | "txt" | "xlsx"
                )
            };
            let normalize_fmt = |f: &str| -> String {
                if f == "markdown" {
                    "md".to_string()
                } else {
                    f.to_string()
                }
            };
            let ext = if let Some(ref fmt) = as_fmt {
                if !valid_fmt(fmt) {
                    return Err(SessionError::runtime(
                        198,
                        format!("collect export: file format {fmt} not supported"),
                    ));
                }
                let norm = normalize_fmt(fmt);
                match path_ext.as_deref() {
                    None => {
                        // Black-box Stata 19.5: `collect export memo, as(markdown)` writes
                        // `memo.markdown` (preserving the exact requested format extension,
                        // never clobbering an existing `memo.md`).
                        path.set_extension(fmt);
                        norm
                    }
                    Some(pe) if matches!(norm.as_str(), "docx" | "pdf") && pe != norm => {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "collect export: file extension .{pe} does not match as({fmt})"
                            ),
                        ));
                    }
                    Some(_) => norm,
                }
            } else {
                match path_ext {
                    Some(e) if valid_fmt(&e) => normalize_fmt(&e),
                    Some(e) => {
                        let resolved_probe =
                            session.authorize_path(&path, crate::session::PathAccess::Write)?;
                        if !replace && !modify && !append && session.fs_exists(&resolved_probe) {
                            return Err(SessionError::runtime(
                                602,
                                format!("file {} already exists", resolved_probe.display()),
                            ));
                        }
                        return Err(SessionError::runtime(
                            198,
                            format!("collect export: file format {e} not supported"),
                        ));
                    }
                    None => {
                        return Err(SessionError::runtime(
                            198,
                            "collect export requires a file extension or as() option",
                        ));
                    }
                }
            };
            if tableonly && !matches!(ext.as_str(), "tex" | "html" | "htm") {
                return Err(SessionError::runtime(
                    198,
                    "option tableonly not allowed for this export format",
                ));
            }
            if cssfile_opt.is_some() && !matches!(ext.as_str(), "html" | "htm") {
                return Err(SessionError::runtime(
                    198,
                    "option cssfile() only allowed for HTML export",
                ));
            }
            if (modify || sheet_opt.is_some() || cell_opt.is_some()) && ext != "xlsx" {
                return Err(SessionError::runtime(
                    198,
                    "Excel export options only allowed for .xlsx files",
                ));
            }
            let resolved = session.authorize_path(&path, crate::session::PathAccess::Write)?;
            let supports_append =
                matches!(ext.as_str(), "html" | "htm" | "tex" | "md" | "txt" | "smcl");
            if append && !supports_append {
                if session.fs_exists(&resolved) {
                    return Err(SessionError::runtime(
                        602,
                        format!("file {} already exists", resolved.display()),
                    ));
                }
                return Err(SessionError::runtime(
                    198,
                    format!("option append not allowed for .{ext} export"),
                ));
            }
            if !replace && !modify && !append && session.fs_exists(&resolved) {
                return Err(SessionError::runtime(
                    602,
                    format!("file {} already exists", resolved.display()),
                ));
            }
            let rich_layout_opt = session
                .data_glue_state()
                .collect_layouts
                .get(&tbl.name)
                .cloned();
            let fmt_cell = |v: Option<f64>| -> String {
                match v {
                    None => String::new(),
                    Some(x) => {
                        if let Some(ref nf) = tbl.nformat {
                            if matches!(nf.as_str(), "%21x" | "%-21x") {
                                crate::session::format_stata_hex21(x)
                            } else {
                                crate::runtime::expr_ext::format_display(StataNum::Finite(x), nf)
                                    .map(|s| s.trim().to_string())
                                    .unwrap_or_else(|| crate::session::format_macro_number(x))
                            }
                        } else {
                            crate::session::format_macro_number(x)
                        }
                    }
                }
            };
            let fmt_cell_at = |row_lbl: &str, col_idx: usize, v: Option<f64>| -> String {
                let Some(x) = v else {
                    return String::new();
                };
                if let Some(ref layout) = rich_layout_opt {
                    let has_explicit_fmt = !layout.cell_nformats.is_empty()
                        || !layout.stat_nformats.is_empty()
                        || layout.default_nformat.is_some()
                        || !layout.cell_sformats.is_empty()
                        || !layout.stat_sformats.is_empty()
                        || layout.default_sformat.is_some()
                        || !layout.cell_minimums.is_empty()
                        || !layout.cell_maximums.is_empty();
                    if has_explicit_fmt {
                        let mut ctags = std::collections::BTreeMap::new();
                        if let Some(ck) = tbl.col_keys.get(col_idx) {
                            ctags.insert("result".to_string(), ck.clone());
                        }
                        if layout.dims.contains_key("var") {
                            ctags.insert("var".to_string(), row_lbl.to_string());
                        }
                        return super::putdocx::format_collect_layout_value(
                            layout,
                            &ctags,
                            tbl.nformat.as_deref(),
                            x,
                        );
                    }
                }
                fmt_cell(Some(x))
            };
            let etable_grid_opt = rich_layout_opt.as_ref().and_then(|layout| {
                layout
                    .etable
                    .as_ref()
                    .and_then(|et| super::putdocx::render_etable_grid(layout, et).ok())
            });
            if ext == "xlsx" {
                let sheet = sheet_opt.as_deref().unwrap_or("Sheet1");
                if let Some(ref grid) = etable_grid_opt {
                    let mut xrows: Vec<Vec<(String, Option<f64>)>> =
                        Vec::with_capacity(grid.rows.len() + 3);
                    if let Some(ref title) = grid.title {
                        let mut tr = vec![(String::new(), None); grid.ncols];
                        tr[0] = (title.clone(), None);
                        xrows.push(tr);
                    }
                    let mut hrow = Vec::with_capacity(grid.ncols);
                    hrow.push((String::new(), None));
                    for (lbl, span) in &grid.header_cols {
                        for _ in 0..*span {
                            hrow.push((lbl.clone(), None));
                        }
                    }
                    xrows.push(hrow);
                    for row in &grid.rows {
                        xrows.push(row.iter().map(|(t, _, n)| (t.clone(), *n)).collect());
                    }
                    for note in &grid.notes {
                        let mut nr = vec![(String::new(), None); grid.ncols];
                        nr[0] = (note.clone(), None);
                        xrows.push(nr);
                    }
                    crate::commands::excel::write_collect_grid_to_xlsx(
                        session,
                        &resolved,
                        sheet,
                        sheet_replace,
                        cell_opt.as_deref(),
                        &xrows,
                        replace,
                        modify,
                    )?;
                } else {
                    crate::commands::excel::write_collect_table_to_xlsx(
                        session,
                        &resolved,
                        sheet,
                        sheet_replace,
                        cell_opt.as_deref(),
                        &tbl.col_headers,
                        &tbl.rows,
                        fmt_cell,
                        replace,
                        modify,
                    )?;
                }
                let cname = if tbl.name.is_empty() {
                    "default"
                } else {
                    tbl.name.as_str()
                };
                session.write_output_line(&format!(
                    "(collection {cname} exported to file {})",
                    resolved.display()
                ));
                return Ok(());
            }
            let bytes: Vec<u8> = match ext.as_str() {
                "docx" => {
                    super::putdocx::render_collect_table_to_docx(session, &tbl, &resolved, replace)?
                }
                _ if etable_grid_opt.is_some() => {
                    let grid = etable_grid_opt.as_ref().unwrap();
                    render_etable_non_docx(grid, ext.as_str(), tableonly)?
                }
                "pdf" => {
                    let mut lines = Vec::new();
                    let mut hdr = format!("{:<18}", "");
                    for h in &tbl.col_headers {
                        hdr.push_str(&format!(" {:>12}", h));
                    }
                    lines.push(hdr);
                    for (lbl, vals) in &tbl.rows {
                        let mut line = format!("{lbl:<18}");
                        for (ci, &v) in vals.iter().enumerate() {
                            line.push_str(&format!(" {:>12}", fmt_cell_at(lbl, ci, v)));
                        }
                        lines.push(line);
                    }
                    build_minimal_pdf_table(&lines)
                }
                "html" | "htm" => {
                    let mut out = if tableonly {
                        String::from("<table>\n<thead><tr><th></th>")
                    } else {
                        String::from(
                            "<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"></head>\n<body>\n<table>\n<thead><tr><th></th>",
                        )
                    };
                    for h in &tbl.col_headers {
                        out.push_str(&format!("<th>{}</th>", xml_escape(h)));
                    }
                    out.push_str("</tr></thead>\n<tbody>\n");
                    for (lbl, vals) in &tbl.rows {
                        out.push_str(&format!("<tr><td>{}</td>", xml_escape(lbl)));
                        for (ci, &v) in vals.iter().enumerate() {
                            out.push_str(&format!(
                                "<td>{}</td>",
                                xml_escape(&fmt_cell_at(lbl, ci, v))
                            ));
                        }
                        out.push_str("</tr>\n");
                    }
                    if tableonly {
                        out.push_str("</tbody>\n</table>\n");
                    } else {
                        out.push_str("</tbody>\n</table>\n</body>\n</html>\n");
                    }
                    out.into_bytes()
                }
                "tex" => {
                    let mut out = String::from("\\begin{tabular}{l");
                    for _ in &tbl.col_headers {
                        out.push('r');
                    }
                    out.push_str("}\n\\hline\n");
                    for h in &tbl.col_headers {
                        out.push_str(&format!(" & {}", escape_tex_collect(h)));
                    }
                    out.push_str(" \\\\\n\\hline\n");
                    for (lbl, vals) in &tbl.rows {
                        out.push_str(&escape_tex_collect(lbl));
                        for (ci, &v) in vals.iter().enumerate() {
                            out.push_str(&format!(
                                " & {}",
                                escape_tex_collect(&fmt_cell_at(lbl, ci, v))
                            ));
                        }
                        out.push_str(" \\\\\n");
                    }
                    out.push_str("\\hline\n\\end{tabular}\n");
                    out.into_bytes()
                }
                "md" => {
                    let mut out = String::from("| |");
                    for h in &tbl.col_headers {
                        out.push_str(&format!(" {h} |"));
                    }
                    out.push_str("\n|---|");
                    for _ in &tbl.col_headers {
                        out.push_str("---:|");
                    }
                    out.push('\n');
                    for (lbl, vals) in &tbl.rows {
                        out.push_str(&format!("| {lbl} |"));
                        for (ci, &v) in vals.iter().enumerate() {
                            out.push_str(&format!(" {} |", fmt_cell_at(lbl, ci, v)));
                        }
                        out.push('\n');
                    }
                    out.into_bytes()
                }
                "txt" | "smcl" => {
                    let mut out = format!("{:<18}", "");
                    for h in &tbl.col_headers {
                        out.push_str(&format!(" {:>12}", h));
                    }
                    out.push('\n');
                    for (lbl, vals) in &tbl.rows {
                        out.push_str(&format!("{lbl:<18}"));
                        for (ci, &v) in vals.iter().enumerate() {
                            out.push_str(&format!(" {:>12}", fmt_cell_at(lbl, ci, v)));
                        }
                        out.push('\n');
                    }
                    out.into_bytes()
                }
                other => {
                    return Err(SessionError::runtime(
                        198,
                        format!("collect export: file format {other} not supported"),
                    ));
                }
            };
            let write_res = if append {
                session.fs_append_bytes(&resolved, &bytes)
            } else {
                session.fs_write_bytes(&resolved, &bytes, replace, false)
            };
            write_res.map_err(|e| {
                SessionError::runtime(
                    603,
                    format!("file {} could not be written: {e}", resolved.display()),
                )
            })?;
            let cname = if tbl.name.is_empty() {
                "default"
            } else {
                tbl.name.as_str()
            };
            session.write_output_line(&format!(
                "(collection {cname} exported to file {})",
                resolved.display()
            ));
            Ok(())
        }
        other => Err(SessionError::not_implemented(format!("collect {other}"))),
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn escape_tex_collect(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '%' | '$' | '&' | '_' | '#' => {
                out.push('\\');
                out.push(ch);
            }
            '<' => out.push_str("$<$"),
            '>' => out.push_str("$>$"),
            '|' => out.push_str(r"$\vert$"),
            _ => out.push(ch),
        }
    }
    out
}

// =============================================================================================
// matname
// =============================================================================================

/// Parse a `matname` index range (`.` = all, `i`, `i..j`, `i..`, `..j`, negative indices from end).
fn parse_matname_range(spec: &str, dim: usize) -> Result<Vec<usize>, SessionError> {
    let s = spec.trim();
    if s == "." {
        return Ok((0..dim).collect());
    }
    let resolve_end = |tok: &str, default_val: usize| -> Result<usize, SessionError> {
        let t = tok.trim();
        if t.is_empty() || t == "." {
            return Ok(default_val);
        }
        let n: isize = t
            .parse()
            .map_err(|_| SessionError::runtime(198, format!("matname: invalid index `{t}`")))?;
        if n < 1 || (n as usize) > dim {
            return Err(SessionError::runtime(
                503,
                format!("matname: index {t} out of range 1..{dim}"),
            ));
        }
        Ok(n as usize)
    };
    if let Some((a, b)) = s.split_once("..") {
        let start = resolve_end(a, 1)?;
        let end = resolve_end(b, dim)?;
        if start > end {
            return Err(SessionError::runtime(
                198,
                format!("matname: invalid range `{s}`"),
            ));
        }
        return Ok(((start - 1)..end).collect());
    }
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let idx = resolve_end(tok, 1)?;
        out.push(idx - 1);
    }
    if out.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("matname: invalid range `{s}`"),
        ));
    }
    Ok(out)
}

/// Execute `matname M namelist [, rows(range) columns(range) explicit]`.
fn exec_matname(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut rows_spec: Option<String> = None;
    let mut cols_spec: Option<String> = None;
    let mut explicit = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_is(&l, "rows", 1) {
            rows_spec = Some(opt.arg.unwrap_or_default().trim().to_string());
        } else if opt_is(&l, "columns", 1) {
            cols_spec = Some(opt.arg.unwrap_or_default().trim().to_string());
        } else if opt_is(&l, "explicit", 1) && opt.arg.is_none() {
            explicit = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let toks = split_quoted_tokens(main.trim())?;
    if toks.len() < 2 {
        return Err(SessionError::runtime(
            198,
            "matname requires a matrix name and a namelist",
        ));
    }
    let mname = unquote_stata_string(&toks[0])?;
    let mut mat = session
        .matrix(&mname)
        .cloned()
        .ok_or_else(|| SessionError::runtime(111, format!("matrix {mname} not found")))?;

    let raw_names: Vec<String> = toks[1..]
        .iter()
        .map(|t| unquote_stata_string(t))
        .collect::<Result<_, _>>()?;
    let names: Vec<String> = if explicit {
        raw_names
    } else {
        // Without `explicit`, Stata resolves variable names (allowing `_cons`) and returns
        // r(111) if an unknown name is specified.
        let mut expanded = Vec::new();
        for tok in &raw_names {
            if tok == "_cons" {
                expanded.push(tok.clone());
            } else {
                let vars = resolve_varlist(session.dataset(), tok, false)?;
                expanded.extend(vars);
            }
        }
        expanded
    };
    let parse_stripe = |raw: &str| -> (String, String) {
        if let Some((eq, nm)) = raw.split_once(':') {
            (eq.trim().to_string(), nm.trim().to_string())
        } else {
            (String::new(), raw.trim().to_string())
        }
    };

    let apply_both = rows_spec.is_none() && cols_spec.is_none();
    if let Some(ref rspec) = rows_spec {
        let idxs = parse_matname_range(rspec, mat.rows)?;
        if idxs.len() != names.len() {
            return Err(SessionError::runtime(
                503,
                format!(
                    "matname: {} names provided for {} rows",
                    names.len(),
                    idxs.len()
                ),
            ));
        }
        for (&idx, nm) in idxs.iter().zip(&names) {
            mat.row_stripes[idx] = parse_stripe(nm);
        }
    }
    if let Some(ref cspec) = cols_spec {
        let idxs = parse_matname_range(cspec, mat.cols)?;
        if idxs.len() != names.len() {
            return Err(SessionError::runtime(
                503,
                format!(
                    "matname: {} names provided for {} columns",
                    names.len(),
                    idxs.len()
                ),
            ));
        }
        for (&idx, nm) in idxs.iter().zip(&names) {
            mat.col_stripes[idx] = parse_stripe(nm);
        }
    }
    if apply_both {
        if mat.rows != names.len() || mat.cols != names.len() {
            return Err(SessionError::runtime(503, "conformability error"));
        }
        for (idx, nm) in names.iter().enumerate() {
            let st = parse_stripe(nm);
            mat.row_stripes[idx] = st.clone();
            mat.col_stripes[idx] = st;
        }
    }
    session.set_matrix(mname, mat);
    Ok(())
}

// =============================================================================================
// tsappend
// =============================================================================================

/// Execute `tsappend, add(#) | last(date_or_num) [tsfmt(string) panel(#)]`.
fn exec_tsappend(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::syntax(format!("{} invalid", main.trim())));
    }
    let mut add_n: Option<usize> = None;
    let mut last_raw: Option<String> = None;
    let mut tsfmt: Option<String> = None;
    let mut panel_filter: Option<f64> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim).unwrap_or("");
        if l == "add" {
            let v: i64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("add({arg}) invalid")))?;
            if v < 1 {
                return Err(SessionError::runtime(
                    198,
                    "add() must be a positive integer",
                ));
            }
            add_n = Some(v as usize);
        } else if l == "last" {
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "last() requires an argument"));
            }
            last_raw = Some(arg.to_string());
        } else if l == "tsfmt" {
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "tsfmt() requires a format"));
            }
            tsfmt = Some(arg.to_string());
        } else if l == "panel" {
            let v: f64 = arg
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("panel({arg}) invalid")))?;
            panel_filter = Some(v);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if add_n.is_some() == last_raw.is_some() {
        return Err(SessionError::runtime(
            198,
            "tsappend requires either add() or last(), not both",
        ));
    }
    if last_raw.is_some() && tsfmt.is_none() {
        return Err(SessionError::runtime(
            198,
            "tsfmt() must be specified with last()",
        ));
    }
    if last_raw.is_none() && tsfmt.is_some() {
        return Err(SessionError::runtime(
            198,
            "tsfmt() only allowed with last()",
        ));
    }
    let last_target: Option<f64> = if let (Some(raw), Some(fmt)) = (&last_raw, &tsfmt) {
        let fl = fmt.trim().to_ascii_lowercase();
        let expr_str = match fl.as_str() {
            "tm" | "m" => format!("monthly(\"{raw}\", \"YM\")"),
            "tq" | "q" => format!("quarterly(\"{raw}\", \"YQ\")"),
            "td" | "d" => format!("date(\"{raw}\", \"DMY\")"),
            "tw" | "w" => format!("tw({raw})"),
            "th" | "h" => format!("th({raw})"),
            "string" => raw.clone(),
            _ => {
                return Err(SessionError::runtime(
                    133,
                    format!("tsappend: unknown tsfmt({fmt}) function"),
                ));
            }
        };
        let parsed = eval_scalar_expr(session, &expr_str).map_err(|err| match err {
            SessionError::NotImplemented { .. } => {
                SessionError::runtime(133, format!("tsappend: unknown tsfmt({fmt}) function"))
            }
            other => other,
        })?;
        match parsed {
            StataScalar::Float(v) if v.is_finite() => Some(v),
            _ => {
                return Err(SessionError::runtime(
                    198,
                    format!("tsappend: invalid last({raw}) with tsfmt({fmt})"),
                ));
            }
        }
    } else {
        None
    };

    let ds = session.dataset();
    let Some(tvar) = ds.ts_var().map(str::to_string) else {
        return Err(SessionError::runtime(111, "time variable not set"));
    };
    let pvar = ds.ts_panel().map(str::to_string);
    if panel_filter.is_some() && pvar.is_none() {
        return Err(SessionError::runtime(
            198,
            "option panel() only allowed with panel data",
        ));
    }
    let delta = crate::dataset::ts_ops::ts_delta(ds);
    let n = ds.n_obs();
    let mut panel_times: std::collections::BTreeMap<Option<u64>, (Option<f64>, Vec<f64>)> =
        std::collections::BTreeMap::new();
    let mut was_sorted = true;
    let mut prev_pt: Option<(f64, f64)> = None;
    for row in 0..n {
        let Some(StataNum::Finite(t)) = ds.variable(&tvar).and_then(|v| v.data().get_num(row))
        else {
            return Err(SessionError::runtime(
                198,
                format!("time variable {tvar} contains missing values"),
            ));
        };
        let (pkey, pval) = match &pvar {
            Some(pv) => match ds.variable(pv).and_then(|v| v.data().get_num(row)) {
                Some(StataNum::Finite(p)) => {
                    let norm = if p == 0.0 { 0.0 } else { p };
                    (Some(norm.to_bits()), Some(p))
                }
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("panel variable {pv} contains missing values"),
                    ));
                }
            },
            None => (None, None),
        };
        let cur_pt = (pval.unwrap_or(0.0), t);
        if let Some(prev) = prev_pt
            && cur_pt < prev
        {
            was_sorted = false;
        }
        prev_pt = Some(cur_pt);
        if let (Some(pf), Some(pv)) = (panel_filter, pval)
            && (pv - pf).abs() > 1e-9
        {
            continue;
        }
        panel_times
            .entry(pkey)
            .or_insert_with(|| (pval, Vec::new()))
            .1
            .push(t);
    }
    if panel_times.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    // Stata `tsappend` fills any internal time gaps within each selected panel (from `t_min` to
    // `t_max` by `delta`) AND appends observations past `t_max` up to `t_max + add*delta` or
    // `last_target`.
    let mut to_append: Vec<(Option<f64>, f64)> = Vec::new();
    for (pval, times) in panel_times.values() {
        let t_min = times.iter().copied().fold(f64::INFINITY, f64::min);
        let t_max = times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let existing: std::collections::HashSet<i64> = times
            .iter()
            .map(|&t| ((t - t_min) / delta).round() as i64)
            .collect();
        let max_step = ((t_max - t_min) / delta).round() as i64;
        let end_step = match (add_n, last_target) {
            (Some(k), None) => max_step.saturating_add(k as i64),
            (None, Some(t_end)) => {
                if t_end <= t_max {
                    max_step
                } else {
                    ((t_end - t_min) / delta).floor() as i64
                }
            }
            _ => max_step,
        };
        let total_steps = (end_step + 1).max(0) as usize;
        let missing_est = total_steps.saturating_sub(existing.len());
        if to_append.len().saturating_add(missing_est) > 10_000_000 {
            return Err(SessionError::runtime(
                901,
                "tsappend: requested observation count exceeds limit",
            ));
        }
        for step in 0..=end_step {
            if !existing.contains(&step) {
                to_append.push((*pval, t_min + delta * (step as f64)));
            }
        }
    }
    let n_added = to_append.len();
    if n_added == 0 {
        return Ok(());
    }

    let ds_mut = session.dataset_mut();
    let old_n = ds_mut.n_obs();
    let new_n = old_n + n_added;
    ds_mut.set_obs(new_n)?;
    for (i, &(pval, tval)) in to_append.iter().enumerate() {
        let row = old_n + i;
        ds_mut.set_cell(&tvar, row, StataValue::Numeric(StataNum::Finite(tval)))?;
        if let (Some(pv), Some(p)) = (&pvar, pval) {
            ds_mut.set_cell(pv, row, StataValue::Numeric(StataNum::Finite(p)))?;
        }
    }
    if was_sorted {
        let sort_cmd = match &pvar {
            Some(pv) => format!("{pv} {tvar}"),
            None => tvar,
        };
        crate::commands::data::exec_sort(session, &sort_cmd)?;
    }
    Ok(())
}

// =============================================================================================
// dispatch
// =============================================================================================

pub(super) fn is_misc_command(cmd: &str) -> bool {
    matches!(
        cmd,
        "timer"
            | "sleep"
            | "pause"
            | "cls"
            | "note"
            | "notes"
            | "ds"
            | "clonevar"
            | "split"
            | "mkmat"
            | "matname"
            | "tsfill"
            | "tsappend"
            | "table"
            | "collect"
            | "etable"
    )
}

pub(super) fn exec_misc_command(
    session: &mut StataSession,
    cmd: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match cmd {
        "timer" => crate::mata_host::exec_timer(session, rest),
        "sleep" => exec_sleep(session, rest),
        "pause" => exec_pause(session, rest),
        // The workbench has no Results window to clear.
        "cls" => Ok(()),
        "note" | "notes" => exec_notes(session, rest),
        "ds" => exec_ds(session, rest),
        "clonevar" => exec_clonevar(session, rest),
        "split" => exec_split(session, rest),
        "mkmat" => exec_mkmat(session, rest),
        "matname" => exec_matname(session, rest),
        "tsfill" => exec_tsfill(session, rest),
        "tsappend" => exec_tsappend(session, rest),
        "table" => exec_table(session, rest),
        "collect" => exec_collect(session, rest),
        "etable" => exec_etable(session, rest),
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

fn validate_collect_nformat(fmt: &str) -> Result<(), SessionError> {
    let is_hex_fmt = matches!(fmt, "%21x" | "%-21x");
    if !fmt.starts_with('%')
        || (!is_hex_fmt
            && crate::runtime::expr_ext::format_display(StataNum::Finite(0.0), fmt).is_none())
    {
        return Err(SessionError::runtime(120, format!("invalid format {fmt}")));
    }
    Ok(())
}

fn parse_collect_bound_arg(
    raw: &str,
    opt_name: &str,
) -> Result<(f64, Option<String>), SessionError> {
    let (val_part, sub_raw) = split_options(raw.trim());
    let val_str = val_part.trim();
    let v: f64 = val_str
        .parse()
        .map_err(|_| SessionError::runtime(198, format!("invalid {opt_name}({raw})")))?;
    if !v.is_finite() {
        return Err(SessionError::runtime(
            198,
            format!("invalid {opt_name}({raw})"),
        ));
    }
    let mut lbl_opt: Option<String> = None;
    if !sub_raw.trim().is_empty() {
        for sub in parse_options(sub_raw)? {
            if opt_is(&sub.name.to_ascii_lowercase(), "label", 3) {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, format!("label() required in {opt_name}()"))
                })?;
                lbl_opt = Some(unquote_stata_string(a.trim())?);
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed in {opt_name}()", sub.name),
                ));
            }
        }
    }
    Ok((v, lbl_opt))
}

fn format_etable_text_lines(grid: &super::putdocx::EtableRenderedGrid) -> Vec<String> {
    let mut flat_headers: Vec<String> = Vec::with_capacity(grid.ncols);
    flat_headers.push(String::new());
    for (lbl, span) in &grid.header_cols {
        flat_headers.push(lbl.clone());
        for _ in 1..*span {
            flat_headers.push(String::new());
        }
    }
    let mut widths = vec![0usize; grid.ncols];
    for (ci, h) in flat_headers.iter().enumerate() {
        if ci < widths.len() {
            widths[ci] = widths[ci].max(h.chars().count());
        }
    }
    for row in &grid.rows {
        for (ci, (txt, _, _)) in row.iter().enumerate() {
            if ci < widths.len() {
                widths[ci] = widths[ci].max(txt.chars().count());
            }
        }
    }
    let total_w: usize = widths.iter().sum::<usize>() + widths.len().saturating_sub(1);
    let rule = "-".repeat(total_w.max(10));
    let mut lines = Vec::new();
    if let Some(ref title) = grid.title {
        lines.push(title.clone());
    }
    lines.push(rule.clone());
    let mut hdr_line = String::new();
    for (ci, h) in flat_headers.iter().enumerate() {
        if ci > 0 {
            hdr_line.push(' ');
        }
        let w = widths.get(ci).copied().unwrap_or(0);
        if ci == 0 {
            hdr_line.push_str(&format!("{h:<w$}"));
        } else {
            hdr_line.push_str(&format!("{h:>w$}"));
        }
    }
    lines.push(hdr_line);
    lines.push(rule.clone());
    for row in &grid.rows {
        let mut line = String::new();
        for (ci, (txt, _, _)) in row.iter().enumerate() {
            if ci > 0 {
                line.push(' ');
            }
            let w = widths.get(ci).copied().unwrap_or(0);
            if ci == 0 {
                line.push_str(&format!("{txt:<w$}"));
            } else {
                line.push_str(&format!("{txt:>w$}"));
            }
        }
        lines.push(line);
    }
    lines.push(rule);
    for note in &grid.notes {
        lines.push(note.clone());
    }
    lines
}

fn render_etable_non_docx(
    grid: &super::putdocx::EtableRenderedGrid,
    ext: &str,
    tableonly: bool,
) -> Result<Vec<u8>, SessionError> {
    let mut flat_headers: Vec<String> = Vec::with_capacity(grid.ncols.saturating_sub(1));
    for (lbl, span) in &grid.header_cols {
        flat_headers.push(lbl.clone());
        for _ in 1..*span {
            flat_headers.push(String::new());
        }
    }
    match ext {
        "txt" | "smcl" => {
            let mut out = format_etable_text_lines(grid).join("\n");
            out.push('\n');
            Ok(out.into_bytes())
        }
        "pdf" => Ok(build_minimal_pdf_table(&format_etable_text_lines(grid))),
        "md" => {
            let mut out = String::new();
            if let Some(ref title) = grid.title {
                out.push_str(title);
                out.push_str("\n\n");
            }
            out.push_str("| |");
            for h in &flat_headers {
                out.push_str(&format!(" {h} |"));
            }
            out.push_str("\n|---|");
            for _ in &flat_headers {
                out.push_str("---:|");
            }
            out.push('\n');
            for row in &grid.rows {
                out.push('|');
                for (txt, _, _) in row {
                    out.push_str(&format!(" {txt} |"));
                }
                out.push('\n');
            }
            for note in &grid.notes {
                out.push_str(note);
                out.push('\n');
            }
            Ok(out.into_bytes())
        }
        "html" | "htm" => {
            let mut out = if tableonly {
                String::from("<table>\n")
            } else {
                String::from(
                    "<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"></head>\n<body>\n<table>\n",
                )
            };
            if let Some(ref title) = grid.title {
                out.push_str(&format!("<caption>{}</caption>\n", xml_escape(title)));
            }
            out.push_str("<thead><tr><th></th>");
            for (lbl, span) in &grid.header_cols {
                if *span > 1 {
                    out.push_str(&format!("<th colspan=\"{span}\">{}</th>", xml_escape(lbl)));
                } else {
                    out.push_str(&format!("<th>{}</th>", xml_escape(lbl)));
                }
            }
            out.push_str("</tr></thead>\n<tbody>\n");
            for row in &grid.rows {
                out.push_str("<tr>");
                for (txt, _, _) in row {
                    out.push_str(&format!("<td>{}</td>", xml_escape(txt)));
                }
                out.push_str("</tr>\n");
            }
            out.push_str("</tbody>\n");
            if !grid.notes.is_empty() {
                out.push_str("<tfoot><tr><td colspan=\"");
                out.push_str(&grid.ncols.to_string());
                out.push_str("\">");
                for (idx, note) in grid.notes.iter().enumerate() {
                    if idx > 0 {
                        out.push_str("<br/>");
                    }
                    out.push_str(&xml_escape(note));
                }
                out.push_str("</td></tr></tfoot>\n");
            }
            if tableonly {
                out.push_str("</table>\n");
            } else {
                out.push_str("</table>\n</body>\n</html>\n");
            }
            Ok(out.into_bytes())
        }
        "tex" => {
            let mut out = String::new();
            if !tableonly {
                out.push_str("\\documentclass{article}\n\\usepackage{multirow}\n\\usepackage{amsmath}\n\\begin{document}\n\\begin{table}[!h]\n\\centering\n");
            }
            out.push_str("\\begin{tabular}{l");
            for _ in 1..grid.ncols {
                out.push('r');
            }
            out.push_str("}\n");
            if let Some(ref title) = grid.title {
                out.push_str(&format!(
                    "\\multicolumn{{{}}}{{l}}{{{}}} \\\\\n",
                    grid.ncols,
                    escape_tex_collect(title)
                ));
            }
            out.push_str(&format!(
                "\\cline{{1-{}}}\n\\multicolumn{{1}}{{r}}{{}}",
                grid.ncols
            ));
            for (lbl, span) in &grid.header_cols {
                out.push_str(&format!(
                    " & \\multicolumn{{{span}}}{{c}}{{{}}}",
                    escape_tex_collect(lbl)
                ));
            }
            out.push_str(&format!(" \\\\\n\\cline{{1-{}}}\n", grid.ncols));
            for row in &grid.rows {
                for (ci, (txt, _, _)) in row.iter().enumerate() {
                    if ci > 0 {
                        out.push_str(" & ");
                    }
                    let align = if ci == 0 { "l" } else { "r" };
                    let rendered = if ci == 0
                        && let Some(stripped) = txt.strip_prefix("  ")
                    {
                        format!("\\hspace{{1em}}{}", escape_tex_collect(stripped))
                    } else {
                        escape_tex_collect(txt)
                    };
                    out.push_str(&format!("\\multicolumn{{1}}{{{align}}}{{{rendered}}}"));
                }
                out.push_str(" \\\\\n");
            }
            out.push_str(&format!("\\cline{{1-{}}}\n", grid.ncols));
            for note in &grid.notes {
                out.push_str(&format!(
                    "\\multicolumn{{{}}}{{l}}{{{}}} \\\\\n",
                    grid.ncols,
                    escape_tex_collect(note)
                ));
            }
            out.push_str("\\end{tabular}\n");
            if !tableonly {
                out.push_str("\\end{table}\n\\end{document}\n");
            }
            Ok(out.into_bytes())
        }
        other => Err(SessionError::runtime(
            198,
            format!("collect export: file format {other} not supported"),
        )),
    }
}

#[derive(Debug, Clone)]
enum EtableStripeTerm {
    Continuous { var: String, display_raw: String },
    Categorical { level: String, var: String },
}

fn normalize_etable_ts_op(prefix: &str) -> Option<String> {
    let mut chs = prefix.chars();
    let first = chs.next()?.to_ascii_uppercase();
    if !matches!(first, 'L' | 'F' | 'D' | 'S') {
        return None;
    }
    let digits: String = chs.collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if digits.is_empty() || digits.parse::<u32>().ok() == Some(1) {
        Some(first.to_string())
    } else {
        Some(format!("{first}{digits}"))
    }
}

fn parse_etable_single_term(tok: &str) -> Option<(EtableStripeTerm, bool)> {
    // Structural/ancillary variance, covariance, mean, correlation, and SD terms
    // (e.g. `var(e.y)`, `cov(e.y,e.x3)`, `corr(e.w,e.d)`, `sd(e.w)`) contain internal dots
    // inside their parenthesized arguments and are never factor/omitted-operator prefixes.
    if tok.starts_with("var(")
        || tok.starts_with("cov(")
        || tok.starts_with("mean(")
        || tok.starts_with("corr(")
        || tok.starts_with("sd(")
    {
        return Some((
            EtableStripeTerm::Continuous {
                var: tok.to_string(),
                display_raw: tok.to_string(),
            },
            false,
        ));
    }
    if let Some(dot) = tok.find('.') {
        let prefix = &tok[..dot];
        let base = &tok[dot + 1..];
        let p_low = prefix.to_ascii_lowercase();
        if let Some(ts_norm) = normalize_etable_ts_op(&p_low) {
            return Some((
                EtableStripeTerm::Continuous {
                    var: base.to_string(),
                    display_raw: format!("{ts_norm}.{base}"),
                },
                false,
            ));
        }
        if p_low.contains('o') {
            return None;
        }
        if p_low == "c" {
            // Handle `c.L1.x1` / `c.l.x1` as well as `c.x1`.
            if let Some((sub_p, sub_var)) = base.split_once('.')
                && let Some(ts_norm) = normalize_etable_ts_op(sub_p)
            {
                return Some((
                    EtableStripeTerm::Continuous {
                        var: sub_var.to_string(),
                        display_raw: format!("{ts_norm}.{sub_var}"),
                    },
                    false,
                ));
            }
            return Some((
                EtableStripeTerm::Continuous {
                    var: base.to_string(),
                    display_raw: base.to_string(),
                },
                false,
            ));
        }
        if let Some(after_c) = p_low.strip_prefix('c')
            && let Some(ts_norm) = normalize_etable_ts_op(after_c)
        {
            return Some((
                EtableStripeTerm::Continuous {
                    var: base.to_string(),
                    display_raw: format!("{ts_norm}.{base}"),
                },
                false,
            ));
        }
        let is_base = p_low.contains('b') && !p_low.contains("bn");
        let lvl_part = p_low
            .strip_suffix("bn")
            .or_else(|| p_low.strip_suffix('b'))
            .or_else(|| p_low.strip_suffix('n'))
            .unwrap_or(&p_low);
        if !lvl_part.is_empty()
            && lvl_part
                .strip_prefix('-')
                .unwrap_or(lvl_part)
                .chars()
                .all(|c| c.is_ascii_digit())
        {
            return Some((
                EtableStripeTerm::Categorical {
                    level: lvl_part.to_string(),
                    var: base.to_string(),
                },
                is_base,
            ));
        }
        if is_base {
            return None;
        }
        Some((
            EtableStripeTerm::Continuous {
                var: base.to_string(),
                display_raw: tok.to_string(),
            },
            false,
        ))
    } else {
        Some((
            EtableStripeTerm::Continuous {
                var: tok.to_string(),
                display_raw: tok.to_string(),
            },
            false,
        ))
    }
}

fn etable_var_label(ds: &StataDataset, var: &str, fallback: &str, novarlabel: bool) -> String {
    if novarlabel {
        return fallback.to_string();
    }
    ds.variable(var)
        .and_then(|v| v.label.as_deref())
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

fn etable_fv_label(ds: &StataDataset, var: &str, lvl: &str, nofvlabel: bool) -> String {
    if nofvlabel {
        return lvl.to_string();
    }
    lvl.parse::<i32>()
        .ok()
        .and_then(|code| {
            ds.variable(var)
                .and_then(|v| v.value_label_name.as_deref())
                .and_then(|ln| ds.value_labels().get(ln))
                .and_then(|m| m.get(&code))
        })
        .cloned()
        .unwrap_or_else(|| lvl.to_string())
}

fn parse_etable_stripe(
    raw_name: &str,
    ds: &StataDataset,
    novarlabel: bool,
    nofvlabel: bool,
) -> Option<(Option<String>, Option<String>, String)> {
    if raw_name == "_cons" {
        let lbl = if novarlabel { "_cons" } else { "Intercept" };
        return Some((None, None, lbl.to_string()));
    }
    let parts: Vec<&str> = raw_name.split('#').collect();
    let mut terms = Vec::with_capacity(parts.len());
    let mut cat_count = 0usize;
    let mut base_cat_count = 0usize;
    for part in &parts {
        let (term, is_base) = parse_etable_single_term(part)?;
        if matches!(term, EtableStripeTerm::Categorical { .. }) {
            cat_count += 1;
            if is_base {
                base_cat_count += 1;
            }
        }
        terms.push(term);
    }
    // Skip pure-categorical reference cells where every component is a categorical base level
    // (e.g. `1b.g`, `1b.g#0b.h`). Interactions containing a continuous variable (`0b.g#c.x2`)
    // remain visible unless a component carries an explicit omitted flag (`o.`/`co.`), which
    // `parse_etable_single_term` already rejects above.
    if cat_count > 0 && cat_count == terms.len() && base_cat_count == cat_count {
        return None;
    }
    if terms.len() == 1 {
        return match &terms[0] {
            EtableStripeTerm::Continuous { var, display_raw } => {
                let lbl = if display_raw == var {
                    etable_var_label(ds, var, var, novarlabel)
                } else {
                    display_raw.clone()
                };
                Some((None, None, lbl))
            }
            EtableStripeTerm::Categorical { level, var } => {
                let glbl = etable_var_label(ds, var, var, novarlabel);
                let llbl = etable_fv_label(ds, var, level, nofvlabel);
                Some((Some(var.clone()), Some(glbl), llbl))
            }
        };
    }
    let has_cat = cat_count > 0;
    let var_labels: Vec<String> = terms
        .iter()
        .map(|t| match t {
            EtableStripeTerm::Continuous { var, display_raw } => {
                if display_raw == var {
                    etable_var_label(ds, var, var, novarlabel)
                } else {
                    display_raw.clone()
                }
            }
            EtableStripeTerm::Categorical { var, .. } => etable_var_label(ds, var, var, novarlabel),
        })
        .collect();
    if !has_cat {
        return Some((None, None, var_labels.join(" # ")));
    }
    let gkeys: Vec<String> = terms
        .iter()
        .map(|t| match t {
            EtableStripeTerm::Continuous { var, .. } => format!("c.{var}"),
            EtableStripeTerm::Categorical { var, .. } => var.clone(),
        })
        .collect();
    let cat_labels: Vec<String> = terms
        .iter()
        .filter_map(|t| match t {
            EtableStripeTerm::Categorical { level, var } => {
                Some(etable_fv_label(ds, var, level, nofvlabel))
            }
            EtableStripeTerm::Continuous { .. } => None,
        })
        .collect();
    Some((
        Some(gkeys.join("#")),
        Some(var_labels.join(" # ")),
        cat_labels.join(" # "),
    ))
}

/// Split `etable, keep(...)` tokens without breaking inside parenthesized factor level lists
/// such as `i(1 2).g` or `c.x1#i(1 2).g`.
fn split_etable_keep_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    let mut in_quote = false;
    for ch in raw.chars() {
        if ch == '"' {
            in_quote = !in_quote;
            cur.push(ch);
        } else if !in_quote && ch == '(' {
            depth += 1;
            cur.push(ch);
        } else if !in_quote && ch == ')' {
            depth = depth.saturating_sub(1);
            cur.push(ch);
        } else if !in_quote && depth == 0 && ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn expand_etable_fv_numlist(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in inner.split_whitespace() {
        if let Some((a_s, b_s)) = tok.split_once('/')
            && let (Ok(a), Ok(b)) = (a_s.trim().parse::<i64>(), b_s.trim().parse::<i64>())
            && (b - a).abs() <= 10_000
        {
            if a <= b {
                for v in a..=b {
                    out.push(v.to_string());
                }
            } else {
                for v in (b..=a).rev() {
                    out.push(v.to_string());
                }
            }
        } else {
            out.push(tok.to_string());
        }
    }
    out
}

fn strip_matching_outer_parens(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
        return None;
    }
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth = depth.saturating_sub(1);
            if depth == 0 && idx + 1 < bytes.len() {
                return None;
            }
        }
    }
    if depth == 0 {
        Some(&s[1..s.len() - 1])
    } else {
        None
    }
}

fn split_top_level_sep<'a>(s: &'a str, sep: &str) -> Vec<&'a str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let sep_b = sep.as_bytes();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            depth += 1;
            i += 1;
        } else if bytes[i] == b')' {
            depth = depth.saturating_sub(1);
            i += 1;
        } else if depth == 0 && bytes[i..].starts_with(sep_b) {
            parts.push(&s[start..i]);
            i += sep_b.len();
            start = i;
        } else {
            i += 1;
        }
    }
    parts.push(&s[start..]);
    parts
}

fn expand_etable_keep_token(tok: &str) -> Vec<String> {
    let t = tok.trim();
    if t.is_empty() {
        return Vec::new();
    }
    if t == "*" {
        return vec!["_all".to_string()];
    }
    if let Some(inner) = strip_matching_outer_parens(t) {
        let mut out = Vec::new();
        for sub in split_etable_keep_tokens(inner) {
            out.extend(expand_etable_keep_token(&sub));
        }
        return out;
    }
    let fact_parts = split_top_level_sep(t, "##");
    if fact_parts.len() > 1 {
        let mut expanded_factors: Vec<Vec<String>> = Vec::with_capacity(fact_parts.len());
        for fp in fact_parts {
            let sub = expand_etable_keep_token(fp);
            if !sub.is_empty() {
                expanded_factors.push(sub);
            }
        }
        let k = expanded_factors.len();
        if k == 0 {
            return Vec::new();
        }
        // Generate Stata factorial expansion by subset size (main effects, 2-way, ..., k-way).
        let mut out = Vec::new();
        let cap = k.min(6);
        for sz in 1..=cap {
            for mask in 1usize..(1usize << cap) {
                if mask.count_ones() as usize != sz {
                    continue;
                }
                let mut combos: Vec<String> = vec![String::new()];
                for (bit, group) in expanded_factors.iter().enumerate().take(cap) {
                    if (mask & (1usize << bit)) != 0 {
                        let mut next = Vec::with_capacity(combos.len() * group.len());
                        for prefix in &combos {
                            for item in group {
                                if prefix.is_empty() {
                                    next.push(item.clone());
                                } else {
                                    next.push(format!("{prefix}#{item}"));
                                }
                            }
                        }
                        combos = next;
                    }
                }
                out.extend(combos);
            }
        }
        return out;
    }
    let hash_parts = split_top_level_sep(t, "#");
    if hash_parts.len() > 1
        && hash_parts
            .iter()
            .any(|hp| strip_matching_outer_parens(hp.trim()).is_some())
    {
        let mut combos: Vec<String> = vec![String::new()];
        for hp in hash_parts {
            let group = if let Some(inner) = strip_matching_outer_parens(hp.trim()) {
                let mut g = Vec::new();
                for sub in split_etable_keep_tokens(inner) {
                    g.extend(expand_etable_keep_token(&sub));
                }
                g
            } else {
                vec![hp.trim().to_string()]
            };
            let mut next = Vec::with_capacity(combos.len() * group.len());
            for prefix in &combos {
                for item in &group {
                    if prefix.is_empty() {
                        next.push(item.clone());
                    } else {
                        next.push(format!("{prefix}#{item}"));
                    }
                }
            }
            combos = next;
        }
        return combos;
    }
    vec![t.to_string()]
}

fn etable_part_matches(pp: &str, ap: &str, in_interaction: bool) -> bool {
    if pp == ap {
        return true;
    }
    if let Some(var) = pp.strip_prefix("i.").or_else(|| pp.strip_prefix("I."))
        && let Some((EtableStripeTerm::Categorical { var: av, .. }, _)) =
            parse_etable_single_term(ap)
    {
        return av == var;
    }
    // In Stata `#` interaction syntax (`c.x1#g`, `g#c.x1`, `g#h`), a bare variable name
    // without a prefix defaults to a categorical factor (`i.g`).
    if in_interaction
        && !pp.contains('.')
        && let Some((EtableStripeTerm::Categorical { var: av, .. }, _)) =
            parse_etable_single_term(ap)
        && av == pp
    {
        return true;
    }
    if let Some(rest) = pp.strip_prefix("i(").or_else(|| pp.strip_prefix("I("))
        && let Some((inner, tail)) = rest.split_once(").")
        && let Some((EtableStripeTerm::Categorical { level: al, var: av }, _)) =
            parse_etable_single_term(ap)
    {
        return av == tail && expand_etable_fv_numlist(inner).iter().any(|lvl| lvl == &al);
    }
    if let Some(rest) = pp.strip_prefix('i').or_else(|| pp.strip_prefix('I'))
        && let Some((digits, var)) = rest.split_once('.')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit() || b == b'-')
        && let Some((EtableStripeTerm::Categorical { level: al, var: av }, _)) =
            parse_etable_single_term(ap)
    {
        return av == var && al == digits;
    }
    match (parse_etable_single_term(pp), parse_etable_single_term(ap)) {
        (
            Some((
                EtableStripeTerm::Continuous {
                    display_raw: pr, ..
                },
                _,
            )),
            Some((
                EtableStripeTerm::Continuous {
                    display_raw: ar, ..
                },
                _,
            )),
        ) => pr == ar,
        (
            Some((EtableStripeTerm::Categorical { level: pl, var: pv }, _)),
            Some((EtableStripeTerm::Categorical { level: al, var: av }, _)),
        ) => pl == al && pv == av,
        _ => false,
    }
}

fn etable_parts_match_commutative(
    p_parts: &[&str],
    a_parts: &[&str],
    used: &mut [bool],
    in_interaction: bool,
) -> bool {
    if p_parts.is_empty() {
        return true;
    }
    let pp = p_parts[0];
    for (idx, ap) in a_parts.iter().enumerate() {
        if !used[idx] && etable_part_matches(pp, ap, in_interaction) {
            used[idx] = true;
            if etable_parts_match_commutative(&p_parts[1..], a_parts, used, in_interaction) {
                return true;
            }
            used[idx] = false;
        }
    }
    false
}

fn etable_term_matches(pat: &str, actual: &str) -> bool {
    if pat == "_all" || pat == actual {
        return true;
    }
    let p_parts: Vec<&str> = pat.split('#').collect();
    let a_parts: Vec<&str> = actual.split('#').collect();
    if p_parts.len() != a_parts.len() {
        return false;
    }
    let in_interaction = p_parts.len() > 1;
    let mut used = vec![false; a_parts.len()];
    etable_parts_match_commutative(&p_parts, &a_parts, &mut used, in_interaction)
}

fn etable_keep_matches(keep_tok: &str, _eq: &str, raw_name: &str) -> bool {
    if keep_tok == "_all" {
        return true;
    }
    if keep_tok.contains(':') {
        return false;
    }
    etable_term_matches(keep_tok, raw_name)
}

fn parse_etable_cmdline_meta(
    cmd: &str,
    cmd2: &str,
    frm2: &str,
    cmdline: &str,
) -> (bool, Option<bool>, Option<f64>) {
    let mut default_eform = matches!(cmd, "logistic" | "cox" | "stcox")
        || ((cmd2 == "streg" || matches!(cmd, "weibull" | "ereg" | "gompertz")) && frm2 != "time");
    let mut explicit_eform: Option<bool> = None;
    let mut saw_time = false;
    let mut explicit_level: Option<f64> = None;

    let is_irr_cmd = |c: &str| {
        matches!(
            c,
            "poisson"
                | "nbreg"
                | "gnbreg"
                | "zip"
                | "zinb"
                | "tpoisson"
                | "tnbreg"
                | "ppmlhdfe"
                | "xtpoisson"
                | "xtnbreg"
                | "mepoisson"
                | "menbreg"
                | "cpoisson"
        )
    };
    let is_or_cmd = |c: &str| {
        matches!(
            c,
            "logit"
                | "logistic"
                | "ologit"
                | "clogit"
                | "xtlogit"
                | "melogit"
                | "meologit"
                | "fracreg"
                | "blogit"
                | "scobit"
                | "rologit"
                | "asclogit"
        )
    };
    let is_hr_cmd = |c: &str| {
        matches!(
            c,
            "cox" | "stcox" | "streg" | "weibull" | "ereg" | "gompertz"
        )
    };
    let is_tr_cmd = |c: &str| {
        matches!(
            c,
            "streg" | "weibull" | "ereg" | "lnormal" | "llogistic" | "ggamma"
        )
    };

    let mut segments: Vec<&str> = Vec::new();
    let mut rest = cmdline;
    while let Some(colon_pos) = crate::estimation::bootstrap::find_top_level(rest, ':') {
        segments.push(&rest[..colon_pos]);
        rest = &rest[colon_pos + 1..];
    }
    segments.push(rest);

    for seg in segments {
        let (_, opts_raw) = split_options(seg);
        if opts_raw.trim().is_empty() {
            continue;
        }
        let Ok(opts) = parse_options(opts_raw) else {
            continue;
        };
        for opt in opts {
            let l = opt.name.to_ascii_lowercase();
            if opt_is(&l, "level", 1)
                && let Some(arg) = opt.arg.as_deref()
                && let Ok(lv) = arg.trim().parse::<f64>()
                && lv.is_finite()
                && (10.0..100.0).contains(&lv)
            {
                explicit_level = Some(lv);
            } else if l == "eform" {
                explicit_eform = Some(true);
            } else if opt.arg.is_none() {
                if (l == "irr" && (is_irr_cmd(cmd) || is_irr_cmd(cmd2)))
                    || (l == "or" && (is_or_cmd(cmd) || is_or_cmd(cmd2)))
                    || (l == "rrr" && (cmd == "mlogit" || cmd2 == "mlogit"))
                    || (l == "hr" && (is_hr_cmd(cmd) || is_hr_cmd(cmd2)))
                    || (opt_is(&l, "tratio", 2) && (is_tr_cmd(cmd) || is_tr_cmd(cmd2)))
                {
                    explicit_eform = Some(true);
                } else if (l == "coef" && (cmd == "logistic" || cmd2 == "logistic"))
                    || (l == "nohr" && (is_hr_cmd(cmd) || is_hr_cmd(cmd2)))
                {
                    explicit_eform = Some(false);
                } else if l == "time" && (is_hr_cmd(cmd) || is_hr_cmd(cmd2)) {
                    saw_time = true;
                }
            }
        }
    }
    if saw_time {
        default_eform = false;
    }
    (default_eform, explicit_eform, explicit_level)
}

fn etable_resolve_model_level(
    session: &StataSession,
    eret: &crate::session::ReturnStore,
    explicit_cmdline_level: Option<f64>,
) -> f64 {
    if let Some(lv) = eret.etable_display_level() {
        return lv;
    }
    if let Some(lv) = explicit_cmdline_level {
        return lv;
    }
    crate::runtime::ado_spine::confidence_level(session)
}

fn join_etable_text_tokens(raw: &str) -> Result<String, SessionError> {
    let toks = split_quoted_tokens(raw.trim())?;
    if toks.is_empty() {
        return Ok(String::new());
    }
    let mut parts = Vec::with_capacity(toks.len());
    for t in &toks {
        parts.push(unquote_stata_string(t)?);
    }
    Ok(parts.join(" "))
}

type ResolvedEtableSource = (
    String,
    crate::session::ReturnStore,
    Option<crate::estimation::EstimationResult>,
);

fn resolve_etable_estimates(
    session: &StataSession,
    raw_arg: &str,
) -> Result<Vec<ResolvedEtableSource>, SessionError> {
    let mut out: Vec<ResolvedEtableSource> = Vec::new();
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut push_unique =
        |name: String,
         eret: crate::session::ReturnStore,
         est: Option<crate::estimation::EstimationResult>| {
            if seen.insert(name.clone()) {
                out.push((name, eret, est));
            }
        };
    for tok in raw_arg.split_whitespace() {
        if tok == "." {
            if session.e_returns().get_matrix("b").is_none() {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
            push_unique(
                ".".to_string(),
                session.e_returns().clone(),
                session.active_estimation().cloned(),
            );
        } else if tok == "_all" {
            for name in session.stored_estimate_names() {
                if let Some(slot) = session.stored_estimates().get(name) {
                    push_unique(
                        name.clone(),
                        slot.e_returns.clone(),
                        slot.estimation.clone(),
                    );
                }
            }
        } else if tok.contains('*') || tok.contains('?') {
            let mut matched = false;
            for name in session.stored_estimate_names() {
                if crate::commands::wildcard_match(tok, name)
                    && let Some(slot) = session.stored_estimates().get(name)
                {
                    push_unique(
                        name.clone(),
                        slot.e_returns.clone(),
                        slot.estimation.clone(),
                    );
                    matched = true;
                }
            }
            if !matched {
                return Err(SessionError::runtime(
                    111,
                    format!("estimation result {tok} not found"),
                ));
            }
        } else if let Some(slot) = session.stored_estimates().get(tok) {
            push_unique(
                tok.to_string(),
                slot.e_returns.clone(),
                slot.estimation.clone(),
            );
        } else {
            return Err(SessionError::runtime(
                111,
                format!("estimation result {tok} not found"),
            ));
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_etable_model_col(
    session: &mut StataSession,
    cmdset: usize,
    est_name: String,
    eret: &crate::session::ReturnStore,
    est_opt: Option<&crate::estimation::EstimationResult>,
    eqrecode: &std::collections::BTreeMap<String, String>,
    keep_specs: &[String],
    mstat_specs: &[super::putdocx::EtableMstatSpec],
    novarlabel: bool,
    nofvlabel: bool,
) -> Result<super::putdocx::EtableModelCol, SessionError> {
    use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

    let depvar_full = eret.get_macro("depvar").unwrap_or("").trim().to_string();
    let depvar_list: Vec<&str> = depvar_full.split_whitespace().collect();
    let depvar_first = depvar_list.first().copied().unwrap_or("").to_string();
    let cmd = eret.get_macro("cmd").unwrap_or("").trim().to_string();
    let cmd2 = eret.get_macro("cmd2").unwrap_or("").trim().to_string();
    let frm2 = eret.get_macro("frm2").unwrap_or("").trim().to_string();
    let model_kind = eret.get_macro("model").unwrap_or("").trim().to_string();
    let cmdline = eret.get_macro("cmdline").unwrap_or("");
    let title = eret.get_macro("title").unwrap_or("").trim().to_string();

    let (default_eform, explicit_cmdline_eform, explicit_level) =
        parse_etable_cmdline_meta(&cmd, &cmd2, &frm2, cmdline);
    let is_eform = match explicit_cmdline_eform {
        Some(true) => true,
        Some(false) => false,
        None => eret
            .etable_display_eform()
            .map(|disp_ef| {
                disp_ef || (default_eform && !matches!(cmd.as_str(), "logistic" | "cox" | "stcox"))
            })
            .unwrap_or(default_eform),
    };
    let level = etable_resolve_model_level(session, eret, explicit_level);

    let ds = session.dataset();
    let dvlabel = if !depvar_full.is_empty() && !depvar_full.contains(char::is_whitespace) {
        etable_var_label(ds, &depvar_full, &depvar_full, false)
    } else {
        depvar_full.clone()
    };
    let df_r = eret.get_scalar("df_r").and_then(|s| match s {
        StataScalar::Float(v) if v.is_finite() && *v > 0.0 => Some(*v),
        _ => None,
    });
    let alpha = (100.0 - level) / 100.0;
    let crit = match df_r {
        Some(df) => crate::estimation::postest::invttail(df, 0.5 * alpha),
        None => Normal::new(0.0, 1.0)
            .map(|d| d.inverse_cdf(1.0 - 0.5 * alpha))
            .unwrap_or(1.959_963_984_540_054),
    };

    let is_mixed = matches!(cmd.as_str(), "mixed" | "xtmixed");
    let is_xtreg_mle = cmd == "xtreg" && model_kind == "ml";
    let ivars: Vec<String> = eret
        .get_macro("ivars")
        .unwrap_or("")
        .split_whitespace()
        .map(ToString::to_string)
        .collect();
    let revars: Vec<String> = eret
        .get_macro("revars")
        .unwrap_or("")
        .split_whitespace()
        .map(ToString::to_string)
        .collect();

    let mut raw_coefs = Vec::new();
    let mut non_omitted_count = 0usize;
    let mut mixed_re_idx = 0usize;
    let mut mixed_lns_by_level: std::collections::BTreeMap<usize, Vec<(String, usize, f64)>> =
        std::collections::BTreeMap::new();
    let mut idx_lnalpha: Option<usize> = None;
    let mut idx_lndelta: Option<usize> = None;
    let mut idx_ln_r: Option<usize> = None;
    let mut idx_ln_s: Option<usize> = None;
    let mut idx_lnsig2u: Option<usize> = None;
    let mut idx_athrho: Option<usize> = None;
    let mut idx_lnsigma: Option<usize> = None;
    let mut idx_ln_p: Option<usize> = None;
    let mut idx_lngamma: Option<usize> = None;
    let mut idx_sigma_u: Option<usize> = None;
    let mut idx_sigma_e: Option<usize> = None;
    let mut iv_athrhos: Vec<(usize, String)> = Vec::new();
    let mut iv_lnsigmas: Vec<(usize, String)> = Vec::new();

    if let Some(b_mat) = eret.get_matrix("b") {
        let v_mat = eret.get_matrix("V");
        let mat_b = |j: usize| -> Option<f64> {
            match b_mat.values.get(j) {
                Some(MatrixCell::Finite(v)) if v.is_finite() => Some(*v),
                _ => None,
            }
        };
        let mat_v = |i: usize, j: usize| -> Option<f64> {
            v_mat.and_then(|vm| {
                if i < vm.rows && j < vm.cols {
                    match vm.values.get(i * vm.cols + j) {
                        Some(MatrixCell::Finite(v)) if v.is_finite() => Some(*v),
                        _ => None,
                    }
                } else {
                    None
                }
            })
        };
        let mat_se = |j: usize| -> Option<f64> {
            mat_v(j, j).and_then(|v| if v >= 0.0 { Some(v.sqrt()) } else { None })
        };

        for j in 0..b_mat.cols {
            let (raw_eq, raw_name) = b_mat
                .col_stripes
                .get(j)
                .map(|(e, n)| (e.as_str(), n.as_str()))
                .unwrap_or(("", ""));
            let b_val = mat_b(j);
            let se_val = mat_se(j);

            // Track free-parameter ancillary indices (`raw_eq == "/"`, plus `intreg`'s lone
            // `lnsigma:_cons` and `xtreg, mle`'s `sigma_u`/`sigma_e`) for derived rows below.
            if raw_eq == "/" {
                match raw_name {
                    "lnalpha" => idx_lnalpha = Some(j),
                    "lndelta" => idx_lndelta = Some(j),
                    "ln_r" => idx_ln_r = Some(j),
                    "ln_s" => idx_ln_s = Some(j),
                    "lnsig2u" => idx_lnsig2u = Some(j),
                    "athrho" => idx_athrho = Some(j),
                    "lnsigma" => idx_lnsigma = Some(j),
                    "ln_p" => idx_ln_p = Some(j),
                    "lngamma" => idx_lngamma = Some(j),
                    _ => {
                        if let Some(rest) = raw_name.strip_prefix("athrho")
                            && rest.contains('_')
                        {
                            iv_athrhos.push((j, raw_name.to_string()));
                        } else if let Some(rest) = raw_name.strip_prefix("lnsigma")
                            && !rest.is_empty()
                            && rest.chars().all(|c| c.is_ascii_digit())
                        {
                            iv_lnsigmas.push((j, raw_name.to_string()));
                        }
                    }
                }
            } else if cmd == "intreg"
                && raw_eq == "lnsigma"
                && raw_name == "_cons"
                && eret.get_macro("het").is_none()
            {
                idx_lnsigma = Some(j);
            } else if is_xtreg_mle && raw_eq == "sigma_u" {
                idx_sigma_u = Some(j);
            } else if is_xtreg_mle && raw_eq == "sigma_e" {
                idx_sigma_e = Some(j);
            }

            // `mixed` variance/covariance random-effect equations (`lns*`, `lnsig_e`, `atr*`)
            // are transformed to `var(...)` / `cov(...)` without z/p/stars, keyed by each
            // hierarchy level from `e(ivars)` (or `"Residual"` for `lnsig_e`) so multi-level
            // models keep distinct `var(_cons)` rows and exact `showeq` headers.
            if is_mixed && (raw_eq == "lnsig_e" || raw_eq.starts_with("lns")) {
                non_omitted_count += 1;
                let (eq_name, param_lbl) = if raw_eq == "lnsig_e" {
                    ("Residual".to_string(), "var(e)".to_string())
                } else {
                    let lvl_num = raw_eq
                        .strip_prefix("lns")
                        .and_then(|s| s.split('_').next())
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1);
                    let lvl_eq = ivars
                        .get(lvl_num.saturating_sub(1))
                        .cloned()
                        .unwrap_or_else(|| "/".to_string());
                    let re_var = revars
                        .get(mixed_re_idx)
                        .cloned()
                        .unwrap_or_else(|| "_cons".to_string());
                    mixed_re_idx += 1;
                    if let Some(bv) = b_val {
                        mixed_lns_by_level.entry(lvl_num).or_default().push((
                            re_var.clone(),
                            j,
                            bv,
                        ));
                    }
                    (lvl_eq, format!("var({re_var})"))
                };
                let eq = eqrecode
                    .get(&eq_name)
                    .cloned()
                    .unwrap_or_else(|| eq_name.clone());
                let eq_label = if eq == "Residual" || eq == "/" {
                    eq.clone()
                } else {
                    etable_var_label(ds, &eq, &eq, novarlabel)
                };
                let mut stats = std::collections::BTreeMap::new();
                if let Some(b) = b_val {
                    let v = (2.0 * b).exp();
                    if v.is_finite() {
                        stats.insert("_r_b".to_string(), v);
                    }
                    if let Some(se) = se_val
                        && se > 0.0
                    {
                        let se_v = 2.0 * v * se;
                        if se_v.is_finite() {
                            stats.insert("_r_se".to_string(), se_v);
                        }
                        let lb = (2.0 * (b - crit * se)).exp();
                        let ub = (2.0 * (b + crit * se)).exp();
                        if lb.is_finite() {
                            stats.insert("_r_lb".to_string(), lb);
                        }
                        if ub.is_finite() {
                            stats.insert("_r_ub".to_string(), ub);
                        }
                    }
                }
                raw_coefs.push(super::putdocx::EtableCoefEntry {
                    eq,
                    eq_label,
                    raw_name: param_lbl.clone(),
                    group_key: None,
                    group_label: None,
                    display_label: param_lbl,
                    stats,
                });
                continue;
            }
            if is_mixed && raw_eq.starts_with("atr") {
                non_omitted_count += 1;
                let lvl_num = raw_eq
                    .strip_prefix("atr")
                    .and_then(|s| s.split('_').next())
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1);
                let lvl_eq = ivars
                    .get(lvl_num.saturating_sub(1))
                    .cloned()
                    .unwrap_or_else(|| "/".to_string());
                let eq = eqrecode
                    .get(&lvl_eq)
                    .cloned()
                    .unwrap_or_else(|| lvl_eq.clone());
                let eq_label = if eq == "/" {
                    eq.clone()
                } else {
                    etable_var_label(ds, &eq, &eq, novarlabel)
                };
                let parts: Vec<&str> = raw_eq.split('_').collect();
                let (i1, i2) = if parts.len() >= 4 {
                    (
                        parts[parts.len() - 2]
                            .parse::<usize>()
                            .unwrap_or(1)
                            .saturating_sub(1),
                        parts[parts.len() - 1]
                            .parse::<usize>()
                            .unwrap_or(2)
                            .saturating_sub(1),
                    )
                } else {
                    (0, 1)
                };
                let lvl_entries = mixed_lns_by_level.get(&lvl_num);
                let (v1_lbl, j1, b1) = lvl_entries
                    .and_then(|v| v.get(i1))
                    .cloned()
                    .unwrap_or_else(|| ("x".to_string(), 0, 0.0));
                let (v2_lbl, j2, b2) = lvl_entries
                    .and_then(|v| v.get(i2))
                    .cloned()
                    .unwrap_or_else(|| ("_cons".to_string(), 0, 0.0));
                let param_lbl = format!("cov({v1_lbl},{v2_lbl})");
                let mut stats = std::collections::BTreeMap::new();
                if let Some(atr) = b_val {
                    let th = atr.tanh();
                    let s12 = (b1 + b2).exp();
                    let cov_v = th * s12;
                    if cov_v.is_finite() {
                        stats.insert("_r_b".to_string(), cov_v);
                    }
                    let d_atr = (1.0 - th * th) * s12;
                    let d_b1 = cov_v;
                    let d_b2 = cov_v;
                    let idxs = [(j, d_atr), (j1, d_b1), (j2, d_b2)];
                    let mut var_c = 0.0f64;
                    let mut ok_v = true;
                    for &(ia, ga) in &idxs {
                        for &(ib, gb) in &idxs {
                            if let Some(vv) = mat_v(ia, ib) {
                                var_c += ga * gb * vv;
                            } else {
                                ok_v = false;
                            }
                        }
                    }
                    if ok_v && var_c > 0.0 && var_c.is_finite() {
                        let se_c = var_c.sqrt();
                        stats.insert("_r_se".to_string(), se_c);
                        stats.insert("_r_lb".to_string(), cov_v - crit * se_c);
                        stats.insert("_r_ub".to_string(), cov_v + crit * se_c);
                    }
                }
                raw_coefs.push(super::putdocx::EtableCoefEntry {
                    eq,
                    eq_label,
                    raw_name: param_lbl.clone(),
                    group_key: None,
                    group_label: None,
                    display_label: param_lbl,
                    stats,
                });
                continue;
            }

            let base_eq = if raw_eq.is_empty() {
                if !depvar_first.is_empty() {
                    depvar_first.as_str()
                } else {
                    "_"
                }
            } else {
                raw_eq
            };
            let eq = eqrecode
                .get(base_eq)
                .cloned()
                .unwrap_or_else(|| base_eq.to_string());
            let Some((group_key, group_label, display_label)) =
                parse_etable_stripe(raw_name, ds, novarlabel, nofvlabel)
            else {
                continue;
            };
            non_omitted_count += 1;

            let is_cut_aux = raw_eq == "/" && raw_name.starts_with("cut");
            let is_var_aux = raw_eq == "/" && raw_name.starts_with("var(");
            let is_lnalpha_aux = raw_eq == "/" && raw_name == "lnalpha" && cmd != "zinb";
            let is_lndelta_aux = raw_eq == "/" && raw_name == "lndelta";
            let is_ln_rs_aux = raw_eq == "/" && matches!(raw_name, "ln_r" | "ln_s");
            let is_lnsig2u_aux = raw_eq == "/" && raw_name == "lnsig2u";
            let is_xtreg_sigma = is_xtreg_mle && matches!(raw_eq, "sigma_u" | "sigma_e");
            let suppress_zp = is_cut_aux
                || is_var_aux
                || is_lnalpha_aux
                || is_lndelta_aux
                || is_ln_rs_aux
                || is_lnsig2u_aux
                || is_xtreg_sigma;
            let apply_eform = is_eform
                && raw_eq != "/"
                && !(cmd == "intreg" && raw_eq == "lnsigma")
                && !is_xtreg_sigma;

            let mut stats = std::collections::BTreeMap::new();
            let errors = eret.get_matrix("error");
            let errors = errors.filter(|errors| (errors.rows, errors.cols) == (1, b_mat.cols));
            if crate::estimation::result::EstimationResult::is_unweighted(&cmd, errors, j) {
                // Black-box Stata 19.5: such a group has a standard error of zero and no estimate.
                stats.insert("_r_se".to_string(), 0.0);
            } else if let Some(b) = b_val {
                let d_b = if apply_eform { b.exp() } else { b };
                if d_b.is_finite() {
                    stats.insert("_r_b".to_string(), d_b);
                }
                if let Some(se) = se_val
                    && se > 0.0
                {
                    let d_se = if apply_eform { d_b * se } else { se };
                    if d_se.is_finite() {
                        stats.insert("_r_se".to_string(), d_se);
                    }
                    if !suppress_zp {
                        let z = b / se;
                        stats.insert("_r_z".to_string(), z);
                        stats.insert("_r_z_abs".to_string(), z.abs());
                        let p = match df_r {
                            Some(df) => StudentsT::new(0.0, 1.0, df)
                                .map(|d| 2.0 * d.sf(z.abs()))
                                .unwrap_or(f64::NAN),
                            None => Normal::new(0.0, 1.0)
                                .map(|d| 2.0 * d.sf(z.abs()))
                                .unwrap_or(f64::NAN),
                        };
                        if p.is_finite() {
                            stats.insert("_r_p".to_string(), p);
                        }
                    }
                    if is_var_aux || is_xtreg_sigma {
                        if b > 1e-12 {
                            let lb = b * (-crit * se / b).exp();
                            let ub = b * (crit * se / b).exp();
                            if lb.is_finite() {
                                stats.insert("_r_lb".to_string(), lb);
                            }
                            if ub.is_finite() {
                                stats.insert("_r_ub".to_string(), ub);
                            }
                        }
                    } else if apply_eform {
                        let lb = (b - crit * se).exp();
                        let ub = (b + crit * se).exp();
                        if lb.is_finite() {
                            stats.insert("_r_lb".to_string(), lb);
                        }
                        if ub.is_finite() {
                            stats.insert("_r_ub".to_string(), ub);
                        }
                    } else {
                        stats.insert("_r_lb".to_string(), b - crit * se);
                        stats.insert("_r_ub".to_string(), b + crit * se);
                    }
                    if let Some(df) = df_r
                        && !suppress_zp
                    {
                        stats.insert("_r_df".to_string(), df);
                    }
                }
            }
            let eq_label = etable_var_label(ds, &eq, &eq, novarlabel);
            raw_coefs.push(super::putdocx::EtableCoefEntry {
                eq,
                eq_label,
                raw_name: raw_name.to_string(),
                group_key,
                group_label,
                display_label,
                stats,
            });
        }

        // Helper to push a derived ancillary parameter row (without z/p/stars) under Stata's
        // `_diparm1` / `_diparm2` equation so `showeq` headers and multi-model ordering match.
        let mut push_derived = |eq_name: &str,
                                name: &str,
                                val: f64,
                                se_opt: Option<f64>,
                                lb_opt: Option<f64>,
                                ub_opt: Option<f64>| {
            let mut stats = std::collections::BTreeMap::new();
            if val.is_finite() {
                stats.insert("_r_b".to_string(), val);
            }
            if let Some(s) = se_opt
                && s.is_finite()
            {
                stats.insert("_r_se".to_string(), s);
            }
            if let Some(lb) = lb_opt
                && lb.is_finite()
            {
                stats.insert("_r_lb".to_string(), lb);
            }
            if let Some(ub) = ub_opt
                && ub.is_finite()
            {
                stats.insert("_r_ub".to_string(), ub);
            }
            let eq = eqrecode
                .get(eq_name)
                .cloned()
                .unwrap_or_else(|| eq_name.to_string());
            raw_coefs.push(super::putdocx::EtableCoefEntry {
                eq: eq.clone(),
                eq_label: eq,
                raw_name: name.to_string(),
                group_key: None,
                group_label: None,
                display_label: name.to_string(),
                stats,
            });
        };

        // Rule-based derived ancillary rows across all estimators.
        if let Some(j) = idx_lnalpha
            && let Some(lna) = mat_b(j)
        {
            let a = lna.exp();
            let se_opt = mat_se(j).map(|s| a * s);
            let lb_opt = mat_se(j).map(|s| (lna - crit * s).exp());
            let ub_opt = mat_se(j).map(|s| (lna + crit * s).exp());
            push_derived("_diparm1", "alpha", a, se_opt, lb_opt, ub_opt);
        }
        if let Some(j) = idx_lndelta
            && let Some(lnd) = mat_b(j)
        {
            let d = lnd.exp();
            let se_opt = mat_se(j).map(|s| d * s);
            let lb_opt = mat_se(j).map(|s| (lnd - crit * s).exp());
            let ub_opt = mat_se(j).map(|s| (lnd + crit * s).exp());
            push_derived("_diparm1", "delta", d, se_opt, lb_opt, ub_opt);
        }
        if let Some(j) = idx_ln_r
            && let Some(lnr) = mat_b(j)
        {
            let r_val = lnr.exp();
            let se_r = mat_se(j);
            push_derived(
                "_diparm1",
                "r",
                r_val,
                se_r.map(|s| r_val * s),
                se_r.map(|s| (lnr - crit * s).exp()),
                se_r.map(|s| (lnr + crit * s).exp()),
            );
        }
        if let Some(j) = idx_ln_s
            && let Some(lns) = mat_b(j)
        {
            let s_val = lns.exp();
            let se_s = mat_se(j);
            push_derived(
                "_diparm1",
                "s",
                s_val,
                se_s.map(|s| s_val * s),
                se_s.map(|s| (lns - crit * s).exp()),
                se_s.map(|s| (lns + crit * s).exp()),
            );
        }
        if let Some(j) = idx_lnsig2u
            && let Some(lns) = mat_b(j)
        {
            let se_lns = mat_se(j);
            let sig_u = (0.5 * lns).exp();
            push_derived(
                "_diparm1",
                "sigma_u",
                sig_u,
                se_lns.map(|s| 0.5 * sig_u * s),
                se_lns.map(|s| (0.5 * (lns - crit * s)).exp()),
                se_lns.map(|s| (0.5 * (lns + crit * s)).exp()),
            );
            if matches!(cmd.as_str(), "xtlogit" | "xtprobit" | "xtcloglog") {
                let c_e = match cmd.as_str() {
                    "xtlogit" => std::f64::consts::PI * std::f64::consts::PI / 3.0,
                    "xtcloglog" => std::f64::consts::PI * std::f64::consts::PI / 6.0,
                    _ => 1.0,
                };
                let logistic_rho = |x: f64| -> f64 {
                    let ex = x.exp();
                    if ex.is_infinite() {
                        1.0
                    } else {
                        ex / (ex + c_e)
                    }
                };
                let rho = logistic_rho(lns);
                push_derived(
                    "_diparm1",
                    "rho",
                    rho,
                    se_lns.map(|s| rho * (1.0 - rho) * s),
                    se_lns.map(|s| logistic_rho(lns - crit * s)),
                    se_lns.map(|s| logistic_rho(lns + crit * s)),
                );
            }
        }
        if is_xtreg_mle
            && let (Some(ju), Some(je)) = (idx_sigma_u, idx_sigma_e)
            && let (Some(su), Some(se_e)) = (mat_b(ju), mat_b(je))
        {
            let denom = su * su + se_e * se_e;
            let rho = if denom > 0.0 { (su * su) / denom } else { 0.0 };
            let se_rho = if denom > 0.0 {
                let d_u = 2.0 * su * se_e * se_e / (denom * denom);
                let d_e = -2.0 * su * su * se_e / (denom * denom);
                let vuu = mat_v(ju, ju).unwrap_or(0.0);
                let vee = mat_v(je, je).unwrap_or(0.0);
                let vue = mat_v(ju, je).unwrap_or(0.0);
                let vr = d_u * d_u * vuu + d_e * d_e * vee + 2.0 * d_u * d_e * vue;
                if vr >= 0.0 && vr.is_finite() {
                    Some(vr.sqrt())
                } else {
                    None
                }
            } else {
                Some(0.0)
            };
            let (lb_opt, ub_opt) = if rho > 1e-12
                && rho < 1.0 - 1e-12
                && let Some(sr) = se_rho
                && sr > 0.0
                && let Ok(std_norm) = Normal::new(0.0, 1.0)
            {
                use statrs::distribution::Continuous;
                let pr = std_norm.inverse_cdf(rho);
                let pdf = std_norm.pdf(pr);
                if pdf > 1e-15 {
                    let spr = sr / pdf;
                    (
                        Some(std_norm.cdf(pr - crit * spr)),
                        Some(std_norm.cdf(pr + crit * spr)),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            push_derived("_diparm2", "rho", rho, se_rho, lb_opt, ub_opt);
        }
        if let (Some(jr), Some(js)) = (idx_athrho, idx_lnsigma)
            && let (Some(ar), Some(ls)) = (mat_b(jr), mat_b(js))
        {
            let rho = ar.tanh();
            let se_ar = mat_se(jr);
            let se_rho = se_ar.map(|s| (1.0 - rho * rho) * s);
            let lb_rho = se_ar.map(|s| (ar - crit * s).tanh());
            let ub_rho = se_ar.map(|s| (ar + crit * s).tanh());
            push_derived("_diparm1", "rho", rho, se_rho, lb_rho, ub_rho);

            let sig = ls.exp();
            let se_ls = mat_se(js);
            let se_sig = se_ls.map(|s| sig * s);
            let lb_sig = se_ls.map(|s| (ls - crit * s).exp());
            let ub_sig = se_ls.map(|s| (ls + crit * s).exp());
            push_derived("_diparm1", "sigma", sig, se_sig, lb_sig, ub_sig);

            let lam = rho * sig;
            let d_ar = (1.0 - rho * rho) * sig;
            let d_ls = rho * sig;
            let vrr = mat_v(jr, jr).unwrap_or(0.0);
            let vss = mat_v(js, js).unwrap_or(0.0);
            let vrs = mat_v(jr, js).unwrap_or(0.0);
            let vlam = d_ar * d_ar * vrr + d_ls * d_ls * vss + 2.0 * d_ar * d_ls * vrs;
            let se_lam = if vlam > 0.0 && vlam.is_finite() {
                Some(vlam.sqrt())
            } else {
                None
            };
            let lb_lam = se_lam.map(|s| lam - crit * s);
            let ub_lam = se_lam.map(|s| lam + crit * s);
            push_derived("_diparm1", "lambda", lam, se_lam, lb_lam, ub_lam);
        } else if let Some(jr) = idx_athrho
            && let Some(ar) = mat_b(jr)
        {
            let rho = ar.tanh();
            let se_ar = mat_se(jr);
            let se_rho = se_ar.map(|s| (1.0 - rho * rho) * s);
            let lb_rho = se_ar.map(|s| (ar - crit * s).tanh());
            let ub_rho = se_ar.map(|s| (ar + crit * s).tanh());
            push_derived("_diparm1", "rho", rho, se_rho, lb_rho, ub_rho);
        } else if let Some(js) = idx_lnsigma
            && let Some(ls) = mat_b(js)
        {
            let sig = ls.exp();
            let se_ls = mat_se(js);
            let se_sig = se_ls.map(|s| sig * s);
            let lb_sig = se_ls.map(|s| (ls - crit * s).exp());
            let ub_sig = se_ls.map(|s| (ls + crit * s).exp());
            push_derived("_diparm1", "sigma", sig, se_sig, lb_sig, ub_sig);
        }
        if !iv_athrhos.is_empty() || !iv_lnsigmas.is_empty() {
            for (jr, rname) in &iv_athrhos {
                if let Some(ar) = mat_b(*jr)
                    && let Some((a_s, b_s)) =
                        rname.strip_prefix("athrho").and_then(|s| s.split_once('_'))
                    && let (Ok(ia), Ok(ib)) = (a_s.parse::<usize>(), b_s.parse::<usize>())
                    && let (Some(va), Some(vb)) = (
                        depvar_list.get(ia.saturating_sub(1)),
                        depvar_list.get(ib.saturating_sub(1)),
                    )
                {
                    let rho = ar.tanh();
                    let se_ar = mat_se(*jr);
                    let lbl = format!("corr(e.{va},e.{vb})");
                    push_derived(
                        "_diparm1",
                        &lbl,
                        rho,
                        se_ar.map(|s| (1.0 - rho * rho) * s),
                        se_ar.map(|s| (ar - crit * s).tanh()),
                        se_ar.map(|s| (ar + crit * s).tanh()),
                    );
                }
            }
            for (js, sname) in &iv_lnsigmas {
                if let Some(ls) = mat_b(*js)
                    && let Some(idx_s) = sname.strip_prefix("lnsigma")
                    && let Ok(i_dep) = idx_s.parse::<usize>()
                    && let Some(vd) = depvar_list.get(i_dep.saturating_sub(1))
                {
                    let sig = ls.exp();
                    let se_ls = mat_se(*js);
                    let lbl = format!("sd(e.{vd})");
                    push_derived(
                        "_diparm1",
                        &lbl,
                        sig,
                        se_ls.map(|s| sig * s),
                        se_ls.map(|s| (ls - crit * s).exp()),
                        se_ls.map(|s| (ls + crit * s).exp()),
                    );
                }
            }
        }
        if let Some(jp) = idx_ln_p
            && let Some(lp) = mat_b(jp)
        {
            let p_val = lp.exp();
            let se_lp = mat_se(jp);
            push_derived(
                "_diparm1",
                "p",
                p_val,
                se_lp.map(|s| p_val * s),
                se_lp.map(|s| (lp - crit * s).exp()),
                se_lp.map(|s| (lp + crit * s).exp()),
            );
            let inv_p = (-lp).exp();
            push_derived(
                "_diparm1",
                "1/p",
                inv_p,
                se_lp.map(|s| inv_p * s),
                se_lp.map(|s| (-lp - crit * s).exp()),
                se_lp.map(|s| (-lp + crit * s).exp()),
            );
        }
        if let Some(jg) = idx_lngamma
            && let Some(lg) = mat_b(jg)
        {
            let g_val = lg.exp();
            let se_lg = mat_se(jg);
            push_derived(
                "_diparm1",
                "gamma",
                g_val,
                se_lg.map(|s| g_val * s),
                se_lg.map(|s| (lg - crit * s).exp()),
                se_lg.map(|s| (lg + crit * s).exp()),
            );
        }
    }

    let coefs = if keep_specs.is_empty() {
        raw_coefs
    } else {
        let mut filtered = Vec::new();
        for ks in keep_specs {
            for c in &raw_coefs {
                if etable_keep_matches(ks, &c.eq, &c.raw_name)
                    && !filtered
                        .iter()
                        .any(|existing: &super::putdocx::EtableCoefEntry| {
                            existing.eq == c.eq && existing.raw_name == c.raw_name
                        })
                {
                    filtered.push(c.clone());
                }
            }
        }
        filtered
    };

    let mut mstats = std::collections::BTreeMap::new();
    for sname in eret.scalar_names_in_posting_order() {
        if let Some(StataScalar::Float(v)) = eret.get_scalar(sname)
            && v.is_finite()
        {
            mstats.insert(sname.to_string(), *v);
        }
    }
    if let (Some(&ll), Some(&n)) = (mstats.get("ll"), mstats.get("N"))
        && n > 0.0
    {
        let k_ic = mstats
            .get("rank")
            .copied()
            .or_else(|| mstats.get("k").copied())
            .unwrap_or(non_omitted_count as f64);
        mstats
            .entry("aic".to_string())
            .or_insert(-2.0 * ll + 2.0 * k_ic);
        mstats
            .entry("bic".to_string())
            .or_insert(-2.0 * ll + n.ln() * k_ic);
    }

    let mut mstat_strings = std::collections::BTreeMap::new();
    let mut mstat_missing = std::collections::BTreeSet::new();

    // Populate requested macro mstats (`mstat(depvar)`, `mstat(cmd)`, etc.) and evaluate any
    // expression-based `mstat(name = exp)` against this model's `e()` and `EstimationResult`
    // while unconditionally preserving the session's active estimation state.
    for ms in mstat_specs {
        if let Some(ref expr) = ms.expr {
            let mut model_e = eret.clone();
            let mut model_est = est_opt.cloned();
            std::mem::swap(session.e_returns_mut(), &mut model_e);
            session.swap_active_estimation(&mut model_est);
            let eval_res = crate::runtime::expr::eval_inline_expr(session, expr);
            session.swap_active_estimation(&mut model_est);
            std::mem::swap(session.e_returns_mut(), &mut model_e);
            match eval_res {
                Ok(StataScalar::Float(v)) if v.is_finite() => {
                    mstats.insert(ms.name.clone(), v);
                }
                Ok(StataScalar::String(s)) => {
                    mstat_strings.insert(ms.name.clone(), s);
                }
                Ok(StataScalar::Missing(_)) | Ok(StataScalar::Float(_)) => {
                    mstat_missing.insert(ms.name.clone());
                }
                Err(SessionError::NotImplemented { .. }) => {
                    return Err(SessionError::runtime(
                        133,
                        format!("unknown function in mstat({} = {expr})", ms.name),
                    ));
                }
                Err(e) => return Err(e),
            }
        } else if !mstats.contains_key(&ms.name)
            && let Some(mv) = eret.get_macro(&ms.name)
        {
            mstat_strings.insert(ms.name.clone(), mv.to_string());
        }
    }

    Ok(super::putdocx::EtableModelCol {
        cmdset,
        est_name,
        depvar: depvar_full,
        dvlabel,
        cmd,
        title,
        coefs,
        mstats,
        mstat_strings,
        mstat_missing,
    })
}

fn parse_etable_cstat_opt(raw: &str) -> Result<super::putdocx::EtableCstatSpec, SessionError> {
    let (main, sub_raw) = split_options(raw.trim());
    let main_toks: Vec<&str> = main.split_whitespace().collect();
    if main_toks.is_empty() {
        return Err(SessionError::runtime(198, "cstat() requires a statistic"));
    }
    if main_toks.len() > 1 {
        return Err(SessionError::runtime(
            103,
            format!("too many arguments in cstat({})", main.trim()),
        ));
    }
    let name = main_toks[0].trim_matches('"').to_string();
    if !matches!(
        name.as_str(),
        "_r_b" | "_r_se" | "_r_z" | "_r_z_abs" | "_r_p" | "_r_ci" | "_r_lb" | "_r_ub" | "_r_df"
    ) {
        return Err(SessionError::runtime(198, format!("invalid cstat({name})")));
    }
    let mut nformat = None;
    let mut sformat = None;
    let mut minimum = None;
    let mut maximum = None;
    let mut cidelimiter = None;
    if !sub_raw.trim().is_empty() {
        for sub in parse_options(sub_raw)? {
            let l = sub.name.to_ascii_lowercase();
            if l == "nformat" {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "nformat() requires a format in cstat()")
                })?;
                let fmt = unquote_stata_string(a.trim())?;
                validate_collect_nformat(&fmt)?;
                nformat = Some(fmt);
            } else if l == "sformat" {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "sformat() requires a string in cstat()")
                })?;
                sformat = Some(unquote_stata_string(a.trim())?);
            } else if opt_is(&l, "minimum", 3) {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "minimum() requires a value in cstat()")
                })?;
                minimum = Some(parse_collect_bound_arg(a, "minimum")?);
            } else if opt_is(&l, "maximum", 3) {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "maximum() requires a value in cstat()")
                })?;
                maximum = Some(parse_collect_bound_arg(a, "maximum")?);
            } else if l == "cidelimiter" {
                if let Some(a) = sub.arg.as_deref() {
                    cidelimiter = Some(unquote_stata_string(a.trim())?);
                }
            } else if opt_is(&l, "label", 3) {
                if let Some(a) = sub.arg.as_deref() {
                    let _ = unquote_stata_string(a.trim())?;
                }
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed in cstat()", sub.name),
                ));
            }
        }
    }
    Ok(super::putdocx::EtableCstatSpec {
        name,
        nformat,
        sformat,
        minimum,
        maximum,
        cidelimiter,
    })
}

fn parse_etable_mstat_opt(raw: &str) -> Result<super::putdocx::EtableMstatSpec, SessionError> {
    let (main, sub_raw) = split_options(raw.trim());
    let main_trim = main.trim();
    let (name, expr) = if let Some((lhs, rhs)) = main_trim.split_once('=') {
        let lhs_toks: Vec<&str> = lhs.split_whitespace().collect();
        if lhs_toks.len() != 1 || rhs.trim().is_empty() {
            return Err(SessionError::runtime(
                198,
                format!("invalid mstat({main_trim})"),
            ));
        }
        (
            lhs_toks[0].trim_matches('"').to_string(),
            Some(rhs.trim().to_string()),
        )
    } else {
        let main_toks: Vec<&str> = main_trim.split_whitespace().collect();
        if main_toks.len() != 1 {
            return Err(SessionError::runtime(
                198,
                format!("invalid mstat({main_trim})"),
            ));
        }
        (main_toks[0].trim_matches('"').to_string(), None)
    };
    if name.is_empty() {
        return Err(SessionError::runtime(198, "mstat() requires a statistic"));
    }
    let mut nformat = None;
    let mut sformat = None;
    let mut minimum = None;
    let mut maximum = None;
    let mut label = None;
    if !sub_raw.trim().is_empty() {
        for sub in parse_options(sub_raw)? {
            let l = sub.name.to_ascii_lowercase();
            if l == "nformat" {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "nformat() requires a format in mstat()")
                })?;
                let fmt = unquote_stata_string(a.trim())?;
                validate_collect_nformat(&fmt)?;
                nformat = Some(fmt);
            } else if l == "sformat" {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "sformat() requires a string in mstat()")
                })?;
                sformat = Some(unquote_stata_string(a.trim())?);
            } else if opt_is(&l, "minimum", 3) {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "minimum() requires a value in mstat()")
                })?;
                minimum = Some(parse_collect_bound_arg(a, "minimum")?);
            } else if opt_is(&l, "maximum", 3) {
                let a = sub.arg.as_deref().ok_or_else(|| {
                    SessionError::runtime(198, "maximum() requires a value in mstat()")
                })?;
                maximum = Some(parse_collect_bound_arg(a, "maximum")?);
            } else if opt_is(&l, "label", 3) {
                if let Some(a) = sub.arg.as_deref() {
                    label = Some(unquote_stata_string(a.trim())?);
                }
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed in mstat()", sub.name),
                ));
            }
        }
    }
    Ok(super::putdocx::EtableMstatSpec {
        name,
        expr,
        nformat,
        sformat,
        minimum,
        maximum,
        label,
    })
}

type ParsedEtableStars = (Vec<(f64, String)>, Vec<String>, String, bool);

fn parse_etable_stars_opt(raw: &str) -> Result<ParsedEtableStars, SessionError> {
    let (main, sub_raw) = split_options(raw.trim());
    let toks = split_quoted_tokens(main.trim())?;
    if toks.is_empty() || !toks.len().is_multiple_of(2) {
        return Err(SessionError::runtime(
            198,
            format!("invalid stars({raw}) specification"),
        ));
    }
    let mut levels = Vec::with_capacity(toks.len() / 2);
    for pair in toks.chunks_exact(2) {
        let thr: f64 = pair[0].trim().parse().map_err(|_| {
            SessionError::runtime(198, format!("invalid star threshold '{}'", pair[0]))
        })?;
        if !thr.is_finite() || thr <= 0.0 || thr > 1.0 {
            return Err(SessionError::runtime(
                198,
                format!("invalid star threshold '{}'", pair[0]),
            ));
        }
        let sym = unquote_stata_string(&pair[1])?;
        levels.push((thr, sym));
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut attach: Vec<String> = vec!["_r_b".to_string()];
    let mut delimiter = ",".to_string();
    let mut shownote = true;
    if !sub_raw.trim().is_empty() {
        for sub in parse_options(sub_raw)? {
            let l = sub.name.to_ascii_lowercase();
            if l == "attach" {
                if let Some(a) = sub.arg.as_deref() {
                    let parsed: Vec<String> = split_quoted_tokens(a.trim())?
                        .into_iter()
                        .map(|t| unquote_stata_string(&t).unwrap_or(t))
                        .filter(|t| !t.is_empty())
                        .collect();
                    if !parsed.is_empty() {
                        attach = parsed;
                    }
                }
            } else if l == "delimiter" {
                if let Some(a) = sub.arg.as_deref() {
                    delimiter = unquote_stata_string(a.trim())?;
                }
            } else if l == "shownote" {
                shownote = true;
            } else if l == "noshownote" {
                shownote = false;
            } else if matches!(l.as_str(), "dimension" | "result") {
                // Accept optional formatting suboptions cleanly.
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed in stars()", sub.name),
                ));
            }
        }
    }
    Ok((levels, attach, delimiter, shownote))
}

fn is_official_etable_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "regress"
            | "areg"
            | "anova"
            | "cnsreg"
            | "eivreg"
            | "mvreg"
            | "qreg"
            | "iqreg"
            | "sqreg"
            | "bsqreg"
            | "rreg"
            | "vwls"
            | "prais"
            | "newey"
            | "arima"
            | "arch"
            | "var"
            | "svar"
            | "vec"
            | "sureg"
            | "reg3"
            | "ivregress"
            | "ivprobit"
            | "ivtobit"
            | "ivpoisson"
            | "gmm"
            | "nl"
            | "nlsur"
            | "logit"
            | "logistic"
            | "probit"
            | "cloglog"
            | "scobit"
            | "hetprobit"
            | "ologit"
            | "oprobit"
            | "hetoprobit"
            | "mlogit"
            | "mprobit"
            | "clogit"
            | "rologit"
            | "asclogit"
            | "cmclogit"
            | "blogit"
            | "bprobit"
            | "biprobit"
            | "poisson"
            | "nbreg"
            | "gnbreg"
            | "zip"
            | "zinb"
            | "tpoisson"
            | "tnbreg"
            | "cpoisson"
            | "ztp"
            | "ztnb"
            | "glm"
            | "binreg"
            | "fracreg"
            | "betareg"
            | "tobit"
            | "intreg"
            | "truncreg"
            | "heckman"
            | "heckprobit"
            | "heckoprobit"
            | "heckpoisson"
            | "etregress"
            | "etpoisson"
            | "churdle"
            | "xtreg"
            | "xtregar"
            | "xtivreg"
            | "xthtaylor"
            | "xtgls"
            | "xtpcse"
            | "xtabond"
            | "xtdpd"
            | "xtdpdsys"
            | "xtlogit"
            | "xtprobit"
            | "xtcloglog"
            | "xtologit"
            | "xtoprobit"
            | "xtpoisson"
            | "xtnbreg"
            | "xtgee"
            | "xttobit"
            | "xtintreg"
            | "xtheckman"
            | "mixed"
            | "meglm"
            | "melogit"
            | "meprobit"
            | "mecloglog"
            | "meologit"
            | "meoprobit"
            | "mepoisson"
            | "menbreg"
            | "mestreg"
            | "metobit"
            | "meintreg"
            | "cox"
            | "stcox"
            | "streg"
            | "weibull"
            | "ereg"
            | "gompertz"
            | "lnormal"
            | "llogistic"
            | "ggamma"
            | "stcrreg"
            | "stintreg"
            | "sem"
            | "gsem"
            | "mean"
            | "proportion"
            | "ratio"
            | "total"
            | "margins"
            | "nlcom"
            | "suest"
            | "teffects"
            | "stteffects"
            | "didregress"
            | "xtdidregress"
            | "meta regress"
            | "lasso"
            | "elasticnet"
            | "sqrtlasso"
            | "dsregress"
            | "poregress"
            | "xporegress"
            | "dslogit"
            | "pologit"
            | "xpologit"
            | "dspoisson"
            | "popoisson"
            | "xpopoisson"
            | "poivregress"
            | "xpoivregress"
            | "boxcox"
            | "frontier"
            | "xtfrontier"
            | "slogit"
            | "nlogit"
            | "asmprobit"
            | "asroprobit"
            | "fmm"
            | "eregress"
            | "eintreg"
            | "eprobit"
            | "eoprobit"
            | "xteregress"
            | "xteintreg"
            | "xteprobit"
            | "xteoprobit"
            | "npregress"
    )
}

#[allow(clippy::too_many_lines)]
pub fn exec_etable(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.sync_active_etable_display_meta();
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(
            101,
            format!("varlist not allowed: {}", main.trim()),
        ));
    }

    let mut est_arg: Option<String> = None;
    let mut cname = "ETable".to_string();
    let mut append = false;
    let mut replay = false;
    let mut cstats: Vec<super::putdocx::EtableCstatSpec> = Vec::new();
    let mut cstat_explicit = false;
    let mut mstats: Vec<super::putdocx::EtableMstatSpec> = Vec::new();
    let mut mstat_explicit = false;
    let mut mstat_none = false;
    let mut keep_specs: Vec<String> = Vec::new();
    let mut eqrecode: std::collections::BTreeMap<String, String> =
        std::collections::BTreeMap::new();
    let mut column_mode = "depvar".to_string();
    let mut column_explicit = false;
    let mut showstars = false;
    let mut showstars_explicit = false;
    let mut saw_showstars = false;
    let mut saw_noshowstars = false;
    let mut showstarsnote = false;
    let mut showstarsnote_explicit = false;
    let mut saw_showstarsnote = false;
    let mut noshowstarsnote = false;
    let mut star_levels: Vec<(f64, String)> =
        vec![(0.01, "**".to_string()), (0.05, "*".to_string())];
    let mut star_levels_explicit = false;
    let mut star_attach: Vec<String> = vec!["_r_b".to_string()];
    let mut star_delimiter = ",".to_string();
    let mut showeq = false;
    let mut showeq_explicit = false;
    let mut saw_showeq = false;
    let mut saw_noshoweq = false;
    let mut novarlabel = false;
    let mut saw_varlabel = false;
    let mut nofvlabel = false;
    let mut saw_fvlabel = false;
    let mut title_opt: Option<String> = None;
    let mut notes_vec: Vec<String> = Vec::new();
    let mut export_opt: Option<String> = None;

    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_is(&l, "estimates", 3) {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "estimates() requires a namelist"))?;
            est_arg = Some(a.to_string());
        } else if l == "name" {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "name() requires a collection name"))?;
            let toks = split_quoted_tokens(a)?;
            if toks.len() > 1 {
                return Err(SessionError::runtime(103, format!("invalid name({a})")));
            }
            if toks.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "name() requires a collection name",
                ));
            }
            cname = unquote_stata_string(&toks[0])?;
        } else if l == "append" {
            append = true;
        } else if l == "replay" {
            replay = true;
        } else if l == "cstat" {
            let a = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "cstat() requires a statistic"))?;
            cstat_explicit = true;
            cstats.push(parse_etable_cstat_opt(a)?);
        } else if l == "mstat" {
            let a = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "mstat() requires a statistic"))?;
            mstat_explicit = true;
            let spec = parse_etable_mstat_opt(a)?;
            if spec.name == "_none" {
                mstat_none = true;
            } else {
                mstats.push(spec);
            }
        } else if l == "keep" {
            let a = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "keep() requires a coeflist"))?;
            for tok in split_etable_keep_tokens(a.trim()) {
                let t = unquote_stata_string(&tok).unwrap_or(tok);
                if t != "*" && t.contains('*') {
                    return Err(SessionError::runtime(
                        198,
                        format!("wildcard not allowed in keep({t})"),
                    ));
                }
                keep_specs.extend(expand_etable_keep_token(&t));
            }
        } else if opt_is(&l, "column", 3) {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .to_ascii_lowercase();
            column_explicit = true;
            column_mode = if opt_is(&a, "depvar", 3) {
                "depvar".to_string()
            } else if opt_is(&a, "dvlabel", 2) {
                "dvlabel".to_string()
            } else if opt_is(&a, "index", 3) {
                "index".to_string()
            } else if opt_is(&a, "estimates", 3) {
                "estimates".to_string()
            } else if opt_is(&a, "command", 3) {
                "command".to_string()
            } else if opt_is(&a, "title", 2) {
                "title".to_string()
            } else {
                return Err(SessionError::runtime(198, format!("invalid column({a})")));
            };
        } else if l == "eqrecode" {
            let a = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "eqrecode() requires rules"))?;
            let norm = a.replace('=', " = ");
            let toks: Vec<&str> = norm.split_whitespace().collect();
            let mut idx = 0usize;
            while idx < toks.len() {
                if idx + 2 < toks.len() && toks[idx + 1] == "=" {
                    eqrecode.insert(toks[idx].to_string(), toks[idx + 2].to_string());
                    idx += 3;
                } else {
                    return Err(SessionError::runtime(198, format!("invalid eqrecode({a})")));
                }
            }
        } else if l == "showstars" {
            if saw_noshowstars {
                return Err(SessionError::runtime(
                    198,
                    "options showstars and noshowstars may not be combined",
                ));
            }
            saw_showstars = true;
            showstars = true;
            showstars_explicit = true;
        } else if l == "noshowstars" {
            if saw_showstars {
                return Err(SessionError::runtime(
                    198,
                    "options showstars and noshowstars may not be combined",
                ));
            }
            saw_noshowstars = true;
            showstars = false;
            showstars_explicit = true;
        } else if l == "showstarsnote" {
            if noshowstarsnote {
                return Err(SessionError::runtime(
                    198,
                    "options showstarsnote and noshowstarsnote may not be combined",
                ));
            }
            saw_showstarsnote = true;
            showstarsnote = true;
            showstarsnote_explicit = true;
        } else if l == "noshowstarsnote" {
            if saw_showstarsnote {
                return Err(SessionError::runtime(
                    198,
                    "options showstarsnote and noshowstarsnote may not be combined",
                ));
            }
            noshowstarsnote = true;
            showstarsnote = false;
            showstarsnote_explicit = true;
        } else if l == "stars" {
            let a = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::runtime(198, "stars() requires arguments"))?;
            let (lvls, attach, delim, _snote) = parse_etable_stars_opt(a)?;
            star_levels = lvls;
            star_levels_explicit = true;
            star_attach = attach;
            star_delimiter = delim;
            showstars = true;
            showstars_explicit = true;
            if !noshowstarsnote {
                showstarsnote = true;
                showstarsnote_explicit = true;
            }
        } else if l == "showeq" {
            if saw_noshoweq {
                return Err(SessionError::runtime(
                    198,
                    "options showeq and noshoweq may not be combined",
                ));
            }
            saw_showeq = true;
            showeq = true;
            showeq_explicit = true;
        } else if l == "noshoweq" {
            if saw_showeq {
                return Err(SessionError::runtime(
                    198,
                    "options showeq and noshoweq may not be combined",
                ));
            }
            saw_noshoweq = true;
            showeq = false;
            showeq_explicit = true;
        } else if l == "varlabel" {
            if novarlabel {
                return Err(SessionError::runtime(
                    198,
                    "options varlabel and novarlabel may not be combined",
                ));
            }
            saw_varlabel = true;
        } else if l == "novarlabel" {
            if saw_varlabel {
                return Err(SessionError::runtime(
                    198,
                    "options varlabel and novarlabel may not be combined",
                ));
            }
            novarlabel = true;
        } else if l == "fvlabel" {
            if nofvlabel {
                return Err(SessionError::runtime(
                    198,
                    "options fvlabel and nofvlabel may not be combined",
                ));
            }
            saw_fvlabel = true;
        } else if l == "nofvlabel" {
            if saw_fvlabel {
                return Err(SessionError::runtime(
                    198,
                    "options fvlabel and nofvlabel may not be combined",
                ));
            }
            nofvlabel = true;
        } else if l == "title" {
            if let Some(a) = opt.arg.as_deref() {
                let t = join_etable_text_tokens(a)?;
                title_opt = if t.is_empty() { None } else { Some(t) };
            }
        } else if l == "notes" || l == "note" {
            if let Some(a) = opt.arg.as_deref() {
                let t = join_etable_text_tokens(a)?;
                if !t.is_empty() {
                    notes_vec.push(t);
                }
            }
        } else if l == "export" {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "export() requires a filename"))?;
            export_opt = Some(a.to_string());
        } else {
            return Err(SessionError::option_not_allowed(&opt.raw_name));
        }
    }

    if replay && (est_arg.is_some() || append) {
        return Err(SessionError::runtime(
            198,
            "option replay not allowed with estimates() or append",
        ));
    }

    let do_replay =
        replay || (est_arg.is_none() && !append && session.e_returns().get_matrix("b").is_none());

    if do_replay {
        if let Some(layout) = session
            .data_glue_state()
            .collect_layouts
            .get(&cname)
            .cloned()
            && let Some(ref et) = layout.etable
            && let Ok(grid) = super::putdocx::render_etable_grid(&layout, et)
        {
            for line in format_etable_text_lines(&grid) {
                session.write_output_line(&line);
            }
        }
        if let Some(exp) = export_opt {
            return export_etable_via_collect(session, &cname, &exp);
        }
        return Ok(());
    }

    let existing_et = if append {
        session
            .data_glue_state()
            .collect_layouts
            .get(&cname)
            .and_then(|l| l.etable.clone())
    } else {
        None
    };

    if let Some(ref prev) = existing_et {
        if !cstat_explicit {
            cstats = prev.cstats.clone();
        }
        if !mstat_explicit {
            mstats = prev.mstats.clone();
        }
        if !column_explicit {
            column_mode = prev.column_mode.clone();
        }
        if !showstars_explicit {
            showstars = prev.showstars;
        }
        if !showstarsnote_explicit {
            showstarsnote = prev.showstarsnote;
        }
        if !star_levels_explicit {
            star_levels = prev.star_levels.clone();
            star_attach = prev.star_attach.clone();
            star_delimiter = prev.star_delimiter.clone();
        }
        if !showeq_explicit {
            showeq = prev.showeq;
        }
    }

    if cstats.is_empty() {
        cstats.push(super::putdocx::EtableCstatSpec {
            name: "_r_b".to_string(),
            nformat: None,
            sformat: None,
            minimum: None,
            maximum: None,
            cidelimiter: None,
        });
        cstats.push(super::putdocx::EtableCstatSpec {
            name: "_r_se".to_string(),
            nformat: None,
            sformat: None,
            minimum: None,
            maximum: None,
            cidelimiter: None,
        });
    }
    if !mstat_explicit && existing_et.is_none() {
        mstats.push(super::putdocx::EtableMstatSpec {
            name: "N".to_string(),
            expr: None,
            nformat: None,
            sformat: None,
            minimum: None,
            maximum: None,
            label: None,
        });
    } else if mstat_none {
        mstats.clear();
    }

    let est_sources = if let Some(ref raw_est) = est_arg {
        resolve_etable_estimates(session, raw_est)?
    } else if session.e_returns().get_matrix("b").is_some() {
        vec![(
            ".".to_string(),
            session.e_returns().clone(),
            session.active_estimation().cloned(),
        )]
    } else {
        Vec::new()
    };

    let existing_had_official = existing_et
        .as_ref()
        .is_some_and(|p| p.models.iter().any(|m| is_official_etable_cmd(&m.cmd)));
    let has_explicit_keep =
        !keep_specs.is_empty() || existing_et.as_ref().is_some_and(|p| p.has_explicit_keep);
    let start_cmdset = existing_et.as_ref().map_or(1, |e| e.models.len() + 1);
    let mut models = existing_et.map(|e| e.models).unwrap_or_default();
    for (idx, (ename, eret, est_opt)) in est_sources.into_iter().enumerate() {
        let name = eret.get_macro("cmd2").or(eret.get_macro("cmd"));
        if let Some(name @ ("xttobit" | "xtologit")) = name {
            return Err(SessionError::not_implemented(format!("etable of {name}")));
        }
        models.push(build_etable_model_col(
            session,
            start_cmdset + idx,
            ename,
            &eret,
            est_opt.as_ref(),
            &eqrecode,
            &keep_specs,
            &mstats,
            novarlabel,
            nofvlabel,
        )?);
    }

    let et_layout = super::putdocx::EtableLayout {
        models,
        cstats,
        mstats,
        column_mode,
        showstars,
        showstarsnote,
        star_levels,
        star_attach,
        star_delimiter,
        showeq,
        has_explicit_keep,
    };

    let mut layout = if append {
        session
            .data_glue_state()
            .collect_layouts
            .get(&cname)
            .cloned()
            .unwrap_or_default()
    } else {
        super::putdocx::CollectDocxLayout::default()
    };
    if let Some(t) = title_opt {
        layout.title = Some(t);
    }
    if !notes_vec.is_empty() {
        if !append {
            layout.notes.clear();
        }
        layout.notes.extend(notes_vec);
    }

    // Populate collection dimensions (`etable_depvar`, `cmdset`, `colname`, `coleq`, `result`)
    // so follow-up `collect label levels` and `collect style cell etable_depvar[...]` work on
    // ETable collections while preserving any previously modified labels on `append`.
    let upsert_dim_level =
        |dims: &mut std::collections::BTreeMap<String, super::putdocx::CollectDimInfo>,
         dim: &str,
         key: String,
         lbl: String,
         overwrite: bool| {
            let entry =
                dims.entry(dim.to_string())
                    .or_insert_with(|| super::putdocx::CollectDimInfo {
                        name: dim.to_string(),
                        label: dim.to_string(),
                        levels: Vec::new(),
                        level_override: None,
                        title_override: None,
                    });
            if let Some((_, existing_lbl)) = entry.levels.iter_mut().find(|(k, _)| k == &key) {
                if overwrite {
                    *existing_lbl = lbl;
                }
            } else {
                entry.levels.push((key, lbl));
            }
        };
    let overwrite_depvar = !append || column_explicit;
    let overwrite_mstat_lbl = !append || mstat_explicit;
    for m in &et_layout.models {
        let cs = m.cmdset.to_string();
        let hdr = match et_layout.column_mode.as_str() {
            "index" => cs.clone(),
            "estimates" => {
                if m.est_name == "." {
                    cs.clone()
                } else {
                    m.est_name.clone()
                }
            }
            "command" => m.cmd.clone(),
            "title" => {
                if !m.title.is_empty() {
                    m.title.clone()
                } else {
                    m.cmd.clone()
                }
            }
            "dvlabel" => {
                if !m.dvlabel.is_empty() {
                    m.dvlabel.clone()
                } else if !m.depvar.is_empty() {
                    m.depvar.clone()
                } else {
                    cs.clone()
                }
            }
            _ => {
                if !m.depvar.is_empty() {
                    m.depvar.clone()
                } else {
                    cs.clone()
                }
            }
        };
        upsert_dim_level(
            &mut layout.dims,
            "etable_depvar",
            cs.clone(),
            hdr,
            overwrite_depvar,
        );
        upsert_dim_level(&mut layout.dims, "cmdset", cs.clone(), cs, false);
        for c in &m.coefs {
            upsert_dim_level(
                &mut layout.dims,
                "coleq",
                c.eq.clone(),
                c.eq_label.clone(),
                false,
            );
            upsert_dim_level(
                &mut layout.dims,
                "colname",
                c.raw_name.clone(),
                c.display_label.clone(),
                false,
            );
        }
    }
    let has_official_cmd = et_layout
        .models
        .iter()
        .any(|m| is_official_etable_cmd(&m.cmd));
    let any_xtmixed = et_layout.models.iter().any(|m| m.cmd == "xtmixed");
    let upgraded_to_official = append && !existing_had_official && has_official_cmd;
    for ms in &et_layout.mstats {
        let lbl = ms.label.clone().unwrap_or_else(|| {
            if ms.expr.is_some() {
                ms.name.clone()
            } else if has_official_cmd
                || matches!(ms.name.as_str(), "aic" | "bic")
                || (ms.name == "ll" && any_xtmixed)
            {
                let (def_lbl, _) = super::putdocx::default_etable_mstat_meta(&ms.name);
                if def_lbl.is_empty() {
                    ms.name.clone()
                } else {
                    def_lbl.to_string()
                }
            } else {
                ms.name.clone()
            }
        });
        let upgrade_short = upgraded_to_official
            && layout.dims.get("result").is_some_and(|d| {
                d.levels
                    .iter()
                    .any(|(k, existing)| k == &ms.name && existing == &ms.name)
            });
        upsert_dim_level(
            &mut layout.dims,
            "result",
            ms.name.clone(),
            lbl,
            overwrite_mstat_lbl || upgrade_short,
        );
    }

    let grid_preview = super::putdocx::render_etable_grid(&layout, &et_layout);
    let col_headers: Vec<String> = match &grid_preview {
        Ok(g) => g.header_cols.iter().map(|(h, _)| h.clone()).collect(),
        Err(_) => Vec::new(),
    };
    let col_keys: Vec<String> = (1..=col_headers.len()).map(|i| i.to_string()).collect();
    layout.etable = Some(et_layout);

    session.insert_collected_table(crate::session::CollectedTable {
        name: cname.clone(),
        col_headers,
        col_keys,
        rows: Vec::new(),
        nformat: None,
    });
    session
        .data_glue_state_mut()
        .collect_layouts
        .insert(cname.clone(), layout);

    if let Ok(grid) = grid_preview {
        for line in format_etable_text_lines(&grid) {
            session.write_output_line(&line);
        }
    }

    if let Some(exp) = export_opt {
        return export_etable_via_collect(session, &cname, &exp);
    }
    Ok(())
}

fn export_etable_via_collect(
    session: &mut StataSession,
    cname: &str,
    exp_raw: &str,
) -> Result<(), SessionError> {
    let (file_part, opt_part) = split_options(exp_raw);
    let mut cmd = format!("export {}", file_part.trim());
    if opt_part.trim().is_empty() {
        cmd.push_str(&format!(", name({cname})"));
    } else {
        cmd.push_str(&format!(", {} name({cname})", opt_part.trim()));
    }
    exec_collect(session, &cmd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_pieces_trim_and_notrim() {
        let pieces = |text: &'static str, parse: &[&str], trim, limit| {
            let strings: Vec<String> = parse.iter().map(|p| (*p).to_string()).collect();
            let parse = (!parse.is_empty()).then(|| ParseStrings::new(&strings));
            // The pieces of the row before stay as they are.
            let mut out: Vec<&[u8]> = vec![b"before"];
            split_pieces(text.as_bytes(), parse.as_ref(), trim, limit, &mut out);
            assert_eq!(out.remove(0), b"before");
            let text = |piece: &[u8]| String::from_utf8(piece.to_vec()).expect("text");
            out.into_iter().map(text).collect::<Vec<_>>()
        };
        assert_eq!(pieces("a b  c", &[], true, None), ["a", "b", "c"]);
        assert_eq!(pieces(" x ", &[" "], false, None), ["", "x"]);
        assert_eq!(pieces("", &[" "], true, None), [""; 0]);
        for parse in [&[][..], &[" "]] {
            assert_eq!(pieces("  ", parse, true, None), [""]);
        }
        assert_eq!(pieces(" a , b ", &[","], true, None), ["a ", " b"]);
        assert_eq!(pieces(" a, b,", &[","], false, None), [" a", " b"]);
        for (parse, expected) in [([",", ", "], ["a", "b"]), ([", ", ","], ["a", " b"])] {
            assert_eq!(pieces("a, b", &parse, true, None), expected);
        }
        assert_eq!(
            pieces("a b  c", &[",", " "], true, None),
            ["a", "b", "", "c"]
        );
        assert_eq!(pieces("a b  c", &["  "], true, None), ["a b", "c"]);
        assert_eq!(pieces("1 2 3 4", &[], true, Some(2)), ["1", "2"]);
        assert_eq!(pieces("1,2,3", &[","], true, Some(2)), ["1", "2"]);
        assert_eq!(pieces("aab", &["ab"], true, None), ["a"]);
    }

    /// Stata looks for the bytes of a parse string, also inside a letter of two bytes.
    #[test]
    fn split_finds_half_a_letter() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "set obs 2\ngen s = \"a\" + char(195) + char(169) + \"b\" in 1\n\
                 replace s = \"a\" + char(195) + \"b\" in 2\n\
                 local half = char(195)\nsplit s, parse(`\"`half'\"') generate(p)",
            )
            .expect("split");
        let cell = |name: &str, row| {
            let data = session.dataset().variable(name).expect(name).data();
            data.str_bytes_at(row).expect("text").to_vec()
        };
        assert_eq!([cell("p1", 0), cell("p1", 1)], [b"a", b"a"]);
        assert_eq!(cell("p2", 0), [169, b'b']);
        assert_eq!(cell("p2", 1), b"b");
    }

    #[test]
    fn byte_sizes() {
        assert_eq!(parse_byte_size("64m"), Some(67_108_864.0));
        assert_eq!(parse_byte_size("2g"), Some(2_147_483_648.0));
        assert_eq!(parse_byte_size("3q"), None);
    }

    #[test]
    fn a_selected_percentile_is_the_one_of_the_sorted_values() {
        let mut state = 7_u64;
        for n in 1..60 {
            for ties in [1, 3, 1000] {
                let mut values: Vec<f64> = (0..n)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        ((state >> 40) % ties) as f64 / 7.0
                    })
                    .collect();
                let mut sorted = values.clone();
                sorted.sort_by(f64::total_cmp);
                // One buffer serves all percentiles of a cell.
                for p in [50.0, 25.0, 99.0, 1.0, 75.0, 0.0, 100.0, 33.0] {
                    let expected = crate::commands::data_glue::detail_percentile(&sorted, p);
                    assert_eq!(select_percentile(&mut values, p), expected, "p{p} of {n}");
                }
            }
        }
    }

    /// Every cell against its definition. The sums depend on the order of the additions: the
    /// groups in order, and the rows in order within each group.
    #[test]
    fn table_cells_add_up_their_own_rows() {
        for weight in ["", "[aw = w]"] {
            let mut session = StataSession::new(".");
            session
                .run_script(&format!(
                    "set obs 300
gen g = mod(_n * 7, 5)
replace g = . if mod(_n, 11) == 0
gen str1 h = string(mod(floor(_n / 2), 3))
gen double y = cond(mod(_n, 3) == 0, 1e16, cond(mod(_n, 3) == 1, _n / 10, -1e16))
replace y = . if mod(_n, 13) == 0
gen double z = -_n
gen double w = 1 + mod(_n, 6) / 10
quietly table (g) (h) {weight}, statistic(mean y) statistic(sum z) statistic(count y) ///
    statistic(q1 y) statistic(percent, across(h))
"
                ))
                .unwrap();
            let number = |name: &str, row: usize| {
                let data = session.dataset().variable(name).unwrap().data();
                match data.get(row).unwrap() {
                    StataValue::Str(text) => text.parse().ok(),
                    value => value.as_num().unwrap().finite(),
                }
            };
            let group = |g: f64, h: f64| {
                (0..300).filter(move |&r| number("g", r) == Some(g) && number("h", r) == Some(h))
            };
            let weight_of = |r: &usize| {
                if weight.is_empty() {
                    1.0
                } else {
                    number("w", *r).unwrap()
                }
            };
            let expected = |rows: &[usize], base: &[usize]| -> [Option<f64>; 5] {
                let used = rows.iter().filter(|r| number("y", **r).is_some());
                let sum_w: f64 = used.clone().map(weight_of).sum();
                let sum: f64 = used
                    .clone()
                    .map(|r| number("y", *r).unwrap() * weight_of(r))
                    .sum();
                let cell_w: f64 = rows.iter().map(weight_of).sum();
                let scale = if weight.is_empty() {
                    1.0
                } else {
                    rows.len() as f64 / cell_w
                };
                let mut values: Vec<f64> = used.map(|r| number("y", *r).unwrap()).collect();
                let count = values.len() as f64;
                let q1 = weight
                    .is_empty()
                    .then(|| select_percentile(&mut values, 25.0));
                let z = rows
                    .iter()
                    .map(|r| (weight_of(r) * scale) * number("z", *r).unwrap());
                // The weights of the denominator are added per group.
                let share = 100.0 * cell_w
                    / base
                        .chunk_by(|a, b| {
                            (number("g", *a), number("h", *a)) == (number("g", *b), number("h", *b))
                        })
                        .map(|part| part.iter().map(weight_of).sum::<f64>())
                        .fold(0.0, |a, b| a + b);
                [
                    Some(sum / sum_w),
                    Some(z.sum()),
                    Some(count),
                    q1,
                    Some(share),
                ]
            };
            let rows_of = |g: Option<f64>, h: Option<f64>| -> Vec<usize> {
                let groups = (0..5).flat_map(|a| (0..3).map(move |b| (f64::from(a), f64::from(b))));
                groups
                    .filter(|(a, b)| g.is_none_or(|g| g == *a) && h.is_none_or(|h| h == *b))
                    .flat_map(|(a, b)| group(a, b))
                    .collect()
            };
            let layout = &session.data_glue_state().collect_layouts["Table"];
            let table = session.collected_table().unwrap();
            assert_eq!(table.rows.len(), 16);
            let mut printed = table.rows.iter();
            let level = |value: Option<f64>| value.map_or(".m".to_string(), |v| v.to_string());
            let mut n_cells = 0;
            for g in (0..5).map(|g| Some(f64::from(g))).chain([None]) {
                for h in (0..3).map(|h| Some(f64::from(h))).chain([None]) {
                    let want = expected(&rows_of(g, h), &rows_of(g, None));
                    for (stat, want) in ["mean", "total", "count", "q1", "percent"].iter().zip(want)
                    {
                        // A blank table entry has no tag for its variable: `var` is not a dimension
                        // unless there are several variables.
                        let mut tags = vec![
                            ("g".to_string(), level(g)),
                            ("h".to_string(), level(h)),
                            ("result".to_string(), (*stat).to_string()),
                        ];
                        if *stat != "percent" {
                            let var = if *stat == "total" { "z" } else { "y" };
                            tags.push(("var".to_string(), var.to_string()));
                        }
                        let have = layout.cells.get(&tags).copied();
                        assert!(have.is_some(), "{tags:?} {weight}");
                        if want.is_some() {
                            assert_eq!(have, want, "{tags:?} {weight}");
                        }
                        n_cells += 1;
                    }
                    if g.is_some() && h.is_some() {
                        let (_, values) = printed.next().unwrap();
                        for (have, want) in values.iter().zip(want) {
                            assert!(want.is_none() || *have == want, "{g:?} {h:?} {weight}");
                        }
                    }
                }
            }
            assert_eq!(layout.cells.len(), n_cells);
            // The printed total adds the rows in the order of the data.
            let all: Vec<usize> = (0..300).filter(|&r| number("g", r).is_some()).collect();
            let want = expected(&all, &all);
            let (label, have) = printed.next().unwrap();
            assert_eq!(
                (label.as_str(), have[0], have[1]),
                ("Total", want[0], want[1])
            );
            assert_eq!(have[4], Some(100.0));
        }
    }

    #[test]
    fn a_table_with_totals_may_have_no_rows() {
        let mut session = StataSession::new(".");
        session
            .run_script(
                "set obs 5
gen h = _n
gen m = 1
table (h) (m) if _n > 5, statistic(frequency) totals(h)",
            )
            .unwrap();
        let layout = &session.data_glue_state().collect_layouts["Table"];
        assert!(layout.cells.is_empty());
    }
}
