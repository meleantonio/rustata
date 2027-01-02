//! Mata execution inside a Stata session.
//!
//! - `mata` / `mata:` blocks (an opener alone on its line through a line holding only `end`)
//!   in do-files, programs, and `.mata` files run with `do` / `run`. The opener may carry
//!   `capture` / `quietly` / `noisily` prefixes, which apply to the whole block. The source
//!   cursor collects each block as one statement. Like interactive Mata, the block is fed to
//!   the VM one complete statement at a time: a line is macro-expanded only when it is read,
//!   after every earlier statement of the block has run (so `st_local()` in one statement is
//!   seen by `` `macro' `` references on later lines). `mata:` stops at the first error and
//!   reports it as the statement's `_rc`; `mata` (no colon) reports each error and carries on
//!   with the next Mata statement.
//! - One-line `mata: stmt` / `mata stmt` statements: the rest of the line is a Mata
//!   statement (a Mata command such as `mata describe` is written `mata: mata describe`).
//! - Top-level `mata` blocks of an autoloaded `.ado` file run once at load time
//!   ([`run_ado_mata`]); their functions are private to the file and tagged with its SHA-256,
//!   so every call records a [`crate::session::TraceKind::MataFn`] trace entry. A `.mata` (or
//!   do-) file run with `do` / `run` from inside an `.ado` program is not code of that file:
//!   its functions are global and tagged with its own SHA-256.
//!
//! The session owns the persistent [`MataVm`]. While Mata code runs the VM is moved out of
//! the session (which serves as the Mata host); a re-entrant `stata()` call swaps it back in
//! for the duration of the command, so a nested `mata` statement sees the same state.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustata_mata::MataError;
use rustata_mata::ast::{Item, ItemKind};
use rustata_mata::vm::{MataVm, RunOptions};

use crate::runtime::ado_loader::safe_open::WalkedDir;
use crate::runtime::ado_loader::{
    clean_room_dir_check, clean_room_source_check, open_ado_search_dirs,
};
use crate::runtime::macros::expand_line;
use crate::runtime::{ExecCtx, Flow, peel_prefixes, with_prefixes};
use crate::session::{PathAccess, SessionError, StataSession};
use crate::stata_parser::PrefixKind;

/// Strip single-line Stata/Mata comments (`/* ... */` and whitespace-preceded `// ...`),
/// respecting `"..."` and nested `` `"..."' `` quotes.
fn strip_single_line_comments(line: &str) -> String {
    scan_line(line, &mut 0).0
}

/// Strip a leading Mata command keyword (`mata` or its 1-letter abbreviation `m`, exact lowercase)
/// when followed by end-of-string, `:`, `{`, or whitespace. Note that `ma` (`macro`) and `mat`
/// (`matrix`) are NOT Mata openers in Stata.
fn strip_mata_keyword(s: &str) -> Option<&str> {
    if let Some(rest) = s.strip_prefix("mata")
        && (rest.is_empty()
            || rest.starts_with(':')
            || rest.starts_with('{')
            || rest.starts_with(char::is_whitespace))
    {
        return Some(rest);
    }
    if let Some(rest) = s.strip_prefix('m')
        && (rest.is_empty()
            || rest.starts_with(':')
            || rest.starts_with('{')
            || rest.starts_with(char::is_whitespace))
    {
        return Some(rest);
    }
    None
}

/// `Some(colon)` when `line` opens a Mata block: `mata` / `mata:` or its 1-letter Stata
/// abbreviation `m` / `m:` alone on its line (a trailing `//` or single-line `/* ... */`
/// comment allowed). Note: `ma` (`macro`) and `mat` (`matrix`) are NOT Mata openers in Stata.
#[must_use]
pub(crate) fn block_opener(line: &str) -> Option<bool> {
    let cleaned = strip_single_line_comments(line);
    let rest = strip_mata_keyword(cleaned.trim())?;
    match rest.trim() {
        "" => Some(false),
        ":" => Some(true),
        _ => None,
    }
}

/// `Some((prefixes, colon))` when `line` opens a Mata block, possibly behind `capture` /
/// `quietly` / `noisily` / `version N:` prefixes (`capture mata:`, `qui mata`, `version 11: mata:`,
/// `mata: /* c */`).
#[must_use]
pub(crate) fn prefixed_block_opener(line: &str) -> Option<(Vec<PrefixKind>, bool)> {
    let cleaned = strip_single_line_comments(line);
    let (prefixes, _, rest) = peel_ado_prefixes(cleaned.trim());
    block_opener(rest).map(|colon| (prefixes, colon))
}

/// `Some((prefixes, depth))` when `line` opens a brace-delimited one-shot Mata statement
/// (`mata{` / `mata {` / `m{` / `m {` or `mata <header> {` / `m <header> {`, without a colon,
/// possibly behind prefixes / `version N:`) whose braces stay open at the end of the line: Stata
/// runs the compound statement or definition and returns to Stata after its closing `}` (no `end`).
#[must_use]
pub(crate) fn prefixed_brace_opener(line: &str) -> Option<(Vec<PrefixKind>, usize)> {
    let cleaned = strip_single_line_comments(line);
    let (prefixes, _, rest) = peel_ado_prefixes(cleaned.trim());
    let after_mata = strip_mata_keyword(rest)?;
    // Black-box Stata 19.5: `mata { ... }`, `m { ... }`, `mata{ ... }`, `m{ ... }`, and
    // `mata <header> { ... }` / `m <header> { ... }` work; `mata: <header> {` / `m: <header> {`
    // is r(3000) and must not be collected as a multi-line brace block.
    if !after_mata.starts_with('{') && !after_mata.starts_with(char::is_whitespace) {
        return None;
    }
    let after = after_mata.trim_start();
    if after.is_empty() || after.starts_with(':') {
        return None;
    }
    let mut in_comment = false;
    let depth = mata_brace_delta(after, &mut in_comment);
    usize::try_from(depth)
        .ok()
        .filter(|d| *d > 0)
        .map(|d| (prefixes, d))
}

/// Scan one line of Mata code for braces, skipping `"..."` / nested `` `"..."' `` string literals
/// and `//` / `/* */` comments (`in_comment` carries an open block comment across lines). Updates
/// `depth` and returns the byte offset of the `}` that brings it to zero, if any.
fn brace_scan(line: &str, in_comment: &mut bool, depth: &mut i64) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    let mut compound_depth = 0u32;
    while i < bytes.len() {
        if *in_comment {
            if bytes[i..].starts_with(b"*/") {
                *in_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !in_string && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        let b = bytes[i];
        if in_string {
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"//") {
            break;
        }
        if bytes[i..].starts_with(b"/*") {
            *in_comment = true;
            i += 2;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => *depth += 1,
            b'}' => {
                *depth -= 1;
                if *depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Net `{` minus `}` of one line of Mata code (strings and comments skipped).
#[must_use]
pub(crate) fn mata_brace_delta(line: &str, in_comment: &mut bool) -> i64 {
    let start = i64::MAX / 2;
    let mut depth = start;
    brace_scan(line, in_comment, &mut depth);
    depth - start
}

/// The Mata code between the outer braces of a brace-delimited one-shot statement collected
/// from `text` (opener line through the line holding the matching `}`).
fn brace_block_body(text: &str) -> String {
    let Some(open) = text.find('{') else {
        return String::new();
    };
    let mut depth = 1i64;
    let mut in_comment = false;
    let mut out = String::new();
    for (idx, line) in text[open + 1..].split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if let Some(cut) = brace_scan(line, &mut in_comment, &mut depth) {
            out.push_str(&line[..cut]);
            break;
        }
        out.push_str(line);
    }
    out
}

/// Extract the Mata source from a collected brace-delimited one-shot statement (`mata { ... }` /
/// `m { ... }` strips the outer braces; `mata <header> { ... }` / `m <header> { ... }` preserves
/// `<header> { ... }` verbatim).
fn brace_block_mata_source(text: &str) -> String {
    let first_line = text.lines().next().unwrap_or("");
    let cleaned_first = strip_single_line_comments(first_line);
    let (_, _, after_prefixes) = peel_ado_prefixes(cleaned_first.trim());
    let after_mata = strip_mata_keyword(after_prefixes)
        .unwrap_or("")
        .trim_start();
    if after_mata.starts_with('{') {
        brace_block_body(text)
    } else {
        let mut rest = String::from(after_mata);
        if let Some(nl) = text.find('\n') {
            rest.push_str(&text[nl..]);
        }
        rest
    }
}

/// A line that closes a Mata block (black-box verified against StataNow/SE 19.5): after
/// stripping single-line `/* ... */` and `//` comments and trimming leading whitespace, the line
/// starts with exact lowercase `end` followed by either end-of-line or an ASCII delimiter that
/// cannot continue an identifier or member access (i.e. anything other than ASCII alphanumeric,
/// `_`, `.`, or non-ASCII bytes). Thus `end`, `end;`, `end * comment`, `end ---`, `end mata`,
/// and `end:` all close the block while `end0`, `endx`, `end_v`, `end.x`, and `END` do not.
#[must_use]
pub(crate) fn is_block_end(line: &str) -> bool {
    let cleaned = strip_single_line_comments(line);
    let trimmed = cleaned.trim();
    let Some(rest) = trimmed.strip_prefix("end") else {
        return false;
    };
    match rest.chars().next() {
        None => true,
        Some(ch) => !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || !ch.is_ascii()),
    }
}

/// Strip comments from one physical Mata line while advancing multi-line `/* ... */` nesting
/// `comment_depth` (exposed to `source.rs` so Mata block collection does not break on `end`
/// inside a multi-line comment and handles `*/ end` / `end /* ...` identically to Stata 19.5).
pub(crate) fn scan_mata_comment_line(line: &str, comment_depth: &mut u32) -> String {
    scan_line(line, comment_depth).0
}

/// Return the slice of `line` before any unquoted `//` comment (which in Stata must appear at
/// line start or immediately after ASCII whitespace, outside `"..."` and nested `` `"..."' ``).
fn strip_trailing_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_quotes = false;
    let mut compound_depth = 0u32;
    while i < bytes.len() {
        if !in_quotes && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes
            && bytes[i..].starts_with(b"//")
            && (i == 0 || bytes[i - 1].is_ascii_whitespace())
        {
            return &line[..i];
        }
        i += 1;
    }
    line
}

/// `true` when a (multi-line) statement collected by the source cursor is a Mata block.
#[must_use]
pub(crate) fn is_block_statement(text: &str) -> bool {
    text.contains('\n')
        && text.lines().next().is_some_and(|l| {
            prefixed_block_opener(l).is_some() || prefixed_brace_opener(l).is_some()
        })
}

/// The Mata part of a one-line `mata` / `m` statement (`mata: stmt`, `mata stmt`, `m: stmt`,
/// `m stmt`, or single-line `mata{ ... }` / `m{ ... }` which flows into Mata for `r(3000)`), or
/// `None` when `body` is not a `mata` command. The flag is the colon form.
#[must_use]
pub(crate) fn one_liner(body: &str) -> Option<(bool, &str)> {
    let rest = strip_mata_keyword(body.trim_start())?;
    if let Some(stmt) = rest.trim_start().strip_prefix(':') {
        return Some((true, stmt));
    }
    if rest.is_empty() || rest.starts_with(char::is_whitespace) || rest.starts_with('{') {
        return Some((false, rest));
    }
    None
}

/// Temporarily apply a `version N:` prefix around `f`, restoring both `version` and `user_version`
/// unconditionally on return or error.
fn with_ado_version<T>(
    session: &mut StataSession,
    version_override: Option<f64>,
    f: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    let Some(ver) = version_override else {
        return f(session);
    };
    let saved_version = session.version().to_string();
    let saved_user_version = session.user_version().to_string();
    session.set_version(ver.to_string());
    let res = f(session);
    session.set_version(saved_version);
    session.set_user_version(saved_user_version);
    res
}

/// Run a Mata block statement (`text` holds the opener, the body lines, and the `end` line, or a
/// `mata { ... }` / `mata <header> { ... }` brace block). Prefixes and `version N:` on the opener
/// apply to the whole block (`capture mata:` turns the block's error into `_rc`).
pub(crate) fn exec_block(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    text: &str,
) -> Result<Flow, SessionError> {
    let first_line = text.lines().next().unwrap_or("");
    let cleaned_first = strip_single_line_comments(first_line);
    let (ado_prefixes, version_override, _) = peel_ado_prefixes(cleaned_first.trim());
    if prefixed_brace_opener(first_line).is_some() {
        let body_owned = brace_block_mata_source(text);
        let body: Vec<&str> = body_owned.lines().collect();
        return with_ado_version(session, version_override, |session| {
            with_prefixes(session, &ado_prefixes, |session| {
                let opts = run_options(session, ctx, true);
                run_block_lines(session, &body, &opts)?;
                Ok(Flow::Normal)
            })
        });
    }
    let mut lines = text.lines();
    let (prefixes, colon) = lines
        .next()
        .and_then(prefixed_block_opener)
        .unwrap_or_default();
    let mut body: Vec<&str> = lines.collect();
    let mut closing_comment_pad: Option<String> = None;
    if let Some((last, prefix)) = body.split_last() {
        let mut depth = 0u32;
        for line in prefix {
            let _ = scan_line(line, &mut depth);
        }
        let depth_before_last = depth;
        let (last_code, _) = scan_line(last, &mut depth);
        if is_block_end(&last_code) {
            body.pop();
            if depth_before_last > 0 {
                closing_comment_pad = Some("*/".repeat(depth_before_last as usize));
            }
        }
    }
    if let Some(pad) = closing_comment_pad.as_deref() {
        body.push(pad);
    }
    with_ado_version(session, version_override, |session| {
        with_prefixes(session, &prefixes, |session| {
            let opts = run_options(session, ctx, colon);
            run_block_lines(session, &body, &opts)?;
            Ok(Flow::Normal)
        })
    })
}

/// Feed the body lines of a `mata` block to the VM one complete statement at a time, the way
/// interactive Mata reads them (black-box verified against Stata 19.5):
///
/// - physical lines ending in a `///` continuation are first joined into one line, as the
///   do-file reader does (the marker and the rest of its line are dropped);
/// - each line is macro-expanded only when it is read (after every earlier statement of the
///   block has run) and joins the pending input until that input is no longer an unfinished
///   statement or definition, so a line ending in a binary operator continues;
/// - a following `else` line also joins it, even across blank and comment-only lines;
/// - a top-level `do` statement ends with the line that closes its body: `while` must follow
///   on that same line, otherwise the statement is `r(3000)`.
fn run_block_lines(
    session: &mut StataSession,
    lines: &[&str],
    opts: &RunOptions,
) -> Result<(), SessionError> {
    let lines = join_continuations(lines);
    let mut pending = String::new();
    let mut depth = BracketDepth::default();
    for (idx, line) in lines.iter().enumerate() {
        let expanded = expand_line(session, line)?;
        depth.scan(&expanded);
        pending.push_str(&expanded);
        pending.push('\n');
        if depth.open()
            || (rustata_mata::parser::is_incomplete(&pending) && !is_closed_do_body(&pending))
        {
            continue;
        }
        if next_code_line(&lines[idx + 1..]).is_some_and(|next| starts_with_else(&next)) {
            continue;
        }
        let src = std::mem::take(&mut pending);
        depth = BracketDepth::default();
        if !run_statement(session, &src, opts)? {
            return Ok(());
        }
    }
    if !pending.trim().is_empty() {
        run_statement(session, &pending, opts)?;
    }
    Ok(())
}

/// Join physical lines that end in a `///` continuation into logical lines.
fn join_continuations<'a>(lines: &[&'a str]) -> Vec<Cow<'a, str>> {
    let mut out = Vec::with_capacity(lines.len());
    let mut joined: Option<String> = None;
    let mut comment_depth = 0u32;
    for &line in lines {
        match continuation_head(line, &mut comment_depth) {
            Some(head) => {
                let text = joined.get_or_insert_with(String::new);
                text.push_str(head);
                text.push(' ');
            }
            None => out.push(match joined.take() {
                Some(mut text) => {
                    text.push_str(line);
                    Cow::Owned(text)
                }
                None => Cow::Borrowed(line),
            }),
        }
    }
    out.extend(joined.map(Cow::Owned));
    out
}

/// One physical line of a Mata block split at its comments: the code (strings kept, block
/// comments and a trailing `//` comment removed) and the byte offset of a `///` continuation
/// marker, if the line continues. `comment_depth` is the nesting depth of the `/* */` comments
/// open at the start of the line and is updated to the depth at its end (Mata's block comments
/// nest).
///
/// `//` and `///` count only in code: at the line start or after a blank, outside `"..."` and
/// (nesting) `` `"..."' `` strings, and outside block comments, so `/* off /// note */` before
/// an `else` is a comment like any other, and quotes inside a block comment are not strings
/// (black-box verified against Stata 19.5).
fn scan_line(line: &str, comment_depth: &mut u32) -> (String, Option<usize>) {
    let bytes = line.as_bytes();
    let at = |i: usize, pat: &[u8]| bytes[i..].starts_with(pat);
    let mut code = String::with_capacity(line.len());
    // Start of the current run of code (only meaningful outside comments).
    let mut run = 0;
    let mut i = 0;
    while i < bytes.len() {
        if *comment_depth > 0 {
            if at(i, b"/*") {
                *comment_depth += 1;
                i += 2;
            } else if at(i, b"*/") {
                *comment_depth -= 1;
                i += 2;
                run = i;
            } else {
                i += 1;
            }
            continue;
        }
        if at(i, b"`\"") {
            // A compound string: nested `` `"..."' `` pairs inside it do not close it.
            let mut depth = 1u32;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if at(i, b"`\"") {
                    depth += 1;
                    i += 2;
                } else if at(i, b"\"'") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
                i += 1;
            }
            b'/' if at(i, b"/*") => {
                code.push_str(&line[run..i]);
                *comment_depth = 1;
                i += 2;
            }
            b'/' if at(i, b"//") && (i == 0 || bytes[i - 1].is_ascii_whitespace()) => {
                code.push_str(&line[run..i]);
                return (code, at(i, b"///").then_some(i));
            }
            _ => i += 1,
        }
    }
    if *comment_depth == 0 {
        code.push_str(&line[run.min(line.len())..]);
    }
    (code, None)
}

/// The text before a `///` continuation marker on `line` (see [`scan_line`]), or `None` when
/// the line does not continue.
fn continuation_head<'a>(line: &'a str, comment_depth: &mut u32) -> Option<&'a str> {
    scan_line(line, comment_depth).1.map(|at| &line[..at])
}

/// The first line of `rest` holding code (blank lines and `//` / `/* */` comments skipped),
/// with its comments removed.
fn next_code_line(rest: &[Cow<'_, str>]) -> Option<String> {
    let mut comment_depth = 0u32;
    rest.iter().find_map(|line| {
        let (code, _) = scan_line(line, &mut comment_depth);
        let code = code.trim();
        (!code.is_empty()).then(|| code.to_string())
    })
}

/// `true` when `pending` is a `do` statement whose body is complete but no `while` follows on
/// its last line: Stata's reader ends the statement there (and the compile fails).
fn is_closed_do_body(pending: &str) -> bool {
    let lines: Vec<Cow<'_, str>> = pending.lines().map(Cow::Borrowed).collect();
    let starts_with_do = next_code_line(&lines).is_some_and(|code| {
        code.strip_prefix("do").is_some_and(|rest| {
            !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_' || !c.is_ascii())
        })
    });
    starts_with_do && !rustata_mata::parser::is_incomplete(format!("{pending} while (0)\n"))
}

/// Run one complete Mata statement of a block. `Ok(false)` when it ended Mata (`exit`), so the
/// rest of the block is skipped.
fn run_statement(
    session: &mut StataSession,
    src: &str,
    opts: &RunOptions,
) -> Result<bool, SessionError> {
    match run_vm(session, src, opts) {
        Ok(()) => Ok(true),
        Err(MataError::Exit(0)) => Ok(false),
        Err(err) => Err(map_error(session, err)),
    }
}

/// `true` when `line` starts with the `else` keyword.
fn starts_with_else(line: &str) -> bool {
    line.trim_start().strip_prefix("else").is_some_and(|rest| {
        !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_' || !c.is_ascii())
    })
}

/// Running count of open `(` / `[` / `{` across the lines of a pending Mata statement, outside
/// strings and comments. While any is open the statement cannot be complete, so the full parse
/// check is skipped and long function bodies stay linear to feed.
#[derive(Debug, Default)]
struct BracketDepth {
    depth: i64,
    in_block_comment: bool,
}

impl BracketDepth {
    const fn open(&self) -> bool {
        self.depth > 0 && !self.in_block_comment
    }

    fn scan(&mut self, line: &str) {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if self.in_block_comment {
                if bytes[i..].starts_with(b"*/") {
                    self.in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            match bytes[i] {
                b'/' if bytes.get(i + 1) == Some(&b'/') => return,
                b'/' if bytes.get(i + 1) == Some(&b'*') => {
                    self.in_block_comment = true;
                    i += 2;
                    continue;
                }
                b'"' => {
                    // A string literal ends on its line (`"..."` or compound `` `"..."' ``).
                    let compound = i > 0 && bytes[i - 1] == b'`';
                    i += 1;
                    while i < bytes.len() {
                        if compound {
                            if bytes[i..].starts_with(b"\"'") {
                                i += 1;
                                break;
                            }
                        } else if bytes[i] == b'"' {
                            break;
                        }
                        i += 1;
                    }
                }
                b'(' | b'[' | b'{' => self.depth += 1,
                b')' | b']' | b'}' => self.depth -= 1,
                _ => {}
            }
            i += 1;
        }
    }
}

/// Run a one-line `mata` statement (`body` starts with `mata`). Both forms stop at the first
/// error.
pub(crate) fn exec_line(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    body: &str,
) -> Result<(), SessionError> {
    let Some((_, stmt)) = one_liner(body) else {
        return Err(SessionError::syntax(format!(
            "not a mata statement: {body}"
        )));
    };
    if stmt.trim().is_empty() {
        return Ok(());
    }
    let opts = run_options(session, ctx, true);
    match run_vm(session, stmt, &opts) {
        Ok(()) | Err(MataError::Exit(0)) => Ok(()),
        Err(err) => Err(map_error(session, err)),
    }
}

/// Execute the top-level statements, `mata` blocks, and `include` directives of an autoloaded
/// `.ado` file (outside its own `program ... end` definitions, which `ado_loader` already
/// registered):
/// - Runs quietly in the `.ado` file's own local macro frame, `.ado`-private Mata scope (`file_key`,
///   `sha256`), and saved/restored `version`, `user_version`, `matastrict`, and `else_skip` state
///   (restored unconditionally even on error).
/// - Uses `SourceCursor` directly (handling `#delimit ;`, `if`/`else`/`capture`/`quietly`/`foreach`/
///   `forvalues`/`while` brace blocks, `mata:` inside braces, `global`/`local`/`findfile`, `exit`,
///   and `include <file>[, ado[path]]` everywhere).
/// - Any `program define` inside an `include`d file (or conditional block) is registered privately
///   under `ado_private[file_key]` rather than leaking into global session programs.
pub(crate) fn run_ado_mata(
    session: &mut StataSession,
    text: &str,
    source_name: &str,
    file_key: &str,
    _sha256: &str,
) -> Result<(), SessionError> {
    let main_name = session
        .programs()
        .keys()
        .find(|name| {
            session
                .ado_provenance(name)
                .is_some_and(|p| p.file_key() == file_key)
        })
        .cloned();
    let mut private_helpers: BTreeMap<String, crate::session::UserProgram> = BTreeMap::new();
    let mut root_program_spans: Vec<crate::runtime::ado_loader::AdoProgramSpan> = Vec::new();
    if let Ok((progs, spans)) =
        crate::runtime::ado_loader::parse_ado_programs_with_spans(source_name, text)
    {
        root_program_spans = spans;
        let main_lower = main_name.as_deref().map(str::to_ascii_lowercase);
        for prog in progs {
            let key = prog.name.to_ascii_lowercase();
            if main_lower.as_deref() != Some(key.as_str()) {
                private_helpers.insert(key, prog);
            }
        }
    }
    let mut state = AdoLoadState {
        file_key: file_key.to_string(),
        main_name,
        private_helpers,
    };

    let saved_version = session.version().to_string();
    let saved_user_version = session.user_version().to_string();
    let saved_rng = session.rng_setting();
    let saved_own_dates = session.replace_own_dates(false);
    let saved_matastrict = session
        .data_glue_state()
        .settings
        .get("matastrict")
        .cloned();
    let saved_else_skip = session.else_skip();
    session.push_local_frame();
    session.push_ado_context(Some(file_key.to_string()));

    // Black-box Stata 19.5: top-level `.ado` load (including `findfile`, `include`, and `mata:`
    // definitions) executes quietly so autoloading never pollutes caller stdout.
    let result = with_prefixes(session, &[PrefixKind::Quietly], |session| {
        exec_ado_source(
            session,
            &mut state,
            source_name,
            text,
            1,
            true,
            &root_program_spans,
        )?;
        Ok(Flow::Normal)
    })
    .map(|_| ());

    session.pop_ado_context();
    session.drop_local_frame();
    session.set_version(saved_version);
    session.set_user_version(saved_user_version);
    session.select_rng(saved_rng);
    session.replace_own_dates(saved_own_dates);
    session.set_else_skip(saved_else_skip);
    match saved_matastrict {
        Some(val) => {
            session
                .data_glue_state_mut()
                .settings
                .insert("matastrict".to_string(), val);
        }
        None => {
            session.data_glue_state_mut().settings.remove("matastrict");
        }
    }
    result
}

const MAX_ADO_INCLUDE_DEPTH: usize = 64;

struct AdoLoadState {
    file_key: String,
    main_name: Option<String>,
    private_helpers: BTreeMap<String, crate::session::UserProgram>,
}

/// Register a `program define` encountered inside an `.ado` `include` (or conditional block) as
/// private to the autoloaded `.ado` file rather than polluting global `session.programs`.
fn register_ado_private_helper(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    prog: crate::session::UserProgram,
) -> Result<(), SessionError> {
    let key = prog.name.to_ascii_lowercase();
    if state
        .main_name
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case(&key))
        || state.private_helpers.contains_key(&key)
    {
        return Err(SessionError::ProgramError {
            message: format!("program {key} already defined"),
            rc: 110,
        });
    }
    state.private_helpers.insert(key, prog);
    sync_ado_private_helpers(session, state)
}

/// Sync `state.private_helpers` into `session.ado_private[file_key]` via `register_ado_program`,
/// preserving the already-compiled Mata definitions for this `.ado` load.
fn sync_ado_private_helpers(
    session: &mut StataSession,
    state: &AdoLoadState,
) -> Result<(), SessionError> {
    let Some(main_name) = state.main_name.as_deref() else {
        return Ok(());
    };
    let Some(main_prog) = session.program(main_name).cloned() else {
        return Ok(());
    };
    let Some(prov) = session.ado_provenance(main_name).cloned() else {
        return Ok(());
    };
    let mata_snap = session.mata_vm().definitions_snapshot(&state.file_key);
    session.drop_program(main_name)?;
    let helpers: Vec<crate::session::UserProgram> =
        state.private_helpers.values().cloned().collect();
    let res = session.register_ado_program(main_prog, helpers, prov);
    session.mata_vm_mut().restore_definitions(mata_snap);
    res
}

struct SliceItemSource<'a> {
    items: &'a [crate::runtime::source::SourceItem],
    pos: usize,
}

impl crate::runtime::control_flow::ItemSource for SliceItemSource<'_> {
    fn next_item(&mut self) -> Result<Option<crate::runtime::source::SourceItem>, SessionError> {
        let Some(item) = self.items.get(self.pos) else {
            return Ok(None);
        };
        self.pos += 1;
        Ok(Some(item.clone()))
    }
}

/// Normalize Stata 19.5 shapes before handing `.ado` / included source to `SourceCursor`:
/// 1. Exact `AdoProgramSpan` entries from `ado_loader::parse_ado_programs_with_spans` on the root
///    `.ado` (which already parsed and registered those `program ... end` blocks — including options
///    like `prop(sw)` that `source.rs`'s stricter header parser rejects) are stripped in exact
///    agreement with `ado_loader`, preserving any pre-`program` code on `start_line`, post-`end;`
///    tail on `close_line` (e.g. `end; mata:;`, `end; #delimit cr;`), multi-program lines,
///    spanning block comments, and `#delimit` mode changes persisted across `end`.
/// 2. Non-continuing pure `///...` banner lines (`///`, `////`, `/////`) outside `mata` /
///    `program` / `/* ... */` blocks become blank lines so `SourceCursor` never sets
///    `continuing = true` before a following `mata:` opener (`xtcd2.ado`).
/// 3. Under `#delimit cr`, a multi-line `mata <header> /// ... \n {` (where `{` opens on the
///    next non-blank line, e.g. `xtscc.ado` `driscoll()`) folds `{` onto the `mata <header>` line
///    so `SourceCursor` collects the full brace block via `prefixed_brace_opener`.
fn normalize_ado_source(
    source: &str,
    strip_programs: bool,
    strip_program_spans: &[crate::runtime::ado_loader::AdoProgramSpan],
) -> String {
    enum PendingAction {
        Line(String),
        SyncDelimit(bool),
        CloseOpenComment,
    }

    let lines: Vec<&str> = crate::runtime::source::source_lines(source);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut in_mata = false;
    let mut in_mata_comment_depth = 0u32;
    let mut in_mata_brace = 0i64;
    let mut in_mata_brace_comment = false;
    let mut in_program_depth: Option<(usize, usize)> = None;
    let mut block_comment_depth = 0usize;
    let mut delimit_semi = false;
    let mut continuing = false;
    let mut cr_had_code = false;
    let mut semi_buf = String::new();
    let mut semi_in_quote = false;
    let mut semi_compound = 0usize;
    let mut pending: std::collections::VecDeque<PendingAction> = std::collections::VecDeque::new();
    let mut span_idx = 0usize;
    let mut i = 0usize;

    loop {
        let raw: String = if let Some(action) = pending.pop_front() {
            match action {
                PendingAction::Line(line) => line,
                PendingAction::SyncDelimit(target_semi) => {
                    if delimit_semi != target_semi {
                        delimit_semi = target_semi;
                        semi_buf.clear();
                        semi_in_quote = false;
                        semi_compound = 0;
                        continuing = false;
                        cr_had_code = false;
                        out.push(if target_semi {
                            "#delimit ;".to_string()
                        } else {
                            "#delimit cr;".to_string()
                        });
                    }
                    continue;
                }
                PendingAction::CloseOpenComment => {
                    if block_comment_depth > 0 {
                        out.push("*/".repeat(block_comment_depth));
                        block_comment_depth = 0;
                        continuing = false;
                    }
                    continue;
                }
            }
        } else {
            if i >= lines.len() {
                break;
            }
            let line_no = i + 1;
            if !in_mata && in_mata_brace == 0 && in_program_depth.is_none() {
                while span_idx < strip_program_spans.len()
                    && strip_program_spans[span_idx].start_line < line_no
                {
                    span_idx += 1;
                }
                if span_idx < strip_program_spans.len()
                    && strip_program_spans[span_idx].start_line == line_no
                {
                    // Collect any contiguous chain of spans where the next program starts on the
                    // prior program's closing line (e.g. `program a; ... end; program b; ... end;`).
                    let mut chain_end = strip_program_spans[span_idx].close_line;
                    let start_idx = span_idx;
                    span_idx += 1;
                    while span_idx < strip_program_spans.len()
                        && strip_program_spans[span_idx].start_line == chain_end
                    {
                        chain_end = strip_program_spans[span_idx].close_line;
                        span_idx += 1;
                    }
                    i = chain_end.min(lines.len());
                    let mut has_injected_line = false;
                    for span in &strip_program_spans[start_idx..span_idx] {
                        if let Some(pref) = &span.prefix_before_start {
                            has_injected_line = true;
                            pending.push_back(PendingAction::Line(pref.clone()));
                        } else {
                            pending.push_back(PendingAction::CloseOpenComment);
                        }
                        pending.push_back(PendingAction::SyncDelimit(span.delimit_semi_after_end));
                        if let Some(tail) = &span.tail_after_end {
                            has_injected_line = true;
                            pending.push_back(PendingAction::Line(tail.clone()));
                        }
                    }
                    if !has_injected_line {
                        for _ in line_no..=chain_end {
                            out.push(String::new());
                        }
                    }
                    continue;
                }
            }
            let raw_line = lines[i].to_string();
            i += 1;
            raw_line
        };

        if in_mata {
            let code = scan_mata_comment_line(&raw, &mut in_mata_comment_depth);
            out.push(raw);
            if is_block_end(&code) {
                in_mata = false;
                block_comment_depth = in_mata_comment_depth as usize;
                in_mata_comment_depth = 0;
                continuing = block_comment_depth > 0;
                cr_had_code = false;
                semi_buf.clear();
                semi_in_quote = false;
                semi_compound = 0;
            }
            continue;
        }
        if in_mata_brace > 0 {
            in_mata_brace += mata_brace_delta(&raw, &mut in_mata_brace_comment);
            out.push(raw);
            if in_mata_brace <= 0 {
                in_mata_brace = 0;
                in_mata_brace_comment = false;
            }
            continue;
        }
        if let Some((ref mut pdepth, ref mut pcomment)) = in_program_depth {
            let (cleaned, _) = scan_stata_outer_cont(&raw, pcomment);
            let t = cleaned.trim();
            if let Some(mode) = crate::runtime::ado_loader::parse_delimit(t) {
                delimit_semi = mode;
            }
            if strip_programs {
                out.push(String::new());
            } else {
                out.push(raw);
            }
            let is_end = if delimit_semi {
                t == "end" || t == "end;"
            } else {
                t == "end"
            };
            if is_end {
                if *pdepth == 0 {
                    in_program_depth = None;
                } else {
                    *pdepth -= 1;
                }
            } else if !delimit_semi && prefixed_block_opener(t).is_some() {
                *pdepth += 1;
            }
            continue;
        }

        if delimit_semi {
            // Mirror `SourceCursor`'s `#delimit ;` quote, compound-quote, block-comment, and
            // `;`-statement tracking in lockstep so multi-line `mata:\n;`, `/* ... */ mata:;`,
            // `local q "a;\nb"; mata:;`, `#delimit cr;`, `#delimit cr; mata:`, and
            // `local a = 1; #delimit cr` keep `delimit_semi` and `in_mata` exact.
            let raw_depth_before = block_comment_depth;
            let raw_in_quote_before = semi_in_quote;
            let raw_compound_before = semi_compound;
            let (cleaned, line_cont) = crate::runtime::source::strip_line_comments_with_quote_state(
                &raw,
                &mut block_comment_depth,
                &mut semi_in_quote,
                &mut semi_compound,
                true,
            );
            let line_continues = line_cont || block_comment_depth > 0;
            if !cleaned.is_empty() {
                if !semi_buf.is_empty() && !semi_buf.ends_with(' ') && !cleaned.starts_with(' ') {
                    semi_buf.push(' ');
                }
                semi_buf.push_str(&cleaned);
            }

            let mut nth_semi = 0usize;
            let mut handled = false;
            while let Some(semi_idx) = crate::runtime::source::find_unquoted_semicolon(&semi_buf) {
                let this_nth = nth_semi;
                nth_semi += 1;
                let head = semi_buf[..semi_idx].trim().to_string();
                semi_buf = semi_buf[semi_idx + 1..].to_string();
                if semi_buf.trim().is_empty() {
                    semi_buf.clear();
                }
                if head.is_empty() || head.starts_with('*') {
                    continue;
                }
                if let Some(mode) = crate::runtime::ado_loader::parse_delimit(&head) {
                    delimit_semi = mode;
                    if !mode {
                        semi_buf.clear();
                        semi_in_quote = false;
                        semi_compound = 0;
                        block_comment_depth = 0;
                        continuing = false;
                        cr_had_code = false;
                        if let Some(raw_semi) = crate::runtime::source::find_nth_raw_semicolon(
                            &raw,
                            raw_depth_before,
                            raw_in_quote_before,
                            raw_compound_before,
                            this_nth,
                        ) {
                            let tail = &raw[raw_semi + 1..];
                            if !tail.trim().is_empty() {
                                out.push(raw[..=raw_semi].to_string());
                                pending.push_front(PendingAction::Line(tail.to_string()));
                                handled = true;
                                break;
                            }
                        }
                        out.push(raw.clone());
                        handled = true;
                        break;
                    }
                    continue;
                }
                if prefixed_block_opener(&head).is_some() {
                    let raw_tail = crate::runtime::source::find_nth_raw_semicolon(
                        &raw,
                        raw_depth_before,
                        raw_in_quote_before,
                        raw_compound_before,
                        this_nth,
                    )
                    .map(|pos| raw[pos + 1..].to_string())
                    .unwrap_or_else(|| std::mem::take(&mut semi_buf));
                    semi_buf.clear();
                    semi_in_quote = false;
                    semi_compound = 0;
                    block_comment_depth = 0;
                    continuing = false;
                    cr_had_code = false;
                    out.push(raw.clone());
                    let mut depth = 0u32;
                    if !raw_tail.trim().is_empty() {
                        let code = scan_mata_comment_line(&raw_tail, &mut depth);
                        if is_block_end(&code) {
                            block_comment_depth = depth as usize;
                            continuing = block_comment_depth > 0;
                            handled = true;
                            break;
                        }
                    }
                    in_mata = true;
                    in_mata_comment_depth = depth;
                    handled = true;
                    break;
                }
            }
            if handled {
                continue;
            }
            if semi_buf.is_empty() {
                semi_in_quote = false;
                semi_compound = 0;
            }
            if line_continues {
                continuing = !semi_buf.trim().is_empty();
            } else {
                continuing = false;
            }
            if !semi_in_quote
                && semi_compound == 0
                && !line_cont
                && !semi_buf.trim().is_empty()
                && let Some(mode) = crate::runtime::ado_loader::parse_delimit(semi_buf.trim())
            {
                delimit_semi = mode;
                semi_buf.clear();
                semi_in_quote = false;
                semi_compound = 0;
                cr_had_code = false;
                continuing = block_comment_depth > 0;
            }
            out.push(raw);
            continue;
        }

        // CR mode (`!delimit_semi`):
        let was_continuing_code = continuing && cr_had_code;
        let depth_before = block_comment_depth;
        let (before_slashes, line_cont) = scan_stata_outer_cont(&raw, &mut block_comment_depth);
        let trimmed_clean = before_slashes.trim();

        if !was_continuing_code {
            // Transform 1: pure non-continuing `///...` banner line -> blank line.
            if depth_before == 0
                && line_cont
                && block_comment_depth == 0
                && trimmed_clean.is_empty()
            {
                continuing = false;
                cr_had_code = false;
                out.push(String::new());
                continue;
            }

            if let Some(mode) = crate::runtime::ado_loader::parse_delimit(trimmed_clean) {
                delimit_semi = mode;
                continuing = block_comment_depth > 0;
                cr_had_code = false;
                out.push(raw);
                continue;
            }

            if block_comment_depth == 0
                && !line_cont
                && prefixed_block_opener(trimmed_clean).is_some()
            {
                in_mata = true;
                in_mata_comment_depth = 0;
                continuing = false;
                cr_had_code = false;
                out.push(raw);
                continue;
            }

            if block_comment_depth == 0
                && let Some((_, depth)) = prefixed_brace_opener(trimmed_clean)
            {
                in_mata_brace = i64::try_from(depth).unwrap_or(1);
                in_mata_brace_comment = false;
                continuing = false;
                cr_had_code = false;
                out.push(raw);
                continue;
            }

            let (_, _, body_after_pre) = peel_ado_prefixes(trimmed_clean);
            if is_program_header(body_after_pre) {
                in_program_depth = Some((0, block_comment_depth));
                block_comment_depth = 0;
                continuing = false;
                cr_had_code = false;
                if strip_programs {
                    out.push(String::new());
                } else {
                    out.push(raw);
                }
                continue;
            }

            // Transform 2: multi-line `mata <header> /// ... \n {` (no colon) -> fold `{` up,
            // including headers preceded on the same line by a closed multi-line `/* ... */`
            // block comment, headers containing multi-line `/* ... */`
            // comments across argument lines, and blank / `//` / `/* ... */` gaps before `{`.
            if pending.is_empty() && is_mata_header_candidate(trimmed_clean) {
                let close_prefix = if depth_before > 0 {
                    "*/ ".repeat(depth_before)
                } else {
                    String::new()
                };
                let mut joined = before_slashes.trim_end().to_string();
                let mut cont_depth = block_comment_depth;
                let mut is_cont = line_cont;
                let mut consumed = 0usize;
                while (is_cont || cont_depth > 0) && i + consumed < lines.len() {
                    let next_raw = lines[i + consumed];
                    consumed += 1;
                    let (seg, next_cont) = scan_stata_outer_cont(next_raw, &mut cont_depth);
                    if !seg.trim().is_empty() {
                        joined.push(' ');
                        joined.push_str(seg.trim());
                    }
                    is_cont = next_cont;
                }
                if consumed > 0
                    && cont_depth == 0
                    && let Some((_, depth)) = prefixed_brace_opener(&joined)
                {
                    in_mata_brace = i64::try_from(depth).unwrap_or(1);
                    in_mata_brace_comment = false;
                    block_comment_depth = 0;
                    continuing = false;
                    cr_had_code = false;
                    out.push(format!("{close_prefix}{joined}"));
                    for _ in 0..consumed {
                        out.push(String::new());
                    }
                    i += consumed;
                    continue;
                }
                if cont_depth == 0 && mata_header_expects_brace(&joined) {
                    let mut peek = i + consumed;
                    let mut peek_depth = 0usize;
                    let mut brace_start_offset: Option<usize> = None;
                    while peek < lines.len() {
                        match scan_gap_line_for_brace(lines[peek], &mut peek_depth) {
                            GapScan::CommentOrBlank => {
                                peek += 1;
                            }
                            GapScan::BraceAt(offset) => {
                                brace_start_offset = Some(offset);
                                break;
                            }
                            GapScan::OtherCode => break,
                        }
                    }
                    if let Some(offset) = brace_start_offset {
                        // Strip any trailing `/* ... */` or `///` continuation opened on the `{`
                        // line (consuming continuation lines until `brace_depth == 0` and
                        // `!brace_cont`) so `SourceCursor`'s `probe_depth == 0` check triggers
                        // `prefixed_brace_opener` without dropping `///` continuations.
                        let mut brace_depth = 0usize;
                        let (first_seg, mut brace_cont) =
                            scan_stata_outer_cont(&lines[peek][offset..], &mut brace_depth);
                        let mut brace_line = first_seg.trim_end().to_string();
                        let mut end_peek = peek;
                        while (brace_cont || brace_depth > 0) && end_peek + 1 < lines.len() {
                            end_peek += 1;
                            let (seg, next_cont) =
                                scan_stata_outer_cont(lines[end_peek], &mut brace_depth);
                            if !seg.trim().is_empty() {
                                brace_line.push(' ');
                                brace_line.push_str(seg.trim());
                            }
                            brace_cont = next_cont;
                        }
                        if brace_depth == 0 {
                            let combined = format!("{joined} {brace_line}");
                            if let Some((_, depth)) = prefixed_brace_opener(&combined) {
                                in_mata_brace = i64::try_from(depth).unwrap_or(1);
                                in_mata_brace_comment = false;
                                block_comment_depth = 0;
                                continuing = false;
                                cr_had_code = false;
                                out.push(format!("{close_prefix}{combined}"));
                                for _ in i..=end_peek {
                                    out.push(String::new());
                                }
                                i = end_peek + 1;
                                continue;
                            }
                            if mata_brace_delta(&brace_line, &mut false) == 0 {
                                block_comment_depth = 0;
                                continuing = false;
                                cr_had_code = false;
                                out.push(format!("{close_prefix}{combined}"));
                                for _ in i..=end_peek {
                                    out.push(String::new());
                                }
                                i = end_peek + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        continuing = line_cont || block_comment_depth > 0;
        cr_had_code = if continuing {
            was_continuing_code || !trimmed_clean.is_empty()
        } else {
            false
        };
        out.push(raw);
    }

    let mut result = out.join("\n");
    if source.ends_with('\n') {
        result.push('\n');
    }
    result
}

/// Mirror `source.rs::strip_line_comments_and_continuation` to detect `///` continuations and
/// track nested `/* ... */` block-comment depth outside `"..."` and nested `` `"..."' ``.
pub(crate) fn scan_stata_outer_cont(line: &str, block_comment_depth: &mut usize) -> (String, bool) {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    while i < bytes.len() {
        if *block_comment_depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                *block_comment_depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                *block_comment_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !in_quotes && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            out.push_str("`\"");
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            compound_depth -= 1;
            out.push_str("\"'");
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
            let boundary = i == 0 || bytes[i - 1].is_ascii_whitespace();
            if boundary && bytes[i..].starts_with(b"///") {
                return (out, true);
            }
            if boundary && bytes[i..].starts_with(b"//") {
                break;
            }
            if bytes[i..].starts_with(b"/*") {
                *block_comment_depth = 1;
                i += 2;
                continue;
            }
        }
        let ch = line[i..].chars().next().expect("valid UTF-8");
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, false)
}

pub(crate) enum GapScan {
    CommentOrBlank,
    BraceAt(usize),
    OtherCode,
}

/// Scan a line between a CR-mode `mata <header>` and its opening `{`, skipping whitespace,
/// `//` comments, and nested `/* ... */` block comments across lines (updating `depth`),
/// and returning `GapScan::BraceAt(byte_offset)` if the first non-comment token is `{`.
pub(crate) fn scan_gap_line_for_brace(line: &str, depth: &mut usize) -> GapScan {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if *depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                *depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                *depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"/*") {
            *depth = 1;
            i += 2;
            continue;
        }
        if bytes[i..].starts_with(b"//") {
            return GapScan::CommentOrBlank;
        }
        if bytes[i] == b'{' {
            return GapScan::BraceAt(i);
        }
        return GapScan::OtherCode;
    }
    GapScan::CommentOrBlank
}

fn is_mata_header_candidate(trimmed: &str) -> bool {
    let cleaned = strip_single_line_comments(trimmed);
    let (_, _, rest) = peel_ado_prefixes(cleaned.trim());
    let Some(after) = strip_mata_keyword(rest) else {
        return false;
    };
    if !after.starts_with(char::is_whitespace) {
        return false;
    }
    let body = after.trim_start();
    !body.is_empty() && !body.starts_with(':') && !body.starts_with('{')
}

/// True when `s` contains a `{` outside `"..."` / nested `` `"..."' `` string literals and
/// outside `${...}` global macro expansions.
fn has_unquoted_nonmacro_brace(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    let mut compound_depth = 0usize;
    while i < bytes.len() {
        if !in_string && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_string {
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"${") {
            let mut mdepth = 1usize;
            i += 2;
            while i < bytes.len() && mdepth > 0 {
                match bytes[i] {
                    b'{' => mdepth += 1,
                    b'}' => mdepth -= 1,
                    _ => {}
                }
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'{' {
            return true;
        }
        i += 1;
    }
    false
}

/// Find the first `(` at or after `start` outside `"..."` / nested `` `"..."' `` string literals
/// and `${...}` global macro expansions.
fn find_unquoted_lparen(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = start;
    let mut in_string = false;
    let mut compound_depth = 0usize;
    while i < bytes.len() {
        if !in_string && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_string {
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"${") {
            let mut mdepth = 1usize;
            i += 2;
            while i < bytes.len() && mdepth > 0 {
                match bytes[i] {
                    b'{' => mdepth += 1,
                    b'}' => mdepth -= 1,
                    _ => {}
                }
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'(' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Find the `)` matching `s[open_idx]` (which must be `(`), ignoring parens inside `"..."` and
/// nested `` `"..."' `` string literals.
fn matching_unquoted_paren(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open_idx) != Some(&b'(') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut compound_depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        if !in_string && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_string {
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_string = true,
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

pub(crate) fn mata_header_expects_brace(joined: &str) -> bool {
    let cleaned = strip_single_line_comments(joined);
    let (_, _, rest) = peel_ado_prefixes(cleaned.trim());
    let Some(after) = strip_mata_keyword(rest) else {
        return false;
    };
    if !after.starts_with(char::is_whitespace) {
        return false;
    }
    let hdr = after.trim();
    if hdr.is_empty() || hdr.starts_with(':') || has_unquoted_nonmacro_brace(hdr) {
        return false;
    }
    let first = hdr.split_whitespace().next().unwrap_or("");
    let head_kw = first.split('(').next().unwrap_or("");
    if head_kw == "do" {
        return true;
    }
    // `class Foo [extends Bar]` / `struct S` type headers have no unquoted `(`; typed functions
    // returning a class/struct (`struct S scalar make_s() ...`) fall through to the parameter-list
    // check below so inline-body definitions do not fold a following Stata `{ ... }` block.
    if matches!(head_kw, "class" | "struct") && find_unquoted_lparen(hdr, 0).is_none() {
        return true;
    }
    if matches!(head_kw, "for" | "while" | "if" | "function") {
        return find_unquoted_lparen(hdr, 0)
            .and_then(|open| matching_unquoted_paren(hdr, open))
            .is_some_and(|close| hdr[close + 1..].trim().is_empty());
    }
    // Function definitions with explicit return type (`real scalar f(x)`, `void f()`,
    // `pointer(real scalar) scalar f()`, `struct S scalar f()`, `static real scalar C::f(x)`,
    // `${RET} f(x)`) end cleanly at the matching `)` of their parameter list and have only
    // identifier/type/modifier/macro words (plus optional `pointer(...)`) before `(`,
    // distinguishing them from bare calls, assignments, expressions, and inline-body definitions.
    if hdr.ends_with(')') {
        let mut scan_from = 0usize;
        let has_pointer_prefix = if head_kw == "pointer"
            && let Some(p_open) = find_unquoted_lparen(hdr, 0)
            && let Some(p_close) = matching_unquoted_paren(hdr, p_open)
        {
            scan_from = p_close + 1;
            true
        } else {
            false
        };
        if let Some(param_open) = find_unquoted_lparen(hdr, scan_from) {
            let Some(param_close) = matching_unquoted_paren(hdr, param_open) else {
                return false;
            };
            if !hdr[param_close + 1..].trim().is_empty() {
                return false;
            }
            let prefix = hdr[scan_from..param_open].trim();
            let words: Vec<&str> = prefix.split_whitespace().collect();
            let min_words = if has_pointer_prefix { 1 } else { 2 };
            if words.len() >= min_words
                && words.iter().all(|w| {
                    w.chars()
                        .next()
                        .is_some_and(|c| c.is_alphabetic() || matches!(c, '_' | '`' | '$'))
                        && w.chars().all(|c| {
                            c.is_alphanumeric()
                                || matches!(c, '_' | ':' | '`' | '\'' | '$' | '{' | '}')
                        })
                })
            {
                return true;
            }
        }
    }
    false
}

/// Execute an `.ado` or `include`d source stream through `SourceCursor`, keeping `#delimit ;`
/// state intact across nested `include`s, routing `DefineProgram` in included files to
/// `.ado`-private scope, and handling `include [, ado[path]]` both at top level and inside
/// control-flow blocks.
fn exec_ado_source(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    source_name: &str,
    source: &str,
    depth: usize,
    is_root_ado: bool,
    strip_program_spans: &[crate::runtime::ado_loader::AdoProgramSpan],
) -> Result<Flow, SessionError> {
    let normalized = normalize_ado_source(source, is_root_ado, strip_program_spans);
    let mut cursor = crate::runtime::source::SourceCursor::new(source_name, &normalized);
    let ctx = ExecCtx {
        source_name,
        depth,
        loop_depth: 0,
    };
    match exec_ado_stream(session, state, &mut cursor, ctx, is_root_ado, is_root_ado)? {
        Flow::Exit(0) => Ok(Flow::Normal),
        Flow::Exit(exit_rc) => {
            let err = SessionError::runtime(exit_rc, format!("exit {exit_rc}"));
            session.set_last_rc(exit_rc);
            Err(err)
        }
        other => Ok(other),
    }
}

fn exec_ado_stream(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    source: &mut dyn crate::runtime::control_flow::ItemSource,
    ctx: ExecCtx<'_>,
    in_root_ado_file: bool,
    skip_top_level_programs: bool,
) -> Result<Flow, SessionError> {
    use crate::runtime::source::SourceItem;
    while let Some(item) = source.next_item()? {
        match item {
            SourceItem::DefineProgram(prog) => {
                if !skip_top_level_programs {
                    register_ado_private_helper(session, state, prog)?;
                }
            }
            SourceItem::Statement { line_number, text } => {
                session.check_cancelled()?;
                let flow = exec_ado_statement(
                    session,
                    state,
                    source,
                    ctx,
                    line_number,
                    &text,
                    in_root_ado_file,
                )?;
                // Propagate `Flow::Exit`, `Flow::LoopBreak`, `Flow::LoopContinue` out of any
                // enclosing brace blocks; only `exec_ado_source` consumes `Flow::Exit` at the
                // file boundary.
                if flow != Flow::Normal {
                    return Ok(flow);
                }
            }
        }
    }
    Ok(Flow::Normal)
}

fn exec_ado_statement(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    source: &mut dyn crate::runtime::control_flow::ItemSource,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw: &str,
    in_root_ado_file: bool,
) -> Result<Flow, SessionError> {
    use crate::runtime::control_flow::{
        BraceLine, classify_brace_line, collect_block, exec_block as exec_cf_block,
        is_legacy_brace_version,
    };
    use crate::runtime::source::SourceItem;

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Flow::Normal);
    }
    if trimmed == "}" {
        return Err(SessionError::ProgramError {
            message: format!("unexpected `}}` at {}:{line_number}", ctx.source_name),
            rc: 199,
        });
    }
    if trimmed.starts_with('}') {
        return Err(SessionError::syntax(format!(
            "`}}` must appear alone on its line at {}:{line_number}",
            ctx.source_name
        )));
    }
    if is_block_statement(trimmed) {
        return exec_block(session, ctx, raw);
    }

    let legacy_braces = is_legacy_brace_version(session);
    if let Some(kind) = classify_brace_line(trimmed, legacy_braces) {
        let (header, body) = match kind {
            BraceLine::SingleLine { header, body } => {
                let items = if body.is_empty() {
                    Vec::new()
                } else {
                    vec![SourceItem::Statement {
                        line_number,
                        text: body.to_string(),
                    }]
                };
                (header, items)
            }
            BraceLine::MultiLine { header, first_stmt } => {
                let mut items = Vec::new();
                if let Some(first) = first_stmt {
                    items.push(SourceItem::Statement {
                        line_number,
                        text: first.to_string(),
                    });
                }
                items.extend(collect_block(source, legacy_braces)?);
                (header, items)
            }
        };
        let (_, ver_in_header, _) = peel_ado_prefixes(header);
        if ver_in_header.is_some() || block_needs_ado_dispatch(&body) {
            return exec_ado_brace_block(
                session,
                state,
                ctx,
                line_number,
                header,
                &body,
                in_root_ado_file,
            );
        }
        return exec_cf_block(session, ctx, header, &body);
    }

    // Intercept `version N: { ... }` (and `quietly version N: { ... }`) blocks whose leading
    // `version N:` prefix is not recognized by `control_flow::classify_brace_line`.
    if let Some(before_brace) = trimmed.strip_suffix('{') {
        let (pre, ver, rest) = peel_ado_prefixes(before_brace.trim());
        if ver.is_some() && rest.is_empty() {
            let body = collect_block(source, legacy_braces)?;
            return with_ado_version(session, ver, |session| {
                with_ado_prefixes(session, &pre, |session| {
                    exec_ado_item_slice(session, state, ctx, &body, in_root_ado_file)
                })
            });
        }
    }

    // Intercept `include` (including behind prefixes / `version N:`) so `, adopath` and
    // `.ado`-private helper programs work in every position.
    if let Some((prefixes, ver, inc_rest)) = parse_top_level_include(trimmed) {
        return with_ado_version(session, ver, |session| {
            with_ado_prefixes(session, &prefixes, |session| {
                exec_ado_include(session, state, inc_rest, ctx.depth)?;
                Ok(Flow::Normal)
            })
        });
    }

    // Intercept single-line `if <cond> <cmd>` / `else <cmd>` / `else if <cond> <cmd>` whenever
    // the guarded statement needs `.ado`-loader dispatch (`include`, `findfile`, `program drop`,
    // `discard`, or `e`/`ex`/`exi`), evaluating conditions natively and setting `else_skip`
    // AFTER the branch completes.
    if let Some(flow) = try_exec_ado_single_line_if(
        session,
        state,
        source,
        ctx,
        line_number,
        trimmed,
        in_root_ado_file,
    )? {
        return Ok(flow);
    }

    if let Some(flow) = try_exec_ado_program_drop(session, state, trimmed, in_root_ado_file)? {
        return Ok(flow);
    }

    if let Some(flow) = try_exec_ado_discard(session, state, ctx, line_number, trimmed)? {
        return Ok(flow);
    }

    if let Some(flow) = try_exec_ado_findfile(session, ctx, line_number, trimmed)? {
        return Ok(flow);
    }

    // Black-box Stata 19.5: bare prefix line (`quietly` / `noisily` / `capture`) is a no-op
    // (and bare `capture` resets `_rc` to 0).
    {
        let (prefixes, ver, body) = peel_ado_prefixes(trimmed);
        if !prefixes.is_empty() && ver.is_none() && body.is_empty() {
            if prefixes.iter().any(|p| matches!(p, PrefixKind::Capture)) {
                session.set_last_rc(0);
            }
            return Ok(Flow::Normal);
        }
    }

    // Black-box Stata 19.5: `e`, `ex`, `exi` are valid abbreviations of `exit` (common at the
    // end of community `.ado` files before comments/notes).
    if let Some(rewritten) = expand_exit_abbrev_stmt(trimmed) {
        return crate::runtime::execute_statement(session, ctx, line_number, &rewritten);
    }

    crate::runtime::execute_statement(session, ctx, line_number, raw)
}

fn expand_exit_abbrev_stmt(trimmed: &str) -> Option<String> {
    let (_, _, body) = peel_ado_prefixes(trimmed);
    let prefix_len = trimmed.len().checked_sub(body.len())?;
    let kw_end = body
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(body.len());
    let kw = &body[..kw_end];
    if matches!(kw, "e" | "ex" | "exi") {
        let mut out = String::with_capacity(trimmed.len() + 4);
        out.push_str(&trimmed[..prefix_len]);
        out.push_str("exit");
        out.push_str(&body[kw_end..]);
        return Some(out);
    }
    None
}

/// Intercept top-level `findfile <name>[, opts]` during `.ado` autoloading: if searching for a
/// compiled Mata library `l<pkg>.mlib` fails with `r(601)`, fall back to the pure-source Rustata
/// library `l<pkg>.rustata-mlib` (so SSC dependency checks like `kmatch`'s `findfile
/// lmoremata.mlib` succeed when `lmoremata.rustata-mlib` is installed on `adopath`).
fn try_exec_ado_findfile(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    trimmed: &str,
) -> Result<Option<Flow>, SessionError> {
    let (prefixes, ver, body) = peel_ado_prefixes(trimmed);
    let (cmd, rest) = split_first_word(body);
    if cmd != "findfile" || rest.is_empty() {
        return Ok(None);
    }
    let flow = with_ado_version(session, ver, |session| {
        with_prefixes(
            session,
            &prefixes,
            |session| match crate::runtime::execute_statement(session, ctx, line_number, body) {
                Ok(flow) => Ok(flow),
                Err(err) if err.rc() == 601 => {
                    if let Some(fallback_cmd) = mlib_findfile_fallback_cmd(session, rest)? {
                        match crate::runtime::execute_expanded(
                            session,
                            ctx,
                            line_number,
                            &fallback_cmd,
                        ) {
                            Ok(flow) => Ok(flow),
                            Err(_) => Err(err),
                        }
                    } else {
                        Err(err)
                    }
                }
                Err(err) => Err(err),
            },
        )
    })?;
    Ok(Some(flow))
}

fn mlib_findfile_fallback_cmd(
    session: &StataSession,
    rest: &str,
) -> Result<Option<String>, SessionError> {
    let expanded = expand_line(session, rest)?;
    let trimmed = strip_trailing_comment(&expanded).trim();
    let (raw_file, after_file) = if let Some(inner) = trimmed.strip_prefix("`\"") {
        let Some(end) = inner.find("\"'") else {
            return Ok(None);
        };
        (&inner[..end], &inner[end + 2..])
    } else if let Some(inner) = trimmed.strip_prefix('"') {
        let Some(end) = inner.find('"') else {
            return Ok(None);
        };
        (&inner[..end], &inner[end + 1..])
    } else {
        let end = trimmed
            .find(|c: char| c.is_whitespace() || c == ',')
            .unwrap_or(trimmed.len());
        (&trimmed[..end], &trimmed[end..])
    };
    if raw_file.contains(['/', '\\']) || raw_file.len() <= 5 {
        return Ok(None);
    }
    let stem_len = raw_file.len() - 5;
    if !raw_file[stem_len..].eq_ignore_ascii_case(".mlib") {
        return Ok(None);
    }
    let rustata_name = format!("{}.{SOURCE_LIBRARY_EXT}", &raw_file[..stem_len]);
    Ok(Some(format!("findfile \"{rustata_name}\"{after_file}")))
}

/// Protect the autoloading `.ado` file against top-level `discard` (saving and restoring this
/// `.ado`'s main program, private helpers, provenance, and compiled Mata definitions while still
/// discarding other autoloaded `.ado`s).
fn try_exec_ado_discard(
    session: &mut StataSession,
    state: &AdoLoadState,
    ctx: ExecCtx<'_>,
    line_number: usize,
    trimmed: &str,
) -> Result<Option<Flow>, SessionError> {
    if state.main_name.is_none() {
        return Ok(None);
    }
    let (prefixes, ver, body) = peel_ado_prefixes(trimmed);
    let (cmd, rest) = split_first_word(body);
    if cmd != "discard" || !rest.trim().is_empty() {
        return Ok(None);
    }
    let saved_main = state
        .main_name
        .as_deref()
        .and_then(|n| session.program(n).cloned());
    let saved_prov = state
        .main_name
        .as_deref()
        .and_then(|n| session.ado_provenance(n).cloned());
    let mata_snap = session.mata_vm().definitions_snapshot(&state.file_key);
    let flow = with_ado_version(session, ver, |session| {
        with_prefixes(session, &prefixes, |session| {
            crate::runtime::execute_statement(session, ctx, line_number, body)
        })
    })?;
    if let (Some(main_prog), Some(prov)) = (saved_main, saved_prov) {
        let helpers: Vec<crate::session::UserProgram> =
            state.private_helpers.values().cloned().collect();
        session.register_ado_program(main_prog, helpers, prov)?;
        session.mata_vm_mut().restore_definitions(mata_snap);
    }
    Ok(Some(flow))
}

/// Intercept top-level `program drop <names>` during `.ado` autoloading:
/// - Inside the root `.ado` (`in_root_ado_file`, including inside brace blocks and single-line
///   `if` statements), `ado_loader` already registered the `.ado`'s own main and helper programs
///   before `run_ado_mata` runs, so `capture program drop <self_or_helper>` must NOT unregister
///   the freshly loaded `.ado`!
/// - Inside an `include`d file (`!in_root_ado_file`), `program drop <helper>` drops any private
///   helper registered earlier in this `.ado` load (so a following `program define <helper>`
///   succeeds) and still drops any matching global program (matching Stata 19.5).
fn try_exec_ado_program_drop(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    trimmed: &str,
    in_root_ado_file: bool,
) -> Result<Option<Flow>, SessionError> {
    let (prefixes, ver, body) = peel_ado_prefixes(trimmed);
    let (cmd, rest) = split_first_word(body);
    if !matches!(cmd, "pr" | "pro" | "prog" | "progr" | "progra" | "program") {
        return Ok(None);
    }
    let (sub, targets_raw) = split_first_word(rest);
    if sub != "drop" {
        return Ok(None);
    }
    let flow = with_ado_version(session, ver, |session| {
        with_prefixes(session, &prefixes, |session| {
            let expanded = expand_line(session, targets_raw)?;
            let mut dropped_private = false;
            for tok in expanded.split_whitespace() {
                let key = tok.to_ascii_lowercase();
                let is_own_root_prog = state
                    .main_name
                    .as_deref()
                    .is_some_and(|m| m.eq_ignore_ascii_case(&key))
                    || state.private_helpers.contains_key(&key);
                if in_root_ado_file {
                    if key == "_all" || is_own_root_prog {
                        continue;
                    }
                    session.drop_program(tok)?;
                } else {
                    let dropped_this = state.private_helpers.remove(&key).is_some();
                    if dropped_this {
                        dropped_private = true;
                    }
                    if !state
                        .main_name
                        .as_deref()
                        .is_some_and(|m| m.eq_ignore_ascii_case(&key))
                        && (session.program(tok).is_some() || !dropped_this)
                    {
                        session.drop_program(tok)?;
                    }
                }
            }
            if dropped_private {
                sync_ado_private_helpers(session, state)?;
            }
            Ok(Flow::Normal)
        })
    })?;
    Ok(Some(flow))
}

fn stmt_needs_ado_dispatch(text: &str) -> bool {
    text.contains("include")
        || text.contains("findfile")
        || text.contains("discard")
        || text.contains("drop")
        || text.contains("version")
        || expand_exit_abbrev_stmt(text.trim()).is_some()
}

/// Verify that `expr` has balanced parentheses, brackets, and quotes (never dipping below zero),
/// so wrapping it in `({expr}) break` for `control_flow::exec_if_line` can never split inside
/// `expr` and accidentally execute part of a malformed condition as a Stata command.
fn has_balanced_delims(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut in_quotes = false;
    let mut compound = 0usize;
    while i < bytes.len() {
        if !in_quotes && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => paren += 1,
            b')' if !in_quotes => {
                paren -= 1;
                if paren < 0 {
                    return false;
                }
            }
            b'[' if !in_quotes => bracket += 1,
            b']' if !in_quotes => {
                bracket -= 1;
                if bracket < 0 {
                    return false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    !in_quotes && compound == 0 && paren == 0 && bracket == 0
}

fn block_needs_ado_dispatch(items: &[crate::runtime::source::SourceItem]) -> bool {
    use crate::runtime::source::SourceItem;
    items.iter().any(|item| match item {
        SourceItem::DefineProgram(_) => true,
        SourceItem::Statement { text, .. } => stmt_needs_ado_dispatch(text),
    })
}

/// Evaluate a Stata `if` / `else if` / `while` condition using Rustata's native
/// `control_flow::exec_if_line` (supporting matrix references like `Q[1,1]` and `rowsof(Q)` with
/// exact Stata semantics), preserving the caller's `else_skip` flag.
fn eval_ado_condition(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    cond: &str,
) -> Result<bool, SessionError> {
    let expanded = expand_line(session, cond)?;
    let expr_text = expanded.trim();
    if expr_text.is_empty() {
        return Err(SessionError::syntax("if: condition required"));
    }
    if !has_balanced_delims(expr_text) {
        return Err(SessionError::syntax(format!(
            "invalid if condition `{expr_text}`"
        )));
    }
    let saved_else_skip = session.else_skip();
    let probe = format!("({expr_text}) break");
    let res = crate::runtime::control_flow::exec_if_line(session, ctx, line_number, &probe);
    let taken = session.else_skip();
    session.set_else_skip(saved_else_skip);
    res?;
    Ok(taken)
}

/// Split optional trailing prefix keywords (`if 1 quietly { ... }`) from the end of a brace-block
/// condition string.
fn split_cond_trailing_prefixes(raw_cond: &str) -> (&str, Vec<PrefixKind>, Option<f64>) {
    let trimmed = raw_cond.trim();
    let (cond, is_brace, tail) = split_if_cond_and_tail(trimmed);
    if !is_brace && !tail.is_empty() {
        let (prefixes, ver, rem) = peel_ado_prefixes(tail);
        if (!prefixes.is_empty() || ver.is_some()) && rem.trim().is_empty() {
            return (cond, prefixes, ver);
        }
    }
    (trimmed, Vec::new(), None)
}

fn exec_ado_item_slice(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    ctx: ExecCtx<'_>,
    items: &[crate::runtime::source::SourceItem],
    in_root_ado_file: bool,
) -> Result<Flow, SessionError> {
    let mut slice_src = SliceItemSource { items, pos: 0 };
    // Inside a brace block, `DefineProgram` is always registered privately (`skip_top_level_programs
    // = false`), while `in_root_ado_file` stays intact so `program drop <self>` and `discard`
    // inside root `.ado` brace blocks still protect the loading `.ado`.
    exec_ado_stream(session, state, &mut slice_src, ctx, in_root_ado_file, false)
}

/// Run `run` under `quietly`/`noisily`/`capture` prefixes inside `.ado` loading. Matches
/// `runtime::with_prefixes` except that `Flow::Exit(0)` (clean `exit`, not an error) propagates
/// through `capture` (black-box Stata 19.5: `capture { exit }` still ends the `.ado` file, while
/// `capture { exit 7 }` sets `_rc = 7` and continues).
fn with_ado_prefixes(
    session: &mut StataSession,
    prefixes: &[PrefixKind],
    run: impl FnOnce(&mut StataSession) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    if prefixes.is_empty() {
        return run(session);
    }
    let has_capture = prefixes.contains(&PrefixKind::Capture);
    let prev_output_enabled = session.output_enabled();
    let mut effective_output = prev_output_enabled;
    for prefix in prefixes {
        match prefix {
            PrefixKind::Quietly | PrefixKind::Capture => effective_output = false,
            PrefixKind::Noisily => effective_output = true,
        }
    }

    session.set_output_enabled(effective_output);
    let result = run(session);
    session.set_output_enabled(prev_output_enabled);

    if !has_capture {
        return result;
    }
    match result {
        Ok(Flow::Normal) => {
            session.set_last_rc(0);
            Ok(Flow::Normal)
        }
        Ok(Flow::Exit(0)) => Ok(Flow::Exit(0)),
        Ok(Flow::Exit(rc)) => {
            session.set_last_rc(rc);
            Ok(Flow::Normal)
        }
        Ok(loop_flow) => Ok(loop_flow),
        Err(err) if err.is_interrupted() && session.cancel_token().is_cancelled() => Err(err),
        Err(err) => {
            if effective_output {
                session.set_output_enabled(true);
                session.write_output_line(&format!("{err}\nr({});", err.rc()));
                session.set_output_enabled(prev_output_enabled);
            }
            session.set_last_rc(err.rc());
            Ok(Flow::Normal)
        }
    }
}

fn exec_ado_brace_block(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    ctx: ExecCtx<'_>,
    line_number: usize,
    header: &str,
    body: &[crate::runtime::source::SourceItem],
    in_root_ado_file: bool,
) -> Result<Flow, SessionError> {
    let (prefixes, ver, rest) = peel_ado_prefixes(header);
    let rest = rest.trim();
    with_ado_version(session, ver, |session| {
        with_ado_prefixes(session, &prefixes, |session| {
            if rest.is_empty() {
                return exec_ado_item_slice(session, state, ctx, body, in_root_ado_file);
            }
            let (word, raw_tail) = split_first_word(rest);
            if word.eq_ignore_ascii_case("break") && raw_tail.trim().is_empty() {
                return exec_ado_item_slice(session, state, ctx, body, in_root_ado_file);
            }
            if word.eq_ignore_ascii_case("if") {
                let (cond_text, trail_pre, trail_ver) = split_cond_trailing_prefixes(raw_tail);
                let taken = eval_ado_condition(session, ctx, line_number, cond_text)?;
                let flow = if taken {
                    with_ado_version(session, trail_ver, |session| {
                        with_ado_prefixes(session, &trail_pre, |session| {
                            exec_ado_item_slice(session, state, ctx, body, in_root_ado_file)
                        })
                    })?
                } else {
                    Flow::Normal
                };
                // Set `else_skip` AFTER the branch finishes (matching `control_flow::exec_if_block`),
                // so any untaken `if` inside the branch or an included file never triggers `else`.
                session.set_else_skip(taken);
                return Ok(flow);
            }
            if word.eq_ignore_ascii_case("else") {
                if session.else_skip() {
                    return Ok(Flow::Normal);
                }
                let expanded_tail = expand_line(session, raw_tail)?;
                let tail = expanded_tail.trim();
                if tail.is_empty() {
                    return exec_ado_item_slice(session, state, ctx, body, in_root_ado_file);
                }
                let (next, cond) = split_first_word(tail);
                if next.eq_ignore_ascii_case("if") {
                    let (cond_text, trail_pre, trail_ver) = split_cond_trailing_prefixes(cond);
                    let taken = eval_ado_condition(session, ctx, line_number, cond_text)?;
                    let flow = if taken {
                        with_ado_version(session, trail_ver, |session| {
                            with_ado_prefixes(session, &trail_pre, |session| {
                                exec_ado_item_slice(session, state, ctx, body, in_root_ado_file)
                            })
                        })?
                    } else {
                        Flow::Normal
                    };
                    session.set_else_skip(taken);
                    return Ok(flow);
                }
                let (trailing_prefixes, trailing_ver, rem) = peel_ado_prefixes(tail);
                if (!trailing_prefixes.is_empty() || trailing_ver.is_some())
                    && rem.trim().is_empty()
                {
                    return with_ado_version(session, trailing_ver, |session| {
                        with_ado_prefixes(session, &trailing_prefixes, |session| {
                            exec_ado_item_slice(session, state, ctx, body, in_root_ado_file)
                        })
                    });
                }
                return Err(SessionError::syntax(format!(
                    "invalid else block `else {tail}`"
                )));
            }
            if word.eq_ignore_ascii_case("while") {
                let loop_ctx = ExecCtx {
                    loop_depth: ctx.loop_depth + 1,
                    ..ctx
                };
                while eval_ado_condition(session, ctx, line_number, raw_tail)? {
                    session.check_cancelled()?;
                    match exec_ado_item_slice(session, state, loop_ctx, body, in_root_ado_file)? {
                        Flow::Normal | Flow::LoopContinue => {}
                        Flow::LoopBreak => break,
                        exit @ Flow::Exit(_) => return Ok(exit),
                    }
                }
                return Ok(Flow::Normal);
            }
            // Fall back to `control_flow::exec_block` for other block kinds (`foreach`,
            // `forvalues`, `frame`).
            crate::runtime::control_flow::exec_block(session, ctx, rest, body)
        })
    })
}

/// Intercept single-line `if <cond> <cmd>` / `else <cmd>` / `else if <cond> <cmd>` whenever the
/// guarded statement needs `.ado`-loader dispatch (`include`, `findfile`, `program drop`,
/// `discard`, nested `if`, or `e`/`ex`/`exi`), recursively executing `<cmd>` through
/// `exec_ado_statement` and updating `else_skip` AFTER the branch completes.
fn try_exec_ado_single_line_if(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    source: &mut dyn crate::runtime::control_flow::ItemSource,
    ctx: ExecCtx<'_>,
    line_number: usize,
    trimmed: &str,
    in_root_ado_file: bool,
) -> Result<Option<Flow>, SessionError> {
    if !stmt_needs_ado_dispatch(trimmed) && !trimmed.contains(" e") {
        return Ok(None);
    }
    let (prefixes, ver, body) = peel_ado_prefixes(trimmed);
    let (word, rest) = split_first_word(body);
    if word.eq_ignore_ascii_case("if") {
        let (cond, is_brace, tail) = split_if_cond_and_tail(rest);
        if is_brace || tail.is_empty() {
            return Ok(None);
        }
        let tail_trimmed = tail.trim();
        let needs_recurse = stmt_needs_ado_dispatch(tail_trimmed)
            || split_first_word(peel_ado_prefixes(tail_trimmed).2)
                .0
                .eq_ignore_ascii_case("if");
        if !needs_recurse {
            return Ok(None);
        }
        let flow = with_ado_version(session, ver, |session| {
            with_ado_prefixes(session, &prefixes, |session| {
                let taken = eval_ado_condition(session, ctx, line_number, cond)?;
                let flow = if taken {
                    exec_ado_statement(
                        session,
                        state,
                        source,
                        ctx,
                        line_number,
                        tail_trimmed,
                        in_root_ado_file,
                    )?
                } else {
                    Flow::Normal
                };
                session.set_else_skip(taken);
                Ok(flow)
            })
        })?;
        return Ok(Some(flow));
    }
    if word.eq_ignore_ascii_case("else") {
        let tail = rest.trim();
        if tail.is_empty() {
            return Ok(None);
        }
        let (next, after_next) = split_first_word(tail);
        if next.eq_ignore_ascii_case("if") {
            let (cond, is_brace, cmd_tail) = split_if_cond_and_tail(after_next);
            if is_brace || cmd_tail.is_empty() {
                return Ok(None);
            }
            let cmd_trimmed = cmd_tail.trim();
            if !stmt_needs_ado_dispatch(cmd_trimmed)
                && !split_first_word(peel_ado_prefixes(cmd_trimmed).2)
                    .0
                    .eq_ignore_ascii_case("if")
            {
                return Ok(None);
            }
            let flow = with_ado_version(session, ver, |session| {
                with_ado_prefixes(session, &prefixes, |session| {
                    if session.else_skip() {
                        return Ok(Flow::Normal);
                    }
                    let taken = eval_ado_condition(session, ctx, line_number, cond)?;
                    let flow = if taken {
                        exec_ado_statement(
                            session,
                            state,
                            source,
                            ctx,
                            line_number,
                            cmd_trimmed,
                            in_root_ado_file,
                        )?
                    } else {
                        Flow::Normal
                    };
                    session.set_else_skip(taken);
                    Ok(flow)
                })
            })?;
            return Ok(Some(flow));
        }
        if stmt_needs_ado_dispatch(tail) {
            let flow = with_ado_version(session, ver, |session| {
                with_ado_prefixes(session, &prefixes, |session| {
                    if session.else_skip() {
                        return Ok(Flow::Normal);
                    }
                    exec_ado_statement(
                        session,
                        state,
                        source,
                        ctx,
                        line_number,
                        tail,
                        in_root_ado_file,
                    )
                })
            })?;
            return Ok(Some(flow));
        }
    }
    Ok(None)
}

fn split_first_word(s: &str) -> (&str, &str) {
    let trimmed = s.trim_start();
    let end = trimmed
        .find(|c: char| c.is_whitespace() || c == '(')
        .unwrap_or(trimmed.len());
    (&trimmed[..end], trimmed[end..].trim_start())
}

/// Parse `<filename>[, <opts>]` from an `include` statement after macro expansion.
/// Returns `(filename, use_adopath)`.
fn parse_include_args(expanded_rest: &str) -> Result<(String, bool), SessionError> {
    let trimmed = strip_trailing_comment(expanded_rest).trim();
    let (raw_file, after_file) = if let Some(inner) = trimmed.strip_prefix("`\"") {
        let end = inner
            .find("\"'")
            .ok_or_else(|| SessionError::syntax("unmatched compound quote in filename"))?;
        (&inner[..end], inner[end + 2..].trim_start())
    } else if let Some(inner) = trimmed.strip_prefix('"') {
        let end = inner
            .find('"')
            .ok_or_else(|| SessionError::syntax("unmatched quote in filename"))?;
        (&inner[..end], inner[end + 1..].trim_start())
    } else {
        let end = trimmed
            .find(|c: char| c.is_whitespace() || c == ',')
            .unwrap_or(trimmed.len());
        (&trimmed[..end], trimmed[end..].trim_start())
    };
    if raw_file.is_empty() {
        return Err(SessionError::syntax("include requires a filename"));
    }
    if after_file.is_empty() {
        return Ok((raw_file.to_string(), false));
    }
    let Some(opts) = after_file.strip_prefix(',') else {
        return Err(SessionError::syntax("include does not accept arguments"));
    };
    let mut use_adopath = false;
    for tok in opts.split_whitespace() {
        // Black-box Stata 19.5: `ado`..`adopath` is accepted once; duplicates, `a`, `ad`, or
        // other options return r(198).
        if !use_adopath && tok.len() >= 3 && "adopath".starts_with(tok) {
            use_adopath = true;
        } else {
            return Err(SessionError::option_not_allowed(tok));
        }
    }
    Ok((raw_file.to_string(), use_adopath))
}

/// Exact letter/digit/underscore subdirectory Stata 19.5 uses for `include <name>, adopath`:
/// preserves case (`X` -> `"X"`) and digits (`1` -> `"1"`), unlike `.ado` lookup's lowercasing.
fn include_letter_dir(name: &str) -> String {
    match name.chars().next() {
        Some(ch) if ch.is_ascii_alphanumeric() || ch == '_' => ch.to_string(),
        _ => "_".to_string(),
    }
}

/// Resolve `filename` for an `include <filename>[, adopath]` statement (black-box Stata 19.5):
/// appends `.do` when no extension is present, checks the current working directory first, and
/// only when `use_adopath` is set (stripping any leading `./`, rejecting other path separators)
/// searches `session`'s `adopath` entries in order (direct entry then exact-case letter subdir,
/// supporting both virtual FS and real FS with `WalkedDir` clean-room / `O_NOFOLLOW` checks and
/// `authorize_path`).
fn resolve_include_path(
    session: &StataSession,
    filename: &str,
    use_adopath: bool,
) -> Result<PathBuf, SessionError> {
    let mut candidate_name = filename.to_string();
    if Path::new(&candidate_name).extension().is_none() {
        candidate_name.push_str(".do");
    }
    if candidate_name.contains('\0') {
        return Err(SessionError::runtime(
            601,
            format!("file {candidate_name} not found"),
        ));
    }
    let cwd_path = session.lexical_path(&candidate_name);
    let cwd_exists = if session.is_virtual_fs() {
        session.fs_is_file(&cwd_path)
    } else {
        std::fs::symlink_metadata(&cwd_path).is_ok_and(|m| !m.is_dir())
    };
    if cwd_exists {
        return session.authorize_path(&cwd_path, PathAccess::Read);
    }
    if !use_adopath {
        return Err(SessionError::runtime(
            601,
            format!("file {} not found", cwd_path.display()),
        ));
    }
    // Black-box Stata 19.5: `./foo.mata, adopath` falls back to `adopath` for `foo.mata`.
    let search_name = candidate_name.strip_prefix("./").unwrap_or(&candidate_name);
    if search_name.contains(['/', '\\']) || search_name.is_empty() {
        return Err(SessionError::runtime(
            601,
            format!("file {} not found", cwd_path.display()),
        ));
    }
    let letter = include_letter_dir(search_name);
    if session.is_virtual_fs() {
        for dir in crate::runtime::ado_loader::ado_search_dirs(session) {
            let direct = dir.join(search_name);
            if session.fs_is_file(&direct) {
                return session.authorize_path(&direct, PathAccess::Read);
            }
            let sub = dir.join(&letter).join(search_name);
            if session.fs_is_file(&sub) {
                return session.authorize_path(&sub, PathAccess::Read);
            }
        }
        return Err(SessionError::runtime(
            601,
            format!("file {search_name} not found"),
        ));
    }
    for dir in open_ado_search_dirs(session) {
        if dir.open_file(search_name, &clean_room_source_check).is_ok() {
            let full = dir.display().join(search_name);
            return session.authorize_path(&full, PathAccess::Read);
        }
        if let Ok(sub) = dir.walk(Path::new(&letter), &clean_room_dir_check)
            && sub.open_file(search_name, &clean_room_source_check).is_ok()
        {
            let full = dir.display().join(&letter).join(search_name);
            return session.authorize_path(&full, PathAccess::Read);
        }
    }
    Err(SessionError::runtime(
        601,
        format!("file {search_name} not found"),
    ))
}

/// Execute an `include <target>[, adopath]` statement inside `run_ado_mata` (sharing the caller's
/// local macro frame and `.ado`-private Mata / helper-program scope without re-expanding macros
/// in the resolved path).
fn exec_ado_include(
    session: &mut StataSession,
    state: &mut AdoLoadState,
    rest: &str,
    depth: usize,
) -> Result<(), SessionError> {
    if depth > MAX_ADO_INCLUDE_DEPTH {
        return Err(SessionError::runtime(
            601,
            format!("include nesting depth exceeded {MAX_ADO_INCLUDE_DEPTH}"),
        ));
    }
    let expanded = expand_line(session, rest)?;
    let (filename, use_adopath) = parse_include_args(&expanded)?;
    let path = resolve_include_path(session, &filename, use_adopath)?;
    let bytes =
        crate::runtime::ado_loader::read_executable_source(session, &path).map_err(|err| {
            SessionError::runtime(
                603,
                format!("file {} could not be opened: {err}", path.display()),
            )
        })?;
    let source = crate::byte_text::bytes_to_text(&bytes).into_owned();
    let inc_source_name = path.display().to_string();
    // Black-box Stata 19.5: `exit` (rc 0) inside an `include`d file ends only the included file;
    // the enclosing `.ado` continues after `include`. Non-zero `exit N` returns `Err(r(N))`.
    let _ = exec_ado_source(
        session,
        state,
        &inc_source_name,
        &source,
        depth + 1,
        false,
        &[],
    )?;
    Ok(())
}

/// Peel interleaved `quietly`/`capture`/`noisily`/`break`/`nobreak` and `version N:` prefixes
/// from a top-level `.ado` or included-file statement.
fn peel_ado_prefixes(trimmed: &str) -> (Vec<PrefixKind>, Option<f64>, &str) {
    let mut prefixes = Vec::new();
    let mut version_override = None;
    let mut rest = trimmed.trim_start();
    loop {
        let (p, after) = peel_prefixes(rest);
        prefixes.extend(p.iter().copied());
        rest = after;
        if let Some((ver, Some(after_ver))) = split_version_stmt(rest) {
            version_override = Some(ver);
            rest = after_ver.trim_start();
            continue;
        }
        break;
    }
    (prefixes, version_override, rest)
}

fn parse_top_level_include(trimmed: &str) -> Option<(Vec<PrefixKind>, Option<f64>, &str)> {
    let (prefixes, ver, body) = peel_ado_prefixes(trimmed);
    let rest = body.strip_prefix("include")?;
    if rest.starts_with(char::is_whitespace) {
        Some((prefixes, ver, rest.trim_start()))
    } else {
        None
    }
}

fn is_program_header(trimmed: &str) -> bool {
    let mut words = trimmed.split_whitespace();
    let Some(first) = words.next() else {
        return false;
    };
    if !matches!(
        first,
        "pr" | "pro" | "prog" | "progr" | "progra" | "program"
    ) {
        return false;
    }
    let Some(second) = words.next() else {
        return false;
    };
    // Stata subcommands `drop`/`dir`/`list`/`version` are strictly lowercase; e.g.
    // `program List` defines a program named `List` (as in `require.ado`).
    if matches!(
        second,
        "drop" | "dir" | "l" | "li" | "lis" | "list" | "version"
    ) {
        return false;
    }
    let name_tok = if matches!(second, "de" | "def" | "defi" | "defin" | "define") {
        let Some(third) = words.next() else {
            return false;
        };
        third
    } else {
        second
    };
    let name = name_tok.split([',', ';']).next().unwrap_or("");
    !name.is_empty() && crate::runtime::source::is_valid_stata_name(name)
}

/// `.ado` scope and source tag for Mata code run from `ctx`.
fn run_options(session: &StataSession, ctx: ExecCtx<'_>, colon: bool) -> RunOptions {
    let scope = session.current_ado_file().map(ToString::to_string);
    let source_sha256 = match &scope {
        Some(key) => session.ado_file_sha256(key).map(ToString::to_string),
        None if ctx.source_name.to_ascii_lowercase().ends_with(".mata") => {
            crate::runtime::ado_loader::read_executable_source(session, Path::new(ctx.source_name))
                .ok()
                .map(|bytes| crate::runtime::ado_loader::source_sha256_hex(&bytes))
        }
        None => None,
    };
    RunOptions {
        abort_on_error: colon,
        scope,
        source_sha256,
    }
}

/// Run Mata source on the session's VM.
///
/// `src` is kernel byte text; the Mata compiler gets its exact bytes, so a byte that a macro
/// expanded into a string literal (`"`loc'"`) is that one byte in the Mata string. The source
/// is parsed once and run item by item (see [`run_parsed`]): `mata mlib` / `mata mosave` run in
/// the kernel's source-backed library registry, and every global definition is recorded there.
fn run_vm(session: &mut StataSession, src: &str, opts: &RunOptions) -> Result<(), MataError> {
    // Mata has files, globals and views of its own, all of which end the matter for repetitions of
    // a program on several threads.
    session
        .mata_may_change()
        .map_err(|err| MataError::host(1, err.to_string()))?;
    let bytes = crate::byte_text::text_to_bytes(src);
    let options = rustata_mata::parser::ParseOptions {
        old_date: session.has_old_dates(),
        ..Default::default()
    };
    let parsed = rustata_mata::parser::parse_program_recovering_with(&*bytes, options);
    let mut vm = MataVm::default();
    session.swap_mata_vm(&mut vm);
    preload_library_aggregates(session, &mut vm, &bytes);
    let result = run_parsed(session, &mut vm, &bytes, parsed, opts);
    session.swap_mata_vm(&mut vm);
    result
}

/// Map a Mata error to a statement error: an unresolved function that a compiled library seems to
/// provide is `r(199)` (compiled libraries are not executed). One that only might come from the
/// library of the running program stays `r(3499)`, which programs test for, and the message says so.
fn map_error(session: &StataSession, err: MataError) -> SessionError {
    match err {
        MataError::UnresolvedFunction(name) => match locate_mlib_provider(session, &name) {
            Some(lib) => {
                MataError::UnsupportedBinaryMlib(format!("{} (providing {name}())", lib.display()))
                    .into()
            }
            None => match library_beside(session, |package, program| package == program) {
                Some(lib) => {
                    let message = format!(
                        "{name}() not found; Rustata does not run the compiled Mata library {}",
                        lib.display()
                    );
                    SessionError::runtime(3499, message)
                }
                None => MataError::UnresolvedFunction(name).into(),
            },
        },
        err => err.into(),
    }
}

/// The compiled Mata library that seems to provide the unresolved function `name`: a `<name>.mo`
/// object file on the ado path (directory or letter subdirectory), or the library `lfoo.mlib` beside
/// the calling program if the function is `foo` or begins with `foo_`. What a compiled library holds
/// is never looked at, so only its name tells.
fn locate_mlib_provider(session: &StataSession, name: &str) -> Option<PathBuf> {
    let mo = format!("{name}.mo");
    if is_mata_name(name) {
        for dir in library_search_dirs(session, &letter_dir(name)) {
            // A Rustata source-backed `.mo` is not a compiled library.
            if let LibraryRead::Opaque(path) = read_library(session, &dir, &mo) {
                return Some(path);
            }
        }
    }
    library_beside(session, |package, _| is_function_of(name, package))
}

/// Whether the name of `function` begins with the name of `package` (in lowercase).
fn is_function_of(function: &str, package: &str) -> bool {
    let function = function.to_ascii_lowercase();
    let rest = function.strip_prefix(package);
    package.len() > 2 && rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
}

/// For code running in an `.ado` file, the first compiled library `l<package>.mlib` shipped beside
/// that file (its directory, the parent directory, or the `l/` subdirectory of either) for which
/// `belongs(package, program)` holds, both in lowercase. A library whose package was loaded from
/// readable sources does not count.
///
/// The trusted root of every `.mlib` read is the ado-path entry the `.ado` file lies in (never
/// a candidate's own parent): candidate directories are walked from that entry's descriptor
/// one `O_NOFOLLOW | O_DIRECTORY` component at a time, so a symlinked `l/` (or letter
/// directory) is refused before anything below it is listed or read, and candidates outside the
/// entry are never opened. Libraries inside a StataCorp installation directory are never
/// opened.
fn library_beside(session: &StataSession, belongs: impl Fn(&str, &str) -> bool) -> Option<PathBuf> {
    let ado = PathBuf::from(session.current_ado_file()?);
    let program = ado.file_stem()?.to_str()?.to_ascii_lowercase();
    let (entry, rel_dir) = ado_path_entry(session, ado.parent()?)?;
    let mut dirs = vec![rel_dir.clone(), rel_dir.join("l")];
    if let Some(parent) = rel_dir.parent() {
        dirs.push(parent.to_path_buf());
        dirs.push(parent.join("l"));
    }
    let index = library_index(session);
    for rel in dirs {
        let Ok(dir) = entry.walk(&rel, &crate::runtime::ado_loader::clean_room_dir_check) else {
            continue;
        };
        let files = directory_entries(&dir);
        for file in &files {
            let Some((stem, ext)) = file.rsplit_once('.') else {
                continue;
            };
            let lower = stem.to_ascii_lowercase();
            if ext.eq_ignore_ascii_case("mlib")
                && lower
                    .strip_prefix('l')
                    .is_some_and(|package| belongs(package, &program))
                && !index.names.contains(stem)
                && !files.contains(&format!("{stem}.{SOURCE_LIBRARY_EXT}"))
                && let LibraryRead::Opaque(path) = read_library(session, &dir, file)
            {
                return Some(path);
            }
        }
    }
    None
}

/// The opened ado-path entry holding directory `dir` (the most specific one when entries nest)
/// and `dir` relative to it. `dir` is a real path (as `.ado` provenance records it), so it is
/// matched against each entry's real path.
fn ado_path_entry(
    session: &StataSession,
    dir: &Path,
) -> Option<(crate::runtime::ado_loader::safe_open::WalkedDir, PathBuf)> {
    crate::runtime::ado_loader::open_ado_search_dirs(session)
        .into_iter()
        .filter_map(|entry| {
            let real = match entry.real_path() {
                Ok(Some(real)) => real,
                _ => std::fs::canonicalize(entry.display()).ok()?,
            };
            let rel = dir.strip_prefix(&real).ok()?.to_path_buf();
            Some((real.components().count(), entry, rel))
        })
        .max_by_key(|(depth, _, _)| *depth)
        .map(|(_, entry, rel)| (entry, rel))
}

// =============================================================================================
// Source-backed Mata libraries: `mata mlib`, `mata mosave`, autoload
// =============================================================================================
//
// Rustata never executes compiled Mata. `mata mosave` and `mata mlib create/add` therefore write
// Rustata's own SOURCE-BACKED formats, which start with [`LIBRARY_MAGIC`] followed by a JSON
// document holding each member's Mata source (a function, a struct, or a class with its
// methods), together with the struct and class definitions it refers to. Anything else with a
// `.mlib` / `.mo` name is an opaque compiled library (StataCorp's or a third party's): it is
// never indexed or executed, and a function it provides is `r(199)`
// ([`MataError::UnsupportedBinaryMlib`]).
//
// Black-box Stata 19.5 semantics reproduced here:
//
// - `mata mosave f() [, dir(path) replace complete]` writes `f.mo` (to the working directory by
//   default); calling `f()` once it is not in memory loads it from the ado-path (directory or
//   letter subdirectory) without any index. An existing file is `r(602)` without `replace`, an
//   unknown function `r(111)`, a missing directory `r(603)`, a malformed name `r(198)`.
// - `mata mlib create lname [, dir(path) replace size(#)]`: the name starts with a lowercase
//   `l` (at most 32 characters, no extension; otherwise `r(198)`; two names `r(101)`).
// - `mata mlib add lname fcn() ... [, dir(path) complete]` looks for the library in `dir()` only
//   (`r(601)` when absent): `*`/`?` wildcards match the functions, structs and classes in
//   memory, an unknown name is `r(111)`, a name twice in the list `r(602)`, a member already in
//   the library `r(110)`, a name without `()` `r(198)`.
// - `mata mlib index` rebuilds the list of libraries searched (the `l*.mlib` files of every
//   ado-path directory and its `l/` subdirectory). Libraries are indexed when a session starts
//   (here: when it first runs Mata), so a library created or extended later is searched only
//   after `mata mlib index`. `mata mlib query` lists the index.
//
// The registry survives `mata clear` on disk only: `mata clear` / `clear mata` / `clear all`
// forget the in-memory definitions (so `mata mlib add` of a cleared function is `r(111)`), and
// the next call autoloads it again from its library.

/// First line of every Rustata source-backed `.mlib` / `.mo` file.
pub(crate) const LIBRARY_MAGIC: &str = "RUSTATA-MATA-SOURCE-LIBRARY v1";
/// File extension for clean-room source-backed Mata libraries synthesized from `.mata` package
/// sources (so `ssc`/`net` installs never write `.mlib` files and never confuse host `stata-se`).
pub(crate) const SOURCE_LIBRARY_EXT: &str = "rustata-mlib";
/// `format` field of the JSON document after [`LIBRARY_MAGIC`].
const LIBRARY_FORMAT: &str = "rustata-mata-source-library";
/// `version` field of the JSON document after [`LIBRARY_MAGIC`].
const LIBRARY_VERSION: u32 = 1;
/// Generator version for statically synthesized `.rustata-mlib` source libraries.
const SOURCE_LIBRARY_GENERATOR_VERSION: u32 = 4;
/// Maximum item count for statically unrolled `foreach` loops during source-library extraction.
const MAX_STATIC_FOREACH_ITEMS: usize = 128;
/// Maximum nesting depth for statically unrolled `foreach` loops during source-library extraction.
const MAX_STATIC_FOREACH_DEPTH: usize = 4;
/// Hard ceiling on a synthesized source-backed library's serialized bytes (8 MiB).
const MAX_SOURCE_LIBRARY_BYTES: usize = 8 * 1024 * 1024;
/// Longest library or function name.
const MAX_MATA_NAME: usize = 32;

/// What a library member defines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum MemberKind {
    Function,
    Struct,
    Class,
}

/// One member of a source-backed library: its name, optional ordered aggregate references into
/// [`LibraryFile::support`], and the Mata source that defines it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct LibraryMember {
    name: String,
    kind: MemberKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    support: Vec<String>,
    source: String,
}

/// A source-backed `.mlib` (`kind = "mlib"`) or `.mo` (`kind = "mo"`) file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct LibraryFile {
    format: String,
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generator_version: Option<u32>,
    kind: String,
    name: String,
    /// Shared struct/class definitions referenced by [`LibraryMember::support`] so large
    /// aggregates are stored once per library instead of duplicated into every function member.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    support: BTreeMap<String, String>,
    members: Vec<LibraryMember>,
}

impl LibraryFile {
    fn new(kind: &str, name: &str, members: Vec<LibraryMember>) -> Self {
        Self {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: None,
            kind: kind.to_string(),
            name: name.to_string(),
            support: BTreeMap::new(),
            members,
        }
    }

    fn new_synthesized(
        name: &str,
        support: BTreeMap<String, String>,
        members: Vec<LibraryMember>,
    ) -> Self {
        Self {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(SOURCE_LIBRARY_GENERATOR_VERSION),
            kind: "mlib".to_string(),
            name: name.to_string(),
            support,
            members,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let json = serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string());
        format!("{LIBRARY_MAGIC}\n{json}\n").into_bytes()
    }

    fn to_compact_bytes(&self) -> Vec<u8> {
        let json = serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string());
        format!("{LIBRARY_MAGIC}\n{json}\n").into_bytes()
    }

    /// Parse a file that starts with [`LIBRARY_MAGIC`]; `None` when the document is malformed.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let rest = bytes.strip_prefix(LIBRARY_MAGIC.as_bytes())?;
        let lib: Self = serde_json::from_slice(rest).ok()?;
        (lib.format == LIBRARY_FORMAT && lib.version == LIBRARY_VERSION).then_some(lib)
    }
}

/// Assemble the full loadable Mata source for `member` by prepending any referenced aggregates
/// from `support` in dependency-first order.
fn assemble_member_source(member: &LibraryMember, support: &BTreeMap<String, String>) -> String {
    if member.support.is_empty() {
        return member.source.clone();
    }
    let mut parts: Vec<&str> = Vec::with_capacity(member.support.len() + 1);
    for dep in &member.support {
        if let Some(src) = support.get(dep) {
            parts.push(src.as_str());
        }
    }
    parts.push(member.source.as_str());
    parts.join("\n")
}

/// What a compiled-in-memory definition is.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DefKind {
    Function,
    Struct,
    Class,
    /// A method of the named class.
    Method(String),
}

/// A global Mata definition this session compiled, with its source text.
#[derive(Debug, Clone)]
struct Definition {
    kind: DefKind,
    source: String,
}

/// One indexed library member; shared aggregate definitions live in `support_table` (one `Arc`
/// per library file) so large classes are never duplicated in memory per function.
#[derive(Debug, Clone)]
struct IndexedMember {
    kind: MemberKind,
    source: String,
    support_refs: Vec<String>,
    support_table: Option<Arc<BTreeMap<String, String>>>,
    /// Index into [`LibraryIndex::stale_libraries`] when this member came from a stale
    /// `.rustata-mlib` (`generator_version < SOURCE_LIBRARY_GENERATOR_VERSION`).
    stale_lib_idx: Option<usize>,
}

impl IndexedMember {
    fn loadable_source(&self) -> String {
        if self.support_refs.is_empty() {
            return self.source.clone();
        }
        let Some(table) = &self.support_table else {
            return self.source.clone();
        };
        let mut parts: Vec<&str> = Vec::with_capacity(self.support_refs.len() + 1);
        for dep in &self.support_refs {
            if let Some(src) = table.get(dep) {
                parts.push(src.as_str());
            }
        }
        parts.push(self.source.as_str());
        parts.join("\n")
    }
}

/// Source files by name, and the library that they give.
type BuiltLibrary = (Vec<(String, Vec<u8>)>, Option<LibraryFile>);

/// A synthesized `.rustata-mlib` on disk created by an older generator version whose companion
/// `.mata` sources may contain definitions now extractable by the current generator.
#[derive(Debug, Clone)]
struct StaleSourceLibrary {
    lib_name: String,
    pkg_stem: String,
    ado_root_key: PathBuf,
}

/// The libraries `mata mlib index` found, flattened: member name -> indexed member.
/// The first library in search order providing a name wins.
#[derive(Debug, Default)]
pub(crate) struct LibraryIndex {
    members: BTreeMap<String, IndexedMember>,
    libraries: Vec<PathBuf>,
    stale_libraries: Vec<StaleSourceLibrary>,
    /// Libraries of the folders read so far. Black-box Stata 19.5: another one of the same name
    /// further back does not count at all.
    names: BTreeSet<String>,
    /// Compiled libraries without usable sources. They hide other compiled ones of their name.
    opaque: BTreeSet<String>,
}

impl LibraryIndex {
    /// Index the compiled library `lib_name` by its companion sources under `root`.
    fn add_compiled_library(
        &mut self,
        session: &StataSession,
        root: &WalkedDir,
        file: PathBuf,
        lib_name: &str,
    ) {
        if lib_name.len() < 2 || self.opaque.contains(lib_name) {
            return;
        }
        let sources = collect_stale_companion_sources(session, root, &lib_name[1..]);
        let mut builds = session.mata_libraries().builds.borrow_mut();
        if builds.get(&file).is_none_or(|(built, _)| *built != sources) {
            let refs: Vec<(&str, &[u8])> = (sources.iter())
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
                .collect();
            let build = build_source_library_bytes(lib_name, &refs, session.cancel_token()).ok();
            let library = build.and_then(|build| LibraryFile::parse(&build.bytes?));
            builds.insert(file.clone(), (sources, library));
        }
        match builds[&file].1.clone() {
            Some(library) => self.add_library(library, file, None),
            None => _ = self.opaque.insert(lib_name.to_string()),
        }
    }

    /// Index the members of `library` that no library before it has.
    fn add_library(&mut self, library: LibraryFile, file: PathBuf, stale_lib_idx: Option<usize>) {
        self.libraries.push(file);
        let support_table = (!library.support.is_empty()).then(|| Arc::new(library.support));
        for member in library.members {
            self.members
                .entry(member.name)
                .or_insert_with(|| IndexedMember {
                    kind: member.kind,
                    source: member.source,
                    support_refs: member.support,
                    support_table: support_table.clone(),
                    stale_lib_idx,
                });
        }
    }

    fn has_aggregates(&self) -> bool {
        self.members
            .values()
            .any(|m| m.kind != MemberKind::Function)
    }
}

/// Session state of the source-backed Mata library registry.
#[derive(Debug, Clone, Default)]
pub struct MataLibraryState {
    /// Global functions, structs, classes (and class methods, keyed `class::method`) compiled
    /// by this session since the last `mata clear`, with their source.
    definitions: BTreeMap<String, Definition>,
    /// The library index (`None` until first needed: the session's "startup" index).
    index: RefCell<Option<Arc<LibraryIndex>>>,
    /// Members lazily re-synthesized in memory from companion `.mata` sources for stale
    /// `.rustata-mlib` files (`generator_version < SOURCE_LIBRARY_GENERATOR_VERSION`), keyed
    /// with their owning `stale_lib_idx` so higher-priority `adopath` libraries always win even
    /// when a lower-priority stale library is refreshed first.
    refreshed_members: RefCell<BTreeMap<String, (usize, IndexedMember)>>,
    /// `(ado_root_key, lib_name)` pairs already re-synthesized for the current index epoch.
    refreshed_libraries: RefCell<BTreeSet<(PathBuf, String)>>,
    /// The sources of each compiled library and what they give, kept for the next index.
    builds: RefCell<BTreeMap<PathBuf, BuiltLibrary>>,
    /// SHA-256 of every library file this session wrote: under a restricted execution policy
    /// these (and admitted sources) are the only libraries that load.
    written: BTreeSet<String>,
    /// Library sources handed to the VM's autoloader since the registry last looked: their
    /// definitions are in memory now, so they count as compiled (`mata mlib add` takes them).
    autoloaded: RefCell<Vec<String>>,
}

impl MataLibraryState {
    /// `mata clear`: forget every in-memory definition (libraries on disk stay).
    pub(crate) fn forget_definitions(&mut self) {
        self.definitions.clear();
        self.autoloaded.get_mut().clear();
    }

    /// Drop the cached disk library index so newly installed or uninstalled source-backed
    /// libraries are discovered immediately on the next Mata lookup.
    pub(crate) fn invalidate_index(&mut self) {
        *self.index.get_mut() = None;
        self.refreshed_members.get_mut().clear();
        self.refreshed_libraries.get_mut().clear();
    }

    fn record(&mut self, key: String, definition: Definition) {
        self.definitions.insert(key, definition);
    }

    /// Record the definitions of the library sources the VM autoloaded.
    fn absorb_autoloaded(&mut self) {
        let sources = std::mem::take(self.autoloaded.get_mut());
        for source in sources {
            let Ok(program) = rustata_mata::parser::parse_program(source.as_bytes()) else {
                continue;
            };
            for item in &program.items {
                if let Some((key, def)) = definition_of(item, source.as_bytes()) {
                    self.record(key, def);
                }
            }
        }
    }

    /// Names `mata mlib add` / `mata mosave` can select (functions, structs, classes).
    fn member_names(&self) -> impl Iterator<Item = &str> {
        self.definitions
            .iter()
            .filter(|(_, def)| !matches!(def.kind, DefKind::Method(_)))
            .map(|(name, _)| name.as_str())
    }

    /// The source of struct or class `name` alone (a class with its methods).
    fn aggregate_source(&self, name: &str) -> Option<String> {
        let def = self.definitions.get(name)?;
        let mut source = def.source.clone();
        if def.kind == DefKind::Class {
            for method in self.definitions.values() {
                if method.kind == DefKind::Method(name.to_string()) {
                    source.push('\n');
                    source.push_str(&method.source);
                }
            }
        }
        Some(source)
    }

    /// Collect transitive struct/class dependencies of `root_name` in true dependency-first
    /// post-order (dependencies always precede dependents; cycles terminate deterministically).
    fn collect_support_names(&self, root_name: &str, root_source: &str) -> Vec<String> {
        fn dfs(
            state: &MataLibraryState,
            text: &str,
            visiting: &mut BTreeSet<String>,
            visited: &mut BTreeSet<String>,
            order: &mut Vec<String>,
        ) {
            for ident in identifiers(text.as_bytes()) {
                if visiting.contains(ident) || visited.contains(ident) {
                    continue;
                }
                let is_aggregate = state
                    .definitions
                    .get(ident)
                    .is_some_and(|d| matches!(d.kind, DefKind::Struct | DefKind::Class));
                if is_aggregate && let Some(src) = state.aggregate_source(ident) {
                    visiting.insert(ident.to_string());
                    dfs(state, &src, visiting, visited, order);
                    visiting.remove(ident);
                    visited.insert(ident.to_string());
                    order.push(ident.to_string());
                }
            }
        }
        let mut visiting = BTreeSet::from([root_name.to_string()]);
        let mut visited = BTreeSet::from([root_name.to_string()]);
        let mut order = Vec::new();
        dfs(self, root_source, &mut visiting, &mut visited, &mut order);
        order
    }

    /// The self-contained library member for in-memory definition `name`: the struct and
    /// class definitions it refers to (transitively, dependency-first), then its own source.
    fn member(&self, name: &str) -> Option<LibraryMember> {
        let def = self.definitions.get(name)?;
        let kind = match def.kind {
            DefKind::Function => MemberKind::Function,
            DefKind::Struct => MemberKind::Struct,
            DefKind::Class => MemberKind::Class,
            DefKind::Method(_) => return None,
        };
        let own = match kind {
            MemberKind::Function => def.source.clone(),
            MemberKind::Struct | MemberKind::Class => self.aggregate_source(name)?,
        };
        let support_names = self.collect_support_names(name, &own);
        let mut parts: Vec<String> = Vec::with_capacity(support_names.len() + 1);
        for dep in &support_names {
            if let Some(src) = self.aggregate_source(dep) {
                parts.push(src);
            }
        }
        parts.push(own);
        Some(LibraryMember {
            name: name.to_string(),
            kind,
            support: Vec::new(),
            source: parts.join("\n"),
        })
    }
}

/// The distinct identifiers (`[A-Za-z_][A-Za-z0-9_]*`) in `bytes`, in first-seen order.
fn identifiers(bytes: &[u8]) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if let Ok(ident) = std::str::from_utf8(&bytes[start..i])
                && seen.insert(ident)
            {
                out.push(ident);
            }
        } else if b.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// `true` for a valid Mata function / library name (`[A-Za-z_][A-Za-z0-9_]*`, at most 32
/// characters).
fn is_mata_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && name.len() <= MAX_MATA_NAME
}

/// The global definition `item` adds (`None` for statements and directives).
fn definition_of(item: &Item, bytes: &[u8]) -> Option<(String, Definition)> {
    let source = || {
        String::from_utf8_lossy(
            bytes
                .get(item.span.start.offset..item.span.end.offset)
                .unwrap_or_default(),
        )
        .into_owned()
    };
    let (key, kind) = match &item.kind {
        ItemKind::Function(def) => match &def.class {
            Some(class) => (
                format!("{}::{}", class.name, def.name.name),
                DefKind::Method(class.name.clone()),
            ),
            None => (def.name.name.clone(), DefKind::Function),
        },
        ItemKind::Struct(def) => (def.name.name.clone(), DefKind::Struct),
        ItemKind::Class(def) => (def.name.name.clone(), DefKind::Class),
        ItemKind::Directive(_) | ItemKind::Stmt(_) => return None,
    };
    Some((
        key,
        Definition {
            kind,
            source: source(),
        },
    ))
}

// ----- Reading library files -------------------------------------------------------------------

/// The outcome of opening a candidate library file.
enum LibraryRead {
    /// No such file.
    Missing,
    /// A Rustata source-backed library.
    Source(LibraryFile),
    /// A file that is not in Rustata's source-backed format: a compiled library.
    Opaque(PathBuf),
    /// Not readable here (a symlink or non-regular file, a clean-room or confinement refusal,
    /// a library not admitted under a restricted execution policy, a malformed document).
    Refused,
}

/// Open library candidate `file` in `dir` (a directory reached by a descriptor walk) without
/// following a symlink; the opened descriptor must pass the clean-room check before any byte is
/// read. Only the first bytes of a compiled library are read (enough to tell it is not
/// source-backed). Under a restricted execution policy a source-backed library loads only when
/// this session wrote it or it is an admitted source.
fn read_library(session: &StataSession, dir: &WalkedDir, file: &str) -> LibraryRead {
    use std::io::Read as _;
    let (mut opened, _) = match dir.open_file(file, &clean_room_source_check) {
        Ok(opened) => opened,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return LibraryRead::Missing,
        Err(_) => return LibraryRead::Refused,
    };
    let mut bytes = vec![0u8; LIBRARY_MAGIC.len()];
    if opened.read_exact(&mut bytes).is_err() || bytes != LIBRARY_MAGIC.as_bytes() {
        return LibraryRead::Opaque(dir.display().join(file));
    }
    if opened.read_to_end(&mut bytes).is_err() {
        return LibraryRead::Refused;
    }
    if let Some(policy) = session.execution_policy() {
        let sha = crate::runtime::ado_loader::source_sha256_hex(&bytes);
        let admitted = session.mata_libraries().written.contains(&sha)
            || policy
                .read_admitted(&dir.display().join(file))
                .is_ok_and(|admitted| admitted == bytes);
        if !admitted {
            return LibraryRead::Refused;
        }
    }
    LibraryFile::parse(&bytes).map_or(LibraryRead::Refused, LibraryRead::Source)
}

/// [`read_library`] for an explicit library path (`mata mlib add`): the path must be readable
/// under the session's workspace confinement.
fn read_library_at(session: &StataSession, path: &Path) -> LibraryRead {
    let Ok(authorized) = session.authorize_path(path, PathAccess::Read) else {
        return LibraryRead::Refused;
    };
    let (Some(parent), Some(file)) = (
        authorized.parent(),
        authorized.file_name().and_then(|f| f.to_str()),
    ) else {
        return LibraryRead::Refused;
    };
    match WalkedDir::open_base(parent) {
        Ok(dir) => read_library(session, &dir, file),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => LibraryRead::Missing,
        Err(_) => LibraryRead::Refused,
    }
}

/// File names in directory `dir` (a descriptor-walked directory).
fn directory_entries(dir: &WalkedDir) -> Vec<String> {
    if dir.is_virtual_builtin() {
        return Vec::new();
    }
    let listing = dir
        .real_path()
        .ok()
        .flatten()
        .unwrap_or_else(|| dir.display().to_path_buf());
    let Ok(entries) = std::fs::read_dir(&listing) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

fn walked_dir_key(dir: &WalkedDir) -> PathBuf {
    dir.real_path()
        .ok()
        .flatten()
        .unwrap_or_else(|| dir.display().to_path_buf())
}

/// Every ado-path directory and its letter subdirectory `letter`, in search order (each real
/// directory once).
fn library_search_dirs(session: &StataSession, letter: &str) -> Vec<WalkedDir> {
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut out = Vec::new();
    for dir in open_ado_search_dirs(session) {
        let nested = dir.walk(Path::new(letter), &clean_room_dir_check).ok();
        for walked in std::iter::once(dir).chain(nested) {
            if seen.insert(walked_dir_key(&walked)) {
                out.push(walked);
            }
        }
    }
    out
}

/// Build the library index: the source-backed `l*.mlib` and `l*.rustata-mlib` libraries of
/// every ado-path directory and its `l/` subdirectory (alphabetically within a directory).
/// A compiled library counts as the readable sources of its package in the same ado-path entry,
/// unless a source-backed one of its name lies beside it. The library itself is never read.
fn build_index(session: &StataSession) -> LibraryIndex {
    let mut index = LibraryIndex::default();
    let mut seen_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for root in open_ado_search_dirs(session) {
        let ado_root_key = walked_dir_key(&root);
        let nested = root.walk(Path::new("l"), &clean_room_dir_check).ok();
        for dir in std::iter::once(&root).chain(&nested) {
            if !seen_dirs.insert(walked_dir_key(dir)) {
                continue;
            }
            let files = directory_entries(dir);
            for file in &files {
                let ext = Path::new(&file).extension().and_then(|ext| ext.to_str());
                let is_source_ext = ext == Some(SOURCE_LIBRARY_EXT);
                let is_library = file.starts_with('l') && (ext == Some("mlib") || is_source_ext);
                if !is_library {
                    continue;
                }
                let stem = Path::new(file).file_stem().and_then(|stem| stem.to_str());
                let Some(stem) = stem.filter(|stem| !index.names.contains(*stem)) else {
                    continue;
                };
                let read = read_library(session, dir, file);
                if let LibraryRead::Opaque(_) = read {
                    if !files.contains(&format!("{stem}.{SOURCE_LIBRARY_EXT}")) {
                        let path = dir.display().join(file);
                        index.add_compiled_library(session, &root, path, stem);
                    }
                } else if let LibraryRead::Source(lib) = read
                    && lib.kind == "mlib"
                {
                    let stale_lib_idx = if is_source_ext
                        && lib.generator_version.unwrap_or(0) < SOURCE_LIBRARY_GENERATOR_VERSION
                        && let Some(pkg_stem) = lib.name.strip_prefix('l')
                        && !pkg_stem.is_empty()
                    {
                        let idx = index.stale_libraries.len();
                        index.stale_libraries.push(StaleSourceLibrary {
                            lib_name: lib.name.clone(),
                            pkg_stem: pkg_stem.to_string(),
                            ado_root_key: ado_root_key.clone(),
                        });
                        Some(idx)
                    } else {
                        None
                    };
                    index.add_library(lib, dir.display().join(file), stale_lib_idx);
                }
            }
            let paths = index.libraries.iter();
            let stems = paths.filter_map(|path| path.file_stem()?.to_str().map(str::to_string));
            index.names = stems.collect();
        }
    }
    index
}

/// Deterministic Rustata source-library stem (`l<pkg>`, at most [`MAX_MATA_NAME`] ASCII chars)
/// for a valid package name. Long package names (> 31 chars) reserve 9 trailing characters
/// (`_` + 8 hex chars of SHA-256) so distinct packages sharing a long prefix never collide.
#[must_use]
pub(crate) fn source_library_name(package_name: &str) -> String {
    let sanitized: String = package_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let stem = format!("l{sanitized}");
    if stem.len() <= MAX_MATA_NAME {
        return stem;
    }
    let digest = crate::runtime::ado_loader::source_sha256_hex(sanitized.as_bytes());
    let prefix_len = MAX_MATA_NAME - 9;
    format!("{}_{}", &stem[..prefix_len], &digest[..8])
}

/// Fatal static source-library build failure (always fails installation closed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SourceLibraryError {
    InvalidName(String),
    ExpansionBudgetExceeded(String),
    SizeLimitExceeded { bytes: usize, limit: usize },
    Cancelled,
}

impl std::fmt::Display for SourceLibraryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidName(msg) => write!(f, "{msg}"),
            Self::ExpansionBudgetExceeded(msg) => {
                write!(f, "static macro expansion budget exceeded ({msg})")
            }
            Self::SizeLimitExceeded { bytes, limit } => {
                write!(
                    f,
                    "synthesized source library size ({bytes} bytes) exceeds maximum ({limit} bytes)"
                )
            }
            Self::Cancelled => write!(f, "{}", crate::session::INTERRUPTED_MESSAGE),
        }
    }
}

/// Outcome of [`build_source_library_bytes`].
#[derive(Debug, Clone)]
pub(crate) struct SourceLibraryBuild {
    /// Serialized `RUSTATA-MATA-SOURCE-LIBRARY v1` bytes, or `None` when zero usable definitions
    /// were extracted.
    pub bytes: Option<Vec<u8>>,
    /// Number of strictly validated Mata library members serialized.
    pub definition_count: usize,
    /// Names of Mata definitions skipped because they depended on dynamic Stata macros, dropped
    /// aggregates, or failed strict Mata parsing.
    pub dropped_definitions: Vec<String>,
    /// Number of Mata blocks or `include`s skipped because they sat inside undecidable guards,
    /// loops, or unresolvable include targets.
    pub skipped_dynamic_blocks: usize,
}

/// Hard per-line expanded byte cap during static macro expansion (64 KiB).
const MAX_EXPANDED_LINE_BYTES: usize = 64 * 1024;
/// Hard cumulative expanded byte budget across one library build (16 MiB).
const MAX_EXPANDED_TOTAL_BYTES: usize = 16 * 1024 * 1024;
/// Hard cap on a static `if` guard condition evaluated at extract time (4 KiB).
const MAX_STATIC_COND_BYTES: usize = 4096;
/// Hard recursion depth cap for static `if` condition evaluation.
const MAX_STATIC_COND_DEPTH: usize = 32;
/// Hard nesting depth cap for nested `` `...`' `` macro references.
const MAX_MACRO_NEST_DEPTH: usize = 8;
/// Maximum nested intra-package `include` / `do` / `run` depth.
const MAX_STATIC_INCLUDE_DEPTH: usize = 8;
/// Hard ceiling on total file visits across `include` / `do` / `run` fan-out.
const MAX_STATIC_FILE_VISITS: usize = 512;
/// Hard ceiling on total outer Stata lines processed during one library build.
const MAX_STATIC_OUTER_LINES: usize = 200_000;
/// Emulated Stata version returned by `c(stata_version)`.
const EMULATED_STATA_VERSION: f64 = 19.5;
/// Default Stata `$S_level` (`c(level)`) in a clean library-build session.
const EMULATED_S_LEVEL: &str = "95";

fn emulated_stata_os() -> &'static str {
    if cfg!(target_os = "macos") {
        "MacOSX"
    } else if cfg!(target_os = "windows") {
        "Windows"
    } else {
        "Unix"
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LocalVal {
    Known(String),
    Dynamic,
}

#[derive(Debug, Default, Clone)]
struct LocalScope {
    vars: BTreeMap<String, LocalVal>,
    /// Literal prefixes of dynamically named locals (e.g. `` local po`i' ... `` -> `"po"`).
    dynamic_prefixes: BTreeSet<String>,
    /// True when a dynamic assignment used an unparseable or macro-led name (`` local `x' ... ``)
    /// or an unresolvable `include` ran.
    any_dynamic_name: bool,
    /// True after an external Stata command ran that could have set arbitrary caller locals via
    /// `c_local` (e.g. `ms_get_version`); never-assigned locals are treated as `Dynamic` rather
    /// than silently expanding to `""`.
    unknown_locals_are_dynamic: bool,
    /// True once outer Stata or top-level Mata may have changed `$S_level` (`global S_level`,
    /// `set level`, `macro drop`, `st_global(...)`, `stata(...)`, or an external command).
    s_level_dynamic: bool,
}

impl LocalScope {
    fn is_dynamic_name(&self, key: &str) -> bool {
        self.any_dynamic_name
            || self.unknown_locals_are_dynamic
            || self
                .dynamic_prefixes
                .iter()
                .any(|prefix| key.starts_with(prefix.as_str()))
    }

    fn invalidate_all_dynamic(&mut self) {
        self.any_dynamic_name = true;
        self.unknown_locals_are_dynamic = true;
        self.s_level_dynamic = true;
        for val in self.vars.values_mut() {
            *val = LocalVal::Dynamic;
        }
    }

    fn mark_dynamic_ident(&mut self, name: &str) {
        if is_stata_local_ident(name) {
            self.vars.insert(name.to_string(), LocalVal::Dynamic);
        }
    }

    fn mark_dynamic_token(&mut self, raw_token: &str) {
        let token = raw_token
            .strip_prefix("++")
            .or_else(|| raw_token.strip_prefix("--"))
            .unwrap_or(raw_token);
        if token.contains('`') {
            let prefix: String = token
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                .map(char::from)
                .collect();
            if prefix.is_empty() {
                self.invalidate_all_dynamic();
            } else {
                // Invalidate any previously known local whose name matches this dynamic prefix.
                for (k, val) in &mut self.vars {
                    if k.starts_with(prefix.as_str()) {
                        *val = LocalVal::Dynamic;
                    }
                }
                self.dynamic_prefixes.insert(prefix);
            }
        } else if is_stata_local_ident(token) {
            self.vars.insert(token.to_string(), LocalVal::Dynamic);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockExec {
    Active,
    Inactive,
    Dynamic,
}

#[derive(Debug, Clone, Copy)]
struct BlockFrame {
    exec: BlockExec,
    /// For `if` / `else if` frames, records whether an earlier branch in the chain statically
    /// evaluated true (`Some(true)`), false (`Some(false)`), or undecidable (`None`).
    if_outcome: Option<Option<bool>>,
    /// Saved `current_version` to restore when a `version N: { ... }` block closes.
    restore_version: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OuterStmtFlow {
    Continue,
    /// Active `continue` inside a statically unrolled `foreach`: advance to next iteration.
    ContinueLoop,
    /// Active `continue, break` inside a statically unrolled `foreach`: exit innermost loop.
    BreakLoop,
    /// Active `exit` terminated the current file.
    ExitFile,
    /// Dynamic `exit` / `continue` made execution of the remainder uncertain.
    DynamicRemainder,
}

struct ExtractedChunk {
    source: String,
    /// Byte spans in `source` whose logical lines referenced a dynamic macro outside comments.
    poisoned_ranges: Vec<(usize, usize)>,
}

enum StaticExtractEvent {
    BeginRoot {
        root_key: String,
        is_cycle_root: bool,
    },
    Chunk(ExtractedChunk),
    MataClear,
    MataDrop(Vec<String>),
}

struct StaticExtractCtx<'a> {
    files: &'a BTreeMap<String, (String, bool)>,
    remaining_budget: usize,
    total_file_visits: usize,
    total_outer_lines: usize,
    events: Vec<StaticExtractEvent>,
    skipped_dynamic_blocks: usize,
    reached_as_child: BTreeSet<String>,
    dynamic_parents: BTreeMap<String, BTreeSet<String>>,
    cancel: &'a crate::session::CancelToken,
}

/// Decode bytes as UTF-8 when valid, otherwise map each byte 1:1 as Latin-1 so string literals
/// in legacy `.mata` files are not corrupted into U+FFFD replacement characters.
fn decode_source_lossless(bytes: &[u8]) -> String {
    let text = match std::str::from_utf8(bytes) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(bytes.iter().map(|&b| char::from(b)).collect()),
    };
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Statically extract global Mata functions, structs, classes, and methods from one or more
/// pure-source `.mata` (or `*_source.sthlp`) files and serialize them into Rustata's
/// `RUSTATA-MATA-SOURCE-LIBRARY v1` JSON format (never executing arbitrary Stata/Mata code).
///
/// Only definitions that expand without unresolved dynamic macros and pass strict
/// [`rustata_mata::parser::parse_program`] validation are serialized. Shared structs/classes are
/// stored once in [`LibraryFile::support`] and referenced by name to prevent O(N*M) library
/// blowup.
pub(crate) fn build_source_library_bytes(
    lib_name: &str,
    sources: &[(&str, &[u8])],
    cancel: &crate::session::CancelToken,
) -> Result<SourceLibraryBuild, SourceLibraryError> {
    check_library_name(lib_name).map_err(|err| SourceLibraryError::InvalidName(err.to_string()))?;
    if cancel.is_cancelled() {
        return Err(SourceLibraryError::Cancelled);
    }
    if sources.is_empty() {
        return Ok(SourceLibraryBuild {
            bytes: None,
            definition_count: 0,
            dropped_definitions: Vec::new(),
            skipped_dynamic_blocks: 0,
        });
    }

    // Decode all files once and index by lowercased basename for intra-package `include`.
    let mut files: BTreeMap<String, (String, bool)> = BTreeMap::new();
    let mut all_keys: Vec<String> = Vec::with_capacity(sources.len());
    for (filename, raw_bytes) in sources {
        let basename = Path::new(filename)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(filename);
        let key = basename.to_ascii_lowercase();
        let is_mata_ext = Path::new(basename)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mata"));
        if !files.contains_key(&key) {
            all_keys.push(key.clone());
        }
        files.insert(key, (decode_source_lossless(raw_bytes), is_mata_ext));
    }
    all_keys.sort();

    // Detect files statically `include`d by another file in the same package (`parent -> child`),
    // so master build scripts (e.g. `ftools.mata`) establish authentic Stata `include` scope
    // while conditionally skipped children (inside inactive/dynamic branches) are NEVER extracted
    // unconditionally.
    let mut included_children: BTreeSet<String> = BTreeSet::new();
    let mut parents_of: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (key, (text, _)) in &files {
        for target in scan_static_includes(text) {
            if target != *key && files.contains_key(&target) {
                included_children.insert(target.clone());
                parents_of.entry(target).or_default().insert(key.clone());
            }
        }
    }

    let mut ctx = StaticExtractCtx {
        files: &files,
        remaining_budget: MAX_EXPANDED_TOTAL_BYTES,
        total_file_visits: 0,
        total_outer_lines: 0,
        events: Vec::new(),
        skipped_dynamic_blocks: 0,
        reached_as_child: BTreeSet::new(),
        dynamic_parents: BTreeMap::new(),
        cancel,
    };
    let mut visited_files: BTreeSet<String> = BTreeSet::new();
    for key in &all_keys {
        if included_children.contains(key) {
            continue;
        }
        let mut scope = LocalScope::default();
        let mut current_version = EMULATED_STATA_VERSION;
        let mut include_stack = Vec::new();
        ctx.events.push(StaticExtractEvent::BeginRoot {
            root_key: key.clone(),
            is_cycle_root: false,
        });
        extract_file_with_includes(
            key,
            &mut scope,
            &mut current_version,
            &mut include_stack,
            &mut visited_files,
            &mut ctx,
        )?;
    }
    // Genuine include-cycle recovery ONLY: visit an unvisited file ONLY when none of its
    // static ancestors was already visited (meaning it sits in an unrooted mutual include cycle
    // `A <-> B`, NOT in a false/dynamic branch of a visited parent).
    loop {
        let next_cycle_entry = all_keys.iter().find(|key| {
            !visited_files.contains(*key) && !has_visited_ancestor(key, &parents_of, &visited_files)
        });
        let Some(key) = next_cycle_entry.cloned() else {
            break;
        };
        let mut scope = LocalScope::default();
        let mut current_version = EMULATED_STATA_VERSION;
        let mut include_stack = Vec::new();
        ctx.events.push(StaticExtractEvent::BeginRoot {
            root_key: key.clone(),
            is_cycle_root: true,
        });
        extract_file_with_includes(
            &key,
            &mut scope,
            &mut current_version,
            &mut include_stack,
            &mut visited_files,
            &mut ctx,
        )?;
    }

    let mut state = MataLibraryState::default();
    let mut root_state = MataLibraryState::default();
    let mut dropped: BTreeSet<String> = BTreeSet::new();
    let mut dropped_aggregates: BTreeSet<String> = BTreeSet::new();
    let mut root_dropped_aggregates: BTreeSet<String> = BTreeSet::new();

    let flush_root = |accum: &mut MataLibraryState,
                      root: &mut MataLibraryState,
                      accum_dropped: &mut BTreeSet<String>,
                      root_dropped: &mut BTreeSet<String>| {
        for (k, v) in std::mem::take(&mut root.definitions) {
            accum.record(k, v);
        }
        accum_dropped.extend(std::mem::take(root_dropped));
    };

    let mut skip_current_root = false;
    for event in ctx.events {
        if cancel.is_cancelled() {
            return Err(SourceLibraryError::Cancelled);
        }
        let chunk = match event {
            StaticExtractEvent::BeginRoot {
                root_key,
                is_cycle_root,
            } => {
                if !skip_current_root {
                    flush_root(
                        &mut state,
                        &mut root_state,
                        &mut dropped_aggregates,
                        &mut root_dropped_aggregates,
                    );
                } else {
                    root_state.definitions.clear();
                    root_dropped_aggregates.clear();
                }
                // If this file was reached as a dynamic child (e.g. `do "`f'"`) of another root
                // file, skip its redundant standalone extraction so the parent's `$S_level` and
                // macro state governs its definitions.
                skip_current_root = !is_cycle_root
                    && has_unreached_ancestor(
                        &root_key,
                        &ctx.dynamic_parents,
                        &ctx.reached_as_child,
                    );
                continue;
            }
            _ if skip_current_root => continue,
            StaticExtractEvent::MataClear => {
                root_state.definitions.clear();
                root_dropped_aggregates.clear();
                continue;
            }
            StaticExtractEvent::MataDrop(patterns) => {
                apply_static_mata_drop(&mut root_state, &patterns, cancel)?;
                continue;
            }
            StaticExtractEvent::Chunk(chunk) => chunk,
        };
        let bytes = chunk.source.as_bytes();
        let parsed = rustata_mata::parser::parse_program_recovering(bytes);
        let err_ranges: Vec<(usize, usize)> = parsed
            .errors
            .iter()
            .map(|e| (e.span.start.offset, e.span.end.offset))
            .collect();
        let mut covered_err = vec![false; err_ranges.len()];
        let mut covered_poison = vec![false; chunk.poisoned_ranges.len()];

        for item in &parsed.program.items {
            if let ItemKind::Directive(dir) = &item.kind {
                let cmd = dir.command.to_ascii_lowercase();
                if cmd == "clear" {
                    root_state.definitions.clear();
                    root_dropped_aggregates.clear();
                } else if cmd == "drop" {
                    let pats = parse_mata_drop_patterns(&dir.text);
                    apply_static_mata_drop(&mut root_state, &pats, cancel)?;
                }
                continue;
            }
            let Some((key, def)) = definition_of(item, bytes) else {
                continue;
            };
            let span_start = item.span.start.offset;
            let span_end = item.span.end.offset;
            let mut overlaps_poison = false;
            for (idx, &(s, e)) in chunk.poisoned_ranges.iter().enumerate() {
                if span_start < e && s < span_end {
                    overlaps_poison = true;
                    covered_poison[idx] = true;
                }
            }
            let mut overlaps_err = false;
            for (idx, &(s, e)) in err_ranges.iter().enumerate() {
                if span_start <= e && s <= span_end {
                    overlaps_err = true;
                    covered_err[idx] = true;
                }
            }
            if overlaps_poison || overlaps_err {
                root_state.definitions.remove(&key);
                if matches!(def.kind, DefKind::Class | DefKind::Struct) {
                    root_dropped_aggregates.insert(key.clone());
                }
                dropped.insert(key);
                continue;
            }
            // Strict validation: every serialized item must parse cleanly on its own.
            let strict_ok = rustata_mata::parser::parse_program(def.source.as_bytes())
                .is_ok_and(|prog| prog.items.len() == 1);
            if !strict_ok {
                root_state.definitions.remove(&key);
                if matches!(def.kind, DefKind::Class | DefKind::Struct) {
                    root_dropped_aggregates.insert(key.clone());
                }
                dropped.insert(key);
                continue;
            }
            root_state.record(key, def);
        }

        // Recover names of broken definitions that failed so early they produced no AST item
        // (e.g. a broken `class PhGone` or `struct Broken` header), skipping harmless Mata
        // library-management directives like `mata mlib create ..., dir(...)` / `mata mlib index`.
        for (idx, &(s, e)) in err_ranges.iter().enumerate() {
            if covered_err[idx] || is_mata_directive_at_offset(&chunk.source, s) {
                continue;
            }
            if let Some((is_agg, name)) = guess_broken_def_name(&chunk.source, s, e) {
                if is_agg {
                    root_dropped_aggregates.insert(name.clone());
                }
                dropped.insert(name);
            } else {
                dropped.insert("<unparsed definition>".to_string());
            }
        }
        for (idx, &(s, e)) in chunk.poisoned_ranges.iter().enumerate() {
            if covered_poison[idx] || is_mata_directive_at_offset(&chunk.source, s) {
                continue;
            }
            if let Some((is_agg, name)) = guess_broken_def_name(&chunk.source, s, e) {
                if is_agg {
                    root_dropped_aggregates.insert(name.clone());
                }
                dropped.insert(name);
            }
        }
    }
    if !skip_current_root {
        flush_root(
            &mut state,
            &mut root_state,
            &mut dropped_aggregates,
            &mut root_dropped_aggregates,
        );
    }

    // Only keep aggregates in `dropped_aggregates` that do NOT have a clean replacement definition.
    dropped_aggregates.retain(|agg| {
        !state
            .definitions
            .get(agg)
            .is_some_and(|d| matches!(d.kind, DefKind::Struct | DefKind::Class))
    });

    // Remove orphan methods whose parent class was dropped.
    if !dropped_aggregates.is_empty() {
        let orphan_methods: Vec<String> = state
            .definitions
            .iter()
            .filter_map(|(k, d)| match &d.kind {
                DefKind::Method(class_name) if dropped_aggregates.contains(class_name) => {
                    Some(k.clone())
                }
                _ => None,
            })
            .collect();
        for key in orphan_methods {
            state.definitions.remove(&key);
            dropped.insert(key);
        }
    }

    let names: Vec<String> = state.member_names().map(str::to_string).collect();
    let mut shared_support: BTreeMap<String, String> = BTreeMap::new();
    let mut members: Vec<LibraryMember> = Vec::with_capacity(names.len());
    let mut validated_support: BTreeSet<String> = BTreeSet::new();

    for name in &names {
        let Some(def) = state.definitions.get(name) else {
            continue;
        };
        let kind = match def.kind {
            DefKind::Function => MemberKind::Function,
            DefKind::Struct => MemberKind::Struct,
            DefKind::Class => MemberKind::Class,
            DefKind::Method(_) => continue,
        };
        let Some(own) = (match kind {
            MemberKind::Function => Some(def.source.clone()),
            MemberKind::Struct | MemberKind::Class => state.aggregate_source(name),
        }) else {
            continue;
        };
        // Drop any member that directly references an aggregate (class/struct) that was dropped.
        if !dropped_aggregates.is_empty()
            && identifiers(own.as_bytes())
                .iter()
                .any(|id| dropped_aggregates.contains(*id))
        {
            dropped.insert(name.clone());
            continue;
        }
        // Strictly validate own source (important for classes whose methods were appended).
        if rustata_mata::parser::parse_program(own.as_bytes()).is_err() {
            dropped.insert(name.clone());
            continue;
        }
        let support_refs = state.collect_support_names(name, &own);
        let mut support_ok = true;
        for dep in &support_refs {
            if validated_support.contains(dep) {
                continue;
            }
            if let Some(src) = state.aggregate_source(dep)
                && !identifiers(src.as_bytes())
                    .iter()
                    .any(|id| dropped_aggregates.contains(*id))
                && rustata_mata::parser::parse_program(src.as_bytes()).is_ok()
            {
                shared_support.insert(dep.clone(), src);
                validated_support.insert(dep.clone());
            } else {
                support_ok = false;
                break;
            }
        }
        if !support_ok {
            dropped.insert(name.clone());
            continue;
        }
        members.push(LibraryMember {
            name: name.clone(),
            kind,
            support: support_refs,
            source: own,
        });
    }

    // Do not report a name as dropped if a clean definition of the same name was kept.
    let kept: BTreeSet<&str> = members.iter().map(|m| m.name.as_str()).collect();
    let dropped_definitions: Vec<String> = dropped
        .into_iter()
        .filter(|name| !kept.contains(name.as_str()))
        .collect();

    if members.is_empty() {
        return Ok(SourceLibraryBuild {
            bytes: None,
            definition_count: 0,
            dropped_definitions,
            skipped_dynamic_blocks: ctx.skipped_dynamic_blocks,
        });
    }
    let count = members.len();
    let lib = LibraryFile::new_synthesized(lib_name, shared_support, members);
    let bytes = lib.to_compact_bytes();
    if bytes.len() > MAX_SOURCE_LIBRARY_BYTES {
        return Err(SourceLibraryError::SizeLimitExceeded {
            bytes: bytes.len(),
            limit: MAX_SOURCE_LIBRARY_BYTES,
        });
    }
    Ok(SourceLibraryBuild {
        bytes: Some(bytes),
        definition_count: count,
        dropped_definitions,
        skipped_dynamic_blocks: ctx.skipped_dynamic_blocks,
    })
}

fn has_visited_ancestor(
    node: &str,
    parents_of: &BTreeMap<String, BTreeSet<String>>,
    visited_files: &BTreeSet<String>,
) -> bool {
    let mut seen: BTreeSet<&str> = BTreeSet::from([node]);
    let mut stack: Vec<&str> = vec![node];
    while let Some(cur) = stack.pop() {
        if let Some(parents) = parents_of.get(cur) {
            for p in parents {
                if visited_files.contains(p) {
                    return true;
                }
                if seen.insert(p.as_str()) {
                    stack.push(p.as_str());
                }
            }
        }
    }
    false
}

fn has_unreached_ancestor(
    node: &str,
    parents_of: &BTreeMap<String, BTreeSet<String>>,
    reached_as_child: &BTreeSet<String>,
) -> bool {
    let mut seen: BTreeSet<&str> = BTreeSet::from([node]);
    let mut stack: Vec<&str> = vec![node];
    while let Some(cur) = stack.pop() {
        if let Some(parents) = parents_of.get(cur) {
            for p in parents {
                if !reached_as_child.contains(p) {
                    return true;
                }
                if seen.insert(p.as_str()) {
                    stack.push(p.as_str());
                }
            }
        }
    }
    false
}

/// Best-effort recovery of a class/struct/function name from a chunk around a parse-error or
/// poisoned byte range that produced no AST item. Returns `(is_aggregate, name)`.
fn guess_broken_def_name(
    source: &str,
    span_start: usize,
    _span_end: usize,
) -> Option<(bool, String)> {
    let clamped = span_start.min(source.len());
    // Walk back to the nearest blank line or up to 6 lines before `span_start`.
    let prefix = &source[..clamped];
    let mut scan_start = 0usize;
    let mut newlines = 0usize;
    for (idx, b) in prefix.bytes().enumerate().rev() {
        if b == b'\n' {
            newlines += 1;
            if newlines > 6 {
                scan_start = idx + 1;
                break;
            }
        }
    }
    let scan_end = source[clamped..]
        .find('\n')
        .map_or(source.len(), |rel| clamped + rel);
    let window = &source[scan_start..scan_end];
    let mut best: Option<(bool, String)> = None;
    for line in window.lines() {
        let trimmed = strip_trailing_comment(line).trim();
        if let Some(rest) = trimmed
            .strip_prefix("class ")
            .or_else(|| trimmed.strip_prefix("struct "))
        {
            let name = rest
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            if is_mata_name(name) {
                best = Some((true, name.to_string()));
            }
        } else if let Some(paren) = trimmed.find('(') {
            let head = trimmed[..paren].trim_end();
            let candidate = head
                .rsplit(|c: char| c.is_whitespace() || c == '*')
                .next()
                .unwrap_or("");
            let fn_name = candidate.rsplit("::").next().unwrap_or(candidate);
            if is_mata_name(fn_name)
                && !matches!(fn_name, "if" | "for" | "while" | "return" | "pragma")
            {
                best = Some((false, candidate.to_string()));
            }
        }
    }
    best
}

fn parse_mata_drop_patterns(drop_text: &str) -> Vec<String> {
    let rest = drop_text
        .trim_start()
        .strip_prefix("drop")
        .unwrap_or(drop_text)
        .trim();
    rest.split_whitespace()
        .map(|tok| tok.trim_end_matches("()").trim_end_matches(';').to_string())
        .filter(|tok| !tok.is_empty())
        .collect()
}

fn apply_static_mata_drop(
    state: &mut MataLibraryState,
    patterns: &[String],
    cancel: &crate::session::CancelToken,
) -> Result<(), SourceLibraryError> {
    if patterns.is_empty() {
        return Ok(());
    }
    let mut dropped_classes: BTreeSet<String> = BTreeSet::new();
    let mut to_remove: Vec<String> = Vec::new();
    for (key, def) in &state.definitions {
        if cancel.is_cancelled() {
            return Err(SourceLibraryError::Cancelled);
        }
        let matches = patterns
            .iter()
            .any(|pat| crate::commands::glob_match(pat.as_bytes(), key.as_bytes()));
        if matches {
            if def.kind == DefKind::Class {
                dropped_classes.insert(key.clone());
            }
            to_remove.push(key.clone());
        }
    }
    for key in to_remove {
        state.definitions.remove(&key);
    }
    if !dropped_classes.is_empty() {
        state.definitions.retain(|_, def| match &def.kind {
            DefKind::Method(class_name) => !dropped_classes.contains(class_name),
            _ => true,
        });
    }
    Ok(())
}

/// True when `offset` inside a Mata chunk lies on a Mata library-management directive line
/// (`mata mlib ...`, `mata mosave ...`, `mata set ...`, `mata describe`, `mata query`,
/// `mata memory`, `mata clear`, `mata drop`) that is not a user function/struct/class definition.
fn is_mata_directive_at_offset(source: &str, offset: usize) -> bool {
    let clamped = offset.min(source.len());
    let line_start = source[..clamped].rfind('\n').map_or(0, |p| p + 1);
    let line_end = source[clamped..]
        .find('\n')
        .map_or(source.len(), |rel| clamped + rel);
    let line = source[line_start..line_end].trim_start();
    let lower = line.to_ascii_lowercase();
    lower.starts_with("mata ") || lower == "mata"
}

/// True when `text` contains an unescaped Stata global macro reference (`$NAME` or `${NAME}`).
fn contains_unescaped_dollar(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && bytes.get(i + 1) == Some(&b'$') {
            i += 2;
            continue;
        }
        if bytes[i] == b'$'
            && bytes
                .get(i + 1)
                .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'_' || b == b'{')
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Strip outer Stata comments (`//` line comment, `/* ... */` block comments, and `*` comment
/// lines) in authentic Stata order:
/// - `//` and `///` count ONLY at line start or immediately after ASCII whitespace, outside
///   `"..."` and nested `` `"..."' `` strings.
/// - `//` (outside `*` lines) terminates scanning BEFORE any `/*` later on that line can open a
///   block comment (e.g. `// see src/*.mata`).
/// - Leading `*` lines STILL allow `/* ... */` block comments and `///` line continuations to
///   span onto following lines (matching Stata's preprocessor pass), while staying marked with
///   leading `*` so the caller discards the entire comment (including any continued lines).
fn strip_stata_outer_comments(line: &str, in_comment: &mut bool) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;
    let mut in_string = false;
    let mut compound_depth = 0u32;
    let mut at_line_start = true;
    let mut in_star_comment = false;
    while i < bytes.len() {
        if *in_comment {
            if bytes[i..].starts_with(b"*/") {
                *in_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        let b = bytes[i];
        if at_line_start {
            if b.is_ascii_whitespace() {
                out.push(char::from(b));
                i += 1;
                continue;
            }
            at_line_start = false;
            if b == b'*' {
                in_star_comment = true;
                out.push('*');
                i += 1;
                continue;
            }
        }
        if !in_star_comment {
            if !in_string && bytes[i..].starts_with(b"`\"") {
                compound_depth += 1;
                out.push_str("`\"");
                i += 2;
                continue;
            }
            if compound_depth > 0 {
                if bytes[i..].starts_with(b"\"'") {
                    compound_depth -= 1;
                    out.push_str("\"'");
                    i += 2;
                } else {
                    let ch = line[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
                continue;
            }
            if in_string {
                let ch = line[i..].chars().next().unwrap();
                out.push(ch);
                if b == b'"' {
                    in_string = false;
                }
                i += ch.len_utf8();
                continue;
            }
        }
        let slash_boundary = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if slash_boundary && bytes[i..].starts_with(b"///") {
            // Preserve `///` continuation marker verbatim for outer continuation joining.
            out.push_str(&line[i..]);
            break;
        }
        if !in_star_comment && slash_boundary && bytes[i..].starts_with(b"//") {
            break;
        }
        if bytes[i..].starts_with(b"/*") {
            *in_comment = true;
            i += 2;
            continue;
        }
        if !in_star_comment && b == b'"' {
            in_string = true;
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Scan `text` for static intra-package `include` / `do` / `run` targets (including
/// single-line guarded `if (...) include/do/run "foo.mata"` / `else include/do/run "foo.mata"`,
/// and `findfile foo.mata` followed by `include/do/run "`r(fn)'"`).
fn scan_static_includes(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_comment = false;
    let mut last_findfile: Option<String> = None;
    for raw in text.lines() {
        let code = strip_stata_outer_comments(raw, &mut in_comment);
        let mut trimmed = code.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') || trimmed.starts_with("//") {
            continue;
        }
        while let Some(after) = trimmed.strip_prefix('}') {
            trimmed = after.trim_start();
        }
        if let Some(after_else) = strip_keyword(trimmed, "else") {
            trimmed = after_else.trim_start();
        }
        let (_, after_ver) = peel_version_prefix_chain(trimmed);
        let (_, mut body) = peel_prefixes(after_ver);
        if let Some(after_if) = strip_keyword(body, "if") {
            let (_, _, tail) = split_if_cond_and_tail(strip_trailing_comment(after_if).trim());
            let inner = tail.trim().trim_end_matches('}').trim();
            let (_, inner_after_ver) = peel_version_prefix_chain(inner);
            let (_, inner_body) = peel_prefixes(inner_after_ver);
            body = inner_body;
        }
        if let Some(found) = parse_findfile_target(body) {
            last_findfile = Some(found);
        } else if let Some((_, target)) = parse_child_file_target(body, last_findfile.as_deref()) {
            out.push(target);
        }
    }
    out
}

fn parse_findfile_target(body: &str) -> Option<String> {
    let mut parts = body.splitn(2, char::is_whitespace);
    if !parts.next()?.eq_ignore_ascii_case("findfile") {
        return None;
    }
    let rest = strip_trailing_comment(parts.next()?).trim();
    let before_comma = rest.split(',').next().unwrap_or(rest).trim();
    let unquoted = strip_outer_stata_quotes(before_comma).unwrap_or(before_comma);
    let token = unquoted.split_whitespace().next()?;
    let base = Path::new(token).file_name()?.to_str()?;
    (!base.is_empty() && !base.contains('`') && !contains_unescaped_dollar(base))
        .then(|| base.to_ascii_lowercase())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildFileKind {
    Include,
    DoOrRun,
}

fn child_file_stmt_kind(body: &str) -> Option<ChildFileKind> {
    let (kw, rest) = body.split_once(char::is_whitespace)?;
    let arg = rest.trim_start();
    // Avoid misclassifying bare Mata statements (`do { ... }`, `run = 1`, `run(x)`).
    if arg.is_empty()
        || arg.starts_with('{')
        || arg.starts_with('=')
        || arg.starts_with('(')
        || arg.starts_with(';')
        || arg.starts_with("++")
        || arg.starts_with("--")
    {
        return None;
    }
    match kw {
        "include" => Some(ChildFileKind::Include),
        "do" | "run" => Some(ChildFileKind::DoOrRun),
        _ => None,
    }
}

fn parse_child_file_target(
    body: &str,
    last_findfile: Option<&str>,
) -> Option<(ChildFileKind, String)> {
    let kind = child_file_stmt_kind(body)?;
    let (_, rest_raw) = body.split_once(char::is_whitespace)?;
    let rest = strip_trailing_comment(rest_raw).trim();
    let before_comma = rest.split(',').next().unwrap_or(rest).trim();
    // `do` / `run` may pass trailing positional arguments after the filename; isolate first arg.
    let first_arg = if before_comma.starts_with("`\"") {
        before_comma
            .find("\"'")
            .map_or(before_comma, |end| &before_comma[..end + 2])
    } else if let Some(after_q) = before_comma.strip_prefix('"') {
        after_q
            .find('"')
            .map_or(before_comma, |end| &before_comma[..end + 2])
    } else {
        before_comma.split_whitespace().next().unwrap_or("")
    };
    let unquoted = strip_outer_stata_quotes(first_arg)
        .unwrap_or(first_arg)
        .trim();
    if unquoted == "`r(fn)'" {
        return last_findfile.map(|f| (kind, f.to_string()));
    }
    if unquoted.contains('`') || contains_unescaped_dollar(unquoted) || unquoted.is_empty() {
        return None;
    }
    let base = Path::new(unquoted).file_name()?.to_str()?;
    (!base.is_empty()).then(|| (kind, base.to_ascii_lowercase()))
}

fn extract_file_with_includes(
    file_key: &str,
    scope: &mut LocalScope,
    current_version: &mut f64,
    include_stack: &mut Vec<String>,
    visited_files: &mut BTreeSet<String>,
    ctx: &mut StaticExtractCtx<'_>,
) -> Result<(), SourceLibraryError> {
    if ctx.cancel.is_cancelled() {
        return Err(SourceLibraryError::Cancelled);
    }
    ctx.total_file_visits += 1;
    if ctx.total_file_visits > MAX_STATIC_FILE_VISITS {
        return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
            "static include/do file visits exceeded {MAX_STATIC_FILE_VISITS}"
        )));
    }
    if include_stack.iter().any(|k| k == file_key) {
        return Ok(());
    }
    if include_stack.len() >= MAX_STATIC_INCLUDE_DEPTH {
        scope.invalidate_all_dynamic();
        ctx.skipped_dynamic_blocks += 1;
        return Ok(());
    }
    let Some((text, allow_bare_mata)) = ctx.files.get(file_key) else {
        scope.invalidate_all_dynamic();
        ctx.skipped_dynamic_blocks += 1;
        return Ok(());
    };
    if let Some(parent) = include_stack.last() {
        ctx.reached_as_child.insert(file_key.to_string());
        ctx.dynamic_parents
            .entry(file_key.to_string())
            .or_default()
            .insert(parent.clone());
    }
    visited_files.insert(file_key.to_string());
    include_stack.push(file_key.to_string());
    let res = extract_static_mata_chunks(
        text,
        *allow_bare_mata,
        scope,
        current_version,
        include_stack,
        visited_files,
        ctx,
    );
    include_stack.pop();
    res
}

fn effective_exec(stack: &[BlockFrame]) -> BlockExec {
    if stack.iter().any(|f| f.exec == BlockExec::Inactive) {
        BlockExec::Inactive
    } else if stack.iter().any(|f| f.exec == BlockExec::Dynamic) {
        BlockExec::Dynamic
    } else {
        BlockExec::Active
    }
}

/// Extract Mata source chunks from a `.mata` or `*_source.sthlp` file without executing any
/// Stata code:
/// - Tracks enclosing Stata `if`/`else`/`forvalues`/`foreach`/`while`/`quietly`/`noisily`/`capture`
///   brace blocks and evaluates common static guards (`c(stata_version)`, `c(version)`, `c(os)`).
/// - Evaluates `local` assignments accurately per branch (`Active`, `Inactive`, `Dynamic`).
/// - Resolves intra-package `include` (including `findfile` + `include "`r(fn)'"`).
/// - Extracts `mata:` ... `end` blocks, `mata { ... }` blocks, and one-line `mata:` definitions,
///   recording poisoned byte ranges for lines that reference dynamic macros outside comments.
/// - Falls back to bare `.mata` source when a `.mata` file contains no explicit `mata` blocks or
///   Stata `include`/`local`/`program` wrapper directives.
fn extract_static_mata_chunks(
    text: &str,
    allow_bare_mata: bool,
    scope: &mut LocalScope,
    current_version: &mut f64,
    include_stack: &mut Vec<String>,
    visited_files: &mut BTreeSet<String>,
    ctx: &mut StaticExtractCtx<'_>,
) -> Result<(), SourceLibraryError> {
    let initial_scope = allow_bare_mata.then(|| scope.clone());
    let mut saw_mata_block = false;
    let mut saw_stata_wrapper = false;
    let mut last_findfile: Option<String> = None;
    let _ = extract_static_mata_chunks_inner(
        text,
        BlockExec::Active,
        0,
        scope,
        current_version,
        &mut last_findfile,
        include_stack,
        visited_files,
        ctx,
        &mut saw_mata_block,
        &mut saw_stata_wrapper,
    )?;

    if !saw_mata_block && !saw_stata_wrapper && allow_bare_mata {
        let raw_lines: Vec<&str> = text.lines().collect();
        let joined = join_continuations(&raw_lines);
        let mut bare_scope = initial_scope.unwrap_or_else(|| scope.clone());
        let chunk = expand_mata_logical_lines(
            &joined,
            &mut bare_scope,
            *current_version,
            &mut ctx.remaining_budget,
            ctx.cancel,
        )?;
        let parsed_bare = rustata_mata::parser::parse_program_recovering(chunk.source.as_bytes());
        let looks_like_bare_mata = parsed_bare
            .program
            .items
            .iter()
            .any(|it| definition_of(it, chunk.source.as_bytes()).is_some());
        if looks_like_bare_mata {
            *scope = bare_scope;
            if !chunk.source.trim().is_empty() {
                ctx.events.push(StaticExtractEvent::Chunk(chunk));
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extract_static_mata_chunks_inner(
    text: &str,
    initial_exec: BlockExec,
    foreach_depth: usize,
    scope: &mut LocalScope,
    current_version: &mut f64,
    last_findfile: &mut Option<String>,
    include_stack: &mut Vec<String>,
    visited_files: &mut BTreeSet<String>,
    ctx: &mut StaticExtractCtx<'_>,
    saw_mata_block: &mut bool,
    saw_stata_wrapper: &mut bool,
) -> Result<OuterStmtFlow, SourceLibraryError> {
    let raw_lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut in_comment = false;
    let mut block_stack: Vec<BlockFrame> = Vec::new();
    let mut last_closed_if: Option<Option<bool>> = None;
    let mut rest_of_file_dynamic = initial_exec == BlockExec::Dynamic;
    let in_static_foreach = foreach_depth > 0;
    let mut exit_flow = OuterStmtFlow::Continue;

    let current_exec = |stack: &[BlockFrame], file_dyn: bool| -> BlockExec {
        if initial_exec == BlockExec::Inactive {
            return BlockExec::Inactive;
        }
        match effective_exec(stack) {
            BlockExec::Inactive => BlockExec::Inactive,
            BlockExec::Dynamic => BlockExec::Dynamic,
            BlockExec::Active if file_dyn => BlockExec::Dynamic,
            BlockExec::Active => BlockExec::Active,
        }
    };

    while i < raw_lines.len() {
        if ctx.cancel.is_cancelled() {
            return Err(SourceLibraryError::Cancelled);
        }
        ctx.total_outer_lines += 1;
        if ctx.total_outer_lines > MAX_STATIC_OUTER_LINES {
            return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                "static outer line count exceeded {MAX_STATIC_OUTER_LINES}"
            )));
        }
        let line = raw_lines[i];
        i += 1;
        let mut code = strip_stata_outer_comments(line, &mut in_comment);
        // Join Stata `///` continuation lines for outer Stata control/local lines.
        while !in_comment && has_stata_line_continuation(&code) && i < raw_lines.len() {
            ctx.total_outer_lines += 1;
            if ctx.total_outer_lines > MAX_STATIC_OUTER_LINES {
                return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                    "static outer line count exceeded {MAX_STATIC_OUTER_LINES}"
                )));
            }
            if code.len() > MAX_EXPANDED_LINE_BYTES {
                return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                    "continued outer line exceeded {MAX_EXPANDED_LINE_BYTES} bytes"
                )));
            }
            let trimmed_end = strip_stata_continuation(&code);
            let next_raw = raw_lines[i];
            i += 1;
            let next_code = strip_stata_outer_comments(next_raw, &mut in_comment);
            code = format!("{trimmed_end} {next_code}");
        }
        if code.len() > MAX_EXPANDED_LINE_BYTES {
            return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                "outer line length ({} bytes) exceeded {MAX_EXPANDED_LINE_BYTES} bytes",
                code.len()
            )));
        }
        let mut trimmed = code.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') || trimmed.starts_with("//") {
            continue;
        }
        // Ignore SMCL markup lines in `*_source.sthlp` files (e.g. `{smcl}`, `{* ...}`).
        if is_smcl_line(trimmed) {
            continue;
        }

        // Peel any leading closing braces `}` (e.g. `}` or `} else {` or `} else if (...) {`).
        while let Some(after_close) = trimmed.strip_prefix('}') {
            if let Some(frame) = block_stack.pop() {
                last_closed_if = frame.if_outcome;
                if let Some(prev_ver) = frame.restore_version {
                    *current_version = prev_ver;
                }
            } else {
                last_closed_if = None;
            }
            trimmed = after_close.trim_start();
        }
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }

        // Handle `else` / `else if` immediately following a closed `if` block.
        if let Some(after_else) = strip_keyword(trimmed, "else") {
            let prior = last_closed_if.take();
            let parent_exec = current_exec(&block_stack, rest_of_file_dynamic);
            let rest_else = after_else.trim_start();
            let flow = if let Some(after_if) = strip_keyword(rest_else, "if") {
                handle_if_statement(
                    after_if,
                    prior,
                    parent_exec,
                    in_static_foreach,
                    &mut block_stack,
                    &mut last_closed_if,
                    scope,
                    current_version,
                    last_findfile,
                    include_stack,
                    visited_files,
                    ctx,
                    saw_mata_block,
                    saw_stata_wrapper,
                )?
            } else if let Some(after_open) =
                strip_trailing_comment(rest_else).trim().strip_prefix('{')
            {
                let (exec, outcome) = match (parent_exec, prior) {
                    (BlockExec::Inactive, _) | (_, Some(Some(true))) => {
                        (BlockExec::Inactive, Some(Some(true)))
                    }
                    (BlockExec::Active, Some(Some(false))) => (BlockExec::Active, Some(Some(true))),
                    _ => (BlockExec::Dynamic, Some(None)),
                };
                handle_opened_brace_block(
                    after_open,
                    BlockFrame {
                        exec,
                        if_outcome: outcome,
                        restore_version: None,
                    },
                    in_static_foreach,
                    &mut block_stack,
                    &mut last_closed_if,
                    scope,
                    current_version,
                    last_findfile,
                    include_stack,
                    visited_files,
                    ctx,
                    saw_mata_block,
                    saw_stata_wrapper,
                )?
            } else if !rest_else.is_empty() {
                let exec = match (parent_exec, prior) {
                    (BlockExec::Inactive, _) | (_, Some(Some(true))) => BlockExec::Inactive,
                    (BlockExec::Active, Some(Some(false))) => BlockExec::Active,
                    _ => BlockExec::Dynamic,
                };
                execute_single_outer_stmt(
                    rest_else,
                    exec,
                    in_static_foreach,
                    scope,
                    current_version,
                    last_findfile,
                    include_stack,
                    visited_files,
                    ctx,
                    saw_mata_block,
                    saw_stata_wrapper,
                )?
            } else {
                OuterStmtFlow::Continue
            };
            match flow {
                OuterStmtFlow::Continue => {}
                OuterStmtFlow::ContinueLoop
                | OuterStmtFlow::BreakLoop
                | OuterStmtFlow::ExitFile => {
                    exit_flow = flow;
                    break;
                }
                OuterStmtFlow::DynamicRemainder => rest_of_file_dynamic = true,
            }
            continue;
        }

        // Skip `program ... end` definitions completely (tracking nested mata blocks inside).
        if is_program_header(trimmed) {
            *saw_stata_wrapper = true;
            last_closed_if = None;
            let mut depth = 0usize;
            while i < raw_lines.len() {
                let inner = strip_stata_outer_comments(raw_lines[i], &mut in_comment);
                i += 1;
                let t = inner.trim();
                let closes = if depth == 0 {
                    t.eq_ignore_ascii_case("end") || t.eq_ignore_ascii_case("end;")
                } else {
                    is_block_end(t)
                };
                if closes {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                } else if prefixed_block_opener(t).is_some() {
                    depth += 1;
                }
            }
            continue;
        }

        // Peel any leading `version N:` prefix (`version 15: set level 90`, `version 15: if ...`,
        // `version 15: mata:`, `version 15: { ... }`), scoping the version change to this command
        // or its opened brace block.
        let parent_exec = current_exec(&block_stack, rest_of_file_dynamic);
        let (line_ver_prefix, active_trimmed) = peel_version_prefix_chain(trimmed);
        let version_restore = if let Some(ver) = line_ver_prefix {
            *saw_stata_wrapper = true;
            if active_trimmed.is_empty() {
                continue;
            }
            if parent_exec == BlockExec::Active {
                let saved = *current_version;
                *current_version = ver;
                Some((saved, block_stack.len()))
            } else {
                None
            }
        } else {
            None
        };

        let line_flow = (|| -> Result<OuterStmtFlow, SourceLibraryError> {
            // Multi-line `mata` / `mata:` ... `end` block.
            if prefixed_block_opener(active_trimmed).is_some() {
                *saw_mata_block = true;
                last_closed_if = None;
                let mut block_lines: Vec<&str> = Vec::new();
                let mut closing_pad: Option<String> = None;
                let mut mata_comment_depth = 0u32;
                while i < raw_lines.len() {
                    let inner = raw_lines[i];
                    i += 1;
                    let depth_before = mata_comment_depth;
                    let code = scan_mata_comment_line(inner, &mut mata_comment_depth);
                    if is_block_end(&code) {
                        if depth_before > 0 {
                            closing_pad = Some("*/".repeat(depth_before as usize));
                        }
                        if mata_comment_depth > 0 {
                            in_comment = true;
                        }
                        break;
                    }
                    block_lines.push(inner);
                }
                if let Some(pad) = closing_pad.as_deref() {
                    block_lines.push(pad);
                }
                match parent_exec {
                    BlockExec::Active => {
                        let joined = join_continuations(&block_lines);
                        let chunk = expand_mata_logical_lines(
                            &joined,
                            scope,
                            *current_version,
                            &mut ctx.remaining_budget,
                            ctx.cancel,
                        )?;
                        if !chunk.source.trim().is_empty() {
                            ctx.events.push(StaticExtractEvent::Chunk(chunk));
                        }
                    }
                    BlockExec::Inactive => {}
                    BlockExec::Dynamic => {
                        record_mata_side_effects_in_lines(&block_lines, scope);
                        ctx.skipped_dynamic_blocks += 1;
                    }
                }
                return Ok(OuterStmtFlow::Continue);
            }

            // Brace-delimited `mata { ... }` or `mata <header> { ... }` block.
            if let Some((_, mut brace_depth)) = prefixed_brace_opener(active_trimmed) {
                *saw_mata_block = true;
                last_closed_if = None;
                let mut raw_block = String::from(active_trimmed);
                let mut in_mata_comment = false;
                while brace_depth > 0 && i < raw_lines.len() {
                    if ctx.cancel.is_cancelled() {
                        return Err(SourceLibraryError::Cancelled);
                    }
                    ctx.total_outer_lines += 1;
                    if ctx.total_outer_lines > MAX_STATIC_OUTER_LINES {
                        return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                            "static outer line count exceeded {MAX_STATIC_OUTER_LINES}"
                        )));
                    }
                    let inner = raw_lines[i];
                    i += 1;
                    raw_block.push('\n');
                    raw_block.push_str(inner);
                    let delta = mata_brace_delta(inner, &mut in_mata_comment);
                    brace_depth = brace_depth.saturating_add_signed(delta as isize);
                }
                let body = brace_block_mata_source(&raw_block);
                let lines: Vec<&str> = body.lines().collect();
                match parent_exec {
                    BlockExec::Active => {
                        let joined = join_continuations(&lines);
                        let chunk = expand_mata_logical_lines(
                            &joined,
                            scope,
                            *current_version,
                            &mut ctx.remaining_budget,
                            ctx.cancel,
                        )?;
                        if !chunk.source.trim().is_empty() {
                            ctx.events.push(StaticExtractEvent::Chunk(chunk));
                        }
                    }
                    BlockExec::Inactive => {}
                    BlockExec::Dynamic => {
                        record_mata_side_effects_in_lines(&lines, scope);
                        ctx.skipped_dynamic_blocks += 1;
                    }
                }
                return Ok(OuterStmtFlow::Continue);
            }

            // Multi-line `mata <header>\n{ ... }` block where `{` begins on a following line.
            if is_mata_header_candidate(active_trimmed) && mata_header_expects_brace(active_trimmed)
            {
                let mut peek = i;
                while peek < raw_lines.len() {
                    let pt = raw_lines[peek].trim();
                    if pt.is_empty()
                        || pt.starts_with("//")
                        || pt.starts_with('*')
                        || is_smcl_line(pt)
                    {
                        peek += 1;
                        continue;
                    }
                    break;
                }
                if peek < raw_lines.len() && raw_lines[peek].trim_start().starts_with('{') {
                    *saw_mata_block = true;
                    last_closed_if = None;
                    let brace_line = raw_lines[peek].trim_start();
                    let mut raw_block = format!("{active_trimmed} {brace_line}");
                    let mut in_mata_comment = false;
                    let mut brace_depth =
                        usize::try_from(mata_brace_delta(brace_line, &mut in_mata_comment))
                            .unwrap_or(0);
                    i = peek + 1;
                    while brace_depth > 0 && i < raw_lines.len() {
                        if ctx.cancel.is_cancelled() {
                            return Err(SourceLibraryError::Cancelled);
                        }
                        ctx.total_outer_lines += 1;
                        if ctx.total_outer_lines > MAX_STATIC_OUTER_LINES {
                            return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                                "static outer line count exceeded {MAX_STATIC_OUTER_LINES}"
                            )));
                        }
                        let inner = raw_lines[i];
                        i += 1;
                        raw_block.push('\n');
                        raw_block.push_str(inner);
                        let delta = mata_brace_delta(inner, &mut in_mata_comment);
                        brace_depth = brace_depth.saturating_add_signed(delta as isize);
                    }
                    let body = brace_block_mata_source(&raw_block);
                    let lines: Vec<&str> = body.lines().collect();
                    match parent_exec {
                        BlockExec::Active => {
                            let joined = join_continuations(&lines);
                            let chunk = expand_mata_logical_lines(
                                &joined,
                                scope,
                                *current_version,
                                &mut ctx.remaining_budget,
                                ctx.cancel,
                            )?;
                            if !chunk.source.trim().is_empty() {
                                ctx.events.push(StaticExtractEvent::Chunk(chunk));
                            }
                        }
                        BlockExec::Inactive => {}
                        BlockExec::Dynamic => {
                            record_mata_side_effects_in_lines(&lines, scope);
                            ctx.skipped_dynamic_blocks += 1;
                        }
                    }
                    return Ok(OuterStmtFlow::Continue);
                }
            }

            let (_, peeled) = peel_prefixes(active_trimmed);

            // `if ...` block or single-line guarded statement.
            if let Some(after_if) = strip_keyword(peeled, "if") {
                last_closed_if = None;
                return handle_if_statement(
                    after_if,
                    None,
                    parent_exec,
                    in_static_foreach,
                    &mut block_stack,
                    &mut last_closed_if,
                    scope,
                    current_version,
                    last_findfile,
                    include_stack,
                    visited_files,
                    ctx,
                    saw_mata_block,
                    saw_stata_wrapper,
                );
            }

            // Loops: statically unroll bounded `foreach <v> in ...` and `foreach <v> of local ...`
            // in `Active` branches; all other loops (`forvalues`, `while`, dynamic/oversize
            // `foreach`) fall back conservatively to `Dynamic`.
            if is_loop_opener(peeled) {
                last_closed_if = None;
                let peeled_clean = strip_trailing_comment(peeled);
                if let Some(open_pos) = find_outer_open_brace(peeled_clean) {
                    let after_open = &peeled_clean[open_pos + 1..];
                    if parent_exec == BlockExec::Active
                        && foreach_depth < MAX_STATIC_FOREACH_DEPTH
                        && let Some((var_name, items)) = parse_static_foreach(
                            peeled_clean[..open_pos].trim(),
                            scope,
                            *current_version,
                            ctx,
                        )?
                        && let Some(body_text) = collect_static_brace_body(
                            &raw_lines,
                            &mut i,
                            after_open,
                            &mut in_comment,
                        )
                    {
                        *saw_stata_wrapper = true;
                        for item in items {
                            if ctx.cancel.is_cancelled() {
                                return Err(SourceLibraryError::Cancelled);
                            }
                            scope.vars.insert(var_name.clone(), LocalVal::Known(item));
                            let iter_flow = extract_static_mata_chunks_inner(
                                &body_text,
                                BlockExec::Active,
                                foreach_depth + 1,
                                scope,
                                current_version,
                                last_findfile,
                                include_stack,
                                visited_files,
                                ctx,
                                saw_mata_block,
                                saw_stata_wrapper,
                            )?;
                            match iter_flow {
                                OuterStmtFlow::Continue | OuterStmtFlow::ContinueLoop => {}
                                OuterStmtFlow::BreakLoop => break,
                                OuterStmtFlow::ExitFile => return Ok(OuterStmtFlow::ExitFile),
                                OuterStmtFlow::DynamicRemainder => {
                                    scope.mark_dynamic_ident(&var_name);
                                    let _ = extract_static_mata_chunks_inner(
                                        &body_text,
                                        BlockExec::Dynamic,
                                        foreach_depth + 1,
                                        scope,
                                        current_version,
                                        last_findfile,
                                        include_stack,
                                        visited_files,
                                        ctx,
                                        saw_mata_block,
                                        saw_stata_wrapper,
                                    )?;
                                    return Ok(OuterStmtFlow::DynamicRemainder);
                                }
                            }
                        }
                        // Stata clears the `foreach` loop local on loop exit (including 0-trip
                        // loops and `continue, break`).
                        scope.vars.insert(var_name, LocalVal::Known(String::new()));
                        return Ok(OuterStmtFlow::Continue);
                    }
                    let exec = if parent_exec == BlockExec::Inactive {
                        BlockExec::Inactive
                    } else {
                        if let Some(loop_var) =
                            loop_opener_var_name(peeled_clean[..open_pos].trim())
                        {
                            scope.mark_dynamic_ident(loop_var);
                        }
                        BlockExec::Dynamic
                    };
                    return handle_opened_brace_block(
                        after_open,
                        BlockFrame {
                            exec,
                            if_outcome: None,
                            restore_version: None,
                        },
                        in_static_foreach,
                        &mut block_stack,
                        &mut last_closed_if,
                        scope,
                        current_version,
                        last_findfile,
                        include_stack,
                        visited_files,
                        ctx,
                        saw_mata_block,
                        saw_stata_wrapper,
                    );
                }
                return Ok(OuterStmtFlow::Continue);
            }

            // Prefix-only brace block (`quietly {`, `noisily {`, `capture {`, `version N: {`).
            let no_comment = strip_trailing_comment(active_trimmed).trim();
            let prefix_brace = strip_prefix_brace_block(no_comment).or_else(|| {
                line_ver_prefix
                    .is_some()
                    .then(|| no_comment.strip_prefix('{'))
                    .flatten()
            });
            if let Some(after_open) = prefix_brace {
                *saw_stata_wrapper = true;
                last_closed_if = None;
                return handle_opened_brace_block(
                    after_open,
                    BlockFrame {
                        exec: parent_exec,
                        if_outcome: None,
                        restore_version: None,
                    },
                    in_static_foreach,
                    &mut block_stack,
                    &mut last_closed_if,
                    scope,
                    current_version,
                    last_findfile,
                    include_stack,
                    visited_files,
                    ctx,
                    saw_mata_block,
                    saw_stata_wrapper,
                );
            }

            // Any other outer statement ending in `{` (conservative balanced brace tracking).
            if no_comment.ends_with('{') && !no_comment.starts_with('{') {
                last_closed_if = None;
                block_stack.push(BlockFrame {
                    exec: if parent_exec == BlockExec::Inactive {
                        BlockExec::Inactive
                    } else {
                        BlockExec::Dynamic
                    },
                    if_outcome: None,
                    restore_version: None,
                });
                return Ok(OuterStmtFlow::Continue);
            }

            last_closed_if = None;
            execute_single_outer_stmt(
                active_trimmed,
                parent_exec,
                in_static_foreach,
                scope,
                current_version,
                last_findfile,
                include_stack,
                visited_files,
                ctx,
                saw_mata_block,
                saw_stata_wrapper,
            )
        })()?;

        if let Some((saved_ver, prev_stack_len)) = version_restore {
            if block_stack.len() > prev_stack_len {
                block_stack[prev_stack_len].restore_version = Some(saved_ver);
            } else {
                *current_version = saved_ver;
            }
        }
        match line_flow {
            OuterStmtFlow::Continue => {}
            OuterStmtFlow::ContinueLoop | OuterStmtFlow::BreakLoop | OuterStmtFlow::ExitFile => {
                exit_flow = line_flow;
                break;
            }
            OuterStmtFlow::DynamicRemainder => rest_of_file_dynamic = true,
        }
    }

    // Restore any scoped `version N: { ... }` frames left open on early exit/continue/break.
    while let Some(frame) = block_stack.pop() {
        if let Some(prev_ver) = frame.restore_version {
            *current_version = prev_ver;
        }
    }

    Ok(
        if exit_flow == OuterStmtFlow::Continue
            && rest_of_file_dynamic
            && initial_exec == BlockExec::Active
        {
            OuterStmtFlow::DynamicRemainder
        } else {
            exit_flow
        },
    )
}

fn loop_opener_var_name(header: &str) -> Option<&str> {
    let mut parts = header.split_whitespace();
    let kw = parts.next()?;
    if kw == "while" {
        return None;
    }
    let var = parts.next()?;
    is_stata_local_ident(var).then_some(var)
}

/// Parse a static `foreach <var> in <list>` or `foreach <var> of local <locname>` header
/// (text before `{`). Returns `Ok(Some((var_name, items)))` when statically decidable within
/// [`MAX_STATIC_FOREACH_ITEMS`], `Ok(None)` to fall back conservatively to `Dynamic`.
fn parse_static_foreach(
    header: &str,
    scope: &mut LocalScope,
    current_version: f64,
    ctx: &mut StaticExtractCtx<'_>,
) -> Result<Option<(String, Vec<String>)>, SourceLibraryError> {
    let Some(after_fe) = strip_keyword(header, "foreach") else {
        return Ok(None);
    };
    let rest = after_fe.trim_start();
    let Some((var_name, after_var)) = rest.split_once(char::is_whitespace) else {
        return Ok(None);
    };
    if !is_stata_local_ident(var_name) {
        return Ok(None);
    }
    let after_var = after_var.trim_start();
    let list_text = if let Some(after_in) = strip_keyword(after_var, "in") {
        let raw_list = after_in.trim();
        if contains_unescaped_dollar(raw_list) {
            return Ok(None);
        }
        if raw_list.contains('`') {
            let (expanded, poisoned) = expand_static_locals_line(
                raw_list,
                scope,
                current_version,
                None,
                &mut ctx.remaining_budget,
                0,
                ctx.cancel,
            )?;
            if poisoned || contains_unescaped_dollar(&expanded) {
                return Ok(None);
            }
            expanded
        } else {
            raw_list.to_string()
        }
    } else if let Some(after_of) = strip_keyword(after_var, "of") {
        let after_of = after_of.trim_start();
        let Some((kind_kw, after_kind)) = after_of.split_once(char::is_whitespace) else {
            return Ok(None);
        };
        if !matches!(kind_kw, "loc" | "loca" | "local") {
            return Ok(None);
        }
        let loc_token = after_kind.trim();
        let loc_name = if loc_token.contains('`') {
            if contains_unescaped_dollar(loc_token) {
                return Ok(None);
            }
            let (expanded, poisoned) = expand_static_locals_line(
                loc_token,
                scope,
                current_version,
                None,
                &mut ctx.remaining_budget,
                0,
                ctx.cancel,
            )?;
            if poisoned || contains_unescaped_dollar(&expanded) {
                return Ok(None);
            }
            expanded.trim().to_string()
        } else {
            loc_token.to_string()
        };
        if !is_stata_local_ident(&loc_name) {
            return Ok(None);
        }
        match scope.vars.get(&loc_name) {
            Some(LocalVal::Known(val)) => val.clone(),
            Some(LocalVal::Dynamic) => return Ok(None),
            None => {
                if scope.is_dynamic_name(&loc_name) {
                    return Ok(None);
                }
                String::new()
            }
        }
    } else {
        return Ok(None);
    };

    let items = split_stata_foreach_items(&list_text);
    if items.len() > MAX_STATIC_FOREACH_ITEMS {
        return Ok(None);
    }
    Ok(Some((var_name.to_string(), items)))
}

/// Split a Stata `foreach ... in` / `of local` list into items, stripping outer `"..."` or
/// `` `"..."' `` quotes while preserving nested compound quotes verbatim.
fn split_stata_foreach_items(list: &str) -> Vec<String> {
    let bytes = list.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i..].starts_with(b"`\"") {
            i += 2;
            let mut depth = 1usize;
            let mut item = String::new();
            while i < bytes.len() {
                if bytes[i..].starts_with(b"`\"") {
                    depth += 1;
                    item.push_str("`\"");
                    i += 2;
                } else if bytes[i..].starts_with(b"\"'") {
                    depth -= 1;
                    if depth == 0 {
                        i += 2;
                        break;
                    }
                    item.push_str("\"'");
                    i += 2;
                } else {
                    let ch = list[i..].chars().next().expect("valid UTF-8");
                    item.push(ch);
                    i += ch.len_utf8();
                }
            }
            out.push(item);
        } else if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            out.push(list[start..i].to_string());
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(list[start..i].to_string());
        }
    }
    out
}

/// Scan a comment-stripped outer Stata line for `{` / `}` outside `"..."` and nested `` `"..."' ``.
/// Returns the byte offset of the `}` that brings `depth` to `0`, if any.
fn scan_outer_stata_braces(code: &str, depth: &mut usize) -> Option<usize> {
    let bytes = code.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    let mut compound_depth = 0u32;
    while i < bytes.len() {
        if !in_string && bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        match bytes[i] {
            b'"' => in_string = !in_string,
            b'{' if !in_string => *depth += 1,
            b'}' if !in_string => {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Collect the balanced `{ ... }` body of a static `foreach` block from `after_open` and
/// `raw_lines[*idx..]`, respecting nested `mata:` ... `end`, `mata <header> { ... }`,
/// `mata <header>\n{ ... }`, `program ... end`, strings, and comments. Commits `*idx` and
/// `*in_comment` only on a clean balanced match; otherwise returns `None` without advancing.
fn collect_static_brace_body(
    raw_lines: &[&str],
    idx: &mut usize,
    after_open: &str,
    in_comment: &mut bool,
) -> Option<String> {
    let mut depth = 1usize;
    let mut body_lines: Vec<String> = Vec::new();
    let trimmed_open = after_open.trim();
    if !trimmed_open.is_empty() {
        if let Some(close_pos) = scan_outer_stata_braces(trimmed_open, &mut depth) {
            if !strip_trailing_comment(&trimmed_open[close_pos + 1..])
                .trim()
                .is_empty()
            {
                return None;
            }
            return Some(trimmed_open[..close_pos].trim().to_string());
        }
        body_lines.push(trimmed_open.to_string());
    }

    let mut scan = *idx;
    let mut scan_comment = *in_comment;
    let mut in_mata = false;
    let mut mata_comment_depth = 0u32;
    let mut in_mata_brace = 0i64;
    let mut mata_brace_comment = false;
    let mut in_program_depth: Option<usize> = None;

    while scan < raw_lines.len() {
        let raw = raw_lines[scan];
        scan += 1;

        if in_mata {
            body_lines.push(raw.to_string());
            let code = scan_mata_comment_line(raw, &mut mata_comment_depth);
            if is_block_end(&code) {
                in_mata = false;
                if mata_comment_depth > 0 {
                    scan_comment = true;
                }
                mata_comment_depth = 0;
            }
            continue;
        }
        if in_mata_brace > 0 {
            body_lines.push(raw.to_string());
            in_mata_brace += mata_brace_delta(raw, &mut mata_brace_comment);
            if in_mata_brace <= 0 {
                in_mata_brace = 0;
                mata_brace_comment = false;
            }
            continue;
        }
        if let Some(pdepth) = in_program_depth.as_mut() {
            body_lines.push(raw.to_string());
            let inner = strip_stata_outer_comments(raw, &mut scan_comment);
            let t = inner.trim();
            let closes = if *pdepth == 0 {
                t.eq_ignore_ascii_case("end") || t.eq_ignore_ascii_case("end;")
            } else {
                is_block_end(t)
            };
            if closes {
                if *pdepth == 0 {
                    in_program_depth = None;
                } else {
                    *pdepth -= 1;
                }
            } else if prefixed_block_opener(t).is_some() {
                *pdepth += 1;
            }
            continue;
        }

        let mut code = strip_stata_outer_comments(raw, &mut scan_comment);
        let mut phys_lines: Vec<&str> = vec![raw];
        while !scan_comment && has_stata_line_continuation(&code) && scan < raw_lines.len() {
            let trimmed_end = strip_stata_continuation(&code);
            let next_raw = raw_lines[scan];
            scan += 1;
            phys_lines.push(next_raw);
            let next_code = strip_stata_outer_comments(next_raw, &mut scan_comment);
            code = format!("{trimmed_end} {next_code}");
        }

        let trimmed = code.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('*')
            || trimmed.starts_with("//")
            || is_smcl_line(trimmed)
        {
            for p in phys_lines {
                body_lines.push(p.to_string());
            }
            continue;
        }

        let (_, active_trimmed) = peel_version_prefix_chain(trimmed);
        if prefixed_block_opener(active_trimmed).is_some() {
            in_mata = true;
            mata_comment_depth = 0;
            for p in phys_lines {
                body_lines.push(p.to_string());
            }
            continue;
        }
        if let Some((_, d)) = prefixed_brace_opener(active_trimmed) {
            in_mata_brace = i64::try_from(d).unwrap_or(1);
            mata_brace_comment = false;
            for p in phys_lines {
                body_lines.push(p.to_string());
            }
            continue;
        }
        if is_mata_header_candidate(active_trimmed) && mata_header_expects_brace(active_trimmed) {
            let mut peek = scan;
            while peek < raw_lines.len() {
                let pt = raw_lines[peek].trim();
                if pt.is_empty() || pt.starts_with("//") || pt.starts_with('*') || is_smcl_line(pt)
                {
                    peek += 1;
                    continue;
                }
                break;
            }
            if peek < raw_lines.len() && raw_lines[peek].trim_start().starts_with('{') {
                for p in phys_lines {
                    body_lines.push(p.to_string());
                }
                for raw_between in &raw_lines[scan..=peek] {
                    body_lines.push((*raw_between).to_string());
                }
                let brace_line = raw_lines[peek].trim_start();
                mata_brace_comment = false;
                let delta = mata_brace_delta(brace_line, &mut mata_brace_comment);
                in_mata_brace = delta.max(0);
                if in_mata_brace == 0 {
                    mata_brace_comment = false;
                }
                scan = peek + 1;
                continue;
            }
        }
        if is_program_header(trimmed) {
            in_program_depth = Some(0);
            for p in phys_lines {
                body_lines.push(p.to_string());
            }
            continue;
        }

        if let Some(close_pos) = scan_outer_stata_braces(&code, &mut depth) {
            if !strip_trailing_comment(&code[close_pos + 1..])
                .trim()
                .is_empty()
            {
                return None;
            }
            let before = code[..close_pos].trim();
            if !before.is_empty() {
                body_lines.push(before.to_string());
            }
            *idx = scan;
            *in_comment = scan_comment;
            return Some(body_lines.join("\n"));
        }
        for p in phys_lines {
            body_lines.push(p.to_string());
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn handle_if_statement(
    after_if: &str,
    prior_if: Option<Option<bool>>,
    parent_exec: BlockExec,
    in_static_foreach: bool,
    block_stack: &mut Vec<BlockFrame>,
    last_closed_if: &mut Option<Option<bool>>,
    scope: &mut LocalScope,
    current_version: &mut f64,
    last_findfile: &mut Option<String>,
    include_stack: &mut Vec<String>,
    visited_files: &mut BTreeSet<String>,
    ctx: &mut StaticExtractCtx<'_>,
    saw_mata_block: &mut bool,
    saw_stata_wrapper: &mut bool,
) -> Result<OuterStmtFlow, SourceLibraryError> {
    let clean = strip_trailing_comment(after_if).trim();
    let (cond_text, tail_is_brace, tail) = split_if_cond_and_tail(clean);
    let cond_eval = if parent_exec == BlockExec::Active
        && !matches!(prior_if, Some(Some(true)))
        && cond_text.len() <= MAX_STATIC_COND_BYTES
        && !contains_unescaped_dollar(cond_text)
    {
        if cond_text.contains('`') {
            let (expanded, poisoned) = expand_static_locals_line(
                cond_text,
                scope,
                *current_version,
                None,
                &mut ctx.remaining_budget,
                0,
                ctx.cancel,
            )?;
            if poisoned
                || expanded.len() > MAX_STATIC_COND_BYTES
                || contains_unescaped_dollar(&expanded)
            {
                None
            } else {
                eval_static_stata_cond(
                    &expanded,
                    EMULATED_STATA_VERSION,
                    *current_version,
                    emulated_stata_os(),
                    0,
                )
            }
        } else {
            eval_static_stata_cond(
                cond_text,
                EMULATED_STATA_VERSION,
                *current_version,
                emulated_stata_os(),
                0,
            )
        }
    } else {
        None
    };
    let (exec, outcome) = match (parent_exec, prior_if) {
        (BlockExec::Inactive, _) | (_, Some(Some(true))) => (BlockExec::Inactive, Some(Some(true))),
        (BlockExec::Dynamic, _) | (_, Some(None)) => (BlockExec::Dynamic, Some(None)),
        (BlockExec::Active, None | Some(Some(false))) => match cond_eval {
            Some(true) => (BlockExec::Active, Some(Some(true))),
            Some(false) => (BlockExec::Inactive, Some(Some(false))),
            None => (BlockExec::Dynamic, Some(None)),
        },
    };
    if tail_is_brace {
        handle_opened_brace_block(
            tail,
            BlockFrame {
                exec,
                if_outcome: outcome,
                restore_version: None,
            },
            in_static_foreach,
            block_stack,
            last_closed_if,
            scope,
            current_version,
            last_findfile,
            include_stack,
            visited_files,
            ctx,
            saw_mata_block,
            saw_stata_wrapper,
        )
    } else {
        let flow = if !tail.is_empty() {
            execute_single_outer_stmt(
                tail,
                exec,
                in_static_foreach,
                scope,
                current_version,
                last_findfile,
                include_stack,
                visited_files,
                ctx,
                saw_mata_block,
                saw_stata_wrapper,
            )?
        } else {
            if exec != BlockExec::Inactive {
                // Unsplit single-line `if <cond> <unknown_cmd>`: conservatively treat the
                // guarded command as potentially mutating caller locals or `$S_level`.
                scope.unknown_locals_are_dynamic = true;
                scope.s_level_dynamic = true;
            }
            OuterStmtFlow::Continue
        };
        *last_closed_if = outcome;
        Ok(flow)
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_opened_brace_block(
    after_open: &str,
    frame: BlockFrame,
    in_static_foreach: bool,
    block_stack: &mut Vec<BlockFrame>,
    last_closed_if: &mut Option<Option<bool>>,
    scope: &mut LocalScope,
    current_version: &mut f64,
    last_findfile: &mut Option<String>,
    include_stack: &mut Vec<String>,
    visited_files: &mut BTreeSet<String>,
    ctx: &mut StaticExtractCtx<'_>,
    saw_mata_block: &mut bool,
    saw_stata_wrapper: &mut bool,
) -> Result<OuterStmtFlow, SourceLibraryError> {
    let trimmed = after_open.trim();
    if trimmed.is_empty() {
        block_stack.push(frame);
        return Ok(OuterStmtFlow::Continue);
    }
    // Single-line brace block: `{ stmt }` on one line.
    if let Some(before_close) = trimmed.strip_suffix('}') {
        let inner = before_close.trim();
        let flow = if !inner.is_empty() {
            execute_single_outer_stmt(
                inner,
                frame.exec,
                in_static_foreach,
                scope,
                current_version,
                last_findfile,
                include_stack,
                visited_files,
                ctx,
                saw_mata_block,
                saw_stata_wrapper,
            )?
        } else {
            OuterStmtFlow::Continue
        };
        *last_closed_if = frame.if_outcome;
        return Ok(flow);
    }
    block_stack.push(frame);
    execute_single_outer_stmt(
        trimmed,
        frame.exec,
        in_static_foreach,
        scope,
        current_version,
        last_findfile,
        include_stack,
        visited_files,
        ctx,
        saw_mata_block,
        saw_stata_wrapper,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_single_outer_stmt(
    stmt: &str,
    exec: BlockExec,
    in_static_foreach: bool,
    scope: &mut LocalScope,
    current_version: &mut f64,
    last_findfile: &mut Option<String>,
    include_stack: &mut Vec<String>,
    visited_files: &mut BTreeSet<String>,
    ctx: &mut StaticExtractCtx<'_>,
    saw_mata_block: &mut bool,
    saw_stata_wrapper: &mut bool,
) -> Result<OuterStmtFlow, SourceLibraryError> {
    let trimmed = stmt.trim();
    if trimmed.is_empty() || trimmed.starts_with('*') || trimmed.starts_with("//") {
        return Ok(OuterStmtFlow::Continue);
    }
    let (_, body) = peel_prefixes(trimmed);

    // `exit` terminates the current file in `Active` branches, and renders the remainder of the
    // file `Dynamic` when guarded by an undecidable branch. Guard against bare Mata `exit(rc)` /
    // `exit = ...` and uppercase identifiers (Stata commands are lowercase).
    let first_word = body
        .split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == '=')
        .next()
        .unwrap_or("");
    let after_exit = body.get(first_word.len()..).unwrap_or("").trim_start();
    if first_word == "exit" && !after_exit.starts_with('(') && !after_exit.starts_with('=') {
        *saw_stata_wrapper = true;
        return Ok(match exec {
            BlockExec::Active => OuterStmtFlow::ExitFile,
            BlockExec::Inactive => OuterStmtFlow::Continue,
            BlockExec::Dynamic => OuterStmtFlow::DynamicRemainder,
        });
    }
    if in_static_foreach
        && first_word == "continue"
        && !after_exit.starts_with('(')
        && !after_exit.starts_with('=')
    {
        *saw_stata_wrapper = true;
        let is_break = after_exit
            .strip_prefix(',')
            .map(str::trim)
            .is_some_and(|opt| {
                let tok = opt.split_whitespace().next().unwrap_or("");
                matches!(tok, "br" | "bre" | "brea" | "break")
            });
        return Ok(match exec {
            BlockExec::Active if is_break => OuterStmtFlow::BreakLoop,
            BlockExec::Active => OuterStmtFlow::ContinueLoop,
            BlockExec::Inactive => OuterStmtFlow::Continue,
            BlockExec::Dynamic => OuterStmtFlow::DynamicRemainder,
        });
    }

    // Track `version <num>` (permanent) and `version <num>: <cmd>` (scoped prefix).
    let (prefix_ver, after_ver) = peel_version_prefix_chain(body);
    if let Some(ver) = prefix_ver {
        *saw_stata_wrapper = true;
        if after_ver.is_empty() {
            return Ok(OuterStmtFlow::Continue);
        }
        let mut scoped_version = if exec == BlockExec::Active {
            ver
        } else {
            *current_version
        };
        // Handle nested single-line `if` inside a `version N:` prefix (e.g. `else version 15: if 1 set level 90`).
        let (_, inner_peeled) = peel_prefixes(after_ver);
        if let Some(after_if) = strip_keyword(inner_peeled, "if") {
            let mut tmp_stack = Vec::new();
            let mut tmp_last = None;
            return handle_if_statement(
                after_if,
                None,
                exec,
                in_static_foreach,
                &mut tmp_stack,
                &mut tmp_last,
                scope,
                &mut scoped_version,
                last_findfile,
                include_stack,
                visited_files,
                ctx,
                saw_mata_block,
                saw_stata_wrapper,
            );
        }
        return execute_single_outer_stmt(
            after_ver,
            exec,
            in_static_foreach,
            scope,
            &mut scoped_version,
            last_findfile,
            include_stack,
            visited_files,
            ctx,
            saw_mata_block,
            saw_stata_wrapper,
        );
    }
    if let Some((ver, None)) = split_version_stmt(body) {
        *saw_stata_wrapper = true;
        if exec == BlockExec::Active {
            *current_version = ver;
        }
        return Ok(OuterStmtFlow::Continue);
    }

    // Track `findfile <file>` + `include` / `do` / `run` inside active/dynamic branches.
    if let Some(target) = parse_findfile_target(body) {
        *saw_stata_wrapper = true;
        if exec == BlockExec::Active {
            *last_findfile = Some(target);
        }
        return Ok(OuterStmtFlow::Continue);
    }
    if let Some(child_kind) = child_file_stmt_kind(body) {
        *saw_stata_wrapper = true;
        match exec {
            BlockExec::Inactive => {}
            BlockExec::Dynamic => {
                if child_kind == ChildFileKind::Include {
                    scope.invalidate_all_dynamic();
                } else {
                    scope.s_level_dynamic = true;
                }
                ctx.skipped_dynamic_blocks += 1;
            }
            BlockExec::Active => {
                let target = if let Some((_, t)) =
                    parse_child_file_target(body, last_findfile.as_deref())
                {
                    Some(t)
                } else {
                    // Try expanding statically known locals in `include/do/run "`fn'"`
                    let rest = body
                        .split_once(char::is_whitespace)
                        .map(|(_, r)| strip_trailing_comment(r))
                        .unwrap_or("")
                        .trim();
                    let before_comma = rest.split(',').next().unwrap_or(rest).trim();
                    let raw_arg = strip_outer_stata_quotes(before_comma).unwrap_or(before_comma);
                    if raw_arg.contains('`') && !contains_unescaped_dollar(raw_arg) {
                        let (exp, poisoned) = expand_static_locals_line(
                            raw_arg,
                            scope,
                            *current_version,
                            None,
                            &mut ctx.remaining_budget,
                            0,
                            ctx.cancel,
                        )?;
                        if poisoned || exp.trim().is_empty() || contains_unescaped_dollar(&exp) {
                            None
                        } else {
                            Path::new(exp.trim())
                                .file_name()
                                .and_then(|n| n.to_str())
                                .filter(|s| !s.is_empty())
                                .map(|s| s.to_ascii_lowercase())
                        }
                    } else {
                        None
                    }
                };
                if let Some(target) = target {
                    match child_kind {
                        ChildFileKind::Include => {
                            extract_file_with_includes(
                                &target,
                                scope,
                                current_version,
                                include_stack,
                                visited_files,
                                ctx,
                            )?;
                        }
                        ChildFileKind::DoOrRun => {
                            // Globals (`$S_level`) cross `do`/`run` boundaries in both directions,
                            // whereas local macros remain isolated to the child script.
                            let mut child_scope = LocalScope {
                                s_level_dynamic: scope.s_level_dynamic,
                                ..LocalScope::default()
                            };
                            let mut child_version = *current_version;
                            extract_file_with_includes(
                                &target,
                                &mut child_scope,
                                &mut child_version,
                                include_stack,
                                visited_files,
                                ctx,
                            )?;
                            if child_scope.s_level_dynamic {
                                scope.s_level_dynamic = true;
                            }
                        }
                    }
                } else {
                    if child_kind == ChildFileKind::Include {
                        scope.invalidate_all_dynamic();
                    } else {
                        scope.s_level_dynamic = true;
                    }
                    ctx.skipped_dynamic_blocks += 1;
                }
            }
        }
        return Ok(OuterStmtFlow::Continue);
    }

    // One-line `mata: <stmt>` / `mata <stmt>` definition or directive (`mata clear`/`mata drop`).
    if let Some((_, mata_stmt)) = one_liner(body) {
        let mata_stmt = mata_stmt.trim();
        if !mata_stmt.is_empty() {
            *saw_mata_block = true;
            match exec {
                BlockExec::Active => {
                    let lower = mata_stmt.to_ascii_lowercase();
                    let inner_dir = lower
                        .strip_prefix("mata ")
                        .map(str::trim_start)
                        .unwrap_or(&lower);
                    if inner_dir == "clear" {
                        ctx.events.push(StaticExtractEvent::MataClear);
                    } else if inner_dir.starts_with("drop ") {
                        let raw_dir = mata_stmt.split_once(char::is_whitespace).map_or(
                            mata_stmt,
                            |(first, rest)| {
                                if first.eq_ignore_ascii_case("mata") {
                                    rest.trim_start()
                                } else {
                                    mata_stmt
                                }
                            },
                        );
                        ctx.events
                            .push(StaticExtractEvent::MataDrop(parse_mata_drop_patterns(
                                raw_dir,
                            )));
                    } else if !is_mata_housekeeping_command(mata_stmt) {
                        let lines = [mata_stmt.to_string()];
                        let chunk = expand_mata_logical_lines(
                            &lines,
                            scope,
                            *current_version,
                            &mut ctx.remaining_budget,
                            ctx.cancel,
                        )?;
                        if !chunk.source.trim().is_empty() {
                            ctx.events.push(StaticExtractEvent::Chunk(chunk));
                        }
                    }
                }
                BlockExec::Inactive => {}
                BlockExec::Dynamic => {
                    record_mata_side_effects_in_lines(&[mata_stmt], scope);
                    ctx.skipped_dynamic_blocks += 1;
                }
            }
            return Ok(OuterStmtFlow::Continue);
        }
    }

    // `local` / `loca` / `loc` assignment.
    if is_local_keyword_stmt(body) {
        *saw_stata_wrapper = true;
        apply_static_local_stmt(
            body,
            exec,
            scope,
            *current_version,
            &mut ctx.remaining_budget,
            ctx.cancel,
        )?;
        return Ok(OuterStmtFlow::Continue);
    }

    // Other Stata commands that assign caller local macros (`tempname`, `tempvar`, `tempfile`,
    // `gettoken`, `args`, `c_local`, `unab`, `fvunab`, `syntax`) or external ado commands that
    // may call `c_local` (e.g. `ms_get_version`).
    if exec != BlockExec::Inactive {
        record_non_local_stata_cmd_effects(body, scope, saw_stata_wrapper);
    }
    Ok(OuterStmtFlow::Continue)
}

/// Record conservative local-macro and `$S_level` effects of non-`local` outer Stata statements.
fn record_non_local_stata_cmd_effects(
    body: &str,
    scope: &mut LocalScope,
    saw_stata_wrapper: &mut bool,
) {
    let kw_end = body
        .find(|c: char| c.is_whitespace() || c == ',' || c == ':')
        .unwrap_or(body.len());
    let kw = &body[..kw_end];
    let rest = strip_trailing_comment(&body[kw_end..]).trim();
    match kw {
        "tempname" | "tempvar" | "tempfile" | "args" => {
            *saw_stata_wrapper = true;
            for tok in rest.split_whitespace() {
                scope.mark_dynamic_token(tok);
            }
        }
        "c_local" => {
            *saw_stata_wrapper = true;
            if let Some(tok) = rest.split_whitespace().next() {
                scope.mark_dynamic_token(tok);
            }
        }
        "gettoken" => {
            *saw_stata_wrapper = true;
            let lhs = rest.split([':', '=']).next().unwrap_or("");
            for tok in lhs.split_whitespace().take(2) {
                scope.mark_dynamic_token(tok);
            }
        }
        "unab" | "fvunab" => {
            *saw_stata_wrapper = true;
            let lhs = rest.split(':').next().unwrap_or("");
            if let Some(tok) = lhs.split_whitespace().next() {
                scope.mark_dynamic_token(tok);
            }
        }
        "syntax" => {
            *saw_stata_wrapper = true;
            scope.unknown_locals_are_dynamic = true;
        }
        "gl" | "glo" | "glob" | "globa" | "global"
            if !rest.is_empty() && !rest.starts_with('=') && !rest.starts_with('(') =>
        {
            *saw_stata_wrapper = true;
            if let Some(target) = rest
                .split(|c: char| c.is_whitespace() || c == '=' || c == ':')
                .next()
            {
                let target = target
                    .strip_prefix("++")
                    .or_else(|| target.strip_prefix("--"))
                    .unwrap_or(target);
                if target == "S_level" || target.contains('`') || contains_unescaped_dollar(target)
                {
                    scope.s_level_dynamic = true;
                }
            }
        }
        "se" | "set" if !rest.is_empty() && !rest.starts_with('=') && !rest.starts_with('(') => {
            *saw_stata_wrapper = true;
            if let Some(setting) = rest.split(|c: char| c.is_whitespace() || c == ',').next() {
                let lower = setting.to_ascii_lowercase();
                if matches!(lower.as_str(), "lev" | "leve" | "level")
                    || setting.contains('`')
                    || contains_unescaped_dollar(setting)
                {
                    scope.s_level_dynamic = true;
                }
            }
        }
        "ma" | "mac" | "macr" | "macro"
            if rest
                .split_whitespace()
                .next()
                .is_some_and(|w| w.eq_ignore_ascii_case("drop")) =>
        {
            *saw_stata_wrapper = true;
            scope.s_level_dynamic = true;
        }
        "pr" | "pro" | "prog" | "progr" | "progra" | "program"
            if rest.split_whitespace().next().is_some_and(|w| {
                matches!(
                    w.to_ascii_lowercase().as_str(),
                    "drop" | "dir" | "l" | "li" | "lis" | "list"
                )
            }) => {}
        // Known pure Stata commands that do NOT set caller locals or `$S_level`.
        "di" | "dis" | "disp" | "displ" | "displa" | "display" | "clear" | "exit" | "assert"
        | "timer" | "discard" | "adopath" | "which" | "describe" | "desc" | "drop" | "preserve"
        | "restore" | "scalar" | "sca" | "return" | "ereturn" | "sreturn" | "mata" | "confirm"
        | "conf" | "log" | "more" | "pause" | "sleep" | "noisily" | "noi" | "quietly" | "qui"
        | "capture" | "cap" | "end" => {}
        // Any other external Stata command (including ones with option parens like
        // `mysetlevel, opt(90)` or macro-dispatched commands) may set arbitrary caller locals via
        // `c_local` or mutate `$S_level`. Bare `.mata` files restore their initial scope before
        // bare extraction so Mata syntax never falsely triggers this path.
        _ if is_stata_local_ident(kw) || kw.starts_with('`') || kw.starts_with('$') => {
            scope.unknown_locals_are_dynamic = true;
            scope.s_level_dynamic = true;
        }
        _ => {}
    }
}

fn is_mata_housekeeping_command(stmt: &str) -> bool {
    let lower = stmt.trim_start().to_ascii_lowercase();
    lower.starts_with("mata ") || lower == "mata"
}

fn is_smcl_line(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix('{') else {
        return false;
    };
    rest.starts_with('*')
        || rest.starts_with("smcl")
        || rest.starts_with("p ")
        || rest.starts_with("p:")
        || rest.starts_with("p_")
        || rest.starts_with("title:")
        || rest.starts_with("cmd:")
        || rest.starts_with("hline")
        || rest.starts_with("txt")
        || rest.starts_with("res")
        || rest.starts_with("err")
        || rest.starts_with("bf:")
        || rest.starts_with("it:")
        || rest.starts_with("ul:")
        || rest.starts_with("help ")
        || rest.starts_with("viewerjumpto")
}

fn has_stata_line_continuation(line: &str) -> bool {
    let trimmed = line.trim_end();
    if let Some(pos) = trimmed.find("///") {
        // Must be preceded by whitespace or start of line (not inside a URL like `https:///`).
        pos == 0 || trimmed.as_bytes()[pos - 1].is_ascii_whitespace()
    } else {
        false
    }
}

fn strip_stata_continuation(line: &str) -> &str {
    if let Some(pos) = line.find("///")
        && (pos == 0 || line.as_bytes()[pos - 1].is_ascii_whitespace())
    {
        return line[..pos].trim_end();
    }
    line
}

fn strip_keyword<'a>(text: &'a str, kw: &str) -> Option<&'a str> {
    let rest = text.strip_prefix(kw)?;
    if rest.is_empty()
        || rest.starts_with(char::is_whitespace)
        || rest.starts_with('(')
        || rest.starts_with('{')
    {
        Some(rest)
    } else {
        None
    }
}

fn is_loop_opener(peeled: &str) -> bool {
    let first = peeled.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "forv" | "forva" | "forval" | "forvalu" | "forvalue" | "forvalues" | "foreach" | "while"
    )
}

fn strip_prefix_brace_block(no_comment: &str) -> Option<&str> {
    let (_, rest) = peel_prefixes(no_comment);
    if rest.len() < no_comment.len() {
        return rest.trim_start().strip_prefix('{');
    }
    None
}

fn find_outer_open_brace(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut in_string = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_string = !in_string,
            b'{' if !in_string => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_if_cond_and_tail(text: &str) -> (&str, bool, &str) {
    let trimmed = text.trim();
    // 1. If a top-level `{` appears anywhere on the line, everything before `{` is the full
    //    condition (so compound conditions like `if (a) | (b) {` and `if (a) & (b) {` never
    //    split early on the first `)`).
    if let Some(open_pos) = find_outer_open_brace(trimmed) {
        return (trimmed[..open_pos].trim(), true, &trimmed[open_pos + 1..]);
    }
    // 2. Single-line `if <cond> <stmt>` without `{`: when starting with `(` or `!(`, advance
    //    past balanced parenthesized groups chained by binary operators (`|`, `&`, comparisons)
    //    before splitting the guarded statement.
    let bytes = trimmed.as_bytes();
    if trimmed.starts_with('(') || trimmed.starts_with("!(") || trimmed.starts_with("~(") {
        let mut i = 0usize;
        let mut in_string = false;
        let mut depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'"' => in_string = !in_string,
                b'(' if !in_string => depth += 1,
                b')' if !in_string => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        let tail = trimmed[i + 1..].trim_start();
                        let continues_expr = tail.starts_with('|')
                            || tail.starts_with('&')
                            || tail.starts_with("==")
                            || tail.starts_with("!=")
                            || tail.starts_with("~=")
                            || tail.starts_with('<')
                            || tail.starts_with('>')
                            || tail.starts_with('+')
                            || tail.starts_with('-')
                            || tail.starts_with('*')
                            || tail.starts_with('/')
                            || tail.starts_with('^');
                        if !continues_expr {
                            return (trimmed[..=i].trim(), false, tail);
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    // 3. Single-line `if <cond> <stmt>` without leading parens: locate a Stata command keyword
    //    starting the guarded statement.
    let mut in_string = false;
    let mut compound = 0usize;
    let mut depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        if !in_string && bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 {
            if bytes[i..].starts_with(b"\"'") {
                compound -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'"' {
            in_string = !in_string;
            i += 1;
            continue;
        }
        if !in_string {
            if bytes[i] == b'(' || bytes[i] == b'[' {
                depth += 1;
                i += 1;
                continue;
            }
            if bytes[i] == b')' || bytes[i] == b']' {
                depth = depth.saturating_sub(1);
                i += 1;
                continue;
            }
        }
        if !in_string && depth == 0 && bytes[i].is_ascii_whitespace() {
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let tail = &trimmed[j..];
            let word = tail
                .split(|c: char| c.is_whitespace() || c == ':' || c == '{' || c == ',')
                .next()
                .unwrap_or("");
            let prev_non_ws = trimmed[..i].trim_end().as_bytes().last().copied();
            let after_op = prev_non_ws.is_some_and(|b| {
                matches!(
                    b,
                    b'=' | b'<'
                        | b'>'
                        | b'&'
                        | b'|'
                        | b'+'
                        | b'-'
                        | b'*'
                        | b'/'
                        | b'^'
                        | b'!'
                        | b'~'
                )
            });
            if !after_op
                && matches!(
                    word,
                    "e" | "ex"
                        | "exi"
                        | "if"
                        | "pr"
                        | "pro"
                        | "prog"
                        | "progr"
                        | "progra"
                        | "program"
                        | "loc"
                        | "loca"
                        | "local"
                        | "se"
                        | "set"
                        | "gl"
                        | "glo"
                        | "glob"
                        | "globa"
                        | "global"
                        | "ma"
                        | "mac"
                        | "macr"
                        | "macro"
                        | "mata"
                        | "include"
                        | "do"
                        | "run"
                        | "exit"
                        | "findfile"
                        | "ver"
                        | "vers"
                        | "versi"
                        | "versio"
                        | "version"
                        | "qui"
                        | "quietly"
                        | "cap"
                        | "capture"
                        | "noi"
                        | "noisily"
                        | "tempname"
                        | "tempvar"
                        | "tempfile"
                        | "args"
                        | "gettoken"
                        | "c_local"
                        | "unab"
                        | "fvunab"
                        | "syntax"
                        | "di"
                        | "dis"
                        | "disp"
                        | "displ"
                        | "displa"
                        | "display"
                        | "clear"
                        | "assert"
                        | "return"
                        | "ereturn"
                        | "sreturn"
                        | "discard"
                        | "scalar"
                        | "sca"
                        | "confirm"
                        | "conf"
                )
            {
                return (trimmed[..i].trim(), false, tail);
            }
            i = j;
            continue;
        }
        i += 1;
    }
    (trimmed, false, "")
}

/// Parse `version <num>` (returning `(ver, None)`) or `version <num>[, opts]: <cmd>` (returning
/// `(ver, Some(tail))`).
fn split_version_stmt(body: &str) -> Option<(f64, Option<&str>)> {
    let kw_end = body.find(char::is_whitespace)?;
    let kw = &body[..kw_end];
    if !matches!(kw, "ver" | "vers" | "versi" | "versio" | "version") {
        return None;
    }
    let after_kw = body[kw_end..].trim_start();
    let num_end = after_kw
        .find(|c: char| c.is_whitespace() || c == ':' || c == ',')
        .unwrap_or(after_kw.len());
    let ver = after_kw[..num_end]
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)?;
    let rest = after_kw[num_end..].trim_start();
    if let Some(tail) = rest.strip_prefix(':') {
        return Some((ver, Some(tail.trim_start())));
    }
    if let Some(after_comma) = rest.strip_prefix(',')
        && let Some(colon_pos) = after_comma.find(':')
        && !after_comma[..colon_pos].contains('"')
    {
        return Some((ver, Some(after_comma[colon_pos + 1..].trim_start())));
    }
    Some((ver, None))
}

/// Peel one or more leading `version N:` prefixes (interleaved with `quietly`/`capture`/`noisily`),
/// returning the innermost scoped version (if any) and the remaining command text.
fn peel_version_prefix_chain(stmt: &str) -> (Option<f64>, &str) {
    let mut cur = stmt.trim_start();
    let mut ver: Option<f64> = None;
    for _ in 0..8 {
        let (_, peeled) = peel_prefixes(cur);
        if let Some((v, Some(tail))) = split_version_stmt(peeled) {
            ver = Some(v);
            cur = tail;
            continue;
        }
        break;
    }
    (ver, cur)
}

/// Evaluate common static Stata version/OS guards (`c(stata_version)`, `c(version)`, `c(os)`,
/// `c(SE)`, `c(bit)`). Bounded in both length and recursion depth; returns `None` when the
/// expression depends on runtime state (including `c(MP)`) or exceeds static bounds.
fn eval_static_stata_cond(
    expr: &str,
    stata_version: f64,
    current_version: f64,
    os: &str,
    depth: usize,
) -> Option<bool> {
    if depth >= MAX_STATIC_COND_DEPTH || expr.len() > MAX_STATIC_COND_BYTES {
        return None;
    }
    let s = strip_balanced_parens(expr.trim());
    if s.is_empty() {
        return None;
    }
    // Lowest precedence: `|`
    if let Some((lhs, rhs)) = split_top_level_op(s, "|") {
        let l = eval_static_stata_cond(lhs, stata_version, current_version, os, depth + 1)?;
        let r = eval_static_stata_cond(rhs, stata_version, current_version, os, depth + 1)?;
        return Some(l || r);
    }
    // Next precedence: `&`
    if let Some((lhs, rhs)) = split_top_level_op(s, "&") {
        let l = eval_static_stata_cond(lhs, stata_version, current_version, os, depth + 1)?;
        let r = eval_static_stata_cond(rhs, stata_version, current_version, os, depth + 1)?;
        return Some(l && r);
    }
    // Collapse runs of unary `!` / `~` iteratively in O(n) to prevent stack blowup or quadratic
    // re-scanning on crafted `!!!...` inputs.
    if s.starts_with('!') || s.starts_with('~') {
        let mut neg = false;
        let mut rest = s;
        while let Some(next) = rest.strip_prefix('!').or_else(|| rest.strip_prefix('~')) {
            neg = !neg;
            rest = next.trim_start();
        }
        return eval_static_stata_cond(rest, stata_version, current_version, os, depth + 1)
            .map(|v| if neg { !v } else { v });
    }
    // Comparison operators (longest first)
    for op in ["<=", ">=", "==", "!=", "~=", "<", ">"] {
        if let Some((lhs, rhs)) = split_top_level_op(s, op) {
            return eval_static_comparison(lhs, op, rhs, stata_version, current_version, os);
        }
    }
    // Bare numeric boolean atom (e.g. `c(SE)` or `0` / `1`).
    eval_static_num_atom(s, stata_version, current_version).map(|n| n != 0.0)
}

fn strip_balanced_parens(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim();
        if !trimmed.starts_with('(') || !trimmed.ends_with(')') {
            return trimmed;
        }
        let bytes = trimmed.as_bytes();
        let mut depth = 0usize;
        let mut in_string = false;
        let mut wraps_all = true;
        for (idx, &b) in bytes.iter().enumerate() {
            match b {
                b'"' => in_string = !in_string,
                b'(' if !in_string => depth += 1,
                b')' if !in_string => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && idx + 1 < bytes.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 {
            s = &trimmed[1..trimmed.len() - 1];
        } else {
            return trimmed;
        }
    }
}

fn split_top_level_op<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut i = 0;
    while i + op_bytes.len() <= bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_string = !in_string;
            i += 1;
            continue;
        }
        if !in_string {
            match b {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                _ if depth == 0 && &bytes[i..i + op_bytes.len()] == op_bytes => {
                    // Guard single-char `<`/`>` against `<=`/`>=`, and `!`/`~` against `!=`/`~=`.
                    if op.len() == 1 && (op == "<" || op == ">") && bytes.get(i + 1) == Some(&b'=')
                    {
                        i += 2;
                        continue;
                    }
                    let lhs = s[..i].trim();
                    let rhs = s[i + op_bytes.len()..].trim();
                    if !lhs.is_empty() && !rhs.is_empty() {
                        return Some((lhs, rhs));
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn eval_static_comparison(
    lhs: &str,
    op: &str,
    rhs: &str,
    stata_version: f64,
    current_version: f64,
    os: &str,
) -> Option<bool> {
    if let (Some(l), Some(r)) = (
        eval_static_num_atom(lhs, stata_version, current_version),
        eval_static_num_atom(rhs, stata_version, current_version),
    ) {
        return Some(match op {
            "<" => l < r,
            "<=" => l <= r,
            ">" => l > r,
            ">=" => l >= r,
            "==" => (l - r).abs() < 1e-12,
            "!=" | "~=" => (l - r).abs() >= 1e-12,
            _ => return None,
        });
    }
    if let (Some(l), Some(r)) = (eval_static_str_atom(lhs, os), eval_static_str_atom(rhs, os)) {
        return Some(match op {
            "==" => l == r,
            "!=" | "~=" => l != r,
            "<" => l < r,
            "<=" => l <= r,
            ">" => l > r,
            ">=" => l >= r,
            _ => return None,
        });
    }
    None
}

fn eval_static_num_atom(atom: &str, stata_version: f64, current_version: f64) -> Option<f64> {
    let mut s = strip_balanced_parens(atom);
    if let Some(inner) = s.strip_prefix('`').and_then(|t| t.strip_suffix('\'')) {
        s = inner.trim();
    }
    if let Some(inner) = s.strip_prefix("c(").and_then(|t| t.strip_suffix(')')) {
        return match inner.trim() {
            "stata_version" => Some(stata_version),
            "version" => Some(current_version),
            "SE" => Some(1.0),
            "bit" => Some(64.0),
            _ => None,
        };
    }
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn eval_static_str_atom<'a>(atom: &'a str, os: &'a str) -> Option<&'a str> {
    if contains_unescaped_dollar(atom) {
        return None;
    }
    let s = strip_balanced_parens(atom);
    if let Some(unquoted) = strip_outer_stata_quotes(s) {
        if let Some(inner) = unquoted
            .strip_prefix('`')
            .and_then(|t| t.strip_suffix('\''))
            .and_then(|t| t.strip_prefix("c("))
            .and_then(|t| t.strip_suffix(')'))
        {
            return (inner.trim() == "os").then_some(os);
        }
        if !unquoted.contains('`') && !contains_unescaped_dollar(unquoted) {
            return Some(unquoted);
        }
        return None;
    }
    if let Some(inner) = s.strip_prefix("c(").and_then(|t| t.strip_suffix(')')) {
        return (inner.trim() == "os").then_some(os);
    }
    None
}

fn is_stata_local_ident(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_MATA_NAME
        && name
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn is_local_keyword_stmt(body: &str) -> bool {
    let kw = body.split_whitespace().next().unwrap_or("");
    matches!(kw, "loc" | "loca" | "local")
}

/// Split the target macro name from the remainder of a `local` statement, handling compact
/// Stata forms like `local a=5`, `local n: word count ...`, and `local ++i`.
fn split_stata_local_name_and_rhs(rest: &str) -> (&str, &str) {
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    let mut macro_depth = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'`' && bytes.get(i + 1) != Some(&b'"') {
            macro_depth += 1;
            i += 1;
            continue;
        }
        if b == b'\'' && macro_depth > 0 {
            macro_depth -= 1;
            i += 1;
            continue;
        }
        if macro_depth == 0 && (b.is_ascii_whitespace() || b == b'=' || b == b':') {
            break;
        }
        i += 1;
    }
    (&rest[..i], &rest[i..])
}

/// Apply one top-level `local` statement to `scope` under execution state `exec`.
fn apply_static_local_stmt(
    body: &str,
    exec: BlockExec,
    scope: &mut LocalScope,
    current_version: f64,
    remaining_budget: &mut usize,
    cancel: &crate::session::CancelToken,
) -> Result<(), SourceLibraryError> {
    if exec == BlockExec::Inactive {
        return Ok(());
    }
    let mut parts = body.splitn(2, char::is_whitespace);
    let _kw = parts.next();
    let Some(rest) = parts.next().map(str::trim_start) else {
        return Ok(());
    };
    if rest.is_empty() {
        return Ok(());
    }
    let (raw_name, after_name) = split_stata_local_name_and_rhs(rest);

    if exec == BlockExec::Dynamic {
        scope.mark_dynamic_token(raw_name);
        return Ok(());
    }

    // `local ++i` / `local --i` mutates `i` dynamically.
    if raw_name.starts_with("++") || raw_name.starts_with("--") {
        scope.mark_dynamic_token(raw_name);
        return Ok(());
    }

    // Expand macro-computed target name if present (e.g. `` local `alias' ... ``).
    let name = if raw_name.contains('`') {
        let (expanded_name, poisoned) = expand_static_locals_line(
            raw_name,
            scope,
            current_version,
            None,
            remaining_budget,
            0,
            cancel,
        )?;
        if poisoned || !is_stata_local_ident(&expanded_name) {
            scope.mark_dynamic_token(raw_name);
            return Ok(());
        }
        expanded_name
    } else if is_stata_local_ident(raw_name) {
        raw_name.to_string()
    } else {
        return Ok(());
    };

    let rhs = strip_trailing_comment(after_name).trim();
    if rhs.is_empty() {
        scope.vars.insert(name, LocalVal::Known(String::new()));
        return Ok(());
    }
    if rhs.starts_with(':') {
        scope.vars.insert(name, LocalVal::Dynamic);
        return Ok(());
    }
    if let Some(expr) = rhs.strip_prefix('=') {
        let expr = expr.trim();
        let (expanded, poisoned) = expand_static_locals_line(
            expr,
            scope,
            current_version,
            None,
            remaining_budget,
            0,
            cancel,
        )?;
        if poisoned || contains_unescaped_dollar(&expanded) {
            scope.vars.insert(name, LocalVal::Dynamic);
            return Ok(());
        }
        if let Some(unquoted) = strip_outer_stata_quotes(expanded.trim()) {
            scope
                .vars
                .insert(name, LocalVal::Known(unquoted.to_string()));
        } else if let Ok(num) = expanded.trim().parse::<f64>()
            && num.is_finite()
        {
            // Canonicalize Stata numeric formatting (`5.10` -> `5.1`, `010` -> `10`, `1e3` -> `1000`).
            let formatted = if num.fract() == 0.0 && num.abs() < 1e15 {
                format!("{num:.0}")
            } else {
                format!("{num}")
            };
            scope.vars.insert(name, LocalVal::Known(formatted));
        } else {
            scope.vars.insert(name, LocalVal::Dynamic);
        }
        return Ok(());
    }
    let raw_value = strip_outer_stata_quotes(rhs).unwrap_or(rhs);
    let (expanded, poisoned) = expand_static_locals_line(
        raw_value,
        scope,
        current_version,
        None,
        remaining_budget,
        0,
        cancel,
    )?;
    if poisoned || contains_unescaped_dollar(&expanded) {
        scope.vars.insert(name, LocalVal::Dynamic);
    } else {
        scope.vars.insert(name, LocalVal::Known(expanded));
    }
    Ok(())
}

fn strip_outer_stata_quotes(text: &str) -> Option<&str> {
    if let Some(inner) = text.strip_prefix("`\"").and_then(|s| s.strip_suffix("\"'")) {
        return Some(inner);
    }
    if let Some(inner) = text.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
        && !inner.contains('"')
    {
        return Some(inner);
    }
    None
}

/// Stateful scanner for top-level Mata side effects on Stata locals (`st_local("name", val)` and
/// `stata(...)`) outside comments and outside compiled `class`/`struct`/function definition bodies.
///
/// Defining `void Factor::store() { stata("..."); }` only compiles the function; it does NOT run
/// `stata(...)` at `.mata` library-build time. Top-level imperative statements (including inside
/// top-level `if`/`else`/`for`/`while`/`do` blocks) DO run at build time and therefore poison
/// affected locals.
#[derive(Default)]
struct MataSideEffectScanner {
    comment_depth: u32,
    brace_depth: usize,
    paren_depth: usize,
    top_level_paren_depth: usize,
    def_body_start_depth: Option<usize>,
    top_level_buf: String,
    current_stmt: String,
    prev_stmt: String,
}

impl MataSideEffectScanner {
    fn is_definition_header(header: &str) -> bool {
        let trimmed = header.trim();
        if trimmed.is_empty() {
            return false;
        }
        let first_word_end = trimmed
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        let first_word = &trimmed[..first_word_end];
        if matches!(first_word, "class" | "struct") {
            return true;
        }
        if matches!(first_word, "if" | "else" | "for" | "while" | "do") {
            return false;
        }
        // Function/method definitions end with their parameter list `)` before `{`.
        trimmed.ends_with(')')
    }

    fn scan_top_level_code(code: &str, scope: &mut LocalScope) {
        if code.trim().is_empty() {
            return;
        }
        let code_bytes = code.as_bytes();
        // Check `stata(...)` and `_stata(...)` calls (word-boundary guarded so `my_stata(` does
        // not match).
        for callee in ["stata", "_stata"] {
            let mut pos = 0usize;
            while let Some(rel) = code[pos..].find(callee) {
                let abs = pos + rel;
                let prev_ok = abs == 0
                    || !(code_bytes[abs - 1].is_ascii_alphanumeric()
                        || code_bytes[abs - 1] == b'_');
                let after = &code[abs + callee.len()..];
                if prev_ok && after.trim_start().starts_with('(') {
                    scope.invalidate_all_dynamic();
                    return;
                }
                pos = abs + callee.len();
            }
        }

        // Check 2-argument `st_local("name", val)` writes (word-boundary guarded).
        let mut pos = 0usize;
        while let Some(rel) = code[pos..].find("st_local") {
            let abs = pos + rel;
            let prev_ok = abs == 0
                || !(code_bytes[abs - 1].is_ascii_alphanumeric() || code_bytes[abs - 1] == b'_');
            let after = &code[abs + "st_local".len()..];
            if prev_ok && let Some(args) = after.trim_start().strip_prefix('(') {
                let arg_bytes = args.as_bytes();
                let mut depth = 1usize;
                let mut in_arg_str = false;
                let mut comma_pos = None;
                let mut close_pos = None;
                for (idx, &b) in arg_bytes.iter().enumerate() {
                    match b {
                        b'"' => in_arg_str = !in_arg_str,
                        b'(' if !in_arg_str => depth += 1,
                        b')' if !in_arg_str => {
                            depth -= 1;
                            if depth == 0 {
                                close_pos = Some(idx);
                                break;
                            }
                        }
                        b',' if !in_arg_str && depth == 1 && comma_pos.is_none() => {
                            comma_pos = Some(idx);
                        }
                        _ => {}
                    }
                }
                if let (Some(cpos), Some(_)) = (comma_pos, close_pos) {
                    let first_arg = args[..cpos].trim();
                    if let Some(lit) = strip_outer_stata_quotes(first_arg)
                        && !lit.contains('`')
                        && !contains_unescaped_dollar(lit)
                    {
                        scope.mark_dynamic_ident(lit.trim());
                    } else {
                        scope.invalidate_all_dynamic();
                    }
                }
            }
            pos = abs + "st_local".len();
        }

        // Check 2-argument `st_global("name", val)` writes (word-boundary guarded), which may
        // mutate `$S_level`.
        let mut pos = 0usize;
        while let Some(rel) = code[pos..].find("st_global") {
            let abs = pos + rel;
            let prev_ok = abs == 0
                || !(code_bytes[abs - 1].is_ascii_alphanumeric() || code_bytes[abs - 1] == b'_');
            let after = &code[abs + "st_global".len()..];
            if prev_ok && let Some(args) = after.trim_start().strip_prefix('(') {
                let mut depth = 1usize;
                let mut in_arg_str = false;
                for &b in args.as_bytes() {
                    match b {
                        b'"' => in_arg_str = !in_arg_str,
                        b'(' if !in_arg_str => depth += 1,
                        b')' if !in_arg_str => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        b',' if !in_arg_str && depth == 1 => {
                            scope.s_level_dynamic = true;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            pos = abs + "st_global".len();
        }
    }

    fn flush_top_level(&mut self, scope: &mut LocalScope) {
        if !self.top_level_buf.is_empty() {
            Self::scan_top_level_code(&self.top_level_buf, scope);
            self.top_level_buf.clear();
        }
    }

    fn finish(&mut self, scope: &mut LocalScope) {
        self.flush_top_level(scope);
        self.top_level_paren_depth = 0;
    }

    fn scan_line(&mut self, line: &str, scope: &mut LocalScope) {
        let bytes = line.as_bytes();
        let mut i = 0usize;
        let mut in_str = false;

        while i < bytes.len() {
            if self.comment_depth > 0 {
                if bytes[i..].starts_with(b"/*") {
                    self.comment_depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"*/") {
                    self.comment_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if !in_str {
                if bytes[i..].starts_with(b"//") {
                    break;
                }
                if bytes[i..].starts_with(b"/*") {
                    self.comment_depth += 1;
                    i += 2;
                    continue;
                }
            }
            let b = bytes[i];
            if b == b'"' {
                in_str = !in_str;
                if self.def_body_start_depth.is_none() {
                    self.top_level_buf.push('"');
                }
                if self.brace_depth == 0 {
                    self.current_stmt.push('"');
                }
                i += 1;
                continue;
            }
            if !in_str {
                match b {
                    b'(' => {
                        if self.brace_depth == 0 {
                            self.paren_depth += 1;
                            self.current_stmt.push('(');
                        }
                        if self.def_body_start_depth.is_none() {
                            self.top_level_paren_depth += 1;
                            self.top_level_buf.push('(');
                        }
                        i += 1;
                        continue;
                    }
                    b')' => {
                        if self.brace_depth == 0 {
                            self.paren_depth = self.paren_depth.saturating_sub(1);
                            self.current_stmt.push(')');
                        }
                        if self.def_body_start_depth.is_none() {
                            self.top_level_paren_depth =
                                self.top_level_paren_depth.saturating_sub(1);
                            self.top_level_buf.push(')');
                        }
                        i += 1;
                        continue;
                    }
                    b'{' => {
                        let entering_def = if self.brace_depth == 0 {
                            let header = if !self.current_stmt.trim().is_empty() {
                                self.current_stmt.as_str()
                            } else {
                                self.prev_stmt.as_str()
                            };
                            Self::is_definition_header(header)
                        } else {
                            false
                        };
                        self.brace_depth += 1;
                        if entering_def && self.def_body_start_depth.is_none() {
                            // Flush any top-level code before the definition header, then mute
                            // the definition body until its matching `}`.
                            self.flush_top_level(scope);
                            self.top_level_paren_depth = 0;
                            self.def_body_start_depth = Some(self.brace_depth);
                        } else if self.def_body_start_depth.is_none() {
                            self.top_level_buf.push('{');
                        }
                        self.current_stmt.clear();
                        self.prev_stmt.clear();
                        self.paren_depth = 0;
                        i += 1;
                        continue;
                    }
                    b'}' => {
                        if self.def_body_start_depth == Some(self.brace_depth) {
                            self.def_body_start_depth = None;
                        }
                        self.brace_depth = self.brace_depth.saturating_sub(1);
                        if self.brace_depth == 0 {
                            self.current_stmt.clear();
                            self.prev_stmt.clear();
                            self.paren_depth = 0;
                        }
                        i += 1;
                        continue;
                    }
                    b';' => {
                        if self.brace_depth == 0 && self.paren_depth == 0 {
                            self.current_stmt.clear();
                            self.prev_stmt.clear();
                        }
                        if self.def_body_start_depth.is_none() {
                            self.top_level_buf.push(';');
                        }
                        i += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            let ch = line[i..].chars().next().unwrap();
            if self.def_body_start_depth.is_none() {
                self.top_level_buf.push(ch);
            }
            if self.brace_depth == 0 {
                self.current_stmt.push(ch);
            }
            i += ch.len_utf8();
        }

        if self.def_body_start_depth.is_none() {
            self.top_level_buf.push('\n');
            if self.top_level_paren_depth == 0 {
                self.flush_top_level(scope);
            } else if self.top_level_buf.len() > MAX_EXPANDED_LINE_BYTES {
                // Adversarial unclosed top-level call: fail closed and release buffer.
                self.flush_top_level(scope);
                scope.invalidate_all_dynamic();
            }
        }
        if self.brace_depth == 0 && self.paren_depth == 0 && !self.current_stmt.trim().is_empty() {
            self.prev_stmt = std::mem::take(&mut self.current_stmt);
        }
    }
}

/// Scan a skipped dynamic Mata block for top-level `st_local(...)` / `st_global(...)` /
/// `stata(...)` / `_stata(...)` writes so macros mutated inside skipped dynamic blocks never
/// retain stale values in later definitions.
fn record_mata_side_effects_in_lines(lines: &[&str], scope: &mut LocalScope) {
    let mut scanner = MataSideEffectScanner::default();
    let joined = join_continuations(lines);
    for logical in joined {
        scanner.scan_line(&logical, scope);
    }
    scanner.finish(scope);
}

fn expand_mata_logical_lines<S: AsRef<str>>(
    lines: &[S],
    scope: &mut LocalScope,
    current_version: f64,
    remaining_budget: &mut usize,
    cancel: &crate::session::CancelToken,
) -> Result<ExtractedChunk, SourceLibraryError> {
    let mut source = String::new();
    let mut poisoned_ranges = Vec::new();
    let mut comment_depth = 0u32;
    let mut effect_scanner = MataSideEffectScanner::default();
    for logical in lines {
        if cancel.is_cancelled() {
            return Err(SourceLibraryError::Cancelled);
        }
        let start = source.len();
        let (expanded, poisoned) = expand_static_locals_line(
            logical.as_ref(),
            scope,
            current_version,
            Some(&mut comment_depth),
            remaining_budget,
            0,
            cancel,
        )?;
        effect_scanner.scan_line(&expanded, scope);
        source.push_str(&expanded);
        source.push('\n');
        let end = source.len();
        if poisoned {
            poisoned_ranges.push((start, end));
        }
    }
    effect_scanner.finish(scope);
    Ok(ExtractedChunk {
        source,
        poisoned_ranges,
    })
}

/// Private-use sentinels preserving Stata `\` escapes (`\`` and `\$`) across expansion passes so
/// escaped macros are never re-expanded in the same line.
const ESCAPED_BACKTICK_SENTINEL: char = '\u{E000}';
const ESCAPED_DOLLAR_SENTINEL: char = '\u{E001}';

/// Expand static `` `<name>' `` local aliases in one logical line with explicit per-line,
/// nesting-depth, and cumulative byte budgets:
/// - Known locals expand to their recorded value.
/// - Never-assigned simple locals expand to `""` (matching Stata semantics) unless an external
///   command may have set caller locals via `c_local`.
/// - Dynamically assigned locals, loop-built prefix matches, inline macro increments (`++i`/`j++`),
///   unescaped globals (`$G`/`${G}`), and `` `=...' `` / `` `:...' `` expressions mark the line
///   `poisoned = true` (leaving text untouched so strict parsing drops the affected definition).
/// - When `mata_comment_depth` is `Some`, text inside Mata `//` or `/* ... */` comments is copied
///   verbatim without expanding or poisoning.
fn expand_static_locals_line(
    line: &str,
    scope: &mut LocalScope,
    current_version: f64,
    mut mata_comment_depth: Option<&mut u32>,
    remaining_budget: &mut usize,
    nest_depth: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(String, bool), SourceLibraryError> {
    const MAX_PASSES: usize = 8;

    if cancel.is_cancelled() {
        return Err(SourceLibraryError::Cancelled);
    }
    if nest_depth >= MAX_MACRO_NEST_DEPTH {
        return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
            "nested macro depth exceeded {MAX_MACRO_NEST_DEPTH}"
        )));
    }

    let charge_budget = |budget: &mut usize, n: usize| -> Result<(), SourceLibraryError> {
        if n > *budget {
            return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                "cumulative expanded source exceeded {MAX_EXPANDED_TOTAL_BYTES} bytes"
            )));
        }
        *budget -= n;
        Ok(())
    };

    if line.len() > MAX_EXPANDED_LINE_BYTES {
        return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
            "line length ({} bytes) exceeded {MAX_EXPANDED_LINE_BYTES} bytes",
            line.len()
        )));
    }
    if !line.contains('`') && !line.contains('$') {
        if let Some(depth) = mata_comment_depth.as_deref_mut() {
            let _ = scan_line(line, depth);
        }
        charge_budget(remaining_budget, line.len())?;
        return Ok((line.to_string(), false));
    }

    let initial_comment_depth = mata_comment_depth.as_deref().copied().unwrap_or(0);
    let mut current = line.to_string();
    let mut poisoned = false;
    let mut final_comment_depth = initial_comment_depth;
    let mut has_sentinels = false;

    for pass in 0..MAX_PASSES {
        if cancel.is_cancelled() {
            return Err(SourceLibraryError::Cancelled);
        }
        charge_budget(remaining_budget, current.len())?;
        let mut next = String::with_capacity(current.len());
        let bytes = current.as_bytes();
        let mut i = 0usize;
        let mut changed = false;
        let mut comment_depth = initial_comment_depth;
        let mut in_string = false;

        let push_checked = |out: &mut String, s: &str| -> Result<(), SourceLibraryError> {
            if out.len().saturating_add(s.len()) > MAX_EXPANDED_LINE_BYTES {
                return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                    "expanded line exceeded {MAX_EXPANDED_LINE_BYTES} bytes"
                )));
            }
            out.push_str(s);
            Ok(())
        };

        while i < bytes.len() {
            if mata_comment_depth.is_some() {
                if comment_depth > 0 {
                    if bytes[i..].starts_with(b"/*") {
                        comment_depth += 1;
                        push_checked(&mut next, "/*")?;
                        i += 2;
                        continue;
                    }
                    if bytes[i..].starts_with(b"*/") {
                        comment_depth -= 1;
                        push_checked(&mut next, "*/")?;
                        i += 2;
                        continue;
                    }
                    let ch = current[i..].chars().next().unwrap();
                    push_checked(&mut next, &current[i..i + ch.len_utf8()])?;
                    i += ch.len_utf8();
                    continue;
                }
                if !in_string {
                    if bytes[i..].starts_with(b"//") {
                        push_checked(&mut next, &current[i..])?;
                        break;
                    }
                    if bytes[i..].starts_with(b"/*") {
                        comment_depth += 1;
                        push_checked(&mut next, "/*")?;
                        i += 2;
                        continue;
                    }
                }
            }

            // Stata escape `\` immediately before `` ` `` or `$`: protect with a private-use
            // sentinel so later passes in this same expansion never re-expand it.
            if bytes[i] == b'\\' && bytes.get(i + 1) == Some(&b'`') {
                let mut buf = [0u8; 4];
                push_checked(&mut next, ESCAPED_BACKTICK_SENTINEL.encode_utf8(&mut buf))?;
                has_sentinels = true;
                i += 2;
                continue;
            }
            if bytes[i] == b'\\' && bytes.get(i + 1) == Some(&b'$') {
                let mut buf = [0u8; 4];
                push_checked(&mut next, ESCAPED_DOLLAR_SENTINEL.encode_utf8(&mut buf))?;
                has_sentinels = true;
                i += 2;
                continue;
            }

            // Unescaped global macro `$NAME` / `${NAME}` outside comments cannot be resolved
            // statically in general, except Stata's deterministic default system global `$S_level`
            // (`"95"` in a clean build session, unless mutated earlier in the file).
            if bytes[i] == b'$' {
                if let Some((global_name, end_idx)) = parse_global_macro_ref(bytes, i) {
                    if global_name == b"S_level" && !scope.s_level_dynamic {
                        push_checked(&mut next, EMULATED_S_LEVEL)?;
                        changed = true;
                        i = end_idx;
                        continue;
                    }
                    poisoned = true;
                    push_checked(&mut next, &current[i..end_idx])?;
                    i = end_idx;
                    continue;
                }
                if bytes.get(i + 1) == Some(&b'{') {
                    poisoned = true;
                    push_checked(&mut next, "$")?;
                    i += 1;
                    continue;
                }
            }

            // Compound double quotes `` `" `` are strings, not local macro references.
            if bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
                push_checked(&mut next, "`\"")?;
                i += 2;
                continue;
            }

            if bytes[i] == b'`'
                && let Some(end) = find_matching_macro_close(bytes, i)
            {
                let inner = &current[i + 1..end];
                if inner.contains('`') {
                    // Nested macro reference: expand inner with bounded nesting depth.
                    let (inner_exp, inner_poisoned) = expand_static_locals_line(
                        inner,
                        scope,
                        current_version,
                        None,
                        remaining_budget,
                        nest_depth + 1,
                        cancel,
                    )?;
                    if inner_poisoned {
                        poisoned = true;
                        push_checked(&mut next, &current[i..=end])?;
                    } else {
                        push_checked(&mut next, "`")?;
                        push_checked(&mut next, &inner_exp)?;
                        push_checked(&mut next, "'")?;
                        changed = true;
                    }
                    i = end + 1;
                    continue;
                }
                match resolve_static_macro_key(inner, scope, current_version) {
                    MacroResolution::Value(val) => {
                        push_checked(&mut next, &val)?;
                        changed = true;
                    }
                    MacroResolution::Dynamic => {
                        poisoned = true;
                        push_checked(&mut next, &current[i..=end])?;
                    }
                }
                i = end + 1;
                continue;
            }

            if bytes[i] == b'"' {
                in_string = !in_string;
            }
            let ch = current[i..].chars().next().unwrap();
            push_checked(&mut next, &current[i..i + ch.len_utf8()])?;
            i += ch.len_utf8();
        }

        final_comment_depth = comment_depth;
        current = next;
        if !changed {
            break;
        }
        if pass + 1 == MAX_PASSES && current.contains('`') {
            return Err(SourceLibraryError::ExpansionBudgetExceeded(format!(
                "macro expansion did not converge within {MAX_PASSES} passes"
            )));
        }
    }

    if has_sentinels {
        current = current
            .replace(ESCAPED_BACKTICK_SENTINEL, "`")
            .replace(ESCAPED_DOLLAR_SENTINEL, "$");
    }

    if let Some(depth) = mata_comment_depth {
        *depth = final_comment_depth;
    }
    Ok((current, poisoned))
}

fn parse_global_macro_ref(bytes: &[u8], dollar_pos: usize) -> Option<(&[u8], usize)> {
    debug_assert_eq!(bytes[dollar_pos], b'$');
    let next = *bytes.get(dollar_pos + 1)?;
    if next == b'{' {
        let name_start = dollar_pos + 2;
        let first = *bytes.get(name_start)?;
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        let mut j = name_start + 1;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
            j += 1;
        }
        if bytes.get(j) == Some(&b'}') {
            return Some((&bytes[name_start..j], j + 1));
        }
        return None;
    }
    if next.is_ascii_alphabetic() || next == b'_' {
        let name_start = dollar_pos + 1;
        let mut j = name_start + 1;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
            j += 1;
        }
        return Some((&bytes[name_start..j], j));
    }
    None
}

fn find_matching_macro_close(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut j = open + 1;
    while j < bytes.len() {
        if bytes[j] == b'`' && bytes.get(j + 1) != Some(&b'"') {
            depth += 1;
        } else if bytes[j] == b'\'' {
            depth -= 1;
            if depth == 0 {
                return Some(j);
            }
        }
        j += 1;
    }
    None
}

enum MacroResolution {
    Value(String),
    Dynamic,
}

fn resolve_static_macro_key(
    key: &str,
    scope: &mut LocalScope,
    current_version: f64,
) -> MacroResolution {
    if key.is_empty() || key.starts_with('=') || key.starts_with(':') {
        return MacroResolution::Dynamic;
    }
    // Inline macro increment/decrement (`++i`, `--i`, `i++`, `i--`) mutates the underlying local.
    if let Some(ident) = key
        .strip_prefix("++")
        .or_else(|| key.strip_prefix("--"))
        .or_else(|| key.strip_suffix("++"))
        .or_else(|| key.strip_suffix("--"))
    {
        if is_stata_local_ident(ident) {
            scope.mark_dynamic_ident(ident);
        }
        return MacroResolution::Dynamic;
    }
    if let Some(inner) = key.strip_prefix("c(").and_then(|t| t.strip_suffix(')')) {
        return match inner.trim() {
            "stata_version" => MacroResolution::Value(format!("{EMULATED_STATA_VERSION}")),
            "version" => MacroResolution::Value(format!("{current_version}")),
            "os" => MacroResolution::Value(emulated_stata_os().to_string()),
            "SE" => MacroResolution::Value("1".to_string()),
            "bit" => MacroResolution::Value("64".to_string()),
            _ => MacroResolution::Dynamic,
        };
    }
    if !is_stata_local_ident(key) {
        return MacroResolution::Dynamic;
    }
    match scope.vars.get(key) {
        Some(LocalVal::Known(val)) => MacroResolution::Value(val.clone()),
        Some(LocalVal::Dynamic) => MacroResolution::Dynamic,
        None => {
            if scope.is_dynamic_name(key) {
                MacroResolution::Dynamic
            } else {
                // Authentic Stata behavior: a never-assigned simple local expands to empty.
                MacroResolution::Value(String::new())
            }
        }
    }
}

/// The session's library index, built on first use.
fn library_index(session: &StataSession) -> Arc<LibraryIndex> {
    let cached = session.mata_libraries().index.borrow().clone();
    if let Some(index) = cached {
        return index;
    }
    let built = Arc::new(build_index(session));
    if session.cancel_token().is_cancelled() {
        // Interrupted builds of sources say nothing.
        session.mata_libraries().builds.borrow_mut().clear();
        return built;
    }
    *session.mata_libraries().index.borrow_mut() = Some(Arc::clone(&built));
    built
}

/// `<name>.mo` along the ado-path (directory, then letter subdirectory): its source when it is
/// source-backed, `r(199)` when it is a compiled object file.
fn mo_lookup(session: &StataSession, name: &str) -> Result<Option<String>, MataError> {
    if !is_mata_name(name) {
        return Ok(None);
    }
    let file = format!("{name}.mo");
    for dir in library_search_dirs(session, &letter_dir(name)) {
        match read_library(session, &dir, &file) {
            LibraryRead::Source(lib) => {
                if let Some(member) = lib.members.iter().find(|m| m.name == name) {
                    return Ok(Some(assemble_member_source(member, &lib.support)));
                }
            }
            LibraryRead::Opaque(path) => {
                return Err(MataError::UnsupportedBinaryMlib(format!(
                    "{} (providing {name}())",
                    path.display()
                )));
            }
            LibraryRead::Missing | LibraryRead::Refused => {}
        }
    }
    Ok(None)
}

/// The ado-path letter subdirectory of `name` (`_` unless it starts with a letter).
fn letter_dir(name: &str) -> String {
    name.chars()
        .next()
        .filter(char::is_ascii_alphabetic)
        .map_or_else(|| "_".to_string(), |c| c.to_ascii_lowercase().to_string())
}

/// Read one companion `.mata` / `*_source.sthlp` file from `dir` under the same clean-room,
/// `O_NOFOLLOW`, execution-policy, and byte-budget guards as [`read_library`].
fn read_companion_source_file(
    session: &StataSession,
    dir: &WalkedDir,
    file: &str,
    remaining_budget: usize,
) -> Option<Vec<u8>> {
    use std::io::Read as _;
    if remaining_budget == 0 {
        return None;
    }
    if let Some(policy) = session.execution_policy() {
        let bytes = policy.read_admitted(&dir.display().join(file)).ok()?;
        return (bytes.len() <= remaining_budget).then_some(bytes);
    }
    let (opened, _) = dir.open_file(file, &clean_room_source_check).ok()?;
    let mut bytes = Vec::new();
    opened
        .take((remaining_budget as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= remaining_budget).then_some(bytes)
}

/// Collect companion pure-source `.mata` / `*_source.sthlp` files for stale library `pkg_stem`
/// beneath `root` (and its static `include` / `do` / `run` targets in the same ado-path root),
/// bounded by [`MAX_STATIC_FILE_VISITS`] files and [`MAX_SOURCE_LIBRARY_BYTES`] total bytes.
fn collect_stale_companion_sources(
    session: &StataSession,
    root: &WalkedDir,
    pkg_stem: &str,
) -> Vec<(String, Vec<u8>)> {
    let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    let mut queued: BTreeSet<String> = BTreeSet::new();
    for seed in [
        format!("{pkg_stem}.mata"),
        format!("{pkg_stem}_source.sthlp"),
        format!("{pkg_stem}_source.hlp"),
    ] {
        if queued.insert(seed.to_ascii_lowercase()) {
            queue.push_back(seed);
        }
    }
    let mut collected: Vec<(String, Vec<u8>)> = Vec::new();
    let mut remaining_budget = MAX_SOURCE_LIBRARY_BYTES;

    while let Some(filename) = queue.pop_front() {
        if collected.len() >= MAX_STATIC_FILE_VISITS || remaining_budget == 0 {
            break;
        }
        // Only single normal filename components are allowed.
        let mut comps = Path::new(&filename).components();
        if !matches!(
            (comps.next(), comps.next()),
            (Some(std::path::Component::Normal(_)), None)
        ) {
            continue;
        }
        let found =
            read_companion_source_file(session, root, &filename, remaining_budget).or_else(|| {
                let sub = root
                    .walk(Path::new(&letter_dir(&filename)), &clean_room_dir_check)
                    .ok()?;
                read_companion_source_file(session, &sub, &filename, remaining_budget)
            });
        let Some(bytes) = found else {
            continue;
        };
        remaining_budget = remaining_budget.saturating_sub(bytes.len());
        let decoded = decode_source_lossless(&bytes);
        for target in scan_static_includes(&decoded) {
            if queued.insert(target.clone()) {
                queue.push_back(target);
            }
        }
        collected.push((filename, bytes));
    }
    collected
}

/// Lazily re-synthesize a single stale `.rustata-mlib` (`index.stale_libraries[stale_idx]`)
/// in memory from its read-only companion `.mata` / `*_source.sthlp` sources, writing nothing to
/// disk. Refreshes newly discovered members and class (or support-bearing) members owned by that
/// stale library.
fn refresh_single_stale_library(
    session: &StataSession,
    index: &LibraryIndex,
    stale_idx: usize,
    ado_roots: Option<&[(PathBuf, WalkedDir)]>,
) -> Result<(), MataError> {
    let Some(stale) = index.stale_libraries.get(stale_idx) else {
        return Ok(());
    };
    if session.cancel_token().is_cancelled() {
        return Err(MataError::Interrupted);
    }
    let lib_key = (stale.ado_root_key.clone(), stale.lib_name.clone());
    if session
        .mata_libraries()
        .refreshed_libraries
        .borrow()
        .contains(&lib_key)
    {
        return Ok(());
    }
    let owned_roots;
    let roots: &[(PathBuf, WalkedDir)] = match ado_roots {
        Some(r) => r,
        None => {
            owned_roots = open_ado_search_dirs(session)
                .into_iter()
                .map(|d| (walked_dir_key(&d), d))
                .collect::<Vec<_>>();
            &owned_roots
        }
    };
    let Some((_, root)) = roots.iter().find(|(k, _)| *k == stale.ado_root_key) else {
        session
            .mata_libraries()
            .refreshed_libraries
            .borrow_mut()
            .insert(lib_key);
        return Ok(());
    };
    let sources = collect_stale_companion_sources(session, root, &stale.pkg_stem);
    if sources.is_empty() {
        session
            .mata_libraries()
            .refreshed_libraries
            .borrow_mut()
            .insert(lib_key);
        return Ok(());
    }
    let source_refs: Vec<(&str, &[u8])> = sources
        .iter()
        .map(|(fname, bytes)| (fname.as_str(), bytes.as_slice()))
        .collect();
    match build_source_library_bytes(&stale.lib_name, &source_refs, session.cancel_token()) {
        Ok(SourceLibraryBuild {
            bytes: Some(bytes), ..
        }) => {
            session
                .mata_libraries()
                .refreshed_libraries
                .borrow_mut()
                .insert(lib_key);
            if let Some(lib) = LibraryFile::parse(&bytes) {
                let support_table = (!lib.support.is_empty()).then(|| Arc::new(lib.support));
                let mut refreshed = session.mata_libraries().refreshed_members.borrow_mut();
                for member in lib.members {
                    let allow_refresh = match index.members.get(&member.name) {
                        None => true,
                        Some(existing) => {
                            existing.stale_lib_idx == Some(stale_idx)
                                && (existing.kind != MemberKind::Function
                                    || !existing.support_refs.is_empty())
                        }
                    };
                    if !allow_refresh {
                        continue;
                    }
                    let new_member = IndexedMember {
                        kind: member.kind,
                        source: member.source,
                        support_refs: member.support,
                        support_table: support_table.clone(),
                        stale_lib_idx: None,
                    };
                    match refreshed.entry(member.name) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            slot.insert((stale_idx, new_member));
                        }
                        std::collections::btree_map::Entry::Occupied(mut slot) => {
                            if stale_idx < slot.get().0 {
                                slot.insert((stale_idx, new_member));
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        Ok(SourceLibraryBuild { bytes: None, .. }) => {
            session
                .mata_libraries()
                .refreshed_libraries
                .borrow_mut()
                .insert(lib_key);
            Ok(())
        }
        Err(SourceLibraryError::Cancelled) => Err(MataError::Interrupted),
        Err(_) => {
            session
                .mata_libraries()
                .refreshed_libraries
                .borrow_mut()
                .insert(lib_key);
            Ok(())
        }
    }
}

/// Lazily re-synthesize stale `.rustata-mlib` libraries (`generator_version < current`) in memory
/// from their read-only companion `.mata` sources on a lookup miss (scanning stale libraries in
/// `adopath` order after indexed members miss), writing nothing to disk.
fn refresh_stale_libraries_lookup(
    session: &StataSession,
    index: &LibraryIndex,
    name: &str,
) -> Result<Option<String>, MataError> {
    if index.stale_libraries.is_empty() {
        return Ok(session
            .mata_libraries()
            .refreshed_members
            .borrow()
            .get(name)
            .map(|(_, m)| m.loadable_source()));
    }
    let existing_owner = session
        .mata_libraries()
        .refreshed_members
        .borrow()
        .get(name)
        .map(|(idx, _)| *idx);
    // Only refresh stale libraries strictly ahead of any already-cached owner (in `adopath`
    // order), so a higher-priority stale library always shadows a lower-priority one even if the
    // lower-priority library was refreshed earlier for a different symbol.
    let scan_limit = existing_owner.unwrap_or(index.stale_libraries.len());
    let mut ado_roots: Option<Vec<(PathBuf, WalkedDir)>> = None;

    for stale_idx in 0..scan_limit {
        let stale = &index.stale_libraries[stale_idx];
        let lib_key = (stale.ado_root_key.clone(), stale.lib_name.clone());
        if !session
            .mata_libraries()
            .refreshed_libraries
            .borrow()
            .contains(&lib_key)
        {
            let roots = ado_roots.get_or_insert_with(|| {
                open_ado_search_dirs(session)
                    .into_iter()
                    .map(|d| (walked_dir_key(&d), d))
                    .collect()
            });
            refresh_single_stale_library(session, index, stale_idx, Some(roots.as_slice()))?;
        }
        if let Some((owner, m)) = session
            .mata_libraries()
            .refreshed_members
            .borrow()
            .get(name)
            && *owner <= stale_idx
        {
            return Ok(Some(m.loadable_source()));
        }
    }
    Ok(session
        .mata_libraries()
        .refreshed_members
        .borrow()
        .get(name)
        .map(|(_, m)| m.loadable_source()))
}

/// [`rustata_mata::MataHost::mata_library_lookup`]: the Mata source defining `name`, from
/// Rustata's base library, a source-backed `.mo` file on the ado-path, or an indexed
/// source-backed `.mlib` library (lazily re-synthesizing stale `.rustata-mlib` companions in
/// memory on a miss or when loading a stale class/support-bearing member).
pub(crate) fn library_lookup(
    session: &StataSession,
    name: &str,
) -> Result<Option<String>, MataError> {
    if let Some(source) = base_library_source(name) {
        return Ok(Some(source.to_string()));
    }
    let found = match mo_lookup(session, name)? {
        Some(source) => Some(source),
        None => {
            let index = library_index(session);
            match index.members.get(name) {
                Some(indexed) => {
                    if let Some(stale_idx) = indexed.stale_lib_idx
                        && (indexed.kind != MemberKind::Function
                            || !indexed.support_refs.is_empty())
                    {
                        if let Some(refreshed) = session
                            .mata_libraries()
                            .refreshed_members
                            .borrow()
                            .get(name)
                            .filter(|(owner, _)| *owner <= stale_idx)
                            .map(|(_, m)| m.loadable_source())
                        {
                            Some(refreshed)
                        } else {
                            refresh_single_stale_library(session, &index, stale_idx, None)?;
                            Some(
                                session
                                    .mata_libraries()
                                    .refreshed_members
                                    .borrow()
                                    .get(name)
                                    .map(|(_, m)| m.loadable_source())
                                    .unwrap_or_else(|| indexed.loadable_source()),
                            )
                        }
                    } else {
                        Some(indexed.loadable_source())
                    }
                }
                None => refresh_stale_libraries_lookup(session, &index, name)?,
            }
        }
    };
    if let Some(source) = &found {
        session
            .mata_libraries()
            .autoloaded
            .borrow_mut()
            .push(source.clone());
    }
    Ok(found)
}

/// [`rustata_mata::MataHost::mata_library_store`]: put `source` (defining `name`) into the
/// source-backed library `library` in the working directory, creating it when absent and
/// replacing an earlier member of that name.
pub(crate) fn library_store(
    session: &mut StataSession,
    library: &str,
    name: &str,
    source: &str,
) -> Result<(), MataError> {
    check_library_name(library)?;
    if !is_mata_name(name) {
        return Err(MataError::runtime(198, format!("{name}: invalid name")));
    }
    let kind = rustata_mata::parser::parse_program(source.as_bytes())
        .map_err(MataError::from)?
        .items
        .iter()
        .find_map(|item| match &item.kind {
            ItemKind::Struct(def) if def.name.name == name => Some(MemberKind::Struct),
            ItemKind::Class(def) if def.name.name == name => Some(MemberKind::Class),
            _ => None,
        })
        .unwrap_or(MemberKind::Function);
    let path = session.working_directory().join(format!("{library}.mlib"));
    let mut lib = match read_library_at(session, &path) {
        LibraryRead::Missing => LibraryFile::new("mlib", library, Vec::new()),
        LibraryRead::Source(lib) => lib,
        LibraryRead::Opaque(path) => {
            return Err(MataError::UnsupportedBinaryMlib(path.display().to_string()));
        }
        LibraryRead::Refused => {
            return Err(MataError::runtime(
                RC_NOT_OPENED,
                format!("library {} could not be opened", path.display()),
            ));
        }
    };
    lib.members.retain(|m| m.name != name);
    lib.members.push(LibraryMember {
        name: name.to_string(),
        kind,
        support: Vec::new(),
        source: source.to_string(),
    });
    write_library(session, &path, &lib, true)
}

// ----- Writing library files -------------------------------------------------------------------

/// `_rc` for a file that already exists.
const RC_FILE_EXISTS: i32 = 602;
/// `_rc` for a file or directory that could not be opened.
const RC_NOT_OPENED: i32 = 603;
/// `_rc` for a file that was not found.
const RC_FILE_NOT_FOUND: i32 = 601;

/// Write `lib` to `path` through the authorised parent directory's descriptor (an exclusive
/// temporary file renamed into place; without `replace` an existing file is `r(602)`), and
/// remember its hash so this session may load it under a restricted execution policy.
fn write_library(
    session: &mut StataSession,
    path: &Path,
    lib: &LibraryFile,
    replace: bool,
) -> Result<(), MataError> {
    let bytes = lib.to_bytes();
    if path
        .parent()
        .is_some_and(crate::runtime::ado_loader::is_stata_installation_dir)
    {
        return Err(MataError::runtime(
            RC_NOT_OPENED,
            format!(
                "clean-room: refusing to write {} inside a StataCorp installation directory",
                path.display()
            ),
        ));
    }
    // A compiled Stata library is never overwritten by a source library: real Stata could not
    // read the replacement, so `, replace` over one is the same r(199) as reading it.
    if replace && let LibraryRead::Opaque(existing) = read_library_at(session, path) {
        return Err(MataError::UnsupportedBinaryMlib(format!(
            "{} (refusing to replace a compiled library)",
            existing.display()
        )));
    }
    let (dir, name) = session.open_parent_confined(path).map_err(|err| {
        MataError::runtime(
            RC_NOT_OPENED,
            format!("file {} could not be opened: {err}", path.display()),
        )
    })?;
    dir.write_atomically(&name, &bytes, replace)
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::AlreadyExists => MataError::runtime(
                RC_FILE_EXISTS,
                format!("file {} already exists", path.display()),
            ),
            _ => MataError::runtime(
                RC_NOT_OPENED,
                format!("file {} could not be written: {err}", path.display()),
            ),
        })?;
    let sha = crate::runtime::ado_loader::source_sha256_hex(&bytes);
    session.mata_libraries_mut().written.insert(sha);
    Ok(())
}

// ----- `mata mlib` / `mata mosave` -------------------------------------------------------------

/// Options of `mata mlib` / `mata mosave`.
#[derive(Debug, Default)]
struct LibraryOptions {
    dir: Option<String>,
    replace: bool,
}

fn library_syntax(message: impl Into<String>) -> MataError {
    MataError::runtime(198, message)
}

/// Parse the options after the comma; `allowed` lists the accepted option names besides
/// `dir()`.
fn parse_library_options(raw: &str, allowed: &[&str]) -> Result<LibraryOptions, MataError> {
    let mut out = LibraryOptions::default();
    let parsed = crate::commands::parse_options(raw)
        .map_err(|err| library_syntax(format!("invalid options: {err}")))?;
    for opt in parsed {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "dir" => {
                let arg = opt
                    .arg
                    .ok_or_else(|| library_syntax("dir() requires a directory"))?;
                let arg = arg.trim();
                let arg = arg
                    .strip_prefix('"')
                    .and_then(|a| a.strip_suffix('"'))
                    .unwrap_or(arg);
                out.dir = Some(arg.to_string());
            }
            "replace" if allowed.contains(&"replace") => out.replace = true,
            other if allowed.contains(&other) => {}
            other => return Err(library_syntax(format!("option {other} not allowed"))),
        }
    }
    Ok(out)
}

/// The directory `dir()` names (the working directory by default; `PERSONAL` / `PLUS` /
/// `OLDPLACE` codewords allowed): `r(603)` unless it is an existing directory.
fn library_dir(session: &StataSession, dir: Option<&str>) -> Result<PathBuf, MataError> {
    let sysdirs = session.ado_sysdirs();
    let path = match dir.unwrap_or(".") {
        "PERSONAL" => sysdirs.personal.clone(),
        "PLUS" => sysdirs.plus.clone(),
        "OLDPLACE" => sysdirs.oldplace.clone(),
        other => Some(session.lexical_path(other)),
    };
    path.filter(|p| p.is_dir()).ok_or_else(|| {
        MataError::runtime(
            RC_NOT_OPENED,
            format!("directory {} not found", dir.unwrap_or(".")),
        )
    })
}

/// A library name: a valid name starting with a lowercase `l` (`r(198)` otherwise).
fn check_library_name(name: &str) -> Result<(), MataError> {
    if name.starts_with('l') && is_mata_name(name) {
        Ok(())
    } else {
        Err(library_syntax(format!(
            "{name}: library names must start with l and be valid names of at most {MAX_MATA_NAME} characters"
        )))
    }
}

/// Run `mata mlib ...` / `mata mosave ...` (the directive's text after `mata`).
fn exec_library_directive(session: &mut StataSession, text: &str) -> Result<(), MataError> {
    let text = text.trim();
    if let Some(rest) = text.strip_prefix("mosave") {
        return exec_mosave(session, rest);
    }
    let rest = text.strip_prefix("mlib").unwrap_or_default();
    let (main, opts) = crate::commands::split_options(rest);
    let mut words = main.split_whitespace();
    let sub = words
        .next()
        .ok_or_else(|| library_syntax("mata mlib: subcommand required"))?;
    let args: Vec<&str> = words.collect();
    match sub {
        "create" => {
            let options = parse_library_options(opts, &["replace", "size"])?;
            let name = match args.as_slice() {
                [] => return Err(library_syntax("mata mlib create: library name required")),
                [name] => *name,
                _ => {
                    return Err(MataError::runtime(
                        101,
                        "mata mlib create: one library name",
                    ));
                }
            };
            check_library_name(name)?;
            let dir = library_dir(session, options.dir.as_deref())?;
            let file = format!("{name}.mlib");
            let lib = LibraryFile::new("mlib", name, Vec::new());
            write_library(session, &dir.join(&file), &lib, options.replace)?;
            session.write_output_line(&format!("(library {file} created)"));
            Ok(())
        }
        "add" => {
            let options = parse_library_options(opts, &["complete"])?;
            let [name, fcns @ ..] = args.as_slice() else {
                return Err(library_syntax("mata mlib add: library name required"));
            };
            check_library_name(name)?;
            if fcns.is_empty() {
                return Err(library_syntax("mata mlib add: function list required"));
            }
            let selected = select_members(session, fcns)?;
            let dir = library_dir(session, options.dir.as_deref())?;
            let path = dir.join(format!("{name}.mlib"));
            let mut lib = match read_library_at(session, &path) {
                LibraryRead::Source(lib) if lib.kind == "mlib" => lib,
                LibraryRead::Missing => {
                    return Err(MataError::runtime(
                        RC_FILE_NOT_FOUND,
                        format!("file {} not found", path.display()),
                    ));
                }
                LibraryRead::Opaque(path) => {
                    return Err(MataError::UnsupportedBinaryMlib(path.display().to_string()));
                }
                LibraryRead::Source(_) | LibraryRead::Refused => {
                    return Err(MataError::runtime(
                        RC_NOT_OPENED,
                        format!("library {} could not be opened", path.display()),
                    ));
                }
            };
            let state = session.mata_libraries();
            let mut members = Vec::with_capacity(selected.len());
            for member in &selected {
                if lib.members.iter().any(|m| &m.name == member) {
                    return Err(MataError::runtime(
                        110,
                        format!("{member}() already exists in {name}.mlib"),
                    ));
                }
                members.extend(state.member(member));
            }
            let added = members.len();
            lib.members.extend(members);
            write_library(session, &path, &lib, true)?;
            session.write_output_line(&format!(
                "({added} function{} added)",
                if added == 1 { "" } else { "s" }
            ));
            Ok(())
        }
        "index" => {
            if !args.is_empty() || !opts.trim().is_empty() {
                return Err(library_syntax("mata mlib index: nothing allowed"));
            }
            let libs = session.mata_libraries();
            *libs.index.borrow_mut() = None;
            libs.refreshed_members.borrow_mut().clear();
            libs.refreshed_libraries.borrow_mut().clear();
            let index = library_index(session);
            session.write_output_line(".mlib libraries to be searched are now");
            for lib in &index.libraries {
                session.write_output_line(&format!("    {}", lib.display()));
            }
            Ok(())
        }
        "query" | "q" => {
            if !args.is_empty() || !opts.trim().is_empty() {
                return Err(library_syntax("mata mlib query: nothing allowed"));
            }
            let index = library_index(session);
            session.write_output_line(".mlib libraries searched:");
            for lib in &index.libraries {
                session.write_output_line(&format!("    {}", lib.display()));
            }
            Ok(())
        }
        other => Err(library_syntax(format!(
            "mata mlib {other}: subcommand must be create, add, index, or query"
        ))),
    }
}

/// The in-memory definitions a `mata mlib add` list selects, in order: `name()` names one
/// (`r(111)` when not in memory), `pat()` with `*` / `?` every match (none is fine). A name
/// listed twice is `r(602)`; an entry without `()` is `r(198)`.
fn select_members(session: &StataSession, fcns: &[&str]) -> Result<Vec<String>, MataError> {
    let state = session.mata_libraries();
    let mut selected: Vec<String> = Vec::new();
    for token in fcns {
        let Some(stem) = token.strip_suffix("()") else {
            return Err(library_syntax(format!("{token}: function names end in ()")));
        };
        if stem.contains(['*', '?']) {
            let valid = stem
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '*' | '?'));
            if !valid {
                return Err(library_syntax(format!("{token}: invalid name")));
            }
            for name in state.member_names() {
                if crate::commands::glob_match(stem.as_bytes(), name.as_bytes())
                    && !selected.iter().any(|s| s == name)
                {
                    selected.push(name.to_string());
                }
            }
            continue;
        }
        if !is_mata_name(stem) {
            return Err(library_syntax(format!("{token}: invalid name")));
        }
        if !state.definitions.contains_key(stem) {
            return Err(MataError::runtime(
                111,
                format!("function {stem}() not found"),
            ));
        }
        if selected.iter().any(|s| s == stem) {
            return Err(MataError::runtime(
                RC_FILE_EXISTS,
                format!("{stem}() listed more than once"),
            ));
        }
        selected.push(stem.to_string());
    }
    Ok(selected)
}

/// `mata mosave fcn() [, dir(path) replace complete]`.
fn exec_mosave(session: &mut StataSession, rest: &str) -> Result<(), MataError> {
    let (main, opts) = crate::commands::split_options(rest);
    let options = parse_library_options(opts, &["replace", "complete"])?;
    let args: Vec<&str> = main.split_whitespace().collect();
    let [token] = args.as_slice() else {
        return Err(library_syntax("mata mosave: one function name required"));
    };
    let name = token.strip_suffix("()").unwrap_or(token);
    if !is_mata_name(name) {
        return Err(library_syntax(format!("{token}: invalid name")));
    }
    let member = session
        .mata_libraries()
        .member(name)
        .ok_or_else(|| MataError::runtime(111, format!("function {name}() not found")))?;
    let dir = library_dir(session, options.dir.as_deref())?;
    let file = format!("{name}.mo");
    let lib = LibraryFile::new("mo", name, vec![member]);
    write_library(session, &dir.join(&file), &lib, options.replace)?;
    session.write_output_line(&format!("(file {file} created)"));
    Ok(())
}

// ----- Running Mata source ---------------------------------------------------------------------

/// Before Mata source runs, define the indexed library structs and classes it names that are
/// not in memory, so code that declares or constructs one (`c = myclass()`) finds it, as Stata
/// loads a library class on first touch.
fn preload_library_aggregates(session: &mut StataSession, vm: &mut MataVm, bytes: &[u8]) {
    let index = library_index(session);
    let refreshed_has_aggregates = session
        .mata_libraries()
        .refreshed_members
        .borrow()
        .values()
        .any(|(_, m)| m.kind != MemberKind::Function);
    if !index.has_aggregates() && !refreshed_has_aggregates {
        return;
    }
    let idents = identifiers(bytes);
    // Lazily refresh any stale `.rustata-mlib` owning a referenced class/support-bearing aggregate
    // before collecting its loadable source, so stale classes (e.g. `ColrSpace`) preload with all
    // v4-extracted methods on first touch.
    for &ident in &idents {
        if session.mata_libraries().definitions.contains_key(ident) || vm.has_struct(ident, None) {
            continue;
        }
        if let Some(entry) = index.members.get(ident)
            && entry.kind != MemberKind::Function
            && let Some(stale_idx) = entry.stale_lib_idx
            && session
                .mata_libraries()
                .refreshed_members
                .borrow()
                .get(ident)
                .is_none_or(|(owner, _)| *owner > stale_idx)
        {
            let _ = refresh_single_stale_library(session, &index, stale_idx, None);
        }
    }
    let mut sources = Vec::new();
    {
        let refreshed = session.mata_libraries().refreshed_members.borrow();
        for ident in idents {
            let entry = refreshed
                .get(ident)
                .map(|(_, m)| m)
                .or_else(|| index.members.get(ident));
            let Some(entry) = entry else {
                continue;
            };
            if entry.kind == MemberKind::Function
                || session.mata_libraries().definitions.contains_key(ident)
                || vm.has_struct(ident, None)
            {
                continue;
            }
            sources.push(entry.loadable_source());
        }
    }
    let state = session.mata_libraries_mut();
    for source in sources {
        if let Ok(program) = rustata_mata::parser::parse_program(source.as_bytes())
            && vm.define(&program, &RunOptions::abort()).is_ok()
        {
            state.autoloaded.get_mut().push(source);
        }
    }
    state.absorb_autoloaded();
}

/// Run the parsed items one at a time with [`MataVm::run`]'s semantics (a syntax error is
/// reported, or with `abort_on_error` returned, when execution reaches it), intercepting
/// `mata mlib` / `mata mosave` and keeping the library registry's view of the in-memory
/// definitions current (`mata clear`, `mata drop`, new definitions).
fn run_parsed(
    session: &mut StataSession,
    vm: &mut MataVm,
    bytes: &[u8],
    parsed: rustata_mata::parser::ParseOutput,
    opts: &RunOptions,
) -> Result<(), MataError> {
    let report = |session: &mut StataSession, err: MataError| -> Result<(), MataError> {
        if opts.abort_on_error || matches!(err, MataError::Interrupted | MataError::Exit(_)) {
            return Err(err);
        }
        rustata_mata::MataHost::write_error(session, &format!("{err}\n"));
        Ok(())
    };
    let mut errors = parsed.errors.into_iter().peekable();
    for item in parsed.program.items {
        while let Some(err) = errors.next_if(|e| e.span.start.offset <= item.span.start.offset) {
            report(session, MataError::from(err))?;
        }
        if let Err(err) = run_item(session, vm, bytes, item, opts) {
            report(session, err)?;
        }
    }
    for err in errors {
        report(session, MataError::from(err))?;
    }
    Ok(())
}

fn run_item(
    session: &mut StataSession,
    vm: &mut MataVm,
    bytes: &[u8],
    item: Item,
    opts: &RunOptions,
) -> Result<(), MataError> {
    let mut dropped: Vec<String> = Vec::new();
    let mut clears = false;
    if let ItemKind::Directive(d) = &item.kind {
        match d.command.as_str() {
            "mlib" | "mosave" => return exec_library_directive(session, &d.text),
            "clear" => clears = true,
            "drop" => {
                dropped = d
                    .text
                    .split_whitespace()
                    .skip(1)
                    .filter_map(|word| word.strip_suffix("()"))
                    .map(str::to_string)
                    .collect();
            }
            _ => {}
        }
    }
    let definition = if opts.scope.is_none() {
        definition_of(&item, bytes)
    } else {
        None
    };
    let span = item.span;
    let program = rustata_mata::ast::Program {
        items: vec![item],
        span,
    };
    let result = vm.run_program(session, &program, opts);
    let state = session.mata_libraries_mut();
    state.absorb_autoloaded();
    if clears {
        state.forget_definitions();
    }
    for name in dropped {
        if !vm.has_function(&name, None) {
            state.definitions.remove(&name);
        }
    }
    if let Some((key, def)) = definition {
        state.record(key, def);
    }
    result
}

// ----- Rustata's Mata base library -------------------------------------------------------------

/// Mata library functions Rustata provides as Mata source (autoloaded like Stata's own library
/// functions when called and not in memory), each black-box verified against Stata 19.5.
fn base_library_source(name: &str) -> Option<&'static str> {
    BASE_LIBRARY
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, source)| *source)
}

const BASE_LIBRARY: &[(&str, &str)] = &[
    // pathjoin(p1, p2): an empty part yields the other; otherwise p2's backslashes become
    // slashes, one leading slash is dropped, and a slash separates the parts unless p1 ends
    // in one.
    (
        "pathjoin",
        r#"string scalar pathjoin(string scalar p1, string scalar p2)
{
    string scalar q
    if (p2 == "") return(p1)
    if (p1 == "") return(p2)
    q = subinstr(p2, char(92), "/")
    if (substr(q, 1, 1) == "/") q = substr(q, 2, .)
    if (substr(p1, strlen(p1), 1) == "/") return(p1 + q)
    return(p1 + "/" + q)
}
"#,
    ),
    // st_macroexpand(s): s with the caller's macros expanded (`=exp`, `:extended`, nested
    // quotes), leading blanks removed; "" when the expansion fails.
    (
        "st_macroexpand",
        r#"string scalar st_macroexpand(string scalar s)
{
    string scalar res
    real scalar rc
    res = ""
    rc = _st_macroexpand(res, s)
    return(res)
}
"#,
    ),
    // _st_macroexpand(res, s): st_macroexpand() into res; returns 0.
    (
        "_st_macroexpand",
        r#"real scalar _st_macroexpand(res, string scalar s)
{
    real scalar rc
    rc = _stata("local __rustata_mx " + char(96) + char(34) + s + char(34) + char(39), 1)
    if (rc) res = ""
    else res = strltrim(st_local("__rustata_mx"))
    st_local("__rustata_mx", "")
    return(0)
}
"#,
    ),
    // st_tsrevar(s): the variable numbers of the (time-series operated) variables s names,
    // creating temporary variables for operated ones; an unknown or abbreviated name, or an
    // element naming several, is r(3598). r() is left unchanged.
    (
        "st_tsrevar",
        r#"real rowvector st_tsrevar(string rowvector s)
{
    real rowvector r
    real scalar i
    r = _st_tsrevar(s)
    for (i = 1; i <= cols(r); i++) {
        if (r[i] >= .) _error(3598)
    }
    return(r)
}
"#,
    ),
    // _st_tsrevar(s): st_tsrevar() with `.` for each element that fails.
    (
        "_st_tsrevar",
        r#"real rowvector _st_tsrevar(string rowvector s)
{
    real rowvector r
    real scalar i, rc
    string rowvector t
    r = J(1, cols(s), .)
    for (i = 1; i <= cols(s); i++) {
        t = tokens(s[i])
        if (cols(t) != 1) continue
        if (strpos(t[1], ".") == 0) {
            r[i] = _st_varindex(t[1])
            continue
        }
        st_local("__rustata_tv", t[1])
        rc = _stata("_return hold __rustata_tsrevar", 1)
        rc = _stata("tsrevar " + char(96) + "__rustata_tv" + char(39), 1)
        if (rc == 0) r[i] = _st_varindex(st_global("r(varlist)"))
        rc = _stata("_return restore __rustata_tsrevar", 1)
    }
    st_local("__rustata_tv", "")
    return(r)
}
"#,
    ),
    // st_rclear() / st_eclear() / st_sclear(): clear r(), e(), s().
    (
        "st_rclear",
        r#"void st_rclear()
{
    real scalar rc
    rc = _stata("_return hold __rustata_rclear", 1)
    rc = _stata("_return drop __rustata_rclear", 1)
}
"#,
    ),
    (
        "st_eclear",
        r#"void st_eclear()
{
    real scalar rc
    rc = _stata("ereturn clear", 1)
}
"#,
    ),
    (
        "st_sclear",
        r#"void st_sclear()
{
    real scalar rc
    rc = _stata("sreturn clear", 1)
}
"#,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_openers_and_ends() {
        assert_eq!(block_opener("mata"), Some(false));
        assert_eq!(block_opener("m"), Some(false));
        assert_eq!(block_opener("  mata:  // comment"), Some(true));
        assert_eq!(block_opener("  m:  // comment"), Some(true));
        assert_eq!(block_opener("mata :"), Some(true));
        assert_eq!(block_opener("m :"), Some(true));
        assert_eq!(block_opener("mata: x = 1"), None);
        assert_eq!(block_opener("m: x = 1"), None);
        assert_eq!(block_opener("matamore"), None);
        assert_eq!(block_opener("ma"), None);
        assert_eq!(prefixed_brace_opener("m {"), Some((vec![], 1)));
        assert_eq!(prefixed_brace_opener("m{"), Some((vec![], 1)));
        assert_eq!(
            prefixed_brace_opener("m real scalar f() {"),
            Some((vec![], 1))
        );
        assert_eq!(prefixed_brace_opener("ma {"), None);
        assert_eq!(prefixed_brace_opener("mata{ x = 20 }"), None);
        assert_eq!(prefixed_brace_opener("m{ x = 20 }"), None);
        assert!(is_mata_header_candidate("m real scalar f(real scalar x)"));
        assert!(mata_header_expects_brace("m real scalar f(real scalar x)"));
        assert!(mata_header_expects_brace(
            "qui m real scalar f(real scalar x)"
        ));
        assert!(!is_mata_header_candidate("ma real scalar f(real scalar x)"));
        assert!(!mata_header_expects_brace("m: f(x)"));
        assert!(is_block_end("end"));
        assert!(is_block_end("  end  // done"));
        assert!(!is_block_end("endx"));
        assert!(is_block_statement("mata:\nx = 1\nend"));
        assert!(!is_block_statement("mata: x = 1"));
    }

    #[test]
    fn prefixed_block_openers_peel_capture_quietly_noisily() {
        use PrefixKind::{Capture, Noisily, Quietly};
        assert_eq!(prefixed_block_opener("mata:"), Some((vec![], true)));
        assert_eq!(
            prefixed_block_opener("capture mata:"),
            Some((vec![Capture], true))
        );
        assert_eq!(
            prefixed_block_opener("qui mata"),
            Some((vec![Quietly], false))
        );
        assert_eq!(
            prefixed_block_opener("  capture quietly mata:  // c"),
            Some((vec![Capture, Quietly], true))
        );
        assert_eq!(
            prefixed_block_opener("noisily: mata"),
            Some((vec![Noisily], false))
        );
        assert_eq!(prefixed_block_opener("capture mata: x = 1"), None);
        assert_eq!(prefixed_block_opener("capture matax"), None);
        assert!(is_block_statement("capture mata:\nx = 1\nend"));
        assert!(is_block_statement("cap noi mata\nx = 1\nend"));
        assert!(!is_block_statement("capture mata: x = 1"));
    }

    #[test]
    fn bracket_depth_skips_strings_and_comments() {
        let depth = |lines: &[&str]| {
            let mut d = BracketDepth::default();
            for line in lines {
                d.scan(line);
            }
            (d.depth, d.in_block_comment)
        };
        assert_eq!(depth(&["real scalar f(real scalar x) {"]), (1, false));
        assert_eq!(depth(&["f({", "})"]), (0, false));
        assert_eq!(depth(&["s = \"{(\" // ("]), (0, false));
        assert_eq!(depth(&["s = `\"a\"b{\"'"]), (0, false));
        assert_eq!(depth(&["/* {", "( */ x = (1,"]), (1, false));
        assert_eq!(depth(&["x /* {"]), (0, true));
        assert!(starts_with_else("  else x = 1"));
        assert!(starts_with_else("else{"));
        assert!(starts_with_else("else"));
        assert!(!starts_with_else("elsewhere = 1"));
    }

    #[test]
    fn statement_reader_joins_continuations_skips_comments_and_ends_do_bodies() {
        // `///` (outside strings, after a blank) drops the rest of its line and joins the next.
        let head = |line| continuation_head(line, &mut 0);
        assert_eq!(head("a = 7 ///"), Some("a = 7 "));
        assert_eq!(head("a = 2 /// note"), Some("a = 2 "));
        assert_eq!(head("///"), Some(""));
        assert_eq!(head("s = \"a ///\""), None);
        assert_eq!(head("s = `\"x ///\"'"), None);
        assert_eq!(head("s = `\"a `\"q ///\"' b\"'"), None);
        assert_eq!(head("a = 1 // c ///"), None);
        assert_eq!(head("a = b///c"), None);
        // ... and never inside a block comment, which nests and may span lines; quotes inside a
        // comment are not strings.
        assert_eq!(head("/* disabled: x = a /// comment */"), None);
        assert_eq!(head("/* outer /* inner */ still /// comment */"), None);
        assert_eq!(head("a = 2 /* note */ ///"), Some("a = 2 /* note */ "));
        assert_eq!(head("a = 4 /* it\"s */ ///"), Some("a = 4 /* it\"s */ "));
        assert_eq!(head("s = \"*/\" ///"), Some("s = \"*/\" "));
        assert_eq!(head("s = \"/*\" ///"), Some("s = \"/*\" "));
        let mut depth = 0;
        assert_eq!(continuation_head("a = 3 /* open ///", &mut depth), None);
        assert_eq!(depth, 1);
        assert_eq!(continuation_head("  still /// inside", &mut depth), None);
        assert_eq!(
            continuation_head("  more */ + 8 ///", &mut depth),
            Some("  more */ + 8 ")
        );
        assert_eq!(depth, 0);
        let joined = join_continuations(&["a = 7 ///", "  + 1", "b = 2", "c = 1 ///"]);
        assert_eq!(joined, ["a = 7    + 1", "b = 2", "c = 1  "]);
        let joined = join_continuations(&["}", "/* disabled: x = a /// comment */", "else {"]);
        assert_eq!(joined, ["}", "/* disabled: x = a /// comment */", "else {"]);
        let rest: Vec<Cow<'_, str>> = ["/* a /* b */ c /// */", "else a = 2"]
            .into_iter()
            .map(Cow::Borrowed)
            .collect();
        assert_eq!(next_code_line(&rest).as_deref(), Some("else a = 2"));
        // Blank and comment-only lines are skipped when looking for `else`.
        let rest: Vec<Cow<'_, str>> = ["", "// c1", "/* c2", " still */", "  else x = 2"]
            .into_iter()
            .map(Cow::Borrowed)
            .collect();
        assert_eq!(next_code_line(&rest).as_deref(), Some("else x = 2"));
        assert_eq!(next_code_line(&rest[..4]), None);
        // A `do` statement ends with the line that closes its body.
        assert!(is_closed_do_body("do {\n    a++\n}\n"));
        assert!(is_closed_do_body("do a++\n"));
        assert!(!is_closed_do_body("do\n"));
        assert!(!is_closed_do_body("x = 1 +\n"));
        assert!(!is_closed_do_body("dox = 1 +\n"));
    }

    #[test]
    fn functions_belong_to_the_package_that_begins_their_name() {
        assert!(is_function_of("shp_area", "shp") && is_function_of("SHP", "shp"));
        for (function, package) in [("shp_area", "sh"), ("shparea", "shp"), ("a_b", "a")] {
            assert!(!is_function_of(function, package), "{function} {package}");
        }
    }

    /// `.mlib` evidence is read only through the checked reader: a symlinked or non-regular
    /// candidate (here a socket) is never followed or read, a regular one is, and nothing in a
    /// StataCorp installation directory is read.
    #[cfg(unix)]
    #[test]
    fn mlib_evidence_reads_only_regular_files_through_the_checked_reader() {
        use crate::runtime::ado_loader::clean_room_dir_check;
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ado_dir = root.path().join("pkg");
        std::fs::create_dir(&ado_dir).unwrap();
        std::fs::write(ado_dir.join("caller.ado"), "program define caller\nend\n").unwrap();
        let target = outside.path().join("real.mlib");
        std::fs::write(&target, b"\0aie72_sym_fn\0").unwrap();
        std::os::unix::fs::symlink(&target, ado_dir.join("laie72.mlib")).unwrap();
        let _socket =
            std::os::unix::net::UnixListener::bind(ado_dir.join("laie72_sym.mlib")).unwrap();
        let mut session = session_in(root.path());
        // `.ado` provenance records the file's real path.
        let real_ado_dir = std::fs::canonicalize(&ado_dir).unwrap();
        let ado = real_ado_dir.join("caller.ado").display().to_string();
        session.push_ado_context(Some(ado));
        let (entry, rel) = ado_path_entry(&session, &real_ado_dir).unwrap();
        assert_eq!(rel, Path::new("pkg"));
        let dir = entry.walk(&rel, &clean_room_dir_check).unwrap();
        for refused in ["laie72.mlib", "laie72_sym.mlib"] {
            let read = read_library(&session, &dir, refused);
            assert!(matches!(read, LibraryRead::Refused), "{refused}");
        }
        assert_eq!(locate_mlib_provider(&session, "aie72_sym_fn"), None);
        std::fs::remove_file(ado_dir.join("laie72.mlib")).unwrap();
        std::fs::write(ado_dir.join("laie72.mlib"), b"\0aie72_sym_fn\0").unwrap();
        assert_eq!(
            locate_mlib_provider(&session, "aie72_sym_fn"),
            Some(dir.display().join("laie72.mlib"))
        );
        // A directory below a folder holding a Stata executable is clean-room denied, both as a
        // walked directory and as the real path of an opened file.
        let install = root.path().join("stata19");
        std::fs::create_dir_all(install.join("ado").join("mine")).unwrap();
        std::fs::write(install.join("stata-se"), b"").unwrap();
        std::fs::write(
            install.join("ado").join("mine").join("x.mlib"),
            b"\0aie72_sym_fn\0",
        )
        .unwrap();
        let mine = Path::new("stata19/ado/mine");
        assert!(entry.walk(mine, &clean_room_dir_check).is_err());
        let unchecked = entry.walk(mine, &|_| Ok(())).unwrap();
        let read = read_library(&session, &unchecked, "x.mlib");
        assert!(matches!(read, LibraryRead::Refused));
        session.pop_ado_context();
    }

    /// The trusted root of an `.mlib` read is the ado-path entry the `.ado`
    /// file lies in. With an external ado-path entry whose `l/` is a symlink to a directory
    /// outside the package, the library there is never listed or read (the walk from the
    /// entry's descriptor refuses the symlinked component), so the function stays unresolved;
    /// the same library in a real `l/` is found. Candidates outside the entry (the parent of a
    /// flat entry) are never opened either.
    #[cfg(unix)]
    #[test]
    fn mlib_reads_refuse_a_symlinked_l_directory_escaping_the_ado_path_entry() {
        use crate::runtime::ado_loader::clean_room_dir_check;
        let wd = tempfile::tempdir().unwrap();
        let tree = tempfile::tempdir().unwrap();
        let entry_dir = tree.path().join("pkgs");
        let escape = tree.path().join("escape");
        std::fs::create_dir_all(&entry_dir).unwrap();
        std::fs::create_dir_all(&escape).unwrap();
        std::fs::write(entry_dir.join("caller.ado"), "program define caller\nend\n").unwrap();
        std::fs::write(escape.join("laie72.mlib"), b"\0aie72_escape_fn\0").unwrap();
        // A library in the entry's parent: outside the entry, never evidence.
        std::fs::write(tree.path().join("laie72.mlib"), b"\0aie72_parent_fn\0").unwrap();
        std::os::unix::fs::symlink(&escape, entry_dir.join("l")).unwrap();
        let mut session = session_in(wd.path());
        let real_entry = std::fs::canonicalize(&entry_dir).unwrap();
        session.set_ado_path(vec![crate::session::AdoPathEntry::Dir(
            real_entry.display().to_string(),
        )]);
        session.push_ado_context(Some(real_entry.join("caller.ado").display().to_string()));

        let (entry, rel) = ado_path_entry(&session, &real_entry).unwrap();
        assert_eq!(rel, Path::new(""));
        let refused = entry
            .walk(Path::new("l"), &clean_room_dir_check)
            .err()
            .expect("a symlinked `l/` is refused");
        assert_eq!(
            refused.kind(),
            std::io::ErrorKind::PermissionDenied,
            "{refused}"
        );
        assert_eq!(locate_mlib_provider(&session, "aie72_escape_fn"), None);
        assert_eq!(locate_mlib_provider(&session, "aie72_parent_fn"), None);

        // Control: the same library in a real `l/` inside the entry is evidence.
        std::fs::remove_file(entry_dir.join("l")).unwrap();
        std::fs::create_dir(entry_dir.join("l")).unwrap();
        std::fs::copy(
            escape.join("laie72.mlib"),
            entry_dir.join("l").join("laie72.mlib"),
        )
        .unwrap();
        assert_eq!(
            locate_mlib_provider(&session, "aie72_escape_fn"),
            Some(entry.display().join("l").join("laie72.mlib"))
        );

        // Loaded from the readable source of its package, it lacks what the source lacks.
        std::fs::write(
            entry_dir.join("aie72.mata"),
            "mata:\nvoid aie72_ok() {}\nend\n",
        )
        .unwrap();
        session.mata_libraries_mut().invalidate_index();
        assert_eq!(locate_mlib_provider(&session, "aie72_escape_fn"), None);
        session.pop_ado_context();
    }

    fn session_in(dir: &Path) -> StataSession {
        let mut session = StataSession::new(dir);
        session.set_ado_sysdirs(crate::session::AdoSysdirs::from_home(None));
        session
    }

    fn scalar(session: &StataSession, name: &str) -> Option<f64> {
        match session.scalar(name) {
            Some(crate::session::StataScalar::Float(v)) => Some(*v),
            _ => None,
        }
    }

    /// Each line of a block is expanded only after the earlier statements ran.
    #[test]
    fn block_lines_expand_after_earlier_statements_run() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = session_in(dir.path());
        let script = "local z before\nmata:\nst_local(\"z\", \"after\")\nst_local(\"copied\", \"`z'\")\nst_local(\"w\", \"2\")\nx = (`w',\n`w')\nst_numscalar(\"m3\", x[1] + 10 * x[2])\nreal scalar fexp()\n{\n    return(`w')\n}\nst_numscalar(\"m2\", fexp())\nend\nscalar copied_after = (\"`copied'\" == \"after\")\n";
        crate::runtime::execute_source(&mut session, "t.do", script, None).unwrap();
        assert_eq!(scalar(&session, "copied_after"), Some(1.0));
        assert_eq!(scalar(&session, "m3"), Some(22.0));
        assert_eq!(scalar(&session, "m2"), Some(2.0));
    }

    /// A failed load-time `mata` block unwinds the `.ado` file's programs, Mata functions, and
    /// structs; the next call loads (and fails) again. `clear mata` keeps a loaded file's
    /// private Mata helpers; `program drop` reloads the file.
    #[test]
    fn ado_load_is_atomic_and_clear_mata_keeps_private_helpers() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("atomx.ado"),
            "program define atomx\n    scalar atomran = 1\nend\nmata:\nst_numscalar(\"atomcnt\", st_numscalar(\"atomcnt\") + 1)\nstruct atomx_s {\n    real scalar a\n}\nreal scalar _atomx_ok() return(1)\n_atomx_undefined_aie72()\nend\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("cmx.ado"),
            "program define cmx\n    mata: st_numscalar(\"cmv\", _cmx_h())\nend\nmata:\nst_numscalar(\"cmcnt\", st_numscalar(\"cmcnt\") + 1)\nreal scalar _cmx_h() return(42)\nend\n",
        )
        .unwrap();
        let mut session = session_in(dir.path());
        session.eval("scalar atomcnt = 0").unwrap();
        for attempt in 1..=2 {
            let err = session.eval("atomx").expect_err("load fails");
            assert_eq!(err.rc(), 3499, "{err}");
            assert!(session.program("atomx").is_none());
            assert!(session.mata_vm().struct_names().all(|s| s != "atomx_s"));
            assert_eq!(scalar(&session, "atomcnt"), Some(f64::from(attempt)));
        }
        assert_eq!(scalar(&session, "atomran"), None);

        session.eval("scalar cmcnt = 0").unwrap();
        session.eval("cmx").unwrap();
        for clear in ["clear mata", "mata: mata clear"] {
            session.eval(clear).unwrap();
            session.eval("scalar cmv = 0").unwrap();
            session.eval("cmx").unwrap();
            assert_eq!(scalar(&session, "cmv"), Some(42.0), "{clear}");
            assert_eq!(scalar(&session, "cmcnt"), Some(1.0), "{clear}");
        }
        session.eval("program drop cmx").unwrap();
        session.eval("cmx").unwrap();
        assert_eq!(scalar(&session, "cmcnt"), Some(2.0));
    }

    #[test]
    fn one_liners_split_colon_and_plain_forms() {
        assert_eq!(one_liner("mata: x = 1"), Some((true, " x = 1")));
        assert_eq!(one_liner("mata x = 1"), Some((false, " x = 1")));
        assert_eq!(one_liner("m: x = 1"), Some((true, " x = 1")));
        assert_eq!(one_liner("m x = 1"), Some((false, " x = 1")));
        assert_eq!(one_liner("mata"), Some((false, "")));
        assert_eq!(one_liner("m"), Some((false, "")));
        assert_eq!(one_liner("mata{ x = 20 }"), Some((false, "{ x = 20 }")));
        assert_eq!(one_liner("m{ x = 20 }"), Some((false, "{ x = 20 }")));
        assert_eq!(one_liner("ma { x = 20 }"), None);
        assert_eq!(one_liner("matax = 1"), None);
        assert_eq!(one_liner("summarize"), None);
    }

    #[test]
    fn ado_top_level_items_skip_programs_and_keep_locals_and_blocks() {
        let root = tempfile::tempdir().unwrap();
        let text = "*! v1\nlocal RS real scalar\nprogram define foo\n  mata: f()\nend\n/* mata:\n*/\nmata:\n`RS' f() return(1)\nend\nprogram bar\nend\n";
        let mut session = session_in(root.path());
        run_ado_mata(&mut session, text, "foo.ado", "foo.ado", "sha-test").unwrap();
        session.push_ado_context(Some("foo.ado".to_string()));
        session.eval("mata: st_numscalar(\"v\", f())").unwrap();
        session.pop_ado_context();
        assert_eq!(scalar(&session, "v"), Some(1.0));
        assert!(session.eval("mata: f()").is_err());
    }

    #[test]
    fn build_source_library_extracts_bare_and_wrapped_mata_with_aliases_and_autoloads() {
        let aliases = b"local MAIN DemoBox\nlocal Main class `MAIN' scalar\nlocal RS real scalar\n";
        let wrapped = b"*! v1\nversion 14\ninclude \"demo_type_aliases.mata\"\nmata:\n/* comment with\nend\ninside */\nstruct DemoInner {\n    `RS' v\n}\nclass `MAIN' {\n    struct DemoInner scalar inner\n    void init()\n    `RS' value()\n}\nvoid `MAIN'::init(`RS' x) {\n    inner.v = x\n}\n`RS' `MAIN'::value() {\n    return(inner.v * 3)\n}\n`RS' demo_box_val(`RS' x) {\n    `Main' b\n    b.init(x)\n    return(b.value())\n}\nend\n";
        let bare = b"// bare mata helper\nreal scalar demo_add_ten(real scalar x)\n{\n    if (x >= 0) {\n        return(x + 10)\n    }\n    return(x)\n}\n";
        let comment_only = b"* synthetic comment-only mata file\n";

        let cancel = crate::session::CancelToken::new();
        // Comment-only file produces no library.
        let empty = build_source_library_bytes("lcomment", &[("stub.mata", comment_only)], &cancel)
            .unwrap();
        assert!(empty.bytes.is_none());
        assert_eq!(empty.definition_count, 0);

        let built = build_source_library_bytes(
            "ldemopkg",
            &[
                ("demo_main.mata", wrapped),
                ("demo_bare.mata", bare),
                ("demo_type_aliases.mata", aliases),
            ],
            &cancel,
        )
        .unwrap();
        let bytes = built.bytes.expect("non-empty source library");
        assert!(
            built.definition_count >= 4,
            "expected struct, class, and functions; got {}",
            built.definition_count
        );
        assert!(built.dropped_definitions.is_empty());
        assert!(bytes.starts_with(LIBRARY_MAGIC.as_bytes()));

        // Write `l/ldemopkg.rustata-mlib` to PLUS and verify autoloading + index invalidation.
        let root = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(&work).unwrap();
        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus.clone()),
            oldplace: None,
        });
        // Prime the library index before the `.rustata-mlib` exists on disk.
        session.eval("mata: x = 1").unwrap();
        assert_eq!(
            session
                .eval("mata: st_numscalar(\"r1\", demo_add_ten(5))")
                .unwrap_err()
                .rc(),
            3499
        );

        let l_dir = plus.join("l");
        std::fs::create_dir_all(&l_dir).unwrap();
        std::fs::write(l_dir.join(format!("ldemopkg.{SOURCE_LIBRARY_EXT}")), &bytes).unwrap();
        session.mata_libraries_mut().invalidate_index();

        session
            .eval("mata: st_numscalar(\"r1\", demo_add_ten(5))")
            .unwrap();
        session
            .eval("mata: st_numscalar(\"r2\", demo_box_val(7))")
            .unwrap();
        assert_eq!(scalar(&session, "r1"), Some(15.0));
        assert_eq!(scalar(&session, "r2"), Some(21.0));
    }

    #[test]
    fn build_source_library_evaluates_static_guards_and_drops_dynamic_or_broken_defs() {
        // 1. ftools-shaped `if (c(stata_version) < 13)` must NOT override `selectindex`, while
        //    an active `else` branch applies cleanly, and an undefined simple local (`debug`)
        //    expands to empty string as in Stata.
        let ftools_shaped = br#"
local sel selectindex
if (c(stata_version) < 13) {
    local sel nonexistent_legacy_selectindex
}
else {
    local bonus 7
}
if (c(stata_version) < 13) local bonus 999
forvalues i = 1/3 {
    local po`i' , p`i'
}
if (`unknown_runtime_flag' == 1) {
    local dyn_macro foo
    mata:
    real scalar never_extracted() return(1)
    end
}
mata:
real scalar good_sel(real rowvector v)
{
    `debug'
    return(cols(`sel'(v)) + `bonus')
}
real scalar uses_loop_macro(real scalar x)
{
    return(x `po2')
}
real scalar uses_dyn_macro()
{
    return(`dyn_macro')
}
real scalar broken_syntax(real scalar x)
{
    return(x + + )
}
end
mata: real scalar one_line_helper(real scalar x) return(x * 2)
"#;
        let cancel = crate::session::CancelToken::new();
        let built = build_source_library_bytes("lguard", &[("guard.mata", ftools_shaped)], &cancel)
            .unwrap();
        let bytes = built.bytes.expect("good functions should be serialized");
        assert_eq!(built.definition_count, 2);
        assert_eq!(built.skipped_dynamic_blocks, 1);
        assert!(
            built
                .dropped_definitions
                .contains(&"uses_loop_macro".to_string()),
            "dropped={:?}",
            built.dropped_definitions
        );
        assert!(
            built
                .dropped_definitions
                .contains(&"uses_dyn_macro".to_string()),
            "dropped={:?}",
            built.dropped_definitions
        );
        assert!(
            built
                .dropped_definitions
                .contains(&"broken_syntax".to_string()),
            "dropped={:?}",
            built.dropped_definitions
        );

        let lib = LibraryFile::parse(&bytes).expect("valid library json");
        let names: BTreeSet<&str> = lib.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["good_sel", "one_line_helper"]));

        // Execute `good_sel` and `one_line_helper` via autoload to verify `selectindex` works.
        let root = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(plus.join("l")).unwrap();
        std::fs::write(
            plus.join("l").join(format!("lguard.{SOURCE_LIBRARY_EXT}")),
            &bytes,
        )
        .unwrap();
        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus),
            oldplace: None,
        });
        session
            .eval("mata: st_numscalar(\"gs\", good_sel((1, 0, 1)))")
            .unwrap();
        session
            .eval("mata: st_numscalar(\"ol\", one_line_helper(9))")
            .unwrap();
        assert_eq!(scalar(&session, "gs"), Some(9.0));
        assert_eq!(scalar(&session, "ol"), Some(18.0));

        // 2. When EVERY definition is broken/dynamic, returns `bytes: None` (fails closed).
        let all_broken = br#"
forvalues i = 1/2 {
    local d`i' x
}
mata:
real scalar only_bad() return(`d1')
end
"#;
        let empty =
            build_source_library_bytes("lbad", &[("bad.mata", all_broken)], &cancel).unwrap();
        assert!(empty.bytes.is_none());
        assert_eq!(empty.definition_count, 0);
        assert!(empty.dropped_definitions.contains(&"only_bad".to_string()));
    }

    #[test]
    fn build_source_library_round2_adversarial_and_soundness_regressions() {
        let cancel = crate::session::CancelToken::new();

        // 1. Compound `if (a) | (b) {` and `if (a) & (b) {` guards (including nested inside a
        //    false outer block) must NEVER fail open.
        let compound_if = br#"
local v 1
if (c(stata_version) < 13) | (c(stata_version) < 12) {
    local v 1999
    mata:
    real scalar pa_legacy() return(1)
    end
}
if (c(stata_version) < 13) & (c(SE)) {
    local v 2999
    mata:
    real scalar pa_legacy2() return(2)
    end
}
if (c(stata_version) < 13) {
    if (c(stata_version) < 12) | (c(stata_version) < 11) {
        local v 3999
    }
    mata:
    real scalar pn2_legacy() return(3)
    end
}
mata:
real scalar pa_val() return(`v')
end
"#;
        let b1 =
            build_source_library_bytes("lcomp", &[("comp.mata", compound_if)], &cancel).unwrap();
        let lib1 = LibraryFile::parse(&b1.bytes.unwrap()).unwrap();
        let names1: BTreeSet<&str> = lib1.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names1, BTreeSet::from(["pa_val"]));
        assert!(lib1.members[0].source.contains("return(1)"));

        // 2. Conditional `include` inside an inactive branch MUST NOT be extracted in a second
        //    pass, while a genuine mutual include cycle (`cyc_a <-> cyc_b`) still recovers.
        let main_inc = br#"
if (c(stata_version) >= 16) {
    include "new.mata"
}
else {
    include "old.mata"
}
"#;
        let new_inc = b"mata:\nreal scalar pc_val() return(16)\nend\n";
        let old_inc =
            b"mata:\nreal scalar pc_val() return(9)\nreal scalar pc_old_only() return(1)\nend\n";
        let b2 = build_source_library_bytes(
            "linc",
            &[
                ("main.mata", main_inc),
                ("new.mata", new_inc),
                ("old.mata", old_inc),
            ],
            &cancel,
        )
        .unwrap();
        let lib2 = LibraryFile::parse(&b2.bytes.unwrap()).unwrap();
        let names2: BTreeSet<&str> = lib2.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names2, BTreeSet::from(["pc_val"]));
        assert!(lib2.members[0].source.contains("return(16)"));

        let cyc_a = b"include \"cyc_b.mata\"\nmata:\nreal scalar fa() return(1)\nend\n";
        let cyc_b = b"include \"cyc_a.mata\"\nmata:\nreal scalar fb() return(2)\nend\n";
        let b2c = build_source_library_bytes(
            "lcyc",
            &[("cyc_a.mata", cyc_a), ("cyc_b.mata", cyc_b)],
            &cancel,
        )
        .unwrap();
        let lib2c = LibraryFile::parse(&b2c.bytes.unwrap()).unwrap();
        let names2c: BTreeSet<&str> = lib2c.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names2c, BTreeSet::from(["fa", "fb"]));

        // 3. Untracked local mutations (`tempname`, `gettoken`, `mata: st_local`, `local n: ...`,
        //    `local a=5`, `local b 7` -> `local b=8`, `local t1 100` -> loop `local t`i' 200`,
        //    external command `ms_get_version`, and `c(MP)`) never silently serialize stale/empty.
        let local_edges = br#"
tempname T
gettoken first rest : stuff
local a=5
local b 7
local b=8
local m 7
local m: word count a b c d
local n: word count a b c
local t1 100
forvalues i = 1/2 {
    local t`i' 200
}
mata:
st_local("fromst", "41")
real scalar ok_compact() return(`a' + `b')
real scalar bad_temp() return(strlen("`T'"))
real scalar bad_tok() return(strlen("`first'"))
real scalar bad_stlocal() return(1`fromst')
real scalar bad_ext_n() return(1`n')
real scalar bad_ext_m() return(`m')
real scalar bad_loop_t1() return(`t1')
end
if (c(MP)) {
    mata:
    real scalar mp_skipped() return(1)
    end
}
"#;
        let b3 = build_source_library_bytes("lloc", &[("loc.mata", local_edges)], &cancel).unwrap();
        let lib3 = LibraryFile::parse(&b3.bytes.unwrap()).unwrap();
        let names3: BTreeSet<&str> = lib3.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names3, BTreeSet::from(["ok_compact"]));
        assert!(lib3.members[0].source.contains("return(5 + 8)"));
        assert_eq!(b3.skipped_dynamic_blocks, 1);
        for dropped in [
            "bad_temp",
            "bad_tok",
            "bad_stlocal",
            "bad_ext_n",
            "bad_ext_m",
            "bad_loop_t1",
        ] {
            assert!(
                b3.dropped_definitions.contains(&dropped.to_string()),
                "expected {dropped} in {:?}",
                b3.dropped_definitions
            );
        }

        // External ado command (`ms_get_version`) prevents unassigned locals from silently
        // expanding to `""`.
        let ext_cmd = br#"
local known 99
ms_get_version mypkg
mata:
real scalar uses_known() return(`known')
real scalar uses_pkgver() return(strlen("`package_version'"))
end
"#;
        let b3e = build_source_library_bytes("lext", &[("ext.mata", ext_cmd)], &cancel).unwrap();
        let lib3e = LibraryFile::parse(&b3e.bytes.unwrap()).unwrap();
        let names3e: BTreeSet<&str> = lib3e.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names3e, BTreeSet::from(["uses_known"]));
        assert!(b3e.dropped_definitions.contains(&"uses_pkgver".to_string()));

        // Statically known local guard (`if (`is_vector')`) evaluates both branches cleanly.
        let local_guard = br#"
local is_vector 0
if (`is_vector') {
    mata:
    real scalar branch_a() return(1)
    end
}
else {
    mata:
    real scalar branch_b() return(2)
    end
}
"#;
        let b3g = build_source_library_bytes("llg", &[("lg.mata", local_guard)], &cancel).unwrap();
        let lib3g = LibraryFile::parse(&b3g.bytes.unwrap()).unwrap();
        let names3g: BTreeSet<&str> = lib3g.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names3g, BTreeSet::from(["branch_b"]));

        // 4. Broken AST-less `class PhGone` is reported AND functions referencing `PhGone` are
        //    also dropped (never serialized with a dangling class reference).
        let broken_class = br#"
mata:
class PhGone {
    real scalar +++ broken
}
real scalar use_ph() {
    class PhGone scalar p
    return(1)
}
real scalar healthy() return(7)
end
"#;
        let b4 = build_source_library_bytes("lph", &[("ph.mata", broken_class)], &cancel).unwrap();
        let lib4 = LibraryFile::parse(&b4.bytes.unwrap()).unwrap();
        let names4: BTreeSet<&str> = lib4.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names4, BTreeSet::from(["healthy"]));
        assert!(b4.dropped_definitions.contains(&"PhGone".to_string()));
        assert!(b4.dropped_definitions.contains(&"use_ph".to_string()));

        // 5. Adversarial stack-overflow / quadratic hang payloads fail closed or terminate fast
        //    with zero crash or hang.
        let mut many_or = String::from("if (");
        for _ in 0..50_000 {
            many_or.push_str("1|");
        }
        many_or.push_str("1) {\nmata:\nreal scalar f() return(1)\nend\n}\n");
        let res_or = build_source_library_bytes("lor", &[("or.mata", many_or.as_bytes())], &cancel);
        assert!(matches!(
            res_or,
            Err(SourceLibraryError::ExpansionBudgetExceeded(_))
        ));

        let nested_quotes = format!(
            "mata:\nreal scalar f() return({}1{})\nend\n",
            "`".repeat(15_000),
            "'".repeat(15_000)
        );
        let res_nest = build_source_library_bytes(
            "lnest",
            &[("nest.mata", nested_quotes.as_bytes())],
            &cancel,
        );
        assert!(matches!(
            res_nest,
            Err(SourceLibraryError::ExpansionBudgetExceeded(_))
        ));

        let many_not = format!(
            "if ({}1) {{\nmata:\nreal scalar f() return(1)\nend\n}}\n",
            "!".repeat(3_500)
        );
        let res_not =
            build_source_library_bytes("lnot", &[("not.mata", many_not.as_bytes())], &cancel)
                .unwrap();
        assert_eq!(res_not.definition_count, 1);

        // Pre-cancelled token aborts cleanly with `Cancelled`.
        let cancelled = crate::session::CancelToken::new();
        cancelled.cancel();
        assert_eq!(
            build_source_library_bytes(
                "lcan",
                &[("a.mata", b"real scalar f() return(1)\n")],
                &cancelled
            )
            .unwrap_err(),
            SourceLibraryError::Cancelled
        );
    }

    #[test]
    fn build_source_library_deduplicates_support_orders_deps_postorder_and_bounds_expansion() {
        // 1. Post-order DFS dependency ordering: function mentions `DepA` then `DepB`, where
        //    `DepB` depends on `DepA`, plus reverse mention order, plus mutual cycle `CycA`/`CycB`.
        let mut state = MataLibraryState::default();
        let dep_src = br#"
struct DepA {
    real scalar x
}
struct DepB {
    struct DepA scalar a
}
struct CycA {
    pointer(struct CycB scalar) scalar b
}
struct CycB {
    pointer(struct CycA scalar) scalar a
}
real scalar fn_ab() {
    struct DepA scalar a
    struct DepB scalar b
    return(a.x + b.a.x)
}
real scalar fn_ba() {
    struct DepB scalar b
    struct DepA scalar a
    return(a.x + b.a.x)
}
real scalar fn_cyc() {
    struct CycA scalar c
    return(0)
}
"#;
        let parsed = rustata_mata::parser::parse_program(dep_src).unwrap();
        for item in &parsed.items {
            if let Some((k, d)) = definition_of(item, dep_src) {
                state.record(k, d);
            }
        }
        let ab = state.collect_support_names("fn_ab", &state.definitions["fn_ab"].source);
        let ba = state.collect_support_names("fn_ba", &state.definitions["fn_ba"].source);
        let cyc = state.collect_support_names("fn_cyc", &state.definitions["fn_cyc"].source);
        assert_eq!(ab, vec!["DepA".to_string(), "DepB".to_string()]);
        assert_eq!(ba, vec!["DepA".to_string(), "DepB".to_string()]);
        assert_eq!(cyc, vec!["CycB".to_string(), "CycA".to_string()]);

        // 2. Deduplicated support prevents O(N*M) amplification: one 40 KB padded struct + 250
        //    functions referencing it stays well under 500 KB (not 10+ MB!).
        let pad = "a".repeat(200);
        let mut big = String::from("struct BigAgg {\n");
        for i in 0..200 {
            big.push_str(&format!("    real scalar f{i} // {pad}\n"));
        }
        big.push_str("}\n");
        for i in 0..250 {
            big.push_str(&format!(
                "real scalar use_big_{i}() {{\n    struct BigAgg scalar s\n    return(s.f0)\n}}\n"
            ));
        }
        let cancel = crate::session::CancelToken::new();
        let built =
            build_source_library_bytes("lbig", &[("big.mata", big.as_bytes())], &cancel).unwrap();
        let bytes = built.bytes.expect("deduplicated library");
        assert_eq!(built.definition_count, 251);
        assert!(
            bytes.len() < 300 * 1024,
            "deduplicated support must stay compact, got {} bytes",
            bytes.len()
        );
        let lib = LibraryFile::parse(&bytes).unwrap();
        assert_eq!(
            lib.generator_version,
            Some(SOURCE_LIBRARY_GENERATOR_VERSION)
        );
        assert!(lib.support.contains_key("BigAgg"));

        // 3. Exponential macro expansion fails with ExpansionBudgetExceeded (never silently).
        let mut bomb = String::from("local a XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX\n");
        for (prev, next) in [
            ("a", "b"),
            ("b", "c"),
            ("c", "d"),
            ("d", "e"),
            ("e", "f"),
            ("f", "g"),
            ("g", "h"),
            ("h", "i"),
            ("i", "j"),
            ("j", "k"),
            ("k", "l"),
            ("l", "m"),
        ] {
            bomb.push_str(&format!("local {next} `{prev}'`{prev}'\n"));
        }
        bomb.push_str("mata:\nreal scalar boom() return(1) // `m'\nend\n");
        let err = build_source_library_bytes("lbomb", &[("bomb.mata", bomb.as_bytes())], &cancel)
            .expect_err("macro bomb must error");
        assert!(matches!(
            err,
            SourceLibraryError::ExpansionBudgetExceeded(_)
        ));

        // 4. Long package names sharing a 35-char prefix get distinct collision-free stems.
        let stem_a = source_library_name("very_long_empirical_package_prefix_alpha");
        let stem_b = source_library_name("very_long_empirical_package_prefix_beta");
        assert_ne!(stem_a, stem_b);
        assert!(stem_a.len() <= MAX_MATA_NAME);
        assert!(stem_b.len() <= MAX_MATA_NAME);
        assert!(check_library_name(&stem_a).is_ok());
        assert!(check_library_name(&stem_b).is_ok());

        // 5. Locals do not leak across unrelated files unless `include`d.
        let file_a = b"local SECRET 42\nmata:\nreal scalar from_a() return(`SECRET')\nend\n";
        let file_b = b"mata:\nreal scalar from_b() return(1 `SECRET')\nend\n";
        let isolated =
            build_source_library_bytes("liso", &[("a.mata", file_a), ("b.mata", file_b)], &cancel)
                .unwrap();
        let lib_iso = LibraryFile::parse(&isolated.bytes.unwrap()).unwrap();
        let fb = lib_iso.members.iter().find(|m| m.name == "from_b").unwrap();
        assert!(
            !fb.source.contains("42"),
            "locals from a.mata must not leak into unrelated b.mata: {}",
            fb.source
        );
    }

    #[test]
    fn build_source_library_round3_exit_do_globals_skipped_stlocal_fanout_and_p2s() {
        let cancel = crate::session::CancelToken::new();

        // 1. Active `exit` ends the file; dynamic `exit` makes remainder dynamic; inactive
        //    `exit` is ignored.
        let exit_src = br#"
mata:
real scalar ex_val() return(1)
end
if (c(stata_version) < 13) exit
if (c(stata_version) >= 13) exit
mata:
real scalar ex_val() return(999)
real scalar ex_after() return(2)
end
"#;
        let b_exit =
            build_source_library_bytes("lexit", &[("ex.mata", exit_src)], &cancel).unwrap();
        let lib_exit = LibraryFile::parse(&b_exit.bytes.unwrap()).unwrap();
        let names_exit: BTreeSet<&str> = lib_exit.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names_exit, BTreeSet::from(["ex_val"]));
        assert!(lib_exit.members[0].source.contains("return(1)"));

        let dyn_exit_src = br#"
mata:
real scalar dx_before() return(1)
end
if (`unknown_flag' == 1) exit
mata:
real scalar dx_after() return(2)
end
"#;
        let b_dexit =
            build_source_library_bytes("ldexit", &[("dex.mata", dyn_exit_src)], &cancel).unwrap();
        let lib_dexit = LibraryFile::parse(&b_dexit.bytes.unwrap()).unwrap();
        let names_dexit: BTreeSet<&str> =
            lib_dexit.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names_dexit, BTreeSet::from(["dx_before"]));
        assert_eq!(b_dexit.skipped_dynamic_blocks, 1);

        // 2. `do` / `run` isolate child scopes and never extract untaken branches.
        let do_master = br#"
local leaked 99
if (c(stata_version) >= 16) do "pm_new.mata"
else do "pm_old.mata"
"#;
        let do_new = b"mata:\nreal scalar pm_val() return(16 `leaked')\nend\n";
        let do_old =
            b"mata:\nreal scalar pm_val() return(9)\nreal scalar pm_old_only() return(1)\nend\n";
        let b_do = build_source_library_bytes(
            "ldo",
            &[
                ("master.mata", do_master),
                ("pm_new.mata", do_new),
                ("pm_old.mata", do_old),
            ],
            &cancel,
        )
        .unwrap();
        let lib_do = LibraryFile::parse(&b_do.bytes.unwrap()).unwrap();
        let names_do: BTreeSet<&str> = lib_do.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names_do, BTreeSet::from(["pm_val"]));
        assert!(lib_do.members[0].source.contains("return(16 )"));
        assert!(b_do.dropped_definitions.is_empty());

        // 3. Global macros (`$PGFLAG`, `${PGFLAG}`) are treated as dynamic in guards,
        //    locals, and Mata lines (never compared as literal non-empty strings).
        let glob_src = br#"
if ("$PGFLAG" != "") {
    mata:
    real scalar g_nonempty() return(1)
    end
}
if ("$PGFLAG" == "") {
    mata:
    real scalar g_empty() return(2)
    end
}
local lg "$PGFLAG"
mata:
real scalar g_uses_local() return(strlen("`lg'"))
real scalar g_uses_direct() return(strlen("$PGFLAG"))
real scalar g_ok() return(42)
end
"#;
        let b_glob = build_source_library_bytes("lglob", &[("g.mata", glob_src)], &cancel).unwrap();
        let lib_glob = LibraryFile::parse(&b_glob.bytes.unwrap()).unwrap();
        let names_glob: BTreeSet<&str> = lib_glob.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names_glob, BTreeSet::from(["g_ok"]));
        assert_eq!(b_glob.skipped_dynamic_blocks, 2);
        assert!(
            b_glob
                .dropped_definitions
                .contains(&"g_uses_local".to_string())
        );
        assert!(
            b_glob
                .dropped_definitions
                .contains(&"g_uses_direct".to_string())
        );

        // 4. `st_local` and `stata(...)` inside skipped dynamic Mata blocks
        //    invalidate affected locals so later definitions never bake in stale constants.
        let skipped_stlocal = br#"
local a 1
local b 1
local c 1
if (`dyn_cond' == 1) {
    mata: st_local("a", "17")
}
forvalues i = 1/2 {
    mata:
    st_local("b", "18")
    end
}
if (`dyn_cond' == 2) {
    mata {
        stata("local c 19")
    }
}
mata:
real scalar uses_a() return(`a')
real scalar uses_b() return(`b')
real scalar uses_c() return(`c')
real scalar untouched() return(7)
end
"#;
        let b_skip =
            build_source_library_bytes("lskip", &[("skip.mata", skipped_stlocal)], &cancel)
                .unwrap();
        let lib_skip = LibraryFile::parse(&b_skip.bytes.unwrap()).unwrap();
        let names_skip: BTreeSet<&str> = lib_skip.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names_skip, BTreeSet::from(["untouched"]));
        for d in ["uses_a", "uses_b", "uses_c"] {
            assert!(
                b_skip.dropped_definitions.contains(&d.to_string()),
                "expected {d} dropped, got {:?}",
                b_skip.dropped_definitions
            );
        }

        // 5. Exponential include fan-out (k^7) hits MAX_STATIC_FILE_VISITS immediately
        //    with ExpansionBudgetExceeded instead of hanging.
        let mut fanout_files: Vec<(String, String)> = Vec::new();
        for level in 0..8 {
            let mut body = String::new();
            if level < 7 {
                for _ in 0..8 {
                    body.push_str(&format!("include \"f{}.mata\"\n", level + 1));
                }
            } else {
                body.push_str("mata:\nreal scalar leaf() return(1)\nend\n");
            }
            fanout_files.push((format!("f{level}.mata"), body));
        }
        let fanout_refs: Vec<(&str, &[u8])> = fanout_files
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_bytes()))
            .collect();
        let fanout_err = build_source_library_bytes("lfan", &fanout_refs, &cancel)
            .expect_err("include fan-out must trip budget");
        assert!(matches!(
            fanout_err,
            SourceLibraryError::ExpansionBudgetExceeded(_)
        ));

        // 6. P2-1, P2-2, P2-4, P2-5, P2-6, P2-7:
        //    - inline `++i` / `j++` invalidates `i` and `j`;
        //    - backslash escape `\`x'` stays literal and deferred `local a "\`b'"` tracks later `b`;
        //    - `// ... src/*.mata` does NOT open a block comment;
        //    - `mata drop` / `mata clear` remove earlier definitions;
        //    - `mata mlib create ..., dir(.)` / `mata mlib index` produce zero bogus omissions;
        //    - `local x = 5.10`, `010`, `1e3`, `+5` canonicalize numerically.
        let p2_src = br#"
// see src/*.mata for details (must NOT open a block comment!)
local x 5
local b 3
local deferred "\`b'"
local b 4
local i 0
local j 10
local n1 = 5.10
local n2 = 010
local n3 = 1e3
local n4 = +5
mata:
real scalar will_be_dropped() return(1)
mata drop will_be_dropped()
string scalar lit_escaped() return("\`x'")
real scalar deferred_val() return(`deferred')
real scalar nums_canon() return(`n1' + `n2' + `n3' + `n4')
real scalar inc_use1() return(`++i' + `j++')
real scalar inc_use2() return(`i' + `j')
mata mlib create ldummy, dir(.) replace
mata mlib index
end
"#;
        let b_p2 = build_source_library_bytes("lp2", &[("p2.mata", p2_src)], &cancel).unwrap();
        let lib_p2 = LibraryFile::parse(&b_p2.bytes.unwrap()).unwrap();
        let names_p2: BTreeSet<&str> = lib_p2.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names_p2,
            BTreeSet::from(["deferred_val", "lit_escaped", "nums_canon"])
        );
        assert!(
            !b_p2.dropped_definitions.contains(&"dir".to_string())
                && !b_p2
                    .dropped_definitions
                    .contains(&"<unparsed definition>".to_string()),
            "bogus directive omission names: {:?}",
            b_p2.dropped_definitions
        );
        assert!(b_p2.dropped_definitions.contains(&"inc_use1".to_string()));
        assert!(b_p2.dropped_definitions.contains(&"inc_use2".to_string()));

        let lit_fn = lib_p2
            .members
            .iter()
            .find(|m| m.name == "lit_escaped")
            .unwrap();
        assert!(lit_fn.source.contains("\"`x'\""), "{}", lit_fn.source);
        let def_fn = lib_p2
            .members
            .iter()
            .find(|m| m.name == "deferred_val")
            .unwrap();
        assert!(def_fn.source.contains("return(4)"), "{}", def_fn.source);
        let num_fn = lib_p2
            .members
            .iter()
            .find(|m| m.name == "nums_canon")
            .unwrap();
        assert!(
            num_fn.source.contains("return(5.1 + 10 + 1000 + 5)"),
            "{}",
            num_fn.source
        );

        // 7. Compiling a Mata function/class body that calls `stata(...)` or `st_local(...)`
        //    must NOT poison compile-time Stata locals (those bodies do not execute when defining
        //    the function), whereas top-level Mata control blocks executing `st_local` DO poison.
        let body_vs_top_src = br#"
local Alias "real scalar"
local top_mut 1
mata:
void helper_calls_stata()
{
    stata("local Alias broken")
    st_local("Alias", "broken")
}
if (1) {
    st_local("top_mut", "99")
}
`Alias' survives_after_helper() return(42)
real scalar poisoned_by_top() return(`top_mut')
end
"#;
        let b_bt =
            build_source_library_bytes("lbt", &[("bt.mata", body_vs_top_src)], &cancel).unwrap();
        let lib_bt = LibraryFile::parse(&b_bt.bytes.unwrap()).unwrap();
        let names_bt: BTreeSet<&str> = lib_bt.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names_bt,
            BTreeSet::from(["helper_calls_stata", "survives_after_helper"])
        );
        assert!(
            b_bt.dropped_definitions
                .contains(&"poisoned_by_top".to_string())
        );
    }

    #[test]
    fn build_source_library_round4_glob_linear_star_comments_root_clear_do_version_and_bare_mata() {
        let cancel = crate::session::CancelToken::new();

        // 1. P1: adversarial `mata drop *a*a...*ab()` against a 300-char function name must finish
        //    in O(|pat|*|text|) time without exponential backtracking (both one-liner and block).
        let long_name = "a".repeat(300);
        let evil_pat = format!("{}b", "*a".repeat(16));
        let glob_src = format!(
            "mata:\nreal scalar {long_name}() return(1)\nmata drop {evil_pat}()\nend\nmata: mata drop {evil_pat}()\n"
        );
        let started = std::time::Instant::now();
        let b_glob =
            build_source_library_bytes("lglob", &[("glob.mata", glob_src.as_bytes())], &cancel)
                .unwrap();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "adversarial mata drop wildcard took {:?}",
            started.elapsed()
        );
        let lib_glob = LibraryFile::parse(&b_glob.bytes.unwrap()).unwrap();
        assert!(lib_glob.members.iter().any(|m| m.name == long_name));
        assert!(!crate::commands::glob_match(
            evil_pat.as_bytes(),
            long_name.as_bytes()
        ));
        assert!(crate::commands::glob_match(
            b"*a*a?a*",
            long_name.as_bytes()
        ));

        // 2. P2 #1: `*` comment lines still open `/* ... */` block comments and honour `///`
        //    continuations, while `// ... src/*.mata` remains inert.
        let star_src = br#"
// see src/*.mata (must not open block comment)
mata:
real scalar kept_after_slash() return(1)
end
* star opens block /*
mata:
real scalar hidden_by_block() return(99)
end
*/
* star continues ///
mata: real scalar hidden_by_cont() return(99)
mata:
real scalar kept_at_end() return(2)
end
"#;
        let b_star =
            build_source_library_bytes("lstar", &[("star.mata", star_src)], &cancel).unwrap();
        let lib_star = LibraryFile::parse(&b_star.bytes.unwrap()).unwrap();
        let names_star: BTreeSet<&str> = lib_star.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names_star,
            BTreeSet::from(["kept_after_slash", "kept_at_end"])
        );

        // 3. `mata clear` is scoped to the current root file and does not wipe earlier
        //    independent root `.mata` files.
        let root_a = br#"
mata clear
mata:
real scalar from_a() return(10)
end
"#;
        let root_b = br#"
mata clear
mata:
real scalar from_b() return(20)
end
"#;
        let b_roots = build_source_library_bytes(
            "lroots",
            &[("a.mata", root_a), ("b.mata", root_b)],
            &cancel,
        )
        .unwrap();
        let lib_roots = LibraryFile::parse(&b_roots.bytes.unwrap()).unwrap();
        let names_roots: BTreeSet<&str> =
            lib_roots.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names_roots, BTreeSet::from(["from_a", "from_b"]));

        // 4. `do child` inherits caller's `version`.
        let caller_ver = br#"
version 11
do "child_ver.mata"
"#;
        let child_ver = br#"
if (c(version) <= 11) {
    mata:
    real scalar ver_seen() return(11)
    end
}
else {
    mata:
    real scalar ver_seen() return(19)
    end
}
"#;
        let b_ver = build_source_library_bytes(
            "lver",
            &[
                ("caller_ver.mata", caller_ver),
                ("child_ver.mata", child_ver),
            ],
            &cancel,
        )
        .unwrap();
        let lib_ver = LibraryFile::parse(&b_ver.bytes.unwrap()).unwrap();
        let fn_ver = lib_ver
            .members
            .iter()
            .find(|m| m.name == "ver_seen")
            .unwrap();
        assert!(fn_ver.source.contains("return(11)"), "{}", fn_ver.source);

        // 5. Bare `.mata` files containing Mata `do { ... }`, `run = 1`, or `exit(rc)`
        //    are not misclassified as Stata wrappers.
        let bare_src = br#"
real scalar bare_uses_do_run_exit(real scalar x)
{
    real scalar run
    run = 1
    do {
        run = run + 1
    } while (run < 2)
    if (x < 0) exit (1)
    return(run)
}
"#;
        let b_bare =
            build_source_library_bytes("lbare", &[("bare.mata", bare_src)], &cancel).unwrap();
        let lib_bare = LibraryFile::parse(&b_bare.bytes.unwrap()).unwrap();
        assert!(
            lib_bare
                .members
                .iter()
                .any(|m| m.name == "bare_uses_do_run_exit")
        );
    }

    #[test]
    fn build_source_library_expands_s_level_and_poisons_when_mutated() {
        let cancel = crate::session::CancelToken::new();

        // 1. Default clean session expands `$S_level` and `${S_level}` to `"95"`, leaves `\$S_level`
        //    literal, and keeps `$S_level2` and arbitrary `$OTHER` globals poisoned.
        let clean_src = br#"
mata:
string scalar s_unbraced() return("Level(integer $S_level)")
string scalar s_braced() return("Level(integer ${S_level})")
string scalar s_escaped() return("Level(integer \$S_level)")
string scalar s_prefix_collision() return("Level(integer $S_level2)")
string scalar s_other_global() return("Flag($OTHER_FLAG)")
end
"#;
        let built =
            build_source_library_bytes("lslev", &[("slev.mata", clean_src)], &cancel).unwrap();
        let lib = LibraryFile::parse(&built.bytes.unwrap()).unwrap();
        assert_eq!(
            lib.generator_version,
            Some(SOURCE_LIBRARY_GENERATOR_VERSION)
        );
        let by_name: BTreeMap<&str, &str> = lib
            .members
            .iter()
            .map(|m| (m.name.as_str(), m.source.as_str()))
            .collect();
        assert!(
            by_name["s_unbraced"].contains("\"Level(integer 95)\""),
            "{}",
            by_name["s_unbraced"]
        );
        assert!(
            by_name["s_braced"].contains("\"Level(integer 95)\""),
            "{}",
            by_name["s_braced"]
        );
        assert!(
            by_name["s_escaped"].contains("\"Level(integer $S_level)\""),
            "{}",
            by_name["s_escaped"]
        );
        assert!(!by_name.contains_key("s_prefix_collision"));
        assert!(!by_name.contains_key("s_other_global"));
        assert!(
            built
                .dropped_definitions
                .contains(&"s_prefix_collision".to_string())
        );
        assert!(
            built
                .dropped_definitions
                .contains(&"s_other_global".to_string())
        );

        // 2. Any prior mutation of `$S_level` (`global S_level`, `set level`, `macro drop`,
        //    `version N: set level`, one-line `if 1 set level`, external commands with options,
        //    `_stata(...)`, multi-line `st_global(...)`, or missing/unresolved/dynamic `do`) marks
        //    `$S_level` dynamic so stale `"95"` is never baked in.
        for (label, preamble) in [
            ("global", "global S_level 90\n"),
            ("glo_abbrev", "glo S_level 90\n"),
            ("set_level", "set level 90\n"),
            ("set_lev", "set lev 90\n"),
            ("se_level", "se level 90\n"),
            ("macro_drop", "macro drop _all\n"),
            ("ma_drop", "ma drop S_level\n"),
            ("version_prefix_set", "version 15: set level 90\n"),
            ("qui_version_prefix_set", "qui version 15: set level 90\n"),
            ("if_one_line_set", "if 1 set level 90\n"),
            ("if_one_line_external", "if 1 mysetlevel, opt(90)\n"),
            ("external_with_opt_parens", "mysetlevel, opt(90)\n"),
            ("st_global", "mata:\nst_global(\"S_level\", \"90\")\nend\n"),
            (
                "multiline_st_global",
                "mata:\nst_global(\n    \"S_level\",\n    \"90\"\n)\nend\n",
            ),
            (
                "underscore_stata",
                "mata:\n(void) _stata(\"set level 90\")\nend\n",
            ),
            ("missing_do_child", "do \"not_in_pkg.mata\"\n"),
            ("unresolved_do_macro", "do \"`0'\"\n"),
            ("dynamic_if_do", "if c(MP) {\n    do \"child.mata\"\n}\n"),
        ] {
            let src = format!(
                "{preamble}mata:\nstring scalar after_mut() return(\"$S_level\")\nreal scalar pure_fn() return(1)\nend\n"
            );
            let b = build_source_library_bytes("lmut", &[("mut.mata", src.as_bytes())], &cancel)
                .unwrap();
            let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
            let names: BTreeSet<&str> = parsed.members.iter().map(|m| m.name.as_str()).collect();
            assert_eq!(names, BTreeSet::from(["pure_fn"]), "case {label}");
            assert!(
                b.dropped_definitions.contains(&"after_mut".to_string()),
                "case {label}: {:?}",
                b.dropped_definitions
            );
        }

        // 3. `do`/`run` propagates `$S_level` mutation in BOTH directions (parent -> child and
        //    child -> parent), including when the target filename comes from a known local macro.
        let parent_sets_before_do = br#"
set level 90
do "child.mata"
"#;
        let child_uses_s_level = br#"
mata:
string scalar child_slev() return("L$S_level")
real scalar child_pure() return(2)
end
"#;
        let b = build_source_library_bytes(
            "ldoin",
            &[
                ("parent.mata", parent_sets_before_do),
                ("child.mata", child_uses_s_level),
            ],
            &cancel,
        )
        .unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        let names: BTreeSet<&str> = parsed.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["child_pure"]), "parent->child do");
        assert!(b.dropped_definitions.contains(&"child_slev".to_string()));

        let parent_uses_after_do = br#"
do "child.mata"
mata:
string scalar parent_slev() return("L$S_level")
real scalar parent_pure() return(3)
end
"#;
        let child_sets_level = br#"
set level 90
"#;
        let b = build_source_library_bytes(
            "ldoout",
            &[
                ("parent.mata", parent_uses_after_do),
                ("child.mata", child_sets_level),
            ],
            &cancel,
        )
        .unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        let names: BTreeSet<&str> = parsed.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, BTreeSet::from(["parent_pure"]), "child->parent do");
        assert!(b.dropped_definitions.contains(&"parent_slev".to_string()));

        // Child `.mata` invoking an external command with option parens also propagates `$S_level`.
        let child_external_cmd = br#"
mysetlevel, opt(90)
"#;
        let b = build_source_library_bytes(
            "ldoext",
            &[
                ("parent.mata", parent_uses_after_do),
                ("child.mata", child_external_cmd),
            ],
            &cancel,
        )
        .unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        let names: BTreeSet<&str> = parsed.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from(["parent_pure"]),
            "child external cmd -> parent do"
        );
        assert!(b.dropped_definitions.contains(&"parent_slev".to_string()));

        // Local-expanded `do "`f'"` (both child->parent and parent->child even when child sorts
        // alphabetically before parent).
        let parent_local_do_out = br#"
local f "a_child.mata"
do "`f'"
mata:
string scalar p_after_local_do() return("L$S_level")
real scalar p_pure_local_do() return(4)
end
"#;
        let b = build_source_library_bytes(
            "ldoloc1",
            &[
                ("a_child.mata", child_sets_level),
                ("z_parent.mata", parent_local_do_out),
            ],
            &cancel,
        )
        .unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        let names: BTreeSet<&str> = parsed.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from(["p_pure_local_do"]),
            "child->parent local do"
        );
        assert!(
            b.dropped_definitions
                .contains(&"p_after_local_do".to_string())
        );

        let parent_local_do_in = br#"
set level 90
local f "a_child.mata"
do "`f'"
"#;
        let b = build_source_library_bytes(
            "ldoloc2",
            &[
                ("a_child.mata", child_uses_s_level),
                ("z_parent.mata", parent_local_do_in),
            ],
            &cancel,
        )
        .unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        let names: BTreeSet<&str> = parsed.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from(["child_pure"]),
            "parent->child local do"
        );
        assert!(b.dropped_definitions.contains(&"child_slev".to_string()));

        // 4. Bare `.mata` files with `(` in headers still expand `$S_level` cleanly, and inactive
        //    `if 0 set level 90` does not falsely poison `$S_level`.
        let bare_src = br#"
string scalar bare_slev(real scalar x)
{
    return(strofreal(x) + ":$S_level")
}
"#;
        let b = build_source_library_bytes("lbare", &[("bare.mata", bare_src)], &cancel).unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        assert_eq!(parsed.members.len(), 1);
        assert!(parsed.members[0].source.contains("\":95\""));

        let inactive_if_src = br#"
if 0 set level 90
mata:
string scalar keep_slev() return("L$S_level")
end
"#;
        let b = build_source_library_bytes("linact", &[("inact.mata", inactive_if_src)], &cancel)
            .unwrap();
        let parsed = LibraryFile::parse(&b.bytes.unwrap()).unwrap();
        assert_eq!(parsed.members.len(), 1);
        assert!(parsed.members[0].source.contains("\"L95\""));
    }

    #[test]
    fn stale_rustata_mlib_recovers_missing_members_read_only_and_autoloads_funcaddr() {
        let root = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(plus.join("l")).unwrap();
        std::fs::create_dir_all(plus.join("p")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        // Companion pure-source `.mata` defining a helper plus an entrypoint using `$S_level`
        // and a function pointer `&_pkg_helper()`.
        let mata_src = br#"
mata:
real scalar _pkg_helper(real scalar x) return(x * 3)
real scalar pkg_entry(real scalar x) {
    pointer(real scalar function) scalar pfn
    string scalar opt
    opt = "Level(integer $S_level)"
    pfn = &_pkg_helper()
    return((*pfn)(x) + strlen(opt))
}
end
"#;
        std::fs::write(plus.join("p").join("pkgdemo.mata"), mata_src).unwrap();

        // Write a stale v2 `.rustata-mlib` containing ONLY `_pkg_helper` (missing `pkg_entry`).
        let stale_lib = LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(2),
            kind: "mlib".to_string(),
            name: "lpkgdemo".to_string(),
            support: BTreeMap::new(),
            members: vec![LibraryMember {
                name: "_pkg_helper".to_string(),
                kind: MemberKind::Function,
                support: Vec::new(),
                source: "real scalar _pkg_helper(real scalar x) return(x * 3)".to_string(),
            }],
        };
        let stale_path = plus
            .join("l")
            .join(format!("lpkgdemo.{SOURCE_LIBRARY_EXT}"));
        let stale_bytes = stale_lib.to_compact_bytes();
        std::fs::write(&stale_path, &stale_bytes).unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus.clone()),
            oldplace: None,
        });

        // Calling `pkg_entry(7)` must lazily recover `pkg_entry` from `p/pkgdemo.mata`,
        // autoload `&_pkg_helper()` from the library, and leave `lpkgdemo.rustata-mlib` untouched.
        session
            .eval("mata: st_numscalar(\"ans\", pkg_entry(7))")
            .unwrap();
        // 7 * 3 + strlen("Level(integer 95)") = 21 + 17 = 38.
        assert_eq!(scalar(&session, "ans"), Some(38.0));
        assert_eq!(
            std::fs::read(&stale_path).unwrap(),
            stale_bytes,
            "stale .rustata-mlib must remain strictly read-only"
        );
    }

    /// A compiled library counts as the sources beside it: functions, structures and classes that
    /// ado code uses before any function of the library.
    #[test]
    fn sources_stand_in_for_a_compiled_library() {
        let root = tempfile::tempdir().unwrap();
        let (plus, work) = (root.path().join("plus"), root.path().join("work"));
        std::fs::create_dir_all(&work).unwrap();
        let write = |file: &str, text: &str| {
            let path = plus.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        let compiled = "\0\0compiled only_compiled half_known";
        for library in ["lpairs", "lhalves", "lother", "lnosource"] {
            write(&format!("l/{library}.mlib"), compiled);
        }
        write(
            "p/pairs.mata",
            "* class pairs_sum is a function\nmata:\nstruct pair {\n    real scalar a, b\n}\n\
             class Pair {\n    public real scalar a\n    real scalar twice()\n}\n\
             real scalar Pair::twice() return(2 * a)\n\
             real scalar pairs_sum(struct pair scalar p) return(p.a + p.b)\n\
             real scalar pairs_make() {\n    struct pair scalar p\n    p.a = 1\n    p.b = 2\n    \
             return(pairs_sum(p))\n}\nend\n",
        );
        write(
            "h/halves_source.hlp",
            "mata:\nreal scalar halve(real scalar x) return(x / 2)\nend\n",
        );
        // The source-backed library beside a compiled one counts, not the source.
        write(
            "o/other.mata",
            "mata:\nreal scalar other() return(1)\nend\n",
        );
        let backed = LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(SOURCE_LIBRARY_GENERATOR_VERSION),
            kind: "mlib".to_string(),
            name: "lother".to_string(),
            support: BTreeMap::new(),
            members: vec![LibraryMember {
                name: "other".to_string(),
                kind: MemberKind::Function,
                support: Vec::new(),
                source: "real scalar other() return(2)".to_string(),
            }],
        };
        let file = plus.join("l").join(format!("lother.{SOURCE_LIBRARY_EXT}"));
        std::fs::write(file, backed.to_compact_bytes()).unwrap();
        write(
            "u/usepair.ado",
            "program usepair\n    version 14\n    mata: use_pair()\nend\nmata:\nvoid use_pair() {\n    \
             class Pair scalar p\n    p.a = 21\n    st_numscalar(\"twice\", p.twice())\n}\nend\n",
        );
        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus.clone()),
            oldplace: None,
        });
        session.eval("usepair").unwrap();
        session
            .eval("mata: st_numscalar(\"n\", pairs_make() + 10 * halve(4) + 100 * other())")
            .unwrap();
        assert_eq!(scalar(&session, "twice"), Some(42.0));
        assert_eq!(scalar(&session, "n"), Some(223.0));
        assert_eq!(
            session.eval("mata: only_compiled()").unwrap_err().rc(),
            3499
        );
        assert_eq!(
            std::fs::read_to_string(plus.join("l/lpairs.mlib")).unwrap(),
            compiled
        );
    }

    /// The first folder wins, whatever kind its library is, and a compiled library without
    /// sources hides the sources of an older copy.
    #[test]
    fn compiled_libraries_follow_the_order_of_the_ado_path() {
        let root = tempfile::tempdir().unwrap();
        let (own, plus) = (root.path().join("own"), root.path().join("plus"));
        let write = |path: PathBuf, text: &str| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        for library in [
            "own/l/lprio",
            "own/l/lbinary",
            "own/l/ldoc",
            "plus/l/lbinary",
        ] {
            write(root.path().join(format!("{library}.mlib")), "\0\0");
        }
        write(
            own.join("p/prio.mata"),
            "mata:\nreal scalar prio() return(100)\nreal scalar other() return(1)\n\
             class Base { // with a comment\n    real scalar get()\n}\n\
             real scalar Base::get() return(5)\nend\n",
        );
        write(
            plus.join("b/binary.mata"),
            "mata:\nreal scalar binary() return(2)\nend\n",
        );
        write(
            own.join("d/doc_source.sthlp"),
            "{p}The\nclass documented\nis only described.\n{asis}\nmata:\n\
             real scalar doc() return(3)\nend\n",
        );
        let backed = |library: &str, names: [&str; 2]| LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(SOURCE_LIBRARY_GENERATOR_VERSION),
            kind: "mlib".to_string(),
            name: library.to_string(),
            support: BTreeMap::new(),
            members: names
                .map(|name| LibraryMember {
                    name: name.to_string(),
                    kind: MemberKind::Function,
                    support: Vec::new(),
                    source: format!("real scalar {name}() return(7)"),
                })
                .to_vec(),
        };
        for (library, names) in [
            ("lprio", ["prio", "older"]),
            ("lzlast", ["prio", "documented"]),
        ] {
            let file = plus.join(format!("l/{library}.{SOURCE_LIBRARY_EXT}"));
            std::fs::write(file, backed(library, names).to_compact_bytes()).unwrap();
        }
        let mut session = StataSession::new(root.path());
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: Some(own),
            plus: Some(plus),
            oldplace: None,
        });
        let sum = "other() + 10 * doc() + prio() + 1000 * documented()";
        let code = format!(
            "mata:\nclass Sub extends Base {{\n}}\ns = Sub()\nst_numscalar(\"n\", {sum})\n\
             st_numscalar(\"sub\", s.get())\nend"
        );
        session.eval(&code).unwrap();
        assert_eq!(scalar(&session, "n"), Some(7131.0));
        assert_eq!(scalar(&session, "sub"), Some(5.0));
        for hidden in ["binary", "older"] {
            let error = session.eval(&format!("mata: {hidden}()")).unwrap_err();
            assert_eq!(error.rc(), 3499);
        }
    }

    #[cfg(unix)]
    #[test]
    fn stale_rustata_mlib_recovery_refuses_symlinked_companion_mata() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(plus.join("l")).unwrap();
        std::fs::create_dir_all(plus.join("s")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        let external_mata = outside.path().join("sympkg.mata");
        std::fs::write(
            &external_mata,
            b"mata:\nreal scalar sympkg_secret() return(77)\nend\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(&external_mata, plus.join("s").join("sympkg.mata")).unwrap();

        let stale_lib = LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(2),
            kind: "mlib".to_string(),
            name: "lsympkg".to_string(),
            support: BTreeMap::new(),
            members: Vec::new(),
        };
        std::fs::write(
            plus.join("l").join(format!("lsympkg.{SOURCE_LIBRARY_EXT}")),
            stale_lib.to_compact_bytes(),
        )
        .unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus),
            oldplace: None,
        });
        let err = session
            .eval("mata: x = sympkg_secret()")
            .expect_err("symlinked companion .mata must be refused");
        assert_eq!(err.rc(), 3499, "{err}");
    }

    #[test]
    fn ado_top_level_include_adopath_findfile_multiline_mata_and_quiet_load() {
        let root = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(plus.join("d")).unwrap();
        std::fs::create_dir_all(plus.join("n")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        // Nested `, adopath` include chain: `demo_ado.ado` -> `demo_inc.mata` -> `nested_inc.mata`
        // with Unicode Mata identifiers, untyped class members, quiet load, and trailing notes
        // after top-level `exit`.
        std::fs::write(
            plus.join("n").join("nested_inc.mata"),
            r#"
display "SHOULD_BE_QUIET_NESTED"
mata:
real scalar _nested_helper(real scalar α) return(α * 3)
end
"#,
        )
        .unwrap();
        std::fs::write(
            plus.join("d").join("demo_inc.mata"),
            r#"
display "SHOULD_BE_QUIET_INC"
include "nested_inc.mata", ado
mata:
mata set matastrict on
class DemoFe {
    real scalar scale
    untyped_tag
    void new()
    real scalar compute(real scalar β)
}
void DemoFe::new() {
    scale = 2
    untyped_tag = "ok"
}
real scalar DemoFe::compute(real scalar β) {
    real scalar ρ_bar
    ρ_bar = _nested_helper(β) * scale
    return(ρ_bar)
}
end
"#,
        )
        .unwrap();
        std::fs::write(
            plus.join("d").join("demo_ado.ado"),
            r#"
program define demo_ado
    mata: _obj = DemoFe()
    mata: st_numscalar("ans_ado", _obj.compute(5))
    mata: st_numscalar("ans_tag", _obj.untyped_tag == "ok")
end
cap findfile "demo_inc.mata"
if (_rc) {
    di as error `"missing {stata `"net install demo"':demo}"'
    exit 9
}
include "demo_inc.mata", adopath

exit

/* Trailing notes after top-level exit must never be parsed as code */
mata: this is intentionally broken syntax
"#,
        )
        .unwrap();

        // Multi-line top-level `mata void fn(...) /// ... \n { ... }` (xtscc.ado idiom).
        std::fs::write(
            plus.join("d").join("demo_multi.ado"),
            r#"
program define demo_multi
    mata: st_numscalar("ans_multi", demo_ml_fn(4, 7))
end
local RS real scalar
mata `RS' demo_ml_fn(real scalar a, ///
                     real scalar b)
{
    return(a * 10 + b)
}
"#,
        )
        .unwrap();

        // `findfile` + `include "`r(fn)'"` idiom (ppmlhdfe/fcollapse).
        std::fs::write(
            plus.join("d").join("demo_ff_inc.mata"),
            "mata:\nreal scalar demo_ff_fn(real scalar x) return(x + 11)\nend\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("d").join("demo_ff.ado"),
            r#"
program define demo_ff
    mata: st_numscalar("ans_ff", demo_ff_fn(9))
end
findfile "demo_ff_inc.mata"
include "`r(fn)'"
exit
"#,
        )
        .unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus.clone()),
            oldplace: None,
        });

        let out = session.eval("demo_ado").unwrap();
        assert_eq!(scalar(&session, "ans_ado"), Some(30.0));
        assert_eq!(scalar(&session, "ans_tag"), Some(1.0));
        assert!(
            !out.output.contains("SHOULD_BE_QUIET"),
            "top-level ado load must be quiet, got: {:?}",
            out.output
        );
        // Classes and functions defined via top-level ado include are `.ado`-private.
        let err_cls = session
            .eval("mata: _x = DemoFe()")
            .expect_err("ado-private class must not leak globally");
        assert_eq!(err_cls.rc(), 3499, "{err_cls}");
        let err_fn = session
            .eval("mata: _x = _nested_helper(1)")
            .expect_err("ado-private nested fn must not leak globally");
        assert_eq!(err_fn.rc(), 3499, "{err_fn}");

        // Multi-line `mata <header> { ... }` and `findfile` + `include "`r(fn)'"`.
        let out_m = session.eval("demo_multi").unwrap();
        assert_eq!(scalar(&session, "ans_multi"), Some(47.0));
        assert!(out_m.output.trim().is_empty(), "{:?}", out_m.output);
        let out_ff = session.eval("demo_ff").unwrap();
        assert_eq!(scalar(&session, "ans_ff"), Some(20.0));
        assert!(out_ff.output.trim().is_empty(), "{:?}", out_ff.output);

        // `cwd` beats `adopath` when `include "foo.mata", adopath` exists in `cwd`.
        std::fs::write(
            plus.join("d").join("demo_prec.mata"),
            "mata:\nreal scalar prec_val() return(1)\nend\n",
        )
        .unwrap();
        std::fs::write(
            work.join("demo_prec.mata"),
            "mata:\nreal scalar prec_val() return(2)\nend\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("d").join("demo_prec.ado"),
            "program define demo_prec\n    mata: st_numscalar(\"ans_prec\", prec_val())\nend\ninclude \"demo_prec.mata\", adopath\n",
        )
        .unwrap();
        session.eval("demo_prec").unwrap();
        assert_eq!(scalar(&session, "ans_prec"), Some(2.0));

        // Invalid `, ADOPATH` / `, bogus` options fail with r(198) and atomically unwind.
        std::fs::write(
            plus.join("d").join("demo_badopt.ado"),
            "program define demo_badopt\nend\ninclude \"demo_prec.mata\", ADOPATH\n",
        )
        .unwrap();
        let err_opt = session
            .eval("demo_badopt")
            .expect_err("uppercase ADOPATH must fail r(198)");
        assert_eq!(err_opt.rc(), 198, "{err_opt}");
    }

    /// Black-box Stata 19.5: a file that is loaded for a command reads dates by its own version,
    /// also when Rustata has a command of that name with a rule of its own. The first call is the
    /// one that loads it.
    #[test]
    fn ado_file_reads_dates_by_its_own_version() {
        let file = "version 9
mata: real scalar in_file() return(date(\"3/2/1999\", \"mdy\"))
program define binscatter
    version 9
    scalar inside = date(\"3/2/1999\", \"mdy\")
    mata: st_numscalar(\"compiled\", in_file())
end
";
        for version in ["9", "19"] {
            let work = tempfile::tempdir().unwrap();
            std::fs::write(work.path().join("binscatter.ado"), file).unwrap();
            let mut session = StataSession::new(work.path());
            for _ in 0..2 {
                let call = format!("version {version}: binscatter");
                session.eval(&call).unwrap();
                let check = "assert inside == 14305 & compiled == 14305";
                session.eval(check).expect(&call);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn ado_top_level_include_adopath_refuses_symlink_escape() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(plus.join("s")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        let secret = outside.path().join("sym_inc.mata");
        std::fs::write(&secret, b"mata:\nreal scalar sym_val() return(1)\nend\n").unwrap();
        std::os::unix::fs::symlink(&secret, plus.join("s").join("sym_inc.mata")).unwrap();
        std::fs::write(
            plus.join("s").join("sym_cmd.ado"),
            "program define sym_cmd\n    mata: st_numscalar(\"v\", sym_val())\nend\ninclude \"sym_inc.mata\", adopath\n",
        )
        .unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus),
            oldplace: None,
        });
        let err = session
            .eval("sym_cmd")
            .expect_err("symlinked adopath include must be refused");
        assert_eq!(err.rc(), 601, "{err}");
    }

    #[test]
    fn ado_loader_r2_dynamic_includes_retry_letter_dirs_and_virtual_fs() {
        let root = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(plus.join("r")).unwrap();
        std::fs::create_dir_all(plus.join("X")).unwrap();
        std::fs::create_dir_all(plus.join("1")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        // 1. Dynamic `global` / `if 1 { local }` include targets + `./X_up.mata, adopath` + `1num.mata, adopath`
        std::fs::write(
            work.join("dyn_g.doh"),
            "mata:\nreal scalar f_dyng() return(10)\nend\n",
        )
        .unwrap();
        std::fs::write(
            work.join("dyn_l.doh"),
            "mata:\nreal scalar f_dynl() return(20)\nend\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("X").join("X_case.mata"),
            "mata:\nreal scalar f_xcase() return(30)\nend\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("1").join("1digit.mata"),
            "mata:\nreal scalar f_1digit() return(40)\nend\n",
        )
        .unwrap();
        std::fs::create_dir_all(work.join("sub")).unwrap();
        std::fs::write(
            work.join("sub").join("inc9.mata"),
            "mata:\nreal scalar f_sub9() return(5)\nend\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("r").join("r2_dyn.ado"),
            r#"program define r2_dyn
    mata: st_numscalar("v_dyn", f_dyng() + f_dynl() + f_xcase() + f_1digit() + f_sub9())
end
global R2_G dyn_g
if 1 {
    local r2_l "dyn_l.doh"
    include "./X_case.mata", adopath
}
include $R2_G.doh
include "`r2_l'"
include sub//inc9.mata
if 1 include "1digit.mata", adopath
"#,
        )
        .unwrap();

        // 2. Failed load with included helper program, fixed, and retried cleanly (no stale r(110)).
        let retry_inc = work.join("retry_inc.doh");
        std::fs::write(
            &retry_inc,
            "program define retry_h\n    scalar v_retry = 55\nend\nmata: missing_retry_fn()\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("r").join("r2_retry.ado"),
            "program define r2_retry\n    retry_h\nend\ninclude \"retry_inc.doh\"\n",
        )
        .unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus),
            oldplace: None,
        });
        session.eval("r2_dyn").unwrap();
        assert_eq!(scalar(&session, "v_dyn"), Some(105.0));

        let err = session
            .eval("r2_retry")
            .expect_err("first load must fail r(3499)");
        assert_eq!(err.rc(), 3499, "{err}");
        // Fix the included file and re-invoke: private helper must not linger in global scope.
        std::fs::write(
            &retry_inc,
            "program define retry_h\n    scalar v_retry = 55\nend\n",
        )
        .unwrap();
        session.eval("r2_retry").unwrap();
        assert_eq!(scalar(&session, "v_retry"), Some(55.0));
        assert!(session.program("retry_h").is_none());

        // 3. In-memory virtual FS `include ..., adopath` works cleanly.
        let mut mem_session =
            StataSession::with_memory_fs("mem-ado", crate::session::MemoryFs::new());
        let mem_root = mem_session.working_directory().to_path_buf();
        mem_session
            .fs_write_bytes(
                &mem_root.join("vplus/v/v_inc.mata"),
                b"mata:\nreal scalar f_vmem() return(88)\nend\n",
                true,
                true,
            )
            .unwrap();
        mem_session
            .fs_write_bytes(
                &mem_root.join("vplus/v/v_cmd.ado"),
                b"program define v_cmd\n    mata: st_numscalar(\"v_mem\", f_vmem())\nend\ninclude \"v_inc.mata\", adopath\n",
                true,
                true,
            )
            .unwrap();
        mem_session.eval("adopath ++ \"vplus\"\nv_cmd").unwrap();
        assert_eq!(scalar(&mem_session, "v_mem"), Some(88.0));
    }

    #[test]
    fn ado_loader_r3_findfile_mlib_fallback_and_discard_protection() {
        let root = tempfile::tempdir().unwrap();
        let plus = root.path().join("plus");
        let work = root.path().join("work");
        std::fs::create_dir_all(plus.join("l")).unwrap();
        std::fs::create_dir_all(plus.join("r")).unwrap();
        std::fs::create_dir_all(plus.join("o")).unwrap();
        std::fs::create_dir_all(&work).unwrap();

        // Install a pure-source `.rustata-mlib` library (no `.mlib` file on disk).
        let lib = LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(SOURCE_LIBRARY_GENERATOR_VERSION),
            kind: "mlib".to_string(),
            name: "lr3demo".to_string(),
            support: BTreeMap::new(),
            members: vec![LibraryMember {
                name: "r3_lib_fn".to_string(),
                kind: MemberKind::Function,
                support: Vec::new(),
                source: "real scalar r3_lib_fn() return(99)".to_string(),
            }],
        };
        let lib_path = plus.join("l").join(format!("lr3demo.{SOURCE_LIBRARY_EXT}"));
        std::fs::write(&lib_path, lib.to_compact_bytes()).unwrap();

        // 1. Top-level `capture findfile lr3demo.mlib` (and inside `if 1 { ... }` and via macro)
        //    succeeds by falling back to `lr3demo.rustata-mlib`, while missing `lr3absent.mlib`
        //    still returns r(601).
        std::fs::write(
            plus.join("r").join("r3_find.ado"),
            r#"program define r3_find
    mata: st_numscalar("v_r3_lib", r3_lib_fn())
    mata: st_numscalar("v_r3_chk", r3_check())
end
capture findfile lr3demo.mlib
if _rc {
    exit 499
}
local found1 "`r(fn)'"
local mname lr3demo.mlib
if 1 {
    findfile "`mname'"
    local found2 "`r(fn)'"
}
capture findfile lr3absent.mlib
local miss_rc = _rc
mata:
real scalar r3_check() return(`miss_rc' == 601 & strlen("`found1'") > 0 & "`found1'" == "`found2'")
end
"#,
        )
        .unwrap();

        // 2. Top-level `discard` inside `.ado` protects the loading `.ado` while discarding
        //    unrelated previously autoloaded `.ado`s.
        std::fs::write(
            plus.join("o").join("other_r3.ado"),
            "program define other_r3\n    scalar v_other = 1\nend\n",
        )
        .unwrap();
        std::fs::write(
            plus.join("r").join("r3_disc.ado"),
            "discard\nprogram define r3_disc\n    mata: st_numscalar(\"v_disc\", r3_disc_fn())\nend\nmata:\nreal scalar r3_disc_fn() return(77)\nend\n",
        )
        .unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus.clone()),
            oldplace: None,
        });
        session.eval("r3_find").unwrap();
        assert_eq!(scalar(&session, "v_r3_lib"), Some(99.0));
        assert_eq!(scalar(&session, "v_r3_chk"), Some(1.0));

        session.eval("other_r3").unwrap();
        assert!(session.program("other_r3").is_some());
        session.eval("r3_disc").unwrap();
        assert_eq!(scalar(&session, "v_disc"), Some(77.0));
        assert!(session.program("r3_disc").is_some());
        assert!(
            session.program("other_r3").is_none(),
            "top-level discard should still clear other autoloaded .ados"
        );

        // 3. Symlinked `.rustata-mlib` fallback must still be refused cleanly (r(601)).
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            let secret = outside.path().join("lr3sym.rustata-mlib");
            std::fs::write(&secret, b"{}\n").unwrap();
            std::os::unix::fs::symlink(&secret, plus.join("l").join("lr3sym.rustata-mlib"))
                .unwrap();
            std::fs::write(
                plus.join("r").join("r3_symfind.ado"),
                "program define r3_symfind\nend\nfindfile lr3sym.mlib\n",
            )
            .unwrap();
            let err = session
                .eval("r3_symfind")
                .expect_err("symlinked .rustata-mlib fallback must be refused");
            assert_eq!(err.rc(), 601, "{err}");
        }
    }

    #[test]
    fn wave2e_m12_end_semi_nextline_brace_static_foreach_and_stale_class_refresh() {
        // 1. `is_block_end` accepts `end;` / `end ;` / `end; // c` / `end /* c */ ;` and rejects
        //    non-terminator tokens (`endx`, `end_v`, `end.x`, `END`).
        assert!(is_block_end("end;"));
        assert!(is_block_end("  end ;  "));
        assert!(is_block_end("end; // trailing comment"));
        assert!(is_block_end("end /* c */ ;"));
        assert!(is_block_end("/* c */ end;"));
        assert!(!is_block_end("endx"));
        assert!(!is_block_end("end_v"));
        assert!(!is_block_end("end.x"));
        assert!(!is_block_end("END"));

        let root = tempfile::tempdir().unwrap();
        let work = root.path().join("work");
        let plus = root.path().join("plus");
        let hi_plus = root.path().join("hi_plus");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(plus.join("l")).unwrap();
        std::fs::create_dir_all(plus.join("m")).unwrap();
        std::fs::create_dir_all(hi_plus.join("l")).unwrap();

        // 2. End-to-end `mata: ... end;` execution in a normal `#delimit cr` do-script.
        let mut session = StataSession::new(&work);
        session
            .eval("mata:\nx_es = 1234\nend;\nmata: st_numscalar(\"v_es\", x_es)")
            .unwrap();
        assert_eq!(scalar(&session, "v_es"), Some(1234.0));

        // 3. Static source-library synthesis: `mata <header> { ... }`, next-line
        //    `mata <header>\n{ ... }` (multi-line, single-line, `///`-continued), and bounded
        //    static `foreach` (`in`, `of local` / `of loc`, empty clearing, `continue`,
        //    `continue, break`, `exit`, nested depth, and >128 / depth>4 / dynamic fallback).
        let src = br#"{smcl}
{* comment line}
mata class M12Demo
{
    real scalar alpha()
    real scalar beta()
    real scalar gamma()
    real scalar skip_me()
    real scalar from_loc_p()
    real scalar from_loc_q()
    real scalar post_clear()
}
local pre = "stale"
foreach pre in {
    mata real scalar should_not_exist() return(1)
}
local items "p q"
foreach nm in alpha beta ///
    gamma {
    mata real scalar M12Demo::`nm'()
    {
        return(10)
    }
}
foreach nm of loc items {
    mata real scalar M12Demo::from_loc_`nm'() { return(20); }
}
foreach x in a b c {
    if "`x'" == "a" continue
    if "`x'" == "c" continue, break
    mata real scalar M12Demo::skip_me()
    {
        return(30)
    }
}
// After `foreach`, both `pre` and `nm` are cleared to "".
mata real scalar M12Demo::post_clear()
{
    return(strlen("`pre'") + strlen("`nm'") + strlen("`x'"))
}
mata:
real scalar m12_helper(class M12Demo scalar d) {
    return(d.alpha() + d.beta() + d.gamma() + d.from_loc_p() + d.from_loc_q() + d.skip_me() + d.post_clear())
}
end;
"#;
        let cancel = crate::session::CancelToken::new();
        let built = build_source_library_bytes(
            "lm12demo",
            &[("m12demo_source.sthlp", src.as_slice())],
            &cancel,
        )
        .unwrap();
        let lib_bytes = built.bytes.expect("synthesized library");
        let parsed_lib = LibraryFile::parse(&lib_bytes).unwrap();
        assert_eq!(parsed_lib.generator_version, Some(4));
        assert!(parsed_lib.members.iter().any(|m| m.name == "M12Demo"));
        assert!(parsed_lib.members.iter().any(|m| m.name == "m12_helper"));
        assert!(
            !parsed_lib
                .members
                .iter()
                .any(|m| m.name == "should_not_exist")
        );

        // 4. Stale v2 `.rustata-mlib` class refresh on BOTH `preload_library_aggregates` (first
        //    touch of `class M12Demo`) and `library_lookup` (helper referencing `support`),
        //    strictly read-only on disk.
        let stale_lib = LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(2),
            kind: "mlib".to_string(),
            name: "lm12demo".to_string(),
            support: BTreeMap::from([(
                "M12Demo".to_string(),
                "class M12Demo {\n    real scalar alpha()\n}\nreal scalar M12Demo::alpha() return(1)".to_string(),
            )]),
            members: vec![
                LibraryMember {
                    name: "M12Demo".to_string(),
                    kind: MemberKind::Class,
                    support: Vec::new(),
                    source: "class M12Demo {\n    real scalar alpha()\n}\nreal scalar M12Demo::alpha() return(1)".to_string(),
                },
                LibraryMember {
                    name: "m12_helper".to_string(),
                    kind: MemberKind::Function,
                    support: vec!["M12Demo".to_string()],
                    source: "real scalar m12_helper(class M12Demo scalar d) return(d.alpha())"
                        .to_string(),
                },
            ],
        };
        let stale_path = plus
            .join("l")
            .join(format!("lm12demo.{SOURCE_LIBRARY_EXT}"));
        let stale_bytes = stale_lib.to_compact_bytes();
        std::fs::write(&stale_path, &stale_bytes).unwrap();
        std::fs::write(plus.join("m").join("m12demo_source.sthlp"), src).unwrap();

        let mut s2 = StataSession::new(&work);
        s2.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: None,
            plus: Some(plus.clone()),
            oldplace: None,
        });
        s2.eval(
            r#"
mata:
d = M12Demo()
st_numscalar("v_m12_cls", d.alpha() + d.beta() + d.gamma() + d.from_loc_p() + d.from_loc_q() + d.skip_me() + d.post_clear())
st_numscalar("v_m12_hlp", m12_helper(d))
end
"#,
        )
        .unwrap();
        // 10 + 10 + 10 + 20 + 20 + 30 + 0 = 100
        assert_eq!(scalar(&s2, "v_m12_cls"), Some(100.0));
        assert_eq!(scalar(&s2, "v_m12_hlp"), Some(100.0));
        assert_eq!(
            std::fs::read(&stale_path).unwrap(),
            stale_bytes,
            "stale .rustata-mlib on disk must remain strictly untouched"
        );

        // 5. Higher-priority non-stale library on `adopath` is never clobbered by a lower-priority
        //    stale library defining a class of the same name.
        let hi_lib = LibraryFile {
            format: LIBRARY_FORMAT.to_string(),
            version: LIBRARY_VERSION,
            generator_version: Some(SOURCE_LIBRARY_GENERATOR_VERSION),
            kind: "mlib".to_string(),
            name: "lhim12".to_string(),
            support: BTreeMap::new(),
            members: vec![LibraryMember {
                name: "M12Demo".to_string(),
                kind: MemberKind::Class,
                support: Vec::new(),
                source: "class M12Demo {\n    real scalar alpha()\n}\nreal scalar M12Demo::alpha() return(999)".to_string(),
            }],
        };
        std::fs::write(
            hi_plus
                .join("l")
                .join(format!("lhim12.{SOURCE_LIBRARY_EXT}")),
            hi_lib.to_compact_bytes(),
        )
        .unwrap();
        let mut s3 = StataSession::new(&work);
        s3.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: Some(hi_plus.clone()),
            plus: Some(plus.clone()),
            oldplace: None,
        });
        s3.eval("mata:\nd = M12Demo()\nst_numscalar(\"v_hi\", d.alpha())\nend")
            .unwrap();
        assert_eq!(scalar(&s3, "v_hi"), Some(999.0));

        // 6. Over-budget (>128 items) and over-depth (>4) `foreach` fall back conservatively
        //    without crashing or exceeding budgets.
        let many_items: String = (0..135)
            .map(|k| format!("k{k}"))
            .collect::<Vec<_>>()
            .join(" ");
        let over_src = format!(
            "local big = \"old\"\nforeach big in {many_items} {{\n    mata: real scalar f_`big'() return(1)\n}}\nmata: real scalar after_big() return(strlen(\"`big'\"))\n"
        );
        let over_built =
            build_source_library_bytes("lover", &[("over.mata", over_src.as_bytes())], &cancel)
                .unwrap();
        let over_members: Vec<String> = over_built
            .bytes
            .and_then(|b| LibraryFile::parse(&b))
            .map(|l| l.members.into_iter().map(|m| m.name).collect())
            .unwrap_or_default();
        assert!(
            !over_members.iter().any(|n| n == "after_big"),
            "loop var after dynamic over-budget foreach must be poisoned, not stale 'old'"
        );
    }

    #[test]
    fn wave2e_m13_block_end_continue_br_and_stale_lib_priority() {
        // 1. Exact Stata 19.5 `is_block_end` boundary rules.
        for closing in [
            "end",
            "end;",
            "end * star comment",
            "end ---",
            "end mata",
            "end\tmata",
            "end:",
            "end,",
            "end}",
            "end \"hi\"",
            "end // note",
            "/* c */ end",
        ] {
            assert!(is_block_end(closing), "expected block end: {closing:?}");
        }
        for non_closing in ["end0", "endx", "end_v", "end.", "end.x", "END", "endé"] {
            assert!(
                !is_block_end(non_closing),
                "expected non-closing: {non_closing:?}"
            );
        }

        // 2. `continue, b` (1-letter abbrev) must NOT break static `foreach` unrolling, while
        //    `continue, br` MUST break.
        let cancel = crate::session::CancelToken::new();
        let cont_src = r#"
foreach k in a b {
    mata: real scalar m13_br_`k'() return(1)
    continue, br
}
foreach k in c d {
    mata: real scalar m13_b1_`k'() return(1)
    continue, b
}
"#;
        let built =
            build_source_library_bytes("lm13cont", &[("c.mata", cont_src.as_bytes())], &cancel)
                .unwrap();
        let names: BTreeSet<String> = built
            .bytes
            .and_then(|b| LibraryFile::parse(&b))
            .map(|l| l.members.into_iter().map(|m| m.name).collect())
            .unwrap_or_default();
        assert!(names.contains("m13_br_a"));
        assert!(!names.contains("m13_br_b"));
        // `continue, b` is NOT recognized as `break`, so it does not short-circuit at `c`.
        assert!(names.contains("m13_b1_c"));
        assert!(names.contains("m13_b1_d"));

        // 3. Higher-priority stale library on `adopath` shadows a lower-priority stale library
        //    even when the lower-priority stale library is refreshed first.
        let tmp = tempfile::tempdir().unwrap();
        let work = tmp.path().join("work");
        let hi_dir = tmp.path().join("hi");
        let lo_dir = tmp.path().join("lo");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(hi_dir.join("l")).unwrap();
        std::fs::create_dir_all(hi_dir.join("h")).unwrap();
        std::fs::create_dir_all(lo_dir.join("l")).unwrap();
        std::fs::create_dir_all(lo_dir.join("l")).unwrap();

        let make_stale = |lib_name: &str, cls_name: &str, val: i32| {
            LibraryFile {
                format: LIBRARY_FORMAT.to_string(),
                version: LIBRARY_VERSION,
                generator_version: Some(2),
                kind: "mlib".to_string(),
                name: lib_name.to_string(),
                support: BTreeMap::new(),
                members: vec![LibraryMember {
                    name: cls_name.to_string(),
                    kind: MemberKind::Class,
                    support: Vec::new(),
                    source: format!(
                        "class {cls_name} {{\n    real scalar v()\n}}\nreal scalar {cls_name}::v() return({val})"
                    ),
                }],
            }
            .to_compact_bytes()
        };
        // Both stale libs omit `m13_shared()` from their stale v2 index, while their `.mata`
        // companion defines `m13_shared()` (hi => 100, lo => 200). Touch `LoOnly` first to force
        // the lower-priority stale library to refresh before `m13_shared()` is looked up.
        std::fs::write(
            hi_dir.join("l").join(format!("lhi13.{SOURCE_LIBRARY_EXT}")),
            make_stale("lhi13", "HiOnly", 1),
        )
        .unwrap();
        std::fs::write(
            hi_dir.join("h").join("hi13.mata"),
            "mata:\nclass HiOnly {\n    real scalar v()\n}\nreal scalar HiOnly::v() return(1)\nreal scalar m13_shared() return(100)\nend\n",
        )
        .unwrap();
        std::fs::write(
            lo_dir.join("l").join(format!("llo13.{SOURCE_LIBRARY_EXT}")),
            make_stale("llo13", "LoOnly", 2),
        )
        .unwrap();
        std::fs::write(
            lo_dir.join("l").join("lo13.mata"),
            "mata:\nclass LoOnly {\n    real scalar v()\n}\nreal scalar LoOnly::v() return(2)\nreal scalar m13_shared() return(200)\nend\n",
        )
        .unwrap();

        let mut session = StataSession::new(&work);
        session.set_ado_sysdirs(crate::session::AdoSysdirs {
            personal: Some(hi_dir),
            plus: Some(lo_dir),
            oldplace: None,
        });
        session
            .eval(
                r#"
mata:
lo = LoOnly()
st_numscalar("v_lo", lo.v())
st_numscalar("v_shared", m13_shared())
end
"#,
            )
            .unwrap();
        assert_eq!(scalar(&session, "v_lo"), Some(2.0));
        assert_eq!(scalar(&session, "v_shared"), Some(100.0));
    }
}
