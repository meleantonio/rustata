pub mod ado_loader;
pub mod ado_spine;
pub(crate) mod ado_support;
mod ado_vectors;
pub(crate) mod by_groups;
pub mod control_flow;
pub(crate) mod exact_digits;
pub mod expr;
pub mod expr_ext;
mod failed_command;
mod frame_links;
mod kept_fits;
pub mod macros;
pub(crate) mod mata_runtime;
pub(crate) mod regex_syntax;
pub(crate) mod repetitions;
pub mod rng;
pub(crate) mod serset;
pub mod source;
pub(crate) mod stmt_cache;
pub(crate) mod str_expr;
pub(crate) mod system_settings;
pub mod validate;

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::{Arc, LazyLock};

use crate::estimation::sample::{WeightKind, split_weight_clause};
use crate::session::{
    ExecutionOutcome, ProgramClass, ReturnStore, SessionError, StataScalar, StataSession,
    TranscriptOrigin, UserProgram,
};
use crate::stata_parser::{PrefixKind, SourceContext, parse_command_shape};

use self::control_flow::StoredProgram;
use self::expr::eval_scalar_expr;
use self::source::{SourceCursor, SourceItem, is_valid_stata_name};

const MAX_PROGRAM_DEPTH: usize = 64;

/// Unified re-entrant Stata source executor.
///
/// Streams statements incrementally from [`SourceCursor`] so earlier mutations survive any later
/// runtime or syntax error in the same script. The body of a loop is collected from the stream and
/// re-expanded on every pass, so `` `v' `` in it expands per iteration; any other block
/// (`if`/`else`, `quietly`/`capture`/`noisily`, `frame`) runs as its lines are read.
///
/// `raw_source` is caller text: it enters the kernel's escaped byte-text domain here
/// ([`crate::byte_text::bytes_to_text`]), so a literal `U+10FF41` in it stays that character
/// instead of reading as an escaped byte.
pub fn execute_source(
    session: &mut StataSession,
    source_name: &str,
    raw_source: &str,
    transcript_origin: Option<TranscriptOrigin>,
) -> Result<ExecutionOutcome, SessionError> {
    execute_source_at_depth(
        session,
        source_name,
        &crate::byte_text::bytes_to_text(raw_source.as_bytes()),
        transcript_origin,
        0,
        false,
    )
}

pub(crate) fn execute_source_at_depth(
    session: &mut StataSession,
    source_name: &str,
    raw_source: &str,
    transcript_origin: Option<TranscriptOrigin>,
    depth: usize,
    delimit_semicolon: bool,
) -> Result<ExecutionOutcome, SessionError> {
    let output_start = session.output().len();
    let cursor = SourceCursor::with_delimit(source_name, raw_source, delimit_semicolon);
    let stream = control_flow::LineStream::new(cursor, transcript_origin.is_some());
    let (executed_commands, exited_early) =
        execute_lines(session, source_name, stream, transcript_origin, depth)?;
    let output = session.output()[output_start..].to_string();
    Ok(ExecutionOutcome {
        rc: session.last_rc(),
        executed_commands,
        output,
        exited_early,
    })
}

/// Run `text`, a command that Mata gives to `stata()`.
pub(crate) fn execute_command_of_mata(
    session: &mut StataSession,
    text: &str,
    depth: usize,
) -> Result<(), SessionError> {
    let name = "<mata stata()>";
    let stream = control_flow::LineStream::new(SourceCursor::new(name, text), false);
    let result = execute_lines(session, name, stream.of_command(), None, depth);
    // Mata gets the return code. If it stops because of it, that is an error of its own.
    failed_command::forget();
    result.map(|_| ())
}

/// Run the lines of `stream`; the result is the number of commands and whether an `exit` ended them.
fn execute_lines(
    session: &mut StataSession,
    source_name: &str,
    stream: control_flow::LineStream,
    transcript_origin: Option<TranscriptOrigin>,
    depth: usize,
) -> Result<(usize, bool), SessionError> {
    if depth > MAX_PROGRAM_DEPTH {
        let err = SessionError::ProgramError {
            message: format!("maximum program call depth ({MAX_PROGRAM_DEPTH}) exceeded"),
            rc: 198,
        };
        session.set_last_rc(err.rc());
        return Err(err);
    }

    // Black-box Stata 19.5: only `capture` sets `_rc`, so an error that ends a program is not in it
    // (`by ..., rc0:` goes on after one). The outermost source reports its error there.
    let fail = |session: &mut StataSession, err: SessionError| {
        if depth == 0 {
            session.sync_logs();
            session.sync_written_files();
            session.set_last_rc(err.rc());
        }
        Err(err)
    };
    let stream = Rc::new(stream);
    let ctx = ExecCtx {
        source_name,
        depth,
        loop_depth: 0,
    };
    let _running = control_flow::RunningLines::set(depth, &stream);
    let _absent = ado_loader::absent::Run::begin();
    let mut executed_commands = 0usize;
    let mut exited_early = false;
    let _kept = control_flow::ProgramLines(&stream);
    let known = stream.known_lines();

    loop {
        failed_command::forget();
        let line = known.as_ref().and_then(|known| known.next(&stream));
        let item = stream.next();
        let flow = match item.as_ref().map(Option::as_deref) {
            Ok(Some(SourceItem::DefineProgram(program))) => {
                let result = session.register_program(program.clone());
                failed_command::note(session, "program", &result);
                result.map(|()| Flow::Normal)
            }
            Ok(Some(SourceItem::Statement { line_number, text })) => {
                executed_commands += 1;
                // Cancellation is honoured at every statement boundary (do-files, programs,
                // scripts, `stata()` re-entry).
                session.check_cancelled().and_then(|()| {
                    let known =
                        line.and_then(|line| line.exec(session, ctx, &stream, *line_number, text));
                    let Some(result) = known else {
                        return exec_stream_statement(session, &stream, ctx, *line_number, text);
                    };
                    failed_command::note_statement(session, text, &result);
                    result
                })
            }
            Ok(None) => break,
            Err(err) => Err(err.clone()),
        };
        let flow = match flow {
            Ok(flow) => flow,
            Err(err) => return fail(session, err),
        };
        if let Some(origin) = transcript_origin {
            session.record_transcript(origin, stream.take_text());
        }
        if let Flow::Exit(exit_rc) = flow {
            if exit_rc != 0 {
                let err = SessionError::runtime(exit_rc, format!("exit {exit_rc}"));
                let result = fail(session, err);
                failed_command::note(session, "exit", &result);
                return result;
            }
            exited_early = true;
            break;
        }
    }
    if depth == 0 {
        let files = session.end_run_files();
        if let Err(err) = session.end_run_logs().and(files) {
            return fail(session, err);
        }
    }
    Ok((executed_commands, exited_early))
}

/// Outcome of executing one statement or block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    /// Proceed with the next statement.
    Normal,
    /// `exit [rc]`: leave the current do-file / program.
    Exit(i32),
    /// `continue`: skip to the next iteration of the innermost loop.
    LoopContinue,
    /// `continue, break`: leave the innermost loop.
    LoopBreak,
}

/// Execution context shared by every statement of one source (do-file, program body, script).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExecCtx<'a> {
    pub source_name: &'a str,
    /// Nested do-file / program depth (recursion guard).
    pub depth: usize,
    /// Number of enclosing loops within the current source (`continue` outside a loop: r(119)).
    pub loop_depth: usize,
}

/// Execute the raw statement `raw` pulled from `stream`, with the lines of the block it opens.
fn exec_stream_statement(
    session: &mut StataSession,
    stream: &control_flow::LineStream,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw: &str,
) -> Result<Flow, SessionError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('}') {
        return Err(SessionError::ProgramError {
            message: format!("unexpected `}}` at {}:{line_number}", ctx.source_name),
            rc: 199,
        });
    }
    let result = control_flow::exec_line(session, ctx, stream, line_number, raw);
    failed_command::note_statement(session, raw, &result);
    result
}

/// `raw` with its macros expanded, or `None` where a macro error does not matter: a single-line
/// `else` whose `if` branch ran is still expanded (its `` `=exp' `` side effects happen) but never
/// parsed, so an unterminated compound quote in it is not an error (black-box Stata 19.5).
pub(crate) fn expand_statement<'a>(
    session: &mut StataSession,
    raw: &'a str,
) -> Result<Option<Cow<'a, str>>, SessionError> {
    match macros::expand_line_mut_cow(session, raw) {
        Err(SessionError::MacroError { .. }) if session.else_skip() && is_single_line_else(raw) => {
            Ok(None)
        }
        expanded => expanded.map(Some),
    }
}

pub(crate) fn execute_statement(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    raw_statement: &str,
) -> Result<Flow, SessionError> {
    match expand_statement(session, raw_statement)? {
        Some(expanded) => execute_expanded(session, ctx, line_number, &expanded),
        None => Ok(Flow::Normal),
    }
}

/// Whether `raw` is a single-line `else ...` statement.
pub(crate) fn is_single_line_else(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    let word_end = trimmed
        .find(|c: char| c.is_whitespace() || c == '{')
        .unwrap_or(trimmed.len());
    trimmed[..word_end].eq_ignore_ascii_case("else")
}

/// Execute an already macro-expanded statement (used directly by single-line `if`/`else`, whose
/// line was expanded once as a whole).
pub(crate) fn execute_expanded(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    expanded: &str,
) -> Result<Flow, SessionError> {
    crate::runtime::expr_ext::reset_running_sums();
    let trimmed = expanded.trim();
    if trimmed.is_empty() || trimmed.starts_with('*') || trimmed.starts_with("//") {
        return Ok(Flow::Normal);
    }

    let (prefixes, body) = peel_prefixes(trimmed);
    let body = body.trim();
    failed_command::forget();
    let result = run_expanded(session, ctx, line_number, &prefixes, body);
    failed_command::note(session, body, &result);
    result
}

fn run_expanded(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    prefixes: &[PrefixKind],
    body: &str,
) -> Result<Flow, SessionError> {
    if body.is_empty() || body.starts_with('*') {
        // Black-box Stata 19.5: prefixes without a command are valid (`quietly` alone on the line
        // before a `{`), and a `capture` among them sets `_rc` to 0 (SSC `require.ado`).
        return with_prefixes(session, prefixes, |_| Ok(Flow::Normal));
    }
    if let Some(full) = full_command(session, body) {
        return with_prefixes(session, prefixes, |session| {
            execute_expanded(session, ctx, line_number, &full)
        });
    }
    // A one-line `mata` statement is Mata source: it must not see the matrix-reference rewrite.
    if mata_runtime::one_liner(body).is_some() {
        return with_prefixes(session, prefixes, |session| {
            mata_runtime::exec_line(session, ctx, body)?;
            Ok(Flow::Normal)
        });
    }
    let flow = with_prefixes(session, prefixes, |session| {
        // `_b[x]`, `_se[x]`, `el(A,i,j)`, `A[i,j]`, `rowsof(A)`, ... resolve to numeric literals
        // before dispatch (matrix/test/lincom statements parse them themselves). A single-line
        // `if exp command` / `else ...` rewrites its condition and its command separately, so
        // `if c matrix A[i,j] = exp` keeps the assignment target intact.
        let rewritten = if is_single_line_if_or_else(body) || is_constraint_definition(body) {
            None
        } else {
            crate::estimation::postest::rewrite_statement_refs(session, body)?
        };
        let body = rewritten.as_deref().unwrap_or(body);
        dispatch_with_by_prefix(session, ctx, line_number, body)
    })?;
    if session.lacks_xtreg_re_rmse() {
        crate::estimation::postest::cache_xtreg_re_rmse_if_missing(session);
    }
    Ok(flow)
}

/// Whether [`full_command`] looks at a command with the name `word`.
fn is_short_name(word: &str) -> bool {
    full_name(word).is_some() || matches!(word, "mixed" | "test" | "be" | "bee" | "beep")
}

/// The full name behind `word`, a short name that no arm of the dispatcher lists.
fn full_name(word: &str) -> Option<&'static str> {
    Some(match word {
        "an" | "ano" | "anov" => "anova",
        "ap" | "app" | "appe" | "appen" => "append",
        "cp" => "copy",
        "margin" => "margins",
        "qby" => "quietly by",
        "qbys" => "quietly bysort",
        "te" | "tes" => "test",
        "ty" | "typ" => "type",
        "xtpois" => "xtpoisson",
        _ => return None,
    })
}

/// A command under a short name that no arm of the dispatcher lists, with its full name (black-box
/// Stata 19.5). A program of that name comes first, except before a command built into Stata.
fn full_command(session: &StataSession, body: &str) -> Option<String> {
    let is_name = |c: char| c == '_' || c.is_alphanumeric();
    let end = body.find(|c| !is_name(c)).unwrap_or(body.len());
    let (word, rest) = body.split_at(end);
    let full = match word {
        // `mixed[pw=w] y x || id:`, `test[eq]x`
        "mixed" | "test" if rest.starts_with('[') => return Some(format!("{word} {rest}")),
        _ if !rest.is_empty() && !rest.starts_with([' ', '\t', ',']) => return None,
        // The bell: a prefix without a command does nothing.
        "be" | "bee" | "beep" if rest.is_empty() => "quietly",
        _ => full_name(word)?,
    };
    // Stata does not run a private program `test` for `te`, but the official one: refused here.
    let file = session.current_ado_file();
    let is_private = file.is_some_and(|file| session.ado_private_program(file, full).is_some());
    let runs = is_builtin_command(word) || !is_private && visible_program(session, word).is_none();
    runs.then(|| format!("{full}{rest}"))
}

/// The text behind `set` with the name of the setting in full. `None` is a setting of the windows,
/// the network or the Mata compiler, which has no effect here once its value is checked (black-box
/// Stata 19.5).
fn full_setting(rest: &str) -> Result<Option<String>, SessionError> {
    // The letters behind the dot may be left off.
    const SHORT: &str = "le.vel logt.ype mo.re ob.s r.msg tr.ace ty.pe";
    const NUMBERS: &str = "scrollbufsize timeout1 timeout2 varlabelpos reventries tracedepth \
        maxdb update_interval linegap matacache";
    const SWITCHES: &str = "virtual autotabgraphs matalnum matamofirst mataoptimize notifyuser playsnd \
        revkeyboard varkeyboard smoothfonts fastscroll update_query update_prompt httpproxy";
    let (word, tail) = split_first_word(rest);
    let full = SHORT.split(' ').find_map(|name| {
        let (short, _) = name.split_once('.')?;
        let full = name.replace('.', "");
        (word.starts_with(short) && full.starts_with(word)).then_some(full)
    });
    if let Some(full) = full {
        return Ok(Some(format!("{full} {tail}")));
    }
    let (value, options) = crate::commands::split_options(tail);
    let value = value.trim();
    let is_in = |names: &str| names.split_whitespace().any(|name| name == word);
    let taken = if is_in(NUMBERS) {
        let range = match word {
            "matacache" => 10..=5000,
            "timeout1" | "timeout2" | "tracedepth" => 1..=32_000,
            _ => 1..=u32::MAX,
        };
        value.parse().is_ok_and(|n| range.contains(&n))
    } else if is_in(SWITCHES) {
        matches!(value, "on" | "off")
    } else if word == "output" && !value.is_empty() && "proc".starts_with(value) {
        true
    } else {
        return Ok(Some(rest.to_string()));
    };
    let permanently = |o: &str| o.is_empty() || o.len() > 3 && "permanently".starts_with(o);
    if taken && permanently(options.trim()) {
        // `c()` shows some of them, which `ado_support::exec_set` keeps.
        return Ok(system_settings::is_kept(word).then(|| format!("{word} {value}")));
    }
    Err(SessionError::syntax(format!("set {word}: invalid value")))
}

fn exec_set_command(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    match full_setting(rest)? {
        Some(setting) => exec_full_setting(session, &setting),
        None => Ok(()),
    }
}

/// `set` with a text from [`full_setting`].
fn exec_full_setting(session: &mut StataSession, setting: &str) -> Result<(), SessionError> {
    if crate::commands::data_glue::exec_set_option(session, setting)?
        || ado_support::exec_set(session, setting)?
    {
        return Ok(());
    }
    crate::commands::data::exec_set(session, setting)
}

/// Run a command that Stata does not count as a change of the data: `c(changed)` keeps its value,
/// and `use` needs no `clear` (black-box Stata 19.5). Variables made or dropped count, unless their
/// names begin with `_`.
fn keeping_changed_flag<T>(
    session: &mut StataSession,
    run: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    let count = |session: &StataSession| {
        let vars = session.dataset().variables().iter();
        vars.filter(|v| !v.name.starts_with('_')).count()
    };
    let (changed, before) = (session.dataset().is_dirty(), count(session));
    let result = run(session);
    if !changed && count(session) == before {
        session.dataset_mut().mark_clean();
    }
    result
}

/// Whether `body` is a `constraint` command, whose text (`_b[x1] = _b[x3]`) is stored as typed
/// rather than evaluated.
fn is_constraint_definition(body: &str) -> bool {
    let word_end = body.find(char::is_whitespace).unwrap_or(body.len());
    let word = &body[..word_end];
    word.len() >= 4 && "constraint".starts_with(word)
}

/// Whether `body` is a single-line `if exp command` or `else [if exp] command`.
fn is_single_line_if_or_else(body: &str) -> bool {
    let word_end = body
        .find(|c: char| c.is_whitespace() || c == '(')
        .unwrap_or(body.len());
    let w = &body[..word_end];
    w.eq_ignore_ascii_case("if") || w.eq_ignore_ascii_case("else")
}

/// Run `run` under `quietly`/`noisily`/`capture` prefixes applied left-to-right per Stata:
/// - `noisily capture cmd`: noisily -> true, then capture -> false (suppressed)
/// - `capture noisily cmd`: capture -> false, then noisily -> true (printed)
/// - `quietly noisily cmd`: quietly -> false, then noisily -> true (printed)
///
/// `capture` turns an error (or `exit rc`) into `_rc` and normal continuation; loop flows
/// (`continue`, `continue, break`) propagate through it unchanged. Black-box Stata 19.5: so does a
/// clean `exit`, which sets `_rc` to 0 and goes on to end the program or do-file. Behind a second
/// `capture` the first one sees no error: `_rc` is 0.
pub(crate) fn with_prefixes(
    session: &mut StataSession,
    prefixes: &[PrefixKind],
    run: impl FnOnce(&mut StataSession) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    if prefixes.is_empty() {
        return run(session);
    }
    let captures = prefixes.iter().filter(|&&p| p == PrefixKind::Capture);
    let captures = captures.count();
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

    if captures == 0 {
        return result;
    }
    let seen = |rc: i32| if captures > 1 { 0 } else { rc };
    match result {
        Ok(Flow::Normal) => {
            session.set_last_rc(0);
            Ok(Flow::Normal)
        }
        Ok(Flow::Exit(rc)) => {
            session.set_last_rc(seen(rc));
            Ok(if rc == 0 { Flow::Exit(0) } else { Flow::Normal })
        }
        Ok(loop_flow) => Ok(loop_flow),
        // A cancellation requested through the session's token is never captured: the whole
        // request unwinds (Stata's `capture` would only defer the Break to the next boundary).
        Err(err) if err.is_interrupted() && session.cancel_token().is_cancelled() => Err(err),
        Err(err) => {
            if effective_output {
                session.set_output_enabled(true);
                session.write_output_line(&format!("{err}\nr({});", err.rc()));
                session.set_output_enabled(prev_output_enabled);
            }
            session.set_last_rc(seen(err.rc()));
            Ok(Flow::Normal)
        }
    }
}

/// Run `run` under `version <spec>` alone.
pub(super) fn with_version(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    spec: &str,
    run: impl FnOnce(&mut StataSession) -> Result<Flow, SessionError>,
) -> Result<Flow, SessionError> {
    let saved = session.versions();
    set_version(session, ctx, spec)?;
    let result = run(session);
    session.set_versions(saved);
    result
}

/// The number of `version <spec>`, and whether it is, by the option `user`, that of the user alone.
/// Black-box Stata 19.5: it has at most two characters before the point and two digits behind it
/// (none only as in `8.`), and is r(9) unless between 1 and 19.5.
pub(crate) fn version_number(spec: &str) -> Result<(f64, bool), SessionError> {
    let (number, options) = spec.split_once(',').unwrap_or((spec, ""));
    let number = number.trim();
    let (whole, decimals) = number.split_once('.').unwrap_or((number, "0"));
    let digits = whole.strip_prefix(['-', '+']).unwrap_or(whole);
    let is_number = !digits.is_empty()
        && digits
            .bytes()
            .chain(decimals.bytes())
            .all(|b| b.is_ascii_digit())
        && whole.len() + usize::from(decimals.is_empty()) <= 2
        && decimals.len() <= 2;
    if !is_number {
        return Err(SessionError::syntax(format!("invalid version `{number}`")));
    }
    let value = number.parse::<f64>().unwrap_or(0.0);
    if !(1.0..=19.5).contains(&value) {
        return Err(SessionError::runtime(
            9,
            format!("version {number} not supported"),
        ));
    }
    let (options, more) = options.split_once(',').unwrap_or((options, ""));
    if !more.trim().is_empty() {
        return Err(SessionError::syntax("invalid options of version"));
    }
    let user_only = options.trim_start().starts_with("(user)")
        || options.split_whitespace().any(|option| option == "user");
    Ok((value, user_only))
}

/// Execute `version <spec>`. Black-box Stata 19.5: one given straight from a do-file is the version
/// of the user as well.
fn set_version(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    spec: &str,
) -> Result<(), SessionError> {
    let (_, user_only) = version_number(spec)?;
    if !user_only {
        session.set_version(spec);
    }
    if user_only || ctx.loop_depth == 0 && !session.in_program() {
        session.set_user_version(spec);
    }
    Ok(())
}

/// Parsed `by varlist [(sortvars)] [, sort rc0]:` / `bysort varlist [(sortvars)]:` prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByPrefix {
    /// Grouping variables (unresolved tokens, possibly abbreviated or wildcarded).
    pub by_vars: Vec<String>,
    /// Additional within-group sort variables from the parenthesized `(sortvars)` list.
    pub sort_vars: Vec<String>,
    /// `bysort` or `by ..., sort`: establish the sort order instead of requiring it.
    pub sort: bool,
    /// `by ..., rc0`: continue with remaining groups after a group's command fails.
    pub rc0: bool,
}

/// Split a `by`/`bysort` prefix from `body`, returning the parsed prefix and the prefixed command.
///
/// Returns `Ok(None)` when `body` does not start with a `by`-family word followed by a top-level
/// `:` (so ordinary dispatch reports the command as usual).
pub fn split_by_prefix(body: &str) -> Result<Option<(ByPrefix, &str)>, SessionError> {
    let trimmed = body.trim_start();
    if !matches!(trimmed.as_bytes().first(), Some(b'b' | b'B')) {
        return Ok(None);
    }
    let word_end = trimmed
        .find(|c: char| c.is_whitespace() || c == ':' || c == ',' || c == '(')
        .unwrap_or(trimmed.len());
    let w = &trimmed[..word_end];
    let is_bysort = w.eq_ignore_ascii_case("bys")
        || w.eq_ignore_ascii_case("byso")
        || w.eq_ignore_ascii_case("bysor")
        || w.eq_ignore_ascii_case("bysort");
    if !(is_bysort || w.eq_ignore_ascii_case("by")) {
        return Ok(None);
    }
    let after_word = &trimmed[word_end..];
    let Some(colon_idx) = find_top_level_colon(after_word) else {
        return Ok(None);
    };
    let spec = &after_word[..colon_idx];
    let inner = after_word[colon_idx + 1..].trim_start();
    if inner.is_empty() {
        return Err(SessionError::syntax(
            "by prefix requires a command after `:`",
        ));
    }

    let (vars_part, opts_raw) = crate::commands::split_options(spec);
    let mut prefix = ByPrefix {
        by_vars: Vec::new(),
        sort_vars: Vec::new(),
        sort: is_bysort,
        rc0: false,
    };
    for opt in crate::commands::parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.is_some()) {
            ("sort", false) => prefix.sort = true,
            ("rc0", false) => prefix.rc0 = true,
            (other, _) => {
                return Err(SessionError::syntax(format!(
                    "option {other} not allowed on by prefix"
                )));
            }
        }
    }
    let (group_part, sort_part) = match vars_part.find('(') {
        Some(open) => {
            let close = vars_part[open..]
                .find(')')
                .map(|rel| open + rel)
                .ok_or_else(|| SessionError::syntax("unmatched `(` in by prefix"))?;
            if !vars_part[close + 1..].trim().is_empty() {
                return Err(SessionError::syntax(
                    "by prefix sort variables must follow the grouping variables",
                ));
            }
            (&vars_part[..open], &vars_part[open + 1..close])
        }
        None => (vars_part, ""),
    };
    prefix.by_vars = group_part.split_whitespace().map(str::to_string).collect();
    prefix.sort_vars = sort_part.split_whitespace().map(str::to_string).collect();
    if prefix.by_vars.is_empty() {
        return Err(SessionError::syntax("by prefix requires a varlist"));
    }
    Ok(Some((prefix, inner)))
}

fn find_top_level_colon(input: &str) -> Option<usize> {
    let mut depth = 0usize;
    control_flow::find_outside_quotes(input, |_, byte| {
        depth = depth.saturating_sub(usize::from(byte == b')')) + usize::from(byte == b'(');
        byte == b':' && depth == 0
    })
}

/// How a command executes under a `by` prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ByClass {
    /// Runs once over the whole dataset with the group context installed (`generate`,
    /// `replace`, `drop`, `keep`, `assert`, `egen`).
    OneCall,
    /// Runs once per group on that group's observations (`count`, `summarize`, `list`,
    /// `tabulate`); `r()` is left from the last group.
    PerGroup,
    /// Runs once per group over the full dataset with the other groups' rows masked out of every
    /// `if`/`in` sample (estimation commands and `eststo`, whose `e(sample)` spans the dataset).
    PerGroupMasked,
    /// Stata rejects the command under `by` with `_rc = 190`.
    NotByable,
    /// Byable in Stata but not yet supported under `by` here (`_rc = 199`).
    Unsupported,
    /// A user program defined `byable()`.
    Program(ByableMode),
}

/// Temporarily expose legacy `fit` (`e(cmd) == "fit"`) as `"regress"` while running a
/// regression postestimation command (`vif`, `hettest`, `ovtest`, `dfbeta`, `estat`, `margins`,
/// `estimates replay`), restoring `e(cmd) = "fit"` unless the postestimation command posted its
/// own estimation results (e.g. `margins, post`).
fn with_fit_as_regress_cmd<T>(
    session: &mut StataSession,
    f: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    // A program may also post results with this name.
    let was_fit = session.active_estimation().is_some()
        && session.e_returns().get_macro("cmd") == Some("fit");
    if was_fit {
        session.e_returns_mut().set_macro("cmd", "regress");
    }
    let res = f(session);
    if was_fit && session.e_returns().get_macro("cmd") == Some("regress") {
        session.e_returns_mut().set_macro("cmd", "fit");
    }
    res
}

/// Reject unprefixed standalone top-level parenthesized groups (`(i.g h#c.z)`, `(g#h)`,
/// `(x z)`, `((z))`) in `regress` / `svy: regress` varlists while preserving parenthesized
/// interactions (`(c.x h#c.z)#i.g`, `i.g#(c.x h#c.z)`, `(x z) # i.g`) and operator-prefixed
/// groups (`i.(g h)`, `c.(x z)`, `i. (g h)`). Non-`regress` estimators treat top-level `(...)`
/// as plain variable groups via `factor::parse_factor_varlist`.
pub(super) fn reject_regress_standalone_paren_groups(rest: &str) -> Result<(), SessionError> {
    let (main, _) = crate::commands::split_options(rest);
    let Ok((no_wt, _)) = crate::estimation::sample::extract_weight_clause(main) else {
        return Ok(());
    };
    let Ok((varlist, _, _)) = crate::commands::extract_if_in(&no_wt) else {
        return Ok(());
    };
    if !varlist.contains('(') {
        return Ok(());
    }
    let mut tokens: Vec<&str> = Vec::new();
    let bytes = varlist.as_bytes();
    let mut depth = 0usize;
    let mut start: Option<usize> = None;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                if start.is_none() {
                    start = Some(idx);
                }
                depth += 1;
            }
            b')' => {
                if start.is_none() {
                    start = Some(idx);
                }
                depth = depth.saturating_sub(1);
            }
            b if b.is_ascii_whitespace() && depth == 0 => {
                if let Some(s) = start.take() {
                    tokens.push(&varlist[s..idx]);
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(idx);
                }
            }
        }
    }
    if let Some(s) = start {
        tokens.push(&varlist[s..]);
    }
    let is_single_outer_paren = |tok: &str| -> bool {
        let tb = tok.as_bytes();
        if tb.len() < 2 || tb[0] != b'(' || tb[tb.len() - 1] != b')' {
            return false;
        }
        let mut d = 0usize;
        for (i, &b) in tb.iter().enumerate() {
            match b {
                b'(' => d += 1,
                b')' => {
                    d = d.saturating_sub(1);
                    if d == 0 && i + 1 < tb.len() {
                        return false;
                    }
                }
                _ => {}
            }
        }
        d == 0
    };
    for (idx, &tok) in tokens.iter().enumerate() {
        if !is_single_outer_paren(tok) {
            continue;
        }
        let attached_left =
            idx > 0 && (tokens[idx - 1].ends_with('#') || tokens[idx - 1].ends_with('.'));
        let attached_right = idx + 1 < tokens.len() && tokens[idx + 1].starts_with('#');
        if attached_left || attached_right {
            continue;
        }
        let inner = &tok[1..tok.len() - 1];
        if inner.contains('#') || inner.contains('.') {
            return Err(SessionError::runtime(
                101,
                format!("parenthesized variable group not allowed: `{tok}`"),
            ));
        }
        return Err(SessionError::syntax(format!(
            "parenthesized variable group not allowed: `{tok}`"
        )));
    }
    Ok(())
}

/// Apply [`reject_regress_standalone_paren_groups`] when a `svy:` prefix targets `regress`.
fn check_svy_regress_standalone_paren_groups(sub_cmd: &str) -> Result<(), SessionError> {
    let (word, tail) = split_command_word(sub_cmd.trim());
    if matches!(
        word.to_ascii_lowercase().as_str(),
        "reg" | "regr" | "regre" | "regres" | "regress" | "_regress"
    ) {
        reject_regress_standalone_paren_groups(tail)?;
    }
    Ok(())
}

fn classify_by_command(
    session: &StataSession,
    cmd_word: &str,
    cmd_lower: &str,
    prefer_native_community: bool,
) -> ByClass {
    if !prefer_native_community && !is_builtin_command(cmd_word) {
        if let Some(program) = visible_program(session, cmd_word) {
            // Black-box Stata 19.5: a program defined without `byable()` is r(190) under `by`.
            return program_byable(program).map_or(ByClass::NotByable, ByClass::Program);
        }
        if session.program(cmd_lower).is_some() {
            return ByClass::Unsupported;
        }
    }
    match cmd_lower {
        "g" | "ge" | "gen" | "gene" | "gener" | "genera" | "generat" | "generate" | "replace"
        | "drop" | "keep" | "as" | "ass" | "asse" | "asser" | "assert" | "egen" | "ereplace"
        | "gegen" | "ipolate"
        // Native `outreg2` reads the group context itself (`sum(log)` writes one column set per
        // group); classifying it keeps `by` from autoloading a shadowing `outreg2.ado`.
        | "outreg2" | "sample" => ByClass::OneCall,
        "cou" | "coun" | "count" | "su" | "sum" | "summ" | "summa" | "summar" | "summari"
        | "summariz" | "summarize" | "l" | "li" | "lis" | "list" | "ta" | "tab" | "tabu"
        | "tabul" | "tabula" | "tabulat" | "tabulate" | "tab1" | "tab2" | "tabstat"
        | "pwcorr" | "cor" | "corr" | "corre" | "correl" | "correla"
        | "correlat" | "correlate" | "ttest" | "ranksum" | "kwallis" | "median" | "spearman"
        | "prtest" | "bitest" | "ci" | "means" | "ameans" | "gmeans" | "hmeans" | "swilk"
        | "xtsum" | "sdtest" | "oneway" | "signtest" | "pcorr" | "robvar" | "stdes"
        | "stdescribe" | "stsum" | "pl" | "plo" | "plot" | "tabd" | "tabdi" | "tabdis" | "tabdisp" => {
            ByClass::PerGroup
        }
        "reg"
        | "regr"
        | "regre"
        | "regres"
        | "regress"
        | "cnsreg"
        | "areg"
        | "logit"
        | "logistic"
        | "ologit"
        | "oprobit"
        | "mlogit"
        | "prob"
        | "probi"
        | "probit"
        | "poisson"
        | "glm"
        | "xtreg"
        | "ivregress"
        | "ivreg"
        | "alpha"
        | "fac"
        | "fact"
        | "facto"
        | "factor"
        | "ineqdeco"
        | "prais"
        | "teffects" => ByClass::PerGroupMasked,
        "eststo" | "logi" | "olo" | "olog" | "ologi" | "opr" | "opro" | "oprob" | "oprobi"
        | "mlog" | "mlogi"
            if cmd_word == cmd_lower =>
        {
            ByClass::PerGroupMasked
        }
        other if crate::estimation::heavy_dispatch::is_byable_heavy(other) => {
            ByClass::PerGroupMasked
        }
        "di" | "dis" | "disp" | "displ" | "displa" | "display" | "d" | "de" | "des" | "desc"
        | "descr" | "descri" | "describ" | "describe" | "so" | "sor" | "sort" | "gsort" | "set"
        | "u" | "us" | "use" | "sa" | "sav" | "save" | "clear" | "mer" | "merg" | "merge" | "append"
        | "collapse" | "reshape" | "mvdecode" | "mvencode" | "sktest"
        | "preserve" | "restore" | "ren" | "rena" | "renam" | "rename" | "loc" | "loca"
        | "local" | "gl" | "glo" | "glob" | "globa" | "global" | "sca" | "scal" | "scala"
        | "scalar" | "tsset" | "xtset" | "iis" | "tis" | "by" | "bys" | "byso" | "bysor" | "bysort"
        // Black-box Stata 19.5: `by g: mean y` is r(190) (`by g: eststo: mean y` runs).
        | "mean"
        | "total"
        | "sh"
        | "she"
        | "shel"
        | "shell"
        | "!"
        | "xsh"
        | "xshe"
        | "xshel"
        | "xshell"
        | "!!"
        | "gr_edit"
        | "gr_current"
        | "lpoly"
        | "lowess"
        | "cross"
        | "jackknife"
        | "jknife"
        | "permute"
        | "rolling"
        | "simulate"
        | "simul"
        | "statsby"
        | "spshape2dta"
        | "shp2dta"
        | "spmap"
        | "rot"
        | "rota"
        | "rotat"
        | "misstable"
        | "rotate"
        | "renpfix"
        | "unabbrev"
        | "q"
        | "qu"
        | "que"
        | "quer"
        | "query"
        | "range"
        | "snapspan"
        | "twoway__histogram_gen" => ByClass::NotByable,
        "fit" if cmd_word == "fit" => ByClass::NotByable,
        "cci"
        | "csi"
        | "cc"
        | "cs"
        | "cii"
        | "ac"
        | "pac"
        | "_diparm"
        | "getmata"
        | "signestimationsample"
        | "checkestimationsample"
        | "kap"
        | "kappa"
        | "roccomp"
        | "roctab"
            if cmd_word == cmd_lower =>
        {
            ByClass::NotByable
        }
        // Black-box Stata 19.5: `by` refuses every other built-in command but these.
        _ if is_builtin_command(cmd_word)
            && !matches!(
                cmd_word,
                "_cnreg" | "_frame" | "_logit" | "_mlogit" | "_ologit" | "_oprobit" | "_probit"
                    | "_tobit" | "cl" | "cli" | "clis" | "clist" | "cox" | "insp" | "inspe"
                    | "inspec" | "inspect"
            ) =>
        {
            ByClass::NotByable
        }
        _ => ByClass::Unsupported,
    }
}

/// Dispatch `body`, first applying a leading `by`/`bysort` prefix.
///
/// The sort order is validated (or established) first, so `bysort` sorts even when the prefixed
/// command is then rejected. `quietly`/`noisily`/`capture` after the colon, an `in` qualifier,
/// and non-byable commands are `_rc = 190`. One-call commands run with the group context
/// installed (so `_n`, `_N`, and `var[exp]` resolve group-relatively); recall commands run once
/// per group on that group's observations.
fn dispatch_with_by_prefix(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    body: &str,
) -> Result<Flow, SessionError> {
    let Some((prefix, inner)) = split_by_prefix(body)? else {
        return dispatch_command(session, ctx, line_number, body);
    };
    let context = crate::commands::wrangle::prepare_by_groups(session, &prefix)?;
    let (inner_prefixes, inner_body) = match split_command_word(inner).0 {
        // Unlike other prefixes, `by` takes no `. ` in front of its command.
        "." => (SmallPrefixes::new(), inner),
        _ => peel_prefixes(inner),
    };
    let inner_body = inner_body.trim();
    let (cmd_word, rest) = split_command_word(inner_body);
    if !inner_prefixes.is_empty() {
        return Err(SessionError::runtime(
            190,
            "prefix commands may not follow by:",
        ));
    }
    let cmd_lower = cmd_word.to_ascii_lowercase();
    let is_community = is_native_community_command(&cmd_lower);
    let prefer_native_community =
        is_community && resolve_community_dispatch(session, cmd_word, &cmd_lower)?;
    let mut class = classify_by_command(session, cmd_word, &cmd_lower, prefer_native_community);
    if class == ByClass::Unsupported
        && !is_community
        && !is_builtin_command(cmd_word)
        && session.program(cmd_word).is_none()
        && ado_loader::try_autoload(session, cmd_word)?
    {
        class = classify_by_command(session, cmd_word, &cmd_lower, false);
    }
    if class == ByClass::NotByable
        || crate::estimation::bootstrap::vce_bootstrap(session, cmd_word, rest, rest)?.is_some()
    {
        return Err(SessionError::runtime(
            190,
            format!("{cmd_word} may not be combined with by"),
        ));
    }
    let (main, _) = crate::commands::split_options(rest);
    if cmd_lower == "teffects" && matches!(main.trim(), "" | "nnmatch" | "psmatch") {
        let sub = main.trim();
        if !sub.is_empty() {
            let matches_last = session.active_estimation().is_some_and(|e| {
                e.cmd == "teffects" && e.macros.get("subcmd").map(String::as_str) == Some(sub)
            });
            if !matches_last {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
        }
        return Err(SessionError::runtime(
            190,
            "teffects replay may not be combined with by",
        ));
    }
    // Black-box Stata 19.5: without observations there is no group, and a built-in command is not
    // even read then (`by g: generate y = 1` makes no variable). `egen` is a program that runs once.
    let runs_in_groups = matches!(
        class,
        ByClass::OneCall | ByClass::PerGroup | ByClass::PerGroupMasked
    );
    let is_egen = matches!(cmd_lower.as_str(), "egen" | "gegen" | "ereplace");
    if runs_in_groups && !is_egen && session.dataset().n_obs() == 0 {
        return Ok(Flow::Normal);
    }
    // Black-box Stata 19.5: `by`/`bysort` forbids `in` on the prefixed command, except when
    // `eststo:` wraps an inner command (`bysort g: eststo: reg y x in 1/5` succeeds, while
    // `bysort g: eststo in 1/5: ...` fails during `eststo` head parsing), and on a program, whose
    // `syntax` refuses it ([`exec_syntax`]).
    if cmd_word != "eststo"
        && !matches!(class, ByClass::Program(_))
        && let Ok((_, _, Some(_))) = crate::commands::extract_if_in(main)
    {
        return Err(SessionError::runtime(190, "in may not be combined with by"));
    }
    // The panels that `xtsum, i()` declares would be lost: each group runs on a copy of its rows.
    if cmd_lower == "xtsum"
        && class == ByClass::PerGroup
        && let Ok(clauses) = relocate_clauses(rest, &cmd_lower)
        && let Ok(given) =
            crate::commands::parse_options(crate::commands::split_options(&clauses).1)
        && given.iter().any(|option| option.raw_name == "i")
    {
        return Err(SessionError::not_implemented("by ...: xtsum, i()"));
    }
    match class {
        ByClass::OneCall => {
            let previous = session.set_by_group_context(Some(context));
            let result = dispatch_command(session, ctx, line_number, inner_body);
            session.set_by_group_context(previous);
            result
        }
        ByClass::PerGroup => {
            run_by_per_group(session, ctx, line_number, inner_body, &context, prefix.rc0)
        }
        ByClass::PerGroupMasked => run_by_masked(
            session,
            ctx,
            line_number,
            &cmd_lower,
            inner_body,
            &context,
            prefix.rc0,
        ),
        ByClass::Program(ByableMode::OneCall) => {
            ado_spine::set_pending_by(
                session,
                ado_spine::ByCall {
                    byvars: context.by_vars().join(" "),
                    rc0: prefix.rc0,
                    onecall: true,
                    index: 1,
                    last: true,
                    n1: 1,
                    n2: session.dataset().n_obs(),
                    rows: None,
                },
            );
            let result = dispatch_command(session, ctx, line_number, inner_body);
            ado_spine::clear_pending_by(session);
            match result {
                Err(err) if by_goes_on_after(&err, false) => {
                    write_error_of_group(session, &err);
                    Ok(Flow::Normal)
                }
                result => result,
            }
        }
        ByClass::Program(ByableMode::Recall { noheader }) => run_by_recall(
            session,
            ctx,
            line_number,
            inner_body,
            &context,
            prefix.rc0,
            noheader,
        ),
        ByClass::NotByable | ByClass::Unsupported => Err(SessionError::not_implemented(format!(
            "by ...: {cmd_lower}"
        ))),
    }
}

/// Run a recall command once per `by` group on a dataset holding only that group's
/// observations (so `_n`, `_N`, `if`, and `r()` are group-local), then restore the full dataset.
/// With `rc0` the groups after one that fails still run, and (black-box Stata 19.5) the error does
/// not reach `_rc`.
fn run_by_per_group(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    inner_body: &str,
    context: &self::expr::ByGroupContext,
    rc0: bool,
) -> Result<Flow, SessionError> {
    let original = session.dataset().clone();
    let by_vars = context.by_vars().to_vec();
    let mut bounds = Vec::with_capacity(context.group_count());
    let mut row = 0;
    while let Some((start, end)) = context.group_bounds(row) {
        bounds.push((start, end));
        row = end;
    }
    let previous = session.set_by_group_context(None);
    // Black-box Stata 19.5: a built-in command parses its expressions once, so every group sees the
    // `r()` of before the first (`by g: count if x > r(mean)`). A command that is a program reads
    // what the group before it left. When a group fails, `tabulate` and `oneway` leave no `r()`,
    // `correlate` without observations `r(N)` = 0 and the matrix of the group before, and the
    // others all that the group before left.
    let word = split_command_word(inner_body).0;
    let is = |name: &str, shortest: usize| word.len() >= shortest && name.starts_with(word);
    let clears_r = is("tabulate", 2) || is("oneway", 6);
    let correlates = is("correlate", 3);
    let parsed_once = clears_r || correlates || is("count", 3) || is("summarize", 2);
    let first_r =
        (parsed_once && mentions_returns(inner_body, b'r')).then(|| session.r_returns().clone());
    let mut outcome = Ok(Flow::Normal);
    let mut any_group = false;
    let outer_later_group = session.in_later_by_group;
    for (start, end) in bounds {
        session.in_later_by_group = start > 0;
        if session.output_enabled() {
            let header = crate::commands::wrangle::by_group_header(&original, &by_vars, start);
            write_by_header(session, &header, start == 0 || !is("count", 3));
        }
        let rows: Vec<usize> = (start..end).collect();
        match original.select_rows_when_read(rows) {
            Ok(subset) => session.set_dataset(subset),
            Err(err) => {
                outcome = Err(err);
                break;
            }
        }
        let last_r = first_r
            .as_ref()
            .map(|first_r| std::mem::replace(session.r_returns_mut(), first_r.clone()));
        let result = dispatch_command(session, ctx, line_number, inner_body);
        if let Err(err) = &result {
            if clears_r {
                session.r_returns_mut().clear();
            } else if let Some(mut last_r) = last_r {
                if correlates && matches!(err.rc(), 2000 | 2001) {
                    let matrix = last_r.get_matrix("C").cloned();
                    last_r.clear();
                    last_r.set_scalar("N", StataScalar::from_f64(0.0));
                    if let Some(matrix) = matrix {
                        last_r.set_matrix("C", matrix);
                    }
                }
                *session.r_returns_mut() = last_r;
            }
        }
        match result {
            Ok(_) => any_group = true,
            Err(err) if any_group && is("stsum", 5) && matches!(err.rc(), 2000 | 2001) => {
                crate::estimation::stsum::post_empty(session);
                if !rc0 {
                    session.write_output_line("no observations");
                }
            }
            Err(err) if rc0 && err.rc() != 1 => {}
            Err(err) if matches!(err.rc(), 2000 | 2001) && !is("tabdisp", 4) => {
                if !correlates {
                    session.r_returns_mut().clear();
                }
                if session.output_enabled() {
                    session.write_output_line("no observations");
                }
            }
            Err(err) => {
                outcome = Err(err);
                break;
            }
        }
    }
    session.in_later_by_group = outer_later_group;
    session.set_dataset(original);
    session.set_by_group_context(previous);
    outcome
}

/// Run a `byable(recall)` program once per `by` group over the whole dataset: the group is
/// exposed through `_by()`, `_byindex()`, `_byn1()`, `_byn2()` and restricts `mark` /
/// `marksample`; everything else (`_N`, `count`, `summarize`) sees all observations. Those numbers
/// stay as they are at the start, while the marks follow the rows of the group when the program
/// changes the data (see [`by_groups`]).
fn run_by_recall(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    inner_body: &str,
    context: &self::expr::ByGroupContext,
    rc0: bool,
    noheader: bool,
) -> Result<Flow, SessionError> {
    let by_vars = context.by_vars().to_vec();
    let mut bounds = Vec::with_capacity(context.group_count());
    let mut row = 0;
    while let Some((start, end)) = context.group_bounds(row) {
        bounds.push((start, end));
        row = end;
    }
    let mut groups = by_groups::NumberedGroups::new(session, &bounds)?;
    let previous_ctx = session.set_by_group_context(None);
    session.enter_by_recall();
    let _positions = KeptPositions::new();
    let mut outcome = Ok(Flow::Normal);
    for (index, (start, end)) in bounds.into_iter().enumerate() {
        let (first, rows) = match groups.find(session, &by_vars, index) {
            Ok(found) => found,
            Err(err) => {
                outcome = Err(err);
                break;
            }
        };
        if !noheader && session.output_enabled() {
            let header =
                crate::commands::wrangle::by_group_header(session.dataset(), &by_vars, first);
            write_by_header(session, &header, true);
        }
        ado_spine::set_pending_by(
            session,
            ado_spine::ByCall {
                byvars: by_vars.join(" "),
                rc0,
                onecall: false,
                index: index + 1,
                last: index + 1 == context.group_count(),
                n1: start + 1,
                n2: end,
                rows: Some(rows),
            },
        );
        let result = dispatch_command(session, ctx, line_number, inner_body);
        ado_spine::clear_pending_by(session);
        match result {
            Ok(_) => {}
            Err(err) if by_goes_on_after(&err, rc0) => write_error_of_group(session, &err),
            Err(err) => {
                outcome = Err(err);
                break;
            }
        }
    }
    session.exit_by_recall();
    groups.finish(session);
    session.set_by_group_context(previous_ctx);
    outcome
}

/// Whether `by` runs the next group after `err`. Black-box Stata 19.5: always after r(2000) and
/// r(2001), no or too few observations, and the whole command then ends without an error. With
/// `rc0` after every other error as well, but not after r(1), a break.
fn by_goes_on_after(err: &SessionError, rc0: bool) -> bool {
    matches!(err.rc(), 2000 | 2001) || rc0 && err.rc() != 1
}

/// The message of a group that ended with an error, after which `by` goes on.
fn write_error_of_group(session: &mut StataSession, err: &SessionError) {
    if session.output_enabled() {
        let message = match err.rc() {
            2000 => "no observations",
            2001 => "insufficient observations",
            _ => return,
        };
        session.write_output_line(message);
    }
}

/// Print the `header` of a group below a rule. Black-box Stata 19.5: with a blank line in front,
/// which `count` has only for its first group.
fn write_by_header(session: &mut StataSession, header: &str, blank_line: bool) {
    if blank_line {
        session.write_output_line("");
    }
    let rule = "-".repeat(session.linesize());
    session.write_output_line(&rule);
    session.write_smcl(&format!("{header}\n"), false);
}

/// Conservative check for whether `body` references Stata's `e(...)` or `r(...)` namespace (e.g.
/// `if e(sample)` or `if x > e(r2)`), requiring a word boundary before the letter so option/function
/// names ending in it such as `vce(robust)` or `inrange(...)` do not disable deferred `e(sample)`.
fn mentions_returns(body: &str, namespace: u8) -> bool {
    let bytes = body.as_bytes();
    for i in 0..bytes.len() {
        if !bytes[i].eq_ignore_ascii_case(&namespace) {
            continue;
        }
        let preceded_by_ident =
            i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if preceded_by_ident {
            continue;
        }
        let mut j = i + 1;
        while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
            j += 1;
        }
        if bytes.get(j) == Some(&b'(') {
            return true;
        }
    }
    false
}

/// Return `true` if any `by` variable is missing (`.`/`.a`..`.z` or `""`) at `row`.
fn eststo_by_row_has_missing(
    ds: &crate::dataset::StataDataset,
    by_vars: &[String],
    row: usize,
) -> bool {
    use crate::{StataNum, StataValue};
    by_vars.iter().any(|name| {
        let Some(var) = ds.variable(name) else {
            return true;
        };
        match var.data().get(row) {
            Some(StataValue::Numeric(StataNum::Missing(_))) | None => true,
            Some(StataValue::Str(s)) => s.is_empty(),
            Some(StataValue::StrL(sl)) => sl.as_bytes().is_empty(),
            Some(StataValue::StrBytes(b)) => b.is_empty(),
            Some(StataValue::Numeric(StataNum::Finite(_))) => false,
        }
    })
}

/// Format the default stored-model title (`e(_estimates_title)`) produced by `by`/`bysort: eststo:`
/// in live StataNow/SE 19.5: space-joined per-`by`-variable values (value label when attached,
/// else plain numeric formatting respecting `float` precision or string; `"` stripped and
/// whitespace runs collapsed; sort-only `(var)` variables excluded).
fn eststo_by_group_title(
    ds: &crate::dataset::StataDataset,
    by_vars: &[String],
    row: usize,
) -> String {
    use crate::{StataNum, StataStorageType, StataValue};
    let mut words: Vec<String> = Vec::new();
    for name in by_vars {
        let Some(var) = ds.variable(name) else {
            continue;
        };
        let piece = match var.data().get(row) {
            Some(StataValue::Numeric(StataNum::Finite(v))) => {
                let labeled = (v.fract() == 0.0
                    && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&v))
                .then(|| {
                    var.value_label_name
                        .as_deref()
                        .and_then(|ln| ds.value_labels().get(ln))
                        .and_then(|tbl| tbl.get(&(v as i32)))
                        .cloned()
                })
                .flatten();
                if let Some(lbl) = labeled {
                    lbl
                } else if var.storage_type() == StataStorageType::Float {
                    let vf = v as f32;
                    if vf.fract() == 0.0 && vf.abs() < 1e7 {
                        format!("{}", vf as i64)
                    } else {
                        format!("{vf}")
                    }
                } else if v.fract() == 0.0 && v.abs() < 1e15 {
                    format!("{}", v as i64)
                } else {
                    format!("{v}")
                }
            }
            Some(StataValue::Numeric(StataNum::Missing(m))) => m.to_string(),
            Some(StataValue::Str(s)) => s,
            Some(StataValue::StrL(sl)) => String::from_utf8_lossy(sl.as_bytes()).into_owned(),
            Some(StataValue::StrBytes(b)) => String::from_utf8_lossy(&b).into_owned(),
            None => ".".to_string(),
        };
        let cleaned = piece.replace('"', "");
        for w in cleaned.split_whitespace() {
            words.push(w.to_string());
        }
    }
    words.join(" ")
}

/// `command` with the `if` that `by ...: eststo:` adds to select the group, when it is an `exit`
/// (also behind `xi:`, `version #:` or another `eststo:`), which that `if` turns into an error.
fn exit_with_group_if(command: &str) -> Option<String> {
    let mut body = peel_prefixes(command).1;
    while matches!(
        split_command_word(body).0,
        "xi" | "vers" | "versi" | "versio" | "version" | "eststo"
    ) {
        body = peel_prefixes(body.split_once(':')?.1).1;
    }
    let (word, rest) = split_command_word(body);
    let head = command.strip_suffix(rest)?;
    let (operand, _) = crate::commands::split_options(rest);
    matches!(word, "e" | "ex" | "exi" | "exit").then(|| format!("{head} {operand} if 1"))
}

/// Execute `eststo`, optionally supplying a default `e(_estimates_title)` from an enclosing
/// `by`/`bysort` prefix when no explicit `title(...)` option was given.
fn exec_eststo_command(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    rest: &str,
    default_title: Option<String>,
) -> Result<Flow, SessionError> {
    let (head, command) = crate::estimation::eststo::split_eststo_colon(rest);
    if command.is_none() && head.trim().eq_ignore_ascii_case("clear") {
        // Black-box: `_rc` is 0 after sets were dropped, and as it was when there were none.
        let any = !crate::estimation::eststo::eststo_names(session).is_empty();
        crate::estimation::eststo::eststo_clear(session)?;
        if any {
            session.set_last_rc(0);
        }
        return Ok(Flow::Normal);
    }
    let mut spec = crate::estimation::eststo::parse_eststo_head(head)?;
    let by_group = default_title.is_some();
    if spec.title.is_none() {
        spec.title = default_title.filter(|t| !t.is_empty());
    }
    if let Some(command) = command {
        let in_group = by_group.then(|| exit_with_group_if(command)).flatten();
        let command = in_group.as_deref().unwrap_or(command);
        let flow = control_flow::keep_else_state(session, |session| {
            execute_expanded(session, ctx, line_number, command)
        })?;
        match flow {
            Flow::Normal => {}
            // Only `if exp exit` is left under `by`, where Stata takes that `if` for a qualifier.
            Flow::Exit(_) if by_group => {
                return Err(SessionError::runtime(100, "varlist required"));
            }
            // Black-box Stata 19.5: `eststo` is a program, so a clean `exit` ends only that, before
            // it stores anything. It leaves `_rc` at 0, whatever the command captured.
            Flow::Exit(0) => {
                session.set_last_rc(0);
                return Ok(Flow::Normal);
            }
            _ => return Ok(flow),
        }
    }
    crate::estimation::eststo::eststo_store(session, &spec)?;
    session.set_last_rc(0);
    Ok(Flow::Normal)
}

/// Run a command once per `by` group over the whole dataset with every other group's rows
/// restricted out of the command's `if`/`in` sample via contiguous `RowRestriction::Range`
/// (zero per-group `Vec<bool>` allocation); results are left from the last group.
fn run_by_masked(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    cmd_lower: &str,
    inner_body: &str,
    context: &self::expr::ByGroupContext,
    rc0: bool,
) -> Result<Flow, SessionError> {
    let is_eststo = cmd_lower == "eststo";
    let eststo_rest = if is_eststo {
        let (_, rest) = split_command_word(inner_body);
        let (head, command) = crate::estimation::eststo::split_eststo_colon(rest);
        if command.is_none() {
            return Err(SessionError::runtime(
                190,
                "eststo without colon may not be combined with by",
            ));
        }
        // Validate head options up front so invalid/unimplemented options (e.g. `missing`,
        // `notitle`) fail consistently even when all `by` groups are missing.
        let _ = crate::estimation::eststo::parse_eststo_head(head)?;
        Some(rest)
    } else {
        None
    };
    let by_vars = context.by_vars().to_vec();
    let mut bounds = Vec::with_capacity(context.group_count());
    let mut row = 0;
    while let Some((start, end)) = context.group_bounds(row) {
        bounds.push((start, end));
        row = end;
    }
    let previous_ctx = session.set_by_group_context(None);
    // Defer full-length `e(sample)` boolean-mask materialization until loop exit when running
    // native `regress` or `xtreg` (unless the command itself references `e(sample)`), eliminating
    // the last `O(G × N)` allocation while preserving exact `e(sample)` on normal exit,
    // `r(2000)`/`r(2001)`, `rc0`, and early-error exit.
    let defer = matches!(
        cmd_lower,
        "reg" | "regr" | "regre" | "regres" | "regress" | "_regress" | "xtreg"
    ) && !mentions_returns(inner_body, b'e');
    let previous_defer = session.set_defer_esample(defer);
    let mut outcome = Ok(Flow::Normal);
    let mut eststo_group_idx = 0usize;
    for (start, end) in bounds {
        if is_eststo && eststo_by_row_has_missing(session.dataset(), &by_vars, start) {
            continue;
        }
        eststo_group_idx += 1;
        if session.output_enabled() {
            let header =
                crate::commands::wrangle::by_group_header(session.dataset(), &by_vars, start);
            write_by_header(session, &header, true);
        }
        let by_title = eststo_rest.is_some().then(|| {
            let t = eststo_by_group_title(session.dataset(), &by_vars, start);
            if t.is_empty() {
                eststo_group_idx.to_string()
            } else {
                t
            }
        });
        let previous =
            session.set_row_restriction(Some(crate::session::RowRestriction::Range(start..end)));
        let result = if let Some(rest) = eststo_rest {
            exec_eststo_command(session, ctx, line_number, rest, by_title)
        } else {
            let outer = std::mem::replace(&mut session.in_by_group, true);
            let result = dispatch_command(session, ctx, line_number, inner_body);
            session.in_by_group = outer;
            result
        };
        session.set_row_restriction(previous);
        match result {
            Ok(_) => {}
            // Black-box Stata 19.5: a group whose sample is empty or too small (r(2000),
            // r(2001)) is skipped and the remaining groups still run (overall rc 0); the
            // command's own failure semantics decide which `e()` survives.
            // `eststo` is a program that captures the command it runs, which leaves `_rc` behind.
            Err(err) if by_goes_on_after(&err, rc0) => {
                if is_eststo {
                    session.set_last_rc(err.rc());
                } else {
                    write_error_of_group(session, &err);
                }
            }
            Err(err) => {
                outcome = Err(err);
                break;
            }
        }
    }
    session.set_defer_esample(previous_defer);
    session.materialize_deferred_esample();
    session.set_by_group_context(previous_ctx);
    outcome
}

/// Execute `f` with TS-operated varlist tokens (`d.x`, `L(1/2).x`, `L.x*`, `L.(x y)`, `d.abbr`)
/// rewritten to canonical temporary columns materialized for the duration of the command.
pub(crate) fn run_with_ts_varlist(
    session: &mut StataSession,
    rest: &str,
    data_unchanged: bool,
    numeric_only_wildcards: bool,
    f: impl FnOnce(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    match crate::dataset::ts_ops::rewrite_ts_varlist(
        session.dataset(),
        rest,
        numeric_only_wildcards,
    )? {
        Some((rewritten, terms)) => {
            crate::dataset::ts_ops::with_ts_columns(session, data_unchanged, |session| {
                crate::dataset::ts_ops::materialize_ts_columns(session, &terms)?;
                f(session, &rewritten)
            })
        }
        None => f(session, rest),
    }
}

/// Time-series terms (`L.x`, `LD.y`, `L.g`) referenced by the active model's depvar and design.
fn active_estimation_ts_terms(session: &StataSession) -> Vec<String> {
    let Some(est) = session.active_estimation() else {
        return Vec::new();
    };
    let mut terms = vec![est.depvar.clone()];
    for col in &est.design.columns {
        for comp in &col.components {
            match comp {
                crate::estimation::factor::FittedComponent::Continuous { var, .. }
                | crate::estimation::factor::FittedComponent::FactorLevel { var, .. } => {
                    terms.push(var.clone());
                }
                crate::estimation::factor::FittedComponent::Constant => {}
            }
        }
    }
    terms.retain(|name| crate::dataset::ts_ops::is_ts_column_name(name));
    terms.dedup();
    terms
}

/// Community (non-built-in) commands that have a native Rustata fast path.
/// Built-in Stata base commands always stay native; community commands honor
/// [`crate::session::CommunityDispatchPolicy`] so project-local `adopath ++` packages
/// (or `--prefer-ado` installs) take precedence over native fast paths.
fn is_native_community_command(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "reghdfe"
            | "ivreg2"
            | "ivreghdfe"
            | "ppmlhdfe"
            | "estout"
            | "esttab"
            | "eststo"
            | "estadd"
            | "estpost"
            | "outreg2"
            | "outreg"
            | "frmttable"
            | "xtivreg2"
            | "condivreg"
            | "avar"
            | "binscatter"
            | "rdrobust"
            | "rdbwselect"
            | "rdplot"
            | "coefplot"
            | "addplot"
            | "grc1leg"
            | "grc1leg2"
            | "shp2dta"
            | "spmap"
            | "ineqdeco"
            | "ranktest"
    ) || crate::commands::gtools::is_gtools_command(cmd_lower)
        || crate::commands::community_helpers::is_community_helper(cmd_lower)
}

/// Community commands whose real third-party `.ado` files depend on opaque binary `.mlib`
/// libraries (`avar`, `ivreghdfe` -> `livreg2.mlib`), undocumented Stata graphics commands
/// (`coefplot`, `addplot`, `grc1leg`, `grc1leg2`), old undocumented table and test commands
/// (`outreg2`, `condivreg`), or vector/matrix Mata string functions not yet in `rustata-mata`
/// (`estout` family -> elementwise `substr()` on string matrices, `r(3204)`) that Rustata
/// explicitly replaces natively (e.g. native `outreg2` writes `outreg2.pref` next to a
/// project-bundled `outreg2.ado`). Under `Auto`, these stay native unless the user explicitly
/// opts into `--prefer-ado` (`set rustata_prefer_ado on`) or defines an in-memory `program define`.
fn is_native_replacement_only_in_auto(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "coefplot"
            | "addplot"
            | "grc1leg"
            | "grc1leg2"
            | "estout"
            | "esttab"
            | "eststo"
            | "estadd"
            | "estpost"
            | "outreg2"
            | "outreg"
            | "frmttable"
            | "condivreg"
            | "avar"
            | "ivreghdfe"
            | "cem"
            | "spmap"
    )
}

/// Decide whether the native Rustata fast path (`Ok(true)`) or a user / disk `.ado` program
/// (`Ok(false)`) should handle community command `cmd_word`.
///
/// Whenever `Ok(false)` is returned, `session.program(cmd_word)` is already populated (either an
/// explicit in-memory `program define` or freshly autoloaded from `adopath`).
fn resolve_community_dispatch(
    session: &mut StataSession,
    cmd_word: &str,
    cmd_lower: &str,
) -> Result<bool, SessionError> {
    use crate::session::CommunityDispatchPolicy;

    // An explicit in-memory `program define <cmd>` (not autoloaded from disk) always shadows
    // community commands, matching Stata's own program lookup order.
    if session.program(cmd_word).is_some() && session.ado_provenance(cmd_word).is_none() {
        return Ok(false);
    }

    let is_helper = crate::commands::community_helpers::is_community_helper(cmd_lower);
    match session.community_dispatch_policy() {
        CommunityDispatchPolicy::PreferNative => {
            if let Some(local_path) = ado_loader::find_non_stub_ado_path(
                session,
                cmd_word,
                ado_loader::AdoSearchScope::ProjectLocal,
            ) && session.record_shadowed_local_ado_warning(cmd_word, local_path.clone())
            {
                session.write_output_line(&format!(
                    "note: native Rustata {cmd_word} forced (--prefer-native), shadowing local ado {}",
                    local_path.display()
                ));
            }
            Ok(true)
        }
        CommunityDispatchPolicy::PreferAdo => {
            if session.program(cmd_word).is_some() {
                return Ok(false);
            }
            if ado_loader::try_autoload_scoped(
                session,
                cmd_word,
                ado_loader::AdoSearchScope::All,
                true,
            )? {
                return Ok(false);
            }
            Ok(true)
        }
        CommunityDispatchPolicy::Auto => {
            if is_native_replacement_only_in_auto(cmd_lower) {
                if session.ado_provenance(cmd_word).is_some() {
                    let _ = session.drop_program(cmd_word);
                }
                if let Some(local_path) = ado_loader::find_non_stub_ado_path(
                    session,
                    cmd_word,
                    ado_loader::AdoSearchScope::ProjectLocal,
                ) && session.record_shadowed_local_ado_warning(cmd_word, local_path.clone())
                {
                    session.write_output_line(&format!(
                        "note: native Rustata {cmd_word} used in auto mode, shadowing local ado {} (use --prefer-ado to force disk ado)",
                        local_path.display()
                    ));
                }
                return Ok(true);
            }
            let scope = if is_helper {
                // Native SSC helpers defer to any installed non-stub `.ado`.
                ado_loader::AdoSearchScope::All
            } else {
                // Native fast paths yield to project-local / explicitly prepended `.ado` files
                // (ahead of `PLUS`) while staying native over standard `PLUS` installs.
                ado_loader::AdoSearchScope::ProjectLocal
            };
            if let Some(prov) = session.ado_provenance(cmd_word) {
                if is_helper || prov.project_local {
                    return Ok(false);
                }
                // Previously autoloaded from `PLUS`/`OLDPLACE` under `--prefer-ado`, now back in
                // `Auto`: drop the stale cached entry so a local override can load or native runs.
                let _ = session.drop_program(cmd_word);
            }
            if ado_loader::try_autoload_scoped(session, cmd_word, scope, true)? {
                return Ok(false);
            }
            Ok(true)
        }
    }
}

/// Whether `word` runs a program of the user and not a command of Rustata. Reads it from its file if
/// it is not in memory yet.
pub(crate) fn is_own_program(session: &mut StataSession, word: &str) -> Result<bool, SessionError> {
    let lower = word.to_ascii_lowercase();
    if is_native_community_command(&lower) {
        return Ok(!resolve_community_dispatch(session, word, &lower)?);
    }
    if is_builtin_command(word) {
        return Ok(false);
    }
    Ok(session.program(word).is_some() || ado_loader::try_autoload(session, word)?)
}

fn dispatch_command(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    body: &str,
) -> Result<Flow, SessionError> {
    let has_own_dates = session.has_old_dates() && expr_ext::reads_own_dates(session, body);
    if has_own_dates {
        session.replace_own_dates(true);
    }
    let result = if session.is_watched() {
        repetitions::watched_command(session, body, |session| {
            run_command(session, ctx, line_number, body)
        })
    } else {
        run_command(session, ctx, line_number, body)
    };
    if has_own_dates {
        session.replace_own_dates(false);
    }
    // What Rustata does not support changes nothing.
    if let Err(stop) = &result
        && !matches!(stop, SessionError::NotImplemented { .. })
    {
        forget_results_of_test(session, body);
    }
    failed_command::note(session, body, &result);
    result
}

/// Black-box Stata 19.5: a small test or `estpost` that stops leaves nothing in `r()`, for any
/// reason. Otherwise `capture ttest ...` would hand on the `r(p)` of the test before.
fn forget_results_of_test(session: &mut StataSession, body: &str) {
    let (word, _) = split_command_word(body);
    let is_test = matches!(
        word,
        "bitest"
            | "bitesti"
            | "estpost"
            | "kwallis"
            | "median"
            | "oneway"
            | "prtest"
            | "prtesti"
            | "ranksum"
            | "robvar"
            | "sdtest"
            | "sdtesti"
            | "signrank"
            | "signtest"
            | "ttest"
            | "ttesti"
    );
    let is_program = visible_program(session, word).is_some() && !is_builtin_command(word);
    if is_test && !is_program {
        session.r_returns_mut().clear();
    }
}

/// Runs a command with the text behind its name.
type BuiltIn = fn(&mut StataSession, &str) -> Result<(), SessionError>;

/// The function of `word`, if it is one of the small commands that programs repeat most. All of them
/// are built into Stata, so no program takes their place, and need nothing but their text: a loop
/// looks for them once.
fn built_in(word: &str) -> Option<BuiltIn> {
    let is = |full: &str, shortest: usize| word.len() >= shortest && full.starts_with(word);
    let run: BuiltIn = match word.as_bytes().first()? {
        b'a' if word == "args" => control_flow::exec_args,
        b'a' if is("assert", 2) => crate::commands::data::exec_assert,
        b'c' if word == "c_local" => {
            |session, rest| exec_macro_assignment_to(session, MacroTarget::CallerLocal, rest)
        }
        b'c' if word == "cd" => exec_cd,
        b'c' if word == "char" => crate::commands::data::exec_char,
        b'c' if is("confirm", 4) => ado_loader::exec_confirm,
        b'd' if is("display", 2) => exec_display_command,
        b'e' if is("ereturn", 4) => {
            |session, rest| exec_return_command(session, ReturnTarget::E, rest)
        }
        b'f' if word == "file" => exec_file_command,
        b'g' if is("global", 2) => {
            |session, rest| exec_macro_assignment_to(session, MacroTarget::Global, rest)
        }
        b'g' if word == "gettoken" => ado_loader::exec_gettoken,
        b'l' if is("local", 3) => {
            |session, rest| exec_macro_assignment_to(session, MacroTarget::Local, rest)
        }
        b'm' if word == "mark" => ado_loader::exec_mark,
        b'm' if word == "markout" => ado_loader::exec_markout,
        b'm' if word == "marksample" => ado_loader::exec_marksample,
        b'm' if is("matrix", 3) => crate::estimation::postest::exec_matrix,
        b'p' if word == "post" => crate::commands::data_glue::exec_post,
        b'r' if word == "replace" => crate::commands::data::exec_replace,
        b'r' if is("return", 3) => {
            |session, rest| exec_return_command(session, ReturnTarget::R, rest)
        }
        b's' if is("scalar", 3) => exec_scalar_command,
        b's' if word == "set" => exec_set_command,
        b's' if is("sreturn", 4) => {
            |session, rest| exec_return_command(session, ReturnTarget::S, rest)
        }
        b's' if word == "syntax" => exec_syntax,
        b't' if word == "tempfile" => {
            |session, rest| macros::exec_temp_command(session, macros::TempKind::File, rest)
        }
        b't' if word == "tempname" => {
            |session, rest| macros::exec_temp_command(session, macros::TempKind::Name, rest)
        }
        b't' if word == "tempvar" => {
            |session, rest| macros::exec_temp_command(session, macros::TempKind::Var, rest)
        }
        b't' if word == "timer" => crate::mata_host::exec_timer,
        b't' if is("tokenize", 5) => ado_loader::exec_tokenize,
        _ => return None,
    };
    Some(run)
}

fn run_command(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    body: &str,
) -> Result<Flow, SessionError> {
    let (cmd_word, rest) = split_command_word(body);
    let mut lower_buf = [0u8; 32];
    let lower_owned;
    let has_upper = cmd_word.bytes().any(|b| b.is_ascii_uppercase());
    let cmd_lower: &str = if !has_upper {
        cmd_word
    } else if cmd_word.len() <= lower_buf.len() {
        for (dst, &b) in lower_buf.iter_mut().zip(cmd_word.as_bytes()) {
            *dst = b.to_ascii_lowercase();
        }
        // Lowercasing ASCII bytes preserves UTF-8 validity.
        std::str::from_utf8(&lower_buf[..cmd_word.len()]).expect("valid utf8")
    } else {
        lower_owned = cmd_word.to_ascii_lowercase();
        lower_owned.as_str()
    };
    crate::commands::set_thread_varabbrev(session.varabbrev());
    crate::estimation::factor::set_thread_user_version(session.user_version_num());

    // Programs run before weight-clause stripping and native dispatch, so they see an unmodified
    // `` `0' `` on their first call. Community commands honor `CommunityDispatchPolicy`. Stata
    // command names are case-sensitive and every built-in is lowercase, so a command word with
    // uppercase letters names a program (typically a private `.ado` subprogram such as `Display`).
    let runs_program = if !has_upper && is_native_community_command(cmd_lower) {
        !resolve_community_dispatch(session, cmd_word, cmd_lower)?
    } else {
        visible_program(session, cmd_word).is_some() && !is_builtin_command(cmd_word)
    };
    if runs_program && let Some((program, file_key)) = lookup_program(session, cmd_word) {
        exec_program_body(session, &program, rest, ctx.depth, file_key)?;
        return Ok(Flow::Normal);
    }
    // Black-box Stata 19.5: an empty weight clause (`[]`, `[ ]`) of a built-in command means no
    // weight (`count []`, `regress y x [] if x > 2`); a user program still sees it in `0`.
    let program_args = rest;
    let stripped_rest;
    let mut rest_was_stripped = false;
    let rest = if rest.contains('[')
        && cmd_word != "getmata"
        && !is_free_text_command(cmd_lower)
        && let Some(stripped) = crate::estimation::sample::strip_empty_weight_clauses(rest)
    {
        stripped_rest = stripped;
        rest_was_stripped = true;
        stripped_rest.as_str()
    } else {
        rest
    };
    let stripped_body;
    let body = if !rest_was_stripped {
        body
    } else {
        stripped_body = format!("{cmd_word} {rest}");
        stripped_body.as_str()
    };

    // `if(` without a blank: the command word is `if(...)...`, yet Stata 19.5 still reads the
    // line as the single-line `if exp command` (`if(1) scalar x = 7` runs, `if(0) ...` skips;
    // `if(1)scalar x = 7` is r(133)). Command names are case-sensitive: `IF(1)` is r(199).
    if cmd_word == "if" && rest.starts_with('(') {
        let condition_and_command = &body.trim_start()["if".len()..];
        return control_flow::exec_if_line(session, ctx, line_number, condition_and_command);
    }
    // `syntax[...]` without a blank between `syntax` and `[` is valid Stata 19.5.
    if let Some(after_syntax) = cmd_word.strip_prefix("syntax")
        && after_syntax.starts_with('[')
    {
        let spec_rest = &body.trim_start()["syntax".len()..];
        exec_syntax(session, spec_rest)?;
        return Ok(Flow::Normal);
    }

    // Black-box Stata 19.5: native commands with standard `[if] [in] [weight] [, options]` grammar
    // accept trailing commas (`, cluster(id),`, `,,`) and post-option qualifiers (`, opts, if ...`,
    // `, opts, [aw=w]`, `, opts, if ..., moreopts`). Community disk `.ado` commands and user
    // programs already returned above and see raw `rest`.
    let relocated_rest;
    let rest = if !has_upper && rest.contains(',') && supports_post_option_relocation(cmd_lower) {
        match relocate_clauses(rest, cmd_lower)? {
            Cow::Borrowed(s) => s,
            Cow::Owned(s) => {
                relocated_rest = s;
                relocated_rest.as_str()
            }
        }
    } else {
        rest
    };

    if !has_upper && rest.contains('[') {
        let mut run = |session: &mut StataSession, rest: &str| {
            let body = format!("{cmd_word} {rest}");
            dispatch_command(session, ctx, line_number, &body).map(|_| ())
        };
        if crate::estimation::sample::run_with_drawn_weight(session, cmd_lower, rest, &mut run)? {
            return Ok(Flow::Normal);
        }
    }
    if !has_upper
        && let Some(call) =
            crate::estimation::bootstrap::vce_bootstrap(session, cmd_lower, rest, program_args)?
    {
        let run = |session: &mut StataSession, cmd: &str| {
            session.in_vce_bootstrap = true;
            let result = execute_expanded(session, ctx, line_number, cmd);
            session.in_vce_bootstrap = false;
            result.map(|_| ())
        };
        crate::estimation::bootstrap::run_bootstrap(session, call, &run)?;
        return Ok(Flow::Normal);
    }

    let words = CommandWords {
        cmd_word,
        cmd_lower,
        has_upper,
        rest,
        program_args,
    };
    let run = |session: &mut StataSession| run_own_command(session, ctx, line_number, body, words);
    if !has_upper && let Some(kind) = kept_fits::may_be_kept(session, cmd_lower, rest) {
        return kept_fits::run(session, body, kind, run);
    }
    run(session)
}

/// The words of a command: its name, also in lower case, and what follows.
#[derive(Clone, Copy)]
struct CommandWords<'a> {
    cmd_word: &'a str,
    cmd_lower: &'a str,
    has_upper: bool,
    rest: &'a str,
    /// The text for a program, which sees it as it was typed.
    program_args: &'a str,
}

/// Runs a command that no program of the user has taken the place of.
fn run_own_command(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    body: &str,
    words: CommandWords<'_>,
) -> Result<Flow, SessionError> {
    let CommandWords {
        cmd_word,
        cmd_lower,
        has_upper,
        rest,
        program_args,
    } = words;
    if let Some(run) = built_in(cmd_lower) {
        run(session, rest)?;
        return Ok(Flow::Normal);
    }
    match cmd_lower {
        "ma" | "mac" | "macr" | "macro" => {
            let trimmed = rest.trim();
            let (sub, args) = trimmed
                .split_once(char::is_whitespace)
                .map_or((trimmed, ""), |(s, a)| (s, a.trim()));
            if matches!(
                sub.to_ascii_lowercase().as_str(),
                "define" | "defin" | "defi" | "def" | "de"
            ) {
                if args.is_empty() {
                    return Err(SessionError::syntax("macro define requires a macro name"));
                }
                if let Some(local_rest) = args.strip_prefix('_') {
                    exec_macro_assignment_to(session, MacroTarget::Local, local_rest)?;
                } else {
                    exec_macro_assignment_to(session, MacroTarget::Global, args)?;
                }
            } else {
                macros::exec_macro_command(session, rest)?;
            }
        }
        "pr" | "pro" | "prog" | "progr" | "progra" | "program" if cmd_word == cmd_lower => {
            exec_program_command(session, ctx, rest)?
        }
        "vers" | "versi" | "versio" | "version" if cmd_word == cmd_lower => {
            let ver = rest.trim();
            // `version #: command` runs the command under that version only.
            if let Some(colon) = find_top_level_colon(ver) {
                return with_version(session, ctx, ver[..colon].trim(), |session| {
                    execute_expanded(session, ctx, line_number, &ver[colon + 1..])
                });
            }
            if !ver.is_empty() {
                set_version(session, ctx, ver)?;
            }
        }
        "novarabbrev" | "varabbrev" => {
            let cmd = rest.trim().strip_prefix(':').unwrap_or(rest).trim();
            if cmd.is_empty() {
                return Err(SessionError::syntax(format!(
                    "{cmd_lower}: command required"
                )));
            }
            let saved = session.varabbrev();
            session.set_varabbrev(cmd_lower == "varabbrev");
            let result = execute_expanded(session, ctx, line_number, cmd);
            session.set_varabbrev(saved);
            return result;
        }
        "clear" => {
            crate::commands::data::exec_clear(session, rest)?;
            if matches!(rest.trim().to_ascii_lowercase().as_str(), "all" | "*") {
                session.ado_spine_mut().clear_all();
                session.margins_runs.clear();
                // Black-box Stata 19.5: of the forms of `clear` only this one closes files.
                session.close_all_file_handles();
            }
        }
        "log" => crate::commands::io::exec_log(session, rest)?,
        "u" | "us" | "use" => {
            // `use ..., replace` loads like `use ..., clear` (black-box verified).
            let rest = ado_support::rename_option(rest, &["replace"], Some("clear"));
            crate::commands::io::exec_use(session, &rest)?;
        }
        "sa" | "sav" | "save" => crate::commands::io::exec_save(session, rest)?,
        "inf" | "infi" | "infil" | "infile" => crate::commands::io::exec_infile(session, rest)?,
        "infix" => crate::commands::io::exec_infix(session, rest)?,
        "imp" | "impo" | "impor" | "import" => {
            let (sub, tail) = split_first_word(rest);
            let sub_lower = sub.to_ascii_lowercase();
            if matches!(
                sub_lower.as_str(),
                "del" | "deli" | "delim" | "delimi" | "delimit" | "delimite" | "delimited"
            ) {
                crate::commands::io::exec_import_delimited(session, tail)?;
                return Ok(Flow::Normal);
            }
            if matches!(sub_lower.as_str(), "exc" | "exce" | "excel") {
                crate::commands::excel::exec_import_excel(session, tail)?;
                return Ok(Flow::Normal);
            }
            if sub == "spss" {
                crate::commands::spss::exec_import_spss(session, tail)?;
                return Ok(Flow::Normal);
            }
            return Err(SessionError::not_implemented(format!("import {sub_lower}")));
        }
        "exp" | "expo" | "expor" | "export" => {
            let (sub, tail) = split_first_word(rest);
            let sub_lower = sub.to_ascii_lowercase();
            if matches!(
                sub_lower.as_str(),
                "del" | "deli" | "delim" | "delimi" | "delimit" | "delimite" | "delimited"
            ) {
                crate::commands::io::exec_export_delimited(session, tail)?;
                return Ok(Flow::Normal);
            }
            if matches!(sub_lower.as_str(), "exc" | "exce" | "excel") {
                crate::commands::excel::exec_export_excel(session, tail)?;
                return Ok(Flow::Normal);
            }
            return Err(SessionError::not_implemented(format!("export {sub_lower}")));
        }
        "g" | "ge" | "gen" | "gene" | "gener" | "genera" | "generat" | "generate" => {
            crate::commands::data::exec_generate(session, rest)?
        }
        "drop" | "keep" => {
            let (n_vars, n_obs) = (session.dataset().n_vars(), session.dataset().n_obs());
            let sample = session.e_sample().is_some();
            let (varlist, ..) =
                crate::commands::extract_if_in(crate::commands::split_options(rest).0)?;
            // Black-box Stata 19.5: `by` does not run the command without observations, and it
            // refuses a list of variables.
            if session.by_group_context().is_some() {
                if n_obs == 0 {
                    return Ok(Flow::Normal);
                }
                if !matches!(varlist.as_str(), "" | "_all") {
                    crate::commands::resolve_varlist(session.dataset(), &varlist, false)?;
                    return Err(SessionError::syntax("varlist not allowed under by"));
                }
            }
            if cmd_lower == "drop" {
                crate::commands::data::exec_drop(session, rest)?;
            } else {
                crate::commands::data::exec_keep(session, rest)?;
            }
            if session.version_num() <= 15.0 {
                return Ok(Flow::Normal);
            }
            // From version 15.1 on, `r()` holds only the number of dropped observations (`if` or
            // `in`) or variables; to `drop _all`, `e(sample)` is one more.
            let (name, dropped) = if varlist.is_empty() {
                ("N_drop", n_obs - session.dataset().n_obs())
            } else {
                let all = cmd_lower == "drop" && varlist == "_all";
                let sample = usize::from(all && sample);
                ("k_drop", n_vars - session.dataset().n_vars() + sample)
            };
            let r = session.r_returns_mut();
            r.clear();
            r.set_scalar(name, StataScalar::from_f64(dropped as f64));
        }
        "ren" | "rena" | "renam" | "rename" => crate::commands::data::exec_rename(session, rest)?,
        "so" | "sor" | "sort" => crate::commands::data::exec_sort(session, rest)?,
        "tsset" | "tset" => crate::commands::panel::exec_tsset(session, rest)?,
        "xtset" => crate::commands::panel::exec_xtset(session, rest)?,
        "iis" => crate::commands::panel::exec_iis(session, rest)?,
        "tis" => crate::commands::panel::exec_tis(session, rest)?,
        "xtsum" => crate::commands::panel::exec_xtsum(session, rest)?,
        "xtdes" | "xtdesc" | "xtdescr" | "xtdescri" | "xtdescrib" | "xtdescribe" => {
            crate::commands::panel::exec_xtdescribe(session, rest)?
        }
        "dfuller" => run_with_ts_varlist(
            session,
            rest,
            true,
            true,
            crate::commands::panel::exec_dfuller,
        )?,
        "ranksum" => crate::commands::nonparam::exec_ranksum(session, rest)?,
        "kwallis" => crate::commands::nonparam::exec_kwallis(session, rest)?,
        "median" => crate::commands::nonparam::exec_median(session, rest)?,
        "spearman" => crate::commands::nonparam::exec_spearman(session, rest)?,
        "prtest" => crate::commands::nonparam::exec_prtest(session, rest)?,
        "power" if cmd_word == "power" => crate::commands::stats::exec_power(session, rest)?,
        "sep" | "sepa" | "separ" | "separa" | "separat" | "separate" => {
            crate::commands::wrangle::exec_separate(session, rest)?
        }
        "stack" => crate::commands::wrangle::exec_stack(session, rest)?,
        "prtesti" => crate::commands::nonparam::exec_prtesti(session, rest)?,
        "bitest" => crate::commands::nonparam::exec_bitest(session, rest)?,
        "bitesti" => crate::commands::nonparam::exec_bitesti(session, rest)?,
        "ci" => crate::commands::nonparam::exec_ci(session, rest)?,
        "means" | "ameans" | "gmeans" | "hmeans" => {
            crate::commands::nonparam::exec_ameans(session, rest)?
        }
        "swilk" => crate::commands::nonparam::exec_swilk(session, rest)?,
        "putexcel" => crate::commands::excel::exec_putexcel(session, rest)?,
        "vif" => with_fit_as_regress_cmd(session, |session| {
            crate::estimation::estat::exec_vif(session, rest)
        })?,
        "hettest" => with_fit_as_regress_cmd(session, |session| {
            crate::estimation::estat::exec_hettest(session, rest)
        })?,
        "dfbeta" => keeping_changed_flag(session, |session| {
            with_fit_as_regress_cmd(session, |session| {
                crate::estimation::estat::exec_dfbeta(session, rest)
            })
        })?,
        "avplot" => crate::estimation::estat::exec_avplot(session, rest, false)?,
        "avplots" => crate::estimation::estat::exec_avplot(session, rest, true)?,
        "corrgram" => run_with_ts_varlist(
            session,
            rest,
            true,
            true,
            crate::estimation::timeseries::exec_corrgram,
        )?,
        "varsoc" => crate::estimation::timeseries::exec_varsoc(session, rest)?,
        "var" if session.program("var").is_none() => {
            crate::estimation::timeseries::exec_var(session, rest)?
        }
        "vargranger" => crate::estimation::timeseries::exec_vargranger(session, rest)?,
        "vecrank" => crate::estimation::timeseries::exec_vecrank(session, rest)?,
        "xtunitroot" => crate::estimation::timeseries::exec_xtunitroot(session, rest)?,
        "_crcslbl" => exec_crcslbl(session, rest)?,
        "lrtest" => crate::estimation::estimates::exec_lrtest(session, rest)?,
        "putmata" => crate::mata_host::exec_putmata(session, rest)?,
        "getmata" if cmd_word == "getmata" => crate::mata_host::exec_getmata(session, rest)?,
        "eststo" if cmd_word == "eststo" => {
            return exec_eststo_command(session, ctx, line_number, rest, None);
        }
        "estadd" => crate::estimation::eststo::exec_estadd(session, rest)?,
        "mean" => crate::estimation::mean::exec_mean(session, rest)?,
        "total" => crate::estimation::mean::exec_total(session, rest)?,
        "prop" | "propo" | "propor" | "proport" | "proporti" | "proportio" | "proportion" => {
            crate::estimation::mean::exec_proportion(session, rest)?
        }
        "pca" if session.program("pca").is_none() => {
            crate::estimation::pca::exec_pca(session, rest)?
        }
        "alpha" if session.program("alpha").is_none() => {
            crate::estimation::psychometrics::exec_alpha(session, rest)?
        }
        "fac" | "fact" | "facto" | "factor" if session.program("factor").is_none() => {
            crate::estimation::psychometrics::exec_factor(session, rest)?
        }
        "rot" | "rota" | "rotat" | "rotate" if session.program("rotate").is_none() => {
            crate::estimation::psychometrics::exec_rotate(session, rest)?
        }
        "ineqdeco" => crate::commands::ineqdeco::exec_ineqdeco(session, rest)?,
        "estpost" => crate::estimation::estpost::exec_estpost(session, rest)?,
        "levelsof" | "levels" => crate::commands::inspect::exec_levelsof(session, rest)?,
        "cou" | "coun" | "count" => crate::commands::inspect::exec_count(session, rest)?,
        "su" | "sum" | "summ" | "summa" | "summar" | "summari" | "summariz" | "summarize" => {
            run_with_ts_varlist(session, rest, true, false, |session, rest| {
                if crate::commands::vars_egen::summarize_needs_extended(rest) {
                    crate::commands::vars_egen::exec_summarize_extended(session, rest)
                } else {
                    crate::commands::inspect::exec_summarize(session, rest)
                }
            })?
        }
        "order" | "form" | "forma" | "format" | "compress" | "recast"
            if session.program(cmd_lower).is_none() =>
        {
            crate::commands::vars_egen::exec_vars_command(session, cmd_lower, rest)?
        }
        "d" | "de" | "des" | "desc" | "descr" | "descri" | "describ" | "describe" => {
            crate::commands::inspect::exec_describe(session, rest)?
        }
        "l" | "li" | "lis" | "list" => {
            run_with_ts_varlist(
                session,
                rest,
                true,
                false,
                crate::commands::inspect::exec_list,
            )?;
        }
        "reg" | "regr" | "regre" | "regres" | "regress" | "_regress" => {
            // Black-box Stata 19.5: under `by:`/`bysort:`, top-level `(...)` in `regress` is a
            // plain variable group (not legacy IV). `run_by_masked` is the sole caller that sets
            // `row_restriction`, so direct calls, `svy:`, `xi:`, `bootstrap:`, `statsby:`, and
            // `rolling:` still enforce the standalone-group guard.
            if session.row_restriction().is_none() {
                reject_regress_standalone_paren_groups(rest)?;
            }
            crate::estimation::ols_direct::exec_regress(session, rest)?;
        }
        "areg" => crate::estimation::areg::exec_areg(session, rest)?,
        "reghdfe" => crate::estimation::reghdfe::exec_reghdfe(session, rest)?,
        "ivreg2" => crate::estimation::iv::exec_ivreg2(session, rest)?,
        "ivreghdfe" => crate::estimation::iv::exec_ivreghdfe(session, rest)?,
        "ppmlhdfe" => crate::estimation::glm::exec_ppmlhdfe(session, rest)?,
        "fit" if cmd_word == "fit" => {
            let (main_part, _) = crate::commands::split_options(rest);
            if main_part.trim().is_empty() && session.e_returns().get_macro("cmd") != Some("fit") {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
            crate::estimation::ols_direct::exec_regress(session, rest)?;
            session.e_returns_mut().set_macro("cmd", "fit");
        }
        "logi" if cmd_word == "logi" => crate::estimation::glm::exec_logit(session, rest)?,
        "logit" => crate::estimation::glm::exec_logit(session, rest)?,
        "logistic" => crate::estimation::glm::exec_logistic(session, rest)?,
        "olo" | "olog" | "ologi" if cmd_word == cmd_lower => {
            crate::estimation::discrete::exec_ologit(session, rest)?
        }
        "ologit" => crate::estimation::discrete::exec_ologit(session, rest)?,
        "opr" | "opro" | "oprob" | "oprobi" if cmd_word == cmd_lower => {
            crate::estimation::discrete::exec_oprobit(session, rest)?
        }
        "oprobit" => crate::estimation::discrete::exec_oprobit(session, rest)?,
        "mlog" | "mlogi" if cmd_word == cmd_lower => {
            crate::estimation::discrete::exec_mlogit(session, rest)?
        }
        "mlogit" => crate::estimation::discrete::exec_mlogit(session, rest)?,
        "poisson" => crate::estimation::glm_count::exec_poisson(session, rest)?,
        "glm" => crate::estimation::glm_count::exec_glm(session, rest)?,
        "estat" => {
            if session.e_returns().get_macro("cmd") == Some("fit") {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
            // A community estimator's `e(estat_cmd)` program (a user program or an `.ado` on
            // the adopath, e.g. csdid's `csdid_estat`) handles `estat sub ...` as Stata's `estat`
            // does; built-in estimators keep the native dispatcher.
            let handler = session
                .e_returns()
                .get_macro("estat_cmd")
                .map(str::trim)
                .filter(|name| !name.is_empty() && !name.contains(char::is_whitespace))
                .map(str::to_string);
            if let Some(handler) = handler
                && (session.program(&handler).is_some()
                    || ado_loader::find_ado_file(session, &handler).is_some())
            {
                return dispatch_command(session, ctx, line_number, &format!("{handler} {rest}"));
            }
            crate::estimation::estat::exec_estat(session, rest)?;
        }
        "newey" => crate::estimation::newey::exec_newey(session, rest)?,
        "eivreg" => crate::estimation::eivreg::exec_eivreg(session, rest)?,
        "cnsreg" => crate::estimation::cnsreg::exec_cnsreg(session, rest)?,
        "prais" => crate::estimation::timeseries::exec_prais(session, rest)?,
        "wntestq" if session.program("wntestq").is_none() => {
            crate::estimation::timeseries::exec_wntestq(session, rest)?
        }
        "dfgls" if session.program("dfgls").is_none() => {
            crate::estimation::timeseries::exec_dfgls(session, rest)?
        }
        "tsreport" if session.program("tsreport").is_none() => {
            crate::estimation::timeseries::exec_tsreport(session, rest)?
        }
        "_ts" if session.program("_ts").is_none() => {
            crate::estimation::timeseries::exec_ts(session, rest)?
        }
        "ivregress" => crate::estimation::ivregress::exec_ivregress(session, rest)?,
        "ivreg" => crate::estimation::ivregress::exec_ivreg(session, rest)?,
        "stset" => keeping_changed_flag(session, |session| {
            crate::estimation::survival::exec_stset(session, rest)
        })?,
        "stdes" | "stdescribe" => crate::estimation::survival::exec_stdes(session, rest)?,
        "stcox" => crate::estimation::survival::exec_stcox(session, rest)?,
        "streg" => crate::estimation::survival::exec_streg(session, rest)?,
        "teffects" => crate::estimation::teffects::exec_teffects(session, rest)?,
        "tebalance" => crate::estimation::teffects::exec_tebalance(session, rest)?,
        "stphtest" => crate::estimation::estat::exec_stphtest(session, rest)?,
        "vce" => crate::estimation::estat::exec_estat(session, &format!("vce {rest}"))?,
        "lroc" => crate::estimation::postest_diag::exec_lroc(session, rest)?,
        "linktest" => crate::estimation::postest_diag::exec_linktest(session, rest, ctx.depth)?,
        "sts" => crate::estimation::survival::exec_sts(session, rest)?,
        "stsum" if !has_upper => crate::estimation::stsum::exec_stsum(session, rest)?,
        "stcurve" => crate::estimation::survival::exec_stcurve(session, rest)?,
        other if crate::estimation::heavy_dispatch::is_heavy_command(other) => {
            let prev_dirty = session.dataset().is_dirty();
            let synced = other.starts_with("xt")
                && !matches!(
                    other,
                    "xtabond" | "xtabond2" | "xtmixed" | "xtdpd" | "xtdpdsys"
                )
                && session.dataset_mut().sync_legacy_iis_tis_for_xt(true);
            let res = crate::estimation::heavy_dispatch::exec_heavy(session, other, rest);
            if let Err(ref err) = res
                && synced
                && should_rollback_legacy_xt_sync(err, rest)
            {
                session
                    .dataset_mut()
                    .rollback_synced_legacy_ts_chars(prev_dirty);
            }
            res?;
        }
        "_predict" if session.program("_predict").is_none() => {
            crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
                crate::estimation::predict::exec_inner_predict(session, rest)
            })?;
        }
        "_pred_se" if session.program("_pred_se").is_none() => {
            crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
                crate::estimation::predict::exec_pred_se(session, rest)
            })?;
        }
        "pred" | "predi" | "predic" | "predict" => {
            if let Some(program) = crate::estimation::predict::program_of_predict(session) {
                return execute_expanded(session, ctx, line_number, &format!("{program} {rest}"));
            }
            // Time-series terms of the active model (`L.x`, `D.y`) are re-evaluated on the
            // current data through temporary columns, so `predict` after `sort` is `_rc = 5`.
            let ts_terms = active_estimation_ts_terms(session);
            crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
                crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
                crate::estimation::predict::exec_predict(session, rest)
            })?;
        }
        "est" | "esti" | "estim" | "estima" | "estimat" | "estimate" | "estimates" => {
            let sub_raw = split_first_word(crate::commands::split_options(rest).0).0;
            if !sub_raw.is_empty() && "replay".starts_with(sub_raw) {
                with_fit_as_regress_cmd(session, |session| {
                    crate::estimation::estimates::exec_estimates(session, rest)
                })?;
            } else {
                crate::estimation::estimates::exec_estimates(session, rest)?;
            }
        }
        "estout" => crate::estimation::estout::exec_estout(session, rest)?,
        "esttab" => crate::estimation::estout::exec_esttab(session, rest)?,
        "outreg2" => {
            crate::estimation::margins::with_dprobit_outreg2_view(session, rest, |session| {
                crate::estimation::outreg::exec_outreg2(session, rest)
            })?
        }
        "outreg" => crate::estimation::outreg::exec_outreg(session, rest)?,
        "frmttable" => crate::estimation::outreg::exec_frmttable(session, rest)?,
        "xtivreg2" => {
            let prev_dirty = session.dataset().is_dirty();
            let synced = session.dataset_mut().sync_legacy_iis_tis_for_xt(true);
            let res = crate::estimation::community_iv::exec_xtivreg2(session, rest);
            if let Err(ref err) = res
                && synced
                && should_rollback_legacy_xt_sync(err, rest)
            {
                session
                    .dataset_mut()
                    .rollback_synced_legacy_ts_chars(prev_dirty);
            }
            res?;
        }
        "condivreg" => crate::estimation::community_iv::exec_condivreg(session, rest)?,
        "avar" => crate::estimation::community_iv::exec_avar(session, rest)?,
        "e" | "ex" | "exi" | "exit" if cmd_word == cmd_lower => {
            let (main_raw, opts_raw) = crate::commands::split_options(rest);
            let exit_code = |session: &mut StataSession, text: &str| {
                let text = text.trim();
                let text = text.strip_prefix('=').unwrap_or(text).trim();
                if text.is_empty() {
                    return Ok(0);
                }
                match eval_scalar_expr(session, text)? {
                    StataScalar::Float(v) => Ok(v as i32),
                    StataScalar::String(_) => Err(SessionError::runtime(109, "type mismatch")),
                    // `exit .` is the smallest long.
                    StataScalar::Missing(_) => Ok(i32::MIN),
                }
            };
            // Black-box Stata 19.5: `exit if 1` looks for a variable `if`, and `exit 0 if 1` does
            // not take a qualifier.
            let mut end = 0;
            let qualifier = outline(main_raw, false)
                .split_inclusive(u8::is_ascii_whitespace)
                .find_map(|word| {
                    let start = end;
                    end += word.len();
                    matches!(word.trim_ascii(), b"if" | b"in" | b"using").then_some(start)
                });
            if let Some(start) = qualifier {
                let operand = main_raw[..start].trim();
                if operand.is_empty() {
                    return Err(SessionError::runtime(111, "variable not found"));
                }
                exit_code(session, operand)?;
                return Err(SessionError::runtime(101, "qualifier not allowed"));
            }
            let mut clear_opt = false;
            let mut stata_opt = false;
            for opt in crate::commands::parse_options(opts_raw)? {
                let l = opt.name.to_ascii_lowercase();
                if l == "clear" && opt.arg.is_none() {
                    clear_opt = true;
                } else if l == "stata" && opt.arg.is_none() {
                    stata_opt = true;
                } else {
                    return Err(SessionError::syntax(format!(
                        "option {} not allowed",
                        opt.name
                    )));
                }
            }
            if stata_opt && !clear_opt && session.dataset().is_dirty() {
                return Err(SessionError::runtime(
                    4,
                    "no; dataset in memory has changed since last saved",
                ));
            }
            return Ok(Flow::Exit(exit_code(session, main_raw)?));
        }
        "adopath" => ado_loader::exec_adopath(session, rest)?,
        "sysdir" => ado_loader::exec_sysdir(session, rest)?,
        // `which` lists the `*!` version-header lines of the located file (including the
        // version-probe companion headers `ssc install` writes for native commands).
        "which" => ado_loader::exec_which(session, rest)?,
        // Package management against the pinned local mirror; live network installs
        // are deferred. Natively dispatched commands above keep priority over any `.ado` these
        // install into `PLUS`.
        "ssc" if session.program("ssc").is_none() => {
            crate::commands::pkg_mirror::exec_ssc(session, rest)?
        }
        "net" => crate::commands::pkg_mirror::exec_net(session, rest)?,
        "ado" if session.program("ado").is_none() => {
            crate::commands::pkg_mirror::exec_ado(session, rest)?
        }
        "adoupdate" if session.program("adoupdate").is_none() => {
            crate::commands::pkg_mirror::exec_adoupdate(session, rest)?
        }
        "parse" => ado_loader::exec_parse_legacy(session, rest)?,
        "_parsewt" => ado_loader::exec_parsewt(session, rest)?,
        "rcof" => {
            return control_flow::exec_rcof(session, ctx, line_number, rest);
        }
        other
            if cmd_word == other
                && (matches!(other, "mata" | "m")
                    || other.starts_with("mata:")
                    || other.starts_with("mata{")
                    || other.starts_with("m:")
                    || other.starts_with("m{")) =>
        {
            mata_runtime::exec_line(session, ctx, body)?
        }
        "matlist" if session.program("matlist").is_none() => {
            crate::estimation::postest::exec_matlist(session, rest)?
        }
        "prob" | "probi" | "probit" => crate::estimation::probit::exec_probit(session, rest)?,
        "rreg" => crate::estimation::rreg::exec_rreg(session, rest)?,
        "qreg" => crate::estimation::qreg::exec_qreg(session, rest)?,
        "_qreg" => crate::estimation::qreg::exec_underscore_qreg(session, rest)?,
        "xtreg" => {
            let prev_dirty = session.dataset().is_dirty();
            let synced = session.dataset_mut().sync_legacy_iis_tis_for_xt(true);
            let res = crate::estimation::xtreg::exec_xtreg(session, rest);
            if let Err(ref err) = res
                && synced
                && should_rollback_legacy_xt_sync(err, rest)
            {
                session
                    .dataset_mut()
                    .rollback_synced_legacy_ts_chars(prev_dirty);
            }
            res?;
        }
        "test" => crate::estimation::postest::exec_test(session, rest)?,
        "_robust" => crate::estimation::postest::exec_underscore_robust(session, rest)?,
        "testparm" if session.program("testparm").is_none() => {
            crate::estimation::postest::exec_testparm(session, rest)?
        }
        "suest" if session.program("suest").is_none() => {
            crate::estimation::suest::exec_suest(session, rest)?
        }
        "clear*" => crate::commands::data::exec_clear(session, "all")?,
        "sdtest" if session.program("sdtest").is_none() => {
            crate::commands::nonparam::exec_sdtest(session, rest)?
        }
        "sdtesti" if session.program("sdtesti").is_none() => {
            crate::commands::nonparam::exec_sdtesti(session, rest)?
        }
        "oneway" => crate::commands::nonparam::exec_oneway(session, rest)?,
        "signtest" if session.program("signtest").is_none() => {
            crate::commands::nonparam::exec_signtest(session, rest)?
        }
        "pcorr" if session.program("pcorr").is_none() => run_with_ts_varlist(
            session,
            rest,
            true,
            true,
            crate::commands::nonparam::exec_pcorr,
        )?,
        "ovtest" if session.program("ovtest").is_none() => {
            with_fit_as_regress_cmd(session, |session| {
                crate::estimation::estat::exec_ovtest(session, rest)
            })?
        }
        "pperron" if session.program("pperron").is_none() => run_with_ts_varlist(
            session,
            rest,
            true,
            true,
            crate::commands::panel::exec_pperron,
        )?,
        "xttest0" if session.program("xttest0").is_none() => {
            crate::commands::panel::exec_xttest0(session, rest)?
        }
        "mfx" if session.program("mfx").is_none() => {
            crate::estimation::margins::exec_mfx(session, rest)?
        }
        "dprobit" if session.program("dprobit").is_none() => {
            crate::estimation::margins::exec_dprobit(session, rest)?
        }
        "hausman" if session.program("hausman").is_none() => {
            crate::estimation::postest::exec_hausman(session, rest)?
        }
        "predictnl" if session.program("predictnl").is_none() => {
            crate::estimation::postest::exec_predictnl(session, rest)?
        }
        "inp" | "inpu" | "input" => crate::commands::input::exec_input(session, rest)?,
        "for" if session.program("for").is_none() => {
            return control_flow::exec_legacy_for(session, ctx, line_number, rest);
        }
        "svyset" if session.program("svyset").is_none() => {
            keeping_changed_flag(session, |session| {
                crate::estimation::svy::exec_svyset(session, rest)
            })?
        }
        "svy:" if session.program("svy").is_none() => {
            check_svy_regress_standalone_paren_groups(rest)?;
            crate::estimation::svy::exec_svy(session, "", rest)?;
        }
        "svy" if session.program("svy").is_none() => {
            let Some(colon) = rest.find(':') else {
                return Err(SessionError::syntax("svy requires `: command`"));
            };
            check_svy_regress_standalone_paren_groups(&rest[colon + 1..])?;
            crate::estimation::svy::exec_svy(session, &rest[..colon], &rest[colon + 1..])?;
        }
        "xtline" if session.program("xtline").is_none() => {
            let prev_dirty = session.dataset().is_dirty();
            let synced = session.dataset_mut().sync_legacy_iis_tis_for_xt(true);
            let res = crate::commands::graphics::exec_xtline(session, rest);
            if let Err(ref err) = res
                && synced
                && should_rollback_legacy_xt_sync(err, rest)
            {
                session
                    .dataset_mut()
                    .rollback_synced_legacy_ts_chars(prev_dirty);
            }
            res?;
        }
        "serrbar" if session.program("serrbar").is_none() => {
            crate::commands::graphics::exec_serrbar(session, rest)?
        }
        "screeplot" if session.program("screeplot").is_none() => {
            crate::commands::graphics::exec_screeplot(session, rest)?
        }
        "type" => crate::commands::data_glue::exec_type(session, rest)?,
        "gr_setscheme" if session.program("gr_setscheme").is_none() => {
            // Graphics scheme setter (`gr_setscheme [scheme] [, ...]`); accept cleanly like `set scheme`.
        }
        "cwf" if session.program("cwf").is_none() => {
            let name = rest.trim();
            if name.is_empty() {
                return Err(SessionError::syntax("frame name required"));
            }
            session.frame_change(name)?;
        }
        "pwf" if session.program("pwf").is_none() => {
            let cur = session.current_frame_name().to_string();
            session.write_output_line(&format!("  (current frame is {cur})"));
            session.r_returns_mut().clear();
            session.r_returns_mut().set_macro("currentframe", cur);
        }
        "frame" | "frames" if session.program(cmd_lower).is_none() => {
            return exec_frame_command(session, ctx, line_number, rest);
        }
        "frlink" if session.program("frlink").is_none() => exec_frlink(session, rest)?,
        "frget" if session.program("frget").is_none() => exec_frget(session, rest)?,
        "fvset" if session.program("fvset").is_none() => {
            keeping_changed_flag(session, |session| exec_fvset(session, rest))?
        }
        "stepwise" | "stepwise:" | "sw" | "sw:"
            if session.program(cmd_lower.trim_end_matches(':')).is_none() =>
        {
            let full = if cmd_lower.ends_with(':') {
                format!(":{rest}")
            } else {
                rest.to_string()
            };
            crate::estimation::stepwise::exec_stepwise(session, &full)?;
        }
        "nlcom" if session.program("nlcom").is_none() => {
            crate::estimation::nlcom::exec_nlcom(session, rest)?
        }
        "pwcompare" if session.program("pwcompare").is_none() => {
            crate::estimation::margins::pwcompare::exec_pwcompare(session, rest)?
        }
        "margins" if !session.has_program_for("margins") => {
            let mut run = |session: &mut StataSession, command: &str| {
                execute_expanded(session, ctx, line_number, command).map(|_| ())
            };
            with_fit_as_regress_cmd(session, |session| {
                crate::estimation::margins::posted::exec_margins(session, rest, &mut run)
            })?
        }
        "bsample" if session.program("bsample").is_none() => {
            crate::estimation::bootstrap::exec_bsample(session, rest)?
        }
        "bs" | "bootstrap" | "bstrap" if session.program("bootstrap").is_none() => {
            crate::estimation::bootstrap::exec_bootstrap(session, rest, &|session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "jackknife" | "jknife" if !has_upper && session.program("jackknife").is_none() => {
            crate::estimation::jackknife::exec_jackknife(session, rest, &|session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "rolling" if session.program("rolling").is_none() => {
            crate::estimation::rolling::exec_rolling(session, rest, &mut |session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "statsby" if session.program("statsby").is_none() => {
            crate::estimation::statsby::exec_statsby(session, rest, &mut |session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "simulate" | "simul" if session.program("simulate").is_none() => {
            crate::estimation::simulate::exec_simulate(session, rest, &|session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "permute" if session.program("permute").is_none() => {
            crate::estimation::permute::exec_permute(session, rest, &|session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "mi" if session.program("mi").is_none() => {
            crate::estimation::mi::exec_mi(session, rest, &|session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "tssmooth" if session.program("tssmooth").is_none() => {
            crate::estimation::tssmooth::exec_tssmooth(session, rest, &mut |session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "ml" if session.program("ml").is_none() => {
            crate::estimation::ml::exec_ml(session, rest, &mut |session, cmd| {
                execute_expanded(session, ctx, line_number, cmd).map(|_| ())
            })?
        }
        "mleval" => crate::estimation::ml::exec_mleval(session, rest)?,
        "mlsum" => crate::estimation::ml::exec_mlsum(session, rest)?,
        "mlvecsum" => crate::estimation::ml::exec_mlvecsum(session, rest)?,
        "mlmatsum" => crate::estimation::ml::exec_mlmatsum(session, rest)?,
        "mlmatbysum" => crate::estimation::ml::exec_mlmatbysum(session, rest)?,
        "lincom" => crate::estimation::postest::exec_lincom(session, rest)?,
        "ttest" => crate::estimation::postest::exec_ttest(session, rest)?,
        "ttesti" => crate::estimation::postest::exec_ttesti(session, rest)?,
        "esizei" => crate::estimation::postest::exec_esizei(session, rest)?,
        "esize" => crate::estimation::postest::exec_esize(session, rest)?,
        "discard" => ado_loader::exec_discard(session, rest)?,
        "numlist" => ado_loader::exec_numlist_command(session, rest)?,
        // Command names are case-sensitive: `IF 1 ...` / `IF(1) ...` are r(199).
        "if" if cmd_word == "if" => {
            return control_flow::exec_if_line(session, ctx, line_number, rest);
        }
        "else" => return control_flow::exec_else_line(session, ctx, line_number, rest),
        "continue" => return control_flow::exec_continue(ctx, rest),
        "break" if rest.trim().is_empty() => return Ok(Flow::Normal),
        other if control_flow::is_block_only_command(cmd_word) => {
            // No brace at all: r(100) "{ required"; code after the brace: r(198).
            if !rest.contains('{') {
                return Err(SessionError::runtime(100, "{ required"));
            }
            return Err(SessionError::syntax(format!(
                "{other}: `{{` must be the last character on the line"
            )));
        }
        "{" => {
            return Err(SessionError::syntax(
                "`{` must be the last character on the line",
            ));
        }
        "do" | "ru" | "run" | "include" => {
            return control_flow::exec_nested_script(session, ctx, cmd_lower, rest);
        }
        "err" | "erro" | "error" => control_flow::exec_error(session, rest)?,
        "preserve" => control_flow::exec_preserve(session, rest)?,
        "restore" => control_flow::exec_restore(session, rest)?,
        "pwd" => {
            let text = absolute_directory(session.working_directory())
                .display()
                .to_string();
            session.write_output_line(&text);
        }
        "mkdir" => exec_mkdir(session, rest)?,
        "erase" | "rm" => exec_erase(session, rest)?,
        "sh" | "she" | "shel" | "shell" | "!" | "xsh" | "xshe" | "xshel" | "xshell" | "!!" => {
            exec_shell(session, rest)?
        }
        // `graph set window|print|eps|svg ...` only changes graph-rendering preferences.
        "gr" | "gra" | "grap" | "graph" if split_first_word(rest).0.eq_ignore_ascii_case("set") => {
        }
        // Structured graphics (`PlotSpec`): `commands::graphics` owns every graph command.
        "gr" | "gra" | "grap" | "graph" => crate::commands::graphics::exec_graph(session, rest)?,
        "tw" | "two" | "twow" | "twowa" | "twoway" => {
            crate::commands::graphics::exec_twoway(session, rest)?
        }
        // Plottype shorthands for `twoway <plottype> ...` (`scatter y x`, `line y x`).
        "sc" | "scatter" | "line" | "connected" | "tsline" | "tsrline" => {
            let plottype = if cmd_lower == "sc" {
                "scatter"
            } else {
                cmd_lower
            };
            let spec = format!("{plottype} {}", rest.trim_start());
            crate::commands::graphics::exec_twoway(session, &spec)?
        }
        "hist" | "histo" | "histog" | "histogr" | "histogra" | "histogram" => {
            crate::commands::graphics::exec_histogram(session, rest)?
        }
        "binscatter" => crate::commands::graphics::exec_binscatter(session, rest)?,
        "rdrobust" => crate::estimation::rdrobust::exec_rdrobust(session, rest)?,
        "rdbwselect" => crate::estimation::rdrobust::exec_rdbwselect(session, rest)?,
        "rdplot" => crate::estimation::rdrobust::exec_rdplot(session, rest)?,
        "coefplot" => crate::commands::graphics::exec_coefplot(session, rest)?,
        "addplot" => crate::commands::graphics::exec_addplot(session, rest)?,
        "lowess" if session.program("lowess").is_none() => {
            let (_, opts_raw) = crate::commands::split_options(rest);
            let creates_var = crate::commands::parse_options(opts_raw)
                .ok()
                .is_some_and(|opts| {
                    opts.iter().any(|o| {
                        let l = o.name.to_ascii_lowercase();
                        l.len() >= 3 && l.len() <= 8 && "generate".starts_with(&l)
                    })
                });
            run_with_ts_varlist(
                session,
                rest,
                !creates_var,
                true,
                crate::commands::graphics::exec_lowess,
            )?;
        }
        "lpoly" if session.program("lpoly").is_none() => {
            crate::commands::graphics::exec_lpoly(session, rest)?
        }
        "ac" if cmd_word == "ac" => {
            let (_, opts_raw) = crate::commands::split_options(rest);
            let creates_var = crate::commands::parse_options(opts_raw)
                .ok()
                .is_some_and(|opts| {
                    opts.iter().any(|o| {
                        let l = o.name.to_ascii_lowercase();
                        l.len() >= 3 && l.len() <= 8 && "generate".starts_with(&l)
                    })
                });
            run_with_ts_varlist(
                session,
                rest,
                !creates_var,
                true,
                crate::commands::graphics::exec_ac,
            )?;
        }
        "pac" if cmd_word == "pac" => {
            let (_, opts_raw) = crate::commands::split_options(rest);
            let creates_var = crate::commands::parse_options(opts_raw)
                .ok()
                .is_some_and(|opts| {
                    opts.iter().any(|o| {
                        let l = o.name.to_ascii_lowercase();
                        l.len() >= 3 && l.len() <= 8 && "generate".starts_with(&l)
                    })
                });
            run_with_ts_varlist(
                session,
                rest,
                !creates_var,
                true,
                crate::commands::graphics::exec_pac,
            )?;
        }
        "marginsplot" if session.program("marginsplot").is_none() => {
            crate::commands::graphics::exec_marginsplot(session, rest)?
        }
        name @ ("grc1leg" | "grc1leg2") => {
            crate::commands::graphics::exec_grc1leg(session, name, rest)?
        }
        "gr_edit" => crate::commands::graphics::exec_gr_edit(session, rest)?,
        "gr_current" if session.program("gr_current").is_none() => {
            crate::commands::graphics::exec_gr_current(session, rest)?
        }
        "pl" | "plo" | "plot" => crate::commands::graphics::exec_plot(session, rest)?,
        "spshape2dta" if session.program("spshape2dta").is_none() => {
            crate::commands::gis::exec_spshape2dta(session, rest)?
        }
        "shp2dta" => crate::commands::gis::exec_shp2dta(session, rest)?,
        "spmap" => crate::commands::gis::exec_spmap(session, rest)?,
        "kdensity"
            if session.program("kdensity").is_none()
                && crate::commands::graphics::kdensity_draws_graph(rest) =>
        {
            crate::commands::graphics::exec_kdensity_graph(session, rest)?
        }
        "xi" if session.program("xi").is_none() => {
            let expand = |session: &mut _| crate::commands::xi::exec_xi(session, rest);
            // `prefix(I_)` replaces the variables `I_*`, which counts as a change.
            let command = match crate::commands::xi::parse_xi(rest) {
                Ok(inv) if !inv.prefix.starts_with('_') => expand(session)?,
                _ => keeping_changed_flag(session, expand)?,
            };
            if let Some(command) = command {
                let flow = control_flow::keep_else_state(session, |session| {
                    execute_expanded(session, ctx, line_number, &command)
                })?;
                // Black-box Stata 19.5: `xi` is a program, so a clean `exit` ends only that.
                return Ok(if flow == Flow::Exit(0) {
                    Flow::Normal
                } else {
                    flow
                });
            }
        }
        other if crate::commands::data_glue::is_data_glue_command(other) => {
            if other == "pwcorr" {
                run_with_ts_varlist(session, rest, true, true, |session, rest| {
                    crate::commands::data_glue::exec_data_glue_command(session, other, rest)
                })?;
            } else {
                crate::commands::data_glue::exec_data_glue_command(session, other, rest)?;
            }
        }
        other
            if crate::commands::stats::is_stats_command(other)
                && (!matches!(other, "cci" | "csi" | "cc" | "cs" | "cii") || cmd_word == other) =>
        {
            if matches!(
                other,
                "cor" | "corr" | "corre" | "correl" | "correla" | "correlat" | "correlate"
            ) {
                run_with_ts_varlist(session, rest, true, true, |session, rest| {
                    crate::commands::stats::exec_stats_command(session, other, rest)
                })?;
            } else {
                crate::commands::stats::exec_stats_command(session, other, rest)?;
            }
        }
        other if crate::commands::constraints::handles(other) => {
            crate::commands::constraints::exec(session, other, rest)?
        }
        other
            if crate::estimation::fvcmd::handles(other)
                && (other != "_rmdcoll" || cmd_word == "_rmdcoll") =>
        {
            crate::estimation::fvcmd::exec(session, other, rest)?
        }
        other
            if ado_spine::handles(other)
                && (!matches!(other, "_vce_parse" | "_diparm") || cmd_word == other) =>
        {
            ado_spine::exec(session, other, rest, ctx.depth)?
        }
        // What [`peel_prefixes`] leaves: a loop behind the dot, or no command.
        "." if control_flow::is_block_only_command(split_command_word(peel_prefixes(rest).1).0) => {
            return Err(SessionError::syntax("a loop may not follow `. `"));
        }
        other if other.len() > 1 && other.starts_with('.') => {
            ado_spine::exec_tab_object(session, cmd_word, rest)?
        }
        other
            if ado_support::handles(other)
                && (!matches!(
                    other,
                    "_matrix_table"
                        | "_xt"
                        | "signestimationsample"
                        | "checkestimationsample"
                        | "q"
                        | "qu"
                        | "que"
                        | "quer"
                        | "query"
                        | "range"
                        | "snapspan"
                        | "twoway__histogram_gen"
                        | "kap"
                        | "kappa"
                        | "roccomp"
                        | "roctab"
                ) || cmd_word == other) =>
        {
            ado_support::exec(session, other, rest)?
        }
        other if crate::commands::gtools::is_gtools_command(other) => {
            // Native gtools aliases win over PLUS plugin-backed `.ado`s while honoring
            // project-local `adopath ++` overrides and `--prefer-ado` via `resolve_community_dispatch`.
            crate::commands::gtools::exec_gtools_command(session, other, rest)?;
        }
        other if crate::commands::community_helpers::is_community_helper(other) => {
            // Native SSC helpers: `resolve_community_dispatch` already deferred to user
            // programs and non-stub `.ado`s unless `--prefer-native` forced native dispatch.
            crate::commands::community_helpers::exec_community_helper(session, other, rest)?;
        }
        other if crate::commands::wrangle::is_wrangle_command(other) => {
            if other == "collapse"
                && let Some((rewritten, terms)) =
                    crate::dataset::ts_ops::rewrite_ts_collapse(session.dataset(), rest)?
            {
                crate::dataset::ts_ops::with_ts_columns(session, false, |session| {
                    crate::dataset::ts_ops::materialize_ts_columns(session, &terms)?;
                    crate::commands::wrangle::exec_wrangle_command(session, other, &rewritten)
                })?;
            } else {
                crate::commands::wrangle::exec_wrangle_command(session, other, rest)?;
            }
        }
        other if crate::commands::vars_egen::is_vars_command(other) => {
            let run = |session: &mut _| {
                crate::commands::vars_egen::exec_vars_command(session, other, rest)
            };
            if other == "numlabel" {
                keeping_changed_flag(session, run)?
            } else {
                run(session)?
            }
        }
        other if crate::dataset::ts_ops::is_ts_command(other) => {
            crate::dataset::ts_ops::exec_ts_command(session, other, rest)?
        }
        _ => {
            // Disk `.ado` autoload: `.ado` file names are case-sensitive, so search for the command as
            // typed; a registered program runs immediately.
            if !is_builtin_command(cmd_word)
                && ado_loader::try_autoload(session, cmd_word)?
                && let Some((program, file_key)) = lookup_program(session, cmd_word)
            {
                exec_program_body(session, &program, program_args, ctx.depth, file_key)?;
                return Ok(Flow::Normal);
            }
            if crate::commands::data_glue::windows::exec_window_command(session, cmd_word, rest)?
                || crate::commands::webuse::exec_webuse(session, cmd_word, rest)?
                || crate::commands::help::exec_help(session, cmd_word, rest)
            {
                return Ok(Flow::Normal);
            }

            let parsed = parse_command_shape(
                SourceContext {
                    source_path: None,
                    source_name: ctx.source_name.to_string(),
                },
                body,
            );
            let command_id = parsed
                .commands
                .first()
                .map(|node| node.command_id.clone())
                .unwrap_or_else(|| cmd_lower.to_string());

            return Err(SessionError::not_implemented(command_id));
        }
    }
    crate::estimation::sorts::count_sorts_of_command(session, cmd_lower, rest);
    Ok(Flow::Normal)
}

/// Native commands with standard `[main] [if] [in] [weight] [, options]` Stata grammar that
/// accept trailing commas (`, opts,`, `,,`) and post-option qualifiers (`, opts, if ...`,
/// `, opts, in ...`, `, opts, [weight]`). Every listed name must correspond to an actual native
/// Rustata handler (never a disk `.ado` autoloaded on first call) and must not use multi-level
/// `||` or multi-comma syntax.
fn supports_post_option_relocation(cmd_lower: &str) -> bool {
    let ab = |full: &str, min: usize| cmd_lower.len() >= min && full.starts_with(cmd_lower);
    ab("regress", 3)
        || ab("probit", 4)
        || ab("ologit", 3)
        || ab("oprobit", 3)
        || ab("mlogit", 4)
        || ab("proportion", 4)
        || ab("factor", 3)
        || ab("rotate", 3)
        || ab("summarize", 2)
        || ab("tabulate", 2)
        || ab("correlate", 3)
        || ab("list", 1)
        || ab("predict", 4)
        || ab("xtdescribe", 5)
        || ab("tobit", 3)
        || ab("clogit", 4)
        || ab("heckprobit", 8)
        || ab("etregress", 5)
        || matches!(
            cmd_lower,
            "_regress"
                | "fit"
                | "areg"
                | "reghdfe"
                | "ivreg2"
                | "ivreghdfe"
                | "ppmlhdfe"
                | "logi"
                | "logit"
                | "logistic"
                | "poisson"
                | "glm"
                | "newey"
                | "ivregress"
                | "ivreg"
                | "rreg"
                | "qreg"
                | "_qreg"
                | "xtreg"
                | "xtivreg2"
                | "condivreg"
                | "avar"
                | "stcox"
                | "streg"
                | "mean"
                | "total"
                | "pca"
                | "alpha"
                | "rdrobust"
                | "rdbwselect"
                | "ineqdeco"
                | "nbreg"
                | "gnbreg"
                | "ztp"
                | "tnbreg"
                | "zinb"
                | "zip"
                | "cloglog"
                | "intreg"
                | "truncreg"
                | "heckman"
                | "biprobit"
                | "mprobit"
                | "xtpcse"
                | "xtgee"
                | "xtlogit"
                | "xtprobit"
                | "xttobit"
                | "xtologit"
                | "arima"
                | "gmm"
                | "nl"
                | "xtnbreg"
                | "xtpoisson"
                | "xtabond"
                | "xtregar"
                | "xtivreg"
                | "xtgls"
                | "fracreg"
                | "anova"
                | "ivprobit"
                | "tabstat"
                | "tab1"
                | "tab2"
                | "table"
                | "pwcorr"
                | "spearman"
                | "ttest"
                | "oneway"
                | "ranksum"
                | "kwallis"
                | "median"
                | "prtest"
                | "bitest"
                | "ci"
                | "means"
                | "ameans"
                | "gmeans"
                | "hmeans"
                | "swilk"
                | "sdtest"
                | "levelsof"
                | "levels"
                | "estpost"
                | "margins"
                | "xtsum"
                | "dfuller"
                | "pperron"
                | "corrgram"
                | "centile"
                | "ksmirnov"
                | "signrank"
                | "xtile"
                | "sktest"
                | "robvar"
                | "esize"
        )
        || AB_COMMANDS.iter().any(|&(name, min)| ab(name, min))
}

/// More commands of [`supports_post_option_relocation`], with their shortest abbreviations.
const AB_COMMANDS: [(&str, usize); 53] = [
    ("_pctile", 7),
    ("assert", 2),
    ("binscatter", 10),
    ("bsample", 7),
    ("bsqreg", 6),
    ("codebook", 3),
    ("collapse", 8),
    ("contract", 8),
    ("decode", 3),
    ("describe", 1),
    ("destring", 8),
    ("duplicates", 10),
    ("egen", 4),
    ("encode", 2),
    ("estout", 6),
    ("esttab", 6),
    ("expand", 6),
    ("export", 6),
    ("generate", 1),
    ("gsort", 5),
    ("histogram", 4),
    ("import", 6),
    ("insheet", 7),
    ("joinby", 6),
    ("kdensity", 8),
    ("lowess", 6),
    ("lpoly", 5),
    ("merge", 3),
    ("mkmat", 5),
    ("mvdecode", 8),
    ("mvencode", 8),
    ("order", 5),
    ("outfile", 3),
    ("outreg2", 7),
    ("outsheet", 8),
    ("recode", 6),
    ("replace", 7),
    ("reshape", 7),
    ("sample", 6),
    ("separate", 8),
    ("split", 5),
    ("stset", 5),
    ("sureg", 5),
    ("svmat", 5),
    ("svy:", 3),
    ("svyset", 6),
    ("tostring", 8),
    ("tsfill", 6),
    ("tsset", 5),
    ("use", 1),
    ("winsor2", 7),
    ("xtline", 6),
    ("xtset", 5),
];

/// Find the byte offset of the first top-level `if` or `in` qualifier in `main`.
fn find_earliest_if_in_pos(main: &str) -> Option<usize> {
    let bytes = main.as_bytes();
    let (mut parens, mut brackets) = (0usize, 0usize);
    control_flow::find_outside_quotes(main, |i, byte| {
        match byte {
            b'(' => parens += 1,
            b')' => parens = parens.saturating_sub(1),
            b'[' => brackets += 1,
            b']' => brackets = brackets.saturating_sub(1),
            _ if parens == 0 && brackets == 0 => {
                let before = i.checked_sub(1).map(|i| bytes[i]);
                let apart = before.is_none_or(|b| b.is_ascii_whitespace() || b == b']');
                let next = bytes.get(i + 2);
                let ends = next.is_none_or(u8::is_ascii_whitespace);
                let glued = apart && next.is_some_and(|b| b"([\"`!-+".contains(b));
                return (apart || before == Some(b')'))
                    && (bytes[i..].starts_with(b"if") && (ends || glued)
                        || bytes[i..].starts_with(b"in") && ends);
            }
            _ => {}
        }
        false
    })
}

/// Extract at most one raw top-level `[weight]` slice from a post-option qualifier segment
/// without altering `[w=exp]` spelling.
///
/// Black-box Stata 19.5:
/// - Leading or whitespace-separated `[wtype=exp]` and weights glued directly after an `in` range
///   (`in 5/50[aw=w]`, `in f/l[aw=w]`, `[aw=w]in 5/50`, `[aw=w]if g<3`) are valid weights.
/// - Weights glued directly after an `if` expression are rejected (`if g<3[aw=w]` -> r(198);
///   `if (g<3)[aw=w]` / `if inlist(g,1,2)[aw=w]` -> r(133)).
/// - Ordinary subscripts inside `if` (`if y[1] > 0`) are left intact.
fn extract_post_qualifier_weight(seg: &str) -> Result<(String, Option<&str>), SessionError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Clause {
        Start,
        If,
        In,
    }
    fn starts_clause_kw(bytes: &[u8], idx: usize) -> Option<Clause> {
        if idx + 2 > bytes.len() {
            return None;
        }
        let next_byte = bytes.get(idx + 2).copied();
        let next_ws_or_end = next_byte.is_none_or(|b| b.is_ascii_whitespace());
        if &bytes[idx..idx + 2] == b"if"
            && (next_ws_or_end
                || next_byte.is_some_and(|b| {
                    matches!(b, b'(' | b'[' | b'"' | b'`' | b'!' | b'~' | b'-' | b'+')
                }))
        {
            Some(Clause::If)
        } else if &bytes[idx..idx + 2] == b"in" && next_ws_or_end {
            Some(Clause::In)
        } else {
            None
        }
    }
    let bytes = seg.as_bytes();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut clause = Clause::Start;
    let mut clause_has_body = false;
    let mut wt_span: Option<(usize, usize)> = None;
    let mut strip_spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            clause_has_body = true;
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
            clause_has_body = true;
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 {
            match bytes[i] {
                b'(' => {
                    paren_depth += 1;
                    clause_has_body = true;
                }
                b')' => {
                    paren_depth = paren_depth.saturating_sub(1);
                    clause_has_body = true;
                }
                b'[' if paren_depth == 0 => {
                    let mut depth = 0usize;
                    let close = control_flow::find_outside_quotes(&seg[i..], |_, byte| {
                        depth += usize::from(byte == b'[');
                        depth -= usize::from(byte == b']');
                        depth == 0
                    });
                    let preceded_by_ws = i == 0 || bytes[i - 1].is_ascii_whitespace();
                    let Some(close) = close else {
                        if preceded_by_ws || clause == Clause::In {
                            return Err(SessionError::syntax("unterminated '[' in weight clause"));
                        }
                        clause_has_body = true;
                        i += 1;
                        continue;
                    };
                    let j = i + close + 1;
                    let slice = &seg[i..j];
                    let is_empty_br = seg[i + 1..j - 1].trim().is_empty();
                    if preceded_by_ws || clause == Clause::In {
                        if clause != Clause::Start {
                            if !clause_has_body {
                                return Err(SessionError::syntax(
                                    "invalid syntax before '[' in qualifier",
                                ));
                            }
                            let tail_start = j + bytes[j..]
                                .iter()
                                .take_while(|b| b.is_ascii_whitespace())
                                .count();
                            if tail_start < bytes.len()
                                && bytes[tail_start] != b'['
                                && starts_clause_kw(bytes, tail_start).is_none()
                            {
                                return Err(SessionError::syntax(
                                    "invalid syntax after weight clause",
                                ));
                            }
                        }
                        if is_empty_br {
                            strip_spans.push((i, j));
                            i = j;
                            continue;
                        }
                        let (_, wt_opt) = split_weight_clause(slice, WeightKind::Analytic)?;
                        if wt_opt.is_some() {
                            if wt_span.is_some() {
                                return Err(SessionError::syntax(
                                    "weights not allowed more than once",
                                ));
                            }
                            wt_span = Some((i, j));
                            strip_spans.push((i, j));
                        }
                        i = j;
                        continue;
                    }
                    // Glued `[...]` inside an `if` expression: leave real subscripts (`y[1]`,
                    // `x[a==1]`) untouched, but reject glued weight clauses matching Stata 19.5
                    // (`if (g<3)[aw=w]` -> r(133); `if g<3[aw=w]` -> r(198)). Empty `[]` clauses
                    // on built-ins are stripped earlier by `strip_empty_weight_clauses`.
                    if clause == Clause::If
                        && (is_empty_br
                            || split_weight_clause(slice, WeightKind::Analytic)
                                .is_ok_and(|(_, w)| w.is_some()))
                    {
                        if bytes[i - 1] == b')' {
                            return Err(SessionError::runtime(
                                133,
                                "unknown function or invalid expression before '['",
                            ));
                        }
                        return Err(SessionError::syntax(
                            "invalid syntax before '[' in if qualifier",
                        ));
                    }
                    clause_has_body = true;
                    i = j;
                    continue;
                }
                _ if paren_depth == 0 => {
                    let prev_sep =
                        i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b']';
                    if prev_sep && let Some(next_clause) = starts_clause_kw(bytes, i) {
                        clause = next_clause;
                        clause_has_body = false;
                        i += 2;
                        continue;
                    }
                    if !bytes[i].is_ascii_whitespace() {
                        clause_has_body = true;
                    }
                }
                _ => {
                    if !bytes[i].is_ascii_whitespace() {
                        clause_has_body = true;
                    }
                }
            }
        }
        i += 1;
    }

    if strip_spans.is_empty() {
        return Ok((seg.to_string(), None));
    }
    let mut rem = String::with_capacity(seg.len());
    let mut cursor = 0usize;
    for &(start, end) in &strip_spans {
        let before = &seg[cursor..start];
        let after_char = seg[end..].chars().next();
        rem.push_str(before);
        if !rem.is_empty()
            && !rem.ends_with(char::is_whitespace)
            && after_char.is_some_and(|c| !c.is_whitespace())
        {
            rem.push(' ');
        }
        cursor = end;
    }
    rem.push_str(&seg[cursor..]);
    Ok((rem, wt_span.map(|(s, e)| &seg[s..e])))
}

/// Relocate post-option `if`/`in`/`[weight]` qualifiers and strip trailing empty commas when
/// `rest` contains 2+ top-level commas, preserving raw `[w=exp]` and `in` syntax and rejecting
/// duplicate qualifiers with r(198).
pub(crate) fn relocate_post_option_qualifiers(rest: &str) -> Result<Cow<'_, str>, SessionError> {
    relocate_clauses(rest, "")
}

/// [`relocate_post_option_qualifiers`] for the command `cmd_lower`. Black-box Stata 19.5: `= exp`
/// behind the options (`generate q, before(x), = 5`) belongs to `generate`, `replace` and `xtile`.
fn relocate_clauses<'a>(rest: &'a str, cmd_lower: &str) -> Result<Cow<'a, str>, SessionError> {
    let ab = |full: &str, min: usize| cmd_lower.len() >= min && full.starts_with(cmd_lower);
    let takes_exp = ab("generate", 1) || matches!(cmd_lower, "replace" | "xtile");
    // The other commands read `using` behind `if` and `in` too, and `use` only there.
    let using_first = ab("outfile", 3);
    let Some(first) = rest.find(',') else {
        return Ok(Cow::Borrowed(rest));
    };
    if !rest[first + 1..].contains(',') {
        return Ok(Cow::Borrowed(rest));
    }
    // Neither `svyset psu, strata(h) || ssu, fpc(n)`, where every stage has its own comma, nor
    // `svy, subpop(b): mean y, over(g)`, where the prefix has one.
    let options = crate::commands::split_options(crate::commands::split_options(rest).1).0;
    let mut depth = 0usize;
    let has_own_commas = control_flow::find_outside_quotes(options, |at, byte| {
        depth = depth.saturating_sub(usize::from(byte == b')')) + usize::from(byte == b'(');
        depth == 0 && (byte == b':' || options.as_bytes()[at..].starts_with(b"||"))
    });
    if has_own_commas.is_some() {
        return Ok(Cow::Borrowed(rest));
    }
    let clauses = crate::commands::split_command_clauses(rest, true)?;
    if !clauses.has_comma
        || (clauses.post_qualifiers.is_empty() && clauses.options.len() == rest.len() - first - 1)
    {
        return Ok(Cow::Borrowed(rest));
    }
    if clauses.post_qualifiers.is_empty() {
        let main = clauses.main.trim_end();
        let opts = clauses.options.trim();
        return if opts.is_empty() {
            Ok(Cow::Owned(main.to_string()))
        } else {
            Ok(Cow::Owned(format!("{main}, {opts}")))
        };
    }

    let (main_no_wt, main_wt) = split_weight_clause(clauses.main, WeightKind::Analytic)?;
    let (_, main_if, main_in) = crate::commands::extract_if_in(&main_no_wt)?;
    let mut has_weight = main_wt.is_some();
    let mut has_if = main_if.is_some();
    let mut has_in = main_in.is_some();

    let mut post_weight_raw: Option<&str> = None;
    let mut post_if_in: Vec<String> = Vec::new();
    let mut before_if_in = String::new();
    for pq in &clauses.post_qualifiers {
        let (mut pq_no_wt, pq_wt_raw) = extract_post_qualifier_weight(pq)?;
        if let Some(wt_raw) = pq_wt_raw {
            if has_weight {
                return Err(SessionError::syntax("weights not allowed more than once"));
            }
            has_weight = true;
            post_weight_raw = Some(wt_raw);
        }
        let mut split = crate::commands::extract_if_in_after_exp(&pq_no_wt)?;
        if split.0 == "using" {
            // A file name such as `if~1.raw`.
            split = crate::commands::extract_if_in(&pq_no_wt)?;
        }
        let (pq_prefix, pq_if, pq_in) = split;
        let is_exp = takes_exp && pq_prefix.starts_with('=') && !pq_prefix.starts_with("==");
        if !pq_prefix.is_empty() && !is_exp && split_first_word(&pq_prefix).0 != "using" {
            return Err(SessionError::syntax("option , not allowed"));
        }
        if is_exp || using_first && !pq_prefix.is_empty() {
            if !before_if_in.is_empty() {
                return Err(SessionError::syntax("option , not allowed"));
            }
            // The qualifiers of this clause are the text behind its prefix.
            pq_no_wt = pq_no_wt.trim_start()[pq_prefix.len()..].to_string();
            before_if_in = pq_prefix;
        }
        // `if~b` is only a qualifier here, not after a varlist.
        if let Some(condition) = pq_no_wt.trim().strip_prefix("if~") {
            pq_no_wt = format!("if ~{condition}");
        }
        if pq_if.is_some() {
            if has_if {
                return Err(SessionError::syntax(
                    "if qualifier specified more than once",
                ));
            }
            has_if = true;
        }
        if pq_in.is_some() {
            if has_in {
                return Err(SessionError::syntax(
                    "in qualifier specified more than once",
                ));
            }
            has_in = true;
        }
        let rem = pq_no_wt.trim();
        if !rem.is_empty() {
            post_if_in.push(rem.to_string());
        }
    }

    let mut rebuilt = String::with_capacity(rest.len() + 8);
    let main_trimmed = clauses.main.trim_end();
    let moved = [before_if_in.as_str(), post_weight_raw.unwrap_or_default()];
    let moved = moved.join(" ");
    let moved = moved.trim();
    if !moved.is_empty() {
        if let Some(split_pos) = find_earliest_if_in_pos(main_trimmed) {
            let before = main_trimmed[..split_pos].trim_end();
            let after = main_trimmed[split_pos..].trim_start();
            if !before.is_empty() {
                rebuilt.push_str(before);
                rebuilt.push(' ');
            }
            rebuilt.push_str(moved);
            if !after.is_empty() {
                rebuilt.push(' ');
                rebuilt.push_str(after);
            }
        } else {
            if !main_trimmed.is_empty() {
                rebuilt.push_str(main_trimmed);
                rebuilt.push(' ');
            }
            rebuilt.push_str(moved);
        }
    } else {
        rebuilt.push_str(main_trimmed);
    }
    for seg in post_if_in {
        if !rebuilt.trim().is_empty() {
            rebuilt.push(' ');
        }
        rebuilt.push_str(&seg);
    }
    let opts = clauses.options.trim();
    if !opts.is_empty() {
        rebuilt.push_str(", ");
        rebuilt.push_str(opts);
    }
    Ok(Cow::Owned(rebuilt))
}

/// Commands whose arguments are free text (macro values, display items, file writes, Mata
/// source, labels, notes, characteristics, matrix definitions, program definitions): an empty
/// `[]` there is data, never a weight clause.
fn is_free_text_command(cmd_lower: &str) -> bool {
    let ab = |full: &str, min: usize| cmd_lower.len() >= min && full.starts_with(cmd_lower);
    ab("local", 3)
        || ab("global", 2)
        || ab("macro", 2)
        || ab("display", 2)
        || ab("scalar", 3)
        || ab("return", 3)
        || ab("ereturn", 4)
        || ab("sreturn", 4)
        || ab("program", 2)
        || ab("matrix", 3)
        || ab("label", 2)
        || ab("notes", 4)
        || ab("char", 4)
        || ab("version", 3)
        || ab("shell", 2)
        || ab("xshell", 3)
        || matches!(
            cmd_lower,
            "file"
                | "mata"
                | "mata:"
                | "post"
                | "putexcel"
                | "log"
                | "cd"
                | "do"
                | "run"
                | "include"
                | "!"
                | "!!"
                | "gr_edit"
                | "if"
                | "else"
                | "while"
                | "foreach"
                | "forvalues"
                | "forv"
                | "forva"
                | "forval"
                | "forvalu"
                | "forvalue"
                | "c_local"
                | "gettoken"
                | "tokenize"
                | "syntax"
                | "args"
                | "error"
                | "exit"
                | "assert"
                | "confirm"
                | "set"
                | "_parse"
        )
}

/// `text` with quoted strings, and with `parentheses` also what they enclose, blotted out by `"`
/// at the same offsets, so that the words and brackets left are those of the statement itself.
fn outline(text: &str, parentheses: bool) -> Vec<u8> {
    let mut out = vec![b'"'; text.len()];
    let mut depth = 0usize;
    control_flow::visit_outside_quotes(text, |at, byte| {
        depth = depth.saturating_sub(usize::from(byte == b')'));
        if depth == 0 || !parentheses {
            out[at] = byte;
        }
        depth += usize::from(byte == b'(');
    });
    out
}

/// Whether `word` names a type of weight (`aw`, `fweight`, `w`), also abbreviated.
fn is_weight_word(word: &[u8]) -> bool {
    let word = word.trim_ascii_end();
    let typed = matches!(word.first(), Some(b'a' | b'f' | b'i' | b'p'));
    let word = &word[usize::from(typed)..];
    !word.is_empty() && b"weight".starts_with(word)
}

/// The weight clause `text` with the type of the weight in full: `[awei=w]` is `[aweight=w]`.
fn full_weight(text: &str) -> Cow<'_, str> {
    let inner = text.strip_prefix('[').unwrap_or_default().trim_start();
    match inner.split_once('=') {
        Some((word, exp)) if !word.starts_with('w') && is_weight_word(word.as_bytes()) => {
            Cow::Owned(format!("[{}weight={exp}", &word[..1]))
        }
        _ => Cow::Borrowed(text),
    }
}

/// The words of the [`outline`] of a `syntax` specification, and where they begin.
fn spec_words(outline: &[u8]) -> impl Iterator<Item = (usize, &[u8])> {
    let words = outline.split(|b| b.is_ascii_whitespace() || b"()[]/=".contains(b));
    words.scan(0, |next, word| {
        let from = *next;
        *next += word.len() + 1;
        Some((from, word))
    })
}

/// The `if`, `in` or `using` that begins at `at` in the [`outline`] of a call, behind a clause of
/// the kind `kind`. It may touch the string that ends a list or a file name.
fn clause_word_at(outline: &[u8], kind: &str, at: usize) -> Option<&'static str> {
    let before = at.checked_sub(1).map_or(b' ', |i| outline[i]);
    let behind_string = before == b'"' && matches!(kind, "" | "using");
    ["if", "in", "using"].into_iter().find(|word| {
        (before.is_ascii_whitespace()
            || before == b']'
            || behind_string
            || before == b')' && (*word == "if" || kind.is_empty()))
            && outline[at..]
                .strip_prefix(word.as_bytes())
                .is_some_and(|rest| match rest.first() {
                    Some(b) => b.is_ascii_whitespace() || *word == "if" && b"([\"`!-+".contains(b),
                    None => true,
                })
    })
}

/// The clauses of a call in the order in which `syntax` reads them, each with its text: `""` the
/// main element, `if`, `in`, `using`, `=`, `[` a weight and what follows it, `[]` an empty weight
/// that ends another clause, `,` options with the commas around them, `;` what follows these.
/// Black-box Stata 19.5: behind an expression or a bare file name an empty weight needs a blank, or
/// else belongs to it; in the main element it is text if `text_first`. `everything` ends only at
/// `=`, a weight or a comma, and with `equal_ok` `=` is text there.
fn call_clauses(
    call: &str,
    text_first: bool,
    everything: bool,
    equal_ok: bool,
) -> Vec<(&'static str, &str)> {
    let outline = outline(call, true);
    let mut clauses = Vec::new();
    let (mut kind, mut start, mut at) = ("", 0, 0);
    while at < call.len() {
        let apart = at == 0 || outline[at - 1].is_ascii_whitespace();
        // The kind and the start of the next clause, and where to go on.
        let next = match outline[at] {
            b'[' => {
                let mut depth = 0i32;
                let Some(length) = outline[at..].iter().position(|&b| {
                    depth += i32::from(b == b'[') - i32::from(b == b']');
                    depth == 0
                }) else {
                    break;
                };
                let end = at + length + 1;
                let inner = outline[at + 1..end - 1].trim_ascii();
                let word = inner.split(|&b| b == b'=').next().unwrap_or_default();
                let blanks = outline[end..]
                    .iter()
                    .take_while(|b| b.is_ascii_whitespace());
                let after = end + blanks.count();
                let ends_clause = outline.get(after).is_none_or(|b| b"[=,".contains(b))
                    || clause_word_at(&outline, kind, after).is_some();
                let behind_string = !apart && outline[at - 1] == b'"';
                let is_weight = match kind {
                    "," => false,
                    "" => !(text_first && inner.is_empty()),
                    "using" => apart || behind_string,
                    "if" | "=" => apart,
                    _ => true,
                };
                if is_weight && inner.is_empty() && ends_clause {
                    clauses.extend([(kind, &call[start..at]), ("[]", &call[at..after])]);
                    (kind, start, at) = ("[", after, after);
                    continue;
                }
                let is_weight = is_weight
                    && (1..inner.len()).contains(&word.len())
                    && inner.get(word.len() + 1) != Some(&b'=')
                    && is_weight_word(word);
                if !is_weight {
                    at = end;
                    continue;
                }
                Some(("[", at, end))
            }
            b',' if kind == "," => Some((";", at + 1, at + 1)),
            b',' => Some((",", at, at + 1)),
            _ if kind == "," => None,
            b'=' if !(equal_ok && kind.is_empty())
                && outline.get(at + 1) != Some(&b'=')
                && !outline[..at]
                    .trim_ascii_end()
                    .last()
                    .is_some_and(|b| b"=!~<>".contains(b)) =>
            {
                Some(("=", at, at + 1))
            }
            _ if kind.is_empty() && everything => None,
            _ => clause_word_at(&outline, kind, at).map(|word| (word, at, at + 1)),
        };
        at += 1;
        if let Some((next_kind, next_start, next_at)) = next {
            clauses.push((kind, &call[start..next_start]));
            (kind, start, at) = (next_kind, next_start, next_at);
        }
    }
    clauses.push((kind, &call[start..]));
    clauses
}

/// The name of the main element of a `syntax` specification, and the element with its rules and
/// brackets. `elements` is the [`outline`] of the specification up to its options.
fn main_element<'a>(spec: &'a str, elements: &[u8]) -> (&'a str, String) {
    for (from, word) in spec_words(elements) {
        let end = from + word.len();
        if matches!(
            word,
            b"varlist"
                | b"varname"
                | b"newvarlist"
                | b"newvarname"
                | b"anything"
                | b"namelist"
                | b"name"
        ) {
            let behind = &elements[end..];
            let rules = match behind.trim_ascii_start().first() {
                Some(b'(') => behind.iter().position(|&b| b == b')').map_or(0, |i| i + 1),
                _ => 0,
            };
            let element = &spec[from..end + rules];
            let optional = elements[..from].trim_ascii_end().ends_with(b"[");
            let element = if optional {
                format!("[{element}]")
            } else {
                element.to_string()
            };
            return (&spec[from..end], element);
        }
    }
    ("", String::new())
}

/// The macros of the standard elements, which `syntax` clears before it reads the call.
const STANDARD_MACROS: [&str; 7] = ["varlist", "if", "in", "using", "weight", "exp", "options"];

/// Execute `syntax`.
fn exec_syntax(session: &mut StataSession, spec: &str) -> Result<(), SessionError> {
    exec_read_syntax(session, &ReadSyntax::new(spec)?)
}

/// The text behind `syntax`, and what is known of it without a call.
#[derive(Debug)]
struct ReadSyntax {
    spec: String,
    description: Option<ado_loader::Description>,
}

impl ReadSyntax {
    fn new(spec: &str) -> Result<Self, SessionError> {
        // One pass finds a `[` never closed, a capital letter before the options, and an option whose
        // `(` is never closed (a `(` without a name is ignored).
        let (mut depth, mut brackets) = (0usize, 0i32);
        let (mut options, mut capital, mut open) = (false, false, false);
        control_flow::visit_outside_quotes(spec, |at, byte| match byte {
            b'(' => {
                if depth == 0 {
                    let before = spec.as_bytes()[..at].trim_ascii_end().last();
                    open = before.is_some_and(|b| !b",)[]".contains(b));
                }
                depth += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                open &= depth > 0;
            }
            b'[' => brackets += 1,
            b']' => brackets -= 1,
            b',' if depth == 0 => options = true,
            _ => capital |= depth == 0 && !options && byte.is_ascii_uppercase(),
        });
        if brackets > 0 || capital || open {
            return Err(SessionError::runtime(197, "invalid syntax"));
        }
        Ok(Self {
            spec: spec.to_string(),
            description: None,
        })
    }

    /// Read the description, for more than one call. `None` if it is wrong.
    fn fill(&mut self, session: &StataSession) -> Option<()> {
        let is_read = |read: &ado_loader::Description| read.is_valid(session);
        if !self.description.as_ref().is_some_and(is_read) {
            self.description = ado_loader::Description::read(session, &self.spec).ok();
        }
        self.description.is_some().then_some(())
    }
}

/// Execute `syntax`. Black-box Stata 19.5: an invalid specification is r(197) and leaves all macros
/// alone; under `by` an `in` that a valid one allows is r(190).
fn exec_read_syntax(session: &mut StataSession, syntax: &ReadSyntax) -> Result<(), SessionError> {
    let spec = &syntax.spec;
    let before = STANDARD_MACROS.map(|name| session.local_macro(name).map(str::to_string));
    for (name, value) in STANDARD_MACROS.into_iter().zip(&before) {
        if value.is_some() {
            session.remove_local_macro(name);
        }
    }
    let by = ado_spine::by_function(session, "_by") == Some(1.0) && {
        let text = outline(spec, true);
        let elements = text.split(|&b| b == b',').next().unwrap_or_default();
        spec_words(elements).any(|(_, word)| word == b"in")
    };
    let input = session.local_macro("0").unwrap_or_default();
    let result = if by || input.contains('[') {
        let input = input.to_string();
        let result = read_call(session, spec, &input, by);
        session.set_local_macro("0", input);
        result
    } else if let Some(description) = &syntax.description {
        ado_loader::exec_description(session, description)
    } else {
        ado_loader::exec_syntax(session, spec)
    };
    let result = result.map_err(|error| match error.rc() {
        7 => SessionError::syntax("invalid name"), // The loader's code for a list of names.
        _ => error,
    });
    if result.as_ref().is_err_and(|error| error.rc() == 197) {
        for (name, value) in STANDARD_MACROS.into_iter().zip(before) {
            if let Some(value) = value {
                session.set_local_macro(name, value);
            }
        }
    }
    result
}

/// Read the call `input`, under `by` or with brackets in it, for the specification `spec`.
/// Black-box Stata 19.5: the call is read from left to right, first the main element, then clause
/// by clause; what the specification does not allow is r(101), an `in` under `by` r(190), other
/// text behind the options r(198), whatever follows it. The number and the type of variables, and
/// the options, are checked later.
fn read_call(
    session: &mut StataSession,
    spec: &str,
    input: &str,
    by: bool,
) -> Result<(), SessionError> {
    let text = outline(spec, true);
    let mut parts = text.splitn(2, |&b| b == b',');
    let elements = parts.next().unwrap_or_default().trim_ascii_end();
    let elements = elements.strip_suffix(b"[").unwrap_or(elements);
    let has_options = parts.next().is_some_and(|options| {
        let mut options = options.iter();
        options.any(|b| !b.is_ascii_whitespace() && !b"[]".contains(b))
    });
    let has = |name: &str| spec_words(elements).any(|(_, word)| word == name.as_bytes());
    let has_weights = spec_words(elements).any(|(_, word)| is_weight_word(word));
    let (main, main_spec) = main_element(spec, elements);
    let rules = outline(&main_spec, false);
    let has_rule = |name: &str| {
        spec_words(&rules).any(|(at, word)| {
            main == "anything"
                && word == name.as_bytes()
                && !rules[..at].trim_ascii_end().ends_with(b"=")
        })
    };
    let everything = has_rule("everything");
    let text_first = matches!(main, "anything" | "namelist" | "name");
    let clauses = call_clauses(input, text_first, everything, has_rule("equalok"));
    // What stands behind the options counts as well, unless these are refused first.
    let refused = clauses
        .iter()
        .position(|&(kind, text)| by && kind == "in" || kind == ";" && !text.trim().is_empty())
        .filter(|&at| has_options || clauses[..at].iter().all(|clause| clause.0 != ","));
    let mut call = String::new();
    let Some(at) = refused else {
        let (mut options, mut behind_if) = (false, false);
        for &(kind, text) in &clauses {
            match kind {
                "[]" if options && !behind_if => call += text, // The loader reads it there.
                "[]" if call.ends_with(|c: char| c.is_ascii_whitespace()) => {}
                "[]" => call.push(' '),
                "[" if has_weights => call += &full_weight(text),
                _ => {
                    options |= kind == ",";
                    behind_if = kind == "if" || behind_if && kind != ",";
                    call += text;
                }
            }
        }
        session.set_local_macro("0", call);
        return ado_loader::exec_syntax(session, spec);
    };
    // Black-box Stata 19.5: `= exp` is allowed where weights are.
    let all_allowed = clauses[..=at].iter().all(|&(kind, text)| match kind {
        "if" | "in" | "using" => has(kind),
        "=" => has("exp") || has_weights,
        "[" => has_weights || text.trim().is_empty(),
        ";" => {
            let weight = text.trim_start().strip_prefix('[');
            has_weights || weight.is_none_or(|rest| rest.trim_start().starts_with(']'))
        }
        _ => true,
    });
    let list = clauses[0].1;
    for &(kind, text) in &clauses[..at] {
        match kind {
            "" if main == "anything" && !text.trim().is_empty() => call.push('x'),
            "[]" => {}
            "=" if !has("exp") => {}
            "," => call += ",,",
            "[" => call += &full_weight(text),
            _ => call += text,
        }
        call.push(' ');
    }
    if clauses[at].0 == "in" && !everything {
        call += "in 1";
    }
    let mut check = |spec: &str, call: &str, passes: fn(i32) -> bool| {
        session.set_local_macro("0", call);
        match ado_loader::exec_syntax(session, spec) {
            Err(error) if !passes(error.rc()) => Err(error),
            _ => Ok(()),
        }
    };
    // The number and the type of variables come after all clauses, those of names do not.
    let main_passes: fn(i32) -> bool = match text_first {
        true => |_| false,
        false => |rc| matches!(rc, 102 | 103 | 109),
    };
    // The text behind two commas is r(198) as soon as the specification has been read.
    check(spec, ",,x", |rc| rc != 197)?;
    check(&main_spec, list, main_passes)?;
    let read = if all_allowed {
        let elements = format!("{} [, *]", &spec[..elements.len()]);
        check(&elements, &call, |rc| matches!(rc, 100 | 102 | 103 | 109))
    } else {
        Err(SessionError::runtime(101, "clause not allowed"))
    };
    // Of the macros only that of a list of names or `anything` stays.
    let _ = check(&main_spec, list, |_| true);
    for name in STANDARD_MACROS {
        session.remove_local_macro(name);
    }
    read.and(Err(match clauses[at].0 {
        "in" => SessionError::runtime(190, "in may not be combined with by"),
        _ => SessionError::syntax("invalid syntax"),
    }))
}

/// The program that `word` names: a private subprogram of the executing `.ado` file, or else a
/// session program. Program names are case-sensitive.
fn visible_program<'a>(session: &'a StataSession, word: &str) -> Option<&'a UserProgram> {
    session
        .current_ado_file()
        .and_then(|file_key| session.ado_private_program(file_key, word))
        .filter(|program| program.name == word)
        .or_else(|| session.program(word).filter(|program| program.name == word))
}

/// The commands built into Stata 19.5; `*` ends the shortest abbreviation. They run even when there
/// is a program with that name. Any other command is an `.ado` file, which a program replaces
/// (`predict`, `regress`), as it does an abbreviation of one (`pred`).
const BUILTIN_COMMANDS: &str = "\
    _append _cnreg _datasig*nature _describe _e _est*imates _ex _frame _fv_check_depvar \
    _fv_term_info _hu*ber _logit _mer*ge _mlogit _ms_at_parse _ms_dydx_parse _ms_element_info \
    _ms_eq_info _ms_extract_varlist _ms_findomitte*d _ms_lf_info _ms_omit_info _ms_op_info \
    _ms_parse_parts _ologit _oprobit _parse _pctile _predict _probit _qreg _regress _ret*urn \
    _rmcoll _svy _test _tobit _unab _view about args as*sert be*ep break by bys*ort c_local \
    cap*ture cat cd ch char chdir che checksum cl*ist class cmdlog compress conf*irm \
    cons*traint continue copy cor*relate cou*nt cox cp cret*urn debug dec*ode di dir discard \
    dis*play do drop e*xit else en*code erase eret*urn err*or expand file filef*ilter foreach \
    form*at forv*alues frunalias fvexpand fvrevar g*enerate gdi gettoken gl*obal gprefs gr7 \
    graph7 hexdump if include inf*ile infix inp*ut ins*heet insp*ect java javacall keep l*ist \
    lo*cal log loo*kup ls m ma*cro margin mark markout marksample mat*rix mata memory mkdir \
    mleval mlmatbys*um mlmatsum mlsum mlvecsum mor*e mov*e n*oisily net news nobreak novarabbrev \
    numlist odbc on*eway ou*tfile outs*heet par*se pl*ot plug*in post postclose postfile postutil \
    pr*ogram pref preserve pwd python q*uery qui*etly replace restore ret*urn rm rmdir ru*n sa*ve \
    sca*lar se*t serset sh*ell sleep snapshot so*rt sret*urn su*mmarize syntax sysdir ta*bulate \
    tempfil*e tempname tempvar timer token tokeni*ze trans*late translator tsrevar ty*pe u*se \
    unabcmd unopvar*list update varabbrev vers*ion view wh*ich whil*e winexec xmlsav*e xmluse \
    xsh*ell";

/// The names of `commands` and all their short forms, written like [`BUILTIN_COMMANDS`].
fn all_spellings(commands: &str) -> HashSet<String> {
    let words = commands.split(' ').flat_map(|command| {
        let (shortest, tail) = command.split_once('*').unwrap_or((command, ""));
        (0..=tail.len()).map(move |end| format!("{shortest}{}", &tail[..end]))
    });
    words.collect()
}

/// Whether `word` runs a command built into Stata ([`BUILTIN_COMMANDS`]).
fn is_builtin_command(word: &str) -> bool {
    static WORDS: LazyLock<HashSet<String>> = LazyLock::new(|| all_spellings(BUILTIN_COMMANDS));
    WORDS.contains(word)
}

/// Resolve a program call: a private subprogram of the executing `.ado` file first, then a
/// session program. Program names are case-sensitive, so the stored name must equal `cmd_word`
/// exactly. Returns the program and the `.ado` file context it executes in (recording an autoloaded
/// program in the execution trace).
fn lookup_program(
    session: &mut StataSession,
    cmd_word: &str,
) -> Option<(Arc<StoredProgram>, Option<Arc<str>>)> {
    if let Some(file_key) = session.shared_ado_file()
        && let Some(program) = session
            .stored_private_program(&file_key, cmd_word)
            .filter(|p| p.name == cmd_word)
            .cloned()
    {
        return Some((program, Some(file_key)));
    }
    let program = session
        .stored_program(cmd_word)
        .filter(|p| p.name == cmd_word)
        .cloned()?;
    let file_key = session.record_ado_call(cmd_word);
    Some((program, file_key))
}

fn exec_program_body(
    session: &mut StataSession,
    program: &Arc<StoredProgram>,
    args_text: &str,
    depth: usize,
    ado_file: Option<Arc<str>>,
) -> Result<(), SessionError> {
    session.push_ado_context(ado_file);
    let result = exec_user_program(session, program, args_text, depth);
    session.pop_ado_context();
    result
}

/// Body line that marks a `sortpreserve` program. It is a Stata comment, so the program still
/// renders and replays as valid source; [`exec_user_program`] reads it as the program option.
pub(crate) const SORTPRESERVE_MARKER: &str = "*! rustata: sortpreserve";

/// Whether a `program define` option word is `sortpreserve` (Stata accepts abbreviations down
/// to `sort`; black-box verified).
#[must_use]
pub(crate) fn is_sortpreserve_option(raw_name: &str) -> bool {
    raw_name.len() >= 4 && "sortpreserve".starts_with(raw_name)
}

/// Match Stata 19.5 exact-lowercase `program define` class option abbreviations (`r`..`rclass`,
/// `e`..`eclass`, `s`..`sclass`, `n`..`nclass`).
#[must_use]
pub(crate) fn parse_program_class_option(raw_name: &str) -> Option<ProgramClass> {
    if raw_name.is_empty() {
        return None;
    }
    if "rclass".starts_with(raw_name) {
        Some(ProgramClass::RClass)
    } else if "eclass".starts_with(raw_name) {
        Some(ProgramClass::EClass)
    } else if "sclass".starts_with(raw_name) {
        Some(ProgramClass::SClass)
    } else if "nclass".starts_with(raw_name) {
        Some(ProgramClass::NClass)
    } else {
        None
    }
}

/// Match Stata 19.5 exact-lowercase `byable(...)` program option (`by`..`byable`).
#[must_use]
pub(crate) fn is_byable_option(raw_name: &str) -> bool {
    raw_name.len() >= 2 && "byable".starts_with(raw_name)
}

/// Match Stata 19.5 exact-lowercase `properties(...)` program option (`prop`..`properties`).
#[must_use]
pub(crate) fn is_properties_option(raw_name: &str) -> bool {
    raw_name.len() >= 4 && "properties".starts_with(raw_name)
}

/// Match Stata 19.5 exact-lowercase `plugin` program option (`plug`..`plugin`).
#[must_use]
pub(crate) fn is_plugin_option(raw_name: &str) -> bool {
    raw_name.len() >= 4 && "plugin".starts_with(raw_name)
}

/// Record the `sortpreserve` program option on `program` (see [`SORTPRESERVE_MARKER`]).
pub(crate) fn mark_sortpreserve(program: &mut UserProgram) {
    if !is_sortpreserve_program(program) {
        let raw_source = if program.delimit_semicolon {
            format!("{SORTPRESERVE_MARKER};")
        } else {
            SORTPRESERVE_MARKER.to_string()
        };
        program.lines.insert(
            0,
            crate::session::ProgramLine {
                line_number: program.definition_line,
                raw_source,
            },
        );
    }
}

fn is_sortpreserve_program(program: &UserProgram) -> bool {
    program_markers(program).any(|line| line == SORTPRESERVE_MARKER)
}

/// The leading `*! rustata: ...` option-marker lines of `program` (normalizing optional `;`
/// terminator emitted for `#delimit ;` programs).
fn program_markers(program: &UserProgram) -> impl Iterator<Item = &str> {
    program
        .lines
        .iter()
        .map(|line| line.raw_source.trim().trim_end_matches(';'))
        .take_while(|line| line.starts_with("*! rustata: "))
}

/// `program define ..., byable(recall[, noheader] | onecall)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByableMode {
    /// Called once per `by` group (`mark` / `marksample` restrict to the group).
    Recall { noheader: bool },
    /// Called once; the program handles the groups itself (`_byvars`).
    OneCall,
}

/// Parse a `byable()` argument (`recall`, `recall, noheader`, `onecall`, with Stata's exact
/// lowercase abbreviations `r`..`recall`, `n`..`noheader`, `o`..`onecall`).
#[must_use]
pub(crate) fn parse_byable_option(arg: &str) -> Option<ByableMode> {
    let (main, noheader) = match arg.split_once(',') {
        Some((m, opts)) => {
            let opt = opts.trim();
            if opt.is_empty() || !"noheader".starts_with(opt) {
                return None;
            }
            (m, true)
        }
        None => (arg, false),
    };
    let mode = main.trim();
    if !mode.is_empty() && "recall".starts_with(mode) {
        Some(ByableMode::Recall { noheader })
    } else if !noheader && !mode.is_empty() && "onecall".starts_with(mode) {
        Some(ByableMode::OneCall)
    } else {
        None
    }
}

const BYABLE_RECALL_MARKER: &str = "*! rustata: byable(recall)";
const BYABLE_RECALL_NOHEADER_MARKER: &str = "*! rustata: byable(recall, noheader)";
const BYABLE_ONECALL_MARKER: &str = "*! rustata: byable(onecall)";

/// Record the `byable()` program option on `program` as a leading marker comment line.
pub(crate) fn mark_byable(program: &mut UserProgram, mode: ByableMode) {
    if program_byable(program).is_some() {
        return;
    }
    let marker = match mode {
        ByableMode::Recall { noheader: false } => BYABLE_RECALL_MARKER,
        ByableMode::Recall { noheader: true } => BYABLE_RECALL_NOHEADER_MARKER,
        ByableMode::OneCall => BYABLE_ONECALL_MARKER,
    };
    let raw_source = if program.delimit_semicolon {
        format!("{marker};")
    } else {
        marker.to_string()
    };
    program.lines.insert(
        0,
        crate::session::ProgramLine {
            line_number: program.definition_line,
            raw_source,
        },
    );
}

fn program_byable(program: &UserProgram) -> Option<ByableMode> {
    program_markers(program).find_map(|line| match line {
        BYABLE_RECALL_MARKER => Some(ByableMode::Recall { noheader: false }),
        BYABLE_RECALL_NOHEADER_MARKER => Some(ByableMode::Recall { noheader: true }),
        BYABLE_ONECALL_MARKER => Some(ByableMode::OneCall),
        _ => None,
    })
}

/// Original order and declared sort keys saved on entry to a `sortpreserve` program.
pub(crate) struct SortPreserve {
    /// Frame tempvar holding each observation's original position (`1..=N`).
    pub(crate) position_var: String,
    /// What tells its column from others with this name.
    column: u64,
    /// The state of that variable, which any change or move of its values renews.
    cells: u64,
    sort_keys: Vec<String>,
    /// The data frame in which the program began.
    frame: String,
}

thread_local! {
    /// The numbers `1..=N` of the last `sortpreserve` program, while some [`KeptPositions`] live.
    static POSITIONS: RefCell<(usize, Option<Arc<crate::dataset::ColumnData>>)> =
        const { RefCell::new((0, None)) };
}

/// While it lives, the `sortpreserve` programs called one after the other share the positions of
/// the observations, instead of writing them down for each call.
pub(crate) struct KeptPositions;

impl KeptPositions {
    pub(crate) fn new() -> Self {
        POSITIONS.with_borrow_mut(|(users, _)| *users += 1);
        Self
    }
}

impl Drop for KeptPositions {
    fn drop(&mut self) {
        POSITIONS.with_borrow_mut(|(users, positions)| {
            *users -= 1;
            if *users == 0 {
                *positions = None;
            }
        });
    }
}

/// The numbers `1..=rows` as a variable.
fn row_positions(rows: usize) -> Arc<crate::dataset::ColumnData> {
    use crate::dataset::{ColumnData, PackedCol, PackedLong};
    POSITIONS.with_borrow_mut(|(users, kept)| {
        if let Some(positions) = kept.as_ref().filter(|kept| kept.len() == rows) {
            return Arc::clone(positions);
        }
        *kept = None;
        let positions: PackedCol<PackedLong> =
            (1..=rows).map(|i| PackedLong::finite(i as i32)).collect();
        let positions = Arc::new(ColumnData::Long(positions));
        *kept = (*users > 0).then(|| Arc::clone(&positions));
        positions
    })
}

/// Enter a `sortpreserve` program: like Stata 19.5, record each observation's position in a
/// temporary variable (visible to the program: `c(k)` grows by one) and the declared sort order.
pub(crate) fn begin_sortpreserve(session: &mut StataSession) -> Result<SortPreserve, SessionError> {
    let sort_keys = session.dataset().sort_keys().to_vec();
    let position_var = session.allocate_tempvar();
    let positions = row_positions(session.dataset().n_obs());
    let variable = crate::dataset::StataVariable::with_arc(position_var.clone(), positions);
    let data = session.dataset_mut();
    data.with_hidden_names(|data| data.add_variable_unchecked_valid(variable))?;
    let var = data.variables().last();
    let states = var.map(|var| (var.column_epoch(), var.cells_epoch()));
    let (column, cells) = states.unwrap_or_default();
    Ok(SortPreserve {
        position_var,
        column,
        cells,
        sort_keys,
        frame: session.current_frame_name().to_string(),
    })
}

/// Leave a `sortpreserve` program (normally or with an error): put the observations back, drop
/// the position variable and declare the sort keys of the entry again. Data that the program
/// preserved are back already, see [`StataSession::restore_at_program_end`].
///
/// Black-box Stata 19.5: first each row goes to its old place. That stops at the first row that
/// has none, because the program added it, because another row is there already, or because fewer
/// rows are left than its place says. Then the rows are sorted by the keys and the old place. That
/// has work after such a stop or when the program changed a key (`replace k = mod(k, 2)` on data
/// sorted by `k`), and moves the random numbers behind `sort` like any other sort. When a saved key
/// no longer exists by name (dropped or renamed, even if the program then sorted on something
/// else), nothing is restored: the rows stay in the program's order under the program's `sortedby`
/// (`drop j; sort id` exits sorted by `id`; `rename j jj` leaves `k jj`), and only the position
/// variable is dropped.
/// The first step needs the old places as a `long` or a `double`. Behind `compress` they are a `byte`
/// or an `int`, and the sort has all the work.
/// Nothing is restored when the program dropped the position variable. A program that ends in another
/// data frame leaves the first one as it is (without the variable, which Stata leaves behind there).
/// If the other one is a copy, with the variable, its rows are put back in the same way.
pub(crate) fn end_sortpreserve(session: &mut StataSession, saved: SortPreserve) {
    if session.current_frame_name() != saved.frame {
        // What the program preserved there comes back later, with the variable.
        session.remove_from_preserved(&saved.frame, &saved.position_var, saved.column);
        if let Ok(data) = session.frame_dataset_mut(&saved.frame) {
            data.remove_column(&saved.position_var, saved.column);
        }
    }
    let Some(position) = session.dataset().variable_index(&saved.position_var) else {
        return;
    };
    let keys = saved.sort_keys.iter();
    let keys = keys.map(|key| session.dataset().variable_index(key));
    let Some(mut keys) = keys.collect::<Option<Vec<_>>>() else {
        let _ = session.dataset_mut().remove_variable(&saved.position_var);
        return;
    };
    let threads = session.processors();
    // Every row is where it was, and the keys are in order, so the old place has no work to do.
    let data = session.dataset();
    if data.variables()[position].cells_epoch() == saved.cells && data.rows_in_order(&keys, threads)
    {
        debug_assert!(rows_at_old_places(data.variables()[position].data()).is_none());
        let _ = session.dataset_mut().remove_variable(&saved.position_var);
        session.dataset_mut().set_sort_keys(saved.sort_keys);
        return;
    }
    use crate::dataset::ColumnData::{Double, Long};
    let places = session.dataset().variables()[position].data();
    let are_places = matches!(places, Long(_) | Double(_));
    if let Some(order) = are_places.then(|| rows_at_old_places(places)).flatten() {
        session
            .dataset_mut()
            .permute_rows_unchecked_with_threads(&order, threads);
    }
    keys.push(position);
    if let Some(order) = session.order_of_added_rows(&keys) {
        session
            .dataset_mut()
            .permute_rows_unchecked_with_threads(&order, threads);
    }
    let _ = session.dataset_mut().remove_variable(&saved.position_var);
    session.dataset_mut().set_sort_keys(saved.sort_keys);
}

/// The rows, each at the place that `position` says, as far as Stata gets before it finds a row
/// without one. `None` when they stay where they are.
fn rows_at_old_places(position: &crate::dataset::ColumnData) -> Option<Vec<usize>> {
    let n = position.len();
    let old_place = |row| {
        let place = position.get_num(row).and_then(|place| place.finite());
        place.map_or(usize::MAX, |place| (place as usize).wrapping_sub(1))
    };
    let start = (0..n).find(|&row| old_place(row) != row)?;
    let mut order: Vec<usize> = (0..n).collect();
    for place in start..n {
        loop {
            let target = old_place(order[place]);
            if target == place {
                break;
            }
            // Also stops at the second row from the same place, a copy that `expand` made.
            if target >= n || old_place(order[target]) == target {
                return Some(order);
            }
            order.swap(place, target);
        }
    }
    Some(order)
}

fn exec_user_program(
    session: &mut StataSession,
    program: &Arc<StoredProgram>,
    args_text: &str,
    depth: usize,
) -> Result<(), SessionError> {
    session.push_local_frame();
    let sortpreserve = if is_sortpreserve_program(program) {
        match begin_sortpreserve(session) {
            Ok(saved) => {
                session.set_local_macro("_sortindex", saved.position_var.clone());
                Some(saved)
            }
            Err(err) => {
                session.drop_local_frame();
                return Err(err);
            }
        }
    } else {
        None
    };
    session.push_program_class(program.class);
    session.with_unnoted_spine(ado_spine::enter_program);
    // Black-box Stata 19.5: a `version` statement inside a program holds only until the program
    // returns (callees inherit it; `c(version)` is the caller's again afterwards).
    let caller_versions = session.versions();
    let caller_rng = session.rng_setting();
    let caller_own_dates = session.replace_own_dates(false);
    session.set_arguments(args_text);

    let stream = control_flow::LineStream::of_program(program);
    let run_result = control_flow::keep_else_state(session, |session| {
        execute_lines(session, &program.name, stream, None, depth + 1)
    });
    session.with_unnoted_spine(ado_spine::exit_program);
    session.replace_own_dates(caller_own_dates);
    session.set_versions(caller_versions);
    session.select_rng(caller_rng);
    if let Some(saved) = sortpreserve {
        session.restore_at_program_end();
        end_sortpreserve(session, saved);
    }
    session.pop_program_class();
    session.drop_local_frame();
    run_result.map(|_| ())
}

fn tokenize_program_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    visit_program_args(args, |text| out.push(text.to_string()));
    out
}

/// Hand each argument of the text `args` that a program is called with to `visit`.
pub(crate) fn visit_program_args(args: &str, mut visit: impl FnMut(&str)) {
    let bytes = args.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"`\"") {
            i += 2;
            let start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i..].starts_with(b"`\"") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"\"'") {
                    depth -= 1;
                    if depth == 0 {
                        visit(&args[start..i]);
                        i += 2;
                        break;
                    }
                    i += 2;
                } else {
                    let ch = args[i..].chars().next().expect("valid char boundary");
                    i += ch.len_utf8();
                }
            }
        } else if bytes[i] == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            visit(&args[start..i]);
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            visit(&args[start..i]);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MacroTarget {
    Local,
    Global,
    /// `c_local`: a local of the caller's frame.
    CallerLocal,
}

fn exec_macro_assignment_to(
    session: &mut StataSession,
    target: MacroTarget,
    rest: &str,
) -> Result<(), SessionError> {
    if macros::starts_with_wide_blank(rest) {
        return Err(SessionError::runtime(
            199,
            "unrecognized command: no-break space behind its name",
        ));
    }
    if target == MacroTarget::CallerLocal {
        let rest = rest.trim();
        let (name, _) = split_first_word(rest);
        let name = name
            .split(['=', ':'])
            .next()
            .unwrap_or_default()
            .to_string();
        if name.is_empty() {
            return Err(SessionError::syntax("c_local requires a macro name"));
        }
        // Evaluate in the current frame, then move the value to the caller's frame.
        let saved = session.local_macro(&name).map(str::to_string);
        exec_macro_assignment(session, false, rest)?;
        let value = session.local_macro(&name).unwrap_or_default().to_string();
        match saved {
            Some(old) => session.set_local_macro(name.clone(), old),
            None => session.remove_local_macro(&name),
        }
        session.set_caller_local_macro(name, value);
        return Ok(());
    }
    exec_macro_assignment(session, target == MacroTarget::Global, rest)
}

fn exec_macro_assignment(
    session: &mut StataSession,
    is_global: bool,
    rest: &str,
) -> Result<(), SessionError> {
    let rest = rest.trim_ascii_start().trim_end();
    // `local ++x` / `local --x`
    for (op, delta) in [("++", 1.0), ("--", -1.0)] {
        if let Some(name) = rest.strip_prefix(op).filter(|_| !is_global) {
            return increment_local(session, name.trim(), delta);
        }
    }
    let name_len = rest
        .bytes()
        .take_while(|b| macros::is_macro_name_byte(*b))
        .count();
    // `local x--` is not an increment: Stata stores the literal text `--`.
    let (name, tail) = rest.split_at(name_len);
    let name_ok = if is_global {
        // Black-box Stata 19.5: a global name may not start with `_` (`global _x 1` is r(198);
        // `macro drop _x` and `local _x` are fine) and has at most 32 characters.
        macros::is_global_macro_name(name) && !name.starts_with('_') && name.chars().count() <= 32
    } else {
        macros::is_local_macro_name(name)
    };
    // `local a.b 5` is r(198) in Stata, while `local a-b 5` stores `-b 5`.
    if !name_ok || tail.starts_with('.') {
        return Err(SessionError::syntax(format!(
            "invalid macro name `{}`",
            rest.split_whitespace().next().unwrap_or("")
        )));
    }
    let tail = tail.trim_start();
    let value = if tail.is_empty() {
        String::new()
    } else if let Some(spec) = tail.strip_prefix(':') {
        macros::eval_extended_function(session, spec)?
    } else if let Some(expr_src) = tail.strip_prefix('=') {
        expression_text(session, &macro_expression(session, expr_src.trim())?)
    } else {
        macro_literal_value(tail)?
    };

    if is_global {
        session.set_global_macro(name, value);
    } else {
        session.set_local_macro(name, value);
    }
    Ok(())
}

/// The value of `local name = exp`. Black-box Stata 19.5: behind the expression an `in` can stand,
/// whose first row gives the value.
fn macro_expression(session: &StataSession, source: &str) -> Result<StataScalar, SessionError> {
    let Err(error) = expr::parse_expr(source) else {
        return eval_scalar_expr(session, source);
    };
    let Ok((exp, None, Some(rows))) = crate::commands::extract_if_in_after_exp(source) else {
        return Err(error);
    };
    let mask = crate::commands::eval_row_mask(session, None, Some(&rows))?;
    let first = mask.iter().position(|kept| *kept);
    let first =
        first.ok_or_else(|| SessionError::runtime(198, "observation numbers out of range"))?;
    let value = expr::eval_expr(&expr::parse_expr(exp.trim())?, session, Some(first))?;
    Ok(expr::stata_value_to_scalar(value))
}

/// What `local name = exp` / `global name = exp` stores for the `value` of the expression.
fn expression_text(session: &StataSession, value: &StataScalar) -> String {
    let text = value.to_macro_string();
    // Black-box Stata 19.5: under `version < 13`, `local/global name = expr` trims leading
    // ASCII spaces (preserving leading tabs and trailing blanks: `v12: "  a  " -> "a  "`,
    // `char(9) + "  a"` keeps length 4).
    if session.version_num() < 13.0 {
        return text.trim_start_matches(' ').to_string();
    }
    text
}

/// The value of `local name text` / `global name text`. Black-box Stata 19.5: text that starts
/// AND ends with a simple `"` loses that outer pair even when it contains inner quotes
/// (`"a" "b"` -> `a" "b`, `" "p q" "r" "` -> ` "p q" "r" `, `""a""` -> `"a"`); text that starts
/// with `"` but ends otherwise (`"a"b`) is r(198). The same goes for compound quotes, whether or
/// not those inside have a partner.
fn macro_literal_value(tail: &str) -> Result<String, SessionError> {
    if let Some(after) = tail.strip_prefix("`\"") {
        return match after.strip_suffix("\"'") {
            Some(inner) => Ok(inner.to_string()),
            None => Err(SessionError::syntax("invalid syntax")),
        };
    }
    if let Some(after) = tail.strip_prefix('"') {
        return match after.strip_suffix('"') {
            Some(inner) => Ok(inner.to_string()),
            None => Err(SessionError::syntax("invalid syntax")),
        };
    }
    Ok(tail.to_string())
}

/// Compound quotes `` `"..."' `` opened in `text` and not closed by its end.
fn open_compound_quotes(text: &str) -> usize {
    let bytes = text.as_bytes();
    let (mut depth, mut i) = (0usize, 0usize);
    while i < bytes.len() {
        match (bytes[i], bytes.get(i + 1)) {
            (b'`', Some(b'"')) => {
                depth += 1;
                i += 2;
            }
            (b'"', Some(b'\'')) if depth > 0 => {
                depth -= 1;
                i += 2;
            }
            _ => i += 1,
        }
    }
    depth
}

/// `local ++name` / `local --name`. Black-box Stata 19.5: the macro must exist (r(111)) and hold
/// a number as it is typed, not an expression, a name or a missing value (r(109)).
fn increment_local(session: &mut StataSession, name: &str, delta: f64) -> Result<(), SessionError> {
    if !name.is_empty() && !macros::is_local_macro_name(name) {
        return Err(SessionError::syntax(format!("invalid macro name `{name}`")));
    }
    let current = session.local_macro(name).unwrap_or_default().trim();
    if current.is_empty() {
        return Err(SessionError::runtime(111, format!("{name} not found")));
    }
    let value = current
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| SessionError::type_mismatch(format!("macro `{name}` is not numeric")))?;
    let value = StataScalar::from_f64(value + delta).to_macro_string();
    session.put_local_macro(name, &value);
    Ok(())
}

fn exec_frame_command(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    line_number: usize,
    rest: &str,
) -> Result<Flow, SessionError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        let cur = session.current_frame_name().to_string();
        session.write_output_line(&format!("  (current frame is {cur})"));
        return Ok(Flow::Normal);
    }
    // `frame <framename>: <stata_command>` prefix form.
    if let Some((head, cmd_tail)) = trimmed.split_once(':') {
        let head_trim = head.trim();
        if !head_trim.contains(char::is_whitespace) && is_valid_stata_name(head_trim) {
            let prev = session.current_frame_name().to_string();
            session.frame_change(head_trim)?;
            let res = execute_expanded(session, ctx, line_number, cmd_tail.trim());
            if session.frame_exists(&prev) {
                let _ = session.frame_change(&prev);
            }
            return res;
        }
    }
    let (sub, tail) = split_first_word(trimmed);
    let sub_lower = sub.to_ascii_lowercase();
    match sub_lower.as_str() {
        "create" => {
            let trimmed_tail = tail.trim();
            let (name, var_spec) = split_first_word(trimmed_tail);
            if name.is_empty() {
                return Err(SessionError::syntax("frame create requires a frame name"));
            }
            if !is_valid_stata_name(name) {
                return Err(SessionError::syntax(format!("invalid frame name `{name}`")));
            }
            let mut ds = crate::dataset::StataDataset::new();
            // Optional typed varlist: `frame create name [type] var | type(v1 v2 ...)`
            // Black-box Stata 19.5: untyped variables default to `double`; unparenthesized
            // `type var` applies only to the next variable; `type(v1 v2 ...)` applies to every
            // variable inside the parentheses.
            let mut pending_type: Option<crate::dataset::StataStorageType> = None;
            let bytes = var_spec.as_bytes();
            let mut pos = 0usize;
            while pos < bytes.len() {
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos >= bytes.len() {
                    break;
                }
                let start = pos;
                while pos < bytes.len()
                    && !bytes[pos].is_ascii_whitespace()
                    && bytes[pos] != b'('
                    && bytes[pos] != b')'
                {
                    pos += 1;
                }
                let word = &var_spec[start..pos];
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b'(' {
                    let Some(st) = parse_frame_storage_type(word) else {
                        return Err(SessionError::syntax(format!(
                            "invalid variable name `{word}(` in frame create"
                        )));
                    };
                    if pending_type.is_some() {
                        return Err(SessionError::syntax(
                            "unexpected storage type in frame create",
                        ));
                    }
                    let close = var_spec[pos + 1..]
                        .find(')')
                        .ok_or_else(|| SessionError::syntax("unmatched `(` in frame create"))?;
                    let inner = &var_spec[pos + 1..pos + 1 + close];
                    for vtok in inner.split_whitespace() {
                        if !is_valid_stata_name(vtok) {
                            return Err(SessionError::syntax(format!(
                                "invalid variable name `{vtok}` in frame create"
                            )));
                        }
                        let col = crate::dataset::ColumnData::empty_of_type(st, 0);
                        let var = crate::dataset::StataVariable::new(vtok.to_string(), col);
                        ds.add_variable(var)?;
                    }
                    pos = pos + 1 + close + 1;
                    continue;
                }
                if word.is_empty() {
                    return Err(SessionError::syntax("unexpected `)` in frame create"));
                }
                if pending_type.is_none()
                    && let Some(st) = parse_frame_storage_type(word)
                {
                    pending_type = Some(st);
                    continue;
                }
                if !is_valid_stata_name(word) {
                    return Err(SessionError::syntax(format!(
                        "invalid variable name `{word}` in frame create"
                    )));
                }
                let st = pending_type
                    .take()
                    .unwrap_or_else(|| session.default_numeric_type());
                let col = crate::dataset::ColumnData::empty_of_type(st, 0);
                let var = crate::dataset::StataVariable::new(word.to_string(), col);
                ds.add_variable(var)?;
            }
            if pending_type.is_some() {
                return Err(SessionError::syntax(
                    "variable name required after type in frame create",
                ));
            }
            session.frame_create(name, ds)?;
            Ok(Flow::Normal)
        }
        "change" => {
            let name = tail.trim();
            if name.is_empty() {
                return Err(SessionError::syntax("frame change requires a frame name"));
            }
            session.frame_change(name)?;
            Ok(Flow::Normal)
        }
        "copy" => {
            let (main, opts_raw) = crate::commands::split_options(tail);
            let mut replace = false;
            for opt in crate::commands::parse_options(opts_raw)? {
                if opt.name.eq_ignore_ascii_case("replace") && opt.arg.is_none() {
                    replace = true;
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {} not allowed", opt.name),
                    ));
                }
            }
            let names: Vec<&str> = main.split_whitespace().collect();
            if names.len() != 2 {
                return Err(SessionError::syntax(
                    "frame copy requires source and destination frame names",
                ));
            }
            session.frame_copy(names[0], names[1], replace)?;
            // To Stata, a copy without observations never had one.
            let copy = session.frame_dataset_mut(names[1])?;
            if copy.n_obs() == 0 {
                copy.set_former_row(crate::dataset::FormerRow::default());
            }
            Ok(Flow::Normal)
        }
        "drop" => {
            let name = tail.trim();
            if name.is_empty() {
                return Err(SessionError::syntax("frame drop requires a frame name"));
            }
            // Black-box Stata 19.5: a condition, weight or option is an error, and each name may
            // have quotes.
            let parts = ado_loader::bind_command_line(session, "[anything]", tail)?;
            let list = parts.iter().rev().find(|(part, _)| part == "anything");
            let patterns = macros::unquoted_elements(list.map_or("", |(_, list)| list))?;
            // Names and patterns without a frame count only if none has one. Nothing is dropped if
            // the current frame is among them.
            let mut names: Vec<String> = session.frame_names();
            names.retain(|frame| {
                (patterns.iter()).any(|pattern| crate::commands::wildcard_match(pattern, frame))
            });
            if names.is_empty() {
                return Err(SessionError::runtime(
                    111,
                    format!("frame {name} not found"),
                ));
            }
            if names
                .iter()
                .any(|frame| frame == session.current_frame_name())
            {
                return Err(SessionError::runtime(119, "cannot drop current frame"));
            }
            for frame in &names {
                session.frame_drop(frame)?;
            }
            Ok(Flow::Normal)
        }
        "rename" => {
            let names: Vec<&str> = tail.split_whitespace().collect();
            if names.len() != 2 {
                return Err(SessionError::syntax(
                    "frame rename requires old and new frame names",
                ));
            }
            session.frame_rename(names[0], names[1])?;
            Ok(Flow::Normal)
        }
        "dir" => {
            let cur = session.current_frame_name().to_string();
            let names = session.frame_names();
            for name in &names {
                let marker = if *name == cur { "*" } else { " " };
                session.write_output_line(&format!("{marker} {name}"));
            }
            session.r_returns_mut().clear();
            session.r_returns_mut().set_macro("frames", names.join(" "));
            Ok(Flow::Normal)
        }
        "pwf" => {
            let cur = session.current_frame_name().to_string();
            session.write_output_line(&format!("  (current frame is {cur})"));
            session.r_returns_mut().clear();
            session.r_returns_mut().set_macro("currentframe", cur);
            Ok(Flow::Normal)
        }
        "reset" => {
            session.frame_reset();
            Ok(Flow::Normal)
        }
        "post" => {
            let (fname, exprs_raw) = split_first_word(tail);
            if fname.is_empty() {
                return Err(SessionError::syntax("frame post requires a frame name"));
            }
            // Parse parenthesized expressions `(exp1) (exp2) ...`.
            let mut vals = Vec::new();
            let mut s = exprs_raw.trim();
            while !s.is_empty() {
                if !s.starts_with('(') {
                    return Err(SessionError::syntax(
                        "frame post expressions must be parenthesized",
                    ));
                }
                let mut depth = 0usize;
                let mut in_q = false;
                let mut end = None;
                for (i, b) in s.bytes().enumerate() {
                    match b {
                        b'"' => in_q = !in_q,
                        b'(' if !in_q => depth += 1,
                        b')' if !in_q => {
                            depth -= 1;
                            if depth == 0 {
                                end = Some(i);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let end =
                    end.ok_or_else(|| SessionError::syntax("unterminated '(' in frame post"))?;
                let inner = s[1..end].trim();
                let ast = crate::runtime::expr::parse_expr(inner)?;
                let v = session.with_own_dates(|session| {
                    crate::runtime::expr::eval_expr(&ast, session, None)
                })?;
                vals.push(v);
                s = s[end + 1..].trim();
            }
            let ds = session.frame_dataset_mut(fname)?;
            if ds.variables().len() != vals.len() {
                return Err(SessionError::syntax(format!(
                    "frame post: expected {} values, got {}",
                    ds.variables().len(),
                    vals.len()
                )));
            }
            let var_names: Vec<String> = ds.variables().iter().map(|v| v.name.clone()).collect();
            let row = ds.n_obs();
            ds.set_obs(row + 1)?;
            for (vname, val) in var_names.into_iter().zip(vals) {
                ds.set_cell(&vname, row, val)?;
            }
            Ok(Flow::Normal)
        }
        "put" => {
            // `frame put [varlist] [if] [in], into(newframename)`
            let (main, opts_raw) = crate::commands::split_options(tail);
            let mut into: Option<String> = None;
            for opt in crate::commands::parse_options(opts_raw)? {
                if opt.name.eq_ignore_ascii_case("into") && opt.arg.is_some() {
                    into = opt.arg.map(|s| s.trim().to_string());
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {} not allowed", opt.name),
                    ));
                }
            }
            let into = into
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("option into() required"))?;
            let (vars_raw, if_expr, in_range) = crate::commands::extract_if_in(main)?;
            let keep_vars =
                crate::commands::resolve_varlist(session.dataset(), vars_raw.trim(), true)?;
            let mask = session.with_own_dates(|session| {
                crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())
            })?;
            let mut subset = session.dataset().clone();
            subset.retain_rows(&mask)?;
            subset.set_active_sample(None)?;
            // A new frame without observations never had one.
            subset.set_former_row(crate::dataset::FormerRow::default());
            let all_names: Vec<String> =
                subset.variables().iter().map(|v| v.name.clone()).collect();
            for v in all_names {
                if !keep_vars.contains(&v) {
                    let _ = subset.remove_variable(&v);
                }
            }
            session.frame_create(&into, subset)?;
            Ok(Flow::Normal)
        }
        other => Err(SessionError::not_implemented(format!("frame {other}"))),
    }
}

/// Execute `fvset base #|first|last|freq|none varlist` / `fvset clear varlist|_all` / `fvset report`.
fn exec_fvset(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let Some(&sub) = toks.first() else {
        return Err(SessionError::syntax("fvset requires a subcommand"));
    };
    let sub_l = sub.to_ascii_lowercase();
    if sub_l == "base" {
        if toks.len() < 3 {
            return Err(SessionError::syntax(
                "fvset base requires a base spec and varlist",
            ));
        }
        // Black-box Stata 19.5: an abbreviation is stored in full, but upper-case letters are r(198).
        let spec = match toks[1] {
            "f" | "fi" | "fir" | "firs" | "first" => "first",
            "l" | "la" | "las" | "last" => "last",
            "freq" | "frequ" | "freque" | "frequen" | "frequent" => "frequent",
            "none" | "default" => toks[1],
            level if level.parse::<u32>().is_ok() => level,
            other => {
                let what = format!("fvset base: invalid base specification `{other}`");
                return Err(SessionError::runtime(198, what));
            }
        };
        let vars_raw = toks[2..].join(" ");
        let vars = crate::commands::resolve_varlist(session.dataset(), &vars_raw, false)?;
        for v in vars {
            if spec == "default" {
                session
                    .dataset_mut()
                    .characteristics_mut()
                    .remove(&(v, "_fv_base".to_string()));
            } else {
                session
                    .dataset_mut()
                    .characteristics_mut()
                    .insert((v, "_fv_base".to_string()), spec.to_string());
            }
        }
        Ok(())
    } else if sub_l == "clear" {
        let vars_raw = toks[1..].join(" ");
        if vars_raw.trim() == "_all" || vars_raw.trim().is_empty() {
            session
                .dataset_mut()
                .characteristics_mut()
                .retain(|(_, cname), _| cname != "_fv_base");
        } else {
            let vars = crate::commands::resolve_varlist(session.dataset(), &vars_raw, false)?;
            for v in vars {
                session
                    .dataset_mut()
                    .characteristics_mut()
                    .remove(&(v, "_fv_base".to_string()));
            }
        }
        Ok(())
    } else if sub_l == "report" {
        Ok(())
    } else {
        Err(SessionError::not_implemented(format!("fvset {sub}")))
    }
}

/// Whether a failing `xt*` command rejected its main varlist before consulting the panel
/// declaration (black-box Stata 19.5: `xtreg, fe` (r(100)/r(301)) and `xtreg y ghost, fe`
/// (main-varlist r(111)) leave `_TS*` unset, while option errors such as `vce(cluster ghost)`
/// or `if 0` / bad option keep `_TSpanel`/`_TStvar` populated).
fn should_rollback_legacy_xt_sync(err: &SessionError, rest: &str) -> bool {
    if matches!(err.rc(), 100 | 301) {
        return true;
    }
    if err.rc() != 111 {
        return false;
    }
    let (main, opts) = crate::commands::split_options(rest);
    if opts.trim().is_empty() {
        return true;
    }
    let msg = err.to_string();
    let missing_tok = msg
        .strip_prefix("variable ")
        .and_then(|s| s.split_whitespace().next());
    match missing_tok {
        Some(tok) => main.split_whitespace().any(|w| {
            let stripped = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            w == tok || stripped == tok || w.ends_with(&format!(".{tok}"))
        }),
        None => false,
    }
}

/// Parse whitespace-separated `a` or `a=b` (including `a = b`, `a= b`, `a =b`) pairs.
fn parse_eq_pairs(text: &str) -> Result<Vec<(String, Option<String>)>, SessionError> {
    let raw: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<(String, Option<String>)> = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let tok = raw[i];
        if tok == "=" {
            return Err(SessionError::syntax("unexpected `=`"));
        }
        if let Some((lhs, rhs)) = tok.split_once('=') {
            if lhs.is_empty() {
                return Err(SessionError::syntax("missing left-hand name before `=`"));
            }
            if rhs.is_empty() {
                let Some(next) = raw.get(i + 1) else {
                    return Err(SessionError::syntax("missing right-hand name after `=`"));
                };
                out.push((lhs.to_string(), Some((*next).to_string())));
                i += 2;
            } else {
                out.push((lhs.to_string(), Some(rhs.to_string())));
                i += 1;
            }
        } else if raw.get(i + 1) == Some(&"=") {
            let Some(rhs) = raw.get(i + 2) else {
                return Err(SessionError::syntax("missing right-hand name after `=`"));
            };
            out.push((tok.to_string(), Some((*rhs).to_string())));
            i += 3;
        } else if let Some(next) = raw.get(i + 1)
            && let Some(rhs) = next.strip_prefix('=')
            && !rhs.is_empty()
        {
            out.push((tok.to_string(), Some(rhs.to_string())));
            i += 2;
        } else {
            out.push((tok.to_string(), None));
            i += 1;
        }
    }
    Ok(out)
}

/// Execute `frlink 1:1|m:1 varlist, frame(framename) [generate(newvar)]`.
fn exec_frlink(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(rest);
    let mut frame_name: Option<String> = None;
    let mut gen_name: Option<String> = None;
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "frame" && opt.arg.is_some() {
            frame_name = opt.arg.map(|s| s.trim().to_string());
        } else if l.len() >= 3 && "generate".starts_with(&l) && opt.arg.is_some() {
            gen_name = opt.arg.map(|s| s.trim().to_string());
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }
    let frame_arg = frame_name
        .filter(|s| !s.is_empty())
        .ok_or_else(|| SessionError::syntax("frlink requires option frame()"))?;
    let mut frame_toks = frame_arg.split_whitespace();
    let frame = frame_toks
        .next()
        .ok_or_else(|| SessionError::syntax("frlink requires option frame()"))?
        .to_string();
    let frame_extra_keys: Vec<String> = frame_toks.map(str::to_string).collect();
    let link_var = gen_name.unwrap_or_else(|| frame.clone());
    let (body, if_expr, in_range) = crate::commands::extract_if_in(main)?;
    let mut toks = body.split_whitespace();
    let Some(rel) = toks.next() else {
        return Err(SessionError::syntax("frlink requires 1:1 or m:1"));
    };
    let one_to_one = match rel.to_ascii_lowercase().as_str() {
        "1:1" => true,
        "m:1" => false,
        other => {
            return Err(SessionError::syntax(format!(
                "frlink: expected 1:1 or m:1, got {other}"
            )));
        }
    };
    let after_rel = body.trim().strip_prefix(rel).unwrap_or("").trim();
    let parsed_pairs = parse_eq_pairs(after_rel)?;
    if parsed_pairs.is_empty() {
        return Err(SessionError::syntax("frlink requires match variable(s)"));
    }
    let mut cur_keys = Vec::new();
    let mut tgt_keys = Vec::new();
    if !frame_extra_keys.is_empty() {
        for (a, rhs) in &parsed_pairs {
            if rhs.is_some() {
                return Err(SessionError::syntax(
                    "frlink: cannot combine `var1=var2` with match variables inside frame()",
                ));
            }
            cur_keys.push(a.clone());
        }
        if frame_extra_keys.len() != cur_keys.len() {
            return Err(SessionError::runtime(
                198,
                "number of match variables in frame() does not match current frame",
            ));
        }
        tgt_keys = frame_extra_keys;
    } else {
        for (a, b) in parsed_pairs {
            cur_keys.push(a.clone());
            tgt_keys.push(b.unwrap_or(a));
        }
    }
    let mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let target_ds = session.frame_dataset_mut(&frame)?.clone();
    let cur_ds = session.dataset();

    // Verify all key variables exist and match in string vs numeric kind (`r(459)` on mismatch).
    for (ck, tk) in cur_keys.iter().zip(&tgt_keys) {
        let cv = cur_ds
            .variable(ck)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {ck} not found")))?;
        let tv = target_ds.variable(tk).ok_or_else(|| {
            SessionError::runtime(111, format!("variable {tk} not found in frame {frame}"))
        })?;
        if cv.storage_type().is_string() != tv.storage_type().is_string() {
            return Err(SessionError::runtime(
                459,
                format!("type mismatch between {ck} and {tk} in frame {frame}"),
            ));
        }
    }

    session.inner_sort_by_names(&cur_keys);
    let target_columns = tgt_keys.iter().map(|key| target_ds.variable_index(key));
    session.inner_sort_of(&target_ds, &target_columns.flatten().collect::<Vec<_>>());
    let target = frame_links::FrameKeys::of(&target_ds, &tgt_keys)?;
    let columns_of = |ds: &crate::dataset::StataDataset, names: &[String]| -> Vec<usize> {
        names.iter().filter_map(|n| ds.variable_index(n)).collect()
    };
    let rows: Vec<usize> = (0..cur_ds.n_obs()).filter(|&row| mask[row]).collect();
    let matches = frame_links::matches(
        (cur_ds, &columns_of(cur_ds, &cur_keys)),
        &rows,
        one_to_one,
        (&target_ds, &columns_of(&target_ds, &tgt_keys)),
        session.processors(),
    )
    .ok_or_else(|| {
        SessionError::runtime(
            459,
            "variables do not uniquely identify observations in current frame",
        )
    })?;
    let mut link_vals = vec![crate::dataset::PackedLong::MISSING_DOT; cur_ds.n_obs()];
    let mut unmatched = 0usize;
    for (row, found) in matches {
        match found {
            Some(found) => {
                let number = crate::dataset::StataNum::Finite((found + 1) as f64);
                link_vals[row] = number.to_packed_long();
            }
            None => unmatched += 1,
        }
    }
    let var = crate::dataset::StataVariable::new(
        link_var.clone(),
        crate::dataset::ColumnData::Long(crate::dataset::PackedCol::from(link_vals)),
    );
    session.dataset_mut().add_variable(var)?;
    let chars = session.dataset_mut().characteristics_mut();
    chars.insert((link_var.clone(), "frlink_frame".to_string()), frame);
    chars.insert(
        (link_var.clone(), "frlink_cur_keys".to_string()),
        cur_keys.join(" "),
    );
    chars.insert(
        (link_var.clone(), "frlink_tgt_keys".to_string()),
        tgt_keys.join(" "),
    );
    chars.insert(
        (link_var.clone(), "frlink_target_sig".to_string()),
        target.signature,
    );
    chars.insert(
        (link_var.clone(), "frlink_target_keys".to_string()),
        target.texts,
    );
    session.r_returns_mut().clear();
    session.r_returns_mut().set_scalar(
        "unmatched",
        crate::session::StataScalar::Float(unmatched as f64),
    );
    Ok(())
}

/// Execute `frget varlist, from(linkvar) [prefix(...) suffix(...) exclude(varlist)]` or
/// `frget newvar = oldvar [...], from(linkvar)`.
///
/// Black-box Stata 19.5: either all new variables are made or none. `r(k)` counts them, `r(newlist)`
/// and `r(srclist)` name them, `r(excluded)` names what the list had besides, and after r(110)
/// `r(dups)` names the new ones that exist.
fn exec_frget(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(rest);
    let mut options: [Option<String>; 4] = Default::default();
    for opt in crate::commands::parse_options(opts_raw)? {
        let forms = [("from", 4), ("prefix", 3), ("suffix", 3), ("exclude", 2)];
        let is = |(full, least): &(&str, usize)| {
            opt.raw_name.len() >= *least && full.starts_with(&opt.raw_name)
        };
        let place = forms.iter().position(is);
        match (place.filter(|&at| options[at].is_none()), opt.arg) {
            (Some(at), Some(text)) => {
                let text = text.trim();
                let inner = text.strip_prefix('"').and_then(|t| t.strip_suffix('"'));
                let text = inner.unwrap_or(text);
                // For a prefix or suffix, blanks in quotes are a wrong name and not an empty one.
                let is_part = matches!(forms[at].0, "prefix" | "suffix");
                let keep = is_part && text.trim().is_empty();
                options[at] = Some(if keep { text } else { text.trim() }.to_string());
            }
            _ => return Err(SessionError::option_not_allowed(&opt.raw_name)),
        }
    }
    let [link_var, prefix, suffix, exclude] = options.map(Option::unwrap_or_default);
    if main.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if link_var.is_empty() {
        return Err(SessionError::syntax("frget requires option from()"));
    }
    let links = crate::commands::resolve_varlist_repeats(session.dataset(), &link_var)?;
    let [link_var] = links.try_into().map_err(|_| {
        SessionError::runtime(
            103,
            format!("from({link_var}) names more than one variable"),
        )
    })?;
    session.r_returns_mut().clear();
    let target_frame = session
        .dataset()
        .characteristic(&link_var, "frlink_frame")
        .map(str::to_string)
        .ok_or_else(|| SessionError::syntax(format!("variable {link_var} is not a frame link")))?;
    let cur_keys: Vec<String> = session
        .dataset()
        .characteristic(&link_var, "frlink_cur_keys")
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let tgt_keys: Vec<String> = session
        .dataset()
        .characteristic(&link_var, "frlink_tgt_keys")
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let target_ds = session.frame_dataset_mut(&target_frame)?.clone();

    // Verify target frame link integrity and resolve live row positions from each row's
    // established link key (stored at `frlink` time) so that:
    // - re-sorting or editing non-key variables in the target frame retrieves live updated rows;
    // - editing match variables in the current frame preserves the established link;
    // - adding/dropping rows or modifying/duplicating keys in the target frame fails closed (`r(459)`).
    let cur_ds = session.dataset();
    let link = cur_ds
        .variable(&link_var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {link_var} not found")))?;
    let at_the_link = frame_links::rows_at_the_link(link.data());
    let link_rows = if !cur_keys.is_empty() && cur_keys.len() == tgt_keys.len() {
        frame_links::rows_now(
            at_the_link,
            (cur_ds, &cur_keys),
            (&target_ds, &tgt_keys),
            cur_ds.characteristic(&link_var, "frlink_target_sig"),
            cur_ds.characteristic(&link_var, "frlink_target_keys"),
        )?
        .ok_or_else(|| {
            SessionError::runtime(
                459,
                format!("frame {target_frame} changed since frlink; rebuild the link"),
            )
        })?
    } else {
        let is_there = |row: &usize| *row < target_ds.n_obs();
        (at_the_link.into_iter().map(|row| row.filter(is_there))).collect()
    };

    let items = parse_eq_pairs(main)?;
    // Black-box Stata 19.5: both have to be names by themselves, whatever the list is.
    for text in [&prefix, &suffix] {
        if !text.is_empty() && !crate::commands::is_confirmed_name(text) {
            return Err(SessionError::syntax(format!("{text} invalid name")));
        }
    }
    let (mappings, excluded) = if items.iter().any(|(_, old)| old.is_some()) {
        if ![&prefix, &suffix, &exclude]
            .iter()
            .all(|text| text.is_empty())
        {
            return Err(SessionError::syntax(
                "options prefix(), suffix() and exclude() are not allowed with newvar = oldvar",
            ));
        }
        (frame_links::named_pairs(&target_ds, items)?, Vec::new())
    } else {
        let (wanted, excluded) = frame_links::wanted(&target_ds, main, &exclude, &tgt_keys)?;
        let renamed = |old: String| (format!("{prefix}{old}{suffix}"), old);
        (wanted.into_iter().map(renamed).collect(), excluded)
    };
    let invalid = |(new, _): &&(String, String)| !crate::commands::is_valid_stata_varname(new);
    if let Some((new, _)) = mappings.iter().find(invalid) {
        return Err(SessionError::syntax(format!("{new} invalid name")));
    }
    let exists = |new: &&str| session.dataset().variable(new).is_some();
    let new_names: Vec<&str> = mappings.iter().map(|(new, _)| new.as_str()).collect();
    let old_names: Vec<&str> = mappings.iter().map(|(_, old)| old.as_str()).collect();
    let existing: Vec<&str> = new_names.iter().copied().filter(exists).collect();
    let (count, existing) = (new_names.len() as f64, existing.join(" "));
    let lists = [
        ("newlist", new_names.join(" ")),
        ("srclist", old_names.join(" ")),
        ("excluded", excluded.join(" ")),
    ];
    let mut seen = std::collections::HashSet::new();
    let twice = new_names.iter().find(|name| !seen.insert(**name));
    let twice = twice.map(|name| name.to_string());
    if let Some(name) = twice {
        let message = format!("{name} is named more than once; no variable was copied");
        return Err(SessionError::runtime(110, message));
    }
    if !existing.is_empty() {
        let results = session.r_returns_mut();
        results.set_macro("dups", existing.as_str());
        let message = format!("{existing} already defined; no variable was copied");
        return Err(SessionError::runtime(110, message));
    }
    for (dst_name, src_name) in mappings {
        let src_var = target_ds
            .variable(&src_name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {src_name} not found")))?;
        let col = crate::dataset::gather_column(src_var.data(), &link_rows);
        let mut v = crate::dataset::StataVariable::new(dst_name.clone(), col);
        v.copy_label_from(src_var);
        v.display_format.clone_from(&src_var.display_format);
        // Black-box Stata 19.5: copy the source variable's value label. If the destination
        // dataset already defines a value label of the same name with DIFFERENT mappings,
        // Stata allocates `<name>1`, `<name>2`, ... for the copied label and attaches that name.
        let mut attached_vlab = src_var.value_label_name.clone();
        if let Some(ref vl) = attached_vlab {
            let entries = |ds: &crate::dataset::StataDataset| {
                ds.value_labels().get(vl).map(|map| {
                    map.keys()
                        .map(|&code| {
                            let text = ds.value_label_entry_bytes(vl, code).unwrap_or_default();
                            (code, text.to_vec())
                        })
                        .collect::<std::collections::BTreeMap<_, _>>()
                })
            };
            if let Some(src) = entries(&target_ds) {
                let dst = entries(session.dataset());
                let mut target_vl = vl.clone();
                if dst.as_ref().is_some_and(|dst| *dst != src) {
                    let mut suffix = 1usize;
                    loop {
                        let cand = format!("{vl}{suffix}");
                        if !session.dataset().value_labels().contains_key(&cand) {
                            target_vl = cand;
                            break;
                        }
                        suffix += 1;
                    }
                }
                if !session.dataset().value_labels().contains_key(&target_vl) {
                    session
                        .dataset_mut()
                        .define_value_label_raw(target_vl.clone(), src);
                }
                attached_vlab = Some(target_vl);
            }
        }
        v.value_label_name = attached_vlab;
        session.dataset_mut().add_variable(v)?;
        for ((target, cname), bytes) in target_ds.all_characteristics_raw_bytes() {
            if target == src_name {
                session
                    .dataset_mut()
                    .set_characteristic_bytes(dst_name.clone(), cname, bytes);
            }
        }
    }
    let results = session.r_returns_mut();
    results.set_scalar("k", crate::session::StataScalar::Float(count));
    for (name, list) in lists.into_iter().filter(|(_, list)| !list.is_empty()) {
        results.set_macro(name, list);
    }
    Ok(())
}

fn parse_frame_storage_type(tok: &str) -> Option<crate::dataset::StataStorageType> {
    let lower = tok.to_ascii_lowercase();
    match lower.as_str() {
        "byte" => Some(crate::dataset::StataStorageType::Byte),
        "int" => Some(crate::dataset::StataStorageType::Int),
        "long" => Some(crate::dataset::StataStorageType::Long),
        "float" => Some(crate::dataset::StataStorageType::Float),
        "double" => Some(crate::dataset::StataStorageType::Double),
        "strl" => Some(crate::dataset::StataStorageType::StrL),
        _ => lower
            .strip_prefix("str")
            .and_then(|d| d.parse::<u16>().ok())
            .filter(|&n| (1..=2045).contains(&n))
            .map(crate::dataset::StataStorageType::Str),
    }
}

fn exec_scalar_command(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let rest = rest.trim();
    if rest.is_empty() {
        return Err(SessionError::syntax(
            "scalar requires a subcommand or assignment",
        ));
    }
    let (first, tail) = split_first_word(rest);
    // Black-box Stata 19.5: in front of `=` it is the name of a scalar (`scalar l = 5`).
    let subcommand = match tail.trim_start().starts_with('=') {
        true => String::new(),
        false => first.to_ascii_lowercase(),
    };
    if subcommand == "drop" {
        let targets: Vec<&str> = tail.split_whitespace().collect();
        if targets.is_empty() {
            return Err(SessionError::syntax(
                "scalar drop requires at least one name",
            ));
        }
        for target in targets {
            if target == "_all" {
                session.clear_scalars();
            } else if session.remove_scalar(target).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("scalar {target} not found"),
                ));
            }
        }
        return Ok(());
    }
    if let "l" | "li" | "lis" | "list" | "di" | "dir" = subcommand.as_str() {
        // `scalar list [names | _all]`: a named scalar that does not exist is r(111).
        let wanted: Vec<&str> = tail.split_whitespace().collect();
        let all = wanted.is_empty() || wanted == ["_all"];
        if let Some(missing) = wanted
            .iter()
            .find(|name| !all && session.scalar(name).is_none())
        {
            return Err(SessionError::runtime(
                111,
                format!("scalar {missing} not found"),
            ));
        }
        for (name, val) in session.scalars().clone() {
            if all || wanted.contains(&name.as_str()) {
                let shown = crate::byte_text::display_text(&val.to_string()).into_owned();
                session.write_output_line(&format!("{name:>10} = {shown}"));
            }
        }
        return Ok(());
    }
    let assignment = if subcommand.len() >= 2 && "define".starts_with(&subcommand) {
        tail.trim()
    } else {
        rest
    };
    let Some((lhs, rhs)) = assignment.split_once('=') else {
        return Err(SessionError::syntax(format!(
            "invalid scalar syntax `{assignment}`"
        )));
    };
    let name = lhs.trim();
    if !is_valid_stata_name(name) {
        return Err(SessionError::syntax(format!(
            "invalid scalar name `{name}`"
        )));
    }
    // Black-box Stata 19.5: `scalar [define] name = exp [in range]` evaluates `exp` at the first
    // observation of `in range` (`if` is r(101) `if not allowed`).
    let (exp_raw, if_expr, in_range) = crate::commands::extract_if_in(rhs.trim())?;
    if if_expr.is_some() {
        return Err(SessionError::runtime(101, "if not allowed"));
    }
    let row = match in_range.as_ref() {
        Some(range) => {
            let n_obs = session.dataset().n_obs();
            let resolved = range.resolve(n_obs)?;
            Some(*resolved.start())
        }
        None => None,
    };
    let ast = crate::runtime::expr::parse_expr(&exp_raw)?;
    let val = crate::runtime::expr::eval_expr(&ast, session, row)?;
    let value = crate::runtime::expr::stata_value_to_scalar(val);
    session.set_scalar(name, value);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReturnTarget {
    R,
    E,
    S,
}

impl ReturnTarget {
    /// The command that writes there, and the class of the programs that may use it.
    fn command(self) -> (&'static str, ProgramClass) {
        match self {
            Self::R => ("return", ProgramClass::RClass),
            Self::E => ("ereturn", ProgramClass::EClass),
            Self::S => ("sreturn", ProgramClass::SClass),
        }
    }
}

fn require_program_class(
    session: &StataSession,
    required: ProgramClass,
    cmd_name: &str,
) -> Result<(), SessionError> {
    if session.active_program_class() == Some(required) {
        Ok(())
    } else {
        // Stata: `return` outside an rclass program is r(151), `ereturn` outside eclass r(152),
        // `sreturn` outside sclass r(153).
        let rc = match required {
            ProgramClass::EClass => 152,
            ProgramClass::SClass => 153,
            _ => 151,
        };
        Err(SessionError::ProgramError {
            message: format!(
                "{cmd_name} only valid in {} program",
                required.as_option().unwrap_or("nclass")
            ),
            rc,
        })
    }
}

/// Internal bridge for legacy `version < 8` `estimates local|scalar|matrix|post|repost|display`.
pub(crate) fn exec_ereturn_direct(
    session: &mut StataSession,
    rest: &str,
) -> Result<(), SessionError> {
    exec_return_command(session, ReturnTarget::E, rest)
}

/// Built-in Stata utility `_crcslbl newvar oldvar`: copy variable label from `oldvar` to `newvar`.
fn exec_crcslbl(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    if toks.len() != 2 {
        return Err(SessionError::syntax("_crcslbl requires two variable names"));
    }
    let dst = crate::commands::resolve_varlist(session.dataset(), toks[0], false)?;
    let src = crate::commands::resolve_varlist(session.dataset(), toks[1], false)?;
    let (Some(dst_name), Some(src_name)) = (dst.first(), src.first()) else {
        return Err(SessionError::runtime(111, "variable not found"));
    };
    let label = session
        .dataset()
        .variable(src_name)
        .and_then(|v| v.label.clone());
    session.dataset_mut().set_variable_label(dst_name, label)?;
    Ok(())
}

/// Sorted inclusive codepoint ranges of assigned Unicode `Other_Alphabetic` characters whose
/// General Category is `Mn`, `Mc`, or `So` (not `L`): Rust's `char::is_alphabetic()` returns
/// `true` for them, whereas StataNow/SE 19.5 rejects them as the leading character of a `return` /
/// `ereturn` / `sreturn local` macro name (`r(198)`).
const OTHER_ALPHABETIC_NON_LETTER_RANGES: &[(u32, u32)] = &[
    (0x0345, 0x0345),
    (0x0363, 0x036F),
    (0x05B0, 0x05BD),
    (0x05BF, 0x05BF),
    (0x05C1, 0x05C2),
    (0x05C4, 0x05C5),
    (0x05C7, 0x05C7),
    (0x0610, 0x061A),
    (0x064B, 0x0657),
    (0x0659, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06DC),
    (0x06E1, 0x06E4),
    (0x06E7, 0x06E8),
    (0x06ED, 0x06ED),
    (0x0711, 0x0711),
    (0x0730, 0x073F),
    (0x07A6, 0x07B0),
    (0x0816, 0x0817),
    (0x081B, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082C),
    (0x0897, 0x0897),
    (0x08D4, 0x08DF),
    (0x08E3, 0x08E9),
    (0x08F0, 0x0903),
    (0x093A, 0x093B),
    (0x093E, 0x094C),
    (0x094E, 0x094F),
    (0x0955, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0983),
    (0x09BE, 0x09C4),
    (0x09C7, 0x09C8),
    (0x09CB, 0x09CC),
    (0x09D7, 0x09D7),
    (0x09E2, 0x09E3),
    (0x0A01, 0x0A03),
    (0x0A3E, 0x0A42),
    (0x0A47, 0x0A48),
    (0x0A4B, 0x0A4C),
    (0x0A51, 0x0A51),
    (0x0A70, 0x0A71),
    (0x0A75, 0x0A75),
    (0x0A81, 0x0A83),
    (0x0ABE, 0x0AC5),
    (0x0AC7, 0x0AC9),
    (0x0ACB, 0x0ACC),
    (0x0AE2, 0x0AE3),
    (0x0AFA, 0x0AFC),
    (0x0B01, 0x0B03),
    (0x0B3E, 0x0B44),
    (0x0B47, 0x0B48),
    (0x0B4B, 0x0B4C),
    (0x0B56, 0x0B57),
    (0x0B62, 0x0B63),
    (0x0B82, 0x0B82),
    (0x0BBE, 0x0BC2),
    (0x0BC6, 0x0BC8),
    (0x0BCA, 0x0BCC),
    (0x0BD7, 0x0BD7),
    (0x0C00, 0x0C04),
    (0x0C3E, 0x0C44),
    (0x0C46, 0x0C48),
    (0x0C4A, 0x0C4C),
    (0x0C55, 0x0C56),
    (0x0C62, 0x0C63),
    (0x0C81, 0x0C83),
    (0x0CBE, 0x0CC4),
    (0x0CC6, 0x0CC8),
    (0x0CCA, 0x0CCC),
    (0x0CD5, 0x0CD6),
    (0x0CE2, 0x0CE3),
    (0x0CF3, 0x0CF3),
    (0x0D00, 0x0D03),
    (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48),
    (0x0D4A, 0x0D4C),
    (0x0D57, 0x0D57),
    (0x0D62, 0x0D63),
    (0x0D81, 0x0D83),
    (0x0DCF, 0x0DD4),
    (0x0DD6, 0x0DD6),
    (0x0DD8, 0x0DDF),
    (0x0DF2, 0x0DF3),
    (0x0E31, 0x0E31),
    (0x0E34, 0x0E3A),
    (0x0E4D, 0x0E4D),
    (0x0EB1, 0x0EB1),
    (0x0EB4, 0x0EB9),
    (0x0EBB, 0x0EBC),
    (0x0ECD, 0x0ECD),
    (0x0F71, 0x0F83),
    (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC),
    (0x102B, 0x1036),
    (0x1038, 0x1038),
    (0x103B, 0x103E),
    (0x1056, 0x1059),
    (0x105E, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x106D),
    (0x1071, 0x1074),
    (0x1082, 0x108D),
    (0x108F, 0x108F),
    (0x109A, 0x109D),
    (0x1712, 0x1713),
    (0x1732, 0x1733),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17B6, 0x17C8),
    (0x1885, 0x1886),
    (0x18A9, 0x18A9),
    (0x1920, 0x192B),
    (0x1930, 0x1938),
    (0x1A17, 0x1A1B),
    (0x1A55, 0x1A5E),
    (0x1A61, 0x1A74),
    (0x1ABF, 0x1AC0),
    (0x1ACC, 0x1ACE),
    (0x1B00, 0x1B04),
    (0x1B35, 0x1B43),
    (0x1B80, 0x1B82),
    (0x1BA1, 0x1BA9),
    (0x1BAC, 0x1BAD),
    (0x1BE7, 0x1BF1),
    (0x1C24, 0x1C36),
    (0x1DD3, 0x1DF4),
    (0x24B6, 0x24E9),
    (0x2DE0, 0x2DFF),
    (0xA674, 0xA67B),
    (0xA69E, 0xA69F),
    (0xA802, 0xA802),
    (0xA80B, 0xA80B),
    (0xA823, 0xA827),
    (0xA880, 0xA881),
    (0xA8B4, 0xA8C3),
    (0xA8C5, 0xA8C5),
    (0xA8FF, 0xA8FF),
    (0xA926, 0xA92A),
    (0xA947, 0xA952),
    (0xA980, 0xA983),
    (0xA9B4, 0xA9BF),
    (0xA9E5, 0xA9E5),
    (0xAA29, 0xAA36),
    (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4D),
    (0xAA7B, 0xAA7D),
    (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8),
    (0xAABE, 0xAABE),
    (0xAAEB, 0xAAEF),
    (0xAAF5, 0xAAF5),
    (0xABE3, 0xABEA),
    (0xFB1E, 0xFB1E),
    (0x10376, 0x1037A),
    (0x10A01, 0x10A03),
    (0x10A05, 0x10A06),
    (0x10A0C, 0x10A0F),
    (0x10D24, 0x10D27),
    (0x10D69, 0x10D69),
    (0x10EAB, 0x10EAC),
    (0x10EFC, 0x10EFC),
    (0x11000, 0x11002),
    (0x11038, 0x11045),
    (0x11073, 0x11074),
    (0x11080, 0x11082),
    (0x110B0, 0x110B8),
    (0x110C2, 0x110C2),
    (0x11100, 0x11102),
    (0x11127, 0x11132),
    (0x11145, 0x11146),
    (0x11180, 0x11182),
    (0x111B3, 0x111BF),
    (0x111CE, 0x111CF),
    (0x1122C, 0x11234),
    (0x11237, 0x11237),
    (0x1123E, 0x1123E),
    (0x11241, 0x11241),
    (0x112DF, 0x112E8),
    (0x11300, 0x11303),
    (0x1133E, 0x11344),
    (0x11347, 0x11348),
    (0x1134B, 0x1134C),
    (0x11357, 0x11357),
    (0x11362, 0x11363),
    (0x113B8, 0x113C0),
    (0x113C2, 0x113C2),
    (0x113C5, 0x113C5),
    (0x113C7, 0x113CA),
    (0x113CC, 0x113CD),
    (0x11435, 0x11441),
    (0x11443, 0x11445),
    (0x114B0, 0x114C1),
    (0x115AF, 0x115B5),
    (0x115B8, 0x115BE),
    (0x115DC, 0x115DD),
    (0x11630, 0x1163E),
    (0x11640, 0x11640),
    (0x116AB, 0x116B5),
    (0x1171D, 0x1172A),
    (0x1182C, 0x11838),
    (0x11930, 0x11935),
    (0x11937, 0x11938),
    (0x1193B, 0x1193C),
    (0x11940, 0x11940),
    (0x11942, 0x11942),
    (0x119D1, 0x119D7),
    (0x119DA, 0x119DF),
    (0x119E4, 0x119E4),
    (0x11A01, 0x11A0A),
    (0x11A35, 0x11A39),
    (0x11A3B, 0x11A3E),
    (0x11A51, 0x11A5B),
    (0x11A8A, 0x11A97),
    (0x11C2F, 0x11C36),
    (0x11C38, 0x11C3E),
    (0x11C92, 0x11CA7),
    (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36),
    (0x11D3A, 0x11D3A),
    (0x11D3C, 0x11D3D),
    (0x11D3F, 0x11D41),
    (0x11D43, 0x11D43),
    (0x11D47, 0x11D47),
    (0x11D8A, 0x11D8E),
    (0x11D90, 0x11D91),
    (0x11D93, 0x11D96),
    (0x11EF3, 0x11EF6),
    (0x11F00, 0x11F01),
    (0x11F03, 0x11F03),
    (0x11F34, 0x11F3A),
    (0x11F3E, 0x11F40),
    (0x1611E, 0x1612E),
    (0x16F4F, 0x16F4F),
    (0x16F51, 0x16F87),
    (0x16F8F, 0x16F92),
    (0x16FF0, 0x16FF1),
    (0x1BC9E, 0x1BC9E),
    (0x1E000, 0x1E006),
    (0x1E008, 0x1E018),
    (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024),
    (0x1E026, 0x1E02A),
    (0x1E08F, 0x1E08F),
    (0x1E947, 0x1E947),
    (0x1F130, 0x1F149),
    (0x1F150, 0x1F169),
    (0x1F170, 0x1F189),
];

fn is_unicode_letter_start(c: char) -> bool {
    if c == '_' || c.is_ascii_alphabetic() {
        return true;
    }
    if !c.is_alphabetic() || c.is_numeric() {
        return false;
    }
    let cp = c as u32;
    OTHER_ALPHABETIC_NON_LETTER_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_err()
}

fn is_valid_return_macro_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if is_unicode_letter_start(c))
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || !c.is_ascii())
        && name.chars().count() <= 32
}

/// Parse the literal value tail of `return`/`ereturn`/`sreturn local` matching StataNow/SE 19.5:
/// - Compound-quoted tails (`` `"..."' ``) must have balanced compound quotes and end with `"'`,
///   stripping the single outer `` `" `` / `"'` pair (so `` `"hello"' `"world"' `` ->
///   ``hello"' `"world`` while `` `"hello"'world `` and unclosed compound quotes return `r(198)`).
/// - Double-quoted tails (`"..."`) strip the outer pair (so `"hello" "world"` -> `hello" "world`
///   while `"hello"world` returns `r(198)`).
/// - Unquoted tails are kept verbatim.
fn return_macro_literal_value(tail: &str) -> Result<String, SessionError> {
    if let Some(after) = tail.strip_prefix("`\"") {
        if open_compound_quotes(tail) > 0 {
            return Err(SessionError::syntax("invalid syntax"));
        }
        return match after.strip_suffix("\"'") {
            Some(inner) => Ok(inner.to_string()),
            None => Err(SessionError::syntax("invalid syntax")),
        };
    }
    macro_literal_value(tail)
}

fn exec_return_command(
    session: &mut StataSession,
    target: ReturnTarget,
    rest: &str,
) -> Result<(), SessionError> {
    let rest = rest.trim();
    // The subcommand ends at whitespace OR the option comma (`ereturn display, level(90)`).
    let (sub, tail) = match rest.find(|c: char| c.is_whitespace() || c == ',') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (cmd_name, required_class) = target.command();
    // `return|ereturn hidden|visible|historical[(#)] scalar|local|matrix ...` store an ordinary
    // result (hidden ones are only omitted from a plain `return list`).
    let abbreviates = |word: &str, full: &str, min| word.len() >= min && full.starts_with(word);
    let word = &sub[..sub.find('(').unwrap_or(sub.len())];
    let historical = abbreviates(word, "historical", 4);
    if target != ReturnTarget::S
        && (historical || abbreviates(sub, "hidden", 3) || abbreviates(sub, "visible", 3))
    {
        let mut result = rest[word.len()..].trim_start();
        if historical
            && let Some((version, stored)) = result
                .strip_prefix('(')
                .and_then(|text| text.split_once(')'))
            && version
                .trim()
                .parse()
                .is_ok_and(|version: f64| (1.0..20.0).contains(&version))
        {
            result = stored.trim_start();
        }
        let (inner, _) = split_first_word(result);
        if ["scalar", "local", "matrix"]
            .iter()
            .any(|full| abbreviates(inner, full, 3))
        {
            return exec_return_command(session, target, result);
        }
    }
    match sub {
        "clear" => {
            match target {
                ReturnTarget::R => match session.pending_r_returns_mut() {
                    Some(pending) => pending.clear(),
                    None => session.r_returns_mut().clear(),
                },
                ReturnTarget::E => {
                    ado_support::settle_result_notes(session);
                    session.clear_estimation();
                }
                ReturnTarget::S => session.s_returns_mut().clear(),
            }
            Ok(())
        }
        "add" if target == ReturnTarget::R => {
            require_program_class(session, ProgramClass::RClass, cmd_name)?;
            let current = session.r_returns().clone();
            let pending = session
                .pending_r_returns_mut()
                .expect("rclass program has a pending store");
            crate::estimation::simulate::mark_program_results(pending);
            for k in crate::estimation::simulate::scalars_as_set(&current).0 {
                if !pending.scalars.contains_key(k) {
                    pending.set_scalar(k, current.scalars[k].clone());
                }
            }
            for (k, v) in current.macros {
                pending.macros.entry(k).or_insert(v);
            }
            for (k, v) in current.matrices {
                pending.matrices.entry(k).or_insert(v);
            }
            Ok(())
        }
        "sca" | "scal" | "scala" | "scalar" => {
            if target == ReturnTarget::S {
                return Err(SessionError::syntax(
                    "sreturn does not support numeric scalars",
                ));
            }
            require_store_class(session, target, required_class, cmd_name)?;
            let (name, rest) = split_result_name(tail);
            if !is_valid_return_macro_name(name) {
                return Err(SessionError::syntax(format!(
                    "invalid return scalar name `{name}`"
                )));
            }
            // Black-box Stata 19.5: r(100) for a name alone, r(101) for other text behind it.
            let expression = rest.strip_prefix('=').filter(|exp| !exp.starts_with('='));
            let Some(expression) = expression else {
                return Err(SessionError::runtime(
                    if rest.is_empty() { 100 } else { 101 },
                    format!("{cmd_name} scalar requires `name = expr`"),
                ));
            };
            let val = eval_scalar_expr(session, expression.trim())?;
            let store = return_store_mut(session, target);
            drop_same_name(store, target, name);
            if target == ReturnTarget::R {
                // Black-box Stata 19.5: one that is set again counts as the last.
                store.scalars.remove(name);
                crate::estimation::simulate::mark_program_results(store);
            }
            store.set_scalar(name, val);
            Ok(())
        }
        "loc" | "loca" | "local" => {
            require_store_class(session, target, required_class, cmd_name)?;
            let (name, val_tail) = split_result_name(tail);
            if !is_valid_return_macro_name(name) {
                return Err(SessionError::syntax(format!(
                    "invalid return local name `{name}`"
                )));
            }
            let val = if let Some(expr_src) = val_tail.strip_prefix('=') {
                eval_scalar_expr(session, expr_src.trim())?.to_macro_string()
            } else if let Some(spec) = val_tail.strip_prefix(':') {
                // `return|ereturn|sreturn local name : extended_fcn`
                macros::eval_extended_function(session, spec)?
            } else {
                return_macro_literal_value(val_tail)?
            };
            let store = return_store_mut(session, target);
            drop_same_name(store, target, name);
            store.scalars.remove(name);
            // Black-box Stata 19.5: without a text there is no result.
            if !val.is_empty() {
                store.set_macro(name, val);
            }
            Ok(())
        }
        "mat" | "matr" | "matri" | "matrix" if target != ReturnTarget::S => {
            require_store_class(session, target, required_class, cmd_name)?;
            let (main, opts) = crate::commands::split_options(tail);
            let copy = opts
                .split_whitespace()
                .any(|o| o.eq_ignore_ascii_case("copy"));
            let (name, source) = match main.split_once('=') {
                Some((lhs, rhs)) => (lhs.trim(), rhs.trim()),
                None => {
                    let mut words = main.split_whitespace();
                    (words.next().unwrap_or(""), words.next().unwrap_or(""))
                }
            };
            if !is_valid_stata_name(name) || source.is_empty() {
                return Err(SessionError::syntax(format!(
                    "{cmd_name} matrix requires `name = matname`"
                )));
            }
            if target == ReturnTarget::E && matches!(name, "b" | "V") {
                return Err(SessionError::syntax(
                    "ereturn matrix cannot set e(b) or e(V); use ereturn post or repost",
                ));
            }
            let matrix = if copy {
                session.matrix(source).cloned()
            } else {
                session.remove_matrix(source)
            }
            .ok_or_else(|| SessionError::runtime(111, format!("matrix {source} not found")))?;
            let store = return_store_mut(session, target);
            if target == ReturnTarget::R {
                store.scalars.remove(name);
            }
            store.set_matrix(name, matrix);
            Ok(())
        }
        // `ereturn post` is valid anywhere (interactively and in any program class).
        "post" if target == ReturnTarget::E => {
            crate::estimation::postest::exec_ereturn_post(session, tail, false)
        }
        "repost" if target == ReturnTarget::E => {
            require_program_class(session, ProgramClass::EClass, cmd_name)?;
            crate::estimation::postest::exec_ereturn_post(session, tail, true)
        }
        "di" | "dis" | "disp" | "displ" | "displa" | "display" if target == ReturnTarget::E => {
            crate::estimation::postest::exec_ereturn_display(session, tail)
        }
        "li" | "lis" | "list" => {
            let store = match target {
                ReturnTarget::R => session.r_returns().clone(),
                ReturnTarget::E => session.e_returns().clone(),
                ReturnTarget::S => session.s_returns().clone(),
            };
            let ns = match target {
                ReturnTarget::R => "r",
                ReturnTarget::E => "e",
                ReturnTarget::S => "s",
            };
            for (name, val) in &store.scalars {
                let shown = crate::byte_text::display_text(&val.to_string()).into_owned();
                session.write_output_line(&format!("{:>17} =  {shown}", format!("{ns}({name})")));
            }
            for (name, val) in &store.macros {
                let shown = crate::byte_text::display_text(val);
                session
                    .write_output_line(&format!("{:>17} : \"{shown}\"", format!("{ns}({name})")));
            }
            for (name, mat) in &store.matrices {
                session.write_output_line(&format!(
                    "{:>17} :  {} x {}",
                    format!("{ns}({name})"),
                    mat.rows,
                    mat.cols
                ));
            }
            Ok(())
        }
        other => Err(SessionError::syntax(format!("invalid subcommand {other}"))),
    }
}

/// [`require_program_class`] for a subcommand that stores a result. Black-box Stata 19.5: `e()` is
/// then no longer known as a stored set, even when the subcommand fails.
fn require_store_class(
    session: &mut StataSession,
    target: ReturnTarget,
    required: ProgramClass,
    cmd_name: &str,
) -> Result<(), SessionError> {
    require_program_class(session, required, cmd_name)?;
    if target == ReturnTarget::E {
        let macros = &mut session.e_returns_mut().macros;
        macros.remove("_estimates_name");
        macros.remove("_estimates_title");
    }
    Ok(())
}

/// `return scalar name = value` with a name that is valid.
fn return_scalar(
    session: &mut StataSession,
    target: ReturnTarget,
    name: &str,
    value: impl FnOnce(&StataSession) -> Result<StataScalar, SessionError>,
) -> Result<(), SessionError> {
    let (cmd_name, required_class) = target.command();
    require_store_class(session, target, required_class, cmd_name)?;
    let value = value(session)?;
    let store = return_store_mut(session, target);
    drop_same_name(store, target, name);
    store.set_scalar(name, value);
    Ok(())
}

/// Drop the macro and the matrix with the name of a new result. Black-box Stata 19.5: a name has
/// one result, whatever its kind. But a new matrix leaves a macro beside it (`ereturn matrix` a
/// scalar too), and the matrices `e(b)`, `e(V)` and `e(Cns)` stay.
fn drop_same_name(store: &mut ReturnStore, target: ReturnTarget, name: &str) {
    store.macros.remove(name);
    if target != ReturnTarget::E || !matches!(name, "b" | "V" | "Cns") {
        store.matrices.remove(name);
    }
}

/// The name that begins the text behind `return scalar` or `return local`, and what follows it.
/// Black-box Stata 19.5: the name ends at the first ASCII character that is no letter, digit, `_`
/// or `.` (`return local excluded(foo) "bar"`, `return local a"hello"` and `return local a+1`
/// store under `excluded` and `a`; `foo.bar` and names of more than 32 characters are r(198)).
fn split_result_name(tail: &str) -> (&str, &str) {
    let body = tail.trim_start();
    let end = body
        .find(|c: char| c.is_ascii() && !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .unwrap_or(body.len());
    (&body[..end], body[end..].trim_start())
}

/// Destination store of a `return`/`ereturn`/`sreturn` write: an `rclass` program's pending
/// `r()` results (posted when the program completes), else `e()` / `s()` directly.
fn return_store_mut(session: &mut StataSession, target: ReturnTarget) -> &mut ReturnStore {
    match target {
        ReturnTarget::R => {
            if session.pending_r_returns_mut().is_some() {
                session
                    .pending_r_returns_mut()
                    .expect("checked pending store")
            } else {
                session.r_returns_mut()
            }
        }
        ReturnTarget::E => session.e_returns_mut(),
        ReturnTarget::S => session.s_returns_mut(),
    }
}

fn exec_program_command(
    session: &mut StataSession,
    ctx: ExecCtx<'_>,
    rest: &str,
) -> Result<(), SessionError> {
    // The subcommands are lower case: `program Drop` defines a program.
    let (sub, tail) = split_first_word(rest.trim());
    match sub {
        "drop" => {
            let targets: Vec<&str> = tail.split_whitespace().collect();
            if targets.is_empty() {
                return Err(SessionError::runtime(100, "program name required"));
            }
            for name in targets {
                session.drop_program(name)?;
            }
            Ok(())
        }
        "di" | "dir" => {
            if !tail.trim().is_empty() {
                return Err(SessionError::runtime(101, "varlist not allowed"));
            }
            for name in session.programs().keys().cloned().collect::<Vec<_>>() {
                session.write_output_line(&name);
            }
            Ok(())
        }
        "l" | "li" | "lis" | "list" => {
            let targets: Vec<&str> = tail.split_whitespace().collect();
            let list_all = targets.is_empty() || (targets.len() == 1 && targets[0] == "_all");
            if list_all {
                let names: Vec<String> = session.programs().keys().cloned().collect();
                for name in names {
                    if let Some(prog) = session.program(&name).cloned() {
                        session.write_output_line(&format!("{name}:"));
                        for (idx, line) in prog.lines.iter().enumerate() {
                            session.write_output_line(&format!(
                                "  {}. {}",
                                idx + 1,
                                line.raw_source
                            ));
                        }
                    }
                }
            } else {
                for name in targets {
                    let Some(prog) = session.program(name).cloned() else {
                        return Err(SessionError::runtime(111, format!("{name} not found")));
                    };
                    session.write_output_line(&format!("{name}:"));
                    for (idx, line) in prog.lines.iter().enumerate() {
                        session.write_output_line(&format!("  {}. {}", idx + 1, line.raw_source));
                    }
                }
            }
            Ok(())
        }
        _ => control_flow::begin_definition(session, ctx, &format!("program {rest}")),
    }
}

fn exec_display_command(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // Black-box Stata 19.5: a compound quote left open by macro expansion runs to the end of
    // the line (`` di `"  `:word 1 of "a""' `` is rc 0).
    let open = open_compound_quotes(rest);
    let closed;
    let rest = if open > 0 {
        closed = format!("{rest}{}", "\"'".repeat(open));
        closed.as_str()
    } else {
        rest
    };
    let shown = display_items(session, rest, DisplayTarget::Screen)?;
    show_on_screen(session, shown);
    Ok(())
}

/// Print what `display` has rendered.
fn show_on_screen(session: &mut StataSession, mut shown: DisplayText) {
    if !shown.continued {
        shown.text.push('\n');
    }
    shown.switches.push(shown.text.len());
    let (mut from, mut as_is) = (0, false);
    for at in shown.switches {
        let piece = crate::byte_text::display_text(&shown.text[from..at]);
        session.write_smcl(&piece, as_is);
        (from, as_is) = (at, !as_is);
    }
}

/// Where rendered `display` / `file write` items go: `_tab` is a literal tab in files, and only
/// the screen and `: display` know `_asis` and pass `_column()` on as a directive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DisplayTarget {
    Screen,
    Macro,
    File,
}

/// Rendered `display` items.
#[derive(Default)]
struct DisplayText {
    text: String,
    /// Where `text` changes between SMCL, in which it starts, and `_asis` text.
    switches: Vec<usize>,
    /// `_continue` suppresses the closing line break.
    continued: bool,
}

/// Render `display` items to text the way `: display` stores them (no trailing newline).
pub(crate) fn render_display(session: &StataSession, text: &str) -> Result<String, SessionError> {
    render_display_items(session, text, DisplayTarget::Macro).map(|(text, _)| text)
}

/// The text of `display`-style items and whether `_continue` suppressed the trailing newline.
fn render_display_items(
    session: &StataSession,
    text: &str,
    target: DisplayTarget,
) -> Result<(String, bool), SessionError> {
    display_items(session, text, target).map(|shown| (shown.text, shown.continued))
}

/// Render `display`-style items ([`read_display_items`], [`show_items`]).
fn display_items(
    session: &StataSession,
    text: &str,
    target: DisplayTarget,
) -> Result<DisplayText, SessionError> {
    let items = read_display_items(text, target);
    // Matrix functions (`rowsof(A)`, `el(A,i,j)`, `A[i,j]`) resolve as in a statement.
    show_items(session, &items, target, |value: &String| {
        crate::runtime::expr::eval_inline_expr(session, value).map(Shown::Value)
    })
}

/// An item of `display`, with its expression as an `E`.
#[derive(Debug, Clone, PartialEq)]
enum DisplayItem<E> {
    /// `as smcl`, which ends `_asis`.
    Smcl,
    /// `_n`, `_skip(3)`, ... under the name that [`parse_display_directive`] gives it.
    Directive(&'static str, Option<Count>),
    /// The format of the next value.
    Format(expr_ext::DisplayFormat),
    Value(E),
}

/// The number of a directive.
#[derive(Debug, Clone, PartialEq)]
enum Count {
    Is(usize),
    /// An expression.
    Of(String),
}

impl Count {
    fn read(text: &str) -> Self {
        let digits = text.trim();
        let is_number = digits.len() <= 9 && digits.bytes().all(|b| b.is_ascii_digit());
        match digits.parse() {
            Ok(count) if is_number => Self::Is(count),
            _ => Self::Of(text.to_string()),
        }
    }
}

/// The value of an item.
enum Shown<'a> {
    /// Text without a zero byte.
    Text(&'a str),
    Value(StataScalar),
}

/// Read `display`-style items: quoted strings, expressions, a `%fmt` for the value behind it,
/// `as style` / `in style` (ignored except `smcl`), and the directives `_n`, `_newline(#)`,
/// `_skip(#)`, `_column(#)`, `_dup(#)`, `_char(#)`, `_tab(#)`, `_continue`, `_asis`. A wrong item is
/// the last one: Stata finds it only after the values of those before it.
fn read_display_items(
    text: &str,
    target: DisplayTarget,
) -> Vec<Result<DisplayItem<String>, SessionError>> {
    let mut items = Vec::new();
    if let Err(err) = push_display_items(text, target, &mut items) {
        items.push(Err(err));
    }
    items
}

fn push_display_items(
    text: &str,
    target: DisplayTarget,
    out: &mut Vec<Result<DisplayItem<String>, SessionError>>,
) -> Result<(), SessionError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let items = split_display_items(trimmed)?;
    out.reserve(items.len());
    let after_eq = || SessionError::syntax("expression required after =");
    let mut expect_expr_after_eq = false;
    let mut items = items.into_iter().peekable();
    while let Some(item) = items.next() {
        // `as style` / `in style` (black-box Stata 19.5: keywords and styles are case-sensitive;
        // `in` / `as` without a valid style is r(198)).
        if item == "as" || item == "in" {
            if expect_expr_after_eq {
                return Err(after_eq());
            }
            let Some(style) = items.next_if(|next| is_display_style_word(next)) else {
                return Err(SessionError::syntax(format!(
                    "{item}: invalid display style"
                )));
            };
            if style.starts_with("sm") {
                out.push(Ok(DisplayItem::Smcl));
            }
            continue;
        }
        if let Some(head) = item
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .next()
            && (head == "as" || head == "in")
        {
            return Err(SessionError::syntax(format!(
                "{item}: invalid display style"
            )));
        }
        if let Some((name, arg)) = parse_display_directive(&item) {
            if expect_expr_after_eq {
                return Err(after_eq());
            }
            if name == "_asis" && target == DisplayTarget::File {
                return Err(SessionError::syntax("_asis not allowed"));
            }
            out.push(Ok(DisplayItem::Directive(name, arg.map(Count::read))));
            continue;
        }
        // In Stata `display` / `file write`, any top-level token beginning with `%` is a display
        // format specifier (returning r(120) when invalid, never evaluated as an expression).
        if item.starts_with('%') {
            if expect_expr_after_eq {
                return Err(after_eq());
            }
            let format = expr_ext::parse_display_format(&item)
                .ok_or_else(|| SessionError::runtime(120, format!("invalid %format `{item}`")))?;
            out.push(Ok(DisplayItem::Format(format)));
            continue;
        }
        // Stata allows a leading `=` before an expression in `display` / `: display`
        // (e.g. `local p: display %5.3f = r(p_2)` or `display = 2+2`), while `display = %fmt x`
        // is r(198).
        if item == "=" {
            expect_expr_after_eq = true;
            continue;
        }
        expect_expr_after_eq = false;
        let behind_eq = item
            .strip_prefix('=')
            .filter(|rest| !rest.starts_with('='))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        out.push(Ok(DisplayItem::Value(behind_eq.unwrap_or(item))));
    }
    if expect_expr_after_eq {
        return Err(after_eq());
    }
    Ok(())
}

/// Render `items`, with their expressions evaluated by `evaluate`, one after the other.
fn show_items<'a, E>(
    session: &StataSession,
    items: &[Result<DisplayItem<E>, SessionError>],
    target: DisplayTarget,
    evaluate: impl Fn(&E) -> Result<Shown<'a>, SessionError>,
) -> Result<DisplayText, SessionError> {
    let mut out = String::with_capacity(64);
    let mut switches = Vec::new();
    let mut continued = false;
    let mut pending_format: Option<&expr_ext::DisplayFormat> = None;
    let mut pending_dup: Option<usize> = None;
    for item in items {
        let value = match item.as_ref().map_err(Clone::clone)? {
            DisplayItem::Smcl => {
                if switches.len() % 2 == 1 {
                    switches.push(out.len());
                }
                continue;
            }
            DisplayItem::Format(format) => {
                pending_format = Some(format);
                continue;
            }
            DisplayItem::Directive(name, number) => {
                let count = |default: usize| match number {
                    None => Ok(default),
                    Some(Count::Is(count)) => Ok(*count),
                    Some(Count::Of(arg)) => directive_count(session, name, arg),
                };
                match *name {
                    "_n" | "_newline" => out.push_str(&"\n".repeat(count(1)?)),
                    "_s" | "_skip" => out.push_str(&" ".repeat(count(1)?)),
                    "_col" | "_column" => {
                        let col = count(1)?.max(1);
                        // Black-box: `: display` keeps `{col #}`, and on the screen the column
                        // counts what is printed, also by an earlier `_continue`d call.
                        let as_is = switches.len() % 2 == 1;
                        if target == DisplayTarget::Screen
                            || target == DisplayTarget::Macro && !as_is
                        {
                            switches.extend(as_is.then_some(out.len()));
                            out.push_str(&format!("{{col {col}}}"));
                            switches.extend(as_is.then_some(out.len()));
                            continue;
                        }
                        let line_len = out
                            .rsplit('\n')
                            .next()
                            .map_or(0, |line| line.chars().count());
                        if line_len + 1 < col {
                            out.push_str(&" ".repeat(col - 1 - line_len));
                        }
                    }
                    "_tab" => {
                        let fill = if target == DisplayTarget::File {
                            "\t"
                        } else {
                            " "
                        };
                        out.push_str(&fill.repeat(count(1)?));
                    }
                    "_char" => {
                        let code = count(0)?;
                        let ch = u32::try_from(code)
                            .ok()
                            .and_then(char::from_u32)
                            .ok_or_else(|| {
                                SessionError::syntax(format!("invalid _char({code})"))
                            })?;
                        let mut buf = [0u8; 4];
                        out.push_str(&crate::byte_text::bytes_to_text(
                            ch.encode_utf8(&mut buf).as_bytes(),
                        ));
                    }
                    "_dup" => pending_dup = Some(count(1)?),
                    "_c" | "_continue" => continued = true,
                    "_asis" if switches.len() % 2 == 0 => switches.push(out.len()),
                    "_asis" => {}
                    _ => unreachable!("parse_display_directive only returns known names"),
                }
                continue;
            }
            DisplayItem::Value(value) => evaluate(value)?,
        };
        let format = pending_format.take();
        let rendered = match &value {
            Shown::Text(text) => display_text_in(text, format),
            // A file gets the text up to a zero byte; everywhere else the byte shows as `\0`.
            Shown::Value(StataScalar::String(text)) if text.contains('\0') => {
                let text = match target {
                    DisplayTarget::File => Cow::Borrowed(crate::byte_text::text_before_nul(text)),
                    DisplayTarget::Screen | DisplayTarget::Macro => {
                        Cow::Owned(text.replace('\0', "\\0"))
                    }
                };
                Cow::Owned(display_text_in(&text, format).into_owned())
            }
            Shown::Value(StataScalar::String(text)) => display_text_in(text, format),
            Shown::Value(value) => Cow::Owned(display_number(value, format)),
        };
        match pending_dup.take() {
            None => out.push_str(&rendered),
            Some(times) => out.push_str(&rendered.repeat(times)),
        }
    }
    Ok(DisplayText {
        text: out,
        switches,
        continued,
    })
}

/// `text` as `display` shows it in `format`. One for numbers is ignored.
fn display_text_in<'a>(text: &'a str, format: Option<&expr_ext::DisplayFormat>) -> Cow<'a, str> {
    match format {
        Some(&expr_ext::DisplayFormat::Str {
            width,
            left,
            center,
        }) => Cow::Owned(pad_display(text, width, left, center)),
        _ => Cow::Borrowed(text),
    }
}

/// `value`, a number, as `display` shows it in `format`.
fn display_number(value: &StataScalar, format: Option<&expr_ext::DisplayFormat>) -> String {
    use expr_ext::DisplayFormat;

    static GENERAL: LazyLock<Option<DisplayFormat>> =
        LazyLock::new(|| expr_ext::parse_display_format("%10.0g"));
    let number = match value {
        StataScalar::Float(v) => crate::dataset::StataNum::from_f64(*v),
        StataScalar::Missing(tag) => crate::dataset::StataNum::Missing(*tag),
        StataScalar::String(text) => return text.clone(),
    };
    let text = match format {
        // A string format (`%-12s`, `%~9s`) in front of a number is ignored: the number displays
        // as without a format (black-box verified against Stata 19.5).
        None | Some(DisplayFormat::Str { .. }) => {
            let general = GENERAL.as_ref();
            general.and_then(|format| expr_ext::format_parsed(number, format))
        }
        Some(
            format @ (DisplayFormat::Numeric { left: true, .. }
            | DisplayFormat::Time { left: true, .. }),
        ) => expr_ext::format_parsed(number, format),
        Some(format) => expr_ext::format_parsed_padded(number, format),
    };
    // Only a string format, which is none of these, has no text for a number.
    text.unwrap_or_else(|| value.to_macro_string())
}

fn pad_display(text: &str, width: usize, left: bool, center: bool) -> String {
    let len = text.chars().count();
    if len >= width {
        return text.to_string();
    }
    let slack = width - len;
    if center {
        let left_pad = slack / 2;
        let right_pad = slack - left_pad;
        format!("{}{text}{}", " ".repeat(left_pad), " ".repeat(right_pad))
    } else if left {
        format!("{text}{}", " ".repeat(slack))
    } else {
        format!("{}{text}", " ".repeat(slack))
    }
}

/// A `display as|in` style word (case-sensitive), with the abbreviations Stata 19.5 accepts
/// (black-box verified: `te`, `t`, `e` are rejected; `r` / `re` are red, `res` is result).
fn is_display_style_word(word: &str) -> bool {
    let ab = |full: &str, min: usize| word.len() >= min && full.starts_with(word);
    ab("text", 4)
        || word == "txt"
        || ab("result", 3)
        || ab("error", 3)
        || ab("input", 3)
        || ab("smcl", 2)
        || ab("green", 1)
        || ab("yellow", 1)
        || ab("white", 1)
        || ab("blue", 1)
        || ab("red", 1)
}

fn is_display_style(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "text"
            | "txt"
            | "result"
            | "res"
            | "error"
            | "err"
            | "input"
            | "inp"
            | "smcl"
            | "red"
            | "green"
            | "yellow"
            | "white"
            | "blue"
    )
}

/// Recognise a display directive token (`_n`, `_skip(3)`, ...): `(name, Some(arg))`.
fn parse_display_directive(token: &str) -> Option<(&'static str, Option<&str>)> {
    if !token.starts_with('_') {
        return None;
    }
    let (name, arg) = match token.find('(') {
        Some(open) => {
            let inner = token[open + 1..].strip_suffix(')')?;
            (&token[..open], Some(inner))
        }
        None => (token, None),
    };
    const NAMES: [&str; 11] = [
        "_n",
        "_newline",
        "_s",
        "_skip",
        "_col",
        "_column",
        "_tab",
        "_char",
        "_dup",
        "_c",
        "_continue",
    ];
    let canonical: &'static str = match name {
        "_ne" | "_new" | "_newl" | "_newli" | "_newlin" => "_newline",
        "_co" | "_con" if arg.is_none() => "_continue",
        "_cont" | "_conti" | "_contin" | "_continu" => "_continue",
        "_colu" | "_colum" => "_column",
        "_sk" | "_ski" => "_skip",
        "_d" | "_du" => "_dup",
        "_asis" if arg.is_none() => "_asis",
        _ => NAMES.iter().copied().find(|n| *n == name)?,
    };
    if matches!(canonical, "_char" | "_dup") && arg.is_none() {
        return None;
    }
    Some((canonical, arg))
}

/// The number of a `display` directive. Black-box Stata 19.5: `_skip(-2)` and `_col(-3)` print
/// nothing, `_dup(-3)` and `_newline(-1)` are r(198).
fn directive_count(session: &StataSession, name: &str, arg: &str) -> Result<usize, SessionError> {
    match eval_scalar_expr(session, arg.trim())? {
        StataScalar::Float(v) if v >= 0.0 => Ok(v.trunc() as usize),
        StataScalar::Float(v) if v < 0.0 && ["_s", "_skip", "_col", "_column"].contains(&name) => {
            Ok(0)
        }
        _ => Err(SessionError::syntax(format!(
            "invalid directive argument `{arg}`"
        ))),
    }
}

fn split_display_items(input: &str) -> Result<Vec<String>, SessionError> {
    let mut raw_tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut current = String::new();
    let mut in_quotes = false;
    let mut compound_depth = 0usize;

    while i < bytes.len() {
        // Blanks and strings in `(...)` and `[...]` do not end an item.
        let top_level = paren_depth == 0 && bracket_depth == 0;
        // Once a top-level `%...` display format token starts, every non-whitespace character
        // belongs to that format token (including `%t` escapes `!(`, `!)`, `!"`, `!,`, `!+`,
        // `!-`, `` !`" ``, European `%9,2fc`, and malformed tails like `%9.2f(1)` / `%9.2f,`,
        // which Stata rejects with r(120)).
        if !in_quotes && compound_depth == 0 && top_level && current.starts_with('%') {
            let ch = input[i..].chars().next().expect("valid char boundary");
            if ch.is_whitespace() {
                raw_tokens.push(std::mem::take(&mut current));
            } else {
                current.push(ch);
            }
            i += ch.len_utf8();
            continue;
        }
        if !in_quotes && bytes[i..].starts_with(b"`\"") {
            if compound_depth == 0 && top_level && !current.trim().is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
            compound_depth += 1;
            current.push_str("`\"");
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            compound_depth -= 1;
            current.push_str("\"'");
            i += 2;
            if compound_depth == 0 && top_level {
                raw_tokens.push(std::mem::take(&mut current));
            }
            continue;
        }
        if compound_depth > 0 {
            let ch = input[i..].chars().next().expect("valid char boundary");
            current.push(ch);
            i += ch.len_utf8();
            continue;
        }

        let ch = input[i..].chars().next().expect("valid char boundary");
        if in_quotes {
            current.push(ch);
            if ch == '"' {
                in_quotes = false;
                if top_level {
                    raw_tokens.push(std::mem::take(&mut current));
                }
            }
            i += ch.len_utf8();
            continue;
        }

        if ch == '"' {
            if top_level && !current.trim().is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
            in_quotes = true;
            current.push(ch);
            i += 1;
            continue;
        }

        if ch == '(' {
            paren_depth += 1;
            current.push(ch);
            i += 1;
            continue;
        }
        if ch == ')' {
            if paren_depth == 0 {
                return Err(SessionError::syntax("unmatched `)` in display"));
            }
            paren_depth -= 1;
            current.push(ch);
            i += 1;
            continue;
        }
        if ch == '[' || ch == ']' {
            bracket_depth = if ch == '[' {
                bracket_depth + 1
            } else {
                bracket_depth.saturating_sub(1)
            };
        }
        // A top-level comma separates items.
        if ch == ',' && top_level {
            if !current.trim().is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
            raw_tokens.push(",".to_string());
            i += 1;
            continue;
        }
        if ch.is_whitespace() && top_level {
            if !current.trim().is_empty() {
                raw_tokens.push(std::mem::take(&mut current));
            }
            i += ch.len_utf8();
            continue;
        }

        current.push(ch);
        i += ch.len_utf8();
    }
    if compound_depth > 0 {
        return Err(SessionError::syntax("unterminated string in display"));
    }
    // Black-box Stata 19.5: an unterminated simple string runs to the end of the line
    // (`display "abc` shows `abc`; `"ab""` is `ab`).
    if in_quotes {
        current.push('"');
    }
    if !current.trim().is_empty() {
        raw_tokens.push(current);
    }

    // A run of top-level commas (blanks between them ignored) prints one blank when the run is
    // odd and nothing when it is even (`"a", "b"` is `a b`, `"a",, "b"` is `ab`; black-box
    // verified against Stata 19.5). The run becomes a `_skip(1)` / `_skip(0)` item, which also
    // keeps the expressions on either side apart.
    let mut separated: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut commas = 0usize;
    for tok in raw_tokens {
        if tok == "," {
            commas += 1;
            continue;
        }
        if commas > 0 {
            separated.push(format!("_skip({})", commas % 2));
            commas = 0;
        }
        separated.push(tok);
    }
    if commas > 0 {
        separated.push(format!("_skip({})", commas % 2));
    }
    let mut merged: Vec<String> = Vec::new();
    for tok in separated {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(prev) = merged.last_mut() {
            let prev_is_str = is_quoted_token(prev);
            let cur_is_str = is_quoted_token(t);
            let prev_is_marker = prev.starts_with('%')
                || parse_display_directive(prev).is_some()
                || is_display_style(prev)
                || prev.eq_ignore_ascii_case("as")
                || prev == "=";
            let cur_is_marker = t.starts_with('%') || parse_display_directive(t).is_some();
            if prev_is_marker || cur_is_marker {
                merged.push(t.to_string());
                continue;
            }
            if ends_with_operator(prev)
                || is_standalone_binary_op(t)
                || (!prev_is_str && !cur_is_str && starts_with_binary_op(t))
            {
                prev.push(' ');
                prev.push_str(t);
                continue;
            }
        }
        merged.push(t.to_string());
    }
    Ok(merged)
}

fn is_quoted_token(s: &str) -> bool {
    (s.starts_with('"') && s.ends_with('"')) || (s.starts_with("`\"") && s.ends_with("\"'"))
}

fn is_standalone_binary_op(s: &str) -> bool {
    matches!(
        s,
        "+" | "-" | "*" | "/" | "^" | "==" | "!=" | "~=" | "<" | "<=" | ">" | ">=" | "&" | "|"
    )
}

fn ends_with_operator(s: &str) -> bool {
    let trimmed = s.trim_end();
    matches!(
        trimmed.as_bytes().last(),
        Some(b'+' | b'-' | b'*' | b'/' | b'^' | b'=' | b'<' | b'>' | b'&' | b'|')
    )
}

fn starts_with_binary_op(s: &str) -> bool {
    let t = s.trim_start();
    t.starts_with("==")
        || t.starts_with("!=")
        || t.starts_with("~=")
        || t.starts_with("<=")
        || t.starts_with(">=")
        || matches!(
            t.as_bytes().first(),
            Some(b'+' | b'-' | b'*' | b'/' | b'^' | b'<' | b'>' | b'&' | b'|')
        )
}

/// Inline stack storage for up to 4 statement prefixes (`qui`, `cap`, `noi`), avoiding heap
/// allocation on 99.99% of statements while falling back to `Vec` if deeply stacked.
#[derive(Debug, Clone)]
pub(crate) enum SmallPrefixes {
    Inline { buf: [PrefixKind; 4], len: u8 },
    Heap(Vec<PrefixKind>),
}

impl SmallPrefixes {
    const fn new() -> Self {
        Self::Inline {
            buf: [PrefixKind::Quietly; 4],
            len: 0,
        }
    }

    fn push(&mut self, kind: PrefixKind) {
        match self {
            Self::Inline { buf, len } if (*len as usize) < buf.len() => {
                buf[*len as usize] = kind;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut v = Vec::with_capacity(8);
                v.extend_from_slice(&buf[..*len as usize]);
                v.push(kind);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(kind),
        }
    }
}

impl std::ops::Deref for SmallPrefixes {
    type Target = [PrefixKind];

    #[inline]
    fn deref(&self) -> &[PrefixKind] {
        match self {
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[inline]
pub(crate) fn classify_prefix_word(word: &str) -> Option<Option<PrefixKind>> {
    let first = word.as_bytes().first().copied()?;
    match first {
        b'q' | b'Q' => (word.len() >= 3
            && word.len() <= 7
            && "quietly"[..word.len()].eq_ignore_ascii_case(word))
        .then_some(Some(PrefixKind::Quietly)),
        b'b' | b'B' => (word == "break").then_some(None),
        b'.' => (word == ".").then_some(None),
        b'n' | b'N' => {
            if matches!(word, "n" | "no")
                || (word.len() >= 3
                    && word.len() <= 7
                    && "noisily"[..word.len()].eq_ignore_ascii_case(word))
            {
                Some(Some(PrefixKind::Noisily))
            } else if word.eq_ignore_ascii_case("nobreak") {
                Some(None)
            } else {
                None
            }
        }
        b'c' | b'C' => (word.len() >= 3
            && word.len() <= 7
            && "capture"[..word.len()].eq_ignore_ascii_case(word))
        .then_some(Some(PrefixKind::Capture)),
        _ => None,
    }
}

pub(crate) fn peel_prefixes(input: &str) -> (SmallPrefixes, &str) {
    let mut prefixes = SmallPrefixes::new();
    let mut rest = input.trim_start();
    let mut dotted = None;
    loop {
        let (word, after) = split_first_word_or_colon(rest);
        match classify_prefix_word(word) {
            Some(Some(kind)) => {
                prefixes.push(kind);
                rest = after.trim_start().trim_start_matches(':').trim_start();
            }
            // Black-box Stata 19.5: the `. ` of a line copied from a log does not count. No second
            // dot, no colon and no loop may follow it.
            Some(None) if word == "." => {
                let next = after.trim_start();
                if next.starts_with(['.', ':']) {
                    break;
                }
                dotted = Some(rest);
                rest = next;
            }
            Some(None) => {
                // `nobreak` / `break` only defer or re-enable Break key presses; if `break`
                // stands alone with no following command, let dispatch handle it as a no-op.
                let next = after.trim_start().trim_start_matches(':').trim_start();
                if word == "break" && next.is_empty() {
                    break;
                }
                rest = next;
            }
            None => break,
        }
    }
    let dotted = dotted.filter(|_| control_flow::is_block_only_command(split_command_word(rest).0));
    (prefixes, dotted.unwrap_or(rest))
}

pub(crate) fn split_command_word(input: &str) -> (&str, &str) {
    let trimmed = input.trim_start();
    // Stata's `!` / `!!` shell escapes work with or without intervening whitespace (`!echo hi`).
    if let Some(rest) = trimmed.strip_prefix("!!") {
        return ("!!", rest);
    }
    if let Some(rest) = trimmed.strip_prefix('!') {
        return ("!", rest);
    }
    let (word, rest) = match trimmed.find(|c: char| c.is_whitespace() || c == ',') {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    // A prefix-style command glued to its colon (`eststo: reg y x`), an opening parenthesis
    // (`sum(x y)`, `randcmd((t) reg y t)`), an equals sign (`expand=2`), or a double/compound
    // string quote (`display""`, `di"hi"`, `di`"hi"'`, `assert"a"=="a"`) ends before that delimiter.
    let stop = word
        .find([':', '(', '"', '='])
        .into_iter()
        .chain(word.find("`\""))
        .min();
    if let Some(stop) = stop
        && stop > 0
        && word[..stop]
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return (&trimmed[..stop], &trimmed[stop..]);
    }
    (word, rest)
}

fn split_first_word(input: &str) -> (&str, &str) {
    let trimmed = input.trim_start();
    match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    }
}

fn split_first_word_or_colon(input: &str) -> (&str, &str) {
    let trimmed = input.trim_start();
    match trimmed.find(|c: char| c.is_whitespace() || c == ':') {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    }
}

// ---------------------------------------------------------------------------------------------
// Filesystem commands: cd / pwd / mkdir / erase / rm, and `file` I/O
// ---------------------------------------------------------------------------------------------

/// Strip one level of `"..."` / `` `"..."' `` quotes from a filename argument.
fn unquote_path(raw: &str) -> Result<String, SessionError> {
    crate::commands::unquote_stata_string(raw.trim())
}

/// Lexically normalise `path` (resolve `.` and `..` without touching the filesystem).
fn normalize_path(path: &std::path::Path) -> std::path::PathBuf {
    use std::path::Component;
    let mut out = std::path::PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The absolute, lexically normalised form of a working directory. Stata's working directory
/// (`pwd`, `` `c(pwd)' ``) is always absolute, so a session started on a relative directory (the
/// CLI default `.`) is anchored at the process working directory.
pub(crate) fn absolute_directory(path: &std::path::Path) -> std::path::PathBuf {
    normalize_path(&std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}

fn exec_cd(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let raw = rest.trim();
    if raw.is_empty() {
        let text = if session.is_virtual_fs() {
            session.working_directory().display().to_string()
        } else {
            absolute_directory(session.working_directory())
                .display()
                .to_string()
        };
        session.write_output_line(&text);
        return Ok(());
    }
    let target = if session.is_virtual_fs() {
        session.lexical_path(unquote_path(raw)?)
    } else {
        absolute_directory(&session.lexical_path(unquote_path(raw)?))
    };
    let target = session.authorize_path(&target, crate::session::PathAccess::Dir)?;
    if !session.fs_is_dir(&target) {
        return Err(SessionError::runtime(
            170,
            format!("unable to change to {}", target.display()),
        ));
    }
    // Stata echoes the new working directory.
    session.write_output_line(&target.display().to_string());
    session.set_working_directory(target);
    Ok(())
}

fn exec_mkdir(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (path_raw, _options) = crate::commands::split_options(rest);
    let raw = path_raw.trim();
    if raw.is_empty() {
        return Err(SessionError::syntax("mkdir requires a directory name"));
    }
    let target = session.resolve_write_path(unquote_path(raw)?)?;
    session.fs_create_dir(&target).map_err(|err| {
        SessionError::runtime(
            693,
            format!("could not create directory {}: {err}", target.display()),
        )
    })
}

fn exec_erase(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let raw = rest.trim();
    if raw.is_empty() {
        return Err(SessionError::syntax("erase requires a filename"));
    }
    let target = session.resolve_write_path(unquote_path(raw)?)?;
    if !session.fs_is_file(&target) {
        return Err(SessionError::runtime(
            601,
            format!("file {} not found", target.display()),
        ));
    }
    session.fs_remove_file(&target).map_err(|err| {
        SessionError::runtime(693, format!("could not erase {}: {err}", target.display()))
    })
}

/// Maximum bytes retained per stream (`stdout` / `stderr`) from one `shell` invocation so a
/// runaway child cannot exhaust host memory; excess bytes are still drained to avoid SIGPIPE.
#[cfg(not(target_arch = "wasm32"))]
const MAX_SHELL_STREAM_BYTES: usize = 16 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
fn read_bounded_stream<R: std::io::Read>(mut reader: R) -> (Vec<u8>, bool) {
    let mut out = Vec::new();
    let mut truncated = false;
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < MAX_SHELL_STREAM_BYTES {
                    let keep = (MAX_SHELL_STREAM_BYTES - out.len()).min(n);
                    out.extend_from_slice(&buf[..keep]);
                    if keep < n {
                        truncated = true;
                    }
                } else {
                    truncated = true;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    (out, truncated)
}

/// Execute `shell` / `sh` / `!` / `xshell` / `!!` subject to [`crate::session::ShellPolicy`].
///
/// Black-box Stata 19.5 semantics: runs the expanded command string synchronously via the OS
/// shell in the session's current working directory (`cd`), streams stdout/stderr through normal
/// session output (respecting `quietly`), stores no `r()`/`e()` results, and returns `_rc = 0`
/// even when the OS subprocess exits non-zero (while policy denial or spawn failure errors).
fn exec_shell(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.check_shell_allowed()?;
    session
        .fs_may_change()
        .map_err(|err| SessionError::IoError {
            message: err.to_string(),
            rc: 603,
        })?;
    session.check_cancelled()?;
    session.sync_logs();
    session.sync_written_files();
    let cmd_str = rest.trim();
    if cmd_str.is_empty() {
        // In non-interactive/batch sessions, bare `shell` is a no-op rather than blocking stdin.
        return Ok(());
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = cmd_str;
        Err(SessionError::runtime(
            crate::session::SHELL_DENIED_RC,
            format!(
                "{} shell commands are unavailable on wasm32",
                crate::session::SHELL_DENIED_PREFIX
            ),
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::process::{Command, Stdio};
        use std::time::Duration;

        let cwd = absolute_directory(session.working_directory());
        let mut command = {
            #[cfg(windows)]
            {
                let mut c = Command::new("cmd");
                c.arg("/C").arg(cmd_str);
                c
            }
            #[cfg(not(windows))]
            {
                use std::os::unix::process::CommandExt;
                let mut c = Command::new("/bin/sh");
                c.arg("-c").arg(cmd_str).process_group(0);
                c
            }
        };
        let mut child = command
            .current_dir(&cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| SessionError::IoError {
                message: format!("shell failed to start command in {}: {err}", cwd.display()),
                rc: 603,
            })?;

        let kill_tree = |child: &mut std::process::Child| {
            #[cfg(unix)]
            {
                let pgid = format!("-{}", child.id());
                let _ = Command::new("kill")
                    .args(["-KILL", &pgid])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
        };

        let stdout_handle = child
            .stdout
            .take()
            .map(|r| std::thread::spawn(move || read_bounded_stream(r)));
        let stderr_handle = child
            .stderr
            .take()
            .map(|r| std::thread::spawn(move || read_bounded_stream(r)));

        let started = std::time::Instant::now();
        loop {
            if session.cancel_token().is_cancelled() {
                kill_tree(&mut child);
                // Do not block indefinitely if a detached grandchild inherited pipes.
                drop(stdout_handle);
                drop(stderr_handle);
                return Err(SessionError::interrupted());
            }
            match child.try_wait() {
                Ok(Some(_status)) => break,
                Ok(None) => {
                    // Most commands end within a few milliseconds, so the first pauses are short.
                    let pause = started.elapsed() / 4;
                    let (least, most) = (Duration::from_micros(100), Duration::from_millis(10));
                    std::thread::sleep(pause.clamp(least, most));
                }
                Err(err) => {
                    kill_tree(&mut child);
                    drop(stdout_handle);
                    drop(stderr_handle);
                    return Err(SessionError::IoError {
                        message: format!("shell failed while waiting for child process: {err}"),
                        rc: 603,
                    });
                }
            }
        }

        let (stdout_bytes, stdout_trunc) = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let (stderr_bytes, stderr_trunc) = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        if !stdout_bytes.is_empty() {
            let text = String::from_utf8_lossy(&stdout_bytes);
            for line in text.lines() {
                session.write_output_line(line);
            }
            if stdout_trunc {
                session.write_output_line("(shell stdout truncated at 16 MiB)");
            }
        }
        if !stderr_bytes.is_empty() {
            let text = String::from_utf8_lossy(&stderr_bytes);
            for line in text.lines() {
                session.write_output_line(line);
            }
            if stderr_trunc {
                session.write_output_line("(shell stderr truncated at 16 MiB)");
            }
        }
        Ok(())
    }
}

/// `file open|read|write|close` (text-mode subset).
fn exec_file_command(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, tail) = split_first_word(rest.trim());
    match sub.to_ascii_lowercase().as_str() {
        "open" => exec_file_open(session, tail),
        "close" => {
            let names: Vec<&str> = tail.split_whitespace().collect();
            if names.is_empty() {
                return Err(SessionError::syntax("file close requires a handle or _all"));
            }
            for name in names {
                if name == "_all" {
                    session.close_all_file_handles();
                } else {
                    session.close_file_handle(name)?;
                }
            }
            Ok(())
        }
        "r" | "re" | "rea" | "read" => exec_file_read(session, tail),
        "w" | "wr" | "wri" | "writ" | "write" => exec_file_write(session, tail),
        "" => Err(SessionError::syntax("file subcommand expected")),
        other => Err(SessionError::not_implemented(format!("file {other}"))),
    }
}

fn exec_file_open(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::session::write_file::Place;

    let (main, options) = crate::commands::split_options(rest);
    let (handle, after) = split_first_word(main.trim());
    if !is_valid_stata_name(handle) {
        return Err(SessionError::syntax(format!(
            "invalid file handle `{handle}`"
        )));
    }
    // Black-box Stata 19.5: a quote may follow `using` at once. Nothing behind the handle is r(100),
    // another word r(101), a file name of several words without quotes r(198).
    let after = after.trim_start();
    let end = after.find(|c: char| c.is_whitespace() || c == '"' || c == '`');
    let (using_word, path_raw) = after.split_at(end.unwrap_or(after.len()));
    let path_raw = path_raw.trim();
    let quoted = path_raw.starts_with(['"', '`']);
    let rc = match using_word {
        "using" if path_raw.is_empty() || !quoted && path_raw.contains(' ') => 198,
        "using" => 0,
        "" if path_raw.is_empty() => 100,
        _ => 101,
    };
    if rc != 0 {
        return Err(SessionError::runtime(
            rc,
            "file open requires `handle using filename`",
        ));
    }
    let display_name = unquote_path(path_raw)?;
    if quoted && display_name.contains('"') {
        return Err(SessionError::syntax("text behind the file name"));
    }
    let path = session.lexical_path(&display_name);

    let (mut read, mut write, mut replace, mut append) = (false, false, false, false);
    let (mut text_mode, mut binary_mode, mut all_mode) = (false, false, false);
    for opt in options.split_whitespace() {
        match opt.to_ascii_lowercase().as_str() {
            "r" | "re" | "rea" | "read" => {
                if read {
                    return Err(SessionError::syntax("option read specified more than once"));
                }
                read = true;
            }
            "w" | "wr" | "wri" | "writ" | "write" => {
                if write {
                    return Err(SessionError::syntax(
                        "option write specified more than once",
                    ));
                }
                write = true;
            }
            "replace" => {
                if replace {
                    return Err(SessionError::syntax(
                        "option replace specified more than once",
                    ));
                }
                replace = true;
            }
            "a" | "ap" | "app" | "appe" | "appen" | "append" => {
                if append {
                    return Err(SessionError::syntax(
                        "option append specified more than once",
                    ));
                }
                append = true;
            }
            "t" | "te" | "tex" | "text" => {
                if text_mode {
                    return Err(SessionError::syntax("option text specified more than once"));
                }
                text_mode = true;
            }
            "b" | "bi" | "bin" | "bina" | "binar" | "binary" => {
                if binary_mode {
                    return Err(SessionError::syntax(
                        "option binary specified more than once",
                    ));
                }
                binary_mode = true;
            }
            "all" => {
                if all_mode {
                    return Err(SessionError::syntax("option all specified more than once"));
                }
                all_mode = true;
            }
            other => {
                return Err(SessionError::syntax(format!("option {other} not allowed")));
            }
        }
    }
    if text_mode && binary_mode {
        return Err(SessionError::syntax(
            "options text and binary may not be combined",
        ));
    }
    if read == write || (replace && append) || (read && (replace || append)) {
        if read && write {
            return Err(SessionError::not_implemented("file open, read write"));
        }
        return Err(SessionError::syntax(
            "file open requires exactly one of read or write",
        ));
    }
    if session.file_handle(handle).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("file handle {handle} already exists"),
        ));
    }

    if let Some(mem_fs) = session.memory_fs().cloned() {
        let access = if read {
            crate::session::PathAccess::Read
        } else {
            crate::session::PathAccess::Write
        };
        let resolved = session.authorize_path(&path, access)?;
        if read {
            let contents = mem_fs
                .read_bytes(&resolved)
                .map_err(|err| match err.kind() {
                    std::io::ErrorKind::NotFound => {
                        SessionError::runtime(601, format!("file {} not found", resolved.display()))
                    }
                    _ => SessionError::runtime(
                        603,
                        format!("file {} could not be read: {err}", resolved.display()),
                    ),
                })?;
            let file_handle = crate::session::FileHandle {
                path: resolved,
                mode: crate::session::FileHandleMode::Read,
                contents,
                position: 0,
            };
            return session.open_file_handle(handle, file_handle);
        }
        let exists = mem_fs.exists(&resolved);
        let init_res = if append {
            mem_fs.append_bytes(&resolved, b"")
        } else {
            mem_fs.write_bytes(&resolved, b"", replace, false)
        };
        init_res.map_err(|err| match err.kind() {
            std::io::ErrorKind::AlreadyExists => {
                SessionError::runtime(602, format!("file {} already exists", resolved.display()))
            }
            _ => SessionError::runtime(
                603,
                format!("file {} could not be opened: {err}", resolved.display()),
            ),
        })?;
        if replace && !exists {
            session.write_output_line(&format!("(file {display_name} not found)"));
        }
        let place = Place::Memory(mem_fs);
        return session.open_written_file(handle, resolved, place);
    }

    // The file is authorised AND opened here, by descriptor (no symbolic link is followed below
    // the workspace root); read handles buffer the contents now and write handles keep the
    // descriptor, so a later swap of the path can never redirect `file read` / `file write`.
    if read {
        let mut opened = session.open_read_confined(&path).map_err(|err| match err {
            crate::session::ConfinedOpenError::Denied(_) => {
                crate::session::confined_open_error(&err, &path)
            }
            crate::session::ConfinedOpenError::Io { .. } => {
                SessionError::runtime(601, format!("file {} not found", path.display()))
            }
        })?;
        let mut contents = Vec::new();
        {
            use std::io::Read as _;
            opened.file.read_to_end(&mut contents).map_err(|err| {
                SessionError::runtime(
                    603,
                    format!("file {} could not be read: {err}", opened.path.display()),
                )
            })?;
        }
        let file_handle = crate::session::FileHandle {
            path: opened.path,
            mode: crate::session::FileHandleMode::Read,
            contents,
            position: 0,
        };
        return session.open_file_handle(handle, file_handle);
    }
    let exists = std::fs::symlink_metadata(&path).is_ok();
    let mode = if append {
        crate::session::WriteMode::Append
    } else if replace {
        crate::session::WriteMode::Truncate
    } else {
        crate::session::WriteMode::CreateNew
    };
    let opened = session
        .open_write_confined(&path, mode)
        .map_err(|err| match err {
            crate::session::ConfinedOpenError::Io { ref error, .. }
                if error.kind() != std::io::ErrorKind::AlreadyExists =>
            {
                SessionError::runtime(
                    603,
                    format!("file {} could not be opened: {error}", path.display()),
                )
            }
            _ => crate::session::confined_open_error(&err, &path),
        })?;
    if replace && !exists {
        session.write_output_line(&format!("(file {display_name} not found)"));
    }
    session.open_written_file(handle, opened.path, Place::Disk(opened.file))
}

fn exec_file_read(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (handle, after) = split_first_word(rest.trim());
    let macro_name = after.trim();
    if macro_name.is_empty() || macro_name.split_whitespace().count() != 1 {
        return Err(SessionError::syntax(
            "file read requires `handle macroname`",
        ));
    }
    let Some(file) = session.file_handle_mut(handle) else {
        return Err(SessionError::runtime(
            111,
            format!("file handle {handle} not found"),
        ));
    };
    if file.mode != crate::session::FileHandleMode::Read {
        return Err(SessionError::syntax(format!(
            "file handle {handle} not open for reading"
        )));
    }
    let (line, eof) = if file.position >= file.contents.len() {
        (String::new(), true)
    } else {
        let remaining = &file.contents[file.position..];
        let end = remaining
            .iter()
            .position(|b| *b == b'\n')
            .unwrap_or(remaining.len());
        let mut bytes = &remaining[..end];
        if bytes.last() == Some(&b'\r') {
            bytes = &bytes[..bytes.len() - 1];
        }
        let text = crate::byte_text::bytes_to_text(bytes).into_owned();
        file.position += (end + 1).min(remaining.len());
        (text, false)
    };
    session.set_local_macro(macro_name, line);
    session
        .r_returns_mut()
        .set_scalar("eof", StataScalar::Float(if eof { 1.0 } else { 0.0 }));
    Ok(())
}

fn exec_file_write(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // A quote ends the name too (`file write fh"text"`).
    let rest = rest.trim();
    let quote = rest.char_indices().map(|(at, _)| at);
    let mut quote = quote.filter(|&at| crate::commands::starts_quote(&rest[at..]));
    let (handle, _) = split_first_word(&rest[..quote.next().unwrap_or(rest.len())]);
    let items = &rest[handle.len()..];
    match session.file_handle(handle) {
        None => {
            return Err(SessionError::runtime(
                111,
                format!("file handle {handle} not found"),
            ));
        }
        Some(file) if file.mode != crate::session::FileHandleMode::Write => {
            return Err(SessionError::syntax(format!(
                "file handle {handle} not open for writing"
            )));
        }
        Some(_) => {}
    }
    let (text, _) = render_display_items(session, items, DisplayTarget::File)?;
    write_to_handle(session, handle, &text)
}

/// Add `text` to the file behind `handle`, which is open for writing.
fn write_to_handle(session: &StataSession, handle: &str, text: &str) -> Result<(), SessionError> {
    // A copy of the session for repetitions goes without the open files.
    let file = session.written_file(handle).ok_or_else(|| {
        SessionError::runtime(
            603,
            format!("file handle {handle} could not be written: it is not open"),
        )
    })?;
    file.append(&crate::byte_text::text_to_bytes(text))
        .map_err(crate::session::write_failed)
}

#[cfg(test)]
mod working_directory_tests {
    use crate::StataSession;

    /// A session started on a relative directory (the CLI default `.`) still reports and
    /// stores an absolute working directory, so a root captured from `c(pwd)` before a `cd`
    /// resolves to the same place afterwards.
    #[test]
    fn relative_session_directory_reports_absolute_pwd_across_cd() {
        let cwd = std::env::current_dir().unwrap();
        let mut session = StataSession::new(".");
        session
            .run_script("global root `\"`c(pwd)'\"'\ncd \"src\"\nglobal inner `\"`c(pwd)'\"'\ncd \"$root/src\"\nglobal again `\"`c(pwd)'\"'\n")
            .unwrap();
        let root = session.global_macro("root").unwrap().to_string();
        assert_eq!(std::path::Path::new(&root), cwd.as_path());
        let inner = cwd.join("src").display().to_string();
        assert_eq!(session.global_macro("inner"), Some(inner.as_str()));
        assert_eq!(session.global_macro("again"), Some(inner.as_str()));
    }
}
