//! Syntax check of a do-file for `rustata validate`. Nothing in it is run.
//!
//! The statements come from [`SourceCursor`], the reader of `run`, and are split by the functions of
//! `run`: what `run` accepts as syntax must pass here. What depends on the data, on a macro or on a
//! condition is not known, and no problem.

use std::collections::HashSet;

use super::control_flow::{find_outside_quotes, is_block_only_command, leading_word};
use super::control_flow::{split_condition, visit_outside_quotes};
use super::mata_runtime::{is_block_end, mata_brace_delta, one_liner, scan_mata_comment_line};
use super::mata_runtime::{prefixed_block_opener, prefixed_brace_opener};
use super::source::{SourceCursor, SourceItem, program_define_name};
use super::{
    is_free_text_command, macro_literal_value, macros, peel_prefixes, split_by_prefix,
    split_command_word,
};
use crate::session::{SessionError, UserProgram};
use crate::stata_parser::PrefixKind;

/// What [`check_source`] found in a do-file, up to where Stata stops reading it.
#[derive(Debug, Default)]
pub struct CheckedSource {
    /// Statements outside programs.
    pub statements: usize,
    pub programs: usize,
    pub problems: Vec<SyntaxProblem>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SyntaxProblem {
    pub code: &'static str,
    pub message: String,
}

/// Check the syntax of `raw_source`. An error is one of reading it: a program or the rows of `input`
/// without an `end`, or a bad program header.
pub fn check_source(source_name: &str, raw_source: &[u8]) -> Result<CheckedSource, SessionError> {
    let text = crate::byte_text::bytes_to_text(raw_source);
    let mut checker = Checker::default();
    checker.read(SourceCursor::new(source_name, &text))?;
    Ok(checker.found)
}

/// What stands for a macro reference, whose text is not known.
pub(crate) const MACRO: &str = "__macro";

/// Whether the code at some place runs, `None` where a condition decides.
type Runs = Option<bool>;

fn and(a: Runs, b: Runs) -> Runs {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

fn not(a: Runs) -> Runs {
    a.map(|a| !a)
}

/// Where a command stands.
#[derive(Clone, Copy)]
struct Place {
    runs: Runs,
    /// Behind `capture`, or in a block behind it.
    captured: bool,
    /// Whether an `if` before an `else` held.
    held: Runs,
}

/// What the reader does behind a statement.
enum Next {
    GoOn,
    /// `exit` ends the do-file.
    Stop,
    /// Rows of `input` follow, behind `capture` or not.
    Rows {
        captured: bool,
    },
    /// The lines of a Python block follow.
    Python,
    /// The body of the program with this header follows.
    Program {
        header: String,
        captured: bool,
    },
}

#[derive(Default)]
struct Checker {
    found: CheckedSource,
    /// The blocks that are open.
    blocks: Vec<Place>,
    /// Whether the last `if` at this level, or one before its `else if`, held.
    held: Runs,
    in_program: bool,
    /// Whether there may be data.
    has_data: bool,
    /// Programs without `syntax`, which take any text.
    free_programs: HashSet<String>,
}

impl Checker {
    fn read(&mut self, mut cursor: SourceCursor) -> Result<(), SessionError> {
        while let Some(item) = cursor.next_item()? {
            let text = match item {
                SourceItem::DefineProgram(program) => {
                    self.program(&program)?;
                    continue;
                }
                SourceItem::Statement { text, .. } => text,
            };
            self.found.statements += usize::from(!self.in_program);
            if let Some((prefixes, mut open)) = mata_block(&text) {
                let captured = self.blocks.last().is_some_and(|block| block.captured)
                    || prefixes.contains(&PrefixKind::Capture);
                // After `#delimit ;` the lines behind a brace are statements of their own.
                while open > 0
                    && let Some(SourceItem::Statement { text, .. }) = cursor.next_item()?
                {
                    open += mata_brace_delta(&text, &mut false);
                }
                if !captured && open > 0 {
                    self.unterminated_block("mata");
                }
                continue;
            }
            match self.statement(&mask_macros(&text)) {
                Next::GoOn => {}
                Next::Stop => break,
                // Black-box Stata 19.5 reads the rows from the do-file, also for a program.
                Next::Rows { .. } if self.in_program => {}
                Next::Rows { captured } => match cursor.skip_input_rows() {
                    // Beside other data the rows end with the last observation, wherever that is.
                    Err(_) if self.has_data || captured => break,
                    read => {
                        read?;
                        self.has_data = true;
                    }
                },
                Next::Python => {
                    if !cursor.skip_python_block() {
                        self.unterminated_block("python");
                    }
                }
                Next::Program { header, captured } => {
                    self.found.statements -= 1;
                    match cursor.define_program(&header) {
                        Ok(program) => self.program(&program)?,
                        Err(_) if captured => break,
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        Ok(())
    }

    fn program(&mut self, program: &UserProgram) -> Result<(), SessionError> {
        self.found.programs += 1;
        if self
            .blocks
            .last()
            .is_some_and(|block| block.runs == Some(false))
        {
            return Ok(());
        }
        let lines = program.lines.iter().map(|line| line.raw_source.as_str());
        let body = lines.collect::<Vec<_>>().join("\n");
        let has_syntax = body
            .lines()
            .filter(|line| !line.trim_start().starts_with('*'))
            .filter_map(|line| line.split("//").next())
            .any(|line| {
                line.split(|c| !is_name_char(c))
                    .any(|word| word == "syntax")
            });
        if has_syntax {
            self.free_programs.remove(&program.name);
        } else if !program.name.contains(MACRO) {
            self.free_programs.insert(program.name.clone());
        }
        let mut inner = Self {
            in_program: true,
            free_programs: std::mem::take(&mut self.free_programs),
            ..Self::default()
        };
        let semicolon = program.delimit_semicolon;
        let read = inner.read(SourceCursor::with_delimit(&program.name, &body, semicolon));
        self.free_programs = inner.free_programs;
        self.found.problems.extend(inner.found.problems);
        read
    }

    fn problem(&mut self, code: &'static str, message: impl Into<String>) {
        let message = message.into();
        self.found.problems.push(SyntaxProblem { code, message });
    }

    fn unterminated_block(&mut self, kind: &str) {
        let message = format!("unterminated `{kind}` block (missing `end`)");
        self.problem("parser.unterminated_block", message);
    }

    fn statement(&mut self, text: &str) -> Next {
        let mut line = text.trim();
        while let Some(behind) = line.strip_prefix('}') {
            self.held = self.blocks.pop().and_then(|block| block.held);
            line = behind.trim_start();
        }
        let block = self.blocks.last();
        let place = Place {
            runs: block.map_or(Some(true), |block| block.runs),
            captured: block.is_some_and(|block| block.captured),
            held: Some(false),
        };
        self.line(line, place)
    }

    /// Check `line`, which may open a block.
    fn line(&mut self, line: &str, mut at: Place) -> Next {
        let (prefixes, rest) = peel_prefixes(line);
        at.captured |= prefixes.contains(&PrefixKind::Capture);
        let rest = rest.trim();
        if rest.is_empty() || rest.starts_with('*') || rest.starts_with("//") {
            return Next::GoOn;
        }
        if let Some(behind) = rest.strip_prefix('{') {
            return self.block(behind.trim(), at);
        }
        let (word, tail) = leading_word(rest);
        let brace = || {
            let brace = find_outside_quotes(rest, |_, byte| byte == b'{')?;
            Some((rest[..brace].trim_end(), &rest[brace..]))
        };
        match word {
            "if" => {
                let tail = tail.trim();
                let split = split_condition(tail);
                let split = split.or_else(|| brace().map(|(head, body)| (&head[2..], body)));
                if let Some((condition, command)) = split {
                    let holds = constant(condition);
                    at.runs = and(at.runs, holds);
                    at.held = not(and(not(at.held), not(holds)));
                    self.held = at.held;
                    // Black-box Stata 19.5 ignores what follows this brace on its line.
                    if command.starts_with('{') && !command.ends_with('}') {
                        self.blocks.push(at);
                        return Next::GoOn;
                    }
                    return self.line(command, at);
                }
            }
            "else" => {
                at.held = self.held;
                at.runs = and(at.runs, not(self.held));
                return self.line(tail, at);
            }
            "vers" | "versi" | "versio" | "version" | "frame" | "xi" | "xi," => {
                if let Some(command) = behind_colon(word, tail) {
                    return self.line(command, at);
                }
                if let Some((_, body)) = brace() {
                    return self.line(body, at);
                }
            }
            // A macro may be the header of a block.
            _ if is_block_only_command(word) || word.contains(MACRO) && rest.ends_with('{') => {
                if let Some((_, body)) = brace() {
                    at.runs = and(at.runs, None);
                    return self.line(body, at);
                }
            }
            _ => {}
        }
        if at.runs == Some(false) {
            return Next::GoOn;
        }
        self.command(rest, at)
    }

    /// Open the block of a header, with `text` behind its brace.
    fn block(&mut self, text: &str, at: Place) -> Next {
        // Below version 8 the block may end on its line.
        let body = text.strip_suffix('}');
        if body.is_none() {
            self.blocks.push(at);
        }
        match self.line(body.unwrap_or(text), at) {
            // Since version 8, a command behind the brace is an error.
            Next::Stop => Next::GoOn,
            next => next,
        }
    }

    /// Check a command without prefixes.
    fn command(&mut self, text: &str, mut at: Place) -> Next {
        let (word, rest) = split_command_word(text);
        if is_shell(word) || self.free_programs.contains(word) {
            return Next::GoOn;
        }
        if matches!(text, "python" | "python:") {
            return Next::Python;
        }
        // The options of a program may stand in a macro.
        let (main, options) = text.split_once(',').unwrap_or((text, ""));
        let header = if options.contains(MACRO) { main } else { text };
        if !self.in_program && matches!(program_define_name(header), Ok(Some(_))) {
            let (header, captured) = (header.to_string(), at.captured);
            return Next::Program { header, captured };
        }
        at.captured |= matches!(split_by_prefix(text), Ok(Some((by, _))) if by.rc0);
        if at.captured {
            // `capture` takes the error, and the do-file goes on.
        } else if is_open_quote(text) {
            if !takes_open_quote(word, rest) {
                self.problem("parser.unterminated_string", "unterminated string literal");
            }
        } else if !is_free_text_command(word)
            && one_liner(text).is_none()
            // Black-box Stata 19.5: `xi, pre(_Z) pre(_W i.a` runs.
            && !(word == "xi" && rest.trim_start().starts_with(',') && !rest.contains(':'))
            && has_open_parenthesis(crate::commands::split_options(rest).1)
        {
            self.problem("parser.invalid_option", "unterminated option parentheses");
        }
        match word {
            "inp" | "inpu" | "input" => {
                let captured = at.captured;
                return Next::Rows { captured };
            }
            "clear" if matches!(rest.trim(), "" | "all" | "*") => self.has_data = false,
            "drop" if rest.trim() == "_all" => self.has_data = false,
            "set" if rest.trim_start().starts_with("ob") => self.has_data = true,
            "sysuse" | "webuse" | "import" | "insheet" | "do" | "run" | "insobs" | "range"
            | "drawnorm" | "restore" => {
                self.has_data = true;
            }
            _ if !word.is_empty() && "use".starts_with(word) => self.has_data = true,
            _ => {}
        }
        match word {
            "e" | "ex" | "exi" | "exit" if !self.in_program && at.runs == Some(true) => {
                // `capture` takes the error of an `exit #`, and the do-file goes on.
                let code = crate::commands::split_options(rest).0.trim();
                let code = code.strip_prefix('=').unwrap_or(code);
                let clean = code.is_empty() || constant(code) == Some(false);
                if at.captured && !clean {
                    return Next::GoOn;
                }
                Next::Stop
            }
            _ => Next::GoOn,
        }
    }
}

/// The prefixes of a Mata block, and how many `}` it lacks, or 1 without its `end`.
fn mata_block(text: &str) -> Option<(Vec<PrefixKind>, i64)> {
    let (first, body) = text.split_once('\n').unwrap_or((text, ""));
    if let Some((prefixes, _)) = prefixed_block_opener(first) {
        let mut depth = 0;
        let mut lines = body
            .lines()
            .map(|line| scan_mata_comment_line(line, &mut depth));
        let has_end = lines.any(|line| is_block_end(&line));
        return Some((prefixes, i64::from(!has_end)));
    }
    let (prefixes, depth) = prefixed_brace_opener(first)?;
    let mut in_comment = false;
    let lines = body
        .lines()
        .map(|line| mata_brace_delta(line, &mut in_comment));
    Some((prefixes, lines.sum::<i64>() + depth as i64))
}

/// The command of `version #: command` and `frame name: command`, where `tail` follows the first
/// word. Other commands of `frame` may hold a colon, too.
pub(crate) fn behind_colon<'a>(word: &str, tail: &'a str) -> Option<&'a str> {
    let (head, command) = tail.split_at(find_outside_quotes(tail, |_, byte| byte == b':')?);
    (word != "frame" || head.split_whitespace().count() == 1).then(|| &command[1..])
}

/// Whether `condition` holds, if it is a number.
fn constant(condition: &str) -> Runs {
    let number = condition.trim().trim_matches(['(', ')']).trim();
    // `inf` and `nan` are names of variables.
    let number = number
        .parse::<f64>()
        .ok()
        .filter(|number| number.is_finite());
    number.map(|number| number != 0.0)
}

fn is_shell(word: &str) -> bool {
    let ab = |full: &str, min: usize| word.len() >= min && full.starts_with(word);
    matches!(word, "!" | "!!") || ab("shell", 2) || ab("xshell", 3) || word == "winexec"
}

/// `text` with every macro reference replaced by [`MACRO`], as `run` finds them.
pub(crate) fn mask_macros(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(['`', '$']) {
        out.push_str(&rest[..at]);
        let behind = &rest[at + 1..];
        let escaped = out.ends_with('\\') && !out.ends_with("\\\\");
        let end = if escaped || behind.starts_with('"') {
            None
        } else if rest[at..].starts_with('`') {
            macros::find_matching_local_end(behind)
        } else if let Some(name) = behind.strip_prefix('{') {
            macros::matching_close_brace(name).map(|end| end + 1)
        } else if let Some(name) = behind.strip_prefix('`') {
            macros::find_matching_local_end(name).map(|end| end + 1)
        } else {
            macros::global_name_len(behind).checked_sub(1)
        };
        if let Some(end) = end {
            out.push_str(MACRO);
            rest = &behind[end + 1..];
        } else {
            out.push_str(&rest[at..=at]);
            rest = behind;
        }
    }
    out + rest
}

/// Whether `text` ends inside a string.
fn is_open_quote(text: &str) -> bool {
    find_outside_quotes(&format!("{text} "), |at, _| at == text.len()).is_none()
}

/// Whether a `(` in `options` is never closed.
fn has_open_parenthesis(options: &str) -> bool {
    let mut open = 0usize;
    visit_outside_quotes(options, |_, byte| match byte {
        b'(' => open += 1,
        b')' => open = open.saturating_sub(1),
        _ => {}
    });
    open > 0
}

/// Whether the command `word` runs with `rest`, which ends inside a string. Black-box Stata 19.5: a
/// text to show or to keep may lack its closing quote, as may a hypothesis or the name of a file.
fn takes_open_quote(word: &str, rest: &str) -> bool {
    let ab = |full: &str, min: usize| word.len() >= min && full.starts_with(word);
    let (first, _) = leading_word(rest);
    if ab("local", 3) || ab("global", 2) || word == "c_local" {
        let value = rest.trim_start().trim_start_matches(is_name_char).trim();
        return !value.starts_with(['=', '+', '-']) && macro_literal_value(value).is_ok();
    }
    let main = crate::commands::split_options(rest).0;
    let in_main = is_open_quote(main);
    if ab("label", 2) && in_main {
        return ["var", "de", "da", "sa"]
            .iter()
            .any(|sub| first.starts_with(sub));
    }
    if ab("graph", 2) {
        return in_main && first == "export";
    }
    if matches!(word, "putpdf" | "putdocx") {
        return in_main && first == "save";
    }
    if ab("confirm", 4) {
        return in_main && matches!(first, "file" | "new");
    }
    let takes_any =
        ab("display", 2) || ab("test", 2) || word == "lincom" || ab("notes", 4) || ab("pause", 3);
    let files = [
        "adopath", "cd", "chdir", "cmdlog", "copy", "cross", "do", "erase", "export", "help",
        "import", "include", "infile", "infix", "insheet", "joinby", "log", "mkdir", "net",
        "outfile", "outsheet", "putexcel", "rm", "rmdir", "run", "saveold", "ssc", "sysuse",
        "webuse",
    ];
    let names_file = ab("use", 1) || ab("save", 2) || ab("merge", 3) || ab("type", 2);
    let names_file = names_file || ab("describe", 1) || files.contains(&word);
    // Only `copy` has a name before the one that is open, and a text in an `if` is no name.
    let (before, _) = main.split_once('"').unwrap_or((main, ""));
    let is_name = !before.trim_end().ends_with(['=', '(', ',', '<', '>']);
    let is_name = is_name && (word == "copy" || main.find('"') == main.rfind('"'));
    // A macro may hold any of these commands.
    takes_any || word.contains(MACRO) || names_file && is_name && in_main
}

fn is_name_char(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}
