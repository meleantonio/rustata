//! Commands of a loop that are read once: those that write text (`display`, `file write`), store
//! numbers (`post`, `return scalar`) or test them (`assert`), and the way to some more commands
//! that are built into Stata ([`built_in`]).
//!
//! A command has three ways. The general one looks for it anew on every pass. From the fourth pass
//! on only its macros are filled in, and its function gets the text ([`Direct`]). After more passes
//! that text is read as well, with a [`Template`] for its expressions ([`Parsed`]). A way that does
//! not cover a pass leaves it to the one before, with nothing done. All of them evaluate, format and
//! write with the same functions.

use std::borrow::Cow;

use super::line_plan::{
    Name, Piece, Template, fill_text, forget_text, holds_brace, is_glued_to_macro, pieces,
};
use crate::commands::data::{
    in_row, replace_values, simple_assertion, simple_replacement, test_assertion,
};
use crate::commands::data_glue::{post_expressions, post_row};
use crate::estimation::postest::has_matrix_ref_candidate;
use crate::runtime::control_flow::argument_names;
use crate::runtime::expr::{Expr, eval_expr, parse_expr, stata_value_to_scalar};
use crate::runtime::repetitions::watched_command;
use crate::runtime::source::is_valid_stata_name;
use crate::runtime::{
    BuiltIn, Count, DisplayItem, DisplayTarget, DisplayText, ReadSyntax, ReturnTarget, Shown,
    SmallPrefixes, built_in, exec_full_setting, exec_read_syntax, full_setting,
    is_free_text_command, is_valid_return_macro_name, open_compound_quotes, peel_prefixes,
    read_display_items, relocate_clauses, return_scalar, show_items, show_on_screen,
    split_command_word, supports_post_option_relocation, write_to_handle,
};
use crate::session::{FileHandleMode, SessionError, StataSession};

/// How often the general way runs a command before it is looked at here.
const RUNS_BEFORE: u8 = 3;

/// How often its function gets the text of a command before that is read: reading costs as much as
/// so many passes save.
const RUNS_BEFORE_PARSE: u8 = 24;

/// After this many passes in a row that a way could not run, it is given up.
const MAX_MISSES: u8 = 8;

/// A command that begins with one of the words of [`built_in`].
#[derive(Debug)]
pub(super) struct CommandPlan {
    pub(super) prefixes: SmallPrefixes,
    direct: Option<Direct>,
    /// The passes in a row that the general way ran.
    misses: u8,
    parsed: Option<Parsed>,
    /// The passes of `direct` up to [`RUNS_BEFORE_PARSE`], and one more once its text was read.
    runs: u8,
    /// The passes in a row that `parsed` left to `direct`.
    parse_misses: u8,
    /// `parsed` has this pass.
    is_parsed: bool,
}

impl CommandPlan {
    /// A plan for `line`, if it can have one.
    pub(super) fn new(line: &str) -> Option<Self> {
        let (prefixes, body) = peel_prefixes(line);
        let (word, rest) = split_command_word(body);
        built_in(word)?;
        // Every other `replace` has a better plan, or none.
        (word != "replace" || Row::split(rest).is_some()).then(|| Self::with(prefixes))
    }

    /// A plan for `line`, which ran often enough to be read at once.
    pub(super) fn of_known_word(line: &str) -> Option<Self> {
        let misses = RUNS_BEFORE;
        Self::new(line).map(|plan| Self { misses, ..plan })
    }

    const fn with(prefixes: SmallPrefixes) -> Self {
        Self {
            prefixes,
            direct: None,
            misses: 0,
            parsed: None,
            runs: 0,
            parse_misses: 0,
            is_parsed: false,
        }
    }

    /// Look up the macros of this pass. `None`, with nothing done, where the general way has to run
    /// `line`. If it `is_line` of a stream, a macro of it may hold the brace of a block.
    pub(super) fn fill(&mut self, session: &StataSession, line: &str, is_line: bool) -> Option<()> {
        if self.direct.is_none() && self.misses == RUNS_BEFORE {
            self.direct = Direct::read(peel_prefixes(line.trim()).1.trim());
            self.misses = if self.direct.is_some() { 0 } else { MAX_MISSES };
        }
        let filled = self.fill_way(session, is_line);
        self.misses = match filled {
            Some(()) => 0,
            None => self.misses.saturating_add(1),
        };
        filled
    }

    fn fill_way(&mut self, session: &StataSession, is_line: bool) -> Option<()> {
        let direct = self.direct.as_mut()?;
        if is_line && holds_brace(session, &direct.pieces) {
            return None;
        }
        if self.runs == RUNS_BEFORE_PARSE {
            self.parsed = Parsed::read(&direct.typed);
        }
        self.runs = self.runs.saturating_add(1).min(RUNS_BEFORE_PARSE + 1);
        self.is_parsed = false;
        // Whoever watches goes by the text of a command.
        if let Some(parsed) = &mut self.parsed
            && !session.is_watched()
        {
            if parsed.fill(session).is_some() {
                (self.is_parsed, self.parse_misses) = (true, 0);
                return Some(());
            }
            self.parse_misses += 1;
            if self.parse_misses == MAX_MISSES {
                self.parsed = None;
            }
        }
        direct.fill(session)
    }

    /// Run the command with what [`Self::fill`] has found.
    pub(super) fn run(&self, session: &mut StataSession) -> Result<(), SessionError> {
        match (&self.parsed, &self.direct) {
            (Some(parsed), _) if self.is_parsed => parsed.run(session),
            (_, Some(direct)) if session.is_watched() => {
                watched_command(session, &direct.text, |session| direct.run(session))
            }
            (_, Some(direct)) => direct.run(session),
            (_, None) => unreachable!("a command without a way was not filled in"),
        }
    }

    /// Whether the general way is to run the line from now on.
    pub(super) fn is_spent(&self) -> bool {
        self.misses >= MAX_MISSES
    }

    /// Give back the long texts of a run.
    pub(super) fn forget(&mut self) {
        if let Some(direct) = &mut self.direct {
            forget_text(&mut direct.text);
        }
        if let Some(parsed) = &mut self.parsed {
            parsed.forget();
        }
    }
}

/// A command whose function is known.
#[derive(Debug)]
struct Direct {
    run: BuiltIn,
    typed: String,
    pieces: Vec<Piece>,
    /// Coefficients and matrices in it are replaced by their values before it runs.
    is_rewritten: bool,
    /// Clauses behind its options are moved to the front.
    is_sorted: bool,
    is_matrix: bool,
    /// Its text with the contents of the macros, after [`Self::fill`].
    text: String,
}

impl Direct {
    /// Read `body`, a command as typed without its prefixes.
    fn read(body: &str) -> Option<Self> {
        let (word, rest) = split_command_word(body);
        if is_glued_to_macro(rest) {
            return None;
        }
        let is = |full: &str, shortest: usize| word.len() >= shortest && full.starts_with(word);
        let is_matrix = is("matrix", 3);
        let reads_references = is_matrix
            || is("confirm", 4)
            || is("tokenize", 5)
            || matches!(word, "args" | "char" | "file" | "gettoken" | "syntax");
        Some(Self {
            run: built_in(word)?,
            typed: body.to_string(),
            pieces: pieces(body)?,
            is_rewritten: !reads_references,
            is_sorted: supports_post_option_relocation(word),
            is_matrix,
            text: String::new(),
        })
    }

    fn fill(&mut self, session: &StataSession) -> Option<()> {
        self.text.clear();
        fill_text(session, &self.pieces, &mut self.text)?;
        self.text.truncate(self.text.trim_end().len());
        if self.is_rewritten && has_matrix_ref_candidate(session, &self.text) {
            return None;
        }
        if self.is_sorted && self.text.contains(',') {
            let (word, rest) = split_command_word(&self.text);
            if !matches!(relocate_clauses(rest, word), Ok(Cow::Borrowed(_))) {
                return None;
            }
        }
        if self.text.contains('[') {
            // An empty weight is taken away, and one with random numbers is drawn before.
            let (word, rest) = split_command_word(&self.text);
            let rest = rest.trim_start();
            let may_draw = self.is_matrix && (rest.starts_with("ac") || rest.starts_with("vec"));
            if may_draw || !is_free_text_command(word) {
                return None;
            }
        }
        Some(())
    }

    fn run(&self, session: &mut StataSession) -> Result<(), SessionError> {
        crate::runtime::expr_ext::reset_running_sums();
        (self.run)(session, split_command_word(&self.text).1)
    }
}

/// The name of a file or of a set of results, with the contents of its macros.
#[derive(Debug)]
struct Target {
    name: Name,
    text: String,
}

impl Target {
    /// The name at the start of `text`, and what follows it.
    fn split(text: &str) -> Option<(Self, &str)> {
        let (name, rest) = Name::split(text.trim_start())?;
        let text = String::new();
        name.may_be(|_| true).then_some((Self { name, text }, rest))
    }

    /// [`Self::split`] where the name ends with a blank.
    fn split_word(text: &str) -> Option<(Self, &str)> {
        Self::split(text).filter(|(_, rest)| rest.starts_with([' ', '\t']))
    }

    /// The name now, `None` if it is none: a macro without contents leaves it to the next word.
    fn fill(&mut self, session: &StataSession) -> Option<&str> {
        self.name.fill(session, &mut self.text)?;
        is_valid_stata_name(&self.text).then_some(self.text.as_str())
    }
}

/// The number of a row at the end of a command.
#[derive(Debug)]
struct Row(Name);

impl Row {
    /// What stands before ` in row`, and that row, if `text` ends with it.
    fn split(text: &str) -> Option<(&str, Self)> {
        let (before, row) = text.trim_end().rsplit_once(" in ")?;
        let (row, rest) = Name::split(row.trim_start())?;
        let is_number = |text: &str| text.bytes().all(|b| b.is_ascii_digit());
        (rest.is_empty() && row.may_be(is_number)).then_some((before, Self(row)))
    }

    /// The row now, if the data have it.
    fn now(&self, session: &StataSession) -> Option<isize> {
        let mut text = String::new();
        self.0.fill(session, &mut text)?;
        let is_number = text.bytes().all(|b| b.is_ascii_digit());
        let row: usize = is_number.then(|| text.parse().ok())??;
        (1..=session.dataset().n_obs())
            .contains(&row)
            .then_some(())?;
        isize::try_from(row).ok()
    }
}

/// A command whose text was read.
#[derive(Debug)]
enum Parsed {
    Display(Items),
    /// `file write handle items`
    Write {
        handle: Target,
        items: Items,
    },
    /// `assert exp`
    Assert(Template),
    /// `post handle (exp) (exp) ...`
    Post {
        handle: Target,
        values: Template,
    },
    /// `return scalar name = exp`
    Return {
        to: ReturnTarget,
        name: Target,
        value: Template,
    },
    /// `replace name = exp in row`
    Replace {
        variable: Target,
        value: Template,
        row: Row,
        /// The place of the variable, and the row.
        now: (usize, isize),
    },
    /// `set name value` without macros, with its name in full, or `None` if it has no effect.
    Set(Option<String>),
    /// `args name name ...` without macros
    Args(Vec<String>),
    /// `syntax description` without macros
    Syntax(ReadSyntax),
}

impl Parsed {
    /// Read `body`, a command as typed without its prefixes.
    fn read(body: &str) -> Option<Self> {
        let (word, rest) = split_command_word(body);
        let is = |full: &str, shortest: usize| word.len() >= shortest && full.starts_with(word);
        if is("display", 2) {
            Items::read(rest, DisplayTarget::Screen).map(Self::Display)
        } else if word == "file" {
            let rest = rest.trim_start().strip_prefix("write")?;
            let rest = rest.starts_with([' ', '\t']).then_some(rest)?;
            let (handle, rest) = Target::split_word(rest)?;
            let items = Items::read(rest, DisplayTarget::File)?;
            Some(Self::Write { handle, items })
        } else if is("assert", 2) {
            let split = |text: &str| Some((vec![simple_assertion(text)?], ()));
            Some(Self::Assert(Template::read_all(rest, false, split)?.0))
        } else if word == "post" {
            let (handle, rest) = Target::split_word(rest)?;
            let split = |text: &str| {
                let values = post_expressions(text).ok()?.into_iter();
                let values: Option<_> = values.map(|value| parse_expr(&value).ok()).collect();
                Some((values?, ()))
            };
            let (values, ()) = Template::read_all(rest, false, split)?;
            Some(Self::Post { handle, values })
        } else if is("return", 3) {
            Self::read_return(ReturnTarget::R, rest)
        } else if is("ereturn", 4) {
            Self::read_return(ReturnTarget::E, rest)
        } else if word == "replace" {
            let (rest, row) = Row::split(rest)?;
            let (variable, rest) = Target::split(rest)?;
            let split = |text: &str| Some((vec![simple_replacement(text)?], ()));
            let (value, ()) = Template::read_all(rest, false, split)?;
            Some(Self::Replace {
                variable,
                value,
                row,
                now: (0, 0),
            })
        } else if word == "set" && !rest.contains(['`', '$']) {
            full_setting(rest).ok().map(Self::Set)
        } else if word == "args" && !rest.contains(['`', '$']) {
            let names = argument_names(rest).ok()?.into_iter();
            Some(Self::Args(names.map(str::to_string).collect()))
        } else if word == "syntax" && !rest.contains(['`', '$']) {
            ReadSyntax::new(rest).ok().map(Self::Syntax)
        } else {
            None
        }
    }

    fn read_return(to: ReturnTarget, rest: &str) -> Option<Self> {
        let rest = rest.trim_start().strip_prefix("scalar")?;
        let rest = rest.starts_with([' ', '\t']).then_some(rest)?;
        let (name, rest) = Target::split(rest)?;
        let value = rest.trim_start().strip_prefix('=')?;
        let split = |text: &str| Some((vec![parse_expr(text.trim()).ok()?], ()));
        let (value, ()) = Template::read_all(value, false, split)?;
        Some(Self::Return { to, name, value })
    }

    fn fill(&mut self, session: &StataSession) -> Option<()> {
        match self {
            Self::Display(items) => items.fill(session),
            Self::Write { handle, items } => {
                let file = session.file_handle(handle.fill(session)?)?;
                (file.mode == FileHandleMode::Write).then_some(())?;
                items.fill(session)
            }
            Self::Assert(condition) => condition.fill(session),
            Self::Post { handle, values } => {
                handle.fill(session)?;
                values.fill(session)
            }
            Self::Return { name, value, .. } => {
                is_valid_return_macro_name(name.fill(session)?).then_some(())?;
                value.fill(session)
            }
            Self::Replace {
                variable,
                value,
                row,
                now,
            } => {
                let place = session.dataset().variable_index(variable.fill(session)?)?;
                *now = (place, row.now(session)?);
                value.fill(session)
            }
            Self::Set(_) | Self::Args(_) => Some(()),
            Self::Syntax(syntax) => syntax.fill(session),
        }
    }

    fn run(&self, session: &mut StataSession) -> Result<(), SessionError> {
        match self {
            Self::Display(items) => {
                let shown = items.show(session)?;
                show_on_screen(session, shown);
                Ok(())
            }
            Self::Write { handle, items } => {
                let shown = items.show(session)?;
                write_to_handle(session, &handle.text, &shown.text)
            }
            Self::Assert(condition) => {
                test_assertion(session, &condition.exps()[0], None, None, "")
            }
            Self::Post { handle, values } => post_row(
                session,
                &handle.text,
                Ok(values.exps()),
                |session, value| eval_expr(value, session, None),
            ),
            Self::Return { to, name, value } => {
                return_scalar(session, *to, &name.text, |session| {
                    let value = eval_expr(&value.exps()[0], session, None);
                    value.map(stata_value_to_scalar)
                })
            }
            Self::Replace { value, now, .. } => {
                let (place, row) = *now;
                let rows = (None, Some(&in_row(row)));
                let result = replace_values(session, place, &value.exps()[0], rows, false);
                session.note_memory();
                result
            }
            Self::Set(None) => Ok(()),
            Self::Set(Some(setting)) => exec_full_setting(session, setting),
            Self::Args(names) => {
                session.name_arguments(names);
                Ok(())
            }
            Self::Syntax(syntax) => exec_read_syntax(session, syntax),
        }
    }

    fn forget(&mut self) {
        match self {
            Self::Display(items) => items.forget(),
            Self::Write { handle, items } => {
                forget_text(&mut handle.text);
                items.forget();
            }
            Self::Assert(condition) => condition.forget(),
            Self::Post { handle, values } => {
                forget_text(&mut handle.text);
                values.forget();
            }
            Self::Return { name, value, .. }
            | Self::Replace {
                variable: name,
                value,
                ..
            } => {
                forget_text(&mut name.text);
                value.forget();
            }
            Self::Set(_) | Self::Args(_) | Self::Syntax(_) => {}
        }
    }
}

/// The items of `display`, `file write` or `: display`.
#[derive(Debug)]
pub(super) struct Items {
    /// A value is the number of its expression.
    items: Vec<Result<DisplayItem<usize>, SessionError>>,
    values: Template,
    target: DisplayTarget,
}

impl Items {
    pub(super) fn read(text: &str, target: DisplayTarget) -> Option<Self> {
        let split = |text: &str| {
            // `display` closes them.
            if open_compound_quotes(text) > 0 {
                return None;
            }
            let mut values = Vec::new();
            let mut items = Vec::new();
            for item in read_display_items(text, target) {
                items.push(Ok(match item.ok()? {
                    DisplayItem::Value(value) => {
                        values.push(parse_expr(&value).ok()?);
                        DisplayItem::Value(values.len() - 1)
                    }
                    DisplayItem::Directive(_, Some(Count::Of(_))) => return None,
                    DisplayItem::Directive(name, count) => DisplayItem::Directive(name, count),
                    DisplayItem::Format(format) => DisplayItem::Format(format),
                    DisplayItem::Smcl => DisplayItem::Smcl,
                }));
            }
            Some((values, items))
        };
        let (mut values, items) = Template::read_all(text, true, split)?;
        // `: display` is run before the prefixes of its line.
        if target == DisplayTarget::Macro && values.depends_on_prefix() {
            return None;
        }
        Some(Self {
            items,
            values,
            target,
        })
    }

    pub(super) fn fill(&mut self, session: &StataSession) -> Option<()> {
        self.values.fill(session)
    }

    pub(super) fn show(&self, session: &StataSession) -> Result<DisplayText, SessionError> {
        show_items(session, &self.items, self.target, |&i| {
            let value = &self.values.exps()[i];
            // Any other character may stand for a byte that text cannot hold.
            if let Expr::Str(text) = value
                && text.bytes().all(|byte| (1..0x80).contains(&byte))
            {
                return Ok(Shown::Text(text));
            }
            let value = eval_expr(value, session, None)?;
            Ok(Shown::Value(stata_value_to_scalar(value)))
        })
    }

    pub(super) fn forget(&mut self) {
        self.values.forget();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::is_builtin_command;

    #[test]
    fn every_command_with_a_plan_is_built_into_stata() {
        let commands = [
            "args",
            "assert",
            "c_local",
            "cd",
            "char",
            "confirm",
            "display",
            "ereturn",
            "file",
            "gettoken",
            "global",
            "local",
            "mark",
            "markout",
            "marksample",
            "matrix",
            "post",
            "replace",
            "return",
            "scalar",
            "set",
            "sreturn",
            "syntax",
            "tempfile",
            "tempname",
            "tempvar",
            "timer",
            "tokenize",
        ];
        for command in commands {
            assert!(built_in(command).is_some(), "{command}");
            for end in 1..=command.len() {
                let word = &command[..end];
                let is_known = built_in(word).is_none() || is_builtin_command(word);
                assert!(is_known, "a program could take the place of {word}");
            }
            assert!(built_in(&format!("{command}x")).is_none());
        }
    }

    #[test]
    fn the_usual_statements_are_read() {
        for body in [
            r#"display "row `i' of many""#,
            r#"display %9.3f x1 "  " %9.3f x2"#,
            r#"di as text "a" as result %9.2f `a' _col(20) "b" _continue"#,
            r#"display "{txt}(`a') {res}`i'""#,
            r#"file write `h' %9.3f (x1) " & " %4.0f (`i') _tab "`a'" _n"#,
            "display `i' `a' _skip(2) `a' _n",
            "assert x1 > `a'",
            r#"assert "`a'" != """#,
            r#"post `p' (`i') (x1 + 1) ("`a'")"#,
            "return scalar z`i' = x1 * `a'",
            "replace x = `a' + x[2] in `i'",
            "replace x`i' = 1 in 3",
            r#"replace s = "`a' b" in `i'"#,
            "ereturn scalar z = 1",
            "set more off",
            "args a b",
            "syntax [anything] [if] [, Opt(integer 1) *]",
        ] {
            assert!(Parsed::read(body).is_some(), "{body}");
        }
        for body in [
            // What a macro holds joins the text beside it, or is the number of a directive.
            "display _skip(`a')",
            "display `a'b",
            "display %9.2f`a' 5",
            "display `i'`a'",
            "display _b[x]",
            r#"display `"open"#,
            "assert x > `a' if y",
            "assert x, rc0",
            "post `p' x[`a'",
            "return local z `a'",
            "set obs `a'",
            "matrix M[1,2] = `a'",
            "args a-b",
            "replace x = 1",
            "replace x = 1 in 1/2",
            "replace x = 1 in 2, nopromote",
            "replace x = _b[y] in 2",
            "replace x = 1 if y in 2",
            "replace x in 1 = 1 in 2",
            "args a `b'",
            "syntax [, `a'(string)]",
            "syntax Varlist",
        ] {
            assert!(Parsed::read(body).is_none(), "{body}");
        }
    }

    /// Statements of each kind; `i` counts the passes, and `a` holds one of the contents.
    const STATEMENTS: [&str; 78] = [
        "display x `a' \"|\" `i' _skip(1) `a' _n",
        r#"display "row `i' of `a'""#,
        r#"display `"row `a' "of" many"'"#,
        "display `a'",
        "display `i' `a'",
        "display %9.3f `a' \"|\" %-9s \"`a'\" \"|\"",
        r#"display as text "{bf:a}`a'" _column(20) as result x1 _continue"#,
        r#"display _asis "{txt}`a'" as smcl "{txt}b""#,
        r#"display _dup(3) "`a'" _newline %5.1f 2 _skip(3) runiform()"#,
        "display `a' _n sum(`i') sum(1)",
        "display %`a'.2f x1",
        "display = `a' + 1",
        "display x \" \" x[2] \" \" M[1,2]",
        "display text",
        "di\"`a'\"",
        "display \"td(`a') el(M,1,`a') `a'[1]\"",
        "display c(noisily) \" \" _rc",
        "file write h \"row `i' & `a'\" _n",
        "file write h %9.3f (x1) _tab (`a') _tab %4.0f (`i') _n",
        "file write h %9.2f (`a') _asis",
        "file write `a' \"b\"",
        "assert `a' > 0",
        "assert x > `a'",
        "assert \"`a'\" == \"3\"",
        "assert x1 < `i', rc0",
        "assert x < `a', rc0, fast",
        "assert runiform() < .5",
        "post p (`i') (`a') (\"`a'\")",
        "post p (runiform()) (x1) (text)",
        "post p (`a') (1)",
        "post `a' (1) (2) (\"b\")",
        "matrix M[1,2] = `a'",
        "matrix M[`i',1] = `i'",
        "return scalar z = `a'",
        "return scalar `a' = `i'",
        "confirm number `a'",
        "confirm variable `a'",
        "tokenize `a' b",
        "global g`a' `a'",
        "set obs `a'",
        "set more off",
        "local d : display %5.2f `a' \"`a'\"",
        "local d : word `a' of 1 2 3",
        "local d : word 2 of `a' b c",
        "local d : word count `a' b",
        "local d : subinstr local a \"3\" \"`i'\"",
        "local d : list a | i",
        "local d : length local a",
        "c_local d `a'",
        "replace x = `i' in `a'",
        "replace x = `a' in 2",
        "replace x = x[_n-1] + `a' in 3",
        "replace y = sum(`a') + _n in 4",
        "replace s = \"`a'\" in 2",
        "replace s = \"q`i'\" in `a'",
        "replace `a' = `i' in 1",
        "replace y = runiform() in `a'",
        "gettoken d e : a\ndisplay `\"[`d'][`e']\"'",
        "gettoken d : a, parse(\"`i'\")",
        "args d e\ndisplay `\"[`d'][`e']\"'",
        "args `a'",
        "args d `a'",
        "local 0 `a'\ncapture noisily syntax [anything] [if] [, Opt(string) *]\n\
         display `\"[`anything'][`if'][`opt'][`options']\"'",
        "local 0 , a(`a')\ncapture noisily syntax [, A(integer 4) B(real 1)]\ndisplay `\"`a' `b'\"'",
        "local 0 `a'\ncapture noisily syntax varlist(max=1) [in] [, *]\n\
         display `\"[`varlist'][`in'][`options']\"'",
        "syntax [`a']",
        "syntax [, `a'(string)]",
        "marksample d",
        "sreturn local z `a'",
        "callee",
        "callee `a' `i'",
        "callee `i' \"`a'\"",
        "callee \"`i'\" `a'",
        "noisily callee `a'",
        "taker `a'",
        "taker x, `a'",
        "taker `a', opt(`i')",
        "taker x if x == `a', other(`i') opt(`a')",
    ];

    /// A session can hold thousands of lines that each saw a long text once.
    #[test]
    fn a_parsed_command_gives_the_room_of_a_long_name_back() {
        let mut session = StataSession::new(".");
        session.set_local_macro("long", "a".repeat(5000));
        for body in [
            "file write `long' \"a\"",
            "post `long' (1)",
            "return scalar `long' = 1",
        ] {
            let mut plan = Parsed::read(body).unwrap();
            // Whether it can be a name does not matter here.
            let _ = plan.fill(&session);
            let room = |plan: &Parsed| match plan {
                Parsed::Write { handle: name, .. }
                | Parsed::Post { handle: name, .. }
                | Parsed::Return { name, .. } => name.text.capacity(),
                _ => unreachable!(),
            };
            assert!(room(&plan) >= 5000, "{body}");
            plan.forget();
            assert_eq!(room(&plan), 0, "{body}");
        }
    }

    /// Statements with a macro at the end of a word, or an operand that can be a word of the syntax.
    const GLUED: [&str; 82] = [
        "local d : di`a'",
        "local d : display`a' x1",
        "local d : di${v`i'}",
        "local d:di`a'\"b\"",
        "di`a' x1",
        "display`a'",
        "display${v`i'} 1",
        "display _skip`a' 1",
        "display as`a' text 1",
        "display %9.2f`a' x1",
        "display x`a' 1",
        "assert`a' > 0",
        "assert x1`a'",
        "assert`a'",
        "post`a' p (1) (2) (text)",
        "post p`a' (1) (2) (text)",
        "post p (1)`a' (2) (text)",
        "file`a' write h \"x\"",
        "file write`a' h \"x\"",
        "file write h`a' \"x\"",
        "return`a' scalar z = 1",
        "return scalar`a' z = 1",
        "return scalar z`a' = 1",
        "return scalar z =`a'",
        "set`a' more off",
        "set more`a' off",
        "set more off`a'",
        "scalar`a' s = 1",
        "scalar s`a' = 1",
        "scalar define`a' s = 1",
        "scalar s = 1`a'",
        "local`a' d 5",
        "local d`a' 5",
        "local d`a'= 5",
        "local d`a': display 5",
        "local d =`a'",
        "local ++d`a'",
        "matrix`a' M[1,2] = 1",
        "matrix M`a'[1,2] = 1",
        "confirm`a' number 5",
        "confirm number`a' 5",
        "timer on`a'",
        "timer`a' on 3",
        "global`a' g 5",
        "tokenize`a' b",
        "char`a' x[n] 1",
        "if`a' == 2 display 1",
        "if 1`a' display 1",
        "if`a' display 1",
        "if x1 display`a' 1",
        "if 1 di`a'",
        "if 1 if`a' display 3",
        "assert `a' == 1",
        "assert `a'",
        "assert 1 == `a'",
        "assert `a'==1 & x1 > 1",
        "display `a' + 1",
        "scalar s = `a' + 1",
        "replace`a' y = 1 in 2",
        "replace y`a' = 1 in 2",
        "replace y =`a' in 2",
        "replace y = 1`a' in 2",
        "replace y = 1 in`a' 2",
        "replace y = 1 in 2`a'",
        "callee`a'",
        "callee`a' 1",
        "callee${v`i'}",
        "call`a' 1",
        "cap`a' callee 1",
        "quietly`a' callee 1",
        "taker`a'",
        "taker x`a'",
        "args`a' d",
        "args d`a'",
        "syntax`a' [anything]",
        "syntax [anything`a']",
        "gettoken`a' d : a",
        "gettoken d`a' : a",
        "gettoken d :`a' i",
        "local d : word`a' 1 of x",
        "marksample`a' d",
        "c_local`a' d 3",
    ];

    /// What a macro holds: numbers for as long as a statement needs to be read, then everything else.
    fn contents() -> Vec<&'static str> {
        let odd = [
            "3",
            "-3",
            ".5",
            "-.5",
            "007",
            "1.5e-07",
            ".",
            ".b",
            "-.",
            "1 + 2",
            "x",
            "x1",
            "text",
            "h",
            "_n",
            "_rc",
            "as",
            "if",
            "in 1",
            "using",
            "e",
            "",
            " ",
            "3 4",
            "(4)",
            "a b",
            "é",
            "a\"b",
            "\"",
            "\"\"",
            "'",
            "`\"q\"'",
            "a'",
            "{",
            "}",
            "{bf:q}",
            "[1]",
            "x[1]",
            "_b[x]",
            "rowsof(M)",
            "a(b",
            "\\",
            "a\\",
            "=",
            "=2",
            ",",
            ", rc0",
            "%9.2f",
            "3",
            "7",
            "nosuch",
            " 1",
            "splay",
            " x",
            "&1",
            "(1)",
        ];
        let plain = ["2", "5", "-1", "0.25"];
        plain.iter().copied().cycle().take(34).chain(odd).collect()
    }

    /// A session with everything that the statements use.
    fn session(dir: &std::path::Path) -> StataSession {
        let mut session = StataSession::new(dir);
        session
            .run_script(
                "set seed 5\nset obs 4\ngenerate x = _n - 1\ngenerate byte y = _n\n\
                 generate s = \"a\"\nscalar x1 = 3.14159\n\
                 scalar using = 1\nscalar if = 1\nscalar in = 2\n\
                 scalar text = \"some text\"\nmatrix M = (1, 2 \\ 3, 4)\n\
                 file open h using h.txt, write text replace\n\
                 postfile p a b str9 c using p.dta, replace\n\
                 program callee, rclass\nargs a b\n\
                 display `\"callee [`0'][`1'][`2'][`*'][`a'][`b'][`3']\"'\n\
                 return scalar z = 7\nend\n\
                 program taker, rclass\nsyntax [anything] [if] [in] [, Opt(string) *]\n\
                 display `\"taker [`anything'][`if'][`in'][`opt'][`options']\"'\n\
                 return local opt `\"`opt'\"'\nend\n",
            )
            .unwrap();
        for (i, content) in contents().iter().enumerate() {
            session.set_global_macro(format!("v{}", i + 1), *content);
        }
        session
    }

    /// What is left of a run: its output, files and results.
    fn trace(session: &mut StataSession, dir: &std::path::Path) -> String {
        session
            .run_script(
                "capture noisily scalar list\ncapture noisily matrix list M\nreturn list\n\
                 describe\nformat x y %21x\nlist\n\
                 display runiform() \" \" _N\nfile close _all\ncapture postclose p\n\
                 capture noisily use p.dta, clear\nformat a b %21x\ncapture noisily list\n",
            )
            .unwrap();
        let file = std::fs::read(dir.join("h.txt")).unwrap();
        format!("{}{}", session.output(), String::from_utf8_lossy(&file))
    }

    /// What `script` leaves behind, once all passes ran.
    fn after(script: &str) -> String {
        let dir = tempfile::tempdir().unwrap();
        let mut session = session(dir.path());
        session.run_script(script).unwrap();
        let last = format!("pass {} ", contents().len());
        assert!(session.output().contains(&last), "{script}");
        trace(&mut session, dir.path())
    }

    /// The first pass of a loop always takes the general way.
    #[test]
    fn a_line_does_the_same_however_often_it_ran() {
        let count = contents().len();
        let each = |line: &dyn Fn(usize) -> String| (1..=count).map(line).collect::<String>();
        let program = |name: &str, body: &str| format!("program {name}, rclass\n{body}end\n");
        for statement in STATEMENTS.iter().chain(&GLUED) {
            for prefix in ["capture noisily ", "quietly capture noisily "] {
                let line = format!("{prefix}{statement}");
                let pass = format!(
                    "mata: st_local(\"a\", st_global(\"v`i'\"))\n{line}\n\
                     display \"pass `i' \" _rc\nmata: st_local(\"d\")\n"
                );
                let looped = format!("forvalues i = 1/{count} {{\n{pass}}}\n");
                let written = each(&|i| format!("forvalues i = {i}/{i} {{\n{pass}}}\n"));
                let [looped, written] =
                    [looped, written].map(|body| after(&(program("mine", &body) + "mine\n")));
                assert_eq!(looped, written, "{line}");

                // The same as the line of a program that is called on every pass.
                let body = format!("args i\n{pass}");
                let often = program("mine", &body) + &each(&|i| format!("mine {i}\n"));
                let once =
                    each(&|i| program(&format!("mine{i}"), &body) + &format!("mine{i} {i}\n"));
                assert_eq!(after(&often), after(&once), "called: {line}");
            }
        }
        for lines in [
            "if 0 display 1\nelse if`a' display 2\nelse display 3",
            "if 0 display 1\nelse`a' display 2",
            "if 0 display 1\nelse if 1`a' display 2\nelse display 3",
            "if 0 display 1\nelse if`a' 1 display 2\nelse display 3",
            "if 1 display 1\nelse if`a' 1 display 2\nelse display 3",
            "if 0 display 1\nelse di`a'",
            "if 0 {\ndisplay 1\n}\nelse if 1`a' {\ndisplay 2\n}\nelse {\ndisplay 3\n}",
            "forvalues j = 1/2`a' {\ndisplay `j'\n}",
            "foreach j`a' in 1 2 {\ndisplay \"`j'\"\n}",
        ] {
            let pass = format!(
                "mata: st_local(\"a\", st_global(\"v`i'\"))\ncapture noisily {{\n{lines}\n}}\n\
                 display \"pass `i' \" _rc\n"
            );
            let looped = format!("forvalues i = 1/{count} {{\n{pass}}}\n");
            let written = each(&|i| format!("forvalues i = {i}/{i} {{\n{pass}}}\n"));
            let [looped, written] =
                [looped, written].map(|body| after(&(program("mine", &body) + "mine\n")));
            assert_eq!(looped, written, "{lines}");
        }
    }
}
