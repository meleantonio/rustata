//! The call of a program as a line of a loop or of another program.
//!
//! The general way asks anew on every pass whether the first word is a prefix, a short name, a
//! command of Stata or one of a community package, and which program it names. The answer for a name
//! that is none of these holds until a program comes or goes
//! ([`StataSession::numbers_of_programs`]), so from the fourth pass on only the macros of the line are
//! filled in, and the program runs.

use std::sync::{Arc, Weak};

use super::is_cacheable_command_head;
use super::line_plan::{Piece, fill_text, forget_text, holds_brace, is_glued_to_macro, pieces};
use crate::runtime::control_flow::StoredProgram;
use crate::runtime::{
    SmallPrefixes, is_builtin_command, is_native_community_command, is_short_name, lookup_program,
    peel_prefixes, split_command_word, visible_program,
};
use crate::session::StataSession;

/// How often the general way runs a line before it is read here.
const RUNS_BEFORE: u8 = 3;

/// After this many passes in a row that the general way had to run, a line is no longer tried here.
const MAX_MISSES: u8 = 8;

/// A line that calls a program if there is one with the name of its first word.
#[derive(Debug)]
pub(super) struct CallPlan {
    pub(super) prefixes: SmallPrefixes,
    call: Option<Call>,
    /// The passes in a row that the general way ran.
    misses: u8,
}

#[derive(Debug)]
struct Call {
    name: String,
    /// The line without its prefixes.
    pieces: Vec<Piece>,
    found: Option<Found>,
    /// That line with the contents of its macros.
    text: String,
}

/// The program that a name meant when somebody looked last.
#[derive(Debug)]
struct Found {
    /// Weak, because the line may be one of that program.
    program: Weak<StoredProgram>,
    /// The `.ado` file that it comes from.
    file: Option<Arc<str>>,
    /// The `.ado` file whose program has the line. Its private programs come first.
    asked_from: Option<Arc<str>>,
    numbers: [u64; 4],
}

/// Whether `word` can only be the name of a program or of a command that looks for one first: none
/// of the ways that the dispatcher tries before leads to it.
fn may_name_a_program(word: &str) -> bool {
    let is_keyword = |keyword: &&str| word.eq_ignore_ascii_case(keyword);
    let mut keywords = ["if", "else", "by", "bys", "byso", "bysor", "bysort"].iter();
    let is_name_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    word.len() <= 32
        && word.bytes().all(is_name_byte)
        && word.starts_with(|c: char| !c.is_ascii_digit())
        && !keywords.any(is_keyword)
        && !is_builtin_command(word)
        && !is_native_community_command(word)
        && !is_short_name(word)
        // These have plans of their own.
        && !is_cacheable_command_head(word)
}

impl CallPlan {
    /// A plan for `line`, if it can have one.
    pub(super) fn new(line: &str) -> Option<Self> {
        let (prefixes, body) = peel_prefixes(line);
        may_name_a_program(split_command_word(body).0).then_some(Self {
            prefixes,
            call: None,
            misses: 0,
        })
    }

    /// Look up the macros and the program of this pass. `None`, with nothing done, where the general
    /// way has to run `line`. If it `is_line` of a stream, a macro of it may hold the brace of a
    /// block.
    pub(super) fn fill(
        &mut self,
        session: &mut StataSession,
        line: &str,
        is_line: bool,
    ) -> Option<(Arc<StoredProgram>, Option<Arc<str>>)> {
        if self.call.is_none() && self.misses == RUNS_BEFORE {
            self.call = Call::read(peel_prefixes(line.trim()).1.trim());
            self.misses = if self.call.is_some() { 0 } else { MAX_MISSES };
        }
        let call = self.call.as_mut();
        let found = call.and_then(|call| call.fill(session, is_line));
        self.misses = match found {
            Some(_) => 0,
            None => self.misses.saturating_add(1),
        };
        found
    }

    /// The line without its prefixes, after [`Self::fill`].
    pub(super) fn text(&self) -> &str {
        self.call.as_ref().map_or("", |call| &call.text)
    }

    /// Whether the general way is to run the line from now on.
    pub(super) fn is_spent(&self) -> bool {
        self.misses >= MAX_MISSES
    }

    /// Give back the long text of a run.
    pub(super) fn forget(&mut self) {
        if let Some(call) = &mut self.call {
            forget_text(&mut call.text);
        }
    }
}

impl Call {
    /// Read `body`, a line as typed without its prefixes.
    fn read(body: &str) -> Option<Self> {
        let (name, rest) = split_command_word(body);
        if is_glued_to_macro(rest) {
            return None;
        }
        Some(Self {
            name: name.to_string(),
            pieces: pieces(body)?,
            found: None,
            text: String::new(),
        })
    }

    fn fill(
        &mut self,
        session: &mut StataSession,
        is_line: bool,
    ) -> Option<(Arc<StoredProgram>, Option<Arc<str>>)> {
        if is_line && holds_brace(session, &self.pieces) {
            return None;
        }
        self.text.clear();
        fill_text(session, &self.pieces, &mut self.text)?;
        self.text.truncate(self.text.trim_end().len());
        let numbers = session.numbers_of_programs();
        if let Some(found) = &self.found
            && found.numbers == numbers
            && found.asked_from.as_deref() == session.current_ado_file()
            && let Some(program) = found.program.upgrade()
        {
            return Some((program, found.file.clone()));
        }
        visible_program(session, &self.name)?;
        let asked_from = session.shared_ado_file();
        let (program, file) = lookup_program(session, &self.name)?;
        self.found = Some(Found {
            program: Arc::downgrade(&program),
            file: file.clone(),
            asked_from,
            // The first call of a file goes into the trace.
            numbers: session.numbers_of_programs(),
        });
        Some((program, file))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_line_that_can_call_a_program_gets_a_plan() {
        for line in [
            "callee",
            "callee x",
            "quietly callee, a",
            "capture noisily callee `a'",
        ] {
            assert!(CallPlan::new(line).is_some(), "{line}");
        }
        for line in [
            "",
            "`cmd' x",
            "callee[1]",
            "5",
            "if 1 callee",
            "else callee",
            "by g: callee",
            "bysort g: callee",
            "version 14: callee",
            "display 1",
            "generate y = 1",
            "summarize x",
            "local a 1",
            "qby g: callee",
            "te x",
            "{",
            "}",
        ] {
            let plan = CallPlan::new(line).filter(|_| Call::read(peel_prefixes(line).1).is_some());
            assert!(plan.is_none(), "{line}");
        }
    }

    /// The output of `script`, each line of which is on its own.
    fn output(script: &str) -> String {
        let mut session = StataSession::new(".");
        session.run_script(script).unwrap();
        session.output().to_string()
    }

    /// `callee` means another program, or none, after each of the changes.
    #[test]
    fn a_call_finds_the_program_that_there_is_now() {
        let define = |says: &str| {
            format!("capture program drop callee\nprogram callee\ndisplay \"{says} `0'\"\nend\n")
        };
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().display();
        std::fs::write(dir.path().join("callee.ado"), define("from the file")).unwrap();
        std::fs::write(dir.path().join("again.do"), define("again")).unwrap();
        let changes = [
            "program drop callee".to_string(),
            "program drop _all".to_string(),
            "discard".to_string(),
            format!("quietly do \"{folder}/again.do\""),
            format!("quietly adopath ++ \"{folder}\""),
        ];
        for at in [1, 2, 4, 5, 7] {
            for first in &changes {
                for second in &changes {
                    let mut looped = format!("{}forvalues i = 1/12 {{\n", define("first"));
                    let mut written = define("first");
                    for (pass, change) in [(at, first), (at + 2, second)] {
                        looped += &format!("if `i' == {pass} capture noisily {change}\n");
                    }
                    looped += "capture noisily callee `i'\ndisplay _rc\n}\n";
                    for i in 1..=12 {
                        for (pass, change) in [(at, first), (at + 2, second)] {
                            if i == pass {
                                written += &format!("capture noisily {change}\n");
                            }
                        }
                        written += &format!("capture noisily callee {i}\ndisplay _rc\n");
                    }
                    assert_eq!(output(&looped), output(&written), "{looped}");
                }
            }
        }
    }
}
