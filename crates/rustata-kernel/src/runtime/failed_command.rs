//! The command at which a run stopped, for a host that wants to name it.
//!
//! It is the command in the user's own code: inside a program defined in a do-file it is the line
//! that failed, but for an installed program (`winsor2`) it is that program and not a line of its
//! `.ado` file.

use std::cell::RefCell;

use super::{peel_prefixes, split_command_word};
use crate::session::{SessionError, StataSession};

/// The word of a command and the error with which it stopped.
struct Failed {
    word: String,
    error: SessionError,
}

thread_local! {
    /// Kept beside the session, not in it: a repetition on another thread
    /// ([`super::repetitions`]) must not change the session where `capture` catches an error.
    static FAILED: RefCell<Option<Failed>> = const { RefCell::new(None) };
}

/// Forgets a command whose error was caught.
pub(super) fn forget() {
    FAILED.with_borrow_mut(|failed| {
        if failed.is_some() {
            *failed = None;
        }
    });
}

/// Notes how the command `body` ended. If it succeeded, an error inside it was caught. If it
/// failed, a command inside it that stopped with this very error keeps its place, unless the word
/// names an installed program. One that stopped with another error was caught: `bootstrap` goes on
/// after a repetition that failed.
pub(super) fn note<T>(session: &StataSession, body: &str, result: &Result<T, SessionError>) {
    let Err(error) = result else {
        return forget();
    };
    let (word, rest) = split_command_word(body);
    FAILED.with_borrow_mut(|failed| {
        let inside = failed.as_ref().is_some_and(|inner| inner.error == *error);
        if !inside || session.ado_provenance(word).is_some() {
            // `income = 5` starts with the name of a variable.
            let is_command =
                !rest.trim_start().starts_with('=') || super::ado_loader::runs_natively(word);
            *failed = Some(Failed {
                word: if is_command { word } else { "" }.to_string(),
                error: error.clone(),
            });
        }
    });
}

/// [`note`] for a statement with its prefixes: a line that fails before its command runs, or that
/// [`super::stmt_cache`] runs in its own way.
pub(super) fn note_statement<T>(
    session: &StataSession,
    raw: &str,
    result: &Result<T, SessionError>,
) {
    match result {
        Ok(_) => forget(),
        Err(_) => note(session, peel_prefixes(raw.trim()).1, result),
    }
}

impl StataSession {
    /// The word of the command at which the last run on this thread stopped with an error, as
    /// typed (`reg`), and `None` if no command was reached. Empty for a line that starts with a
    /// name but not with a command.
    pub fn take_failed_command(&mut self) -> Option<String> {
        FAILED.take().map(|failed| failed.word)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed(session: &mut StataSession, code: &str) -> Option<String> {
        let result = session.run_script(code);
        assert!(result.is_err(), "{code}: {result:?}");
        session.take_failed_command()
    }

    #[test]
    fn a_run_names_the_command_that_stopped_it() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        session.run_script("set obs 5\ngen x = _n").unwrap();
        for (code, command) in [
            ("summarize x\nreg y x\nsummarize x", "reg"),
            ("quietly noisily regress y x", "regress"),
            ("bysort x: summarize y", "summarize"),
            ("if 1 summarize y", "summarize"),
            ("if 1 {\n summarize y\n}", "summarize"),
            ("foreach v in x y {\n summarize `v'\n}", "summarize"),
            ("forvalues i = 1/3 {\n reg x x if x > 10\n}", "reg"),
            ("foreach v of nothing x {\n display 1\n}", "foreach"),
            ("local a = 1 +\ndisplay 1", "local"),
            ("nosuchcommand x", "nosuchcommand"),
            ("x = 5", ""),
            ("replace = 2", "replace"),
            ("local v\nreplace `v' = 2", "replace"),
            ("display 1\nexit 9", "exit"),
            ("mata: nothing()", "mata"),
            ("do nosuchfile", "do"),
            ("xi: regress y x", "regress"),
            (
                "program define mine\nend\nprogram define mine\nend",
                "program",
            ),
            ("if 1 {\n program define mine\n end\n}", "program"),
            (
                "if 1 {\n foreach v of nothing x {\n  display 1\n }\n}",
                "foreach",
            ),
            ("if 1 {\n if nosuch == 1 {\n  display 1\n }\n}", "if"),
            (
                "forvalues i = 1/2 {\n if 1 {\n  program define mine\n  end\n }\n}",
                "program",
            ),
        ] {
            let name = failed(&mut session, code);
            assert_eq!(name.as_deref(), Some(command), "{code}");
        }
    }

    #[test]
    fn a_caught_error_names_nothing() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        session.run_script("capture summarize y").unwrap();
        // The statement after it stops before a command runs.
        assert_eq!(failed(&mut session, "}"), None);
        let code = "capture summarize y\nforvalues i = 1/2 {\n capture summarize y\n drop z\n}";
        assert_eq!(failed(&mut session, code).as_deref(), Some("drop"));
        assert_eq!(session.take_failed_command(), None);
    }

    #[test]
    fn an_error_behind_a_caught_one_has_its_own_name() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        let setup = "set obs 20\ngen x = _n\ngen y = mod(x, 7)\ngen g = x > 10\n\
                     replace y = . if g == 0\nsort g x\n\
                     program define once, rclass\n if x[1] != 1 | x[20] != 20 drop z\n\
                      return scalar m = 1\nend\n";
        session.run_script(setup).unwrap();
        for (code, command) in [
            // The condition fails after the last command of the block.
            (
                "local c 1\nwhile `c' {\n local c z\n capture summarize y2\n}",
                "while",
            ),
            ("rcof \"summarize z\" == 198", "rcof"),
            ("rcof \"summarize x\" == 111", "rcof"),
            ("for num 1/2: capture summarize y2 \\ drop z", "drop"),
            ("for num 1/2: capture summarize z \\ drop z", "drop"),
            (
                "for num 1/1: rcof \"summarize y2\" == 111 \\ drop z",
                "drop",
            ),
            ("for num 1/1: by g, rc0: regress y x \\ drop z", "drop"),
            ("for num 1/1: by g: correlate y x \\ drop z", "drop"),
            ("bootstrap r(m), reps(3): once", "bootstrap"),
            ("by g, rc0: summarize y2\nassert 1 == 2", "assert"),
            // The same error twice: the first one was caught.
            ("for num 1/1: capture summarize z \\ by z: display 1", "by"),
            (
                "for num 1/1: by g, rc0: summarize z \\ by z: display 1",
                "by",
            ),
            (
                "for num 1/1: rcof \"summarize z\" == 111 \\ by z: display 1",
                "by",
            ),
            (
                "mata:\n(void) _stata(\"summarize z\", 1)\n_error(111, \"variable z not found\")\nend",
                "mata",
            ),
        ] {
            let name = failed(&mut session, code);
            assert_eq!(name.as_deref(), Some(command), "{code}");
        }
    }

    #[test]
    fn a_command_behind_others_has_its_own_name() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        let setup = "set obs 5\ngen x = _n\nprogram define own\n `0'\nend\n\
                     global mata mata: nosuch()\nglobal by by nosuch: summarize x";
        session.run_script(setup).unwrap();
        for (code, command) in [
            ("mata: nosuch()", "mata"),
            ("display _b[z]", "display"),
            ("by nosuch: summarize x", "by"),
        ] {
            for before in [
                "",
                "if 1 ",
                "version 17: ",
                "frame default: ",
                "for num 1/1: ",
                "own ",
                "quietly ",
            ] {
                let code = format!("{before}{code}");
                let name = failed(&mut session, &code);
                assert_eq!(name.as_deref(), Some(command), "{code}");
            }
        }
        for (code, command) in [
            ("$mata", "mata"),
            ("$by", "by"),
            ("own mata: stata(\"summarize z\")", "mata"),
        ] {
            let name = failed(&mut session, code);
            assert_eq!(name.as_deref(), Some(command), "{code}");
        }
    }

    /// A program remembers its lines after a few calls.
    #[test]
    fn a_program_called_often_names_the_same_command_as_one_called_once() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        for (lines, command) in [
            ("confirm number `1'", "confirm"),
            ("if \"`1'\" != \"\" confirm number `1'", "confirm"),
            ("local a = 1 + `1'", "local"),
            ("display 1 + `1'", "display"),
            ("if `1' {\n display 1\n}", "if"),
            ("if 1 {\n display 1 + `1'\n}", "display"),
            ("foreach v in `1' {\n display 1 + `v'\n}", "display"),
            ("capture confirm number x\nassert `1' == 1", "assert"),
        ] {
            for calls in [1, 2, 3, 40] {
                let code = format!(
                    "capture program drop often\nprogram often\n{lines}\nend\n\
                     forvalues i = 1/{calls} {{\n local a 1\n \
                     if `i' == {calls} local a nosuch\n often `a'\n}}"
                );
                let name = failed(&mut session, &code);
                assert_eq!(name.as_deref(), Some(command), "{calls} calls: {lines}");
            }
        }
    }

    /// A loop runs some lines in a faster way after a few turns.
    #[test]
    fn a_long_loop_names_the_same_command_as_a_short_one() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(folder.path());
        let mut wrong = Vec::new();
        for (line, command) in [
            ("regress y x", "regress"),
            ("qui reg y x", "reg"),
            ("if `i' >= 1 regress y x", "regress"),
            ("if `i' < 1 display 1\n else regress y x", "regress"),
            (
                "if `i' < 1 display 1\n else if `i' >= 1 regress y x",
                "regress",
            ),
            ("if `i' < 1 display 1\n else if `bad' display 1", "else"),
            ("if `bad' display 1", "if"),
            ("`cmd'", "regress"),
            ("qui `cmd'", "regress"),
            ("if `i' >= 1 `cmd'", "regress"),
            ("`cmd' if x < 100", "regress"),
            ("local a = 1 + `bad'", "local"),
            ("if `i' >= 1 local a = 1 + `bad'", "local"),
            ("if `i' >= 1 scalar a = 1 + `bad'", "scalar"),
            ("capture reg y x\n if `i' == `n' drop z", "drop"),
            ("if `i' >= 1 qui sum `v' [aw=`w']", "sum"),
            ("confirm number `bad'", "confirm"),
            ("qui assert `bad' == 0", "assert"),
            ("if `i' >= 1 confirm number `bad'", "confirm"),
            ("display 1 + `bad'", "display"),
            ("global a = 1 + `bad'", "global"),
            (
                "capture confirm number y\n if `i' == `n' file write nofile \"`i'\"",
                "file",
            ),
        ] {
            for turns in [1, 2, 3, 20] {
                let code = format!(
                    "clear\nset obs 20\ngen x = _n\ngen y = mod(x, 7)\nlocal n {turns}\n\
                     local cmd regress y x\nlocal v x\nlocal w g\ngen g = 1\n\
                     forvalues i = 1/{turns} {{\n local bad 0\n \
                     if `i' == {turns} replace y = .\n if `i' == {turns} replace g = -1\n \
                     if `i' == {turns} local bad nosuch\n \
                     {line}\n}}"
                );
                let name = failed(&mut session, &code);
                if name.as_deref() != Some(command) {
                    wrong.push((line, turns, name));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn a_program_in_the_code_names_its_line_and_an_installed_one_itself() {
        let folder = tempfile::tempdir().unwrap();
        let ado = "program define installed\n syntax varname\n summarize `varlist'\nend\n";
        std::fs::write(folder.path().join("installed.ado"), ado).unwrap();
        let mut session = StataSession::new(folder.path());
        session.run_script("set obs 5\ngen x = _n").unwrap();
        let own = "program define own\n version 17\n `0'\nend\n";
        session.run_script(own).unwrap();
        for (code, command) in [
            ("own drop y", "drop"),
            ("own exit 7", "exit"),
            ("installed y", "installed"),
            ("own installed y", "installed"),
        ] {
            let name = failed(&mut session, code);
            assert_eq!(name.as_deref(), Some(command), "{code}");
        }
        // A loop knows after a few turns which program a line calls.
        for (program, good, bad, command) in [
            ("own", "display 1", "drop y", "drop"),
            ("own", "display 1", "exit 7", "exit"),
            ("own", "installed x", "installed y", "installed"),
            ("installed", "x", "y", "installed"),
            ("quietly installed", "x", "y", "installed"),
        ] {
            let code = format!(
                "forvalues i = 1/9 {{\n local a {good}\n if `i' == 9 local a {bad}\n \
                 {program} `a'\n}}"
            );
            let name = failed(&mut session, &code);
            assert_eq!(name.as_deref(), Some(command), "{code}");
        }
    }
}
