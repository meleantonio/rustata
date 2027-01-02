//! `rustata validate` accepts the syntax that `rustata run` accepts, and rejects what it rejects.
//! Every do-file here also runs, in a folder with a small dataset. Black-box Stata 19.5 agrees on
//! each form.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;
use tempfile::tempdir;

const DATA: &str = "set obs 30\ngen x = mod(_n, 7)\ngen y = x + mod(_n, 3)\ngen d = mod(_n, 2)\ngen t = _n\nsave data, replace\n";

fn rustata(folder: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rustata-cli"))
        .current_dir(folder)
        .env("RUSTATA_STATE_ROOT", folder.join("state"))
        .args(args)
        .output()
        .unwrap()
}

/// The return code of `validate` and its message, 0 for a file that passes.
fn validate(folder: &Path, source: &str) -> (i64, String) {
    fs::write(folder.join("checked.do"), source).unwrap();
    let out = rustata(folder, &["--json", "validate", "checked.do"]);
    let answer: Value = serde_json::from_slice(&out.stdout)
        .or_else(|_| serde_json::from_slice(&out.stderr))
        .unwrap();
    assert_eq!(answer["ok"] == true, out.status.success());
    let rc = if answer["ok"] == true {
        0
    } else {
        answer["rc"].as_i64().unwrap()
    };
    (rc, answer.to_string())
}

fn runs(folder: &Path, source: &str) -> bool {
    fs::write(folder.join("run.do"), format!("{DATA}{source}")).unwrap();
    let args = ["run", "--offline", "--threads", "1", "run.do"];
    rustata(folder, &args).status.success()
}

fn assert_accepted(sources: &[&str]) {
    let folder = tempdir().unwrap();
    for source in sources {
        assert!(runs(folder.path(), source), "run stops: {source}");
        let (rc, answer) = validate(folder.path(), source);
        assert_eq!(rc, 0, "{source}\n{answer}");
    }
}

fn assert_rejected(sources: &[(&str, i64)]) {
    let folder = tempdir().unwrap();
    for (source, rc) in sources {
        assert!(!runs(folder.path(), source), "run goes on: {source}");
        let answer = validate(folder.path(), source);
        assert_eq!(answer.0, *rc, "{source}\n{}", answer.1);
    }
}

#[test]
fn rows_of_input_end_with_their_end() {
    assert_accepted(&[
        "clear\ninput a b\n1 2\n3 4\nend\ndisplay a[2]",
        "clear\ninput ///\n a str5 b\n1 \"it's (\"\n2 \"x\nend",
        "clear\nquietly input a\n1\nend",
        "clear\n#delimit ;\ninput a b;\n1 2;\nend;\n#delimit cr\ndisplay 1",
        // Beside data, the rows end with the last observation.
        "clear\nset obs 2\ninput a\n1\n2\ndisplay \"on\"",
        "clear\nset obs 2\nclear results\ninput a\n1\n2\ndisplay 1",
        "if 0 {\ninput a\n1\n}",
    ]);
    assert_rejected(&[
        ("clear\ninput a b\n1 2\n", 612),
        ("clear\nset more off\ninput a b\n1 2\ndisplay 1", 612),
        ("clear\ninput a\n1\nend\nsummarize a, detail(", 198),
    ]);
}

#[test]
fn options_in_parentheses_may_touch_what_follows() {
    assert_accepted(&[
        "bootstrap r(mean), reps(2): summarize x",
        "capture noisily bootstrap r(mean), reps(2): summarize x",
        "permute x r(mean), reps(2): summarize y",
        "simulate r(mean), reps(2): summarize x",
        "statsby, by(d): summarize y",
        "stepwise, pr(.9): regress y x t",
        "tsset t\nrolling, window(20): summarize y",
        "svyset _n\nsvy, subpop(d): mean y",
        "regress y x, vce(robust)level(90)",
        "scatter y x, title(\"a)b\")nodraw",
        "scatter y x, title(`\"a \"b\" (\"')nodraw",
        "scatter y x, title(a (b) c)nodraw",
    ]);
    // `run` still wants a blank here, which Stata doesn't.
    let folder = tempdir().unwrap();
    for source in [
        "logit d x, vce(robust)or",
        "logit d x, vce(robust)or nolog",
        "poisson y x, exposure(t)vce(robust)irr",
    ] {
        let (rc, answer) = validate(folder.path(), source);
        assert_eq!(rc, 0, "{source}\n{answer}");
    }
    assert_rejected(&[
        ("summarize x, detail(", 198),
        ("regress y x, level(90) vce(robust", 198),
        ("bootstrap r(mean), reps(2: summarize x", 198),
        ("scatter y x, title(\"a)\"", 198),
        ("if x == 1 summarize x, detail(", 198),
        ("program define p\nsummarize x, detail(\nend\np", 198),
    ]);
}

#[test]
fn a_macro_may_hold_parentheses() {
    assert_accepted(&[
        "local o meanonly\nsummarize x, `macval(o)'",
        "summarize x, `=cond(1, \"meanonly\", \"\")'",
        "summarize x, `=cond(1, \"de\", \"(\")'tail",
        "local o meanonly\nlocal p o\nsummarize x, ``p''",
        "global o meanonly\nsummarize x, ${o}",
        "local o title(a)\nscatter y x, `o' ytitle(\"b (\") note(\"c)\")nodraw",
        "local o \"title(a\"\nscatter y x, `o')",
    ]);
    assert_rejected(&[
        ("local o meanonly\nsummarize x, `macval(o)' detail(", 198),
        ("local o a\nscatter y x, title(`o'", 198),
        (
            "local p p\nprogram define `p'\nend\nlocal c summarize\n`c' x, detail(",
            198,
        ),
    ]);
}

/// Text behind a top-level `exit` is not read.
#[test]
fn a_do_file_ends_at_exit() {
    const REST: [&str; 6] = [
        "local a \"abc",
        "notes, with an open ( one",
        "summarize x, detail(",
        "program define a\nprogram define b\nend\nend",
        "mata:\nx = 1",
        "input a\n1",
    ];
    let folder = tempdir().unwrap();
    for exit in [
        "exit",
        "ex",
        "exi",
        "exit 0",
        "exit, clear",
        "exit, STATA",
        "quietly exit",
        "capture exit",
        "capture exit = 0",
        "  exit // done",
        "#delimit ;\nexit;",
        "if 1 {\nexit\n}",
        "if 1 exit",
        "if 0 {\n}\nelse {\nexit\n}",
        "quietly {\nforvalues i = 1/2 {\n}\nexit\n}",
        "capture {\nexit\n}",
        "version 16: exit",
    ] {
        for rest in REST {
            let source = format!("{exit}\n{rest}\n");
            assert!(runs(folder.path(), &source), "run stops: {source}");
            let (rc, answer) = validate(folder.path(), &source);
            assert_eq!(rc, 0, "{source}\n{answer}");
        }
    }
    // With an error code it ends the do-file, too.
    assert_eq!(validate(folder.path(), "exit 9\nlocal a \"abc").0, 0);

    for goes_on in [
        "program define p\nexit\nend",
        "capture program define p\nexit\nend",
        "local p p\nprogram define `p'\nexit\nend",
        "forvalues i = 1/2 {\nexit\n}",
        "foreach i in a b {\nif 1 {\nexit\n}\n}",
        "local o rclass\nprogram define p, `o'\nexit\nend",
        "if 1 { exit }",
        "gen inf = 0\nif inf exit",
        "if 0 exit",
        "if 0 {\nexit\n}",
        "if 1 {\n}\nelse {\nexit\n}",
        "capture exit 9",
        "if 1 {\nprogram define p\nexit\nend\n}",
    ] {
        let source = format!("{goes_on}\nlocal a \"abc\n");
        assert!(!runs(folder.path(), &source), "run goes on: {source}");
        assert_eq!(validate(folder.path(), &source).0, 198, "{source}");
    }
    // Only the run knows whether this one ends the file, so what follows is read.
    let source = "if c(N) >= 0 exit\nlocal a \"abc\n";
    assert!(runs(folder.path(), source));
    assert_eq!(validate(folder.path(), source).0, 198);
}

#[test]
fn a_shell_line_is_neither_read_nor_run() {
    let folder = tempdir().unwrap();
    for word in ["!", "! ", "shell ", "sh ", "winexec ", "quietly !", "!!"] {
        for text in ["touch made \"", "touch made; echo it's (", "touch made `\""] {
            let (rc, answer) = validate(folder.path(), &format!("{word}{text}\n"));
            assert_eq!(rc, 0, "{word}{text}\n{answer}");
        }
    }
    assert!(!folder.path().join("made").exists());
}

#[test]
fn some_commands_take_an_open_quote() {
    assert_accepted(&[
        "label variable x \"abc",
        "label variable x `\"abc",
        "label define l 1 \"a\" 2 \"b",
        "label data \"abc",
        "note: a \"b",
        "notes x: \"abc",
        "display \"abc",
        "if 1 display \"abc",
        "version 16: display \"abc",
        "use \"data",
        "save \"more",
        "merge 1:1 _n using \"data",
        "local a abc\"d",
        "local a : word 1 of \"abc",
        "program define p\nargs a\nend\np \"abc",
        "if 0 {\nit is 5\" long (\n}",
        "if 0 local a \"abc",
        "if 0 {\nprogram define old\nlocal a \"abc\nend\n}",
        "if 1 { it is 5\" long\ndisplay 1\n}",
        "xi: display \"abc",
        "regress y x t\ntest \"x\" = \"t\nlincom \"x + t",
    ]);
    assert_rejected(&[
        ("local a \"abc", 198),
        ("global a `\"abc", 198),
        ("local a = \"abc", 198),
        ("gen s = \"abc", 198),
        ("count if \"a\" == \"a", 198),
        ("regress y x, title(\"abc", 198),
        ("list x \"a", 198),
        ("use data if \"a\" == \"a", 198),
        ("xi, prefix(_I): regress y i.d, vce(robust", 198),
        ("program define p\nsyntax [anything]\nend\np \"abc", 198),
        ("if 0 {\n}\nlocal a \"abc", 198),
    ]);
}

#[test]
fn prefixes_blocks_and_old_text_pass() {
    assert_accepted(&[
        "quietly",
        "capture noisily",
        // The do-file goes on behind an error that `capture` takes.
        "capture local a \"abc",
        "capture noisily summarize x, detail(",
        "capture {\nlocal a \"abc\n}",
        "mata:\nx = 1\nend // done",
        "mata {\nx = 1\n}",
        "mata:\n/*\nend\n*/ end",
        "capture mata:\nx = 1",
        "version 16: capture mata:\nx = 1",
        "mata {\n/* 5\" wide */\nx = 1\n}",
        "mata void f()\n{\n/* 5\" wide */\n}",
        "frame put x if \"a:b\" == \"a\", into(f2)",
        "program define p\n* no syntax here\nend\np \"abc",
        "capture input q\n1\nword\n2",
        "bysort d, rc0: summarize x, detail(",
        "capture program define p\ndisplay 1",
    ]);
    assert_rejected(&[("program define p\ndisplay 1", 198)]);
    let folder = tempdir().unwrap();
    // Stata stops with r(612), while `run` goes on.
    for source in [
        "mata:\nx = 1",
        "mata {\nx = 1",
        "mata {",
        "#delimit ;\nmata {\nx = 1;",
    ] {
        assert_eq!(validate(folder.path(), source).0, 198);
    }
    // Latin-1 text isn't UTF-8.
    fs::write(folder.path().join("old.do"), b"display \"caf\xe9\"\n").unwrap();
    let out = rustata(folder.path(), &["validate", "old.do"]);
    assert!(out.status.success());
}
