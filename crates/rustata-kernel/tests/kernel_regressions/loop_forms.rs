//! A loop whose blocks a macro opens does what it does with the blocks written out, and a
//! `sortpreserve` program that moves no row leaves what one leaves that writes to its own variable.

use rustata_kernel::StataSession;

use crate::import_delimited::{ALLOCATIONS, LIVE_BYTES};

fn session() -> (tempfile::TempDir, StataSession) {
    let dir = tempfile::tempdir().unwrap();
    let session = StataSession::new(dir.path());
    (dir, session)
}

/// What `code` displays, and its error if it ends in one.
fn shown(session: &mut StataSession, code: &str) -> String {
    let start = session.output().len();
    let error = session.run_script(code).err();
    let error = error.map_or(String::new(), |error| format!("{error:?}"));
    session.output()[start..].to_string() + &error
}

/// What `body` displays from a do-file, and from the first and the later calls of a program.
fn shown_everywhere(before: &str, body: &str) -> [String; 4] {
    let mut session = session().1;
    let code = format!("{before}\n{body}\n");
    let program = format!("program p\n{code}end\n");
    session.run_script(&program).unwrap();
    [&code, "p", "p", "p"].map(|code| {
        shown(
            &mut session,
            &format!("capture noisily {{\n{code}\n}}\ndisplay _rc"),
        )
    })
}

#[test]
fn a_block_that_a_macro_opens_is_the_block_written_out() {
    let work = "local n = `n' + `i'\nlocal t \"`t' `i'\"\nif `i' == 3 & \"`t'\" != \"\" {\n\
                display \"three `n'\"\n}\nelse if `i' > 4 {\ndisplay \"more `t'\"\n}\nelse {\n\
                display \"other\"\n}\nforvalues j = 1/2 {\nif `j' == `i' local n = `n' + 10\n}\n\
                if `i' == 6 continue\ndisplay \"last `n'\"";
    let mut compared = 0;
    for (before, header, written) in [
        ("local q quietly", "`q' {", "quietly {"),
        ("local q capture noisily", "`q' {", "capture noisily {"),
        ("local q", "`q' {", "{"),
        ("local v 14", "version `v': {", "version 14: {"),
        (
            "local v 14\nlocal q noisily",
            "version `v': `q' {",
            "version 14: noisily {",
        ),
        ("local c 1", "if `c' quietly {", "if 1 quietly {"),
        ("local c 0", "if `c' quietly {", "if 0 quietly {"),
        (
            "local c 1",
            "if `c' capture noisily {",
            "if 1 capture noisily {",
        ),
        ("local h if 1", "`h' {", "if 1 {"),
        ("local h foreach k in 1 2", "`h' {", "foreach k in 1 2 {"),
        ("local q nosuch", "`q' {", "nosuch {"),
        ("local c a b", "if `c' quietly {", "if a b quietly {"),
        ("local v x", "version `v': {", "version x: {"),
    ] {
        for change in ["", "error 7", "exit 3", "continue, break", "nosuch"] {
            let body = |header: &str| {
                format!(
                    "local n 0\nlocal t\nforvalues i = 1/20 {{\n{header}\n{work}\n\
                     if `i' == 5 {{\n{change}\n}}\n}}\ndisplay \"n is `n'\"\n}}\n\
                     display \"behind `n' `t'\""
                )
            };
            let (macros, plain) = (body(header), body(written));
            let macros = shown_everywhere(before, &macros);
            let plain = shown_everywhere(before, &plain);
            // Straight from a do-file `nosuch {` is no header when it is written out.
            let from = usize::from(written == "nosuch {");
            assert_eq!(macros[from..], plain[from..], "{header} {change}");
            compared += usize::from(macros[0].contains("last"));
        }
    }
    assert!(compared > 30, "{compared}");
}

/// The header changes while the loop runs: other prefixes, a condition, a loop, no block at all.
#[test]
fn a_header_is_read_again_when_its_macros_change() {
    let body = |header: &str, then: &str| {
        format!(
            "forvalues i = 1/9 {{\n{then}\n{header}\ndisplay \"in `i'\"\n}}\ndisplay \"behind `i'\"\n}}"
        )
    };
    let change = "local q : word `i' of \"noisily\" \"noisily\" \"noisily\" \"if 0\" \"if `i' == 5\" \
                  \"foreach k in 1 2\" \"\" \"capture noisily\" \"noisily\"";
    let said = shown_everywhere("", &body("`q' {", change));
    let expected = "in 1\nbehind 1\nin 2\nbehind 2\nin 3\nbehind 3\nbehind 4\nin 5\nbehind 5\n\
                    in 6\nin 6\nbehind 6\nin 7\nbehind 7\nin 8\nbehind 8\nin 9\nbehind 9\n0\n";
    for said in said {
        assert_eq!(said, expected);
    }
}

/// A macro can end the string literal around it, so that the brace of the line stands inside the next
/// one. What the line does then is the same on an early pass and on one that knows the line.
#[test]
fn a_skipped_condition_does_not_depend_on_how_often_its_line_ran() {
    let mut ended = 0;
    for condition in [
        "`\"a \"`x'\"' == \"\"",
        "`\"a \"$x\"' == \"\"",
        "`\"a \"`x'' b\"' == \"\"",
        "`\"a \"`x'`y'\"' == \"\"",
        "`\"`x'\"' == \"\"",
        "`\"`x' b\"' == \"\"",
        "\"`x'\" == \"\"",
        "\"a `x' b\" == \"\"",
        "`y' == 1 & `\"\"`x'\"' == \"\"",
    ] {
        for value in [
            "'", "'s", "", "a'", "\"", "\"' b", "a\"", "' {", "{", "(", "\\", "a\"'\"",
        ] {
            // Mata puts the characters together, so that no quote ends the line that does it.
            let bytes = value.bytes().map(|b| format!(" + char({b})"));
            let value: String = std::iter::once("\"\"".to_string()).chain(bytes).collect();
            let shown = |pass: u8| {
                let body = format!(
                    "local y 1\nlocal q quietly\nforvalues i = 1/14 {{\n`q' {{\n}}\nlocal x ok\n\
                     global x ok\nlocal at\nif `i' == {pass} {{\nmata: st_local(\"x\", {value})\n\
                     mata: st_global(\"x\", {value})\nlocal at @\n}}\ncapture noisily {{\nif 1 {{\n\
                     display \"`at' if\"\n}}\nelse if {condition} {{\ndisplay \"`at' else\"\n}}\n\
                     display \"`at' behind\"\n}}\ndisplay \"`at' \" _rc\n}}"
                );
                shown_everywhere("", &body).map(|said| {
                    let last = said.lines().last().map(str::to_string);
                    let marked = said.lines().filter(|line| line.contains('@'));
                    marked.map(str::to_string).chain(last).collect::<Vec<_>>()
                })
            };
            let (early, late) = (shown(1), shown(12));
            assert_eq!(early, late, "{condition} with {value}");
            ended += usize::from(early[0].iter().any(|line| line.contains("else")));
        }
    }
    assert!(ended > 3, "{ended}");
}

/// From its fourth call on a program remembers what its lines do. That is what a program does that is
/// called for the first time, whatever its arguments.
#[test]
fn a_program_that_is_called_often_does_what_it_did_at_first() {
    let bodies = [
        "if `1' > 3 {\nlocal t more\n}\nelse if \"`2'\" == \"\" {\nlocal t none\n}\nelse {\n\
         local t \"`2'\"\n}\ndisplay \"`t'\"",
        "if `1' == 2 local t two\nelse if `1' == 8 local t \"eight `2'\"\nelse local t = `1' + 1\n\
         display \"`t'\"",
        "local q `2'\n`q' {\nlocal n = `1' * 2\ndisplay `n'\n}\ndisplay \"behind `n'\"",
        "local q quietly\nforeach v in `2' {\n`q' {\nlocal t \"`t'`v'\"\n}\nif \"`v'\" == \"c\" continue\n\
         display \"`v' `t'\"\n}\nlocal n = 0\nwhile `n' < `1' {\nlocal ++n\n`q' {\nlocal s = 1`s'\n}\n}\n\
         display \"`s'\"",
        "if `1' == 6 {\ndisplay \"leaves\"\nexit 4\n}\nlocal t \"`0'\"\ndisplay `\"`t'\"'",
        "if `1' == 5 error 9\nif `1' > 7 exit\nlocal t = 7\ndisplay `t'",
        "local d = `1' - 1\nif `1' > 0 & `1' < 6 {\ncapture noisily $me `d'\n}\nlocal d = `d' + 10\n\
         display `d' \" `1' `2'\"",
        "if `1' == 4 continue\ndisplay `1'",
        "}\ndisplay 1",
        "if `1' > 0 {\ndisplay 1",
        "version 7\nif `1' > 4 { local t 5 }\nelse { local t 6 }\ndisplay \"`t'\"",
        "return scalar z = `1'\nlocal t = r(z)\ndisplay \"`t'\" _rc\nquietly display 5\nassert `1' < 7",
        "local t : display %5.1f `1' \"`2'\"\ndisplay \"`t'\"\ngettoken a 0 : 0\ndisplay \"`a'|`0'\"",
    ];
    let arguments = [
        "1 a",
        "2 \"a b c\"",
        "3 quietly",
        "4 noisily",
        "5",
        "6 \"c d\"",
        "7 {",
        "8 }",
        "0 a",
        "2",
        "x y",
        "4 \"\"",
        "",
        "3 \"if 0\"",
        "5 a",
        "1 \"it's\"",
    ];
    for body in bodies {
        let calls = |name: &dyn Fn(usize) -> String| {
            let mut session = session().1;
            let mut said = Vec::new();
            for (i, argument) in arguments.iter().enumerate() {
                let name = name(i);
                let define = format!("program {name}, rclass\n{body}\nend\n");
                let define = session.program(&name).is_none().then_some(define);
                let call = format!("{name} {argument}");
                let code = format!("global me {name}\ncapture noisily {call}\ndisplay _rc\n");
                said.push(shown(&mut session, &(define.unwrap_or_default() + &code)));
            }
            // The message of an error may name the program.
            ('a'..='z').fold(said.join("\n--\n"), |said, letter| {
                said.replace(&format!("zq{letter}"), "zq")
            })
        };
        let often = calls(&|_| "zqz".to_string());
        let once = calls(&|i| format!("zq{}", ('a'..='y').nth(i).unwrap()));
        assert_eq!(often, once, "{body}");
    }
}

/// Lines that compare a macro with a text, each in a loop that a macro makes run line by line and in
/// one that it does not.
#[test]
fn a_program_keeps_no_long_text_for_its_next_call() {
    let size = 1_000_000;
    for (before, line) in [
        ("", "if `\"`big'\"' == \"z\" {\n}"),
        (
            "",
            "if \"`big'\" == \"z\" {\n}\nelse if \"`big'\" == \"y\" {\n}",
        ),
        ("", "if `\"`big'\"' == \"z\" local y 1"),
        ("", "local y = `\"`big'\"' == \"z\""),
        ("", "local y = \"`big'\" == \"z\""),
        ("", "scalar y = \"a `big'\" == \"z\""),
        ("local h if \"`big'\" == \"z\"", "`h' {\n}"),
        (
            "",
            "local k 0\nwhile \"`big'\" != \"z\" & `k' < 9 {\nlocal ++k\n}",
        ),
        (
            "",
            "local k 0\nwhile \"`big'\" != \"z\" {\nlocal ++k\n`q' {\n}\nif `k' == 9 continue, break\n}",
        ),
    ] {
        for unsure in ["", "`q' {\n}\n"] {
            let mut session = session().1;
            let program = format!(
                "program p\nmata: st_local(\"big\", $size * \"x\")\nlocal q quietly\n{before}\n\
                 forvalues i = 1/9 {{\n{unsure}{line}\n}}\nend\n"
            );
            session.run_script(&program).unwrap();
            let mut held = [10, 10, size].map(|size| {
                let code = format!("global size {size}\np\n");
                session.run_script(&code).unwrap();
                LIVE_BYTES.get()
            });
            held.reverse();
            let kept = held[0] - held[1];
            assert!(kept < size / 10, "{kept} bytes: {before} {unsure}{line}");
        }
    }
}

/// The first call of a program knows the lines of its long loops as the later calls do.
#[test]
fn a_long_loop_in_the_first_call_of_a_program_is_read_once() {
    // A loop that ends by its condition would take the first `}` as its own: Stata skips by raw text.
    let work = "`q' {\nlocal s = `s' + `k'\n}\nif `s' > 1e9 {\nlocal s 0\n}\n\
                if `k' == `last' continue, break";
    for (open, then) in [
        ("local last 3000\nforvalues k = 1/3000 {", ""),
        ("local last 3000\nlocal k 0\nwhile 1 {\nlocal ++k", ""),
        (
            "local last 3000\nlocal k 0\ncapture noisily while `k' < 3001 {\nlocal ++k",
            "",
        ),
        (
            "local last 1000\nforvalues i = 1/3 {",
            "local k 0\nwhile `k' < 1001 {\nlocal ++k",
        ),
    ] {
        let close = if then.is_empty() { "}" } else { "}\n}" };
        let mut session = session().1;
        let program = format!(
            "program p\nlocal q quietly\nlocal s 0\n{open}\n{then}\n{work}\n{close}\n\
             display `s'\nend\n"
        );
        session.run_script(&program).unwrap();
        let [first, _, later] = [(); 3].map(|()| {
            let before = ALLOCATIONS.get();
            let said = shown(&mut session, "p");
            (said, ALLOCATIONS.get() - before)
        });
        assert_eq!(first.0, later.0, "{open}");
        assert!(first.0.trim().parse::<f64>().is_ok(), "{open}: {first:?}");
        assert!(
            first.1 < later.1 * 3 / 2,
            "{open} {then}: {first:?} {later:?}"
        );
    }
}

/// Each step runs in two programs. The second one also writes to the variable that holds the
/// positions, without a change, after which every row is looked at.
#[test]
fn a_program_that_moves_no_row_leaves_the_same_data() {
    let data = "clear\nset obs 12\ngenerate id = _n\ngenerate g = mod(_n, 3)\n\
                generate h = mod(7 * _n, 5)\n";
    let touch = "replace `_sortindex' = `_sortindex'\n";
    let mut kept = 0;
    for step in [
        "",
        "local a 1",
        "sort h id",
        "sort h id\nsort g id",
        "gsort -id",
        "replace g = 5 in 1",
        "replace g = 0 in 1",
        "replace h = -h",
        "drop in 2",
        "drop if h == 1",
        "expand 2 in 3",
        "set obs 14",
        "generate z = id",
        "drop g",
        "rename g gg",
        "drop `_sortindex'",
        "preserve\nsort h id\nrestore",
        "preserve\ndrop in 1/5",
        "capture inner",
        "sort h id\ninner",
        "inner\nreplace g = 9 in 4",
    ] {
        for order in ["", "sort g id", "sort h g id", "sort id", "gsort -g id"] {
            for call in ["", "by g: ", "bysort g (id): ", "by h g: "] {
                let run = |touch: &str| {
                    let mut session = session().1;
                    let code = format!(
                        "program inner, sortpreserve\nsort id\nend\n\
                         program p, byable(recall) sortpreserve\n{step}\n{touch}end\n\
                         {data}{order}\ncapture {call}p\n"
                    );
                    session.run_script(&code).unwrap();
                    let look = "display _rc \" \" _N \" \" c(k)\nlocal d : sortedby\n\
                                display \"[`d']\"\nlist, clean noobs\n";
                    shown(&mut session, look)
                };
                let said = run("");
                // Without its variable the program ends at the line that writes to it.
                if step.starts_with("drop `_sort") {
                    continue;
                }
                assert_eq!(said, run(touch), "{order}, {call}p: {step}");
                kept += usize::from(said.starts_with("0 "));
            }
        }
    }
    assert!(kept > 150, "{kept}");
}

/// Black-box Stata 19.5: the type of `_sortindex` and `c(sortseed)` after a `sortpreserve` program that
/// sorts its 12 rows. From a `long` or a `double` the rows go back without another sort.
#[test]
fn rows_go_back_without_a_sort_from_long_and_double() {
    for (step, kind, seed) in [
        ("", "long", "1057375109"),
        ("compress", "byte", "799087941"),
        ("compress x u g", "long", "1057375109"),
        ("recast int `_sortindex'", "int", "799087941"),
        ("recast float `_sortindex'", "float", "799087941"),
        ("recast double `_sortindex'", "double", "1057375109"),
        ("compress\nrecast long `_sortindex'", "long", "1057375109"),
    ] {
        let mut session = session().1;
        let code = format!(
            "program p, sortpreserve\nsort u\n{step}\nglobal kind : type `_sortindex'\nend\n\
             clear\nset sortseed 5\nset obs 12\ngenerate g = 1 + mod(_n * _n, 2)\n\
             generate x = _n\ngenerate u = mod(_n * 3, 11)\nsort g u\np\n\
             global seed = substr(\"`c(sortseed)'\", 1, strpos(\"`c(sortseed)'\", \"X\") - 1)\n"
        );
        session.run_script(&code).unwrap();
        let of = |name| session.global_macro(name).unwrap_or_default().to_string();
        assert_eq!(
            [of("kind"), of("seed")],
            [kind.to_string(), seed.to_string()],
            "{step}"
        );
        let look = "display u[1] \" \" u[2] \" \" u[3] \" \" u[12]\n";
        assert_eq!(shown(&mut session, look).trim(), "1 2 3 10", "{step}");
    }
}
