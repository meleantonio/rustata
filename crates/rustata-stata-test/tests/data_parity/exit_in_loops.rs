//! `exit` in a `foreach` or `forvalues`: below version 17 it goes on with the next pass, like
//! `continue`, and leaves only from the last one. From version 17 on it always leaves.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn check(id: &str, script: &str) {
    // The loop behind `do exits.do`.
    let file = "forvalues i = 1/3 {
quietly replace passes = passes + 1 in $row
if 1 exit
quietly replace passes = 100 in $row
}
quietly replace behind = 1 in $row
";
    let case = DiffCase::new(id, script)
        .with_input_file("exits.do", file.into())
        .compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
}

/// Loops, where `mk text` notes that it ran. The lines `mk after` behind each show whether the loop
/// left its program.
const LOOPS: &str = r#"
every pass | forvalues i = 1/3 {; mk `i'; exit; mk never; }
down | forvalues i = 5(-2)0 {; mk `i'; exit 0; }
one pass | forvalues i = 4/4 {; mk `i'; exit; }
no pass | forvalues i = 1/0 {; exit; }
in | foreach i in a "b c" d {; mk `i'; exit, clear; }
varlist | foreach i of varlist a1-a3 {; mk `i'; exit; }
newlist | foreach i of newlist n1-n3 {; mk `i'; exit; }
numlist | foreach i of numlist 1/2 7 {; mk `i'; exit; }
global | global list "a b"; foreach i of global list {; mk `i'; exit; }
list that grows in its last pass | local list "a b"; foreach i of local list {; mk `i'; if "`i'" == "b" {; local list "a b c"; exit; }; }
second pass | forvalues i = 1/3 {; mk `i'; if `i' == 2 exit; mk rest; }
last pass | forvalues i = 1/3 {; mk `i'; if `i' == 3 exit; mk rest; }
else | forvalues i = 1/3 {; if `i' == 2 {; mk two; }; else {; exit; }; mk rest; }
capture | forvalues i = 1/3 {; mk `i'; capture exit; mk rest; }
blocks | forvalues i = 1/3 {; capture {; quietly {; mk `i'; exit; }; }; mk rest; }
text behind a brace | forvalues i = 1/3 {; if 1 {; mk `i'; exit; } text; mk rest; }
error | capture forvalues i = 1/3 {; mk `i'; exit 5; }; mk rc`=_rc'
captured loop | capture {; forvalues i = 1/2 {; mk `i'; exit; }; mk inside; }
loop in if | if 1 {; forvalues i = 1/2 {; mk `i'; exit; }; mk inside; }
break | forvalues i = 1/4 {; mk `i'; if `i' == 3 continue, break; exit; }
continue at last | forvalues i = 1/3 {; mk `i'; if `i' == 3 continue; exit; }
while | local k 0; while `k' < 3 {; local ++k; mk `k'; exit; }
while inside | forvalues i = 1/3 {; local k 0; while `k' < 3 {; local ++k; mk `i'`k'; if `k' == 2 exit; }; mk inside; }
inside while | local k 0; while `k' < 3 {; local ++k; forvalues i = 1/2 {; mk `k'`i'; exit; }; mk inside; }
nested, first pass | forvalues i = 1/2 {; foreach j in a b {; mk `i'`j'; if "`j'" == "a" exit; }; mk inside; }
nested, last pass | forvalues i = 1/2 {; foreach j in a b {; mk `i'`j'; if "`j'" == "b" exit; }; mk inside; }
newer version inside | forvalues i = 1/3 {; mk `i'; version 19; exit; }
older version inside | forvalues i = 1/3 {; mk `i'; version 12; exit; }
program that exits | forvalues i = 1/2 {; leaves; mk `i'; }
* Enough passes for whatever is kept of lines that ran before.
many passes, exits late | local s 0; forvalues i = 1/90 {; local s = `s' + `i'; quietly replace a1 = a1 + `i' in 2; if `i' == 60 | `i' > 80 exit; local s = `s' + 1000; quietly replace a2 = a2 + a1 in 2; global sums "`s' `=a1[2]' `=a2[2]'"; }
many passes, exits often | local s 0; foreach i of numlist 1/90 {; local s = `s' + `i'; if mod(`i', 3) {; if mod(`i', 2) exit; local s = `s' + 1000; }; scalar total = `s'; global sums "`=total'"; }
many passes, nested | local s 0; forvalues i = 1/40 {; forvalues j = 1/3 {; local s = `s' + `j'; global sums "`s'"; if `j' == 2 + mod(`i', 2) exit; local s = `s' + 100; }; local s = `s' + 10000; }
"#;

/// A row holds what each version makes of a loop, run by a program and straight from a do-file.
#[test]
fn exit_in_loops_follows_the_version() {
    let loops = LOOPS.lines().filter_map(|line| line.split_once(" | "));
    let loops: Vec<_> = loops
        .map(|(name, text)| (name, text.replace("; ", "\n")))
        .collect();
    let rows = loops.len();
    let mut script = format!(
        "program define leaves\nexit\nend\nclear\nset obs {rows}\ngenerate str32 loop = \"\"\n\
         forvalues i = 1/3 {{\ngenerate double a`i' = `i'\n}}\n",
    );
    let versions = ["7", "9", "16.1", "17", "19"];
    script.push_str("generate str244 program = \"\"\ngenerate str244 dofile = \"\"\n");
    for (row, (name, text)) in loops.iter().enumerate() {
        let row = row + 1;
        script.push_str(&format!("quietly replace loop = \"{name}\" in {row}\n"));
        let lines = format!("{text}\nmk after");
        let lines = lines.lines().map(|line| match line.strip_prefix("mk ") {
            Some(note) => format!("global trail \"$trail {note}\"\n"),
            None => format!("{line}\n"),
        });
        let lines = lines.collect::<String>();
        for (column, version) in versions.iter().enumerate() {
            // Below version 8 Stata wants braces behind `if`: r(100).
            let one_line = |line: &str| line.starts_with("if ") && !line.ends_with('{');
            if *version == "7" && text.lines().any(one_line) {
                continue;
            }
            let start =
                "global trail\nglobal sums\nquietly replace a1 = 1\nquietly replace a2 = 2\n";
            let store = |place: &str| {
                format!(
                    "version 19\nquietly replace {place} = {place} + \"{version}:$trail $sums, \" in {row}\n"
                )
            };
            script.push_str(&format!(
                "program define p{row}_{column}\nversion {version}\n{lines}end\n{start}p{row}_{column}\n{}\
                 {start}version {version}\n{lines}{}",
                store("program"),
                store("dofile"),
            ));
        }
    }
    script.push_str("drop a1 a2 a3\n* @OBSERVE\n");
    check("exit_in_loops_follows_the_version", &script);
}

/// The version of the caller counts for the prefix `version #:`, a program without a version of its
/// own, and a file.
#[test]
fn exit_in_loops_of_other_callers() {
    check(
        "exit_in_loops_of_other_callers",
        r#"
program define no_version
    forvalues i = 1/3 {
        quietly replace passes = passes + 1 in $row
        exit
    }
    quietly replace behind = 1 in $row
end
program define own_version
    version 17
    no_version
end
clear
set obs 10
generate str12 how = ""
generate passes = 0
generate behind = 0
global row 0
foreach v in 12 17 {
    foreach how in no_version own_version "do exits.do" "run exits.do" "include exits.do" {
        global row = $row + 1
        quietly replace how = "`how'" in $row
        version `v': `how'
    }
}
* @OBSERVE
"#,
    );
}

/// Programs that are called often, which then keep what is known of their lines: with a version of
/// their own, and under the version of a caller that changes from call to call.
#[test]
fn exit_in_loops_of_repeated_programs() {
    check(
        "exit_in_loops_of_repeated_programs",
        r#"
program define own_version
    version 16
    forvalues i = 1/3 {
        global found = $found + `i'
        if `i' == `1' exit
        global found = $found + 100
    }
    global found = $found + 1000
end
program define no_version
    $open 1 {
        foreach i in 1 2 3 {
            global found = $found + `i'
            if date("3/2/1999", "mdy") < . & `i' == `1' exit
            global found = $found + 100
        }
    }
    global found = $found + 1000 * (date("3/2/1999", "mdy") < .)
end
clear
set obs 1
generate str200 own = ""
generate str200 none = ""
global open "if"
forvalues call = 1/22 {
    local v : word `=1 + mod(`call', 4)' of 16 9 12 19
    global found 0
    version 16: own_version `=mod(`call', 5)'
    quietly replace own = own + " $found"
    global found 0
    version `v': no_version `=mod(`call', 5)'
    quietly replace none = none + " $found"
}
* @OBSERVE
"#,
    );
}
