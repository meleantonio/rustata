//! Which variables `frget` brings from a linked frame, what it leaves out, and what it returns.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

const HEAD: &str = r#"clear all
set linesize 200
frame create u
frame u {
    quietly set obs 5
    generate id = _n + 1
    generate str2 sid = "s" + string(id)
    generate k2 = mod(_n, 2)
    generate y = _n * 10
    generate double yy = _n / 3
    generate _hidden = _n
    generate __two = _n
    generate str4 name = "n" + string(_n)
    generate own = -_n
    label variable y "the y"
    label define size 10 "ten" 20 "twenty"
    label values y size
}
quietly set obs 7
generate id = _n
generate key = _n
generate k2 = mod(_n - 1, 2)
generate own = _n
generate group = mod(_n, 3) + 1
generate str3 sid = "s" + string(_n)
program stale, rclass
    return scalar stale = 1
end
program tryget
    preserve
    unab before : _all
    stale
    capture frget `0'
    display `"`0': "' _rc " k=" r(k) " stale=" r(stale)
    display "  new <`r(newlist)'> old <`r(srclist)'> out <`r(excluded)'> there <`r(dups)'>"
    unab after : _all
    local new : list after - before
    foreach name of local new {
        local values
        forvalues row = 1/7 {
            local values "`values' `=`name'[`row']'"
        }
        display "  `name' `: type `name'' `: value label `name'':`values'"
    }
    restore
end
"#;

#[track_caller]
fn check(name: &str, link: &str, calls: &[&str]) {
    let calls: String = calls.iter().map(|c| format!("    tryget {c}\n")).collect();
    let show = format!("{HEAD}{link}\nprogram show\n{calls}end\n");
    let case = DiffCase::new(name, "run show.do\nshow\nclear all\n* @OBSERVE\n")
        .with_input_file("show.do", show.into_bytes())
        .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{name} failed: {e}"));
}

/// Match variables and names that start with `_` never come along, and nothing is half copied.
#[test]
fn frget_lists_and_what_they_leave_out_parity() {
    check(
        "frget_lists_and_what_they_leave_out",
        "drop own k2 sid\nquietly frlink m:1 id, frame(u)",
        &[
            "*, from(u)",
            "_all, from(u)",
            "*, from(u) prefix(u_)",
            "*, from(u) suffix(_u)",
            "*, from(u) prefix(\"u_\")",
            "*, from(u) exclude(y)",
            "*, from(u) exclude(y* _hidden)",
            "*, from(u) exclude(_all)",
            "y, from(u) exclude(y)",
            "y, from(u) exclude(nosuch)",
            "_hidden, from(u)",
            "y _h*, from(u)",
            "_hidden id y __two, from(u)",
            "id, from(u) prefix(u_)",
            "i*, from(u)",
            "name y, from(u)",
            "y y*, from(u)",
            "nam, from(u)",
            "y nosuch, from(u)",
            "y, from(u) prefix(1)",
            "y, from(u) prefix(\" \")",
            "y, from(u) suffix(\" \")",
            "y, from(u) prefix(\" u_ \")",
            "y, from(u) prefix(\"\")",
            "y, from(u) prefix(\"\"\"\")",
            "y, from(u) prefix(\"\"u_\"\")",
            "y, from(u) exclude(\" \")",
            "y, from(u) exclude(\" y \")",
            "id, from(u) prefix(1)",
            "nosuch, from(u) suffix(if)",
            "y, from(u) pre(u_) suf(_v) ex(z)",
            "y, from(u) prefix(a) prefix(b)",
            "y, from(u) PREFIX(a)",
            "y, from(u) prefix",
            "y, from(u u)",
            "y, from(u) bogusoption",
            "y, from(id)",
            "y, from(nosuch)",
            ", from(u)",
        ],
    );
}

/// A new name that exists stops the command, also when only a pattern stands for it.
#[test]
fn frget_names_that_exist_parity() {
    check(
        "frget_names_that_exist",
        "quietly frlink m:1 id, frame(u)",
        &[
            "*, from(u)",
            "o*, from(u)",
            "y own, from(u)",
            "y own, from(u) exclude(own)",
            "y own, from(u) suffix(2)",
            "y own, from(u) suffix(_2)",
            "a = y own = k2, from(u)",
            "a = y a = k2, from(u)",
            "own = y own = yy, from(u)",
            "a = y a = yy own = y, from(u)",
            "u = y, from(u)",
        ],
    );
}

/// `new = old` takes what its names say, also match variables and hidden names, but no lists.
#[test]
fn frget_new_names_parity() {
    check(
        "frget_new_names",
        "quietly frlink m:1 id, frame(u)",
        &[
            "a = y, from(u)",
            "a=y b= k2 c =yy, from(u)",
            "a = id b = _hidden, from(u)",
            "_a = own, from(u)",
            "a = nam, from(u)",
            "a = nosuch, from(u)",
            "a = y b = nosuch, from(u)",
            "a = yy*, from(u)",
            "a = y yy, from(u)",
            "yy a = y, from(u)",
            "a == y, from(u)",
            "1a = y, from(u)",
            "a = y, from(u) prefix(u_)",
            "a = y, from(u) exclude(y)",
        ],
    );
}

/// Links by other names, by several variables and by a string, with rows that have no match.
#[test]
fn frget_other_links_parity() {
    check(
        "frget_links_by_other_names",
        "quietly frlink m:1 group, frame(u id) generate(lnk)",
        &[
            "id, from(lnk)",
            "id, from(lnk) prefix(u_)",
            "a = id, from(lnk)",
            "group, from(lnk)",
            "* , from(lnk) prefix(u_)",
            "y, from(ln)",
        ],
    );
    check(
        "frget_links_by_two_variables",
        "quietly frlink 1:1 key own, frame(u id y) generate(lnk)\ndrop id",
        &["y id k2, from(lnk) prefix(u_)", "*, from(lnk) prefix(u_)"],
    );
    check(
        "frget_links_by_a_string",
        "quietly frlink 1:1 sid, frame(u) generate(lnk)",
        &[
            "sid y, from(lnk)",
            "id sid, from(lnk) suffix(_2)",
            "id, from(lnk)",
        ],
    );
}
