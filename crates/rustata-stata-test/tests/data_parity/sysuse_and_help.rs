//! `sysuse dir`, the folders `sysuse` looks in, and what `help` returns.
//!
//! Stata lists its own datasets too, so the lists are cut down to the files made here.

use super::data_glue_fn_parity::{data_case, run};

/// Datasets in several folders of the ado path: one observation in most, two in `extra/swin`.
/// `own_files` leaves the names of `r(files)` that were made here, in their order.
const SETUP: &str = r#"clear
foreach folder in adoplus adoplus/b adoplus/z adoplus/_ adoplus/1 adoplus/bb extra extra/s c folder.dta {
    capture mkdir "`folder'"
}
set obs 1
generate x = _n
foreach file in adoplus/b/zbfirst adoplus/z/bwrong adoplus/z/zfirst adoplus/_/_und adoplus/1/1plus adoplus/bb/zzdeep adoplus/ZZboth extra/s/slet extra/s/swin c/clet zzdup extra/zzdup Zmango zmy_data "zz with space" {
    quietly save "`file'", replace
}
quietly set obs 2
quietly save extra/swin, replace
adopath + adoplus
program own_files
    args name
    local files `"`r(files)'"'
    local made `" "1plus.dta" "Zmango.dta" "ZZboth.dta" "_und.dta" "bwrong.dta" "clet.dta" "folder.dta" "slet.dta" "swin.dta" "zbfirst.dta" "zfirst.dta" "zmy_data.dta" "zz with space.dta" "zzdeep.dta" "zzdup.dta" "'
    local own : list files & made
    c_local `name' `"`own'"'
end
"#;

#[test]
fn sysuse_dir_lists_the_datasets_on_the_ado_path() {
    let mut script = SETUP.to_string()
        + r#"
quietly sysuse dir
scalar plain_macros = "`: r(macros)'"
scalar plain_quotes = strpos(`"`r(files)'"', `" "zbfirst.dta" "') > 0
scalar plain_starts = substr(`"`r(files)'"', 1, 2) == `" ""'
own_files plain
scalar plain = `"`plain'"'
quietly sysuse dir, all
scalar every_quotes = strpos(`"`r(files)'"', `" zmy_data.dta "zz with space.dta" "') > 0
scalar every_starts = substr(`"`r(files)'"', 1, 1) != " "
own_files every
scalar every = `"`every'"'
adopath + extra
quietly sysuse dir
own_files more
scalar more = `"`more'"'
scalar same_n = _N
scalar same_changed = c(changed)
"#;
    // Mistakes, and which of them empty `r()`.
    let mistakes = "dir, clear|dir, ALL|dir, all clear|dir zz|DIR|d|\"dir\"|nosuch|nosuch, bogus|";
    for (at, line) in mistakes.split('|').enumerate() {
        script += &format!(
            "quietly summarize x\ncapture sysuse {line}\nscalar rc{at} = _rc\n\
             scalar left{at} = \"`: word count `: r(scalars)''\"\n"
        );
    }
    run(&data_case("sysuse_dir_lists_datasets", 30, &script));
}

#[test]
fn sysuse_looks_in_folders_of_one_letter() {
    let mut script = SETUP.to_string() + "adopath + extra\n";
    let files = "zbfirst zfirst bwrong _und 1plus zzdeep zzboth ZZboth slet swin clet zzdup";
    for (at, file) in files.split(' ').enumerate() {
        script += &format!(
            "capture sysuse {file}, clear\n\
             scalar rc{at} = _rc\n\
             scalar fn{at} = `\"`r(fn)'\"'\n\
             scalar cf{at} = `\"`c(filename)'\"'\n\
             scalar n{at} = _N\n"
        );
    }
    run(&data_case("sysuse_folders_of_one_letter", 48, &script));
}

#[test]
fn help_returns_zero_and_keeps_the_results() {
    let mut script = String::from(
        r#"clear
set obs 3
generate y = _n
file open fh using "zzown.sthlp", write text replace
file write fh "{smcl}" _n "{title:Title}" _n
file close fh
quietly summarize y
"#,
    );
    let lines = "help|h|he|hel|help regress|h reg|help zzown|help nosuchtopic|\
        help regress postestimation|help zzown, nosuchoption|chelp regress|whelp zzown|man|ch|che|\
        helpb regress|Help regress";
    for (at, line) in lines.split('|').enumerate() {
        script += &format!("capture {line}\nscalar rc{at} = _rc\n");
    }
    script += "scalar mean_kept = r(mean)\n";
    run(&data_case("help_return_codes", 18, &script));
}

/// What follows `sysuse`, the results it leaves, and `webuse` as far as no server is asked.
#[test]
fn sysuse_and_webuse_take_one_name() {
    let mut script = String::from("clear\nset obs 3\ngenerate x = _n\nquietly save zzown\n");
    let lines = "sysuse zzown nosuch, clear|sysuse zzown using x, clear|sysuse zzown if x > 1, clear|\
        sysuse zzown in 1, clear|sysuse zzown [fw=x], clear|sysuse zzown = 3, clear|\
        sysuse \"zzown nosuch\", clear|sysuse \"\", clear|sysuse zzown|sysuse zzown, nolabel|\
        sysuse zzown, clear|sysuse zzown, replace|sysuse zzown, clear replace|sysuse zzown=1, clear|webuse set www.example.invalid/a//|webuse query|\
        webuse set \"http://127.0.0.1:1/b c/\"|webuse set a b|webuse set a, clear|webuse query x|\
        webuse query|webuse query, clear|webuse|webuse \"\"|webuse a b|webuse a if x > 1|\
        webuse x using a|webuse a, replace|webuse a|webus a|\
        save \"http://127.0.0.1:1/new\", replace";
    for (at, line) in lines.split('|').enumerate() {
        script += &format!(
            "quietly replace x = x + 1\nquietly summarize x\ncapture {line}\nscalar rc{at} = _rc\n\
             scalar left{at} = \"`: word count `: r(scalars)'' `: r(macros)' `r(fn)' `r(prefix)'\"\n\
             scalar data{at} = \"`=_N' `=x[1]' `c(filename)' `c(changed)'\"\n"
        );
    }
    run(&data_case("sysuse_and_webuse_one_name", 93, &script));
}
