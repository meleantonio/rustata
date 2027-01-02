//! `date()` and `daily()` below version 10, where Stata still has the rule of old do-files: masks
//! in lowercase work, texts without separators and masks without all three parts do not.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn check(id: &str, script: &str) {
    let case = DiffCase::new(id, script).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
}

/// Texts to be read with the masks `mdy`, `DMY`, `ymd` and `md19Y`, each without a top year, with one
/// and with a missing one.
const TEXTS: &[&str] = &[
    // Separators, blanks, and none.
    "3/2/1999",
    "3.2.1999",
    "3,2,1999",
    "3'2'1999",
    "3 2 1999",
    " 3 / 2 -, 1999  ",
    "3_2_1999",
    "03021999",
    "19990302",
    "/3/2/1999",
    // Parts that are missing or too many.
    "3/1999",
    "3/2/1999 10:15",
    "x",
    "",
    // Months by name.
    "5jan1999",
    "5 JANUARY 1999",
    "January 5, 1999",
    "sept.5.1999",
    "1999jan5",
    "ja 5 1999",
    "januaryx 5 1999",
    "3x/2/1999",
    // Years of other lengths, and zeros in front.
    "3/2/99",
    "3/2/9",
    "3/2/199",
    "3/2/0099",
    "3/2/01999",
    "99-3-2",
    "5jan99",
    "3/2/10000",
    // Days that do not exist, and a leap day.
    "2/30/1999",
    "13/2/1999",
    "29feb1900",
    "29feb2000",
    "2/29/00",
];

#[test]
fn old_date_reads_texts() {
    let mut script = String::from("clear\ninput str20 s\n");
    for text in TEXTS {
        script.push_str(&format!("\"{text}\"\n"));
    }
    script.push_str(
        "end
foreach v in 9 10 {
    generate str244 under`v' = \"\"
    foreach mask in mdy DMY ymd md19Y {
        version `v': generate double plain = date(s, \"`mask'\")
        version `v': generate double top = daily(s, \"`mask'\", 1999.9)
        version `v': generate double none = date(s, \"`mask'\", .a)
        quietly replace under`v' = under`v' + string(plain) + \" \" + string(top) + \" \" + string(none) + \", \"
        drop plain top none
    }
}
* Masks and top years, each with one text of two digits for the year.
generate str12 mask = \"\"
generate double masked = .
generate double limit = .
generate double limited = .
local row = 0
foreach mask in mdy MdY m19dy md1y md01y md09y md10y md019y md00y md1999y my y mdyy mdy# m/d/y {
    local ++row
    quietly replace mask = \"`mask'\" in `row'
    version 8: quietly replace masked = date(\"3/2/99\", \"`mask'\") in `row'
}
foreach mask in \" mdy \" \"m d y\" \"md 19y\" \"\" {
    local ++row
    quietly replace mask = \"`mask'\" in `row'
    version 9.2: quietly replace masked = date(\"3/2/1999\", \"`mask'\") in `row'
}
local row = 0
foreach top in 999.9 1000 1099 1998 1999 9999.9 10000 -5 0 {
    local ++row
    quietly replace limit = `top' in `row'
    version 9: quietly replace limited = date(\"3/2/99\", \"mdy\", `top') in `row'
}
* @OBSERVE
",
    );
    check("old_date_reads_texts", &script);
}

/// The places where a date can be read, each under versions on both sides of the limit. A row of
/// the data holds the results of one version.
#[test]
fn old_date_follows_the_version() {
    check(
        "old_date_follows_the_version",
        r#"
program define caller_rule, rclass
    return scalar lower = date("3/2/1999", "mdy")
    return scalar solid = date("19990302", "YMD")
end
program define old_rule, rclass
    version 9
    return scalar lower = date("3/2/1999", "mdy")
end
program define new_rule, rclass
    version 16.1
    return scalar lower = date("3/2/1999", "mdy")
end
program define new_fit, eclass
    version 16.1
    syntax varlist [if]
    regress `varlist' `if'
end
program define caller_mata
    mata: st_numscalar("found", date("3/2/1999", "mdy"))
end
program define keep_result
    args name value
    quietly replace result = result + "`name'=" + string(`value') + " " in $row
end

version 9
mata: real scalar old_compiled() return(date("3/2/1999", "mdy"))
version 19
mata: real scalar new_compiled() return(date("3/2/1999", "mdy"))

set obs 8
generate double y = mod(_n * 5, 8)
generate double x = mod(_n * 3, 7)
generate str8 solid = "19990302"
generate byte half = _n > 4
generate str8 s = "3/2/1999"
generate str3 m = "mdy"
generate double version = .
generate double column = .
generate str1500 result = ""
global row = 0
foreach v in 6 9 9.9 10 16.1 17 19 9 {
    global row = $row + 1
    quietly replace version = `v' in $row

    * One value.
    version `v': scalar found = date("3/2/1999", "mdy")
    keep_result one_value found
    version `v': scalar found = daily("19990302", "YMD")
    keep_result solid_text found
    version `v': scalar found = date("3/1999", "MY")
    keep_result two_parts found
    version `v': scalar found = cond(1, date("5jan99", "dm19y"), 0) + 1
    keep_result nested found
    version `v': local found = date("3/2/1999", "mdy")
    keep_result macro `found'
    version `v': matrix found = (1, date("3/2/1999", "mdy"))
    keep_result matrix found[1,2]
    version `v'
    if date("3/2/1999", "mdy") == 14305 {
        scalar found = 1
    }
    else {
        scalar found = 0
    }
    version 19
    keep_result in_if found

    * Whole columns, and rows chosen by a date.
    version `v': quietly generate double fresh = date(s, m)
    keep_result generated fresh[8]
    quietly replace fresh = -1
    version `v': quietly replace fresh = date(s, "mdy", 2020) if _n > 4
    keep_result replaced fresh[8]
    keep_result not_replaced fresh[4]
    drop fresh
    version `v': quietly count if date(s, m) == 14305
    keep_result counted r(N)
    version `v': quietly summarize version if date(s, m) == 14305 & _n < 4
    keep_result summarized r(N)
    version `v': capture assert date(s, m) < .
    keep_result asserted _rc
    * The functions of egen have the version of egen.
    version `v': egen double fresh = max(date(s, m))
    keep_result egen_value fresh[8]
    drop fresh
    version `v': egen double fresh = count(_n) if date(s, "mdy") == 14305
    keep_result egen_if fresh[8]
    drop fresh
    version `v': egen double fresh = max(date(s, "MDY"))
    keep_result egen_upper fresh[8]
    drop fresh

    * So have some other commands: with the new rule no row is left for the first, all for the second.
    foreach command in "areg y x, absorb(half)" "qreg y x" "ivregress 2sls y (x = half)" "regress y x" {
        gettoken call options : command, parse(",")
        version `v': capture `call' if date(s, "mdy") < . `options'
        local lower = _rc
        version `v': capture `call' if date(solid, "YMD") < . `options'
        keep_result `=word("`command'", 1)' `lower'
        keep_result solid _rc
    }
    * `bootstrap` draws from the rows of the command behind it. If they are all rows of the data,
    * Stata reads their dates again by the old rule, under any version, and can stop.
    foreach command in "areg y x, absorb(half)" "regress y x," "new_fit y x," {
        gettoken call options : command, parse(",")
        foreach dates in `"date(s, "mdy")"' `"date(solid, "YMD")"' `"date(s, "MDY")"' {
            version `v': capture bootstrap, reps(4) seed(1) nodots: `call' if `dates' < . & _n > 1 `options'
            local found = _rc
            if !_rc {
                local found = _b[x] + _se[x]
            }
            keep_result bootstrap `found'
        }
    }
    version `v': quietly levelsof x if date(s, "mdy") < ., local(found)
    keep_result levelsof `: word count `found''

    * Programs.
    version `v': caller_rule
    keep_result program_lower r(lower)
    version `v': caller_rule
    keep_result program_solid r(solid)
    version `v': old_rule
    keep_result own_old r(lower)
    version `v': new_rule
    keep_result own_new r(lower)

    * Mata reads the version when it compiles.
    version `v': mata: st_numscalar("found", date("3/2/1999", "mdy"))
    keep_result mata_one found
    version `v': mata: st_numscalar("found", date(("19990302" \ "x"), "YMD", 2020)[1])
    keep_result mata_solid found
    version `v': caller_mata
    keep_result mata_program found
    version `v': mata: st_numscalar("found", old_compiled())
    keep_result mata_old found
    version `v': mata: st_numscalar("found", new_compiled())
    keep_result mata_new found

    * Functions that have no old rule.
    version `v': scalar found = clock("3/2/1999", "mdy")
    keep_result clock_lower found
    version `v': scalar found = clock("19990302", "YMD")
    keep_result clock_solid found
    version `v': scalar found = monthly("199903", "YM")
    keep_result monthly_solid found
    version `v': scalar found = td(2mar1999)
    keep_result literal found
}

* One line under a version that changes from pass to pass.
foreach v in 9 19 9 19 {
    version `v'
    quietly replace column = date(s, m) if version == `v'
}
version 9
scalar found = date("3/2/1999", "mdy")
version 10
scalar later = date("3/2/1999", "mdy")
version 19
keep_result block_old found
keep_result block_new later
* @OBSERVE
"#,
    );
}

/// What sets up a command, the command itself, and what it found. In the command, `WHEN` holds in
/// 40 of 120 rows and `VALUE` is a date, each only if the rule fits the text.
const COMMANDS: &str = r#"
 | xtologit c x if WHEN | e(N)
 | teffects nnmatch (y x) (b) if WHEN | e(N)
meta set y se | meta summarize if WHEN | r(N)
 | esize twosample y if WHEN, by(b) | 1
 | pwmean y if WHEN, over(b) | 1
 | sktest y if WHEN | r(p_skew) < .
 | misstable patterns y holes if WHEN | r(N_complete)
 | xtunitroot ips y if WHEN | r(N)
 | putmata found = y if WHEN, replace | r(N)
 | summarize y if WHEN | r(N)
* These commands have the rule for some of what they do.
mi set mlong; mi register imputed holes | mi impute regress holes x if WHEN, add(1) rseed(1) | r(M)
mi set mlong | mi passive: generate double new = VALUE | new[1]
mi set mlong | mi xeq: scalar found = VALUE | found
frame create f double v | frame post f (VALUE) | frame
 | frame put y if WHEN, into(f) | put
frame create post | frame post: scalar found = VALUE | found
putexcel set found.xlsx, replace | putexcel A1 = (1 + (VALUE < .)) | excel
* The functions of egen.
 | egen new = rowtotal(y x) if WHEN | new
 | egen new = rmax(y x) if WHEN | new
 | egen new = rowmedian(y x) if WHEN | new
 | egen new = anyvalue(b) if WHEN, values(0 1) | new
 | egen new = cut(y) if WHEN, group(3) | new
 | egen new = seq() if WHEN | new
 | egen new = concat(b g) if WHEN | new
 | egen new = mode(b) if WHEN | new
 | egen new = rank(y) if WHEN | new
 | by g: egen new = mean(y) if WHEN | new
* `predict` goes by the command before it, sometimes by its options, too.
areg y x, absorb(g) | predict new if WHEN | new
logit b x | predict new if WHEN, xb | new
ivregress 2sls y (x = z) | predict new if WHEN | new
ivregress 2sls y (x = z) | predict new if WHEN, residuals | new
gmm (y - {a} - {c}*x), instruments(x) | predict new if WHEN | new
stcox x | predict new if WHEN, csnell | new
fracreg logit share x | predict new if WHEN | new
fracreg logit share x | predict new if WHEN, score | new
xtologit c x | predict new if WHEN, pu0 outcome(1) | new
xtlogit b x, re | predict new if WHEN, pu0 | new
xtlogit b x, re | predict new if WHEN, pr | new
xtlogit b x, re | predict new, pr, if WHEN | new
xtlogit b x, re | predict new if WHEN & pr == 1 | new
version 19: tnbreg n x, ll(0) | predict new if WHEN, ir | new
version 19: tnbreg n x, ll(0) | predict new if WHEN, stdp | new
"#;

/// Many commands follow the caller, others read dates by their own version. A row holds what one of
/// them finds with each of the two texts.
#[test]
fn old_date_in_each_command() {
    let mut script = String::from(
        r#"
set obs 120
set seed 1
generate g = ceil(_n / 12)
generate t = mod(_n - 1, 12) + 1
generate s = cond(t <= 4, "3/2/1999", "x")
generate solid = cond(t <= 4, "19990302", "x")
generate double x = rnormal()
generate double z = x + rnormal()
generate double y = x + rnormal()
generate double holes = cond(mod(_n, 9), y, .)
generate double share = .1 + .8 * invlogit(x)
generate double se = .5 + mod(_n, 3) / 10
generate byte b = x + rnormal() > 0
generate byte c = 1 + b + (y > 1)
generate int n = 1 + mod(_n * 7, 5)
generate byte pr = 1
xtset g t
quietly stset n, failure(b)
postfile results str80 command str12 lower str12 solid using results, replace
"#,
    );
    for line in COMMANDS.lines().filter(|line| line.contains(" | ")) {
        let [before, command, found] = line.splitn(3, " | ").collect::<Vec<_>>()[..] else {
            panic!("{line}");
        };
        let found = match found {
            "new" => "quietly count if !missing(new)\nlocal found = r(N)",
            "frame" => "frame f: local found = v[1]",
            "put" => "frame f: local found = _N",
            "excel" => "import excel found.xlsx, clear\nlocal found = A[1]",
            found => &format!("local found = {found}"),
        };
        let run = |text: &str, mask: &str| {
            let column = if mask == "mdy" { "s" } else { "solid" };
            let command = command.replace("WHEN", &format!("date({column}, \"{mask}\") < ."));
            let command = command.replace("VALUE", &format!("date(\"{text}\", \"{mask}\")"));
            let before = before.split("; ").filter(|line| !line.trim().is_empty());
            let before = before.map(|line| format!("quietly version 9: {line}\n"));
            let before = before.collect::<String>();
            format!(
                "preserve\n{before}version 9: capture {command}\n\
                 local found = -1\nif !_rc {{\n{found}\n}}\nrestore\ncapture frame drop f\ncapture frame drop post\n"
            )
        };
        script.push_str(&run("3/2/1999", "mdy"));
        script.push_str("local lower = string(`found')\n");
        script.push_str(&run("19990302", "YMD"));
        script.push_str(&format!(
            "post results (\"{command}\") (\"`lower'\") (string(`found'))\n"
        ));
    }
    script.push_str("postclose results\nuse results, clear\n* @OBSERVE\n");
    check("old_date_in_each_command", &script);
}
