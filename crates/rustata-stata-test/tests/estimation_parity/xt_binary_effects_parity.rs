//! Clean-room synthetic parity tests for `xtlogit, re` and `xtprobit, re` from no panel effect to a
//! large one, and for the names of the variance parameters in `esttab`.

use rustata_kernel::session::StataSession;
use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn compare(case: DiffCase) {
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{} parity failed: {e:?}", case.case_id));
}

/// Without a panel effect `lnsig2u` goes down until the likelihood stops to change, and it has a
/// standard error there. The steps to it are the same, so are the iterations and every variance.
#[test]
fn effects_next_to_zero() {
    let runs = "foreach seed in 16 40 {";
    let case = DiffCase::new("xt_binary_effects_next_to_zero", fits(runs, ZERO))
        .require_matrices(["FITS", "V"])
        .tolerances(1e-7, 1e-6);
    compare(case);
}

/// The fit starts at a share of the variance of .1 to .7.
#[test]
fn effects_of_all_sizes() {
    let runs = "foreach seed in 32 41 {";
    let case = DiffCase::new("xt_binary_effects_of_all_sizes", fits(runs, SIZES))
        .require_matrices(["FITS", "V"])
        .tolerances(1e-7, 1e-6);
    compare(case);
}

/// Large effects in long panels have a robust variance if the nodes do not adapt or are many. With odd
/// points and no effect, the likelihood of the fit is not the one of the settled nodes.
#[test]
fn robust_variance_with_other_points() {
    let case = DiffCase::new("xt_binary_effects_robust", ROBUST)
        .require_matrices(["V"])
        .tolerances(1e-7, 1e-5);
    compare(case);
}

/// An offset that says the opposite of the outcomes puts some of them more than 6 away.
#[test]
fn robust_variance_with_far_outcomes() {
    let case = DiffCase::new("xt_binary_effects_robust_far", FAR)
        .require_matrices(["V"])
        .tolerances(1e-7, 1e-6);
    compare(case);
}

/// Large effects have a robust variance as long as no likelihood of a panel at a node underflows,
/// however long the panels are and however many points there are.
#[test]
fn robust_variance_of_large_effects() {
    let case = DiffCase::new("xt_binary_effects_robust_large", LARGE)
        .require_matrices(["FITS", "V"])
        .tolerances(1e-7, 1e-5);
    compare(case);
}

/// An index of less than -18 in the direction of the outcome counts as -18 in these variances.
#[test]
fn robust_variance_with_hardly_possible_outcomes() {
    let case = DiffCase::new("xt_binary_effects_robust_unlikely", UNLIKELY)
        .require_matrices(["V"])
        .tolerances(1e-7, 1e-5);
    compare(case);
}

/// With large effects the nodes of a panel can have more than one place to rest, and the bread need
/// not be positive definite. In long panels, the likelihood underflows at the outermost nodes, and
/// Stata's variance is rounding noise. It is not known then. The fit itself is.
#[test]
fn robust_variance_that_is_not_known() {
    let mut session = StataSession::new(std::env::temp_dir());
    session.run_script(SWITCHERS).expect("the fit");
    let few = LARGE.replace("3.6 18 12 robust", "6.4 40 29 robust");
    let usual = LARGE.replace("3.6 18 12 robust", "6.5 120 12 robust");
    for fit in [
        "xtlogit y x z, vce(robust)",
        "xtlogit y x z, vce(cluster id)",
        &few,
        &usual,
        TINY,
        HIDDEN,
    ] {
        let error = session.run_script(fit).expect_err("no robust variance");
        assert_eq!(error.rc(), 498, "{error}");
    }
}

/// A coefficient without a maximum does not stop the robust variance.
#[test]
fn robust_variance_of_separated_outcomes() {
    let mut session = StataSession::new(std::env::temp_dir());
    let fits = SEPARATED
        .replace("iterate(0)", "vce(cluster id)")
        .replace("seed in 1 24", "seed in 11 17");
    session.run_script(&fits).expect("the fits");
    let codes =
        "mata: assert(rows(st_matrix(\"FITS\")) == 17 & !any(st_matrix(\"FITS\")[2::17, 1]))";
    session.run_script(codes).expect("no fit stops");
}

/// The numbers in the options that stop the fit, as measured in Stata 19.5: -1 is the default.
#[test]
fn numbers_that_stop_the_fit() {
    let mut session = StataSession::new(std::env::temp_dir());
    session.run_script(SMALL).expect("the data");
    let calls = [
        ("nrtol(-1) gtol( -1 ) tol(-1) ltol(-1) qtol(-1)", 0),
        (
            "tol( 1e-4 ) ltol( 1e-4) nrtol(1e-4 ) gtol( 1e-4 ) qtoler( 1e-4 )",
            0,
        ),
        ("nrtol(-2)", 125),
        ("ltol(-.5)", 125),
        ("qtol(-2)", 125),
        ("tol(.)", 127),
        ("tol(1e309)", 127),
        ("tol()", 198),
        ("tol", 198),
        ("tol(abc)", 198),
        ("qtolerance(abc)", 198),
        ("qto(1e-4)", 198),
        ("difficult(1)", 198),
    ];
    for command in ["xtlogit y", "xtprobit y", "xttobit x", "xtologit y"] {
        for (options, rc) in calls {
            let z = "z, ".to_owned() + options;
            let fit = format!("quietly {command} {z}\nassert e(converged) == 1");
            let got = session.run_script(&fit).err().map_or(0, |error| error.rc());
            assert_eq!(got, rc, "{fit}");
        }
    }
}

/// `eqlabels()` names the constants that are alone in their equations also with `none`, and a label
/// for a full name counts under the heading of the equation.
#[test]
fn labels_of_lone_constants() {
    let script = LABELS.replace("DATA", DATA);
    let case = DiffCase::new("esttab_labels_of_lone_constants", script)
        .with_reference_ssc_packages(["estout"])
        .compare_dataset(true);
    compare(case);
}

/// If a coefficient has no maximum, the fit depends on where `logit` alone gives up on it. A fit
/// that does not converge is posted without an error, and only `e(rc)` tells.
#[test]
fn separated_outcomes() {
    let case = DiffCase::new("xt_binary_effects_separated_outcomes", SEPARATED)
        .require_matrices(["FITS"])
        .tolerances(1e-7, 1e-6);
    compare(case);
}

const ROBUST: &str = r#"
matrix V = J(1, 5, .)
foreach fit in "4 xtlogit intmethod(ghermite)" "4 xtlogit intpoints(30)" "0 xtlogit intpoints(7)" ///
    "0 xtprobit intpoints(7)" {
    gettoken size fit : fit
    gettoken command option : fit
    clear
    set seed 22
    quietly set obs 60
    generate id = _n
    generate double u = rnormal() * `size'
    quietly expand 10
    generate double x = rnormal()
    generate double z = runiform() < .5
    generate byte y = .2 + .7 * x + u + rlogistic() > 0
    quietly xtset id
    quietly `command' y x z, vce(robust) `option'
    matrix b = e(b)
    assert (b[1, 4] > 2) == (`size' > 0)
    matrix S = e(V)
    matrix V = V \ (S[1, 1], S[2, 2], S[3, 3], cond(S[4, 4] < 1, S[4, 4], 0), e(chi2))
}
"#;

/// The likelihood of some panels is below `exp(-708)` at the outer nodes. So Stata's variance of the
/// constant is 25 times too large, and that of the effect a quarter of what it should be.
const TINY: &str = r"
clear
set seed 805
quietly set obs 50
generate id = _n
generate double u = 6 * rnormal()
quietly expand 9
generate double x = rnormal()
generate double z = runiform() < .5
generate byte y = .2 + .7 * x - .4 * z + u + rnormal() > 0
quietly xtset id
xtprobit y x z, vce(robust)
";

const UNLIKELY: &str = r#"
matrix V = J(1, 6, .)
foreach fit in "7402 4.5 5 0 robust" "7402 4.5 5 0 cluster area" "7406 4.5 5 0 robust" "3108 5 0 55 robust" ///
    "3108 5 0 65 cluster area" "7402 1.5 5 0 robust" {
    tokenize "`fit'"
    args seed size spread shift vce id
    foreach method in mvaghermite ghermite {
        clear
        set seed `seed'
        quietly set obs 50
        generate id = _n
        generate area = ceil(id / 5)
        generate double u = rnormal() * `size'
        quietly expand 25
        generate double x = rnormal() + cond(id == 1, `shift', 0)
        generate double z = runiform() < .5
        generate double off = rnormal() * `spread'
        generate byte y = .2 + .7 * x - .4 * z + off + u + rlogistic() > 0
        quietly replace y = 1 - y if runiform() < .005
        if `shift' quietly replace y = 0 if id == 1 & _n <= 5
        quietly xtset id
        quietly xtlogit y x z, offset(off) vce(`vce' `id') intmethod(`method')
        matrix S = e(V)
        matrix V = V \ (S[1, 1], S[2, 2], S[3, 3], S[4, 4], S[1, 4], S[3, 4])
    }
}
"#;

const HIDDEN: &str = r"
clear
set seed 3307
quietly set obs 50
generate id = _n
generate double u = rnormal() * 4.5
quietly expand 100
generate double x = rnormal()
generate double z = runiform() < .5
generate double off = cond(id == 1, 25, 0)
generate byte y = .2 + .7 * x - .4 * z + off + u + rlogistic() > 0
quietly replace y = 0 if id == 1 & _n <= 5
quietly xtset id
xtlogit y x z, offset(off) vce(robust)
";

const LARGE: &str = r#"
matrix FITS = J(1, 2, .)
matrix V = J(1, 5, .)
foreach fit in "3.6 18 12 robust" "4 9 29 cluster area" "4.5 25 20 cluster id" "3 60 12 robust" ///
    "6 12 24 robust" "4 18 12 robust probit" {
    tokenize "`fit'"
    args size rows points vce id command
    if "`vce'" == "robust" local command `id'
    if "`vce'" == "robust" local id
    clear
    set seed 81
    quietly set obs 70
    generate id = _n
    generate area = ceil(id / 3)
    generate double u = rnormal() * `size'
    quietly expand `rows'
    generate double x = rnormal()
    generate double z = runiform() < .5
    generate double e = cond("`command'" == "", rlogistic(), rnormal())
    generate byte y = .2 + .7 * x - .4 * z + u + e > 0
    quietly xtset id
    quietly xt`=cond("`command'" == "", "logit", "probit")' y x z, vce(`vce' `id') intpoints(`points')
    matrix b = e(b)
    assert inrange(b[1, 4], 2, 4)
    matrix FITS = FITS \ (e(ll), b[1, 4])
    matrix S = e(V)
    matrix V = V \ (S[1, 1], S[2, 2], S[3, 3], S[4, 4], S[1, 4])
}
"#;

const FAR: &str = r"
matrix V = J(1, 6, .)
foreach seed in 1 3 4 {
    clear
    set seed `seed'
    quietly set obs 35
    generate id = _n
    generate double u = 1.5 * rnormal()
    quietly expand 15
    generate double x = rnormal()
    generate byte z = runiform() < .5
    generate double off = 1.5 * rnormal()
    generate byte y = .1 + .8 * x - .5 * z + u + rlogistic() > 0
    quietly xtset id
    foreach command in xtlogit xtprobit {
        foreach method in mvaghermite ghermite {
            quietly `command' y x z, offset(off) vce(robust) intmethod(`method')
            matrix S = e(V)
            matrix V = V \ (S[1, 1], S[2, 2], S[3, 3], S[4, 4], S[1, 4], e(chi2))
        }
    }
}
";

const SMALL: &str = r"
clear
set seed 101
set obs 400
generate id = ceil(_n / 5)
generate double u = rnormal()
bysort id: replace u = u[1]
generate double z = rnormal()
generate double x = z + u + rnormal()
generate byte y = z + u + rlogistic() > 0
xtset id
";

const SWITCHERS: &str = r"
clear
set seed 5
set obs 100
generate id = _n
generate double g = rnormal()
generate byte y = runiform() < invlogit(.2 + .6 * g)
generate byte switch = runiform() < .15
generate since = 2 + floor(4 * runiform())
expand 5
bysort id: generate t = _n
replace y = 1 - y if switch & t >= since
generate double x = rnormal() + .5 * g
generate double z = runiform() < .5
xtset id
xtlogit y x z
";

const SEPARATED: &str = r#"
matrix FITS = J(1, 11, .)
foreach seed in 1 24 {
    clear
    set seed `seed'
    quietly set obs 120
    generate id = _n
    generate double u = rnormal() * cond(mod(`seed', 3), 1.2, 2.5)
    generate region = ceil(runiform() * 4)
    quietly expand 1 + ceil(runiform() * 8)
    sort id, stable
    quietly xtset id
    generate double x = rnormal()
    generate byte rare = runiform() < .04
    generate byte rarer = rare & runiform() < .7
    generate byte y = .5 * x + u + rlogistic() > 0
    quietly replace y = 1 if rare & !rarer
    foreach c in xtlogit xtprobit {
        foreach options in "" "iterate(0)" "ltolerance(.01) nrtolerance(10)" "nonrtolerance tolerance(.1)" {
            quietly capture `c' y x rare rarer i.region, `options'
            local rc = _rc
            matrix b = e(b)
            matrix FITS = FITS \ (`rc', e(rc), e(converged), e(ic), e(rank), e(ll), e(ll_c), ///
                b[1, 1], b[1, 2], b[1, 3], b[1, colsof(b)])
        }
    }
}
"#;

const DATA: &str = r#"
clear
set seed `seed'
local n = 100 + 50 * mod(`seed', 5)
set obs `n'
generate id = ceil(_n / (2 + mod(`seed', 4) * 3))
sort id, stable
xtset id
generate double u = rnormal() * cond(`seed' <= 25, 0, cond(`seed' <= 35, .4, cond(`seed' <= 43, 1.5, 4)))
by id: replace u = u[1]
generate double x = rnormal()
generate double z = runiform() > .5
generate byte y = (.3 + .5 * x - .4 * z + u + rlogistic()) > 0
generate double w = 1 + mod(id, 3)
generate double off = .2 * runiform()
generate c = ceil(id / 2)
"#;

/// Every case of `cases` (a list of `weight|options`) for both commands in each of the `runs`.
fn fits(runs: &str, cases: &str) -> String {
    let data = DATA.replace('\n', "\n    quietly ");
    let data = data.trim_end_matches("quietly ");
    format!(
        r#"
matrix FITS = J(1, 9, .)
matrix V = J(1, 5, .)
{runs}{data}
    foreach c in xtlogit xtprobit {{
        foreach case in {cases} {{
            gettoken weight options : case, parse("|")
            local options = substr("`options'", 2, .)
            if "`weight'" == "-" local weight
            quietly capture `c' y x z `weight', `options'
            local rc = _rc
            matrix B = J(1, 4, .)
            matrix L = J(1, 5, .)
            if `rc' == 0 {{
                matrix b = e(b)
                matrix S = e(V)
                forvalues i = 1/`= colsof(b)' {{
                    matrix B[1, `i'] = b[1, `i']
                    matrix L[1, `i'] = S[`i', `i']
                }}
                matrix L[1, 5] = S[4, 1]
            }}
            matrix FITS = FITS \ (`rc', e(ic), e(rank), e(ll), e(chi2), B)
            matrix V = V \ L
        }}
    }}
}}
"#
    )
}

const ZERO: &str = r#""-|" "-|offset(off)" "-|vce(cluster c)""#;

const SIZES: &str = r#""-|" "[iw = w]|" "-|vce(robust)" "-|intmethod(ghermite)""#;

const LABELS: &str = r#"
clear all
local seed 36
DATA
quietly mixed off x z || id:, iterate(3)
estimates store m1
quietly xtlogit y x
estimates store m2
clear
generate strL line = ""
local at 0
foreach options in `"eqlabels("" "var(cons)" "var(e)", none)"' ///
    `"eqlabels("" "V", none) varlabels(lns1_1_1:_cons "full")"' `"eqlabels("A" "" "E", none)"' ///
    `"coeflabels(off:x "o x" x "x")"' ///
    `"coeflabels(lns1_1_1:_cons "full" _cons "C")"' {
    foreach kind in txt rtf {
        local ++at
        quietly esttab m1 m2 using t`at'.`kind', cells(none) nonotes `options'
        quietly esttab m1 using t`at'.`kind', keep(x _cons) b(1) not nonotes nostar append `options'
        file open in using t`at'.`kind', read text
        file read in line
        while !r(eof) {
            quietly set obs `= _N + 1'
            quietly replace line = `"`macval(line)'"' in L
            file read in line
        }
        quietly drop if strpos(line, "creatim")
        file close in
    }
}
"#;
