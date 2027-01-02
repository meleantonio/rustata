//! Clean-room synthetic parity tests for `stcox, shared()`.

use rustata_kernel::session::StataSession;
use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn compare(case: DiffCase) {
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("{} parity failed: {e:?}", case.case_id));
}

fn with_data(script: &str) -> String {
    script.replace("DATA", DATA).replace("KEEP", KEEP)
}

/// Stata stops looking for `theta` in its sixth digit, so all other numbers agree up to there.
#[test]
fn shared_frailty_fits() {
    let case = DiffCase::new("stcox_shared_frailty_fits", with_data(FITS))
        .require_matrices(["FITS", "COUNTS", "V"])
        .tolerances(1e-5, 2e-5);
    compare(case);
}

/// Several records for a subject, a covariate that changes, and groups that are subjects.
#[test]
fn shared_frailty_with_split_records() {
    let case = DiffCase::new("stcox_shared_frailty_split", with_data(SPLIT))
        .require_matrices(["FITS", "COUNTS", "V", "CODES"])
        .tolerances(1e-5, 2e-5);
    compare(case);
}

#[test]
fn shared_frailty_return_codes() {
    let case =
        DiffCase::new("stcox_shared_frailty_codes", with_data(CODES)).require_matrices(["CODES"]);
    compare(case);
}

/// In the risk sets after the fit, the log frailty of a group counts like an offset.
#[test]
fn residuals_with_shared_frailty() {
    let case = DiffCase::new("stcox_shared_frailty_residuals", with_data(RESIDUALS))
        .require_matrices([
            "SAVED",
            "PREDICTED",
            "TESTS",
            "OMITTED",
            "VARIANCE",
            "CORRELATION",
        ])
        .tolerances(1e-5, 5e-5);
    compare(case);
}

#[test]
fn residuals_with_shared_frailty_return_codes() {
    let case = DiffCase::new("stcox_shared_frailty_residual_codes", with_data(AFTERWARDS))
        .require_matrices(["CODES"]);
    compare(case);
}

/// What is predicted from the risk sets needs the data of the fit: each variable on its own, with its
/// storage type, in any order. The table can be shown again without them.
#[test]
fn changed_data_after_cox_fits() {
    let case = DiffCase::new("stcox_changed_data", with_data(CHANGED))
        .require_matrices(["CODES", "AGAIN"])
        .tolerances(1e-7, 1e-6);
    compare(case);
}

/// The index of a subject jumps so much that the hazard of late times is tiny next to that of the first.
#[test]
fn shared_frailty_with_far_offsets() {
    let case = DiffCase::new("stcox_shared_frailty_far_offsets", with_data(FAR))
        .require_matrices(["FITS", "COUNTS", "V", "LATE"])
        .tolerances(1e-5, 2e-5);
    compare(case);
}

/// Without a frailty in the data, the likelihood grows until `theta` is 0. What Stata does then hangs
/// on its last digits. The fit is that of `stcox` alone.
#[test]
fn no_frailty_is_the_fit_without_it() {
    let mut session = StataSession::new(std::env::temp_dir());
    let script = DATA.replace("rgamma(2, .5)", "1").replace("77", "201");
    session.run_script(&script).expect("the data");
    session.run_script(BOUNDARY).expect("the fit without it");
}

const DATA: &str = r"
clear
set seed 77
quietly set obs 160
generate id = _n
generate g = ceil(_n / 8)
generate double u = rgamma(2, .5)
quietly bysort g: replace u = u[1]
generate double x = rnormal()
generate byte z = runiform() < .5
generate double t = -ln(runiform()) / (u * exp(.5 * x - .3 * z))
generate byte d = t < 1.5
quietly replace t = min(t, 1.5)
generate double off = z / 4
generate byte h = mod(id, 3)
quietly stset t, failure(d) id(id)
";

const KEEP: &str = r#"
capture program drop note_fit
program note_fit
    matrix b = e(b)
    matrix S = e(V)
    local k = colsof(b)
    matrix FITS = nullmat(FITS) \ (e(ll), e(ll_c), e(theta), e(se_theta), e(chi2), e(chi2_c), e(p_c), ///
        b[1, 1], b[1, `k'])
    matrix V = nullmat(V) \ (S[1, 1], S[`k', `k'], S[1, `k'])
    matrix COUNTS = nullmat(COUNTS) \ (e(N), e(N_g), e(g_min), e(g_avg), e(g_max), e(N_sub), ///
        e(N_fail), e(rank), e(df_m), e(converged))
end
"#;

const FITS: &str = r#"
DATA
KEEP
quietly stcox x z, shared(g) effects(nu)
note_fit
assert "`e(cmd)' `e(cmd2)' `e(shared)' `e(chi2type)' `e(fr_title)'" == ///
    "stcox_fr stcox g Wald Gamma shared frailty"
predict double hr
predict double xb, xb
predict double se, stdp
quietly test x z
matrix FITS = FITS \ (r(chi2), r(df), J(1, 7, 0))
foreach v in nu hr xb se {
    quietly summarize `v'
    matrix FITS = FITS \ (r(mean), r(sd), r(min), r(max), r(N), J(1, 4, 0))
}
quietly stcox x z, shared(g) offset(off)
note_fit
quietly stcox c.x##i.z if g < 16, shared(g) nohr
note_fit
quietly replace t = ceil(t * 5)
quietly stset t, failure(d)
quietly stcox x z, shared(g)
note_fit
quietly stcox x z, shared(g) efron
note_fit
assert "`e(method)' `e(ties)'" == "efron efron"
generate name = "group " + string(g) if g != 3
quietly stcox x z, shared(name)
note_fit
quietly stcox x i.h, shared(g)
quietly pwcompare h
matrix P = r(b_vs)
matrix S = r(V_vs)
matrix FITS = FITS \ (P, S[1, 1], S[2, 2], S[3, 3], S[1, 2], J(1, 2, 0))
quietly jackknife, cluster(g): stcox x z, shared(g)
matrix P = r(table)
matrix FITS = FITS \ (P[1, 1], P[2, 1], P[1, 2], P[2, 2], J(1, 5, 0))
generate double twice = 2 * x
quietly stcox x twice z, shared(g)
note_fit
"#;

const SPLIT: &str = r#"
DATA
KEEP
quietly expand 2 if t > .4
bysort id: replace d = 0 if _n < _N
by id: replace t = .4 if _n < _N
sort id t
quietly stset t, failure(d) id(id)
generate double w = rnormal()
quietly stcox x z, shared(g)
note_fit
quietly stcox x w, shared(g)
note_fit
quietly stcox x w, shared(g) efron forceshared
note_fit
* Some come late, then some are away for a while.
capture stcox x w if _t0 > 0 | mod(id, 5), shared(g)
matrix CODES = _rc
quietly stcox x w if _t0 > 0 | mod(id, 5), shared(g) forceshared
note_fit
generate double begin = cond(_t0 > 0 & mod(id, 4) == 0, min(.45, (.4 + t) / 2), _t0)
quietly stset t, failure(d) id(id) time0(begin)
capture stcox x w, shared(g)
matrix CODES = CODES \ _rc
quietly stcox x w, shared(g) forceshared
note_fit
"#;

const CODES: &str = r#"
DATA
generate one = 1
generate double w = 1 + mod(g, 2)
matrix CODES = J(1, 1, .)
foreach options in "shared(one)" "shared(nope)" "shared(g z)" "shared()" "shared(g) shared(g)" ///
    "shared(g) strata(z)" "shared(g) vce(robust)" "shared(g) vce(cluster g)" "shared(g) robust" ///
    "shared(g) effects(x)" "effects(e1)" "forceshared" "sh(g)" "shar(g) effects(e2)" {
    capture stcox x z, `options'
    matrix CODES = CODES \ _rc
}
foreach weight in pw fw {
    quietly stset t [`weight' = w], failure(d)
    capture stcox x z, shared(g)
    matrix CODES = CODES \ _rc
}
quietly stset t, failure(d) enter(time t / 2)
capture stcox x z, shared(g)
matrix CODES = CODES \ _rc
"#;

const RESIDUALS: &str = r#"
DATA
quietly replace t = ceil(t * 9)
quietly expand 2 if t > 4
quietly bysort id: replace d = 0 if _n < _N
quietly by id: replace t = 4 if _n < _N
quietly stset t, failure(d) id(id)
generate name = "group " + string(g)
capture program drop note_residuals
program note_residuals
    syntax [, saved(string)]
    foreach v of varlist s1-s2 c1-c2 m ch `saved' {
        quietly summarize `v'
        matrix SAVED = nullmat(SAVED) \ (r(N), r(mean), r(sd), r(min), r(max))
    }
    foreach statistic in mgale csnell deviance basehc basesurv basechazard effects "mgale partial" {
        quietly predict double p if x < 1, `statistic'
        quietly summarize p
        matrix PREDICTED = nullmat(PREDICTED) \ (r(N), r(mean), r(sd), r(min), r(max))
        drop p
    }
    quietly predict double p*, scaledsch
    quietly summarize p2
    matrix PREDICTED = PREDICTED \ (r(N), r(mean), r(sd), r(min), r(max))
    drop p1 p2
    foreach time in "" log km rank {
        quietly estat phtest, detail `time'
        matrix TESTS = nullmat(TESTS) \ (r(chi2), r(df), r(p), 0) \ r(phtest)
    }
    drop s1-s2 c1-c2 m ch `saved'
end
local new schoenfeld(s*) scaledsch(c*) mgale(m) basechazard(ch)
quietly stcox x z, shared(g) `new' basehc(hc) basesurv(sv) effects(e)
unab all : _all
assert strpos("`all'", "m sv hc ch s1 s2 c1 c2 e")
assert "`e(vl_sch)' `e(vl_ssc)'" == "s1 s2 c1 c2"
assert "`: variable label s1'" == "Schoenfeld - x"
note_residuals, saved(hc sv e)
quietly stcox x z, shared(name) offset(off) `new'
note_residuals
quietly stcox x z if mod(id, 7), shared(g) efron `new'
note_residuals
quietly stcox x i.h, shared(g)
quietly estat phtest, detail
matrix TESTS = TESTS \ r(phtest)
matrix OMITTED = r(phtest)
quietly vce
matrix VARIANCE = r(V)
quietly vce, rho
matrix CORRELATION = r(V)
estimates store one
quietly stcox z, shared(g)
estimates restore one
quietly stphtest, detail
matrix TESTS = TESTS \ r(phtest)
"#;

const AFTERWARDS: &str = r#"
DATA
quietly stset t, failure(d)
matrix CODES = J(1, 1, .)
capture program drop note_codes
program note_codes
    foreach statistic in mgale effects xb {
        capture drop p
        capture predict double p, `statistic'
        matrix CODES = CODES \ _rc
    }
    capture drop p
    capture estat phtest
    matrix CODES = CODES \ _rc
end
foreach options in "schoenfeld(a)" "schoenfeld(a b c)" "schoenfeld(a b) scaledsch(c)" ///
    "schoenfeld(1a b)" "schoenfeld(a b) effects(a)" "mgale(a) effects(a)" "schoenfeld(x z)" {
    capture stcox x z, shared(g) `options'
    matrix CODES = CODES \ _rc
    capture drop a b c
}
generate double held = .
foreach v in _t _t0 _d x g off {
    quietly stcox x z, shared(g) offset(off)
    quietly replace held = `v'
    quietly replace `v' = cond("`v'" == "_d", 1 - `v', `v' + .25) in 3
    note_codes
    quietly replace `v' = held
}
quietly stcox x z if id > 20, shared(g) offset(off)
quietly replace g = g + 100 in 1/5
quietly replace u = 0
gsort -x
note_codes
estimates save fit, replace
quietly stcox x
foreach statistic in "effects" "mgale effects" "effects nooffset" {
    capture predict p, `statistic'
    matrix CODES = CODES \ _rc
}
foreach command in "estat phtest, log km" "estat phtest, junk" "stphtest, rank" "vce x" "vce, junk" ///
    "vce, corr" "vc" "estat vce x" {
    capture `command'
    matrix CODES = CODES \ _rc
}
estimates use fit
note_codes
quietly stcox x z, shared(g)
rename g k
note_codes
"#;

const CHANGED: &str = r#"
DATA
generate byte w = 1 + (runiform() < .5)
generate byte s = 1 + (runiform() < .5)
generate str2 name = cond(s == 1, "a", "b")
generate byte three = 1 + mod(_n, 3)
generate other = 1
capture program drop note_codes
program note_codes
    matrix C = J(1, 7, .)
    local i = 0
    foreach statistic in mgale basesurv scaledsch xb {
        capture drop p
        capture drop q?
        local new = cond("`statistic'" == "scaledsch", "q*", "p")
        capture predict double `new', `statistic'
        matrix C[1, `++i'] = _rc
    }
    capture drop p
    if "`e(wtype)'" == "" {
        capture estat phtest
        matrix C[1, 5] = _rc
    }
    capture stcurve, survival nodraw
    matrix C[1, 6] = _rc
    capture stcox
    matrix C[1, 7] = _rc
    matrix CODES = nullmat(CODES) \ C
end
foreach fit in "x z" "x z, strata(s)" "x z, strata(name) offset(off)" "x z, vce(cluster g)" ///
    "c.x##i.three" "w" {
    local weight = cond("`fit'" == "w", "[pw=w]", "")
    local fit = cond("`fit'" == "w", "x z", "`fit'")
    quietly stset t `weight', failure(d)
    foreach change in "replace x = x + 1 in 3" "replace _t = _t + 1 in 3" "replace _d = 1 - _d in 3" ///
        "replace s = 3 - s in 3" "replace name = name + name in 3" "replace w = 3 - w in 3" ///
        "replace off = 0 in 3" "replace g = 99 in 3" "replace three = 1 in 4" "replace other = 2" ///
        "drop in 3" "drop x" "set obs 170" "gsort -t x" "recast float z" "expand 2 in 3" {
        preserve
        quietly stcox `fit'
        quietly `change'
        note_codes
        restore
    }
}
quietly stset t, failure(d)
quietly stcox x z
local third = x[3]
quietly replace x = x[4] in 3
quietly replace x = `third' in 4
note_codes
stset, clear
capture estat phtest
matrix CODES = CODES \ (_rc, J(1, 6, 0))
quietly stset t, failure(d)
local wanted1 "x z g off s name"
local wanted2 "x z three"
local wanted3 "z x three three"
local i = 0
foreach fit in "x z, strata(s name) offset(off) vce(cluster g)" "c.x##i.three z c.three" ///
    "z i.three x c.three#c.x" {
    local ++i
    quietly stcox `fit'
    assert "`e(datasignaturevars)'" == "_t _t0 _d `wanted`i''"
}
quietly stcox x z, strata(s) nolog
local fitted "`e(cmdline)'"
foreach options in "" "nohr" "hr" "level(90)" "coeflegend hr" "nohr hr" "noshow" "nolog" "efron" "strata(s)" ///
    "basesurv(new)" "vce(robust)" "iterate(3)" "noheader" "junk" {
    return clear
    capture stcox, `options'
    matrix A = (_rc, J(1, 4, .))
    if !_rc {
        matrix T = r(table)
        matrix A = (0, T[1, 1], T[2, 1], T[5, 1], r(level))
    }
    matrix AGAIN = nullmat(AGAIN) \ A
    assert "`e(cmdline)'" == "`fitted'"
}
drop _all
capture stcox
matrix AGAIN = AGAIN \ (_rc, e(N), e(ll), 0, 0)
"#;

const FAR: &str = r#"
DATA
KEEP
quietly expand 2 if t > .5
bysort id: replace d = 0 if _n < _N
by id: replace t = .5 if _n < _N
sort id t
by id: generate late = _n == 2
generate double w = cond(late, rnormal(), 0)
quietly stset t, failure(d) id(id)
foreach size in 1 11.5 12 15 {
    generate double far = cond(late, `size', -`size')
    quietly stcox x w, shared(g) offset(far) mgale(m)
    note_fit
    quietly predict double c, csnell partial
    quietly predict double r, deviance partial
    foreach v in m c r {
        quietly summarize `v' if late
        matrix LATE = nullmat(LATE) \ (r(N), r(sd), r(min), r(max))
    }
    drop m c r
    drop far
}
"#;

const BOUNDARY: &str = r#"
quietly stcox x z
matrix b = e(b)
matrix V = e(V)
local ll = e(ll)
quietly stcox x z, shared(g) effects(nu)
assert e(theta) == 0 & e(se_theta) == 0 & e(chi2_c) == 0 & e(p_c) == .5
assert e(ll) == `ll' & e(ll_c) == `ll' & nu == 0
matrix c = e(b)
matrix W = e(V)
assert mreldif(b, c) == 0 & mreldif(V, W) == 0
"#;
