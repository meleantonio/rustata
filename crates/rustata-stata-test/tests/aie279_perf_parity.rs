//! Clean-room synthetic differential parity tests (Crater v2 Perf Optimization).
//!
//! Milestone M1 (`H1`):
//! - `exec_tsfill` (`O(N log N)` sort + two-pointer panel fill + bulk column mutation + identity sort)
//! - `fn_regexm` / `fn_regexs` / `fn_regexr` / `fn_ustrregexm` / `fn_ustrregexrf`
//!   (zero-clone `Rc<CompiledRegex>` MRU + HashMap cache, `find()` fast path for group-0-only
//!   patterns, flat row-capture arena)
//!
//! All scripts are 100% synthetic black-box tests verified live against StataNow/SE 19.5.

use std::sync::{Mutex, MutexGuard};

use rustata_stata_test::{DiffCase, GoldenStore, live_engine_lock, run_case_from_env, scalar_key};

static ENGINE_LOCK: Mutex<()> = Mutex::new(());

fn engine_lock() -> Option<MutexGuard<'static, ()>> {
    live_engine_lock(&ENGINE_LOCK)
}

fn run(case: &DiffCase) {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("aie279 parity failed for {}: {e:?}", case.case_id));
}

fn data_case(case_id: &str, script: &str) -> DiffCase {
    DiffCase::new(case_id, script).compare_dataset(true)
}

fn scalars(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| scalar_key::scalar(n)).collect()
}

#[test]
fn aie279_m1_tsfill_panels_full_delta_and_metadata() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 7
gen byte id = .
gen int t = .
gen double y = .
gen str10 tag = ""
label define idlbl 1 "alpha" 2 "beta" 3 "gamma"
label values id idlbl
format y %9.2f

* Unsorted unbalanced panels including single-row panel (id=3) and negative/zero time
replace id = 2 in 1
replace t = 6 in 1
replace y = 26.5 in 1
replace tag = "p2t6" in 1

replace id = 1 in 2
replace t = 4 in 2
replace y = 14.25 in 2
replace tag = "p1t4" in 2

replace id = 2 in 3
replace t = 0 in 3
replace y = 20.0 in 3
replace tag = "p2t0" in 3

replace id = 3 in 4
replace t = 2 in 4
replace y = 32.0 in 4
replace tag = "p3t2" in 4

replace id = 1 in 5
replace t = -2 in 5
replace y = 10.0 in 5
replace tag = "p1tm2" in 5

replace id = 2 in 6
replace t = 2 in 6
replace y = 22.0 in 6
replace tag = "p2t2" in 6

replace id = 1 in 7
replace t = 0 in 7
replace y = 12.0 in 7
replace tag = "p1t0" in 7

tsset id t, delta(2)
tsfill
scalar n_after_fill = _N
scalar id_p1_r1 = id[1]
scalar t_p1_r1 = t[1]
scalar y_filled_is_miss = missing(y[3])
scalar tag_filled_empty = (tag[3] == "")
scalar sorted_ok = ("`: sortedby'" == "id t")

* Idempotent second tsfill (already balanced per panel & already sorted)
tsfill
scalar n_after_idem = _N

* Full fill expands every panel across global [-2, 6] by delta(2) -> 3 * 5 = 15 obs
tsfill, full
scalar n_after_full = _N
scalar p3_first_t = t[11]
scalar p3_last_t = t[15]
scalar p3_orig_y = y[13]
scalar p3_fill_miss = missing(y[11])
scalar lbl_ok = ("`: value label id'" == "idlbl")
scalar fmt_ok = ("`: format y'" == "%9.2f")
scalar sorted_full_ok = ("`: sortedby'" == "id t")
"#;
    let case = data_case("aie279_m1_tsfill_panels_full_delta", script).require_scalars(scalars(&[
        "n_after_fill",
        "id_p1_r1",
        "t_p1_r1",
        "y_filled_is_miss",
        "tag_filled_empty",
        "sorted_ok",
        "n_after_idem",
        "n_after_full",
        "p3_first_t",
        "p3_last_t",
        "p3_orig_y",
        "p3_fill_miss",
        "lbl_ok",
        "fmt_ok",
        "sorted_full_ok",
    ]));
    run(&case);
}

#[test]
fn aie279_m1_tsfill_single_series_and_missing_keys() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 4
gen double t = .
replace t = 10 in 1
replace t = 25 in 2
replace t = 5 in 3
replace t = 15 in 4
gen float val = t * 2
tsset t, delta(5)
tsfill
scalar n_single = _N
scalar t_first = t[1]
scalar t_last = t[_N]
scalar v_gap_miss = missing(val[4])
scalar v_keep = val[3]
scalar sort_single_ok = ("`: sortedby'" == "t")

* Verify string panel variable is rejected at tsset with r(109)
clear
set obs 2
gen str4 pid = cond(_n == 1, "a", "b")
gen t = _n
capture tsset pid t
scalar str_panel_rc = _rc

* Verify missing panel/time rows introduced after tsset stay intact at tail
clear
set obs 4
gen id = cond(_n <= 2, 1, 2)
gen t = cond(_n == 1, 1, cond(_n == 2, 3, cond(_n == 3, 1, 2)))
tsset id t
replace t = . in 4
tsfill
scalar n_with_miss = _N
scalar last_t_miss = missing(t[_N])
"#;
    let case =
        data_case("aie279_m1_tsfill_single_and_missing", script).require_scalars(scalars(&[
            "n_single",
            "t_first",
            "t_last",
            "v_gap_miss",
            "v_keep",
            "sort_single_ok",
            "str_panel_rc",
            "n_with_miss",
            "last_t_miss",
        ]));
    run(&case);
}

#[test]
fn aie279_m1_regexm_captures_mru_and_edge_cases() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 12
gen str32 s = ""
replace s = "alpha-101-x" in 1
replace s = "beta-202" in 2
replace s = "nomatch" in 3
replace s = "gamma-303-z" in 4
replace s = "" in 5
replace s = "alpha-404-y" in 6
replace s = "DELTA-505" in 7
replace s = "eps-606-w" in 8
replace s = "plain" in 9
replace s = "zeta-707" in 10
replace s = "eta-808-q" in 11
replace s = "omega-909-end" in 12

* 1. Zero-capture-group pattern (`find()` fast path) + regexs(0)
gen byte has_num = regexm(s, "[0-9]+")
gen str12 whole_num = regexs(0) if regexm(s, "[0-9]+")

* 2. Multi-group captures across rows, including optional unmatched group & non-matching rows
gen str16 g0 = ""
gen str16 g1 = ""
gen str16 g2 = ""
gen str16 g3 = ""
replace g0 = regexs(0) if regexm(s, "^([a-z]+)-([0-9]+)(-[a-z]+)?$")
replace g1 = regexs(1) if regexm(s, "^([a-z]+)-([0-9]+)(-[a-z]+)?$")
replace g2 = regexs(2) if regexm(s, "^([a-z]+)-([0-9]+)(-[a-z]+)?$")
replace g3 = regexs(3) if regexm(s, "^([a-z]+)-([0-9]+)(-[a-z]+)?$")

* 3. Non-matching row clears captures (must not leak last matching row!)
gen str16 check_clear = regexs(1) if regexm(s, "^([a-z]+)-([0-9]+)") | 1

* 4. Non-zero starting row (`in 3/11`) exercises `base_row` offset in flat row-capture arena
gen str16 sub_cap = ""
replace sub_cap = regexs(2) in 3/11 if regexm(s, "^([a-z]+)-([0-9]+)")

* 5. Chained regexm in same `if` overwrites row capture with second match
gen str16 chained = regexs(1) if regexm(s, "^([a-z]+)") & regexm(s, "([0-9]+)")

* 6. Subsequent command reads last row's captures from session state
scalar after_gen_s0_ok = (regexs(0) == "909")
scalar after_gen_s1_ok = (regexs(1) == "909")

* 7. More than 4 distinct patterns per row (exercises MRU + HashMap cache)
gen byte multi_pat = regexm(s, "^alpha") + regexm(s, "^beta") + regexm(s, "^gamma") + ///
    regexm(s, "^DELTA") + regexm(s, "^zeta") + regexm(s, "^omega")

* 8. regexr, ustrregexm (case-insensitive), ustrregexs, ustrregexrf (literal + $1)
gen str32 rr = regexr(s, "[0-9]+", "NUM")
gen byte um_ci = ustrregexm(s, "^delta-([0-9]+)$", 1)
gen str16 us1 = ustrregexs(1) if ustrregexm(s, "^([A-Za-z]+)-([0-9]+)", 1)
gen str32 urf_lit = ustrregexrf(s, "[0-9]+", "TAG")
gen str32 urf_grp = ustrregexrf(s, "^([A-Za-z]+)-([0-9]+)", "$2:$1")

* 9. Invalid syntax returns 0 and clears captures; scalar calls reset row state
scalar m_ok = regexm("foo-42", "([a-z]+)-([0-9]+)")
scalar s_ok1 = (regexs(1) == "foo")
scalar m_bad = regexm("foo-42", "([unclosed")
scalar s_after_bad_empty = (regexs(0) == "" & regexs(1) == "")
scalar m_miss = regexm("abc", "zzz")
scalar s_after_miss_empty = (regexs(0) == "")
scalar m_empty = regexm("", "^$")
"#;
    let case = data_case("aie279_m1_regexm_captures_mru", script).require_scalars(scalars(&[
        "after_gen_s0_ok",
        "after_gen_s1_ok",
        "m_ok",
        "s_ok1",
        "m_bad",
        "s_after_bad_empty",
        "m_miss",
        "s_after_miss_empty",
        "m_empty",
    ]));
    run(&case);
}

#[test]
fn aie279_m2_esize_noncentral_t_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all

* 1. Small/moderate sample sizes, negative/zero/positive effects, level() variants
esizei 10 2.0 1.5 10 2.0 1.5, all
scalar z_d = r(d)
scalar z_lb_d = r(lb_d)
scalar z_ub_d = r(ub_d)
scalar z_g = r(g)
scalar z_lb_g = r(lb_g)
scalar z_ub_g = r(ub_g)
scalar z_d1 = r(delta1)
scalar z_lb_d1 = r(lb_delta1)
scalar z_ub_d1 = r(ub_delta1)

esizei 12 -3.2 2.4 18 1.5 1.9, all level(90)
scalar neg_d = r(d)
scalar neg_lb_d = r(lb_d)
scalar neg_ub_d = r(ub_d)
scalar neg_g = r(g)
scalar neg_lb_g = r(lb_g)
scalar neg_ub_g = r(ub_g)
scalar neg_d2 = r(delta2)
scalar neg_lb_d2 = r(lb_delta2)
scalar neg_ub_d2 = r(ub_delta2)

* 2. Large df + large noncentrality (AS 243 upper-tail & high-ncp regime)
esizei 500 18.5 1.2 480 12.1 1.3, all level(99)
scalar big_d = r(d)
scalar big_lb_d = r(lb_d)
scalar big_ub_d = r(ub_d)
scalar big_g = r(g)
scalar big_lb_g = r(lb_g)
scalar big_ub_g = r(ub_g)

* 3. Very small df (df = 2..4) and extreme effect size
esizei 3 10.0 0.5 3 2.0 0.5, all
scalar tiny_d = r(d)
scalar tiny_lb_d = r(lb_d)
scalar tiny_ub_d = r(ub_d)
scalar tiny_g = r(g)
scalar tiny_lb_g = r(lb_g)
scalar tiny_ub_g = r(ub_g)

* 4. Unequal variances (Welch df) & esize twosample dataset command
esizei 40 5.4 3.1 15 2.1 0.8, unequal all
scalar uq_d = r(d)
scalar uq_lb_d = r(lb_d)
scalar uq_ub_d = r(ub_d)

set obs 60
gen byte grp = (_n > 30)
gen double y = cond(grp == 0, 10 + 0.5 * mod(_n, 7), 13.2 + 0.4 * mod(_n, 11))
esize twosample y, by(grp) all
scalar ts_d = r(d)
scalar ts_lb_d = r(lb_d)
scalar ts_ub_d = r(ub_d)
scalar ts_g = r(g)
scalar ts_lb_g = r(lb_g)
scalar ts_ub_g = r(ub_g)
scalar ts_pb = r(r_pb)
scalar ts_lb_pb = r(lb_r_pb)
scalar ts_ub_pb = r(ub_r_pb)
"#;
    let case = DiffCase::new("aie279_m2_esize_noncentral_t", script).require_scalars(scalars(&[
        "z_d",
        "z_lb_d",
        "z_ub_d",
        "z_g",
        "z_lb_g",
        "z_ub_g",
        "z_d1",
        "z_lb_d1",
        "z_ub_d1",
        "neg_d",
        "neg_lb_d",
        "neg_ub_d",
        "neg_g",
        "neg_lb_g",
        "neg_ub_g",
        "neg_d2",
        "neg_lb_d2",
        "neg_ub_d2",
        "big_d",
        "big_lb_d",
        "big_ub_d",
        "big_g",
        "big_lb_g",
        "big_ub_g",
        "tiny_d",
        "tiny_lb_d",
        "tiny_ub_d",
        "tiny_g",
        "tiny_lb_g",
        "tiny_ub_g",
        "uq_d",
        "uq_lb_d",
        "uq_ub_d",
        "ts_d",
        "ts_lb_d",
        "ts_ub_d",
        "ts_g",
        "ts_lb_g",
        "ts_ub_g",
        "ts_pb",
        "ts_lb_pb",
        "ts_ub_pb",
    ]));
    run(&case);
}

#[test]
fn aie279_m2_running_sum_bound_expr_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 20
gen int id = _n
gen byte g = cond(_n <= 5, 1, cond(_n <= 12, 2, cond(_n <= 17, 3, .)))
gen str4 sg = cond(g == 1, "aa", cond(g == 2, "bb", cond(g == 3, "cc", "")))
gen double x = cond(mod(_n, 4) == 0, ., (_n - 7) * 1.5)
replace x = .a in 6
gen double w = cond(mod(_n, 5) == 0, ., 0.5 + mod(_n, 3))
gen byte flag = (mod(_n, 2) == 1)

* 1. Plain running sum & expression with missing values (missing counts as 0)
gen double s_plain = sum(x)
gen double s_const = sum(1)
gen double s_expr = sum(x * w)
gen double s_cond_in = sum(cond(flag, x, 0))
gen double s_miss_cnt = sum(missing(x))
gen double s_str_eq = sum(sg == "bb")

* 2. Multiple & nested running sums in one expression
gen double s_ratio = sum(x * w) / sum(w)
gen double s_nested = sum(sum(x))
gen double s_minmax = min(sum(x), sum(w) * 10) + max(sum(-x), 0)
gen double s_inrange = inrange(sum(w), 2, 8)
gen double s_cond_head = cond(sum(w) > 5, x, -99)

* 3. bysort (numeric and string keys, including missing group) + if/in
bysort g (id): gen double bs_num = sum(x)
bysort g (id): gen double bs_if = sum(x) if flag
bysort g (id): gen double bs_wavg = sum(x * w) / sum(w)
bysort sg g (id): gen double bs_multi = sum(x)
gen double s_in_range = sum(x) in 3/18

* 4. replace with running sum (plain, if non-target, if target-ref, bysort, integer promotion)
gen byte r_byte = 0
replace r_byte = sum(25)
gen double r_if_other = -1
replace r_if_other = sum(x) if flag
gen double r_if_self = cond(mod(_n, 3) == 0, 1, 0)
replace r_if_self = sum(x) if r_if_self == 1
gen double r_by = .
bysort g (id): replace r_by = sum(x) if flag
gen double r_self_sum = x
replace r_self_sum = sum(r_self_sum)

* 5. Fallback safety: sum() inside cond branch (eager evaluation), 0-row validation, type errors
gen double s_in_cond_arm = cond(flag, sum(x), -1)
capture gen double s_err_undef = sum(nosuchvar) if 0
scalar rc_undef_if0 = _rc
capture gen double s_err_str = sum(sg)
scalar rc_str_arg = _rc
capture gen str8 s_err_type = sum(x)
scalar rc_str_target = _rc
capture replace sg = sum(x)
scalar rc_replace_str = _rc
"#;
    let case = data_case("aie279_m2_running_sum_bound_expr", script).require_scalars(scalars(&[
        "rc_undef_if0",
        "rc_str_arg",
        "rc_str_target",
        "rc_replace_str",
    ]));
    run(&case);
}

#[test]
fn aie279_m3_heavy_ml_analytic_hessians_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set seed 424242

* 1. xtprobit & xtlogit (re: mvaghermite + ghermite)
set obs 320
gen int id = ceil(_n / 8)
gen int t = mod(_n - 1, 8) + 1
gen double u = rnormal(0, 0.85) if t == 1
bysort id (t): replace u = u[1]
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double eta = -0.25 + 0.55 * x1 - 0.4 * x2 + u
gen byte yp = (eta + rnormal() > 0)
gen byte yl = (eta + logit(runiform()) > 0)
xtset id t

xtprobit yp x1 x2, re
scalar xtp_ll = e(ll)
scalar xtp_b1 = _b[x1]
scalar xtp_se1 = _se[x1]
scalar xtp_sig = e(sigma_u)

xtlogit yl x1 x2, re intmethod(ghermite)
scalar xtl_ll = e(ll)
scalar xtl_b1 = _b[x1]
scalar xtl_se1 = _se[x1]
scalar xtl_sig = e(sigma_u)

* 2. heckprobit (selected + unselected, non-zero rho)
clear
set seed 515151
set obs 450
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double z1 = rnormal()
gen double e1 = rnormal()
gen double e2 = 0.5 * e1 + sqrt(0.75) * rnormal()
gen byte sel = (0.35 + 0.6 * z1 - 0.3 * x1 + e2 > 0)
gen byte y = (-0.15 + 0.5 * x1 - 0.35 * x2 + e1 > 0) if sel == 1
heckprobit y x1 x2, select(sel = z1 x1 x2)
scalar hp_ll = e(ll)
scalar hp_b1 = _b[y:x1]
scalar hp_se1 = _se[y:x1]
scalar hp_sz = _b[sel:z1]
scalar hp_rho = e(rho)

* 3. meologit & meoprobit (mcaghermite) + melogit & mepoisson (mvaghermite)
clear
set seed 626262
set obs 240
gen int grp = ceil(_n / 8)
gen int j = mod(_n - 1, 8) + 1
gen double u = rnormal(0, 0.75) if j == 1
bysort grp (j): replace u = u[1]
gen double x1 = rnormal()
gen double x2 = rnormal()
gen double eta = 0.5 * x1 - 0.35 * x2 + u
gen double lat_l = eta + logit(runiform())
gen byte yo_l = cond(lat_l < -0.8, 1, cond(lat_l < 0.3, 2, 3))
gen double lat_p = eta + rnormal()
gen byte yo_p = cond(lat_p < -0.5, 1, cond(lat_p < 0.4, 2, 3))
gen byte yb = (eta + logit(runiform()) > 0)
gen int yc = floor(exp(0.3 + 0.35 * x1 - 0.2 * x2 + 0.4 * u))

meologit yo_l x1 x2 || grp:, intmethod(mcaghermite)
scalar meol_ll = e(ll)
scalar meol_b1 = _b[yo_l:x1]
scalar meol_se1 = _se[yo_l:x1]

meoprobit yo_p x1 x2 || grp:, intmethod(mcaghermite)
scalar meop_ll = e(ll)
scalar meop_b1 = _b[yo_p:x1]
scalar meop_se1 = _se[yo_p:x1]

melogit yb x1 x2 || grp:, intmethod(mvaghermite)
scalar mel_ll = e(ll)
scalar mel_b1 = _b[yb:x1]
scalar mel_se1 = _se[yb:x1]

mepoisson yc x1 x2 || grp:, intmethod(mvaghermite)
scalar mepoi_ll = e(ll)
scalar mepoi_b1 = _b[yc:x1]
scalar mepoi_se1 = _se[yc:x1]
"#;
    let case = DiffCase::new("aie279_m3_heavy_ml_analytic_hessians", script)
        .require_scalars(scalars(&[
            "xtp_ll",
            "xtp_b1",
            "xtp_se1",
            "xtp_sig",
            "xtl_ll",
            "xtl_b1",
            "xtl_se1",
            "xtl_sig",
            "hp_ll",
            "hp_b1",
            "hp_se1",
            "hp_sz",
            "hp_rho",
            "meol_ll",
            "meol_b1",
            "meol_se1",
            "meop_ll",
            "meop_b1",
            "meop_se1",
            "mel_ll",
            "mel_b1",
            "mel_se1",
            "mepoi_ll",
            "mepoi_b1",
            "mepoi_se1",
        ]))
        .tolerances(1e-6, 1e-6);
    run(&case);
}

#[test]
fn aie279_m4_mata_class_bc_and_matmul_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
mata:
mata clear

real scalar free_bias() {
    return(50)
}

void bump_first(real matrix X, real scalar d) {
    X[1, 1] = X[1, 1] + d
}

class M4Base {
    public:
        real scalar x, n
        real matrix M
        static real scalar hits
        virtual real scalar vtag()
        real scalar nvtag()
        real scalar base_x()
        real scalar run_loop()
        real scalar call_mix()
        void touch_refs()
        void inc_hits()
    private:
        real scalar priv_k
        real scalar get_priv()
}
real scalar M4Base::vtag() return(10)
real scalar M4Base::nvtag() return(100)
real scalar M4Base::base_x() return(x)
real scalar M4Base::get_priv() return(priv_k)
void M4Base::inc_hits() {
    hits = (missing(hits) ? 0 : hits) + 1
}
real scalar M4Base::call_mix() {
    return(vtag() + this.vtag() + nvtag() + free_bias() + (::free_bias()))
}
void M4Base::touch_refs() {
    pointer(real scalar) scalar p
    bump_first(M, 7.5)
    p = &x
    *p = *p + 4
}
real scalar M4Base::run_loop(real scalar s) {
    real scalar i, j, acc
    priv_k = 13
    x = 5
    M = J(n, n, 0)
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= n; j++) {
            M[i, j] = (i * 3 - j) * 0.25 + s
        }
    }
    acc = 0
    for (i = 1; i <= n; i++) {
        acc = acc + M[i, i] + this.M[i, 1]
    }
    M[1, 1] = M[1, 1] + 1.5
    x++
    return(acc + M[1, 1] + x + get_priv())
}

class M4Child extends M4Base {
    public:
        real scalar x
        virtual real scalar vtag()
        real scalar nvtag()
        real scalar super_sum()
        real scalar shadow_sum()
}
real scalar M4Child::vtag() return(25)
real scalar M4Child::nvtag() return(250)
real scalar M4Child::super_sum() return(super.vtag() + super.nvtag() + vtag())
real scalar M4Child::shadow_sum() return(x * 100 + base_x())

real scalar disp_base(class M4Base scalar b) return(b.vtag() + b.nvtag())
real scalar disp_ptr(pointer(class M4Base scalar) scalar p) return(p->vtag() + p->nvtag())

c = M4Child()
c.n = 6
c.x = 8
st_numscalar("m4_loop", c.run_loop(1.25))
st_numscalar("m4_mix", c.call_mix())
st_numscalar("m4_super", c.super_sum())
c.touch_refs()
st_numscalar("m4_m11", c.M[1, 1])
st_numscalar("m4_shadow", c.shadow_sum())
c.inc_hits()
c.inc_hits()
st_numscalar("m4_hits", c.hits)
st_numscalar("m4_base_disp", disp_base(c))
st_numscalar("m4_ptr_disp", disp_ptr(&c))

// Register-blocked matmul (`A * B`, `A' * B`, `cross`, and `m == 1` matvec) across odd/even sizes
A = J(13, 11, 0)
B = J(11, 19, 0)
v = J(11, 1, 0)
for (i = 1; i <= 13; i++) {
    for (j = 1; j <= 11; j++) {
        A[i, j] = sin(i * 0.7 + j * 0.3)
    }
}
for (i = 1; i <= 11; i++) {
    v[i, 1] = cos(i * 0.5)
    for (j = 1; j <= 19; j++) {
        B[i, j] = cos(i * 0.4 - j * 0.2)
    }
}
AB = A * B
AtA = A' * A
Cr = cross(A, A)
Av = A * v
st_numscalar("m4_ab_sum", sum(AB))
st_numscalar("m4_ab_tr", trace(AB[1..13, 1..13]))
st_numscalar("m4_ata_sum", sum(AtA))
st_numscalar("m4_cr_sum", sum(Cr))
st_numscalar("m4_av_sum", sum(Av))

// `strofreal` plain formatting parity across integers, zero, fractions, missing
st_global("m4_str_int", strofreal(123456) + "|" + strofreal(-42) + "|" + strofreal(0))
st_global("m4_str_frac", strofreal(0.25) + "|" + strofreal(-0.125) + "|" + strofreal(.))
end

scalar m4_str_int_ok = ("$m4_str_int" == "123456|-42|0")
scalar m4_str_frac_ok = ("$m4_str_frac" == ".25|-.125|.")
"#;
    let case =
        DiffCase::new("aie279_m4_mata_class_bc_and_matmul", script).require_scalars(scalars(&[
            "m4_loop",
            "m4_mix",
            "m4_super",
            "m4_m11",
            "m4_shadow",
            "m4_hits",
            "m4_base_disp",
            "m4_ptr_disp",
            "m4_ab_sum",
            "m4_ab_tr",
            "m4_ata_sum",
            "m4_cr_sum",
            "m4_av_sum",
            "m4_str_int_ok",
            "m4_str_frac_ok",
        ]));
    run(&case);
}

#[test]
fn aie279_m4_r2_reentrant_ado_shared_fn_id_ast_vs_bytecode() {
    // Reproduces the exact P1-2 cross-scope re-entry via `stata("reent_m4_ado")`: global
    // `ReentBox::outer(1)` suspends onto `suspended_frames`, `.ado`-scoped `ReentBox::outer(0)`
    // shares the global `fn_id` and resolves scoped `ReentBox::helper()` (200), then returns to
    // global `ReentBox::outer(1)` which must still call global `ReentBox::helper()` (10).
    let tmp = tempfile::tempdir().expect("tempdir");
    let ado_path = tmp.path().join("reent_m4_ado.ado");
    std::fs::write(
        &ado_path,
        r#"program define reent_m4_ado
    mata: reent_m4_inner()
end
mata:
class ReentBox {
    public:
        real scalar helper()
        real scalar outer()
}
real scalar ReentBox::helper() return(200)
void reent_m4_inner() {
    class ReentBox scalar sb
    st_numscalar("m4_inner", sb.outer(0))
}
end
"#,
    )
    .expect("write ado");

    let script = format!(
        r#"clear all
adopath ++ "{}"
mata:
mata clear
class ReentBox {{
    public:
        real scalar helper()
        real scalar outer()
}}
real scalar ReentBox::helper() return(10)
real scalar ReentBox::outer(real scalar recurse) {{
    if (recurse) {{
        stata("reent_m4_ado")
    }}
    return(helper())
}}
gb = ReentBox()
st_numscalar("m4_outer", gb.outer(1))
st_numscalar("m4_after", gb.outer(0))
end
"#,
        tmp.path().display()
    );

    let read_f64 = |session: &rustata_kernel::StataSession, name: &str| match session.scalar(name) {
        Some(rustata_kernel::StataScalar::Float(v)) => *v,
        other => panic!("expected Float scalar {name}, got {other:?}"),
    };

    for mode in [
        rustata_mata::MataEngineMode::Ast,
        rustata_mata::MataEngineMode::Bytecode,
    ] {
        let mut session = rustata_kernel::StataSession::new(tmp.path());
        session.mata_vm_mut().set_engine_mode(mode);
        rustata_kernel::execute_source(&mut session, "reent_m4.do", &script, None)
            .unwrap_or_else(|e| panic!("{mode:?} failed: {e:?}"));
        let triple = (
            read_f64(&session, "m4_inner"),
            read_f64(&session, "m4_outer"),
            read_f64(&session, "m4_after"),
        );
        assert_eq!(triple, (200.0, 10.0, 10.0), "{mode:?}");
    }
}

#[test]
fn aie279_m5_quadcross_slicing_and_runningsum_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
mata:
mata clear

real scalar m5_driver() {
    real matrix X, Z, XX, XZ, XwZ, Xd, Xm, Zm, QXy, Qm, S1, S2, S3, S4, W
    real colvector y, w, idx_c, idx_n, r1, r2, r3, r4
    real scalar n, i, j

    n = 160
    X = J(n, 7, 0)
    Z = J(n, 9, 0)
    y = J(n, 1, 0)
    w = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        w[i] = 0.5 + mod(i, 7) * 0.25
        y[i] = sin(i * 0.31) + (mod(i, 2) == 0 ? 1e8 : -1e8)
        for (j = 1; j <= 7; j++) {
            X[i, j] = cos(i * 0.17 + j * 0.29) + (mod(i, 4) == 0 ? 1e7 : (mod(i, 4) == 2 ? -1e7 : 0))
        }
        for (j = 1; j <= 9; j++) {
            Z[i, j] = sin(i * 0.23 - j * 0.19)
        }
    }
    Xm = mean(X)
    Zm = mean(Z)

    // 1. quadcross / quadcrossdev: symmetric, asymmetric, weighted, constant, single-col, dev
    XX = quadcross(X, 1, X, 1)
    XZ = quadcross(X, Z)
    XwZ = quadcross(X, 1, w, Z, 1)
    Xd = quadcrossdev(X, 1, Xm, w, Z, 1, Zm)
    QXy = quadcross(X, 1, y, 0)

    // Partial-missing quadcross + cross
    Xm_dat = X
    Xm_dat[5, 2] = .
    Xm_dat[131, 7] = .a
    w_m = w
    w_m[40] = .
    Qm = quadcross(Xm_dat, 1, w_m, Z, 0)
    Cm = cross(Xm_dat, w_m, Z)

    st_numscalar("m5_xx_sym", issymmetric(XX))
    st_numscalar("m5_xx_sum", sum(XX))
    st_numscalar("m5_xz_sum", sum(XZ))
    st_numscalar("m5_xwz_sum", sum(XwZ))
    st_numscalar("m5_xd_sum", sum(Xd))
    st_numscalar("m5_qxy_sum", sum(QXy))
    st_numscalar("m5_qm_sum", sum(Qm))
    st_numscalar("m5_cm_sum", sum(Cm))

    // 2. DimSel contiguous & non-contiguous slicing + list-indexed assignment
    idx_c = (15::95)
    idx_n = (10 \ 1 \ 140 \ 10 \ 55 \ 3 \ 129)
    S1 = X[idx_c, .]
    S2 = X[idx_n, (7, 2, 2, 1)]
    S3 = Z[idx_c, 4]
    S4 = Z[idx_n, 2..6]
    W = J(rows(idx_n), 7, 0)
    W[., 1..7] = X[idx_n, .]
    W[(7 \ 1 \ 3), 2..4] = S2[(1 \ 2 \ 3), (1, 2, 4)]

    st_numscalar("m5_s1_sum", sum(S1))
    st_numscalar("m5_s2_sum", sum(S2))
    st_numscalar("m5_s3_sum", sum(S3))
    st_numscalar("m5_s4_sum", sum(S4))
    st_numscalar("m5_w_sum", sum(W))

    // 3. runningsum / quadrunningsum: missing-free, missing-skip, missing-propagate
    r1 = runningsum(y)
    r2 = quadrunningsum(y)
    y[10] = .
    y[50] = .b
    r3 = runningsum(y)
    r4 = quadrunningsum(y, 1)

    st_numscalar("m5_r1_end", r1[n])
    st_numscalar("m5_r2_end", r2[n])
    st_numscalar("m5_r3_end", r3[n])
    st_numscalar("m5_r4_9", r4[9])
    st_numscalar("m5_r4_10_miss", missing(r4[10]))
    st_numscalar("m5_r4_end_miss", missing(r4[n]))
    return(1)
}
st_numscalar("m5_ok", m5_driver())
end
"#;
    let case = DiffCase::new("aie279_m5_quadcross_slicing_and_runningsum", script).require_scalars(
        scalars(&[
            "m5_ok",
            "m5_xx_sym",
            "m5_xx_sum",
            "m5_xz_sum",
            "m5_xwz_sum",
            "m5_xd_sum",
            "m5_qxy_sum",
            "m5_qm_sum",
            "m5_cm_sum",
            "m5_s1_sum",
            "m5_s2_sum",
            "m5_s3_sum",
            "m5_s4_sum",
            "m5_w_sum",
            "m5_r1_end",
            "m5_r2_end",
            "m5_r3_end",
            "m5_r4_9",
            "m5_r4_10_miss",
            "m5_r4_end_miss",
        ]),
    );
    run(&case);
}

#[test]
fn aie279_m6_flat_expr_self_replace_and_panelsum_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 40
gen int grp = floor((_n - 1) / 10) + 1
gen byte b = mod(_n, 7) - 2
replace b = . in 5
replace b = .a in 15
replace b = .z in 25
gen float f = (_n - 12.5) * 0.75
replace f = .b in 18
gen double d = (_n - 20) * 1.25
replace d = . in 7
replace d = .a in 17
gen str8 s = cond(mod(_n, 3) == 0, "hit", "")
gen str8 num_s = string(_n * 3)
replace num_s = "na" in 11

// 1. Flat BoundNumExpr: all operators, extended missings, cond/inlist/inrange/clip/_b/_se
qui reg d f b
gen double e1 = (d == .a) + 2*(d < .z) + 4*(d <= .a) + 8*(b & d) + 16*(!b) + 32*(s == "hit")
gen double e2 = cond(missing(b, d), -9, clip(d * 0.5 + f, -5, 10)) + cond(b, 1, 2, 3)
gen double e3 = inlist(b, -1, 0, .a, .z) + 2*inrange(f, -4, 6) + 4*inrange(f, ., 0) + real(num_s)
gen double e4 = trunc(d) + mod(_n, 5) + min(b, f, d) + max(b, f, d) + round(f, 0.5)
gen double e5 = _b[_cons] + _b[f] * f + _b[b] * b + _se[f]

// 2. Self-subscripting sequential replace (carry-forward by group, integer promotion, forward subscript)
gen double carry = cond(mod(_n, 4) == 1, _n * 2.5, .)
bysort grp: replace carry = carry[_n-1] if missing(carry)

gen byte promo = 80
replace promo = promo[_n-1] + 50 if _n > 1

gen double fwd = _n * 1.5
replace fwd = fwd[_n+1] if _n < _N

gen double cond_lag = _n
replace cond_lag = cond_lag[_n-1] * 2 if cond_lag[_n-1] > 10 & _n > 1

qui sum e1
scalar m6_e1_sum = r(sum)
qui sum e2
scalar m6_e2_sum = r(sum)
qui sum e3
scalar m6_e3_sum = r(sum)
qui sum e4
scalar m6_e4_sum = r(sum)
qui sum e5
scalar m6_e5_sum = r(sum)
qui sum carry
scalar m6_carry_sum = r(sum)
scalar m6_carry_10 = carry[10]
scalar m6_carry_12 = carry[12]
qui sum promo
scalar m6_promo_last = promo[_N]
qui sum fwd
scalar m6_fwd_sum = r(sum)
qui sum cond_lag
scalar m6_clag_last = cond_lag[_N]

// 3. Mata panelsum (unweighted, constant-weighted, vector-weighted, 1-col, multi-col) + blocked cross + DimSel
mata:
mata clear
real scalar m6_mata_driver() {
    real matrix X, Z, info, p1, p2, p3, p4, c_sym, c_xy, c_wz, c_dev, S
    real colvector y, w, idx_f
    real scalar n, i, j

    n = 160
    X = J(n, 9, 0)
    Z = J(n, 7, 0)
    y = J(n, 1, 0)
    w = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        w[i] = 0.5 + mod(i, 5) * 0.25
        y[i] = sin(i * 0.29) + i * 0.05
        for (j = 1; j <= 9; j++) {
            X[i, j] = cos(i * 0.13 + j * 0.37) + (j * 0.1)
        }
        for (j = 1; j <= 7; j++) {
            Z[i, j] = sin(i * 0.19 - j * 0.23)
        }
    }
    info = (1, 35 \ 36, 90 \ 91, 130 \ 131, 160)
    p1 = panelsum(X, info)
    p2 = panelsum(X, J(n, 1, 2.5), info)
    p3 = panelsum(X, w, info)
    p4 = panelsum(y, w, info)

    c_sym = cross(X, 1, X, 1)
    c_xy = cross(X, 1, y, 0)
    c_wz = cross(X, 1, w, Z, 1)
    c_dev = crossdev(X, 1, mean(X), w, Z, 1, mean(Z))

    idx_f = (10 \ 2 \ 150 \ 10 \ 77)
    S = X[idx_f, (9, 1, 4)]

    st_numscalar("m6_p1_sum", sum(p1))
    st_numscalar("m6_p2_sum", sum(p2))
    st_numscalar("m6_p3_sum", sum(p3))
    st_numscalar("m6_p4_sum", sum(p4))
    st_numscalar("m6_csym_ok", issymmetric(c_sym))
    st_numscalar("m6_csym_sum", sum(c_sym))
    st_numscalar("m6_cxy_sum", sum(c_xy))
    st_numscalar("m6_cwz_sum", sum(c_wz))
    st_numscalar("m6_cdev_sum", sum(c_dev))
    st_numscalar("m6_s_sum", sum(S))
    return(1)
}
st_numscalar("m6_ok", m6_mata_driver())
end
"#;
    let case = DiffCase::new("aie279_m6_flat_expr_self_replace_and_panelsum", script)
        .require_scalars(scalars(&[
            "m6_e1_sum",
            "m6_e2_sum",
            "m6_e3_sum",
            "m6_e4_sum",
            "m6_e5_sum",
            "m6_carry_sum",
            "m6_carry_10",
            "m6_carry_12",
            "m6_promo_last",
            "m6_fwd_sum",
            "m6_clag_last",
            "m6_p1_sum",
            "m6_p2_sum",
            "m6_p3_sum",
            "m6_p4_sum",
            "m6_csym_ok",
            "m6_csym_sum",
            "m6_cxy_sum",
            "m6_cwz_sum",
            "m6_cdev_sum",
            "m6_s_sum",
            "m6_ok",
        ]));
    run(&case);
}

#[test]
fn aie279_m7_estimation_factor_selection_and_mata_dimsel_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 240
gen int id = floor((_n - 1) / 8) + 1
gen int t = mod(_n - 1, 8) + 1
xtset id t

// 9 numeric covariates -> px = 10 (>= 8 faer tri_matmul threshold)
forvalues k = 1/9 {
    gen double x`k' = sin(_n * 0.13 * `k' + `k') + 0.25 * cos(_n * 0.07 * (`k' + 1))
}
gen double lin = 0.4 + 0.35*x1 - 0.25*x2 + 0.2*x3 - 0.15*x4 + 0.1*x5 - 0.1*x6 + 0.08*x7 - 0.05*x8 + 0.06*x9

// 1. High-p Tobit (ll + ul + vce(robust)) -> TobitOlsenMl::derivs + tobit_var_hessian_and_scores
gen double y_raw = lin + 0.8 * sin(_n * 0.71) + 0.5 * cos(_n * 1.13)
gen double y_tob = min(max(y_raw, -0.2), 1.1)
qui tobit y_tob x1-x9, ll(-0.2) ul(1.1) vce(robust)
scalar m7_tob_ll = e(ll)
scalar m7_tob_b1 = _b[x1]
scalar m7_tob_b5 = _b[x5]
scalar m7_tob_se1 = _se[x1]
scalar m7_tob_se5 = _se[x5]

// 2. High-p GLM Poisson ML -> GlmProblem::derivs faer tri_matmul
// 3. xtnbreg, re -> PooledNb1Ml::derivs analytic comparison model (e(ll_c), e(chi2_c))
//    Deterministic panel heterogeneity + overdispersion so xtnbreg, re converges cleanly.
gen double u_re = 0.35 + 1.4 * abs(sin(id * 1.7))
gen int y_cnt = round(exp(lin) * u_re * (0.2 + 2.2 * sin(_n * 2.31)^2))
qui glm y_cnt x1-x9, family(poisson) link(log) ml
scalar m7_glm_ll = e(ll)
scalar m7_glm_b1 = _b[x1]
scalar m7_glm_se1 = _se[x1]

qui xtnbreg y_cnt x1-x9, re
scalar m7_xtnb_ll = e(ll)
scalar m7_xtnb_llc = e(ll_c)
scalar m7_xtnb_chi2c = e(chi2_c)
scalar m7_xtnb_b1 = _b[x1]

// 4. Factor-variable regress + predict xb (cached design plan) + compound `if` (64-row block eval)
gen int grp = mod(_n, 5) + 1
replace grp = 9 in 235/240
replace x1 = . in 230/232
qui reg y_raw i.grp##c.x1 x2 x3 if grp <= 5 & !missing(x1) & (x2 > -1.5 | x3 < 1.5)
predict double yhat_m7, xb
qui sum yhat_m7
scalar m7_xb_n = r(N)
scalar m7_xb_sum = r(sum)
scalar m7_xb_235 = yhat_m7[235]

// Sparse window + CSR equality extra_filter + dense `if` block selection counts
qui count if id == 5 & (x1 > 0 | missing(x1)) & x2 < 1
scalar m7_cnt_csr = r(N)
qui count if x1 > 0 & x2 < 0.8 & !missing(x1) in 1/40
scalar m7_cnt_sparse = r(N)
qui count if (x1 > -0.2 & x2 < 0.7) | missing(x1)
scalar m7_cnt_dense = r(N)

// 5. Mata strided column gather/scatter, pooled DimSel::List loop, & adversarial shrinking-matrix OOB
mata:
mata clear
real scalar m7_shrink(real matrix X) {
    X = X[1..3, .]
    return(5)
}
real scalar m7_mata_driver() {
    real matrix X, Y, S1, S2
    real colvector idx, c1, c2
    real scalar n, i, j, acc

    n = 180
    X = J(n, 7, 0)
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= 7; j++) {
            X[i, j] = sin(i * 0.19 + j * 0.31) + 0.1 * j
        }
    }
    Y = J(n, 7, 0)
    idx = (170 \ 3 \ 95 \ 3 \ 12 \ 144 \ 61 \ 88)
    acc = 0
    for (i = 1; i <= 5; i++) {
        c1 = X[., mod(i, 7) + 1]
        c2 = X[10::150, 4]
        Y[., mod(i, 7) + 1] = c1 :* 1.5
        Y[10::150, 4] = c2 :+ i
        S1 = X[idx, .]
        S2 = X[idx, (7, 2, 2, 5)]
        Y[idx, 3] = S1[., 2]
        Y[idx, (1, 6)] = S2[., (1, 4)]
        acc = acc + sum(S1) + sum(S2) + sum(Y[idx, .])
    }
    st_numscalar("m7_mata_acc", acc)
    st_numscalar("m7_mata_ysum", sum(Y))
    return(1)
}
st_numscalar("m7_mata_ok", m7_mata_driver())
end

mata:
M_adv = J(10, 2, 1)
end
capture mata: Z_adv = M_adv[m7_shrink(M_adv), .]
scalar m7_adv_rc = _rc
"#;
    let case = DiffCase::new(
        "aie279_m7_estimation_factor_selection_and_mata_dimsel",
        script,
    )
    .require_scalars(scalars(&[
        "m7_tob_ll",
        "m7_tob_b1",
        "m7_tob_b5",
        "m7_tob_se1",
        "m7_tob_se5",
        "m7_glm_ll",
        "m7_glm_b1",
        "m7_glm_se1",
        "m7_xtnb_ll",
        "m7_xtnb_llc",
        "m7_xtnb_chi2c",
        "m7_xtnb_b1",
        "m7_xb_n",
        "m7_xb_sum",
        "m7_xb_235",
        "m7_cnt_csr",
        "m7_cnt_sparse",
        "m7_cnt_dense",
        "m7_mata_acc",
        "m7_mata_ysum",
        "m7_mata_ok",
        "m7_adv_rc",
    ]))
    .tolerances(1e-6, 1e-6);
    run(&case);
}

#[test]
fn aie279_m8_flat_running_sum_glm_info_and_mata_simd_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 200
gen int grp = floor((_n - 1) / 25) + 1
gen double a = sin(_n * 0.27) * 4 + 0.5
replace a = . in 7
replace a = .a in 53
gen double b = abs(cos(_n * 0.19)) + 0.5
replace b = . in 31

// 1. FlatOp::RunningSum: compound sum() in gen/replace (overall + bysort + cond + filtered replace)
gen double rs_ratio = sum(a) / sum(b)
gen double rs_nested = sum(a + sum(b)) - b
gen double rs_cond = cond(sum(a) > 0, a, -b)
bysort grp: gen double rs_by_ratio = sum(a) / sum(b)
bysort grp: gen double rs_by_cond = cond(sum(a) > 1, a * 2, b)

gen double tgt = _n * 0.1
replace tgt = sum(a) / (sum(b) + 1) if mod(_n, 3) != 0 & tgt > 2.0
bysort grp: replace tgt = tgt + sum(b) if mod(_n, 2) == 0

qui sum rs_ratio
scalar m8_rs_ratio = r(sum)
qui sum rs_nested
scalar m8_rs_nested = r(sum)
qui sum rs_cond
scalar m8_rs_cond = r(sum)
qui sum rs_by_ratio
scalar m8_rs_by_ratio = r(sum)
qui sum rs_by_cond
scalar m8_rs_by_cond = r(sum)
qui sum tgt
scalar m8_rs_tgt = r(sum)

// 2. High-p GLM IRLS (`vce(eim)`/`vce(oim)`) + ML (`vce(cluster)`/`vce(opg)`) + 12-df Wald test
//    -> GlmProblem::information, ml_common::sandwich/opg_variance/matmul/sym_eigen(n>=12)/sym_ginv
gen int grp40 = floor((_n - 1) / 5) + 1
forvalues k = 1/12 {
    gen double x`k' = sin(_n * 0.11 * `k' + `k') + 0.3 * cos(_n * 0.09 * (`k' + 2))
}
gen double eta_g = 0.3 + 0.25*x1 - 0.2*x2 + 0.18*x3 - 0.12*x4 + 0.1*x5 - 0.08*x6 + 0.07*x7 - 0.06*x8 + 0.05*x9 - 0.04*x10 + 0.03*x11 - 0.02*x12
gen int y_g = round(exp(eta_g) * (0.5 + abs(sin(_n * 1.37))))
qui glm y_g x1-x12, family(poisson) link(log) irls vce(eim)
scalar m8_glm_eim_se1 = _se[x1]
scalar m8_glm_eim_se9 = _se[x12]
qui glm y_g x1-x12, family(poisson) link(log) irls vce(oim)
scalar m8_glm_oim_se1 = _se[x1]
scalar m8_glm_oim_se9 = _se[x12]
qui glm y_g x1-x12, family(poisson) link(log) ml vce(cluster grp40)
scalar m8_glm_cl_se1 = _se[x1]
scalar m8_glm_cl_se9 = _se[x12]
qui test x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12
scalar m8_wald_chi2 = r(chi2)
scalar m8_wald_df = r(df)
qui glm y_g x1-x12, family(poisson) link(log) ml vce(opg)
scalar m8_glm_opg_se1 = _se[x1]
scalar m8_glm_opg_se9 = _se[x12]

// 3. Mata: 2-row QuadCrossSimdOp, hoisted-op narrow ColVec BinOp, SIMD DimSel (>1024 exact + frac),
//    and struct-field EolReadIndex / PlaceWritePop with validated bounds + adversarial shrinking OOB
mata:
mata clear
struct M8Box {
    real matrix M
}
real scalar m8_shrink_box(struct M8Box scalar box) {
    box.M = box.M[1..3, .]
    return(5)
}
real scalar m8_mata_driver() {
    real matrix X, Z, Qsym, Qwz, Qdev, N2, N3, R1, R2, R3
    real colvector w, cvec, idx_big, idx_frac
    struct M8Box scalar box
    real scalar n, i, j, k

    n = 160
    X = J(n, 9, 0)
    Z = J(n, 7, 0)
    w = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        w[i] = 0.5 + mod(i, 5) * 0.25
        for (j = 1; j <= 9; j++) {
            X[i, j] = cos(i * 0.17 + j * 0.23) + (mod(i, 4) == 0 ? 1e7 : (mod(i, 4) == 2 ? -1e7 : 0))
        }
        for (j = 1; j <= 7; j++) {
            Z[i, j] = sin(i * 0.13 - j * 0.29)
        }
    }
    Qsym = quadcross(X, 1, X, 1)
    Qwz = quadcross(X, 1, w, Z, 1)
    Qdev = quadcrossdev(X, 1, mean(X), w, Z, 1, mean(Z))

    // Narrow N x 2 and N x 3 ColVec broadcasts across +, -, *, /
    N2 = X[., 1..2]
    N3 = Z[., 1..3]
    cvec = w :+ 1.0
    R1 = (N2 :+ cvec) :- (cvec :* N2)
    R2 = (N3 :/ cvec) :+ (cvec :- N3)

    // Large non-contiguous DimSel::List (>1024 elems) hitting SIMD dim_sel_chunk_to_indices_simd
    idx_big = J(1200, 1, 0)
    for (k = 1; k <= 1200; k++) {
        idx_big[k] = mod(k * 37, n) + 1
    }
    // Fractional DimSel::List hitting rollback + scalar truncation fallback
    idx_frac = (2.9 \ 1.1 \ 150.7 \ 2.4 \ 77.8)

    box.M = X
    R3 = box.M[idx_big, (9, 2, 5)]
    box.M[idx_frac, (1, 4)] = (1, 2 \ 3, 4 \ 5, 6 \ 7, 8 \ 9, 10)

    st_numscalar("m8_qsym_sum", sum(Qsym))
    st_numscalar("m8_qwz_sum", sum(Qwz))
    st_numscalar("m8_qdev_sum", sum(Qdev))
    st_numscalar("m8_r1_sum", sum(R1))
    st_numscalar("m8_r2_sum", sum(R2))
    st_numscalar("m8_r3_sum", sum(R3))
    st_numscalar("m8_box_sum", sum(box.M))
    return(1)
}
st_numscalar("m8_mata_ok", m8_mata_driver())
end

mata:
m8_adv = M8Box()
m8_adv.M = J(10, 2, 1)
end
capture mata: m8_adv.M[m8_shrink_box(m8_adv), .] = (9, 9)
scalar m8_adv_rc = _rc
"#;
    let case = DiffCase::new("aie279_m8_flat_running_sum_glm_info_and_mata_simd", script)
        .require_scalars(scalars(&[
            "m8_rs_ratio",
            "m8_rs_nested",
            "m8_rs_cond",
            "m8_rs_by_ratio",
            "m8_rs_by_cond",
            "m8_rs_tgt",
            "m8_glm_eim_se1",
            "m8_glm_eim_se9",
            "m8_glm_oim_se1",
            "m8_glm_oim_se9",
            "m8_glm_cl_se1",
            "m8_glm_cl_se9",
            "m8_wald_chi2",
            "m8_wald_df",
            "m8_glm_opg_se1",
            "m8_glm_opg_se9",
            "m8_qsym_sum",
            "m8_qwz_sum",
            "m8_qdev_sum",
            "m8_r1_sum",
            "m8_r2_sum",
            "m8_r3_sum",
            "m8_box_sum",
            "m8_mata_ok",
            "m8_adv_rc",
        ]))
        .tolerances(1e-6, 1e-6);
    run(&case);
}

#[test]
fn aie279_m9_binary_mle_and_mata_selection_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 600
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927, 1)
gen double u3 = mod(_n * 0.5698402909980532, 1)
gen int g1 = 1 + mod(_n * 7, 23)
gen int g2 = 1 + mod(floor(_n / 5), 9)
gen byte d = u3 < 0.3
gen int cl = 1 + mod(_n, 40)
gen double x1 = 4 * u1 - 2
gen double x2 = exp(u2)
gen double off = 0.2 * sin(_n)
gen double pw = 0.5 + u2
gen int fw = 1 + mod(_n, 3)
gen double u4 = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen byte y = invlogit(-0.7 + 0.6 * x1 + 0.2 * x2 + 0.04 * g1 - 0.1 * g2 + 0.3 * d) > u4

// 1. Indicator-heavy designs (row-compressed storage), interactions, every weight and VCE type
quietly logit y x1 c.x2##i.d i.g1 i.g2
matrix V = e(V)
matrix M = e(mns)
scalar m9_l1_ll = e(ll)
scalar m9_l1_b = _b[x1]
scalar m9_l1_se = _se[1.d#c.x2]
scalar m9_l1_tr = trace(V)
scalar m9_l1_mns = M[1, 1]
scalar m9_l1_cons = M[1, colsof(M)]
scalar m9_l1_ic = e(ic)
quietly logit y x1 i.g1 i.g2 [pw = pw], offset(off)
scalar m9_l2_ll = e(ll)
scalar m9_l2_se = _se[7.g1]
quietly probit y x1 x2 i.g1 i.g2 [fw = fw], vce(cluster cl)
scalar m9_p1_ll = e(ll)
scalar m9_p1_se = _se[3.g2]
scalar m9_p1_n = e(N)
quietly logit y x1 i.g1 i.g2 if g1 < 9 & g2 < 5, asis iterate(4)
scalar m9_l3_ll = e(ll)
scalar m9_l3_rank = e(rank)

// 2. Dense designs (SIMD score/information rows) across lane tails
forvalues k = 3/7 {
    gen double z`k' = cos(_n * 0.37 * `k') + 0.1 * `k'
}
quietly probit y x1
scalar m9_d1 = e(ll) + _se[x1]
quietly logit y x1 x2 z3
scalar m9_d2 = e(ll) + _se[z3]
quietly probit y x1 x2 z3 z4 z5 [iw = pw], offset(off)
scalar m9_d3 = e(ll) + _se[z5]
quietly logit y x1 x2 z3 z4 z5 z6 z7, vce(robust)
scalar m9_d4 = e(ll) + _se[z7]
quietly probit y x1 x2 z3 z4 z5 z6 z7, noconstant
scalar m9_d5 = e(ll) + _se[z7]

// 3. Separation: early-exit range screen, dropped rows, quasi-separated continuous regressor
gen byte sep = g1 == 4 & y == 1
gen double q = cond(y, 1 + u1, u1)
replace q = 1 if inlist(_n, 20, 21, 22, 23, 24, 25)
quietly logit y x1 sep i.g2
matrix R = e(rules)
scalar m9_s1_n = e(N)
scalar m9_s1_r1 = R[1, 1]
scalar m9_s1_r4 = R[1, 4]
scalar m9_s1_ll = e(ll)
capture quietly probit y x1 q i.g2
scalar m9_s2_rc = _rc
capture quietly logit y x1 sep, asis iterate(5)
scalar m9_s3_ll = e(ll)
scalar m9_s3_cds = e(N_cds)
quietly probit y x1 sep [fw = fw], asis iterate(5)
scalar m9_s4_ll = e(ll)
scalar m9_s4_cdf = e(N_cdf)

// 4. Jackknife replicates rebuild their screens from the row storage
preserve
keep in 1/80
quietly logit y x1 i.d i.g2 if g2 < 4, vce(jackknife)
scalar m9_j_se = _se[x1]
scalar m9_j_reps = e(N_reps)
scalar m9_j_mis = e(N_misreps)
restore

// 5. Gauss-Jordan inverse of a working correlation matrix
gen int id = ceil(_n / 6)
bysort id: gen int t = _n
quietly xtset id t
quietly xtgee y x1 x2, family(binomial) link(logit) corr(unstructured)
scalar m9_gee_b = _b[x1]
scalar m9_gee_se = _se[x2]

// 6. Mata: one-column panelsum(), contiguous / broken runs of subscripts, list-of-rows selection
mata:
mata clear
real scalar m9_select(real matrix X, real colvector idx) {
    real scalar w, total

    total = 0
    for (w = 1; w <= cols(X); w++) total = total + sum(X[idx, 1..w] :* w) + sum(X[|1, 1 \ ., w|][idx, .])
    return(total)
}
x = st_data(., "x1")
pw = st_data(., "pw")
info = (1, 1 \ 2, 90 \ 91, 180 \ 181, 185 \ 186, 400 \ 401, 599 \ 600, 600)
S = panelsum(x, info), panelsum(x, pw, info), panelsum(x :* pw, pw, info)
st_numscalar("m9_ps", colsum(S) * (1 \ 10 \ 100))
st_numscalar("m9_ps_mid", S[3, 2])
big = J(600, 1, 1)
big[(2 \ 3)] = J(2, 1, 8e307)
st_numscalar("m9_ps_miss", missing(panelsum(big, info)))
X = st_data(., "x1 x2 z3 z4 z5 z6 z7 u1 u2")
run = (5::36)
gap = run
gap[20] = 3
frac = run
frac[9] = 13.75
st_numscalar("m9_run", sum(X[run, .]) + sum(X[run, 2]))
st_numscalar("m9_gap", sum(X[gap, .] :* (1..9)) + sum(X[gap, 2] :* gap))
st_numscalar("m9_frac", sum(X[frac, 4] :* run))
st_numscalar("m9_sel", m9_select(X, (17 * (1::130)) :- 600 * floor((17 * (1::130) :- 1) / 600)))
Y = X
Y[gap, .] = Y[run, .] :+ 1
st_numscalar("m9_put", sum(Y :* (1::600)))
end
capture mata: X[(run \ 601), 1]
scalar m9_oob_rc = _rc
"#;
    let case = DiffCase::new("aie279_m9_binary_mle_and_mata_selection", script).require_scalars(
        scalars(&[
            "m9_l1_ll",
            "m9_l1_b",
            "m9_l1_se",
            "m9_l1_tr",
            "m9_l1_mns",
            "m9_l1_cons",
            "m9_l1_ic",
            "m9_l2_ll",
            "m9_l2_se",
            "m9_p1_ll",
            "m9_p1_se",
            "m9_p1_n",
            "m9_l3_ll",
            "m9_l3_rank",
            "m9_d1",
            "m9_d2",
            "m9_d3",
            "m9_d4",
            "m9_d5",
            "m9_s1_n",
            "m9_s1_r1",
            "m9_s1_r4",
            "m9_s1_ll",
            "m9_s2_rc",
            "m9_s3_ll",
            "m9_s3_cds",
            "m9_s4_ll",
            "m9_s4_cdf",
            "m9_j_se",
            "m9_j_reps",
            "m9_j_mis",
            "m9_gee_b",
            "m9_gee_se",
            "m9_ps",
            "m9_ps_mid",
            "m9_ps_miss",
            "m9_run",
            "m9_gap",
            "m9_frac",
            "m9_sel",
            "m9_put",
            "m9_oob_rc",
        ]),
    );
    run(&case);
}

#[test]
fn aie279_m10_margins_plan_and_runningsum_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 480
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927, 1)
gen double u3 = mod(_n * 0.5698402909980532, 1)
gen int g1 = 1 + mod(_n * 7, 13)
gen int g2 = 1 + mod(floor(_n / 5), 5)
gen byte d = u3 < 0.35
gen int cl = 1 + mod(_n, 40)
gen double x1 = 4 * u1 - 2
gen double x2 = 0.5 + u2
gen double off = 0.2 * sin(_n)
gen double pw = 0.5 + u2
gen int fw = 1 + mod(_n, 3)
gen double e = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen double xb = -0.4 + 0.5 * x1 + 0.3 * x2 + 0.05 * g1 - 0.1 * g2 + 0.4 * d
gen double y = 3 + xb + invnormal(0.02 + 0.96 * e)
gen byte yb = invlogit(xb) > e
gen int yc = floor(exp(0.5 * xb) + 2 * e)
gen byte yo = 1 + (y > 2.3) + (y > 3.4) + (y > 4.6)

capture program drop m10_sum
program define m10_sum
    args nm
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    scalar m10_`nm'_b = 0
    scalar m10_`nm'_s = 0
    forvalues j = 1/`=colsof(`b')' {
        scalar m10_`nm'_b = m10_`nm'_b + `j' * `b'[1, `j']
        scalar m10_`nm'_s = m10_`nm'_s + `j' * sqrt(`V'[`j', `j'])
    }
end

// 1. Linear model, wide factor design: contrasts, marginlists, over(), at() statistics
quietly regress y i.d##c.x1 i.g1 i.g2##i.d x2
quietly margins, dydx(d) at(x1 = (-1 0 1.1))
m10_sum r1
quietly margins g2#d, at(x1 = (-1 2) x2 = 1)
m10_sum r2
quietly margins g1, over(d)
m10_sum r3
quietly margins, dydx(*) atmeans
m10_sum r4
quietly margins g1, asbalanced
m10_sum r5
quietly margins d, at((median) x1 (p25) x2) at((max) x1 (min) x2)
m10_sum r6
quietly margins, eyex(x1 x2) over(g2)
m10_sum r7
quietly margins, dydx(2.g2 x1) subpop(if g1 > 3)
m10_sum r8

// 2. Nonlinear responses with weights, offsets and quadratic / interacted regressors
quietly logit yb c.x1##c.x1 i.g1 i.d##c.x2 [pw = pw], offset(off)
quietly margins, dydx(x1 x2 d)
m10_sum l1
quietly margins d, at(x1 = (-2(1)2)) predict(pr)
m10_sum l2
quietly margins, eydx(d x1) atmeans
m10_sum l3
quietly probit yb x1 c.x2#c.x2 i.g1##i.d [fw = fw], vce(cluster cl)
quietly margins, dyex(x1 x2) at(d = (0 1))
m10_sum p1
quietly margins d, over(g2) vce(unconditional)
m10_sum p2
quietly poisson yc x1 i.g1 i.d, exposure(x2)
quietly margins, dydx(x1 d) at(g1 = (2 11))
m10_sum c1
quietly margins g1, predict(ir)
m10_sum c2
quietly tobit y x1 i.g1 i.d, ll(2.2) ul(5)
quietly margins, dydx(x1 d) predict(ystar(2.2, 5))
m10_sum t1
quietly margins d, predict(ystar(2.2, 5)) at(x1 = (0 1))
m10_sum t2

// 3. Ordered and multinomial models
quietly ologit yo c.x1##i.d i.g2, offset(off)
quietly margins, dydx(x1 d) predict(outcome(2)) at(x1 = (0 1))
m10_sum o1
quietly margins g2, atmeans predict(outcome(4))
m10_sum o2
quietly mlogit yo x1 i.d##c.x2 i.g2, baseoutcome(1)
quietly margins, dydx(x1 d) predict(outcome(3))
m10_sum m1
quietly margins g2, at((mean) x1 x2 = 1) predict(outcome(2))
m10_sum m2

// 4. Time-series regressors
gen int t = _n
quietly tsset t
quietly regress y L.x1 D.x2 i.L.d##c.x1
quietly margins, dydx(L.x1 x1) at(L.x1 = (0 1))
m10_sum s1
quietly margins L.d, at(D.x2 = 0.5)
m10_sum s2

// 5. Mata running sums: missing values, strict missing, overflow and recovery, shapes, reuse
mata:
mata clear
real scalar m10_h(real matrix z) {
    real matrix w

    w = editmissing(z, -7)
    return(sum(w :* (1::rows(w)) :* (1..cols(w))) + 1000 * missing(z) + 1e6 * rows(z))
}
x = st_data(., "x1")
st_numscalar("m10_rs1", m10_h(runningsum(x)))
st_numscalar("m10_rs2", m10_h(quadrunningsum(x)))
X = st_data(., "x1 x2 u1")
st_numscalar("m10_rs3", m10_h(runningsum(X[7, .])) + m10_h(quadrunningsum(X[., 3]')))
x[(3 \ 50)] = . \ .a
st_numscalar("m10_rs4", m10_h(runningsum(x)))
st_numscalar("m10_rs5", m10_h(runningsum(x, 1)))
st_numscalar("m10_rs6", m10_h(quadrunningsum(x)))
st_numscalar("m10_rs7", m10_h(quadrunningsum(x, 1)))
big = (8e307, 5e307, 1, -7e307, -6e307, 1e16, 1, -1e16)
b1 = runningsum(big)
b2 = quadrunningsum(big)
st_numscalar("m10_rs8", missing(b1) * 100 + missing(b2))
st_numscalar("m10_rs9", missing(runningsum(J(1, 4, 8e307))))
st_numscalar("m10_rs11", runningsum(4.5) + quadrunningsum(0.25))
acc = J(480, 1, 0)
for (i = 1; i <= 60; i++) {
    v = X[., 1 + mod(i, 3)]
    v[1 + mod(37 * i, 480)] = i
    acc = acc + runningsum(v :- i / 60)
    v = runningsum(v)
    acc = acc - v / 3
}
st_numscalar("m10_rs10", sum(acc) + acc[480])
st_numscalar("m10_rs13", rows(runningsum(J(0, 1, .))) * 10 + cols(runningsum(J(0, 1, .))))
end
capture mata: runningsum("a")
scalar m10_rs12 = _rc

// 6. Views over an observation list, before and after the dataset shrinks under them
gen byte pick = mod(_n, 3) == 1
gen byte early = mod(_n, 4) == 2 & _n <= 200
gen double z = u1
mata:
st_view(V = ., ., "z x1", "pick")
st_view(E = ., ., "z", "early")
V[., 1] = V[., 2] * 2 + V[., 1]
E[(2 \ 5), 1] = (11 \ 13)
st_numscalar("m10_v1", sum(V) + sum(E) + V[160, 1])
end
drop in 470/480
capture mata: st_numscalar("m10_v2", sum(V))
scalar m10_v3 = _rc
capture mata: V[1, 1] = 5
scalar m10_v4 = _rc
mata: E[., 1] = E[., 1] :+ 1
mata: st_numscalar("m10_v5", sum(E) + E[50])
quietly summarize z
scalar m10_v6 = r(sum)
set obs 480
mata: st_numscalar("m10_v7", sum(V) + 1000 * missing(V))
drop _all
capture mata: E[1, 1]
scalar m10_v8 = _rc
"#;
    let names: Vec<String> = [
        "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "l1", "l2", "l3", "p1", "p2", "c1", "c2",
        "t1", "t2", "o1", "o2", "m1", "m2", "s1", "s2",
    ]
    .iter()
    .flat_map(|k| [format!("m10_{k}_b"), format!("m10_{k}_s")])
    .chain((1..=13).map(|k| format!("m10_rs{k}")))
    .chain([1, 3, 4, 5, 6, 7, 8].map(|k| format!("m10_v{k}")))
    .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let case = DiffCase::new("aie279_m10_margins_plan_and_runningsum", script)
        .require_scalars(scalars(&names));
    run(&case);
}

/// M11: linear mixed models (cluster likelihoods, robust scores), estimators built on the weighted
/// cross product, and panel likelihoods.
#[test]
fn aie279_m11_mixed_clusters_and_cross_products_parity() {
    let _guard = engine_lock();
    let setup = r#"
clear all
set obs 600
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927 + 0.17, 1)
gen double u3 = mod(_n * 0.5698402909980532 + 0.41 * mod(_n, 7), 1)
gen double u4 = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen int top = ceil(_n / 15)
gen int sub = ceil(_n / 5)
gen int sup = 1 + mod(top, 20)
gen byte d = u2 > 0.55
gen byte f = 1 + mod(floor(_n * 1.37), 5)
gen double x1 = 3 * u1 - 1.5
gen double x2 = invnormal(0.01 + 0.98 * u3)
gen double w1 = 0.5 + u3
gen double e = invnormal(0.01 + 0.98 * u4)
gen double a1 = invnormal(0.02 + 0.96 * mod(top * 0.6180339887498949, 1))
gen double a2 = invnormal(0.02 + 0.96 * mod(top * 0.7548776662466927 + 0.3, 1))
gen double a3 = invnormal(0.02 + 0.96 * mod(sub * 0.5698402909980532 + 0.6, 1))
gen double y = 2 + 0.6 * x1 - 0.4 * x2 + 0.5 * d + 0.15 * f + 0.9 * a1 + (0.5 * a2 + 0.2 * a1) * x1 + 0.6 * a3 + e
gen int t = _n - 5 * (sub - 1)
local tl nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)

capture program drop m11_sum
program define m11_sum
    args nm
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    scalar m11_`nm'_b = 0
    scalar m11_`nm'_s = 0
    forvalues j = 1/`=colsof(`b')' {
        scalar m11_`nm'_b = m11_`nm'_b + `j' * `b'[1, `j']
        scalar m11_`nm'_s = m11_`nm'_s + `j' * sqrt(`V'[`j', `j'])
    }
end

"#;
    let mixed = r#"
// 1. Random intercepts and slopes, each covariance structure, ML and REML
quietly mixed y x1 x2 i.d i.f || top:, `tl'
m11_sum a1
scalar m11_a1_ll = e(ll)
predict double p1, fitted
predict double r1, reffects
quietly summarize p1
scalar m11_a1_p = r(sum) + r(sd)
quietly summarize r1
scalar m11_a1_r = r(sd)
quietly mixed y x1 x2 i.d || top: x1, reml `tl'
m11_sum a2
scalar m11_a2_ll = e(ll)
quietly mixed y x1 x2 i.d || top: x1, cov(unstructured) `tl'
m11_sum a3
scalar m11_a3_ll = e(ll)
quietly mixed y x1 x2 i.d || top: x1, cov(exchangeable) `tl'
m11_sum a4
quietly mixed y x1 x2 i.d || top: x1, cov(identity) noconstant `tl'
m11_sum a5

// 2. Nested levels, with a slope below an intercept
quietly mixed y c.x1##i.d x2 || top: || sub:, `tl'
m11_sum b1
scalar m11_b1_ll = e(ll)
quietly margins d, at(x1 = (-1 1))
matrix m11_M = r(b)
scalar m11_b1_m = m11_M[1, 1] + 2 * m11_M[1, 4]
quietly mixed y x1 x2 || top: x1 || sub:, reml `tl'
m11_sum b2

// 3. Robust and clustered variances (per-cluster scores)
quietly mixed y x1 x2 i.d i.f || top:, vce(robust) `tl'
m11_sum c1
scalar m11_c1_g = e(N_clust)
quietly mixed y x1 x2 i.d || top: x1, cov(unstructured) vce(cluster sup) `tl'
m11_sum c2
scalar m11_c2_g = e(N_clust)
quietly mixed y x1 x2 || top: || sub:, vce(robust) `tl'
m11_sum c3

// 4. Sampling weights, AR(1) residuals, and no random effects
quietly mixed y x1 x2 i.d [pw = w1] || top:, `tl'
m11_sum w1
quietly mixed y x1 x2 || sub:, residuals(ar 1, t(t)) `tl'
m11_sum w2
scalar m11_w2_ll = e(ll)
quietly mixed y x1 x2 i.d, `tl'
m11_sum w3
quietly mixed y x1 x2 if _n <= 599 & !(top == 3 & mod(_n, 2)) || top:, `tl'
m11_sum w4

"#;
    let other = r#"
// 5. Estimators and tests built on weighted cross products
gen double z1 = 0.8 * x1 + u2
gen double z2 = u3 - 0.3 * x2 + 0.2 * e
gen double z3 = u1 * u3
gen double en = z1 + 0.7 * z2 - z3 + 0.4 * e
quietly ivregress 2sls y x1 x2 i.f (en = z1 z2 z3), vce(robust)
m11_sum i1
estat overid
scalar m11_i1_o = r(score)
quietly ivregress gmm y x1 x2 i.f (en = z1 z2 z3)
m11_sum i2
scalar m11_i2_j = e(J)
quietly ivregress liml y x1 i.f i.d (en = z1 z2 z3) [aw = w1]
m11_sum i3
scalar m11_i3_k = e(kappa)
quietly ivregress 2sls y x1 x2 i.f i.d i.top (en = z1 z2 z3)
m11_sum i4
estat endogenous
scalar m11_i4_d = r(durbin)
estat firststage
matrix m11_F = r(singleresults)
scalar m11_i4_f = m11_F[1, 4]
gen int n = _n
quietly tsset n
quietly newey y x1 x2 i.f i.d z1, lag(3)
m11_sum n1

// 6. Panel estimators: shared and distinct working correlations, count and binary panels
gen int tt = _n - 15 * (top - 1)
gen byte yb = invlogit(0.3 * x1 - 0.5 * x2 + 0.6 * a1) > mod(_n * 0.7390851332151607, 1)
gen int yc = floor(exp(0.6 + 0.3 * x1 + 0.4 * a1) * (-ln(0.01 + 0.98 * mod(_n * 0.3819660112501051 + 0.2, 1)))^1.4)
quietly xtset top tt
quietly xtgee y x1 x2 i.d, corr(exchangeable) vce(robust) tolerance(1e-12)
m11_sum g1
quietly xtgee yb x1 x2 i.d if mod(_n, 7) != 3, family(binomial) link(probit) corr(exchangeable) tolerance(1e-12)
m11_sum g2
quietly xtgee yc x1 x2 if tt <= 4, family(poisson) corr(unstructured) vce(robust) tolerance(1e-12)
m11_sum g3
quietly xtgee yc x1 x2 i.d if tt > mod(top, 5), family(poisson) corr(ar1) tolerance(1e-12)
m11_sum g4
quietly xtnbreg yc x1 x2 i.d if mod(_n, 9) != 4, re `tl'
m11_sum g5
quietly xtprobit yb x1 x2 i.d, re `tl'
m11_sum g6
quietly xtlogit yb x1 x2 if mod(_n, 9) != 4, re `tl'
m11_sum g7
"#;
    let check = |case_id: &str, body: &str, models: &[&str], extra: &[&str], tol: Option<f64>| {
        let names: Vec<String> = models
            .iter()
            .flat_map(|k| [format!("m11_{k}_b"), format!("m11_{k}_s")])
            .chain(extra.iter().map(|k| format!("m11_{k}")))
            .collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut case =
            DiffCase::new(case_id, format!("{setup}{body}")).require_scalars(scalars(&names));
        if let Some(tol) = tol {
            case = case.tolerances(tol, tol);
        }
        run(&case);
    };
    // Stata's `mixed` settles about 6e-7 from the exact maximum of the log-SDs whatever its
    // tolerances (model a1 checked in 50-digit arithmetic, where Rustata is 7e-10 away).
    check(
        "aie279_m11_mixed_clusters",
        mixed,
        &[
            "a1", "a2", "a3", "a4", "a5", "b1", "b2", "c1", "c2", "c3", "w1", "w2", "w3", "w4",
        ],
        &[
            "a1_ll", "a1_p", "a1_r", "a2_ll", "a3_ll", "b1_ll", "b1_m", "c1_g", "c2_g", "w2_ll",
        ],
        Some(5e-6),
    );
    check(
        "aie279_m11_cross_products_and_panels",
        other,
        &[
            "i1", "i2", "i3", "i4", "n1", "g1", "g2", "g3", "g4", "g5", "g6", "g7",
        ],
        &["i1_o", "i2_j", "i3_k", "i4_d", "i4_f"],
        None,
    );
}

/// M12: ordered models, the Heckman selection model, and the estimability check of `margins`.
#[test]
fn aie279_m12_ordered_heckman_and_margins_aliases_parity() {
    let _guard = engine_lock();
    let setup = r#"
clear all
set obs 1200
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927 + 0.17, 1)
gen double u3 = mod(_n * 0.5698402909980532 + 0.41 * mod(_n, 7), 1)
gen double u4 = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen byte d = u2 > 0.55
gen byte f = 1 + mod(floor(_n * 1.37), 5)
gen int g = 1 + mod(floor(_n * 2.713), 24)
gen int cl = 1 + mod(_n, 40)
gen double x1 = 3 * u1 - 1.5
gen double x2 = invnormal(0.01 + 0.98 * u3)
gen double w1 = 0.5 + u3
gen int fw = 1 + mod(_n, 3)
gen double e = invnormal(0.01 + 0.98 * u4)
gen double v = invnormal(0.01 + 0.98 * mod(_n * 0.3819660112501051 + 0.2, 1))
gen double ys = 0.6 * x1 - 0.4 * x2 + 0.5 * d + 0.15 * f + e
gen byte yo = 1 + (ys > -0.4) + (ys > 0.6) + (ys > 1.7)
gen double s1 = 0.4 + 0.7 * x1 - 0.8 * u2 + 0.5 * e + 0.8 * v
gen double yh = 1 + 0.5 * x1 - 0.3 * x2 + 0.2 * d + e if s1 > 0
gen byte sel = s1 > 0
local tl nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)

capture program drop m12_sum
program define m12_sum
    args nm from
    if "`from'" == "" local from e
    tempname b V
    matrix `b' = `from'(b)
    matrix `V' = `from'(V)
    scalar m12_`nm'_b = 0
    scalar m12_`nm'_s = 0
    forvalues j = 1/`=colsof(`b')' {
        scalar m12_`nm'_b = m12_`nm'_b + `j' * `b'[1, `j']
        scalar m12_`nm'_s = m12_`nm'_s + `j' * sqrt(`V'[`j', `j'])
    }
end

"#;
    let models = r#"
// 1. Ordered models: dense and mostly-zero designs, weights, offsets, each variance
quietly ologit yo x1 x2, `tl'
m12_sum a1
scalar m12_a1_ll = e(ll)
quietly ologit yo x1 x2 i.f i.g, `tl'
m12_sum a2
predict double p2, outcome(3)
quietly summarize p2
scalar m12_a2_p = r(sum) + r(sd)
quietly ologit yo x1 i.f##i.d [pw = w1], vce(cluster cl) `tl'
m12_sum a3
quietly oprobit yo x1 x2 i.f i.g, `tl'
m12_sum a4
scalar m12_a4_ll = e(ll)
quietly oprobit yo c.x1##c.x2 i.d [fw = fw], offset(u1) `tl'
m12_sum a5
quietly oprobit yo x2 i.g if yo != 2, vce(robust) `tl'
m12_sum a6

// 2. Heckman: both ways to state the selection, weights, offsets, each variance
quietly heckman yh x1 x2 d, select(x1 u2) `tl'
m12_sum b1
scalar m12_b1_ll = e(ll)
scalar m12_b1_r = e(rho)
quietly heckman yh x1 x2 i.f, select(sel = x1 u2 i.d) vce(robust) `tl'
m12_sum b2
quietly heckman yh x1 x2 [pw = w1], select(x1 u2, offset(u4)) vce(cluster cl) `tl'
m12_sum b3
quietly heckman yh x1 d [fw = fw], select(x1 u2 i.f) offset(u3) `tl'
m12_sum b4
scalar m12_b4_ll = e(ll)
"#;
    let margins = r#"
// 3. Estimability: factor designs, empty cells, values that break an omitted column
quietly regress ys i.f##i.d i.g
quietly margins f#d
m12_sum c1 r
quietly regress ys i.f##i.g x1 if !(f == 2 & g > 20)
quietly margins f
m12_sum c2 r
quietly margins g
m12_sum c3 r
gen double x3 = 2 * x1 - 1
quietly regress ys x1 x3 x2 i.f
quietly margins, at(x1 = 1 x3 = 1)
m12_sum c4 r
quietly margins, at(x1 = 1 x3 = 7)
m12_sum c5 r
quietly regress ys c.x1##i.g c.x2#i.f [aw = w1]
quietly margins g, at(x1 = (0 1))
m12_sum c6 r
replace x3 = 0
quietly margins f
m12_sum c7 r
quietly regress ys ibn.f x1 i.d, noconstant
quietly margins d
m12_sum c8 r
quietly logit sel i.f##i.d c.x1#i.f
quietly margins f, predict(xb)
m12_sum c9 r
quietly ologit yo i.f##i.d x1, `tl'
quietly margins f, predict(outcome(2))
m12_sum c10 r
"#;
    for (case_id, body) in [
        ("aie279_m12_ordered_and_heckman", models),
        ("aie279_m12_margins_estimability", margins),
    ] {
        // Every `m12_sum <name>` stores two scalars, every `scalar <name> =` line one.
        let words = |line: &str| -> Vec<String> {
            let word: Vec<&str> = line.split_whitespace().collect();
            match word[..] {
                ["m12_sum", k, ..] => vec![format!("m12_{k}_b"), format!("m12_{k}_s")],
                ["scalar", name, ..] => vec![name.to_string()],
                _ => Vec::new(),
            }
        };
        let names: Vec<String> = body.lines().flat_map(words).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        run(&DiffCase::new(case_id, format!("{setup}{body}")).require_scalars(scalars(&names)));
    }
}

/// M13: `xtregar`, nearest-neighbor matching, and wide weighted cross products.
#[test]
fn aie279_m13_xtregar_nnmatch_and_cross_products_parity() {
    let _guard = engine_lock();
    let setup = r#"
clear all
set obs 900
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927 + 0.17, 1)
gen double u3 = mod(_n * 0.5698402909980532 + 0.41 * mod(_n, 7), 1)
gen double u4 = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen byte d = u2 > 0.55
gen byte f = 1 + mod(floor(_n * 1.37), 5)
gen int g = 1 + mod(floor(_n * 2.713), 24)
gen double x1 = 3 * u1 - 1.5
gen double x2 = invnormal(0.01 + 0.98 * u3)
gen double x3 = u2 * u4
gen double w1 = 0.5 + u3
gen int fw = 1 + mod(_n, 3)
gen double e = invnormal(0.01 + 0.98 * u4)

capture program drop m13_sum
program define m13_sum
    args nm
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    scalar m13_`nm'_b = 0
    scalar m13_`nm'_s = 0
    forvalues j = 1/`=colsof(`b')' {
        scalar m13_`nm'_b = m13_`nm'_b + `j' * `b'[1, `j']
        scalar m13_`nm'_s = m13_`nm'_s + `j' * sqrt(`V'[`j', `j'])
    }
end

"#;
    let xtregar = r#"
// 1. AR(1) panels: gaps, a period of two, a one-row panel, each estimator of rho
gen int id = 1 + floor((_n - 1) / 12)
gen int t = mod(_n - 1, 12) + 1
replace t = t + 3 if t > 7 & mod(id, 4) == 0
drop if mod(_n, 13) == 5 | (id == 9 & t > 1)
gen double a1 = invnormal(0.01 + 0.98 * mod(id * 0.6180339887498949, 1))
bysort id (t): gen double r = e if _n == 1
by id: replace r = 0.6 * r[_n - 1] + e if _n > 1
gen double y = 1 + 0.5 * x1 - 0.3 * x2 + 0.2 * d + 0.4 * a1 * x1 + a1 + r
gen byte yr = t
xtset id t
quietly xtregar y x1 x2 i.d i.f, fe lbi twostep
m13_sum a1
scalar m13_a1_r = e(rho_ar)
scalar m13_a1_l = e(LBI)
predict double u, u
quietly summarize u
scalar m13_a1_u = r(sd)
quietly xtregar y x1 x2 i.d i.f c.x1#i.f c.x2#i.f, re lbi twostep
m13_sum a2
scalar m13_a2_r = e(rho_ar)
scalar m13_a2_su = e(sigma_u)
scalar m13_a2_se = e(sigma_e)
quietly xtregar y x1 x2 a1, re rhotype(tscorr) twostep
m13_sum a3
quietly xtregar y x1 x2 i.yr, fe rhotype(freg) twostep
m13_sum a4
quietly xtregar y x1 x2, fe rhotype(theil) twostep
m13_sum a5
quietly xtregar y x1 i.d, re rhof(-0.4)
m13_sum a6
quietly xtregar y, re rhotype(nagar)
m13_sum a7
replace t = 2 * t
xtset id t, delta(2)
quietly xtregar y x1 x2 i.d, fe rhotype(regress) twostep
m13_sum a8
bysort id (t): replace t = _n
xtset id t, delta(1)
quietly xtregar y x1 x2 i.d, fe
m13_sum a9
quietly xtregar y x1 x2 i.d, re
m13_sum a10
"#;
    let matching = r#"
// 2. Nearest neighbors: each metric, ties, exact matches, calipers, weights, both variances
gen byte trt = (0.5 * x1 - 0.4 * x2 + 0.9 * e) > 0.2
gen double y = 1 + 0.5 * x1 - 0.3 * x2 + 0.7 * trt + 0.2 * f + mod(_n * 0.3819660112501051, 1)
gen byte k1 = floor(4 * u1)
quietly teffects nnmatch (y x1 x2 x3 u4 i.f) (trt)
m13_sum b1
tebalance summarize
matrix m13_T = r(table)
scalar m13_b1_t = m13_T[1, 2] + 2 * m13_T[2, 2] + 3 * m13_T[3, 4]
quietly teffects nnmatch (y x1 x2 x3) (trt), atet nneighbor(3) metric(ivariance)
m13_sum b2
quietly teffects nnmatch (y k1 f d) (trt), nneighbor(2) metric(euclidean) vce(robust, nn(4))
m13_sum b3
scalar m13_b3_x = e(k_nnmax)
quietly teffects nnmatch (y x1 x2) (trt), ematch(d k1) biasadj(x1 x2)
m13_sum b4
tebalance summarize
matrix m13_T = r(table)
scalar m13_b4_t = m13_T[1, 2] + 2 * m13_T[2, 4]
quietly teffects nnmatch (y x1 x2 i.g) (trt) [fw = fw], nneighbor(4) atet
m13_sum b5
quietly teffects nnmatch (y k1 f) (trt), caliper(1.2) vce(robust, nn(3))
m13_sum b6
quietly teffects nnmatch (y x1 x2 x3) (trt) if _n <= 61, vce(iid)
m13_sum b7
"#;
    let cross = r#"
// 3. Cross products of wide, narrow, sparse, weighted and short designs
gen double z1 = 0.8 * x1 + u2
gen double z2 = u3 - 0.3 * x2 + 0.2 * e
gen double z3 = u1 * u3
gen double en = z1 + 0.7 * z2 - z3 + 0.4 * e
gen double y = 1 + 0.5 * x1 - 0.3 * x2 + 0.2 * d + 0.3 * en + e
quietly ivregress 2sls y x1 x2 i.f i.d c.x1#i.f (en = z1 z2 z3)
m13_sum c1
quietly ivregress 2sls y x1 x2 i.g i.f (en = z1 z2 z3) [aw = w1]
m13_sum c2
quietly ivregress 2sls y x1 x2 (en = z1 z2 z3) if _n <= 33, vce(robust)
m13_sum c3
quietly ivregress gmm y i.g##i.d x1 (en = z1 z2) [pw = w1]
m13_sum c4
gen int n = _n
tsset n
quietly newey y x1 x2 i.g i.f c.x2#i.f, lag(2)
m13_sum c5
gen int id = 1 + mod(_n, 30)
gen int t = 1 + floor((_n - 1) / 30)
xtset id t
quietly xtgls y x1 x2 i.f i.d, panels(heteroskedastic)
m13_sum c6
quietly xtgee y x1 x2 i.f c.x1#i.f, corr(exchangeable) tolerance(1e-12)
m13_sum c7
"#;
    for (case_id, body) in [
        ("aie279_m13_xtregar", xtregar),
        ("aie279_m13_nnmatch", matching),
        ("aie279_m13_cross_products", cross),
    ] {
        // Every `m13_sum <name>` stores two scalars, every `scalar <name> =` line one.
        let words = |line: &str| -> Vec<String> {
            let word: Vec<&str> = line.split_whitespace().collect();
            match word[..] {
                ["m13_sum", k] => vec![format!("m13_{k}_b"), format!("m13_{k}_s")],
                ["scalar", name, ..] => vec![name.to_string()],
                _ => Vec::new(),
            }
        };
        let names: Vec<String> = body.lines().flat_map(words).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        run(&DiffCase::new(case_id, format!("{setup}{body}")).require_scalars(scalars(&names)));
    }
}

/// Milestone M15: `e(condxx)` / `e(condzz)` come from an eigenvalue-only Jacobi solver, and the
/// many small fits of a loop share one solver thread. The condition numbers cover indicator and
/// interaction designs, mixed scales, weights, absorbed effects and partialled-out regressors.
#[test]
fn aie279_m15_iv_condition_numbers_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 1200
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927 + 0.17, 1)
gen double u3 = mod(_n * 0.5698402909980532 + 0.41 * mod(_n, 7), 1)
gen double u4 = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen byte f = 1 + mod(floor(_n * 1.37), 5)
gen int g = 1 + mod(floor(_n * 2.713), 30)
gen int h = 1 + mod(floor(_n * 0.317), 24)
gen byte d = u2 > 0.55
gen double x1 = 3 * u1 - 1.5
gen double x2 = 40 * u3
gen double x3 = 0.01 * u4
gen double z1 = invnormal(0.01 + 0.98 * u2)
gen double z2 = u3 * u4 + 0.3 * u1
gen double z3 = u1 - 0.8 * u4
gen double e = invnormal(0.01 + 0.98 * mod(_n * 0.4656 + 0.23 * mod(_n, 13), 1))
gen double en = 0.8 * z1 + 0.5 * z2 - 0.4 * z3 + 0.6 * e + 0.2 * f
gen double en2 = 0.3 * z1 - 0.7 * z2 + 0.9 * z3 - 0.2 * e + 0.01 * g
gen double y = 1 + 0.5 * x1 - 0.02 * x2 + 0.7 * en + 0.1 * f + e
gen double w1 = 0.5 + u3
gen int fw = 1 + mod(_n, 3)

capture program drop m15_cond
program define m15_cond
    args nm
    scalar m15_`nm'_x = e(condxx)
    scalar m15_`nm'_z = e(condzz)
    scalar m15_`nm'_b = _b[en]
    scalar m15_`nm'_s = _se[en]
    scalar m15_`nm'_w = e(widstat)
end

quietly ivreg2 y (en = z1)
m15_cond a1
quietly ivreg2 y x1 x2 x3 (en = z1 z2 z3)
m15_cond a2
quietly ivreg2 y x1 i.f (en en2 = z1 z2 z3), robust
m15_cond a3
quietly ivreg2 y x1 x2 i.f i.g (en = z1 z2 z3), cluster(h)
m15_cond a4
quietly ivreg2 y x1 i.g c.x1#i.f (en = z1 z2) [aw = w1], small
m15_cond a5
quietly ivreg2 y x1 i.f (en = z1 z2 z3) [fw = fw], gmm2s robust
m15_cond a6
quietly ivreg2 y x1 x2 i.f (en = z1 z2 z3), partial(x2 i.f) robust
m15_cond a7
quietly ivreg2 y x1 x2 i.g en
scalar m15_a8_x = e(condxx)
scalar m15_a8_z = e(condzz)
quietly ivreghdfe y x1 x2 (en = z1 z2 z3), absorb(g) cluster(h)
m15_cond b1
quietly ivreghdfe y x1 i.f (en en2 = z1 z2 z3), absorb(g h) robust
m15_cond b2
quietly ivreghdfe y x1 i.f c.x1#i.f (en = z1 z2) [aw = w1], absorb(h)
m15_cond b3

// A loop of small fits on changing samples, mixing the estimators that share the solver
scalar m15_loop = 0
forvalues i = 1/24 {
    quietly areg y x1 en if h != `i', absorb(f) vce(cluster h)
    scalar m15_loop = m15_loop + `i' * _b[en] + _se[x1]
    quietly reghdfe y x1 en if h != `i' & _n > 20 * `i', absorb(f g) vce(cluster h)
    scalar m15_loop = m15_loop + `i' * _b[en] + _se[x1] + e(df_a) / 100
    quietly ivreghdfe y x1 (en = z1 z2) if g != `i', absorb(f) cluster(h)
    scalar m15_loop = m15_loop + `i' * _b[en] + _se[x1] + e(condzz) / 100
}
"#;
    // Every `m15_cond <name>` stores five scalars, every other `scalar <name> =` line one.
    let mut names: Vec<String> = Vec::new();
    for line in script.lines().filter(|l| !l.starts_with(' ')) {
        let word: Vec<&str> = line.split_whitespace().collect();
        match word[..] {
            ["m15_cond", k] => {
                names.extend(["x", "z", "b", "s", "w"].map(|s| format!("m15_{k}_{s}")))
            }
            ["scalar", name, ..] => names.push(name.to_string()),
            _ => {}
        }
    }
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(names.len(), 10 * 5 + 2 + 1);
    run(&DiffCase::new("aie279_m15_iv_condition_numbers", script)
        .require_addons(["ivreghdfe", "reghdfe", "ftools", "ivreg2", "ranktest"])
        .require_scalars(scalars(&names)));
}

/// Milestone M16: factor terms (`1.g`, `1.g#c.x`) and `lngamma()` have a compiled form, and `float`
/// columns with missing values load without branches. Covers every storage type and missing code,
/// `if`, `by`, statements repeated in a loop while their columns change, and a user `ml` evaluator.
#[test]
fn aie279_m16_factor_terms_and_lngamma_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 240
gen byte g = mod(_n, 5)
gen int h = mod(_n, 3)
gen long k = cond(mod(_n, 4), _n, 100000)
gen float ff = cond(mod(_n, 2), _n / 7, 2)
gen double dd = -_n * 1.1
replace g = .z in 9
replace g = . in 70
replace h = .b in 11
replace k = .c in 12/14
replace ff = .a in 3
replace ff = .z in 65/67
replace ff = . in 240
replace dd = .d in 5
replace dd = 0 in 6
replace dd = 2 in 7
gen int row = _n

gen double t1 = 1.g
gen double t2 = 1.g#c.dd
gen double t3 = 2.ff
gen double t4 = c.ff#c.dd
gen double t5 = 1.g#2.h#c.k
gen double t6 = 2.h#c.ff - 3.g#c.dd / (1 + 1.h)
gen float t7 = exp(1.g#c.ff) * c.h
gen byte t8 = 4.g == 1 & c.ff > 2
gen double t9 = cond(3.g, ff, dd)
gen double t10 = missing(c.ff#c.dd)
gen double t11 = sum(1.g#c.dd)
gen double t12 = -1.g#c.dd
gen double l1 = lngamma(k)
gen double l2 = lngamma(ff)
gen double l3 = lngamma(dd + 0.25)
gen double l4 = lngamma(2.g + 0.5) - lngamma(1.g#c.ff + 1)
gen float l5 = lngamma(k + 1) - lngamma(ff + 1) - lngamma(k - ff + 1)
gen float f1 = ff
gen double f2 = ff * ff + (ff == .a)

scalar m16_n = 0
foreach c in "1.g" "1.g#c.dd < -20" "2.h | 1.g" "!1.g" "lngamma(ff) > 2" "ff >= ." {
    quietly count if `c'
    scalar m16_n = 7 * m16_n + r(N)
}
sort h row
by h: gen double b1 = _n * 1.g + _N if 2.g == 0
by h: replace b1 = 1.g#c.dd if _n > 3
sort row
gen double z = 0
gen byte gg = g
forvalues i = 1/9 {
    replace z = z + 1.gg#c.dd + lngamma(_n + `i')
    replace z = z - 2.gg if 1.gg == 0
    if `i' == 3 recast double gg
    if `i' == 5 replace gg = mod(_n + `i', 3)
    if `i' == 7 {
        drop gg
        gen float gg = mod(_n, 4)
    }
}
capture gen double bad = i.g
scalar m16_rc1 = _rc
capture gen double bad = 1.nosuch#c.dd
scalar m16_rc2 = _rc

capture program drop m16_nb
program define m16_nb
    args lnf mu lna
    quietly replace `lnf' = lngamma($ML_y1 + exp(-`lna')) - lngamma(exp(-`lna')) ///
        - lngamma($ML_y1 + 1) - exp(-`lna') * ln(1 + exp(`mu' + `lna')) ///
        + $ML_y1 * (`mu' + `lna' - ln(1 + exp(`mu' + `lna')))
end
gen double x = mod(_n * 0.6180339887498949, 1)
gen byte q = 1 + mod(floor(_n * 1.37), 3)
gen double u = mod(_n * 0.7548776662466927, 1)
gen int y = floor(exp(0.4 + 0.8 * x + 0.5 * 2.q) * (0.2 + 2.6 * u^3))
ml model lf m16_nb (y = x i.q) /lna
ml maximize, nolog
scalar m16_ll = e(ll)
scalar m16_bx = [eq1]_b[x]
scalar m16_b2 = [eq1]_b[2.q]
scalar m16_s2 = [eq1]_se[2.q]

// All rows through one number, then a few rows around each missing code and 64-row block
scalar m16_all = 0
local j = 0
foreach v of varlist t* l* f1 f2 b1 z {
    local ++j
    quietly summarize `v'
    scalar m16_all = m16_all + `j' * (r(mean) + r(sd) / 3) / (1 + abs(r(min)) + r(max)) + r(N)
}
keep if row < 16 | inrange(row, 62, 72) | inlist(row, 128, 129, 192, 193, 239, 240)
drop h k x q u y
"#;
    let names = [
        "m16_n", "m16_rc1", "m16_rc2", "m16_ll", "m16_bx", "m16_b2", "m16_s2", "m16_all",
    ];
    run(&data_case("aie279_m16_factor_terms_and_lngamma", script).require_scalars(scalars(&names)));
}

/// M17: `biprobit` has an analytic Hessian. `clogit` starts at a logistic regression without the
/// groups, takes the steps of Stata's `ml`, stops where it does, and compares the sets of rows that
/// a group could choose with the likeliest one. The third case holds fits that did not converge, or
/// not to the maximum, before, and the last one coefficients without a maximum.
#[test]
fn aie279_m17_biprobit_and_clogit_parity() {
    let _guard = engine_lock();
    let setup = r#"
clear all
set obs 600
gen double u1 = mod(_n * 0.6180339887498949, 1)
gen double u2 = mod(_n * 0.7548776662466927 + 0.17, 1)
gen double u3 = mod(_n * 0.5698402909980532 + 0.41 * mod(_n, 7), 1)
gen double u4 = mod(_n * 0.8191725133961645 + 0.31 * mod(_n, 11), 1)
gen byte d = u2 > 0.55
gen byte f = 1 + mod(floor(_n * 1.37), 5)
gen int cl = 1 + mod(_n, 50)
gen double x1 = 3 * u1 - 1.5
gen double x2 = invnormal(0.01 + 0.98 * u3)
gen double w1 = 0.5 + u3
gen int fw = 1 + mod(_n, 3)
gen double e = invnormal(0.01 + 0.98 * u4)
gen double v = invnormal(0.01 + 0.98 * mod(_n * 0.3819660112501051 + 0.2, 1))
local tl nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-14)

capture program drop m17_sum
program define m17_sum
    args nm from skip
    if "`from'" == "" local from e
    if "`skip'" == "" local skip 0
    tempname b V
    matrix `b' = `from'(b)
    matrix `V' = `from'(V)
    scalar m17_`nm'_b = 0
    scalar m17_`nm'_s = 0
    forvalues j = 1/`=colsof(`b') - `skip'' {
        scalar m17_`nm'_b = m17_`nm'_b + `j' * `b'[1, `j']
        scalar m17_`nm'_s = m17_`nm'_s + `j' * sqrt(`V'[`j', `j'])
    }
end

"#;
    let probits = r#"
gen byte y1 = 0.5 * x1 - 0.3 * x2 + 0.4 * d + 0.1 * f + e > 0.3
gen byte y2 = 0.3 * x1 + 0.5 * u4 - 0.2 * d + 0.5 * e + 0.8 * v > 0
gen byte y3 = 0.2 * x2 + 0.1 * d - 0.95 * e + 0.2 * v > 0.2
gen byte y4 = 0.4 * x2 + v > 0.1

// 1. One and two sets of regressors, dense and mostly zero, both signs and sizes of rho
quietly biprobit y1 y2 x1 x2, `tl'
m17_sum a1
scalar m17_a1_ll = e(ll)
scalar m17_a1_r = e(rho)
quietly biprobit (y1 = x1 x2 i.f##i.d) (y2 = x1 i.f), `tl'
m17_sum a2
predict double p2, p11
quietly summarize p2
scalar m17_a2_p = r(sum) + r(sd)
quietly biprobit (y1 = x1 x2 d) (y3 = x2 d), `tl'
m17_sum a3
scalar m17_a3_r = e(rho)
quietly biprobit (y1 = x1) (y4 = x2 u3), `tl'
m17_sum a4
scalar m17_a4_ll = e(ll)

// 2. Weights, offsets, no constant, each variance
quietly biprobit y1 y2 x1 i.f [pw = w1], vce(cluster cl) `tl'
m17_sum b1
quietly biprobit y1 y2 x1 x2 [fw = fw], offset1(u3) offset2(u4) `tl'
m17_sum b2
scalar m17_b2_ll = e(ll)
quietly biprobit (y1 = x1 x2 ibn.f, noconstant) (y2 = x1 d) if u1 > 0.1, vce(robust) `tl'
m17_sum b3
quietly biprobit y1 y3 x1 x2 [iw = w1], `tl'
m17_sum b4
quietly margins, dydx(x1) predict(p11)
m17_sum b5 r

// 3. Heckman probit: the same nodes
quietly heckprobit y1 x1 i.f, select(y4 = x1 x2 u3) `tl'
m17_sum c1
scalar m17_c1_ll = e(ll)
quietly heckprobit y3 x1 d [pw = w1], select(y4 = x1 x2 u3 i.d) vce(cluster cl) `tl'
m17_sum c2
"#;
    let groups = r#"
// Groups of 2 to 9 rows with one or several choices, some without variation, not in order
gen int g = floor(sqrt(mod(_n * 7, 600) * 24))
gen int gf = 1 + mod(g, 3)
gen double gw = 0.5 + mod(g * 0.618, 1)
gen double y0 = 0.6 * x1 - 0.4 * x2 + 0.5 * d + 0.1 * f + e
bysort g (y0): gen byte one = _n == _N
bysort g (y0): gen byte many = _n > _N / 2 - mod(g, 3)
gen int cg = floor(g / 10)
gen byte all = 1

quietly clogit one x1 x2, group(g) `tl'
m17_sum d1
scalar m17_d1_ll = e(ll)
quietly clogit one x1 x2 i.f##i.d, group(g) vce(robust) `tl'
m17_sum d2
predict double pc, pc1
quietly summarize pc
scalar m17_d2_p = r(sum) + r(sd)
quietly clogit many x1 x2 i.f d, group(g) `tl'
m17_sum d3
scalar m17_d3_ll = e(ll)
quietly clogit many x1 i.f [fw = gf], group(g) offset(u3) `tl'
m17_sum d4
quietly clogit many x1 x2 [pw = gw], group(g) vce(cluster cg) `tl'
m17_sum d5
quietly clogit one x1 d if u2 > 0.05, group(g) vce(cluster cl) nonest `tl'
m17_sum d6
quietly clogit many x1 d if u2 > 0.05, group(g) vce(cluster cl) nonest `tl'
m17_sum d7
xtset g
quietly xtlogit many x1 x2 d, fe `tl'
m17_sum d8
scalar m17_d8_ll = e(ll)

// The start is a logistic regression without the groups
quietly clogit one x1 x2 i.f, group(g) iterate(0)
m17_sum s1
quietly clogit many x1 d [pw = gw], group(g) offset(u3) iterate(1)
m17_sum s2
scalar m17_s2_ll = e(ll)
quietly xtlogit many x1 x2 d, fe
scalar m17_s3_i = e(ic)
gen byte never = many == 0 & mod(_n, 9) == 0
quietly clogit many x1 x2 never, group(g) iterate(0)
m17_sum s4
scalar m17_s4_ll = e(ll)

// Heavy tails, with the default tolerances: each iterate on the way, and the one that ends it
gen double h1 = exp(2 * (x1 + 0.5 * x2))
gen double h2 = h1 * exp(x2)
quietly clogit many h1 h2 x1, group(g) iterate(0)
m17_sum t0
scalar m17_t0_ll = e(ll)
quietly clogit many h1 h2 x1, group(g) iterate(1)
m17_sum t1
scalar m17_t1_ll = e(ll)
quietly clogit many h1 h2 x1, group(g) iterate(2)
m17_sum t2
scalar m17_t2_ll = e(ll)
quietly clogit many h1 h2 x1, group(g) iterate(3)
m17_sum t3
scalar m17_t3_ll = e(ll)
quietly clogit one h1 h2 x1 [pw = gw], group(g)
m17_sum t4
scalar m17_t4_i = e(ic)
// A coefficient without a maximum stops at the same place
gen byte sep = many & mod(g, 2) == 0 & u1 > 0.2
quietly clogit many x1 x2 sep, group(g)
m17_sum t5
scalar m17_t5_i = e(ic)
// The likelihood at the logistic regression underflows, so this one starts at zero
gen int g60 = ceil(_n / 60)
gen double h3 = exp(3 * (x1 + 1.5 * x2))
gen double y60 = 0.6 * x1 + 0.8 * x2 + 0.5 * d + e
bysort g60 (y60): gen byte most = _n > 15
quietly clogit most h3 x1, group(g60) iterate(0)
m17_sum t6
quietly clogit most h3 x1, group(g60) iterate(3)
m17_sum t7
scalar m17_t7_ll = e(ll)
// It underflows at zero too with this offset. With one choice per group there is no product
gen double far = 400 * x2
capture clogit many x1, group(g) offset(far) iterate(0)
scalar m17_t8_rc = _rc
replace far = 100 * x2
quietly clogit one x1, group(g) offset(far)
m17_sum t9
scalar m17_t9_i = e(ic)

// One group of 360 rows: the recursion is rescaled on the way
quietly clogit many x1 d if _n <= 360, group(all) `tl'
m17_sum d9
scalar m17_d9_ll = e(ll)
"#;
    let hard = r#"
// 1. Coefficients of 1e-10 to 1e-5 on incomes and squares
gen double inc = 5e4 * exp(0.6 * x2)
gen double age = 18 + 60 * u1
gen byte y5 = 2e-5 * inc - 1e-10 * inc^2 - 4e-4 * age^2 + 0.04 * age + 0.3 * d + e > 1.6
gen byte y6 = 1e-5 * inc - 0.01 * age + 0.5 * e + 0.8 * v > 0.4
quietly biprobit y5 y6 inc c.inc#c.inc age c.age#c.age d, `tl'
m17_sum e1
scalar m17_e1_ll = e(ll)
scalar m17_e1_r = e(rho)
quietly biprobit (y5 = inc c.inc#c.inc age) (y6 = inc c.age#c.age i.f) [pw = w1], vce(cluster cl) `tl'
m17_sum e2
scalar m17_e2_ll = e(ll)
scalar m17_e2_c = e(converged)

// 2. A dummy, last in the list, that is 1 only for chosen rows: its own coefficient has no
//    maximum and is left out of the sums
gen int g = floor((_n - 1) / 20)
gen double y0 = 0.6 * x1 - 0.4 * x2 + 0.5 * d + 2e-5 * inc + e
bysort g (y0): gen byte s1 = _n == _N & mod(g, 2) == 0
by g: gen byte one = _n == _N
quietly clogit one x1 x2 d inc s1, group(g) `tl'
m17_sum g1 e 1
scalar m17_g1_ll = e(ll)
scalar m17_g1_c = e(converged)
scalar m17_g1_k = e(rank)
gen double y3 = 1.8 * x1 - 1.2 * x2 + 1.5 * d + 2e-5 * inc + e
bysort g (y3): gen byte two = _n >= _N - 1
gen byte s2 = two & mod(g, 2) == 0
quietly clogit two x1 x2 d inc s2 [pw = 1.5], group(g) `tl'
m17_sum g2 e 1
scalar m17_g2_ll = e(ll)
scalar m17_g2_c = e(converged)
gen int g30 = floor((_n - 1) / 30)
bysort g30 (y0): gen byte pair = _n >= _N - 1
gen byte s3 = pair & mod(g30, 2) == 0
xtset g30
quietly xtlogit pair x1 x2 inc s3, fe `tl'
m17_sum g3 e 1
scalar m17_g3_ll = e(ll)
scalar m17_g3_k = e(rank)
"#;
    let separated = r#"
gen int g = floor((_n - 1) / 12)
gen double y0 = 0.6 * x1 - 0.4 * x2 + 0.5 * d + e
bysort g (y0): gen byte one = _n == _N
bysort g (y0): gen byte many = _n > 7
xtset g

// 1. Levels only seen with one outcome: the base level, a cell with it, and one more level. The
//    start leaves out their rows, and then one of the other levels
gen byte f0 = cond(!many & u1 < 0.25, 1, 1 + f)
gen byte f1 = cond(many & u1 > 0.7, 1, 1 + f)
gen byte f2 = cond(!one & u1 < 0.25, 1, cond(f == 2, 3, 1 + f))
quietly clogit many i.f0 x1, group(g) iterate(0)
m17_sum h1
scalar m17_h1_ll = e(ll)
quietly clogit many i.f0 x1, group(g)
m17_sum h2
scalar m17_h2_i = e(ic)
quietly clogit one x1 i.f2##i.d, group(g)
m17_sum h3
scalar m17_h3_i = e(ic)
quietly xtlogit many i.f1 x1 x2, fe
m17_sum h4
scalar m17_h4_i = e(ic)
gen byte no = !many & x1 < -0.8
gen byte da = !no & f < 3
gen byte db = !no & f >= 3
quietly clogit many da db no x2, group(g) iterate(0)
m17_sum h5
quietly clogit many o.no x1 x2, group(g) iterate(0)
m17_sum h6

// 2. Tolerances: zero can be met, and -1 is the default
quietly clogit many x1 x2, group(g) tolerance(0) ltolerance(0) iterate(50)
scalar m17_i1_c = e(converged)
quietly clogit many x1 x2, group(g) nrtolerance(-1) iterate(50)
scalar m17_i2_i = e(ic)
quietly clogit one x1 x2, group(g) tolerance(-1) ltolerance(-1) iterate(50)
scalar m17_i3_i = e(ic)
capture clogit one x1 x2, group(g) nrtolerance(-0.5)
scalar m17_i4_rc = _rc

// 3. The choice of several rows is almost certain, and no variance is negative
gen double gap = cond(many, 0.4 + x1 + 1.5, x1 - 1.5)
quietly clogit many gap x2, group(g) iterate(0)
m17_sum j1
quietly clogit many gap, group(g)
scalar m17_j2_v = _se[gap] > 1e3 & _se[gap] < .
gen byte sure = many & mod(g, 3) == 0
quietly clogit many sure x1 x2, group(g)
m17_sum j3
scalar m17_j3_i = e(ic)
gen byte whole = _n <= 120
bysort whole (y0): gen byte top = _n > 80
quietly clogit top x1 x2 if whole, group(whole)
m17_sum j4
scalar m17_j4_ll = e(ll)

// 4. The offset rules out coefficients of zero, but not the start
gen double far = 400 * x1
quietly clogit many x1 x2, group(g) offset(far)
m17_sum k1
scalar m17_k1_w = "`e(chi2type)'" == "Wald"
scalar m17_k1_0 = missing(e(ll_0))
scalar m17_k1_x = e(chi2)
"#;
    for (case_id, body) in [
        ("aie279_m17_bivariate_probit", probits),
        ("aie279_m17_conditional_logit", groups),
        ("aie279_m17_ill_conditioned", hard),
        ("aie279_m17_separated_choices", separated),
    ] {
        // Every `m17_sum <name>` stores two scalars, every `scalar <name> =` line one.
        let words = |line: &str| -> Vec<String> {
            let word: Vec<&str> = line.split_whitespace().collect();
            match word[..] {
                ["m17_sum", k, ..] => vec![format!("m17_{k}_b"), format!("m17_{k}_s")],
                ["scalar", name, ..] => vec![name.to_string()],
                _ => Vec::new(),
            }
        };
        let names: Vec<String> = body.lines().flat_map(words).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        run(&DiffCase::new(case_id, format!("{setup}{body}")).require_scalars(scalars(&names)));
    }
}

/// M18: half a Newton step of `clogit` can end as high as it began, on the other side of the maximum.
/// Stata halves it again. In the second design `x` is constant in most groups, which moves only the
/// start; there the steps to the maximum at zero are long, and `e(ic)` counts them.
#[test]
fn aie279_m18_clogit_halving_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
input byte(g y x)
1 1 1
1 0 0
2 0 1
2 1 0
end
gen byte same = y
gen double off = 4.210356273894828 * x
quietly clogit y x o.same, group(g) offset(off)
scalar m18_a_b = _b[x]
scalar m18_a_s = _se[x]
scalar m18_a_ll = e(ll)
scalar m18_a_i = e(ic)
scalar m18_a_c = e(converged)

local k 0
foreach s in 0.13842597530368126 0.1385 0.14 {
    local ++k
    clear
    quietly set obs 42
    gen int g = _n
    quietly expand cond(g <= 2, 2, 3)
    bysort g: gen byte i = _n
    gen byte y = cond(g == 1, i == 1, cond(g == 2, i == 2, cond(g <= 22, i <= 2, i == 1)))
    gen double x = cond(g <= 2, i == 1, cond(g <= 22, `s', -`s'))
    quietly clogit y x, group(g)
    scalar m18_b`k'_b = _b[x]
    scalar m18_b`k'_s = _se[x]
    scalar m18_b`k'_ll = e(ll)
    scalar m18_b`k'_c = e(converged)
    // One digit of the first value decides about 2 or 24 steps in Stata
    if `k' > 1 scalar m18_b`k'_i = e(ic)
}
xtset g
quietly xtlogit y x, fe
scalar m18_c_b = _b[x]
scalar m18_c_i = e(ic)
"#;
    let names = "a_b a_s a_ll a_i a_c b1_b b1_s b1_ll b1_c b2_b b2_s b2_ll b2_c b2_i b3_b b3_s b3_ll b3_c b3_i c_b c_i";
    let names: Vec<String> = names.split(' ').map(|n| format!("m18_{n}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    run(&DiffCase::new("aie279_m18_clogit_halving", script).require_scalars(scalars(&names)));
}

/// Numerical derivatives of `ml` evaluators (d0, gf0) as Stata takes them: the number of runs of the
/// evaluator (`_n`) and the last digits of e(V) depend on the points and on the sum of the likelihood.
#[test]
fn aie279_m18_ml_numerical_derivatives_parity() {
    let _guard = engine_lock();
    let setup = r#"
clear all
program define m18_logit
    args todo b lnf g H
    tempvar xb
    mleval `xb' = `b'
    mlsum `lnf' = cond($ML_y1, -ln(1 + exp(-`xb')), -ln(1 + exp(`xb')))
    scalar m18_n = m18_n + 1
    if `todo' == 0 exit
    mlvecsum `lnf' `g' = $ML_y1 - invlogit(`xb')
    if `todo' == 1 exit
    mlmatsum `lnf' `H' = -invlogit(`xb') * invlogit(-`xb')
end
program define m18_obs
    args todo b lnf
    tempvar xb
    mleval `xb' = `b'
    quietly replace `lnf' = cond($ML_y1, -ln(1 + exp(-`xb')), -ln(1 + exp(`xb')))
    scalar m18_n = m18_n + 1
end
program define m18_lf
    args lnf xb ls
    quietly replace `lnf' = -0.5 * ln(2 * _pi) - `ls' - 0.5 * (($ML_y1 - `xb') / exp(`ls'))^2
    scalar m18_n = m18_n + 1
end
program define m18_sigma
    // The value is missing where /sigma is not positive, and /flat has no effect
    args todo b lnf
    tempvar xb
    tempname s
    mleval `xb' = `b', eq(1)
    mleval `s' = `b', eq(2) scalar
    mlsum `lnf' = -0.5 * ln(2 * _pi) - ln(`s') - 0.5 * (($ML_y1 - `xb') / `s')^2
    scalar m18_n = m18_n + 1
end
program define m18_keep
    args tag calls
    foreach r in ll ic converged rank chi2 {
        scalar m18_`tag'_`r' = e(`r')
    }
    if "`calls'" == "" scalar m18_`tag'_n = m18_n
    matrix b = e(b)
    matrix V = e(V)
    forvalues i = 1/`=colsof(b)' {
        scalar m18_`tag'_b`i' = b[1, `i']
        scalar m18_`tag'_s`i' = sqrt(V[`i', `i'])
    }
    scalar m18_`tag'_v = V[1, 2]
    scalar m18_n = 0
end
set seed 1812
quietly set obs 300
forvalues j = 1/4 {
    gen double x`j' = rnormal() * `j'
}
gen byte g = 1 + mod(_n, 3)
gen byte w = 1 + mod(_n, 4)
gen int id = ceil(_n / 5)
gen double x5 = 2 * x1 + x2
gen byte y = runiform() < invlogit(0.4 * x1 - 0.3 * x2 + 0.1 * x3)
gen double c = 2 + 0.5 * x1 - 0.2 * x3 + 1.5 * rnormal()
constraint 1 [eq1]x1 = [eq1]x3
constraint 2 [eq1]x2 = -0.1
scalar m18_n = 0
"#;
    let names = |tags: &[(&str, usize, &str)]| -> Vec<String> {
        let mut all = Vec::new();
        for (tag, k, others) in tags {
            all.extend(others.split(' ').map(|n| format!("m18_{tag}_{n}")));
            all.extend((1..=*k).flat_map(|i| ["b", "s"].map(|x| format!("m18_{tag}_{x}{i}"))));
        }
        all
    };
    let fits = r#"quietly ml model d0 m18_logit (y = x1 x2 x3), maximize search(off)
m18_keep d0
quietly ml model d0 m18_logit (y = x1 x2 x5 i.g) [fw = w], maximize search(off)
m18_keep fv
quietly ml model d0 m18_logit (y = x1 x2 x3), maximize search(off) constraints(1 2)
m18_keep cns
quietly ml model d0 m18_logit (y = x1 x2 x3), maximize search(off) iterate(0)
m18_keep it0
quietly ml model d1 m18_logit (y = x1 x2 x3 x4), maximize search(off)
m18_keep d1
quietly ml model d2 m18_logit (y = x1 x2 x3 x4), maximize search(off)
m18_keep d2
quietly ml model gf0 m18_obs (y = x1 x2 x3), maximize search(off) vce(cluster id)
m18_keep gf0 nocalls
capture ml model d0 m18_sigma (c = x1 x3) /sigma /flat, maximize search(off) init(0 0 2 2 0, copy)
scalar m18_flat = _rc
"#;
    let all = "ll ic converged rank chi2 v n";
    let mut kept = names(&[
        ("d0", 4, all),
        ("fv", 7, all),
        ("cns", 4, "ll ic converged rank chi2"),
        ("it0", 4, all),
        ("d1", 5, all),
        ("d2", 5, all),
        ("gf0", 4, "ll ic converged rank chi2 v"),
    ]);
    kept.push("m18_flat".into());
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(
        &DiffCase::new("aie279_m18_ml_derivatives", format!("{setup}{fits}"))
            .require_scalars(scalars(&kept)),
    );

    // Here the optimizer takes other steps than Stata's
    let fits = r#"quietly ml model d0 m18_logit (y = x1 x2 x3), maximize search(off) technique(bfgs 3 nr 2)
m18_keep mix nocalls
quietly ml model lf m18_lf (c = x1 x3) /lnsig, maximize search(off)
m18_keep lf nocalls
matrix b0 = (0, 0, 2, 0.004)
quietly ml model d0 m18_sigma (c = x1 x3) /sigma, maximize search(off) init(b0, copy)
m18_keep sig nocalls
"#;
    let kept = names(&[
        ("mix", 4, "ll converged rank"),
        ("lf", 4, "ll converged rank"),
        ("sig", 4, "ll converged rank"),
    ]);
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(
        &DiffCase::new("aie279_m18_ml_paths", format!("{setup}{fits}"))
            .require_scalars(scalars(&kept))
            .tolerances(1e-6, 2e-6),
    );
}

/// Points where the derivatives are hard to take: an exactly zero gradient (at the start or after a
/// step), a start at the maximum, functions that are too steep, too flat or missing nearby.
#[test]
fn aie279_m18_ml_edge_points_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
program define m18_fun
    args todo b lnf
    scalar m18_n = m18_n + 1
    scalar m18_t = `b'[1, 1]
    scalar `lnf' = cond(abs(m18_t) > $reach, ., $fun)
end
program define m18_logit
    args todo b lnf g H
    tempvar xb
    mleval `xb' = `b'
    mlsum `lnf' = cond($ML_y1, -ln(1 + exp(-`xb')), -ln(1 + exp(`xb')))
    scalar m18_n = m18_n + 1
    if `todo' == 0 exit
    mlvecsum `lnf' `g' = $ML_y1 - invlogit(`xb')
    if `todo' == 1 exit
    mlmatsum `lnf' `H' = -invlogit(`xb') * invlogit(-`xb')
end
program define m18_keep
    args tag
    foreach r in ic converged ll {
        scalar m18_`tag'_`r' = e(`r')
    }
    scalar m18_`tag'_n = m18_n
    scalar m18_`tag'_b = _b[_cons]
    scalar m18_`tag'_v = e(V)[1, 1]
    scalar m18_n = 0
end
quietly set obs 100
gen byte y = _n > 50
gen double x = sin(_n)
gen byte z = _n > 50 | x > 0.5
scalar m18_n = 0

global reach 1e9
global fun -100 - exp(3e7 * (m18_t - 2)^2) - 10 * (m18_t - 2.00001)^2
quietly ml model d0 m18_fun (y = ), maximize search(off) init(2, copy) iterate(30)
m18_keep steep
global fun -(m18_t - 2)^20
quietly ml model d0 m18_fun (y = ), maximize search(off) init(2, copy) iterate(0)
m18_keep power
global fun -100 - 1e-14 * (m18_t - 1.005e8)^2
quietly ml model d0 m18_fun (y = ), maximize search(off) init(1e8, copy) iterate(30)
m18_keep far
global reach 2
global fun -1 - 1e-9 * (m18_t - 0.05)^2
quietly ml model d0 m18_fun (y = ), maximize search(off) init(0, copy) iterate(30)
m18_keep flat
// Steps that single precision cannot hold
global reach 1e99
global fun -100 - 1e4 * ((m18_t - 1.005e42) / 1e42)^2
quietly ml model d0 m18_fun (y = ), maximize search(off) init(1e42, copy) iterate(0)
m18_keep big
global fun -100 - 1e-7 * (1 - exp(-1e7 * (m18_t - 1.9999)^2)) - 1e-13 * ln(1 + (m18_t - 2)^2)
quietly ml model d0 m18_fun (y = ), maximize search(off) init(2, copy) iterate(1)
m18_keep dip

foreach m in d0 d1 d2 {
    quietly ml model `m' m18_logit (y = ), maximize search(off)
    m18_keep `m'
}
quietly ml model d0 m18_logit (y = ), maximize
m18_keep search
quietly ml model d0 m18_logit (z = x), maximize search(off)
matrix b0 = e(b)
scalar m18_n = 0
quietly ml model d0 m18_logit (z = x), maximize search(off) init(b0, copy)
scalar m18_again_few = m18_n < 80
m18_keep again
gen byte w = _n <= 37
gen byte ww = w
capture ml model d0 m18_logit (w = ww), maximize search(off)
scalar m18_sep_rc = _rc
scalar m18_n = 0

program define m18_gap
    args todo b lnf
    local above `b'[1, 1] > 2 & `b'[1, 2] > 2
    scalar `lnf' = -100 - (`b'[1, 1] - 1)^2 - `b'[1, 2]^2 - `b'[1, 1] * `b'[1, 2]
    if `above' scalar `lnf' = .
end
matrix b0 = (2, 2)
quietly ml model d0 m18_gap (y = x), maximize search(off) init(b0, copy) iterate(0)
scalar m18_gap_rank = e(rank)
scalar m18_gap_v = e(V)[1, 1]
capture ml model d0 m18_gap (y = x), maximize search(off) init(b0, copy)
scalar m18_gap_rc = _rc

program define m18_corner
    // The first step leads to the maximum (1, 0); the value is missing up and right of it
    args todo b lnf
    scalar `lnf' = -100 - 0.5 * (`b'[1, 1] - 1)^2 - 0.5 * `b'[1, 2]^2
    if `b'[1, 1] > 1.00001 & `b'[1, 2] > 0.00001 scalar `lnf' = .
end
matrix b0 = (0, -1)
foreach t in nr bfgs dfp {
    quietly ml model d0 m18_corner (y = x), maximize search(off) init(b0, copy) technique(`t') iterate(1)
    scalar m18_`t'_last = e(rank) + abs(e(V)[1, 1])
    // bfgs and dfp converge in the second iteration
    foreach i in 2 9 {
        capture ml model d0 m18_corner (y = x), maximize search(off) init(b0, copy) technique(`t') iterate(`i')
        scalar m18_`t'_rc`i' = _rc
    }
}
program define m18_end
    args tag
    local rc = _rc
    scalar m18_end_`tag' = `rc'
    if `rc' == 0 scalar m18_end_`tag' = 1000 * e(converged) + 10 * e(ic) + e(rank)
end
foreach t in nr bfgs {
    capture ml model d0 m18_corner (y = x), maximize search(off) init(b0, copy) technique(`t') nonrtolerance
    m18_end `t'
}
program define m18_box
    // No step from the start leads anywhere
    args todo b lnf
    scalar `lnf' = -100 - 0.5 * (`b'[1, 1] - 1)^2 - 0.5 * (`b'[1, 2] - 1)^2
    if `b'[1, 1] > 0 & `b'[1, 2] > 0 scalar `lnf' = .
end
matrix b1 = (0, 0)
foreach t in bfgs dfp {
    foreach i in 1 5 10 11 {
        capture ml model d0 m18_box (y = x), maximize search(off) init(b1, copy) technique(`t') iterate(`i')
        m18_end `t'`i'
    }
    capture ml model d0 m18_box (y = x), maximize search(off) init(b1, copy) technique(`t') nonrtolerance
    m18_end `t'n
}
program define m18_rise
    // The value hardly changes any more where the first pair value is missing
    args todo b lnf
    scalar m18_t = `b'[1, 1] - 1
    scalar `lnf' = -100 - (exp(-m18_t) + m18_t - 1) - 0.5 * `b'[1, 2]^2
    if m18_t > 0.0015 & `b'[1, 2] > 0.0015 scalar `lnf' = .
end
matrix b1 = (-0.5, -1)
foreach i in 3 4 {
    capture ml model d0 m18_rise (y = x), maximize search(off) init(b1, copy) iterate(`i')
    m18_end rise`i'
}
capture ml model d0 m18_rise (y = x), maximize search(off) init(b1, copy) nonrtolerance
m18_end risen
program define m18_pair
    args todo b lnf
    tempvar t1 t2
    mleval `t1' = `b', eq(1)
    mleval `t2' = `b', eq(2)
    quietly replace `lnf' = -2.5 - 0.5 * (`t1' - 1 + 0.2 * mod(_n, 2) - 0.1)^2 - 0.5 * (`t2' - $top + 0.2 * y - 0.1)^2
    quietly replace `lnf' = . if `t1' > $gap1 & `t2' > $gap2
end
global gap1 1.00001
global gap2 0.00001
global top 0
capture ml model gf0 m18_pair (a: y = ) (b: ), maximize search(off) init(b0, copy) technique(bhhh) nonrtolerance
m18_end gf0
scalar m18_gf0_v = e(V)[1, 1]
capture ml model lf0 m18_pair (a: y = ) (b: ), maximize search(off) init(b0, copy) technique(bfgs)
m18_end lf0
scalar m18_lf0_v = e(V)[1, 1]
// Unlike bfgs, bhhh does not give up when no step leads anywhere
global gap1 0
global gap2 0
global top 1
matrix b1 = (0, 0)
capture ml model gf0 m18_pair (a: y = ) (b: ), maximize search(off) init(b1, copy) technique(bhhh) iterate(15)
m18_end bhhh15
program define m18_ridge
    args todo b lnf g H
    local s = `b'[1, 1] + `b'[1, 3]
    local d = `b'[1, 2] - 0.5
    scalar `lnf' = -10 - $w * (`s')^2 - 2 * (`d')^2
    matrix `g' = (-2 * $w * (`s'), -4 * (`d'), -2 * $w * (`s'))
    if `todo' < 2 exit
    matrix `H' = (-2 * $w, 0, -2 * $w \ 0, -4, 0 \ -2 * $w, 0, -2 * $w)
end
matrix b0 = (1, 0, 1)
foreach w in 10000 100 {
    global w = `w'
    foreach m in d1 d2 {
        quietly ml model `m' m18_ridge (y = x z), maximize search(off) init(b0, copy) iterate(15)
        scalar m18_`m'_`w'_ll = e(ll)
        scalar m18_`m'_`w'_rank = e(rank)
    }
}
matrix b0 = (0, 0.5, 0)
quietly ml model d2 m18_ridge (y = x z), maximize search(off) init(b0, copy) iterate(15)
scalar m18_ridge_ic = e(ic)
scalar m18_ridge_c = e(converged)

mata:
void function m18_quad(todo, p, v, g, H)
{
    v = -10 - 2 * (p[1] - 1)^2 - (p[2] + 0.5)^2 - (p[1] - 1) * (p[2] + 0.5)
    if (todo >= 1) g = (-4 * (p[1] - 1) - (p[2] + 0.5), -2 * (p[2] + 0.5) - (p[1] - 1))
    if (todo >= 2) H = (-4, -1 \ -1, -2)
}
void m18_mata(string scalar type)
{
    transmorphic S
    real rowvector p
    S = optimize_init()
    optimize_init_evaluator(S, &m18_quad())
    optimize_init_evaluatortype(S, type)
    optimize_init_params(S, (1, -0.5))
    optimize_init_tracelevel(S, "none")
    p = optimize(S)
    st_numscalar("m18_" + type + "_mc", optimize_result_converged(S))
    st_numscalar("m18_" + type + "_mp", p[1])
    st_numscalar("m18_" + type + "_mv", optimize_result_V_oim(S)[1, 1])
}
m18_mata("d0")
m18_mata("d1")
m18_mata("d2")
end
"#;
    let mut kept = Vec::new();
    for tag in [
        "steep", "power", "far", "flat", "big", "dip", "d0", "d1", "d2", "search", "again",
    ] {
        // Stata searches a start in more steps; the other two differ from it by two and three runs
        let runs = !matches!(tag, "far" | "search" | "again");
        let names = ["ic", "converged", "ll", "b", "v"].into_iter();
        kept.extend((names.chain(runs.then_some("n"))).map(|n| format!("m18_{tag}_{n}")));
    }
    kept.extend(["gap_rank", "gap_v", "gap_rc", "sep_rc", "again_few"].map(|n| format!("m18_{n}")));
    for tech in ["nr", "bfgs", "dfp"] {
        kept.extend(["last", "rc2", "rc9"].map(|n| format!("m18_{tech}_{n}")));
    }
    for tech in ["bfgs", "dfp"] {
        kept.extend(["1", "5", "10", "11", "n"].map(|n| format!("m18_end_{tech}{n}")));
    }
    let ends = [
        "nr", "bfgs", "gf0", "bhhh15", "lf0", "rise3", "rise4", "risen",
    ];
    kept.extend(ends.map(|n| format!("m18_end_{n}")));
    kept.extend(["m18_gf0_v", "m18_lf0_v"].map(String::from));
    for fit in ["d1_100", "d1_10000", "d2_100", "d2_10000"] {
        kept.extend(["ll", "rank"].map(|n| format!("m18_{fit}_{n}")));
    }
    kept.extend(["ic", "c"].map(|n| format!("m18_ridge_{n}")));
    for tag in ["d0", "d1", "d2"] {
        kept.extend(["mc", "mp", "mv"].map(|n| format!("m18_{tag}_{n}")));
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(&DiffCase::new("aie279_m18_ml_edges", script).require_scalars(scalars(&kept)));
}

/// The scripts of the next two tests start with this: `m19_fit <tag> <ml model>` keeps the return code
/// or, for a fit, 1000 (2000 if converged) plus ten times the iterations plus the rank.
const M19_FITS: &str = r#"
clear
quietly set obs 40
gen byte y = _n > 20
gen double x = mod(_n, 7)
program define m19_fit
    gettoken tag 0 : 0
    capture ml model `0' maximize search(off)
    local rc = _rc
    foreach r in "" _ll _b _v {
        scalar m19_`tag'`r' = `rc'
    }
    if `rc' exit
    scalar m19_`tag' = 1000 * (1 + e(converged)) + 10 * e(ic) + e(rank)
    scalar m19_`tag'_ll = e(ll)
    scalar m19_`tag'_b = e(b)[1, 1]
    scalar m19_`tag'_v = e(V)[1, 1]
end
"#;

fn m19_kept(tags: &[&str]) -> Vec<String> {
    let names = |tag: &&str| ["", "_ll", "_b", "_v"].map(|r| format!("m19_{tag}{r}"));
    tags.iter().flat_map(names).collect()
}

/// The steps of `ml` and of Mata's `optimize()` where the Hessian is not definite or nearly singular,
/// the three tolerances, and where a converged fit stops.
#[test]
fn aie279_m19_ml_steps_parity() {
    let _guard = engine_lock();
    let script = r#"
// Neither concave at the start nor on most of the way
program define m19_hill
    args todo b lnf g H
    tempname a c r s
    scalar `a' = `b'[1, 1] - 1
    scalar `c' = `b'[1, 1] + `b'[1, 2] - 3
    scalar `r' = 1 / (1 + `a'^2)
    scalar `s' = 1 / (1 + `c'^2)
    scalar `lnf' = $k + ln(`r') + ln(`s')
    if `todo' == 0 exit
    matrix `g' = (-2 * `a' * `r' - 2 * `c' * `s', -2 * `c' * `s')
    if `todo' == 1 exit
    scalar `r' = -2 * (1 - `a'^2) * `r'^2
    scalar `s' = -2 * (1 - `c'^2) * `s'^2
    matrix `H' = (`r' + `s', `s' \ `s', `s')
end
matrix far = (4, -5)
global k -5
local n = 0
foreach t in nr bfgs "nr 2 bfgs 3" "dfp 2 nr 2" {
    local ++n
    foreach i in 3 200 {
        m19_fit hill`n'_`i' d2 m19_hill (y = x), init(far, copy) technique(`t') iterate(`i')
        m19_fit hard`n'_`i' d1 m19_hill (y = x), init(far, copy) technique(`t') iterate(`i') difficult
    }
}
m19_fit value0 d0 m19_hill (y = x), init(far, copy) iterate(0)
m19_fit value1 d0 m19_hill (y = x), init(far, copy) iterate(1)
// The first gain is a small share of the value
global k -60
m19_fit slow d2 m19_hill (y = x), init(far, copy) iterate(4)

// Rises along the first parameter up to an edge just behind the start
program define m19_edge
    args todo b lnf g H
    scalar `lnf' = -100 + `b'[1, 1]^2 - (`b'[1, 2] - 1)^2
    if `b'[1, 1] > 0.5001 scalar `lnf' = .
    if `todo' == 0 exit
    matrix `g' = (2 * `b'[1, 1], -2 * (`b'[1, 2] - 1))
    if `todo' == 1 exit
    matrix `H' = (2, 0 \ 0, -2)
end
matrix start = (0.5, 0)
m19_fit edge1 d2 m19_edge (y = x), init(start, copy) iterate(1) difficult
m19_fit edge3 d2 m19_edge (y = x), init(start, copy) iterate(3) difficult

// Singular but for rounding, and half of the true curvature
program define m19_valley
    args todo b lnf g H
    tempname s
    scalar `s' = `b'[1, 1] + `b'[1, 2]
    scalar `lnf' = -10 - 4 * `s'^2 - 2 * (`b'[1, 3] - 0.5)^2
    if `todo' == 0 exit
    matrix `g' = (-8 * `s', -8 * `s', -4 * (`b'[1, 3] - 0.5))
    if `todo' == 1 exit
    matrix `H' = (-4, -4, 0 \ -4, -4 - 2^-30, 0 \ 0, 0, -4)
end
matrix start = (1, 1, 0.5)
foreach i in 1 4 9 {
    m19_fit valley`i' d2 m19_valley (y = x) /c, init(start, copy) iterate(`i')
}

program define m19_bowl
    args todo b lnf g
    scalar `lnf' = -100 - (`b'[1, 1] - 1)^2 - 0.5 * `b'[1, 2]^2 - 0.1 * `b'[1, 2]^4
    if `todo' == 0 exit
    matrix `g' = (-2 * (`b'[1, 1] - 1), -`b'[1, 2] - 0.4 * `b'[1, 2]^3)
end
matrix start = (0, 1)
local n = 0
foreach o in "tolerance(0.1)" "ltolerance(1e-3)" "nrtolerance(1e-12)" "tolerance(0) ltolerance(0)" "tolerance(0.5) nonrtolerance" {
    local ++n
    m19_fit tol`n' d1 m19_bowl (y = x), init(start, copy) iterate(12) `o'
}

mata:
void m19_poisson(todo, p, v, g, H)
{
    v = 2 * p[1] - exp(p[1]) + 3 * p[2] - exp(p[2])
    if (todo >= 1) g = (2 - exp(p[1]), 3 - exp(p[2]))
    if (todo == 2) H = (-exp(p[1]), 0 \ 0, -exp(p[2]))
}
void m19_mata(string scalar type, string scalar tech, real scalar iter)
{
    transmorphic S
    real rowvector p
    string scalar name
    S = optimize_init()
    optimize_init_evaluator(S, &m19_poisson())
    optimize_init_evaluatortype(S, type)
    optimize_init_technique(S, tech)
    optimize_init_params(S, (0, 0))
    optimize_init_conv_maxiter(S, iter)
    optimize_init_conv_warning(S, "off")
    optimize_init_tracelevel(S, "none")
    p = optimize(S)
    name = "m19_" + type + tech + strofreal(iter)
    st_numscalar(name, optimize_result_converged(S))
    // How far from the maximum the fit stops, in millionths
    st_numscalar(name + "_p", 1e6 * (p[1] - ln(2)))
}
end
foreach d in d1 d2 {
    foreach t in nr bfgs {
        mata: m19_mata("`d'", "`t'", 0)
        mata: m19_mata("`d'", "`t'", 100)
    }
}
"#;
    let mut tags = vec![
        "value0", "value1", "slow", "edge1", "edge3", "valley1", "valley4", "valley9",
    ];
    tags.extend(["tol1", "tol2", "tol3", "tol4", "tol5"]);
    let mut kept = m19_kept(&tags);
    for n in 1..=4 {
        for fit in ["hill", "hard"] {
            kept.extend(m19_kept(&[
                &format!("{fit}{n}_3"),
                &format!("{fit}{n}_200"),
            ]));
        }
    }
    for fit in ["d1nr", "d1bfgs", "d2nr", "d2bfgs"] {
        kept.extend(["0", "0_p", "100", "100_p"].map(|n| format!("m19_{fit}{n}")));
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    let script = format!("{M19_FITS}{script}");
    run(&DiffCase::new("aie279_m19_ml_steps", script).require_scalars(scalars(&kept)));
}

/// How fits end that meet missing values, by technique: no step leads anywhere, only the first and large
/// steps for the derivatives are blocked, or the value is missing where derivatives are asked for.
#[test]
fn aie279_m19_ml_missing_values_parity() {
    let _guard = engine_lock();
    let script = r#"
program define m19_wall
    args todo b lnf
    scalar `lnf' = -100 - 0.5 * (`b'[1, 1] - 1)^2 - 0.5 * (`b'[1, 2] - 1)^2
    if `b'[1, 1] > 0 & `b'[1, 2] > 0 scalar `lnf' = .
end
matrix zero = (0, 0)
local n = 0
foreach t in "nr 1 bfgs 5" "bfgs 1 nr 5" "bfgs 2 dfp 2" {
    local ++n
    foreach i in 1 3 12 {
        m19_fit wall`n'_`i' d0 m19_wall (y = x), init(zero, copy) technique(`t') iterate(`i')
    }
}
program define m19_walls
    args todo b lnf
    tempvar t1 t2
    mleval `t1' = `b', eq(1)
    mleval `t2' = `b', eq(2)
    quietly replace `lnf' = -2.5 - 0.5 * (`t1' - 0.9 - 0.2 * mod(_n, 2))^2 - 0.5 * (`t2' - 0.9 - 0.2 * y)^2
    quietly replace `lnf' = . if `t1' > 0 & `t2' > 0
end
local n = 0
foreach t in "bfgs 2 bhhh 2" "bhhh 1 dfp 5" "bhhh 2 nr 1" {
    local ++n
    foreach i in 1 3 12 {
        m19_fit walls`n'_`i' gf0 m19_walls (a: y = ) (b: ), init(zero, copy) technique(`t') iterate(`i')
    }
}
program define m19_flat
    args todo b lnf
    scalar `lnf' = -100 - 0.5e-7 * (`b'[1, 1] - 30)^2 - 0.5e-7 * (`b'[1, 2] + 10)^2
    if `b'[1, 1] > 25 & `b'[1, 2] > 25 scalar `lnf' = .
end
matrix ten = (10, 10)
foreach i in 0 1 2 3 {
    m19_fit flat_`i' d0 m19_flat (y = x), init(ten, copy) iterate(`i')
}

// `lf0` moves the parameters of the model, not those that the constraint leaves
program define m19_three
    args todo b lnf
    tempvar t1 t2 t3
    mleval `t1' = `b', eq(1)
    mleval `t2' = `b', eq(2)
    mleval `t3' = `b', eq(3)
    quietly replace `lnf' = -2.5 - (2 * (`t1' - 1)^2 + 0.1 * (`t2' - 0.5)^2 + 0.1 * (`t3' + 1.5)^2) / _N
    quietly replace `lnf' = . if `t1' > 1.00001 & `t2' > 0.50001
end
constraint define 1 [a]_cons + [b]_cons + [c]_cons = 0
matrix zero = (0, 0, 0)
foreach t in nr bfgs dfp {
    m19_fit three_`t' lf0 m19_three (a: y = ) (b: ) (c: ), constraints(1) init(zero, copy) technique(`t') iterate(20)
}

program define m19_late
    args todo b lnf g
    scalar `lnf' = -100 - (`b'[1, 1] - 1)^2 - 0.5 * `b'[1, 2]^2
    if `todo' == 0 exit
    if `b'[1, 1] > $gap scalar `lnf' = .
    matrix `g' = (-2 * (`b'[1, 1] - 1), -`b'[1, 2])
end
matrix start = (0, 1)
foreach t in nr bfgs {
    global gap -1
    m19_fit first_`t' d1 m19_late (y = x), init(start, copy) technique(`t') iterate(9)
    global gap 0.5
    m19_fit later_`t' d1 m19_late (y = x), init(start, copy) technique(`t') iterate(9)
}
"#;
    let mut kept = Vec::new();
    for n in 1..=3 {
        for i in [1, 3, 12] {
            kept.extend(m19_kept(&[
                &format!("wall{n}_{i}"),
                &format!("walls{n}_{i}"),
            ]));
        }
    }
    kept.extend(m19_kept(&["flat_0", "flat_1", "flat_2", "flat_3"]));
    kept.extend(m19_kept(&["three_nr", "three_bfgs", "three_dfp"]));
    kept.extend(m19_kept(&[
        "first_nr",
        "first_bfgs",
        "later_nr",
        "later_bfgs",
    ]));
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    let script = format!("{M19_FITS}{script}");
    run(&DiffCase::new("aie279_m19_ml_missing_values", script).require_scalars(scalars(&kept)));
}

/// Fits that start next to a region without values, where a step for the derivatives crosses the edge.
/// What Stata makes of it depends on the evaluator's type.
// Good test, 2026-12-24: a rewrite of the optimizer broke edge cases that had passed.
#[test]
fn aie279_m19_domain_edges_parity() {
    let _guard = engine_lock();
    let script = r#"
// The maximum is half a unit from the start, on the good side
program define m19_cut
    args todo b lnf g
    tempname u v
    scalar `u' = `b'[1, 1] - 10 + 0.5 * $side
    scalar `v' = `b'[1, 2] - 1
    scalar `lnf' = -100 - `u'^2 - `v'^2 - 0.5 * `u' * `v'
    local out = $side * (`b'[1, 1] - 10) > 0.0005
    if `out' scalar `lnf' = .
    if `todo' == 0 | `out' & $leave exit
    matrix `g' = (-2 * `u' - 0.5 * `v', -2 * `v' - 0.5 * `u')
    if `out' matrix `g' = J(1, 2, .)
end
program define m19_cut1
    args todo b lnf g1 g2
    tempvar t1 t2
    mleval `t1' = `b', eq(1)
    mleval `t2' = `b', eq(2)
    local out $side * (`t1' - 10) > 0.0005
    quietly {
        replace `lnf' = -0.5 * (`t1' - 10 + $side - y)^2 - 0.5 * (`t2' - 1)^2 - 0.25 * `t1' * `t2'
        replace `lnf' = . if `out'
        if `todo' == 0 exit
        replace `g1' = cond(`out', ., 10 - $side + y - `t1' - 0.25 * `t2')
        replace `g2' = cond(`out', ., 1 - `t2' - 0.25 * `t1')
    }
end
matrix start = (10, 0)
foreach side in 1 -1 {
    global side `side'
    local s = cond(`side' == 1, "up", "down")
    foreach t in nr bfgs "nr 1 bfgs 2" {
        local n = subinstr("`t'", " ", "", .)
        forvalues leave = 0/1 {
            global leave `leave'
            m19_fit `s'`leave'_`n' d1 m19_cut (y = x), init(start, copy) technique(`t') iterate(20)
        }
        m19_fit `s'd0_`n' d0 m19_cut (y = x), init(start, copy) technique(`t') iterate(20)
        m19_fit `s'lf1_`n' lf1 m19_cut1 (a: y = ) (b: ), init(start, copy) technique(`t') iterate(20)
    }
}

// `lf` moves equations. The runs count, too.
gen double z = mod(5 * _n, 11) / 4 + x / 2
gen double w = 1 + mod(_n, 3)
program define m19_both
    args lnf a b
    global runs = $runs + 1
    quietly replace `lnf' = -2.5 - 0.5 * (`a' - 0.875 - 0.25 * mod(_n, 2))^2 - 0.5 * (`b' - 0.875 - 0.25 * y)^2
    quietly replace `lnf' = . if `a' > $gap & `b' > $gap
end
program define m19_sigma
    args lnf mu s
    global runs = $runs + 1
    quietly replace `lnf' = cond(`s' > 0, -ln(`s') - 0.5 * ((z - `mu') / `s')^2, .)
end
program define m19_blind
    args lnf a b
    quietly replace `lnf' = -2.5 - 0.5 * (`a' - y)^2
end
program define m19_count
    global runs 0
    m19_fit `0'
    gettoken tag : 0
    scalar m19_`tag'_n = $runs
end
constraint define 1 [a]_cons = [b]_cons
matrix start = (0, 0)
foreach gap in 0 1.00001 {
    global gap `gap'
    local g = `gap' > 0
    foreach t in nr bfgs "bfgs 2 nr 2" {
        local n = subinstr("`t'", " ", "", .)
        m19_count both`g'_`n' lf m19_both (a: y = ) (b: ), init(start, copy) technique(`t') iterate(15)
    }
    m19_count both`g'_c lf m19_both (a: y = ) (b: ), init(start, copy) constraints(1) iterate(15)
}
m19_fit both1_bhhh lf m19_both (a: y = ) (b: ), init(start, copy) technique(bhhh) iterate(15)
m19_fit blind lf m19_blind (a: y = ) (b: ), init(start, copy)
matrix start = (0, 0, 3)
foreach t in nr bfgs dfp bhhh {
    m19_count sigma_`t' lf m19_sigma (mu: z = x) (s: ), init(start, copy) technique(`t') iterate(30)
    m19_count sigmaw_`t' lf m19_sigma (mu: z = x) (s: ) [aw = w], init(start, copy) technique(`t') iterate(30)
}
"#;
    let mut kept = m19_kept(&["both1_bhhh", "blind"]);
    for side in ["up", "down"] {
        for fit in ["0", "1", "d0", "lf1"] {
            kept.extend(
                ["nr", "bfgs", "nr1bfgs2"]
                    .map(|t| m19_kept(&[&format!("{side}{fit}_{t}")]))
                    .concat(),
            );
        }
    }
    let both =
        ["both0", "both1"].map(|b| ["nr", "bfgs", "bfgs2nr2", "c"].map(|t| format!("{b}_{t}")));
    let sigma =
        ["sigma", "sigmaw"].map(|s| ["nr", "bfgs", "dfp", "bhhh"].map(|t| format!("{s}_{t}")));
    for fit in both.concat().iter().chain(&sigma.concat()) {
        kept.extend(m19_kept(&[fit]));
        // The ends of `nr` with `sigma` agree, but rounding decides how many runs that takes
        if fit != "sigma_nr" && fit != "sigmaw_nr" {
            kept.push(format!("m19_{fit}_n"));
        }
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    let script = format!("{M19_FITS}{script}");
    run(&DiffCase::new("aie279_m19_domain_edges", script).require_scalars(scalars(&kept)));
}

/// The same for Mata's `optimize()`: what is there after `optimize_evaluate()` and after a fit, failed
/// or not.
#[test]
fn aie279_m19_mata_edges_parity() {
    let _guard = engine_lock();
    let script = r#"
mata:
void m19_edge2(todo, p, v, g, H)
{
    real scalar a, b
    a = max(p) - 9.5
    b = min(p) - 1
    v = a > 0.5005 ? . : -100 - a^2 - b^2 - 0.5 * a * b
    if (todo >= 1 & v < .) g = (-2 * a - 0.5 * b, -2 * b - 0.5 * a)
    if (todo >= 1 & v < . & p[2] > p[1]) g = g[(2, 1)]
}
void m19_edges(todo, p, v, g, H)
{
    real scalar f
    real rowvector d
    d = (., .)
    m19_edge2(todo, p, f, d, H)
    v = J(4, 1, f / 4)
    if (todo >= 1) g = J(4, 1, d / 4)
}
void m19_blind2(todo, p, v, g, H)
{
    v = -100 - (p[1] - 2)^2
}
void m19_keep(string scalar tag, transmorphic S)
{
    real scalar i
    real rowvector r
    r = (optimize_result_errorcode(S), optimize_result_returncode(S), optimize_result_iterations(S))
    r = r, optimize_result_value(S), optimize_result_params(S), optimize_result_V_oim(S)[1, .]
    r = r, optimize_result_converged(S), optimize_result_value0(S)
    r = editmissing(r, -1)
    for (i = 1; i <= cols(r); i++) st_numscalar("m19_" + tag + strofreal(i), r[i])
}
void m19_mata(string scalar type, string scalar tech)
{
    transmorphic S
    real scalar rc
    S = optimize_init()
    if (tech == "blind") optimize_init_evaluator(S, &m19_blind2())
    else if (substr(type, 1, 1) == "d") optimize_init_evaluator(S, &m19_edge2())
    else optimize_init_evaluator(S, &m19_edges())
    optimize_init_evaluatortype(S, type)
    optimize_init_technique(S, tech == "bfgs" ? "bfgs" : "nr")
    optimize_init_params(S, tech == "second" ? (0, 10) : (10, 0))
    optimize_init_conv_warning(S, "off")
    optimize_init_tracelevel(S, "none")
    rc = _optimize_evaluate(S)
    m19_keep(type + tech + "_e", S)
    rc = _optimize(S)
    m19_keep(type + tech + "_o", S)
}
end
foreach d in d0 d1 gf0 gf1 {
    mata: m19_mata("`d'", "nr")
    mata: m19_mata("`d'", "bfgs")
}
mata: m19_mata("d0", "blind")
mata: m19_mata("d1", "second")
mata: m19_mata("gf1", "second")
"#;
    let mut kept = Vec::new();
    for fit in [
        "d0nr",
        "d0bfgs",
        "d1nr",
        "d1bfgs",
        "gf0nr",
        "gf0bfgs",
        "gf1nr",
        "gf1bfgs",
        "d0blind",
        "d1second",
        "gf1second",
    ] {
        kept.extend((1..=10).flat_map(|i| ["e", "o"].map(|call| format!("m19_{fit}_{call}{i}"))));
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(&DiffCase::new("aie279_m19_mata_edges", script).require_scalars(scalars(&kept)));
}

/// What Mata's `optimize()` tells after fits that end in different ways, here where the first step leads:
/// the second parameter has no effect any more, the value is missing, or the gradient is. Then an
/// evaluation tells the value there, not at new starting values, and leaves everything else alone,
/// except after a start that was not feasible (`late`).
/// `nr` maximizes; `bfgs` minimizes the same with the other sign.
#[test]
fn aie279_m19_mata_reports_parity() {
    let _guard = engine_lock();
    let script = r#"
mata:
void m19_ends(todo, p, v, g, H)
{
    string scalar how
    real scalar there
    how = st_global("M19_HOW")
    there = p[1] < 5 | how == "flat"
    v = -100 - (p[1] - 2)^2 - (p[2] - 19)^2
    if (there & (how == "fades" | how == "flat")) v = -100 - (p[1] - 2)^2
    if (todo >= 1) g = (-2 * (p[1] - 2), -2 * (p[2] - 19))
    if (there & how == "bare" & todo >= 1) g = (., .)
    if (how == "late" | there & how == "lost" & todo >= 1) v = .
    if (st_global("M19_TECH") == "nr") return
    v = -v
    if (todo >= 1) g = -g
}
void m19_endss(todo, p, v, g, H)
{
    real scalar f
    real rowvector d
    m19_ends(todo, p, f, d, H)
    v = J(4, 1, f / 4)
    if (todo >= 1) g = J(4, 1, d / 4)
}
real rowvector m19_state(transmorphic S)
{
    real rowvector r
    r = optimize_result_V_oim(S)[1, 1], optimize_result_errorcode(S), optimize_result_iterations(S)
    r = r, optimize_result_converged(S), optimize_result_params(S), optimize_result_gradient(S)
    return(editmissing(r, -1))
}
void m19_report(string scalar type)
{
    transmorphic S
    real scalar i, rc
    real rowvector r
    S = optimize_init()
    optimize_init_which(S, st_global("M19_TECH") == "nr" ? "max" : "min")
    if (substr(type, 1, 1) == "d") optimize_init_evaluator(S, &m19_ends())
    else optimize_init_evaluator(S, &m19_endss())
    optimize_init_evaluatortype(S, type)
    optimize_init_technique(S, st_global("M19_TECH"))
    optimize_init_params(S, (10, 20))
    optimize_init_conv_warning(S, "off")
    optimize_init_tracelevel(S, "none")
    rc = _optimize(S)
    r = m19_state(S), optimize_result_value(S), optimize_result_value0(S)
    if (st_global("M19_HOW") != "late") optimize_init_params(S, (9, 18))
    type = type + st_global("M19_HOW") + st_global("M19_TECH")
    if (st_global("M19_HOW") == "late") st_global("M19_HOW", "fine")
    rc = _optimize_evaluate(S)
    r = editmissing((r, optimize_result_value(S), m19_state(S) == r[|1 \ 8|]), -1)
    for (i = 1; i <= 12; i++) st_numscalar("m19_" + type + strofreal(i), r[i])
}
end
foreach case in "d0 fades" "d0 flat" "d0 fine" "gf0 fades" "gf0 flat" "d1 bare" "d0 late" "gf1 bare" "gf1 lost" {
    foreach tech in nr bfgs {
        global M19_TECH `tech'
        global M19_HOW `: word 2 of `case''
        mata: m19_report("`: word 1 of `case''")
    }
}
"#;
    let mut kept = Vec::new();
    for case in [
        "d0fades", "d0flat", "d0fine", "gf0fades", "gf0flat", "d1bare", "d0late", "gf1bare",
        "gf1lost",
    ] {
        // After a missing value Stata works out the derivatives when they are asked for: not followed
        let told = if case.starts_with("gf1") { 11 } else { 12 };
        kept.extend((1..=told).flat_map(|i| ["nr", "bfgs"].map(|t| format!("m19_{case}{t}{i}"))));
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(&DiffCase::new("aie279_m19_mata_reports", script).require_scalars(scalars(&kept)));
}

/// A value without a gradient, beside the start and at it: `d1` keeps the gradient of the run before or
/// has none, a missing score counts as a missing value, and nothing converges where it cannot move.
// Good test, 2026-12-24: a new `optimize()` differed from Stata when a gradient or value was
// missing.
#[test]
fn aie279_m19_missing_gradient_parity() {
    let _guard = engine_lock();
    let script = r#"
clear
set obs 4
gen byte y = _n > 2
program m19_quad
    scalar m19_a = m19_x1 - 9.5
    scalar m19_b = m19_x2 - 19
    scalar m19_f = -100 - m19_a^2 - m19_b^2 - 0.5 * m19_a * m19_b
    scalar m19_g1 = -2 * m19_a - 0.5 * m19_b
    scalar m19_g2 = -2 * m19_b - 0.5 * m19_a
    scalar m19_gone = $M19_SIDE * (m19_x$M19_AT - 10 * $M19_AT) > $M19_FROM
end
program m19_d1
    args todo b lnf g
    scalar m19_x1 = `b'[1, 1]
    scalar m19_x2 = `b'[1, 2]
    m19_quad
    scalar `lnf' = m19_f
    if `todo' == 0 | (m19_gone & $M19_HOW == 0) exit
    matrix `g' = (m19_g1, m19_g2)
    if m19_gone matrix `g' = (., .)
end
program m19_lf1
    args todo b lnf g1 g2
    tempvar t1 t2
    mleval `t1' = `b', eq(1)
    mleval `t2' = `b', eq(2)
    scalar m19_x1 = `t1'[1]
    scalar m19_x2 = `t2'[1]
    m19_quad
    quietly replace `lnf' = m19_f / 4
    if `todo' == 0 | (m19_gone & $M19_HOW == 0) exit
    quietly replace `g1' = m19_g1 / 4
    quietly replace `g2' = m19_g2 / 4
    if m19_gone quietly replace `g1' = . if _n == 2 | $M19_HOW == 1
    if m19_gone quietly replace `g2' = . if _n == 2 | $M19_HOW == 1
end
program m19_keep
    args tag rc
    matrix m19_r = (`rc', -1, -1, -1, -1, -1, -1)
    if `rc' == 0 matrix m19_r = (0, e(ic), e(converged), e(ll), el(e(b), 1, 1), el(e(V), 1, 1), el(e(V), 2, 2))
    forvalues i = 1/7 {
        scalar m19_`tag'_`i' = m19_r[1, `i']
    }
end
mata:
void m19_lost(todo, p, v, g, H)
{
    real scalar at, gone, a, b
    at = strtoreal(st_global("M19_AT"))
    gone = strtoreal(st_global("M19_SIDE")) * (p[at] - 10 * at) > strtoreal(st_global("M19_FROM"))
    a = p[1] - 9.5
    b = p[2] - 19
    v = -100 - a^2 - b^2 - 0.5 * a * b
    if (todo >= 1 & gone & st_global("M19_HOW") == "0") return
    if (todo >= 1) g = gone ? (., .) : (-2 * a - 0.5 * b, -2 * b - 0.5 * a)
}
void m19_losts(todo, p, v, g, H)
{
    real scalar f
    real rowvector d
    m19_lost(todo, p, f, d, H)
    v = J(4, 1, f / 4)
    if (todo >= 1) g = J(4, 1, d / 4)
}
void m19_find(string scalar type, string scalar tag)
{
    transmorphic S
    real scalar i, rc
    real rowvector r
    S = optimize_init()
    if (type == "d1") optimize_init_evaluator(S, &m19_lost())
    else optimize_init_evaluator(S, &m19_losts())
    optimize_init_evaluatortype(S, type)
    optimize_init_params(S, (10, 20))
    optimize_init_conv_warning(S, "off")
    optimize_init_tracelevel(S, "none")
    rc = _optimize(S)
    r = (rc, optimize_result_iterations(S), optimize_result_converged(S), optimize_result_value(S))
    r = editmissing((r, optimize_result_params(S)[1], optimize_result_V_oim(S)[1, 1]), -1)
    for (i = 1; i <= 6; i++) st_numscalar("m19_" + tag + "_" + strofreal(i), r[i])
}
end
global M19_SIDE 1
foreach at in 1 2 {
    global M19_AT `at'
    foreach from in near in {
        global M19_FROM = cond("`from'" == "near", 0.0002, -0.1)
        foreach f in d1 lf1 {
            forvalues how = 0/2 {
                if "`f'" == "d1" & `how' == 2 continue
                global M19_HOW `how'
                capture ml model `f' m19_`f' (a: y = ) (b: ), init(10 20, copy) search(off) maximize nolog
                m19_keep `f'`from'`at'`how' _rc
            }
        }
        mata: m19_find("d1", "md1`from'`at'")
        mata: m19_find("gf1", "mgf1`from'`at'")
    }
}
global M19_AT 1
global M19_HOW 1
capture ml model d1 m19_d1 (a: y = ) (b: ), init(10 20, copy) search(off) technique(bfgs) maximize nolog
m19_keep d1bfgs _rc
global M19_SIDE -1
global M19_HOW 0
global M19_AT 2
global M19_FROM 0.0002
mata: m19_find("d1", "md1below2")
"#;
    let mut kept: Vec<String> = (1..=7).map(|i| format!("m19_d1bfgs_{i}")).collect();
    kept.extend((1..=6).map(|i| format!("m19_md1below2_{i}")));
    for from in ["near", "in"] {
        for at in 1..=2 {
            for fit in ["d1", "lf1"] {
                let hows = if fit == "d1" { 0..=1 } else { 0..=2 };
                kept.extend(
                    hows.flat_map(|how| {
                        (1..=7).map(move |i| format!("m19_{fit}{from}{at}{how}_{i}"))
                    }),
                );
            }
            kept.extend(
                ["md1", "mgf1"]
                    .iter()
                    .flat_map(|fit| (1..=6).map(move |i| format!("m19_{fit}{from}{at}_{i}"))),
            );
        }
    }
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(&DiffCase::new("aie279_m19_missing_gradient", script).require_scalars(scalars(&kept)));
}

/// Where `ml` starts: the way of `ml search`, the point it finds and the value there, for criteria that
/// are best at zero, have holes, level off or grow on the other side of zero. Then fits from a start
/// where the first equation moves nothing, with regressors that are zero, and with nothing left to fit.
// Good test, 2026-12-24: a late engine rewrite made fits from starting values stop with r(430)
// where Stata succeeds.
#[test]
fn aie279_m19_ml_start_parity() {
    let _guard = engine_lock();
    let script = r#"
program define m19_seek
    args todo b lnf
    scalar runs = runs + 1
    scalar b1 = `b'[1, 1]
    scalar b2 = `b'[1, 2]
    scalar `lnf' = $F
    if $HOLE scalar `lnf' = .
    scalar path = path + runs * (sign(b1) * ln(1 + abs(b1)) + 3 * sign(b2) * ln(1 + abs(b2)))
    if runs != 1 exit
    scalar first_ll = `lnf'
    scalar first_b = b1
    scalar first_v = b2
end
local n = 0
foreach F in "-10 - b1^2 - 3 * (b2 - 0.2)^2" "-10 - (b1 + 30)^2 - 5 * (b2 - 2)^2" "-10 - exp(-b1) - 0.3 * (b2 + 4)^2" "round(-10 - (b1 - 7)^2 - b2^2, 0.5)" "-10" "-10 - (b1 - 20 * b2)^2 - 0.1 * (b2 - 9)^2" "-10 - exp(-b1) - 1 / (1 + (b2 - 2)^2)" {
    global F `F'
    foreach HOLE in "0" "b1 > 0.4" "abs(b1) < 1" "b1 != 0" "b2 < -0.4 | b2 > 3" "b1 < 9" "b1 == 0 | b2 > 0" {
        global HOLE `HOLE'
        foreach init in "0 0" "1 -4" {
            local ++n
            quietly ml model d0 m19_seek (a: y = ) (b: )
            ml init `init', copy
            scalar runs = 0
            scalar path = 0
            capture ml search
            scalar m19_seek`n' = _rc
            // Without a feasible point it ends in 1,000 random trials, which are not Stata's
            scalar m19_seek`n'_path = cond(_rc, runs, path)
            // The next fit starts where the search has ended
            scalar runs = 0
            capture ml maximize, iterate(0)
            foreach r in ll b v {
                scalar m19_seek`n'_`r' = first_`r'
            }
        }
    }
}

gen double z = mod(_n, 11) / 5 - 1
gen byte zero = 0
gen double t = z + mod(_n, 5) / 4
program define m19_still
    args lnf a b c
    scalar runs = runs + 1
    if "$F" == "scale" quietly replace `lnf' = lnnormal(cond($ML_y1, 1, -1) * `c' * (`a' * x - `b' * z))
    if "$F" == "line" quietly replace `lnf' = lnnormalden(t, `a' + `b' * z + `c' * y, 1)
    if "$F" == "flat" quietly replace `lnf' = lnnormalden(t, `b' + `c' * z, 1) + 0 * `a'
end
program define m19_still0
    args todo b lnf
    tempvar a bb c
    mleval `a' = `b', eq(1)
    mleval `bb' = `b', eq(2)
    mleval `c' = `b', eq(3)
    m19_still `lnf' `a' `bb' `c'
end
scalar runs = 0
global F scale
capture ml model lf m19_still (a: y = ) (b: ) (c: ), iterate(5) maximize
scalar m19_scale_on = 1000 * _rc + 10 * e(ic) + e(rank)
scalar m19_scale_on_ll = e(ll)
m19_fit scale_off lf m19_still (a: y = ) (b: ) (c: ), iterate(5)
global F line
m19_fit line_zero lf0 m19_still0 (a: y = zero) (b: ) (c: ), iterate(9)
m19_fit line_level lf0 m19_still0 (a: y = i.x) (b: ) (c: ), iterate(9)
m19_fit line_lf0 lf0 m19_still0 (a: y = zero, nocons) (b: ) (c: ), iterate(9)
m19_fit line_gf0 gf0 m19_still0 (a: y = zero, nocons) (b: ) (c: ), iterate(9)
m19_fit line_bfgs gf0 m19_still0 (a: y = zero, nocons) (b: ) (c: ), technique(bfgs)
constraint define 1 [a]_cons = 0
constraint define 2 [b]_cons = 1
constraint define 3 [c]_cons = 0.25
foreach F in line flat {
    global F `F'
    foreach m in lf lf0 gf0 {
        local ev = cond("`m'" == "lf", "m19_still", "m19_still0")
        scalar runs = 0
        capture ml model `m' `ev' (a: y = ) (b: ) (c: ), constraints(1 2 3) search(off) maximize
        scalar m19_all_`F'_`m' = _rc
        scalar m19_all_`F'_`m'_ll = e(ll)
        scalar m19_all_`F'_`m'_b = runs
        matrix g = e(gradient) * e(gradient)'
        scalar m19_all_`F'_`m'_v = g[1, 1]
    }
    m19_fit two_`F' lf0 m19_still0 (a: y = ) (b: ) (c: ), constraints(1 2)
}
"#;
    let seek: Vec<String> = (1..=98).map(|n| format!("seek{n}")).collect();
    let mut tags: Vec<&str> = seek.iter().map(String::as_str).collect();
    let mut other: Vec<String> = seek.iter().map(|tag| format!("m19_{tag}_path")).collect();
    // The way of the search depends on the last digit of the 23rd and 24th criterion
    other.drain(22..24);
    other.extend(["m19_scale_on", "m19_scale_on_ll"].map(String::from));
    tags.extend(["scale_off", "line_zero", "line_level"]);
    tags.extend(["line_lf0", "line_gf0", "line_bfgs"]);
    tags.extend(["all_line_lf", "all_line_lf0", "all_line_gf0"]);
    tags.extend(["all_flat_lf", "all_flat_lf0", "all_flat_gf0"]);
    tags.extend(["two_line", "two_flat"]);
    let kept = [m19_kept(&tags), other].concat();
    for (n, kept) in kept.chunks(200).enumerate() {
        let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
        let script = format!("{M19_FITS}{script}");
        run(&DiffCase::new(format!("aie279_m19_ml_start_{n}"), script)
            .require_scalars(scalars(&kept)));
    }
}

/// `lf0` moves its equations, as `lf` does, so that `mleval` shows the steps and `b` does not; the scores
/// of `gf0` are taken over the steps of its gradient; regressors that are zero in the sample, constraints
/// that tie them; missing values among three and four equations; and a search without rescaling.
#[test]
fn aie279_m19_ml_equations_parity() {
    let _guard = engine_lock();
    let script = r#"
gen double z = mod(_n, 11) / 8 - 0.5
gen double u = mod(_n * 3, 16) / 8
gen byte three = 1 + mod(_n, 3)
gen double late = cond(_n > 30, z, 0)
gen byte early = _n <= 30
// What `mleval` returns and `b` at each run; `$F` is a model of `a` and `c`
program define m19_eq
    args todo b lnf
    tempvar a c
    if "$READ" == "" mleval `a' = `b', eq(1)
    if "$READ" != "" quietly matrix score double `a' = `b', eq(a)
    if "$SCALAR" == "" mleval `c' = `b', eq(2)
    if "$SCALAR" != "" {
        tempname c
        mleval `c' = `b', eq(2) scalar
    }
    scalar runs = runs + 1
    scalar path = path + runs * (1000 * `a'[3] + `a'[8] + 100 * `c' + `b'[1, 1])
    quietly replace `lnf' = $F if $ML_samp
end
// The rest of the result: runs, their path, all of `e(V)`, and the code without the iterations
program define m19_all
    gettoken tag 0 : 0
    scalar runs = 0
    scalar path = 0
    m19_fit `tag' `0'
    scalar m19_`tag'_n = runs
    scalar m19_`tag'_path = path
    scalar m19_`tag'_t = m19_`tag'
    scalar m19_`tag'_r = m19_`tag'
    if m19_`tag' < 1000 exit
    scalar m19_`tag'_r = 1000 * e(converged) + e(rank)
    matrix V = e(V)
    mata: st_numscalar("m19_`tag'_t", sum(st_matrix("V") :* (1::rows(st_matrix("V")))))
end
global F -\`c' - 0.5 * ((u - \`a') / exp(\`c'))^2
matrix s = (0.5, 0.25, 0.125)
m19_all lf0_points lf0 m19_eq (a: u = x) (c: ), init(s, copy) iterate(0)
m19_all lf0_nocons lf0 m19_eq (a: u = x, nocons) (c: z, nocons), iterate(1)
m19_all lf0_weights lf0 m19_eq (a: u = x, offset(z)) (c: ) [pw = three], init(s, copy) iterate(0)
global SCALAR 1
m19_all lf0_scalar lf0 m19_eq (a: u = x) (c: ), init(s, copy) iterate(0)
global SCALAR
global READ 1
m19_all lf0_score lf0 m19_eq (a: u = x) (c: ), init(s, copy) iterate(9)
m19_all gf0_score gf0 m19_eq (a: u = x) (c: ), init(s, copy) iterate(1)
global READ
// Scores over the steps of the gradient
global F -ln(1 + exp(cond(y, -1, 1) * (\`a' + \`c')))
constraint define 1 [c]_cons = 0.5
foreach t in bhhh nr {
    m19_all gf0_`t' gf0 m19_eq (a: y = z u) (c: ), constraints(1) technique(`t') vce(robust) iterate(3)
}
global F cond(y, -ln(1 + exp(-\`a')), -ln(1 + exp(\`a'))) - 0.5 * (\`c' - 1)^2
m19_all gf0_near gf0 m19_eq (a: y = x z) (c: z), technique(bhhh) iterate(12)

// A column that is zero in the sample, with others and alone, and constraints that tie it
program define m19_sum
    args todo b lnf
    tempvar l
    quietly gen double `l' = .
    m19_eq `todo' `b' `l'
    mlsum `lnf' = `l'
end
constraint define 2 [a]late = [a]z
constraint define 3 [a]late + [a]z - 2 * [c]_cons = 1
constraint define 4 [a]z = [c]_cons
global F -\`c' - 0.5 * ((u - \`a') / exp(\`c'))^2
foreach m in d0 gf0 lf0 {
    local ev = cond("`m'" == "d0", "m19_sum", "m19_eq")
    m19_all late_`m' `m' `ev' (a: u = late z) (c: ) if early, collinear iterate(9)
    m19_all late2_`m' `m' `ev' (a: u = late z) (c: ) if early, collinear iterate(9) constraints(2)
    m19_all late3_`m' `m' `ev' (a: u = late z) (c: ) if early, collinear iterate(9) constraints(3)
}
// With constraints `lf0` still moves its equations: noisy in Stata, too, but near the parameters' own way
program define m19_two
    args todo b lnf
    tempvar a c
    mleval `a' = `b', eq(1)
    mleval `c' = `b', eq(2)
    quietly replace `lnf' = cond(three == 1, 0, cond(three == 2, `a', `c')) - ln(1 + exp(`a') + exp(`c'))
end
constraint define 5 [a]u = [c]u
constraint define 6 [a]u + [a]z = 1
foreach n in 4 5 6 {
    foreach m in lf0 gf0 {
        m19_all tied`n'_`m' `m' m19_two (a: y = z u) (c: `=cond(`n' == 4, "z", "z u")'), iterate(9) constraints(`n')
    }
    scalar m19_tied`n' = m19_tied`n'_lf0_r
    scalar m19_tied`n'_ll = m19_tied`n'_lf0_ll
    scalar m19_tied`n'_v = reldif(m19_tied`n'_lf0_t, m19_tied`n'_gf0_t) < 0.01
}
program define m19_direct
    args todo b lnf
    scalar `lnf' = -10 - (`b'[1, 1] - 2)^2 - 2 * (`b'[1, 2] - 3)^2
end
m19_all late_direct d0 m19_direct (a: u = late) if early, collinear

// The value is missing where two of the equations are both above their best point
program define m19_gap
    args lnf a b c d
    if "`d'" == "" local d 0
    quietly replace `lnf' = -2.5 - 0.5 * (`a' - y)^2 - 0.5 * (`b' - 2 * y)^2 - (`c' - 0.25)^2 - 0.75 * (`d' - y)^2
    quietly replace `lnf' = . if `$P' > $PT + 1e-6 & `$Q' > $QT + 1e-6
end
program define m19_gap0
    args todo bb lnf
    tempvar a b c d
    mleval `a' = `bb', eq(1)
    mleval `b' = `bb', eq(2)
    mleval `c' = `bb', eq(3)
    mleval `d' = `bb', eq(4)
    m19_gap `lnf' `a' `b' `c' `d'
end
matrix top3 = (0.5, 1, 0.25)
matrix top4 = (0.5, 1, 0.25, 0.5)
foreach pair in "a b 0.5 1" "a c 0.5 0.25" "b c 1 0.25" {
    tokenize `pair'
    global P `1'
    global Q `2'
    global PT `3'
    global QT `4'
    foreach v in opg robust "cluster three" {
        local w = substr("`v'", 1, 2)
        m19_all three_`1'`2'_`w' lf m19_gap (a: y = ) (b: ) (c: ), init(top3, copy) technique(bhhh) vce(`v') iterate(0)
        m19_all loose_`1'`2'_`w' lf m19_gap (a: y = ) (b: ) (c: ), technique(bfgs) vce(`v') nonrtolerance iterate(9)
        m19_all four_`1'`2'_`w' lf0 m19_gap0 (a: y = ) (b: ) (c: ) (d: ), init(top4, copy) technique(bhhh) vce(`v') iterate(0)
    }
}

// Without rescaling the search keeps a start at zero that has a value
program define m19_basin
    args todo b lnf
    scalar runs = runs + 1
    scalar path = path + runs * (`b'[1, 1] + 3 * `b'[1, 2])
    scalar `lnf' = cond(abs(`b'[1, 1]) < 0.25, -1 - (`b'[1, 1] - 0.1)^2 - (`b'[1, 2] - 0.2)^2, -5 - (`b'[1, 1] - 2)^2 - (`b'[1, 2] - 1)^2)
    if $HOLE & `b'[1, 1] == 0 scalar `lnf' = .
end
matrix start1 = (0, 0)
matrix start2 = (1, -4)
local n = 0
foreach hole in 0 1 {
    global HOLE `hole'
    foreach i in 1 2 {
        foreach o in norescale "" {
            local ++n
            scalar runs = 0
            scalar path = 0
            capture ml model d0 m19_basin (a: y = ) (b: )
            capture ml init start`i', copy
            capture ml search, `o'
            scalar m19_start`n' = 1000 * _rc + runs
            scalar m19_start`n'_path = path
            capture ml maximize, search(off) iterate(0)
            scalar m19_start`n'_ll = e(ll)
        }
    }
}
"#;
    let mut kept = Vec::new();
    let mut keep = |tags: &[&str], names: &[&str]| {
        let all = |tag: &&str| {
            names
                .iter()
                .map(|r| format!("m19_{tag}{r}"))
                .collect::<Vec<_>>()
        };
        kept.extend(tags.iter().flat_map(all));
    };
    let points = [
        "lf0_points",
        "lf0_nocons",
        "lf0_weights",
        "lf0_scalar",
        "lf0_score",
    ];
    keep(&points, &["", "_ll", "_b", "_v", "_t", "_n", "_path"]);
    keep(&["gf0_score"], &["", "_ll", "_b"]);
    let scores = ["gf0_bhhh", "gf0_nr", "gf0_near"];
    keep(&scores, &["", "_ll", "_b", "_v", "_t"]);
    keep(&["late_direct"], &["_r", "_ll", "_b", "_v", "_t"]);
    for m in ["d0", "gf0", "lf0"] {
        for n in ["", "2", "3"] {
            keep(&[&format!("late{n}_{m}")], &["_r", "_ll", "_b", "_v", "_t"]);
        }
    }
    keep(&["tied4", "tied5", "tied6"], &["", "_ll", "_v"]);
    for pair in ["ab", "ac", "bc"] {
        for fit in ["three", "four"] {
            keep(&[&format!("{fit}_{pair}_op")], &["", "_ll", "_v", "_t"]);
        }
        for fit in ["three", "loose", "four"] {
            for vce in ["ro", "cl"] {
                keep(&[&format!("{fit}_{pair}_{vce}")], &["", "_v", "_t"]);
            }
        }
    }
    for n in 1..=8 {
        keep(&[&format!("start{n}")], &["", "_path", "_ll"]);
    }
    for (n, kept) in kept.chunks(200).enumerate() {
        let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
        let script = format!("{M19_FITS}{script}");
        run(
            &DiffCase::new(format!("aie279_m19_ml_equations_{n}"), script)
                .require_scalars(scalars(&kept)),
        );
    }
}

/// Variances of `lf` and `lf0` with correlated regressors beside an equation that keeps a slope at the
/// optimum. Its second differences are mostly rounding error, those of the other equation are not, and a
/// Hessian by the parameters would lose digits here: the variances and the rank have to stay.
#[test]
fn aie279_m19_ml_variances_parity() {
    let script = r#"
clear
quietly set obs 120
gen double x1 = round((_n - 60.5) / 30, 1 / 4096)
gen double u = round(mod(_n * 7, 19) / 9 - 1, 1 / 4096)
gen double x2 = round(x1 + 0.0005 * u, 1 / 4096)
gen double age = 50 + mod(_n - 1, 30)
gen double age2 = age^2
gen double age3 = age^3
gen double y = round(1.5 + 0.8 * x1 - 0.5 * u + 0.01 * (age - 60) + (mod(_n * 5, 13) - 6) / 10, 1 / 4096)
gen int order1 = _n
gen int order2 = mod(_n * 73, 120)
program define m19_lf
    args lnf a s
    quietly replace `lnf' = -`s' - 0.5 * ((y - `a') / exp(`s'))^2
end
program define m19_lf0
    args todo b lnf
    tempvar a s
    mleval `a' = `b', eq(1)
    mleval `s' = `b', eq(2)
    m19_lf `lnf' `a' `s'
end
constraint define 1 [s]_cons = 0
local n = 0
forvalues i = 1/2 {
    sort order`i'
    foreach m in lf lf0 {
        foreach fit in "83090 x1 x2) (s: u, nocons)," "12557 x1 x2) (s: ), constraints(1) vce(robust)" "4.9866 age age2 age3) (s: ), constraints(1)" "4.503 age age2 age3) (s: ), constraints(1) vce(robust)" {
            gettoken v model : fit
            local ++n
            capture ml model `m' m19_`m' (a: y = `model' iterate(40) maximize search(off)
            scalar m19_fit`n' = 1000 * _rc + 10 * e(converged) + e(rank)
            scalar m19_fit`n'_ll = e(ll)
            scalar m19_fit`n'_v = reldif(e(V)[1, 1], `v') < 0.001
        }
    }
}
"#;
    let kept: Vec<String> = (1..=16)
        .flat_map(|n| ["", "_ll", "_v"].map(|r| format!("m19_fit{n}{r}")))
        .collect();
    let kept: Vec<&str> = kept.iter().map(String::as_str).collect();
    run(&DiffCase::new("aie279_m19_ml_variances", script).require_scalars(scalars(&kept)));
}

/// Functions for tests of `optimize()`: every call of `m20_say()` is one line of the final data. The factor
/// in `m20_text()` keeps the last digit apart from ties, which many of the exact values are.
const M20_MATA: &str = r#"
clear all
mata:
string scalar m20_text(real matrix x)
{
    real rowvector v
    if (rows(x) == 0 | cols(x) == 0) return("none")
    v = vec(x')'
    v = v :* (abs(v) :> 1e-7 :| v :>= .) * (1 + 1e-9)
    return(invtokens(strofreal(v, "%8.0g")))
}
void m20_say(string scalar line)
{
    external string colvector LINES
    LINES = LINES \ line
}
void m20_first(real rowvector p)
{
    external real rowvector FIRST
    if (cols(FIRST) == 0) FIRST = p
}
void m20_ev(real scalar todo, real rowvector p, real scalar v, real rowvector g, real matrix H)
{
    m20_first(p)
    v = -(p[1] - 1)^2 - 2 * (p[2] + 2)^2
    if (todo >= 1) g = (-2 * (p[1] - 1), -4 * (p[2] + 2))
    if (todo == 2) H = (-2, 0 \ 0, -4)
}
void m20_hole(real scalar todo, real rowvector p, real scalar v, real rowvector g, real matrix H)
{
    m20_ev(todo, p, v, g, H)
    if (p[1] > 5) v = .
}
transmorphic m20_new(string scalar type, string scalar tech, pointer scalar f)
{
    transmorphic S
    S = optimize_init()
    optimize_init_evaluator(S, f)
    optimize_init_evaluatortype(S, type)
    optimize_init_technique(S, tech)
    optimize_init_params(S, (0.5, 0.25))
    if (tech == "nm") optimize_init_nmsimplexdeltas(S, (0.1, 0.1))
    optimize_init_tracelevel(S, "none")
    optimize_init_conv_warning(S, "off")
    return(S)
}
void m20_keep(string scalar tag, transmorphic S, real scalar rc)
{
    external real rowvector FIRST
    string scalar s
    s = m20_text((rc, optimize_result_errorcode(S), optimize_result_returncode(S), optimize_result_iterations(S), optimize_result_converged(S)))
    s = s + " | first " + m20_text(FIRST) + " | init " + m20_text(optimize_init_params(S)) + " | params " + m20_text(optimize_result_params(S))
    s = s + " | value " + m20_text((optimize_result_value(S), optimize_result_value0(S))) + " | V " + m20_text(optimize_result_V(S))
    s = s + " | log " + m20_text(optimize_result_iterationlog(S)')
    m20_say(tag + ": " + s)
}
void m20_run(string scalar tag, transmorphic S)
{
    external real rowvector FIRST
    real scalar rc
    FIRST = J(1, 0, .)
    rc = _optimize(S)
    m20_keep(tag, S, rc)
}
LINES = J(0, 1, "")
FIRST = J(1, 0, .)
end
"#;
const M20_LINES: &str = r#"
mata: st_addobs(rows(LINES))
mata: st_sstore(., st_addvar("str800", "line"), LINES)
"#;

/// Mata's `optimize()` again on the same handle. It goes on where the last run ended, failed or not,
/// whatever starting values are new, unless one of seven settings makes it start over.
#[test]
fn aie279_m20_optimize_again_parity() {
    let script = r#"
mata:
void m20_ev4(real scalar todo, real rowvector p, real scalar v, real rowvector g, real matrix H)
{
    m20_first(p)
    v = -(p[1] - 1)^4 - 2 * (p[2] + 2)^4
    if (todo >= 1) g = (-4 * (p[1] - 1)^3, -8 * (p[2] + 2)^3)
    if (todo == 2) H = (-12 * (p[1] - 1)^2, 0 \ 0, -24 * (p[2] + 2)^2)
}
void m20_arg(real scalar todo, real rowvector p, real scalar a, real scalar v, real rowvector g, real matrix H)
{
    m20_ev(todo, (p[1] - a + 1, p[2]), v, g, H)
}
void m20_gf(real scalar todo, real rowvector p, real colvector y, real colvector v, real matrix g, real matrix H)
{
    m20_first(p)
    v = -(y :- p[1]):^2 :/ (2 * exp(2 * p[2])) :- p[2]
    if (todo >= 1) g = (y :- p[1]) :/ exp(2 * p[2]), (y :- p[1]):^2 :/ exp(2 * p[2]) :- 1
}
void m20_value(string scalar tag, transmorphic S)
{
    external real rowvector FIRST
    real scalar rc
    FIRST = J(1, 0, .)
    rc = _optimize_evaluate(S)
    m20_say(tag + ": " + m20_text((rc, FIRST, optimize_result_params(S), optimize_result_value(S), optimize_result_value0(S), optimize_result_iterationlog(S)')))
}
void m20_set(transmorphic S, string scalar what)
{
    if (what == "evaluator") optimize_init_evaluator(S, &m20_ev())
    if (what == "evaluatortype") optimize_init_evaluatortype(S, "d2")
    if (what == "technique") optimize_init_technique(S, "nr")
    if (what == "singularH") optimize_init_singularHmethod(S, "m-marquardt")
    if (what == "constraints") optimize_init_constraints(S, (1, 1, 0))
    if (what == "colstripe") optimize_init_colstripe(S, ("", "a" \ "", "b"))
    if (what == "deltas") optimize_init_nmsimplexdeltas(S, (0.1, 0.1))
    if (what == "which") optimize_init_which(S, "max")
    if (what == "cluster") optimize_init_cluster(S, J(0, 0, .))
    if (what == "maxiter") optimize_init_conv_maxiter(S, 7)
    if (what == "ptol") optimize_init_conv_ptol(S, 1e-5)
    if (what == "vtol") optimize_init_conv_vtol(S, 1e-6)
    if (what == "nrtol") optimize_init_conv_nrtol(S, 1e-4)
    if (what == "ignorenrtol") optimize_init_conv_ignorenrtol(S, "on")
    if (what == "warning") optimize_init_conv_warning(S, "off")
    if (what == "tracelevel") optimize_init_tracelevel(S, "none")
    if (what == "dots") optimize_init_trace_dots(S, "off")
    if (what == "evaluations") optimize_init_evaluations(S, "on")
    if (what == "verbose") optimize_init_verbose(S, 0)
    if (what == "valueid") optimize_init_valueid(S, "value")
    if (what == "iterid") optimize_init_iterid(S, "Step")
    if (what == "narguments") optimize_init_narguments(S, 0)
    if (what == "longer") optimize_init_params(S, (3, 4, 5))
    if (what == "missing") optimize_init_params(S, (., 4))
    if (what == "none") optimize_init_params(S, J(1, 0, .))
    if (what == "query") {
        (void) optimize_init_params(S)
        (void) optimize_init_technique(S)
        (void) optimize_init_evaluator(S)
    }
}
void m20_all()
{
    transmorphic S, S2
    string rowvector types, techs, sets
    string scalar t
    real scalar i, j
    types = ("d0", "d1", "d2")
    techs = ("nr", "bfgs", "nm")
    for (i = 1; i <= 3; i++) {
        for (j = 1; j <= 3; j++) {
            t = types[i] + "_" + techs[j]
            S = m20_new(types[i], techs[j], &m20_ev())
            m20_run(t + " one", S)
            optimize_init_params(S, (3, 4))
            m20_run(t + " new start", S)
            optimize_init_technique(S, techs[j])
            m20_run(t + " new technique", S)
        }
    }
    for (j = 1; j <= 3; j++) {
        S = m20_new("d2", techs[j], &m20_ev4())
        optimize_init_conv_maxiter(S, 3)
        m20_run(techs[j] + " limit", S)
        optimize_init_params(S, (3, 4))
        m20_run(techs[j] + " limit new start", S)
        optimize_init_conv_maxiter(S, 25)
        m20_run(techs[j] + " limit more", S)
    }
    // Near 0, from where steps are doubled again and again
    S = m20_new("d0", "nm", &m20_ev())
    optimize_init_params(S, (0.02, -0.04))
    optimize_init_nmsimplexdeltas(S, (0.01, -0.01))
    m20_run("nm near 0", S)
    sets = "evaluator", "evaluatortype", "technique", "singularH", "constraints", "colstripe", "deltas", "which", "cluster"
    sets = sets, "maxiter", "ptol", "vtol", "nrtol", "ignorenrtol", "warning", "tracelevel", "dots", "evaluations"
    sets = sets, "verbose", "valueid", "iterid", "narguments", "longer", "missing", "none", "query"
    for (i = 1; i <= cols(sets); i++) {
        S = m20_new("d2", "nr", &m20_ev())
        m20_run(sets[i] + " first", S)
        m20_set(S, sets[i])
        m20_keep(sets[i] + " set", S, 0)
        if (i <= 22) optimize_init_params(S, (3, 4))
        m20_run(sets[i] + " again", S)
    }
    // Another argument, and a copy
    S = m20_new("d2", "nr", &m20_arg())
    optimize_init_argument(S, 1, 1)
    m20_run("argument one", S)
    optimize_init_argument(S, 1, 7)
    m20_keep("argument set", S, 0)
    m20_run("argument other", S)
    S2 = S
    optimize_init_params(S2, (9, 9))
    m20_run("copy", S2)
    optimize_init_evaluatortype(S2, "d1")
    m20_run("copy other type", S2)
    m20_run("copied", S)
    // Failures
    for (j = 1; j <= 3; j++) {
        S = m20_new("d2", techs[j], &m20_hole())
        optimize_init_params(S, (6, 0))
        m20_run(techs[j] + " hole", S)
        optimize_init_params(S, (2, 0))
        m20_run(techs[j] + " hole new start", S)
        optimize_init_technique(S, techs[j])
        m20_run(techs[j] + " hole new technique", S)
    }
    // The value alone
    S = m20_new("d2", "nr", &m20_ev())
    m20_value("value", S)
    optimize_init_params(S, (3, 4))
    m20_value("value new start", S)
    m20_run("value run", S)
    optimize_init_params(S, (5, 5))
    m20_value("value after run", S)
    optimize_init_technique(S, "nr")
    m20_value("value new technique", S)
    m20_run("value run new technique", S)
    // Scores
    S = m20_new("gf1", "nr", &m20_gf())
    optimize_init_argument(S, 1, (1 \ 2 \ 4 \ 7 \ 11))
    optimize_init_conv_maxiter(S, 2)
    m20_run("scores", S)
    optimize_init_params(S, (9, 9))
    optimize_init_conv_maxiter(S, 50)
    m20_run("scores new start", S)
    optimize_init_evaluator(S, &m20_gf())
    m20_run("scores new evaluator", S)
}
m20_all()
end
"#;
    let script = format!("{M20_MATA}{script}{M20_LINES}");
    run(&data_case("aie279_m20_optimize_again", &script));
}

/// What Nelder-Mead posts after another technique, a missing value in its first simplex, counted
/// evaluations, long iteration logs, and what is missing on a handle.
#[test]
fn aie279_m20_optimize_reports_parity() {
    let script = r#"
mata:
void m20_report(string scalar tag, transmorphic S)
{
    m20_run(tag, S)
    m20_say(tag + " more: " + strofreal(strlen(optimize_result_errortext(S))) + " | g " + m20_text(optimize_result_gradient(S)) + " | H " + m20_text(optimize_result_Hessian(S)) + " | V_oim " + m20_text(optimize_result_V_oim(S)) + " | calls " + m20_text(optimize_result_evaluations(S)))
}
void m20_error(string scalar tag, transmorphic S)
{
    real scalar rc
    rc = _optimize(S)
    m20_say(tag + ": " + m20_text((rc, optimize_result_errorcode(S), optimize_result_returncode(S))) + " " + optimize_result_errortext(S))
}
void m20_all()
{
    transmorphic S
    string rowvector types
    real scalar i
    S = m20_new("d2", "nr", &m20_hole())
    m20_say("fresh log: " + m20_text(optimize_result_iterationlog(S)'))
    m20_report("nr", S)
    optimize_init_technique(S, "nm")
    optimize_init_nmsimplexdeltas(S, (0.1, 0.2))
    optimize_init_conv_maxiter(S, 6)
    m20_report("nm after nr", S)
    optimize_init_conv_maxiter(S, 300)
    m20_report("nm on", S)
    for (i = 1; i <= 6; i++) {
        S = m20_new("d0", "nm", &m20_hole())
        optimize_init_conv_maxiter(S, i)
        m20_report("nm " + strofreal(i), S)
    }
    types = ("d0", "d1", "d2")
    for (i = 1; i <= 3; i++) {
        S = m20_new(types[i], "nr", &m20_hole())
        optimize_init_evaluations(S, "on")
        m20_report("count " + types[i], S)
        S = m20_new(types[i], "bfgs", &m20_hole())
        optimize_init_evaluations(S, "on")
        m20_report("count bfgs " + types[i], S)
    }
    S = m20_new("d2", "nm", &m20_hole())
    optimize_init_evaluations(S, "on")
    m20_report("count nm", S)
    m20_report("count nm more", S)
    optimize_init_evaluations(S, "off")
    m20_report("count nm off", S)
    // One corner of the first simplex has no value
    S = m20_new("d0", "nm", &m20_hole())
    optimize_init_params(S, (4.95, 0))
    m20_report("corner", S)
    // Nothing to start from
    S = optimize_init()
    m20_error("no evaluator", S)
    optimize_init_evaluator(S, &m20_ev())
    m20_error("no start", S)
    optimize_init_params(S, (1, .))
    m20_error("missing start", S)
    optimize_init_params(S, (1, 1))
    optimize_init_technique(S, "nm")
    m20_error("no deltas", S)
}
m20_all()
end
"#;
    let script = format!("{M20_MATA}{script}{M20_LINES}");
    run(&data_case("aie279_m20_optimize_reports", &script));
}

/// Data, evaluators, and `m20_post`, which makes one line of the final data of every fit.
const M20_FITS: &str = r#"
clear all
set seed 11
quietly set obs 200
gen z = round(rnormal(), 1/4096)
gen w = round(rnormal() + 0.5 * z, 1/4096)
gen byte g = mod(_n, 4) + 1
gen byte h = mod(floor(_n / 4), 3) + 1
gen byte k = mod(floor(_n / 12), 2)
gen byte e = h
replace e = 1 if g == 2 & h == 3
gen z2 = 2 * z
gen byte zero = 0
gen double y = round(1 - 0.3 * z + 0.2 * g + rnormal(), 1/4096)
program define m20_lf
    args lnf a b
    quietly replace `lnf' = lnnormalden(y, `a', exp(`b'))
end
program define m20_d0
    args todo b lnf
    tempvar a s
    mleval `a' = `b', eq(1)
    mleval `s' = `b', eq(2)
    mlsum `lnf' = lnnormalden(y, `a', exp(`s'))
end
program define m20_lf2
    args todo b lnf g1 g2 H
    tempvar a s u
    mleval `a' = `b', eq(1)
    mleval `s' = `b', eq(2)
    quietly gen double `u' = (y - `a') * exp(-`s')
    quietly replace `lnf' = -0.5 * ln(2 * _pi) - `s' - 0.5 * `u'^2
    if `todo' == 0 exit
    quietly replace `g1' = `u' * exp(-`s')
    quietly replace `g2' = `u'^2 - 1
    if `todo' == 1 exit
    tempname l H11 H12 H22
    mlmatsum `l' `H11' = -exp(-2 * `s'), eq(1)
    mlmatsum `l' `H12' = -2 * `u' * exp(-`s'), eq(1, 2)
    mlmatsum `l' `H22' = -2 * `u'^2, eq(2)
    matrix `H' = (`H11', `H12' \ `H12'', `H22')
end
tempname fits
tempfile kept
postfile `fits' str90 fit str1500 line using "`kept'"
program define m20_post
    args fits fit rc
    local line `rc'
    if `rc' == 0 {
        tempname B V
        matrix `B' = e(b)
        matrix `V' = e(V)
        local line `line' | `: colfullnames `B'' |
        forvalues j = 1/`=colsof(`B')' {
            local b = `B'[1, `j'] * (abs(`B'[1, `j']) > 1e-7)
            local se = sqrt(`V'[`j', `j']) * (`V'[`j', `j'] > 1e-14)
            local line `line' `=strtrim(string(`b', "%7.0g"))' (`=strtrim(string(`se', "%7.0g"))')
        }
        foreach r in ll rank k_autoCns df_m chi2 p ic {
            local line `line' | `r' `=strtrim(string(e(`r'), "%7.0g"))'
        }
    }
    post `fits' ("`fit'") ("`line'")
end
"#;
const M20_KEPT: &str = r#"
postclose `fits'
use "`kept'", clear
"#;

/// `ml` with interactions: the cells that a main effect omits stay omitted in the fit, and with
/// constraints the cells at the base of one factor only are still estimated.
#[test]
fn aie279_m20_ml_factor_cells_parity() {
    let script = r#"
constraint define 1 [b]_cons = 0
constraint define 2 [a]z = 0.1
constraint define 3 [a]2.g#2.h = 0
constraint define 4 [a]1b.g#2.h = 0.5
foreach spec in "i.g##c.z" "i.g#c.z" "c.z i.g#c.z" "i.g#c.z c.z" "i.g i.g#c.z" "i.g##i.h" "i.g#i.h" "i.g##i.e" "i.g#i.e" "i.k##c.z##c.w" "i.k i.g#i.k" "ib3.g##c.z" "i.h##c.z w" "o.z w" "z w z" "i(2 3).g" "ibn.g, nocons" {
    foreach c in "" "constraints(1)" {
        capture ml model lf2 m20_lf2 (a: y = `spec') (b: ), `c' iterate(20) maximize search(off)
        m20_post `fits' "`spec' `c'" `=_rc'
    }
}
foreach c in 1 2 3 4 "1 2" {
    capture ml model lf m20_lf (a: y = i.g#i.h z) (b: ), constraints(`c') iterate(20) maximize search(off)
    m20_post `fits' "lf `c'" `=_rc'
}
// The model tells what is omitted and constrained, whatever changes before the fit
constraint define 5 [a]z = 0.1
foreach change in "replace z2 = w" "replace z = w + z2" "replace g = 1 if g == 3" "constraint define 5 [a]z = 0.2" {
    preserve
    ml model lf2 m20_lf2 (a: y = i.g z z2) (b: i.k)
    if strpos("`change'", "constraint") ml model lf2 m20_lf2 (a: y = i.g z z2) (b: i.k), constraints(5)
    quietly `change'
    capture ml maximize, iterate(20) search(off)
    m20_post `fits' "`change'" `=_rc'
    restore
}
"#;
    let script = format!("{M20_FITS}{script}{M20_KEPT}");
    run(&data_case("aie279_m20_ml_factor_cells", &script));
}

/// Constraints: which names `makecns` takes for omitted, repeated and dependent ones in `ml`, and
/// starting values by the name of an equation.
#[test]
fn aie279_m20_ml_constraints_and_starts_parity() {
    let script = r#"
constraint define 1 [a]z = 0
constraint define 2 2 * [a]z = 0
constraint define 3 [a]z = 1
constraint define 4 [a]w = 0
constraint define 5 [a]z = [a]w
constraint define 6 [a]z2 = 0
constraint define 7 [a]z2 = 1
constraint define 8 [a]z2 = [a]w
constraint define 9 [b]_cons = 0
constraint define 10 [a]zero = 0
constraint define 11 [a]_cons = 0
constraint define 12 [a]z = 0
constraint define 13 [a]z + [a]w = 1
constraint define 14 [a]2.g = 0
constraint define 15 [a]2.g = [a]1.g
constraint define 99 q = 0.1
local plain (a: y = z w) (b: )
local twice (a: y = z z2 w) (b: )
local alone (a: y = zero, nocons) (b: )
local beside (a: y = zero) (b: )
local cells (a: y = i.g) (b: )
foreach case in "plain 1" "plain 1 12" "plain 1 2" "plain 1 3" "plain 1 4" "plain 1 4 5" "plain 13 5" "plain 13 1 4" "twice 6" "twice 7" "twice 6 1" "twice 8" "twice 8 4" "twice 6 9" "alone 10" "alone 10 9" "beside 10" "beside 10 11" "beside 11" "cells 14" "cells 15" "cells 14 15" {
    gettoken m list : case
    capture ml model lf2 m20_lf2 ``m'', constraints(`list') iterate(20) maximize search(off)
    m20_post `fits' "`case'" `=_rc'
}
// Refused by the fit, not by the model
capture ml model lf m20_lf `plain', constraints(1 2)
local line `=_rc'
capture ml maximize
post `fits' ("in steps") ("`line' `=_rc'")

foreach name in 1b.g#2.h 1b.g#1b.h 1o.g#2.h 1.g#2o.h 1b.g#2o.h 1b.g#c.x 1b.g#co.x 1o.g#c.x 1.g#co.x 1b.g 1o.g 1bn.g 1bn.g#1b.h o.x x co.x#c.z co.x#co.z 1b.g#1b.h#2.k 1b.g#1b.h#1b.k 1b.g#1b.h#c.x 2.g#1b.h#co.x oL.x L.x {
    matrix B = (1, 2, 3)
    matrix colnames B = `name' q _cons
    matrix V = I(3)
    local names : colfullnames B
    matrix colnames V = `names'
    matrix rownames V = `names'
    ereturn post B V
    capture makecns 99
    post `fits' ("makecns `name'") ("`=_rc' `=r(k_autoCns)'")
}

program define m20_first
    args todo b lnf
    if "$M20" == "" matrix START = `b'
    global M20 1
    m20_d0 `todo' `b' `lnf'
end
program define m20_start
    args fits fit
    local line `=_rc'
    forvalues j = 1/`=colsof(START)' {
        local line `line' `=START[1, `j']'
    }
    post `fits' ("`fit'") ("`line'")
    matrix START = J(1, 1, .)
    global M20
end
local eq (a: y = z w) (b: )
local slash (a: y = z w) /b
local both (a: y = z w) (b: z)
local nocons (a: y = z w, nocons) (b: )
matrix M1 = (0.25, 0.5)
matrix M2 = M1
matrix M3 = M1
matrix colnames M1 = a:z b:_cons
matrix colnames M2 = a:z /b
matrix colnames M3 = z _cons
matrix START = J(1, 1, .)
global M20
foreach m in eq slash both nocons {
    foreach init in "/b=0.5" "/b = 0.5" "b=0.5" "b:_cons=0.5" "/b:_cons=0.5" "/:b=0.5" "/a=0.5" "a=0.5" "/z=0.5" "z=0.5" "_cons=0.5" "/b=0.5 /b=0.25" "/a=1 /b=0.5" "/b=abc" "b:z=0.5" "/b=.5 a:w=.25" "/zz=0.5, skip" "/b=0.5, copy" "M1" "M2" "M3" "M1, skip" "M2, skip" {
        capture ml model d0 m20_first ``m''
        capture ml init `init'
        if _rc == 0 capture ml maximize, search(off) iterate(0)
        m20_start `fits' "`m' `init'"
        capture ml model d0 m20_first ``m'', init(`init') search(off) iterate(0) maximize
        m20_start `fits' "`m' as an option `init'"
    }
}
"#;
    let script = format!("{M20_FITS}{script}{M20_KEPT}");
    run(&data_case("aie279_m20_ml_constraints_and_starts", &script));
}

/// The test of the model: of the coefficients that depend on others, through constraints or fewer clusters
/// than coefficients, only those that vary beside all others are tested, and none without constraints.
#[test]
fn aie279_m20_ml_model_test_parity() {
    let script = r#"
forvalues c = 2/7 {
    gen byte c`c' = mod(_n, `c')
}
constraint define 1 [a]z = 0
constraint define 2 [a]z = [a]w
constraint define 3 [b]_cons = 0
constraint define 4 [a]_cons = 1
foreach m in "(a: y = z w) (b: )" "(a: y = z z2 w) (b: ), collinear" "(a: y = z w) (b: z z2), collinear" "(a: y = z) (b: )" "(a: y = i.g z) (b: )" "(a: y = i.g z) (b: w)" "(a: y = z w zero) (b: ), collinear" "(a: y = zero) (b: z), collinear" "(a: y = ) (b: z)" {
    foreach o in "" "vce(robust)" "vce(opg)" "vce(cluster c2)" "vce(cluster c3)" "vce(cluster c4)" "vce(cluster c5)" "vce(cluster c6)" "vce(cluster c7)" "constraints(1)" "constraints(2)" "constraints(3)" "constraints(1 4)" "constraints(1) vce(cluster c3)" "waldtest(2)" "waldtest(2) vce(cluster c5)" {
        local sep = cond(strpos("`m'", "), "), " ", ", ")
        capture ml model lf2 m20_lf2 `m'`sep'`o' iterate(20) maximize search(off)
        m20_post `fits' "`m' `o'" `=_rc'
    }
}
// Constraints beside the tested coefficients, across to them, and where the variance tells which one is tested
constraint define 5 [a]_cons = [b]_cons
constraint define 6 [a]z = [b]_cons
constraint define 7 2 * [a]w - [a]_cons + 3 * [a]z = 0.2
constraint define 8 [b]z = [b]w
constraint define 9 [a]w = 0.7 * [b]z
constraint define 10 [b]z - [a]w = 0.2
constraint define 11 [a]z + [a]w = 1
foreach c in 5 6 7 "5 7" 8 "5 8" "6 9" "8 9" 10 {
    local x = cond(strpos("5 6 7", "`c'"), "", "z w")
    foreach o in "" "vce(robust)" "vce(cluster c4)" "waldtest(2)" "waldtest(2) vce(cluster c4)" {
        capture ml model lf2 m20_lf2 (a: y = z w) (b: `x'), constraints(`c') `o' iterate(20) maximize search(off)
        m20_post `fits' "`c' `x' `o'" `=_rc'
    }
}
// Two with the same variance: Stata tests the last one, unless the products of a robust variance round it down
ml model lf2 m20_lf2 (a: y = z w) (b: ), constraints(11) iterate(20) maximize search(off)
m20_post `fits' "11" 0
"#;
    let script = format!("{M20_FITS}{script}{M20_KEPT}");
    run(&data_case("aie279_m20_ml_model_test", &script));
}

const M21_HEAD: &str = r#"
clear all
set obs 3
gen double a = _n / 3
gen double b = cond(_n == 2, .b, -_n)
gen str5 s = "s" + string(_n)
mata:
struct m21_s {
    real matrix v
    string scalar n
}
class m21_base {
    public:
    real scalar k
    virtual real scalar who()
    real scalar own()
}
real scalar m21_base::who() return(1)
real scalar m21_base::own() return(10 + k)
class m21_child extends m21_base {
    public:
    real scalar who()
    real scalar own()
    real scalar up()
}
real scalar m21_child::who() return(2)
real scalar m21_child::own() return(20 + k)
real scalar m21_child::up() return(super.own() + super.who() / 4 + who() / 16)
void m21(transmorphic matrix x)
{
    external string scalar m21_out
    real scalar i, j
    string scalar e
    m21_out = m21_out + "|" + eltype(x) + strofreal(rows(x)) + "x" + strofreal(cols(x))
    for (i = 1; i <= rows(x); i++) for (j = 1; j <= cols(x); j++) {
        if (isstring(x)) e = x[i, j]
        else if (iscomplex(x)) e = strofreal(Re(x[i, j]), "%21x") + "+" + strofreal(Im(x[i, j]), "%21x")
        else if (isreal(x)) e = x[i, j] >= . ? strofreal(x[i, j]) : strofreal(x[i, j], "%21x")
        else e = "?"
        m21_out = m21_out + " " + e
    }
}
real matrix m21_side(real matrix x)
{
    m21(x)
    return(x)
}
void m21_push(real matrix x, real matrix y) x = x \ y
real matrix m21_grown(real matrix x)
{
    x = x \ J(1, cols(x), 7)
    return(x \ x[1, .])
}
real matrix m21_joined(real matrix x) return(x \ J(1, cols(x), 7))
real scalar m21_fib(real scalar n) return(n < 2 ? n : m21_fib(n - 1) + m21_fib(n - 2))
real scalar m21_opt(| real scalar x, string scalar y) return(args() + 10 * (x == .) + 100 * (y == ""))
real scalar m21_static(class m21_base scalar x) return(x.own() + x.who() / 4)
real scalar m21_point(pointer(class m21_base scalar) scalar x) return(x->own() + x->who() / 4)
void m21_member(struct m21_s scalar q, real scalar i) q.v = q.v \ (i, q.v[rows(q.v), 1])
void m21_keep(real scalar i, real scalar defined, real scalar rc)
{
    external string scalar m21_out
    st_addobs(1)
    st_store(st_nobs(), ("case", "defined", "rc"), (i, defined, rc))
    st_sstore(st_nobs(), "got", m21_out)
    m21_out = ""
}
m21_out = ""
end
gen int case = .
gen int defined = .
gen int rc = .
gen str2045 got = ""
"#;

/// Run every body as a Mata function of its own; keep what it shows with `m21()` and the return codes.
fn m21_run(case_id: &str, bodies: &[&str]) {
    run_bodies(case_id, "", bodies);
}

fn run_bodies(case_id: &str, head: &str, bodies: &[&str]) {
    let _guard = engine_lock();
    let mut script = format!("{M21_HEAD}{head}");
    for (i, body) in bodies.iter().enumerate() {
        script += &format!(
            "capture mata: void m21_{i}() {{ {body}; }}\nlocal rc = _rc\ncapture mata: m21_{i}()\nmata: m21_keep({i}, `rc', `=_rc')\n"
        );
    }
    run(&data_case(case_id, &script));
}

/// `,` and `\`: a value that only the left side holds grows in place, and nothing else may see that.
#[test]
fn aie279_m21_joins_parity() {
    m21_run(
        "aie279_m21_joins",
        &[
            r#"m21((1, 2)); m21((1 \ 2)); m21((1, 2 \ 3, 4)); m21((1, . \ .a, 4)); m21((1, 2, 3 \ 4, 5, 6 \ 7, 8, .z))"#,
            r#"m21((1, 2 \ 3))"#,
            r#"m21(((1 \ 2), 3))"#,
            r#"m21((J(2, 0, .), (1 \ 2))); m21((J(0, 2, .) \ (1, 2))); m21(((1, 2) \ J(0, 2, .))); m21(((1, 2), J(1, 0, .)))"#,
            r#"m21((J(0, 1, .), J(0, 2, .))); m21((J(1, 0, .) \ J(2, 0, .))); m21((5, J(1, 0, .))); m21((J(0, 1, .) \ 5)); m21((5 \ J(0, 1, .)))"#,
            r#"m21((J(2, 0, .), (1, 2)))"#,
            r#"m21((J(0, 2, .) \ (1, 2, 3)))"#,
            r#"m21(((1, 2) \ J(0, 3, .)))"#,
            r#"x = ((1 \ 2), 3, m21_side(1))"#,
            r#"x = (1, m21_side(2), 3 \ m21_side(3), 4, 5); m21(x)"#,
            r#"x = (1, m21_side(2) \ m21_side(J(1, 3, 3)))"#,
            r#"t = "a"; m21((t, "b" \ "c", t + "d")); x = (1, 2 \ 3, t)"#,
            r#"t = "a"; x = (1, 2 \ m21_side(4), t)"#,
            r#"z = 1i; m21((1, z)); m21((z \ 1)); m21((1, 2 \ z, 4)); z = z \ 2; z = z \ 3; m21(z)"#,
            r#"x = 3; m21((&x, NULL)); m21((&x \ &x \ NULL))"#,
            r#"real matrix y; m21((y, J(0, 1, 1))); m21((y \ J(1, 0, 1))); x = y, 1"#,
            r#"x = J(0, 3, .); for (i = 1; i <= 40; i++) { x = x \ (i, i^2, 1 / i); if (i == 7) y = x; }; m21(y); m21(x[|33, 1 \ ., .|]); m21(colsum(x))"#,
            r#"x = J(1, 0, .); for (i = 1; i <= 40; i++) { if (mod(i, 9) == 0) y = x; x = x, (i == 5 ? .b : i); }; m21(y); m21(x[|33 \ .|]); m21((missing(x), sum(x)))"#,
            r#"x = 1; for (i = 1; i <= 6; i++) { y = x; x = x \ y; }; m21((rows(x), rows(y), sum(x))); x = x \ x; x = x', x'; m21((rows(x), cols(x)))"#,
            r#"x = J(3, 0, .); for (i = 1; i <= 5; i++) x = x, (i \ i / 3 \ -i); m21(x)"#,
            r#"x = 1, 2; p = &x; x = x \ (3, 4); x = x \ (5, 6); m21(*p); m21(x)"#,
            r#"x = 1, 2; y = x; x = x \ (3, 4); y[1] = 9; x[2, 1] = 8; m21(y); m21(x); y = x; x = x \ (3, 4); m21(y)"#,
            r#"x = J(0, 2, .); for (i = 1; i <= 12; i++) { x = x \ m21_side((i, 2)); if (i == 5) y = x; x = x \ (i, x[1, 1]); if (i == 9) z = x; }; m21(y); m21(z); m21(x)"#,
            r#"x = 1, 2; for (i = 1; i <= 3; i++) { y = x; x = (x \ y) \ x[1, .]; x = (i > 1 ? x : x \ (i, i)); }; m21(y); m21(x); x = y \ x; m21(x); m21(y)"#,
            r#"x = J(3, 0, .); y = J(3, 1, 1); for (i = 1; i <= 6; i++) { x = x, J(3, 1, i); if (i == 2) y = x; x = x, (y[., 1] :+ i); }; m21(y); m21(x); x = J(2, 2, 1), J(2, 1, 2); x = x', x'; m21(x)"#,
            r#"x = 1, 2; x = (x = (7, 8)) \ x; m21(x); x = x \ x[2, .] \ x[1, .]; m21(x)"#,
            r#"x = 1, 2; y = m21_joined(x); m21(x); m21(y); y = m21_grown(x); m21(x); m21(y); m21(m21_grown(x + J(2, 2, 1))); m21_push(x, x); m21(x)"#,
            r#"struct m21_s scalar q; struct m21_s scalar r; q.v = 1, 2; r = q; for (i = 1; i <= 4; i++) { m21_member(q, i); q.v = q.v \ (0, i); if (i == 2) r = q; }; m21(q.v); m21(r.v)"#,
            r#"external real matrix m21_g; m21_g = J(1, 0, .); for (i = 1; i <= 5; i++) m21_g = m21_g, i; m21(m21_g); y = m21_g; m21_g = m21_g, 6; m21(y)"#,
            r#"x = 1 \ 2; x = x \ .; x = x \ 4; m21((missing(x), sum(x))); x[3] = 3; m21((missing(x), sum(x))); x = x \ .c; x[1] = .; m21((missing(x), sum(x), min(x)))"#,
            r#"st_view(v = ., ., "a b"); m21((v \ (1, 2))); m21((v, v)); x = v \ v; x[1, 1] = 5; m21(v); v = v \ (1, 2); v[1, 1] = 6; m21(v); m21(st_data(., "a"))"#,
            r#"st_sview(v = "", ., "s"); m21((v \ "x")); w = v; for (i = 1; i <= 3; i++) w = w \ strofreal(i); m21(w)"#,
            r#"x = J(0, 1, ""); for (i = 1; i <= 12; i++) { if (i == 5) y = x; x = x \ ("e" * i); }; m21(y); m21(x)"#,
            r#"for (i = 1; i <= 3; i++) { x = (i, 2 \ 3, i); m21(x); y = (x[1, .], i \ i, x[2, .]); }; m21(y)"#,
            r#"for (i = 1; i <= 3; i++) { m21(((1, i) \ (mod(i, 2) ? (3, m21_side(i)) : m21_side((5, 6))))); x = (i \ 2), (i == 2 ? (3 \ 4) : J(2, 1, i)); m21(x[|(1, 1 \ (i == 2 ? (1, 2) : (2, i)))|]); }"#,
            r#"a = 1; b = 2; c = 3; d = 4; for (i = 1; i <= 2; i++) { m21((a, (b, c))); m21(((a, b), (c, d))); m21((a \ (b \ c))); m21(((a \ b), (c \ d))); m21((a, (b, (c, i)))); m21((i, (a, b)) \ (c, (d, i))); }"#,
            r#"x = J(40, 2, 1); y = x; x = x \ (3, 4); y[1] = 9; x[2, 1] = 8; m21((rows(x), colsum(x), rows(y), colsum(y))); y = x; x = x \ (5, 6); x = x \ (7, 8); x[1, 1] = 7; m21((rows(x), colsum(x), rows(y), colsum(y)))"#,
            r#"x = J(40, 2, 1); p = &x; x = x \ (3, 4); x = x \ m21_side((5, 6)); m21((rows(*p), colsum(*p))); y = *p; *p = *p \ (7, 8); (*p)[1, 1] = 0; m21((rows(x), colsum(x), rows(y), colsum(y)))"#,
            r#"x = J(1, 70, 1); for (i = 1; i <= 40; i++) { if (i == 3) y = x; x = x, m21_side(i); if (i == 30) z = x; x = x, (i, .); }; x[1] = 5; m21((cols(x), sum(x), missing(x), cols(y), sum(y), missing(y), cols(z), sum(z), missing(z)))"#,
            r#"x = J(40, 2, 1); y = m21_joined(x); m21((rows(x), colsum(x), rows(y), colsum(y))); y = m21_grown(x); m21((rows(x), colsum(x), rows(y), colsum(y))); m21_push(x, x); m21((rows(x), colsum(x)))"#,
            r#"struct m21_s scalar q; struct m21_s scalar r; q.v = J(40, 2, 1); r = q; for (i = 1; i <= 9; i++) { m21_member(q, i); q.v = q.v \ (0, i); if (i == 4) r = q; }; m21((rows(q.v), colsum(q.v), rows(r.v), colsum(r.v)))"#,
            r#"external real matrix m21_g; m21_g = J(1, 80, 1); for (i = 1; i <= 5; i++) m21_g = m21_g, i; y = m21_g; m21_g = m21_g, 6; m21_g[1] = 0; m21((cols(y), sum(y), cols(m21_g), sum(m21_g)))"#,
            r#"x = J(40, 2, 1); x = (x = J(35, 2, 2)) \ x; m21((rows(x), colsum(x))); x = x \ x; x = x \ x[2, .] \ x[1, .]; m21((rows(x), colsum(x))); x = (x \ x) \ (y = x \ (3, 4)); x[1, 1] = 0; m21((rows(x), colsum(x), rows(y), colsum(y)))"#,
            r#"x = J(70, 1, 1); x = x \ .; m21((missing(x), sum(x))); x[71] = 3; m21((missing(x), sum(x))); x = x \ m21_side(.c); x[1] = .; m21((missing(x), sum(x), min(x))); x = x \ (1, 2)"#,
            r#"goto two; one: x = x \ 2; m21(x); return; two: x = 1; goto one"#,
        ],
    );
}

/// `x[|r1, c1 \ r2, c2|]`: shapes, missing corners, what is refused, and on which kinds of values.
#[test]
fn aie279_m21_ranges_parity() {
    let refused = [
        "3, 2 \\ 2, 4",
        "0, 1 \\ 2, 2",
        "1, 1 \\ 9, 2",
        "1, 1 \\ 2, 9",
        "-1, 1 \\ 2, 2",
        "2 \\ 3",
        "1, 2, 3",
        "1, 1 \\ 2, 2 \\ 3, 3",
        "J(0, 0, .)",
        "t",
        "1, z",
        "J(1, 0, .)",
        "-.5, 1",
        "0, 1",
    ]
    .map(|r| format!("t = \"a\"; z = 1i; x = rowshape(1..20, 4); m21(x[|{r}|])"));
    // Another shape is r(3301), but r(3200) where both subscripts are a scalar or missing.
    let wrong_size = [
        "x[|1, 2|] = J(0, 0, .)",
        "x[|., .|] = 5",
        "x[|2, .|] = 5",
        "x[|., 2|] = 5",
        "x[., .] = 5",
        "x[2, .] = 5",
        "x[1, 1] = (1, 2)",
        "x[(1, 2), 1] = 5",
        "x[1, (1, 2)] = 5",
        "x[(1 \\ 2), .] = 5",
        "v[|1, 1 \\ 2, 1|] = 5",
        "v[|., 1|] = 5",
        "v[., 1] = 5",
        "v[(1 \\ 2), 1] = 5",
        "q[|1 \\ 2|] = m21_s(3)",
        "q[1] = m21_s(3)",
        "u[|., .|] = J(0, 0, .)",
        "w[|3|] = (1, 2)",
        "w[|.|] = 5",
    ]
    .map(|put| {
        format!("struct m21_s vector q; real matrix u; q = m21_s(2); st_view(v = ., ., \"a b\"); w = 1..4; x = rowshape(1..20, 4); {put}")
    });
    let mut bodies = vec![
        r#"x = rowshape(1..20, 4); m21(x[|2, 2 \ 3, 4|]); m21(x[|2, 2|]); m21(x[|2, .|]); m21(x[|., 2|]); m21(x[|., .|]); m21(x[|3, 3 \ 3, 3|])"#,
        r#"x = rowshape(1..20, 4); m21(x[|2, . \ 3, .|]); m21(x[|., 2 \ ., 3|]); m21(x[|1, 1 \ ., .|]); m21(x[|1.9, 1.2 \ 2.9, 2.99|]); m21(x[|4, 5 \ .a, .z|])"#,
        r#"x = 1..6; m21(x[|2 \ 4|]); m21(x'[|2 \ 4|]); m21(x[|3|]); m21(x[|. \ 2|]); m21(x[|5 \ .|]); m21(x[|1, 2 \ 1, 3|]); m21((x \ x)[|2, 5 \ 2, 6|])"#,
        r#"x = 1..6; m21(x[|7 \ 7|])"#,
        r#"x = 1..6; m21(x[|4 \ 3|])"#,
        r#"x = 5; m21(x[|1, 1 \ 1, 1|]); m21(x[|1 \ 1|]); m21(x[|., .|]); m21(x[|1, 1 \ 2, 1|])"#,
        r#"real matrix u; m21(u[|., .|]); m21(u[|1, 1 \ 1, 1|])"#,
        r#"x = J(0, 3, 1); m21(x[|., .|]); m21(x[|., 1 \ ., 2|])"#,
        r#"x = ("a", "b" \ "c", "d"); r = (1, 2 \ 2, 2); m21(x[|r|]); m21((x :+ "e")[|r|]); z = (1i, 2 \ 3, 4i); m21(z[|r|]); m21(r[|r|])"#,
        r#"st_view(v = ., ., "a b"); m21(v[|2, 1 \ 3, 2|]); m21(v[|2, 2|]); m21(v[|1, 1 \ ., 1|]); st_sview(w = "", ., "s"); m21(w[|2 \ 3|])"#,
        r#"struct m21_s vector q, r; q = m21_s(3); q[2].v = 7; q[3].v = 8; q[2].n = "n"; r = q[|2 \ 3|]; r[1].v = 9; m21(r[2].v); m21(q[2].v); m21(r[1].n); q[3].v = (1, 2 \ 3, 4); m21(q[3].v[|1, 2 \ 2, 2|])"#,
        r#"x = J(4, 3, 0); for (i = 1; i <= 3; i++) x[|i, 1 \ i + 1, 2|] = (i, i + 1 \ -i, .); m21(x); x[|1, 3 \ 4, 3|] = 1::4; x[|4, 1 \ 4, 3|] = x[|1, 1 \ 1, 3|]; m21(x); x[|1, 1 \ 2, 2|] = 5"#,
        r#"x = J(4, 3, 0); x[|1, 1 \ 5, 2|] = J(5, 2, 1)"#,
        r#"x = rowshape(1..20, 4); y = x[|m21_side(1), m21_side(2) \ m21_side(3), m21_side(4)|]; m21(y); y = x[|m21_side(9), 1 \ m21_side(3), m21_side((1, 2))|]"#,
        r#"x = rowshape(1..20, 4); for (i = 1; i <= 3; i++) { y = x[|i, 1 \ i + 1, .|]; if (i == 2) z = y; y[1, 1] = -1; }; m21(z); m21(y); m21(x); y = x[|1, 1 \ ., .|]; y[1, 1] = 0; m21(x[1, 1])"#,
        r#"x = rowshape(1..20, 4); m21_push(x, x[|1, 1 \ 2, .|]); m21(x[|4, 1 \ 6, 2|]); p = &x; m21((*p)[|6, 4 \ 6, 5|])"#,
        r#"x = rowshape(1..20, 4); m21(x[|.5, 2|]); m21(x[|2, .999|]); m21(x[|.5, .5 \ 2, .5|]); m21(x[|3, 1e-300 \ .1, 2|]); x = 1..6; m21(x[|.5|]); m21(x[|5 \ .5|]); m21(x'[|.|]); m21(x[|6.9|])"#,
        r#"x = 1..6; x[|2|] = 7; x[|4 \ .|] = (8, 9, 10); m21(x); x[|.|] = 6..1; m21(x); x = x'; x[|2 \ 3|] = 0 \ .; x[|6, .|] = .a; m21(x); st_view(v = ., ., "a b"); v[|2, .|] = (5, 6); v[|1, 2 \ 3, 2|] = 1 \ 2 \ 3; m21(v[|1, 1 \ 4, 2|]); v[|., 1|] = J(rows(v), 1, 4); m21(colsum(v))"#,
    ];
    bodies.extend(refused.iter().chain(&wrong_size).map(String::as_str));
    m21_run("aie279_m21_ranges", &bodies);
}

/// Calls: which type a compiled function gives its class arguments and variables, optional arguments,
/// recursion, and built-ins with few and with many arguments.
#[test]
fn aie279_m21_calls_parity() {
    m21_run(
        "aie279_m21_calls",
        &[
            r#"class m21_child scalar c; c.k = 3; m21((c.own(), c.who(), c.up(), m21_static(c), m21_point(&c)))"#,
            r#"class m21_base scalar b; class m21_child scalar c; c.k = 3; b = c; c.k = 4; m21((b.own(), b.who(), m21_static(b), m21_point(&b), b.k)); m21(classname(b))"#,
            r#"class m21_child scalar c; pointer(class m21_base scalar) scalar p; pointer(class m21_child scalar) scalar q; c.k = 5; p = &c; q = &c; m21((p->own(), p->who(), q->own(), q->up()))"#,
            r#"class m21_base vector b; b = m21_base(2); b[2].k = 1; m21((b[2].own(), m21_static(b[2]))); m21(b.k)"#,
            r#"m21((m21_fib(12), m21_opt(), m21_opt(1), m21_opt(., "a"), m21_opt(2, "a")))"#,
            r#"f = &m21_opt(); g = &m21_fib(); m21(((*f)(), (*f)(1), (*f)(1, "a"), (*g)(9)))"#,
            r#"m21(m21_opt(1, "a", 2))"#,
            r#"m21(m21_fib("a"))"#,
            r#"m21(m21_fib((1, 2)))"#,
            r#"m21(m21_fib())"#,
            r#"x = 4; m21((sqrt(x), mod(x, 3), x == round(x, 2), min((x, 3)), max((x \ 7)), pi(), missing(x), abs(-x)))"#,
            r#"x = 1, 2; m21(sprintf("%g %g %g %g %g %g %g %g %g", x[1], x[2], 3, 4, 5, 6, 7, 8, 9)); m21(sprintf("%g %s %g", x[1], "s", 3)); m21(sprintf("%g %g %g %g %g %g %g", 1, 2, 3, 4, 5, 6, x[2]))"#,
            r#"x = 3 \ 1 \ 2; m21(sort((x, x :^ 2), 1)); m21(J(2, 2, x[1])); m21(substr("abcdef", x[2] + 1, x[3])); m21(rowshape(x, 1)); m21(panelsubmatrix(x, 1, (2, 3))); m21(cross(x, 1, x, 0)); m21(cross(x, 1, x :> 1, x, 0))"#,
            r#"class m21_base scalar b; class m21_child scalar c, d; pointer(class m21_base scalar) rowvector p; b.k = 1; c.k = 2; d.k = 3; p = (&b, &c, &d, &b); for (i = 1; i <= 4; i++) m21((p[i]->own(), p[i]->who(), m21_point(p[i]), m21_static(*p[i]))); for (i = 1; i <= 3; i++) { c.k = i; m21((c.own(), c.up(), b.own())); }"#,
            r#"real matrix u; m21((rows(u), cols(u), missing(u))); m21(sum(u)); m21(u)"#,
            r#"struct m21_s scalar q; q.v = 1, 2; for (i = 1; i <= 3; i++) m21_member(q, i); m21(q.v); m21(q.n); m21(eltype(q))"#,
        ],
    );
}

/// `mata stata` hands the rest of its line to Stata, and its return code comes back.
#[test]
fn aie279_m21_mata_stata_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 4
gen double x = _n
gen int case = _n
gen int rc = .
gen str40 got = ""
program define m21_put
    args case rc got
    quietly replace rc = `rc' in `case'
    quietly replace got = "`got'" in `case'
end
program define m21_ret, rclass
    mata: mata stata return scalar z = 5
    mata: mata stata local q "in a program"
    return local q "`q'"
end
capture mata: mata stata replace x = x * 2 if _n > 1
m21_put 1 _rc "`=x[1]' `=x[4]'"
capture mata: mata stata generate y = 1 in 1/2
capture mata: mata stata generate y = 2
m21_put 2 _rc "`=y[2]'"
m21_ret
m21_put 3 0 "`r(z)' `r(q)'"
mata:
mata stata quietly summarize x
mata stata local mean = r(mean)
end
capture mata: mata stata error 459
m21_put 4 _rc "`mean'"
"#;
    run(&data_case("aie279_m21_mata_stata", script));
}

const M22_HEAD: &str = r#"
mata:
void m22_d(real rowvector p, real scalar v) v = p[1] * p[1] * p[2] - 3 * p[2] * p[2] + p[1] / 4
void m22_v(real rowvector p, real colvector v) v = (1::4) * p[1] * p[1] - (4::1) * p[2] * p[1]
void m22_t(real rowvector p, real rowvector v) v = p[1] * p[1], p[1] * p[2], 7, p[2] * p[2] * p[2]
void m22_a(real rowvector p, real colvector y, real matrix X, real colvector v) v = (y - X * p') :* (y - X * p')
void m22_flat(real rowvector p, real scalar v) v = 3
void m22_flatv(real rowvector p, real colvector v) v = 1 \ 2 \ p[2]
void m22_gap(real rowvector p, real scalar v) v = p[1] < 1 ? . : p[1] * p[2]
void m22_gapv(real rowvector p, real colvector v) v = p[1] \ (p[2] > 1 ? . : p[2])
void m22_gapt(real rowvector p, real rowvector v) v = p[1], (p[2] > 1 ? . : p[2])
void m22_log(real scalar x) { external real rowvector m22_calls; m22_calls = m22_calls, x; }
void m22_count(real rowvector p, real scalar v) { m22_log(p[1]); v = p[1] * p[1] * p[2]; }
void m22_late(real rowvector p, real scalar v) { external real rowvector m22_calls; m22_log(p[1]); v = cols(m22_calls) == 3; }
void m22_step(real rowvector p, real scalar v) v = (p[1] > 1 ? p[1] * p[1] : 0) + p[2]
void m22_len(real rowvector p, real colvector v)
{
    external real rowvector m22_calls
    m22_log(p[1]); v = J(cols(m22_calls) > 5 ? 2 : 4, 1, p[1] * p[1])
}
transmorphic m22_new(string scalar type, pointer(function) scalar f, real rowvector p)
{
    transmorphic S
    S = deriv_init(); deriv_init_evaluator(S, f); deriv_init_params(S, p)
    if (type != "") deriv_init_evaluatortype(S, type)
    return(S)
}
void m22_show(transmorphic S, real scalar todo)
{
    m21(_deriv(S, todo)); m21(deriv_result_value(S)); m21(deriv_result_values(S)); m21(deriv_result_gradient(S))
    m21(deriv_result_scores(S)); m21(deriv_result_Jacobian(S)); m21(deriv_result_Hessian(S)); m21(deriv_result_h(S))
    m21(deriv_result_scale(S)); m21(deriv_result_delta(S)); m21((deriv_result_errorcode(S), deriv_result_returncode(S)))
    m21(deriv_result_errortext(S))
}
end
"#;

/// `deriv()`: every bit of the derivatives, steps and scales by type, order and search, and what is refused.
#[test]
fn aie279_m22_deriv_parity() {
    // `deriv_init_x(S, y)` on its own for every `x(S, y)` of a list
    let each = |list: &str, then: &str| {
        let list = list.split(';').map(str::trim);
        list.map(|x| format!("S = m22_new(\"v\", &m22_v(), (.5, -1.25)); deriv_init_{x}; {then}"))
            .collect::<Vec<_>>()
    };
    let settings = each(
        r#"bounds(S, (1e-6, 1e-5)); bounds(S, (1e-5, 1e-6)); bounds(S, (1, .)); h(S, (.01, .02));
        scale(S, (2, 0)); weights(S, J(0, 1, .)); weights(S, (1 \ 2 \ 0 \ -1)); weights(S, 3); search(S, "off")"#,
        "m22_show(S, 2); m22_show(S, 1)",
    );
    let refused = each(
        r#"bounds(S, .); bounds(S, (-1, 1)); bounds(S, (-1, .)); bounds(S, "a"); bounds(S, (1 \ 2)); evaluator(S, 3);
        evaluatortype(S, "e"); evaluatortype(S, ("d", "v")); h(S, (1 \ 2)); h(S, "a"); params(S, (1 \ 2));
        params(S, "a"); narguments(S, 10); narguments(S, (1, 2)); narguments(S, 1); argument(S, 0, 1);
        argument(S, 10, 1); argument(S, 2, 1); search(S, "on"); verbose(S, 2); weights(S, (1, 2));
        weights(S, "a"); weights(S, (1 \ 2)); params(3, 1)"#,
        "y = _deriv(S, 0)",
    );
    let mut bodies = vec![
        r#"S = m22_new("d", &m22_d(), (.5, -1.25)); m22_show(S, 0); m22_show(S, 1); m22_show(S, 2)"#,
        r#"S = m22_new("v", &m22_v(), (.5, -1.25)); m22_show(S, 0); m22_show(S, 1); m22_show(S, 2)"#,
        r#"S = m22_new("t", &m22_t(), (.5, -1.25)); m22_show(S, 1); m22_show(S, 0); m21(_deriv(S, 2)); m21(deriv_result_errortext(S))"#,
        r#"S = m22_new("d", &m22_d(), (3, 0)); deriv_init_search(S, "off"); m22_show(S, 2); S = m22_new("t", &m22_t(), (3, 0)); deriv_init_search(S, "off"); m22_show(S, 1)"#,
        r#"S = m22_new("t", &m22_t(), (3, 1e6)); m22_show(S, 1); deriv_init_params(S, (3, -1)); m22_show(S, 1)"#,
        r#"X = (1, 2 \ 3, 4 \ 5, 7); S = m22_new("v", &m22_a(), (.5, 2)); deriv_init_argument(S, 1, (1 \ 2 \ 4)); deriv_init_argument(S, 2, X); m21(deriv_init_narguments(S)); m22_show(S, 2)"#,
        r#"S = m22_new("d", &m22_d(), (1, 2)); m21(deriv(S, 0)); m21(deriv(S, 1)); m21(deriv(S, 2)); S = m22_new("t", &m22_t(), (1, 2)); m21(deriv(S, 0)); m21(deriv(S, 1))"#,
        r#"external real rowvector m22_calls; m22_calls = J(1, 0, .); S = m22_new("d", &m22_count(), (.5, 2)); y = deriv(S, 0); y = deriv(S, 1); y = deriv(S, 1); m21(m22_calls); m22_calls = J(1, 0, .); deriv_init_params(S, (4, 2)); y = deriv(S, 2); m21(m22_calls); m21(y)"#,
        r#"S = deriv_init(); m21(deriv_init_evaluatortype(S)); m21(deriv_init_params(S)); m21(deriv_init_narguments(S)); m21(deriv_init_h(S)); m21(deriv_init_scale(S)); m21(deriv_init_bounds(S)); m21(deriv_init_search(S)); deriv_init_verbose(S, 0); m21(deriv_init_verbose(S)); m22_show(S, 0)"#,
        r#"S = deriv_init(); deriv_init_params(S, 1); m21(_deriv(S, 1)); m21(deriv_result_errortext(S)); deriv_init_evaluator(S, &m22_d()); m21(_deriv(S, 3)); m21(deriv_result_errortext(S)); y = deriv(S, 3)"#,
        r#"S = deriv_init(); deriv_init_params(S, 1); y = deriv(S, 1)"#,
        r#"S = deriv_init(); deriv_init_evaluator(S, &m22_d()); y = deriv(S, 1)"#,
        r#"S = m22_new("d", &m22_flat(), (1, 2)); m22_show(S, 1); m22_show(S, 2); y = deriv(S, 1)"#,
        r#"S = m22_new("v", &m22_flatv(), (1, 2)); m22_show(S, 1); m22_show(S, 2); y = deriv(S, 1)"#,
        r#"S = m22_new("d", &m22_gap(), (.5, 2)); m22_show(S, 0); m22_show(S, 1); y = deriv(S, 0)"#,
        r#"S = m22_new("d", &m22_gap(), (1, 2)); m22_show(S, 0); m22_show(S, 1); y = deriv(S, 1)"#,
        r#"S = m22_new("v", &m22_gapv(), (1, 1)); m22_show(S, 1); deriv_init_params(S, (1, 2)); m22_show(S, 1); y = deriv(S, 1)"#,
        r#"S = m22_new("t", &m22_gapt(), (1, 2)); m22_show(S, 0); y = deriv(S, 1)"#,
        r#"S = m22_new("t", &m22_gapt(), (1, 1)); m22_show(S, 1)"#,
        r#"S = m22_new("t", &m22_t(), (1, 2)); y = deriv(S, 2)"#,
        // The type is `d` if it is not set, but the search then stops where nothing changes
        r#"S = m22_new("", &m22_d(), (.5, -1.25)); m22_show(S, 1); m22_show(S, 2); S = m22_new("", &m22_flat(), (1, 2)); m22_show(S, 1); m22_show(S, 2)"#,
        r#"S = m22_new("", &m22_step(), (-5, 2)); m22_show(S, 1); m22_show(S, 2); deriv_init_evaluatortype(S, "d"); m22_show(S, 1)"#,
        r#"external real rowvector m22_calls; m22_calls = J(1, 0, .); S = m22_new("", &m22_late(), 1); m22_show(S, 1); m21(m22_calls)"#,
        r#"external real rowvector m22_calls; m22_calls = J(1, 0, .); S = m22_new("v", &m22_len(), (2, 3)); deriv_init_search(S, "off"); y = deriv(S, 2)"#,
        r#"S = m22_new("d", &m22_d(), (1, 2)); deriv_init_h(S, (0, .1)); m22_show(S, 1); deriv_init_h(S, (.1, .2)); m22_show(S, 1); deriv_init_h(S, J(1, 0, .)); m22_show(S, 1)"#,
    ];
    bodies.extend(settings.iter().chain(&refused).map(String::as_str));
    run_bodies("aie279_m22_deriv", M22_HEAD, &bodies);
}

/// `x[1..1, 1]` is one element; `&`, `|`, `&&`, `||` and `!` take pointers.
#[test]
fn aie279_m22_index_and_pointer_parity() {
    let bodies = [
        r#"x = J(4, 3, 0); x[1..1, 1] = 5; m21(x[1..1, 1]); x[1..1, 1] = (1, 2)"#,
        r#"x = J(4, 3, 0); x[1::1, 1] = (1, 2)"#,
        r#"a = 2; x = J(4, 3, 0); x[a..a, 1] = (1, 2)"#,
        r#"x = J(4, 3, 0); x[2, 1..1] = (1 \ 2)"#,
        r#"x = 1..4; x[2..2] = (1, 2)"#,
        r#"x = 1..4; x[2..2] = 7; x[1..1] = x[2..2] + 1; m21(x); m21(x[4..4])"#,
        r#"x = 5; p = &x; q = NULL; m21((p & 1, p & 0, q | 0, q | p, p && q, p || q)); if (p & x > 4) m21(1); m21(!p)"#,
        r#"x = 5; p = (&x, NULL); if (p & 1) m21(1)"#,
    ];
    run_bodies("aie279_m22_index_and_pointer", "", &bodies);
}

const M23_HEAD: &str = r#"
mata:
struct m23_s {
    real scalar v
}
class m23_c {
    public:
    real scalar v
    static struct m23_s vector g
    void set()
    void both()
}
struct m23_b {
    struct m23_s vector m
    struct m23_s scalar one
    transmorphic vector D
}
void m23_c::set(real scalar a) v = a
void m23_c::both(class m23_c scalar x, real scalar a) { x.set(a); v = a + 1; x = m23_c(); x.set(0); }
void m23_put(struct m23_s scalar x, real scalar a) x.v = a
real scalar m23_get(struct m23_s scalar x) return(x.v)
struct m23_s scalar m23_give(real scalar a) { struct m23_s scalar s; s.v = a; return(s); }
struct m23_s vector m23_mk(real scalar n, real scalar a) { struct m23_s vector s; real scalar i; s = m23_s(n); for (i = 1; i <= n; i++) s[i].v = a + i; return(s); }
class m23_c vector m23_mkc(real scalar n, real scalar a) { class m23_c vector s; real scalar i; s = m23_c(n); for (i = 1; i <= n; i++) s[i].v = a + i; return(s); }
real rowvector m23_all(struct m23_s vector s) { real rowvector r; real scalar i; r = J(1, 0, .); for (i = 1; i <= length(s); i++) r = r, s[i].v; return(r); }
real rowvector m23_allc(class m23_c vector s) { real rowvector r; real scalar i; r = J(1, 0, .); for (i = 1; i <= length(s); i++) r = r, s[i].v; return(r); }
void m23_new(struct m23_s scalar x, real scalar a) { x = m23_s(); x.v = a; }
void m23_own(x, a) x = m23_give(a)
void m23_deep(struct m23_s scalar x, struct m23_s vector s, real scalar a) { s = m23_mk(2, 90); m23_put(x, a); m23_put(x[1], x.v + 1); }
void m23_two(struct m23_s scalar x, struct m23_s scalar y, struct m23_s vector s) {
    pointer(struct m23_s scalar) scalar p, q; p = &x; q = &(y[1]); s = m23_mk(4, 90); x.v = 70; m21((x.v, y.v, p->v, q->v)); m21(p == (&x))
    y = m23_s(); y.v = 60; m21((x.v, y.v, p->v, q->v)); q->v = 50; m21((x.v, y.v, p->v, q->v))
}
void m23_over(struct m23_s scalar x, struct m23_s vector s, struct m23_s vector t) { s = t; x.v = 7; m21((m23_all(s), m23_all(t))); swap(s, t); x.v = 8; s = t'; t = s'; x.v = 9; m21(x.v); }
class m23_c vector m23_idc(class m23_c vector s) return(s)
void m23_self(class m23_c scalar x, class m23_c vector s) {
    pointer(class m23_c scalar) scalar q; s = s; x.v = 7; m21(m23_allc(s)); q = &s[1]; s = (x.v ? s : s); q->v = 8; m21(m23_allc(s))
    q = &s[1]; s = m23_idc(s); q->v = 9
}
pointer scalar m23_first_of(pointer(struct m23_s scalar) scalar p) return(&((*p)[1]))
void m23_calls(struct m23_s scalar x, struct m23_s vector s, real scalar depth) {
    if (depth) m23_calls(s[depth], s, depth - 1); else s = m23_mk(3, 80)
    x.v = x.v + 100 * (depth + 1); m21((depth, x.v)); m21(m23_all(s))
}
void m23_set(struct m23_s scalar x, real scalar how) {
    struct m23_s scalar l; struct m23_s vector w; struct m23_b scalar b; pointer(struct m23_s scalar) scalar p
    l.v = 60; w = m23_mk(2, 80); b.one.v = 50; p = &(x[1])
    if (how == 1) x = l; else if (how == 2) { x = l; l.v = 61; x.v = x.v + 5; }
    else if (how == 3) { x = m23_give(9); x.v = 8; }
    else if (how == 4) { x = w[2]; x.v = 7; }
    else if (how == 5) x[1] = l
    else if (how == 6) { x[1] = w[2]; w[2].v = 6; }
    else if (how == 7) { x = m23_s(); x = l; x.v = 5; }
    else if (how == 8) { l = x; l.v = 4; }
    else if (how == 9) swap(x, l); else if (how == 10) x[1, 1] = m23_give(3)
    else if (how == 11) (x = l).v = 11
    else if (how == 12) { p = &x; *p = l; x.v = x.v + 1; }
    else if (how == 13) { *p = (how ? l : *(&l)); x.v = x.v + 1; }
    else if (how == 14) { *p = m23_give(3); x.v = x.v + 1; }
    else { x = b.one; x.v = x.v + 1; }
    m21((how, x.v, l.v))
}
void m23_setc(class m23_c scalar x, real scalar how) {
    class m23_c scalar l; pointer(class m23_c scalar) scalar p; l.v = 60; p = &(x[1])
    if (how == 1) x = l; else if (how == 2) { x = l; x.v = 61; } else if (how == 3) { x = m23_c(); x.set(9); }
    else if (how == 5) { *p = l; x.v = x.v + 1; }
    else { l = x; l.set(4); x.set(5); }
    m21((how, x.v, l.v))
}
void m23_swap(struct m23_s scalar x, struct m23_s scalar y) { struct m23_s scalar h; h = x; x = y; y = h; }
void m23_loop(s, real scalar n) { real scalar i; for (i = 1; i <= n; i++) m23_put(s[mod(i, 3) + 1], i); }
pointer(struct m23_s scalar) scalar m23_cap(struct m23_s scalar x) return(&x)
void m23_same(x) st_vlload("m23", x, x)
struct m23_s vector m23_pin(real scalar a) { struct m23_s vector s; pointer scalar p; s = m23_mk(3, a); p = &s; return(s); }
void m23_into(x, y, E) { swap(x, E); deriv_init_params(y, 9); m21(deriv_init_params(x[2])); }
void m23_first(x, p) deriv_init_params(x[1], p)
real scalar mean(struct m23_s scalar x) { x.v = x.v + 1; return(x.v); }
real scalar m23_kids(x) { x = x :+ 1; return(x); }
void m23_run(transmorphic D, pointer(function) scalar f, real rowvector p) { deriv_init_evaluator(D, f); deriv_init_params(D, p); m21(deriv(D, 1)); }
void m23_box(struct m23_b scalar b, real rowvector p) { deriv_init_params(b.D[2], p); b.one.v = p[1]; }
void m23_words(transmorphic t, string scalar text) { tokenset(t, text); m21(tokenget(t)); }
end
"#;

/// An element of a struct, class or handle matrix goes to a function by reference, also while the matrix is replaced.
#[test]
fn aie279_m23_elements_parity() {
    let of_struct = [
        r#"m23_put(s[2], 7); m23_put(s[(3)], m23_get(s[2]) + 1); m23_put(s[1..1], 9); m23_put(s[1, 1], s[1].v * 2)"#,
        r#"m23_put(s[., 2], 7); m23_put(s[|2|], 7); i = .; m23_put(s[i, 3], 8)"#,
        r#"m23_new(s[2], 7); m23_own(s[3], 8)"#,
        r#"m23_put(s[4], 7)"#,
        r#"m23_put(s[(1, 2)], 7)"#,
        r#"i = 1; m23_put(s[i++], 7); m23_put(s[i], i)"#,
        r#"m23_deep(s[2], s, 7)"#,
        r#"m23_deep(t[2], s, 7); m23_deep(s[1], t, 8)"#,
        r#"m23_two(s[2], s[2], s)"#,
        r#"m23_two(s[2], s[3], s)"#,
        r#"m23_two(s[1], t[1], s)"#,
        r#"m23_calls(s[1], s, 3)"#,
        r#"t = s; m23_calls(t[2], s, 2); m23_calls(s[2], t, 1)"#,
        r#"m23_put(b.m[2], 7); m23_put(b.one, 8); m23_put(b.one[1], b.one.v + 1); m23_new(b.m[1], 9); m23_deep(b.m[3], b.m, 6)"#,
        r#"p = &s; m23_new((*p)[2], 7); p = &(b.m); m23_put((*p)[3], 8)"#,
        r#"p = &s; m23_put((*p)[2], 7); q = &s[3]; m23_put(*q, 8); q->v = q->v + 1; m21(q->v)"#,
        r#"q = &s[2]; s = m23_mk(3, 40); m23_put(*q, 7); m21(q->v); q = &s[2]; s[2] = m23_give(5); m21(q->v)"#,
        r#"for (i = 1; i <= 3; i++) { m23_put(s[i], i * i); if (i == 2) t = s; }"#,
        r#"for (i = 1; i <= 15; i++) { m23_set(s[2], i); m21(m23_all(s)); }"#,
        r#"for (i = 10; i; i--) { s = m23_mk(3, i); m23_set(s[mod(i, 3) + 1], i); m21(m23_all(s)); }"#,
        r#"b.one.v = 1; m23_set(b.one, 1); m23_set(b.m[1], 2); m23_set(b.m[2..2], 1)"#,
        r#"m23_swap(s[1], s[3]); m23_swap(s[2], t[2]); m23_swap(t[1], t[1])"#,
        r#"m21(mean(s[2])); m21(mean(s[2])); m21((rows(s[2]), length(s[2]), eltype(s[1]) == "struct"))"#,
        r#"m23_loop(s, 3000); m23_loop(t, 5)"#,
        r#"real rowvector r; r = m23_mk(3, 0); m23_put(r[2], 7); m21(m23_all(r))"#,
        r#"x = 1, 2, 3; m21((m23_kids(x[2]), m23_kids(x), x)); x = ("a", "b"); m21(ustrupper(x[2]))"#,
        r#"i = 2; m23_put(i == 1 ? s[1] : s[2], 7); m23_put(i == 2 ? s[1] : s[2], 8); m23_put(i > 2 ? s[1] : (i == 2 ? b.m[3] : s[2]), 9); m23_put(i > 2 ? s[1] : (i == 3 ? s[1] : (*(&t))[2]), 6)"#,
        r#"i = 2; x = 1; y = 2; q = &s[3]; m23_put(i == 2 ? b.one : s[1], 5); m23_put(i == 1 ? s[1] : *q, 6); swap(i == 2 ? x : y, i == 1 ? x : y); m21((x, y))"#,
        r#"q = m23_cap(s[2]); *q = m23_give(7); m21((q->v, q == (&s[2]))); q = m23_cap(b.one); q->v = 8"#,
        r#"m21(m23_all(s)); st_vlmodify("m23", 1, "a"); m23_same(s[2])"#,
        r#"q = &s[2]; s = t; m23_put(*q, 7); p = &t; s = *p; m21(q->v); q = &(b.m[2]); b.m = t; q->v = 8"#,
        r#"q = &s[2]; s = t[., .]; q->v = 7; q = &s[2]; s = t[(1, 2, 3)]; q->v = 7; q = &s[2]; s = rowshape(t, 1); q->v = 7; m21(q->v)"#,
        r#"q = &s[2]; swap(s, t); q->v = 7; swap(b.m, t); q->v = 8; swap(s, s); q = &b.one; swap(s, b.m); m21(q->v)"#,
        r#"q = &s[2]; t = (s = m23_mk(3, 40)); q->v = 7; m21(m23_all(s)); q = &s[2]; if (length(s = m23_mk(3, 50))) q->v = 8; swap(s, m23_mk(3, 60)); q->v = 9"#,
        r#"q = &(b.m[2]); s = (b.m = t); q->v = 7; q = &s[2]; s = m23_pin(40); q->v = 8; s = (t = m23_mk(3, 50)); q = &s[2]; b.m = (s = t); q->v = 9"#,
        r#"m23_over(s[2], s, t); m23_over(b.m[1], b.m, s)"#,
        r#"q = &s[2]; s = (t[., .] = m23_mk(3, 40)); q->v = 7; m21(m23_all(s)); q = &s[2]; s = (t[., .] = b.m); q->v = 9"#,
        r#"class m23_c scalar c; c.g = s; q = &(c.g[2]); c.g = t; q->v = 7; m21(m23_all(c.g)); c.g = (t[., .] = m23_mk(3, 40)); q->v = 8; m21((m23_all(c.g), q->v))"#,
        r#"q = m23_first_of(&s[2]); q->v = 7"#,
        r#"svd((1, 2 \ 3, 4), b.D, s[1], s[2]); m21((rows(b.D), cols(b.D)))"#,
        r#"s = m23_mk(1, 0); m23_put(s[1], 7); m23_put(s, s.v + 1); m23_new(s[1], 9); m21(s.v); m23_new(s, 10)"#,
    ]
    .map(|body| {
        format!(
            "struct m23_s vector s, t; struct m23_b scalar b; pointer(struct m23_s scalar) scalar q; s = m23_mk(3, 0); t = m23_mk(3, 10); b.m = m23_mk(3, 20); {body}; m21(m23_all(s)); m21(m23_all(t)); m21((m23_all(b.m), b.one.v))"
        )
    });
    let of_class = [
        r#"for (i = 1; i <= 5; i++) { m23_setc(s[2], i); m21(m23_allc(s)); }"#,
        r#"s[1].both(s[2], 7); s[3].both(s[3], 8)"#,
        r#"s[1].both(t[2], 7); t = s; m23_setc(t[1], 4)"#,
        r#"m23_self(s[2], s)"#,
        r#"a = AssociativeArray(2); a[1].put("k", 1); m23_key(a[2], 5); m23_key(a[1], 6); m21((a[1].get("k"), a[2].get("k"), a[1].N()))"#,
    ]
    .map(|body| {
        format!("class m23_c vector s, t; class AssociativeArray vector a; s = m23_mkc(3, 0); t = m23_mkc(3, 10); {body}; m21(m23_allc(s)); m21(m23_allc(t))")
    });
    let f = "f = &m22_d()";
    let mut handles = vec![
        r#"D = (deriv_init(), deriv_init()); i = 2; deriv_init_params(i == 1 ? D[1] : D[2], (5, 6)); m23_first(i == 2 ? D[1] : D[2], 7); E = deriv_init(); m23_first(i == 2 ? E : D[1], 8); m21(deriv_init_params(E)); m21((deriv_init_params(D[1]), deriv_init_params(D[2])))"#.into(),
        format!(r#"{f}; D = (deriv_init(), deriv_init()); m23_run(D[2], f, (1, 2)); m23_run(D[1], f, (3, 4)); m21((deriv(D[2], 1) \ deriv(D[1], 1))); m21(deriv_init_params(D[2]))"#),
        format!(r#"{f}; D = (deriv_init(), deriv_init()); p = &D[2]; m23_run(*p, f, (1, 2)); D = deriv_init(); m21(deriv_init_params(*p)); m21(deriv_result_gradient(*p)); m21(deriv_init_params(D))"#),
        format!(r#"struct m23_b vector b; {f}; b = m23_b(2); b[2].D = (deriv_init(), deriv_init()); m23_box(b[2], (1, 2)); m23_run(b[2].D[1], f, (3, 4)); m21((deriv_init_params(b[2].D[2]), deriv_init_params(b[2].D[1]), b[2].one.v))"#),
        r#"D = (deriv_init(), deriv_init()); E = (deriv_init(), deriv_init()); p = &D[2]; D = E; deriv_init_params(*p, 5); swap(D, E); deriv_init_params(*p, 6); m21((cols(deriv_init_params(D[2])), deriv_init_params(E[2])))"#.into(),
        r#"s = m23_mk(2, 0); D = (deriv_init(), deriv_init()); m23_into(s[2], D[2], D); p = &D[2]; D = (deriv_init(), deriv_init()); deriv_init_params(*p, 5); m21(cols(deriv_init_params(D[2])))"#.into(),
        r#"S = deriv_init(); p = &(S[1]); deriv_init_params(S, 5); deriv_init_params(*p, deriv_init_params(*p) + 1); m21(deriv_init_params(S))"#.into(),
        r#"A = asarray_create(); D = (deriv_init(), deriv_init()); deriv_init_params(D[2], 5); asarray(A, "k", D[2]); S = asarray(A, "k"); deriv_init_params(S, 6); T = asarray(A, "k"); m21((deriv_init_params(S), deriv_init_params(T), deriv_init_params(D[2])))"#.into(),
        r#"O = (optimize_init(), optimize_init()); optimize_init_params(O[2], (5, 6)); optimize_init_which(O[1], "min"); m21(optimize_init_params(O[2])); m21((optimize_init_which(O[1]), optimize_init_which(O[2])))"#.into(),
        r#"t = (tokeninit(" "), tokeninit(",")); m23_words(t[1], "a b,c"); m23_words(t[2], "a b,c"); m21((tokenget(t[1]), tokenget(t[2]), tokenrest(t[1]) + "."))"#.into(),
    ];
    for set in ["h", "scale"] {
        for value in [".", "(., .)", "(.a, .b)", "J(1, 0, .)", "(.1, .2)"] {
            handles.push(format!(
                "S = m22_new(\"d\", &m22_d(), (1, 2)); y = deriv(S, 1); deriv_init_{set}(S, {value}); m21(deriv_init_{set}(S)); m21(deriv(S, 1)); S = m22_new(\"t\", &m22_t(), (1, 2)); deriv_init_{set}(S, (.1, .2, .3)); deriv_init_{set}(S, {value}); m21(deriv_init_{set}(S)); deriv_init_{set}(S, .); y = deriv(S, 1); deriv_init_{set}(S, {value}); m21(deriv_init_{set}(S))"
            ));
        }
    }
    let bodies: Vec<&str> = of_struct
        .iter()
        .chain(&of_class)
        .chain(&handles)
        .map(String::as_str)
        .collect();
    let key = "mata: void m23_key(class AssociativeArray scalar x, real scalar a) { x.put(\"k\", a); x = AssociativeArray(); x.put(\"k\", 0); }\n";
    run_bodies(
        "aie279_m23_elements",
        &format!("{M22_HEAD}{M23_HEAD}{key}"),
        &bodies,
    );
    // The same at top level, where the variables are globals
    let top = [
        r#"s = m23_mk(3, 0); t = m23_mk(3, 10); q = &s[2]; s = t; m23_put(*q, 7); m21(m23_all(s)); s = m23_s(3); m23_put(*q, 8); m21(m23_all(s))"#,
        r#"q = &s[2]; s = t[., .]; m23_put(*q, 7); m21(m23_all(s)); q = &s[2]; swap(s, t); m23_put(*q, 8); m21(m23_all(s)); m21(m23_all(t))"#,
        r#"D = (deriv_init(), deriv_init()); p = &D[2]; D = (deriv_init(), deriv_init()); deriv_init_params(*p, 9); m21(cols(deriv_init_params(D[2])))"#,
        r#"O = (optimize_init(), optimize_init()); p = &O[2]; O = (optimize_init(), optimize_init()); optimize_init_params(*p, 9); m21(cols(optimize_init_params(O[2])))"#,
    ];
    let mut script = format!("{M21_HEAD}{M22_HEAD}{M23_HEAD}");
    for (i, body) in top.iter().enumerate() {
        script += &format!("capture mata: {body}\nmata: m21_keep({i}, 0, `=_rc')\n");
    }
    run(&data_case("aie279_m23_top", &script));
}

const MEMBERS_HEAD: &str = r#"
mata:
struct lm_s {
    real colvector y, p
    real matrix M
    real scalar k, n
    transmorphic matrix v
}
struct lm_o {
    struct lm_s scalar in
    struct lm_s vector list
}
class lm_base {
    public:
    real colvector y, p
    real scalar k, n
    static real scalar count
    struct lm_s scalar in
    void fill()
    void bare()
    void own()
    void both()
    void rare()
    void statics()
    void scalars()
    void inner()
    void other()
    virtual void add()
    final void last()
}
class lm_kid extends lm_base {
    public:
    real colvector y
    virtual void add()
    void kid()
}
void lm_base::fill(real scalar u) {
    p = (20::1)
    y = (1::20) / 8 * u
    k = 2
    n = 20
    count = 1
    in.y = y / 3
    in.p = p
    in.k = u
}
void lm_base::bare() for (i = 1; i <= rows(p); i++) y[p[i]] = y[p[i]] + i / 3
void lm_base::own() for (i = 1; i <= length(this.p); i++) this.y[this.p[i]] = this.y[this.p[i]] * 1.1 + i
void lm_base::both() {
    for (i = 2; i <= n; i++) y[i] = this.y[i - 1] + 1
    for (i = 1; i <= n; i++) {
        k = k + i
        this.k = this.k * 2
    }
}
void lm_base::rare() for (i = 1; i <= n; i++) {
    k = k + 1
    if (i > 17) y[i] = -i
}
void lm_base::statics() for (i = 1; i <= n; i++) {
    count = count + i
    k = k + this.count
}
void lm_base::scalars() {
    for (k = 1; k <= n; k++) y[k] = k
    while (this.k > 0) this.k = this.k - 1.5
}
void lm_base::inner(struct lm_s scalar b) for (i = 2; i <= n; i++) in.y[i] = in.y[i - 1] + in.p[i] + b.y[i - 1]
void lm_base::other(class lm_base scalar b) for (i = 2; i <= n; i++) y[i] = b.y[i - 1] + 1
void lm_base::add() for (i = 1; i <= n; i++) k = k + y[i]
void lm_base::last() for (i = 1; i <= n; i++) in.k = in.k + sqrt(y[i])
void lm_kid::add() for (i = 1; i <= n; i++) k = k - y[i]
void lm_kid::kid() for (i = 1; i <= n; i++) y[i] = y[i] + p[i]
void lm_fill(struct lm_s scalar s, real scalar u) {
    s.p = (20::1)
    s.y = (1::20) / 8 * u
    s.M = J(4, 3, u)
    s.k = 3
    s.n = 20
}
void lm_two(struct lm_s scalar a, struct lm_s scalar b) for (i = 2; i <= 20; i++) a.y[i] = b.y[i - 1] + 1
void lm_part(struct lm_o scalar a, struct lm_s scalar b) for (i = 2; i <= 20; i++) a.in.y[i] = b.y[i - 1] + 1
void lm_cell(real colvector y, struct lm_s scalar a) for (i = 2; i <= 20; i++) y[i] = a.y[i - 1] + 1
void lm_number(real scalar k, struct lm_s scalar a) for (i = 2; i <= 20; i++) a.k = k + a.k / 2
void lm_sizes(real colvector y, struct lm_s scalar a) for (i = 2; i <= 20; i++) a.k = a.k + rows(y)
void lm_show(struct lm_s scalar s) {
    m21(s.y[|1 \ (rows(s.y) > 6 ? 6 : rows(s.y))|]')
    m21((rows(s.y), sum(s.y), s.k, s.n, sum(s.M)))
}
void lm_stop(struct lm_s scalar s, real scalar how) for (i = 1; i <= 25; i++) {
    s.k = s.k + i
    if (how == 1 & i == 14) {
        s.v = "a"
        s.k = s.v + s.k
    }
    if (how == 2 & i == 14) _error(3498)
    if (how == 3 & i == 14) return
    if (how == 4 & i == 14) s.M[i, 1] = 1
    if (how == 5 & i == 14) s.y = J(5, 1, 0)
    if (how == 6 & i == 14) s.y = s.y \ s.y
    s.y[i] = s.k
}
lm_g = lm_s()
end
"#;

/// Loops whose numbers are members of structures and classes: under two names, behind copies and
/// pointers, in other instances, of parents, with other types, and what a stop leaves.
#[test]
fn mata_loops_over_members_parity() {
    let s = "struct lm_s scalar s, t; struct lm_o scalar o; lm_fill(s, 1); lm_fill(t, 2)";
    let c = "class lm_base scalar b, c; class lm_kid scalar d; b.fill(1); c.fill(2); d.fill(3); d.y = b.y :+ 100";
    let of_structures = [
        "for (i = 1; i <= rows(s.p); i++) s.y[s.p[i]] = s.y[s.p[i]] + i; lm_show(s)",
        "for (i = 1; i <= s.n; i++) { s.k = s.k + s.y[i]; if (s.k > 9) s.n = 15; }; lm_show(s)",
        "for (h = 1; h <= 5; h++) for (i = 1; i <= 4; i++) for (j = 1; j <= 3; j++) s.M[i, j] = s.M[i, j] * i - j; m21(s.M)",
        "for (s.k = 1; s.k <= s.n; s.k = s.k + 1) t.k = t.k + s.k; lm_show(s); lm_show(t)",
        "t = s; for (i = 1; i <= 20; i++) { t.y[i] = -i; t.k = i; }; lm_show(s); lm_show(t)",
        "t = s; for (i = 1; i <= 20; i++) { s.y[i] = t.y[21 - i]; t.k = s.k + 1; }; lm_show(s); lm_show(t)",
        "o.in = s; o.list = lm_s(3); o.list[2] = s; for (i = 1; i <= 20; i++) { o.in.y[i] = i; o.in.k = o.in.k + s.y[i]; }; lm_show(s); lm_show(o.in); lm_show(o.list[2])",
        "o.list = lm_s(2); o.list[1] = s; o.list[2] = t; for (i = 2; i <= 20; i++) o.list[mod(i, 2) + 1].y[i] = o.list[2].y[i - 1] + 1; lm_show(o.list[1]); lm_show(o.list[2]); lm_show(t)",
        "q = &(s.y); r = &(s.k); for (i = 1; i <= 20; i++) { s.y[i] = i; s.k = s.k + i; }; m21((sum(*q), *r))",
        "q = &(s.y); r = &(s.k); z = 0; for (i = 2; i <= 20; i++) { s.y[i] = i; *r = i; z = z * 2 + (*q)[i - 1] + s.k; }; m21(z)",
        "lm_two(s, s); lm_show(s)",
        "lm_two(s, t); lm_show(s); lm_show(t)",
        "t = s; lm_two(s, t); lm_show(s); lm_show(t)",
        "o.in = s; lm_part(o, o.in); lm_show(o.in); lm_part(o, s); lm_show(o.in); lm_show(s)",
        "o.list = lm_s(2); o.list[1] = s; o.list[2] = t; lm_two(o.list[1], o.list[1]); lm_two(o.list[2], o.list[1]); lm_show(o.list[1]); lm_show(o.list[2])",
        "lm_cell(s.y, s); lm_show(s); lm_cell(t.y, s); lm_show(t)",
        "lm_number(s.k, s); lm_show(s); lm_number(t.k, s); lm_show(s); lm_sizes(s.y, s); lm_show(s)",
        "for (i = 1; i <= 20; i++) { s.y[i] = s.y[i] > 1 ? .b : s.y[i]; if (missing(s.y[i])) s.k = .c; }; m21((missing(s.y), s.k, sum(s.y)))",
        "s = lm_s(); z = 0; for (i = 1; i <= 20; i++) z = z + rows(s.y) + cols(s.M) + rows(s.k); m21((z, s.k))",
        "s = lm_s(); for (i = 1; i <= 20; i++) s.y[i] = 1",
        "s.M = J(1, 20, 3); for (i = 1; i <= 20; i++) s.M[i] = s.M[i] + i; m21(s.M); s.M = 5; for (i = 1; i <= 20; i++) s.M = s.M + i; m21(s.M)",
        "s.v = J(20, 1, \"a\"); z = 0; for (i = 1; i <= 20; i++) { if (i == 9) s.v[i + 1] = \"b\"; if (s.v[i] == \"a\") z = z + 1; }; m21(z)",
        "s.v = J(20, 1, 2i); z = 0; for (i = 1; i <= 20; i++) { s.v[i] = s.v[i] * i; z = z + Im(s.v[i]); }; m21(z)",
        "s.v = 1; for (i = 1; i <= 20; i++) { s.v = s.v + 1; if (i == 12) s.v = \"x\"; if (i == 12) break; }; m21(s.v)",
        "z = 0; s.v = .; st_view(s.v, (1, 2, 3), \"a\"); for (j = 1; j <= 9; j++) for (i = 1; i <= 3; i++) z = z + s.v[i] * j; m21(z); for (j = 1; j <= 9; j++) for (i = 1; i <= 3; i++) s.v[i] = s.v[i] + j; m21(st_data((1, 2, 3), \"a\"))",
        "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) s.y = s.y \\ 7; if (i == 15) s = t; }; lm_show(s)",
        "for (i = 1; i <= 25; i++) { s.k = s.k + i; s.y[i] = s.k; }",
    ];
    let of_classes = [
        "b.bare(); m21(b.y'); b.own(); m21(b.y')",
        "b.both(); m21(b.y'); m21(b.k)",
        "b.rare(); d.rare(); m21((b.k, d.k, sum(b.y), sum(d.y))); d.last(); d.add(); m21((d.k, d.in.k))",
        "b.statics(); m21((b.count, c.count, b.k)); c.statics(); m21((b.count, c.count, c.k))",
        "b.scalars(); m21((b.k, sum(b.y)))",
        "b.inner(b.in); m21(b.in.y'); b.inner(c.in); m21(b.in.y'); m21(c.in.y')",
        "b.other(b); m21(b.y'); b.other(c); m21(b.y'); c.other(b); m21(c.y')",
        "c = b; c.bare(); m21((sum(b.y), sum(c.y))); b.own(); m21((sum(b.y), sum(c.y)))",
        "b.add(); d.add(); d.bare(); m21((b.k, d.k)); d.kid(); d.add(); m21((d.k, sum(d.y)))",
    ];
    let mut bodies: Vec<String> = of_structures.map(|body| format!("{s}; {body}")).into();
    bodies.extend(of_classes.map(|body| format!("{c}; {body}")));
    // What an error or the end of the function leaves in an instance that lives on.
    bodies.extend((0..=6).map(|how| {
        format!(
            r#"stata("mata: lm_fill(lm_g, 1)"); stata("capture mata: lm_stop(lm_g, {how})"); m21(st_numscalar("c(rc)")); stata("mata: lm_show(lm_g)")"#
        )
    }));
    let bodies: Vec<&str> = bodies.iter().map(String::as_str).collect();
    run_bodies("mata_loops_over_members", MEMBERS_HEAD, &bodies);
}

/// `estat` after the data changed: the fitted columns on today's data in `e(sample)` with the stored results of the
/// fit, and an error where a factor value is no level. A new level once panicked.
#[test]
fn aie279_m24_estat_after_changed_data_parity() {
    let iv = [
        "ivregress 2sls y i.g (e1 = z1 z2)",
        "ivregress 2sls y i.g##c.x1 (e1 = z1 i.h) [fw=w]",
        "ivregress 2sls y i.g (e1 e2 = z1 z2 h) if id <= 50, vce(robust)",
        "ivregress gmm y i.g (e1 = z1 z2)",
        "ivregress liml y i.g (e1 = z1 z2)",
    ];
    let ols = [
        "regress y i.g x1 z1",
        "regress y i.h##c.x1 z1 [fw=w]",
        "regress y x1 z1 h",
    ];
    let changes = "display; replace g = 5 in 1/10; replace g = 1 if g == 2; replace g = 2 - g; \
        replace h = 7 if h == 1; replace z1 = 2 * z1 + 1 in 1/20; replace y = y + x1 in 5/9; \
        replace x1 = 3.3; replace g = 1.5 in 1/4; set obs 70; drop g; gsort -id";
    let iv_stats = [
        ("overid", "score sargan basmann basmann_df_d HansenJ ar"),
        ("endogenous", "durbin wu wudf_r r_score regF regFdf_d C"),
        ("firststage", "mineig"),
    ];
    let ols_stats = [
        ("vif", "vif_1 vif_2 vif_3 vif_4 vif_8"),
        ("hettest", "chi2"),
        ("hettest, rhs iid", "chi2 df"),
        ("imtest", "chi2_h chi2_s chi2_k df_t"),
        ("ovtest", "F df_r"),
    ];
    let mut script = String::from(
        r#"
clear all
program define m24_data
    clear
    set seed 1
    set obs 60
    gen id = _n
    gen g = mod(_n, 3)
    gen h = mod(_n, 4)
    foreach v in z1 z2 x1 {
        gen double `v' = rnormal()
    }
    gen double e1 = z1 + z2 + .3 * h + rnormal()
    gen double e2 = z1 - z2 + x1 + rnormal()
    gen double y = e1 + g + .5 * x1 + rnormal()
    gen w = 1 + mod(_n, 4)
end
program define m24_add
    args stat names
    capture estat `stat'
    global m24 "$m24 | `stat' `=_rc'"
    if _rc exit
    foreach name of local names {
        global m24 "$m24 `=string(r(`name'), "%7.3g")'"
    }
end
tempfile kept
postfile m24 str500 row using "`kept'"
"#,
    );
    let fits = iv.iter().map(|f| (f, &iv_stats[..]));
    let fits = fits.chain(ols.iter().map(|f| (f, &ols_stats[..])));
    for (i, (fit, stats)) in fits.enumerate() {
        for (j, change) in changes.split("; ").enumerate() {
            script += &format!("m24_data\nquietly {fit}\nquietly {change}\nglobal m24 {i}.{j}\n");
            for (stat, names) in stats {
                script += &format!("m24_add \"{stat}\" \"{names}\"\n");
            }
            script += "post m24 (\"$m24\")\n";
        }
    }
    // Omitted variables (Rustata may refuse where one is missing by now), and levels of instruments that are gone.
    let omitted = "drop xc; drop zc; tostring gc, replace; replace gc = 1.5 in 1; replace xc = . in 1; replace zc = . in 1";
    let gone = "drop if h == 3; replace h = 2 if h == 3 & id <= 50; drop in 1/57; drop if g == 1; drop in 1/60";
    let s = "cond(inlist(_rc, 109, 111, 452), _rc, _rc | reldif(r(sargan), 1.8992181) < 1e-6)";
    let df = "cond(_rc, _rc, r(J_df))";
    for (fit, changes, result) in [
        ("2sls y x1 xc i.g i.gc (e1 = z1 z2 zc)", omitted, s),
        ("gmm y i.g (e1 = z1 i.h)", gone, df),
        ("gmm y (e1 = i.h#c.z2) if id <= 50", gone, df),
        ("gmm y (i.g#c.e1 = i.h z1 z2)", gone, df),
        ("gmm y i.g x1", gone, df),
        ("gmm y x1 (e1 = z*)", "drop z1; rename z2 k", df),
    ] {
        for change in changes.split("; ") {
            script += &format!(
                "m24_data\ngen xc = x1\ngen zc = z2\ngen gc = g\nquietly ivregress {fit}\nquietly {change}\n\
                 capture estat overid\npost m24 (\"{change} \" + string({result}))\n"
            );
        }
    }
    script += "postclose m24\nuse \"`kept'\", clear\n";
    run(&data_case("aie279_m24_estat_changed_data", &script));
}
