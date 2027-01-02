//! Clean-room synthetic differential parity tests:
//!
//! 1. Time-series-operated factor variables, fused/chained TS+factor operators (`i.L.g`,
//!    `L.i.g`, `iL.g`, `Li.g`, `L.g#c.x`, `L.g##c.x`, `1.L.g`, `L.1.g`, `1L.g`, `ib2.L.g`,
//!    `L2ib2.g`, `ib(last).L.g`, `o2.L.g`, `i1.g`, `i1L.g`, `L.c.x`, `l2c.x`, `c.L.c.x`,
//!    `LDc.x`, `coLD.x`, `i.L(1/2).g`, `cL(1/2).x`, `D.`/`S.` rejection `r(198)`), `fvset base`
//!    inheritance on `i.L.g`, wildcards/ranges inside `#`/`##` interactions (`i.g#c.D_*`,
//!    `i.g##c.D_*`, `c.(D_*)#i.g`, `L.D_*`), `fvexpand`/`fvrevar`/`_rmcoll`, and `predict` after
//!    `i.L.g`;
//! 2. Lagged, seasonal, chained TS, and mixed bare-continuous interaction coefficient references
//!    (`l.x`, `L1.x`, `s2.z`, `d.l.w`, `1.run#EC`, `EC#1.run`, `1.h#l.x`, `1.L.g`, `1l.g`,
//!    `oL.x`/`o.l.x` omit preference, `1b.g#EC` base mismatch `r(111)`) across `_b[]`, `_se[]`,
//!    `test`, `lincom`, `nlcom`, `testparm`, `predictnl`, matrix subscripts, and multi-equation
//!    `suest` (including `[eq]`, `[eq]: varlist`, and unspaced `[eq]v1[eq]v2`);
//! 3. TS-operated varlists (`summarize`, `list`, `pwcorr`, `correlate`, `xtsum`, `dfuller`,
//!    `pperron`, `corrgram`, `collapse`, `twoway`/`tsline`, `matrix accum`/`vecaccum`/`score`,
//!    `gen L.abbr`) and Stata factor/continuous expressions (`1.g`, `1.g#c.x`, `1.g#x`, `1.L.g`,
//!    `c.L.x`, `1b.g`, `1o.g`, `1bn.g`, `0b.g#c.x`, `0b.g#co.x`, `0b.g#0b.h`, `0b.g#1.h`,
//!    `1.e2`, `1.e-2`).
//!
//! All scripts are clean-room synthetic probes observing only scalars, matrices, and return codes.

use std::sync::{Mutex, MutexGuard};

use rustata_stata_test::{DiffCase, GoldenStore, live_engine_lock, run_case_from_env, scalar_key};

static ENGINE_LOCK: Mutex<()> = Mutex::new(());

fn engine_lock() -> Option<MutexGuard<'static, ()>> {
    live_engine_lock(&ENGINE_LOCK)
}

fn run(case: &DiffCase) {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("wave2f parity failed for {}: {e:?}", case.case_id));
}

fn scalars(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| scalar_key::scalar(n)).collect()
}

fn matrices(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| (*n).to_string()).collect()
}

#[test]
fn wave2f_m1_ts_factor_operators_and_wildcards_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 48
gen int id = cond(_n <= 24, 1, 2)
bysort id: gen int t = _n
xtset id t
gen double D_1 = cos(_n * 0.4) + 0.05 * t
gen double D_2 = sin(_n * 0.3) - 0.02 * t
gen double x = 0.7 * D_1 + 0.3 * D_2 + 0.1 * sin(_n * 1.1)
gen int g = mod(_n, 3)
gen int h = mod(_n, 2)
gen double y = 1.5 + 0.8 * x + 1.2 * (L.g == 1) - 0.6 * (L.g == 2) + 0.4 * D_1 + 0.3 * sin(_n * 0.7)

* 1. Core TS-operated factor regressions & stripe parity
regress y i.L.g c.x
matrix B_iLg = e(b)
matrix V_iLg = e(V)
scalar eq_iLg_stripes = ("`: colnames e(b)'" == "0bL.g 1L.g 2L.g x _cons")

regress y L.i.g c.x
scalar eq_Lig_stripes = ("`: colnames e(b)'" == "0bL.g 1L.g 2L.g x _cons")

regress y iL.g c.x
scalar eq_iLg_fused = ("`: colnames e(b)'" == "0bL.g 1L.g 2L.g x _cons")

regress y Li.g c.x
scalar eq_Lig_fused = ("`: colnames e(b)'" == "0bL.g 1L.g 2L.g x _cons")

regress y L.g##c.x
matrix B_Lg_cc_x = e(b)
scalar eq_Lg_cc_x_stripes = ("`: colnames e(b)'" == "0bL.g 1L.g 2L.g x 0bL.g#co.x 1L.g#c.x 2L.g#c.x _cons")

regress y L.g#c.x
scalar eq_Lg_c_x_stripes = ("`: colnames e(b)'" == "0bL.g#c.x 1L.g#c.x 2L.g#c.x _cons")

regress y ib2.L.g L2ib2.h
scalar eq_ib2_stripes = ("`: colnames e(b)'" == "0L.g 1L.g 2bL.g 0L2.h 1L2.h _cons")

regress y ib(last).L.g o2.L.g
scalar eq_iblast_o2 = ("`: colnames e(b)'" == "0L.g 1L.g 2bL.g _cons")

regress y 1.L.g
local s_1Lg "`: colnames e(b)'"
regress y L.1.g
local s_L1g "`: colnames e(b)'"
regress y 1L.g
local s_1Lg2 "`: colnames e(b)'"
regress y i1L.g
local s_i1Lg "`: colnames e(b)'"
scalar eq_single_level_dedup = ("`s_1Lg'" == "1L.g _cons" & "`s_L1g'" == "1L.g _cons" & "`s_1Lg2'" == "1L.g _cons" & "`s_i1Lg'" == "1L.g _cons")

regress y L.c.x l2c.x c.L.c.x LDc.D_1
matrix B_ts_cont = e(b)
scalar eq_ts_cont_stripes = ("`: colnames e(b)'" == "L.x L2.x oL.x LD.D_1 _cons")

regress y i.L(1/2).g cL(1/2).x
scalar eq_ts_numlists = ("`: colnames e(b)'" == "0bL.g 1L.g 2L.g 0bL2.g 1L2.g 2L2.g L.x L2.x _cons")

regress y i.L.F.g i.L0.g
scalar eq_ts_ident_cancel = ("`: colnames e(b)'" == "0b.g 1.g 2.g 0b.g 1o.g 2o.g _cons")

* 2. Difference / seasonal operators on factor vars must fail with r(198)
capture regress y i.D.g
scalar rc_iDg = _rc
capture regress y i.S2.g
scalar rc_iS2g = _rc
capture regress y D.g#c.x
scalar rc_Dg_cx = _rc
capture regress y L.D.g#c.x
scalar rc_LDg_cx = _rc
capture fvexpand i.D.g
scalar rc_fvexp_iDg = _rc

* 3. fvset base inheritance on i.L.g
fvset base 2 g
regress y i.L.g c.x
scalar eq_fvset_iLg = ("`: colnames e(b)'" == "0L.g 1L.g 2bL.g x _cons")
fvset base default g

* 4. Wildcards & ranges after operators and inside #/## interactions
regress y i.h#c.D_*
matrix B_wc_inter = e(b)
scalar eq_wc_inter = ("`: colnames e(b)'" == "0b.h#c.D_1 1.h#c.D_1 0b.h#c.D_2 1.h#c.D_2 _cons")

regress y i.h##c.D_*
scalar eq_wc_full = ("`: colnames e(b)'" == "0b.h 1.h D_1 D_2 0b.h#co.D_1 1.h#c.D_1 0b.h#co.D_2 1.h#c.D_2 _cons")

regress y c.(D_*)#i.h
scalar eq_wc_paren = ("`: colnames e(b)'" == "0b.h#c.D_1 1.h#c.D_1 0b.h#c.D_2 1.h#c.D_2 _cons")

regress y L.D_*
scalar eq_wc_ts = ("`: colnames e(b)'" == "L.D_1 L.D_2 _cons")

* 5. fvexpand, fvrevar, _rmcoll on TS-operated factors
fvexpand i.L.g
scalar fvexp_iLg = ("`r(varlist)'" == "0bL.g 1L.g 2L.g")

fvexpand L.g#c.x
scalar fvexp_Lgcx = ("`r(varlist)'" == "0bL.g#c.x 1L.g#c.x 2L.g#c.x")

_rmcoll i.L.g c.x
scalar rmcoll_iLg = ("`r(varlist)'" == "i(0 1 2)b0L.g x")

fvrevar i.L.g
local fv_created `r(varlist)'
scalar fvrevar_count = wordcount("`fv_created'")

* 6. predict after i.L.g (exact values + r(5) if sort order disturbed)
regress y i.L.g c.x
predict double yhat_iLg, xb
summarize yhat_iLg
scalar pred_n = r(N)
scalar pred_mean = r(mean)
scalar pred_sd = r(sd)
scalar pred_row2 = yhat_iLg[2]
scalar pred_row10 = yhat_iLg[10]

preserve
sort x
capture predict double yhat_bad, xb
scalar rc_pred_unsorted = _rc
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m1_ts_factor_operators_and_wildcards", script)
        .require_scalars(scalars(&[
            "eq_iLg_stripes",
            "eq_Lig_stripes",
            "eq_iLg_fused",
            "eq_Lig_fused",
            "eq_Lg_cc_x_stripes",
            "eq_Lg_c_x_stripes",
            "eq_ib2_stripes",
            "eq_iblast_o2",
            "eq_single_level_dedup",
            "eq_ts_cont_stripes",
            "eq_ts_numlists",
            "eq_ts_ident_cancel",
            "rc_iDg",
            "rc_iS2g",
            "rc_Dg_cx",
            "rc_LDg_cx",
            "rc_fvexp_iDg",
            "eq_fvset_iLg",
            "eq_wc_inter",
            "eq_wc_full",
            "eq_wc_paren",
            "eq_wc_ts",
            "fvexp_iLg",
            "fvexp_Lgcx",
            "rmcoll_iLg",
            "fvrevar_count",
            "pred_n",
            "pred_mean",
            "pred_sd",
            "pred_row2",
            "pred_row10",
            "rc_pred_unsorted",
        ]))
        .require_matrices(matrices(&[
            "B_iLg",
            "V_iLg",
            "B_Lg_cc_x",
            "B_ts_cont",
            "B_wc_inter",
        ]));
    run(&case);
}

#[test]
fn wave2f_m1_lagged_coef_refs_and_postest_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 60
gen int id = cond(_n <= 30, 1, 2)
bysort id: gen int t = _n
xtset id t
gen double gini_0_110 = 30 + 0.4 * t + 3 * cos(_n * 0.5)
gen double c_exc_rtot = 10 + 0.2 * t + 2 * sin(_n * 0.4)
gen double w = sin(_n * 0.9) + 0.1 * t
gen double EC = cos(_n * 0.3) + 0.05 * t
gen int run = mod(_n, 2)
gen int g = mod(_n, 3)
gen double zconst = 5
gen double y = 2 + 0.5 * L.gini_0_110 - 0.3 * S2.c_exc_rtot + 0.4 * LD.w + 0.7 * (run == 1) * EC + 0.6 * (L.g == 1) + 0.2 * sin(_n * 1.3)

* 1. Single-equation lagged, seasonal, chained TS, bare continuous interactions, TS factor coefs
regress y L.gini_0_110 S2.c_exc_rtot LD.w i.run##c.EC i.L.g

scalar b_lgini = _b[l.gini_0_110]
scalar se_lgini = _se[l1.gini_0_110]
scalar b_s2 = _b[s2.c_exc_rtot]
scalar b_dlw = _b[d.l.w]
scalar b_l1d1w = _b[l1.d1.w]
scalar b_1runEC = _b[1.run#EC]
scalar b_EC1run = _b[EC#1.run]
scalar se_1runEC = _se[1.run#EC]
scalar b_1Lg_dot = _b[1.L.g]
scalar b_L1g = _b[L.1.g]
scalar b_1lg = _b[1l.g]

* Matrix subscripts with canonicalized TS & bare interaction names
matrix B = e(b)
scalar mat_lgini = B[1, "l.gini_0_110"]
scalar mat_s2 = B[1, "s2.c_exc_rtot"]
scalar mat_1runEC = B[1, "1.run#EC"]
scalar mat_1Lg = B[1, "1.L.g"]

* Explicit base/omit marks on interactions
scalar b_0b_EC = _b[0b.run#EC]
scalar b_0_EC = _b[0.run#EC]
scalar b_1o_EC = _b[1o.run#EC]
scalar b_1bn_EC = _b[1bn.run#EC]
capture scalar b_bad_base = _b[1b.run#EC]
scalar rc_bad_base = _rc

* test / lincom / nlcom / testparm / predictnl with lowercase TS & bare interactions
test l.gini_0_110 = 0
scalar test_lgini_F = r(F)
test s2.c_exc_rtot = d.l.w
scalar test_s2_dlw_F = r(F)
test 1.run#EC = 0
scalar test_1runEC_F = r(F)
test 1.L.g = 2l.g
scalar test_1Lg_F = r(F)

lincom l.gini_0_110 + s2.c_exc_rtot + 1.run#EC + 1.L.g
scalar lc_est = r(estimate)
scalar lc_se = r(se)

nlcom _b[l.gini_0_110] * _b[1.run#EC] + _b[s2.c_exc_rtot]
matrix NL_b = r(b)
matrix NL_V = r(V)
scalar nl_est = el(NL_b, 1, 1)
scalar nl_var = el(NL_V, 1, 1)

testparm l.gini_0_110 s2.c_exc_rtot d.l.w i.L.g
scalar tp_F = r(F)
scalar tp_df = r(df)

predictnl double pnl_hat = _b[l.gini_0_110] * L.gini_0_110 + _b[1.run#EC] * (1.run#c.EC)
summarize pnl_hat
scalar pnl_mean = r(mean)
scalar pnl_sd = r(sd)

* 2. Duplicate / collinear TS column omit preference (`L.w oL.w` and sole `oL.zconst`)
regress y L.w L.w L.zconst
scalar dup_active = _b[l.w]
scalar dup_omit1 = _b[oL.w]
scalar dup_omit2 = _b[o.l.w]
scalar sole_omit = _b[l.zconst]

* 3. Factor-factor bare interaction must NOT silently match factor#factor
regress y i.run##i.g
capture scalar ff_bad = _b[1.run#g]
scalar rc_ff_bad = _rc

* 4. Multi-equation suest postestimation (lagged refs, bare interaction, [eq], [eq]:, unspaced [eq]v[eq]v)
regress y L.gini_0_110 L2.gini_0_110 i.run##c.EC i.L.g
est store m1
regress y L.gini_0_110 L2.gini_0_110 i.run##c.EC i.L.g if t > 4
est store m2
suest m1 m2

scalar su_b1 = [m1_mean]_b[l.gini_0_110]
scalar su_b2 = [m2_mean]_b[1.run#EC]
scalar su_b3 = [m1_mean]_b[1l.g]

test [m1_mean]l.gini_0_110 = [m2_mean]l.gini_0_110
scalar su_test_eq_chi2 = r(chi2)

test [m1_mean]l2.gini_0_110[m1_mean]l.gini_0_110
scalar su_test_nosp_chi2 = r(chi2)
scalar su_test_nosp_df = r(df)

test [m1_mean]: l.gini_0_110 l2.gini_0_110
scalar su_test_colon_chi2 = r(chi2)
scalar su_test_colon_df = r(df)

test [m1_mean]
scalar su_test_whole_chi2 = r(chi2)
scalar su_test_whole_df = r(df)

capture test [no_such_eq]
scalar rc_test_badeq = _rc

lincom [m1_mean]l.gini_0_110 - [m2_mean]l.gini_0_110 + [m1_mean]1.run#EC
scalar su_lc_est = r(estimate)
scalar su_lc_se = r(se)

nlcom [m1_mean]l.gini_0_110 / ([m2_mean]l.gini_0_110 + 1) + [m1_mean]1.L.g
scalar su_nl_est = el(r(b), 1, 1)
scalar su_nl_var = el(r(V), 1, 1)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m1_lagged_coef_refs_and_postest", script).require_scalars(
        scalars(&[
            "b_lgini",
            "se_lgini",
            "b_s2",
            "b_dlw",
            "b_l1d1w",
            "b_1runEC",
            "b_EC1run",
            "se_1runEC",
            "b_1Lg_dot",
            "b_L1g",
            "b_1lg",
            "mat_lgini",
            "mat_s2",
            "mat_1runEC",
            "mat_1Lg",
            "b_0b_EC",
            "b_0_EC",
            "b_1o_EC",
            "b_1bn_EC",
            "rc_bad_base",
            "test_lgini_F",
            "test_s2_dlw_F",
            "test_1runEC_F",
            "test_1Lg_F",
            "lc_est",
            "lc_se",
            "nl_est",
            "nl_var",
            "tp_F",
            "tp_df",
            "pnl_mean",
            "pnl_sd",
            "dup_active",
            "dup_omit1",
            "dup_omit2",
            "sole_omit",
            "rc_ff_bad",
            "su_b1",
            "su_b2",
            "su_b3",
            "su_test_eq_chi2",
            "su_test_nosp_chi2",
            "su_test_nosp_df",
            "su_test_colon_chi2",
            "su_test_colon_df",
            "su_test_whole_chi2",
            "su_test_whole_df",
            "rc_test_badeq",
            "su_lc_est",
            "su_lc_se",
            "su_nl_est",
            "su_nl_var",
        ]),
    );
    run(&case);
}

#[test]
fn wave2f_m1_ts_commands_and_factor_expr_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 40
gen int t = _n
tsset t
gen double my_long_x = _n * 1.5 + sin(_n * 0.5)
gen double D_1 = cos(_n * 0.4) + 0.1 * t
gen double D_2 = sin(_n * 0.3) + 0.05 * t
gen double y = 2 + 0.6 * D_1 + 0.4 * D_2 + 0.2 * cos(_n)
gen int g = mod(_n, 3)
gen int h = mod(_n, 2)

* 1. TS variable abbreviation in expressions & TS varlists across commands
gen double lag_abbr = L.my_long
scalar abbr_row2 = lag_abbr[2]
scalar abbr_row5 = lag_abbr[5]

summarize d.my_long
scalar sum_abbr_n = r(N)
scalar sum_abbr_mean = r(mean)

summarize L(1/2).D_1
scalar sum_nl_n = r(N)
scalar sum_nl_mean = r(mean)

summarize L.D_*
scalar sum_wc_mean = r(mean)

summarize L.(D_1 D_2)
scalar sum_grp_mean = r(mean)

capture list d.D_1 L(1/2).D_2 in 1/3
scalar rc_list_ts = _rc

pwcorr d.D_1 l.D_1
scalar pw_rho = r(rho)
scalar pw_n = r(N)

correlate L(1/2).D_1
scalar corr_nl_rho = r(rho)

dfuller d.D_1
scalar df_zt = r(Zt)

pperron d.D_1
scalar pp_zt = r(Zt)

corrgram d.D_1
scalar cg_ac1 = r(ac1)

capture twoway (line d.D_1 t), nodraw
scalar rc_twoway_ts = _rc
capture tsline d.D_1, nodraw
scalar rc_tsline_ts = _rc

* xtsum on panel TS variable
preserve
clear
set obs 30
gen int id = cond(_n <= 15, 1, 2)
bysort id: gen int pt = _n
xtset id pt
gen double px = pt * 1.2 + id + cos(_n)
xtsum d.px
scalar xtsum_n = r(N)
scalar xtsum_mean = r(mean)
scalar xtsum_sd = r(sd)
restore

* collapse with TS variables (default names & aliased)
preserve
collapse (mean) d.my_long_x l2.D_1 ld.D_2
unab cvars : _all
scalar coll_vars_ok = ("`cvars'" == "Dmy_long_x L2D_1 LDD_2")
scalar coll_v1 = Dmy_long_x[1]
scalar coll_v2 = L2D_1[1]
scalar coll_v3 = LDD_2[1]
restore

preserve
collapse (mean) mdx = d.my_long_x, by(h)
scalar coll_alias_0 = mdx[1]
scalar coll_alias_1 = mdx[2]
restore

* 2. matrix accum / vecaccum / score with TS continuous & TS factor stripes
matrix accum A_ts = d.D_1 l.D_1
matrix vecaccum V_ts = d.y l.D_1 d.D_2

regress y i.L.g L.D_1
matrix b_score = e(b)
matrix score double sc_ts = b_score
summarize sc_ts
scalar score_n = r(N)
scalar score_mean = r(mean)
scalar score_sd = r(sd)

* 3. Factor & continuous expressions in gen / scalar / if
preserve
clear
set obs 10
gen int t = _n
tsset t
gen double x = _n * 1.5
replace x = . in 5
gen int g = mod(_n, 3)
replace g = . in 6
gen int h = mod(_n, 2)

gen double e_1g = 1.g
gen double e_1gcx = 1.g#c.x
gen double e_1gx = 1.g#x
gen double e_1g1h = 1.g#1.h
gen double e_1Lg = 1.L.g
gen double e_1Lg2 = 1L.g
gen double e_L1g = L.1.g
gen double e_cLx = c.L.x
gen double e_Lcx = L.c.x
gen double e_1bg = 1b.g
gen double e_1og = 1o.g
gen double e_1bng = 1bn.g
gen double e_ox = o.x
gen double e_0bgcx = 0b.g#c.x
gen double e_0ogcx = 0o.g#c.x
gen double e_0bgcox = 0b.g#co.x
gen double e_0bg0bh = 0b.g#0b.h
gen double e_0bg1h = 0b.g#1.h
gen double e_1gcLx = 1.g#c.L.x
gen double e_cxcx = c.x#c.x

scalar f_1g_1 = e_1g[1]
scalar f_1g_6miss = missing(e_1g[6])
scalar f_1gcx_4 = e_1gcx[4]
scalar f_1gcx_5miss = missing(e_1gcx[5])
scalar f_1gx_4 = e_1gx[4]
scalar f_1g1h_1 = e_1g1h[1]
scalar f_1Lg_2 = e_1Lg[2]
scalar f_1Lg_eq = (e_1Lg[2] == e_1Lg2[2] & e_1Lg[2] == e_L1g[2])
scalar f_cLx_4 = e_cLx[4]
scalar f_Lcx_4 = e_Lcx[4]
scalar f_1bg_1 = e_1bg[1]
scalar f_1og_1 = e_1og[1]
scalar f_1bng_1 = e_1bng[1]
scalar f_ox_1 = e_ox[1]
scalar f_ox_5miss = missing(e_ox[5])
scalar f_0bgcx_3 = e_0bgcx[3]
scalar f_0ogcx_3 = e_0ogcx[3]
scalar f_0bgcox_3 = e_0bgcox[3]
scalar f_0bg0bh_3 = e_0bg0bh[3]
scalar f_0bg1h_3 = e_0bg1h[3]
scalar f_1gcLx_4 = e_1gcLx[4]
scalar f_cxcx_4 = e_cxcx[4]

* Scientific notation disambiguation (`1.e2` without vs with var `e2`, plus `1.e-2`)
scalar sci_no_var = 1.e2
scalar sci_signed = 1.e-2
gen double e2 = 1
scalar sci_with_var = 1.e2

capture gen double bad_ig = i.g
scalar rc_expr_ig = _rc
capture gen double bad_gh = g#h
scalar rc_expr_gh = _rc
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m1_ts_commands_and_factor_expr", script)
        .require_scalars(scalars(&[
            "abbr_row2",
            "abbr_row5",
            "sum_abbr_n",
            "sum_abbr_mean",
            "sum_nl_n",
            "sum_nl_mean",
            "sum_wc_mean",
            "sum_grp_mean",
            "rc_list_ts",
            "pw_rho",
            "pw_n",
            "corr_nl_rho",
            "df_zt",
            "pp_zt",
            "cg_ac1",
            "rc_twoway_ts",
            "rc_tsline_ts",
            "xtsum_n",
            "xtsum_mean",
            "xtsum_sd",
            "coll_vars_ok",
            "coll_v1",
            "coll_v2",
            "coll_v3",
            "coll_alias_0",
            "coll_alias_1",
            "score_n",
            "score_mean",
            "score_sd",
            "f_1g_1",
            "f_1g_6miss",
            "f_1gcx_4",
            "f_1gcx_5miss",
            "f_1gx_4",
            "f_1g1h_1",
            "f_1Lg_2",
            "f_1Lg_eq",
            "f_cLx_4",
            "f_Lcx_4",
            "f_1bg_1",
            "f_1og_1",
            "f_1bng_1",
            "f_ox_1",
            "f_ox_5miss",
            "f_0bgcx_3",
            "f_0ogcx_3",
            "f_0bgcox_3",
            "f_0bg0bh_3",
            "f_0bg1h_3",
            "f_1gcLx_4",
            "f_cxcx_4",
            "sci_no_var",
            "sci_signed",
            "sci_with_var",
            "rc_expr_ig",
            "rc_expr_gh",
        ]))
        .require_matrices(matrices(&["A_ts", "V_ts"]));
    run(&case);
}

#[test]
fn wave2f_m1_r2_fable_regressions_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 40
gen int t = _n
tsset t
gen double x = cos(_n * 0.4) + 0.1 * t
gen double y = 1.5 + 0.6 * x + 0.3 * sin(_n * 0.7)
gen double z = sin(_n * 0.5)
gen double treat_post = cos(_n * 0.2) + 0.05 * t
gen double v_b = sin(_n * 0.3)
gen double D_1 = cos(_n * 0.6)
gen double D_2 = sin(_n * 0.8)
gen int run = mod(_n, 2)
gen int g = mod(_n, 3)
gen str4 s = "ab"

* 1. P1-1: c(changed) == 0 and subsequent `use` succeeds after every TS-enabled read-only command
save qa, replace
save qb, replace

use qa, clear
correlate L.x x
scalar chg_corr = c(changed)
capture use qb
scalar use_corr = _rc

use qa, clear
correlate *x L.x
matrix C_wc = r(C)
scalar corr_wc_rows = rowsof(C_wc)
scalar chg_corr_wc = c(changed)

use qa, clear
summarize L.x *
scalar chg_sum = c(changed)
capture use qb
scalar use_sum = _rc

use qa, clear
pwcorr L.x *
scalar chg_pw = c(changed)
capture use qb
scalar use_pw = _rc

use qa, clear
list L.x in 1/2
scalar chg_list = c(changed)
capture use qb
scalar use_list = _rc

use qa, clear
dfuller d.x
scalar chg_df = c(changed)
capture use qb
scalar use_df = _rc

use qa, clear
pperron d.x
scalar chg_pp = c(changed)
capture use qb
scalar use_pp = _rc

use qa, clear
corrgram d.x
scalar chg_cg = c(changed)
capture use qb
scalar use_cg = _rc

use qa, clear
twoway (line d.x t), nodraw
scalar chg_tw = c(changed)
capture use qb
scalar use_tw = _rc

use qa, clear
tsline d.x, nodraw
scalar chg_tsl = c(changed)
capture use qb
scalar use_tsl = _rc

* Panel xtsum c(changed) + subsequent use
preserve
clear
set obs 20
gen int id = cond(_n <= 10, 1, 2)
bysort id: gen int pt = _n
xtset id pt
gen double px = pt + cos(_n)
save qp, replace
use qp, clear
xtsum d.px
scalar chg_xtsum = c(changed)
capture use qb
scalar use_xtsum = _rc
restore

* String lags rejected with r(109) on command varlists
use qa, clear
capture list L.s in 1/2
scalar rc_str_list = _rc
preserve
capture collapse (count) L.s
scalar rc_str_coll = _rc
restore
capture twoway line L.s t, nodraw
scalar rc_str_tw = _rc
capture summarize L.s
scalar rc_str_sum = _rc

* Tight `(stat)L.x` collapse with TS terms
preserve
collapse (mean)L.x (sd)sx=L.x
scalar coll_tight_mean = Lx[1]
scalar coll_tight_sd = sx[1]
restore

* 2. P1-2: Matrix string subscripts reject abbreviations (r(111)), colnumb() accepts them
matrix M = (7, 8)
matrix colnames M = treat_post c1
capture scalar sub_m_abbr = M[1, "treat"]
scalar rc_sub_m_abbr = _rc

regress y treat_post x i.run
matrix B = e(b)
capture scalar sub_b_abbr = B[1, "treat"]
scalar rc_sub_b_abbr = _rc
capture scalar sub_b_cons = B[1, "_co"]
scalar rc_sub_b_cons = _rc
capture scalar sub_b_trail = B[1, "x "]
scalar rc_sub_trail_sp = _rc
scalar cn_treat = colnumb(B, "treat")
scalar cn_full = colnumb(B, "treat_post")

* 3. P1-3: `replace a = 1 if 1.L.a == 1` self-referencing factor expression in panel
preserve
clear
set obs 60
gen int id = ceil(_n / 10)
bysort id: gen int pt = _n
xtset id pt
gen byte a = (pt == 3)
replace a = 1 if 1.L.a == 1
count if a == 1
scalar rep_fv_1 = r(N)

gen byte a2 = (pt == 3)
replace a2 = 1 if 1.L.a2 & pt > 1
count if a2 == 1
scalar rep_fv_2 = r(N)
restore

* 4. P2 fixes: omit marks, multi-eq [eq]-less test/testparm/lincom/nlcom, bare x#z, D0/S0, range#
use qa, clear
regress y x L.x
capture scalar bo_act = _b[o.x]
scalar rc_bo_act = _rc
capture scalar bo_lact = _b[o.L.x]
scalar rc_bo_lact = _rc
capture scalar bo_lact2 = _b[oL.x]
scalar rc_bo_lact2 = _rc

regress y z z L.x L.x
scalar dup_b_oz = _b[o.z]
lincom o.z
scalar dup_lc_oz = r(estimate)
scalar dup_b_olx = _b[o.L.x]
lincom o.L.x
scalar dup_lc_olx = r(estimate)

regress y c.x##c.z
capture lincom x#z
scalar rc_lc_bare_xz = _rc
capture lincom _b[x#z]
scalar rc_lc_b_xz = _rc
capture test x#z = 0
scalar rc_test_bare_xz = _rc
test x#z
scalar test_var_xz_df = r(df)
scalar b_xz_ok = (_b[x#z] == _b[c.x#c.z])

capture regress y i.D0.g
scalar rc_iD0g = _rc
capture regress y i.S0.g
scalar rc_iS0g = _rc
capture regress y c.D_1-D_2#i.run
scalar rc_range_inter = _rc
capture regress y i.run#c.D_1-D_2
scalar rc_range_second = _rc

* Multi-eq suest: unqualified test/testparm test across ALL equations; test = 0 / lincom first match; nlcom eq1 only
regress y L.x z v_b
est store m1
regress y L.x z v_b if t > 3
est store m2
suest m1 m2

test l.x
scalar su_all_test_df = r(df)
scalar su_all_test_chi2 = r(chi2)

test l.x = 0
scalar su_eq0_test_df = r(df)
scalar su_eq0_test_chi2 = r(chi2)

testparm l.x
scalar su_all_tp_df = r(df)
scalar su_all_tp_chi2 = r(chi2)

capture testparm l.x, equal
scalar rc_su_tp_eq = _rc

test [m1_mean]v_b[m2_mean]v_b
scalar su_vb_df = r(df)
scalar su_vb_chi2 = r(chi2)

* Variable present only in equation 2
regress y z
est store m3
regress y L.x z if t > 3
est store m4
suest m3 m4

lincom l.x
scalar su_eq2_lc = r(estimate)
capture nlcom _b[l.x]
scalar rc_su_eq2_nl = _rc
test l.x
scalar su_eq2_test_df = r(df)
scalar su_eq2_test_chi2 = r(chi2)

* R3 regression: testparm matches first equation only, then tests matched names across all eqs
capture testparm l.x
scalar rc_su_eq2_tp_lx = _rc
testparm z l.x
scalar su_eq2_tp_zlx_df = r(df)
scalar su_eq2_tp_zlx_chi2 = r(chi2)
testparm *
scalar su_eq2_tp_star_df = r(df)
scalar su_eq2_tp_star_chi2 = r(chi2)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m1_r2_fable_regressions", script).require_scalars(scalars(&[
        "chg_corr",
        "use_corr",
        "corr_wc_rows",
        "chg_corr_wc",
        "chg_sum",
        "use_sum",
        "chg_pw",
        "use_pw",
        "chg_list",
        "use_list",
        "chg_df",
        "use_df",
        "chg_pp",
        "use_pp",
        "chg_cg",
        "use_cg",
        "chg_tw",
        "use_tw",
        "chg_tsl",
        "use_tsl",
        "chg_xtsum",
        "use_xtsum",
        "rc_str_list",
        "rc_str_coll",
        "rc_str_tw",
        "rc_str_sum",
        "coll_tight_mean",
        "coll_tight_sd",
        "rc_sub_m_abbr",
        "rc_sub_b_abbr",
        "rc_sub_b_cons",
        "rc_sub_trail_sp",
        "cn_treat",
        "cn_full",
        "rep_fv_1",
        "rep_fv_2",
        "rc_bo_act",
        "rc_bo_lact",
        "rc_bo_lact2",
        "dup_b_oz",
        "dup_lc_oz",
        "dup_b_olx",
        "dup_lc_olx",
        "rc_lc_bare_xz",
        "rc_lc_b_xz",
        "rc_test_bare_xz",
        "test_var_xz_df",
        "b_xz_ok",
        "rc_iD0g",
        "rc_iS0g",
        "rc_range_inter",
        "rc_range_second",
        "su_all_test_df",
        "su_all_test_chi2",
        "su_eq0_test_df",
        "su_eq0_test_chi2",
        "su_all_tp_df",
        "su_all_tp_chi2",
        "rc_su_tp_eq",
        "su_vb_df",
        "su_vb_chi2",
        "su_eq2_lc",
        "rc_su_eq2_nl",
        "su_eq2_test_df",
        "su_eq2_test_chi2",
        "rc_su_eq2_tp_lx",
        "su_eq2_tp_zlx_df",
        "su_eq2_tp_zlx_chi2",
        "su_eq2_tp_star_df",
        "su_eq2_tp_star_chi2",
    ]));
    run(&case);
}

#[test]
fn wave2f_m1_1_estat_iv_ts_and_mlogit_testparm_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 55
gen int t = _n
tsset t
gen double z = sin(_n * 0.35) + 0.04 * t
gen double x = cos(_n * 0.25) + 0.3 * sin(_n * 0.6)
gen double w = 0.7 * z + 0.4 * L.z + 0.3 * x + 0.2 * cos(_n * 0.9)
replace w = 0.7 * z + 0.3 * x + 0.2 * cos(_n * 0.9) if missing(w)
gen double y = 1.2 + 0.8 * w - 0.5 * x + 0.25 * sin(_n * 0.8)

save qiv, replace
save qiv2, replace

* 1. `estat firststage/overid/endogenous` after TS `ivregress` must never leak dotted TS columns
*    or dirty `c(changed)`, even before a subsequent `regress` + `predict`.
use qiv, clear
scalar k_base = c(k)
ivregress 2sls D.y L.x (D.w = L.z L2.z)
scalar k_after_iv = c(k)
scalar chg_after_iv = c(changed)

estat firststage
scalar fs_mineig = r(mineig)
scalar k_after_fs = c(k)
scalar chg_after_fs = c(changed)

estat overid
scalar ov_sargan = r(sargan)
scalar ov_basmann = r(basmann)
scalar k_after_ov = c(k)
scalar chg_after_ov = c(changed)

estat endogenous
scalar en_durbin = r(durbin)
scalar en_wu = r(wu)
scalar k_after_en = c(k)
scalar chg_after_en = c(changed)

* Subsequent `use` without `clear` succeeds because `c(changed)` stayed 0.
capture use qiv2
scalar rc_use_after_estat = _rc

* Subsequent `regress` + `predict` leaves exact `k_base + 1` variables (zero leaked TS columns).
use qiv, clear
ivregress 2sls D.y L.x (D.w = L.z L2.z)
estat firststage
estat overid
estat endogenous
regress D.y L.x L.z
scalar reg_n = e(N)
scalar reg_b_lx = _b[L.x]
predict double res, resid
scalar k_after_reg_pred = c(k)
summarize res
scalar res_n = r(N)
scalar res_mean = r(mean)

* Error-path `estat overid` on a just-identified TS model also cleans up TS columns & `c(changed)`.
use qiv, clear
ivregress 2sls D.y L.x (D.w = L.z)
capture estat overid
scalar rc_ov_justid = _rc
scalar k_after_ov_err = c(k)
scalar chg_after_ov_err = c(changed)

* 2. Fable R3 P2: `testparm` after `mlogit, baseoutcome(<first>)` (`e(ibaseout) == 1`) matches
*    against equation 2, while `baseoutcome(<non-first>)` and `mprobit, baseoutcome(<first>)`
*    match against equation 1.
clear
set obs 72
gen byte treat = mod(_n - 1, 3)
gen double x1 = mod(7 * _n, 11) * 0.2 - 1.0
gen double x2 = mod(5 * _n, 9) * 0.25 - 1.0
gen byte occ = mod(floor((_n - 1) / 3) + mod(_n, 2), 3)

mlogit occ i.treat x1 x2, baseoutcome(0)
scalar ml0_ibase = e(ibaseout)
testparm i.treat
scalar ml0_tp_tr_df = r(df)
scalar ml0_tp_tr_chi2 = r(chi2)
testparm x1
scalar ml0_tp_x1_df = r(df)
scalar ml0_tp_x1_chi2 = r(chi2)
testparm *
scalar ml0_tp_all_df = r(df)
scalar ml0_tp_all_chi2 = r(chi2)

mlogit occ i.treat x1 x2, baseoutcome(1)
scalar ml1_ibase = e(ibaseout)
testparm i.treat
scalar ml1_tp_tr_df = r(df)
scalar ml1_tp_tr_chi2 = r(chi2)

mprobit occ i.treat x1 in 1/48, baseoutcome(0) intpoints(5)
scalar mp0_ibase = e(ibaseout)
capture testparm i.treat
scalar rc_mp0_tp_tr = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m1_1_estat_iv_ts_and_mlogit_testparm", script)
        .require_scalars(scalars(&[
            "k_base",
            "k_after_iv",
            "chg_after_iv",
            "fs_mineig",
            "k_after_fs",
            "chg_after_fs",
            "ov_sargan",
            "ov_basmann",
            "k_after_ov",
            "chg_after_ov",
            "en_durbin",
            "en_wu",
            "k_after_en",
            "chg_after_en",
            "rc_use_after_estat",
            "reg_n",
            "reg_b_lx",
            "k_after_reg_pred",
            "res_n",
            "res_mean",
            "rc_ov_justid",
            "k_after_ov_err",
            "chg_after_ov_err",
            "ml0_ibase",
            "ml0_tp_tr_df",
            "ml0_tp_tr_chi2",
            "ml0_tp_x1_df",
            "ml0_tp_x1_chi2",
            "ml0_tp_all_df",
            "ml0_tp_all_chi2",
            "ml1_ibase",
            "ml1_tp_tr_df",
            "ml1_tp_tr_chi2",
            "mp0_ibase",
            "rc_mp0_tp_tr",
        ]));
    run(&case);
}

#[test]
fn wave2f_m2_predict_cooksd_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 20
gen int t = _n
tsset t
gen double x1 = mod(_n * 7, 13) * 0.3 - 1.5
gen double x2 = mod(_n * 5, 11) * 0.4 - 1.0
gen byte g = mod(_n, 3)
gen double w = 1 + mod(_n, 4)
gen int fw = 1 + mod(_n, 3)
gen int cl = mod(_n, 5)
gen double y = 2.0 + 1.5 * x1 - 0.8 * x2 + 0.5 * (g == 1) - 0.3 * (g == 2) + 0.4 * sin(_n)
gen byte hi_lev = (_n == 20)
gen double x_dup = x1
gen double c1 = 1
gen byte bin = mod(_n, 2)

* 1. Plain OLS + out-of-sample rows, if qualifier, abbreviations, default type, nooffset, stub*
regress y x1 x2 if _n <= 15
predict double cd_ols, cooksd
quietly count if !missing(cd_ols)
scalar ols_nonmiss = r(N)
scalar ols_r1 = cd_ols[1]
scalar ols_r5 = cd_ols[5]
scalar ols_r16 = cd_ols[16]
local lbl : variable label cd_ols
scalar ols_lbl_ok = ("`lbl'" == "Cook's D")

predict double cd_if if _n >= 10, cooksd
quietly count if !missing(cd_if)
scalar if_nonmiss = r(N)
scalar if_r9_miss = missing(cd_if[9])
scalar if_r10_eq = abs(cd_if[10] - cd_ols[10]) < 1e-12
scalar if_r16_miss = missing(cd_if[16])

predict cd_c, c
local ty_c : type cd_c
scalar abbr_c_flt = ("`ty_c'" == "float")
scalar abbr_c_r1 = cd_c[1]
predict double cd_nooff, coo nooffset
scalar nooff_r1 = cd_nooff[1]
capture predict double cd_st*, cooksd
scalar rc_stub = _rc

* Out-of-sample h > 1 row and mutated regressor row
preserve
replace x1 = 100 in 16
predict double cd_hgt1, cooksd
scalar hgt1_r16 = cd_hgt1[16]
restore

preserve
replace x1 = x1 + 10 in 1
predict double cd_mut, cooksd
scalar mut_r1 = cd_mut[1]
scalar mut_r2_eq = abs(cd_mut[2] - cd_ols[2]) < 1e-12
restore

* 2. noconstant, constant-only, collinear + factor + exact unit-leverage, unseen factor
regress y x1 x2, noconstant
predict double cd_nc, cooksd
scalar nc_r1 = cd_nc[1]

regress y
predict double cd_cons, cooksd
scalar cons_r1 = cd_cons[1]

gen double y_int = 1 + 2 * (_n <= 10) + 5 * hi_lev
regress y_int hi_lev
predict double cd_int, cooksd
scalar unit_lev_miss = missing(cd_int[20])
scalar unit_lev_r1 = cd_int[1]

regress y x1 x_dup i.g
predict double cd_col, cooksd
scalar col_r1 = cd_col[1]

regress y x1 i.g if g != 2
predict double cd_unseen, cooksd
scalar unseen_g2 = cd_unseen[2]

* Perfect fit (rmse == 0) & saturated (df_r == 0) & missing y
gen double y_perf = 3 + 2 * x1
regress y_perf x1
predict double cd_perf, cooksd
scalar perf_miss = missing(cd_perf[1])

regress y x1 x2 in 1/3
predict double cd_sat, cooksd
scalar sat_miss = missing(cd_sat[1])

preserve
replace y = . in 10
regress y x1 x2
predict double cd_my, cooksd
scalar missy_r10 = missing(cd_my[10])
scalar missy_r1 = cd_my[1]
restore

* 3. Weights & VCE rules (fw ok; aw/iw r(135); pw/robust/cluster/hc2/hc3/aw+robust r(198))
regress y x1 x2 [fw=fw]
predict double cd_fw, cooksd
scalar fw_r1 = cd_fw[1]
scalar fw_r2 = cd_fw[2]

regress y x1 x2 [aw=w]
capture predict double cd_aw, cooksd
scalar rc_aw = _rc

regress y x1 x2 [iw=w]
capture predict double cd_iw, cooksd
scalar rc_iw = _rc

regress y x1 x2 [pw=w]
capture predict double cd_pw, cooksd
scalar rc_pw = _rc

regress y x1 x2, vce(robust)
capture predict double cd_rob, cooksd
scalar rc_rob = _rc

regress y x1 x2, vce(cluster cl)
capture predict double cd_cl, cooksd
scalar rc_cl = _rc

regress y x1 x2, vce(hc2)
capture predict double cd_hc2, cooksd
scalar rc_hc2 = _rc

regress y x1 x2, vce(hc3)
capture predict double cd_hc3, cooksd
scalar rc_hc3 = _rc

regress y x1 x2 [aw=w], vce(robust)
capture predict double cd_awrob, cooksd
scalar rc_awrob = _rc

* 4. areg cooksd (plain, fw, oos, robust r(198), aw r(135)) & rejected estimators
areg y x1 x2 if _n <= 15, absorb(g)
predict double cd_areg, cooksd
quietly count if !missing(cd_areg)
scalar areg_nonmiss = r(N)
scalar areg_r1 = cd_areg[1]
scalar areg_r16 = cd_areg[16]

areg y x1 x2 [fw=fw], absorb(g)
predict double cd_afw, cooksd
scalar areg_fw_r1 = cd_afw[1]

areg y x1 x2, absorb(g) vce(robust)
capture predict double cd_arob, cooksd
scalar rc_areg_rob = _rc

areg y x1 x2 [aw=w], absorb(g)
capture predict double cd_aaw, cooksd
scalar rc_areg_aw = _rc

logit bin x1 x2
capture predict double cd_log, cooksd
scalar rc_logit = _rc

probit bin x1 x2
capture predict double cd_prob, cooksd
scalar rc_probit = _rc

rreg y x1 x2
capture predict double cd_rreg, cooksd
scalar rc_rreg = _rc

ivregress 2sls y x1 (x2 = w)
capture predict double cd_iv, cooksd
scalar rc_iv = _rc

* 5. TS regressor in regress + drop regressor check
regress y L.x1 x2
predict double cd_ts, cooksd
scalar ts_r1_miss = missing(cd_ts[1])
scalar ts_r2 = cd_ts[2]

preserve
drop x1
capture predict double cd_drop, cooksd
scalar rc_drop = _rc
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m2_predict_cooksd", script).require_scalars(scalars(&[
        "ols_nonmiss",
        "ols_r1",
        "ols_r5",
        "ols_r16",
        "ols_lbl_ok",
        "if_nonmiss",
        "if_r9_miss",
        "if_r10_eq",
        "if_r16_miss",
        "abbr_c_flt",
        "abbr_c_r1",
        "nooff_r1",
        "rc_stub",
        "hgt1_r16",
        "mut_r1",
        "mut_r2_eq",
        "nc_r1",
        "cons_r1",
        "unit_lev_miss",
        "unit_lev_r1",
        "col_r1",
        "unseen_g2",
        "perf_miss",
        "sat_miss",
        "missy_r10",
        "missy_r1",
        "fw_r1",
        "fw_r2",
        "rc_aw",
        "rc_iw",
        "rc_pw",
        "rc_rob",
        "rc_cl",
        "rc_hc2",
        "rc_hc3",
        "rc_awrob",
        "areg_nonmiss",
        "areg_r1",
        "areg_r16",
        "areg_fw_r1",
        "rc_areg_rob",
        "rc_areg_aw",
        "rc_logit",
        "rc_probit",
        "rc_rreg",
        "rc_iv",
        "ts_r1_miss",
        "ts_r2",
        "rc_drop",
    ]));
    run(&case);
}

#[test]
fn wave2f_m2_stcox_schoenfeld_and_heavy_predict_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 30
gen double time = 1 + mod(_n * 7, 15)
gen byte fail = mod(_n, 3) != 0
gen double x1 = mod(_n * 5, 11) * 0.25 - 1.0
gen double x2 = cos(_n * 0.4)
gen byte g = mod(floor((_n - 1) / 2), 3)
gen byte strat = mod(_n, 2)
gen int fw = 1 + mod(_n, 3)
gen double pw = 1.0 + 0.5 * mod(_n, 4)
gen double off = 0.1 * x2
gen double xdup = x1

stset time, failure(fail)

* 1. Breslow stcox, schoenfeld(sb*) scaledsch(scb*) + predict & stphtest parity, labels, types, macros
stcox x1 x2, schoenfeld(sb*) scaledsch(scb*)
stphtest
scalar stph_chi2 = r(chi2)
scalar stph_df = r(df)
scalar stph_p = r(p)
stphtest, detail log
scalar stph_log_chi2 = r(chi2)
stphtest, rank
scalar stph_rk_chi2 = r(chi2)
stphtest, km
scalar stph_km_chi2 = r(chi2)
scalar bres_vlsch_ok = ("`e(vl_sch)'" == "sb1 sb2")
scalar bres_vlssc_ok = ("`e(vl_ssc)'" == "scb1 scb2")
local ty_sb1 : type sb1
local lbl_sb1 : variable label sb1
local lbl_scb1 : variable label scb1
scalar bres_ty_dbl = ("`ty_sb1'" == "double")
scalar bres_lbl_ok = ("`lbl_sb1'" == "Schoenfeld - x1" & "`lbl_scb1'" == "scaled Schoenfeld - x1")
quietly count if !missing(sb1)
scalar bres_n_nonmiss = r(N)
quietly count if !missing(sb1) & _d == 0
scalar bres_n_cens = r(N)
scalar bres_sb1_r1 = sb1[1]
scalar bres_sb2_r1 = sb2[1]
scalar bres_scb1_r1 = scb1[1]
scalar bres_scb2_r1 = scb2[1]

predict double psb*, sch
predict double pscb*, sca
scalar pred_bres_d1 = abs(psb1[1] - sb1[1]) + abs(psb2[1] - sb2[1])
scalar pred_bres_sc_d1 = abs(pscb1[1] - scb1[1]) + abs(pscb2[1] - scb2[1])
predict ps_flt*, sch
local ty_pf : type ps_flt1
scalar pred_def_flt = ("`ty_pf'" == "float")

* predict if qualifier, range target, wrong counts, abbreviations, nooffset
predict double p_if1-p_if2 if _n <= 15, schoenfeld
quietly count if !missing(p_if1)
scalar pred_if_n = r(N)
quietly count if !missing(p_if1) & _n > 15
scalar pred_if_gt15 = r(N)
scalar pred_if_eq = abs(p_if1[1] - sb1[1]) < 1e-12

capture predict p_one, sch
scalar rc_pred_few = _rc
capture predict p_a p_b p_c, sch
scalar rc_pred_many = _rc
capture predict p_bad*, sc
scalar rc_pred_sc2 = _rc
capture predict p_nooff*, schoenfeld nooffset
scalar rc_pred_nooff = _rc

* 2. Efron ties (including tied failure times)
stcox x1 x2, efron schoenfeld(se*) scaledsch(sce*)
scalar efr_se1_r1 = se1[1]
scalar efr_se2_r1 = se2[1]
scalar efr_sce1_r1 = sce1[1]
predict double pse*, schoenfeld
predict double psce*, scaledsch
scalar efr_pred_diff = abs(pse1[1] - se1[1]) + abs(psce1[1] - sce1[1])

* 3. Factor + collinear (omitted/base columns produce exact 0 on failure rows)
stcox x1 xdup i.g, schoenfeld(sf*) scaledsch(scf*)
scalar fac_vlsch_ok = ("`e(vl_sch)'" == "sf1 sf2 sf3 sf4 sf5")
scalar fac_sf1_r1 = sf1[1]
scalar fac_sf2_r1 = sf2[1]
scalar fac_sf3_r1 = sf3[1]
scalar fac_sf4_r1 = sf4[1]
scalar fac_scf2_r1 = scf2[1]
scalar fac_scf4_r1 = scf4[1]

* 4. Robust VCE + strata + offset
stcox x1 x2, vce(robust) strata(strat) offset(off) schoenfeld(sr*) scaledsch(scr*)
scalar rob_sr1_r1 = sr1[1]
scalar rob_scr1_r1 = scr1[1]

* 5. Weights (fweight, pweight, iweight): unweighted s_i and unweighted n_fail scaling
preserve
stset time [fw=fw], failure(fail)
stcox x1 x2, schoenfeld(sfw*) scaledsch(scfw*)
scalar fw_s1 = sfw1[1]
scalar fw_sc1 = scfw1[1]
restore

preserve
stset time [pw=pw], failure(fail)
stcox x1 x2, schoenfeld(spw*) scaledsch(scpw*)
scalar pw_s1 = spw1[1]
scalar pw_sc1 = scpw1[1]
restore

preserve
stset time [iw=pw], failure(fail)
stcox x1 x2, schoenfeld(siw*) scaledsch(sciw*)
scalar iw_s1 = siw1[1]
scalar iw_sc1 = sciw1[1]
restore

* 6. Multi-record delayed entry, cluster VCE, if qualifier, and post-sort predict alignment
preserve
clear
set obs 24
gen int id = ceil(_n / 2)
bysort id: gen double t0 = cond(_n == 1, 0, 5)
bysort id: gen double t1 = cond(_n == 1, 5, 6 + mod(id * 3, 9))
bysort id: gen byte d = cond(_n == 1, 0, mod(id, 3) != 0)
gen double x1 = mod(id * 5, 7) * 0.3 - 1.0
gen double x2 = cos(_n * 0.5)
gen byte s = mod(id, 2)
stset t1, id(id) time0(t0) failure(d)
stcox x1 x2 if id <= 10, strata(s) vce(cluster id) schoenfeld(mc*) scaledsch(msc*)
quietly count if !missing(mc1)
scalar me_n = r(N)
scalar me_mc1_r2 = mc1[2]
scalar me_msc1_r2 = msc1[2]
gen int orig_id = _n
gsort -orig_id
predict double pmc*, schoenfeld
predict double pmsc*, scaledsch
gen double dmc = abs(pmc1 - mc1)
gen double dmsc = abs(pmsc1 - msc1)
quietly summarize dmc
scalar sort_dmc = r(max)
quietly summarize dmsc
scalar sort_dmsc = r(max)
restore

* 7. stcox option error & atomicity + c(changed) hygiene with TS covariates
capture stcox x1 x2, schoenfeld()
scalar rc_stcox_empty = _rc
capture stcox x1 x2, schoenfeld
scalar rc_stcox_noarg = _rc
capture stcox x1 x2, schoenfeld(a*) schoenfeld(b*)
scalar rc_stcox_twice = _rc
capture stcox x1 x2, schoenfeld(r1-r2)
scalar rc_stcox_range = _rc
capture stcox x1 x2, schoenfeld(double z*)
scalar rc_stcox_type = _rc
capture stcox x1 x2, schoenfeld(xc)
scalar rc_stcox_few = _rc
capture stcox x1 x2, schoenfeld(xd xe xf)
scalar rc_stcox_many = _rc
capture stcox x1 x2, schoenfeld(da da)
scalar rc_stcox_dup = _rc
capture stcox x1 x2, schoenfeld(same*) scaledsch(same*)
scalar rc_stcox_same = _rc

regress x1 x2
capture stphtest
scalar rc_stph_after_reg = _rc
gen double col1 = 1
capture stcox x1 x2, schoenfeld(col*)
scalar rc_stcox_exist = _rc
scalar stcox_exist_ecmd_ok = ("`e(cmd)'" == "regress")
capture confirm variable col2
scalar rc_stcox_exist_no_col2 = _rc

preserve
clear
set obs 25
gen double time = 1 + mod(_n * 5, 11)
gen byte fail = mod(_n, 3) != 0
gen double x1 = cos(_n * 0.4)
gen double x2 = sin(_n * 0.3)
stset time, failure(fail)
save qst, replace
use qst, clear
stcox x1 x2
scalar chg_stcox_clean = c(changed)
stcox x1 x2, schoenfeld(ts_s*)
scalar chg_stcox_sch = c(changed)
scalar ts_sch_r1 = ts_s1[1]
restore

* 8. Standalone heavy_predict sanity parity: biprobit (p11/p10/p01/p00/pmarg/pcond) & heckman (ycond/yexpected/mills/psel)
preserve
clear
set obs 80
gen double z1 = sin(_n * 0.31) + 0.4 * cos(_n * 0.17)
gen double z2 = cos(_n * 0.23) - 0.5 * sin(_n * 0.41)
gen double z3 = mod(_n * 7, 13) * 0.3 - 1.5
gen byte y1 = (0.4 * z1 - 0.3 * z2 + 0.6 * sin(_n * 1.3)) > 0
gen byte y2 = (-0.1 * z1 + 0.4 * z2 + 0.35 * z3 + 1.1 * sin(_n * 1.7)) > 0
biprobit (y1 = z1 z2) (y2 = z1 z2)
predict double bp_p11, p11
predict double bp_p10, p10
predict double bp_pm1, pmarg1
predict double bp_pc1, pcond1
scalar bp_p11_r1 = bp_p11[1]
scalar bp_p10_r1 = bp_p10[1]
scalar bp_pm1_r1 = bp_pm1[1]
scalar bp_pc1_r1 = bp_pc1[1]

gen double y_out = 2.0 + 1.1 * z1 + 0.8 * sin(_n * 1.7) + 0.5 * cos(_n * 0.9) if y2 == 1
heckman y_out z1, select(y2 = z1 z2 z3)
predict double hk_yc, ycond
predict double hk_ye, yexpected
predict double hk_ml, mills
predict double hk_ps, psel
scalar hk_yc_r1 = hk_yc[1]
scalar hk_ye_r1 = hk_ye[1]
scalar hk_ml_r1 = hk_ml[1]
scalar hk_ps_r1 = hk_ps[1]

heckman y_out z1, select(y2 = z1 z2 z3) twostep
predict double hk2_yc, ycond
scalar hk2_yc_r1 = hk2_yc[1]
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m2_stcox_schoenfeld_and_heavy_predict", script)
        .require_scalars(scalars(&[
            "stph_chi2",
            "stph_df",
            "stph_p",
            "stph_log_chi2",
            "stph_rk_chi2",
            "stph_km_chi2",
            "rc_stph_after_reg",
            "bres_vlsch_ok",
            "bres_vlssc_ok",
            "bres_ty_dbl",
            "bres_lbl_ok",
            "bres_n_nonmiss",
            "bres_n_cens",
            "bres_sb1_r1",
            "bres_sb2_r1",
            "bres_scb1_r1",
            "bres_scb2_r1",
            "pred_bres_d1",
            "pred_bres_sc_d1",
            "pred_def_flt",
            "pred_if_n",
            "pred_if_gt15",
            "pred_if_eq",
            "rc_pred_few",
            "rc_pred_many",
            "rc_pred_sc2",
            "rc_pred_nooff",
            "efr_se1_r1",
            "efr_se2_r1",
            "efr_sce1_r1",
            "efr_pred_diff",
            "fac_vlsch_ok",
            "fac_sf1_r1",
            "fac_sf2_r1",
            "fac_sf3_r1",
            "fac_sf4_r1",
            "fac_scf2_r1",
            "fac_scf4_r1",
            "rob_sr1_r1",
            "rob_scr1_r1",
            "fw_s1",
            "fw_sc1",
            "pw_s1",
            "pw_sc1",
            "iw_s1",
            "iw_sc1",
            "me_n",
            "me_mc1_r2",
            "me_msc1_r2",
            "sort_dmc",
            "sort_dmsc",
            "rc_stcox_empty",
            "rc_stcox_noarg",
            "rc_stcox_twice",
            "rc_stcox_range",
            "rc_stcox_type",
            "rc_stcox_few",
            "rc_stcox_many",
            "rc_stcox_dup",
            "rc_stcox_same",
            "rc_stcox_exist",
            "stcox_exist_ecmd_ok",
            "rc_stcox_exist_no_col2",
            "chg_stcox_clean",
            "chg_stcox_sch",
            "ts_sch_r1",
            "bp_p11_r1",
            "bp_p10_r1",
            "bp_pm1_r1",
            "bp_pc1_r1",
            "hk_yc_r1",
            "hk_ye_r1",
            "hk_ml_r1",
            "hk_ps_r1",
            "hk2_yc_r1",
        ]));
    run(&case);
}

#[test]
fn wave2f_m3_lroc_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 40
gen int id = _n
gen double x1 = mod(_n * 7, 13) - 6
gen double x2 = (_n - 20) / 10
gen byte y = (0.35 * x1 - 0.5 * x2 + 1.4 * sin(_n)) > 0
gen byte y02 = 2 * y
gen byte y_other = (x1 > 0)
gen int g = mod(_n - 1, 3)
gen double off = 0.15 * x2
gen int fw = 1 + mod(_n, 3)
gen double iw = 1.0 + 0.5 * mod(_n, 4)
gen double fw_nonint = 1.5
gen int fw_zero = cond(_n <= 5, 0, 1)
gen str3 ys = "abc"

* 1. No active estimates / unsupported estimators -> r(301)
capture lroc, nograph
scalar rc_noest = _rc
regress y x1 x2
capture lroc, nograph
scalar rc_after_reg = _rc
capture lroc y, nograph
scalar rc_dep_after_reg = _rc
poisson y x1 x2
capture lroc, nograph
scalar rc_after_pois = _rc

* 2. logit / logistic / probit core + sample rules (e(sample), all, if/in, conflict, if 0)
logit y x1 x2 if id <= 30
lroc, nograph
scalar logit_es_N = r(N)
scalar logit_es_area = r(area)

lroc, all nog
scalar logit_all_N = r(N)
scalar logit_all_area = r(area)

lroc if id > 24, nograph
scalar logit_if_N = r(N)
scalar logit_if_area = r(area)

lroc in 1/20, nograph
scalar logit_in_N = r(N)
scalar logit_in_area = r(area)

capture lroc if id > 24, all nograph
scalar rc_if_all = _rc
capture lroc if 0, nograph
scalar rc_if0 = _rc

* Explicit matching vs mismatching / string / two depvars
lroc y, nograph
scalar logit_samedep_N = r(N)
scalar logit_samedep_area = r(area)
capture lroc y_other, nograph
scalar rc_other_dep = _rc
capture lroc ys, nograph
scalar rc_str_dep = _rc
capture lroc y x1, nograph
scalar rc_two_vars = _rc

* Graph presentation options, real graph output (export/name/saving), P2-3 option alignment
graph drop _all
logit y x1 x2 if id <= 30
lroc
capture graph export lroc_fresh.svg, replace
scalar rc_exp_fresh = _rc

scatter x1 x2, title("UNRELATED SCATTER")
lroc, title("MY ROC")
capture graph export lroc_over.svg, replace
scalar rc_exp_over = _rc

lroc, saving(lroc_saved, replace) name(lroc_nm, replace)
scalar gopt_N = r(N)
scalar gopt_area = r(area)
capture lroc, name(lroc_nm)
scalar rc_dup_name = _rc
capture lroc, saving(lroc_saved)
scalar rc_dup_saving = _rc

* P2-3: Stata-accepted abbreviations & full options
lroc, t("ROC") s("sub") xt("X") yt("Y") xla(0 .5 1) yla(0 .5 1) xli(.5) yli(.5) m(Oh) t1("T1") b1("B1") l1("L1") r1("R1") color(blue) lstyle(solid) mstyle(p1) fcolor(navy) nodraw
scalar gopt_abbr_N = r(N)
scalar gopt_abbr_area = r(area)

* P2-3 & P3: rejected options (`nograph` + graph opt, unknown opt, by(), play(), invalid abbrevs)
capture lroc, badopt123
scalar rc_badopt = _rc
capture lroc, nograph title("X")
scalar rc_nog_graph = _rc
capture lroc, by(g)
scalar rc_lroc_by = _rc
capture lroc, play(nonexistent_play_file_xyz.grec)
scalar rc_lroc_play = _rc
capture lroc, nodr
scalar rc_lroc_nodr = _rc
capture lroc, fxs(5)
scalar rc_lroc_fxs = _rc
capture lroc, plotopts(x)
scalar rc_lroc_plotopts = _rc
capture lroc, c
scalar rc_lroc_c_noarg = _rc
lroc, c(l) nodraw
scalar gopt_cl_area = r(area)
graph drop _all

* logistic & probit & non-0/1 outcome & offset & factor variables
logistic y x1 x2
lroc, nograph
scalar logistic_N = r(N)
scalar logistic_area = r(area)

probit y x1 x2
lroc, nograph
scalar probit_N = r(N)
scalar probit_area = r(area)

logit y02 x1 x2
lroc, nograph
scalar y02_N = r(N)
scalar y02_area = r(area)

logit y x1 x2, offset(off)
lroc, nograph
scalar off_N = r(N)
scalar off_area = r(area)

logit y i.g x1
lroc, nograph
scalar fac_N = r(N)
scalar fac_area = r(area)
matrix B_fac = e(b)

* 3. Weights: explicit fw, inherited fw, inherited iw, explicit iw/aw/pw, inherited pw, override pw with fw
logit y x1 x2
lroc [fw=fw], nograph
scalar exp_fw_N = r(N)
scalar exp_fw_area = r(area)
capture lroc [iw=iw], nograph
scalar rc_exp_iw = _rc
capture lroc [aw=iw], nograph
scalar rc_exp_aw = _rc
capture lroc [pw=iw], nograph
scalar rc_exp_pw = _rc
capture lroc [fw=fw_nonint], nograph
scalar rc_fw_nonint = _rc
lroc [fw=fw_zero], nograph
scalar fw_zero_N = r(N)
scalar fw_zero_area = r(area)

logit y x1 x2 [fw=fw]
lroc, nograph
scalar inh_fw_N = r(N)
scalar inh_fw_area = r(area)

logit y x1 x2 [iw=iw]
lroc, nograph
scalar inh_iw_N = r(N)
scalar inh_iw_area = r(area)

logit y x1 x2 [pw=iw]
capture lroc, nograph
scalar rc_inh_pw = _rc
lroc [fw=fw], nograph
scalar ovr_pw_fw_N = r(N)
scalar ovr_pw_fw_area = r(area)

* 4. beta(matname): plain, no _cons, factor colnames after ereturn clear, if/all, error codes
ereturn clear
lroc y, beta(B_fac) nograph
scalar beta_fac_N = r(N)
scalar beta_fac_area = r(area)

matrix B_plain = (0.4, -0.3, 0.1)
matrix colnames B_plain = x1 x2 _cons
lroc y if id <= 25, beta(B_plain) nograph
scalar beta_if_N = r(N)
scalar beta_if_area = r(area)

matrix B_nc = (0.4)
matrix colnames B_nc = x1
lroc y, beta(B_nc) nograph
scalar beta_nc_N = r(N)
scalar beta_nc_area = r(area)

capture lroc, beta(B_plain) nograph
scalar rc_beta_nodep = _rc
capture lroc y, beta(NO_SUCH_MATRIX) nograph
scalar rc_beta_nomat = _rc
matrix B_2x2 = (0.5, -0.1 \ 0.2, 0.3)
matrix colnames B_2x2 = x1 _cons
capture lroc y, beta(B_2x2) nograph
scalar rc_beta_2x2 = _rc

* 5. Single-class sample (area = 0), near-ties (double precision), missing covariates, TS-operated logit
gen byte y_all1 = 1
lroc y_all1, beta(B_plain) nograph
scalar all1_N = r(N)
scalar all1_area = r(area)

* P2-4: Multi-equation beta() uses first contiguous equation only; missing coef -> r(2000)
matrix B_multi = (0.5, -0.2, 0.1, 0.3, 0.2)
matrix coleq B_multi = y y y z z
matrix colnames B_multi = x1 x2 _cons x1 _cons
lroc y, beta(B_multi) nograph
scalar beta_multi_N = r(N)
scalar beta_multi_area = r(area)

matrix B_miss = (0.5, ., 0.1)
matrix colnames B_miss = x1 x2 _cons
capture lroc y, beta(B_miss) nograph
scalar rc_beta_miss = _rc

* P2-1: svy: logit + lroc (plain PSU, subpop, pweight r(101), explicit fw override)
preserve
gen byte sub = (id <= 30)
svyset id
svy: logit y x1 x2
lroc, nograph
scalar svy_plain_N = r(N)
scalar svy_plain_area = r(area)

svy, subpop(sub): logit y x1 x2
lroc, nograph
scalar svy_sub_N = r(N)
scalar svy_sub_area = r(area)

svyset g [pw=iw]
svy: logit y x1 x2
capture lroc, nograph
scalar rc_svy_pw = _rc
lroc [fw=fw], nograph
scalar svy_pw_fw_N = r(N)
scalar svy_pw_fw_area = r(area)
restore

* P2-6: ivprobit MLE + lroc (rc=0) vs ivprobit twostep + lroc (r(321))
preserve
clear
set obs 120
gen double ix1 = sin(_n * 1.7) + cos(_n * 0.31)
gen double ix2 = mod(_n * 7, 13) - 6
gen double iz1 = cos(_n * 0.9) + 0.5 * ix2
gen double ixend = 0.6 * iz1 + 0.4 * ix1 + 0.5 * sin(_n * 2.3)
gen byte iy = (0.6 * ix1 - 0.15 * ix2 + 0.4 * ixend + 0.8 * sin(_n * 3.1)) > 0
ivprobit iy ix1 (ixend = iz1 ix2)
lroc, nograph
scalar ivp_mle_N = r(N)
scalar ivp_mle_area = r(area)
ivprobit iy ix1 (ixend = iz1 ix2), twostep
capture lroc, nograph
scalar rc_ivp_2s = _rc
restore

* P3: tight fw integer check (fw + 1e-7 -> r(401)), string fw -> r(109), stale e(sample) -> r(2000)
preserve
gen double fw_eps = fw + 1e-7
logit y x1 x2
capture lroc [fw=fw_eps], nograph
scalar rc_fw_eps = _rc
capture lroc [fw=ys], nograph
scalar rc_fw_str = _rc
save qlroc_stale, replace
use qlroc_stale, clear
capture lroc, nograph
scalar rc_stale_esamp = _rc
restore

preserve
clear
set obs 10
gen double xt = 1.0 + (_n - 5) * 1e-12
gen byte yt = mod(_n, 2)
matrix Bt = (1.0, 0.0)
matrix colnames Bt = xt _cons
lroc yt, beta(Bt) nograph
scalar neartie_area = r(area)
restore

preserve
replace x1 = . in 1/5
logit y x1 x2
lroc, nograph
scalar miss_N = r(N)
scalar miss_area = r(area)
restore

preserve
clear
set obs 40
gen int t = _n
tsset t
gen double xt = mod(_n * 7, 11) - 5
gen byte yt = (0.3 * xt[_n - 1] + 2 * sin(_n)) > 0
logit yt L.xt
lroc, nograph
scalar ts_N = r(N)
scalar ts_area = r(area)
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m3_lroc", script).require_scalars(scalars(&[
        "rc_noest",
        "rc_after_reg",
        "rc_dep_after_reg",
        "rc_after_pois",
        "logit_es_N",
        "logit_es_area",
        "logit_all_N",
        "logit_all_area",
        "logit_if_N",
        "logit_if_area",
        "logit_in_N",
        "logit_in_area",
        "rc_if_all",
        "rc_if0",
        "logit_samedep_N",
        "logit_samedep_area",
        "rc_other_dep",
        "rc_str_dep",
        "rc_two_vars",
        "rc_exp_fresh",
        "rc_exp_over",
        "gopt_N",
        "gopt_area",
        "rc_dup_name",
        "rc_dup_saving",
        "gopt_abbr_N",
        "gopt_abbr_area",
        "rc_badopt",
        "rc_nog_graph",
        "rc_lroc_by",
        "rc_lroc_play",
        "rc_lroc_nodr",
        "rc_lroc_fxs",
        "rc_lroc_plotopts",
        "rc_lroc_c_noarg",
        "gopt_cl_area",
        "logistic_N",
        "logistic_area",
        "probit_N",
        "probit_area",
        "y02_N",
        "y02_area",
        "off_N",
        "off_area",
        "fac_N",
        "fac_area",
        "exp_fw_N",
        "exp_fw_area",
        "rc_exp_iw",
        "rc_exp_aw",
        "rc_exp_pw",
        "rc_fw_nonint",
        "fw_zero_N",
        "fw_zero_area",
        "inh_fw_N",
        "inh_fw_area",
        "inh_iw_N",
        "inh_iw_area",
        "rc_inh_pw",
        "ovr_pw_fw_N",
        "ovr_pw_fw_area",
        "beta_fac_N",
        "beta_fac_area",
        "beta_if_N",
        "beta_if_area",
        "beta_nc_N",
        "beta_nc_area",
        "rc_beta_nodep",
        "rc_beta_nomat",
        "rc_beta_2x2",
        "all1_N",
        "all1_area",
        "beta_multi_N",
        "beta_multi_area",
        "rc_beta_miss",
        "svy_plain_N",
        "svy_plain_area",
        "svy_sub_N",
        "svy_sub_area",
        "rc_svy_pw",
        "svy_pw_fw_N",
        "svy_pw_fw_area",
        "ivp_mle_N",
        "ivp_mle_area",
        "rc_ivp_2s",
        "rc_fw_eps",
        "rc_fw_str",
        "rc_stale_esamp",
        "neartie_area",
        "miss_N",
        "miss_area",
        "ts_N",
        "ts_area",
    ]));
    run(&case);

    // Direct SVG/artifact check: lroc must replace prior graphs, write title/AUC into the
    // exported SVG, create `.gph` via `saving()`, and register `name()` in `graph dir`.
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut session = rustata_kernel::StataSession::new(tmp.path().to_path_buf());
    let svg_script = r#"
clear
set obs 40
gen double x1 = mod(_n * 7, 13) - 6
gen double x2 = (_n - 20) / 10
gen byte y = (0.35 * x1 - 0.5 * x2 + 1.4 * sin(_n)) > 0
scatter x1 x2, title("UNRELATED SCATTER")
logit y x1 x2
lroc, title("MY ROC")
graph export roc_over.svg, replace
lroc, saving(rocsaved, replace) name(rocname, replace)
graph dir
"#;
    rustata_kernel::runtime::execute_source(&mut session, "lroc_graph_check.do", svg_script, None)
        .expect("lroc graph check script succeeds");
    let svg = std::fs::read_to_string(tmp.path().join("roc_over.svg")).expect("roc_over.svg");
    assert!(svg.contains("MY ROC"), "exported ROC SVG missing title");
    assert!(
        svg.contains("Area under ROC curve"),
        "exported ROC SVG missing AUC note"
    );
    assert!(
        !svg.contains("UNRELATED SCATTER"),
        "exported ROC SVG leaked stale scatter graph"
    );
    assert!(
        tmp.path().join("rocsaved.gph").exists(),
        "lroc, saving(rocsaved, replace) did not write rocsaved.gph"
    );
    let gdir = session
        .r_returns()
        .get_macro("list")
        .unwrap_or("")
        .to_string();
    assert!(
        gdir.split_whitespace().any(|g| g == "rocname"),
        "graph dir missing rocname: `{gdir}`"
    );
}

#[test]
fn wave2f_m3_linktest_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 60
gen int id = _n
gen double x1 = mod(_n * 7, 13) - 6
gen double x2 = (_n - 30) / 15
gen double y = 1.5 + 0.8 * x1 - 0.5 * x2 + 0.12 * x1 * x1 + sin(_n)
gen byte ybin = (0.3 * x1 - 0.5 * x2 + 0.08 * x1 * x1 + 2 * sin(_n)) > 0
gen int ycnt = max(0, round(exp(0.5 + 0.15 * x1 - 0.2 * x2 + 0.03 * x1 * x1)))
gen int ycnt_od = max(0, round(exp(0.9 + 0.18 * x1 - 0.2 * x2 + 0.04 * x1 * x1 + 0.9 * sin(_n * 2.1))))
gen int yord = 1 + (0.2 * x1 + 2 * sin(_n) > -0.5) + (0.2 * x1 + 2 * sin(_n) > 0.8)
gen double ycens = max(0, y)
gen byte ybin2 = (0.2 * x2 - 0.3 * x1 + cos(_n)) > 0
gen int g = mod(_n - 1, 6) + 1
gen int t = ceil(_n / 6)
gen double aw = 0.5 + mod(_n, 5) * 0.25
gen int fw = 1 + mod(_n, 3)
gen double off = 0.1 * x2
gen double st = 1 + mod(_n * 5, 20)
gen byte d = mod(_n, 3) != 0
save qlt, replace

* 1. No active estimates -> r(301)
capture linktest
scalar rc_noest = _rc

* 2. Basic regress: r(t), r(df), e() & e(sample) preservation, _hat/_hatsq dropped, c(changed) == 0
use qlt, clear
regress y x1 x2
scalar pre_r2 = e(r2)
scalar pre_b1 = _b[x1]
linktest
scalar reg_t = r(t)
scalar reg_df = r(df)
scalar post_ecmd_ok = ("`e(cmd)'" == "regress")
scalar post_r2_diff = abs(e(r2) - pre_r2)
scalar post_b1_diff = abs(_b[x1] - pre_b1)
capture confirm variable _hat
scalar rc_no_hat = _rc
capture confirm variable _hatsq
scalar rc_no_hatsq = _rc
scalar chg_after_lt = c(changed)
capture use qlt
scalar use_after_lt = _rc

* Repeated linktest & set type double precision
use qlt, clear
regress y x1 x2
linktest
scalar lt_rep1 = r(t)
linktest
scalar lt_rep2 = r(t)

set type double
regress y x1 x2
linktest
scalar reg_dbl_t = r(t)
set type float

* 3. Sample rules: default e(sample), explicit if (not intersected with e(sample)), explicit in
regress y x1 x2 if id <= 40
linktest
scalar es_t = r(t)
scalar es_df = r(df)
count if e(sample)
scalar es_pres_n = r(N)

linktest if id > 25
scalar if_t = r(t)
scalar if_df = r(df)
count if e(sample)
scalar es_pres_n2 = r(N)

linktest in 1/25
scalar in_t = r(t)
scalar in_df = r(df)

* 4. Option & weight inheritance: noconstant, aw + vce(robust), pw + vce(cluster), pass-through opts
regress y x1 x2, noconstant
linktest
scalar noc_def_t = r(t)
scalar noc_def_df = r(df)
linktest, noconstant
scalar noc_opt_t = r(t)
scalar noc_opt_df = r(df)

regress y x1 x2 [aw=aw], vce(robust)
linktest
scalar aw_rob_t = r(t)
scalar aw_rob_df = r(df)

regress y x1 x2 [pw=aw], vce(cluster g)
linktest
scalar pw_cl_t = r(t)
scalar pw_cl_df = r(df)

regress y x1 x2
linktest, vce(robust)
scalar opt_vce_t = r(t)
linktest, level(90)
scalar opt_lvl_t = r(t)
capture linktest, nolog
scalar rc_reg_nolog = _rc

* 5. Single-equation estimators: logit (+ offset + nolog), logistic, probit, cloglog, poisson, nbreg,
*    glm, ologit, oprobit, tobit, truncreg, areg, qreg, stcox, and TS-operated regress
logit ybin x1 x2
linktest, nolog
scalar logit_t = r(t)
scalar logit_df_miss = missing(r(df))

logit ybin x1 x2, offset(off)
linktest
scalar logit_off_t = r(t)

logistic ybin x1 x2
linktest
scalar logistic_t = r(t)

probit ybin x1 x2
linktest
scalar probit_t = r(t)

poisson ycnt x1 x2
linktest
scalar pois_t = r(t)

nbreg ycnt_od x1 x2
linktest
scalar nbreg_t = r(t)

glm ycnt x1 x2, family(poisson) link(log)
linktest
scalar glm_t = r(t)

ologit yord x1 x2
linktest
scalar ologit_t = r(t)

oprobit yord x1 x2
linktest
scalar oprobit_t = r(t)

tobit ycens x1 x2, ll(0)
linktest
scalar tobit_t = r(t)
scalar tobit_df = r(df)

truncreg y x1 x2
linktest
scalar trunc_t = r(t)

areg y x1 x2, absorb(g)
capture linktest
scalar rc_areg_noabs = _rc
linktest, absorb(g)
scalar areg_abs_t = r(t)
scalar areg_abs_df = r(df)

qreg y x1 x2
predict float q_xb, xb
gen float q_xbsq = q_xb^2
linktest
scalar qreg_df = r(df)
local q_lt_t = r(t)
qreg y q_xb q_xbsq
scalar qreg_t_match = (abs(`q_lt_t' - _b[q_xbsq] / _se[q_xbsq]) < 1e-6)
drop q_xb q_xbsq

stset st, failure(d)
stcox x1 x2
linktest
scalar stcox_t = r(t)
scalar stcox_df_miss = missing(r(df))

* Mixed-effects (`mixed`, `melogit`) and `clogit` (vs `xtmixed`/`xtmelogit` -> r(131))
gen double y_me = y + 0.5 * g
gen byte ybin_me = (0.3 * x1 - 0.5 * x2 + 0.08 * x1 * x1 + 0.25 * (g - 3.5) + 2 * sin(_n)) > 0
set type double
mixed y_me x1 x2 || g:
linktest
scalar mixed_t = r(t)
scalar mixed_df_miss = missing(r(df))

melogit ybin_me x1 x2 || g:
linktest
scalar melogit_t = r(t)
linktest, vce(robust)
scalar melogit_vcerob_t = r(t)
linktest, family(bernoulli) link(logit)
scalar melogit_fl_t = r(t)

preserve
clear
set obs 80
gen int mg = mod(_n - 1, 8) + 1
gen double mx1 = mod(_n * 7, 13) - 6
gen double mx2 = (_n - 40) / 15
gen byte mybin = (0.3 * mx1 - 0.5 * mx2 + 0.08 * mx1 * mx1 + 0.2 * (mg - 4) + 2 * sin(_n)) > 0
gen double mpw = 1.0 + 0.25 * mod(_n, 5)
melogit mybin mx1 mx2 [pw=mpw] || mg:
linktest
scalar melogit_pw_t = r(t)
restore

preserve
clear
set obs 80
gen int cid = _n
gen int cg = mod(_n - 1, 16) + 1
gen double cx1 = mod(_n * 7, 13) - 6
gen double cx2 = (_n - 40) / 15
bysort cg (cid): gen int cr = _n
gen byte cy = (cr == 1 + mod(cg, 5))
clogit cy cx1 cx2, group(cg)
capture linktest
scalar rc_clogit_nogrp = _rc
linktest, group(cg)
scalar clogit_t = r(t)
restore
set type float

xtmixed y_me x1 x2 || g:
capture linktest
scalar rc_xtmixed = _rc
xtmelogit ybin_me x1 x2 || g:
capture linktest
scalar rc_xtmelogit = _rc

* TS-operated regress
preserve
clear
set obs 40
gen int t = _n
tsset t
gen double xt = mod(_n * 7, 11) - 5
gen double yt = 1 + 0.5 * L.xt + 0.1 * L.xt * L.xt + sin(_n)
regress yt L.xt
linktest
scalar ts_reg_t = r(t)
scalar ts_reg_df = r(df)
restore

* P2-2: svy: prefix (`svy: regress`, `svy, subpop(): regress`, `svy: logit`)
preserve
gen byte sub = (id <= 45)
svyset g [pw=aw]
svy: regress y x1 x2
linktest
scalar svy_reg_t = r(t)
scalar svy_reg_df = r(df)

svy, subpop(sub): regress y x1 x2
linktest
scalar svy_sub_t = r(t)
scalar svy_sub_df = r(df)

svy: logit ybin x1 x2
linktest
scalar svy_logit_t = r(t)
scalar svy_logit_df = r(df)
restore

* P2-5: reghdfe & ppmlhdfe (bare and with absorb()), heckman -> r(198), fracreg -> r(131), if 0 -> r(2001)
reghdfe y x1 x2, absorb(g)
linktest
scalar reghdfe_noabs_t = r(t)
scalar reghdfe_noabs_df = r(df)
linktest, absorb(g)
scalar reghdfe_abs_t = r(t)
scalar reghdfe_abs_df = r(df)

set type double
ppmlhdfe ycnt x1 x2, absorb(g)
linktest
scalar ppml_noabs_t = r(t)
linktest, absorb(g)
scalar ppml_abs_t = r(t)
set type float

gen double y_sel = y if ybin == 1
heckman y_sel x1, select(ybin = x1 x2)
capture linktest
scalar rc_heckman = _rc

gen double yfrac = min(max((y + 10) / 30, 0.01), 0.99)
fracreg logit yfrac x1 x2
capture linktest
scalar rc_fracreg = _rc

regress y x1 x2
capture linktest if 0
scalar rc_if0 = _rc

* 6. Collinear constant outcome -> r(t) missing, r(df) finite
gen double yconst = 5
regress yconst x1 x2
linktest
scalar const_t_miss = missing(r(t))
scalar const_df = r(df)

* 7. Errors & atomicity: varlist, weights, bad option, pre-existing _hat / _hatsq, disallowed cmds
regress y x1 x2
capture linktest x1
scalar rc_varlist = _rc
capture linktest [aw=aw]
scalar rc_wt = _rc
capture linktest, badopt123
scalar rc_badopt = _rc
scalar err_ecmd_ok = ("`e(cmd)'" == "regress")

preserve
gen double _hat = 1
capture linktest
scalar rc_pre_hat = _rc
restore

preserve
gen double _hatsq = 1
capture linktest
scalar rc_pre_hatsq = _rc
restore

mlogit yord x1 x2
capture linktest
scalar rc_mlogit = _rc
sureg (y x1) (ycens x2)
capture linktest
scalar rc_sureg = _rc
biprobit ybin ybin2 x1 x2
capture linktest
scalar rc_biprobit = _rc
ivregress 2sls y (x1 = x2 off)
capture linktest
scalar rc_ivreg = _rc
rreg y x1 x2
capture linktest
scalar rc_rreg = _rc
xtset g t
xtreg y x1 x2, fe
capture linktest
scalar rc_xtreg = _rc
factor x1 x2 y
capture linktest
scalar rc_factor = _rc
pca x1 x2 y
capture linktest
scalar rc_pca = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m3_linktest", script)
        .require_addons(["reghdfe", "ftools", "ppmlhdfe"])
        .require_scalars(scalars(&[
            "rc_noest",
            "reg_t",
            "reg_df",
            "post_ecmd_ok",
            "post_r2_diff",
            "post_b1_diff",
            "rc_no_hat",
            "rc_no_hatsq",
            "chg_after_lt",
            "use_after_lt",
            "lt_rep1",
            "lt_rep2",
            "reg_dbl_t",
            "es_t",
            "es_df",
            "es_pres_n",
            "if_t",
            "if_df",
            "es_pres_n2",
            "in_t",
            "in_df",
            "noc_def_t",
            "noc_def_df",
            "noc_opt_t",
            "noc_opt_df",
            "aw_rob_t",
            "aw_rob_df",
            "pw_cl_t",
            "pw_cl_df",
            "opt_vce_t",
            "opt_lvl_t",
            "rc_reg_nolog",
            "logit_t",
            "logit_df_miss",
            "logit_off_t",
            "logistic_t",
            "probit_t",
            "pois_t",
            "nbreg_t",
            "glm_t",
            "ologit_t",
            "oprobit_t",
            "tobit_t",
            "tobit_df",
            "trunc_t",
            "rc_areg_noabs",
            "areg_abs_t",
            "areg_abs_df",
            "qreg_t_match",
            "qreg_df",
            "stcox_t",
            "stcox_df_miss",
            "mixed_t",
            "mixed_df_miss",
            "melogit_t",
            "melogit_vcerob_t",
            "melogit_fl_t",
            "melogit_pw_t",
            "rc_clogit_nogrp",
            "clogit_t",
            "rc_xtmixed",
            "rc_xtmelogit",
            "ts_reg_t",
            "ts_reg_df",
            "svy_reg_t",
            "svy_reg_df",
            "svy_sub_t",
            "svy_sub_df",
            "svy_logit_t",
            "svy_logit_df",
            "reghdfe_noabs_t",
            "reghdfe_noabs_df",
            "reghdfe_abs_t",
            "reghdfe_abs_df",
            "ppml_noabs_t",
            "ppml_abs_t",
            "rc_heckman",
            "rc_fracreg",
            "rc_if0",
            "const_t_miss",
            "const_df",
            "rc_varlist",
            "rc_wt",
            "rc_badopt",
            "err_ecmd_ok",
            "rc_pre_hat",
            "rc_pre_hatsq",
            "rc_mlogit",
            "rc_sureg",
            "rc_biprobit",
            "rc_ivreg",
            "rc_rreg",
            "rc_xtreg",
            "rc_factor",
            "rc_pca",
        ]));
    run(&case);
}

#[test]
fn wave2f_m3_estat_common_and_stcox_p2_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 80
gen double f1 = sin(_n * 0.23) + 0.3 * cos(_n * 0.11)
gen double f2 = cos(_n * 0.19) + 0.4 * f1
gen double v1 = 0.85 * f1 + 0.15 * sin(_n * 1.1)
gen double v2 = 0.78 * f1 + 0.20 * cos(_n * 1.3)
gen double v3 = 0.72 * f1 + 0.25 * sin(_n * 1.7)
gen double v4 = 0.82 * f2 + 0.18 * cos(_n * 1.9)
gen double v5 = 0.76 * f2 + 0.22 * sin(_n * 2.3)
gen double v6 = 0.70 * f2 + 0.28 * cos(_n * 2.9)

* 1. estat common: invalid after regress / pca, invalid abbrev / args / options
regress v1 v2 v3
capture estat common
scalar rc_com_reg = _rc
capture estat common extra
scalar rc_com_reg_extra = _rc
pca v1-v6
capture estat common
scalar rc_com_pca = _rc

factor v1-v6, factors(2)
capture estat co
scalar rc_com_co = _rc
capture estat COMMON
scalar rc_com_upper = _rc
capture estat common extra
scalar rc_com_arg = _rc
capture estat common, badopt
scalar rc_com_badopt = _rc
capture estat common, norotated
scalar rc_com_norot_unrot = _rc
capture estat common, format(abc)
scalar rc_com_fmt_abc = _rc
capture estat common, format(%9.2z)
scalar rc_com_fmt_z = _rc
estat common, format()
scalar com_fmt_empty_ok = (rowsof(r(Phi)) == 2)

* Unrotated estat common & min abbrev & format()
estat com
matrix Phi_unrot = r(Phi)
scalar unrot_rows = rowsof(Phi_unrot)
scalar unrot_p11 = Phi_unrot[1, 1]
scalar unrot_p12 = Phi_unrot[1, 2]

estat common, format(%6.3f)
matrix Phi_fmt = r(Phi)
scalar fmt_p11 = Phi_fmt[1, 1]

* Orthogonal rotation (varimax): estat common & norotated both return I_2
rotate, varimax
estat common
matrix Phi_var = r(Phi)
scalar var_p12 = Phi_var[1, 2]
estat common, norotated
matrix Phi_var_nr = r(Phi)
scalar var_nr_p12 = Phi_var_nr[1, 2]

* Oblique rotation (promax): estat common returns e(r_Phi), rotated accepted, norotated returns I_2
rotate, promax
estat common, rotated
matrix Phi_pro = r(Phi)
matrix eRPhi = e(r_Phi)
scalar pro_p12 = Phi_pro[1, 2]
scalar pro_diff_erphi = abs(Phi_pro[1, 2] - eRPhi[1, 2])
estat common, rot
scalar pro_rot_abbr_ok = (abs(el(r(Phi), 1, 2) - pro_p12) < 1e-12)
capture estat common, norotated norotated
scalar rc_com_dup_norot = _rc
estat common, norotated
matrix Phi_pro_nr = r(Phi)
scalar pro_nr_p12 = Phi_pro_nr[1, 2]

* rotate, clear resets to unrotated
rotate, clear
estat common
matrix Phi_clr = r(Phi)
scalar clr_p12 = Phi_clr[1, 2]
capture estat common, norotated
scalar rc_clr_norot = _rc

* factor with 0 retained factors (orthogonal columns -> e(f) == 0) -> rc = 0, empty r()
preserve
clear
set obs 8
gen double o1 = cond(mod(_n - 1, 2) == 0, 1, -1)
gen double o2 = cond(mod(floor((_n - 1) / 2), 2) == 0, 1, -1)
gen double o3 = cond(mod(floor((_n - 1) / 4), 2) == 0, 1, -1)
factor o1 o2 o3
estat common
local rmat_f0 : r(matrices)
scalar f0_no_mat = ("`rmat_f0'" == "")
estat common, norotated
local rmat_f0_nr : r(matrices)
scalar f0_nr_ok = ("`rmat_f0_nr'" == "")
restore

* 2. M2 Fable P2-1: predict, schoenfeld|scaledsch variable labels vs stcox option labels
clear
set obs 40
gen double time = 1 + mod(_n * 7, 17)
gen byte fail = mod(_n, 3) != 0
gen double x1 = (mod(_n * 5, 11) - 5) / 3
gen double xdup = x1
gen int g = mod(_n, 2)
stset time, failure(fail)
stcox i.g x1 xdup, schoenfeld(os*) scaledsch(osc*)
predict double ps*, schoenfeld
predict double psc*, scaledsch

local l_os1 : variable label os1
local l_os2 : variable label os2
local l_os3 : variable label os3
local l_os4 : variable label os4
local l_osc2 : variable label osc2
local l_ps1 : variable label ps1
local l_ps2 : variable label ps2
local l_ps3 : variable label ps3
local l_ps4 : variable label ps4
local l_psc1 : variable label psc1
local l_psc2 : variable label psc2
local l_psc3 : variable label psc3
local l_psc4 : variable label psc4

scalar lbl_opt_sch_ok = ("`l_os1'" == "Schoenfeld - 0b.g" & "`l_os2'" == "Schoenfeld - 1.g" & "`l_os3'" == "Schoenfeld - x1" & "`l_os4'" == "Schoenfeld - o.xdup")
scalar lbl_opt_ssc_ok = ("`l_osc2'" == "scaled Schoenfeld - 1.g")
scalar lbl_prd_sch_ok = ("`l_ps1'" == "Schoenfeld residual, 0b.g" & "`l_ps2'" == "Schoenfeld residual, 1.g" & "`l_ps3'" == "Schoenfeld residual, x1" & "`l_ps4'" == "Schoenfeld residual, o.xdup")
scalar lbl_prd_ssc_ok = ("`l_psc1'" == "Scaled Schoenfeld residual, 0b.g" & "`l_psc2'" == "Scaled Schoenfeld residual, 1.g" & "`l_psc3'" == "Scaled Schoenfeld residual, x1" & "`l_psc4'" == "Scaled Schoenfeld residual, o.xdup")

* 3. M2 Fable P2-2: multi-record pweight stcox predict, scaledsch uses unclustered robust V
*    under default VCE, while option path and explicit vce(robust)/vce(cluster) use e(V)
clear
set obs 45
gen int id = cond(_n <= 20, ceil(_n / 2), 10 + ceil((_n - 20) / 3))
bysort id: gen int rec = _n
gen double dur = 2 + mod(id * 3 + rec, 4)
bysort id (rec): gen double t1 = sum(dur)
bysort id (rec): gen double t0 = cond(rec == 1, 0, t1[_n - 1])
gen byte d = (rec >= 2 & mod(id + rec, 3) == 0) | (rec == 1 & mod(id, 7) == 0)
gen double x1 = (id - 9) / 5 + 0.35 * rec
gen double x2 = mod(id * 7 + rec, 11) - 5
gen double pw = 1.0 + 0.25 * mod(id, 4)

* Default VCE with pweight + id(): opt uses id-clustered e(V), predict uses unclustered robust V
stset t1 [pw=pw], id(id) time0(t0) failure(d) exit(time .)
stcox x1 x2, scaledsch(def_opt*)
predict double def_prd*, scaledsch
summarize def_opt1
scalar pw_def_opt1_mean = r(mean)
scalar pw_def_opt1_sd = r(sd)
summarize def_opt2
scalar pw_def_opt2_mean = r(mean)
summarize def_prd1
scalar pw_def_prd1_mean = r(mean)
scalar pw_def_prd1_sd = r(sd)
summarize def_prd2
scalar pw_def_prd2_mean = r(mean)
scalar pw_def_prd2_sd = r(sd)
scalar pw_def_diff_nonzero = (abs(pw_def_opt1_sd - pw_def_prd1_sd) > 1e-4)

* Explicit vce(robust): opt and predict both use e(V)
stcox x1 x2, vce(robust) scaledsch(rob_opt*)
predict double rob_prd*, scaledsch
gen double d_rob1 = abs(rob_opt1 - rob_prd1)
gen double d_rob2 = abs(rob_opt2 - rob_prd2)
summarize d_rob1
scalar pw_rob_maxdiff1 = r(max)
summarize d_rob2
scalar pw_rob_maxdiff2 = r(max)

* Explicit vce(cluster id): opt and predict both use e(V)
stcox x1 x2, vce(cluster id) scaledsch(cl_opt*)
predict double cl_prd*, scaledsch
gen double d_cl1 = abs(cl_opt1 - cl_prd1)
gen double d_cl2 = abs(cl_opt2 - cl_prd2)
summarize d_cl1
scalar pw_cl_maxdiff1 = r(max)
summarize d_cl2
scalar pw_cl_maxdiff2 = r(max)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m3_estat_common_and_stcox_p2", script)
        .require_scalars(scalars(&[
            "rc_com_reg",
            "rc_com_reg_extra",
            "rc_com_pca",
            "rc_com_co",
            "rc_com_upper",
            "rc_com_arg",
            "rc_com_badopt",
            "rc_com_norot_unrot",
            "rc_com_fmt_abc",
            "rc_com_fmt_z",
            "com_fmt_empty_ok",
            "unrot_rows",
            "unrot_p11",
            "unrot_p12",
            "fmt_p11",
            "var_p12",
            "var_nr_p12",
            "pro_p12",
            "pro_diff_erphi",
            "pro_rot_abbr_ok",
            "rc_com_dup_norot",
            "pro_nr_p12",
            "clr_p12",
            "rc_clr_norot",
            "f0_no_mat",
            "f0_nr_ok",
            "lbl_opt_sch_ok",
            "lbl_opt_ssc_ok",
            "lbl_prd_sch_ok",
            "lbl_prd_ssc_ok",
            "pw_def_opt1_mean",
            "pw_def_opt1_sd",
            "pw_def_opt2_mean",
            "pw_def_prd1_mean",
            "pw_def_prd1_sd",
            "pw_def_prd2_mean",
            "pw_def_prd2_sd",
            "pw_def_diff_nonzero",
            "pw_rob_maxdiff1",
            "pw_rob_maxdiff2",
            "pw_cl_maxdiff1",
            "pw_cl_maxdiff2",
        ]))
        .require_matrices(matrices(&["Phi_unrot", "Phi_pro", "Phi_pro_nr"]));
    run(&case);
}

#[test]
fn wave2f_m4_estat_icc_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 120
gen int g1 = ceil(_n / 30)
gen int g2 = ceil(_n / 10)
gen int g3 = ceil(_n / 5)
gen int t = mod(_n - 1, 10) + 1
gen double x1 = sin(_n * 0.5)
gen double x2 = cos(_n * 0.37)
gen double y = 1.5 + 0.7 * g1 + 0.9 * sin(g2 * 1.1) + 0.6 * cos(g3 * 1.7) + 0.5 * x1 + 0.35 * sin(_n * 2.3)
gen double y_rs = 1 + 0.5 * g1 + 0.8 * g2 + (0.3 + 0.2 * g2) * x1 + 0.4 * sin(_n * 2.3)
gen double y_zero = 2 * x1 + mod(_n, 3) - 1
gen byte yb = (0.8 * sin(g1 * 2) + 0.9 * cos(g2 * 1.3) + 0.6 * x1 + 0.7 * sin(_n * 3.7)) > 0
gen byte yo = 1 + (0.8 * cos(g2 * 1.3) + 0.6 * x1 + 0.7 * sin(_n * 3.7) > -0.3) + (0.8 * cos(g2 * 1.3) + 0.6 * x1 + 0.7 * sin(_n * 3.7) > 0.5)
gen int ycnt = round(exp(0.4 + 0.4 * cos(g2 * 1.1) + 0.3 * x1))

* 1. Error contracts: no estimates, unsupported commands, options, positional args, case sensitivity
capture estat icc
scalar rc_noest = _rc

quietly regress y x1
capture estat icc
scalar rc_reg = _rc
capture estat icc x1
scalar rc_reg_arg = _rc

quietly mixed y x1
capture estat icc
scalar rc_mixed_nore = _rc

quietly mixed y x1 || g2:, residuals(ar 1, t(t))
capture estat icc
scalar rc_mixed_ar = _rc

quietly mixed y x1 || g1: || g2: x1, noconstant
capture estat icc
scalar rc_mixed_nocons = _rc

quietly mepoisson ycnt x1 || g2:, intpoints(5)
capture estat icc
scalar rc_mepois = _rc
capture estat icc x1
scalar rc_mepois_arg = _rc
capture estat icc, badopt
scalar rc_mepois_badopt = _rc

quietly melogit yb x1 || g2: x1, noconstant intpoints(5)
capture estat icc
scalar rc_mel_nocons = _rc

* 2. mixed 2-level ML, REML, robust, level(90) / l(90), set level, level(), xtmixed alias, errors
quietly mixed y x1 || g2:
estat icc
scalar m2_icc2 = r(icc2)
scalar m2_se2 = r(se2)
scalar m2_lvl = r(level)
matrix M2_ci2 = r(ci2)
scalar m2_lbl_ok = ("`r(label2)'" == "g2")
scalar m2_exp_ok = ("`r(iccexp2)'" == "(0 + exp([lns1_1_1]_b[_cons])^2)/(0 + exp([lns1_1_1]_b[_cons])^2 + exp([lnsig_e]_b[_cons])^2)")
scalar m2_exact_ok = (abs(r(icc2) - (exp([lns1_1_1]_b[_cons])^2)/(exp([lns1_1_1]_b[_cons])^2 + exp([lnsig_e]_b[_cons])^2)) < 1e-12)

estat icc, l(90)
scalar m2_l90_lvl = r(level)
matrix M2_ci2_90 = r(ci2)

estat icc,level(90)
scalar m2_nospace_lvl = r(level)

* P2-4: estat icc honors `set level` and empty `level()`
set level 90
estat icc
scalar m2_setlvl_lvl = r(level)
matrix M2_ci2_set90 = r(ci2)
estat icc, level()
scalar m2_emptylvl_lvl = r(level)
set level 95

capture estat icc, level(90) level(95)
scalar rc_duplvl = _rc
capture estat icc x1
scalar rc_arg = _rc
capture estat ICC
scalar rc_upper = _rc
capture estat icc, badopt
scalar rc_badopt = _rc
capture estat icc, level(5)
scalar rc_badlvl = _rc
capture estat icc, post
scalar rc_post = _rc

quietly mixed y x1 || g2:, reml
estat icc
scalar m2_reml_icc2 = r(icc2)
scalar m2_reml_se2 = r(se2)

quietly mixed y x1 || g2:, vce(robust)
estat icc
scalar m2_rob_icc2 = r(icc2)
scalar m2_rob_se2 = r(se2)

quietly xtmixed y x1 || g2:
estat icc
scalar xtm_icc2 = r(icc2)
scalar xtm_se2 = r(se2)

* 3. mixed 3-level and 4-level nested models (cumulative ICCs, labels, CIs)
quietly mixed y x1 || g1: || g2:
estat icc
scalar m3_icc2 = r(icc2)
scalar m3_se2 = r(se2)
scalar m3_icc3 = r(icc3)
scalar m3_se3 = r(se3)
matrix M3_ci2 = r(ci2)
matrix M3_ci3 = r(ci3)
scalar m3_lbl_ok = ("`r(label2)'" == "g2|g1" & "`r(label3)'" == "g1")

quietly mixed y x1 || g1: || g2: || g3:
estat icc
scalar m4_icc2 = r(icc2)
scalar m4_se2 = r(se2)
scalar m4_icc3 = r(icc3)
scalar m4_se3 = r(se3)
scalar m4_icc4 = r(icc4)
scalar m4_se4 = r(se4)
scalar m4_lbl_ok = ("`r(label2)'" == "g3|g2|g1" & "`r(label3)'" == "g2|g1" & "`r(label4)'" == "g1")

* 4. mixed with random slopes (independent, unstructured, identity) & boundary zero variance
quietly mixed y_rs x1 || g2: x1
estat icc
scalar rs_icc2 = r(icc2)
scalar rs_se2 = r(se2)
matrix RS_ci2 = r(ci2)
scalar rs_exp_ok = ("`r(iccexp2)'" == "(0 + exp([lns1_1_2]_b[_cons])^2)/(0 + exp([lns1_1_2]_b[_cons])^2 + exp([lnsig_e]_b[_cons])^2)")

quietly mixed y_rs x1 || g2: x1, cov(unstructured)
estat icc
scalar rsu_icc2 = r(icc2)
scalar rsu_se2 = r(se2)

quietly mixed y_rs x1 || g2: x1, cov(identity)
estat icc
scalar rsid_icc2 = r(icc2)
scalar rsid_se2 = r(se2)
scalar rsid_exp_ok = ("`r(iccexp2)'" == "(0 + exp([lns1_1_1]_b[_cons])^2)/(0 + exp([lns1_1_1]_b[_cons])^2 + exp([lnsig_e]_b[_cons])^2)")

quietly mixed y_zero x1 || g2:
estat icc
scalar z_icc2 = r(icc2)
scalar z_se2 = r(se2)
matrix Z_ci2 = r(ci2)
scalar z_ll = Z_ci2[1,1]
scalar z_ul = Z_ci2[1,2]

* 5. melogit (2-level & 3-level), xtmelogit, meologit, meoprobit
quietly melogit yb x1 || g2:, intpoints(7)
estat icc
scalar mel2_icc2 = r(icc2)
scalar mel2_se2 = r(se2)
matrix MEL2_ci2 = r(ci2)
scalar mel2_exp_ok = ("`r(iccexp2)'" == "(0 + _b[/var(_cons[g2])])/(0 + _b[/var(_cons[g2])] + (_pi^2)/3)")

quietly melogit yb x1 || g1: || g2:, intpoints(5)
estat icc
scalar mel3_icc2 = r(icc2)
scalar mel3_se2 = r(se2)
scalar mel3_icc3 = r(icc3)
scalar mel3_se3 = r(se3)
scalar mel3_lbl_ok = ("`r(label2)'" == "g2|g1" & "`r(label3)'" == "g1")
scalar mel3_exp2_ok = ("`r(iccexp2)'" == "(0 + _b[/var(_cons[g1])] + _b[/var(_cons[g1>g2])])/(0 + _b[/var(_cons[g1])] + _b[/var(_cons[g1>g2])] + (_pi^2)/3)")
scalar mel3_exact_ok = (abs(r(icc2) - (_b[/var(_cons[g1])] + _b[/var(_cons[g1>g2])])/(_b[/var(_cons[g1])] + _b[/var(_cons[g1>g2])] + (_pi^2)/3)) < 1e-12)

quietly xtmelogit yb x1 || g2:, intpoints(7)
estat icc
scalar xtmel_icc2 = r(icc2)
scalar xtmel_se2 = r(se2)
scalar xtmel_exp_ok = ("`r(iccexp2)'" == "(0 + exp([lns1_1_1]_b[_cons])^2)/(0 + exp([lns1_1_1]_b[_cons])^2 + (_pi^2)/3)")

quietly meologit yo x1 || g2:, intpoints(7)
estat icc
scalar meol_icc2 = r(icc2)
scalar meol_se2 = r(se2)

quietly meoprobit yo x1 || g2:, intpoints(7)
estat icc
scalar meop_icc2 = r(icc2)
scalar meop_se2 = r(se2)
scalar meop_exp_ok = ("`r(iccexp2)'" == "(0 + _b[/var(_cons[g2])])/(0 + _b[/var(_cons[g2])] + 1)")

* 6. P2-3: metobit (2-level, 3-level, noconstant -> r(321))
gen double yc = max(y - 2.0, 0)
quietly metobit yc x1 || g2:, ll(0) intpoints(5)
estat icc
scalar mt2_icc2 = r(icc2)
scalar mt2_se2 = r(se2)
matrix MT2_ci2 = r(ci2)
scalar mt2_exp_ok = ("`r(iccexp2)'" == "(0 + _b[/var(_cons[g2])])/(0 + _b[/var(_cons[g2])] + _b[/var(e.yc)])")
scalar mt2_exact_ok = (abs(r(icc2) - _b[/var(_cons[g2])]/(_b[/var(_cons[g2])] + _b[/var(e.yc)])) < 1e-12)

quietly metobit yc x1 || g1: || g2:, ll(0) intpoints(3)
estat icc
scalar mt3_icc2 = r(icc2)
scalar mt3_se2 = r(se2)
scalar mt3_icc3 = r(icc3)
scalar mt3_se3 = r(se3)
scalar mt3_lbl_ok = ("`r(label2)'" == "g2|g1" & "`r(label3)'" == "g1")

quietly metobit yc x1 || g2: x1, noconstant ll(0) intpoints(5)
capture estat icc
scalar rc_mt_nocons = _rc

* 7. P1-1: estimates save / estimates use on multi-level random-slope mixed & xtmelogit + noconstant
quietly mixed y_rs x1 x2 || g1: x2 || g2: x1
estat icc
scalar use_mem_icc2 = r(icc2)
scalar use_mem_icc3 = r(icc3)
estimates save "m4_icc_mixed_rs", replace
quietly regress y x1
estimates use "m4_icc_mixed_rs"
estat icc
scalar use_m_icc2 = r(icc2)
scalar use_m_se2 = r(se2)
scalar use_m_icc3 = r(icc3)
scalar use_m_se3 = r(se3)
matrix USE_M_ci2 = r(ci2)
scalar use_m_same = (abs(r(icc2) - use_mem_icc2) < 1e-12 & abs(r(icc3) - use_mem_icc3) < 1e-12)
scalar use_m_exp3_ok = ("`r(iccexp3)'" == "(0 + exp([lns1_1_2]_b[_cons])^2)/(0 + exp([lns1_1_2]_b[_cons])^2 + exp([lns2_1_2]_b[_cons])^2 + exp([lnsig_e]_b[_cons])^2)")

quietly mixed y_rs x1 x2 || g1: x2, noconstant || g2: x1
estimates save "m4_icc_mixed_nc", replace
quietly regress y x1
estimates use "m4_icc_mixed_nc"
capture estat icc
scalar rc_use_m_nocons = _rc

quietly xtmelogit yb x1 || g1: x1 || g2:, intpoints(3)
estat icc
scalar use_xt_mem_icc2 = r(icc2)
scalar use_xt_mem_icc3 = r(icc3)
estimates save "m4_icc_xtmel_rs", replace
quietly regress y x1
estimates use "m4_icc_xtmel_rs"
estat icc
scalar use_xt_icc2 = r(icc2)
scalar use_xt_icc3 = r(icc3)
scalar use_xt_same = (abs(r(icc2) - use_xt_mem_icc2) < 1e-12 & abs(r(icc3) - use_xt_mem_icc3) < 1e-12)
scalar use_xt_exp3_ok = ("`r(iccexp3)'" == "(0 + exp([lns1_1_2]_b[_cons])^2)/(0 + exp([lns1_1_2]_b[_cons])^2 + exp([lns2_1_1]_b[_cons])^2 + (_pi^2)/3)")

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m4_estat_icc", script)
        .tolerances(2e-4, 2e-3)
        .require_scalars(scalars(&[
            "rc_noest",
            "rc_reg",
            "rc_reg_arg",
            "rc_mixed_nore",
            "rc_mixed_ar",
            "rc_mixed_nocons",
            "rc_mepois",
            "rc_mepois_arg",
            "rc_mepois_badopt",
            "rc_mel_nocons",
            "m2_icc2",
            "m2_se2",
            "m2_lvl",
            "m2_lbl_ok",
            "m2_exp_ok",
            "m2_exact_ok",
            "m2_l90_lvl",
            "m2_nospace_lvl",
            "m2_setlvl_lvl",
            "m2_emptylvl_lvl",
            "rc_duplvl",
            "rc_arg",
            "rc_upper",
            "rc_badopt",
            "rc_badlvl",
            "rc_post",
            "m2_reml_icc2",
            "m2_reml_se2",
            "m2_rob_icc2",
            "m2_rob_se2",
            "xtm_icc2",
            "xtm_se2",
            "m3_icc2",
            "m3_se2",
            "m3_icc3",
            "m3_se3",
            "m3_lbl_ok",
            "m4_icc2",
            "m4_se2",
            "m4_icc3",
            "m4_se3",
            "m4_icc4",
            "m4_se4",
            "m4_lbl_ok",
            "rs_icc2",
            "rs_se2",
            "rs_exp_ok",
            "rsu_icc2",
            "rsu_se2",
            "rsid_icc2",
            "rsid_se2",
            "rsid_exp_ok",
            "z_icc2",
            "z_se2",
            "z_ll",
            "z_ul",
            "mel2_icc2",
            "mel2_se2",
            "mel2_exp_ok",
            "mel3_icc2",
            "mel3_se2",
            "mel3_icc3",
            "mel3_se3",
            "mel3_lbl_ok",
            "mel3_exp2_ok",
            "mel3_exact_ok",
            "xtmel_icc2",
            "xtmel_se2",
            "xtmel_exp_ok",
            "meol_icc2",
            "meol_se2",
            "meop_icc2",
            "meop_se2",
            "meop_exp_ok",
            "mt2_icc2",
            "mt2_se2",
            "mt2_exp_ok",
            "mt2_exact_ok",
            "mt3_icc2",
            "mt3_se2",
            "mt3_icc3",
            "mt3_se3",
            "mt3_lbl_ok",
            "rc_mt_nocons",
            "use_m_icc2",
            "use_m_se2",
            "use_m_icc3",
            "use_m_se3",
            "use_m_same",
            "use_m_exp3_ok",
            "rc_use_m_nocons",
            "use_xt_icc2",
            "use_xt_icc3",
            "use_xt_same",
            "use_xt_exp3_ok",
        ]))
        .require_matrices(matrices(&[
            "M2_ci2",
            "M2_ci2_90",
            "M2_ci2_set90",
            "M3_ci2",
            "M3_ci3",
            "RS_ci2",
            "MEL2_ci2",
            "MT2_ci2",
            "USE_M_ci2",
        ]));
    run(&case);
}

#[test]
fn wave2f_m4_stcox_tvc_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 80
gen int id = _n
gen double x1 = mod(_n, 5) + 1
gen double x2 = sin(_n * 0.7)
gen double xdup = x1
gen double xmiss = cond(_n <= 5, ., x2)
gen byte g = mod(_n, 4)
gen byte s = mod(floor((_n - 1) / 4), 2)
gen double off = 0.2 * mod(_n, 4)
gen int fw = 1 + mod(_n, 3)
gen double pw = 0.5 + mod(_n, 4) * 0.5
gen double t = 2 + mod(_n * 7, 25) + 0.5
gen byte d = mod(_n, 3) != 0
stset t, failure(d)

* 1. Error contracts & empty option behavior
capture stcox, tvc(x1)
scalar rc_nomain_none = _rc
capture stcox x1, texp(_t)
scalar rc_texp_notvc = _rc
capture stcox x1, tvc(x1) texp(_t * x2)
scalar rc_texp_badvar = _rc
capture stcox x1, tvc(x1) texp(nosuchvar)
scalar rc_texp_nosuch = _rc
capture stcox x1, tvc(x1) texp(ln(_t - 100))
scalar rc_texp_miss = _rc
capture stcox x1 x2 if t > 5 | d == 0, tvc(x1) texp(ln(_t - 5))
scalar rc_texp_cens_miss = _rc
capture stcox x1 x2, tvc(x1) texp(runiform())
scalar rc_texp_runif = _rc
capture stcox x1 x2, tvc(x1) texp("abc")
scalar rc_texp_str = _rc
capture stcox x1 x2, TVC(x1)
scalar rc_tvc_upper = _rc
capture stcox x1 x2, tvc(x1) TEXP(_t)
scalar rc_texp_upper = _rc
capture stcox x1, tvc(x1) schoenfeld(s*)
scalar rc_tvc_sch = _rc
capture stcox x1, tvc(x1) scaledsch(sc*)
scalar rc_tvc_sca = _rc
capture stcox x1 x2, tvc()
scalar rc_tvc_empty = _rc
capture stcox x1 x2, tvc(x1) texp()
scalar rc_texp_empty = _rc

* 2. Core stcox with default texp(_t): b, V, metadata, stripes, predict, postest rejections
stcox x1 x2, tvc(x1)
matrix B_core = e(b)
matrix V_core = e(V)
scalar core_ll = e(ll)
scalar core_ll0 = e(ll_0)
scalar core_chi2 = e(chi2)
scalar core_dfm = e(df_m)
scalar core_rank = e(rank)
scalar core_keform = e(k_eform)
local cn_core : colfullnames e(b)
scalar core_meta_ok = ("`e(cmd)'" == "cox" & "`e(cmd2)'" == "stcox" & "`e(texp)'" == "_t" & "`cn_core'" == "main:x1 main:x2 tvc:x1")
capture stcox, tvc(x1)
scalar rc_nomain_replay = _rc

predict double p_xb, xb
predict double p_hr, hr
predict double p_stdp, stdp
scalar pred_xb1 = p_xb[1]
scalar pred_hr1 = p_hr[1]
scalar pred_stdp1 = p_stdp[1]
quietly summarize p_xb
scalar pred_xb_mean = r(mean)
scalar pred_xb_sd = r(sd)
quietly summarize p_hr
scalar pred_hr_mean = r(mean)
scalar pred_hr_sd = r(sd)
quietly summarize p_stdp
scalar pred_stdp_mean = r(mean)
scalar pred_stdp_sd = r(sd)

capture estat phtest
scalar rc_phtest = _rc
capture stphtest
scalar rc_stphtest = _rc
capture stcurve, survival
scalar rc_stcurve_s = _rc
capture stcurve, hazard
scalar rc_stcurve_h = _rc
capture stcurve, cumhaz
scalar rc_stcurve_ch = _rc
capture predict p_bs, basesurv
scalar rc_bs = _rc
capture predict p_bch, basechazard
scalar rc_bch = _rc
capture predict p_sch*, schoenfeld
scalar rc_psch = _rc
capture predict p_sca*, scaledsch
scalar rc_psca = _rc
capture predict p_mg, mgale
scalar rc_mg = _rc
capture predict p_cs, csnell
scalar rc_cs = _rc

* 3. Disjoint tvc(xmiss) (missing TVC drops obs from e(sample); predict xb/stdp uses main only,
*    even if the tvc-only variable is later dropped) & constant tvc(c5) omitted cleanly
stcox x1, tvc(xmiss)
scalar disj_N = e(N)
scalar disj_ll = e(ll)
matrix B_disj = e(b)
predict double p_dxb, xb
predict double p_dstdp, stdp
scalar disj_xb1 = p_dxb[1]
scalar disj_stdp1 = p_dstdp[1]
preserve
drop xmiss
predict double p_dxb_drop, xb
scalar disj_drop_xb1 = p_dxb_drop[1]
restore
gen double c5 = 5
stcox x1, tvc(c5)
local cn_c5 : colfullnames e(b)
scalar c5_cols_ok = ("`cn_c5'" == "main:x1 tvc:o.c5")
scalar c5_dfm = e(df_m)

* 4. Custom texp() expressions: ln(_t), (_t > 10), 2*_t + 1, constant texp(1)
stcox x1 x2, tvc(x1) texp(ln(_t))
matrix B_ln = e(b)
scalar ln_ll = e(ll)
scalar ln_texp_ok = ("`e(texp)'" == "ln(_t)")

stcox x1 x2, tvc(x1) texp(_t > 10)
matrix B_gt = e(b)
scalar gt_ll = e(ll)
scalar gt_texp_ok = ("`e(texp)'" == "_t>10")

stcox x1 x2, tvc(x1) texp(2*_t + 1)
matrix B_lin = e(b)
scalar lin_ll = e(ll)
scalar lin_texp_ok = ("`e(texp)'" == "2*_t+1")

stcox x1 x2, tvc(x1) texp(1)
matrix B_c1 = e(b)
scalar c1_ll = e(ll)
scalar c1_dfm = e(df_m)
scalar c1_rank = e(rank)

* P2-1: data-dependent texp() accepting time-variable / c(pi) / scalar(name) expressions
stcox x1 x2, tvc(x1) texp(t)
scalar texp_var_ll = e(ll)
scalar texp_var_eq_core = (abs(e(ll) - core_ll) < 1e-12)

stcox x1 x2, tvc(x1) texp(ln(t))
scalar texp_lnvar_ll = e(ll)
scalar texp_lnvar_eq_ln = (abs(e(ll) - ln_ll) < 1e-12)

stcox x1 x2, tvc(x1) texp(c(pi)*_t)
scalar texp_cpi_ll = e(ll)

gen double zz_same = x1
scalar zz_same = 2.5
stcox x1 x2, tvc(x1) texp(scalar(zz_same)*_t)
scalar texp_scalar_ll = e(ll)

* 5. Factor variables, collinearity in tvc(), efron + strata + robust + offset + nohr
stcox x1 x2, tvc(x1 xdup)
local cn_coll : colfullnames e(b)
scalar coll_cols_ok = ("`cn_coll'" == "main:x1 main:x2 tvc:x1 tvc:o.xdup")
scalar coll_ll = e(ll)
scalar coll_dfm = e(df_m)

stcox x1 i.g, tvc(i.g) efron strata(s) vce(robust) offset(off) nohr
matrix B_full = e(b)
matrix V_full = e(V)
scalar full_ll = e(ll)
scalar full_chi2 = e(chi2)
scalar full_dfm = e(df_m)
predict double p_fo, xb
predict double p_fon, xb nooffset
scalar full_xbo1 = p_fo[1]
scalar full_xbon1 = p_fon[1]

* 6. Weights (pw, fw, iw)
preserve
stset t [pw=pw], failure(d)
stcox x1 x2, tvc(x1)
matrix B_pw = e(b)
matrix V_pw = e(V)
scalar pw_ll = e(ll)
scalar pw_chi2 = e(chi2)
restore

preserve
stset t [fw=fw], failure(d)
stcox x1 x2, tvc(x1)
matrix B_fw = e(b)
matrix V_fw = e(V)
scalar fw_ll = e(ll)
scalar fw_N = e(N)
restore

preserve
stset t [iw=pw], failure(d)
stcox x1 x2, tvc(x1)
matrix B_iw = e(b)
scalar iw_ll = e(ll)
restore

* 7. Multi-record delayed entry with id() and cluster VCE
preserve
clear
set obs 48
gen int sid = ceil(_n / 2)
bysort sid: gen int rec = _n
gen double dur = 2 + mod(sid * 3 + rec, 7)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n - 1])
gen byte fail = (rec == 2 & mod(sid, 3) != 0) | (rec == 1 & mod(sid, 7) == 0)
gen double z1 = (sid - 12) / 6 + 0.4 * rec
gen double z2 = sin(sid * 0.6 + rec)
stset t1, id(sid) time0(t0) failure(fail)
stcox z1 z2, tvc(z1) vce(cluster sid)
matrix B_mr = e(b)
matrix V_mr = e(V)
scalar mr_ll = e(ll)
scalar mr_chi2 = e(chi2)
scalar mr_nclust = e(N_clust)
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m4_stcox_tvc", script)
        .require_scalars(scalars(&[
            "rc_nomain_none",
            "rc_nomain_replay",
            "rc_texp_notvc",
            "rc_texp_badvar",
            "rc_texp_nosuch",
            "rc_texp_miss",
            "rc_texp_cens_miss",
            "rc_texp_runif",
            "rc_texp_str",
            "rc_tvc_upper",
            "rc_texp_upper",
            "rc_tvc_sch",
            "rc_tvc_sca",
            "rc_tvc_empty",
            "rc_texp_empty",
            "core_ll",
            "core_ll0",
            "core_chi2",
            "core_dfm",
            "core_rank",
            "core_keform",
            "core_meta_ok",
            "pred_xb1",
            "pred_hr1",
            "pred_stdp1",
            "pred_xb_mean",
            "pred_xb_sd",
            "pred_hr_mean",
            "pred_hr_sd",
            "pred_stdp_mean",
            "pred_stdp_sd",
            "rc_phtest",
            "rc_stphtest",
            "rc_stcurve_s",
            "rc_stcurve_h",
            "rc_stcurve_ch",
            "rc_bs",
            "rc_bch",
            "rc_psch",
            "rc_psca",
            "rc_mg",
            "rc_cs",
            "disj_N",
            "disj_ll",
            "disj_xb1",
            "disj_stdp1",
            "disj_drop_xb1",
            "c5_cols_ok",
            "c5_dfm",
            "ln_ll",
            "ln_texp_ok",
            "gt_ll",
            "gt_texp_ok",
            "lin_ll",
            "lin_texp_ok",
            "c1_ll",
            "c1_dfm",
            "c1_rank",
            "texp_var_ll",
            "texp_var_eq_core",
            "texp_lnvar_ll",
            "texp_lnvar_eq_ln",
            "texp_cpi_ll",
            "texp_scalar_ll",
            "coll_cols_ok",
            "coll_ll",
            "coll_dfm",
            "full_ll",
            "full_chi2",
            "full_dfm",
            "full_xbo1",
            "full_xbon1",
            "pw_ll",
            "pw_chi2",
            "fw_ll",
            "fw_N",
            "iw_ll",
            "mr_ll",
            "mr_chi2",
            "mr_nclust",
        ]))
        .require_matrices(matrices(&[
            "B_core", "V_core", "B_disj", "B_ln", "B_gt", "B_lin", "B_c1", "B_full", "V_full",
            "B_pw", "V_pw", "B_fw", "V_fw", "B_iw", "B_mr", "V_mr",
        ]));
    run(&case);
}

#[test]
fn wave2f_m4_ppmlhdfe_offset_predict_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 100
gen int g = mod(_n, 5)
gen double x1 = sin(_n * 0.7)
gen double x2 = cos(_n * 0.31)
gen double expo = 1.0 + mod(_n, 4) * 0.5
gen double off = 0.25 * mod(_n, 4)
gen double y = round(expo * exp(0.5 + 0.4 * x1 - 0.3 * x2 + 0.2 * g))

* 1. ppmlhdfe with absorb(g) and exposure(expo)
ppmlhdfe y x1 x2, absorb(g) exposure(expo) d(fe_e)
predict double e_xb, xb
predict double e_eta, eta
predict double e_xbd, xbd
predict double e_d, d
predict double e_mu, mu
predict double e_res, response
scalar e_xb1 = e_xb[1]
scalar e_eta1 = e_eta[1]
scalar e_xbd1 = e_xbd[1]
scalar e_d1 = e_d[1]
scalar e_mu1 = e_mu[1]
scalar e_res1 = e_res[1]
quietly summarize e_xb
scalar e_xb_mean = r(mean)
scalar e_xb_sd = r(sd)
quietly summarize e_mu
scalar e_mu_mean = r(mean)
scalar e_mu_sd = r(sd)
quietly summarize e_res
scalar e_res_sd = r(sd)
capture predict double e_nooff, xb nooffset
scalar rc_e_nooff = _rc

* Fable M3 R2 P2-A: linktest after ppmlhdfe with exposure()
linktest, absorb(g) exposure(expo)
scalar lt_expo_t = r(t)

* 2. ppmlhdfe with absorb(g) and offset(off)
ppmlhdfe y x1 x2, absorb(g) offset(off) d(fe_o)
predict double o_xb, xb
predict double o_eta, eta
predict double o_mu, mu
predict double o_res, response
scalar o_xb1 = o_xb[1]
scalar o_eta1 = o_eta[1]
scalar o_mu1 = o_mu[1]
scalar o_res1 = o_res[1]
linktest, absorb(g) offset(off)
scalar lt_off_t = r(t)

* 3. ppmlhdfe with noabsorb and exposure(expo)
ppmlhdfe y x1 x2, noabsorb exposure(expo)
predict double na_xb, xb
predict double na_mu, mu
predict double na_res, response
scalar na_xb1 = na_xb[1]
scalar na_mu1 = na_mu[1]
scalar na_res1 = na_res[1]
linktest, noabsorb exposure(expo)
scalar lt_na_t = r(t)

* 4. Out-of-sample non-positive exposure -> missing; dropped offset variable -> r(111)
ppmlhdfe y x1 x2 if _n > 5, absorb(g) exposure(expo) d(fe_sub)
replace expo = 0 in 1
predict double sub_xb, xb
scalar sub_xb1_miss = missing(sub_xb[1])
scalar sub_xb6 = sub_xb[6]
drop expo
capture predict double drop_xb, xb
scalar rc_drop_off = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m4_ppmlhdfe_offset_predict", script)
        .require_addons(["reghdfe", "ftools", "ppmlhdfe"])
        .tolerances(1e-6, 1e-5)
        .require_scalars(scalars(&[
            "e_xb1",
            "e_eta1",
            "e_xbd1",
            "e_d1",
            "e_mu1",
            "e_res1",
            "e_xb_mean",
            "e_xb_sd",
            "e_mu_mean",
            "e_mu_sd",
            "e_res_sd",
            "rc_e_nooff",
            "lt_expo_t",
            "o_xb1",
            "o_eta1",
            "o_mu1",
            "o_res1",
            "lt_off_t",
            "na_xb1",
            "na_mu1",
            "na_res1",
            "lt_na_t",
            "sub_xb1_miss",
            "sub_xb6",
            "rc_drop_off",
        ]));
    run(&case);
}

#[test]
fn wave2f_m5_streg_estimation_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 100
gen int id = _n
gen double x1 = sin(_n * 0.43) + 0.5
gen double x2 = cos(_n * 0.29) - 0.3
gen double xdup = x1
gen byte g = mod(_n, 3)
gen double off = 0.2 * mod(_n, 4)
gen int fw = 1 + mod(_n, 3)
gen double pw = 0.5 + 0.5 * mod(_n, 4)
gen double t = 1 + exp(0.8 + 0.35 * x1 - 0.4 * x2 + 0.6 * sin(_n * 1.9))
gen byte d = mod(_n, 4) != 0

* 1. Pre-stset and syntax error contracts
capture streg x1 x2, d(weibull)
scalar rc_nostset = _rc

stset t, failure(d)
capture streg x1 x2
scalar rc_nodist = _rc
capture streg x1 x2, d(g)
scalar rc_ambig_g = _rc
capture streg x1 x2, d(go)
scalar rc_ambig_go = _rc
capture streg x1 x2, d(bogus)
scalar rc_bad_dist = _rc
capture streg x1 x2, d(lognormal) nohr
scalar rc_ln_nohr = _rc
capture streg x1 x2, d(loglogistic) nohr
scalar rc_ll_nohr = _rc
capture streg x1 x2, d(gompertz) time
scalar rc_gomp_time = _rc
capture streg x1 x2, d(gompertz) tr
scalar rc_gomp_tr = _rc
capture streg x1 x2 [fw=fw], d(weibull)
scalar rc_explicit_w = _rc
capture streg, d(weibull) noconstant
scalar rc_nocons_empty = _rc

* 2. Exponential PH, AFT (time), AFT (tr), nohr
streg x1 x2, d(e)
matrix B_exp_ph = e(b)
matrix V_exp_ph = e(V)
matrix T_exp_ph = r(table)
scalar exp_ph_ll = e(ll)
scalar exp_ph_ll0 = e(ll_0)
scalar exp_ph_chi2 = e(chi2)
scalar exp_ph_dfm = e(df_m)
scalar exp_ph_rank = e(rank)
scalar exp_ph_p = e(p)
local cn_exp : colfullnames e(b)
scalar exp_ph_meta = ("`e(cmd)'" == "ereg" & "`e(cmd2)'" == "streg" & "`e(frm2)'" == "hazard" & "`cn_exp'" == "_t:x1 _t:x2 _t:_cons")

streg x1 x2, d(exp) time
matrix B_exp_aft = e(b)
matrix V_exp_aft = e(V)
matrix T_exp_aft = r(table)
scalar exp_aft_ll = e(ll)
scalar exp_aft_meta = ("`e(cmd)'" == "ereg" & "`e(frm2)'" == "time")

streg x1 x2, d(exp) tr
matrix T_exp_tr = r(table)
scalar exp_tr_frm2 = ("`e(frm2)'" == "time")

streg x1 x2, d(exp) nohr
matrix T_exp_nohr = r(table)

* 3. Weibull PH, AFT (time), AFT (tr), nohr, offset, noconstant, intercept-only, factors/collinear
streg x1 x2, d(w)
matrix B_weib_ph = e(b)
matrix V_weib_ph = e(V)
matrix T_weib_ph = r(table)
scalar weib_ph_ll = e(ll)
scalar weib_ph_ll0 = e(ll_0)
scalar weib_ph_chi2 = e(chi2)
scalar weib_ph_auxp = e(aux_p)
scalar weib_ph_kaux = e(k_aux)
scalar weib_ph_keq = e(k_eq)
scalar weib_ph_N = e(N)
scalar weib_ph_Nsub = e(N_sub)
scalar weib_ph_Nfail = e(N_fail)
scalar weib_ph_risk = e(risk)
scalar weib_ph_meta = ("`e(cmd)'" == "weibull" & "`e(cmd2)'" == "streg" & "`e(frm2)'" == "hazard" & abs(_b[/ln_p] - ln(e(aux_p))) < 1e-10)

streg x1 x2, d(weibull) time
matrix B_weib_aft = e(b)
matrix V_weib_aft = e(V)
scalar weib_aft_ll = e(ll)

streg x1 x2, d(weibull) tr
matrix T_weib_tr = r(table)

streg x1 x2, d(weibull) nohr
matrix T_weib_nohr = r(table)

streg x1 x2, d(weibull) offset(off)
matrix B_weib_off = e(b)
scalar weib_off_ll = e(ll)
scalar weib_off_ll0 = e(ll_0)

streg x1 x2, d(weibull) noconstant
matrix B_weib_nc = e(b)
scalar weib_nc_ll = e(ll)
scalar weib_nc_ll0_miss = missing(e(ll_0))
scalar weib_nc_chi2 = e(chi2)
scalar weib_nc_dfm = e(df_m)

streg, d(weibull)
scalar weib_int_ll = e(ll)
scalar weib_int_ll0 = e(ll_0)
scalar weib_int_dfm = e(df_m)

streg x1 xdup i.g, d(weibull)
matrix B_weib_fv = e(b)
scalar weib_fv_ll = e(ll)
scalar weib_fv_dfm = e(df_m)

* 4. Lognormal, Loglogistic, Gompertz (and distribution reuse when d() omitted after streg)
streg x1 x2, d(ln)
matrix B_ln = e(b)
matrix V_ln = e(V)
matrix T_ln = r(table)
scalar ln_ll = e(ll)
scalar ln_ll0 = e(ll_0)
scalar ln_sigma = e(sigma)
scalar ln_meta = ("`e(cmd)'" == "lnormal" & "`e(frm2)'" == "time" & abs(_b[/lnsigma] - ln(e(sigma))) < 1e-10)

streg x1 x2, d(lognormal) tr
matrix T_ln_tr = r(table)

streg x1 x2, d(ll)
matrix B_ll = e(b)
matrix V_ll = e(V)
scalar ll_ll = e(ll)
scalar ll_ll0 = e(ll_0)
scalar ll_gamma = e(gamma)
scalar ll_meta = ("`e(cmd)'" == "llogistic" & "`e(frm2)'" == "time" & abs(_b[/lngamma] - ln(e(gamma))) < 1e-10)

streg x1 x2, d(gom)
matrix B_gomp = e(b)
matrix V_gomp = e(V)
matrix T_gomp = r(table)
scalar gomp_ll = e(ll)
scalar gomp_ll0 = e(ll_0)
scalar gomp_gamma = e(gamma)
scalar gomp_meta = ("`e(cmd)'" == "gompertz" & "`e(frm2)'" == "hazard" & abs(_b[/gamma] - e(gamma)) < 1e-10)

* Re-using active streg distribution when d() is omitted + replay
streg x1
scalar reuse_gomp_ok = ("`e(cmd)'" == "gompertz")
scalar reuse_gomp_ll = e(ll)

streg x1 x2, d(weibull)
streg, nohr level(90)
scalar rep_nohr_b1 = el(r(table), 1, 1)
scalar rep_nohr_eform = el(r(table), 9, 1)
scalar rep_nohr_lvl = r(level)
capture streg, tr
scalar rc_rep_ph_tr = _rc
streg x1 x2, d(weibull) time
streg, tr
scalar rep_aft_tr_b1 = el(r(table), 1, 1)
scalar rep_aft_tr_eform = el(r(table), 9, 1)
capture streg, nohr
scalar rc_rep_aft_nohr = _rc
capture streg x1 x2, d(e) hr nohr
scalar rc_hr_nohr = _rc
capture streg x1 x2 if d == 0, d(e)
scalar rc_all_cens = _rc

* 5. VCE robust & cluster + c(changed) hygiene
streg x1 x2, d(weibull) vce(robust)
matrix V_rob = e(V)
scalar rob_chi2 = e(chi2)
scalar rob_meta = ("`e(vce)'" == "robust" & "`e(vcetype)'" == "Robust" & "`e(chi2type)'" == "Wald")

streg x1 x2, d(weibull) vce(cluster g)
matrix V_cl = e(V)
scalar cl_nclust = e(N_clust)
scalar cl_meta = ("`e(vce)'" == "cluster" & "`e(clustvar)'" == "g")

preserve
save qstreg, replace
use qstreg, clear
streg x1 x2, d(weibull)
scalar chg_streg_clean = c(changed)
restore

* 6. Multi-record delayed entry (t0 > 0, id()) across all 5 distributions + weights (pw, fw, iw)
preserve
clear
set obs 60
gen int sid = ceil(_n / 2)
bysort sid: gen int rec = _n
gen double dur = 2 + mod(sid * 3 + rec, 6)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n - 1])
gen byte fail = (rec == 2 & mod(sid, 3) != 0) | (rec == 1 & mod(sid, 7) == 0)
gen double z1 = sin(sid * 0.5) + 0.3 * rec
gen double z2 = cos(sid * 0.4)
gen double pw = 1.0 + 0.25 * mod(sid, 4)
gen int fw = 1 + mod(sid, 3)

stset t1, id(sid) time0(t0) failure(fail)
streg z1 z2, d(exp)
scalar mr_exp_ll = e(ll)
streg z1 z2, d(weibull)
matrix B_mr_w = e(b)
scalar mr_w_ll = e(ll)
streg z1 z2, d(lognormal)
matrix B_mr_ln = e(b)
scalar mr_ln_ll = e(ll)
streg z1 z2, d(loglogistic)
matrix B_mr_ll = e(b)
scalar mr_ll_ll = e(ll)
streg z1 z2, d(gompertz)
matrix B_mr_g = e(b)
scalar mr_g_ll = e(ll)

streg z1 z2, d(weibull) vce(robust)
matrix V_mr_rob = e(V)
scalar mr_rob_ncl = e(N_clust)
scalar mr_rob_meta = ("`e(vce)'" == "cluster" & "`e(clustvar)'" == "sid")

stset t1 [pw=pw], id(sid) time0(t0) failure(fail)
streg z1 z2, d(weibull)
matrix B_mr_pw = e(b)
matrix V_mr_pw = e(V)
scalar mr_pw_ll = e(ll)
scalar mr_pw_ncl = e(N_clust)

stset t1 [pw=pw], failure(fail)
streg z1 z2, d(weibull) vce(oim)
scalar mr_pwoim_vce_ok = ("`e(vce)'" == "oim")
scalar mr_pwoim_se1 = _se[z1]

stset t1 [fw=fw], id(sid) time0(t0) failure(fail)
streg z1 z2, d(weibull)
matrix B_mr_fw = e(b)
matrix V_mr_fw = e(V)
scalar mr_fw_ll = e(ll)
scalar mr_fw_N = e(N)
scalar mr_fw_Nsub = e(N_sub)
scalar mr_fw_Nfail = e(N_fail)

stset t1 [iw=pw], failure(fail)
capture streg z1 z2, d(weibull) vce(robust)
scalar rc_iw_rob = _rc
streg z1 z2, d(weibull)
scalar mr_iw_ll = e(ll)
restore

* R2 Fable P1-1 + P2-5/P2-6/P2-7 + P3 parity checks
preserve
clear
set obs 60
gen long sid = ceil(_n / 2)
bysort sid: gen byte rec = _n
gen double x = sin(sid * 0.7) + 0.2 * rec
gen double x2 = cos(sid * 1.3)
gen double x3 = mod(sid, 7) / 7
gen double dur = 1 + mod(sid * 3 + rec, 5)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n - 1])
gen byte fail = rec == 2 & mod(sid, 3) != 0
gen double w = 1 + mod(sid, 4) / 2
gen int fw = 1 + mod(sid, 3)
gen byte g3 = mod(sid, 3)
gen byte g4 = mod(sid, 4)

* P1-1: pweighted e(ll) & e(ll_0) for lognormal, loglogistic, gompertz (MR & single-record)
stset t1 [pw=w], id(sid) time0(t0) failure(fail)
streg x, d(lognormal)
scalar pw_mr_ln_ll = e(ll)
scalar pw_mr_ln_ll0 = e(ll_0)
estat ic
matrix IC_PW_LN = r(S)
streg x, d(loglogistic)
scalar pw_mr_ll_ll = e(ll)
scalar pw_mr_ll_ll0 = e(ll_0)
streg x, d(gompertz)
scalar pw_mr_g_ll = e(ll)
scalar pw_mr_g_ll0 = e(ll_0)
capture streg x, d(weibull) vce(oim)
scalar rc_pw_id_oim = _rc
capture streg x, d(weibull) vce(opg)
scalar rc_pw_opg = _rc

* P2-5: fewer clusters than parameters
stset t1, id(sid) time0(t0) failure(fail)
streg x x2 x3, d(weibull) vce(cluster g3)
scalar cl33_chi2_m = missing(e(chi2))
scalar cl33_dfm = e(df_m)
scalar cl33_p_m = missing(e(p))
scalar cl33_rank = e(rank)
streg x x2 x3, d(weibull) vce(cluster g4)
scalar cl43_chi2_m = missing(e(chi2))
scalar cl43_dfm = e(df_m)
scalar cl43_rank = e(rank)

* P2-6: vce(opg) and technique(bhhh) (unweighted MR, iw)
streg x, d(weibull) vce(opg)
scalar opg_vce_ok = ("`e(vce)'" == "opg" & "`e(vcetype)'" == "OPG")
scalar opg_se_x = _se[x]
streg x, d(weibull) technique(bhhh)
scalar bhhh_vce_ok = ("`e(vce)'" == "opg" & "`e(vcetype)'" == "OPG")
scalar bhhh_se_close = (abs(_se[x] - opg_se_x) < 1e-3)
stset t1 [iw=w], failure(fail)
streg x, d(weibull) vce(opg)
scalar opg_iw_se = _se[x]

* P2-7 & P3: replay strictness, case-sensitive d(), noconstant abbrev, const-only lognormal
stset t1, failure(fail)
streg x, d("weibull") time
capture streg, time
scalar rc_rep_time = _rc
capture streg, nolog
scalar rc_rep_nolog = _rc
capture streg, noshow
scalar rc_rep_noshow = _rc
capture streg, iterate(5)
scalar rc_rep_iter = _rc
capture streg x, d(Weibull)
scalar rc_cap_dist = _rc
capture streg x, d(weibull) noc
scalar rc_noc3 = _rc
streg, d(lognormal)
scalar co_ln_ll0_m = missing(e(ll_0))
scalar co_ln_chi2_m = missing(e(chi2))
scalar co_ln_type_ok = ("`e(chi2type)'" == "Wald")

* P1-1 single-record pweight check
keep if rec == 2
stset t1 [pw=w], failure(fail)
streg x, d(lognormal)
scalar pw_sr_ln_ll = e(ll)
scalar pw_sr_ln_ll0 = e(ll_0)
streg x, d(loglogistic)
scalar pw_sr_ll_ll = e(ll)
streg x, d(gompertz)
scalar pw_sr_g_ll = e(ll)
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m5_streg_estimation", script)
        .tolerances(1e-6, 1e-5)
        .require_scalars(scalars(&[
            "rc_nostset",
            "rc_nodist",
            "rc_ambig_g",
            "rc_ambig_go",
            "rc_bad_dist",
            "rc_ln_nohr",
            "rc_ll_nohr",
            "rc_gomp_time",
            "rc_gomp_tr",
            "rc_explicit_w",
            "rc_nocons_empty",
            "exp_ph_ll",
            "exp_ph_ll0",
            "exp_ph_chi2",
            "exp_ph_dfm",
            "exp_ph_rank",
            "exp_ph_p",
            "exp_ph_meta",
            "exp_aft_ll",
            "exp_aft_meta",
            "exp_tr_frm2",
            "weib_ph_ll",
            "weib_ph_ll0",
            "weib_ph_chi2",
            "weib_ph_auxp",
            "weib_ph_kaux",
            "weib_ph_keq",
            "weib_ph_N",
            "weib_ph_Nsub",
            "weib_ph_Nfail",
            "weib_ph_risk",
            "weib_ph_meta",
            "weib_aft_ll",
            "weib_off_ll",
            "weib_off_ll0",
            "weib_nc_ll",
            "weib_nc_ll0_miss",
            "weib_nc_chi2",
            "weib_nc_dfm",
            "weib_int_ll",
            "weib_int_ll0",
            "weib_int_dfm",
            "weib_fv_ll",
            "weib_fv_dfm",
            "ln_ll",
            "ln_ll0",
            "ln_sigma",
            "ln_meta",
            "ll_ll",
            "ll_ll0",
            "ll_gamma",
            "ll_meta",
            "gomp_ll",
            "gomp_ll0",
            "gomp_gamma",
            "gomp_meta",
            "reuse_gomp_ok",
            "reuse_gomp_ll",
            "rep_nohr_b1",
            "rep_nohr_eform",
            "rep_nohr_lvl",
            "rc_rep_ph_tr",
            "rep_aft_tr_b1",
            "rep_aft_tr_eform",
            "rc_rep_aft_nohr",
            "rc_hr_nohr",
            "rc_all_cens",
            "rob_chi2",
            "rob_meta",
            "cl_nclust",
            "cl_meta",
            "chg_streg_clean",
            "mr_exp_ll",
            "mr_w_ll",
            "mr_ln_ll",
            "mr_ll_ll",
            "mr_g_ll",
            "mr_rob_ncl",
            "mr_rob_meta",
            "mr_pw_ll",
            "mr_pw_ncl",
            "mr_pwoim_vce_ok",
            "mr_pwoim_se1",
            "mr_fw_ll",
            "mr_fw_N",
            "mr_fw_Nsub",
            "mr_fw_Nfail",
            "rc_iw_rob",
            "mr_iw_ll",
            "pw_mr_ln_ll",
            "pw_mr_ln_ll0",
            "pw_mr_ll_ll",
            "pw_mr_ll_ll0",
            "pw_mr_g_ll",
            "pw_mr_g_ll0",
            "rc_pw_id_oim",
            "rc_pw_opg",
            "cl33_chi2_m",
            "cl33_dfm",
            "cl33_p_m",
            "cl33_rank",
            "cl43_chi2_m",
            "cl43_dfm",
            "cl43_rank",
            "opg_vce_ok",
            "opg_se_x",
            "bhhh_vce_ok",
            "bhhh_se_close",
            "opg_iw_se",
            "rc_rep_time",
            "rc_rep_nolog",
            "rc_rep_noshow",
            "rc_rep_iter",
            "rc_cap_dist",
            "rc_noc3",
            "co_ln_ll0_m",
            "co_ln_chi2_m",
            "co_ln_type_ok",
            "pw_sr_ln_ll",
            "pw_sr_ln_ll0",
            "pw_sr_ll_ll",
            "pw_sr_g_ll",
        ]))
        .require_matrices(matrices(&[
            "IC_PW_LN",
            "B_exp_ph",
            "V_exp_ph",
            "T_exp_ph",
            "B_exp_aft",
            "V_exp_aft",
            "T_exp_aft",
            "T_exp_tr",
            "T_exp_nohr",
            "B_weib_ph",
            "V_weib_ph",
            "T_weib_ph",
            "B_weib_aft",
            "V_weib_aft",
            "T_weib_tr",
            "T_weib_nohr",
            "B_weib_off",
            "B_weib_nc",
            "B_weib_fv",
            "B_ln",
            "V_ln",
            "T_ln",
            "T_ln_tr",
            "B_ll",
            "V_ll",
            "B_gomp",
            "V_gomp",
            "T_gomp",
            "V_rob",
            "V_cl",
            "B_mr_w",
            "B_mr_ln",
            "B_mr_ll",
            "B_mr_g",
            "V_mr_rob",
            "B_mr_pw",
            "V_mr_pw",
            "B_mr_fw",
            "V_mr_fw",
        ]));
    run(&case);
}

#[test]
fn wave2f_m5_streg_predict_and_postest_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 100
gen double x1 = sin(_n * 0.43) + 0.5
gen double x2 = cos(_n * 0.29) - 0.3
gen double off = 0.2 * mod(_n, 4)
gen double t = 1 + exp(0.8 + 0.35 * x1 - 0.4 * x2 + 0.6 * sin(_n * 1.9))
gen byte d = mod(_n, 4) != 0
stset t, failure(d)

* 1. Weibull PH predict: default + all 11 stats + full-vector checksums + labels
streg x1 x2, d(weibull)
predict double w_def
local lw_def : variable label w_def
predict double w_medt, median time
predict double w_meant, mean time
predict double w_medln, median lntime
predict double w_meanln, mean lntime
predict double w_xb, xb
predict double w_stdp, stdp
predict double w_haz, hazard
predict double w_surv, surv
predict double w_cs, csnell
predict double w_mg, mgale
scalar w_lbl_ok = ("`lw_def'" == "Predicted median _t")
quietly summarize w_medt
scalar w_medt_mean = r(mean)
scalar w_medt_sd = r(sd)
quietly summarize w_meant
scalar w_meant_mean = r(mean)
quietly summarize w_medln
scalar w_medln_mean = r(mean)
quietly summarize w_meanln
scalar w_meanln_mean = r(mean)
quietly summarize w_xb
scalar w_xb_mean = r(mean)
quietly summarize w_stdp
scalar w_stdp_mean = r(mean)
quietly summarize w_haz
scalar w_haz_mean = r(mean)
quietly summarize w_surv
scalar w_surv_mean = r(mean)
quietly summarize w_cs
scalar w_cs_mean = r(mean)
quietly summarize w_mg
scalar w_mg_mean = r(mean)

* Single-keyword shortcuts
predict double w_t, time
predict double w_lnt, lntime
predict double w_med, median
predict double w_mean, mean
scalar w_single_ok = (abs(w_t[1] - w_medt[1]) < 1e-12 & abs(w_lnt[1] - w_medln[1]) < 1e-12 & abs(w_med[1] - w_medt[1]) < 1e-12 & abs(w_mean[1] - w_meant[1]) < 1e-12)

* 2. Exponential (PH & AFT), Weibull AFT, Lognormal, Loglogistic, Gompertz predict
streg x1 x2, d(exp)
predict double e_medt, median time
predict double e_meant, mean time
predict double e_meanln, mean lntime
predict double e_haz, hazard
predict double e_surv, surv
quietly summarize e_medt
scalar e_medt_mean = r(mean)
quietly summarize e_meant
scalar e_meant_mean = r(mean)
quietly summarize e_meanln
scalar e_meanln_mean = r(mean)
quietly summarize e_haz
scalar e_haz_mean = r(mean)
quietly summarize e_surv
scalar e_surv_mean = r(mean)

streg x1 x2, d(weibull) time
predict double wa_medt, median time
predict double wa_xb, xb
predict double wa_stdp, stdp
scalar wa_med_eq = (abs(wa_medt[1] - w_medt[1]) < 1e-6)
scalar wa_xb1 = wa_xb[1]
scalar wa_stdp1 = wa_stdp[1]

streg x1 x2, d(lognormal)
predict double ln_medt, median time
predict double ln_meant, mean time
predict double ln_haz, hazard
predict double ln_surv, surv
predict double ln_cs, csnell
quietly summarize ln_medt
scalar ln_medt_mean = r(mean)
quietly summarize ln_meant
scalar ln_meant_mean = r(mean)
quietly summarize ln_haz
scalar ln_haz_mean = r(mean)
quietly summarize ln_surv
scalar ln_surv_mean = r(mean)
quietly summarize ln_cs
scalar ln_cs_mean = r(mean)

streg x1 x2, d(loglogistic)
predict double ll_medt, median time
predict double ll_meant, mean time
predict double ll_haz, hazard
predict double ll_surv, surv
quietly summarize ll_medt
scalar ll_medt_mean = r(mean)
quietly summarize ll_meant
scalar ll_meant_mean = r(mean)
quietly summarize ll_haz
scalar ll_haz_mean = r(mean)
quietly summarize ll_surv
scalar ll_surv_mean = r(mean)

streg x1 x2, d(gompertz)
predict double g_medt, median time
predict double g_medln, median lntime
predict double g_haz, hazard
predict double g_surv, surv
predict double g_cs, csnell
predict double g_mg, mgale
quietly summarize g_medt
scalar g_medt_mean = r(mean)
quietly summarize g_medln
scalar g_medln_mean = r(mean)
quietly summarize g_haz
scalar g_haz_mean = r(mean)
quietly summarize g_surv
scalar g_surv_mean = r(mean)
capture predict double g_bad1, mean time
scalar rc_gomp_meant = _rc
capture predict double g_bad2, mean lntime
scalar rc_gomp_meanln = _rc
capture predict double g_bad3, mean
scalar rc_gomp_mean = _rc

* 3. Offset & nooffset, out-of-sample & oos, estat & test/lincom/estimates restore
streg x1 x2 if _n <= 75, d(weibull) offset(off)
predict double po_xb, xb
predict double po_xbn, xb nooffset
predict double po_med, median time
predict double po_medn, median time nooffset
predict double po_surv, surv
predict double po_csurv, csurv
predict double po_csurv_oos, csurv oos
predict double po_cs, csnell
predict double po_mg, mgale
predict double po_cs_oos, csnell oos
scalar po_xb1 = po_xb[1]
scalar po_xbn1 = po_xbn[1]
scalar po_med1 = po_med[1]
scalar po_medn1 = po_medn[1]
scalar po_surv85 = po_surv[85]
scalar po_csurv85_miss = missing(po_csurv[85])
scalar po_csurvoos85 = po_csurv_oos[85]
scalar po_cs85_miss = missing(po_cs[85])
scalar po_mg85_miss = missing(po_mg[85])
scalar po_csoos85 = po_cs_oos[85]

estat ic
matrix IC_S = r(S)
estat vce
matrix VCE_V = r(V)
estat summarize
matrix SUM_S = r(stats)
capture estat phtest
scalar rc_phtest = _rc
test x1 x2
scalar test_chi2 = r(chi2)
scalar test_df = r(df)
lincom x1 - x2
scalar lc_est = r(estimate)
scalar lc_se = r(se)
scalar coef_aux = _b[/ln_p]

* 4. Multi-record id() cumulative surv/csurv/csnell/mgale vs partial
preserve
clear
set obs 20
gen int sid = ceil(_n / 2)
bysort sid: gen int rec = _n
gen double dur = 2 + mod(sid * 3 + rec, 6)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n - 1])
gen byte fail = (rec == 2 & mod(sid, 3) != 0)
gen double z1 = sin(sid * 0.5)
stset t1, id(sid) time0(t0) failure(fail)
streg z1, d(weibull)
predict double ps, surv
predict double pcs, csnell
predict double pmg, mgale
predict double pcsurv, csurv
predict double pcs_p, csnell partial
predict double pmg_p, mgale partial
scalar mr_s1 = ps[1]
scalar mr_s2 = ps[2]
scalar mr_csurv1 = pcsurv[1]
scalar mr_csurv2 = pcsurv[2]
scalar mr_cs1_miss = missing(pcs[1])
scalar mr_mg1_miss = missing(pmg[1])
scalar mr_cs2 = pcs[2]
scalar mr_mg2 = pmg[2]
scalar mr_csp1 = pcs_p[1]
scalar mr_csp2 = pcs_p[2]
scalar mr_mgp1 = pmg_p[1]
scalar mr_mgp2 = pmg_p[2]

* Multi-record missing covariate propagation & estimates restore/use + _st==0 exclusion
replace z1 = . in 1
predict double mm_csn, csnell oos
predict double mm_mg, mgale oos
predict double mm_csurv, csurv oos
scalar mr_miss_csn2 = mm_csn[2]
scalar mr_miss_mg2 = mm_mg[2]
scalar mr_miss_csurv2_m = missing(mm_csurv[2])
restore

preserve
streg x1 x2, d(weibull) time
estimates store m_streg_aft
streg x1 x2, d(exp)
estimates restore m_streg_aft
predict double p_rest_med, median time
estimates save m_streg_aft_file, replace
ereturn clear
estimates use m_streg_aft_file
predict double p_use_med, median time
streg, tr
scalar use_med_diff = abs(p_use_med[1] - p_rest_med[1])
scalar use_rep_eform = el(r(table), 9, 1)
replace t = 0 in 1
stset t, failure(d)
streg x1 x2, d(weibull)
predict double p_st0_med, median time
predict double p_st0_xb, xb
scalar st0_med_miss = missing(p_st0_med[1])
scalar st0_xb_miss = missing(p_st0_xb[1])
restore

* R2 Fable P2-1/P2-2/P2-3/P2-4 predict parity checks (hr, index, deviance, scores, partial OOS, oos+if, added rows)
preserve
clear
set obs 60
gen long sid = ceil(_n / 2)
bysort sid: gen byte rec = _n
gen double x = sin(sid * 0.7) + 0.2 * rec
gen double off = 0.15 * cos(sid * 1.3)
gen double dur = 1 + mod(sid * 3 + rec, 5)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n - 1])
gen byte fail = rec == 2 & mod(sid, 3) != 0
stset t1, id(sid) time0(t0) failure(fail)

streg x if sid <= 20, d(weibull) offset(off)
predict double r2_hr, hr
predict double r2_hr_no, hr nooffset
predict double r2_idx, index
predict double r2_dev, deviance
predict double r2_devp, deviance partial
predict double r2_csp, csnell partial
predict double r2_mgp, mgale partial
predict double r2_csurv, csurv
predict double r2_sc*, scores
local lbl_hr : variable label r2_hr
local lbl_dev : variable label r2_dev
local lbl_devp : variable label r2_devp
local lbl_csp : variable label r2_csp
local lbl_csurv : variable label r2_csurv
local lbl_sc1 : variable label r2_sc1
local lbl_sc2 : variable label r2_sc2
scalar r2_lbls_ok = ("`lbl_hr'" == "Predicted hazard ratio" & "`lbl_dev'" == "Deviance residual" & "`lbl_devp'" == "Partial deviance residual" & "`lbl_csp'" == "Partial Cox–Snell residual" & "`lbl_csurv'" == "S(_t|earliest _t0 for subj.)" & "`lbl_sc1'" == "equation-level score for [_t] from weibull" & "`lbl_sc2'" == "equation-level score for /ln_p from weibull")
scalar r2_hr2 = r2_hr[2]
scalar r2_hrno2 = r2_hr_no[2]
scalar r2_idx2 = r2_idx[2]
scalar r2_dev2 = r2_dev[2]
scalar r2_dev6 = r2_dev[6]
scalar r2_dev45_m = missing(r2_dev[45])
scalar r2_devp45 = r2_devp[45]
scalar r2_csp45 = r2_csp[45]
scalar r2_mgp45 = r2_mgp[45]
scalar r2_sc1_2 = r2_sc1[2]
scalar r2_sc2_2 = r2_sc2[2]
scalar r2_sc1_45 = r2_sc1[45]

* P2-3: oos with if/in accumulates over selected records only
predict double r2_cs_oos2 if rec == 2, csurv oos
predict double r2_csn_oos1 if rec == 1, csnell oos
predict double r2_mg_oos1 if rec == 1, mgale oos
predict double r2_dev_oos1 if rec == 1, deviance oos
scalar r2_oos_cs2 = r2_cs_oos2[2]
scalar r2_oos_csn1 = r2_csn_oos1[1]
scalar r2_oos_mg1 = r2_mg_oos1[1]
scalar r2_oos_dev1 = r2_dev_oos1[1]

* P2-1: hr on AFT weibull (rc=0) vs lognormal (r(498)), invalid predict abbrevs/case
streg x, d(weibull) time
predict double r2_waft_hr, hr
scalar r2_waft_hr2 = r2_waft_hr[2]
streg x, d(lognormal)
capture predict double r2_ln_hr, hr
scalar rc_r2_ln_hr = _rc
capture predict double r2_bad_xb, XB
scalar rc_r2_bad_xb = _rc
capture predict double r2_bad_h, h
scalar rc_r2_bad_h = _rc
capture predict double r2_bad_cs, cs
scalar rc_r2_bad_cs = _rc
capture predict double r2_bad_part, csurv partial
scalar rc_r2_bad_part = _rc

* P2-4: rows added after stset (_st is missing, not 0) get predictions
streg x, d(weibull)
set obs 62
replace x = 0.5 in 61/62
predict double r2_add_xb, xb
predict double r2_add_sp, stdp
predict double r2_add_med, median time
predict double r2_add_mean, mean time
predict double r2_add_hr, hr
scalar r2_add_xb61 = r2_add_xb[61]
scalar r2_add_sp61 = r2_add_sp[61]
scalar r2_add_med61 = r2_add_med[61]
scalar r2_add_mean61 = r2_add_mean[61]
scalar r2_add_hr61 = r2_add_hr[61]
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m5_streg_predict_and_postest", script)
        .tolerances(1e-6, 1e-5)
        .require_scalars(scalars(&[
            "w_lbl_ok",
            "w_medt_mean",
            "w_medt_sd",
            "w_meant_mean",
            "w_medln_mean",
            "w_meanln_mean",
            "w_xb_mean",
            "w_stdp_mean",
            "w_haz_mean",
            "w_surv_mean",
            "w_cs_mean",
            "w_mg_mean",
            "w_single_ok",
            "e_medt_mean",
            "e_meant_mean",
            "e_meanln_mean",
            "e_haz_mean",
            "e_surv_mean",
            "wa_med_eq",
            "wa_xb1",
            "wa_stdp1",
            "ln_medt_mean",
            "ln_meant_mean",
            "ln_haz_mean",
            "ln_surv_mean",
            "ln_cs_mean",
            "ll_medt_mean",
            "ll_meant_mean",
            "ll_haz_mean",
            "ll_surv_mean",
            "g_medt_mean",
            "g_medln_mean",
            "g_haz_mean",
            "g_surv_mean",
            "rc_gomp_meant",
            "rc_gomp_meanln",
            "rc_gomp_mean",
            "po_xb1",
            "po_xbn1",
            "po_med1",
            "po_medn1",
            "po_surv85",
            "po_csurv85_miss",
            "po_csurvoos85",
            "po_cs85_miss",
            "po_mg85_miss",
            "po_csoos85",
            "rc_phtest",
            "test_chi2",
            "test_df",
            "lc_est",
            "lc_se",
            "coef_aux",
            "mr_s1",
            "mr_s2",
            "mr_csurv1",
            "mr_csurv2",
            "mr_cs1_miss",
            "mr_mg1_miss",
            "mr_cs2",
            "mr_mg2",
            "mr_csp1",
            "mr_csp2",
            "mr_mgp1",
            "mr_mgp2",
            "mr_miss_csn2",
            "mr_miss_mg2",
            "mr_miss_csurv2_m",
            "use_med_diff",
            "use_rep_eform",
            "st0_med_miss",
            "st0_xb_miss",
            "r2_lbls_ok",
            "r2_hr2",
            "r2_hrno2",
            "r2_idx2",
            "r2_dev2",
            "r2_dev6",
            "r2_dev45_m",
            "r2_devp45",
            "r2_csp45",
            "r2_mgp45",
            "r2_sc1_2",
            "r2_sc2_2",
            "r2_sc1_45",
            "r2_oos_cs2",
            "r2_oos_csn1",
            "r2_oos_mg1",
            "r2_oos_dev1",
            "r2_waft_hr2",
            "rc_r2_ln_hr",
            "rc_r2_bad_xb",
            "rc_r2_bad_h",
            "rc_r2_bad_cs",
            "rc_r2_bad_part",
            "r2_add_xb61",
            "r2_add_sp61",
            "r2_add_med61",
            "r2_add_mean61",
            "r2_add_hr61",
        ]))
        .require_matrices(matrices(&["IC_S", "VCE_V", "SUM_S"]));
    run(&case);
}

#[test]
fn wave2f_m6_teffects_nnmatch_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 80
gen int tid = _n
tsset tid
gen double x1 = sin(_n * 0.71) + 0.3 * cos(_n * 1.13)
gen double x2 = cos(_n * 0.53) - 0.2 * sin(_n * 1.91)
gen byte g = mod(_n, 3)
gen byte em = mod(_n, 2)
gen double z = 0.2 + 0.8 * x1 - 0.5 * x2
gen byte t = (z + 0.9 * sin(_n * 2.37)) > 0
gen byte t12 = t + 1
gen double y = 1.5 + 1.2 * x1 - 0.7 * x2 + 2.0 * t + 0.8 * t * x1 + 0.4 * g + sin(_n * 3.17)
gen double yconst = 5.0 * t
gen int fw = 1 + mod(_n, 3)
gen double cvar = 5.0
gen double x1dup = 2.0 * x1
gen byte t3 = mod(_n, 3)
matrix M = (2.0, 0.3 \ 0.3, 1.5)
matrix badM = (1, 0 \ 0, -1)
matrix asymM = (1, 0.5 \ 0, 1)
matrix dimM = (1)
save nn_base, replace

* 1. Core ATE / ATET / metrics / nn / vce(robust) / vce(iid) / ematch / biasadj / fw
use nn_base, clear
teffects nnmatch (y x1 x2) (t)
scalar nn1_chg = c(changed)
matrix B_NN1 = e(b)
matrix V_NN1 = e(V)
matrix RT_NN1 = r(table)
scalar nn1_b = B_NN1[1,1]
scalar nn1_V = V_NN1[1,1]
scalar nn1_N = e(N)
scalar nn1_Nobs = e(Nobs)
scalar nn1_n0 = e(n0)
scalar nn1_n1 = e(n1)
scalar nn1_nnmin = e(k_nnmin)
scalar nn1_nnmax = e(k_nnmax)
scalar nn1_krob = e(k_robust)
scalar nn1_ll = RT_NN1[5,1]
scalar nn1_ul = RT_NN1[6,1]
scalar nn1_p = RT_NN1[4,1]

teffects nnmatch (y x1 x2) (t), atet nn(3)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_atet3_b = B_TMP[1,1]
scalar nn_atet3_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), metric(ivariance)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_ivar_b = B_TMP[1,1]
scalar nn_ivar_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), metric(euclidean)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_euc_b = B_TMP[1,1]
scalar nn_euc_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), metric(matrix M)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_mat_b = B_TMP[1,1]
scalar nn_mat_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), ematch(em)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_em_b = B_TMP[1,1]
scalar nn_em_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), atet ematch(em) nn(2)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_ematet_b = B_TMP[1,1]
scalar nn_ematet_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), biasadj(x1 x2)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_ba_b = B_TMP[1,1]
scalar nn_ba_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t), atet biasadj(x1 x2)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_baatet_b = B_TMP[1,1]
scalar nn_baatet_V = V_TMP[1,1]

teffects nnmatch (y x1 x2) (t) [fw=fw], biasadj(x1 x2)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_bafw_b = B_TMP[1,1]
scalar nn_bafw_V = V_TMP[1,1]
scalar nn_bafw_N = e(N)

teffects nnmatch (y x1 x2) (t) [fw=fw], atet nn(2) vce(robust, nn(3))
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_fwv3_b = B_TMP[1,1]
scalar nn_fwv3_V = V_TMP[1,1]
scalar nn_fwv3_nnmin = e(k_nnmin)
scalar nn_fwv3_nnmax = e(k_nnmax)

teffects nnmatch (y x1 x2) (t), vce(iid)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_iid_b = B_TMP[1,1]
scalar nn_iid_V = V_TMP[1,1]
scalar nn_iid_krob = e(k_robust)

teffects nnmatch (y x1 x2) (t) [fw=fw], atet vce(iid)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_iida_b = B_TMP[1,1]
scalar nn_iida_V = V_TMP[1,1]

* 2. Non-0/1 levels, factor variables, collinearity, zero-V, set level / replay
teffects nnmatch (y x1 x2) (t12), atet control(2) tlevel(1)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_t12_b = B_TMP[1,1]
scalar nn_t12_V = V_TMP[1,1]
scalar nn_t12_ctrl = e(control)
scalar nn_t12_trt = e(treated)

teffects nnmatch (y x1 i.g) (t)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_fv_b = B_TMP[1,1]
scalar nn_fv_V = V_TMP[1,1]

teffects nnmatch (y x1 x2 cvar x1dup) (t)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar nn_col_b = B_TMP[1,1]
scalar nn_col_V = V_TMP[1,1]

teffects nnmatch (yconst x1) (t)
matrix RT0 = r(table)
scalar nn_z_b = RT0[1,1]
scalar nn_z_se_m = missing(RT0[2,1])
scalar nn_z_p_m = missing(RT0[4,1])

set level 80
teffects nnmatch (y x1 x2) (t)
scalar nn_lvl80_fit = r(level)
teffects
scalar nn_lvl80_rep = r(level)
teffects, level(90)
scalar nn_lvl90_rep = r(level)
matrix RT90 = r(table)
scalar nn_lvl90_ll = RT90[5,1]
set level 95

* 3. generate() + predict + labels + tebalance + estat + estimates store/restore
use nn_base, clear
teffects nnmatch (y x1 x2) (t) if _n <= 60, nn(2) biasadj(x1) gen(nnm)
estimates store nn_saved
predict double n_te, te
predict double n_po0, po
predict double n_po1, po tlevel(1)
predict double n_poa n_pob, po
predict double n_d*, distance
local l_te : variable label n_te
local l_po0 : variable label n_po0
local l_po1 : variable label n_po1
local l_d1 : variable label n_d1
scalar nn_lbl_ok = ("`l_te'" == "treatment effects") & ("`l_po0'" == "potential outcome, t=0") & ("`l_po1'" == "potential outcome, t=1") & ("`l_d1'" == "nearest-neighbor distance using mahalanobis")
quietly summ n_te
scalar nn_pte_m = r(mean)
scalar nn_pte_n = r(N)
quietly summ n_po0
scalar nn_ppo0_m = r(mean)
quietly summ n_po1
scalar nn_ppo1_m = r(mean)
quietly summ n_d1
scalar nn_pd1_m = r(mean)
quietly summ n_d2
scalar nn_pd2_m = r(mean)
tebalance summarize
matrix TB_NN = r(table)
matrix SZ_NN = r(size)
estat summarize
matrix ES_NN = r(stats)
estat vce
matrix EV_NN = r(V)

regress y x1
estimates restore nn_saved
predict double n_te_r, te
quietly summ n_te_r
scalar nn_rest_m = r(mean)

* 4. osample & error codes
use nn_base, clear
capture teffects nnmatch (y x1 x2) (t), cal(0.0001) osample(os_bad)
scalar rc_cal_bad = _rc
quietly summ os_bad
scalar os_bad_sum = r(sum)
local l_os : variable label os_bad
scalar os_lbl_ok = ("`l_os'" == "overlap violation indicator")
drop os_bad

capture teffects nnmatch (y x1 x2) (t), osample(os_ok)
scalar rc_os_ok = _rc
quietly summ os_ok
scalar os_ok_sum = r(sum)
drop os_ok

gen byte em_c = (t == 0 & _n == 2)
capture teffects nnmatch (y x1) (t), atet ematch(em_c)
scalar rc_atet_em_c = _rc
drop em_c

capture teffects nnmatch (y x1 L.x2) (t)
scalar rc_ts_nn = _rc
capture teffects nnmatch (y x1) (t), nn(0)
scalar rc_nn0 = _rc
capture teffects nnmatch (y x1) (t), nn(100)
scalar rc_nnbig = _rc
capture teffects nnmatch (y x1) (t), vce(robust, nn(1))
scalar rc_vnn1 = _rc
capture teffects nnmatch (y x1) (t), control(99)
scalar rc_ctrlbad = _rc
capture teffects nnmatch (y x1) (t), atet control(0) tlevel(0)
scalar rc_eqct = _rc
capture teffects nnmatch (y x1) (t), ate tlevel(1)
scalar rc_atetl = _rc
capture teffects nnmatch (y x1) (t) [aw=fw]
scalar rc_aw = _rc
capture teffects nnmatch (y x1) (t) [pw=fw]
scalar rc_pw = _rc
capture teffects nnmatch (y x1) (t3)
scalar rc_t3 = _rc
capture teffects nnmatch (y x1 x2) (t), metric(matrix badM)
scalar rc_badM = _rc
capture teffects nnmatch (y x1 x2) (t), metric(matrix asymM)
scalar rc_asymM = _rc
capture teffects nnmatch (y x1 x2) (t), metric(matrix dimM)
scalar rc_dimM = _rc
capture teffects nnmatch (y x1) (t), pomeans
scalar rc_pomeans = _rc
capture teffects nnmatch (y x1) (t), dtol(0)
scalar rc_dtol0 = _rc
capture teffects nnmatch (y x1) (t), nn(1) nn(2)
scalar rc_dup_nn = _rc
capture teffects nnmatch (y x1) (t) if _n == 1
scalar rc_n1 = _rc
capture teffects nnmatch (y x1) (t) if _n < 0
scalar rc_n0 = _rc

quietly teffects nnmatch (y x1 x2) (t)
capture predict double pe1, te
scalar rc_pred_nogen = _rc
capture predict double pe2 if _n <= 10, te
scalar rc_pred_if = _rc
capture predict double pe3, ps
scalar rc_pred_ps = _rc

quietly regress y x1
capture teffects
scalar rc_rep_reg = _rc
capture tebalance summarize
scalar rc_tb_reg = _rc
ereturn clear
capture teffects
scalar rc_rep_clr = _rc

* 5. R2 parity regressions: P1-1..P1-5, P2-1..P2-9, and P3 contracts
use nn_base, clear
* P1-1: vce(iid) pairwise differences with nn(3), fw, and biasadj
teffects nnmatch (y x1 x2) (t), vce(iid) nn(3)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar r2_iid3_b = B_TMP[1,1]
scalar r2_iid3_V = V_TMP[1,1]
teffects nnmatch (y x1 x2) (t), vce(iid) nn(3) atet
matrix V_TMP = e(V)
scalar r2_iid3a_V = V_TMP[1,1]
teffects nnmatch (y x1 x2) (t) [fw=fw], vce(iid) nn(3) biasadj(x1 x2)
matrix V_TMP = e(V)
scalar r2_iid3fwba_V = V_TMP[1,1]

* P1-2 & P2-8: collinear & constant matching vars across euclidean/ivariance/matrix + e(mstats)/e(mscale)/no e(caliper)
teffects nnmatch (y x1 x1dup x2) (t), metric(euclidean)
matrix B_TMP = e(b)
scalar r2_col_euc_b = B_TMP[1,1]
teffects nnmatch (y x1 x1dup x2) (t), metric(ivariance) atet
matrix B_TMP = e(b)
matrix MT_IV = e(mstats)
scalar r2_col_ivar_b = B_TMP[1,1]
scalar r2_mstats_iv21 = MT_IV[2,1]
scalar r2_mstats_iv22 = MT_IV[2,2]
teffects nnmatch (y x1 cvar x2) (t), metric(euclidean)
matrix B_TMP = e(b)
scalar r2_const_euc_b = B_TMP[1,1]
matrix M3w = (1, 0, 0 \ 0, 100, 0 \ 0, 0, 1)
teffects nnmatch (y x1 x1dup x2) (t), metric(matrix M3w) cal(10) gen(rmat)
matrix B_TMP = e(b)
matrix MS_M3 = e(mscale)
scalar r2_col_mat_b = B_TMP[1,1]
scalar r2_mscale_22 = MS_M3[2,2]
scalar r2_mscale_33 = MS_M3[3,3]
local nn_scals : e(scalars)
scalar r2_nn_no_cal = (strpos(" `nn_scals' ", " caliper ") == 0)
predict double rmatd*, distance
quietly summ rmatd1
scalar r2_mat_dist_m = r(mean)
drop rmat*

* P1-3 & P2-3 & P2-4 & P2-8: biasadj(FV/interactions) + predict po0/po1 + ATET biasadj control missingness + e(bias_adj)
teffects nnmatch (y x1 x2) (t), biasadj(x1 i.g c.x1#c.x2) gen(rba)
matrix B_TMP = e(b)
matrix BA_ATE = e(bias_adj)
predict double rba_te, te
predict double rba_p*, po
quietly summ rba_te
scalar r2_bafv_b = B_TMP[1,1]
scalar r2_bafv_tem = r(mean)
scalar r2_bafv_te1 = rba_te[1]
scalar r2_bafv_p0_1 = rba_p0[1]
scalar r2_bafv_p1_1 = rba_p1[1]
scalar r2_ba_rows = rowsof(BA_ATE)
scalar r2_ba_11 = BA_ATE[1,1]
scalar r2_ba_21 = BA_ATE[2,1]
drop rba*

teffects nnmatch (y x1 x2) (t), atet biasadj(x1 x2) gen(rbaa)
predict double rbaa_te, te
predict double rbaa_p0, po
predict double rbaa_p1, po tlevel(1)
quietly summ rbaa_te
scalar r2_baa_ten = r(N)
scalar r2_baa_tem = r(mean)
quietly summ rbaa_p0
scalar r2_baa_p0n = r(N)
quietly summ rbaa_p1
scalar r2_baa_p1n = r(N)
drop rbaa*

* P1-4: tebalance summarize, baseline + #bn.g row stripe
teffects nnmatch (y x1 i.g) (t)
tebalance summarize, baseline
matrix TB_BASE = r(table)
local rn_base : rownames TB_BASE
local cn_base : colfullnames TB_BASE
scalar r2_tb_base_cols = ("`cn_base'" == "means:Control means:Treated variance:Control variance:Treated")
scalar r2_tb_base_rows = ("`rn_base'" == "x1 1bn.g 2.g")

* P1-5: relative tie rule (both small-scale and large-scale cases)
preserve
clear
input byte t double x double y
1 0 10
0 1 1
0 -1.000001 3
1 1000000 20
0 1000001 4
0 999999 6
end
teffects nnmatch (y x) (t), vce(iid)
matrix B_TMP = e(b)
scalar r2_tie1_b = B_TMP[1,1]
replace x = 0 in 1
replace x = 1000 in 2
replace x = -1000.00001 in 3
replace x = 50000 in 4
replace x = 51000 in 5
replace x = 49000 in 6
teffects nnmatch (y x) (t), metric(euclidean) vce(iid)
matrix B_TMP = e(b)
scalar r2_tie2_b = B_TMP[1,1]
restore

* P2-1: ematch() with dtolerance()
preserve
clear
input byte t double x double e double y
1 0 1000 10
0 1 1000.0001 1
0 2 1000 3
1 5 2000 20
0 4 2000 4
0 6 2000.0001 6
end
capture teffects nnmatch (y x) (t), metric(euclidean) ematch(e) dtol(1e-5) vce(iid)
scalar r2_em_fail_rc = _rc
teffects nnmatch (y x) (t), metric(euclidean) ematch(e) dtol(1e-4) vce(iid)
matrix B_TMP = e(b)
scalar r2_em_pass_b = B_TMP[1,1]
restore

* P2-2: value labels in control() / tlevel()
preserve
label define r2tl 0 "Control Group" 1 "Treated Group"
label values t r2tl
teffects nnmatch (y x1 x2) (t), atet control("Control Group") tlevel("Treated Group")
matrix B_TMP = e(b)
scalar r2_vlab_b = B_TMP[1,1]
restore

* P2-5: datasignature guard in predict and tebalance
preserve
teffects nnmatch (y x1 x2) (t), gen(rds)
gen double extra_v = _n
replace extra_v = extra_v + 1
capture predict double rds_ok, te
scalar r2_dsig_extra_rc = _rc
replace x1 = x1 + 0.5 in 1
capture predict double rds_bad, te
scalar r2_dsig_pred_rc = _rc
capture tebalance summarize
scalar r2_dsig_tb_rc = _rc
restore

* P2-6: single treated unit in ematch cell under ATET -> r(459) under robust, 0 under iid
preserve
clear
input byte t double x double y byte cell
1 1 10 1
0 1.1 1 1
0 1.2 2 1
1 2 12 2
1 2.1 13 2
0 2.2 3 2
0 2.3 4 2
end
capture teffects nnmatch (y x) (t), atet ematch(cell)
scalar r2_cell_rob_rc = _rc
capture teffects nnmatch (y x) (t), atet ematch(cell) vce(iid)
scalar r2_cell_iid_rc = _rc
restore

* P2-7: atomicity of osample() + existing generate() variable
preserve
gen long atomm1 = 0
capture teffects nnmatch (y x1 x2) (t), gen(atomm) osample(atomos)
scalar r2_atom_rc = _rc
capture confirm variable atomos
scalar r2_atom_no_os = (_rc != 0)
restore

* P2-9 & P3: estat summarize varlist + equation, replay subcmd, by:, far-tail erfc p-value, syntax codes
teffects nnmatch (y x1 x2) (t), atet
estat summarize x1
matrix ES_X1 = r(stats)
scalar r2_es_x1 = ES_X1[1,1]
estat summarize, equation
matrix ES_EQ = r(stats)
local es_eq_rn : rowfullnames ES_EQ
scalar r2_es_eq_ok = ("`es_eq_rn'" == "depvar:y ATET:1.t")
teffects nnmatch, level(90)
scalar r2_rep_sub_lvl = r(level)
capture teffects psmatch, level(90)
scalar r2_rep_wrong_rc = _rc
capture teffects nnmatch (y x1 x2) (t) if tid <= 60 in 1/40
scalar r2_ifin_rc = _rc
capture teffects nnmatch (y x1 x2) (t), metric(matrix)
scalar r2_mat_noname_rc = _rc
capture teffects nnmatch (y x1 x2) (t), vce(iid, nn(3))
scalar r2_iid_nn_rc = _rc
preserve
gen byte bgrp = (_n > 40)
bysort bgrp: teffects nnmatch (y x1 x2) (t)
matrix B_TMP = e(b)
scalar r2_by_b = B_TMP[1,1]
restore

* 7. R3 parity regressions: P1-A, P1-B, P2-1, P2-3, and P3 cleanups
* P1-A: order-independent e(sample)-only datasignature (sort/gsort/keep/set obs/fw mutate/recast/drop)
preserve
teffects nnmatch (y x1 x2) (t) if tid <= 65
gsort -tid
capture tebalance summarize
scalar r3_gsort_tb_rc = _rc
matrix R3_T1 = r(table)
scalar r3_gsort_tb_v = R3_T1[1,2]
keep if e(sample)
capture tebalance summarize
scalar r3_keep_tb_rc = _rc
matrix R3_T2 = r(table)
scalar r3_keep_tb_v = R3_T2[1,2]
set obs 72
capture tebalance summarize
scalar r3_setobs_tb_rc = _rc
matrix R3_T3 = r(table)
scalar r3_setobs_tb_v = R3_T3[1,2]
restore

preserve
teffects nnmatch (y x1 x2) (t), gen(r3m)
sort x1
capture predict double r3_ste, te
scalar r3_gensort_pr_rc = _rc
quietly summ r3_ste
scalar r3_gensort_pr_m = r(mean)
capture tebalance summarize
scalar r3_gensort_tb_rc = _rc
matrix R3_TS = r(table)
scalar r3_gensort_tb_v = R3_TS[1,2]
restore

preserve
teffects nnmatch (y x1 x2) (t), atet gen(r3am)
sort x1
capture tebalance summarize
scalar r3_atet_gs_tb_rc = _rc
matrix R3_ATS = r(table)
matrix R3_ASZ = r(size)
scalar r3_atet_gs_tb_v = R3_ATS[1,2]
scalar r3_atet_gs_sz0 = R3_ASZ[3,2]
restore

preserve
teffects nnmatch (y x1 x2) (t) [fw=fw], gen(r3fm)
replace fw = fw + 1 in 1
capture predict double r3_fbad, te
scalar r3_fwmut_pr_rc = _rc
capture tebalance summarize
scalar r3_fwmut_tb_rc = _rc
restore

preserve
teffects nnmatch (y x1 x2) (t), gen(r3rm)
recast float x1, force
capture predict double r3_rbad, te
scalar r3_recast_pr_rc = _rc
capture tebalance summarize
scalar r3_recast_tb_rc = _rc
restore

preserve
teffects nnmatch (y x1 x2) (t), gen(r3dm)
drop x1
capture tebalance summarize
scalar r3_dropx_tb_rc = _rc
restore

preserve
teffects nnmatch (y x1 x2) (t), gen(r3dm2)
drop x2
capture tebalance summarize
scalar r3_dropx2_tb_rc = _rc
capture predict double r3_d2bad, te
scalar r3_dropx2_pr_rc = _rc
restore

* P1-B: predict double/long po and double distance apply leading type to all vars
preserve
teffects nnmatch (y x1 x2) (t), nn(2) gen(r3tp)
predict double r3_p0 r3_p1, po
local tp0 : type r3_p0
local tp1 : type r3_p1
scalar r3_po_dbl_ok = ("`tp0'" == "double") & ("`tp1'" == "double")
predict long r3_lp0 r3_lp1, po
local tlp0 : type r3_lp0
local tlp1 : type r3_lp1
scalar r3_po_lng_ok = ("`tlp0'" == "long") & ("`tlp1'" == "long")
predict double r3_d1 r3_d2, distance
local td1 : type r3_d1
local td2 : type r3_d2
scalar r3_dist_dbl_ok = ("`td1'" == "double") & ("`td2'" == "double")
restore

* P2-1: additive tie rule below dtolerance() (dtolerance(0.25) binary ladder & dtolerance(0.6))
preserve
clear
set obs 40
gen long id = _n
gen byte t = mod(_n, 2)
gen double x = floor((_n - 1) / 2)
replace x = x + 1e-9 if t == 0 & mod(id, 8) == 0
replace x = x + 1e-7 if t == 0 & mod(id, 8) == 2
replace x = x - 0.5 + 1e-9 if t == 0 & mod(id, 8) == 4
replace x = x - 0.5 if t == 0 & mod(id, 8) == 6
gen double y = x + 2 * t + sin(id)
teffects nnmatch (y x) (t), metric(euclidean) dtolerance(0.6)
matrix B_TMP = e(b)
scalar r3_dt06_b = B_TMP[1,1]
scalar r3_dt06_nnmax = e(k_nnmax)
restore

* P2-3: 1-treated-unit r(459) vs explicit vnn r(198), and fweight vnn clamping
preserve
clear
set obs 10
gen byte t = (_n == 1)
gen double x1 = sin(_n)
gen double y = _n + 2 * t
capture teffects nnmatch (y x1) (t)
scalar r3_1t_ate_rc = _rc
capture teffects nnmatch (y x1) (t), atet
scalar r3_1t_atet_rc = _rc
capture teffects nnmatch (y x1) (t), vce(robust, nn(2))
scalar r3_1t_expv_rc = _rc
restore

preserve
clear
input byte t double x1 double y byte w
0 1.0 10.0 2
0 2.0 13.0 2
1 1.2 15.0 2
1 2.5 21.0 2
end
capture teffects nnmatch (y x1) (t) [fw=w], vce(robust, nn(4))
scalar r3_fw22_ate_rc = _rc
matrix V_TMP = e(V)
scalar r3_fw22_ate_V = V_TMP[1,1]
capture teffects nnmatch (y x1) (t) [fw=w], atet vce(robust, nn(4))
scalar r3_fw22_atet_rc = _rc
matrix V_TMP = e(V)
scalar r3_fw22_atet_V = V_TMP[1,1]
replace w = 3 in 1
replace w = 1 in 2
capture teffects nnmatch (y x1) (t) [fw=w], vce(robust, nn(4))
scalar r3_fw31_rc = _rc
restore

* P3 cleanups: by: replay r(190), weight:_weight, control("7")/control(7.0), ovar==tvar, FV/const, level(), ATET k_nnmax, #bn.
preserve
teffects nnmatch (y x1 x2) (t) [fw=fw]
estat summarize, equation
matrix ES_FW = r(stats)
local es_fw_rn : rowfullnames ES_FW
scalar r3_es_fw_ok = ("`es_fw_rn'" == "depvar:y ATE:1.t weight:_weight")
gen byte g2 = 1 + mod(_n, 2)
capture by g2, sort: teffects
scalar r3_by_rep_rc = _rc
capture by g2: teffects nnmatch
scalar r3_by_nnrep_rc = _rc
gen byte t7 = cond(t == 1, 9, 7)
capture teffects nnmatch (y x1 x2) (t7), control("7")
scalar r3_ctrl_q7_rc = _rc
capture teffects nnmatch (y x1 x2) (t7), control(7.0)
scalar r3_ctrl_70_rc = _rc
capture teffects nnmatch (y x1 x2) (y)
scalar r3_ot_same_rc = _rc
capture teffects nnmatch (i.g x1) (t)
scalar r3_fv_ovar_rc = _rc
capture teffects nnmatch (y x1) (i.t)
scalar r3_fv_tvar_rc = _rc
capture teffects nnmatch (y cvar) (t)
scalar r3_const_m_rc = _rc
capture teffects nnmatch (y x1 x2) (t), level(90) level(95)
scalar r3_lvl_9095_rc = _rc
capture teffects nnmatch (y x1 x2) (t), level(95) level(90)
scalar r3_lvl_9590_rc = _rc
capture teffects nnmatch (y x1 x2) (t), level(90) level(90)
scalar r3_lvl_9090_rc = _rc
gen byte g1 = 1 + mod(_n, 3)
teffects nnmatch (y x1 ib2.g1 i.g2) (t)
tebalance summarize
matrix TB_BN1 = r(table)
local rn_bn1 : rownames TB_BN1
scalar r3_bn1_ok = ("`rn_bn1'" == "x1 1bn.g1 3.g1 2.g2")
teffects nnmatch (y x1 i.g1##i.g2) (t)
tebalance summarize
matrix TB_BN2 = r(table)
local rn_bn2 : rownames TB_BN2
scalar r3_bn2_ok = ("`rn_bn2'" == "x1 2bn.g1 3.g1 2.g2 2bn.g1#2.g2 3.g1#2.g2")
restore

preserve
clear
input byte t double x double y
1 0.0 10
1 2.0 12
0 0.1 1
0 1.9 2
0 1.0 3
end
teffects nnmatch (y x) (t), atet metric(euclidean) vce(iid)
scalar r3_atet_knnmax = e(k_nnmax)
restore

* 8. R4 parity regressions: P1 [fw=<expr>], P2-A caliper+robust, P2-C biasadj collinear/tiny, P3 rc
* P1: expression fweights ([fw=fw+1], [fw=2], [fw=int(fw)], [fw=(fw)]) + predict/tebalance + datasig mutation
preserve
teffects nnmatch (y x1 x2) (t) [fw=fw+1], gen(r4fm)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar r4_fwadd_b = B_TMP[1,1]
scalar r4_fwadd_V = V_TMP[1,1]
tebalance summarize
matrix R4_TB = r(table)
scalar r4_fwadd_tb = R4_TB[1,2]
predict double r4_fwp, te
quietly summ r4_fwp
scalar r4_fwadd_pr = r(mean)
replace fw = fw + 1 in 1
capture predict double r4_fwbad, te
scalar r4_fwmut_pr_rc = _rc
capture tebalance summarize
scalar r4_fwmut_tb_rc = _rc
restore

preserve
teffects nnmatch (y x1 x2) (t) [fw=2]
matrix B_TMP = e(b)
scalar r4_fwc2_b = B_TMP[1,1]
capture tebalance summarize
scalar r4_fwc2_tb_rc = _rc
teffects nnmatch (y x1 x2) (t) [fw=int(fw)], atet
matrix B_TMP = e(b)
scalar r4_fwint_b = B_TMP[1,1]
teffects nnmatch (y x1 x2) (t) [fw=(fw)]
capture tebalance summarize
scalar r4_fwpar_tb_rc = _rc
restore

* P2-A: caliper() applied to robust-variance same-arm neighbors (ATE & ATET)
preserve
clear
input id t x y
1 1 0    3.1
2 1 0.1  2.9
3 1 5    7.4
4 0 0.05 1.2
5 0 0.15 1.0
6 0 5.1  5.3
7 0 5.2  5.6
end
capture teffects nnmatch (y x) (t), metric(euclidean) caliper(1) osample(r4os1)
scalar r4_cal1_rob_rc = _rc
quietly summ r4os1
scalar r4_cal1_rob_sum = r(sum)
capture teffects nnmatch (y x) (t), metric(euclidean) caliper(5) osample(r4os2)
scalar r4_cal5_rob_rc = _rc
quietly summ r4os2
scalar r4_cal5_rob_sum = r(sum)
scalar r4_cal5_rob_id4 = r4os2[4]
scalar r4_cal5_rob_id7 = r4os2[7]
capture teffects nnmatch (y x) (t), atet metric(euclidean) caliper(5) osample(r4os3)
scalar r4_cal5_atet_rc = _rc
quietly summ r4os3
scalar r4_cal5_atet_sum = r(sum)
capture teffects nnmatch (y x) (t), metric(euclidean) caliper(1) vce(iid)
scalar r4_cal1_iid_rc = _rc
restore

* P2-C: biasadj() arm-constant/collinear omission & matched-subsample rank deficiency
preserve
gen byte dz = (x1 > 0.2) & !t
teffects nnmatch (y x1 x2) (t), biasadj(x1 dz) gen(r4bm)
matrix B_TMP = e(b)
matrix BA_TMP = e(bias_adj)
local cn_dz : colnames BA_TMP
scalar r4_badz_ate_b = B_TMP[1,1]
scalar r4_badz_ate_cn = ("`cn_dz'" == "x1 o.dz")
predict double r4_bp, te
quietly summ r4_bp
scalar r4_badz_ate_pr = r(mean)
teffects nnmatch (y x1 x2) (t), atet biasadj(x1 dz)
matrix B_TMP = e(b)
scalar r4_badz_atet_b = B_TMP[1,1]
teffects nnmatch (y x1 x2) (t), biasadj(x1 x1dup)
matrix BA_TMP = e(bias_adj)
local cn_col : colnames BA_TMP
scalar r4_bacol_cn = ("`cn_col'" == "x1 o.x1dup")
scalar r4_bacol_b1 = BA_TMP[1,1]
scalar r4_bacol_b2 = BA_TMP[1,2]
restore

preserve
clear
input byte t double xm double x1 double x2 double y
1 0.0  1.0  2.0 10.0
1 0.1  1.2  2.5 11.0
1 0.2  1.4  1.8 12.0
1 0.3  1.6  3.1 13.0
0 0.05 1.1  2.1  1.0
0 0.25 1.5  2.9  3.0
0 50.0 9.0  1.0  8.0
0 60.0 2.0 11.0  9.0
end
teffects nnmatch (y xm) (t), atet metric(euclidean) biasadj(x1 x2) vce(iid) gen(r4tm)
matrix B_TMP = e(b)
matrix BA_TMP = e(bias_adj)
scalar r4_batiny_b = B_TMP[1,1]
scalar r4_batiny_ba1 = BA_TMP[1,1]
scalar r4_batiny_ba2 = BA_TMP[1,2]
predict double r4_tp, te
quietly summ r4_tp
scalar r4_batiny_pr = r(mean)
restore

* P3 rc cleanups: (t x1) (t) -> r(198), 3rd level() -> r(198)
capture teffects nnmatch (t x1) (t)
scalar r4_tt_nn_rc = _rc
capture teffects nnmatch (y x1 x2) (t), level(80) level(95) level(95)
scalar r4_lvl3_rc = _rc

* 9. R5 parity regressions: staged caliper osample (P1-1), fweight caliper clamp + V (P1-2),
*    ematch/small-arm osample, [fw=<expr>] evaluated-weight datasignature, and error order
* P1-1: Mixed Stage-1 + Stage-2 violations -> osample() flags ONLY Stage-1 violators
use nn_base, clear
capture teffects nnmatch (y x1 x2) (t), metric(euclidean) caliper(0.45) osample(r5_os_rob)
scalar r5_mix_rob_rc = _rc
quietly summ r5_os_rob
scalar r5_mix_rob_sum = r(sum)
capture teffects nnmatch (y x1 x2) (t), metric(euclidean) caliper(0.45) osample(r5_os_iid) vce(iid)
scalar r5_mix_iid_rc = _rc
quietly summ r5_os_iid
scalar r5_mix_iid_sum = r(sum)
gen byte r5_mix_diff = (r5_os_rob != r5_os_iid)
quietly summ r5_mix_diff
scalar r5_mix_same = (r(sum) == 0)

* P1-2: Fweight same-arm caliper clamp (w=2 passes vnn=2 & restricts robust V; w=1 fails)
preserve
clear
input byte t double x double y byte w1 byte w2 byte w3
1 0.0  3.1 1 2 3
1 3.0  2.9 1 1 1
1 3.1  3.4 1 1 1
1 3.2  3.0 1 1 1
0 0.05 1.2 1 1 1
0 0.10 1.0 1 1 1
0 0.15 1.4 1 1 1
0 3.05 5.3 1 1 1
0 3.15 5.6 1 1 1
0 3.25 5.1 1 1 1
end
capture teffects nnmatch (y x) (t) [fw=w1], metric(euclidean) caliper(1) osample(r5_fw1)
scalar r5_fw1_v2_rc = _rc
quietly summ r5_fw1
scalar r5_fw1_v2_sum = r(sum)
capture teffects nnmatch (y x) (t) [fw=w2], metric(euclidean) caliper(1) osample(r5_fw2)
scalar r5_fw2_v2_rc = _rc
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar r5_fw2_v2_b = B_TMP[1,1]
scalar r5_fw2_v2_V = V_TMP[1,1]
teffects nnmatch (y x) (t) [fw=w2], metric(euclidean)
matrix V_TMP = e(V)
scalar r5_fw2_nc_V = V_TMP[1,1]
capture teffects nnmatch (y x) (t) [fw=w2], atet metric(euclidean) caliper(1) osample(r5_fw2a)
scalar r5_fw2_atet_rc = _rc
matrix V_TMP = e(V)
scalar r5_fw2_atet_V = V_TMP[1,1]
capture teffects nnmatch (y x) (t) [fw=w3], metric(euclidean) caliper(1) vce(robust, nn(3)) osample(r5_fw3)
scalar r5_fw3_v3_rc = _rc
quietly summ r5_fw3
scalar r5_fw3_v3_sum = r(sum)
scalar r5_fw3_v3_r1 = r5_fw3[1]
restore

* ematch same-arm failure without caliper populates osample()
preserve
clear
input byte t double x double y byte g
1 0.0 3.0 1
1 0.1 3.1 1
1 0.2 3.2 2
1 0.3 3.3 2
1 0.4 3.4 2
0 0.0 1.0 1
0 0.1 1.1 1
0 0.2 1.2 1
0 0.3 1.3 2
0 0.4 1.4 2
0 0.5 1.5 2
end
capture teffects nnmatch (y x) (t), ematch(g) osample(r5_emos)
scalar r5_em_nocal_rc = _rc
quietly summ r5_emos
scalar r5_em_nocal_sum = r(sum)
restore

* P3-2: [fw=<expr>] datasignature signs evaluated weights (not expression var types / unused vars)
use nn_base, clear
scalar r5_sk = 1
preserve
quietly teffects nnmatch (y x1 x2) (t) [fw=fw*2], gen(r5m)
recast long fw
capture tebalance summarize
scalar r5_ds_recast_tb = _rc
capture predict double r5_p, te
scalar r5_ds_recast_pr = _rc
restore
preserve
quietly teffects nnmatch (y x1 x2) (t) [fw=cond(g==0,2,1)], gen(r5m)
replace g = 2 if g == 1
capture tebalance summarize
scalar r5_ds_cond_tb = _rc
restore
preserve
quietly teffects nnmatch (y x1 x2) (t) [fw=fw+r5_sk], gen(r5m)
scalar r5_sk = 2
capture tebalance summarize
scalar r5_ds_sk_tb = _rc
scalar r5_sk = 1
restore

* P3-3: 4-level tvar checked before ate+tlevel error
capture teffects nnmatch (t3 x1) (t3), control(0) tlevel(1)
scalar r5_t3_tl_rc = _rc
capture teffects nnmatch (t x1) (t), control(0) tlevel(1)
scalar r5_t2_tl_rc = _rc

* R6 P3-1: fewer than 4 rows -> r(2001) regardless of vce(iid) or fweights
preserve
clear
input byte t double x double y byte w
1 0.2 3.1 4
1 0.7 2.9 4
0 0.4 1.2 4
end
capture teffects nnmatch (y x) (t), metric(euclidean) vce(iid)
scalar r6_nn_n3_iid = _rc
capture teffects nnmatch (y x) (t) [fw=w], metric(euclidean)
scalar r6_nn_n3_fw = _rc
restore

matrix R5_NN = (r5_mix_rob_rc, r5_mix_rob_sum, r5_mix_iid_rc, r5_mix_iid_sum, r5_mix_same, ///
    r5_fw1_v2_rc, r5_fw1_v2_sum, r5_fw2_v2_rc, r5_fw2_v2_b, r5_fw2_v2_V, r5_fw2_nc_V, ///
    r5_fw2_atet_rc, r5_fw2_atet_V, r5_fw3_v3_rc, r5_fw3_v3_sum, r5_fw3_v3_r1, ///
    r5_em_nocal_rc, r5_em_nocal_sum, r5_ds_recast_tb, r5_ds_recast_pr, ///
    r5_ds_cond_tb, r5_ds_sk_tb, r5_t3_tl_rc, r5_t2_tl_rc, r6_nn_n3_iid, r6_nn_n3_fw)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m6_teffects_nnmatch", script)
        .tolerances(1e-7, 1e-6)
        .require_scalars(scalars(&[
            "nn1_chg",
            "nn1_b",
            "nn1_V",
            "nn1_N",
            "nn1_Nobs",
            "nn1_n0",
            "nn1_n1",
            "nn1_nnmin",
            "nn1_nnmax",
            "nn1_krob",
            "nn1_ll",
            "nn1_ul",
            "nn1_p",
            "nn_atet3_b",
            "nn_atet3_V",
            "nn_ivar_b",
            "nn_ivar_V",
            "nn_euc_b",
            "nn_euc_V",
            "nn_mat_b",
            "nn_mat_V",
            "nn_em_b",
            "nn_em_V",
            "nn_ematet_b",
            "nn_ematet_V",
            "nn_ba_b",
            "nn_ba_V",
            "nn_baatet_b",
            "nn_baatet_V",
            "nn_bafw_b",
            "nn_bafw_V",
            "nn_bafw_N",
            "nn_fwv3_b",
            "nn_fwv3_V",
            "nn_fwv3_nnmin",
            "nn_fwv3_nnmax",
            "nn_iid_b",
            "nn_iid_V",
            "nn_iid_krob",
            "nn_iida_b",
            "nn_iida_V",
            "nn_t12_b",
            "nn_t12_V",
            "nn_t12_ctrl",
            "nn_t12_trt",
            "nn_fv_b",
            "nn_fv_V",
            "nn_col_b",
            "nn_col_V",
            "nn_z_b",
            "nn_z_se_m",
            "nn_z_p_m",
            "nn_lvl80_fit",
            "nn_lvl80_rep",
            "nn_lvl90_rep",
            "nn_lvl90_ll",
            "nn_lbl_ok",
            "nn_pte_m",
            "nn_pte_n",
            "nn_ppo0_m",
            "nn_ppo1_m",
            "nn_pd1_m",
            "nn_pd2_m",
            "nn_rest_m",
            "rc_cal_bad",
            "os_bad_sum",
            "os_lbl_ok",
            "rc_os_ok",
            "os_ok_sum",
            "rc_atet_em_c",
            "rc_ts_nn",
            "rc_nn0",
            "rc_nnbig",
            "rc_vnn1",
            "rc_ctrlbad",
            "rc_eqct",
            "rc_atetl",
            "rc_aw",
            "rc_pw",
            "rc_t3",
            "rc_badM",
            "rc_asymM",
            "rc_dimM",
            "rc_pomeans",
            "rc_dtol0",
            "rc_dup_nn",
            "rc_n1",
            "rc_n0",
            "rc_pred_nogen",
            "rc_pred_if",
            "rc_pred_ps",
            "rc_rep_reg",
            "rc_tb_reg",
            "rc_rep_clr",
            "r2_iid3_b",
            "r2_iid3_V",
            "r2_iid3a_V",
            "r2_iid3fwba_V",
            "r2_col_euc_b",
            "r2_col_ivar_b",
            "r2_mstats_iv21",
            "r2_mstats_iv22",
            "r2_const_euc_b",
            "r2_col_mat_b",
            "r2_mscale_22",
            "r2_mscale_33",
            "r2_nn_no_cal",
            "r2_mat_dist_m",
            "r2_bafv_b",
            "r2_bafv_tem",
            "r2_bafv_te1",
            "r2_bafv_p0_1",
            "r2_bafv_p1_1",
            "r2_ba_rows",
            "r2_ba_11",
            "r2_ba_21",
            "r2_baa_ten",
            "r2_baa_tem",
            "r2_baa_p0n",
            "r2_baa_p1n",
            "r2_tb_base_cols",
            "r2_tb_base_rows",
            "r2_tie1_b",
            "r2_tie2_b",
            "r2_em_fail_rc",
            "r2_em_pass_b",
            "r2_vlab_b",
            "r2_dsig_extra_rc",
            "r2_dsig_pred_rc",
            "r2_dsig_tb_rc",
            "r2_cell_rob_rc",
            "r2_cell_iid_rc",
            "r2_atom_rc",
            "r2_atom_no_os",
            "r2_es_x1",
            "r2_es_eq_ok",
            "r2_rep_sub_lvl",
            "r2_rep_wrong_rc",
            "r2_ifin_rc",
            "r2_mat_noname_rc",
            "r2_iid_nn_rc",
            "r2_by_b",
            "r3_gsort_tb_rc",
            "r3_gsort_tb_v",
            "r3_keep_tb_rc",
            "r3_keep_tb_v",
            "r3_setobs_tb_rc",
            "r3_setobs_tb_v",
            "r3_gensort_pr_rc",
            "r3_gensort_pr_m",
            "r3_gensort_tb_rc",
            "r3_gensort_tb_v",
            "r3_atet_gs_tb_rc",
            "r3_atet_gs_tb_v",
            "r3_atet_gs_sz0",
            "r3_fwmut_pr_rc",
            "r3_fwmut_tb_rc",
            "r3_recast_pr_rc",
            "r3_recast_tb_rc",
            "r3_dropx_tb_rc",
            "r3_dropx2_tb_rc",
            "r3_dropx2_pr_rc",
            "r3_po_dbl_ok",
            "r3_po_lng_ok",
            "r3_dist_dbl_ok",
            "r3_dt06_b",
            "r3_dt06_nnmax",
            "r3_1t_ate_rc",
            "r3_1t_atet_rc",
            "r3_1t_expv_rc",
            "r3_fw22_ate_rc",
            "r3_fw22_ate_V",
            "r3_fw22_atet_rc",
            "r3_fw22_atet_V",
            "r3_fw31_rc",
            "r3_es_fw_ok",
            "r3_by_rep_rc",
            "r3_by_nnrep_rc",
            "r3_ctrl_q7_rc",
            "r3_ctrl_70_rc",
            "r3_ot_same_rc",
            "r3_fv_ovar_rc",
            "r3_fv_tvar_rc",
            "r3_const_m_rc",
            "r3_lvl_9095_rc",
            "r3_lvl_9590_rc",
            "r3_lvl_9090_rc",
            "r3_bn1_ok",
            "r3_bn2_ok",
            "r3_atet_knnmax",
            "r4_fwadd_b",
            "r4_fwadd_V",
            "r4_fwadd_tb",
            "r4_fwadd_pr",
            "r4_fwmut_pr_rc",
            "r4_fwmut_tb_rc",
            "r4_fwc2_b",
            "r4_fwc2_tb_rc",
            "r4_fwint_b",
            "r4_fwpar_tb_rc",
            "r4_cal1_rob_rc",
            "r4_cal1_rob_sum",
            "r4_cal5_rob_rc",
            "r4_cal5_rob_sum",
            "r4_cal5_rob_id4",
            "r4_cal5_rob_id7",
            "r4_cal5_atet_rc",
            "r4_cal5_atet_sum",
            "r4_cal1_iid_rc",
            "r4_badz_ate_b",
            "r4_badz_ate_cn",
            "r4_badz_ate_pr",
            "r4_badz_atet_b",
            "r4_bacol_cn",
            "r4_bacol_b1",
            "r4_bacol_b2",
            "r4_batiny_b",
            "r4_batiny_ba1",
            "r4_batiny_ba2",
            "r4_batiny_pr",
            "r4_tt_nn_rc",
            "r4_lvl3_rc",
        ]))
        .require_matrices(matrices(&[
            "TB_NN", "SZ_NN", "ES_NN", "EV_NN", "TB_BASE", "R5_NN",
        ]));
    run(&case);
}

#[test]
fn wave2f_m6_teffects_psmatch_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 80
gen int tid = _n
tsset tid
gen double x1 = sin(_n * 0.71) + 0.3 * cos(_n * 1.13)
gen double x2 = cos(_n * 0.53) - 0.2 * sin(_n * 1.91)
gen byte g = mod(_n, 3)
gen double z = 0.2 + 0.8 * x1 - 0.5 * x2
gen byte t = (z + 0.9 * sin(_n * 2.37)) > 0
gen byte t12 = t + 1
gen double y = 1.5 + 1.2 * x1 - 0.7 * x2 + 2.0 * t + 0.8 * t * x1 + 0.4 * g + sin(_n * 3.17)
gen int fw = 1 + mod(_n, 3)
gen double cvar = 5.0
gen double x1dup = 2.0 * x1
gen byte t3 = mod(_n, 3)
save ps_base, replace

* 1. Core ATE / ATET / logit / probit / nn / vce(robust) / vce(iid) / fw
use ps_base, clear
teffects psmatch (y) (t x1 x2)
scalar ps1_chg = c(changed)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
matrix RT_TMP = r(table)
scalar ps1_b = B_TMP[1,1]
scalar ps1_V = V_TMP[1,1]
scalar ps1_N = e(N)
scalar ps1_nnmin = e(k_nnmin)
scalar ps1_nnmax = e(k_nnmax)
scalar ps1_krob = e(k_robust)
scalar ps1_cons = e(conserv_se)
scalar ps1_ll = RT_TMP[5,1]
scalar ps1_ul = RT_TMP[6,1]

teffects psmatch (y) (t x1 x2), atet
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_atet_b = B_TMP[1,1]
scalar ps_atet_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2, probit)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_prob_b = B_TMP[1,1]
scalar ps_prob_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2, probit), atet
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_probatet_b = B_TMP[1,1]
scalar ps_probatet_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2), nn(3) vce(robust, nn(3))
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_nn3_b = B_TMP[1,1]
scalar ps_nn3_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2), atet nn(3) vce(robust, nn(4))
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_atet34_b = B_TMP[1,1]
scalar ps_atet34_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2), vce(iid)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_iid_b = B_TMP[1,1]
scalar ps_iid_V = V_TMP[1,1]
scalar ps_iid_krob = e(k_robust)

teffects psmatch (y) (t x1 x2), atet vce(iid)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_iida_b = B_TMP[1,1]
scalar ps_iida_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2) [fw=fw]
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_fw_b = B_TMP[1,1]
scalar ps_fw_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2, probit) [fw=fw], atet nn(2) vce(robust, nn(3))
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_fwpa_b = B_TMP[1,1]
scalar ps_fwpa_V = V_TMP[1,1]
scalar ps_fwpa_nnmin = e(k_nnmin)
scalar ps_fwpa_nnmax = e(k_nnmax)

* 2. Non-0/1 levels, factor variables, collinearity, replay
teffects psmatch (y) (t12 x1 x2), atet control(2) tlevel(1)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_t12_b = B_TMP[1,1]
scalar ps_t12_V = V_TMP[1,1]

teffects psmatch (y) (t x1 i.g)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_fv_b = B_TMP[1,1]
scalar ps_fv_V = V_TMP[1,1]

teffects psmatch (y) (t x1 i.g), atet
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_fva_b = B_TMP[1,1]
scalar ps_fva_V = V_TMP[1,1]

teffects psmatch (y) (t x1 x2 cvar x1dup)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar ps_col_b = B_TMP[1,1]
scalar ps_col_V = V_TMP[1,1]

* 3. generate() + predict (te, po, ps, distance + labels) + tebalance + estat
use ps_base, clear
teffects psmatch (y) (t x1 x2) if _n <= 60, atet nn(2) gen(psm)
predict double p_te, te
predict double p_po0, po
predict double p_po1, po tlevel(1)
predict double p_ps0, ps
predict double p_ps1, ps tlevel(1)
predict double p_psa p_psb, ps
predict double p_d*, distance
local l_te : variable label p_te
local l_po0 : variable label p_po0
local l_ps0 : variable label p_ps0
local l_ps1 : variable label p_ps1
local l_d1 : variable label p_d1
scalar ps_lbl_ok = ("`l_te'" == "treatment effects") & ("`l_po0'" == "potential outcome, t=0") & ("`l_ps0'" == "propensity score, t=0") & ("`l_ps1'" == "propensity score, t=1") & ("`l_d1'" == "nearest-neighbor distance using propensity score")
quietly summ p_te
scalar ps_pte_m = r(mean)
scalar ps_pte_n = r(N)
quietly summ p_po0
scalar ps_ppo0_m = r(mean)
quietly summ p_po1
scalar ps_ppo1_m = r(mean)
quietly summ p_ps0
scalar ps_pps0_m = r(mean)
quietly summ p_ps1
scalar ps_pps1_m = r(mean)
quietly summ p_d1
scalar ps_pd1_m = r(mean)
tebalance summarize
matrix TB_PS = r(table)
matrix SZ_PS = r(size)
estat summarize
matrix ES_PS = r(stats)

* 4. conserv_se=1 fallback (both ATE and ATET on N=14)
clear
set obs 14
gen double x1 = (_n - 7.5)/3.0 + 0.05*sin(_n*3.7)
gen double x2 = cos(_n * 1.9) + 0.1*sin(_n*5.1)
gen byte t = inlist(_n, 3, 5, 7, 8, 10, 12, 14)
gen double y1 = t * (sin(_n*2.3) + 0.7*x2)
teffects psmatch (y1) (t x1 x2), atet nn(1) vce(robust, nn(2))
matrix V_TMP = e(V)
scalar cons_atet_V = V_TMP[1,1]
scalar cons_atet_fl = e(conserv_se)
teffects psmatch (y1) (t x1 x2), ate nn(1) vce(robust, nn(2))
matrix V_TMP = e(V)
scalar cons_ate_V = V_TMP[1,1]
scalar cons_ate_fl = e(conserv_se)

* 5. pstolerance asymmetric ATE vs ATET + error codes
clear
set obs 30
gen double x1 = _n - 15
replace x1 = -100 if _n == 1
gen byte t = (_n > 15)
replace t = 1 if _n == 10
replace t = 0 if _n == 20
gen double y = x1 + t
capture teffects psmatch (y) (t x1), atet pstol(1e-5)
scalar rc_atet_lowp = _rc
capture teffects psmatch (y) (t x1), ate pstol(1e-5)
scalar rc_ate_lowp = _rc

use ps_base, clear
capture teffects psmatch (y) (t x1 L.x2)
scalar rc_ts_ps = _rc
capture teffects psmatch (y) (t x1, logit probit)
scalar rc_lp = _rc
capture teffects psmatch (y) (t x1, logit logit)
scalar rc_ll = _rc
capture teffects psmatch (y) (t x1), pstol(-0.1)
scalar rc_pstol_neg = _rc
capture teffects psmatch (y) (t x1), pstol(0)
scalar rc_pstol_0 = _rc
capture teffects psmatch (y) (t x1), pstol(0.5)
scalar rc_pstol_half = _rc
capture teffects psmatch (y) (t3 x1)
scalar rc_ps_t3 = _rc
capture teffects psmatch (y) (t x1), pomeans
scalar rc_ps_pom = _rc

* 6. R2 parity regressions: P1-1, P1-4, P1-5, P2-2, P2-3, P2-5, P2-6, P2-8, P2-9, P3
use ps_base, clear
* P1-1: vce(iid) nn(3) ATE/ATET + fw
teffects psmatch (y) (t x1 x2), vce(iid) nn(3)
matrix V_TMP = e(V)
scalar r2_psiid3_V = V_TMP[1,1]
teffects psmatch (y) (t x1 x2), vce(iid) nn(3) atet
matrix V_TMP = e(V)
scalar r2_psiid3a_V = V_TMP[1,1]
teffects psmatch (y) (t x1 x2) [fw=fw], vce(iid) nn(3) atet
matrix V_TMP = e(V)
scalar r2_psiid3fwa_V = V_TMP[1,1]

* P2-8: e(bps) and e(Vps) matrices + P1-4 baseline + P2-9 estat summarize equation
teffects psmatch (y) (t x1 x2), gen(rps)
matrix BPS_PS = e(bps)
matrix VPS_PS = e(Vps)
tebalance summarize, baseline
matrix TB_PS_BASE = r(table)
estat summarize, equation
matrix ES_PSEQ = r(stats)
local ps_eq_rn : rowfullnames ES_PSEQ
scalar r2_ps_eq_ok = ("`ps_eq_rn'" == "depvar:y ATE:1.t")
* P2-3 & P3: predict po*, double (a b), double a b types, datasignature guard
predict double rps_p*, po
quietly summ rps_p0
scalar r2_ps_p0_m = r(mean)
quietly summ rps_p1
scalar r2_ps_p1_m = r(mean)
predict double (rps_qa rps_qb), po
local tqa : type rps_qa
local tqb : type rps_qb
scalar r2_ps_parens_ok = ("`tqa'" == "double") & ("`tqb'" == "double")
predict double rps_sa rps_sb, ps
local tsa : type rps_sa
local tsb : type rps_sb
scalar r2_ps_types_ok = ("`tsa'" == "double") & ("`tsb'" == "float")
replace x1 = x1 + 1 in 1
capture predict double rps_bad, te
scalar r2_ps_dsig_rc = _rc

* P1-5: strong-selection psmatch exact tie rule (n=600, pstol(1e-9))
preserve
clear
set obs 600
gen double sx1 = sin(_n * 0.71) + 0.5 * cos(_n * 1.37)
gen double sx2 = cos(_n * 0.53) - 0.3 * sin(_n * 2.11)
gen byte st = (2.5 * sx1 - 1.8 * sx2 + 1.2 * sin(_n * 3.7)) > 0
gen double sy = 1 + 1.5 * sx1 - 0.8 * sx2 + 1.5 * st + 0.5 * sin(_n * 5.3)
teffects psmatch (sy) (st sx1 sx2), pstol(1e-9)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar r2_ps600_b = B_TMP[1,1]
scalar r2_ps600_V = V_TMP[1,1]
scalar r2_ps600_nnmax = e(k_nnmax)
teffects psmatch (sy) (st sx1 sx2), atet pstol(1e-9)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar r2_ps600a_b = B_TMP[1,1]
scalar r2_ps600a_V = V_TMP[1,1]
restore

* P2-2: value labels + P2-6 small arm + P3 separation / perfect predictor without osample
use ps_base, clear
label define pslbl 0 "Ctl" 1 "Trt"
label values t pslbl
teffects psmatch (y) (t x1 x2), atet control(Ctl) tlevel(Trt)
matrix B_TMP = e(b)
scalar r2_ps_vlab_b = B_TMP[1,1]

gen byte perf_d = (t == 1 & _n <= 10)
capture teffects psmatch (y) (t x1 perf_d), osample(ps_perf_os)
scalar r2_ps_perf_rc = _rc
capture confirm variable ps_perf_os
scalar r2_ps_perf_noos = (_rc != 0)
gen byte tsep = (x1 > 0)
capture teffects psmatch (y) (tsep x1)
scalar r2_ps_fsep_rc = _rc

preserve
clear
input byte t double x double y
1 1 10
1 2 12
0 1.5 1
0 2.5 2
0 3.5 3
0 4.5 4
end
capture teffects psmatch (y) (t x)
scalar r2_ps_2arm_rob = _rc
capture teffects psmatch (y) (t x), vce(iid)
scalar r2_ps_2arm_iid = _rc
restore

* 7. R3 parity regressions: P1-A, P1-B, P2-3, and P3 cleanups
use ps_base, clear
preserve
teffects psmatch (y) (t x1 x2) if tid <= 65
sort x2
capture tebalance summarize
scalar r3_ps_sort_rc = _rc
matrix R3_PST1 = r(table)
scalar r3_ps_sort_v = R3_PST1[1,2]
drop in 70/80
capture tebalance summarize
scalar r3_ps_droos_rc = _rc
keep if e(sample)
capture tebalance summarize
scalar r3_ps_keep_rc = _rc
set obs 72
capture tebalance summarize
scalar r3_ps_setobs_rc = _rc
restore

preserve
teffects psmatch (y) (t x1 x2), nn(2) gen(r3pm)
predict double r3_poa r3_pob, po
local tpoa : type r3_poa
local tpob : type r3_pob
scalar r3_ps_po_dbl = ("`tpoa'" == "double") & ("`tpob'" == "double")
predict double r3_da r3_db, distance
local tda : type r3_da
local tdb : type r3_db
scalar r3_ps_dist_dbl = ("`tda'" == "double") & ("`tdb'" == "double")
predict double r3_psa r3_psb, ps
local tpsa : type r3_psa
local tpsb : type r3_psb
scalar r3_ps_ps_mix = ("`tpsa'" == "double") & ("`tpsb'" == "float")
predict double (r3_psc r3_psd), ps
local tpsc : type r3_psc
local tpsd : type r3_psd
scalar r3_ps_ps_par = ("`tpsc'" == "double") & ("`tpsd'" == "double")
capture predict r3_ptl, po tl(1)
scalar r3_ps_tl_rc = _rc
capture predict r3_pdup, te te
scalar r3_ps_dupte_rc = _rc
capture predict r3_pconf, te po
scalar r3_ps_conf_rc = _rc
capture predict r3_pup, PO
scalar r3_ps_uppo_rc = _rc
capture predict r3_pdtl, po tlevel(1) tlevel(0)
scalar r3_ps_duptl_rc = _rc
restore

capture teffects psmatch (y) (y x1 x2)
scalar r3_ps_ot_same_rc = _rc

preserve
clear
set obs 10
gen byte t = (_n == 1)
gen double x1 = sin(_n)
gen double y = _n + 2 * t
capture teffects psmatch (y) (t x1)
scalar r3_ps_1t_ate_rc = _rc
capture teffects psmatch (y) (t x1), atet
scalar r3_ps_1t_atet_rc = _rc
restore

preserve
clear
input byte t double x1 double y byte w
0 1.0 10.0 2
0 2.0 13.0 2
1 1.2 15.0 2
1 2.5 21.0 2
end
capture teffects psmatch (y) (t x1) [fw=w], vce(robust, nn(4))
scalar r3_ps_fw22_ate_rc = _rc
matrix V_TMP = e(V)
scalar r3_ps_fw22_ate_V = V_TMP[1,1]
capture teffects psmatch (y) (t x1) [fw=w], atet vce(robust, nn(4))
scalar r3_ps_fw22_atet_rc = _rc
matrix V_TMP = e(V)
scalar r3_ps_fw22_atet_V = V_TMP[1,1]
replace w = 3 in 1
replace w = 1 in 2
capture teffects psmatch (y) (t x1) [fw=w], vce(robust, nn(4))
scalar r3_ps_fw31_rc = _rc
restore

* 8. R4 parity regressions: P1 [fw=<expr>], P2-A caliper+robust, P2-B perfect pred, P3 rc
use ps_base, clear
preserve
teffects psmatch (y) (t x1 x2) [fw=fw+1], gen(r4pm)
matrix B_TMP = e(b)
scalar r4_ps_fwadd_b = B_TMP[1,1]
capture tebalance summarize
scalar r4_ps_fwadd_tb_rc = _rc
capture predict double r4_ps_fwp, te
scalar r4_ps_fwadd_pr_rc = _rc
restore

* P2-A: psmatch caliper() enforced on robust-variance opposite-arm vnn neighbors (ATE & ATET)
preserve
clear
input byte t double x double y
1 -3.0 10
1 -2.9 11
0 -3.0 1
0 -2.9 2
1  3.0 20
0  3.0 5
0  2.9 6
0  2.8 7
end
capture teffects psmatch (y) (t x), vce(robust, nn(2)) caliper(0.2) osample(r4_psos)
scalar r4_ps_calrob_rc = _rc
quietly summ r4_psos
scalar r4_ps_calrob_sum = r(sum)
scalar r4_ps_calrob_r5 = r4_psos[5]
scalar r4_ps_calrob_r6 = r4_psos[6]
capture teffects psmatch (y) (t x), atet vce(robust, nn(2)) caliper(0.2) osample(r4_psosa)
scalar r4_ps_calroba_rc = _rc
quietly summ r4_psosa
scalar r4_ps_calroba_sum = r(sum)
capture teffects psmatch (y) (t x), vce(iid) caliper(0.2)
scalar r4_ps_caliid_rc = _rc
restore

* P2-B: psmatch perfect-prediction detection for factor base level and non-binary covariates
preserve
replace t = 0 if g == 0
capture teffects psmatch (y) (t x1 i.g), atet osample(r4_pb1)
scalar r4_pb_base_atet_rc = _rc
capture confirm variable r4_pb1
scalar r4_pb_base_atet_noos = (_rc != 0)
capture teffects psmatch (y) (t x1 i.g), pstolerance(0) osample(r4_pb2)
scalar r4_pb_base_pst0_rc = _rc
capture confirm variable r4_pb2
scalar r4_pb_base_pst0_noos = (_rc != 0)
restore

preserve
gen double znb = cond(x1 > 0.6, 1 + mod(_n, 4), 0)
replace t = 0 if znb != 0
capture teffects psmatch (y) (t x2 znb), atet osample(r4_pb3)
scalar r4_pb_nonbin_rc = _rc
capture confirm variable r4_pb3
scalar r4_pb_nonbin_noos = (_rc != 0)
restore

* P3 rc cleanups: (t) (t x1) -> r(198), (i.g) (t x1) -> r(101), by: teffects nnmatch after psmatch -> r(301)
capture teffects psmatch (t) (t x1)
scalar r4_ps_tt_rc = _rc
capture teffects psmatch (i.g) (t x1)
scalar r4_ps_ig_rc = _rc
teffects psmatch (y) (t x1 x2)
capture by g, sort: teffects nnmatch
scalar r4_ps_by_wrongsub_rc = _rc

* 9. R5 parity regressions: staged psmatch caliper (Stage 0/1/2/3), Stage-3 same-arm + ATET,
*    fweight clamp, separation r(459) vs r(2000), and error order
* P1-1: Mixed Stage-1 + later-stage violations -> osample() flags ONLY Stage-1 violators
use ps_base, clear
capture teffects psmatch (y) (t x1 x2), caliper(0.04) osample(r5_ps_rob)
scalar r5_ps_mix_rob_rc = _rc
quietly summ r5_ps_rob
scalar r5_ps_mix_rob_sum = r(sum)
capture teffects psmatch (y) (t x1 x2), caliper(0.04) osample(r5_ps_iid) vce(iid)
scalar r5_ps_mix_iid_rc = _rc
quietly summ r5_ps_iid
scalar r5_ps_mix_iid_sum = r(sum)
gen byte r5_ps_mix_diff = (r5_ps_rob != r5_ps_iid)
quietly summ r5_ps_mix_diff
scalar r5_ps_mix_same = (r(sum) == 0)

* Disjoint Stage-0 (pstolerance) vs Stage-1 (caliper) short-circuit
preserve
clear
input byte t double x double y
1  5.0 3.0
1  4.9 3.1
1  4.8 3.2
1  0.0 3.3
1  0.01 3.4
1  0.02 3.5
1 -4.0 3.6
0  5.0 1.0
0  4.9 1.1
0  4.8 1.2
0 -2.0 1.3
0 -2.1 1.4
0 -4.0 1.5
0 -4.1 1.6
0 -4.2 1.7
0 -4.3 1.8
end
capture teffects psmatch (y) (t x), pstol(0.30) osample(r5_s0p)
scalar r5_s0p_rc = _rc
quietly summ r5_s0p
scalar r5_s0p_sum = r(sum)
capture teffects psmatch (y) (t x), pstol(0.30) caliper(0.05) osample(r5_s0b)
scalar r5_s0b_rc = _rc
quietly summ r5_s0b
scalar r5_s0b_sum = r(sum)
gen byte r5_s0_diff = (r5_s0p != r5_s0b)
quietly summ r5_s0_diff
scalar r5_s0_same = (r(sum) == 0)
restore

* P2 + P1-2: psmatch Stage-3 (same-arm caliper) under ATE, ATET, and fweight clamp
preserve
clear
input byte t double x double y byte w1 byte w2
1 -4.0 3.1 1 2
1 -3.9 3.3 1 1
1  1.5 2.9 1 1
1  1.6 3.4 1 1
1  1.7 3.0 1 1
1  1.8 3.2 1 1
0 -4.0 1.2 1 1
0 -4.0 1.0 1 1
0 -3.9 1.4 1 1
0 -3.9 1.1 1 1
0 -4.0 1.3 1 1
0 -4.0 1.5 1 1
0 -4.0 0.9 1 1
0 -4.0 1.6 1 1
0  1.5 5.3 1 1
0  1.6 5.6 1 1
0  1.7 5.1 1 1
0  1.8 5.4 1 1
end
capture teffects psmatch (y) (t x) [fw=w1], caliper(0.15) osample(r5_s3a)
scalar r5_s3_ate_rc = _rc
quietly summ r5_s3a
scalar r5_s3_ate_sum = r(sum)
capture teffects psmatch (y) (t x) [fw=w1], atet caliper(0.15) osample(r5_s3t)
scalar r5_s3_atet_rc = _rc
quietly summ r5_s3t
scalar r5_s3_atet_sum = r(sum)
capture teffects psmatch (y) (t x) [fw=w1], caliper(0.15) vce(iid)
scalar r5_s3_iid_rc = _rc
capture teffects psmatch (y) (t x) [fw=w2], caliper(0.15)
scalar r5_s3_fw2_rc = _rc
matrix V_TMP = e(V)
scalar r5_s3_fw2_V = V_TMP[1,1]
capture teffects psmatch (y) (t x) [fw=w2], caliper(0.15) vce(robust, nn(3)) osample(r5_s3v3)
scalar r5_s3_fw2v3_rc = _rc
quietly summ r5_s3v3
scalar r5_s3_fw2v3_sum = r(sum)
scalar r5_s3_fw2v3_r1 = r5_s3v3[1]
scalar r5_s3_fw2v3_r2 = r5_s3v3[2]
restore

* P3-1: Separation r(459) (two-valued & factor-level) vs r(2000) (>2-valued continuous)
preserve
clear
set obs 40
gen byte g = 1 + mod(_n - 1, 4)
gen byte t = (g >= 3)
gen double x1 = sin(_n * 0.7)
gen double y = 1 + 2 * t + x1
gen byte d = t
gen double d2 = 2 * d
gen double cont = cond(t == 1, _n, -_n)
capture teffects psmatch (y) (t x1 i.g)
scalar r5_sep_fac_rc = _rc
capture teffects psmatch (y) (t x1 d)
scalar r5_sep_bin_rc = _rc
capture teffects psmatch (y) (t x1 d2)
scalar r5_sep_2d_rc = _rc
capture teffects psmatch (y) (t cont d)
scalar r5_sep_mix_rc = _rc
capture teffects psmatch (y) (t x1 cont)
scalar r5_sep_cont_rc = _rc
restore

* P3-3: 4-level tvar checked before ate+tlevel error
use ps_base, clear
capture teffects psmatch (y) (t3 x1), control(0) tlevel(1)
scalar r5_ps_t3_tl_rc = _rc
capture teffects psmatch (y) (t x1), control(0) tlevel(1)
scalar r5_ps_t2_tl_rc = _rc

* 10. R6 parity regressions: psmatch ATET fweight caliper-restricted V (P1),
*     multival complete separator + partial predictor r(2000) (P2-A), and n < 4 r(2001) (P3-1)
preserve
clear
input byte t double x1 double y byte fw
1 3.0706 4.9968 2
1 0.0163 4.0588 2
1 5.9936 4.2809 4
0 3.1195 3.1962 3
0 -0.137 2.9056 4
1 3.0931 5.4666 2
0 5.9633 2.7468 3
end
teffects psmatch (y) (t x1) [fw=fw], atet vce(robust, nn(2)) caliper(0.02)
matrix B_TMP = e(b)
matrix V_TMP = e(V)
scalar r6_at_cal_b = B_TMP[1,1]
scalar r6_at_cal_V = V_TMP[1,1]
teffects psmatch (y) (t x1) [fw=fw], atet vce(robust, nn(2))
matrix V_TMP = e(V)
scalar r6_at_nc_V = V_TMP[1,1]
teffects psmatch (y) (t x1) [fw=fw], atet nn(2) vce(robust, nn(2)) caliper(0.02)
matrix V_TMP = e(V)
scalar r6_at_n2_V = V_TMP[1,1]
restore

preserve
clear
set obs 60
gen double u1 = mod(abs(sin((_n + 7) * 12.9898) * 43758.5453), 1)
gen double u2 = mod(abs(sin((_n + 14) * 78.233) * 12543.127), 1)
gen double u3 = mod(abs(cos((_n + 21) * 37.719) * 9631.77), 1)
gen double x1 = round(2 * u1 - 1, 1e-6)
gen double x2 = round(invnormal(0.02 + 0.96 * u2), 1e-6)
gen byte t = (0.5 * x1 - 0.4 * x2 + invnormal(0.02 + 0.96 * u3)) > 0
gen double y = round(1 + x1 + 1.5 * t + u3, 1e-6)
gen double sc = cond(t, 1 + u1, -1 - u2)
gen byte pd = t & mod(_n, 3) == 0
gen byte s2 = t
capture teffects psmatch (y) (t sc pd)
scalar r6_sep_scpd = _rc
capture teffects psmatch (y) (t pd sc)
scalar r6_sep_pdsc = _rc
capture teffects psmatch (y) (t sc s2)
scalar r6_sep_scs2 = _rc
capture teffects psmatch (y) (t x1 pd)
scalar r6_sep_pd = _rc
restore

preserve
clear
input byte t double x double y byte w
1 0.2 3.1 4
1 0.7 2.9 4
0 0.4 1.2 4
end
capture teffects psmatch (y) (t x), vce(iid)
scalar r6_ps_n3_iid = _rc
capture teffects psmatch (y) (t x) [fw=w]
scalar r6_ps_n3_fw = _rc
restore

matrix R6_PS = (r6_at_cal_b, r6_at_cal_V, r6_at_nc_V, r6_at_n2_V, ///
    r6_sep_scpd, r6_sep_pdsc, r6_sep_scs2, r6_sep_pd, r6_ps_n3_iid, r6_ps_n3_fw)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m6_teffects_psmatch", script)
        .tolerances(1e-7, 1e-6)
        .require_scalars(scalars(&[
            "ps1_chg",
            "ps1_b",
            "ps1_V",
            "ps1_N",
            "ps1_nnmin",
            "ps1_nnmax",
            "ps1_krob",
            "ps1_cons",
            "ps1_ll",
            "ps1_ul",
            "ps_atet_b",
            "ps_atet_V",
            "ps_prob_b",
            "ps_prob_V",
            "ps_probatet_b",
            "ps_probatet_V",
            "ps_nn3_b",
            "ps_nn3_V",
            "ps_atet34_b",
            "ps_atet34_V",
            "ps_iid_b",
            "ps_iid_V",
            "ps_iid_krob",
            "ps_iida_b",
            "ps_iida_V",
            "ps_fw_b",
            "ps_fw_V",
            "ps_fwpa_b",
            "ps_fwpa_V",
            "ps_fwpa_nnmin",
            "ps_fwpa_nnmax",
            "ps_t12_b",
            "ps_t12_V",
            "ps_fv_b",
            "ps_fv_V",
            "ps_fva_b",
            "ps_fva_V",
            "ps_col_b",
            "ps_col_V",
            "ps_lbl_ok",
            "ps_pte_m",
            "ps_pte_n",
            "ps_ppo0_m",
            "ps_ppo1_m",
            "ps_pps0_m",
            "ps_pps1_m",
            "ps_pd1_m",
            "cons_atet_V",
            "cons_atet_fl",
            "cons_ate_V",
            "cons_ate_fl",
            "rc_atet_lowp",
            "rc_ate_lowp",
            "rc_ts_ps",
            "rc_lp",
            "rc_ll",
            "rc_pstol_neg",
            "rc_pstol_0",
            "rc_pstol_half",
            "rc_ps_t3",
            "rc_ps_pom",
            "r2_psiid3_V",
            "r2_psiid3a_V",
            "r2_psiid3fwa_V",
            "r2_ps_eq_ok",
            "r2_ps_p0_m",
            "r2_ps_p1_m",
            "r2_ps_parens_ok",
            "r2_ps_types_ok",
            "r2_ps_dsig_rc",
            "r2_ps600_b",
            "r2_ps600_V",
            "r2_ps600_nnmax",
            "r2_ps600a_b",
            "r2_ps600a_V",
            "r2_ps_vlab_b",
            "r2_ps_perf_rc",
            "r2_ps_perf_noos",
            "r2_ps_fsep_rc",
            "r2_ps_2arm_rob",
            "r2_ps_2arm_iid",
            "r3_ps_sort_rc",
            "r3_ps_sort_v",
            "r3_ps_droos_rc",
            "r3_ps_keep_rc",
            "r3_ps_setobs_rc",
            "r3_ps_po_dbl",
            "r3_ps_dist_dbl",
            "r3_ps_ps_mix",
            "r3_ps_ps_par",
            "r3_ps_tl_rc",
            "r3_ps_dupte_rc",
            "r3_ps_conf_rc",
            "r3_ps_uppo_rc",
            "r3_ps_duptl_rc",
            "r3_ps_ot_same_rc",
            "r3_ps_1t_ate_rc",
            "r3_ps_1t_atet_rc",
            "r3_ps_fw22_ate_rc",
            "r3_ps_fw22_ate_V",
            "r3_ps_fw22_atet_rc",
            "r3_ps_fw22_atet_V",
            "r3_ps_fw31_rc",
            "r4_ps_fwadd_b",
            "r4_ps_fwadd_tb_rc",
            "r4_ps_fwadd_pr_rc",
            "r4_ps_calrob_rc",
            "r4_ps_calrob_sum",
            "r4_ps_calrob_r5",
            "r4_ps_calrob_r6",
            "r4_ps_calroba_rc",
            "r4_ps_calroba_sum",
            "r4_ps_caliid_rc",
            "r4_pb_base_atet_rc",
            "r4_pb_base_atet_noos",
            "r4_pb_base_pst0_rc",
            "r4_pb_base_pst0_noos",
            "r4_pb_nonbin_rc",
            "r4_pb_nonbin_noos",
            "r4_ps_tt_rc",
            "r4_ps_ig_rc",
            "r4_ps_by_wrongsub_rc",
            "r5_ps_mix_rob_rc",
            "r5_ps_mix_rob_sum",
            "r5_ps_mix_iid_rc",
            "r5_ps_mix_iid_sum",
            "r5_ps_mix_same",
            "r5_s0p_rc",
            "r5_s0p_sum",
            "r5_s0b_rc",
            "r5_s0b_sum",
            "r5_s0_same",
            "r5_s3_ate_rc",
            "r5_s3_ate_sum",
            "r5_s3_atet_rc",
            "r5_s3_atet_sum",
            "r5_s3_iid_rc",
            "r5_s3_fw2_rc",
            "r5_s3_fw2_V",
            "r5_s3_fw2v3_rc",
            "r5_s3_fw2v3_sum",
            "r5_s3_fw2v3_r1",
            "r5_s3_fw2v3_r2",
            "r5_sep_fac_rc",
            "r5_sep_bin_rc",
            "r5_sep_2d_rc",
            "r5_sep_mix_rc",
            "r5_sep_cont_rc",
            "r5_ps_t3_tl_rc",
            "r5_ps_t2_tl_rc",
        ]))
        .require_matrices(matrices(&[
            "TB_PS",
            "SZ_PS",
            "ES_PS",
            "BPS_PS",
            "VPS_PS",
            "TB_PS_BASE",
            "R6_PS",
        ]));
    run(&case);
}

#[test]
fn wave2f_m7_stset_origin_exit_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all

* 1. origin(time expr): y(1949), mdy(1,1,1950), arithmetic expr, 1-char time abbrev
set obs 10
gen int yr = 1948 + _n
gen byte d = mod(_n, 3) != 0
gen double x = sin(_n * 0.7)
stset yr, failure(d) origin(time y(1949))
scalar o_y49_st1 = _st[1]
scalar o_y49_st2 = _st[2]
scalar o_y49_t2 = _t[2]
scalar o_y49_t10 = _t[10]
scalar o_y49_N = r(N)
scalar o_y49_sum = r(sum)
local ch1 : char _dta[st_orig]
local ch2 : char _dta[st_orexp]
local ch3 : char _dta[st_o]
scalar o_y49_chars_ok = ("`ch1'" == "time y(1949)") & ("`ch2'" == "y(1949)") & ("`ch3'" == "1949")

* mdy(1,1,1950) & arithmetic expression & 1-char abbrev `t`
gen double dt = mdy(1, 1, 1950) + _n * 30
stset dt, failure(d) origin(t mdy(1, 1, 1950) + 15)
scalar o_mdy_t1 = _t[1]
scalar o_mdy_t5 = _t[5]
scalar o_mdy_N = r(N)
local ch_m1 : char _dta[st_orig]
local ch_m2 : char _dta[st_orexp]
scalar o_mdy_chars_ok = ("`ch_m1'" == "time mdy(1, 1, 1950) + 15") & ("`ch_m2'" == "mdy(1, 1, 1950) + 15")

* 2. origin(min): without time0, with time0, with if, empty if, and when var `min` exists
clear
set obs 6
gen double t = 0.5 + _n
gen double t0 = _n - 0.25
gen byte d = mod(_n, 2) == 0
stset t, failure(d) origin(min)
scalar omin_t1 = _t[1]
scalar omin_t6 = _t[6]
local cho1 : char _dta[st_orig]
local cho2 : char _dta[st_o]
local cho3 : char _dta[st_orexp]
scalar omin_chars_ok = ("`cho1'" == "min") & ("`cho2'" == ".5") & ("`cho3'" == "")

stset t, failure(d) time0(t0) origin(min)
scalar omin_t0_t1 = _t[1]
scalar omin_t0_t01 = _t0[1]
scalar omin_t0_t6 = _t[6]
local cho_t0 : char _dta[st_o]
scalar omin_t0_ok = ("`cho_t0'" == ".75")

stset t if t >= 3.5, failure(d) origin(min)
scalar omin_if_N = r(N)
scalar omin_if_t3 = _t[3]
local cho_if : char _dta[st_o]
scalar omin_if_ok = ("`cho_if'" == "2.5")

stset t if t > 100, failure(d) origin(min)
scalar omin_emp_N = r(N)
local cho_emp1 : char _dta[st_orig]
local cho_emp2 : char _dta[st_o]
scalar omin_emp_ok = ("`cho_emp1'" == "min") & ("`cho_emp2'" == "_origin")

gen double min = 100
stset t, failure(d) origin(min)
scalar omin_var_t1 = _t[1]
local cho_var : char _dta[st_orig]
scalar omin_var_ok = ("`cho_var'" == "min")

* 3. Multi-record id() with exit(failure), exit(ev==nl), exit(ev==nl time exp),
*    origin(ev==nl time exp), enter(ev==nl time exp), simultaneous fail & exit
clear
set obs 16
gen int id = ceil(_n / 4)
gen double t = (mod(_n - 1, 4) + 1) * 10
gen byte d = (mod(_n, 4) == 2) | (id == 1 & t == 30)
gen byte ex_ev = (id == 1 & t == 30) | (id == 2 & t == 20) | (id == 3 & (t == 20 | t == 30))
gen double ex_t = cond(id == 1, 25, cond(id == 2, 35, cond(id == 3, 15, 35)))
gen byte or_ev = (id == 1 & t == 30) | (id == 2 & t == 10) | (id == 3 & t == 20)
gen double or_t = cond(t == 10, 35, cond(t == 20, 28, cond(t == 30, 12, 5)))
gen double x = sin(_n * 0.6)

* exit(failure) leaves at first failure, sets no st_exit / st_exexp
stset t, id(id) failure(d) exit(failure)
scalar exf_N = r(N)
scalar exf_sum = r(sum)
local chexf1 : char _dta[st_exit]
local chexf2 : char _dta[st_exexp]
scalar exf_chars_ok = ("`chexf1'" == "") & ("`chexf2'" == "")

* exit(ex_ev==1): id1 fails at 20 AND 30, exits at 30 with d=1; id4 never has ex_ev==1 so stays to 40
stset t, id(id) failure(d) exit(ex_ev==1)
scalar exev_N = r(N)
scalar exev_sum = r(sum)
scalar exev_id1_st3 = _st[3]
scalar exev_id1_d3 = _d[3]
scalar exev_id1_st4 = _st[4]
scalar exev_id4_st4 = _st[16]
scalar exev_id4_t4 = _t[16]
local chex1 : char _dta[st_exit]
local chex2 : char _dta[st_exexp]
scalar exev_chars_ok = ("`chex1'" == "ex_ev==1") & ("`chex2'" == "")

* Single = and numlist in exit(ex_ev=1 2 time ex_t)
stset t, id(id) failure(d) exit(ex_ev=1 2 time ex_t)
scalar exevt_N = r(N)
scalar exevt_sum = r(sum)
scalar exevt_id1_t3 = _t[3]
scalar exevt_id1_d3 = _d[3]
scalar exevt_id2_t2 = _t[6]
scalar exevt_id3_t2 = _t[10]
scalar exevt_id4_t4 = _t[16]
local chext1 : char _dta[st_exit]
local chext2 : char _dta[st_exexp]
scalar exevt_chars_ok = ("`chext1'" == "ex_ev==1 2 time ex_t") & ("`chext2'" == "ex_t")

* origin(or_ev==1 time or_t) and enter(or_ev==1 time or_t) -> max(earliest_ev, earliest_exp)
stset t, id(id) failure(d) origin(or_ev==1 time or_t) exit(time .)
scalar orevt_N = r(N)
scalar orevt_sum = r(sum)
scalar orevt_id1_t4 = _t[4]
scalar orevt_id2_t2 = _t[6]
scalar orevt_id4_t1 = _t[13]
local chort1 : char _dta[st_orig]
local chort2 : char _dta[st_orexp]
scalar orevt_chars_ok = ("`chort1'" == "or_ev==1 time or_t") & ("`chort2'" == "or_t")

stset t, id(id) failure(d) enter(or_ev==1 time or_t) exit(time .)
scalar enevt_N = r(N)
scalar enevt_sum = r(sum)
scalar enevt_id1_t04 = _t0[4]
scalar enevt_id2_t02 = _t0[6]
scalar enevt_id4_t01 = _t0[13]
local chent1 : char _dta[st_enter]
local chent2 : char _dta[st_enexp]
scalar enevt_chars_ok = ("`chent1'" == "or_ev==1 time or_t") & ("`chent2'" == "or_t")

* End-to-end stcox after stset with origin(time ...) + exit(ev==1)
stset t, id(id) failure(d) origin(time 5) exit(ex_ev==1)
stcox x
scalar cox_after_exev_ll = e(ll)
scalar cox_after_exev_b = _b[x]

* 4. Single-record (no id) with ev==1 and/or time expr + bare var
clear
set obs 4
gen double t = _n * 10
gen byte d = 1
gen byte ev = (_n == 2)
gen double expv = cond(_n == 1, 10, cond(_n == 2, 15, cond(_n == 3, 25, 35)))
stset t, failure(d) origin(ev==1 time expv)
scalar noid_o_N = r(N)
scalar noid_o_t3 = _t[3]
scalar noid_o_t4 = _t[4]
local chno : char _dta[st_o]
scalar noid_o_ok = ("`chno'" == "_origin")

stset t, failure(d) exit(ev==1 time expv)
scalar noid_x_N = r(N)
scalar noid_x_t2 = _t[2]
scalar noid_x_t3 = _t[3]
scalar noid_x_d3 = _d[3]

stset t, failure(d) origin(expv)
scalar bare_o_t1 = _t[1]
scalar bare_o_t3 = _t[3]
local chbo1 : char _dta[st_orig]
local chbo2 : char _dta[st_orexp]
scalar bare_o_ok = ("`chbo1'" == "time expv") & ("`chbo2'" == "expv")

* 5. Syntax & runtime error codes
gen str3 s = "abc"
capture stset t, failure(d) origin(0)
scalar rc_orig_num = _rc
capture stset t, failure(d) origin(t - 5)
scalar rc_orig_bare_expr = _rc
capture stset t, failure(d) origin(ev time 15)
scalar rc_orig_ev_noeq = _rc
capture stset t, failure(d) exit(failure time 25)
scalar rc_exit_fail_time = _rc
capture stset t, failure(d) origin(ev==)
scalar rc_orig_empty_nl = _rc
capture stset t, failure(d) origin(time)
scalar rc_orig_bare_time = _rc
capture stset t, failure(d) exit(fail)
scalar rc_exit_fail_abbr = _rc
capture stset t, failure(d) origin(time nope)
scalar rc_orig_undef = _rc
capture stset t, failure(d) origin(time s)
scalar rc_orig_strvar = _rc
capture stset t, failure(d) exit(s==1)
scalar rc_exit_str_ev = _rc
capture stset t, failure(d) exit(s)
scalar rc_exit_str_bare = _rc

* 6. R2 regression coverage: event vn/nl chars, descending/stepped/missing numlists, case/parse edges
clear
set obs 12
gen id = ceil(_n/3)
bysort id: gen t = _n*10
gen byte ev = mod(_n, 4)
gen byte d = mod(_n, 3) == 0
gen double ov = 5
gen double evf = cond(mod(_n,4)==1, 0.5, mod(_n,4))

stset t, id(id) failure(d) origin(ev==1)
local r2_orvn : char _dta[st_orvn]
local r2_ornl : char _dta[st_ornl]
scalar r2_or_vn_nl_ok = ("`r2_orvn'" == "ev") & ("`r2_ornl'" == "1")

stset t, id(id) failure(d) exit(ev==2 3 time 25) enter(evf==0.5 1)
local r2_envn : char _dta[st_envn]
local r2_ennl : char _dta[st_ennl]
local r2_exvn : char _dta[st_exvn]
local r2_exnl : char _dta[st_exnl]
scalar r2_ex_en_vn_nl_ok = ("`r2_envn'" == "evf") & ("`r2_ennl'" == ".5 1") & ("`r2_exvn'" == "ev") & ("`r2_exnl'" == "2 3")

stset t, id(id) failure(d) origin(ev==3/1)
quietly count if _st == 1
scalar r2_nl_desc_N = r(N)
local r2_nl_desc_s : char _dta[st_ornl]
scalar r2_nl_desc_ok = ("`r2_nl_desc_s'" == "3 2 1")

stset t, id(id) failure(d) origin(ev==1 2 to 3)
local r2_nl_to_s : char _dta[st_ornl]
scalar r2_nl_to_ok = ("`r2_nl_to_s'" == "1 2 3")

stset t, id(id) failure(d) origin(ev==1[1]3)
local r2_nl_brk_s : char _dta[st_ornl]
scalar r2_nl_brk_ok = ("`r2_nl_brk_s'" == "1 2 3")

stset t, id(id) failure(d) origin(ev==1 2 : 4)
local r2_nl_col_s : char _dta[st_ornl]
scalar r2_nl_col_ok = ("`r2_nl_col_s'" == "1 2 3 4")

stset t, id(id) failure(d) origin(ev==2(1)1)
local r2_nl_p1_s : char _dta[st_ornl]
scalar r2_nl_p1_ok = ("`r2_nl_p1_s'" == "2 1")

stset t, id(id) failure(d) origin(ev==1(-1)3)
local r2_nl_pn_s : char _dta[st_ornl]
scalar r2_nl_pn_ok = ("`r2_nl_pn_s'" == "1 2 3")

stset t, id(id) failure(d) origin(ev==5/1 0)
local r2_nl_50_s : char _dta[st_ornl]
scalar r2_nl_50_ok = ("`r2_nl_50_s'" == "5 4 3 2 1 0")

stset t, id(id) failure(d) origin(ev==1 . .a)
local r2_nl_miss_s : char _dta[st_ornl]
scalar r2_nl_miss_ok = ("`r2_nl_miss_s'" == "1 . .a")

capture stset t, id(id) failure(d) origin(TIME 3)
scalar r2_rc_uc_time = _rc
capture stset t, id(id) failure(d) origin(MIN)
scalar r2_rc_uc_min = _rc
capture stset t, id(id) failure(d) exit(FAILURE)
scalar r2_rc_uc_fail = _rc
capture stset t, id(id) failure(d) origin(time +ov)
scalar r2_rc_plus = _rc
capture stset t, id(id) failure(d) origin(1==ev)
scalar r2_rc_rev_eq = _rc

stset t, id(id) failure(d) origin(ev===1 time)
local r2_eq3_s : char _dta[st_orig]
scalar r2_eq3_ok = ("`r2_eq3_s'" == "ev==1")

stset t, id(id) failure(d) origin((ov))
local r2_par_s : char _dta[st_orexp]
scalar r2_par_ok = ("`r2_par_s'" == "ov")

stset t, id(id) failure(d) origin(.)
local r2_dot_s : char _dta[st_orig]
scalar r2_dot_ok = ("`r2_dot_s'" == "")

stset t, id(id) failure(d) origin(time ov  +  1)
local r2_ws_s : char _dta[st_orexp]
scalar r2_ws_ok = ("`r2_ws_s'" == "ov + 1")

* 7. R3 regression coverage: P2-C unary plus, P2-E exact decimal stepped numlists, P3-1..3
stset t, id(id) failure(d) origin(time +3)
local r3_p3_s : char _dta[st_orexp]
scalar r3_plus3_ok = ("`r3_p3_s'" == "+3")
stset t, id(id) failure(d) origin(time + 3)
local r3_ps3_s : char _dta[st_orexp]
scalar r3_plus_sp3_ok = ("`r3_ps3_s'" == "+ 3")
stset t, id(id) failure(d) origin(time +1+ov)
local r3_p1ov_s : char _dta[st_orexp]
scalar r3_plus1ov_ok = ("`r3_p1ov_s'" == "+1+ov")
stset t, id(id) failure(d) exit(time +25)
local r3_ex25_s : char _dta[st_exexp]
scalar r3_exit_p25_ok = ("`r3_ex25_s'" == "+25")
capture stset t, id(id) failure(d) origin(time -+ov)
scalar r3_rc_mpov = _rc
capture stset t, id(id) failure(d) origin(time (+ov))
scalar r3_rc_ppov = _rc
capture stset t, id(id) failure(d) origin(time +(3))
scalar r3_rc_pfn = _rc

capture stset t, id(id) failure(d) origin(( ov ))
scalar r3_rc_sp_par = _rc
capture stset t, id(id) failure(d) origin(((ov)))
scalar r3_rc_dbl_par = _rc
stset t, id(id) failure(d) origin((ev)==1)
local r3_parev_s : char _dta[st_orig]
scalar r3_parev_ok = ("`r3_parev_s'" == "ev==1")
capture stset t, id(id) failure(d) origin(ev=== 1)
scalar r3_rc_eq3_sp = _rc
stset t, id(id) failure(d) origin(ev= =1)
local r3_eqsp_s : char _dta[st_orig]
scalar r3_eqsp_ok = ("`r3_eqsp_s'" == "ev==1")

capture stset t, id(id) failure(d) origin(ev==1 2 to 2)
scalar r3_rc_nl_to2 = _rc
capture stset t, id(id) failure(d) origin(ev==1/3 to 5)
scalar r3_rc_nl_rto = _rc
capture stset t, id(id) failure(d) origin(ev==3 0:1)
scalar r3_rc_nl_col = _rc
capture stset t, id(id) failure(d) origin(ev==1,,3)
scalar r3_rc_nl_dblc = _rc
capture stset t, id(id) failure(d) origin(ev==1/2501)
scalar r3_rc_nl_cap = _rc
stset t, id(id) failure(d) origin(ev==1 / 3)
local r3_sl_s : char _dta[st_ornl]
scalar r3_nl_sl_ok = ("`r3_sl_s'" == "1 2 3")
stset t, id(id) failure(ev==1 2 to 5)
local r3_fnl_s : char _dta[st_ev]
scalar r3_fail_nl_ok = ("`r3_fnl_s'" == "1 2 3 4 5")

clear
set obs 9
gen id = ceil(_n/3)
bysort id: gen t = _n*10
gen byte d = mod(_n, 3) == 0
gen double ev = 0
replace ev = 0.3 in 2
replace ev = 0.1 + 0.2 in 5
replace ev = 0.7 in 8
stset t, id(id) failure(d) origin(ev==.1(.1).5)
quietly count if _st == 1 & id == 1
scalar r3_dec_id1 = r(N)
quietly count if _st == 1 & id == 2
scalar r3_dec_id2 = r(N)
local r3_dec_s : char _dta[st_ornl]
scalar r3_dec_nl_ok = ("`r3_dec_s'" == ".1 .2 .3 .4 .5")
stset t, id(id) failure(d) origin(ev==.5(-.1).1)
local r3_dec2_s : char _dta[st_ornl]
scalar r3_dec2_ok = ("`r3_dec2_s'" == ".5 .4 .3 .2 .1")
stset t, id(id) failure(d) origin(ev==.1 .2 to .5)
local r3_dec3_s : char _dta[st_ornl]
scalar r3_dec3_ok = ("`r3_dec3_s'" == ".1 .2 .3 .4 .5")

* 8. R4 regression coverage: P2-2 trailing comma / chained to, P2-3 stepped decimals, P3-1..3
clear
set obs 12
gen id = ceil(_n/3)
bysort id: gen t = _n*10
gen byte d = mod(_n, 3) == 0
gen byte ev = mod(_n, 3) == 2
gen int uniq = 2*(mod(_n, 3) == 2)
gen double evp = cond(mod(_n, 3) == 2, 32.3, 0)
gen double evq = cond(mod(_n, 3) == 2, 1000.5, 0)
gen double ov = 5

stset t, id(id) failure(ev==1,)
local r4_fc1 : char _dta[st_ev]
scalar r4_fc1_ok = ("`r4_fc1'" == "1")
stset t, id(id) failure(ev==1,2,)
local r4_fc2 : char _dta[st_ev]
scalar r4_fc2_ok = ("`r4_fc2'" == "1 2")
stset t, id(id) failure(d) origin(ev==1, time 3)
local r4_oct : char _dta[st_ornl]
scalar r4_oct_ok = ("`r4_oct'" == "1")
stset t, id(id) failure(d) enter(ev==1 , time 3)
local r4_ect : char _dta[st_ennl]
scalar r4_ect_ok = ("`r4_ect'" == "1")
stset t, id(id) failure(d) exit(ev==1 2, time 3)
local r4_xct : char _dta[st_exnl]
scalar r4_xct_ok = ("`r4_xct'" == "1 2")
stset t, id(id) failure(d) origin(ev==1 2 to 4 6 to 8)
local r4_ct1 : char _dta[st_ornl]
scalar r4_ct1_ok = ("`r4_ct1'" == "1 2 3 4 6 8")
stset t, id(id) failure(d) origin(ev==0 1 to 2 3 to 4)
local r4_ct2 : char _dta[st_ornl]
scalar r4_ct2_ok = ("`r4_ct2'" == "0 1 2 3 4")
stset t, id(id) failure(d) origin(ev==1/2 3 to 4)
local r4_ct3 : char _dta[st_ornl]
scalar r4_ct3_ok = ("`r4_ct3'" == "1 2 3 4")
capture stset t, id(id) failure(d) origin(ev==,1)
scalar r4_rc_leadc = _rc

* P2-3 stepped decimal endpoint parity (matches Stata numlist IEEE-754 stepping)
stset t, id(id) failure(d) origin(evp==32.1(.1)32.3)
local r4_d32 : char _dta[st_ornl]
quietly count if _st == 1
scalar r4_d32_nst = r(N)
scalar r4_d32_ok = ("`r4_d32'" == "32.1 32.2")
stset t, id(id) failure(d) origin(evp==32.1 32.2 to 32.3)
local r4_d32t : char _dta[st_ornl]
scalar r4_d32t_ok = ("`r4_d32t'" == "32.1 32.2")
stset t, id(id) failure(d) origin(evq==1000.1(.1)1000.5)
local r4_d1k : char _dta[st_ornl]
quietly count if _st == 1
scalar r4_d1k_nst = r(N)
scalar r4_d1k_ok = ("`r4_d1k'" == "1000.1 1000.2 1000.3 1000.4")
stset t, id(id) failure(d) origin(evp==99.2(.2)99.6)
local r4_d99 : char _dta[st_ornl]
scalar r4_d99_ok = ("`r4_d99'" == "99.2 99.4")
stset t, id(id) failure(d) origin(evp==512.3(-.1)512)
local r4_d512 : char _dta[st_ornl]
scalar r4_d512_ok = ("`r4_d512'" == "512.3 512.2 512.1")
stset t, id(id) failure(d) origin(evp==1(.1)3)
local r4_d13 : char _dta[st_ornl]
scalar r4_d13_ok = ("`r4_d13'" == "1 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2 2.1 2.2 2.3 2.4 2.5 2.6 2.7 2.8 2.9 3")

* P3-1 '=' spacing, P3-2 unary plus, P3-3 event-var wildcards
stset t, id(id) failure(d) origin(ev ===1)
local r4_eq1 : char _dta[st_ornl]
scalar r4_eq1_ok = ("`r4_eq1'" == "1")
stset t, id(id) failure(d) origin(ev == =1)
local r4_eq2 : char _dta[st_ornl]
scalar r4_eq2_ok = ("`r4_eq2'" == "1")
capture stset t, id(id) failure(d) origin(ev = = 1)
scalar r4_rc_eq_sp1 = _rc
capture stset t, id(id) failure(d) origin(ev= = 1)
scalar r4_rc_eq_sp2 = _rc
capture stset t, id(id) failure(d) origin(ev== = 1)
scalar r4_rc_eq_sp3 = _rc

capture stset t, id(id) failure(d) origin(time +.)
scalar r4_rc_pdot = _rc
capture stset t, id(id) failure(d) origin(time +.a)
scalar r4_rc_pdota = _rc
capture stset t, id(id) failure(d) origin(time ov+ +3)
scalar r4_rc_ovp = _rc
capture stset t, id(id) failure(d) origin(time ov++3)
scalar r4_rc_ovpp = _rc
capture stset t, id(id) failure(d) origin(time +abs(ov))
scalar r4_rc_pabs = _rc
capture stset t, id(id) failure(d) origin(time 3 + +(ov))
scalar r4_rc_p3p = _rc
stset t, id(id) failure(d) origin(time +.5)
local r4_p5 : char _dta[st_orexp]
scalar r4_p5_ok = ("`r4_p5'" == "+.5")

stset t, id(id) failure(d) origin(un~==2)
local r4_w1 : char _dta[st_orvn]
scalar r4_w1_ok = ("`r4_w1'" == "uniq")
stset t, id(id) failure(d) origin(uniq~==2)
local r4_w2 : char _dta[st_orvn]
scalar r4_w2_ok = ("`r4_w2'" == "uniq")
stset t, id(id) failure(d) origin(un*==2)
local r4_w3 : char _dta[st_orvn]
scalar r4_w3_ok = ("`r4_w3'" == "uniq")
stset t, id(id) failure(d) origin(un?q==2)
local r4_w4 : char _dta[st_orvn]
scalar r4_w4_ok = ("`r4_w4'" == "uniq")

* R5 P3-2 & P3-3: tilde rejected in weights, mixed ~ with */? rejected, bare wildcards accepted
gen int fw = 1
capture stset t [fw=fw~], id(id) failure(d)
scalar r5_rc_fw_tilde = _rc
capture stset t, id(id) failure(d) origin(un*~==2)
scalar r5_rc_or_mix = _rc
capture stset t, id(id) failure(un*~)
scalar r5_rc_fail_mix = _rc
stset t, id(id) failure(d) origin(un*)
local r5_or_b : char _dta[st_or]
scalar r5_or_bare_ok = ("`r5_or_b'" == "uniq")
stset t, id(id) failure(d) enter(un~)
local r5_en_b : char _dta[st_en]
scalar r5_en_bare_ok = ("`r5_en_b'" == "uniq")
stset t, id(id) failure(d) exit(u?iq)
local r5_ex_b : char _dta[st_ex]
scalar r5_ex_bare_ok = ("`r5_ex_b'" == "uniq")

* R6 P1-1: Wildcards accepted in stset timevar/time0/id and stcox/streg offset/anc, rejected in weights
clear
set obs 40
gen long id = _n
gen double timev = 2 + mod(_n, 10)
gen double tzero = 0.5
gen byte d = mod(_n, 3) != 0
gen double w1 = sin(_n * 0.7)
gen double xoff = 0.1 * mod(_n, 5)
gen int fwt = 1 + mod(_n, 3)
gen byte zb = mod(_n, 2) == 0
capture stset tim*, failure(d)
local w1_rc = _rc
capture stset ti?ev, failure(d)
local w2_rc = _rc
capture stset tim~, failure(d)
local w3_rc = _rc
capture stset timev, failure(d) id(id) time0(tz*)
local w4_rc = _rc
capture stset timev, failure(d) id(id) time0(tzer?)
local w5_rc = _rc
capture stset timev, failure(d) id(id) time0(tz~)
local w6_rc = _rc
capture stset timev, failure(d) id(i~)
local w7_rc = _rc
capture stset *, failure(d)
local w8_rc = _rc
capture stset timev, failure(d) id(id) time0(t*)
local w9_rc = _rc
capture stset timev [fw=fw*], failure(d)
local w10_rc = _rc
capture stset timev [fw=fw~], failure(d)
local w11_rc = _rc
quietly stset timev, failure(d) id(id)
capture stcox w1, offset(xo*) nolog
local w12_rc = _rc
capture stcox w1, offset(xof?) nolog
local w13_rc = _rc
capture stcox w1, offset(xo~) nolog
local w14_rc = _rc
capture streg w1, d(weibull) offset(xo*) nolog
local w15_rc = _rc
capture streg w1, d(weibull) offset(xof?) nolog
local w16_rc = _rc
capture streg w1, d(weibull) offset(xo~) nolog
local w17_rc = _rc
capture streg w1, d(weibull) anc(zb~) nolog
local w18_rc = _rc
matrix R6_WC = (`w1_rc', `w2_rc', `w3_rc', `w4_rc', `w5_rc', `w6_rc', `w7_rc', `w8_rc', `w9_rc') \ (`w10_rc', `w11_rc', `w12_rc', `w13_rc', `w14_rc', `w15_rc', `w16_rc', `w17_rc', `w18_rc')

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m7_stset_origin_exit", script)
        .require_scalars(scalars(&[
            "o_y49_st1",
            "o_y49_st2",
            "o_y49_t2",
            "o_y49_t10",
            "o_y49_N",
            "o_y49_sum",
            "o_y49_chars_ok",
            "o_mdy_t1",
            "o_mdy_t5",
            "o_mdy_N",
            "o_mdy_chars_ok",
            "omin_t1",
            "omin_t6",
            "omin_chars_ok",
            "omin_t0_t1",
            "omin_t0_t01",
            "omin_t0_t6",
            "omin_t0_ok",
            "omin_if_N",
            "omin_if_t3",
            "omin_if_ok",
            "omin_emp_N",
            "omin_emp_ok",
            "omin_var_t1",
            "omin_var_ok",
            "exf_N",
            "exf_sum",
            "exf_chars_ok",
            "exev_N",
            "exev_sum",
            "exev_id1_st3",
            "exev_id1_d3",
            "exev_id1_st4",
            "exev_id4_st4",
            "exev_id4_t4",
            "exev_chars_ok",
            "exevt_N",
            "exevt_sum",
            "exevt_id1_t3",
            "exevt_id1_d3",
            "exevt_id2_t2",
            "exevt_id3_t2",
            "exevt_id4_t4",
            "exevt_chars_ok",
            "orevt_N",
            "orevt_sum",
            "orevt_id1_t4",
            "orevt_id2_t2",
            "orevt_id4_t1",
            "orevt_chars_ok",
            "enevt_N",
            "enevt_sum",
            "enevt_id1_t04",
            "enevt_id2_t02",
            "enevt_id4_t01",
            "enevt_chars_ok",
            "cox_after_exev_ll",
            "cox_after_exev_b",
            "noid_o_N",
            "noid_o_t3",
            "noid_o_t4",
            "noid_o_ok",
            "noid_x_N",
            "noid_x_t2",
            "noid_x_t3",
            "noid_x_d3",
            "bare_o_t1",
            "bare_o_t3",
            "bare_o_ok",
            "rc_orig_num",
            "rc_orig_bare_expr",
            "rc_orig_ev_noeq",
            "rc_exit_fail_time",
            "rc_orig_empty_nl",
            "rc_orig_bare_time",
            "rc_exit_fail_abbr",
            "rc_orig_undef",
            "rc_orig_strvar",
            "rc_exit_str_ev",
            "rc_exit_str_bare",
            "r2_or_vn_nl_ok",
            "r2_ex_en_vn_nl_ok",
            "r2_nl_desc_N",
            "r2_nl_desc_ok",
            "r2_nl_to_ok",
            "r2_nl_brk_ok",
            "r2_nl_col_ok",
            "r2_nl_p1_ok",
            "r2_nl_pn_ok",
            "r2_nl_50_ok",
            "r2_nl_miss_ok",
            "r2_rc_uc_time",
            "r2_rc_uc_min",
            "r2_rc_uc_fail",
            "r2_rc_plus",
            "r2_rc_rev_eq",
            "r2_eq3_ok",
            "r2_par_ok",
            "r2_dot_ok",
            "r2_ws_ok",
            "r3_plus3_ok",
            "r3_plus_sp3_ok",
            "r3_plus1ov_ok",
            "r3_exit_p25_ok",
            "r3_rc_mpov",
            "r3_rc_ppov",
            "r3_rc_pfn",
            "r3_rc_sp_par",
            "r3_rc_dbl_par",
            "r3_parev_ok",
            "r3_rc_eq3_sp",
            "r3_eqsp_ok",
            "r3_rc_nl_to2",
            "r3_rc_nl_rto",
            "r3_rc_nl_col",
            "r3_rc_nl_dblc",
            "r3_rc_nl_cap",
            "r3_nl_sl_ok",
            "r3_fail_nl_ok",
            "r3_dec_id1",
            "r3_dec_id2",
            "r3_dec_nl_ok",
            "r3_dec2_ok",
            "r3_dec3_ok",
            "r4_fc1_ok",
            "r4_fc2_ok",
            "r4_oct_ok",
            "r4_ect_ok",
            "r4_xct_ok",
            "r4_ct1_ok",
            "r4_ct2_ok",
            "r4_ct3_ok",
            "r4_rc_leadc",
            "r4_d32_nst",
            "r4_d32_ok",
            "r4_d32t_ok",
            "r4_d1k_nst",
            "r4_d1k_ok",
            "r4_d99_ok",
            "r4_d512_ok",
            "r4_d13_ok",
            "r4_eq1_ok",
            "r4_eq2_ok",
            "r4_rc_eq_sp1",
            "r4_rc_eq_sp2",
            "r4_rc_eq_sp3",
            "r4_rc_pdot",
            "r4_rc_pdota",
            "r4_rc_ovp",
            "r4_rc_ovpp",
            "r4_rc_pabs",
            "r4_rc_p3p",
            "r4_p5_ok",
            "r4_w1_ok",
            "r4_w2_ok",
            "r4_w3_ok",
            "r4_w4_ok",
            "r5_rc_fw_tilde",
            "r5_rc_or_mix",
            "r5_rc_fail_mix",
            "r5_or_bare_ok",
            "r5_en_bare_ok",
            "r5_ex_bare_ok",
        ]))
        .require_matrices(matrices(&["R6_WC"]));
    run(&case);
}

#[test]
fn wave2f_m7_stdes_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all

* 0. Error before stset
set obs 4
gen double t = _n
capture stdes
scalar rc_not_st = _rc

* 1. Single-record stdes & stdescribe (no gaps)
gen byte d = mod(_n, 2)
stset t, failure(d)
stdes
scalar s1_N_sub = r(N_sub)
scalar s1_N_total = r(N_total)
scalar s1_N_min = r(N_min)
scalar s1_N_mean = r(N_mean)
scalar s1_N_med = r(N_med)
scalar s1_N_max = r(N_max)
scalar s1_t0_min = r(t0_min)
scalar s1_t0_mean = r(t0_mean)
scalar s1_t0_med = r(t0_med)
scalar s1_t0_max = r(t0_max)
scalar s1_t1_min = r(t1_min)
scalar s1_t1_mean = r(t1_mean)
scalar s1_t1_med = r(t1_med)
scalar s1_t1_max = r(t1_max)
scalar s1_N_gap = r(N_gap)
scalar s1_gap = r(gap)
scalar s1_gap_min_miss = missing(r(gap_min))
scalar s1_gap_max_miss = missing(r(gap_max))
scalar s1_tr = r(tr)
scalar s1_tr_mean = r(tr_mean)
scalar s1_tr_med = r(tr_med)
scalar s1_N_fail = r(N_fail)
scalar s1_f_mean = r(f_mean)
scalar s1_f_med = r(f_med)
scalar s1_f_max = r(f_max)

stdescribe, noshow
scalar s1_full_N_sub = r(N_sub)
scalar s1_full_tr = r(tr)
stdes, weight
scalar s1_wt_unw_N_sub = r(N_sub)

* Empty sample
stdes if t > 100
scalar emp_N_sub = r(N_sub)
scalar emp_N_total = r(N_total)
scalar emp_N_gap = r(N_gap)
scalar emp_gap = r(gap)
scalar emp_tr = r(tr)
scalar emp_N_fail = r(N_fail)
scalar emp_mins_miss = missing(r(N_min)) & missing(r(t0_min)) & missing(r(t1_min)) & missing(r(gap_min)) & missing(r(tr_min)) & missing(r(f_min))

* 2. Multi-record with multiple gaps per subject, delayed entry, multiple failures, string id, if/in, by:
clear
set obs 15
gen int id = ceil(_n / 3)
gen str4 sid = "S" + string(id)
gen int seq = mod(_n - 1, 3) + 1
gen double t0 = cond(seq == 1, cond(id <= 2, 0, 1), cond(seq == 2, 5 + id, 12 + id))
gen double t = cond(seq == 1, 3 + id, cond(seq == 2, 8 + id, 15 + id))
gen byte d = (seq == 2 & mod(id, 2) == 1) | (seq == 3 & id <= 4)
gen int fw = id
gen double pw = cond(id == 1, 1.5, cond(id == 2, 2.5, cond(id == 3, 4.0, cond(id == 4, 1.0, 3.0))))
gen byte grp = cond(id <= 2, 1, 2)

stset t, id(sid) time0(t0) failure(d) exit(time .)
stdes
scalar m_N_sub = r(N_sub)
scalar m_N_total = r(N_total)
scalar m_N_mean = r(N_mean)
scalar m_t0_min = r(t0_min)
scalar m_t0_mean = r(t0_mean)
scalar m_t0_med = r(t0_med)
scalar m_t0_max = r(t0_max)
scalar m_t1_min = r(t1_min)
scalar m_t1_mean = r(t1_mean)
scalar m_t1_med = r(t1_med)
scalar m_t1_max = r(t1_max)
scalar m_N_gap = r(N_gap)
scalar m_gap = r(gap)
scalar m_gap_min = r(gap_min)
scalar m_gap_mean = r(gap_mean)
scalar m_gap_med = r(gap_med)
scalar m_gap_max = r(gap_max)
scalar m_tr = r(tr)
scalar m_tr_min = r(tr_min)
scalar m_tr_mean = r(tr_mean)
scalar m_tr_med = r(tr_med)
scalar m_tr_max = r(tr_max)
scalar m_N_fail = r(N_fail)
scalar m_f_min = r(f_min)
scalar m_f_mean = r(f_mean)
scalar m_f_med = r(f_med)
scalar m_f_max = r(f_max)

* if dropping middle record creates bigger gaps; in restricts rows
stdes if seq != 2
scalar mif_N_gap = r(N_gap)
scalar mif_gap = r(gap)
scalar mif_gap_mean = r(gap_mean)
scalar mif_gap_med = r(gap_med)
scalar mif_tr = r(tr)

stdes in 1/7
scalar min_N_sub = r(N_sub)
scalar min_N_total = r(N_total)
scalar min_N_min = r(N_min)
scalar min_N_max = r(N_max)

* bysort grp: stdes
bysort grp: stdes
scalar by_N_sub = r(N_sub)
scalar by_tr = r(tr)
scalar by_gap = r(gap)

* 3. Weighted stdes (fweight exact tie at 0.50 & pweight non-uniform & unweighted default)
stset t [fw=fw], id(id) time0(t0) failure(d) exit(time .)
stdes
scalar fw_nowt_N_sub = r(N_sub)
scalar fw_nowt_gap = r(gap)
stdes, weight
scalar fw_N_sub = r(N_sub)
scalar fw_N_total = r(N_total)
scalar fw_N_gap = r(N_gap)
scalar fw_gap = r(gap)
scalar fw_gap_min = r(gap_min)
scalar fw_gap_mean = r(gap_mean)
scalar fw_gap_med = r(gap_med)
scalar fw_gap_max = r(gap_max)
scalar fw_t1_med = r(t1_med)
scalar fw_tr = r(tr)
scalar fw_tr_med = r(tr_med)
scalar fw_N_fail = r(N_fail)
scalar fw_f_med = r(f_med)

stset t [pw=pw], id(id) time0(t0) failure(d) exit(time .)
stdes, w nosh
scalar pw_N_sub = r(N_sub)
scalar pw_t0_med = r(t0_med)
scalar pw_t1_med = r(t1_med)
scalar pw_gap = r(gap)
scalar pw_gap_med = r(gap_med)
scalar pw_tr = r(tr)
scalar pw_tr_med = r(tr_med)
scalar pw_f_med = r(f_med)

* 4. Error codes
capture stde
scalar rc_stde = _rc
capture stdescr
scalar rc_stdescr = _rc
capture stdes t
scalar rc_varlist = _rc
capture stdes [fw=fw]
scalar rc_expwt = _rc
capture stdes, weight weight
scalar rc_dup_wt = _rc
capture stdes, nos
scalar rc_short_nosh = _rc
capture stdes, badopt
scalar rc_badopt = _rc

* 5. R2 regression coverage: show/WEIGHT case-sensitivity & post-stset edit contracts
stdes, show
scalar r2_stdes_show_N = r(N_sub)
capture stdes, WEIGHT
scalar r2_rc_stdes_uc_wt = _rc

preserve
replace _t0 = _t0 - 1 if id == 1 & seq == 2
stdes
scalar r2_neggap_N = r(N_gap)
scalar r2_neggap_tot = r(gap)
scalar r2_neggap_min = r(gap_min)
restore

preserve
replace _d = . in 1
stdes
scalar r2_missd_Nfail = r(N_fail)
restore

preserve
replace _st = . in 1
replace _st = 2 in 4
stdes
scalar r2_stm2_Ntot = r(N_total)
restore

preserve
drop _d
capture stdes
scalar r2_rc_drop_d = _rc
restore

preserve
drop id
capture stdes
scalar r2_rc_drop_id = _rc
restore

preserve
drop in 1/15
capture stdes
scalar r2_rc_empty_ds = _rc
restore

preserve
replace pw = 0 if id == 1
replace pw = . if id == 2
stdes, weight
scalar r2_wzm_Nsub = r(N_sub)
scalar r2_wzm_tr = r(tr)
restore

preserve
replace pw = -1 if id == 1
capture stdes, weight
scalar r2_rc_wneg = _rc
restore

* 6. R3 regression coverage: P3-7 r() clearing on error, 0-obs in-range, drop _all
quietly summarize t
capture stdes, badopt
scalar r3_stdes_clr_miss = missing(r(N))
preserve
drop in 1/15
capture stdes in 1/1
scalar r3_rc_0obs_in = _rc
drop _all
capture stdes
scalar r3_rc_dropall = _rc
restore

* 7. R4/R5 regression coverage: P3-4 `stdes, sho` & `stdes, sh` accepted, `stdes, s` -> r(198)
stdes, sho
scalar r4_stdes_sho_N = r(N_sub)
stdes, sh
scalar r5_stdes_sh_N = r(N_sub)
capture stdes, s
scalar r5_rc_stdes_s = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m7_stdes", script).require_scalars(scalars(&[
        "rc_not_st",
        "s1_N_sub",
        "s1_N_total",
        "s1_N_min",
        "s1_N_mean",
        "s1_N_med",
        "s1_N_max",
        "s1_t0_min",
        "s1_t0_mean",
        "s1_t0_med",
        "s1_t0_max",
        "s1_t1_min",
        "s1_t1_mean",
        "s1_t1_med",
        "s1_t1_max",
        "s1_N_gap",
        "s1_gap",
        "s1_gap_min_miss",
        "s1_gap_max_miss",
        "s1_tr",
        "s1_tr_mean",
        "s1_tr_med",
        "s1_N_fail",
        "s1_f_mean",
        "s1_f_med",
        "s1_f_max",
        "s1_full_N_sub",
        "s1_full_tr",
        "s1_wt_unw_N_sub",
        "emp_N_sub",
        "emp_N_total",
        "emp_N_gap",
        "emp_gap",
        "emp_tr",
        "emp_N_fail",
        "emp_mins_miss",
        "m_N_sub",
        "m_N_total",
        "m_N_mean",
        "m_t0_min",
        "m_t0_mean",
        "m_t0_med",
        "m_t0_max",
        "m_t1_min",
        "m_t1_mean",
        "m_t1_med",
        "m_t1_max",
        "m_N_gap",
        "m_gap",
        "m_gap_min",
        "m_gap_mean",
        "m_gap_med",
        "m_gap_max",
        "m_tr",
        "m_tr_min",
        "m_tr_mean",
        "m_tr_med",
        "m_tr_max",
        "m_N_fail",
        "m_f_min",
        "m_f_mean",
        "m_f_med",
        "m_f_max",
        "mif_N_gap",
        "mif_gap",
        "mif_gap_mean",
        "mif_gap_med",
        "mif_tr",
        "min_N_sub",
        "min_N_total",
        "min_N_min",
        "min_N_max",
        "by_N_sub",
        "by_tr",
        "by_gap",
        "fw_nowt_N_sub",
        "fw_nowt_gap",
        "fw_N_sub",
        "fw_N_total",
        "fw_N_gap",
        "fw_gap",
        "fw_gap_min",
        "fw_gap_mean",
        "fw_gap_med",
        "fw_gap_max",
        "fw_t1_med",
        "fw_tr",
        "fw_tr_med",
        "fw_N_fail",
        "fw_f_med",
        "pw_N_sub",
        "pw_t0_med",
        "pw_t1_med",
        "pw_gap",
        "pw_gap_med",
        "pw_tr",
        "pw_tr_med",
        "pw_f_med",
        "rc_stde",
        "rc_stdescr",
        "rc_varlist",
        "rc_expwt",
        "rc_dup_wt",
        "rc_short_nosh",
        "rc_badopt",
        "r2_stdes_show_N",
        "r2_rc_stdes_uc_wt",
        "r2_neggap_N",
        "r2_neggap_tot",
        "r2_neggap_min",
        "r2_missd_Nfail",
        "r2_stm2_Ntot",
        "r2_rc_drop_d",
        "r2_rc_drop_id",
        "r2_rc_empty_ds",
        "r2_wzm_Nsub",
        "r2_wzm_tr",
        "r2_rc_wneg",
        "r3_stdes_clr_miss",
        "r3_rc_0obs_in",
        "r3_rc_dropall",
        "r4_stdes_sho_N",
        "r5_stdes_sh_N",
        "r5_rc_stdes_s",
    ]));
    run(&case);
}

#[test]
fn wave2f_m7_streg_ancillary_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 100
gen double x1 = sin(_n * 0.71) + 0.2 * cos(_n * 0.37)
gen double x2 = cos(_n * 0.43) - 0.15 * sin(_n * 1.13)
gen double z1 = cos(_n * 0.53) + 0.3 * sin(_n * 0.89)
gen byte g = mod(_n, 3)
gen double off = 0.1 * sin(_n * 0.29)
gen double t = exp(1.3 + 0.45 * x1 - 0.25 * x2 + 0.35 * sin(_n * 1.91) * exp(0.25 * z1 + 0.15 * g))
gen byte d = mod(_n, 5) != 0
gen int fw = 1 + mod(_n, 3)
gen double pw = 1.0 + 0.5 * mod(_n, 4)
gen byte cl = mod(_n, 12)
gen str3 s = "abc"
stset t, failure(d)

* 1. Weibull PH with anc(z1): e(b), e(V), scalars, r(table) (no _diparm1), replay, postest
streg x1 x2, d(weibull) anc(z1)
matrix B_WPH = e(b)
matrix V_WPH = e(V)
matrix RT_WPH = r(table)
scalar wph_ll = e(ll)
scalar wph_ll0 = e(ll_0)
scalar wph_chi2 = e(chi2)
scalar wph_dfm = e(df_m)
scalar wph_p = e(p)
scalar wph_rank = e(rank)
scalar wph_k = e(k)
scalar wph_keq = e(k_eq)
scalar wph_kaux_miss = missing(e(k_aux))
scalar wph_auxp_miss = missing(e(aux_p))
test [ln_p]z1 = 0
scalar wph_test_chi2 = r(chi2)
streg, nohr level(90)
matrix RT_WPH_REP = r(table)
streg, hr
matrix RT_WPH_HR = r(table)
scalar wph_noeform_ok = ("`e(noeform)'" == "noeform")

* 2. Weibull AFT with anc(z1) + predict (including OOS missing z1) + score labels
streg x1 x2 if _n <= 85, d(weibull) time anc(z1) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
matrix B_WAFT = e(b)
matrix V_WAFT = e(V)
scalar waft_ll = e(ll)
scalar waft_ll0 = e(ll_0)
scalar waft_chi2 = e(chi2)
scalar waft_z1 = [ln_p]_b[z1]
replace z1 = . in 95
predict double p_xb, xb
predict double p_stdp, stdp
predict double p_hr, hr
predict double p_med, median
predict double p_mean, mean
predict double p_lnt, lntime
predict double p_haz, hazard
predict double p_surv, surv
predict double p_cs, csnell oos
predict double p_mg, mgale oos
predict double p_dv, deviance oos
predict double p_sc*, scores
scalar waft_p_xb1 = p_xb[1]
scalar waft_p_stdp1 = p_stdp[1]
scalar waft_p_hr1 = p_hr[1]
scalar waft_p_med1 = p_med[1]
scalar waft_p_mean1 = p_mean[1]
scalar waft_p_lnt1 = p_lnt[1]
scalar waft_p_haz1 = p_haz[1]
scalar waft_p_surv1 = p_surv[1]
scalar waft_p_cs1 = p_cs[1]
scalar waft_p_mg1 = p_mg[1]
scalar waft_p_dv1 = p_dv[1]
scalar waft_p_sc1_1 = p_sc1[1]
scalar waft_p_sc2_1 = p_sc2[1]
scalar waft_miss95_xb = p_xb[95]
scalar waft_miss95_stdp = p_stdp[95]
scalar waft_miss95_dep = missing(p_hr[95]) & missing(p_med[95]) & missing(p_mean[95]) & missing(p_haz[95]) & missing(p_sc1[95]) & missing(p_sc2[95])
local sc2_lbl : variable label p_sc2
scalar waft_sc2_lbl_ok = ("`sc2_lbl'" == "equation-level score for [ln_p] from weibull")
replace z1 = cos(95 * 0.53) + 0.3 * sin(95 * 0.89) in 95
drop p_xb p_stdp p_hr p_med p_mean p_lnt p_haz p_surv p_cs p_mg p_dv p_sc1 p_sc2

* 3. Lognormal, Loglogistic, Gompertz with anc(z1) + predict on OOS missing z1
streg x1 x2 if _n <= 85, d(lognormal) anc(z1)
matrix B_LN = e(b)
matrix V_LN = e(V)
scalar ln_ll = e(ll)
scalar ln_ll0 = e(ll_0)
scalar ln_chi2 = e(chi2)
scalar ln_sig_miss = missing(e(sigma))
replace z1 = . in 95
predict double ln_med, median
predict double ln_mean, mean
predict double ln_sc*, scores
scalar ln_med1 = ln_med[1]
scalar ln_mean1 = ln_mean[1]
scalar ln_sc2_1 = ln_sc2[1]
scalar ln_miss95_med = ln_med[95]
scalar ln_miss95_mean_m = missing(ln_mean[95])
local ln_lbl : variable label ln_sc2
scalar ln_sc2_lbl_ok = ("`ln_lbl'" == "equation-level score for [lnsigma] from lnormal")
replace z1 = cos(95 * 0.53) + 0.3 * sin(95 * 0.89) in 95
drop ln_med ln_mean ln_sc1 ln_sc2

streg x1 x2, d(loglogistic) anc(z1)
matrix B_LL = e(b)
matrix V_LL = e(V)
scalar ll_ll = e(ll)
scalar ll_ll0 = e(ll_0)
scalar ll_chi2 = e(chi2)
scalar ll_gam_miss = missing(e(gamma))
predict double ll_mean, mean
scalar ll_mean1 = ll_mean[1]
drop ll_mean

streg x1 x2, d(gompertz) anc(z1)
matrix B_GP = e(b)
matrix V_GP = e(V)
scalar gp_ll = e(ll)
scalar gp_ll0 = e(ll_0)
scalar gp_chi2 = e(chi2)
scalar gp_gam_miss = missing(e(gamma))
predict double gp_haz, hazard
predict double gp_med, median
scalar gp_haz1 = gp_haz[1]
scalar gp_med1 = gp_med[1]
drop gp_haz gp_med

* 4. Factor variables in anc(), noconstant, constant-only, offset, robust/cluster/opg/bhhh/nr bhhh
streg x1 i.g, d(weibull) anc(i.g c.z1#i.g)
scalar fv_ll = e(ll)
scalar fv_ll0 = e(ll_0)
scalar fv_chi2 = e(chi2)
scalar fv_dfm = e(df_m)
scalar fv_k = e(k)
scalar fv_rank = e(rank)

streg x1, d(weibull) time anc(z1) noconstant offset(off) nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-10)
scalar nc_ll = e(ll)
scalar nc_ll0_miss = missing(e(ll_0))
scalar nc_chi2 = e(chi2)
scalar nc_dfm = e(df_m)
scalar nc_k = e(k)
scalar nc_ctype_ok = ("`e(chi2type)'" == "Wald")

streg, d(weibull) anc(z1)
scalar co_ll = e(ll)
scalar co_ll0_miss = missing(e(ll_0))
scalar co_chi2_miss = missing(e(chi2))
scalar co_dfm = e(df_m)
scalar co_rank = e(rank)
scalar co_ctype_ok = ("`e(chi2type)'" == "Wald")

streg x1 x2, d(weibull) anc(z1) vce(cluster cl)
scalar cl_chi2 = e(chi2)
scalar cl_se_x1 = _se[_t:x1]
scalar cl_se_z1 = _se[ln_p:z1]

* Verify technique(bhhh) -> opg vs technique(nr bhhh) -> oim (M5 R2 P2-A)
streg x1 x2, d(weibull) anc(z1) technique(bhhh) nrtolerance(1e-10) tolerance(1e-10) ltolerance(1e-10)
scalar bhhh_vce_ok = ("`e(vce)'" == "opg")
scalar bhhh_se_z1 = _se[ln_p:z1]
streg x1 x2, d(weibull) technique(nr bhhh)
scalar nrbhhh_vce_ok = ("`e(vce)'" == "oim")
scalar nrbhhh_se_x1 = _se[_t:x1]

* 5. pweight + fweight with anc(z1)
stset t [pw=pw], failure(d)
streg x1, d(lognormal) anc(z1) vce(cluster cl)
scalar pw_ll = e(ll)
scalar pw_ll0 = e(ll_0)
scalar pw_chi2 = e(chi2)
scalar pw_se_z1 = _se[lnsigma:z1]

stset t [fw=fw], failure(d)
streg x1, d(weibull) anc(z1)
scalar fw_N = e(N)
scalar fw_ll = e(ll)
scalar fw_ll0 = e(ll_0)

* 6. Error codes & missing anc() contract
stset t, failure(d)
capture streg x1, d(exponential) anc()
scalar rc_exp_empty = _rc
capture streg x1, d(exponential) anc(z1)
scalar rc_exp_nonempty = _rc
capture streg x1, d(weibull) anc2(z1)
scalar rc_weib_anc2 = _rc
capture streg x1, d(weibull) anc(z1) anc(g)
scalar rc_dup_anc = _rc
capture streg, anc(z1)
scalar rc_replay_anc = _rc
capture streg x1, d(weibull) anc(nope)
scalar rc_undef_anc = _rc
capture streg x1, d(weibull) anc(s)
scalar rc_str_anc = _rc

replace z1 = . in 95
capture streg x1 if _n <= 80, d(weibull) anc(z1)
scalar rc_miss_outside = _rc
capture streg x1, d(weibull) anc(z1)
scalar rc_miss_inside = _rc
replace z1 = cos(95 * 0.53) + 0.3 * sin(95 * 0.89) in 95

gen int tid = _n
tsset tid
capture streg x1, d(weibull) anc(L.z1)
scalar rc_ts_anc = _rc

* 7. R2 regression coverage: P1-1 failure-free ancillary group, P2-1 pw Weibull AFT anc, P3s
clear
set obs 240
gen double u1 = mod(abs(sin(_n*12.9898)*43758.5453), 1)
gen double u2 = mod(abs(sin(_n*78.233)*12543.127), 1)
gen double u3 = mod(abs(cos(_n*37.719)*9631.77), 1)
gen double u4 = mod(abs(cos(_n*3.1717)*5501.31), 1)
gen double x1 = 2*u1 - 1
gen double x2 = invnormal(0.02 + 0.96*u2)
gen byte z = u3 > 0.55
gen double tt = (-ln(0.001 + 0.998*u4) * exp(-(0.5*x1 - 0.3*x2 + 0.4*z)))^(1/1.4) * 3
gen double ct = 1 + 6*u3
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen double pw = 0.5 + 1.5*u1
gen double off = 0.2*x1
gen byte zc0 = dd == 0 & tobs > 5
gen byte zc_lo = dd == 0 & tobs < 1.5
gen byte gg = 1 + mod(_n, 4)
replace gg = 5 if zc0 == 1
stset tobs, failure(dd)

streg x1 x2, d(weibull) anc(zc0) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_zc0_wph_conv = e(converged)
scalar r2_zc0_wph_ll = e(ll)
scalar r2_zc0_wph_ll0 = e(ll_0)
scalar r2_zc0_wph_b1 = _b[x1]
scalar r2_zc0_wph_se1 = _se[x1]

streg x1 x2, d(gompertz) anc(zc0)
scalar r2_zc0_gp_conv = e(converged)
scalar r2_zc0_gp_ll = e(ll)
scalar r2_zc0_gp_ll0 = e(ll_0)
scalar r2_zc0_gp_b1_ok = abs(_b[x1] - 0.43818) < 1e-4

streg x1 x2, d(lognormal) anc(zc0) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_zc0_ln_conv = e(converged)
scalar r2_zc0_ln_ll = e(ll)
scalar r2_zc0_ln_b1 = _b[x1]

streg x1 x2, d(loglogistic) anc(zc0) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_zc0_ll_conv = e(converged)
scalar r2_zc0_ll_ll = e(ll)
scalar r2_zc0_ll_b1 = _b[x1]

streg x1 x2, d(weibull) time anc(zc_lo) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_zclo_waft_conv = e(converged)
scalar r2_zclo_waft_ll = e(ll)
scalar r2_zclo_waft_ll0 = e(ll_0)
scalar r2_zclo_waft_b1 = _b[x1]
scalar r2_zclo_waft_se1 = _se[x1]

streg x1 x2, d(weibull) anc(i.gg) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_igg_wph_ll = e(ll)
scalar r2_igg_wph_b1 = _b[x1]

* P2-1: pweighted Weibull AFT with non-empty anc()
stset tobs [pw=pw], failure(dd)
streg x1 x2, d(weibull) time anc(z) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_pw_waft_ll = e(ll)
scalar r2_pw_waft_ll0 = e(ll_0)
streg x1 x2, d(weibull) time anc(z) noconstant nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r2_pw_waft_nc_ll = e(ll)
streg, d(weibull) time anc(z)
scalar r2_pw_waft_co_ll = e(ll)

* P3-10..14: offset1 macro, anc(, noconstant), anc(z,), option case/empty contracts, predict after drop anc var
stset tobs, failure(dd)
streg x1, d(weibull) offset(off) anc(z)
scalar r2_off1_w_ok = ("`e(offset)'" == "") & ("`e(offset1)'" == "off")
streg x1, d(exponential) offset(off)
scalar r2_off1_e_ok = ("`e(offset)'" == "") & ("`e(offset1)'" == "off")

streg x1 x2, d(weibull) anc(z, noconstant)
scalar r2_anc_nc_ll = e(ll)
scalar r2_anc_nc_ll0_miss = missing(e(ll_0))

streg x1 x2, d(weibull) anc(z,)
scalar r2_anc_comma_ll = e(ll)

capture streg x1 x2, d(weibull) ANC(z)
scalar r2_rc_uc_anc = _rc
capture streg x1 x2, d(weibull) anc( )
scalar r2_rc_sp_anc = _rc
capture streg x1 x2, d(weibull) anc2()
scalar r2_rc_empty_anc2 = _rc

gen byte ztmp = z
streg x1 x2, d(weibull) anc(ztmp)
drop ztmp
capture predict double p_after_drop, xb
scalar r2_rc_drop_anc_xb = _rc

* 8. R3 regression coverage: P1-1 low-time lognormal/loglogistic, P2-A large-t0, P2-B close-t0, P2-D grammar
gen long oid = _n
gen byte zc_lt2 = dd == 0 & tobs < 2
stset tobs, failure(dd)
streg x1 x2, d(lognormal) anc(zc_lt2)
scalar r3_lt2_ln_conv = e(converged)
scalar r3_lt2_ln_ll = e(ll)
scalar r3_lt2_ln_ll0 = e(ll_0)
scalar r3_lt2_ln_b1_ok = abs(_b[x1] - (-0.15615)) < 5e-4
streg x1 x2, d(loglogistic) anc(zc_lt2 x1)
scalar r3_lt2_ll_conv = e(converged)
scalar r3_lt2_ll_ll = e(ll)
scalar r3_lt2_ll_ll0 = e(ll_0)
scalar r3_lt2_ll_b1_ok = abs(_b[x1] - (-0.1728)) < 5e-4

stset tobs [pw=pw], failure(dd)
streg x1 x2, d(lognormal) anc(zc_lt2)
scalar r3_pw_lt2_ln_conv = e(converged)
scalar r3_pw_lt2_ln_ll = e(ll)
scalar r3_pw_lt2_ln_b1_ok = abs(_b[x1] - (-0.13079)) < 5e-4

* P2-A: large delayed-entry t0 = 1e4 Weibull AFT + anc(z)
preserve
gen double t0v = 1e4
replace tobs = tobs + 1e4
stset tobs, failure(dd) time0(t0v) id(oid)
streg x1 x2, d(weibull) time anc(z) nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
scalar r3_p2a_conv = e(converged)
scalar r3_p2a_ll = e(ll)
scalar r3_p2a_b1 = _b[x1]
scalar r3_p2a_bc = _b[_cons]
scalar r3_p2a_az = [ln_p]_b[z]
scalar r3_p2a_ac = [ln_p]_b[_cons]
restore

* P2-B: tight delayed-entry t0 = 0.999 * tobs Weibull PH & Gompertz
preserve
gen double t0v = tobs * 0.999
stset tobs, failure(dd) time0(t0v) id(oid)
streg x1 x2, d(weibull)
scalar r3_p2b_wph_conv = e(converged)
scalar r3_p2b_wph_ll = e(ll)
scalar r3_p2b_wph_b_ok = abs(_b[x1] - 0.1870424) < 1e-5 & abs(_b[x2] - (-0.1521655)) < 1e-5
streg x1 x2, d(gompertz)
scalar r3_p2b_gp_conv = e(converged)
scalar r3_p2b_gp_ll = e(ll)
scalar r3_p2b_gp_b1 = _b[x1]
restore

* P2-D & P3-6: distribution-specific anc() / anc2() grammar matrix
stset tobs, failure(dd)
capture streg x1 x2, d(lognormal) anc(z, noconstant)
scalar r3_rc_ln_ancnc = _rc
capture streg x1 x2, d(loglogistic) anc(z, noconstant)
scalar r3_rc_ll_ancnc = _rc
capture streg x1 x2, d(gompertz) anc(z, noconstant)
scalar r3_rc_gp_ancnc = _rc
capture streg x1 x2, d(lognormal) anc( )
scalar r3_rc_ln_ancsp = _rc
capture streg x1 x2, d(loglogistic) anc( )
scalar r3_rc_ll_ancsp = _rc
capture streg x1 x2, d(gompertz) anc( )
scalar r3_rc_gp_ancsp = _rc
capture streg x1 x2, d(weibull) anc(,)
scalar r3_rc_w_ancc = _rc
capture streg x1 x2, d(loglogistic) anc(,)
scalar r3_rc_ll_ancc = _rc
capture streg x1 x2, d(weibull) anc(z, constant)
scalar r3_rc_w_anccon = _rc
capture streg x1 x2, d(weibull) anc() anc(z)
scalar r3_rc_anc_e_z = _rc
capture streg x1 x2, d(weibull) anc(z) anc()
scalar r3_rc_anc_z_e = _rc
capture streg x1 x2, d(weibull) anc2() anc2()
scalar r3_rc_dup_anc2 = _rc

* 9. R4 regression coverage: P1-A both-equation failure-free, P1-B interior basin preservation,
*    P2-1 runaway e(rank)/SE>0, P3-5 anc(z, con) & anc() anc(), P3-6 all-censored loglogistic
stset tobs, failure(dd)
streg x1 zc0, d(lognormal) anc(zc0)
scalar r4_a3_conv = e(converged)
scalar r4_a3_ll = e(ll)
scalar r4_a3_ll0 = e(ll_0)
scalar r4_a3_b1 = _b[x1]
scalar r4_a3_bc = _b[_cons]

capture streg x1 x2, d(weibull) anc(z, con)
scalar r4_rc_w_con = _rc
capture streg x1 x2, d(lognormal) anc(z, con)
scalar r4_rc_ln_con = _rc
capture streg x1 x2, d(loglogistic) anc(z, con)
scalar r4_rc_ll_con = _rc
capture streg x1 x2, d(lognormal) anc() anc()
scalar r4_rc_ln_dup = _rc
capture streg x1 x2, d(loglogistic) anc() anc()
scalar r4_rc_ll_dup = _rc
capture streg x1 x2, d(gompertz) anc() anc()
scalar r4_rc_gp_dup = _rc
capture streg x1 x2, d(weibull) anc() anc()
scalar r4_rc_w_dup = _rc
capture streg x1 x2, d(exponential) anc() anc()
scalar r4_rc_e_dup = _rc

preserve
replace dd = 0
stset tobs, failure(dd)
streg x1, d(loglogistic) anc(z)
scalar r4_p36_conv = e(converged)
scalar r4_p36_ll = e(ll)
scalar r4_p36_ll0 = abs(e(ll_0)) < 1e-6
restore

* D6: V1, V1i0, V2 (interior basin preserved!), V3 (both-eq Weibull AFT), V3c (i.g5 both-eq)
clear
set obs 220
gen double u1 = mod(abs(sin(_n*7.3391)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double gam = 0.15 + 0.25*zb
gen double tt = ln(1 - gam*ln(0.001 + 0.998*u4)/exp(-2 + 0.5*w1))/gam
gen double ct = 1 + 6*u5
gen byte dd0 = tt <= ct
gen double tobs = min(tt, ct)

gen byte zr = inlist(_n, 7, 58, 131, 202)
gen byte dd = cond(zr, 0, dd0)
stset tobs, failure(dd)
streg w1 w2, d(lognormal) anc(zr)
scalar r4_v1_conv = e(converged)
scalar r4_v1_rank = e(rank)
scalar r4_v1_ll = e(ll)
scalar r4_v1_ll0 = e(ll_0)
scalar r4_v1_b1 = _b[w1]
scalar r4_v1_azr = [lnsigma]_b[zr]
streg w1 w2, d(lognormal) anc(zr) iterate(0)
scalar r4_v1i0_conv = e(converged)
scalar r4_v1i0_ll = e(ll)
scalar r4_v1i0_ll0_m = missing(e(ll_0))

streg w1 w2 zr, d(weibull) time anc(zr)
scalar r4_v3_conv = e(converged)
scalar r4_v3_ll = e(ll)
scalar r4_v3_ll0 = e(ll_0)
scalar r4_v3_b1_ok = abs(_b[w1] - (-0.38775)) < 5e-4
local k1_se1_ok = abs(_se[w1] - 0.08302) < 1e-4
matrix R5_K1 = (e(converged), e(ll), e(ll_0), r4_v3_b1_ok, `k1_se1_ok')

gen byte zr2 = mod(_n + 20, 37) == 0
gen byte dd2 = cond(zr2, 0, dd0)
stset tobs, failure(dd2)
streg w1 w2, d(loglogistic) anc(zr2)
scalar r4_v2_conv = e(converged)
scalar r4_v2_rank = e(rank)
scalar r4_v2_ll = e(ll)
scalar r4_v2_ll0 = e(ll_0)
scalar r4_v2_b1 = _b[w1]
scalar r4_v2_azr = [lngamma]_b[zr2]

gen byte g5 = 1 + (u5 > 0.5) + (u5 > 0.8) + (u5 > 0.95)
replace g5 = 5 if inlist(_n, 7, 58, 131, 202)
gen byte dd5 = cond(g5 == 5, 0, dd0)
stset tobs, failure(dd5)
streg w1 i.g5, d(lognormal) anc(i.g5)
scalar r4_v3c_conv = e(converged)
scalar r4_v3c_rank = e(rank)
scalar r4_v3c_ll = e(ll)
scalar r4_v3c_ll0 = e(ll_0)
scalar r4_v3c_b1 = _b[w1]
matrix R5_K3 = (e(converged), e(rank), e(ll), e(ll_0), _b[w1])

* D4: V3b (both-eq lognormal), V4 & V4b (runaway anc e(rank)=5 and SE>0)
clear
set obs 300
gen double u1 = mod(abs(sin(_n*7.3391)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double pp = exp(0.1 + 1.6*zb)
gen double tt = (-ln(0.001 + 0.998*u4) * exp(-(0.4*w1 - 0.3*w2)))^(1/pp) * 4
gen double ct = 1.5 + 7*u5
gen byte dd0 = tt <= ct
gen double tobs = min(tt, ct)

gen byte zr = inlist(_n, 7, 58, 131, 202)
gen byte dd = cond(zr, 0, dd0)
stset tobs, failure(dd)
streg w1 w2 zr, d(lognormal) anc(zr)
scalar r4_v3b_conv = e(converged)
scalar r4_v3b_rank = e(rank)
scalar r4_v3b_ll = e(ll)
scalar r4_v3b_ll0 = e(ll_0)
scalar r4_v3b_b1_ok = abs(_b[w1] - (-0.2423869)) < 1e-5

gen byte zr4 = mod(_n, 60) == 0
gen byte dd4 = cond(zr4, 0, dd0)
stset tobs, failure(dd4)
streg w1 w2, d(weibull) anc(zr4)
scalar r4_v4_conv = e(converged)
scalar r4_v4_rank = e(rank)
scalar r4_v4_ll = e(ll)
scalar r4_v4_ll0 = e(ll_0)
scalar r4_v4_b1_ok = abs(_b[w1] - 0.3858116) < 1e-5
scalar r4_v4_se_pos = ([ln_p]_se[zr4] > 0)
streg w1 w2, d(gompertz) anc(zr4)
scalar r4_v4b_conv = e(converged)
scalar r4_v4b_rank = e(rank)
scalar r4_v4b_ll = e(ll)
scalar r4_v4b_ll0 = e(ll_0)
scalar r4_v4b_b1_ok = abs(_b[w1] - 0.42725) < 5e-4
scalar r4_v4b_se_pos = ([gamma]_se[zr4] > 0)

* 10. R5 regression coverage: P1-1 (L1, L2), P1-2 (T1/T4/T7 tight times incl. plain Weibull PH),
*     P2-1 (K1/K2/K3 rank/df_m/SE), P2-2 (L3 double failure-free), P3-1 (3+ anc() -> r(198))
capture streg w1, d(lognormal) anc() anc() anc()
local rc_a1 = _rc
capture streg w1, d(loglogistic) anc() anc() anc(zb)
local rc_a2 = _rc
capture streg w1, d(gompertz) anc() anc() anc()
local rc_a3 = _rc
capture streg w1, d(weibull) anc() anc() anc()
local rc_a4 = _rc
capture streg w1, d(exponential) anc() anc() anc()
local rc_a5 = _rc
matrix R5_ANC3 = (`rc_a1', `rc_a2', `rc_a3', `rc_a4', `rc_a5')

* P1-2: Tightly clustered survival times (`1e-7`, `1e-4`, `1e-6`)
clear
set obs 200
gen double u = mod(abs(sin(_n*7.3391)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129)*18233.71), 1)
gen double w1 = invnormal(0.02 + 0.96*u)
gen double w2 = 2*u2
gen byte zb = mod(_n, 3) == 0
gen byte dd = mod(_n, 10) < 7

gen double tobs7 = 3 + mod(_n, 5)*1e-7
stset tobs7, failure(dd)
streg w1, d(lognormal) anc(zb) nolog
matrix R5_TIGHT = (e(converged), e(rank), e(df_m), e(ll), e(ll_0))
streg w1, d(loglogistic) anc(zb) nolog
matrix R5_TIGHT = R5_TIGHT \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0))
streg w1, d(weibull) nolog nrtolerance(1e-12) tolerance(1e-12) ltolerance(1e-12)
matrix V_T1F5 = e(V)
matrix R5_TIGHT = R5_TIGHT \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0))
matrix R5_TIGHT = R5_TIGHT \ (_b[w1], _b[_cons], _se[_cons], sqrt(V_T1F5[3,3]), e(chi2))

gen double tobs4 = 3 + mod(_n, 5)*1e-4
stset tobs4, failure(dd)
streg w1, d(weibull) anc(zb) nolog
matrix R5_TIGHT = R5_TIGHT \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0))

gen double tobs6 = 3 + mod(_n, 5)*1e-6
stset tobs6, failure(dd)
streg w1 w2, d(loglogistic) anc(w1) nolog
matrix R5_TIGHT = R5_TIGHT \ (e(converged), e(rank), e(chi2), e(ll), e(ll_0))

* P1-1 (L1 delayed-entry loglogistic, L2 lognormal), P2-1 (K2 single-obs), P2-2 (L3 double ff)
clear
set obs 260
gen double u1 = mod(abs(sin(_n*7.3391 + 42)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129 + 42)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361 + 42)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719 + 42)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071 + 42)*27644.437), 1)
gen double u7 = mod(abs(sin(_n*6.1803 + 42)*22307.11), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double gam = 0.15 + 0.25*zb
gen double tt = ln(1 - gam*ln(0.001 + 0.998*u4)/exp(-2 + 0.5*w1))/gam
gen double ct = 1 + 6*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = inlist(_n, 7, 58, 131)
replace dd = 0 if zr
gen byte zq = mod(_n + 1, 41) == 0 & !zr
replace dd = 0 if zq
gen double t0 = tobs*0.5*u7
stset tobs, failure(dd) enter(time t0)
streg w1 w2, d(loglogistic) anc(zr) nolog
matrix R5_FF = (e(converged), e(rank), e(df_m), e(ll), e(ll_0))

clear
set obs 180
gen double u1 = mod(abs(sin((_n + 357)*7.6268)*24652.117), 1)
gen double u2 = mod(abs(cos((_n + 358)*4.4006)*18254.71), 1)
gen double u3 = mod(abs(sin((_n + 359)*2.5238)*9994.31), 1)
gen double u4 = mod(abs(cos((_n + 360)*6.0596)*31358.9), 1)
gen double u5 = mod(abs(sin((_n + 361)*0.9947999999999999)*27665.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double tt = (-ln(0.001 + 0.998*u4) * exp(-(0.4*w1 - 0.3*w2)))^(1/(exp(0.2 + 0.4*zb))) * 4
gen double ct = 1.5 + 7*u5
gen byte dd0 = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = mod(_n, 4) == 1
gen byte zq = mod(_n + 1, 41) == 0 & !zr
gen byte dd = cond(zr | zq, 0, dd0)
stset tobs, failure(dd)
streg w1 w2, d(lognormal) anc(zr) nolog
matrix R5_FF = R5_FF \ (e(converged), e(rank), e(df_m), _b[w1], e(ll))

* K2: single failure-free observation
clear
set obs 140
gen double u1 = mod(abs(sin(_n*7.3391 + 21)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129 + 21)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361 + 21)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719 + 21)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071 + 21)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double sig = exp(-0.3 + 0.7*zb)
gen double tt = exp(1.2 + 0.4*w1 - 0.3*w2 + sig*invnormal(0.005 + 0.99*u4))
gen double ct = 1.5 + 9*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = (_n == 17)
replace dd = 0 if zr
gen byte zq = mod(_n + 1, 41) == 0 & !zr
replace dd = 0 if zq
stset tobs, failure(dd)
streg w1 w2, d(lognormal) anc(zr) nolog
local k2_b1_ok = abs(_b[w1] - 0.47582) < 1e-4
matrix R5_FF = R5_FF \ (e(converged), e(rank), e(df_m), `k2_b1_ok', e(ll))
matrix R5_FF = R5_FF \ R5_K1 \ R5_K3

* 11. R6 regression coverage: P1-2 (noconstant & offset on tight/shifted times + Gompertz 1e-9/1e-10),
*     P1-3 (calendar-time delayed-entry Weibull PH anc()), P1-4 (D.a/D.b lognormal anc() LL & SEs),
*     P2-1 (E.a/E.b/E.c rank/df_m/SEs), P2-2 (r2a3:a327 Weibull anc() e(ll_0))
clear
set obs 240
gen double u1 = mod(abs(sin(_n*7.3391 + 7)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129 + 7)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361 + 7)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719 + 7)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071 + 7)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte g2 = 1 + (u3 > 0.5)
gen byte dd = u4 < 0.75
gen double tx = 1990 + 10*u2
stset tx, failure(dd)
streg w1, d(weibull) noconstant nolog
matrix R6_P12 = (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg w1, d(weibull) time noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg ibn.g2 w1, d(weibull) time noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg w1, d(weibull) noconstant anc(g2) nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg w1, d(weibull) time offset(u1) nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0))
streg w1, d(lognormal) noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg w1, d(exponential) noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
stset tx, failure(dd) enter(time 1990)
streg w1, d(weibull) noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg w1, d(weibull) time noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))
streg w1, d(exponential) noconstant nolog
matrix R6_P12 = R6_P12 \ (e(converged), e(rank), e(df_m), e(ll), missing(e(ll_0)))

* P1-3: Calendar-time delayed-entry Weibull PH anc() (C.a, C.c, Ls1990ed1c4) + P2-2 (r2a3:a327)
clear
set obs 240
gen double u1 = mod(abs(sin(_n*7.3391 + 11)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129 + 11)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361 + 11)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719 + 11)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071 + 11)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double tt = (-ln(0.001 + 0.998*u4) * exp(-(0.4*w1 - 0.3*w2)))^(1/(exp(0.2 + 0.4*zb))) * 4
gen double ct = 1.5 + 7*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen double tx = tobs + 1990
stset tx, failure(dd) enter(time 1990)
streg w1 w2, d(weibull) anc(zb) nolog
local p13_0_ok = abs(_b[w1] - 0.32980) < 1e-4 & abs(_se[w1] - 0.0993) < 1e-3
matrix R6_P13 = (e(converged), e(rank), e(df_m), e(ll), e(ll_0), `p13_0_ok')
stset tx, failure(dd)
streg w1 w2, d(weibull) anc(zb) nolog
local p13_1_ok = abs(_b[w1] - 0.39212) < 2e-4 & abs(_se[w1] - 0.1017) < 1e-3
matrix R6_P13 = R6_P13 \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0), `p13_1_ok')
gen double t_m9 = tobs * 1e-9
stset t_m9, failure(dd)
streg w1 w2, d(gompertz) nolog
matrix R6_P13 = R6_P13 \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0), _b[w1])

* Ls1990ed1c4 (lognormal DGP shifted +1990, Weibull PH anc(zb))
clear
set obs 240
gen double u1 = mod(abs(sin((_n + 884)*8.0515)*24683.117), 1)
gen double u2 = mod(abs(cos((_n + 885)*4.8253)*18285.71), 1)
gen double u3 = mod(abs(sin((_n + 886)*2.9485)*10025.31), 1)
gen double u4 = mod(abs(cos((_n + 887)*6.4843)*31389.9), 1)
gen double u5 = mod(abs(sin((_n + 888)*1.4195)*27696.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double tt = exp(((1 + 0.5*w1) - 0.3*w2) + 0.7*invnormal(0.001 + 0.998*u4))
gen double ct = 3 + 20*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen double tx = tobs + 1990
stset tx, failure(dd) enter(time 1990)
streg w1 w2, d(weibull) anc(zb) nolog
local p13_3_ok = abs(_b[w1] - (-0.64004)) < 1e-4 & abs(_se[w1] - 0.0763897) < 1e-4
matrix R6_P13 = R6_P13 \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0), `p13_3_ok')

* P2-2: r2a3:a327 (tobs + 1000, time0(1000), id(oid), Weibull PH anc(z))
clear
set obs 240
gen long oid = _n
gen double u1 = mod(abs(sin(_n*12.9898)*43758.5453), 1)
gen double u2 = mod(abs(sin(_n*78.233)*12543.127), 1)
gen double u3 = mod(abs(cos(_n*37.719)*9631.77), 1)
gen double u4 = mod(abs(cos(_n*3.1717)*5501.31), 1)
gen double x1 = 2*u1 - 1
gen double x2 = invnormal(0.02 + 0.96*u2)
gen byte z = u3 > 0.55
gen double tt = (-ln(0.001 + 0.998*u4) * exp(-(0.5*x1 - 0.3*x2 + 0.4*z)))^(1/1.4) * 3
gen double ct = 1 + 6*u3
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen double tobs1k = tobs + 1000
gen double t0v = 1000
stset tobs1k, failure(dd) time0(t0v) id(oid)
streg x1 x2, d(weibull) anc(z) nolog
* With such times the constant and the shape lie on a flat ridge. Every point with g'inv(-H)g < 1e-5
* counts as converged, in Stata too, and such points differ by about 1e-3 standard errors here.
local p13_4_ok = abs(_b[x1] - 0.4914449) < 1e-3*_se[x1] & abs(_b[x2] - (-0.3395349)) < 1e-3*_se[x2]
matrix R6_P13 = R6_P13 \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0), `p13_4_ok')

* P1-4: D.a & D.b (lognormal anc(zc0 x1) and [fw=fw] anc(zc0) exact LL, b, SEs)
gen int fw = 1 + mod(_n, 3)
gen byte zc0 = dd == 0 & tobs < 2
stset tobs, failure(dd)
streg x1 x2, d(lognormal) anc(zc0 x1) nolog
local da_ok = abs(_b[x1] - (-0.1510235)) < 1e-5 & abs(_b[x2] - 0.1308257) < 1e-5 & abs(_se[x1] - 0.04304) < 1e-4 & abs(_se[x2] - 0.042537) < 1e-5 & abs(_se[_cons] - 0.05749) < 1e-4
matrix R6_P14 = (e(converged), e(rank), e(df_m), e(ll), e(ll_0), `da_ok')
stset tobs [fw=fw], failure(dd)
streg x1 x2, d(lognormal) anc(zc0) nolog
local db_ok = abs(_b[x1] - (-0.1651676)) < 1e-5 & abs(_b[x2] - 0.1448038) < 1e-5 & abs(_se[x1] - 0.030583) < 1e-5 & abs(_se[x2] - 0.030224) < 1e-5 & abs(_se[_cons] - 0.040851) < 1e-5
matrix R6_P14 = R6_P14 \ (e(converged), e(rank), e(df_m), e(ll), e(ll_0), `db_ok')

* P2-1: E.a, E.b, E.c (rank, df_m, main SEs, missing e(ll_0) on E.c)
clear
set obs 200
gen double u1 = mod(abs(sin(_n*7.3391 + 31)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129 + 31)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361 + 31)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719 + 31)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071 + 31)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double sig = exp(-0.3 + 0.7*zb)
gen double tt = exp(1.2 + 0.4*w1 - 0.3*w2 + sig*invnormal(0.005 + 0.99*u4))
gen double ct = 1.5 + 9*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = mod(_n, 17) == 0
replace dd = 0 if zr
stset tobs, failure(dd)
streg w1 w2, d(lognormal) anc(zr) nolog
local ea_b1_ok = abs(_b[w1] - 0.4160916) < 1e-5
matrix R6_P21 = (e(rank), e(df_m), missing(e(ll_0)), e(ll), `ea_b1_ok', _se[w1], _se[w2], _se[_cons])

clear
set obs 260
gen double u1 = mod(abs(sin(_n*7.3391 + 42)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129 + 42)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361 + 42)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719 + 42)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071 + 42)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double gam = 0.15 + 0.25*zb
gen double tt = ln(1 - gam*ln(0.001 + 0.998*u4)/exp(-2 + 0.5*w1))/gam
gen double ct = 1 + 6*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = mod(_n, 4) == 1
replace dd = 0 if zr
gen byte zq = mod(_n + 1, 41) == 0 & !zr
replace dd = 0 if zq
stset tobs, failure(dd)
streg w1 w2, d(weibull) time anc(zr) nolog
local eb_ok = abs(_b[w1] - (-0.180536)) < 5e-5 & abs(_se[w1] - 0.07689) < 5e-5 & abs(_se[w2] - 0.10830) < 5e-5 & abs(_se[_cons] - 0.10533) < 5e-5
matrix R6_P21 = R6_P21 \ (e(rank), e(df_m), missing(e(ll_0)), e(ll), `eb_ok', round(_se[w1], 1e-4), round(_se[w2], 1e-4), round(_se[_cons], 1e-4))
streg w1 w2, d(lognormal) anc(zr zq) nolog
local ec_ok = abs(_b[w1] - (-0.219506)) < 5e-5 & abs(_se[w1] - 0.076857) < 5e-5 & abs(_se[w2] - 0.14838) < 5e-5 & abs(_se[_cons] - 0.16509) < 5e-5
matrix R6_P21 = R6_P21 \ (e(rank), e(df_m), missing(e(ll_0)), round(e(ll), 1e-2), `ec_ok', round(_se[w1], 1e-4), round(_se[w2], 1e-4), round(_se[_cons], 1e-4))

* 12. R7 regression coverage: P1-1 (Weibull PH anc(..., noconstant) on calendar/shifted times),
*     P2-1 (plain Weibull AFT with delayed entry on tight 1e-4 times),
*     P2-2 (fit_anc_at_boundary interior optimum recovery on D.a & An25pd2c0),
*     P2-3 (e(ll_0) & LR chi2 preserved on Mbigfd2c5 & Mbigfd3c1)
clear
set obs 300
gen double u1 = mod(abs(sin(_n*7.3391)*24631.117), 1)
gen double u3 = mod(abs(sin(_n*2.2361)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071)*27644.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen byte zb = u3 > 0.6
gen double tt = (-ln(0.001 + 0.998*u4)*exp(-0.4*w1))^(1/1.6)*4
gen double ct = 1.5 + 7*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen double tx = 1990 + tobs
stset tx, failure(dd)
streg w1, d(weibull) anc(zb, noconstant) nolog
matrix R7_P11 = (e(converged), e(rank), e(df_m), e(ll), _b[w1], _se[w1])
streg, d(weibull) anc(zb, noconstant) nolog
matrix R7_P11 = R7_P11 \ (e(converged), e(rank), e(df_m), e(ll), _b[_cons], _se[_cons])
streg w1, d(weibull) anc(zb w1, noconstant) nolog
matrix R7_P11 = R7_P11 \ (e(converged), e(rank), e(df_m), e(ll), _b[w1], _se[w1])
streg w1, d(weibull) anc(zb, noconstant) vce(robust) nolog
matrix R7_P11 = R7_P11 \ (e(converged), e(rank), e(df_m), e(ll), _b[w1], _se[w1])
stset tx, failure(dd) enter(time 1990)
streg w1, d(weibull) anc(zb, noconstant) nolog
matrix R7_P11 = R7_P11 \ (e(converged), e(rank), e(df_m), e(ll), round(_b[w1], 1e-5), _se[w1])
gen double tx21 = 21000 + 30*tobs
stset tx21, failure(dd)
streg w1, d(weibull) anc(zb, noconstant) nolog
matrix R7_P11 = R7_P11 \ (e(converged), e(rank), e(df_m), e(ll), round(_b[w1], 1e-5), _se[w1])
gen double tx500 = 500 + tobs
stset tx500 if _n <= 150, failure(dd)
streg w1, d(weibull) anc(ibn.zb, noconstant) nolog
local ibn_b1 = abs(_b[w1] - 0.431342) < 1e-5
local ibn_se1 = abs(_se[w1] - 0.118527) < 1e-5
matrix R7_P11 = R7_P11 \ (e(converged), e(rank), e(df_m), e(ll), `ibn_b1', `ibn_se1')

* P2-1: N.a, N.d (tx = 5 + tobs*1e-4, enter(time 5) and time0(5), plain Weibull AFT)
gen double tx5 = 5 + tobs*1e-4
stset tx5, failure(dd) enter(time 5)
streg w1, d(weibull) time nolog
matrix R7_P2 = (e(converged), e(rank), e(ll), e(ll_0), e(chi2), _b[w1])
gen double t0_5 = 5
stset tx5, failure(dd) time0(t0_5)
streg w1, d(weibull) time nolog
matrix R7_P2 = R7_P2 \ (e(converged), e(rank), e(ll), e(ll_0), e(chi2), _b[w1])

* P2-1: Ge4ed2c0 (Gompertz DGP, tx = 5 + tobs*1e-4, enter(time 5), plain Weibull AFT)
clear
set obs 280
gen double u1 = mod(abs(sin((_n + 1581)*8.6132)*24724.117), 1)
gen double u2 = mod(abs(cos((_n + 1582)*5.387)*18326.71), 1)
gen double u4 = mod(abs(cos((_n + 1584)*7.046)*31430.9), 1)
gen double u5 = mod(abs(sin((_n + 1585)*1.9812)*27737.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen double tt = ln(1 - 0.15*ln(0.001 + 0.998*u4)/exp(-2 + 0.5*w1))/0.15
gen double ct = 1 + 6*u5
gen byte dd = tt <= ct
gen double tx = 5 + min(tt, ct)*1e-4
stset tx, failure(dd) enter(time 5)
streg w1 w2, d(weibull) time nolog
matrix R7_P2 = R7_P2 \ (e(converged), e(rank), e(ll), e(ll_0), e(chi2), _b[w1])

* P2-2: D.a (fweighted loglogistic anc(zr w1) interior optimum) & An25pd2c0
clear
set obs 140
gen double u1 = mod(abs(sin((_n + 1428)*8.4899)*24715.117), 1)
gen double u2 = mod(abs(cos((_n + 1429)*5.2637)*18317.71), 1)
gen double u3 = mod(abs(sin((_n + 1430)*3.3869)*10057.31), 1)
gen double u4 = mod(abs(cos((_n + 1431)*6.9227)*31421.9), 1)
gen double u5 = mod(abs(sin((_n + 1432)*1.8579)*27728.437), 1)
gen double u8 = mod(abs(cos((_n + 1435)*2.565)*20021.5), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen int fw = 1 + floor(3*u8)
gen double tt = exp((1 + 0.5*w1 - 0.3*w2) + (exp(-0.3 + 0.3*zb))*invnormal(0.001 + 0.998*u4))
gen double ct = 4 + 10*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = mod(_n + 4, 17) == 0
replace dd = 0 if zr
stset tobs [fw=fw], failure(dd)
streg w1 w2, d(loglogistic) anc(zr w1) nolog
matrix R7_P2 = R7_P2 \ (e(converged), e(rank), e(ll), e(ll_0), e(chi2), _b[w1])

clear
set obs 210
gen double u1 = mod(abs(sin((_n + 1207)*8.3118)*24702.117), 1)
gen double u2 = mod(abs(cos((_n + 1208)*5.0856)*18304.71), 1)
gen double u3 = mod(abs(sin((_n + 1209)*3.2088)*10044.31), 1)
gen double u4 = mod(abs(cos((_n + 1210)*6.7446)*31408.9), 1)
gen double u5 = mod(abs(sin((_n + 1211)*1.6798)*27715.437), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen double tt = (-ln(0.001 + 0.998*u4) * exp(-(0.4*w1 - 0.3*w2)))^(1/(exp(0.1 + 0.3*zb))) * 4
gen double ct = 2 + 5*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = mod(_n, 9) == 2
replace dd = 0 if zr
stset tobs, failure(dd)
streg w1 w2, d(lognormal) anc(zr) nolog
local an25_ok = abs(_b[w1] - (-0.283272)) < 1e-5 & abs(_se[w1] - 0.117611) < 1e-5
matrix R7_P2 = R7_P2 \ (e(converged), e(rank), e(ll), e(ll_0), e(chi2), `an25_ok')

* P2-3: Mbigfd2c5 & Mbigfd3c1 (preserve e(ll_0) and LR chi2 instead of Wald 1e9)
clear
set obs 350
gen double u1 = mod(abs(sin((_n + 1445)*8.5036)*24716.117), 1)
gen double u2 = mod(abs(cos((_n + 1446)*5.2774)*18318.71), 1)
gen double u3 = mod(abs(sin((_n + 1447)*3.4006)*10058.31), 1)
gen double u4 = mod(abs(cos((_n + 1448)*6.9364)*31422.9), 1)
gen double u5 = mod(abs(sin((_n + 1449)*1.8716)*27729.437), 1)
gen double u6 = mod(abs(cos((_n + 1450)*4.4811)*15570.863), 1)
gen double u8 = mod(abs(cos((_n + 1452)*2.5787)*20022.5), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen byte g4 = 1 + (u6 > 0.3) + (u6 > 0.6) + (u6 > 0.85)
gen int fw = 1 + floor(3*u8)
gen double tt = ln(1 - 0.3*ln(0.001 + 0.998*u4)/exp(-1.8 + 0.3*w1))/0.3
gen double ct = 1 + 4*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
gen byte zr = g4 == 1
replace dd = 0 if zr
stset tobs [fw=fw], failure(dd)
streg w1 w2, d(lognormal) anc(zr zb) nolog
local mb2_ok = ("`e(chi2type)'" == "LR") & abs(e(ll_0) - (-657.8933)) < 1e-3 & abs(e(chi2) - 19.0418) < 2e-3 & abs(_b[w1] - (-0.3011356)) < 2e-6
matrix R7_P2 = R7_P2 \ (e(converged), e(rank), e(ll), round(e(ll_0), 1e-2), round(e(chi2), 1e-2), `mb2_ok')
streg w1 w2, d(loglogistic) anc(zr w1) nolog
local mb3_ok = ("`e(chi2type)'" == "LR") & abs(e(ll_0) - (-658.365785)) < 1e-4 & abs(e(chi2) - 32.09737) < 1e-4 & abs(_b[w1] - (-0.3220375)) < 1e-6
matrix R7_P2 = R7_P2 \ (e(converged), e(rank), e(ll), e(ll_0), round(e(chi2), 1e-3), `mb3_ok')

* 13. R8 regression coverage: R7 P1 (lognormal/Weibull-AFT dummy-set anc(..., noconstant) on
*     calendar years, %td, %tc, and 5 + t*1e-4) and R7 P2 (covariate-only anc(..., noconstant)
*     with delayed entry and large-scale Weibull PH)
clear
set obs 300
gen double u1 = mod(abs(sin(_n*7.3391)*24631.117), 1)
gen double u2 = mod(abs(cos(_n*4.1129)*18233.71), 1)
gen double u3 = mod(abs(sin(_n*2.2361)*9973.31), 1)
gen double u4 = mod(abs(cos(_n*5.7719)*31337.9), 1)
gen double u5 = mod(abs(sin(_n*0.7071)*27644.437), 1)
gen double u6 = mod(abs(cos(_n*3.3166)*15485.863), 1)
gen double w1 = invnormal(0.02 + 0.96*u1)
gen double w2 = 2*u2
gen byte zb = u3 > 0.6
gen byte g4 = 1 + (u6 > 0.3) + (u6 > 0.6) + (u6 > 0.85)
gen double tt = (-ln(0.001 + 0.998*u4)*exp(-(0.4*w1 - 0.3*w2)))^(1/1.6)*4
gen double ct = 1.5 + 7*u5
gen byte dd = tt <= ct
gen double tobs = min(tt, ct)
* P1-a: WD calendar years, lognormal anc(ibn.zb, noconstant)
gen double tx_cal = 2020 + tobs/12
stset tx_cal, failure(dd)
streg, d(lognormal) anc(ibn.zb, noconstant) nolog
local r8a = [lnsigma]_b[1.zb]
matrix R8_P12 = (e(converged), e(rank), e(ll), _b[_cons], `r8a')
* P1-b: WD %td daily dates, lognormal anc(ibn.g4, noconstant) & anc(ibn.zb, noconstant)
gen double tx_td = td(01jan2020) + tobs
stset tx_td, failure(dd)
streg, d(lognormal) anc(ibn.g4, noconstant) nolog
local r8a = [lnsigma]_b[4.g4]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), _b[_cons], `r8a')
streg, d(lognormal) anc(ibn.zb, noconstant) nolog
local r8a = [lnsigma]_b[1.zb]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), _b[_cons], `r8a')
* P1-e4: WD 5 + t*1e-4, Weibull AFT anc(ibn.g4, noconstant) plain and enter(time 5)
gen double tx_e4 = 5 + tobs*1e-4
stset tx_e4, failure(dd)
streg w1 w2, d(weibull) time anc(ibn.g4, noconstant) nolog
local r8a = [ln_p]_b[4.g4]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), _b[_cons], `r8a')
stset tx_e4, failure(dd) enter(time 5)
streg w1 w2, d(weibull) time anc(ibn.zb, noconstant) nolog
local r8a = [ln_p]_b[1.zb]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), _b[_cons], round(`r8a', 1e-3))
* P2-wph100e: delayed-entry Weibull PH anc(zb w1, noconstant) on 100 + tobs
gen double tx_100 = 100 + tobs
stset tx_100, failure(dd) enter(time 100)
streg w1 w2, d(weibull) anc(zb w1, noconstant) nolog
local r8a = [ln_p]_b[w1]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), round(_b[w1], 1e-4), round(`r8a', 1e-4))
* LD setup for P1-c (%tc), P2-a (20 + tobs, time0), P2-ln3 (3 + tobs, enter), and large-scale Weibull PH
replace tt = exp(1 + 0.5*w1 - 0.3*w2 + 0.7*invnormal(0.001 + 0.998*u4))
replace ct = 3 + 20*u5
replace dd = tt <= ct
replace tobs = min(tt, ct)
gen double tx_tc = tc(01jan2020 00:00:00) + 3600000*tobs
stset tx_tc, failure(dd)
streg w1 w2, d(lognormal) anc(ibn.g4, noconstant) nolog
local r8a = [lnsigma]_b[4.g4]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), _b[_cons], `r8a')
gen double tx_20 = 20 + tobs
gen double tz_20 = 20 + tobs*0.3*u6
stset tx_20, failure(dd) time0(tz_20)
streg w1 w2, d(weibull) time anc(zb w1, noconstant) nolog
local r8a = [ln_p]_b[w1]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), round(_b[w1], 1e-3), round(`r8a', 1e-3))
streg w1 w2, d(weibull) anc(zb w1, noconstant) nolog
local r8a = [ln_p]_b[w1]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), round(_b[w1], 1e-3), round(`r8a', 1e-3))
gen double tx_3 = 3 + tobs
stset tx_3, failure(dd) enter(time 3)
streg w1 w2, d(lognormal) anc(zb, noconstant) nolog
local r8a = [lnsigma]_b[zb]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), _b[w1], `r8a')
gen double tx_k5 = tobs*2e5
stset tx_k5, failure(dd)
streg w1 w2, d(weibull) anc(w1, noconstant) nolog
local r8a = [ln_p]_b[w1]
matrix R8_P12 = R8_P12 \ (e(converged), e(rank), e(ll), round(_b[w1], 1e-3), round(`r8a', 1e-4))

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m7_streg_ancillary", script)
        .timeout_secs(120)
        .require_scalars(scalars(&[
            "wph_ll",
            "wph_ll0",
            "wph_chi2",
            "wph_dfm",
            "wph_p",
            "wph_rank",
            "wph_k",
            "wph_keq",
            "wph_kaux_miss",
            "wph_auxp_miss",
            "wph_test_chi2",
            "wph_noeform_ok",
            "waft_ll",
            "waft_ll0",
            "waft_chi2",
            "waft_z1",
            "waft_p_xb1",
            "waft_p_stdp1",
            "waft_p_hr1",
            "waft_p_med1",
            "waft_p_mean1",
            "waft_p_lnt1",
            "waft_p_haz1",
            "waft_p_surv1",
            "waft_p_cs1",
            "waft_p_mg1",
            "waft_p_dv1",
            "waft_p_sc1_1",
            "waft_p_sc2_1",
            "waft_miss95_xb",
            "waft_miss95_stdp",
            "waft_miss95_dep",
            "waft_sc2_lbl_ok",
            "ln_ll",
            "ln_ll0",
            "ln_chi2",
            "ln_sig_miss",
            "ln_med1",
            "ln_mean1",
            "ln_sc2_1",
            "ln_miss95_med",
            "ln_miss95_mean_m",
            "ln_sc2_lbl_ok",
            "ll_ll",
            "ll_ll0",
            "ll_chi2",
            "ll_gam_miss",
            "ll_mean1",
            "gp_ll",
            "gp_ll0",
            "gp_chi2",
            "gp_gam_miss",
            "gp_haz1",
            "gp_med1",
            "fv_ll",
            "fv_ll0",
            "fv_chi2",
            "fv_dfm",
            "fv_k",
            "fv_rank",
            "nc_ll",
            "nc_ll0_miss",
            "nc_chi2",
            "nc_dfm",
            "nc_k",
            "nc_ctype_ok",
            "co_ll",
            "co_ll0_miss",
            "co_chi2_miss",
            "co_dfm",
            "co_rank",
            "co_ctype_ok",
            "cl_chi2",
            "cl_se_x1",
            "cl_se_z1",
            "bhhh_vce_ok",
            "bhhh_se_z1",
            "nrbhhh_vce_ok",
            "nrbhhh_se_x1",
            "pw_ll",
            "pw_ll0",
            "pw_chi2",
            "pw_se_z1",
            "fw_N",
            "fw_ll",
            "fw_ll0",
            "rc_exp_empty",
            "rc_exp_nonempty",
            "rc_weib_anc2",
            "rc_dup_anc",
            "rc_replay_anc",
            "rc_undef_anc",
            "rc_str_anc",
            "rc_miss_outside",
            "rc_miss_inside",
            "rc_ts_anc",
            "r2_zc0_wph_conv",
            "r2_zc0_wph_ll",
            "r2_zc0_wph_ll0",
            "r2_zc0_wph_b1",
            "r2_zc0_wph_se1",
            "r2_zc0_gp_conv",
            "r2_zc0_gp_ll",
            "r2_zc0_gp_ll0",
            "r2_zc0_gp_b1_ok",
            "r2_zc0_ln_conv",
            "r2_zc0_ln_ll",
            "r2_zc0_ln_b1",
            "r2_zc0_ll_conv",
            "r2_zc0_ll_ll",
            "r2_zc0_ll_b1",
            "r2_zclo_waft_conv",
            "r2_zclo_waft_ll",
            "r2_zclo_waft_ll0",
            "r2_zclo_waft_b1",
            "r2_zclo_waft_se1",
            "r2_igg_wph_ll",
            "r2_igg_wph_b1",
            "r2_pw_waft_ll",
            "r2_pw_waft_ll0",
            "r2_pw_waft_nc_ll",
            "r2_pw_waft_co_ll",
            "r2_off1_w_ok",
            "r2_off1_e_ok",
            "r2_anc_nc_ll",
            "r2_anc_nc_ll0_miss",
            "r2_anc_comma_ll",
            "r2_rc_uc_anc",
            "r2_rc_sp_anc",
            "r2_rc_empty_anc2",
            "r2_rc_drop_anc_xb",
            "r3_lt2_ln_conv",
            "r3_lt2_ln_ll",
            "r3_lt2_ln_ll0",
            "r3_lt2_ln_b1_ok",
            "r3_lt2_ll_conv",
            "r3_lt2_ll_ll",
            "r3_lt2_ll_ll0",
            "r3_lt2_ll_b1_ok",
            "r3_pw_lt2_ln_conv",
            "r3_pw_lt2_ln_ll",
            "r3_pw_lt2_ln_b1_ok",
            "r3_p2a_conv",
            "r3_p2a_ll",
            "r3_p2a_b1",
            "r3_p2a_bc",
            "r3_p2a_az",
            "r3_p2a_ac",
            "r3_p2b_wph_conv",
            "r3_p2b_wph_ll",
            "r3_p2b_wph_b_ok",
            "r3_p2b_gp_conv",
            "r3_p2b_gp_ll",
            "r3_p2b_gp_b1",
            "r3_rc_ln_ancnc",
            "r3_rc_ll_ancnc",
            "r3_rc_gp_ancnc",
            "r3_rc_ln_ancsp",
            "r3_rc_ll_ancsp",
            "r3_rc_gp_ancsp",
            "r3_rc_w_ancc",
            "r3_rc_ll_ancc",
            "r3_rc_w_anccon",
            "r3_rc_anc_e_z",
            "r3_rc_anc_z_e",
            "r3_rc_dup_anc2",
            "r4_a3_conv",
            "r4_a3_ll",
            "r4_a3_ll0",
            "r4_a3_b1",
            "r4_a3_bc",
            "r4_rc_w_con",
            "r4_rc_ln_con",
            "r4_rc_ll_con",
            "r4_rc_ln_dup",
            "r4_rc_ll_dup",
            "r4_rc_gp_dup",
            "r4_rc_w_dup",
            "r4_rc_e_dup",
            "r4_p36_conv",
            "r4_p36_ll",
            "r4_p36_ll0",
            "r4_v1_conv",
            "r4_v1_rank",
            "r4_v1_ll",
            "r4_v1_ll0",
            "r4_v1_b1",
            "r4_v1_azr",
            "r4_v1i0_conv",
            "r4_v1i0_ll",
            "r4_v1i0_ll0_m",
            "r4_v3_conv",
            "r4_v3_ll",
            "r4_v3_ll0",
            "r4_v3_b1_ok",
            "r4_v2_conv",
            "r4_v2_rank",
            "r4_v2_ll",
            "r4_v2_ll0",
            "r4_v2_b1",
            "r4_v2_azr",
            "r4_v3c_conv",
            "r4_v3c_rank",
            "r4_v3c_ll",
            "r4_v3c_ll0",
            "r4_v3c_b1",
            "r4_v3b_conv",
            "r4_v3b_rank",
            "r4_v3b_ll",
            "r4_v3b_ll0",
            "r4_v3b_b1_ok",
            "r4_v4_conv",
            "r4_v4_rank",
            "r4_v4_ll",
            "r4_v4_ll0",
            "r4_v4_b1_ok",
            "r4_v4_se_pos",
            "r4_v4b_conv",
            "r4_v4b_rank",
            "r4_v4b_ll",
            "r4_v4b_ll0",
            "r4_v4b_b1_ok",
            "r4_v4b_se_pos",
        ]))
        .require_matrices(matrices(&[
            "B_WPH",
            "V_WPH",
            "RT_WPH",
            "RT_WPH_REP",
            "RT_WPH_HR",
            "B_WAFT",
            "V_WAFT",
            "B_LN",
            "V_LN",
            "B_LL",
            "V_LL",
            "B_GP",
            "V_GP",
            "R5_ANC3",
            "R5_TIGHT",
            "R5_FF",
            "R6_P12",
            "R6_P13",
            "R6_P14",
            "R6_P21",
            "R7_P11",
            "R7_P2",
            "R8_P12",
        ]));
    run(&case);
}

#[test]
fn wave2f_m8_suest_weights_ext_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 150
gen int cl = ceil(_n / 10)
gen str4 clstr = "g" + string(cl)
gen int clmiss = cl
replace clmiss = . in 25
gen int clmiss_out = cl
replace clmiss_out = . in 1/10
gen double x1 = sin(_n * 0.37) + 0.3 * cos(_n * 0.13)
gen double x2 = cos(_n * 0.53) - 0.2 * sin(_n * 0.41)
gen double xcol = 2 * x1 + 3 * x2
gen int g = mod(_n, 3)
gen double off = 0.15 * sin(_n * 0.23)
gen double expo = 1.0 + 0.5 * abs(cos(_n * 0.31))
gen double aw = 0.5 + mod(_n * 7, 9) / 3.0
gen double iw = 0.25 + mod(_n * 5, 11) / 4.0
gen int fw = 1 + mod(_n, 4)

gen double ylat = 2.0 + 0.9 * x1 - 0.6 * x2 + 0.5 * (g == 1) + 0.8 * sin(_n * 1.19)
gen double y1 = ylat
gen double y2 = ylat
replace y1 = . in 1/25
replace y2 = 1.5 in 1/25
replace y1 = 2.5 in 26/50
replace y2 = . in 26/50
replace y1 = floor(ylat) in 51/95
replace y2 = ceil(ylat) + 0.5 in 51/95
gen double yt = max(0.5, min(3.2, ylat))
gen double lbv = 0.8 + 0.3 * (g == 1)
gen double ytv = max(lbv, ylat)
gen byte yb1 = (0.5 * x1 - 0.4 * x2 + 0.6 * sin(_n * 0.91)) > 0
gen byte yb2 = (-0.3 * x1 + 0.7 * x2 + 0.5 * cos(_n * 0.73)) > 0
gen int ord = cond(ylat < 1.3, 1, cond(ylat < 2.2, 3, cond(ylat < 3.0, 5, 8)))
gen int mcat = cond(ylat < 1.6, 0, cond(ylat < 2.6, 1, 2))
gen int cnt = round(exp(0.8 + 0.6 * x1 - 0.4 * x2 + 1.4 * sin(_n * 2.31) + 0.9 * cos(_n * 3.77)))

* 1. Weighted regress/intreg/tobit with [aw=] across subsamples + string cluster
regress ylat x1 x2 [aw=aw] if _n > 10
est store rg_aw
intreg y1 y2 x1 x2 [aw=aw]
est store ir_aw
tobit yt x1 x2 [aw=aw] if _n <= 135, ll(0.5) ul(3.2)
est store tb_aw
suest rg_aw ir_aw tb_aw
scalar aw_N = e(N)
scalar aw_rank = e(rank)
scalar aw_wtype_ok = ("`e(wtype)'" == "aweight")
scalar aw_eq_ok = ("`e(eqnames1)'" == "mean lnvar" & "`e(eqnames2)'" == "model lnsigma" & "`e(eqnames3)'" == "yt /var(e.yt)")
matrix AW_B = e(b)
matrix AW_V = e(V)
matrix AW_PC = e(b_pclass)

suest rg_aw ir_aw tb_aw, vce(cluster clstr)
scalar awc_Nc = e(N_clust)
matrix AWC_V = e(V)

* 2. Weighted [iw=] across regress, logit, probit, intreg, tobit, nbreg, ologit, mlogit
regress ylat x1 x2 [iw=iw]
est store rg_iw
logit yb1 x1 x2 [iw=iw]
est store lg_iw
probit yb2 x1 x2 [iw=iw] if _n > 10
est store pr_iw
intreg y1 y2 x1 x2 [iw=iw]
est store ir_iw
tobit yt x1 x2 [iw=iw], ll(0.5)
est store tb_iw
nbreg cnt x1 x2 [iw=iw]
est store nb_iw
ologit ord x1 x2 [iw=iw]
est store ol_iw
mlogit mcat x1 x2 [iw=iw]
est store ml_iw
suest rg_iw lg_iw pr_iw ir_iw tb_iw nb_iw ol_iw ml_iw
scalar iw_N = e(N)
scalar iw_rank = e(rank)
scalar iw_wtype_ok = ("`e(wtype)'" == "iweight")
matrix IW_B = e(b)
matrix IW_V = e(V)

* 3. Weighted [fw=] unclustered & clustered across intreg, tobit (bare ll), poisson, nbreg, oprobit, mlogit
intreg y1 y2 x1 x2 [fw=fw]
est store ir_fw
tobit yt x1 x2 [fw=fw], ll
est store tb_fw
poisson cnt x1 x2 [fw=fw]
est store po_fw
nbreg cnt x1 x2 [fw=fw]
est store nb_fw
oprobit ord x1 x2 [fw=fw]
est store op_fw
mlogit mcat x1 x2 [fw=fw]
est store ml_fw
suest ir_fw tb_fw po_fw nb_fw op_fw ml_fw
scalar fw_N = e(N)
scalar fw_rank = e(rank)
scalar fw_wtype_ok = ("`e(wtype)'" == "fweight")
matrix FW_V = e(V)
suest ir_fw tb_fw po_fw nb_fw op_fw ml_fw, vce(cluster cl)
scalar fwc_N = e(N)
scalar fwc_Nc = e(N_clust)
matrix FWC_V = e(V)

* 4. Unweighted extended estimators with exposure/offset, constant dispersion, custom baseoutcome, factor/collinear/noconstant
poisson cnt x1 x2, exposure(expo)
est store pois_e
nbreg cnt x1 x2, exposure(expo)
est store nb_e
nbreg cnt x1 x2, dispersion(constant) offset(off)
est store nbc_o
ologit ord x1 x2
est store ol_u
oprobit ord x1 x2, offset(off)
est store op_o
suest pois_e nb_e nbc_o ol_u op_o, vce(cluster cl)
scalar ext_N = e(N)
scalar ext_rank = e(rank)
scalar ext_eq_ok = ("`e(eqnames2)'" == "cnt /lnalpha" & "`e(eqnames3)'" == "cnt /lndelta" & "`e(eqnames4)'" == "ord /cut1 /cut2 /cut3")
matrix EXT_B = e(b)
matrix EXT_V = e(V)
matrix EXT_PC = e(b_pclass)

regress ylat i.g x1 x2 xcol, noconstant
est store rg_nc
intreg y1 y2 i.g x1 x2 xcol, noconstant
est store ir_nc
tobit ytv i.g x1 x2 xcol, ll(lbv)
est store tb_v
mlogit mcat i.g x1 xcol, baseoutcome(0)
est store ml_b0
suest rg_nc ir_nc tb_v ml_b0
matrix FV_B = e(b)
matrix FV_V = e(V)
matrix FV_PC = e(b_pclass)
test [rg_nc_mean]x1 = [ir_nc_model]x1
scalar test_cross_chi2 = r(chi2)
lincom [rg_nc_mean]x1 - [tb_v_ytv]x1
scalar lc_cross_est = r(estimate)
scalar lc_cross_se = r(se)

* Single-model suest (equations not prefixed) + replay
suest ir_nc
scalar s1_eq_ok = ("`e(eqnames1)'" == "model lnsigma" & "`: coleq e(b)'" == "model model model model model model lnsigma")
matrix S1_V = e(V)
capture suest
scalar rc_replay = _rc

* 5. Contract error codes
regress ylat x1 x2 [pw=aw]
est store r_pw
capture suest r_pw
scalar rc_pw = _rc

capture suest rg_aw rg_iw
scalar rc_wmismatch = _rc

regress ylat x1 x2 [aw=iw]
est store r_aw_diff
capture suest rg_aw r_aw_diff
scalar rc_wexpmismatch = _rc

regress ylat x1 x2 [aw = aw]
est store r_aw_sp
capture suest rg_aw r_aw_sp
scalar rc_wexpspace = _rc

regress ylat x1 x2, vce(robust)
est store r_rob
capture suest r_rob
scalar rc_vce_rob = _rc

regress ylat x1 x2, vce(hc2)
est store r_hc2
capture suest r_hc2
scalar rc_vce_hc2 = _rc

regress ylat x1 x2, vce(hc3)
est store r_hc3
capture suest r_hc3
scalar rc_vce_hc3 = _rc

regress ylat x1 x2 if _n > 10
est store r_sub
capture suest r_sub, vce(cluster clmiss_out)
scalar rc_clmiss_out = _rc
capture suest r_sub, vce(cluster clmiss)
scalar rc_clmiss_in = _rc

capture suest r_sub r_sub
scalar rc_dupm = _rc
scalar dupm_k = colsof(e(b))
scalar dupm_rank = e(rank)

areg ylat x1 x2, absorb(cl)
est store a_m
capture suest a_m
scalar rc_areg = _rc

gen double tt = 1 + abs(ylat)
gen byte dd = (ylat > 1.5)
stset tt, failure(dd)
stcox x1 x2
est store cx1
capture suest cx1
scalar rc_stcox = _rc

* 6. Survey-estimated (`svy:`) models in `suest` + `suest ..., svy` + `subpop()` + FPC + singleunit
gen int sv_str = 1 + mod(_n - 1, 3)
gen int sv_psu = ceil(_n / 5)
gen double sv_fpc = 120
gen byte sv_sub = (_n > 20)
svyset sv_psu [pw=aw], strata(sv_str) fpc(sv_fpc)
svy: regress ylat x1 x2
est store sv_rg
svy: logit yb1 x1 x2
est store sv_lg
svy: probit yb2 x1 x2
est store sv_pr
svy: poisson cnt x1 x2
est store sv_po
svy: ologit ord x1 x2
est store sv_ol
svy: oprobit ord x1 x2
est store sv_op
suest sv_rg sv_lg sv_pr sv_po sv_ol sv_op
scalar svy_N = e(N)
scalar svy_Npop = e(N_pop)
scalar svy_Nstr = e(N_strata)
scalar svy_Npsu = e(N_psu)
scalar svy_dfr = e(df_r)
scalar svy_rank = e(rank)
scalar svy_meta_ok = ("`e(prefix)'" == "svy" & "`e(vce)'" == "linearized" & "`e(vcetype)'" == "Linearized" & "`e(wtype)'" == "pweight" & "`e(su1)'" == "sv_psu" & "`e(strata1)'" == "sv_str" & "`e(fpc1)'" == "sv_fpc")
scalar svy_eq_ok = ("`e(eqnames1)'" == "_" & "`e(eqnames2)'" == "yb1" & "`e(eqnames5)'" == "ord /cut1 /cut2 /cut3")
matrix SVY_B = e(b)
matrix SVY_V = e(V)
test [sv_rg]x1 = [sv_lg_yb1]x1
scalar svy_test_F = r(F)
scalar svy_test_df = r(df)
scalar svy_test_dfr = r(df_r)
lincom [sv_rg]x1 - [sv_pr_yb2]x1
scalar svy_lc_est = r(estimate)
scalar svy_lc_se = r(se)
scalar svy_lc_df = r(df)

* Single-model svy: regress + subpop() + explicit `, svy` on `[iw=]` + unweighted svyset + error codes
suest sv_rg
scalar svy1_coleq_ok = ("`: coleq e(b)'" == "_ _ _" & "`e(eqnames1)'" == "_")
matrix SVY1_V = e(V)

svy, subpop(sv_sub): regress ylat x1 x2
est store sv_sp1
svy: logit yb1 x1 x2
est store sv_sp2
suest sv_sp1 sv_sp2
scalar svysub_N = e(N)
scalar svysub_dfr = e(df_r)
matrix SVYSUB_V = e(V)

regress ylat x1 x2 [iw=aw]
est store iw_sv1
logit yb1 x1 x2 [iw=aw]
est store iw_sv2
suest iw_sv1 iw_sv2, svy
scalar svyopt_ok = ("`e(prefix)'" == "svy" & "`e(vce)'" == "linearized")
matrix SVYOPT_V = e(V)

svyset sv_psu, strata(sv_str)
svy: regress ylat x1 x2
est store uw_sv1
svy: logit yb1 x1 x2
est store uw_sv2
suest uw_sv1 uw_sv2
scalar svyuw_Npop = e(N_pop)
matrix SVYUW_V = e(V)

svyset sv_psu [pw=aw], strata(sv_str) fpc(sv_fpc)
capture suest sv_rg r_sub
scalar rc_svy_mix = _rc
capture suest sv_rg sv_lg, vce(cluster cl)
scalar rc_svy_cl = _rc
capture suest r_sub, svy
scalar rc_svy_plain_opt = _rc
svy: mean ylat
est store sv_mn
capture suest sv_mn
scalar rc_svy_mean = _rc

* Zero-weight survey observations (kept in e(sample), even with missing depvar) + negative iweight
gen double pw_z = aw
replace pw_z = 0 if mod(_n, 15) == 0
gen double ylat_z = ylat
replace ylat_z = . if pw_z == 0 & mod(_n, 30) == 0
svyset sv_psu [pw=pw_z], strata(sv_str)
svy: regress ylat_z x1 x2
est store svz_rg
svy: logit yb1 x1 x2
est store svz_lg
suest svz_rg svz_lg
scalar svz_N = e(N)
scalar svz_Npop = e(N_pop)
scalar svz_dfr = e(df_r)
matrix SVZ_V = e(V)

svy, subpop(sv_sub): regress ylat_z x1 x2
est store svz_sp
suest svz_sp svz_lg
scalar svzsp_N = e(N)
scalar svzsp_Npop = e(N_pop)
matrix SVZSP_V = e(V)

gen double iw_neg = aw
regress ylat x1 x2 [iw=iw_neg]
est store miw_neg
replace iw_neg = -1 if mod(_n, 20) == 0
suest miw_neg
scalar iwn_N = e(N)
matrix IWN_V = e(V)

gen double aw_zmod = aw
regress ylat x1 x2 [aw=aw_zmod]
est store maw_zmod
replace aw_zmod = 0 if _n <= 5
suest maw_zmod
scalar awz_N = e(N)
matrix AWZ_V = e(V)
replace aw_zmod = -2 if _n == 1
capture suest maw_zmod
scalar rc_aw_neg = _rc

* P1-3: Scale-invariant analytic OIM bread on svy: ologit / oprobit / mlogit (1e8 & 1e-8)
gen double x1_macro = x1 * 1e8
gen double x1_micro = x1 * 1e-8
svyset sv_psu [pw=aw], strata(sv_str)
svy: ologit ord x1_macro x2
est store ol_macro
svy: regress ylat x1_macro x2
est store rg_macro
suest ol_macro rg_macro
scalar olmac_rank = e(rank)
scalar olmac_v11 = e(V)[1,1]
scalar olmac_v22 = e(V)[2,2]
scalar olmac_v66 = e(V)[6,6]
svy: oprobit ord x1_macro x2
est store op_macro
suest op_macro rg_macro
scalar opmac_rank = e(rank)
scalar opmac_v11 = e(V)[1,1]
scalar opmac_v22 = e(V)[2,2]
svy: ologit ord x1_micro x2
est store ol_micro
svy: regress ylat x1_micro x2
est store rg_micro
suest ol_micro rg_micro
scalar olmic_rank = e(rank)
scalar olmic_v11 = e(V)[1,1]
scalar olmic_v22 = e(V)[2,2]
svy: oprobit ord x1_micro x2
est store op_micro
suest op_micro rg_micro
scalar opmic_rank = e(rank)
scalar opmic_v11 = e(V)[1,1]
scalar opmic_v22 = e(V)[2,2]
mlogit mcat x1_macro x2 [iw=aw]
est store ml_macro
regress ylat x1_macro x2 [iw=aw]
est store rg_iw_macro
suest ml_macro rg_iw_macro, svy
scalar mlmac_rank = e(rank)
scalar mlmac_v11 = e(V)[1,1]
scalar mlmac_v22 = e(V)[2,2]

* P1-4: Active svyset (dof(#), updated svyset, differing fit-time svysets, svyset clear, neg pw under ,svy)
svyset sv_psu [pw=aw], strata(sv_str) dof(9)
svy: regress ylat x1 x2
est store s_dof1
svy: logit yb1 x1 x2
est store s_dof2
suest s_dof1 s_dof2
scalar svydof_dfr = e(df_r)
matrix SVYDOF_V = e(V)

svyset cl [pw=aw]
suest s_dof1 s_dof2
scalar svyupd_dfr = e(df_r)
scalar svyupd_nst = e(N_strata)
scalar svyupd_ok = ("`e(su1)'" == "cl")
matrix SVYUPD_V = e(V)

svy: logit yb1 x1 x2
est store s_diff2
suest s_dof1 s_diff2
scalar svydiff_dfr = e(df_r)
matrix SVYDIFF_V = e(V)

svyset, clear
capture suest s_dof1 s_dof2
scalar rc_svy_clear = _rc

gen double pw_neg_svy = aw
regress ylat x1 x2 [iw=pw_neg_svy]
est store miw_svyneg
svyset sv_psu [pw=pw_neg_svy], strata(sv_str)
replace pw_neg_svy = -1 in 3
capture suest miw_svyneg, svy
scalar rc_svy_pwneg = _rc
svyset sv_psu [iw=pw_neg_svy], strata(sv_str)
capture suest miw_svyneg, svy
scalar rc_svy_iwneg = _rc

* P2-2: strL PSU variable in svyset + suest
gen strL psu_strl = "psu_" + string(sv_psu)
svyset psu_strl [pw=aw], strata(sv_str)
svy: regress ylat x1 x2
est store s_strl1
svy: logit yb1 x1 x2
est store s_strl2
suest s_strl1 s_strl2
scalar strl_N = e(N)
scalar strl_Npsu = e(N_psu)
matrix STRL_V = e(V)

* P2-1: Active `.` in suest namelist (multi-model, single-model, svy, tobit /, dedup, empty)
regress ylat x1 x2
est store m_dot_r
logit yb1 x1 x2
suest m_dot_r .
scalar dot2_ok = ("`e(names)'" == "m_dot_r ." & "`: coleq e(b)'" == "m_dot_r_mean m_dot_r_mean m_dot_r_mean m_dot_r_lnvar _LAST_yb1 _LAST_yb1 _LAST_yb1")
matrix DOT2_V = e(V)

tobit yt x1 x2, ll(0.5)
suest m_dot_r .
scalar dot_tob_ok = ("`: coleq e(b)'" == "m_dot_r_mean m_dot_r_mean m_dot_r_mean m_dot_r_lnvar _LAST_yt _LAST_yt _LAST_yt /_LAST")

logit yb1 x1 x2
suest . .
scalar dot1_ok = ("`e(names)'" == "." & "`: coleq e(b)'" == "yb1 yb1 yb1")

svyset sv_psu [pw=aw], strata(sv_str)
svy: logit yb1 x1 x2
est store sv_dot_l
svy: regress ylat x1 x2
suest sv_dot_l .
scalar svydot_ok = ("`e(names)'" == "sv_dot_l ." & "`: coleq e(b)'" == "sv_dot_l_yb1 sv_dot_l_yb1 sv_dot_l_yb1 _LAST _LAST _LAST")
matrix SVYDOT_V = e(V)

ereturn clear
capture suest .
scalar rc_dot_empty = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m8_suest_weights_ext", script)
        .tolerances(1e-6, 1e-6)
        .require_scalars(scalars(&[
            "aw_N",
            "aw_rank",
            "aw_wtype_ok",
            "aw_eq_ok",
            "awc_Nc",
            "iw_N",
            "iw_rank",
            "iw_wtype_ok",
            "fw_N",
            "fw_rank",
            "fw_wtype_ok",
            "fwc_N",
            "fwc_Nc",
            "ext_N",
            "ext_rank",
            "ext_eq_ok",
            "test_cross_chi2",
            "lc_cross_est",
            "lc_cross_se",
            "s1_eq_ok",
            "rc_replay",
            "rc_pw",
            "rc_wmismatch",
            "rc_wexpmismatch",
            "rc_wexpspace",
            "rc_vce_rob",
            "rc_vce_hc2",
            "rc_vce_hc3",
            "rc_clmiss_out",
            "rc_clmiss_in",
            "rc_dupm",
            "dupm_k",
            "dupm_rank",
            "rc_areg",
            "rc_stcox",
            "svy_N",
            "svy_Npop",
            "svy_Nstr",
            "svy_Npsu",
            "svy_dfr",
            "svy_rank",
            "svy_meta_ok",
            "svy_eq_ok",
            "svy_test_F",
            "svy_test_df",
            "svy_test_dfr",
            "svy_lc_est",
            "svy_lc_se",
            "svy_lc_df",
            "svy1_coleq_ok",
            "svysub_N",
            "svysub_dfr",
            "svyopt_ok",
            "svyuw_Npop",
            "rc_svy_mix",
            "rc_svy_cl",
            "rc_svy_plain_opt",
            "rc_svy_mean",
            "svz_N",
            "svz_Npop",
            "svz_dfr",
            "svzsp_N",
            "svzsp_Npop",
            "iwn_N",
            "awz_N",
            "rc_aw_neg",
            "olmac_rank",
            "olmac_v11",
            "olmac_v22",
            "olmac_v66",
            "opmac_rank",
            "opmac_v11",
            "opmac_v22",
            "olmic_rank",
            "olmic_v11",
            "olmic_v22",
            "opmic_rank",
            "opmic_v11",
            "opmic_v22",
            "mlmac_rank",
            "mlmac_v11",
            "mlmac_v22",
            "svydof_dfr",
            "svyupd_dfr",
            "svyupd_nst",
            "svyupd_ok",
            "svydiff_dfr",
            "rc_svy_clear",
            "rc_svy_pwneg",
            "rc_svy_iwneg",
            "strl_N",
            "strl_Npsu",
            "dot2_ok",
            "dot_tob_ok",
            "dot1_ok",
            "svydot_ok",
            "rc_dot_empty",
        ]))
        .require_matrices(matrices(&[
            "AW_B",
            "AW_V",
            "AW_PC",
            "AWC_V",
            "IW_B",
            "IW_V",
            "FW_V",
            "FWC_V",
            "EXT_B",
            "EXT_V",
            "EXT_PC",
            "FV_B",
            "FV_V",
            "FV_PC",
            "S1_V",
            "SVY_B",
            "SVY_V",
            "SVY1_V",
            "SVYSUB_V",
            "SVYOPT_V",
            "SVYUW_V",
            "SVZ_V",
            "SVZSP_V",
            "IWN_V",
            "AWZ_V",
            "SVYDOF_V",
            "SVYUPD_V",
            "SVYDIFF_V",
            "STRL_V",
            "DOT2_V",
            "SVYDOT_V",
        ]));
    run(&case);
}

#[test]
fn wave2f_m8_predict_rstandard_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 80
gen int grp = ceil(_n / 10)
gen int c1 = mod(_n, 4)
gen int c2 = mod(_n, 3)
gen double x1 = sin(_n * 0.41) + 0.2 * cos(_n * 0.19)
gen double x2 = cos(_n * 0.57) - 0.1 * sin(_n * 0.33)
gen double xcol = 2 * x1 - x2
gen double off = 0.2 * sin(_n * 0.17)
gen double y = 1.2 + 0.7 * x1 - 0.4 * x2 + 0.3 * grp + 0.6 * sin(_n * 1.27)
gen byte yb = (0.5 * x1 - 0.3 * x2 + 0.7 * sin(_n * 0.89)) > 0
gen double aw = 0.5 + mod(_n * 7, 11) / 3.0
gen double pw = 0.7 + mod(_n * 5, 9) / 4.0
gen double iw = 1.0 + mod(_n * 5, 7) / 4.0
gen int fw = 1 + mod(_n, 4)

* 1. regress unweighted with if (in-sample & out-of-sample rows, labels, types, abbreviations)
regress y x1 x2 if _n <= 60
predict r_rst, rstandard
predict r_rstu, rstudent
predict r_hat, hat
predict r_lev, leverage
scalar reg_lbl_ok = ("`: variable label r_rst'" == "Standardized residuals" & "`: variable label r_rstu'" == "Studentized residuals" & "`: variable label r_hat'" == "Leverage" & "`: variable label r_lev'" == "Leverage")
scalar reg_type_ok = ("`: type r_rst'" == "float" & "`: type r_hat'" == "float")
summarize r_rst
scalar reg_rst_N = r(N)
scalar reg_rst_m = r(mean)
scalar reg_rst_sd = r(sd)
scalar reg_rst_r5 = r_rst[5]
scalar reg_rst_r70 = r_rst[70]
summarize r_rstu
scalar reg_rstu_N = r(N)
scalar reg_rstu_m = r(mean)
scalar reg_rstu_sd = r(sd)
scalar reg_rstu_r5 = r_rstu[5]
scalar reg_rstu_r70 = r_rstu[70]
summarize r_hat
scalar reg_hat_N = r(N)
scalar reg_hat_m = r(mean)
scalar reg_hat_sd = r(sd)
scalar reg_hat_r5 = r_hat[5]
scalar reg_hat_r70 = r_hat[70]
scalar reg_lev_eq_hat = (abs(r_lev[5] - r_hat[5]) < 1e-12 & abs(r_lev[70] - r_hat[70]) < 1e-12)

capture predict r_rs_bad, rs
scalar rc_reg_rs = _rc
capture predict r_rst_ab, rst
scalar rc_reg_rst_ab = _rc
capture predict r_rstu_ab, rstu
scalar rc_reg_rstu_ab = _rc
capture predict r_h_ab, h
scalar rc_reg_h_ab = _rc
capture predict r_l_ab, l
scalar rc_reg_l_ab = _rc
capture predict r_combo, rstandard hat
scalar rc_combo = _rc
capture predict x1, rstandard
scalar rc_exist = _rc

* 2. regress weights, VCEs, noconstant + factor + collinear
regress y i.c1 x1 x2 xcol, noconstant
predict double nc_rst, rstandard
predict double nc_rstu, rstudent
predict double nc_hat, hat
summarize nc_rst
scalar nc_rst_m = r(mean)
scalar nc_rst_sd = r(sd)
summarize nc_rstu
scalar nc_rstu_m = r(mean)
summarize nc_hat
scalar nc_hat_m = r(mean)
scalar nc_hat_sd = r(sd)

regress y x1 x2 [fw=fw]
predict fw_rst, rstandard
predict fw_rstu, rstudent
predict fw_hat, hat
summarize fw_rst
scalar regfw_rst_m = r(mean)
summarize fw_rstu
scalar regfw_rstu_m = r(mean)
summarize fw_hat
scalar regfw_hat_m = r(mean)

regress y x1 x2 [aw=aw]
capture predict aw_rst, rstandard
scalar rc_regaw_rst = _rc
capture predict aw_rstu, rstudent
scalar rc_regaw_rstu = _rc
predict aw_hat, hat
summarize aw_hat
scalar regaw_hat_m = r(mean)
scalar regaw_hat_sd = r(sd)

regress y x1 x2 [iw=iw]
capture predict iw_rst, rstandard
scalar rc_regiw_rst = _rc
predict iw_hat, hat
summarize iw_hat
scalar regiw_hat_m = r(mean)

regress y x1 x2 [pw=pw]
capture predict pw_rst, rstandard
scalar rc_regpw_rst = _rc
capture predict pw_hat, hat
scalar rc_regpw_hat = _rc

regress y x1 x2, vce(robust)
capture predict rob_rst, rstandard
scalar rc_regrob_rst = _rc
capture predict rob_hat, hat
scalar rc_regrob_hat = _rc

regress y x1 x2, vce(hc2)
capture predict hc2_rst, rstandard
scalar rc_reghc2_rst = _rc

* 3. Exact unit leverage (h == 1 -> missing), df_r == 1 (rstudent missing), perfect fit (finite hat, missing rst/rstu), dropped depvar
preserve
clear
set obs 8
gen byte d1 = (_n == 1)
gen double depv = cond(_n == 1, 10, mod(_n, 3))
regress depv d1
predict double ul_rs, rstandard
predict double ul_rt, rstudent
predict double ul_h, hat
scalar ul_h1 = ul_h[1]
scalar ul_rs1_miss = missing(ul_rs[1])
scalar ul_rt1_miss = missing(ul_rt[1])
scalar ul_rs2 = ul_rs[2]
scalar ul_rt2 = ul_rt[2]

drop depv
capture predict d_rs, rstandard
scalar rc_dropy_rst = _rc
capture predict d_rt, rstudent
scalar rc_dropy_rstu = _rc
capture predict d_h, hat
scalar rc_dropy_hat = _rc
restore

preserve
keep in 1/4
regress y x1 x2
predict df1_rst, rstandard
predict df1_rstu, rstudent
predict df1_hat, hat
scalar df1_rst_2 = df1_rst[2]
scalar df1_rstu_2_miss = missing(df1_rstu[2])
scalar df1_hat_2 = df1_hat[2]
restore

preserve
clear
set obs 10
gen double z1 = _n
gen byte d1 = (_n == 1)
gen double yp = 2 + 3 * z1 + 5 * d1
regress yp z1 d1
predict pf_rst, rstandard
predict pf_rstu, rstudent
predict pf_hat, hat
scalar pf_rst1_miss = missing(pf_rst[1])
scalar pf_rstu1_miss = missing(pf_rstu[1])
scalar pf_hat1 = pf_hat[1]
scalar pf_hat3 = pf_hat[3]
restore

* 4. areg: rstandard/rstudent/hat (in-sample & out-of-sample), leverage rejected, singleton group, fw, aw, pw/robust
areg y x1 x2 if _n <= 60, absorb(grp)
predict a_rst, rstandard
predict a_rstu, rstudent
predict a_hat, hat
capture predict a_lev, leverage
scalar rc_areg_lev = _rc
summarize a_rst
scalar areg_rst_N = r(N)
scalar areg_rst_m = r(mean)
scalar areg_rst_r5 = a_rst[5]
scalar areg_rst_r70 = a_rst[70]
summarize a_rstu
scalar areg_rstu_m = r(mean)
scalar areg_rstu_r5 = a_rstu[5]
summarize a_hat
scalar areg_hat_m = r(mean)
scalar areg_hat_r5 = a_hat[5]
scalar areg_hat_r70 = a_hat[70]

preserve
replace grp = 99 in 80
areg y x1 x2, absorb(grp)
predict as_rst, rstandard
predict as_rstu, rstudent
predict as_hat, hat
scalar areg_s80_rst = as_rst[80]
scalar areg_s80_rstu = as_rstu[80]
scalar areg_s80_hat = as_hat[80]
restore

areg y x1 x2 [fw=fw], absorb(grp)
predict afw_rst, rstandard
predict afw_hat, hat
summarize afw_rst
scalar aregfw_rst_m = r(mean)
summarize afw_hat
scalar aregfw_hat_m = r(mean)

areg y x1 x2 [aw=aw], absorb(grp)
capture predict aaw_rst, rstandard
scalar rc_aregaw_rst = _rc
predict aaw_hat, hat
summarize aaw_hat
scalar aregaw_hat_m = r(mean)

* 5. logit / logistic covariate-pattern rstandard & hat (with if, predict-if, cluster, fw, offset, noconstant, collinear, drop depvar, pw/iw/probit rejection)
logit yb c1 c2 if _n <= 65
predict l_rs, rs
predict double l_rs_d, rs
predict l_hat, h
predict l_if_rs if _n <= 30, rstandard
predict l_if_h if _n <= 30, hat
capture predict l_rstu, rstudent
scalar rc_logit_rstu = _rc
capture predict l_lev, leverage
scalar rc_logit_lev = _rc
scalar logit_lbl_ok = ("`: variable label l_rs'" == "standardized Pearson residual" & "`: variable label l_hat'" == "leverage" & "`: type l_rs'" == "float")
summarize l_rs_d
scalar logit_rs_N = r(N)
scalar logit_rs_m = r(mean)
scalar logit_rs_sd = r(sd)
scalar logit_rs_r5 = l_rs_d[5]
scalar logit_rs_r70_miss = missing(l_rs_d[70])
summarize l_hat
scalar logit_hat_N = r(N)
scalar logit_hat_m = r(mean)
scalar logit_hat_sd = r(sd)
summarize l_if_rs
scalar logit_if_N = r(N)
scalar logit_if_r5 = l_if_rs[5]
scalar logit_if_h5 = l_if_h[5]

logistic yb c1 c2, vce(cluster grp)
predict lg_rs, rstandard
predict lg_hat, hat
summarize lg_rs
scalar logcl_rs_m = r(mean)
scalar logcl_rs_sd = r(sd)
summarize lg_hat
scalar logcl_hat_m = r(mean)

logit yb c1 c2 [fw=fw]
predict lfw_rs, rstandard
predict lfw_hat, hat
scalar logfw_hat_lbl_ok = ("`: variable label lfw_hat'" == "weighted leverage")
summarize lfw_rs
scalar logfw_rs_m = r(mean)
summarize lfw_hat
scalar logfw_hat_m = r(mean)

logit yb i.c1 c2 xcol, offset(off) noconstant
predict lo_rs, rstandard
predict lo_hat, hat
summarize lo_rs
scalar logoff_rs_m = r(mean)
scalar logoff_rs_sd = r(sd)
summarize lo_hat
scalar logoff_hat_m = r(mean)

logit yb c1 c2 [pw=pw]
capture predict lpw_rs, rstandard
scalar rc_logpw_rs = _rc
capture predict lpw_hat, hat
scalar rc_logpw_hat = _rc

logit yb c1 c2 [iw=iw]
capture predict liw_rs, rstandard
scalar rc_logiw_rs = _rc

preserve
logit yb c1 c2
drop yb
capture predict ld_rs, rstandard
scalar rc_logdropy_rs = _rc
capture predict ld_h, hat
scalar rc_logdropy_h = _rc
restore

probit yb c1 c2
capture predict pr_rs, rstandard
scalar rc_prob_rs = _rc
capture predict pr_hat, hat
scalar rc_prob_hat = _rc

* P2-2 (predict.rs): areg perfect-fit with strL absorbed variable
preserve
clear
set obs 8
gen strL g_strl = "g_" + string(ceil(_n / 2))
gen double x = mod(_n, 2)
gen double y = 2 * x + ceil(_n / 2)
areg y x, absorb(g_strl)
predict double p_strl_hat, hat
summarize p_strl_hat
scalar areg_strl_hat_m = r(mean)
scalar areg_strl_hat_r1 = p_strl_hat[1]
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m8_predict_rstandard", script)
        .tolerances(1e-7, 1e-7)
        .require_scalars(scalars(&[
            "reg_lbl_ok",
            "reg_type_ok",
            "reg_rst_N",
            "reg_rst_m",
            "reg_rst_sd",
            "reg_rst_r5",
            "reg_rst_r70",
            "reg_rstu_N",
            "reg_rstu_m",
            "reg_rstu_sd",
            "reg_rstu_r5",
            "reg_rstu_r70",
            "reg_hat_N",
            "reg_hat_m",
            "reg_hat_sd",
            "reg_hat_r5",
            "reg_hat_r70",
            "reg_lev_eq_hat",
            "rc_reg_rs",
            "rc_reg_rst_ab",
            "rc_reg_rstu_ab",
            "rc_reg_h_ab",
            "rc_reg_l_ab",
            "rc_combo",
            "rc_exist",
            "nc_rst_m",
            "nc_rst_sd",
            "nc_rstu_m",
            "nc_hat_m",
            "nc_hat_sd",
            "regfw_rst_m",
            "regfw_rstu_m",
            "regfw_hat_m",
            "rc_regaw_rst",
            "rc_regaw_rstu",
            "regaw_hat_m",
            "regaw_hat_sd",
            "rc_regiw_rst",
            "regiw_hat_m",
            "rc_regpw_rst",
            "rc_regpw_hat",
            "rc_regrob_rst",
            "rc_regrob_hat",
            "rc_reghc2_rst",
            "ul_h1",
            "ul_rs1_miss",
            "ul_rt1_miss",
            "ul_rs2",
            "ul_rt2",
            "rc_dropy_rst",
            "rc_dropy_rstu",
            "rc_dropy_hat",
            "df1_rst_2",
            "df1_rstu_2_miss",
            "df1_hat_2",
            "pf_rst1_miss",
            "pf_rstu1_miss",
            "pf_hat1",
            "pf_hat3",
            "rc_areg_lev",
            "areg_rst_N",
            "areg_rst_m",
            "areg_rst_r5",
            "areg_rst_r70",
            "areg_rstu_m",
            "areg_rstu_r5",
            "areg_hat_m",
            "areg_hat_r5",
            "areg_hat_r70",
            "areg_s80_rst",
            "areg_s80_rstu",
            "areg_s80_hat",
            "aregfw_rst_m",
            "aregfw_hat_m",
            "rc_aregaw_rst",
            "aregaw_hat_m",
            "rc_logit_rstu",
            "rc_logit_lev",
            "logit_lbl_ok",
            "logit_rs_N",
            "logit_rs_m",
            "logit_rs_sd",
            "logit_rs_r5",
            "logit_rs_r70_miss",
            "logit_hat_N",
            "logit_hat_m",
            "logit_hat_sd",
            "logit_if_N",
            "logit_if_r5",
            "logit_if_h5",
            "logcl_rs_m",
            "logcl_rs_sd",
            "logcl_hat_m",
            "logfw_hat_lbl_ok",
            "logfw_rs_m",
            "logfw_hat_m",
            "logoff_rs_m",
            "logoff_rs_sd",
            "logoff_hat_m",
            "rc_logpw_rs",
            "rc_logpw_hat",
            "rc_logiw_rs",
            "rc_logdropy_rs",
            "rc_logdropy_h",
            "rc_prob_rs",
            "rc_prob_hat",
            "areg_strl_hat_m",
            "areg_strl_hat_r1",
        ]));
    run(&case);
}

#[test]
fn wave2f_m8_stcox_basehc_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 90
gen long sid = ceil(_n / 2)
bysort sid: gen byte rec = _n
gen double x1 = sin(sid * 0.47) + 0.15 * rec
gen double x2 = cos(sid * 0.63) - 0.1 * rec
gen int st = mod(sid, 3)
gen double off = 0.2 * sin(sid * 0.29)
gen double dur = 1 + mod(sid * 3 + rec, 5)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n-1])
gen byte fail = (mod(sid + rec, 3) != 0)
gen double pw = 0.6 + mod(sid * 5, 7) / 4.0
gen int fw = 1 + mod(sid, 3)
gen double iw = 0.5 + mod(sid * 3, 5) / 3.0

* 1. Single-record Breslow & Efron direct options + predict, basehc
preserve
keep if rec == 2
stset t1, failure(fail)
stcox x1 x2, breslow basehc(b_hc) basechazard(b_ch) basesurv(b_s) mgale(b_mg)
scalar br_macros_ok = ("`e(basehc)'" == "b_hc" & "`e(basech)'" == "b_ch" & "`e(bases)'" == "b_s" & "`e(mgale)'" == "b_mg")
scalar br_types_ok = ("`: type b_hc'" == "double" & "`: type b_ch'" == "double" & "`: type b_s'" == "double" & "`: type b_mg'" == "double")
scalar br_lbls_ok = ("`: variable label b_hc'" == "baseline hazard contribution" & "`: variable label b_ch'" == "cumulative baseline hazard" & "`: variable label b_s'" == "baseline survivor function" & "`: variable label b_mg'" == "martingale")
predict double p_hc, basehc
predict p_hc_fl, basehc
predict double p_mg, mgale
predict p_mg_fl, mgale
predict double p_cs, csnell
predict p_cs_fl, csnell
predict double p_dv, deviance
predict p_dv_fl, deviance
scalar pr_meta_ok = ("`: type p_hc_fl'" == "float" & "`: variable label p_hc_fl'" == "Baseline hazard contribution" & "`: type p_mg_fl'" == "float" & "`: variable label p_mg_fl'" == "Martingale residual" & "`: type p_cs_fl'" == "float" & "`: variable label p_cs_fl'" == "Cox–Snell residual" & "`: type p_dv_fl'" == "float" & "`: variable label p_dv_fl'" == "Deviance residual")
gen double diff_br_hc = abs(b_hc - p_hc)
summarize diff_br_hc
scalar br_maxdiff_hc = r(max)
gen double diff_br_mg = abs(b_mg - p_mg)
summarize diff_br_mg
scalar br_maxdiff_mg = r(max)
count if missing(b_hc) != missing(p_hc)
scalar br_missdiff_hc = r(N)
summarize b_hc
scalar br_hc_N = r(N)
scalar br_hc_m = r(mean)
scalar br_hc_sd = r(sd)
summarize b_ch
scalar br_ch_m = r(mean)
summarize b_s
scalar br_s_m = r(mean)
summarize p_mg
scalar br_mg_m = r(mean)
scalar br_mg_sd = r(sd)
summarize p_cs
scalar br_cs_m = r(mean)
summarize p_dv
scalar br_dv_m = r(mean)
scalar br_dv_sd = r(sd)

* Efron with abbreviations basec() / bases() / mg() + tied failures
stcox x1 x2, efron basehc(e_hc) basec(e_ch) bases(e_s) mg(e_mg)
predict double pe_hc, basehc
predict double pe_mg, mgale
predict double pe_cs, csnell
predict double pe_dv, deviance
summarize e_hc
scalar ef_hc_N = r(N)
scalar ef_hc_m = r(mean)
scalar ef_hc_sd = r(sd)
summarize e_ch
scalar ef_ch_m = r(mean)
summarize e_s
scalar ef_s_m = r(mean)
summarize e_mg
scalar ef_mg_m = r(mean)
scalar ef_mg_sd = r(sd)
summarize pe_cs
scalar ef_cs_m = r(mean)
summarize pe_dv
scalar ef_dv_m = r(mean)
scalar ef_hc_r1 = e_hc[1]
scalar ef_hc_r2 = e_hc[2]
scalar ef_hc_r5 = e_hc[5]
scalar ef_s_r10 = e_s[10]
gen double diff_ef_hc = abs(e_hc - pe_hc)
summarize diff_ef_hc
scalar ef_maxdiff_hc = r(max)
gen double diff_ef_mg = abs(e_mg - pe_mg)
summarize diff_ef_mg
scalar ef_maxdiff_mg = r(max)

* Efron + strata + offset (with censored max time per stratum)
gen byte fail_st = fail
bysort st (sid): egen double max_t_st = max(t1)
replace fail_st = 0 if t1 == max_t_st
stset t1, failure(fail_st)
stcox x1 x2, efron strata(st) offset(off) basehc(st_hc) basechazard(st_ch) basesurv(st_s) mgale(st_mg)
predict double stp_hc, basehc
predict double stp_cs, csnell
predict double stp_dv, deviance
summarize st_hc
scalar st_hc_N = r(N)
scalar st_hc_m = r(mean)
scalar st_hc_sd = r(sd)
summarize st_ch
scalar st_ch_m = r(mean)
summarize st_s
scalar st_s_m = r(mean)
summarize st_mg
scalar st_mg_m = r(mean)
summarize stp_cs
scalar st_cs_m = r(mean)
summarize stp_dv
scalar st_dv_m = r(mean)

* Atomicity & error codes
stset t1, failure(fail)
stcox x1 x2
scalar prev_ll = e(ll)
capture stcox x1 x2, basehc(b_hc)
scalar rc_exist = _rc
scalar keep_ll_exist = (e(ll) == prev_ll)

capture stcox x1 x2, basehc(dupv) basesurv(dupv)
scalar rc_crossdup = _rc
scalar keep_ll_cross = (e(ll) == prev_ll)

capture stcox x1 x2, basehc(dup_m) mgale(dup_m)
scalar rc_mgdup = _rc

capture stcox x1 x2, basehc(dup_s) schoenfeld(dup_s)
scalar rc_schdup = _rc

capture stcox x1 x2, basehc(v_a) basehc(v_b)
scalar rc_dupopt = _rc

capture stcox x1 x2, basehc(v_a v_b)
scalar rc_multiname = _rc

capture stcox x1 x2, basehc(float v_ty)
scalar rc_typed = _rc

capture stcox x1 x2, basehc
scalar rc_noparen = _rc

capture stcox x1 x2, baseh(v_short)
scalar rc_shortabbr = _rc

capture stcox x1 x2, basehc()
scalar rc_empty = _rc

capture stcox x1 x2, mgale()
scalar rc_mg_empty = _rc

capture stcox x1 x2, m(v_m1)
scalar rc_m_short = _rc

capture stcox x1, tvc(x2) basehc(v_tvc)
scalar rc_tvc = _rc

capture stcox x1, tvc(x2) mgale(v_tvc_mg)
scalar rc_mg_tvc = _rc

capture stcox x1, tvc(x2) basehc()
scalar rc_tvc_empty = _rc

capture stcox, basehc(v_rep)
scalar rc_replay = _rc

stcox x1, tvc(x2)
capture predict tv_hc, basehc
scalar rc_pred_tvc_hc = _rc
capture predict tv_mg, mgale
scalar rc_pred_tvc_mg = _rc

stcox x1 x2, offset(off)
capture predict nooff_hc, basehc nooffset
scalar rc_pred_nooff = _rc
capture predict nooff_mg, mgale nooffset
scalar rc_pred_mg_nooff = _rc
capture predict bad_part_hr, hr partial
scalar rc_pred_hr_part = _rc
capture predict bad_part_par, mgale par
scalar rc_pred_mg_par = _rc

capture stcox x1 if 0, basehc(v_fail)
scalar rc_failfit = _rc
capture confirm variable v_fail
scalar rc_vfail_absent = _rc
restore

* 2. Multi-record + delayed entry + weights (pw/fw/iw) + subject vs partial mgale/csnell/deviance + if + restore + c(changed)
stset t1 [pw=pw], id(sid) time0(t0) failure(fail)
stcox x1 x2 if sid <= 35, breslow basehc(pw_hc) basechazard(pw_ch) basesurv(pw_s) mgale(pw_mg_dir)
predict double pwp_hc, basehc
predict double pwp_hc_if if sid <= 20, basehc
predict double pwp_mg, mgale
predict double pwp_mg_p, mgale part
predict double pwp_cs, csnell
predict double pwp_cs_p, csnell partial
predict double pwp_dv, deviance
predict double pwp_dv_p, deviance partial
predict double pwp_mg_if if sid <= 20, mgale
summarize pw_hc
scalar mrpw_hc_N = r(N)
scalar mrpw_hc_m = r(mean)
scalar mrpw_hc_sd = r(sd)
summarize pw_ch
scalar mrpw_ch_m = r(mean)
summarize pw_s
scalar mrpw_s_m = r(mean)
summarize pwp_hc_if
scalar mrpw_if_N = r(N)
scalar mrpw_if_m = r(mean)
summarize pw_mg_dir
scalar mrpw_mgdir_N = r(N)
scalar mrpw_mgdir_m = r(mean)
summarize pwp_mg
scalar mrpw_mg_N = r(N)
scalar mrpw_mg_m = r(mean)
summarize pwp_mg_p
scalar mrpw_mgp_N = r(N)
scalar mrpw_mgp_m = r(mean)
summarize pwp_cs
scalar mrpw_cs_m = r(mean)
summarize pwp_dv
scalar mrpw_dv_m = r(mean)
summarize pwp_dv_p
scalar mrpw_dvp_m = r(mean)
summarize pwp_mg_if
scalar mrpw_mgif_N = r(N)
scalar mrpw_mgif_m = r(mean)
scalar mrpw_oos_miss = (missing(pw_hc[80]) & missing(pwp_hc[80]) & missing(pw_ch[80]) & missing(pw_s[80]) & missing(pw_mg_dir[80]) & missing(pwp_mg[80]))

stset t1 [fw=fw], id(sid) time0(t0) failure(fail)
stcox x1 x2, breslow basehc(fw_hc) basechazard(fw_ch) basesurv(fw_s) mgale(fw_mg_dir)
predict double fw_mg, mgale
predict double fw_cs, csnell
summarize fw_hc
scalar mrfw_hc_N = r(N)
scalar mrfw_hc_m = r(mean)
summarize fw_s
scalar mrfw_s_m = r(mean)
summarize fw_mg
scalar mrfw_mg_N = r(N)
scalar mrfw_mg_m = r(mean)
summarize fw_cs
scalar mrfw_cs_m = r(mean)

stset t1 [iw=iw], id(sid) time0(t0) failure(fail)
stcox x1 x2, breslow basehc(iw_hc) basechazard(iw_ch) basesurv(iw_s) mgale(iw_mg_dir)
predict double iw_mg, mgale
summarize iw_hc
scalar mriw_hc_N = r(N)
scalar mriw_hc_m = r(mean)
summarize iw_s
scalar mriw_s_m = r(mean)
summarize iw_mg
scalar mriw_mg_m = r(mean)

stset t1, id(sid) time0(t0) failure(fail)
stcox x1 x2, efron
est store cox_m
regress x1 x2
est restore cox_m
predict double rest_hc, basehc
predict double rest_mg, mgale
summarize rest_hc
scalar rest_hc_N = r(N)
scalar rest_hc_m = r(mean)
summarize rest_mg
scalar rest_mg_N = r(N)
scalar rest_mg_m = r(mean)

save m8_tmp_cox, replace
use m8_tmp_cox, clear
stcox x1 x2, basehc(chg_hc)
scalar chg_basehc = c(changed)
use m8_tmp_cox, clear
stcox x1 x2
scalar chg_plain = c(changed)

* P1-1: live session.e_sample() after gsort and drop (must NOT use frozen est.esample)
preserve
clear
set obs 60
gen double x1 = sin(_n * 0.47) + 0.2 * cos(_n * 0.19)
gen double x2 = cos(_n * 0.63) - 0.15 * sin(_n * 0.31)
gen double t1 = 1 + mod(_n * 7, 13)
gen byte fail = (mod(_n, 3) != 0)
stset t1, failure(fail)
stcox x1 x2 if _n <= 40, efron
gsort -t1 x1
predict double s1_hc, basehc
predict double s1_ch, basechazard
predict double s1_bs, basesurv
predict double s1_mg, mgale
predict double s1_dv, deviance
summarize s1_hc
scalar sort_hc_N = r(N)
scalar sort_hc_m = r(mean)
summarize s1_ch
scalar sort_ch_m = r(mean)
summarize s1_bs
scalar sort_bs_m = r(mean)
summarize s1_mg
scalar sort_mg_sd = r(sd)
summarize s1_dv
scalar sort_dv_m = r(mean)

clear
set obs 60
gen double x1 = sin(_n * 0.47) + 0.2 * cos(_n * 0.19)
gen double x2 = cos(_n * 0.63) - 0.15 * sin(_n * 0.31)
gen double t1 = 1 + mod(_n * 7, 13)
gen byte fail = (mod(_n, 3) != 0)
stset t1, failure(fail)
stcox x1 x2 if _n > 20, breslow
drop if _n <= 20
predict double d2_hc, basehc
predict double d2_mg, mgale
summarize d2_hc
scalar drop_hc_N = r(N)
scalar drop_hc_m = r(mean)
summarize d2_mg
scalar drop_mg_N = r(N)
scalar drop_mg_sd = r(sd)
restore

* P1-2: multi-record repeated-failure deviance (uses posted-row _d != 0, not sum(_d))
preserve
clear
set obs 60
gen long sid = ceil(_n / 2)
bysort sid: gen byte rec = _n
gen double x1 = sin(sid * 0.47) + 0.15 * rec
gen double x2 = cos(sid * 0.63) - 0.1 * rec
gen double dur = 1 + mod(sid * 3 + rec, 5)
bysort sid (rec): gen double t1 = sum(dur)
bysort sid (rec): gen double t0 = cond(rec == 1, 0, t1[_n-1])
gen byte fail = (mod(sid + rec, 3) != 0)
stset t1, id(sid) time0(t0) failure(fail) exit(time .)
stcox x1 x2, breslow
predict double mrdv_br, deviance
predict double mrdv_brp, deviance partial
summarize mrdv_br
scalar mrdv_br_N = r(N)
scalar mrdv_br_m = r(mean)
scalar mrdv_br_sd = r(sd)
summarize mrdv_brp
scalar mrdv_brp_N = r(N)
scalar mrdv_brp_m = r(mean)
stcox x1 x2, efron
predict double mrdv_ef, deviance
summarize mrdv_ef
scalar mrdv_ef_N = r(N)
scalar mrdv_ef_m = r(mean)
scalar mrdv_ef_sd = r(sd)
restore

* P2-3: predict after stcox + stset, clear return codes
preserve
clear
set obs 30
gen double t1 = 1 + mod(_n * 3, 7)
gen byte fail = mod(_n, 2)
gen double x1 = sin(_n * 0.4)
stset t1, failure(fail)
stcox x1
stset, clear
capture predict sc_xb, xb
scalar rc_stc_xb = _rc
capture predict sc_stdp, stdp
scalar rc_stc_stdp = _rc
capture predict sc_hr, hr
scalar rc_stc_hr = _rc
capture predict sc_hc, basehc
scalar rc_stc_hc = _rc
capture predict sc_ch, basechazard
scalar rc_stc_ch = _rc
capture predict sc_bs, basesurv
scalar rc_stc_bs = _rc
capture predict sc_mg, mgale
scalar rc_stc_mg = _rc
capture predict sc_cs, csnell
scalar rc_stc_cs = _rc
capture predict sc_dv, deviance
scalar rc_stc_dv = _rc
capture predict sc_sch*, schoenfeld
scalar rc_stc_sch = _rc
capture predict sc_ssc*, scaledsch
scalar rc_stc_ssc = _rc
restore

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m8_stcox_basehc", script).require_scalars(scalars(&[
        "br_macros_ok",
        "br_types_ok",
        "br_lbls_ok",
        "pr_meta_ok",
        "br_maxdiff_hc",
        "br_maxdiff_mg",
        "br_missdiff_hc",
        "br_hc_N",
        "br_hc_m",
        "br_hc_sd",
        "br_ch_m",
        "br_s_m",
        "br_mg_m",
        "br_mg_sd",
        "br_cs_m",
        "br_dv_m",
        "br_dv_sd",
        "ef_hc_N",
        "ef_hc_m",
        "ef_hc_sd",
        "ef_ch_m",
        "ef_s_m",
        "ef_mg_m",
        "ef_mg_sd",
        "ef_cs_m",
        "ef_dv_m",
        "ef_hc_r1",
        "ef_hc_r2",
        "ef_hc_r5",
        "ef_s_r10",
        "ef_maxdiff_hc",
        "ef_maxdiff_mg",
        "st_hc_N",
        "st_hc_m",
        "st_hc_sd",
        "st_ch_m",
        "st_s_m",
        "st_mg_m",
        "st_cs_m",
        "st_dv_m",
        "rc_exist",
        "keep_ll_exist",
        "rc_crossdup",
        "keep_ll_cross",
        "rc_mgdup",
        "rc_schdup",
        "rc_dupopt",
        "rc_multiname",
        "rc_typed",
        "rc_noparen",
        "rc_shortabbr",
        "rc_empty",
        "rc_mg_empty",
        "rc_m_short",
        "rc_tvc",
        "rc_mg_tvc",
        "rc_tvc_empty",
        "rc_replay",
        "rc_pred_tvc_hc",
        "rc_pred_tvc_mg",
        "rc_pred_nooff",
        "rc_pred_mg_nooff",
        "rc_pred_hr_part",
        "rc_pred_mg_par",
        "rc_failfit",
        "rc_vfail_absent",
        "mrpw_hc_N",
        "mrpw_hc_m",
        "mrpw_hc_sd",
        "mrpw_ch_m",
        "mrpw_s_m",
        "mrpw_if_N",
        "mrpw_if_m",
        "mrpw_mgdir_N",
        "mrpw_mgdir_m",
        "mrpw_mg_N",
        "mrpw_mg_m",
        "mrpw_mgp_N",
        "mrpw_mgp_m",
        "mrpw_cs_m",
        "mrpw_dv_m",
        "mrpw_dvp_m",
        "mrpw_mgif_N",
        "mrpw_mgif_m",
        "mrpw_oos_miss",
        "mrfw_hc_N",
        "mrfw_hc_m",
        "mrfw_s_m",
        "mrfw_mg_N",
        "mrfw_mg_m",
        "mrfw_cs_m",
        "mriw_hc_N",
        "mriw_hc_m",
        "mriw_s_m",
        "mriw_mg_m",
        "rest_hc_N",
        "rest_hc_m",
        "rest_mg_N",
        "rest_mg_m",
        "chg_basehc",
        "chg_plain",
        "sort_hc_N",
        "sort_hc_m",
        "sort_ch_m",
        "sort_bs_m",
        "sort_mg_sd",
        "sort_dv_m",
        "drop_hc_N",
        "drop_hc_m",
        "drop_mg_N",
        "drop_mg_sd",
        "mrdv_br_N",
        "mrdv_br_m",
        "mrdv_br_sd",
        "mrdv_brp_N",
        "mrdv_brp_m",
        "mrdv_ef_N",
        "mrdv_ef_m",
        "mrdv_ef_sd",
        "rc_stc_xb",
        "rc_stc_stdp",
        "rc_stc_hr",
        "rc_stc_hc",
        "rc_stc_ch",
        "rc_stc_bs",
        "rc_stc_mg",
        "rc_stc_cs",
        "rc_stc_dv",
        "rc_stc_sch",
        "rc_stc_ssc",
    ]));
    run(&case);
}

#[test]
fn wave2f_m9_factor_wildcards_cdepvar_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 80
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
xtset id t
gen double x1 = sin(_n * 0.41) + 0.15 * cos(_n * 0.17)
gen double x2 = cos(_n * 0.53) - 0.1 * sin(_n * 0.29)
gen double _Ip_1 = sin(_n * 0.77)
gen double _Ip_2 = cos(_n * 0.89)
gen int g = mod(_n, 3)
gen int g_1 = mod(_n, 2)
gen int g_2 = mod(_n + 1, 2)
gen double y = 1.5 + 0.8 * x1 - 0.5 * x2 + 0.3 * _Ip_1 - 0.2 * _Ip_2 + 0.4 * sin(_n * 1.7)
gen byte yb = (0.6 * x1 - 0.5 * x2 + 0.4 * sin(_n * 1.3)) > 0
gen double pw = 1.0 + mod(_n, 4) * 0.5

* 1. Continuous c. operators on depvar (including TS combinations, whitespace, and c.(y)/L.(y))
regress c.y x1 x2
scalar reg_cy_ok = ("`e(depvar)'" == "y")
scalar reg_cy_b1 = _b[x1]
scalar reg_cy_se1 = _se[x1]

regress c. y x1 x2
scalar reg_cspy_ok = ("`e(depvar)'" == "y")
scalar reg_cspy_b1 = _b[x1]

regress L. y x1 x2
scalar reg_lspy_ok = ("`e(depvar)'" == "L.y")
scalar reg_lspy_b1 = _b[x1]

regress c.(y) x1 x2
scalar reg_cparen_ok = ("`e(depvar)'" == "y")
scalar reg_cparen_b1 = _b[x1]

regress L.(y) x1 x2
scalar reg_lparen_ok = ("`e(depvar)'" == "L.y")
scalar reg_lparen_b1 = _b[x1]

* Bare o. / co. / o.L. on depvar must be rejected (r(101)) across non-OLS estimators
capture logit o.yb x1 x2
scalar rc_logit_oy = _rc
capture probit o.yb x1 x2
scalar rc_probit_oy = _rc
capture glm o.y x1 x2
scalar rc_glm_oy = _rc
capture ivregress 2sls o.y x1 (x2 = L.x2 _Ip_1)
scalar rc_iv_oy = _rc
capture mlogit o.g x1 x2
scalar rc_mlogit_oy = _rc
capture logit co.yb x1 x2
scalar rc_logit_coy = _rc
capture logit o.L.yb x1 x2
scalar rc_logit_oly = _rc

regress c.L.y x1 x2
scalar reg_cly_ok = ("`e(depvar)'" == "L.y")
scalar reg_cly_b1 = _b[x1]
scalar reg_cly_N = e(N)

regress L.c.y x1 x2
scalar reg_lcy_ok = ("`e(depvar)'" == "L.y")
scalar reg_lcy_b1 = _b[x1]

regress cL.y x1 x2
scalar reg_cl2_ok = ("`e(depvar)'" == "L.y")
scalar reg_cl2_b1 = _b[x1]

areg c.y x1 x2, absorb(g)
scalar areg_cy_ok = ("`e(depvar)'" == "y")
scalar areg_cy_b1 = _b[x1]

qreg c.y x1 x2
scalar qreg_cy_ok = ("`e(depvar)'" == "y")
scalar qreg_cy_b1 = _b[x1]

rreg c.y x1 x2
scalar rreg_cy_ok = ("`e(depvar)'" == "y")
scalar rreg_cy_b1 = _b[x1]

glm c.y x1 x2
scalar glm_cy_ok = ("`e(depvar)'" == "y")
scalar glm_cy_b1 = _b[x1]

logit c.yb x1 x2
scalar logit_cy_ok = ("`e(depvar)'" == "yb")
scalar logit_cy_b1 = _b[x1]

probit c.yb x1 x2
scalar probit_cy_ok = ("`e(depvar)'" == "yb")
scalar probit_cy_b1 = _b[x1]

ivregress 2sls c.y x1 (x2 = L.x2 _Ip_1)
scalar iv_cy_ok = ("`e(depvar)'" == "y")
scalar iv_cy_b1 = _b[x1]

svyset id [pw=pw]
svy: regress c.y x1 x2
scalar svy_cy_ok = ("`e(depvar)'" == "y")
scalar svy_cy_b1 = _b[x1]
scalar svy_cy_se1 = _se[x1]

* Invalid factor operators on depvar must still fail with r(198)
capture regress i.g x1
scalar rc_dep_ig = _rc
capture regress 1.yb x1
scalar rc_dep_1y = _rc
capture regress ib1.g x1
scalar rc_dep_ibg = _rc
capture regress c.y#c.x1 x2
scalar rc_dep_hash = _rc

* 2. Factor varlist wildcards in ml model and dotless TS numlist wildcards
program define m9_lin_lf
    version 14
    args lnf mu lnsig
    quietly replace `lnf' = ln(normalden($ML_y1, `mu', exp(`lnsig')))
end

capture ml model lf m9_lin_lf (mu: c.y = x1 _Ip_*) (lnsig:)
scalar rc_ml_cy = _rc
capture ml model lf m9_lin_lf (mu: o.y = x1 _Ip_*) (lnsig:)
scalar rc_ml_oy = _rc

ml model lf m9_lin_lf (mu: y = x1 _Ip_*) (lnsig:)
ml maximize, difficult
scalar ml_wild_b1 = _b[mu:x1]
scalar ml_wild_bp1 = _b[mu:_Ip_1]
scalar ml_wild_bp2 = _b[mu:_Ip_2]
scalar ml_wild_ll = e(ll)

ml model lf m9_lin_lf (mu: y = i.g#c._Ip_* L._Ip_*) (lnsig:)
ml maximize, difficult
scalar ml_iwild_ll = e(ll)
scalar ml_iwild_k = colsof(e(b))

regress y L(1/2)_Ip_*
scalar reg_dts_N = e(N)
scalar reg_dts_b1 = _b[L._Ip_1]
scalar reg_dts_b2 = _b[L2._Ip_2]

regress y cL(1/2)_Ip_*
scalar reg_cdts_N = e(N)
scalar reg_cdts_b1 = _b[L._Ip_1]
scalar reg_cdts_b2 = _b[L2._Ip_2]

regress y cL(1/2)_Ip_1
scalar reg_cdts1_b1 = _b[L._Ip_1]

regress y iL(1/2)g_*
scalar reg_ig_dts_N = e(N)
scalar reg_ig_dts_r2 = e(r2)

regress y LD(1/2)_Ip_*
scalar reg_ld_dts_N = e(N)
scalar reg_ld_dts_r2 = e(r2)

regress y i.g#c.L(1/2)_Ip_*
scalar reg_idts_N = e(N)
scalar reg_idts_r2 = e(r2)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m9_factor_wildcards_cdepvar", script)
        .tolerances(1e-6, 1e-6)
        .require_scalars(scalars(&[
            "reg_cy_ok",
            "reg_cy_b1",
            "reg_cy_se1",
            "reg_cspy_ok",
            "reg_cspy_b1",
            "reg_lspy_ok",
            "reg_lspy_b1",
            "reg_cparen_ok",
            "reg_cparen_b1",
            "reg_lparen_ok",
            "reg_lparen_b1",
            "rc_logit_oy",
            "rc_probit_oy",
            "rc_glm_oy",
            "rc_iv_oy",
            "rc_mlogit_oy",
            "rc_logit_coy",
            "rc_logit_oly",
            "reg_cly_ok",
            "reg_cly_b1",
            "reg_cly_N",
            "reg_lcy_ok",
            "reg_lcy_b1",
            "reg_cl2_ok",
            "reg_cl2_b1",
            "areg_cy_ok",
            "areg_cy_b1",
            "qreg_cy_ok",
            "qreg_cy_b1",
            "rreg_cy_ok",
            "rreg_cy_b1",
            "glm_cy_ok",
            "glm_cy_b1",
            "logit_cy_ok",
            "logit_cy_b1",
            "probit_cy_ok",
            "probit_cy_b1",
            "iv_cy_ok",
            "iv_cy_b1",
            "svy_cy_ok",
            "svy_cy_b1",
            "svy_cy_se1",
            "rc_dep_ig",
            "rc_dep_1y",
            "rc_dep_ibg",
            "rc_dep_hash",
            "rc_ml_cy",
            "rc_ml_oy",
            "ml_wild_b1",
            "ml_wild_bp1",
            "ml_wild_bp2",
            "ml_wild_ll",
            "ml_iwild_ll",
            "ml_iwild_k",
            "reg_dts_N",
            "reg_dts_b1",
            "reg_dts_b2",
            "reg_cdts_N",
            "reg_cdts_b1",
            "reg_cdts_b2",
            "reg_cdts1_b1",
            "reg_ig_dts_N",
            "reg_ig_dts_r2",
            "reg_ld_dts_N",
            "reg_ld_dts_r2",
            "reg_idts_N",
            "reg_idts_r2",
        ]));
    run(&case);
}

#[test]
fn wave2f_m9_estat_abond_sargan_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 200
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
xtset id t
gen double x1 = sin(id * 0.37 + t * 0.71)
gen double x2 = cos(id * 0.53 - t * 0.43)
gen double y = 0
bysort id (t): replace y = 0.5 * cond(_n == 1, 1, y[_n-1]) + 0.8 * x1 - 0.4 * x2 + 0.3 * sin(id * 1.3 + t * 2.1) + 0.2 * cos(id * 0.7)

* 1. Balanced 1-step GMM: e(artests)==0, estat abond -> r(198), estat sargan -> rc=0
xtabond y x1 x2
scalar ab1s_eart = e(artests)
capture estat abond
scalar rc_ab1s = _rc
capture estat sargan
scalar rc_sg1s = _rc
capture estat sar
scalar rc_sar_abbr = _rc

* 2. Balanced 1-step robust: default artests(2), artests(3), abbreviated abo/art(1)
xtabond y x1 x2, vce(robust)
scalar ab1sr_eart = e(artests)
scalar ab1sr_earm1 = e(arm1)
scalar ab1sr_earm2 = e(arm2)
estat abond
scalar ab1sr_meta_ok = ("`: colnames r(arm)'" == "order arstat p-values" & "`: rownames r(arm)'" == "r1 r2")
matrix ARM_1SR = r(arm)
estat abond, artests(3)
matrix ARM_1SR3 = r(arm)
estat abo, art(1)
scalar ab1sr1_rows = rowsof(r(arm))
scalar ab1sr1_z1 = el(r(arm), 1, 2)
capture estat sargan
scalar rc_sg1sr = _rc

* 3. Balanced 2-step GMM and 2-step robust (Windmeijer)
xtabond y x1 x2, twostep
scalar ab2s_eart = e(artests)
scalar ab2s_earm1 = e(arm1)
scalar ab2s_earm2 = e(arm2)
estat abond
matrix ARM_2S = r(arm)
capture estat sargan
scalar rc_sg2s = _rc

xtabond y x1 x2, twostep vce(robust)
scalar ab2sr_eart = e(artests)
scalar ab2sr_earm1 = e(arm1)
scalar ab2sr_earm2 = e(arm2)
estat abond
matrix ARM_2SR = r(arm)
capture estat sargan
scalar rc_sg2sr = _rc

* 4. noconstant + lags(2) + pre() + explicit xtabond artests(3)
xtabond y x1, pre(x2, lag(0, 2)) lags(2) noconstant vce(robust) artests(3)
scalar abpre_eart = e(artests)
scalar abpre_earm3 = e(arm3)
estat abond
matrix ARM_PRE = r(arm)

* 5. Boundary artests(#): 0 -> r(125), badopt -> r(198), span+1 -> missing tail, span+2 -> r(498)
capture estat abond, artests(0)
scalar rc_ar0 = _rc
capture estat abond, badopt
scalar rc_ab_badopt = _rc

preserve
clear
set obs 120
gen int id = ceil(_n / 6)
bysort id: gen int t = _n
xtset id t
gen double x1 = sin(id * 0.37 + t * 0.71)
gen double y = 0
bysort id (t): replace y = 0.5 * cond(_n == 1, 1, y[_n-1]) + 0.8 * x1 + 0.3 * sin(id * 1.3 + t * 2.1)
xtabond y x1, vce(robust) artests(4)
local esc_t6 : e(scalars)
scalar bnd_arm4_listed = (strpos(" `esc_t6' ", " arm4 ") > 0)
scalar bnd_arm4_e_miss = missing(e(arm4))
capture xtabond y x1, vce(robust) artests(5)
scalar rc_xtab_ar5 = _rc
capture xtabond y x1, artests(5)
scalar rc_xtab1s_ar5 = _rc
xtabond y x1, vce(robust)
estat abond, artests(3)
scalar bnd_z3 = el(r(arm), 3, 2)
estat abond, artests(5)
scalar bnd_rows5 = rowsof(r(arm))
scalar bnd_m4_miss = missing(el(r(arm), 4, 2))
scalar bnd_m5_miss = missing(el(r(arm), 5, 2))
capture estat abond, artests(6)
scalar rc_ar6 = _rc

* Gapped panel (T=7 drop t==4 -> diff rows at 3 and 7, g_max=2, max estat order=4)
clear
set obs 140
gen int id = ceil(_n / 7)
bysort id: gen int t = _n
drop if t == 4
xtset id t
gen double x1 = sin(id * 0.37 + t * 0.71)
gen double y = 1.2 + 0.8 * x1 + 0.3 * sin(id * 1.3 + t * 2.1)
capture xtabond y x1, vce(robust) artests(3)
scalar rc_gap_xtab3 = _rc
xtabond y x1, vce(robust) artests(2)
estat abond, artests(4)
scalar gap_z4 = el(r(arm), 4, 2)
capture estat abond, artests(5)
scalar rc_gap_ar5 = _rc
restore

* 5b. Dataset sort preserves cache; data mutation / dropped tempvar / estimates store fall back to e(arm1..k)
preserve
tempvar tv
gen double `tv' = x2
xtabond y x1 `tv', vce(robust) artests(1)
scalar p23_e1 = e(arm1)
sort x1
estat abond, artests(3)
scalar p23_sort_rows = rowsof(r(arm))
scalar p23_sort_z2 = el(r(arm), 2, 2)
xtset id t
replace y = y + 10 * x1
estat abond, artests(3)
scalar p23_muty_rows = rowsof(r(arm))
scalar p23_muty_z1 = el(r(arm), 1, 2)
drop `tv'
capture estat abond, artests(2)
scalar rc_p23_droptv = _rc
scalar p23_droptv_rows = rowsof(r(arm))
scalar p23_droptv_z1 = el(r(arm), 1, 2)
restore

preserve
xtabond y x1 x2, vce(robust) artests(1)
estimates store m9_ab_st
estat abond, artests(3)
scalar p23_store_rows = rowsof(r(arm))
restore

* 6. Unbalanced panel with gaps (1-step robust, 2-step, 2-step Windmeijer)
preserve
drop if id == 3 & t == 4
drop if id == 7 & t == 5
xtset id t
replace y = 0
bysort id (t): replace y = 0.5 * cond(_n == 1, 1, y[_n-1]) + 0.8 * x1 - 0.4 * x2 + 0.3 * sin(id * 1.3 + t * 2.1) + 0.2 * cos(id * 0.7)
xtabond y x1 x2, vce(robust)
estat abond
matrix ARM_UB1R = r(arm)
xtabond y x1 x2, twostep
estat abond
matrix ARM_UB2 = r(arm)
xtabond y x1 x2, twostep vce(robust)
estat abond
matrix ARM_UB2R = r(arm)
restore

* 7. Non-xtabond model -> r(321)
regress y x1 x2
capture estat abond
scalar rc_ab_reg = _rc
capture estat sargan
scalar rc_sg_reg = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m9_estat_abond_sargan", script)
        .tolerances(1e-6, 1e-6)
        .require_scalars(scalars(&[
            "ab1s_eart",
            "rc_ab1s",
            "rc_sg1s",
            "rc_sar_abbr",
            "ab1sr_eart",
            "ab1sr_earm1",
            "ab1sr_earm2",
            "ab1sr_meta_ok",
            "ab1sr1_rows",
            "ab1sr1_z1",
            "rc_sg1sr",
            "ab2s_eart",
            "ab2s_earm1",
            "ab2s_earm2",
            "rc_sg2s",
            "ab2sr_eart",
            "ab2sr_earm1",
            "ab2sr_earm2",
            "rc_sg2sr",
            "abpre_eart",
            "abpre_earm3",
            "rc_ar0",
            "rc_ab_badopt",
            "bnd_arm4_listed",
            "bnd_arm4_e_miss",
            "rc_xtab_ar5",
            "rc_xtab1s_ar5",
            "bnd_z3",
            "bnd_rows5",
            "bnd_m4_miss",
            "bnd_m5_miss",
            "rc_ar6",
            "rc_gap_xtab3",
            "gap_z4",
            "rc_gap_ar5",
            "p23_e1",
            "p23_sort_rows",
            "p23_sort_z2",
            "p23_muty_rows",
            "p23_muty_z1",
            "rc_p23_droptv",
            "p23_droptv_rows",
            "p23_droptv_z1",
            "p23_store_rows",
            "rc_ab_reg",
            "rc_sg_reg",
        ]))
        .require_matrices(matrices(&[
            "ARM_1SR", "ARM_1SR3", "ARM_2S", "ARM_2SR", "ARM_PRE", "ARM_UB1R", "ARM_UB2",
            "ARM_UB2R",
        ]));
    run(&case);
}

#[test]
fn wave2f_m9_svy_mlogit_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 150
gen int psu = ceil(_n / 5)
gen int st = 1 + mod(_n - 1, 3)
gen double pw = 1.0 + mod(_n, 5) * 0.5
gen double fpcv = 60
gen double x1 = sin(_n * 0.37) + 0.2 * cos(_n * 0.13)
gen double x2 = cos(_n * 0.53) - 0.15 * sin(_n * 0.41)
gen double xcol = 2 * x1 - 3 * x2
gen int g = mod(_n, 3)
gen byte sub = (_n > 25)
gen int mcat = cond(x1 + 0.5 * x2 + 0.4 * sin(_n * 2.1) < -0.25, 1, cond(x1 - 0.3 * x2 + 0.4 * cos(_n * 1.7) < 0.35, 2, 3))
label define mcat_lbl 1 "low" 2 "mid" 3 "high"
label values mcat mcat_lbl

* 1. Core stratified PSU + pweight + FPC + value labels
svyset psu [pw=pw], strata(st) fpc(fpcv)
svy: mlogit mcat x1 x2
scalar ml_N = e(N)
scalar ml_Npop = e(N_pop)
scalar ml_Nstr = e(N_strata)
scalar ml_Npsu = e(N_psu)
scalar ml_dfr = e(df_r)
scalar ml_dfm = e(df_m)
scalar ml_F = e(F)
scalar ml_p = e(p)
scalar ml_rank = e(rank)
scalar ml_kout = e(k_out)
scalar ml_keq = e(k_eq)
scalar ml_keqm = e(k_eq_model)
scalar ml_keqb = e(k_eq_base)
scalar ml_base = e(baseout)
scalar ml_ibase = e(ibaseout)
scalar ml_meta_ok = ("`e(cmd)'" == "mlogit" & "`e(prefix)'" == "svy" & "`e(vce)'" == "linearized" & "`e(vcetype)'" == "Linearized" & "`e(eqnames)'" == "low mid high" & "`: coleq e(b)'" == "low low low mid mid mid high high high")
matrix ML_B = e(b)
matrix ML_V = e(V)
matrix ML_OUT = e(out)

* Postestimation: predict pr/xb/stdp + test + lincom + suest with svy: regress
predict double p1 p2 p3, pr
predict double xb2, xb outcome(2)
predict double se2, stdp outcome(2)
summarize p1
scalar pr1_m = r(mean)
summarize p2
scalar pr2_m = r(mean)
summarize xb2
scalar xb2_m = r(mean)
summarize se2
scalar se2_m = r(mean)
test [mid]x1 = [high]x1
scalar test_F = r(F)
scalar test_df = r(df)
scalar test_dfr = r(df_r)
lincom [mid]x1 - [high]x1
scalar lc_est = r(estimate)
scalar lc_se = r(se)

est store sv_ml
gen double ylat = 1.5 + 0.7 * x1 - 0.4 * x2 + 0.5 * sin(_n * 1.9)
svy: regress ylat x1 x2
est store sv_rg
suest sv_ml sv_rg
scalar su_N = e(N)
scalar su_dfr = e(df_r)
matrix SU_V = e(V)

* 2. subpop() + baseoutcome() + noconstant + factor/collinear + extreme scale (1e8 & 1e-8)
svy, subpop(sub): mlogit mcat i.g c.x1 x2 xcol, baseoutcome(3)
scalar sub_N = e(N)
scalar sub_Nsub = e(N_sub)
scalar sub_Nsubpop = e(N_subpop)
scalar sub_base = e(baseout)
scalar sub_ibase = e(ibaseout)
scalar sub_F = e(F)
scalar sub_dfm = e(df_m)
matrix SUB_B = e(b)
matrix SUB_V = e(V)

svy: mlogit mcat x1 x2, b(1) noconstant
scalar nc_base = e(baseout)
scalar nc_F = e(F)
scalar nc_dfm = e(df_m)
scalar nc_rank = e(rank)
matrix NC_B = e(b)
matrix NC_V = e(V)

gen double x1_big = x1 * 1e8
gen double x2_sml = x2 * 1e-8
svy: mlogit mcat x1_big x2_sml, base(2)
scalar scl_b1 = _b[low:x1_big]
scalar scl_b2 = _b[low:x2_sml]
scalar scl_se1 = _se[low:x1_big]
scalar scl_se2 = _se[low:x2_sml]
scalar scl_F = e(F)

* 3. Constant-only + weighted default baseoutcome + equal-weight tie-break
svy: mlogit mcat
scalar conly_dfm = e(df_m)
scalar conly_F_miss = missing(e(F))
scalar conly_rank = e(rank)

gen double pw_skew = cond(mcat == 3, 20.0, 1.0)
svyset psu [pw=pw_skew], strata(st)
svy: mlogit mcat x1 x2
scalar defbase_w = e(baseout)
svy: mlogit mcat x1 x2, baseoutcome(.)
scalar defbase_dot = e(baseout)
svy: mlogit mcat x1 x2, baseoutcome(.a)
scalar defbase_dota = e(baseout)

gen int mcat_tie = 1 + mod(_n - 1, 3)
svyset psu, strata(st)
svy: mlogit mcat_tie x1 x2
scalar defbase_tie = e(baseout)
scalar uw_Npop = e(N_pop)
matrix UW_V = e(V)

* 4. Zero-weight rows (with missing depvar) + dof(9) + singleunit(centered)
gen double pwz = cond(mod(_n, 15) == 0, 0, pw)
gen int mcat_z = mcat
replace mcat_z = . if pwz == 0
svyset psu [pw=pwz], strata(st) dof(9)
svy: mlogit mcat_z x1 x2
scalar pwz_N = e(N)
scalar pwz_Npop = e(N_pop)
scalar pwz_dfr = e(df_r)
scalar pwz_F = e(F)
matrix PWZ_V = e(V)

* 5. rrr prefix/option, replay, and error codes
svyset psu [pw=pw], strata(st)
svy, rrr: mlogit mcat x1 x2
scalar rc_prefix_rrr = _rc
svy: mlogit mcat x1 x2, rrr
scalar rc_cmd_rrr = _rc
svy: mlogit, rrr
scalar rc_replay_rrr = _rc
mlogit
scalar rc_bare_mlogit_replay = _rc
scalar bare_mlogit_pref_ok = ("`e(prefix)'" == "svy")
mlogit, rrr
scalar rc_bare_mlogit_rrr = _rc
capture svy: mlogit mcat x1 x2, eform
scalar rc_cmd_eform = _rc
capture svy: mlogit mcat x1 x2, eform(RR)
scalar rc_cmd_eform_s = _rc
capture svy, eform: mlogit mcat x1 x2
scalar rc_prefix_eform = _rc
capture svy, eform(RR): mlogit mcat x1 x2
scalar rc_prefix_eform_s = _rc
capture svy, rrr: regress ylat x1 x2
scalar rc_rrr_reg = _rc
capture svy: mlogit mcat x1 x2, base(99)
scalar rc_base99 = _rc
gen byte one = 1
capture svy: mlogit one x1 x2
scalar rc_1cat = _rc
gen double off = 0.1 * x1
capture svy: mlogit mcat x1 x2, offset(off)
scalar rc_offset = _rc
capture svy: mlogit mcat x1 x2 [pw=pw]
scalar rc_wt = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m9_svy_mlogit", script)
        .tolerances(1e-6, 1e-6)
        .require_scalars(scalars(&[
            "ml_N",
            "ml_Npop",
            "ml_Nstr",
            "ml_Npsu",
            "ml_dfr",
            "ml_dfm",
            "ml_F",
            "ml_p",
            "ml_rank",
            "ml_kout",
            "ml_keq",
            "ml_keqm",
            "ml_keqb",
            "ml_base",
            "ml_ibase",
            "ml_meta_ok",
            "pr1_m",
            "pr2_m",
            "xb2_m",
            "se2_m",
            "test_F",
            "test_df",
            "test_dfr",
            "lc_est",
            "lc_se",
            "su_N",
            "su_dfr",
            "sub_N",
            "sub_Nsub",
            "sub_Nsubpop",
            "sub_base",
            "sub_ibase",
            "sub_F",
            "sub_dfm",
            "nc_base",
            "nc_F",
            "nc_dfm",
            "nc_rank",
            "scl_b1",
            "scl_b2",
            "scl_se1",
            "scl_se2",
            "scl_F",
            "conly_dfm",
            "conly_F_miss",
            "conly_rank",
            "defbase_w",
            "defbase_dot",
            "defbase_dota",
            "defbase_tie",
            "uw_Npop",
            "pwz_N",
            "pwz_Npop",
            "pwz_dfr",
            "pwz_F",
            "rc_prefix_rrr",
            "rc_cmd_rrr",
            "rc_replay_rrr",
            "rc_bare_mlogit_replay",
            "bare_mlogit_pref_ok",
            "rc_bare_mlogit_rrr",
            "rc_cmd_eform",
            "rc_cmd_eform_s",
            "rc_prefix_eform",
            "rc_prefix_eform_s",
            "rc_rrr_reg",
            "rc_base99",
            "rc_1cat",
            "rc_offset",
            "rc_wt",
        ]))
        .require_matrices(matrices(&[
            "ML_B", "ML_V", "ML_OUT", "SU_V", "SUB_B", "SUB_V", "NC_B", "NC_V", "UW_V", "PWZ_V",
        ]));
    run(&case);
}

#[test]
fn wave2f_m10_qreg_weights_and_svy_opts_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set more off
set obs 80
gen int id = _n
gen double x1 = sin(_n * 0.73) + 0.3 * cos(_n * 0.29)
gen double x2 = cos(_n * 1.17) - 0.2 * sin(_n * 0.51)
gen double y = 1.2 + 1.8 * x1 - 0.9 * x2 + 0.6 * sin(_n * 2.31) + 0.25 * x1 * cos(_n * 1.7)
gen int fw = 1 + mod(_n * 3, 5)
gen double w = 0.6 + mod(_n * 7, 11) * 0.35
gen double w_big = w * 1e6
gen double w_sml = w * 1e-6

* 1. Unweighted baseline + Fortran d/D scientific notation in quantile()
qreg y x1 x2, q(5d-1)
scalar uw_N = e(N)
scalar uw_dfr = e(df_r)
scalar uw_q = e(q)
scalar uw_qv = e(q_v)
scalar uw_rdev = e(sum_rdev)
scalar uw_adev = e(sum_adev)
matrix UW_B = e(b)
matrix UW_V = e(V)

qreg y x1 x2, q(2.5D-1)
scalar d25_q = e(q)
scalar d25_qv = e(q_v)
scalar d25_b1 = _b[x1]
scalar d25_se1 = _se[x1]

capture qreg y x1 x2, q(.5) q(.5)
scalar rc_dup_q = _rc

* 2. Weighted qreg: [fw] default vce(iid) & vce(robust) across quantiles
qreg y x1 x2 [fw=fw]
scalar fw_N = e(N)
scalar fw_dfr = e(df_r)
scalar fw_qv = e(q_v)
scalar fw_rdev = e(sum_rdev)
scalar fw_adev = e(sum_adev)
scalar fw_meta_ok = ("`e(wtype)'" == "fweight" & "`e(vce)'" == "iid")
matrix FW_B = e(b)
matrix FW_V = e(V)

qreg y x1 x2 [fw=fw], q(.25) vce(robust)
scalar fwr25_N = e(N)
scalar fwr25_qv = e(q_v)
scalar fwr25_rdev = e(sum_rdev)
scalar fwr25_adev = e(sum_adev)
scalar fwr25_meta_ok = ("`e(vce)'" == "robust" & "`e(vcetype)'" == "Robust")
matrix FWR25_B = e(b)
matrix FWR25_V = e(V)

* 3. Weighted qreg: [iw] default vce(iid) & vce(robust)
qreg y x1 x2 [iw=w]
scalar iw_N = e(N)
scalar iw_dfr = e(df_r)
scalar iw_qv = e(q_v)
scalar iw_rdev = e(sum_rdev)
scalar iw_adev = e(sum_adev)
scalar iw_meta_ok = ("`e(wtype)'" == "iweight" & "`e(vce)'" == "iid")
matrix IW_B = e(b)
matrix IW_V = e(V)

qreg y x1 x2 [iw=w], q(.75) vce(robust)
scalar iwr75_N = e(N)
scalar iwr75_qv = e(q_v)
scalar iwr75_rdev = e(sum_rdev)
scalar iwr75_adev = e(sum_adev)
matrix IWR75_B = e(b)
matrix IWR75_V = e(V)

* 4. Weighted qreg: [pw] defaults to robust, matches [iw] robust, scale-invariant on 1e±6
qreg y x1 x2 [pw=w], q(.75)
scalar pw75_N = e(N)
scalar pw75_dfr = e(df_r)
scalar pw75_qv = e(q_v)
scalar pw75_rdev = e(sum_rdev)
scalar pw75_adev = e(sum_adev)
scalar pw75_meta_ok = ("`e(wtype)'" == "pweight" & "`e(vce)'" == "robust" & "`e(vcetype)'" == "Robust")
matrix PW75_B = e(b)
matrix PW75_V = e(V)

qreg y x1 x2 [pw=w_big], q(.75)
scalar pwbig_b1 = _b[x1]
scalar pwbig_se1 = _se[x1]
qreg y x1 x2 [pw=w_sml], q(.75)
scalar pwsml_b1 = _b[x1]
scalar pwsml_se1 = _se[x1]

predict double qhat, xb
summarize qhat
scalar qhat_m = r(mean)

* 5. Weight & _qreg checks (`_qreg` accepts fw/aw/iw and rejects pw with r(101))
capture qreg y x1 x2 [aw=w]
scalar rc_qreg_aw = _rc
capture qreg y x1 x2 [pw=w], vce(iid)
scalar rc_qreg_pw_iid = _rc
capture _qreg y x1 x2 [pw=w]
scalar rc_uqreg_pw = _rc
_qreg y x1 x2 [fw=fw]
scalar uq_fw_N = r(N)
scalar uq_fw_sw = r(sum_w)
scalar uq_fw_adev = r(sum_adev)
scalar uq_fw_b1 = _b[x1]
_qreg y x1 x2 [aw=w]
scalar uq_aw_N = r(N)
scalar uq_aw_sw = r(sum_w)
scalar uq_aw_adev = r(sum_adev)
scalar uq_aw_b1 = _b[x1]
_qreg y x1 x2 [iw=w]
scalar uq_iw_N = r(N)
scalar uq_iw_sw = r(sum_w)
scalar uq_iw_adev = r(sum_adev)
scalar uq_iw_b1 = _b[x1]

* Carbon R1 P2-3: tiny weights (1e-10) + _qreg quantile() abbrev & non-finite validation
gen double w_tiny = w * 1e-10
qreg y x1 x2 [iw=w_tiny], q(.5)
scalar wtiny_qv = e(q_v)
scalar wtiny_rdev = e(sum_rdev)
scalar wtiny_r2p = e(r2_p)
capture _qreg y x1 x2, q(0.25)
scalar rc_uq_q1 = _rc
_qreg y x1 x2, qu(0.25)
scalar uq_qu25_q = r(q)
capture _qreg y x1 x2, quantile(nan)
scalar rc_uq_nan = _rc
capture _qreg y x1 x2, quantile(inf)
scalar rc_uq_inf = _rc

* 6. svy: regress, noc (3-char abbrev), svy glm-like 5-char nocon (Carbon R1 P1-1) & baseoutcome() (P3-1)
gen int psu = ceil(_n / 8)
gen int st = cond(_n <= 40, 1, 2)
gen byte ybin = (0.3 + 0.9 * x1 - 0.6 * x2 + 0.5 * sin(_n * 1.9)) > 0
gen int ycnt = floor(exp(0.5 + 0.3 * x1))
gen double yfrac = 1 / (1 + exp(-(0.2 + 0.7 * x1 - 0.4 * x2)))
gen int mcat = cond(x1 + 0.5 * sin(_n * 2.1) < -0.35, 1, cond(x1 + 0.5 * sin(_n * 2.1) < 0.45, 2, 3))
svyset psu [pw=w], strata(st)

svy: regress y x1 x2, noc
scalar svy_noc_N = e(N)
scalar svy_noc_F = e(F)
scalar svy_noc_b1 = _b[x1]
scalar svy_noc_se1 = _se[x1]

capture svy: logit ybin x1 x2, noc
scalar rc_svy_logit_noc = _rc
capture svy: logit ybin x1 x2, noco
scalar rc_svy_logit_noco = _rc
svy: logit ybin x1 x2, nocon
scalar svy_logit_nc5_b1 = _b[x1]
svy: logistic ybin x1 x2, nocon
scalar svy_logis_nc5_b1 = _b[x1]
svy: probit ybin x1 x2, nocon
scalar svy_probit_nc5_b1 = _b[x1]
svy: poisson ycnt x1 x2, nocon
scalar svy_pois_nc5_b1 = _b[x1]
svy: fracreg logit yfrac x1 x2, nocon
scalar svy_flog_nc5_b1 = _b[x1]
svy: fracreg probit yfrac x1 x2, nocon
scalar svy_fpro_nc5_b1 = _b[x1]
svy: logit ybin x1 x2, nocons
scalar svy_logit_nc_b1 = _b[x1]

capture svy: mlogit mcat x1 x2, noc
scalar rc_svy_mlogit_noc = _rc
capture svy: mlogit mcat x1 x2, nocon
scalar rc_svy_mlogit_nocon = _rc
svy: mlogit mcat x1 x2, nocons
scalar svy_mlogit_nc_base = e(baseout)

capture mlogit mcat x1 x2, baseoutcome(.A)
scalar rc_mlogit_dotA = _rc
capture mlogit mcat x1 x2, baseoutcome(nan)
scalar rc_mlogit_nan = _rc
capture mlogit mcat x1 x2, baseoutcome(2) baseoutcome()
scalar rc_mlogit_dupbase = _rc
mlogit mcat x1 x2, baseoutcome(.a)
scalar mlogit_dota_base = e(baseout)
mlogit mcat x1 x2, baseoutcome()
scalar mlogit_empty_base = e(baseout)

capture svy: mlogit mcat x1 x2, baseoutcome(.A)
scalar rc_svy_mlogit_dotA = _rc
capture svy: mlogit mcat x1 x2, baseoutcome(2) baseoutcome()
scalar rc_svy_mlogit_dupbase = _rc
svy: mlogit mcat x1 x2, baseoutcome(.a)
scalar svy_mlogit_dota_base = e(baseout)
svy: mlogit mcat x1 x2, baseoutcome()
scalar svy_mlogit_empty_base = e(baseout)

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m10_qreg_weights_svy", script)
        .tolerances(1e-5, 1e-5)
        .require_scalars(scalars(&[
            "uw_N",
            "uw_dfr",
            "uw_q",
            "uw_qv",
            "uw_rdev",
            "uw_adev",
            "d25_q",
            "d25_qv",
            "d25_b1",
            "d25_se1",
            "rc_dup_q",
            "fw_N",
            "fw_dfr",
            "fw_qv",
            "fw_rdev",
            "fw_adev",
            "fw_meta_ok",
            "fwr25_N",
            "fwr25_qv",
            "fwr25_rdev",
            "fwr25_adev",
            "fwr25_meta_ok",
            "iw_N",
            "iw_dfr",
            "iw_qv",
            "iw_rdev",
            "iw_adev",
            "iw_meta_ok",
            "iwr75_N",
            "iwr75_qv",
            "iwr75_rdev",
            "iwr75_adev",
            "pw75_N",
            "pw75_dfr",
            "pw75_qv",
            "pw75_rdev",
            "pw75_adev",
            "pw75_meta_ok",
            "pwbig_b1",
            "pwbig_se1",
            "pwsml_b1",
            "pwsml_se1",
            "qhat_m",
            "rc_qreg_aw",
            "rc_qreg_pw_iid",
            "rc_uqreg_pw",
            "uq_fw_N",
            "uq_fw_sw",
            "uq_fw_adev",
            "uq_fw_b1",
            "uq_aw_N",
            "uq_aw_sw",
            "uq_aw_adev",
            "uq_aw_b1",
            "uq_iw_N",
            "uq_iw_sw",
            "uq_iw_adev",
            "uq_iw_b1",
            "wtiny_qv",
            "wtiny_rdev",
            "wtiny_r2p",
            "rc_uq_q1",
            "uq_qu25_q",
            "rc_uq_nan",
            "rc_uq_inf",
            "svy_noc_N",
            "svy_noc_F",
            "svy_noc_b1",
            "svy_noc_se1",
            "rc_svy_logit_noc",
            "rc_svy_logit_noco",
            "svy_logit_nc5_b1",
            "svy_logis_nc5_b1",
            "svy_probit_nc5_b1",
            "svy_pois_nc5_b1",
            "svy_flog_nc5_b1",
            "svy_fpro_nc5_b1",
            "svy_logit_nc_b1",
            "rc_svy_mlogit_noc",
            "rc_svy_mlogit_nocon",
            "svy_mlogit_nc_base",
            "rc_mlogit_dotA",
            "rc_mlogit_nan",
            "rc_mlogit_dupbase",
            "mlogit_dota_base",
            "mlogit_empty_base",
            "rc_svy_mlogit_dotA",
            "rc_svy_mlogit_dupbase",
            "svy_mlogit_dota_base",
            "svy_mlogit_empty_base",
        ]))
        .require_matrices(matrices(&[
            "UW_B", "UW_V", "FW_B", "FW_V", "FWR25_B", "FWR25_V", "IW_B", "IW_V", "IWR75_B",
            "IWR75_V", "PW75_B", "PW75_V",
        ]));
    run(&case);
}

#[test]
fn wave2f_m10_regress_iw_and_jackknife_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set more off
set obs 48
gen int id = _n
gen double x1 = sin(_n * 0.71)
gen double x2 = cos(_n * 1.13)
gen double x3 = sin(_n * 1.97)
gen double x1dup = x1
gen double x1_big = 1e4 + x1
gen double y = 1.5 + 2.0 * x1 - 0.7 * x2 + 0.9 * sin(_n * 2.3)
gen double w = 0.7 + mod(_n * 3, 7) * 0.35
gen int fw = 1 + mod(_n, 3)
gen int cl = ceil(_n / 6)
gen str4 clstr = "g" + string(cl)
gen int cl_a = ceil(_n / 12)
gen int cl_b = mod(_n, 2) + 1
gen int cl3 = cond(_n <= 16, 1, cond(_n <= 32, 2, 3))
gen int cl2 = (_n > 24) + 1
gen int cl1 = 1
gen byte iso = (_n == 1)
gen byte iso_cl = (cl3 == 1)

* 1. regress [iw=w] with robust, cluster, hc2, hc3, standalone hc2/hc3, noconstant
regress y x1 x2 [iw=w], vce(robust)
scalar iw_rob_N = e(N)
scalar iw_rob_sw = e(sum_w)
scalar iw_rob_r2 = e(r2)
scalar iw_rob_r2a = e(r2_a)
scalar iw_rob_ll = e(ll)
scalar iw_rob_ll0 = e(ll_0)
scalar iw_rob_F = e(F)
scalar iw_rob_dfr = e(df_r)
scalar iw_rob_wt_ok = ("`e(wtype)'" == "iweight")
matrix IW_ROB_V = e(V)
matrix IW_ROB_VMB = e(V_modelbased)

regress y x1 x2 [iw=w], vce(cluster cl)
scalar iw_cl_N = e(N)
scalar iw_cl_Nc = e(N_clust)
scalar iw_cl_F = e(F)
scalar iw_cl_dfr = e(df_r)
matrix IW_CL_V = e(V)

regress y x1 x2 [iw=w], vce(hc2)
scalar iw_hc2_F = e(F)
scalar iw_hc2_se1 = _se[x1]
regress y x1 x2 [iw=w], vce(hc3)
scalar iw_hc3_F = e(F)
scalar iw_hc3_se1 = _se[x1]
regress y x1 x2 [iw=w], hc2
scalar iw_shc2_se1 = _se[x1]
regress y x1 x2 [iw=w], hc3
scalar iw_shc3_se1 = _se[x1]
regress y x1 x2 [iw=w], noconstant vce(robust)
scalar iw_nc_F = e(F)
scalar iw_nc_se1 = _se[x1]

* 2. regress, vce(jackknife) unweighted + mse + abbreviations + test/lincom
regress y x1 x2, vce(jackknife)
scalar jk_N = e(N)
scalar jk_nr = e(N_reps)
scalar jk_nm = e(N_misreps)
scalar jk_dfm = e(df_m)
scalar jk_dfr = e(df_r)
scalar jk_rk = e(rank)
scalar jk_F = e(F)
scalar jk_p = e(p)
scalar jk_meta_ok = ("`e(vce)'" == "jackknife" & "`e(vcetype)'" == "Jackknife" & "`e(prefix)'" == "jackknife" & "`e(mse)'" == "")
matrix JK_V = e(V)
matrix JK_VMB = e(V_modelbased)
matrix JK_BJK = e(b_jk)
test x1 x2
scalar jk_test_F = r(F)
scalar jk_test_p = r(p)
lincom x1 - x2
scalar jk_lc_se = r(se)

regress y x1 x2, vce(jknife, mse nodots noisily)
scalar jkm_F = e(F)
scalar jkm_p = e(p)
scalar jkm_meta_ok = ("`e(vcetype)'" == "Jknife *" & "`e(mse)'" == "mse")
matrix JKM_V = e(V)
matrix JKM_BJK = e(b_jk)

regress y x1 x2, vce(jk, dots(5))
scalar jk_abbr1_se1 = _se[x1]
regress y x1 x2, vce(jack)
scalar jk_abbr2_se1 = _se[x1]

* 3. Clustered jackknife: numeric, mse, string, multi-var, idcluster (not left in dataset)
regress y x1 x2, vce(jackknife, cluster(cl))
scalar jkc_Nc = e(N_clust)
scalar jkc_nr = e(N_reps)
scalar jkc_dfr = e(df_r)
scalar jkc_F = e(F)
scalar jkc_p = e(p)
scalar jkc_clv_ok = ("`e(clustvar)'" == "cl")
matrix JKC_V = e(V)
matrix JKC_BJK = e(b_jk)

regress y x1 x2, vce(jackknife, cluster(cl) mse)
scalar jkcm_F = e(F)
scalar jkcm_p = e(p)
matrix JKCM_V = e(V)

regress y x1 x2, vce(jackknife, cluster(clstr) idcluster(tmp_cid))
scalar jkc_str_se1 = _se[x1]
capture confirm variable tmp_cid
scalar rc_no_tmp_cid = _rc

regress y x1 x2, vce(jackknife, cluster(cl_a cl_b))
scalar jkc_mv_Nc = e(N_clust)
scalar jkc_mv_dfr = e(df_r)
scalar jkc_mv_se1 = _se[x1]

regress y x1 x2, vce(jackknife) cluster(cl)
scalar jkc_outer1_se1 = _se[x1]
matrix JKC_OUTER_VMB = e(V_modelbased)
regress y x1 x2, cluster(cl) vce(jackknife, mse)
scalar jkc_outer2_se1 = _se[x1]
capture regress y x1 x2, vce(jackknife, cluster(cl)) cluster(cl3)
scalar rc_jkc_conflict = _rc
capture regress y x1 x2, beta vce(jackknife) cluster(cl)
scalar rc_jk_beta_outer = _rc

* Carbon R1 P1-5 & P2-2: inner missing cluster -> r(459), outer missing cluster -> rc 0,
* wildcard cluster(cl_*), bare dots, e(marginsprop) == "minus"
gen int misscl = cond(_n <= 3, ., cl)
capture regress y x1 x2, vce(jackknife, cluster(misscl))
scalar rc_jk_in_clmiss = _rc
regress y x1 x2, vce(jackknife) cluster(misscl)
scalar jk_out_clmiss_N = e(N)
scalar jk_out_clmiss_se1 = _se[x1]
regress y x1 x2, vce(jackknife, cluster(cl_*))
scalar jk_wild_Nc = e(N_clust)
scalar jk_wild_se1 = _se[x1]
regress y x1 x2, vce(jackknife, dots)
scalar jk_baredots_ok = ("`e(marginsprop)'" == "minus")
capture regress y x1 x2, vce(jackknife, dots nodots)
scalar rc_jk_bd_nodots = _rc
capture regress y x1 x2, vce(jackknife, dots noisily)
scalar rc_jk_bd_noi = _rc

* Carbon R1 P1-3: outlier cluster & outlier obs (1e7) in centered & uncentered modes
gen int hgrp = 1 + mod(_n, 3)
gen byte hd1 = (hgrp == 1)
gen byte hd2 = (hgrp == 2)
gen byte hd3 = (hgrp == 3)
gen byte hone = 1
gen double x_ocl = x1 + cond(cl == 1, 1e7, 0)
gen double y_ocl = 1.5 + 2.0 * x_ocl - 0.7 * x2 + 0.9 * sin(_n * 2.3)
regress y_ocl x_ocl x2, vce(jackknife, cluster(cl))
scalar ocl_nr = e(N_reps)
scalar ocl_nm = e(N_misreps)
scalar ocl_se1 = _se[x_ocl]
scalar ocl_se2 = _se[x2]
scalar ocl_F = e(F)

regress y_ocl hd1 hd2 hd3 x_ocl, noconstant vce(jackknife, cluster(cl))
scalar ocl_nc_nr = e(N_reps)
scalar ocl_nc_se = _se[x_ocl]
scalar ocl_nc_F = e(F)

gen double x_oobs = x1 + cond(_n == 1, 1e7, 0)
gen double y_oobs = 1.5 + 2.0 * x_oobs - 0.7 * x2 + 0.9 * sin(_n * 2.3)
regress y_oobs x_oobs x2, vce(jackknife)
scalar oobs_nr = e(N_reps)
scalar oobs_nm = e(N_misreps)
scalar oobs_se1 = _se[x_oobs]
scalar oobs_F = e(F)

* Carbon R1 P1-6 & R4 P1-1: hascons with jackknife (without vs with noconstant, full b/V/V_mb/b_jk/stripes)
regress y hd1 hd2 hd3, hascons vce(jackknife)
scalar hc3_dfm = e(df_m)
scalar hc3_F = e(F)
scalar hc3_p = e(p)
local hc3_cn : colnames e(b)
scalar hc3_cn_ok = ("`hc3_cn'" == "hd1 hd2 o.hd3 _cons")
matrix HC3_B = e(b)
matrix HC3_V = e(V)
matrix HC3_BJK = e(b_jk)
regress y hd1 hd2 hd3, noconstant hascons vce(jackknife)
scalar hc3nc_dfm = e(df_m)
scalar hc3nc_F = e(F)
local hc3nc_cn : colnames e(b)
scalar hc3nc_cn_ok = ("`hc3nc_cn'" == "hd1 hd2 hd3 o._cons")
matrix HC3NC_B = e(b)
matrix HC3NC_V = e(V)
regress y hd1 hd2 hd3 x1, hascons vce(jackknife)
scalar hc3x_dfm = e(df_m)
scalar hc3x_F = e(F)
scalar hc3x_p = e(p)
local hc3x_cn : colnames e(b)
scalar hc3x_cn_ok = ("`hc3x_cn'" == "hd1 hd2 o.hd3 x1 _cons")
regress y hone, hascons vce(jackknife)
scalar hc1_dfm = e(df_m)
scalar hc1_F_miss = missing(e(F))
local hc1_cn : colnames e(b)
scalar hc1_cn_ok = ("`hc1_cn'" == "o.hone _cons")
scalar hc1_bcons = _b[_cons]

* 4. G=3 cluster rank subtleties + 1 singular cluster + G<3 errors
regress y x1 x2, vce(jackknife, cluster(cl3))
scalar g3_2s_rk = e(rank)
scalar g3_2s_dfm = e(df_m)
scalar g3_2s_dfr = e(df_r)
scalar g3_2s_F = e(F)
scalar g3_2s_p = e(p)

regress y x1 x2 x3, vce(jackknife, cluster(cl3))
scalar g3_3s_rk = e(rank)
scalar g3_3s_dfm = e(df_m)
scalar g3_3s_F_miss = missing(e(F))
scalar g3_3s_p_miss = missing(e(p))

regress y x1 iso_cl, vce(jackknife, cluster(cl3))
scalar g3_1m_nr = e(N_reps)
scalar g3_1m_nm = e(N_misreps)
scalar g3_1m_dfr = e(df_r)
scalar g3_1m_F_miss = missing(e(F))

capture regress y x1 x2, vce(jackknife, cluster(cl2))
scalar rc_g2 = _rc
capture regress y x1 x2, vce(jackknife, cluster(cl1))
scalar rc_g1 = _rc

* 5. Weights ([pw], [pw]+cluster, [fw]), leverage-1 replicate, shifted x, constant-only, noconstant, collinear
regress y x1 x2 [pw=w], vce(jackknife)
scalar jkpw_nr = e(N_reps)
scalar jkpw_dfr = e(df_r)
scalar jkpw_F = e(F)
scalar jkpw_p = e(p)
matrix JKPW_V = e(V)
matrix JKPW_VMB = e(V_modelbased)

regress y x1 x2 [pw=w], vce(jackknife, cluster(cl))
scalar jkpwc_Nc = e(N_clust)
scalar jkpwc_F = e(F)
matrix JKPWC_V = e(V)

regress y x1 x2 [fw=fw], vce(jackknife)
scalar jkfw_N = e(N)
scalar jkfw_nr = e(N_reps)
scalar jkfw_dfr = e(df_r)
scalar jkfw_F = e(F)
scalar jkfw_p = e(p)
matrix JKFW_V = e(V)
matrix JKFW_VMB = e(V_modelbased)
matrix JKFW_BJK = e(b_jk)

regress y x1 iso, vce(jackknife)
scalar jkiso_nr = e(N_reps)
scalar jkiso_nm = e(N_misreps)
scalar jkiso_dfr = e(df_r)
scalar jkiso_se1 = _se[x1]
scalar jkiso_se_iso = _se[iso]

regress y x1_big x2, vce(jackknife)
scalar jkbig_se1 = _se[x1_big]
scalar jkbig_F = e(F)

regress y, vce(jackknife)
scalar jkcons_dfm = e(df_m)
scalar jkcons_dfr = e(df_r)
scalar jkcons_rk = e(rank)
scalar jkcons_F_miss = missing(e(F))
scalar jkcons_p_miss = missing(e(p))
scalar jkcons_se0 = _se[_cons]

regress y x1 x2, noconstant vce(jackknife)
scalar jknc_dfm = e(df_m)
scalar jknc_F = e(F)
scalar jknc_se1 = _se[x1]

regress y x1 x1dup x2, vce(jackknife)
scalar jkcol_rk = e(rank)
scalar jkcol_dfm = e(df_m)
scalar jkcol_F = e(F)

regress y x1 x2, hc2 vce(jackknife)
scalar jkhc2_ok = ("`e(vce)'" == "jackknife")
regress y x1 x2, beta vce(jackknife, cluster(cl))
scalar jkbeta_F = e(F)

* Carbon R2 P2-1: inner/outer cluster() consistency after abbreviation & wildcard expansion
gen int uniqcl = ceil(_n / 6)
regress y x1 x2, vce(jackknife, cluster(uniqcl)) cluster(uniqc)
scalar jk_abbr_cl_ok = ("`e(clustvar)'" == "uniqcl")
scalar jk_abbr_cl_se1 = _se[x1]
regress y x1 x2, cluster(uniqc) vce(jackknife, cluster(uniqc*))
scalar jk_wild_cl_ok = ("`e(clustvar)'" == "uniqcl")
scalar jk_wild_cl_se1 = _se[x1]
regress y x1 x2, vce(jackknife, cluster(uniqcl)) cluster(uniqc*)
scalar jk_wout_cl_ok = ("`e(clustvar)'" == "uniqcl")
capture regress y x1 x2, vce(jackknife, cluster(cl_*)) cluster(cl)
scalar rc_jk_w2_cl = _rc
capture regress y x1 x2 [fw=fw], vce(jackknife) cluster(uniqc)
scalar rc_jk_fw_outcl = _rc

* Carbon R3 P1-1: [pw] with N_misreps > 0 (clustered & unclustered, !mse & mse)
gen byte d_cl1 = (cl == 1)
gen byte d_cl2 = (cl == 2)
regress y d_cl1 d_cl2 x1 x2 [pw=w], vce(jackknife, cluster(cl))
scalar jkpw_cm_nr = e(N_reps)
scalar jkpw_cm_nm = e(N_misreps)
scalar jkpw_cm_dfr = e(df_r)
scalar jkpw_cm_F = e(F)
matrix JKPW_CM_V = e(V)
matrix JKPW_CM_BJK = e(b_jk)

regress y d_cl1 d_cl2 x1 x2 [pw=w], vce(jackknife, cluster(cl) mse)
scalar jkpw_cmm_F = e(F)
matrix JKPW_CMM_V = e(V)
matrix JKPW_CMM_BJK = e(b_jk)

regress y x1 iso [pw=w], vce(jackknife)
scalar jkpw_um_nr = e(N_reps)
scalar jkpw_um_nm = e(N_misreps)
scalar jkpw_um_dfr = e(df_r)
scalar jkpw_um_F = e(F)
matrix JKPW_UM_V = e(V)
matrix JKPW_UM_BJK = e(b_jk)

regress y x1 iso [pw=w], vce(jackknife, mse)
scalar jkpw_umm_F = e(F)
matrix JKPW_UMM_V = e(V)
matrix JKPW_UMM_BJK = e(b_jk)

* Carbon R3 P2-2: tilde wildcard, empty cluster(), repeated vce(jackknife) + outer cluster
regress y x1 x2, vce(jackknife, cluster(uni~)) cluster(uni~)
scalar jk_tilde_ok = ("`e(clustvar)'" == "uniqcl")
scalar jk_tilde_se1 = _se[x1]
capture regress y x1 x2, vce(jackknife, cluster(cl~))
scalar rc_jk_tilde_amb = _rc
capture regress y x1 x2, vce(jackknife, cluster(zzz~))
scalar rc_jk_tilde_0 = _rc
regress y x1 x2, vce(jackknife) cluster()
scalar jk_empcl_ok = ("`e(clustvar)'" == "")
regress y x1 x2, vce(jackknife, cluster(cl)) cluster()
scalar jk_in_empcl_ok = ("`e(clustvar)'" == "cl")
regress y x1 x2, cluster(cl) vce(jackknife) vce(jackknife)
scalar jk_rep1_se1 = _se[x1]
regress y x1 x2, vce(jackknife) cluster(cl) vce(jackknife)
scalar jk_rep2_se1 = _se[x1]
capture regress y x1 x2, vce(jackknife, cluster(cl)) vce(jackknife)
scalar rc_jk_rep_diff = _rc

* Carbon R4 P1-2 & P2-2: standalone cluster() wildcards vs vce(cluster), repeated vce, empty cluster(), sample precedence
regress y x1 x2, cluster(uniqc*)
scalar reg_clw_ok = ("`e(clustvar)'" == "uniqcl")
regress y x1 x2, cluster(uni~)
scalar reg_clt_ok = ("`e(clustvar)'" == "uniqcl")
capture regress y x1 x2, vce(cluster uniqc*)
scalar rc_reg_vclw = _rc
capture regress y x1 x2, vce(cluster zzz*)
scalar rc_reg_vcl0 = _rc
capture regress y x1 x2, vce(cluster uni~)
scalar rc_reg_vclt = _rc
capture regress y x1 x2, cluster(no_cl1 no_cl2)
scalar rc_reg_cl2m = _rc
capture regress y x1 x2, vce(jackknife) vce(jknife)
scalar rc_reg_rep_jkabbr = _rc
capture regress y x1 x2, vce(jackknife, nodots) cluster(cl) vce(jackknife)
scalar rc_reg_rep_jknod = _rc
regress y x1 x2, vce(jackknife,  mse) vce(jackknife, mse)
scalar reg_rep_2sp_se1 = _se[x1]
capture regress y x1 x2, cluster(cl) cluster()
scalar rc_reg_cl_emp = _rc
capture regress y x1 x2, vce(jackknife) cluster(cl) cluster()
scalar rc_reg_jk_cl_emp = _rc
regress y x1 x2, vce(jackknife) cluster() cluster(cl)
scalar reg_jk_emp_cl_ok = ("`e(clustvar)'" == "cl")
capture regress y x1 x2 if 0, vce(jackknife) cluster(cl cl3)
scalar rc_reg_if0_2cl = _rc
capture regress y x1 x2 [aw=w] if 0, vce(jackknife) cluster(cl cl3)
scalar rc_reg_aw_if0 = _rc
gen int cl_allmiss = .
capture regress y x1 x2 [fw=fw], vce(jackknife) cluster(cl_allmiss)
scalar rc_reg_allm_fw = _rc
capture regress y x1 x2, vce(jackknife, cluster(no_cl)) cluster(cl_allmiss)
scalar rc_reg_allm_nocl = _rc

* Carbon R5 P1-1: unequal-size exhaustive dummies & rescaled collinear RHS under vce(jackknife)
gen byte hd1u = (_n <= 8)
gen byte hd2u = (_n > 8 & _n <= 24)
gen byte hd3u = (_n > 24)
regress y hd1u hd2u hd3u, hascons vce(jackknife)
local hcu_cn : colnames e(b)
scalar hcu_cn_ok = ("`hcu_cn'" == "hd1u hd2u o.hd3u _cons")
matrix HCU_B = e(b)
matrix HCU_V = e(V)

gen double x_small = 1e-3 * x1
gen double x_big = 1e3 * x1
regress y x_small x_big x2, vce(jackknife)
local xsb_cn : colnames e(b)
scalar xsb_cn_ok = ("`xsb_cn'" == "x_small o.x_big x2 _cons")

* Carbon R5 P1-2: constant-within-cluster [fw] + cluster() under vce(jackknife)
gen int fw_const = 1 + mod(cl, 3)
regress y x1 x2 [fw=fw_const], vce(jackknife, cluster(cl))
scalar jkfwd_N = e(N)
scalar jkfwd_Nc = e(N_clust)
scalar jkfwd_nr = e(N_reps)
scalar jkfwd_dfr = e(df_r)
matrix JKFWD_V = e(V)
matrix JKFWD_BJK = e(b_jk)
matrix JKFWD_VMB = e(V_modelbased)

regress y x1 x2 [fw=fw_const], vce(jackknife, cluster(cl) mse)
scalar jkfwdm_F = e(F)
matrix JKFWD_MSE_V = e(V)

regress y x1 x2 [fw=fw_const], vce(jackknife) cluster(cl)
scalar jkfwd_out_dfr = e(df_r)
matrix JKFWD_OUT_VMB = e(V_modelbased)

gen byte d_cl3 = (cl == 3)
regress y d_cl1 d_cl3 x1 x2 [fw=fw_const], vce(jackknife, cluster(cl))
scalar jkfwd_mis_nr = e(N_reps)
scalar jkfwd_mis_nm = e(N_misreps)
scalar jkfwd_mis_dfr = e(df_r)
scalar jkfwd_mis_se1 = _se[x1]

* Carbon R5 P2-1 & P2-2: vce(cluster ...) ambiguous/range/_all, regress cluster() r(198)/range, empty vce(), multi empty cluster(), e() clear
capture regress y x1 x2, vce(cluster cl_*)
scalar rc_reg_vcl_amb = _rc
capture regress y x1 x2, vce(cluster cl_a-cl_b)
scalar rc_reg_vcl_rng = _rc
capture regress y x1 x2, vce(cluster _all)
scalar rc_reg_vcl_all = _rc
regress y x1 x2, cluster(cl - cl)
scalar reg_cl_rng_ok = ("`e(clustvar)'" == "cl")
capture regress y x1 x2, cluster(no_cl)
scalar rc_reg_cl_miss = _rc
capture regress y x1 x2, cluster(_all)
scalar rc_reg_cl_all = _rc
capture regress y x1 x2, vce() vce()
scalar rc_reg_2evce = _rc
capture regress y x1 x2, vce() vce(jackknife)
scalar rc_reg_evce_jk = _rc
capture regress y x1 x2, vce(robust) vce()
scalar rc_reg_rob_evce = _rc
regress y x1 x2, vce(jackknife) vce()
scalar reg_jk_evce_ok = ("`e(vce)'" == "jackknife")
regress y x1 x2, vce(jackknife) cluster() cluster() cluster(cl)
scalar reg_jk_2emp_cl_ok = ("`e(clustvar)'" == "" & e(N_reps) == 48 & e(N_clust) == 8)
quietly regress y x1
capture regress y x1 x2, vce(jackknife) cluster(cl cl3)
scalar reg_err_clear_ok = (_rc == 198 & "`e(cmd)'" == "")

* Carbon R6 P2-1/P2-2/P2-3: vce(cluster ...) edge rcs, replay vce()/cluster(), empty bounds, vce(jk) vce() vce(rob|cl), e() state
gen byte yb_tmp = (sin(_n * 1.9) > 0)
capture regress y x1 x2, vce(cluster cl~)
local rc_m_t = _rc
capture regress y x1 x2, vce(cluster ~)
local rc_b_t = _rc
capture regress y x1 x2, vce(cluster cl_b-cl_a)
local rc_rr = _rc
capture regress y x1 x2, vce(cluster 123)
local rc_dg = _rc
capture regress y x1 x2, vce(cluster cl_a-cl~)
local rc_rt = _rc
scalar reg_r6_vcl_ok = (`rc_m_t' == 111 & `rc_b_t' == 111 & `rc_rr' == 111 & `rc_dg' == 198 & `rc_rt' == 198)

quietly regress y x1
capture regress, vce()
local rc_rv = _rc
capture regress, cluster()
local rc_rc = _rc
regress y x1 x2, cluster() cluster(cl)
local emp_cl_ok = ("`e(vce)'" == "ols" & "`e(clustvar)'" == "cl" & e(N_clust) == 8)
capture regress y x1 x2, cluster() cluster() cluster()
local rc_3e = _rc
capture regress y x1 x2, cluster() cluster() cluster(cl)
local rc_2ec = _rc
capture regress y x1 x2, vce(jackknife) cluster() cluster() cluster() cluster()
local rc_4ej = _rc
capture regress y x1 x2, vce(jackknife) cluster() cluster() cluster() cluster(cl)
local rc_3ecj = _rc
capture regress y x1 x2, vce(jackknife) vce() vce() vce() vce()
local rc_4evj = _rc
scalar reg_r6_opts_ok = (`rc_rv' == 198 & `rc_rc' == 198 & `emp_cl_ok' == 1 & `rc_3e' == 198 & `rc_2ec' == 198 & `rc_4ej' == 198 & `rc_3ecj' == 198 & `rc_4evj' == 198)

regress y x1 x2, vce(jackknife, cluster(cl)) cluster() cluster() cluster(cl3)
scalar reg_in_2emp_cl3_ok = ("`e(clustvar)'" == "cl" & e(N_reps) == 8)
matrix REG_IN_2EMP_VMB = e(V_modelbased)
regress y x1 x2, vce(jackknife) vce() vce(robust)
matrix REG_JK_EV_ROB_VMB = e(V_modelbased)
regress y x1 x2, vce(jackknife) vce() vce(cluster cl)
scalar reg_jk_ev_cl_ok = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & e(N_reps) == 8)

quietly regress y x1
capture regress y x1 x2 in 1/1, vce(jackknife)
local ok_2001 = (_rc == 2001 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife, cluster(cl2))
local ok_g2 = (_rc == 459 & "`e(cmd)'" == "regress" & "`e(vce)'" == "ols")
quietly probit yb_tmp x1
capture regress y x1 x2 [fw=fw], vce(jackknife) cluster(cl)
local ok_fwv = (_rc == 198 & "`e(cmd)'" == "regress" & "`e(vce)'" == "cluster" & "`e(clustvar)'" == "cl")
scalar reg_r6_estate_ok = (`ok_2001' == 1 & `ok_g2' == 1 & `ok_fwv' == 1)

* Carbon R7 P2-1/P2-2/P2-3: vce(cluster) range/operator rcs, PreRep if e(sample)/!e(sample)/[aw], multi-vce layer peeling
capture regress y x1 x2, vce(cluster cl_a-123)
local r7_1 = _rc
capture regress y x1 x2, vce(cluster cl*-cl_b)
local r7_2 = _rc
capture regress y x1 x2, vce(cluster cl_a-cl?)
local r7_3 = _rc
capture regress y x1 x2, vce(cluster cl~-cl_b)
local r7_4 = _rc
capture regress y x1 x2, vce(cluster i.cl)
local r7_5 = _rc
capture regress y x1 x2, vce(cluster L.cl)
local r7_6 = _rc
capture regress y x1 x2, vce(cluster cl.)
local r7_7 = _rc
capture regress y x1 x2, vce(cluster cl#cl_a)
local r7_8 = _rc
capture regress y x1 x2, vce(cluster i.nosuch)
local r7_9 = _rc
capture regress y x1 x2, vce(cluster .cl)
local r7_10 = _rc
capture regress y x1 x2, vce(cluster .#cl)
local r7_11 = _rc
capture regress y x1 x2, vce(cluster i.cl_a-cl_b)
local r7_12 = _rc
capture regress y x1 x2, vce(cluster cl_a-i.cl_b)
local r7_13 = _rc
scalar reg_r7_vcl_ok = (`r7_1' == 198 & `r7_2' == 198 & `r7_3' == 198 & `r7_4' == 111 & `r7_5' == 101 & `r7_6' == 101 & `r7_7' == 101 & `r7_8' == 101 & `r7_9' == 101 & `r7_10' == 198 & `r7_11' == 198 & `r7_12' == 101 & `r7_13' == 198)

quietly regress y x1 in 1/24
capture regress y x1 x2 if e(sample), vce(jackknife, cluster(cl2))
local p7_es = (_rc == 459 & "`e(cmd)'" == "regress" & "`e(vce)'" == "ols" & e(N) == 24)
quietly regress y x1 in 1/24
capture regress y x1 x2 if !e(sample), vce(jackknife, cluster(cl2))
local p7_nes_rc = _rc
local p7_nes_n = e(N)
quietly summarize x1 if e(sample)
local p7_nes = (`p7_nes_rc' == 459 & `p7_nes_n' == 24 & r(N) == 24)
quietly probit yb_tmp x1
capture regress y x1 x2 [aw=w], vce(jackknife)
local p7_aw1 = (_rc == 101 & "`e(cmd)'" == "regress" & "`e(wtype)'" == "aweight" & "`e(vce)'" == "ols" & e(N) == 48)
quietly probit yb_tmp x1
capture regress y x1 x2 [aw=w], vce(jackknife) cluster(cl)
local p7_aw2 = (_rc == 101 & "`e(cmd)'" == "regress" & "`e(wtype)'" == "aweight" & "`e(vce)'" == "cluster" & "`e(clustvar)'" == "cl")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife) vce() vce() vce() vce()
local p7_4e = (_rc == 198 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife) vce() vce(bogus)
local p7_bog = (_rc == 198 & "`e(cmd)'" == "")
scalar reg_r7_prerep_ok = (`p7_es' == 1 & `p7_nes' == 1 & `p7_aw1' == 1 & `p7_aw2' == 1 & `p7_4e' == 1 & `p7_bog' == 1)

regress y x1 x2, vce(jackknife) vce() vce(hc2)
matrix REG_JK_EV_HC2_VMB = e(V_modelbased)
local v7_hc2 = ("`e(vce)'" == "jackknife")
regress y x1 x2, vce(jackknife) vce() vce() vce(hc3)
local v7_hc3 = ("`e(vce)'" == "jackknife")
regress y x1 x2, vce(jackknife) vce() vce() vce(cluster misscl)
matrix REG_JK_2EV_CLM_VMB = e(V_modelbased)
local v7_2eclm = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "misscl" & e(N) == 45 & e(N_reps) == 8)
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife) vce() vce(robust) vce(ols)
local v7_ro = (_rc == 198 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife) vce() vce(robust) vce()
local v7_re = (_rc == 198 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife) vce() vce() vce() vce(robust)
local v7_3er = (_rc == 198 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2 [pw=w], vce(jackknife) vce() vce(ols) hc2
local v7_pwoh = (_rc == 198 & "`e(cmd)'" == "")
regress y x1 x2, vce(jackknife) vce(jackknife) vce(robust)
local v7_dupr = ("`e(vce)'" == "jackknife")

* Carbon R8 P2-1/P2-2/P2-3: left-to-right vce(cluster) lexer, deferred base errors, PreRep e(vce) overrides, [pw]+robust+hc3, vce(cluster)+cluster(), nested vce(jackknife)
capture regress y x1 x2, vce(cluster nosuch-123)
local r8_1 = _rc
capture regress y x1 x2, vce(cluster _all-cl_b)
local r8_2 = _rc
capture regress y x1 x2, vce(cluster cl_a-_all)
local r8_3 = _rc
capture regress y x1 x2, vce(cluster nosuch#cl_a)
local r8_4 = _rc
capture regress y x1 x2, vce(cluster cl_a-123#cl)
local r8_5 = _rc
capture regress y x1 x2, vce(cluster i.cl~#cl_a)
local r8_6 = _rc
capture regress y x1 x2, vce(cluster @.cl)
local r8_7 = _rc
capture regress y x1 x2, vce(cluster nosuch@b.cl)
local r8_8 = _rc
capture regress y x1 x2, vce(cluster cl_b-cl_a@b)
local r8_9 = _rc
* Carbon R9 P2-2: parenthesized factor/TS ops, wildcard-LHS ranges, digit-wildcard, trailing commas
capture regress y x1 x2, vce(cluster ib(1).cl_a)
local r9_1 = _rc
capture regress y x1 x2, vce(cluster L(1/2).cl_a)
local r9_2 = _rc
capture regress y x1 x2, vce(cluster nosuch(1))
local r9_3 = _rc
capture regress y x1 x2, vce(cluster (1))
local r9_4 = _rc
capture regress y x1 x2, vce(cluster cl_a-cl_b(1))
local r9_5 = _rc
capture regress y x1 x2, vce(cluster cl_b-cl_a(1))
local r9_6 = _rc
capture regress y x1 x2, vce(cluster nosuch*-cl_b)
local r9_7 = _rc
capture regress y x1 x2, vce(cluster 123*-cl_b)
local r9_8 = _rc
capture regress y x1 x2, vce(cluster 123*)
local r9_9 = _rc
capture regress y x1 x2, vce(,)
local r9_10 = _rc
capture regress y x1 x2, vce(cluster,)
local r9_11 = _rc
capture regress y x1 x2, vce(cluster cl_a,)
local r9_12 = _rc
capture regress y x1 x2, vce(hc2,)
local r9_13 = _rc
capture regress y x1 x2, vce(ols,)
local r9_14 = _rc
capture regress y x1 x2, vce(jk, mse,)
local r9_15 = _rc
scalar reg_r7_vcl_ok = (reg_r7_vcl_ok == 1 & `r8_1' == 111 & `r8_2' == 198 & `r8_3' == 111 & `r8_4' == 111 & `r8_5' == 198 & `r8_6' == 101 & `r8_7' == 198 & `r8_8' == 111 & `r8_9' == 111 & `r9_1' == 101 & `r9_2' == 101 & `r9_3' == 101 & `r9_4' == 198 & `r9_5' == 198 & `r9_6' == 111 & `r9_7' == 111 & `r9_8' == 111 & `r9_9' == 111 & `r9_10' == 199 & `r9_11' == 102 & `r9_12' == 0 & `r9_13' == 0 & `r9_14' == 198 & `r9_15' == 0)

quietly probit yb_tmp x1
capture regress y x1 x2 if 0, vce(jackknife) vce() vce(bogus)
local m8_if0 = (_rc == 2000 & "`e(cmd)'" == "probit")
capture regress y x1 x2 [aw=w], vce(jackknife) hc2 hc3
local m8_hc23 = (_rc == 101 & "`e(cmd)'" == "regress" & "`e(vce)'" == "hc2 hc3")
capture regress y x1 x2 [aw=w], vce(jackknife) vce() vce(hc2) hc3
local m8_vhc23 = (_rc == 101 & "`e(cmd)'" == "regress" & "`e(vce)'" == "hc3")
capture regress y x1 x2 [aw=w], vce(jackknife) cluster() cluster() cluster(cl)
local m8_2ecl = (_rc == 101 & "`e(cmd)'" == "regress" & "`e(vce)'" == "ols" & "`e(clustvar)'" == "cl")
regress y x1 x2 [pw=w], vce(jackknife) vce() vce(robust) hc3
local m8_pwrh3 = ("`e(vce)'" == "jackknife")
regress y x1 x2, vce(jackknife) vce() vce() vce(cluster cl) cluster(cl)
local m8_clm = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & e(N_reps) == 8)
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jackknife) vce() vce(cluster cl_a) cluster(cl_b)
local m8_cld = (_rc == 100 & "`e(cmd)'" == "probit")
regress y x1 x2, vce(jackknife) vce() vce(jackknife)
local m8_ijk = ("`e(vce)'" == "jackknife" & reldif(el(e(V),1,1), el(e(V_modelbased),1,1)) < 1e-10 & reldif(el(e(V),2,2), el(e(V_modelbased),2,2)) < 1e-10)
regress y x1 x2, vce(jackknife) vce(jackknife) vce(jackknife)
local m8_3jk = ("`e(vce)'" == "jackknife" & reldif(el(e(V),1,1), el(e(V_modelbased),1,1)) < 1e-10)
* Carbon R9 P2-3/P2-4: leading empty vce() deferral, base-forwarded vce(cluster) ordering, nested jk + e(N_clust) + 2-stage cluster reconciliation
quietly probit yb_tmp x1
capture regress y nosuch, vce() vce(ols) robust
local m9_le1 = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y nosuch, vce() vce()
local m9_le2 = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y x1 x2 if 0, vce(jk) vce() vce() vce(cluster nosuch)
local m9_bcl1 = (_rc == 2000 & "`e(cmd)'" == "probit")
capture regress y x1 x2, vce(jk, cluster(nosuch1)) vce() vce() vce(cluster nosuch2)
local m9_bcl2 = (_rc == 111 & "`e(cmd)'" == "probit")
gen double r9_allm = .
capture regress y x1 x2, vce(jk) vce() vce() vce(cluster r9_allm)
local m9_bcl3 = (_rc == 2000 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jk) vce() vce(jk) vce() vce(robust)
local m9_njk1 = (_rc == 198 & "`e(cmd)'" == "")
regress y x1 x2, vce(jk) vce() vce(jk, cluster(cl))
local m9_njk2 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "" & e(N_clust) == 8 & e(N_reps) == 48)
regress y x1 x2, vce(jk) vce() vce(jk) cluster(cl)
local m9_njk3 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "" & e(N_clust) == 8 & e(N_reps) == 48)
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jk) vce() vce(jk, cluster(cl_b)) cluster(cl_a)
local m9_njk4 = (_rc == 198 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jk) vce() vce(jk) cluster(r9_allm)
local m9_njk5 = (_rc == 2000 & "`e(cmd)'" == "probit")
capture regress y x1 x2, vce(jk) vce() vce(cluster cl_a cl_b) cluster(cl_a cl_b)
local m9_2s1 = (_rc == 103 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jk) vce() vce(cluster cl_a) vce(cluster cl_b) cluster(cl_a)
local m9_2s2 = (_rc == 100 & "`e(cmd)'" == "")
regress y x1 x2, vce(jk) vce() vce(cluster cl) vce(cluster cl) cluster(cl)
local m9_2s3 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & e(N_clust) == 8 & e(N_reps) == 8)
quietly probit yb_tmp x1
capture regress y x1 x2, vce(jk, cluster(cl_b)) vce() vce(cluster cl_a) vce(cluster cl_b) cluster(cl_a)
local m9_2s4 = (_rc == 198 & "`e(cmd)'" == "probit")
* Carbon R10 P2-2/P2-3: if/in/weight validation before deferred vce(), hc2 leaf forwarding, 3+ level nested jk, 2-stage if 0 & jk.cluster ordering
gen str2 r10_s = "a"
quietly probit yb_tmp x1
capture regress y x1 if nosuch_if == 1, vce() vce()
local m10_if = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y x1 [fw=nosuch_w], vce() vce()
local m10_fw = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y x1 [aw=r10_s], vce() vce()
local m10_aw = (_rc == 109 & "`e(cmd)'" == "probit")
capture regress y x1 x2, vce(jk) vce() vce() vce(jk) vce() vce() vce(hc2) hc2
local m10_hc2c = (_rc == 198 & "`e(cmd)'" == "")
capture regress y x1 x2, vce(jk) vce() vce() vce(jk, cluster(cl2)) hc2
local m10_hc2p = (_rc == 459 & "`e(vce)'" == "hc2" & "`e(vcetype)'" == "Robust HC2")
gen int r10_cl = 1 + mod(_n - 1, 4)
regress y x1 x2 in 1/16, vce(jk) vce(jk) vce(jk) vce(jk) vce(jk) cluster(r10_cl)
local m10_jk5 = ("`e(vce)'" == "jackknife" & e(N_clust) == 4 & e(N_reps) == 16)
regress y x1 x2 in 1/16, vce(jk) vce() vce() vce(jk) vce() vce() vce(jk, cluster(r10_cl))
local m10_jk3 = ("`e(vce)'" == "jackknife" & e(N_clust) == 4 & e(N_reps) == 16)
quietly probit yb_tmp x1
capture regress y x1 x2 if 0, vce(jk) vce() vce(cluster nosuch_vce) cluster(cl)
local m10_2s0 = (_rc == 2000 & "`e(cmd)'" == "probit")
capture regress y x1 x2, vce(jk, cluster(nosuch_jk)) vce() vce(cluster nosuch_vce) cluster(cl)
local m10_2sn = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y x1 x2, vce(jk) vce() vce(cluster cl_a) vce(jk) cluster(cl_b)
local m10_2sv = (_rc == 100 & "`e(cmd)'" == "probit")
* Carbon R11 P2-2/P2-3: syntax order before [pw]+vce(ols), string factors, nested jk feasibility, stage-1 vce(cluster) tail & cluster() forwarding, inner jk cluster before leaf deferred err
capture regress y x1 [pw=nosuch_w], vce(ols)
local m11_pwn = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y x1 [pw=r10_s], vce(ols)
local m11_pws = (_rc == 109 & "`e(cmd)'" == "probit")
capture regress y x1 if nosuch_if [pw=w], vce(ols)
local m11_ifpw = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress y i.r10_s
local m11_is = (_rc == 109 & "`e(cmd)'" == "probit")
capture regress i.r10_s x1
local m11_isd = (_rc == 109 & "`e(cmd)'" == "probit")
gen int r11_cl3 = 1 + mod(_n - 1, 3)
capture regress y x1 x2 in 1/16, vce(jk, cluster(r11_cl3)) vce() vce() vce(jk, cluster(r11_cl3))
local m11_cl3 = (_rc == 2000 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 in 1/3, vce(jk) vce() vce() vce(jk)
local m11_in3 = (_rc == 2000 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y x1 in 1/4, vce(jk) vce(jk) vce(jk) vce(jk) vce(jk)
local m11_in4 = (_rc == 2000 & "`e(cmd)'" == "")
regress y x1 in 1/16, vce(jk) vce() vce(cluster r10_cl) vce(jk) vce() vce() vce(jk)
local m11_tail = (e(N_clust) == 4 & e(N_reps) == 4)
regress y x1 x2 in 1/16, vce(jk) vce() vce(cluster r10_cl) vce(jk) cluster(r10_cl)
local m11_fwd = (e(N_clust) == 4 & e(N_reps) == 4 & reldif(el(e(V), 1, 1), el(e(V_modelbased), 1, 1)) < 1e-10)
capture regress y x1 x2 in 1/16, vce(jk) vce() vce() vce(jk, cluster(nosuch_ijk)) vce() vce() vce(bogus)
local m11_hoist = (_rc == 111 & "`e(cmd)'" == "")
* Carbon R12 P2-2/P2-3: n_reps==1 r(2000), non-categorical strings r(2000), o.y accepted on direct regress, syntax/depvar order
quietly probit yb_tmp x1
capture regress y r10_s
local m12_ys = (_rc == 2000 & "`e(cmd)'" == "")
quietly probit yb_tmp x1
capture regress y r10_s, vce(jackknife)
local m12_ysj = (_rc == 2000 & "`e(cmd)'" == "probit")
regress o.y x1
local m12_oy = ("`e(cmd)'" == "regress" & "`e(depvar)'" == "y")
quietly probit yb_tmp x1
capture regress o.y x1, vce(jackknife)
local m12_oyj = (_rc == 101 & "`e(cmd)'" == "probit")
capture regress i.nosuch_y x1
local m12_iny = (_rc == 111 & "`e(cmd)'" == "probit")
capture regress i.yb_tmp i.r10_s
local m12_iis = (_rc == 109 & "`e(cmd)'" == "probit")
capture regress nosuch_y x1, beta vce(cluster cl)
local m12_nbc = (_rc == 111 & "`e(cmd)'" == "probit")
preserve
clear
input int cl double z1 double z2 double y double pw
1 0 0 1.2 1.5
2 1 0 2.5 2.0
2 0 0 1.0 1.0
3 0 1 3.1 1.25
3 0 0 0.9 1.75
end
quietly regress y z1
capture regress y z1 z2, vce(jk, cluster(cl))
local m12_nr1 = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress y z1
capture regress y z1 z2 [pw=pw], vce(jk, cluster(cl) mse)
local m12_nr1m = (_rc == 2000 & "`e(cmd)'" == "")
regress y z1 z2 [pw=pw], vce(jk, cluster(cl))
local m12_nr1pw = (e(N_reps) == 1 & e(df_r) == 0 & el(e(V), 1, 1) == 0)
* Carbon R13 P2-2: [fw] n_reps==1 (fw>=2) -> r(2000) clearing e() (unclustered, clustered, mse, nested)
clear
input double x1 double x2 double x3 double y int fw1 int cl
1 0 0 3 1 1
0 1 0 0 1 2
0 0 1 4 1 3
0 0 0 1 5 4
end
quietly regress y x1
capture regress y x1 x2 x3 [fw=fw1], vce(jackknife)
local m13_fw1 = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress y x1
capture regress y x1 x2 x3 [fw=fw1], vce(jackknife, mse)
local m13_fw1m = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress y x1
capture regress y x1 x2 x3 [fw=fw1], vce(jackknife, cluster(cl))
local m13_fw1c = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress y x1
capture regress y x1 x2 x3 [fw=fw1], vce(jackknife) vce() vce(jackknife)
local m13_fw1n = (_rc == 2000 & "`e(cmd)'" == "")
restore
* Carbon R13 P2-3: non-jackknife regress o.y (direct & plan-cached, OLS/robust/noconstant/tsscons/o.(y))
forvalues _r13it = 1/2 {
    regress o.y x1 x2
}
local m13_oy_ols = (reldif(e(rss), e(mss) + e(rss)) < 1e-12 & e(mss) == 0 & e(r2) == 0 & e(F) == 0 & "`e(depvar)'" == "y")
regress y x1 x2
local m13_tss = e(mss) + e(rss)
local m13_rss_plain = e(rss)
regress o.y x1 x2
local m13_oy_tss = (reldif(e(rss), `m13_tss') < 1e-10)
regress o.y x1 x2, vce(robust)
local m13_oy_rob = (reldif(e(rss), `m13_tss') < 1e-10 & e(F) > 0 & el(e(V), 1, 1) > 0)
regress y x1 x2, noconstant
local m13_mss_nc = e(mss)
local m13_rss_nc = e(rss)
regress o.y x1 x2, noconstant
local m13_oy_nc = (reldif(e(rss), `m13_mss_nc') < 1e-10)
regress o.y x1 x2, noconstant tsscons vce(robust)
local m13_oy_tssc = (reldif(e(rss), `m13_rss_nc') < 1e-10 & el(e(V), 1, 1) > 0)
regress o.(y) x1 x2
local m13_oy_par = (reldif(e(rss), `m13_rss_plain') < 1e-10)
* Carbon R13 P2-4: full-varlist wildcards, operated string depvar under jk, LTR validation, cluster precedence
regress x*
local m13_xstar = ("`e(depvar)'" == "x1")
regress o.x*
local m13_oxstar = ("`e(depvar)'" == "x1" & e(r2) == 0)
capture regress c.r10_s x1, vce(jackknife)
local m13_csj = (_rc == 109)
capture regress o.r10_s x1, vce(jackknife)
local m13_osj = (_rc == 109)
capture regress c.r10_s#c.x1 x1, vce(jackknife)
local m13_cshj = (_rc == 198)
capture regress i.r10_s nosuch_x
local m13_isnx = (_rc == 109)
capture regress nosuch_x i.r10_s
local m13_nxis = (_rc == 111)
capture regress nosuch_y x1, cluster(cl cl2)
local m13_clord1 = (_rc == 111)
capture regress y i.r10_s, vce(cluster cl cl2)
local m13_clord2 = (_rc == 109)
capture regress y i.r10_s, vce(cluster nosuch cl2)
local m13_clord3 = (_rc == 111)
* Carbon R14 P2-1/P2-2/P2-3: o.y rank-0 noconstant, multi-term/TS-numlist/operated-_all varlists, base vce(cluster) token checks, if-before-in
preserve
clear
set obs 20
gen int t = _n
tsset t
gen double z1 = 1.5 + 0.8*mod(_n, 5) - 0.3*sin(_n)
gen double z2 = mod(_n, 5) - 2
gen double z3 = cos(_n * 0.7)
gen double zero_x = 0
gen int cl1 = mod(_n, 4)
gen int cl2 = mod(_n, 5)
regress z1, noconstant
local m14_z1ss = e(rss)
forvalues _r14it = 1/2 {
    regress o.z1, noconstant
}
local m14_oy0 = (reldif(e(rss), `m14_z1ss') < 1e-10 & e(mss) == 0 & e(r2) == 0 & !missing(e(ll)))
regress o.z1 o.z2, noconstant vce(robust)
local m14_oy0r = (reldif(e(rss), `m14_z1ss') < 1e-10 & e(r2) == 0 & e(rank) == 0)
regress o.z1 zero_x, noconstant
local m14_oy0z = (reldif(e(rss), `m14_z1ss') < 1e-10 & e(r2) == 0 & e(rank) == 0)
regress c.(z1 z2) z3
local m14_cgrp = ("`e(depvar)'" == "z1" & e(rank) == 3)
regress o.(z1 z2) z3
local m14_ogrp = ("`e(depvar)'" == "z1" & e(r2) > 0.9 & e(rank) == 3)
regress L.(z1 z2) z3
local m14_Lgrp = ("`e(depvar)'" == "L.z1" & e(rank) == 3)
regress L(0/2).z1
local m14_L02 = ("`e(depvar)'" == "z1" & e(rank) == 3)
regress o.L(1/2).z1
local m14_oL12 = ("`e(depvar)'" == "L.z1" & e(r2) == 0)
regress o.L(1).z1 z2
local m14_oL1 = ("`e(depvar)'" == "L.z1" & e(r2) == 0)
regress L(1).o.z1 z2
local m14_L1o = ("`e(depvar)'" == "L.z1" & e(r2) == 0)
regress o.L(0).z1 z2
local m14_oL0 = ("`e(depvar)'" == "z1" & e(r2) == 0)
regress o._all
local m14_oall = ("`e(depvar)'" == "t" & e(r2) == 0)
regress c._all
local m14_call = ("`e(depvar)'" == "t" & e(r2) > 0 & e(rank) >= 4)
regress L._all
local m14_Lall = ("`e(depvar)'" == "L.t" & e(r2) > 0 & e(rank) >= 4)
capture regress c.(z1 z2) z3, vce(jackknife)
local m14_jk132 = (_rc == 132)
capture regress c.z1 z2, vce(jackknife)
local m14_jkc = (_rc == 198)
capture regress o.L(1).z1 z2, vce(jackknife)
local m14_jkoL1 = (_rc == 101)
quietly regress z1 z2
capture regress z1 z2, vce(jackknife) vce() vce() vce(cluster cl1 i.cl2)
local m14_bcl101 = (_rc == 101 & "`e(cmd)'" == "")
quietly regress z1 z2
capture regress z1 z2, vce(jackknife) vce() vce() vce(cluster cl1 nosuch)
local m14_bcl111 = (_rc == 111 & "`e(cmd)'" == "")
capture regress z1 z2 if nosuch_if == 1 in 999
local m14_ifin = (_rc == 111)
* Carbon R15 P2-1/P2-2/P2-3: o.depvar rss_yhat<tss & weighted orth noconstant, fvexpand group prefixes & inner o., jk leading tokens
gen double r15_u = sin(_n * 1.3)
gen double r15_x = cos(_n * 0.7)
gen double r15_w = 1.0 + mod(_n, 4) * 0.5
gen byte r15_g1 = mod(_n, 3) + 1
gen byte r15_g2 = mod(_n, 2) + 1
gen double r15_one = 1
gen double r15_uniq = sin(_n * 0.4)
gen double r15_xr = sin(_n * 2.3) + 0.4 * cos(_n * 1.1)
gen double r15_wyx = r15_w * z1 * r15_xr
gen double r15_wyy = r15_w * z1 * z1
qui sum r15_wyx, meanonly
local r15_num = r(sum)
qui sum r15_wyy, meanonly
local r15_den = r(sum)
gen double r15_xow = r15_xr - (`r15_num' / `r15_den') * z1
drop r15_wyx r15_wyy r15_xr
regress r15_u r15_x
local m15_utss = e(mss) + e(rss)
forvalues _r15it = 1/2 {
    regress o.r15_u r15_x
}
local m15_ou = (e(rss) < `m15_utss' & e(r2) > 0.99 & e(F) > 1000 & reldif(e(rss) + e(mss), `m15_utss') < 1e-10)
regress o.r15_u r15_x [aw=r15_w]
local m15_ouaw = (e(r2) > 0.99 & e(F) > 1000)
regress o.r15_u ibn.r15_g1, hascons
local m15_ouhc = (e(r2) > 0.8 & e(rank) == 3)
regress o.r15_u r15_x, vce(robust)
local m15_ourob = (e(r2) > 0.99 & el(e(V), 1, 1) > 0)
regress o.r15_u
local m15_ou1 = (e(r2) == 0 & e(F) == 0)
regress o.r15_u r15_one, hascons
local m15_ou1h = (e(r2) == 0 & e(F) == 0)
regress o.z1 r15_xow [aw=r15_w], noconstant
local m15_orth_aw = (e(rmse) == 0 & missing(e(ll)) & missing(e(F)) & e(rank) == 0)
regress o.z1 r15_xow [pw=r15_w], noconstant
local m15_orth_pw = (e(rmse) == 0 & missing(e(ll)) & missing(e(F)) & e(rank) == 0)
regress r15_u o.(r15_x), vce(jackknife)
local m15_jkrhs1 = (e(rank) == 2 & _b[r15_x] != 0)
regress r15_u o.(r15_x z2), vce(jackknife)
local m15_jkrhs2 = (e(rank) == 3 & _b[r15_x] != 0 & _b[z2] != 0)
regress r15_u c.(o.r15_x z2), vce(jackknife)
local m15_jkrhs3 = (e(rank) == 3 & _b[r15_x] != 0 & _b[z2] != 0)
regress o.L(1/2).(z1 z2) r15_u
local m15_oL12g = ("`e(depvar)'" == "L.z1" & e(rank) == 5)
regress oL2.(z1 z2) r15_u
local m15_oL2g = ("`e(depvar)'" == "L2.z1" & e(rank) == 3)
regress L2o.(z1 z2) r15_u
local m15_L2og = ("`e(depvar)'" == "L2.z1" & e(rank) == 3)
regress coL2.(z1 z2) r15_u
local m15_coL2g = ("`e(depvar)'" == "L2.z1" & e(rank) == 3)
capture regress z1 o.i.(r15_g1 r15_g2)
local m15_oig = (_rc == 198)
capture regress z1 o.ib2.(r15_g1 r15_g2)
local m15_oib2g = (_rc == 198)
regress z1 o.1.(r15_g1 r15_g2)
local m15_o1g = (e(rank) == 1 & _b[1o.r15_g1] == 0 & _b[1o.r15_g2] == 0)
regress z1 1.o.(r15_g1 r15_g2)
local m15_1og = (e(rank) == 1 & _b[1o.r15_g1] == 0 & _b[1o.r15_g2] == 0)
regress c.(o.z1 z2) r15_u
local m15_coz = ("`e(depvar)'" == "z1" & e(r2) > 0.5 & e(rank) == 3)
regress L.(o.z1 z2) r15_u
local m15_Loz = ("`e(depvar)'" == "L.z1" & e(r2) > 0.5 & e(rank) == 3)
regress z1 L.(c.o.r15_x co.r15_u)
local m15_Lco = (e(rank) == 3 & _b[L.r15_x] != 0 & _b[L.r15_u] != 0)
regress z1 c.(1o.r15_g1)
local m15_c1o = (e(rank) == 1 & _b[1o.r15_g1] == 0)
capture regress c.(nosuch z2) z3, vce(jackknife)
local m15_jknos = (_rc == 111)
capture regress c.(r15_u nosuch) z3, vce(jackknife)
local m15_jk132 = (_rc == 132)
capture regress L._all, vce(jackknife)
local m15_jkLall = (_rc == 111)
capture regress c._all, vce(jackknife)
local m15_jkcall = (_rc == 111)
capture regress o._all, vce(jackknife)
local m15_jkoall = (_rc == 111)
capture regress c.(_all), vce(jackknife)
local m15_jkcpall = (_rc == 111)
capture regress L.z*, vce(jackknife)
local m15_jkLz = (_rc == 111)
capture regress L.r15_uniq*, vce(jackknife)
local m15_jkLu = (_rc == 198)
capture regress o.r15_uniq*, vce(jackknife)
local m15_jkou = (_rc == 101)
capture regress L.z1-z3, vce(jackknife)
local m15_jkLrng = (_rc == 198)
capture regress c.(z1-z3), vce(jackknife)
local m15_jkcrng = (_rc == 198)
capture regress z3-z1, vce(jackknife)
local m15_jkrev = (_rc == 111)
gen str2 r15_s1 = "ab"
capture regress i.(r15_s1 z2) z3, vce(jackknife)
local m15_jkis = (_rc == 109)
restore
drop r9_allm r10_s r10_cl r11_cl3
local m15_all = (`m15_ou' == 1 & `m15_ouaw' == 1 & `m15_ouhc' == 1 & `m15_ourob' == 1 & `m15_ou1' == 1 & `m15_ou1h' == 1 & `m15_orth_aw' == 1 & `m15_orth_pw' == 1 & `m15_jkrhs1' == 1 & `m15_jkrhs2' == 1 & `m15_jkrhs3' == 1 & `m15_oL12g' == 1 & `m15_oL2g' == 1 & `m15_L2og' == 1 & `m15_coL2g' == 1 & `m15_oig' == 1 & `m15_oib2g' == 1 & `m15_o1g' == 1 & `m15_1og' == 1 & `m15_coz' == 1 & `m15_Loz' == 1 & `m15_Lco' == 1 & `m15_c1o' == 1 & `m15_jknos' == 1 & `m15_jk132' == 1 & `m15_jkLall' == 1 & `m15_jkcall' == 1 & `m15_jkoall' == 1 & `m15_jkcpall' == 1 & `m15_jkLz' == 1 & `m15_jkLu' == 1 & `m15_jkou' == 1 & `m15_jkLrng' == 1 & `m15_jkcrng' == 1 & `m15_jkrev' == 1 & `m15_jkis' == 1)
local m14_all = (`m14_oy0' == 1 & `m14_oy0r' == 1 & `m14_oy0z' == 1 & `m14_cgrp' == 1 & `m14_ogrp' == 1 & `m14_Lgrp' == 1 & `m14_L02' == 1 & `m14_oL12' == 1 & `m14_oL1' == 1 & `m14_L1o' == 1 & `m14_oL0' == 1 & `m14_oall' == 1 & `m14_call' == 1 & `m14_Lall' == 1 & `m14_jk132' == 1 & `m14_jkc' == 1 & `m14_jkoL1' == 1 & `m14_bcl101' == 1 & `m14_bcl111' == 1 & `m14_ifin' == 1 & `m15_all' == 1)
local m13_all = (`m13_fw1' == 1 & `m13_fw1m' == 1 & `m13_fw1c' == 1 & `m13_fw1n' == 1 & `m13_oy_ols' == 1 & `m13_oy_tss' == 1 & `m13_oy_rob' == 1 & `m13_oy_nc' == 1 & `m13_oy_tssc' == 1 & `m13_oy_par' == 1 & `m13_xstar' == 1 & `m13_oxstar' == 1 & `m13_csj' == 1 & `m13_osj' == 1 & `m13_cshj' == 1 & `m13_isnx' == 1 & `m13_nxis' == 1 & `m13_clord1' == 1 & `m13_clord2' == 1 & `m13_clord3' == 1 & `m14_all' == 1)
local m12_all = (`m12_ys' == 1 & `m12_ysj' == 1 & `m12_oy' == 1 & `m12_oyj' == 1 & `m12_iny' == 1 & `m12_iis' == 1 & `m12_nbc' == 1 & `m12_nr1' == 1 & `m12_nr1m' == 1 & `m12_nr1pw' == 1 & `m13_all' == 1)
local m11_all = (`m11_pwn' == 1 & `m11_pws' == 1 & `m11_ifpw' == 1 & `m11_is' == 1 & `m11_isd' == 1 & `m11_cl3' == 1 & `m11_in3' == 1 & `m11_in4' == 1 & `m11_tail' == 1 & `m11_fwd' == 1 & `m11_hoist' == 1 & `m12_all' == 1)
scalar reg_r7_vce_ok = (`v7_hc2' == 1 & `v7_hc3' == 1 & `v7_2eclm' == 1 & `v7_ro' == 1 & `v7_re' == 1 & `v7_3er' == 1 & `v7_pwoh' == 1 & `v7_dupr' == 1 & `m8_if0' == 1 & `m8_hc23' == 1 & `m8_vhc23' == 1 & `m8_2ecl' == 1 & `m8_pwrh3' == 1 & `m8_clm' == 1 & `m8_cld' == 1 & `m8_ijk' == 1 & `m8_3jk' == 1 & `m9_le1' == 1 & `m9_le2' == 1 & `m9_bcl1' == 1 & `m9_bcl2' == 1 & `m9_bcl3' == 1 & `m9_njk1' == 1 & `m9_njk2' == 1 & `m9_njk3' == 1 & `m9_njk4' == 1 & `m9_njk5' == 1 & `m9_2s1' == 1 & `m9_2s2' == 1 & `m9_2s3' == 1 & `m9_2s4' == 1 & `m10_if' == 1 & `m10_fw' == 1 & `m10_aw' == 1 & `m10_hc2c' == 1 & `m10_hc2p' == 1 & `m10_jk5' == 1 & `m10_jk3' == 1 & `m10_2s0' == 1 & `m10_2sn' == 1 & `m10_2sv' == 1 & `m11_all' == 1)

* 6. Error codes
capture regress y x1 x2 [aw=w], vce(jackknife)
scalar rc_jk_aw = _rc
capture regress y x1 x2 [fw=fw], vce(jackknife, cluster(cl))
scalar rc_jk_fw_cl = _rc
capture regress y x1 x2, robust vce(jackknife)
scalar rc_jk_rob = _rc
capture regress y x1 x2, vce(j)
scalar rc_jk_j = _rc
capture regress y x1 x2, vce(jac)
scalar rc_jk_jac = _rc
capture regress y x1 x2, vce(jackknife, bogus)
scalar rc_jk_bogus = _rc
capture regress y x1 x2, vce(jackknife, idcluster(badid))
scalar rc_jk_id_nocl = _rc
capture regress y x1 x2, vce(jk, nodots dots(5))
scalar rc_jk_nodots_dots = _rc
capture regress y x1 x2, vce(jk, dots(5) noisily)
scalar rc_jk_dots_noi = _rc
capture regress y in 1/2, vce(jackknife)
scalar rc_jk_n2 = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m10_regress_iw_jk", script)
        .timeout_secs(90)
        .tolerances(1e-5, 1e-5)
        .require_scalars(scalars(&[
            "iw_rob_N",
            "iw_rob_sw",
            "iw_rob_r2",
            "iw_rob_r2a",
            "iw_rob_ll",
            "iw_rob_ll0",
            "iw_rob_F",
            "iw_rob_dfr",
            "iw_rob_wt_ok",
            "iw_cl_N",
            "iw_cl_Nc",
            "iw_cl_F",
            "iw_cl_dfr",
            "iw_hc2_F",
            "iw_hc2_se1",
            "iw_hc3_F",
            "iw_hc3_se1",
            "iw_shc2_se1",
            "iw_shc3_se1",
            "iw_nc_F",
            "iw_nc_se1",
            "jk_N",
            "jk_nr",
            "jk_nm",
            "jk_dfm",
            "jk_dfr",
            "jk_rk",
            "jk_F",
            "jk_p",
            "jk_meta_ok",
            "jk_test_F",
            "jk_test_p",
            "jk_lc_se",
            "jkm_F",
            "jkm_p",
            "jkm_meta_ok",
            "jk_abbr1_se1",
            "jk_abbr2_se1",
            "jkc_Nc",
            "jkc_nr",
            "jkc_dfr",
            "jkc_F",
            "jkc_p",
            "jkc_clv_ok",
            "jkcm_F",
            "jkcm_p",
            "jkc_str_se1",
            "rc_no_tmp_cid",
            "jkc_mv_Nc",
            "jkc_mv_dfr",
            "jkc_mv_se1",
            "jkc_outer1_se1",
            "jkc_outer2_se1",
            "rc_jkc_conflict",
            "rc_jk_beta_outer",
            "rc_jk_in_clmiss",
            "jk_out_clmiss_N",
            "jk_out_clmiss_se1",
            "jk_wild_Nc",
            "jk_wild_se1",
            "jk_baredots_ok",
            "rc_jk_bd_nodots",
            "rc_jk_bd_noi",
            "ocl_nr",
            "ocl_nm",
            "ocl_se1",
            "ocl_se2",
            "ocl_F",
            "ocl_nc_nr",
            "ocl_nc_se",
            "ocl_nc_F",
            "oobs_nr",
            "oobs_nm",
            "oobs_se1",
            "oobs_F",
            "hc3_dfm",
            "hc3_F",
            "hc3_p",
            "hc3_cn_ok",
            "hc3nc_dfm",
            "hc3nc_F",
            "hc3nc_cn_ok",
            "hc3x_dfm",
            "hc3x_F",
            "hc3x_p",
            "hc3x_cn_ok",
            "hc1_dfm",
            "hc1_F_miss",
            "hc1_cn_ok",
            "hc1_bcons",
            "g3_2s_rk",
            "g3_2s_dfm",
            "g3_2s_dfr",
            "g3_2s_F",
            "g3_2s_p",
            "g3_3s_rk",
            "g3_3s_dfm",
            "g3_3s_F_miss",
            "g3_3s_p_miss",
            "g3_1m_nr",
            "g3_1m_nm",
            "g3_1m_dfr",
            "g3_1m_F_miss",
            "rc_g2",
            "rc_g1",
            "jkpw_nr",
            "jkpw_dfr",
            "jkpw_F",
            "jkpw_p",
            "jkpwc_Nc",
            "jkpwc_F",
            "jkfw_N",
            "jkfw_nr",
            "jkfw_dfr",
            "jkfw_F",
            "jkfw_p",
            "jkiso_nr",
            "jkiso_nm",
            "jkiso_dfr",
            "jkiso_se1",
            "jkiso_se_iso",
            "jkbig_se1",
            "jkbig_F",
            "jkcons_dfm",
            "jkcons_dfr",
            "jkcons_rk",
            "jkcons_F_miss",
            "jkcons_p_miss",
            "jkcons_se0",
            "jknc_dfm",
            "jknc_F",
            "jknc_se1",
            "jkcol_rk",
            "jkcol_dfm",
            "jkcol_F",
            "jkhc2_ok",
            "jkbeta_F",
            "jk_abbr_cl_ok",
            "jk_abbr_cl_se1",
            "jk_wild_cl_ok",
            "jk_wild_cl_se1",
            "jk_wout_cl_ok",
            "rc_jk_w2_cl",
            "rc_jk_fw_outcl",
            "jkpw_cm_nr",
            "jkpw_cm_nm",
            "jkpw_cm_dfr",
            "jkpw_cm_F",
            "jkpw_cmm_F",
            "jkpw_um_nr",
            "jkpw_um_nm",
            "jkpw_um_dfr",
            "jkpw_um_F",
            "jkpw_umm_F",
            "jk_tilde_ok",
            "jk_tilde_se1",
            "rc_jk_tilde_amb",
            "rc_jk_tilde_0",
            "jk_empcl_ok",
            "jk_in_empcl_ok",
            "jk_rep1_se1",
            "jk_rep2_se1",
            "rc_jk_rep_diff",
            "reg_clw_ok",
            "reg_clt_ok",
            "rc_reg_vclw",
            "rc_reg_vcl0",
            "rc_reg_vclt",
            "rc_reg_cl2m",
            "rc_reg_rep_jkabbr",
            "rc_reg_rep_jknod",
            "reg_rep_2sp_se1",
            "rc_reg_cl_emp",
            "rc_reg_jk_cl_emp",
            "reg_jk_emp_cl_ok",
            "rc_reg_if0_2cl",
            "rc_reg_aw_if0",
            "rc_reg_allm_fw",
            "rc_reg_allm_nocl",
            "hcu_cn_ok",
            "xsb_cn_ok",
            "jkfwd_N",
            "jkfwd_Nc",
            "jkfwd_nr",
            "jkfwd_dfr",
            "jkfwdm_F",
            "jkfwd_out_dfr",
            "jkfwd_mis_nr",
            "jkfwd_mis_nm",
            "jkfwd_mis_dfr",
            "jkfwd_mis_se1",
            "rc_reg_vcl_amb",
            "rc_reg_vcl_rng",
            "rc_reg_vcl_all",
            "reg_cl_rng_ok",
            "rc_reg_cl_miss",
            "rc_reg_cl_all",
            "rc_reg_2evce",
            "rc_reg_evce_jk",
            "rc_reg_rob_evce",
            "reg_jk_evce_ok",
            "reg_jk_2emp_cl_ok",
            "reg_err_clear_ok",
            "reg_r6_vcl_ok",
            "reg_r6_opts_ok",
            "reg_in_2emp_cl3_ok",
            "reg_jk_ev_cl_ok",
            "reg_r6_estate_ok",
            "reg_r7_vcl_ok",
            "reg_r7_prerep_ok",
            "reg_r7_vce_ok",
            "rc_jk_aw",
            "rc_jk_fw_cl",
            "rc_jk_rob",
            "rc_jk_j",
            "rc_jk_jac",
            "rc_jk_bogus",
            "rc_jk_id_nocl",
            "rc_jk_nodots_dots",
            "rc_jk_dots_noi",
            "rc_jk_n2",
        ]))
        .require_matrices(matrices(&[
            "IW_ROB_V",
            "IW_ROB_VMB",
            "IW_CL_V",
            "JK_V",
            "JK_VMB",
            "JK_BJK",
            "JKM_V",
            "JKM_BJK",
            "JKC_V",
            "JKC_BJK",
            "JKC_OUTER_VMB",
            "JKCM_V",
            "JKPW_V",
            "JKPW_VMB",
            "JKPWC_V",
            "JKFW_V",
            "JKFW_VMB",
            "JKFW_BJK",
            "JKPW_CM_V",
            "JKPW_CM_BJK",
            "JKPW_CMM_V",
            "JKPW_CMM_BJK",
            "JKPW_UM_V",
            "JKPW_UM_BJK",
            "JKPW_UMM_V",
            "JKPW_UMM_BJK",
            "HC3_B",
            "HC3_V",
            "HC3_BJK",
            "HC3NC_B",
            "HC3NC_V",
            "HCU_B",
            "HCU_V",
            "JKFWD_V",
            "JKFWD_BJK",
            "JKFWD_VMB",
            "JKFWD_MSE_V",
            "JKFWD_OUT_VMB",
            "REG_IN_2EMP_VMB",
            "REG_JK_EV_ROB_VMB",
            "REG_JK_EV_HC2_VMB",
            "REG_JK_2EV_CLM_VMB",
        ]));
    run(&case);
}

#[test]
fn wave2f_m10_binary_jackknife_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set more off
set obs 48
gen int id = _n
gen double x1 = sin(_n * 0.71)
gen double x2 = cos(_n * 1.13)
gen double x3 = sin(_n * 1.97)
gen double x1dup = x1
gen byte yb = (0.35 + 1.15 * x1 - 0.85 * x2 + 0.55 * sin(_n * 1.91)) > 0
gen double w = 0.7 + mod(_n * 3, 7) * 0.35
gen int fw = 1 + mod(_n, 3)
gen int cl = ceil(_n / 6)
gen str4 clstr = "c" + string(cl)
gen int cl3 = cond(_n <= 16, 1, cond(_n <= 32, 2, 3))
gen int cl2 = (_n > 24) + 1
gen int grp = 1 + mod(_n, 3)
gen double offv = 0.2 * x2

* 1. probit / logit / logistic unweighted + mse + metadata + test/lincom
probit yb x1 x2, vce(jackknife)
scalar pr_N = e(N)
scalar pr_nr = e(N_reps)
scalar pr_nm = e(N_misreps)
scalar pr_dfm = e(df_m)
scalar pr_dfr = e(df_r)
scalar pr_rk = e(rank)
scalar pr_F = e(F)
scalar pr_p = e(p)
scalar pr_chi2_miss = missing(e(chi2))
scalar pr_meta_ok = ("`e(vce)'" == "jackknife" & "`e(vcetype)'" == "Jackknife" & "`e(prefix)'" == "jackknife" & "`e(chi2type)'" == "" & "`e(crittype)'" == "log likelihood")
matrix PR_V = e(V)
matrix PR_VMB = e(V_modelbased)
matrix PR_BJK = e(b_jk)
test x1 x2
scalar pr_test_F = r(F)
scalar pr_test_p = r(p)
lincom x1 - x2
scalar pr_lc_se = r(se)

probit yb x1 x2, vce(jk, mse nodots)
scalar prm_F = e(F)
scalar prm_p = e(p)
scalar prm_meta_ok = ("`e(vcetype)'" == "Jknife *" & "`e(mse)'" == "mse")
matrix PRM_V = e(V)
matrix PRM_BJK = e(b_jk)

logit yb x1 x2, vce(jackknife)
scalar lg_F = e(F)
scalar lg_p = e(p)
scalar lg_dfr = e(df_r)
matrix LG_V = e(V)
matrix LG_BJK = e(b_jk)

logistic yb x1 x2, vce(jackknife, mse)
scalar logis_cmd_ok = ("`e(cmd)'" == "logistic")
scalar logis_F = e(F)
scalar logis_p = e(p)
scalar logis_se1 = _se[x1]

* 2. Clustered jackknife (numeric, mse, string, G=3 rank rules, G=2 r(459))
probit yb x1 x2, vce(jackknife, cluster(cl))
scalar prc_Nc = e(N_clust)
scalar prc_nr = e(N_reps)
scalar prc_dfr = e(df_r)
scalar prc_F = e(F)
scalar prc_p = e(p)
matrix PRC_V = e(V)
matrix PRC_BJK = e(b_jk)

logit yb x1 x2, vce(jackknife, cluster(clstr) mse)
scalar lgc_Nc = e(N_clust)
scalar lgc_F = e(F)
scalar lgc_se1 = _se[x1]

probit yb x1 x2, vce(jackknife) cluster(cl)
scalar prc_outer1_se1 = _se[x1]
scalar prc_outer1_ct_ok = ("`e(crittype)'" == "log pseudolikelihood")
matrix PRC_OUTER_VMB = e(V_modelbased)
probit yb x1 x2, cluster(cl) vce(jackknife, mse)
scalar prc_outer2_se1 = _se[x1]
capture probit yb x1 x2, vce(jackknife, cluster(cl)) cluster(cl3)
scalar rc_prc_conflict = _rc
capture probit yb x1 x2, vce(jackknife) robust
scalar rc_pr_jk_rob = _rc

* Carbon R1 P1-5: inner vs outer missing cluster on probit
gen int cl_miss = cond(_n <= 3, ., cl)
capture probit yb x1 x2, vce(jackknife, cluster(cl_miss))
scalar rc_pr_in_clmiss = _rc
probit yb x1 x2, vce(jackknife) cluster(cl_miss)
scalar pr_out_clmiss_N = e(N)
scalar pr_out_clmiss_se1 = _se[x1]

probit yb x1 x2, vce(jackknife, cluster(cl3))
scalar pr_g3_2s_rk = e(rank)
scalar pr_g3_2s_dfm = e(df_m)
scalar pr_g3_2s_F = e(F)
scalar pr_g3_2s_p = e(p)

probit yb x1 x2 x3, vce(jackknife, cluster(cl3))
scalar pr_g3_3s_rk = e(rank)
scalar pr_g3_3s_dfm = e(df_m)
scalar pr_g3_3s_F_miss = missing(e(F))

capture probit yb x1 x2, vce(jackknife, cluster(cl2))
scalar rc_pr_g2 = _rc

* 3. Weights: [pw], [pw]+cluster, [fw], [iw], [iw]+cluster
probit yb x1 x2 [pw=w], vce(jackknife)
scalar prpw_nr = e(N_reps)
scalar prpw_dfr = e(df_r)
scalar prpw_F = e(F)
scalar prpw_p = e(p)
scalar prpw_ct_ok = ("`e(crittype)'" == "log pseudolikelihood")
matrix PRPW_V = e(V)
matrix PRPW_VMB = e(V_modelbased)

logit yb x1 x2 [pw=w], vce(jackknife, cluster(cl))
scalar lgpwc_Nc = e(N_clust)
scalar lgpwc_F = e(F)
scalar lgpwc_se1 = _se[x1]

probit yb x1 x2 [fw=fw], vce(jackknife)
scalar prfw_N = e(N)
scalar prfw_nr = e(N_reps)
scalar prfw_dfr = e(df_r)
scalar prfw_F = e(F)
matrix PRFW_V = e(V)
matrix PRFW_VMB = e(V_modelbased)

probit yb x1 x2 [iw=w], vce(jackknife)
scalar priw_N = e(N)
scalar priw_nr = e(N_reps)
scalar priw_dfr = e(df_r)
scalar priw_F = e(F)
scalar priw_ct_ok = ("`e(crittype)'" == "log likelihood")
matrix PRIW_V = e(V)
matrix PRIW_VMB = e(V_modelbased)
matrix PRIW_BJK = e(b_jk)

probit yb x1 x2 [iw=w], vce(jackknife, mse)
scalar priwm_F = e(F)
scalar priwm_se1 = _se[x1]
matrix PRIWM_BJK = e(b_jk)

probit yb x1 x2 [iw=w], vce(jackknife, cluster(cl))
scalar priwc_Nc = e(N_clust)
scalar priwc_F = e(F)
scalar priwc_se1 = _se[x1]
matrix PRIWC_BJK = e(b_jk)

* 4. Constant-only, noconstant, offset, factor variables, collinearity
probit yb, vce(jackknife)
scalar prcons_dfm = e(df_m)
scalar prcons_F_miss = missing(e(F))
scalar prcons_se0 = _se[_cons]

probit yb x1 x2, noconstant vce(jackknife)
scalar prnc_dfm = e(df_m)
scalar prnc_F = e(F)
scalar prnc_se1 = _se[x1]

probit yb x1, offset(offv) vce(jackknife)
scalar proff_F = e(F)
scalar proff_ll0_miss = missing(e(ll_0))
scalar proff_se1 = _se[x1]

logit yb i.grp x1 x1dup, vce(jackknife)
scalar lgfac_rk = e(rank)
scalar lgfac_dfm = e(df_m)
scalar lgfac_F = e(F)

* 5. Replicate separation without asis (N_misreps=2) vs with asis (N_misreps=0)
gen byte d_sep = (_n <= 2)
gen byte yb_sep = yb
replace yb_sep = 1 if _n == 1
replace yb_sep = 0 if _n == 2
probit yb_sep x1 d_sep, vce(jackknife)
scalar prsep_nr = e(N_reps)
scalar prsep_nm = e(N_misreps)
scalar prsep_dfr = e(df_r)
scalar prsep_se1 = _se[x1]
scalar prsep_sed = _se[d_sep]

probit yb_sep x1 d_sep, asis vce(jackknife)
scalar prasis_nr = e(N_reps)
scalar prasis_nm = e(N_misreps)
scalar prasis_dfr = e(df_r)
scalar prasis_se1 = _se[x1]

* Carbon R1 P1-4: [iw] with N_misreps > 0 (unclustered !mse & mse)
probit yb_sep x1 d_sep [iw=w], vce(jackknife)
scalar priwsep_nr = e(N_reps)
scalar priwsep_nm = e(N_misreps)
scalar priwsep_se1 = _se[x1]
matrix PRIWSEP_BJK = e(b_jk)
probit yb_sep x1 d_sep [iw=w], vce(jackknife, mse)
scalar priwsepm_se1 = _se[x1]
matrix PRIWSEPM_BJK = e(b_jk)

* Carbon R1 P1-2: factor base-level & interaction base-level separation in replicates
gen int gbase = cond(_n <= 18, 1 + mod(_n - 1, 3), 2 + mod(_n, 2))
gen byte y_gbase = yb
replace y_gbase = 1 if gbase == 1
replace y_gbase = 0 if _n == 1
probit y_gbase i.gbase x1, vce(jackknife)
scalar prgb_nr = e(N_reps)
scalar prgb_nm = e(N_misreps)
scalar prgb_dfr = e(df_r)
scalar prgb_F = e(F)
matrix PRGB_V = e(V)
matrix PRGB_BJK = e(b_jk)

logit y_gbase i.gbase x1, vce(jackknife)
scalar lggb_nr = e(N_reps)
scalar lggb_nm = e(N_misreps)
scalar lggb_F = e(F)
matrix LGGB_V = e(V)

probit y_gbase i.gbase x1, vce(jackknife, cluster(cl))
scalar prgbc_nr = e(N_reps)
scalar prgbc_nm = e(N_misreps)
matrix PRGBC_V = e(V)

* Carbon R2 P1-1: collinearity-omitted, partial-base, continuous-by-base, and explicit o. separation
gen int g3r = 1 + mod(_n - 1, 3)
gen byte d1r = (g3r == 1)
gen byte d2r = (g3r == 2)
gen byte d3r = (g3r == 3)
gen byte y_ib3 = yb
replace y_ib3 = 1 if g3r == 3
replace y_ib3 = 0 if _n == 3
probit y_ib3 ibn.g3r x1, vce(jackknife)
scalar pribn_nr = e(N_reps)
scalar pribn_nm = e(N_misreps)
scalar pribn_F = e(F)
matrix PRIBN_V = e(V)

logit y_ib3 ibn.g3r x1, vce(jackknife)
scalar lgibn_nr = e(N_reps)
scalar lgibn_nm = e(N_misreps)
scalar lgibn_F = e(F)

probit y_ib3 ibn.g3r x1, vce(jackknife, cluster(cl))
scalar pribn_cl_nr = e(N_reps)
scalar pribn_cl_nm = e(N_misreps)

probit y_ib3 d1r d2r d3r x1, vce(jackknife)
scalar prd3_nr = e(N_reps)
scalar prd3_nm = e(N_misreps)
scalar prd3_F = e(F)
matrix PRD3_V = e(V)

gen int ga = 1 + mod(_n - 1, 2)
gen int gb = 1 + mod(floor((_n - 1) / 2), 2)
gen byte y_c12 = yb
replace y_c12 = 1 if ga == 1 & gb == 2
replace y_c12 = 0 if _n == 3
probit y_c12 i.ga##i.gb x1, vce(jackknife)
scalar prc12_nr = e(N_reps)
scalar prc12_nm = e(N_misreps)
scalar prc12_se1 = _se[x1]

gen double x1p = abs(x1) + 0.1
gen byte y_cx = yb
replace y_cx = 1 if ga == 1
replace y_cx = 0 if _n == 1
probit y_cx i.ga##c.x1p x2, vce(jackknife)
scalar prcx_nr = e(N_reps)
scalar prcx_nm = e(N_misreps)
scalar prcx_se2 = _se[x2]

* Pure continuous-by-base 1b.ga#co.x1 separation (1b.ga itself is mixed!)
gen byte y_cxp_full = yb
replace y_cxp_full = 1 if ga == 1 & x1 > 0
replace y_cxp_full = 0 if ga == 1 & x1 <= 0
probit y_cxp_full i.ga##c.x1 x2
scalar prcxp_full_N = e(N)
scalar prcxp_full_rk = e(rank)

gen byte y_cxp_rep = y_cxp_full
gen long rowidx = _n
quietly sum rowidx if ga == 1 & x1 > 0
local first_cxp = r(min)
replace y_cxp_rep = 0 if _n == `first_cxp'
probit y_cxp_rep i.ga##c.x1 x2, vce(jackknife)
scalar prcxp_nr = e(N_reps)
scalar prcxp_nm = e(N_misreps)
scalar prcxp_se2 = _se[x2]

* Collinear continuous variable vsum = v1 + v2 separating in jackknife replicate
gen byte d_hi = (_n > 36)
gen double v1 = x1
gen double v2 = d_hi - x1
gen double vsum = v1 + v2
gen byte y_vsum = yb
replace y_vsum = 1 if d_hi == 1
replace y_vsum = 0 if _n == 37
probit y_vsum v1 v2 vsum, vce(jackknife)
scalar prvsum_nr = e(N_reps)
scalar prvsum_nm = e(N_misreps)
scalar prvsum_se1 = _se[v1]

gen byte d_rsep = (_n <= 6)
gen byte y_osep = yb
replace y_osep = 1 if _n >= 2 & _n <= 6
replace y_osep = 0 if _n == 1
probit y_osep o.d_rsep x1 x2, vce(jackknife)
scalar prosep_nr = e(N_reps)
scalar prosep_nm = e(N_misreps)
scalar prosep_se1 = _se[x1]

gen byte y_ofull = yb
replace y_ofull = 1 if d_rsep == 1
probit y_ofull o.d_rsep x1 x2
scalar profull_N = e(N)
scalar profull_rk = e(rank)

* Carbon R2 P2-1: inner/outer cluster() consistency after abbreviation & wildcard expansion
gen int uniqcl = ceil(_n / 6)
probit yb x1 x2, vce(jackknife, cluster(uniqcl)) cluster(uniqc)
scalar pr_abbr_cl_ok = ("`e(clustvar)'" == "uniqcl")
scalar pr_abbr_cl_se1 = _se[x1]
probit yb x1 x2, cluster(uniqc) vce(jackknife, cluster(uniqc*))
scalar pr_wild_cl_ok = ("`e(clustvar)'" == "uniqcl")
scalar pr_wild_cl_se1 = _se[x1]
capture probit yb x1 x2 [fw=fw], vce(jackknife) cluster(uniqc)
scalar rc_pr_fw_outcl = _rc

* Carbon R3 P1-1: [pw] with N_misreps > 0 on probit & logit (clustered & unclustered, !mse & mse)
probit y_ib3 ibn.g3r x1 [pw=w], vce(jackknife, cluster(cl))
scalar prpw_cm_nr = e(N_reps)
scalar prpw_cm_nm = e(N_misreps)
scalar prpw_cm_dfr = e(df_r)
scalar prpw_cm_F = e(F)
matrix PRPW_CM_V = e(V)
matrix PRPW_CM_BJK = e(b_jk)

probit y_ib3 ibn.g3r x1 [pw=w], vce(jackknife, cluster(cl) mse)
scalar prpw_cmm_F = e(F)
matrix PRPW_CMM_V = e(V)
matrix PRPW_CMM_BJK = e(b_jk)

logit y_ib3 ibn.g3r x1 [pw=w], vce(jackknife)
scalar lgpw_um_nr = e(N_reps)
scalar lgpw_um_nm = e(N_misreps)
scalar lgpw_um_F = e(F)
matrix LGPW_UM_V = e(V)
matrix LGPW_UM_BJK = e(b_jk)

* Carbon R3 P2-1 & R4 P2-1: e(rules) under vce(jackknife) omits pre-collinear code-4 but keeps post-separation code-4
probit y_ib3 ibn.g3r x1, vce(jackknife)
matrix R_JK_COL = e(rules)
local rn_jk_col : rownames R_JK_COL
scalar pr_jkrules_col_ok = (rowsof(R_JK_COL) == 1 & R_JK_COL[1,1] == 0 & "`rn_jk_col'" == "r1")

gen byte d_top3 = (_n <= 3)
gen byte y_sep_col = yb
replace y_sep_col = 1 if d_top3 == 1
probit y_sep_col d_top3 ibn.g3r x1, vce(jackknife)
matrix R_JK_SEPCOL = e(rules)
local rn_jk_sepcol : rownames R_JK_SEPCOL
scalar pr_jkrules_sep_ok = (rowsof(R_JK_SEPCOL) == 1 & R_JK_SEPCOL[1,1] == 1 & "`rn_jk_sepcol'" == "d_top3")

gen double x_postcol = cond(d_top3 == 1, x2 + _n, x1)
probit y_sep_col d_top3 x1 x_postcol, vce(jackknife)
matrix R_JK_POST1 = e(rules)
local rn_jk_post1 : rownames R_JK_POST1
scalar pr_jkrules_post1_ok = (rowsof(R_JK_POST1) == 2 & R_JK_POST1[1,1] == 1 & R_JK_POST1[2,1] == 4 & "`rn_jk_post1'" == "d_top3 x_postcol")

gen double x_a_r4 = x1
gen double x_b_r4 = x1 + d_top3
probit y_sep_col x_a_r4 x_b_r4 d_top3, vce(jackknife)
matrix R_JK_POST2 = e(rules)
local rn_jk_post2 : rownames R_JK_POST2
scalar pr_jkrules_post2_ok = (rowsof(R_JK_POST2) == 2 & R_JK_POST2[1,1] == 1 & R_JK_POST2[2,1] == 4 & "`rn_jk_post2'" == "d_top3 x_b_r4")

* Carbon R3 P2-2: string outer cluster -> r(2000), multi outer cluster -> r(103), tilde, empty cluster(), repeated jk
capture probit yb x1 x2, vce(jackknife) cluster(clstr)
scalar rc_pr_outstr = _rc
capture probit yb x1 x2, vce(jackknife, cluster(clstr)) cluster(clstr)
scalar rc_pr_bothstr = _rc
capture probit yb x1 x2, vce(jackknife) cluster(cl cl3)
scalar rc_pr_out_2v = _rc
gen int clm_1 = cl
gen int clm_2 = cl3
capture probit yb x1 x2, vce(jackknife) cluster(clm_*)
scalar rc_pr_out_numw2 = _rc
capture probit yb x1 x2, vce(jackknife) cluster(cl*)
scalar rc_pr_out_w2 = _rc
capture probit yb x1 x2, vce(jackknife) cluster(cl clstr)
scalar rc_pr_out_numstr = _rc
probit yb x1 x2, vce(jackknife, cluster(uni~)) cluster(uni~)
scalar pr_tilde_ok = ("`e(clustvar)'" == "uniqcl")
scalar pr_tilde_se1 = _se[x1]
probit yb x1 x2, vce(jackknife) cluster()
scalar pr_empcl_ok = ("`e(clustvar)'" == "")
probit yb x1 x2, cluster(cl) vce(jackknife) vce(jackknife)
scalar pr_rep1_se1 = _se[x1]
probit yb x1 x2, vce(jackknife) cluster(cl) vce(jackknife)
scalar pr_rep2_se1 = _se[x1]
capture probit yb x1 x2, vce(jackknife, cluster(cl)) vce(jackknife)
scalar rc_pr_rep_diff = _rc

* Carbon R4 P1-2 & P2-2: standalone cluster() wildcards vs vce(cluster), repeated vce, empty cluster(), sample precedence
probit yb x1 x2, cluster(uniqc*)
scalar pr_clw_ok = ("`e(clustvar)'" == "uniqcl")
probit yb x1 x2, cluster(uni~)
scalar pr_clt_ok = ("`e(clustvar)'" == "uniqcl")
capture probit yb x1 x2, cluster(clm_*)
scalar rc_pr_clm_nojk = _rc
capture probit yb x1 x2, cluster(no_cl1 no_cl2)
scalar rc_pr_cl2m = _rc
capture probit yb x1 x2, vce(cluster uniqc*)
scalar rc_pr_vclw = _rc
capture probit yb x1 x2, vce(cluster zzz*)
scalar rc_pr_vcl0 = _rc
capture probit yb x1 x2, vce(cluster uni~)
scalar rc_pr_vclt = _rc
capture probit yb x1 x2, vce(jackknife) vce(jknife)
scalar rc_pr_rep_jkabbr = _rc
capture probit yb x1 x2, vce(jackknife, nodots) cluster(cl) vce(jackknife)
scalar rc_pr_rep_jknod = _rc
probit yb x1 x2, vce(jackknife,  mse) vce(jackknife, mse)
scalar pr_rep_2sp_se1 = _se[x1]
capture probit yb x1 x2, cluster() cluster()
scalar rc_pr_emp_emp = _rc
capture probit yb x1 x2, cluster() cluster(cl)
scalar rc_pr_emp_cl = _rc
capture probit yb x1 x2, cluster(cl) cluster()
scalar rc_pr_cl_emp = _rc
capture probit yb x1 x2, vce(jackknife) cluster(cl) cluster()
scalar rc_pr_jk_cl_emp = _rc
probit yb x1 x2, vce(jackknife) cluster() cluster(cl)
scalar pr_jk_emp_cl_ok = ("`e(clustvar)'" == "cl")
capture probit yb x1 x2 [aw=w], vce(jackknife) cluster(clstr)
scalar rc_pr_aw_str = _rc
capture probit yb x1 x2 [fw=fw], vce(jackknife) cluster(clstr)
scalar rc_pr_fw_str = _rc
capture probit yb x1 x2, vce(jackknife, cluster(no_cl)) cluster(clstr)
scalar rc_pr_nocl_str = _rc
capture probit yb x1 x2 if 0, vce(jackknife) cluster(cl cl3)
scalar rc_pr_if0_2cl = _rc
capture probit yb x1 x2 if 0, vce(jackknife, cluster(no_cl))
scalar rc_pr_if0_nocl = _rc
capture probit yb x1 x2 [fw=fw], vce(jackknife) cluster(cl cl3)
scalar rc_pr_fw_2cl = _rc
capture probit yb x1 x2 [aw=w], vce(jackknife) cluster(clm_*)
scalar rc_pr_aw_clm = _rc

* Carbon R5 P1-2: constant-within-cluster [fw] + cluster() on probit (inner, outer, post-sep varying fw)
gen int fw_const = 1 + mod(cl, 3)
probit yb x1 x2 [fw=fw_const], vce(jackknife, cluster(cl))
scalar prfwd_N = e(N)
scalar prfwd_Nc = e(N_clust)
scalar prfwd_nr = e(N_reps)
scalar prfwd_dfr = e(df_r)
matrix PRFWD_V = e(V)
matrix PRFWD_BJK = e(b_jk)
matrix PRFWD_VMB = e(V_modelbased)

probit yb x1 x2 [fw=fw_const], vce(jackknife) cluster(cl)
scalar prfwd_out_dfr = e(df_r)
matrix PRFWD_OUT_VMB = e(V_modelbased)

gen int fw_sepvary = cond(d_top3 == 1, _n, fw_const)
probit y_sep_col d_top3 x1 x2 [fw=fw_sepvary], vce(jackknife, cluster(cl))
scalar prfwd_sep_N = e(N)
scalar prfwd_sep_nr = e(N_reps)
scalar prfwd_sep_dfr = e(df_r)

* Carbon R5 P2-1 & P2-2: vce(cluster ...) ambiguous/range/_all, cluster(_all), empty vce(), multi empty cluster(), e() clear
capture probit yb x1 x2, vce(cluster clm_*)
scalar rc_pr_vcl_amb = _rc
capture probit yb x1 x2, vce(cluster clm_1-clm_2)
scalar rc_pr_vcl_rng = _rc
capture probit yb x1 x2, vce(cluster _all)
scalar rc_pr_vcl_all = _rc
capture probit yb x1 x2, cluster(_all)
scalar rc_pr_cl_all = _rc
probit yb x1 x2, vce() vce()
scalar pr_2evce_ok = ("`e(vce)'" == "oim")
capture probit yb x1 x2, vce() vce(jackknife)
scalar rc_pr_evce_jk = _rc
capture probit yb x1 x2, vce(robust) vce()
scalar rc_pr_rob_evce = _rc
probit yb x1 x2, vce(jackknife) vce()
scalar pr_jk_evce_ok = ("`e(vce)'" == "jackknife")
capture probit yb x1 x2, vce(jackknife) cluster() cluster() cluster(cl)
scalar rc_pr_jk_2emp_cl = _rc
quietly regress yb x1
capture probit yb x1 x2 [aw=w], vce(jackknife)
scalar pr_aw_clear_ok = (_rc == 101 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife) cluster(cl cl3)
scalar pr_2cl_clear_ok = (_rc == 103 & "`e(cmd)'" == "")

* Carbon R6 P2-1/P2-2/P2-3: vce(cluster ...) edge rcs, probit vs logistic vce() depth, vce(jk) vce() vce(rob|cl), e() state
capture probit yb x1 x2, vce(cluster cl~)
local pr_m_t = _rc
capture probit yb x1 x2, vce(cluster clm_2-clm_1)
local pr_rr = _rc
capture probit yb x1 x2, vce(cluster 123)
local pr_dg = _rc
capture probit yb x1 x2, vce() vce() vce()
local pr_3ev = _rc
logistic yb x1 x2, vce() vce() vce()
local lg_3ev = ("`e(cmd)'" == "logistic")
capture logistic yb x1 x2, vce() vce() vce() vce()
local lg_4ev = _rc
logistic yb x1 x2, vce() vce(robust)
local lg_evr = ("`e(vce)'" == "robust")
logistic yb x1 x2, vce() vce(jackknife)
local lg_evj = ("`e(vce)'" == "jackknife")
capture logistic yb x1 x2, vce() vce() vce(robust)
local lg_2evr = _rc
scalar pr_r6_opts_ok = (`pr_m_t' == 111 & `pr_rr' == 111 & `pr_dg' == 198 & `pr_3ev' == 198 & `lg_3ev' == 1 & `lg_4ev' == 198 & `lg_evr' == 1 & `lg_evj' == 1 & `lg_2evr' == 198)

probit yb x1 x2, vce(jackknife) vce() vce(robust)
local ok_evrob = ("`e(vce)'" == "jackknife" & "`e(crittype)'" == "log pseudolikelihood")
matrix PR_JK_EV_ROB_VMB = e(V_modelbased)
probit yb x1 x2, vce(jackknife) vce() vce(cluster cl)
local ok_evcl = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & "`e(crittype)'" == "log likelihood")
scalar pr_r6_jk_ev_ok = (`ok_evrob' == 1 & `ok_evcl' == 1)

quietly regress yb x1
capture probit yb x1 x2 in 1/2, vce(jackknife)
local ok_nv = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife) cluster() cluster() cluster(cl)
local ok_2e = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife, cluster(cl2))
local ok_g2 = (_rc == 459 & "`e(cmd)'" == "probit" & "`e(vce)'" == "oim")
quietly regress yb x1
capture probit yb x1 x2 [fw=fw], vce(jackknife) cluster(cl)
local ok_fwv = (_rc == 198 & "`e(cmd)'" == "probit" & "`e(vce)'" == "cluster" & "`e(clustvar)'" == "cl")
scalar pr_r6_estate_ok = (`ok_nv' == 1 & `ok_2e' == 1 & `ok_g2' == 1 & `ok_fwv' == 1)

* Carbon R7 P2-1/P2-2/P2-3: vce(cluster) range/operator rcs, e() preservation vs clearing, multi-vce layer peeling
capture probit yb x1 x2, vce(cluster clm_1-123)
local b7_1 = _rc
capture probit yb x1 x2, vce(cluster clm*-clm_2)
local b7_2 = _rc
capture probit yb x1 x2, vce(cluster .cl)
local b7_3 = _rc
capture probit yb x1 x2, vce(cluster .#cl)
local b7_4 = _rc
capture probit yb x1 x2, vce(cluster i.cl)
local b7_5 = _rc
capture probit yb x1 x2, vce(cluster L.cl)
local b7_6 = _rc
capture probit yb x1 x2, vce(cluster cl#cl3)
local b7_7 = _rc
capture probit yb x1 x2, vce(cluster i.nosuch)
local b7_8 = _rc
scalar pr_r7_vcl_ok = (`b7_1' == 198 & `b7_2' == 198 & `b7_3' == 198 & `b7_4' == 198 & `b7_5' == 101 & `b7_6' == 101 & `b7_7' == 101 & `b7_8' == 101)

probit yb x1 x2, vce() vce(oim)
local m7_poim = ("`e(vce)'" == "oim")
logistic yb x1 x2, vce() vce() vce(oim)
local m7_loim = ("`e(cmd)'" == "logistic" & "`e(vce)'" == "oim")
quietly regress yb x1
capture probit yb x1 x2, vce() vce() vce()
local m7_p3e = (_rc == 198 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture probit yb x1 x2, vce(robust) vce()
local m7_pre = (_rc == 198 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture probit yb x1 x2, vce() vce(jackknife)
local m7_pej = (_rc == 198 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture probit yb x1 x2, vce() vce(robust)
local m7_per = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture logistic yb x1 x2, vce() vce() vce(robust)
local m7_l2er = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture logistic yb x1 x2, vce() vce() vce() vce(robust)
local m7_l3er = (_rc == 198 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife) vce() vce() vce() vce() vce()
local m7_p5e = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture logistic yb x1 x2, vce(jackknife) vce() vce() vce() vce() vce() vce()
local m7_l6e = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife) vce() vce(robust) vce(oim)
local m7_pro = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife) vce() vce() vce() vce(cluster cl_miss)
local m7_p3ecl = (_rc == 198 & "`e(cmd)'" == "")
probit yb x1 x2, vce(jackknife) vce() vce() vce(cluster cl_miss)
matrix PR_JK_2EV_CLM_VMB = e(V_modelbased)
local m7_p2ecl = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl_miss" & e(N) == 45 & e(N_reps) == 8 & "`e(crittype)'" == "log pseudolikelihood")
logistic yb x1 x2, vce(jackknife) vce() vce() vce() vce(cluster cl_miss)
local m7_l3ecl = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "" & e(N) == 45 & e(N_reps) == 45 & "`e(crittype)'" == "log pseudolikelihood")
logistic yb x1 x2, vce(jackknife, cluster(cl)) vce() vce() vce() vce(cluster cl3)
local m7_l3in = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & e(N_reps) == 8 & "`e(crittype)'" == "log pseudolikelihood")
scalar pr_r7_vce_ok = (`m7_poim' == 1 & `m7_loim' == 1 & `m7_p3e' == 1 & `m7_pre' == 1 & `m7_pej' == 1 & `m7_per' == 1 & `m7_l2er' == 1 & `m7_l3er' == 1 & `m7_p5e' == 1 & `m7_l6e' == 1 & `m7_pro' == 1 & `m7_p3ecl' == 1 & `m7_p2ecl' == 1 & `m7_l3ecl' == 1 & `m7_l3in' == 1)

* Carbon R8 P2-1/P2-2/P2-3: left-to-right vce(cluster) lexer, deferred binary/jackknife errors, logistic PreRep e(cmd), vce()^2 robust|cluster, vce(cluster)+cluster(), nested vce(jackknife)
capture probit yb x1 x2, vce(cluster nosuch-123)
local b8_1 = _rc
capture probit yb x1 x2, vce(cluster _all-cl3)
local b8_2 = _rc
capture probit yb x1 x2, vce(cluster nosuch#cl)
local b8_3 = _rc
capture probit yb x1 x2, vce(cluster i.cl~#cl3)
local b8_4 = _rc
capture probit yb x1 x2, vce(cluster @.cl)
local b8_5 = _rc
capture probit yb x1 x2, vce(cluster nosuch@b.cl)
local b8_6 = _rc
* Carbon R9 P2-2: parenthesized factor/TS ops, wildcard-LHS ranges, trailing commas
capture probit yb x1 x2, vce(cluster ib(1).cl)
local b9_1 = _rc
capture probit yb x1 x2, vce(cluster nosuch*-cl3)
local b9_2 = _rc
capture probit yb x1 x2, vce(cluster 123*)
local b9_3 = _rc
capture probit yb x1 x2, vce(,)
local b9_4 = _rc
capture probit yb x1 x2, vce(cluster,)
local b9_5 = _rc
capture probit yb x1 x2, vce(cluster cl,)
local b9_6 = _rc
capture probit yb x1 x2, vce(oim,)
local b9_7 = _rc
capture probit yb x1 x2, vce(jk, mse,)
local b9_8 = _rc
scalar pr_r8_vcl_ok = (`b8_1' == 111 & `b8_2' == 198 & `b8_3' == 111 & `b8_4' == 101 & `b8_5' == 198 & `b8_6' == 111 & `b9_1' == 101 & `b9_2' == 111 & `b9_3' == 111 & `b9_4' == 199 & `b9_5' == 102 & `b9_6' == 0 & `b9_7' == 198 & `b9_8' == 0)

quietly regress yb x1
capture probit yb x1 x2, vce() vce(cluster nosuch)
local n8_cln = (_rc == 111 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture probit yb x1 x2 if 0, vce() vce(robust)
local n8_if0 = (_rc == 2000 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture probit yb x1 x2 if 0, vce(jackknife) vce() vce(bogus)
local n8_jif0 = (_rc == 2000 & "`e(cmd)'" == "regress")
capture logistic yb x1 x2, vce() vce(jackknife, cluster(cl2))
local n8_lpre = (_rc == 459 & "`e(cmd)'" == "logit")
quietly regress yb x1
capture probit yb x1 x2, vce() vce() robust
local n8_e2r = (_rc == 198 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture logistic yb x1 x2, vce() vce() vce() cluster(cl)
local n8_l3c = (_rc == 198 & "`e(cmd)'" == "regress")
probit yb x1 x2, vce(jackknife) vce() vce() vce(cluster cl) cluster(cl)
local n8_clm = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & e(N_reps) == 8)
quietly regress yb x1
capture probit yb x1 x2, vce(jackknife) vce() vce(cluster cl) cluster(cl3)
local n8_cld = (_rc == 100 & "`e(cmd)'" == "regress")
quietly regress yb x1
capture logistic yb x1 x2, vce(jackknife) vce() vce() vce() vce(cluster cl) cluster(cl3)
local n8_l3d = (_rc == 100 & "`e(cmd)'" == "")
probit yb x1 x2, vce(jackknife) vce() vce(jackknife)
local n8_ijk = ("`e(vce)'" == "jackknife" & reldif(el(e(V),1,1), el(e(V_modelbased),1,1)) < 1e-10)
* Carbon R9 P2-1/P2-3/P2-4: hyperplane-sep replicates, leading empty vce(), [pw]+deferred conflict, sep+deferred conflict, base-forwarded string/missing cluster, nested jk + N_clust + logistic PreRep + 2-stage cluster reconciliation
quietly regress yb x1
capture probit yb nosuch, vce() vce() robust
local n9_le1 = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit yb x1 x2 [aw=w], vce() vce() robust
local n9_le2 = (_rc == 101 & "`e(cmd)'" == "regress")
capture probit yb x1 x2 [pw=w], vce() vce(robust)
local n9_pw1 = (_rc == 198 & "`e(cmd)'" == "regress")
capture probit yb x1 x2 [pw=w], vce() vce(cluster nosuch)
local n9_pw2 = (_rc == 198 & "`e(cmd)'" == "regress")
gen byte b9_sep = yb
capture probit yb b9_sep, vce() vce(robust)
local n9_sep1 = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2 if 0, vce(jk) vce() vce() vce(cluster nosuch)
local n9_bcl1 = (_rc == 2000 & "`e(cmd)'" == "regress")
capture probit yb x1 x2, vce(jk, cluster(nosuch1)) vce() vce() vce(cluster nosuch2)
local n9_bcl2 = (_rc == 111 & "`e(cmd)'" == "regress")
gen str4 b9_str = "g" + string(cl)
probit yb x1 x2, vce(jk) vce() vce() vce(cluster b9_str)
local n9_bcl3 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "b9_str" & e(N_clust) == 8 & e(N_reps) == 8)
logistic yb x1 x2, vce(jk) vce() vce() vce() vce(cluster b9_str)
local n9_bcl4 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "" & e(N_clust) == 8 & e(N_reps) == 48)
probit yb x1 x2, vce(jk) vce() vce(jk, cluster(cl))
local n9_njk1 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "" & e(N_clust) == 8 & e(N_reps) == 48)
probit yb x1 x2, vce(jk) vce() vce(jk) cluster(cl)
local n9_njk2 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "" & e(N_clust) == 8 & e(N_reps) == 48)
quietly regress yb x1
capture probit yb x1 x2, vce(jk) vce() vce(jk) cluster(b9_str)
local n9_njk3 = (_rc == 2000 & "`e(cmd)'" == "regress")
capture logistic yb x1 x2, vce(jk) vce() vce() vce() vce(jk, cluster(cl2))
local n9_lpre1 = (_rc == 459 & "`e(cmd)'" == "logit" & "`e(vce)'" == "oim")
capture logistic yb x1 x2, vce(jk, cluster(cl2)) vce() vce() vce() vce(jk)
local n9_lpre2 = (_rc == 459 & "`e(cmd)'" == "logistic" & "`e(vce)'" == "jackknife")
quietly regress yb x1
capture probit yb x1 x2, vce(jk) vce() vce(cluster cl cl3) cluster(cl cl3)
local n9_2s1 = (_rc == 198 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2, vce(jk) vce() vce(cluster cl) vce(cluster cl3) cluster(cl)
local n9_2s2 = (_rc == 100 & "`e(cmd)'" == "")
probit yb x1 x2, vce(jk) vce() vce(cluster cl) vce(cluster cl) cluster(cl)
local n9_2s3 = ("`e(vce)'" == "jackknife" & "`e(clustvar)'" == "cl" & e(N_clust) == 8 & e(N_reps) == 8)
drop b9_sep b9_str
preserve
clear
set obs 24
gen double x1 = sin(_n*1.3) + 0.1*_n
gen double x2 = cos(_n*0.7) - 0.05*_n
gen byte yb = (0.2 + 0.9*x1 - 0.6*x2 + 0.8*sin(_n*1.7) > 0.3)
probit yb x1 x2, vce(jackknife)
local n9_hp1 = (e(N_reps) == 24 & e(N_misreps) == 0 & e(df_r) == 23 & reldif(el(e(V),1,1), 67003.312105) < 1e-5)
probit yb x1 x2, vce(jackknife, mse)
local n9_hp2 = (e(N_reps) == 24 & e(N_misreps) == 0 & reldif(el(e(V),1,1), 69909.824890) < 1e-5)
logit yb x1 x2, vce(jackknife)
local n9_hp3 = (e(N_reps) == 24 & e(N_misreps) == 0 & e(df_r) == 23 & reldif(el(e(V),1,1), 2065947.498068) < 1e-5)
* Carbon R10 P2-1: partial-rank quasi-sep r(430), cold-start ray drift, zero-coef+zero-SE rank-0 drop
clear
input double x1 double x2 byte yb long fw
 0.5   0.5  0  1
 1.0  -1.0  1  2
 1.0  -1.0  0  1
-1.0   1.0  1  2
-1.0   1.0  0  1
-0.5   1.5  1  2
 1.5  -0.5  1  1
 0.8   0.4  1  2
 0.3   1.1  1  1
 1.2   0.2  1  2
-0.2   0.9  1  1
-1.5   0.5  0  2
 0.5  -1.5  0  1
-0.8  -0.4  0  2
-0.3  -1.1  0  1
-1.2  -0.2  0  2
 0.2  -0.9  0  1
-0.6  -0.6  0  2
end
capture logit yb x1 x2 if _n != 1
local n10_430 = (_rc == 430 & e(converged) == 0 & e(rc) == 430 & e(ic) == 300 & reldif(el(e(V), 1, 1), 1) < 1e-5 & abs(el(e(V), 2, 2)) < 1e-10 & reldif(el(e(V), 3, 3), 1) < 1e-5)
set maxiter 5
capture logit yb x1 x2 if _n != 1
local n11_mi5 = (_rc == 430 & e(converged) == 0 & e(ic) == 5)
set maxiter 300
logit yb x1 x2, vce(jackknife)
local n10_q1 = (e(N_reps) == 17 & e(N_misreps) == 1 & reldif(el(e(V),1,1), 1.06574968) < 1e-4)
probit yb x1 x2, vce(jackknife)
local n10_q2 = (e(N_reps) == 18 & e(N_misreps) == 0 & reldif(el(e(V),1,1), 39.5917283) < 1e-4)
logit yb x1 x2 [fw=fw], vce(jackknife)
local n10_q3 = (e(N_reps) == 18 & e(N_misreps) == 0 & reldif(el(e(V),1,1), 485.308307) < 1e-4)
clear
set obs 24
gen double d1 = 0
gen double d2 = 0
replace d1 = 2 in 15
replace d2 = -3 in 15
replace d1 = -3 in 16
replace d2 = 2 in 16
replace d1 = 2 in 17/24
replace d2 = 2 in 17/24
gen double x = cond(_n <= 14, sin(_n * 1.3), (_n - 20.5) * 4.0)
gen byte y = cond(_n <= 14, mod(_n, 2), cond(_n <= 16, 0, 1))
probit y d1 d2 x, vce(jackknife)
local n11_p1a = (e(N_reps) == 22 & e(N_misreps) == 2 & reldif(el(e(V), 3, 3), 0.31304272) < 1e-4)
clear
set obs 20
gen byte d = (_n > 14)
gen double x = sin(_n * 1.3)
gen byte y = cond(d == 1, 1, mod(_n, 2))
gen double u1 = x + d
gen double u2 = x - d
logit y d x if _n != 1, asis
local n11_p1b1 = (e(converged) == 1 & e(rank) == 2)
logit y d x, asis vce(jackknife)
local n11_p1b2 = (e(N_reps) == 20 & e(N_misreps) == 0 & reldif(el(e(V), 1, 1), 0.88178031) < 1e-4)
capture logit y u1 u2 if _n != 1, asis
local n11_p1b3 = (_rc == 430 & e(converged) == 0 & e(ic) == 300)
clear
input double x1 double x2 byte yb
 0.5   0.5  0
-2.0   4.0  1
 4.0  -2.0  1
 2.0   1.5  1
 1.0   2.5  1
-4.0   2.0  0
 2.0  -4.0  0
-2.0  -1.5  0
-1.0  -2.5  0
end
logit yb x1 x2, vce(jackknife)
local n10_z0 = (e(N_reps) == 8 & e(N_misreps) == 1 & reldif(el(e(V),1,1), 6437.2412) < 1e-4)
clear
set obs 16
gen double x1 = sin(_n*1.3) + 0.07*_n
gen double x2 = cos(_n*0.9) - 0.04*_n
gen byte yb = (0.1 + 0.9*x1 - 0.7*x2 + 0.7*cos(_n*1.7) > 0.2)
gen int cl_a = 1 + mod(_n - 1, 4)
gen double pw = 1.0 + 0.25 * mod(_n, 3)
logistic yb x1 x2, vce(jk) vce() vce() vce(jk) vce() vce() vce() vce(cluster cl_a)
local n10_l2s = ("`e(cmd)'" == "logistic" & e(N_clust) == 4 & e(N_reps) == 16)
probit yb x1 x2, vce(jk) vce() vce() vce(jk) vce() vce() vce(jk, cluster(cl_a))
local n10_jk3 = ("`e(vce)'" == "jackknife" & e(N_clust) == 4 & e(N_reps) == 16)
probit yb x1 x2, vce(jk, cluster(cl_a)) vce() vce() vce(jk, cluster(cl_a))
local n11_njk1 = (e(N_reps) == 3 & e(N_misreps) == 1 & reldif(el(e(V), 1, 1), 803.26187) < 1e-4 & reldif(el(e(V_modelbased), 1, 1), 1004.3665) < 1e-4)
probit yb x1 x2 [pw=pw], vce(jk, cluster(cl_a)) vce() vce() vce(jk, cluster(cl_a))
local n11_njk2 = (e(N_reps) == 4 & e(N_misreps) == 0 & reldif(el(e(V), 1, 1), 1037.4937) < 1e-4)
probit yb x1 x2, vce(jk) vce() vce(cluster cl_a) vce(jk) cluster(cl_a)
local n11_njk3 = (e(N_reps) == 3 & e(N_misreps) == 1 & reldif(el(e(V_modelbased), 1, 1), 1004.3665) < 1e-4)
capture probit yb x1 x2, vce(jk) vce() vce() vce(jk, cluster(nosuch_ijk)) vce() vce() vce(bogus)
local n11_hoist = (_rc == 111 & "`e(cmd)'" == "")
* Carbon R12 P2-1/P2-2: asis constant outcomes (direct & jk) and n_reps==1 r(2000)
clear
set obs 10
gen byte y0 = 0
gen double x = sin(_n * 1.3)
gen double w1 = 1.0
gen double w2 = 2.5
probit y0 x, noconstant asis
local n12_asnc = (e(converged) == 1 & e(rank) == 1 & e(df_m) == 1 & reldif(el(e(V), 1, 1), 0.31221669) < 1e-4)
probit y0 x, asis
local n12_asc = (e(converged) == 1 & e(rank) == 0 & e(df_m) == 0 & missing(e(ll_0)) & el(e(V), 1, 1) == 0)
probit y0 x, asis vce(jackknife)
local n12_asjk0 = (e(converged) == 1 & e(rank) == 0 & e(df_m) == 0)
capture probit y0 x [iw=w1] in 1, asis
local n12_iw1a = (_rc == 459 & "`e(cmd)'" == "")
probit y0 x [iw=w2] in 1, asis
local n12_iw2a = (e(N) == 1 & e(rank) == 0 & missing(e(ll_0)))
clear
input double x1 double x2 byte yb double pw
-1.5  2.0 0 1.2
 0.0  0.5 1 1.5
 3.0  0.0 0 0.9
-2.0  3.0 0 1.8
-2.0 -2.0 0 1.1
end
probit yb x1 x2, asis vce(jackknife)
local n12_asjk = (e(N_reps) == 5 & e(N_misreps) == 0 & e(df_r) == 4 & reldif(el(e(V), 1, 1), 464.75143) < 1e-4 & reldif(el(e(b_jk), 1, 1), -9.623392) < 1e-4)
* Carbon R13 P2-1: binary asis vce(jackknife) replicate omission across logit/[pw]/[iw] and centered regressors
logit yb x1 x2, asis vce(jackknife)
local n13_lg_uw = (e(N_reps) == 4 & e(N_misreps) == 1 & reldif(el(e(V), 1, 1), 23006.048) < 1e-4)
probit yb x1 x2 [pw=pw], asis vce(jackknife)
local n13_pr_pw = (e(N_reps) == 5 & e(N_misreps) == 0 & reldif(el(e(V), 1, 1), 451.94869) < 1e-4)
logit yb x1 x2 [pw=pw], asis vce(jackknife)
local n13_lg_pw = (e(N_reps) == 4 & e(N_misreps) == 1 & reldif(el(e(V), 1, 1), 21101.484) < 1e-4)
probit yb x1 x2 [iw=pw], asis vce(jackknife)
local n13_pr_iw = (e(N_reps) == 5 & e(N_misreps) == 0 & reldif(el(e(V), 1, 1), 361.55895) < 1e-4)
logit yb x1 x2 [iw=pw], asis vce(jackknife)
local n13_lg_iw = (e(N_reps) == 4 & e(N_misreps) == 1 & reldif(el(e(V), 1, 1), 15826.113) < 1e-4)
clear
input double x byte y0 byte yb1
-2 0 0
-1 0 0
 0 0 1
 1 0 0
 2 0 0
end
logit y0 x, asis vce(jackknife)
local n13_c_lgy0 = (e(N_reps) == 5 & e(N_misreps) == 0 & e(df_r) == 4 & e(ic) == 2)
probit yb1 x, asis vce(jackknife)
local n13_c_pryb1 = (e(N_reps) == 4 & e(N_misreps) == 1 & reldif(el(e(V), 2, 2), 0.00744839) < 1e-4 & reldif(el(e(b_jk), 1, 2), -1.5407745) < 1e-4)
logit yb1 x, asis vce(jackknife)
local n13_c_lgyb1 = (e(N_reps) == 4 & e(N_misreps) == 1 & e(ic) == 1)
* Carbon R13 P2-2: [fw] n_reps==1 (fw>=2) -> r(2000) clearing e()
clear
input double x byte yb int fw int cl
0 0 1 1
0 1 1 2
1 0 1 3
1 1 4 4
end
quietly probit yb x
capture probit yb x [fw=fw], vce(jackknife)
local n13_fw1 = (_rc == 2000 & "`e(cmd)'" == "")
quietly probit yb x
capture logit yb x [fw=fw], vce(jackknife, cluster(cl))
local n13_fw1c = (_rc == 2000 & "`e(cmd)'" == "")
quietly probit yb x
capture probit yb x [fw=fw], vce(jackknife) vce() vce(jackknife)
local n13_fw1n = (_rc == 2000 & "`e(cmd)'" == "")
clear
input int cl double x byte yb double pw
1 -3.0 0 1.2
2  0.0 1 1.4
2  2.0 1 1.1
3 -2.0 0 1.5
3  1.0 0 1.8
end
quietly regress x cl
capture probit yb x, vce(jk, cluster(cl))
local n12_nr1 = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress x cl
capture probit yb x [pw=pw], vce(jk, cluster(cl) mse)
local n12_nr1m = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress x cl
capture probit yb x [iw=pw], vce(jk, cluster(cl))
local n12_nr1i = (_rc == 2000 & "`e(cmd)'" == "")
* Carbon R13 P2-4 & R14 P2-2/P2-3: full-varlist range/group/TS-numlist/operated-_all expansion & if-before-in on binary MLE
clear
set obs 20
gen int t = _n
tsset t
gen byte yb = (_n > 10)
gen double x1 = mod(_n, 5) - 2
gen double x2 = sin(_n)
probit yb-x2
local n13_rng = ("`e(depvar)'" == "yb" & e(rank) == 3)
probit (yb x1) x2
local n14_bgrp = ("`e(depvar)'" == "yb" & e(rank) == 3)
probit c.(yb x1) x2
local n14_cgrp = ("`e(depvar)'" == "yb" & e(rank) == 3)
probit o.(yb) x1
local n14_oyb = ("`e(depvar)'" == "yb" & e(rank) == 2)
logit o.(yb) x1
local n14_lgoyb = ("`e(depvar)'" == "yb" & e(rank) == 2)
logistic o.(yb) x1
local n14_lsoyb = ("`e(depvar)'" == "yb" & e(rank) == 2)
quietly regress x1 x2
capture probit o.(yb) x1, vce(jackknife)
local n14_oybjk = (_rc == 101 & "`e(cmd)'" == "regress")
capture probit c.(yb) x1, vce(jackknife)
local n14_cybjk = (_rc == 198 & "`e(cmd)'" == "regress")
probit L.(yb x1) x2
local n14_Lgrp = ("`e(depvar)'" == "L.yb" & e(rank) == 3)
probit L(0/2).yb
local n14_L02 = ("`e(depvar)'" == "yb")
probit L(1).yb x1
local n14_L1 = ("`e(depvar)'" == "L.yb" & e(rank) == 2)
quietly regress x1 x2
capture probit o.L(1).yb x1
local n14_oL1 = (_rc == 101 & "`e(cmd)'" == "")
capture probit yb c._all
local n14_call = (_rc == 2000)
capture probit yb o._all
local n14_oall = (_rc == 2000)
capture probit yb x1 if nosuch_if == 1 in 999
local n14_ifin = (_rc == 111)
* Carbon R15 P2-2/P2-3: binary RHS o.(...), oL2.(...), c.(o.yb x1), o.depvar check order, jk leading tokens
gen double n15_one = 1
gen byte n15_g1 = mod(_n, 3) + 1
gen byte n15_yb = mod(_n + floor(_n / 3), 2)
probit n15_yb o.(x1 x2), vce(jackknife)
local n15_jkrhs = (e(rank) == 3 & _b[x1] != 0 & _b[x2] != 0)
probit oL2.(n15_yb x1) x2
local n15_oL2 = ("`e(depvar)'" == "L2.n15_yb" & e(rank) == 3)
probit c.(o.n15_yb x1) x2
local n15_coyb = ("`e(depvar)'" == "n15_yb" & e(rank) == 3)
quietly regress x1 x2
capture probit o.n15_yb x1 in 1
local n15_oy1 = (_rc == 2001 & "`e(cmd)'" == "regress")
capture probit o.n15_one x1
local n15_oconst = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress x1 x2
capture probit (o.n15_one x1)
local n15_opconst = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress x1 x2
capture probit o.n15_yb x1 [iw=n15_one] in 1, asis
local n15_oiw1 = (_rc == 101 & "`e(cmd)'" == "")
quietly regress x1 x2
capture probit i.n15_g1 x1
local n15_ig = (_rc == 198 & "`e(cmd)'" == "regress")
capture probit i.n15_g1 x1 in 1
local n15_ig1 = (_rc == 2001 & "`e(cmd)'" == "regress")
capture probit c.(nosuch x1) x2, vce(jackknife)
local n15_jknos = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit L._all, vce(jackknife)
local n15_jkLall = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit L(1/2).yb*, vce(jackknife)
local n15_jkLyb = (_rc == 198 & "`e(cmd)'" == "regress")
capture probit (x2-yb), vce(jackknife)
local n15_jkrev = (_rc == 111 & "`e(cmd)'" == "regress")
restore
local n15_all = (`n15_jkrhs' == 1 & `n15_oL2' == 1 & `n15_coyb' == 1 & `n15_oy1' == 1 & `n15_oconst' == 1 & `n15_opconst' == 1 & `n15_oiw1' == 1 & `n15_ig' == 1 & `n15_ig1' == 1 & `n15_jknos' == 1 & `n15_jkLall' == 1 & `n15_jkLyb' == 1 & `n15_jkrev' == 1)
* Carbon R10/R11 P2-2/P2-3: if/weight/offset/factor-string before deferred vce(), [iw] in 1, y0 clear e(), 2-stage ordering
gen str2 b10_s = "a"
gen byte b11_y0 = 0
quietly regress yb x1
capture probit yb x1 if nosuch_if == 1, vce() vce() robust
local n10_if = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit yb x1 [pw=nosuch_w], vce() vce(robust)
local n10_pw = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit yb b10_s, vce() vce(robust)
local n10_str = (_rc == 2000 & "`e(cmd)'" == "regress")
capture probit yb x1 in 1, vce() vce(robust)
local n10_in1 = (_rc == 2001 & "`e(cmd)'" == "regress")
capture probit yb x1 in 1, vce(jk)
local n10_in1j = (_rc == 2001 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit yb x1 x2 if 0, vce(jk) vce() vce(cluster nosuch_vce) cluster(cl)
local n10_2s0 = (_rc == 2000 & "`e(cmd)'" == "regress")
capture probit yb x1 x2, vce(jk, cluster(nosuch_jk)) vce() vce(cluster nosuch_vce) cluster(cl)
local n10_2sn = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit yb x1, offset(b10_s) vce() vce() robust
local n11_off = (_rc == 109 & "`e(cmd)'" == "regress")
capture probit yb i.b10_s
local n11_fs = (_rc == 109 & "`e(cmd)'" == "regress")
capture probit i.b10_s x1
local n11_fd = (_rc == 109 & "`e(cmd)'" == "regress")
capture probit nosuch_y x1 [aw=w]
local n11_ny = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit yb x1 [pw=nosuch_w], vce(oim)
local n11_pwo = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit yb x1 [iw=w] in 1
local n11_iw1 = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit b11_y0 x1 in 1/5
local n11_y0 = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress yb x1
capture probit i.yb nosuch_x
local n12_inx = (_rc == 111 & "`e(cmd)'" == "regress")
capture probit i.yb i.b10_s
local n12_iis = (_rc == 109 & "`e(cmd)'" == "regress")
capture probit i.yb x1 [aw=w]
local n12_iaw = (_rc == 101 & "`e(cmd)'" == "regress")
capture probit i.yb x1 if 0
local n12_i0 = (_rc == 2000 & "`e(cmd)'" == "regress")
capture probit o.b10_s x1
local n12_os = (_rc == 2000 & "`e(cmd)'" == "regress")
capture probit o.yb x1, vce(jackknife)
local n12_oyj = (_rc == 101 & "`e(cmd)'" == "regress")
capture probit o.yb x1
local n12_oy = (_rc == 101 & "`e(cmd)'" == "")
capture probit c.b10_s x1, vce(jackknife)
local n13_csj = (_rc == 109)
capture probit o.b10_s x1, vce(jackknife)
local n13_osj = (_rc == 109)
capture probit c.b10_s#c.x1 x1, vce(jackknife)
local n13_cshj = (_rc == 198)
capture probit i.b10_s nosuch_x
local n13_isnx = (_rc == 109)
capture probit nosuch_x i.b10_s
local n13_nxis = (_rc == 111)
capture probit i.b10_s x1 if nosuch_if == 1
local n13_isif = (_rc == 111)
capture probit nosuch_y x1, vce(cluster cl cl)
local n13_cl2 = (_rc == 198)
drop b10_s b11_y0
local n14_all = (`n14_bgrp' == 1 & `n14_cgrp' == 1 & `n14_oyb' == 1 & `n14_lgoyb' == 1 & `n14_lsoyb' == 1 & `n14_oybjk' == 1 & `n14_cybjk' == 1 & `n14_Lgrp' == 1 & `n14_L02' == 1 & `n14_L1' == 1 & `n14_oL1' == 1 & `n14_call' == 1 & `n14_oall' == 1 & `n14_ifin' == 1 & `n15_all' == 1)
local n13_all = (`n13_lg_uw' == 1 & `n13_pr_pw' == 1 & `n13_lg_pw' == 1 & `n13_pr_iw' == 1 & `n13_lg_iw' == 1 & `n13_c_lgy0' == 1 & `n13_c_pryb1' == 1 & `n13_c_lgyb1' == 1 & `n13_fw1' == 1 & `n13_fw1c' == 1 & `n13_fw1n' == 1 & `n13_rng' == 1 & `n13_csj' == 1 & `n13_osj' == 1 & `n13_cshj' == 1 & `n13_isnx' == 1 & `n13_nxis' == 1 & `n13_isif' == 1 & `n13_cl2' == 1 & `n14_all' == 1)
local n12_all = (`n12_asnc' == 1 & `n12_asc' == 1 & `n12_asjk0' == 1 & `n12_iw1a' == 1 & `n12_iw2a' == 1 & `n12_asjk' == 1 & `n12_nr1' == 1 & `n12_nr1m' == 1 & `n12_nr1i' == 1 & `n12_inx' == 1 & `n12_iis' == 1 & `n12_iaw' == 1 & `n12_i0' == 1 & `n12_os' == 1 & `n12_oyj' == 1 & `n12_oy' == 1 & `n13_all' == 1)
local n11_all = (`n11_mi5' == 1 & `n11_p1a' == 1 & `n11_p1b1' == 1 & `n11_p1b2' == 1 & `n11_p1b3' == 1 & `n11_njk1' == 1 & `n11_njk2' == 1 & `n11_njk3' == 1 & `n11_hoist' == 1 & `n11_off' == 1 & `n11_fs' == 1 & `n11_fd' == 1 & `n11_ny' == 1 & `n11_pwo' == 1 & `n11_iw1' == 1 & `n11_y0' == 1 & `n12_all' == 1)
scalar pr_r8_vce_ok = (`n8_cln' == 1 & `n8_if0' == 1 & `n8_jif0' == 1 & `n8_lpre' == 1 & `n8_e2r' == 1 & `n8_l3c' == 1 & `n8_clm' == 1 & `n8_cld' == 1 & `n8_l3d' == 1 & `n8_ijk' == 1 & `n9_le1' == 1 & `n9_le2' == 1 & `n9_pw1' == 1 & `n9_pw2' == 1 & `n9_sep1' == 1 & `n9_bcl1' == 1 & `n9_bcl2' == 1 & `n9_bcl3' == 1 & `n9_bcl4' == 1 & `n9_njk1' == 1 & `n9_njk2' == 1 & `n9_njk3' == 1 & `n9_lpre1' == 1 & `n9_lpre2' == 1 & `n9_2s1' == 1 & `n9_2s2' == 1 & `n9_2s3' == 1 & `n9_hp1' == 1 & `n9_hp2' == 1 & `n9_hp3' == 1 & `n10_430' == 1 & `n10_q1' == 1 & `n10_q2' == 1 & `n10_q3' == 1 & `n10_z0' == 1 & `n10_if' == 1 & `n10_pw' == 1 & `n10_str' == 1 & `n10_in1' == 1 & `n10_in1j' == 1 & `n10_l2s' == 1 & `n10_jk3' == 1 & `n10_2s0' == 1 & `n10_2sn' == 1 & `n11_all' == 1)

* Carbon R1 P2-1: iterate(#) non-converged replicates
probit yb x1 x2, iterate(0) vce(jackknife)
scalar prit0_conv = e(converged)
scalar prit0_nr = e(N_reps)
scalar prit0_se1 = _se[x1]
probit yb x1 x2, iterate(2) vce(jackknife)
scalar prit2_conv = e(converged)
scalar prit2_nr = e(N_reps)
scalar prit2_se1 = _se[x1]

* 6. Error codes
capture probit yb x1 x2 [aw=w], vce(jackknife)
scalar rc_pr_aw = _rc
capture probit yb x1 x2 [fw=fw], vce(jackknife, cluster(cl))
scalar rc_pr_fw_cl = _rc
capture logit yb x1 x2, vce(j)
scalar rc_lg_j = _rc
capture logit yb x1 x2, vce(jac)
scalar rc_lg_jac = _rc
capture probit yb x1 x2, vce(jackknife, idcluster(badid))
scalar rc_pr_id_nocl = _rc

* @OBSERVE
"#;

    let case = DiffCase::new("wave2f_m10_binary_jk", script)
        .timeout_secs(300)
        .tolerances(1e-5, 1e-5)
        .require_scalars(scalars(&[
            "pr_N",
            "pr_nr",
            "pr_nm",
            "pr_dfm",
            "pr_dfr",
            "pr_rk",
            "pr_F",
            "pr_p",
            "pr_chi2_miss",
            "pr_meta_ok",
            "pr_test_F",
            "pr_test_p",
            "pr_lc_se",
            "prm_F",
            "prm_p",
            "prm_meta_ok",
            "lg_F",
            "lg_p",
            "lg_dfr",
            "logis_cmd_ok",
            "logis_F",
            "logis_p",
            "logis_se1",
            "prc_Nc",
            "prc_nr",
            "prc_dfr",
            "prc_F",
            "prc_p",
            "lgc_Nc",
            "lgc_F",
            "lgc_se1",
            "prc_outer1_se1",
            "prc_outer1_ct_ok",
            "prc_outer2_se1",
            "rc_prc_conflict",
            "rc_pr_jk_rob",
            "rc_pr_in_clmiss",
            "pr_out_clmiss_N",
            "pr_out_clmiss_se1",
            "pr_g3_2s_rk",
            "pr_g3_2s_dfm",
            "pr_g3_2s_F",
            "pr_g3_2s_p",
            "pr_g3_3s_rk",
            "pr_g3_3s_dfm",
            "pr_g3_3s_F_miss",
            "rc_pr_g2",
            "prpw_nr",
            "prpw_dfr",
            "prpw_F",
            "prpw_p",
            "prpw_ct_ok",
            "lgpwc_Nc",
            "lgpwc_F",
            "lgpwc_se1",
            "prfw_N",
            "prfw_nr",
            "prfw_dfr",
            "prfw_F",
            "priw_N",
            "priw_nr",
            "priw_dfr",
            "priw_F",
            "priw_ct_ok",
            "priwm_F",
            "priwm_se1",
            "priwc_Nc",
            "priwc_F",
            "priwc_se1",
            "prcons_dfm",
            "prcons_F_miss",
            "prcons_se0",
            "prnc_dfm",
            "prnc_F",
            "prnc_se1",
            "proff_F",
            "proff_ll0_miss",
            "proff_se1",
            "lgfac_rk",
            "lgfac_dfm",
            "lgfac_F",
            "prsep_nr",
            "prsep_nm",
            "prsep_dfr",
            "prsep_se1",
            "prsep_sed",
            "prasis_nr",
            "prasis_nm",
            "prasis_dfr",
            "prasis_se1",
            "priwsep_nr",
            "priwsep_nm",
            "priwsep_se1",
            "priwsepm_se1",
            "prgb_nr",
            "prgb_nm",
            "prgb_dfr",
            "prgb_F",
            "lggb_nr",
            "lggb_nm",
            "lggb_F",
            "prgbc_nr",
            "prgbc_nm",
            "pribn_nr",
            "pribn_nm",
            "pribn_F",
            "lgibn_nr",
            "lgibn_nm",
            "lgibn_F",
            "pribn_cl_nr",
            "pribn_cl_nm",
            "prd3_nr",
            "prd3_nm",
            "prd3_F",
            "prc12_nr",
            "prc12_nm",
            "prc12_se1",
            "prcx_nr",
            "prcx_nm",
            "prcx_se2",
            "prcxp_full_N",
            "prcxp_full_rk",
            "prcxp_nr",
            "prcxp_nm",
            "prcxp_se2",
            "prvsum_nr",
            "prvsum_nm",
            "prvsum_se1",
            "prosep_nr",
            "prosep_nm",
            "prosep_se1",
            "profull_N",
            "profull_rk",
            "pr_abbr_cl_ok",
            "pr_abbr_cl_se1",
            "pr_wild_cl_ok",
            "pr_wild_cl_se1",
            "rc_pr_fw_outcl",
            "prpw_cm_nr",
            "prpw_cm_nm",
            "prpw_cm_dfr",
            "prpw_cm_F",
            "prpw_cmm_F",
            "lgpw_um_nr",
            "lgpw_um_nm",
            "lgpw_um_F",
            "pr_jkrules_col_ok",
            "pr_jkrules_sep_ok",
            "pr_jkrules_post1_ok",
            "pr_jkrules_post2_ok",
            "rc_pr_outstr",
            "rc_pr_bothstr",
            "rc_pr_out_2v",
            "rc_pr_out_numw2",
            "rc_pr_out_w2",
            "rc_pr_out_numstr",
            "pr_tilde_ok",
            "pr_tilde_se1",
            "pr_empcl_ok",
            "pr_rep1_se1",
            "pr_rep2_se1",
            "rc_pr_rep_diff",
            "pr_clw_ok",
            "pr_clt_ok",
            "rc_pr_clm_nojk",
            "rc_pr_cl2m",
            "rc_pr_vclw",
            "rc_pr_vcl0",
            "rc_pr_vclt",
            "rc_pr_rep_jkabbr",
            "rc_pr_rep_jknod",
            "pr_rep_2sp_se1",
            "rc_pr_emp_emp",
            "rc_pr_emp_cl",
            "rc_pr_cl_emp",
            "rc_pr_jk_cl_emp",
            "pr_jk_emp_cl_ok",
            "rc_pr_aw_str",
            "rc_pr_fw_str",
            "rc_pr_nocl_str",
            "rc_pr_if0_2cl",
            "rc_pr_if0_nocl",
            "rc_pr_fw_2cl",
            "rc_pr_aw_clm",
            "prfwd_N",
            "prfwd_Nc",
            "prfwd_nr",
            "prfwd_dfr",
            "prfwd_out_dfr",
            "prfwd_sep_N",
            "prfwd_sep_nr",
            "prfwd_sep_dfr",
            "rc_pr_vcl_amb",
            "rc_pr_vcl_rng",
            "rc_pr_vcl_all",
            "rc_pr_cl_all",
            "pr_2evce_ok",
            "rc_pr_evce_jk",
            "rc_pr_rob_evce",
            "pr_jk_evce_ok",
            "rc_pr_jk_2emp_cl",
            "pr_aw_clear_ok",
            "pr_2cl_clear_ok",
            "pr_r6_opts_ok",
            "pr_r6_jk_ev_ok",
            "pr_r6_estate_ok",
            "pr_r7_vcl_ok",
            "pr_r7_vce_ok",
            "pr_r8_vcl_ok",
            "pr_r8_vce_ok",
            "prit0_conv",
            "prit0_nr",
            "prit0_se1",
            "prit2_conv",
            "prit2_nr",
            "prit2_se1",
            "rc_pr_aw",
            "rc_pr_fw_cl",
            "rc_lg_j",
            "rc_lg_jac",
            "rc_pr_id_nocl",
        ]))
        .require_matrices(matrices(&[
            "PR_V",
            "PR_VMB",
            "PR_BJK",
            "PRM_V",
            "PRM_BJK",
            "LG_V",
            "LG_BJK",
            "PRC_V",
            "PRC_BJK",
            "PRC_OUTER_VMB",
            "PRPW_V",
            "PRPW_VMB",
            "PRFW_V",
            "PRFW_VMB",
            "PRIW_V",
            "PRIW_VMB",
            "PRIW_BJK",
            "PRIWM_BJK",
            "PRIWC_BJK",
            "PRIWSEP_BJK",
            "PRIWSEPM_BJK",
            "PRGB_V",
            "PRGB_BJK",
            "LGGB_V",
            "PRGBC_V",
            "PRIBN_V",
            "PRD3_V",
            "PRPW_CM_V",
            "PRPW_CM_BJK",
            "PRPW_CMM_V",
            "PRPW_CMM_BJK",
            "LGPW_UM_V",
            "LGPW_UM_BJK",
            "PRFWD_V",
            "PRFWD_BJK",
            "PRFWD_VMB",
            "PRFWD_OUT_VMB",
            "PR_JK_EV_ROB_VMB",
            "PR_JK_2EV_CLM_VMB",
        ]));
    run(&case);
}

#[test]
fn wave2f_m11_discrete_dprobit_clogit_metadata_parity() {
    let _guard = engine_lock();
    let script = r#"
clear all
set obs 120
gen int id = ceil(_n / 4)
gen int t = mod(_n - 1, 4) + 1
xtset id t
gen double x1 = sin(_n * 1.1)
gen double x2 = cos(_n * 0.7)
gen double x3 = sin(_n * 2.3)
gen byte d1 = (x1 > 0)
gen double x_zero = 0
gen double x_dup = x1
gen double x_ti = mod(id, 3) + 1
gen double x_onegrp = (id == 1) * x3
gen double x_midobs = (_n == 2) * 1.0
gen double off = 0.2 * x2 + 0.1
gen byte g3 = mod(_n, 3) + 1
gen byte yb = (0.3 * x1 - 0.4 * x2 + 0.5 * sin(_n * 1.9) > 0)
gen byte y_sep = yb
replace y_sep = 1 if d1 == 1 & x2 > 0.7
gen byte d_sep = (d1 == 1 & x2 > 0.7)
gen byte d_sep_only = (x1 > 0.5)
gen byte y_sep_only = yb
replace y_sep_only = 1 if d_sep_only == 1
gen byte yo = 1 + (0.5 * x1 + 0.5 * sin(_n * 1.7) + 0.4 * cos(_n * 2.9) > -0.25) + (0.5 * x1 + 0.5 * sin(_n * 1.7) + 0.4 * cos(_n * 2.9) > 0.35)
gen int cl = ceil(id / 2)
gen int cl5 = mod(id, 5) + 1
gen int cl3 = mod(id, 3) + 1
gen int cl2 = mod(id, 2) + 1
gen int cl1 = 1
gen int g1 = 1
gen int g2 = (_n > 18) + 1
gen int g3_grp = ceil(_n / 12)
gen double w = 1 + mod(_n, 4) * 0.5
gen double wp_id = 1 + mod(id, 4) * 0.5
gen int fw = 1 + mod(_n, 3)
gen int fw_id = 1 + mod(id, 3)
gen int fw3 = 3
gen int fw1 = 1
matrix M_AT = (0.2, 1)

* ============================================================================
* 1. dprobit exact compact e() return sets, unweighted offbar, [pw] ll scaling,
*    at() -> e(at), error contracts, and estimates store/restore round-trip
* ============================================================================
dprobit yb x1 d1
local scs : e(scalars)
local scs : list sort scs
local mcs : e(macros)
local mcs : list sort mcs
local mts : e(matrices)
local mts : list sort mts
scalar dp_plain_sc_ok = ("`scs'" == "N N_cdf N_cds chi2 df_m ll ll_0 offbar pbar r2_p xbar")
scalar dp_plain_mc_ok = ("`mcs'" == "chi2type cmd cmdline crittype depvar dummy estat_cmd predict properties title vce")
scalar dp_plain_mt_ok = ("`mts'" == "V b dfdx mns rules se_dfdx")
scalar dp_plain_ll = e(ll)
scalar dp_plain_ll0 = e(ll_0)
scalar dp_plain_pbar = e(pbar)
scalar dp_plain_xbar = e(xbar)
matrix DP_DFDX = e(dfdx)
matrix DP_SE = e(se_dfdx)
matrix DP_MNS = e(mns)
estat ic
matrix _IC = r(S)
scalar dp_plain_aic = _IC[1, 5]

dprobit yb x1 d1 [pw=w]
local scs : e(scalars)
local scs : list sort scs
local mts : e(matrices)
local mts : list sort mts
scalar dp_pw_sc_ok = ("`scs'" == "N N_cdf N_cds chi2 df_m ll ll_0 offbar pbar r2_p xbar")
scalar dp_pw_mt_ok = ("`mts'" == "V b dfdx mns rules se_dfdx")
scalar dp_pw_ll = e(ll)
scalar dp_pw_ll0 = e(ll_0)
scalar dp_pw_r2p = e(r2_p)

dprobit yb x1 d1 [pw=w], offset(off) at(M_AT)
local scs : e(scalars)
local scs : list sort scs
scalar dp_pw_off_at_sc_ok = ("`scs'" == "N N_cdf N_cds at chi2 df_m ll offbar pbar xbar")
scalar dp_pw_off_at = e(at)
scalar dp_pw_off_offbar = e(offbar)
scalar dp_pw_off_xbar = e(xbar)
scalar dp_pw_off_ll = e(ll)
matrix DP_PW_OFF_DFDX = e(dfdx)
matrix DP_PW_OFF_SE = e(se_dfdx)
estimates store dp_saved
quietly regress x1 x2
estimates restore dp_saved
local scs_r : e(scalars)
local scs_r : list sort scs_r
local mts_r : e(matrices)
local mts_r : list sort mts_r
scalar dp_restore_ok = ("`scs_r'" == "N N_cdf N_cds at chi2 df_m ll offbar pbar xbar" & "`mts_r'" == "V b dfdx mns rules se_dfdx" & abs(e(at) - dp_pw_off_at) < 1e-12 & abs(e(ll) - dp_pw_off_ll) < 1e-12)
test x1
scalar dp_restore_test_chi2 = r(chi2)

dprobit yb x1 d1 [fw=fw], offset(off) at(M_AT)
scalar dp_fw_off_at = e(at)
scalar dp_fw_off_offbar = e(offbar)
scalar dp_fw_off_xbar = e(xbar)
matrix DP_FW_OFF_DFDX = e(dfdx)

dprobit y_sep x1 d_sep [pw=w], offset(off)
scalar dp_sep_pw_N = e(N)
scalar dp_sep_pw_offbar = e(offbar)
scalar dp_sep_pw_ll = e(ll)

dprobit yb x1 d1, vce(cluster cl)
local scs : e(scalars)
local scs : list sort scs
scalar dp_cl_sc_ok = ("`scs'" == "N N_cdf N_cds N_clust chi2 df_m ll ll_0 offbar pbar r2_p xbar")
scalar dp_cl_nclust = e(N_clust)

dprobit yb x_zero, classic
scalar dp_xzero_classic_rc = _rc
matrix DP_XZ_CL_DFDX = e(dfdx)
matrix DP_XZ_CL_SE = e(se_dfdx)

quietly regress x1 x2
capture dprobit yb x1 d1 [aw=w]
scalar rc_dp_aw = _rc
scalar dp_aw_preserves_e = ("`e(cmd)'" == "regress")
capture dprobit yb x1 d1 [iw=w]
scalar rc_dp_iw = _rc
capture dprobit yb
scalar rc_dp_single = _rc
scalar dp_single_preserves_e = ("`e(cmd)'" == "regress")
capture dprobit yb x1 i.g3
scalar rc_dp_fv = _rc
capture dprobit yb x1 d1, noconstant
scalar rc_dp_nocons = _rc
capture dprobit yb x_zero
scalar rc_dp_xzero = _rc
local mts_xz : e(matrices)
local mts_xz : list sort mts_xz
scalar dp_xzero_state_ok = ("`e(cmd)'" == "dprobit" & "`mts_xz'" == "V b mns rules")
capture dprobit y_sep_only d_sep_only
scalar rc_dp_seponly = _rc

* ============================================================================
* 2. ologit / oprobit / mlogit metadata, e(Cns), e(V_modelbased), offset/consonly
* ============================================================================
ologit yo x1 i.g3 x_dup, vce(robust)
local scs : e(scalars)
local scs : list sort scs
scalar ol_rob_sc_ok = ("`scs'" == "N N_cd chi2 consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eq k_eq_model ll ll_0 noconstant p r2_p rank rc version")
scalar ol_rob_meta_ok = (e(noconstant) == 1 & e(consonly) == 0 & e(k) == 7 & e(k_autoCns) == 2 & e(k_eq) == 3 & e(k_eq_model) == 1 & e(version) == 3)
matrix OL_CNS = e(Cns)
matrix OL_VMB = e(V_modelbased)

ologit yo x_zero
scalar ol_xz_meta_ok = (e(noconstant) == 1 & e(consonly) == 0 & e(k) == 3 & e(k_autoCns) == 1 & e(k_eq) == 3 & e(k_eq_model) == 1 & e(version) == 3)
matrix OL_XZ_CNS = e(Cns)

ologit yo
local scs : e(scalars)
local scs : list sort scs
scalar ol_cons_sc_ok = ("`scs'" == "N N_cd chi2 consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eform k_eq k_eq_model ll ll_0 noconstant p r2_p rank rc version")
scalar ol_cons_meta_ok = (e(noconstant) == 0 & e(consonly) == 1 & e(k_eq) == 2 & e(k_eq_model) == 0 & e(k_eform) == 0 & e(version) == 3)

ologit yo, vce(robust)
local scs : e(scalars)
local scs : list sort scs
scalar ol_cons_rob_sc_ok = ("`scs'" == "N N_cd consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eform k_eq k_eq_model ll ll_0 noconstant r2_p rank rc version")
matrix OL_CONS_VMB = e(V_modelbased)

ologit yo, vce(cluster cl1)
local scs : e(scalars)
local scs : list sort scs
scalar ol_cons_cl1_sc_ok = ("`scs'" == "N N_cd N_clust consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eform k_eq k_eq_model ll ll_0 noconstant r2_p rank rc version" & e(rank) == 0 & e(df_m) == 0)

ologit yo x1, offset(off)
local scs : e(scalars)
local scs : list sort scs
scalar ol_off_sc_ok = ("`scs'" == "N N_cd chi2 consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eq k_eq_model ll noconstant p rank rc version" & "`e(chi2type)'" == "Wald")
scalar ol_off_chi2 = e(chi2)

ologit yo, offset(off)
local scs : e(scalars)
local scs : list sort scs
scalar ol_cons_off_sc_ok = ("`scs'" == "N N_cd consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eform k_eq k_eq_model ll noconstant rank rc version" & "`e(chi2type)'" == "Wald")

oprobit yo x1 i.g3 x_dup, vce(robust)
scalar op_rob_meta_ok = (e(noconstant) == 1 & e(consonly) == 0 & e(k) == 7 & e(k_autoCns) == 2 & e(version) == 3)
matrix OP_CNS = e(Cns)
matrix OP_VMB = e(V_modelbased)

oprobit yo
local scs : e(scalars)
local scs : list sort scs
scalar op_cons_sc_ok = ("`scs'" == "N N_cd chi2 consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eq k_eq_model ll ll_0 noconstant p r2_p rank rc version" & e(noconstant) == 0 & e(consonly) == 1 & e(k_eq) == 2 & e(k_eq_model) == 0 & e(version) == 3)

oprobit yo, offset(off)
local scs : e(scalars)
local scs : list sort scs
scalar op_cons_off_sc_ok = ("`scs'" == "N N_cd consonly converged df_m ic k k_autoCns k_aux k_cat k_dv k_eq k_eq_model ll noconstant rank rc version" & "`e(chi2type)'" == "Wald")

mlogit yo x1 i.g3 x_dup, vce(robust)
scalar ml_rob_meta_ok = (e(consonly) == 0 & e(k) == 12 & e(k_autoCns) == 4 & e(rank) == 8)
matrix ML_CNS = e(Cns)
matrix ML_VMB = e(V_modelbased)

mlogit yo x1 i.g3 x_dup, baseoutcome(1) vce(robust)
matrix ML_VMB_B1 = e(V_modelbased)

mlogit yo x_zero, vce(robust)
local scs : e(scalars)
local scs : list sort scs
scalar ml_xz_rob_ok = ("`scs'" == "N N_cd baseout chi2 consonly converged df_m ibaseout ic k k_autoCns k_dv k_eform k_eq k_eq_base k_eq_model k_out ll ll_0 noconstant p r2_p rank rc" & e(consonly) == 0 & e(k_autoCns) == 2 & missing(e(chi2)))

mlogit yo, vce(robust)
local scs : e(scalars)
local scs : list sort scs
scalar ml_cons_rob_ok = ("`scs'" == "N N_cd baseout consonly converged df_m ibaseout ic k k_autoCns k_dv k_eform k_eq k_eq_base k_eq_model k_out ll ll_0 noconstant r2_p rank rc" & e(consonly) == 1)

* ============================================================================
* 3. clogit & xtlogit, fe metadata, small-cluster rank, e(Cns), e(V_modelbased),
*    empty-RHS compact scalars, and 1-cluster / 1-group r(504) & r(102)
* ============================================================================
clogit yb x1 x2 x3, group(id) vce(cluster cl2)
local scs : e(scalars)
local scs : list sort scs
scalar clg_cl2_sc_ok = ("`scs'" == "N N_clust N_drop N_group_drop chi2 consonly converged df_m ic k k_autoCns k_dv k_eq k_eq_model ll ll_0 noconstant p r2_p rank rc")
scalar clg_cl2_meta_ok = (e(rank) == 3 & e(df_m) == 1 & missing(e(chi2)) & e(k) == 3 & e(k_autoCns) == 0 & e(noconstant) == 1 & e(consonly) == 0 & "`e(crittype)'" == "log pseudolikelihood")
matrix CLG_CL2_VMB = e(V_modelbased)

clogit yb x1 i.g3 x_ti x_dup, group(id) vce(robust)
scalar clg_cns_meta_ok = (e(k) == 6 & e(k_autoCns) == 3 & e(rank) == 3 & e(noconstant) == 1 & e(consonly) == 0 & "`e(crittype)'" == "log pseudolikelihood")
matrix CLG_CNS = e(Cns)
matrix CLG_VMB = e(V_modelbased)

clogit yb x1 x2 [pw=wp_id], group(id)
scalar clg_pw_meta_ok = (e(k) == 2 & e(k_autoCns) == 0 & e(noconstant) == 1 & e(consonly) == 0 & "`e(crittype)'" == "log pseudolikelihood")
matrix CLG_PW_VMB = e(V_modelbased)

clogit yb, group(id)
local scs : e(scalars)
local scs : list sort scs
scalar clg_empty_sc_ok = ("`scs'" == "N chi2 df_m ll ll_0 r2_p" & "`e(chi2type)'" == "LR" & e(df_m) == 0 & abs(e(chi2)) < 1e-10 & abs(e(r2_p)) < 1e-10)
scalar clg_empty_ll = e(ll)

clogit yb, group(id) offset(off)
local scs : e(scalars)
local scs : list sort scs
scalar clg_empty_off_ok = ("`scs'" == "N chi2 df_m ll ll_0 r2_p" & abs(e(ll) - e(ll_0)) < 1e-12)
scalar clg_empty_off_ll = e(ll)

clogit yb, group(id) vce(cluster cl1)
scalar clg_empty_cl1_rc = _rc

clogit yb x1 [fw=fw3] if _n <= 36, group(g1) vce(robust)
matrix _VFW3 = e(V)
scalar clg_g1_fw3_ok = (e(N) == 108 & e(rank) == 1 & e(df_m) == 0 & missing(e(chi2)) & missing(e(p)) & abs(_VFW3[1,1]) < 1e-12)

capture clogit yb x1 x2, group(id) vce(cluster cl1)
scalar rc_clg_cl1 = _rc
capture clogit yb x_zero, group(id) vce(cluster cl1)
scalar rc_clg_xz_cl1 = _rc
capture clogit yb x1 if _n <= 36, group(g1) vce(robust)
scalar rc_clg_g1_rob = _rc
capture clogit yb x_zero if _n <= 36, group(g1) vce(robust)
scalar rc_clg_xz_g1_rob = _rc
capture clogit yb x1 [fw=fw1] if _n <= 36, group(g1) vce(robust)
scalar rc_clg_g1_fw1 = _rc

xtlogit yb x1 i.g3 x_ti x_dup, fe
local scs : e(scalars)
local scs : list sort scs
scalar xtl_cns_ok = (e(k) == 6 & e(k_autoCns) == 3 & e(rank) == 3 & e(noconstant) == 1 & e(consonly) == 0 & "`e(crittype)'" == "log likelihood")
matrix XTL_CNS = e(Cns)

xtlogit yb x1 x2, fe offset(off)
scalar xtl_off_ok = (e(k) == 2 & e(k_autoCns) == 0 & e(noconstant) == 1 & e(consonly) == 0 & "`e(crittype)'" == "log likelihood")
scalar xtl_off_ll = e(ll)

capture xtlogit yb x1 x2, fe vce(cluster cl)
scalar rc_xtl_cl = _rc

capture xtlogit yb, fe
scalar rc_xtl_empty = _rc

* ============================================================================
* 4. R2 additions: clogit OPG/robust rank & 1-group guards, empty-RHS macros,
*    xtlogit [pw] / 0-obs empty-RHS, clogit error e() state, dprobit at()
*    missing/_cons/errors, replay options, pruned b/V & cluster() vce,
*    version 10 Cns/V_modelbased suppression, and P3-1 ic / ml_method
* ============================================================================
* [P1-1] clogit vce(opg) rank-deficient & 1-group zero covariance
clogit yb x1 x2 x3 if _n <= 36, group(g2) vce(opg)
scalar r2_clg_opg_g2_ok = (e(rank) == 1 & e(df_m) == 1)
scalar r2_clg_opg_g2_p = e(p)

clogit yb x1 if _n <= 36, group(g1) vce(opg)
matrix _VOPG1 = e(V)
scalar r2_clg_opg_g1_ok = (abs(_VOPG1[1,1]) < 1e-12 & e(rank) == 0 & e(df_m) == 0 & missing(e(p)))

clogit yb x1 [fw=fw3] if _n <= 36, group(g1) vce(opg)
matrix _VOPG1F = e(V)
scalar r2_clg_opg_g1f_ok = (abs(_VOPG1F[1,1]) < 1e-12 & e(rank) == 0 & e(df_m) == 0 & missing(e(p)))

* [P1-2] clogit vce(robust) suppresses Wald chi2/p when G - 1 < px (incl. [fw])
clogit yb x1 x2 x3 if _n <= 36, group(g2) vce(robust)
scalar r2_clg_rob_g2_ok = (e(rank) == 3 & e(df_m) == 1 & missing(e(chi2)) & missing(e(p)))

clogit yb x1 x2 x3 [fw=fw3] if _n <= 36, group(g2) vce(robust)
scalar r2_clg_rob_g2f_ok = (e(rank) == 3 & e(df_m) == 1 & missing(e(chi2)) & missing(e(p)))

clogit yb x1 x2 x3 if _n <= 36, group(g3_grp) vce(robust)
scalar r2_clg_rob_g3_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

clogit yb x1 x2 if _n <= 36, group(g3_grp) vce(robust)
scalar r2_clg_rob_g3_full_chi2 = e(chi2)

* [P1-3] dprobit at() missing propagation, _cons != 1 r(598), and error-path e() state
matrix M_MISS1 = (., 1)
dprobit yb x1 d1, at(M_MISS1)
matrix _DM1 = e(dfdx)
matrix _SM1 = e(se_dfdx)
scalar r2_dp_miss1_ok = (missing(e(at)) & missing(_DM1[1,1]) & missing(_DM1[1,2]) & missing(_SM1[1,1]) & missing(_SM1[1,2]))

matrix M_MISS2 = (0.2, .)
dprobit yb x1 d1, at(M_MISS2)
matrix _DM2 = e(dfdx)
matrix _SM2 = e(se_dfdx)
scalar r2_dp_miss2_ok = (missing(e(at)) & missing(_DM2[1,1]) & missing(_DM2[1,2]) & missing(_SM2[1,1]) & !missing(_SM2[1,2]))
scalar r2_dp_miss2_se2 = _SM2[1,2]

matrix M_C5 = (0.2, 1, 5.0)
capture dprobit yb x1 d1, at(M_C5)
local mts_c5 : e(matrices)
local mts_c5 : list sort mts_c5
scalar r2_dp_c5_ok = (_rc == 598 & "`e(cmd)'" == "dprobit" & "`mts_c5'" == "V b mns rules")

matrix M_MISS_C = (0.2, 1, .)
capture dprobit yb x1 d1, at(M_MISS_C)
scalar rc_r2_dp_missc = _rc

matrix M_COL = (0.2 \ 1)
capture dprobit yb x1 d1, at(M_COL)
local mts_col : e(matrices)
local mts_col : list sort mts_col
scalar r2_dp_col_ok = (_rc == 503 & "`e(cmd)'" == "dprobit" & "`mts_col'" == "V b mns rules")

matrix M_WRONG = (1, 2, 3, 4, 5)
capture dprobit yb x1 d1, at(M_WRONG)
local mts_wr : e(matrices)
local mts_wr : list sort mts_wr
scalar r2_dp_wrong_ok = (_rc == 503 & "`e(cmd)'" == "dprobit" & "`mts_wr'" == "V b mns rules")

quietly regress x1 x2
capture dprobit yb x1 d1, at(NO_SUCH_MAT)
scalar r2_dp_nomat_ok = (_rc == 111 & "`e(cmd)'" == "regress")

* [P1-4] dprobit replay with level(), classic, at(), and invalid option rejection
quietly dprobit yb x1 d1, at(M_AT)
scalar r2_dp_at_d1 = el(e(dfdx), 1, 1)
dprobit, level(90)
scalar r2_dp_rep_l90_d1 = el(e(dfdx), 1, 1)
scalar r2_dp_rep_l90_ok = (!missing(e(at)) & abs(r2_dp_rep_l90_d1 - r2_dp_at_d1) > 1e-6)
dprobit, classic
scalar r2_dp_rep_cl_ok = (colsof(e(dfdx)) == 3)
dprobit, at(M_AT)
scalar r2_dp_rep_at_ok = (colsof(e(dfdx)) == 2 & abs(el(e(dfdx), 1, 1) - r2_dp_at_d1) < 1e-12)
capture dprobit, robust
scalar rc_r2_dp_rep_rob = _rc
capture dprobit, at(M_WRONG)
local mts_rw : e(matrices)
local mts_rw : list sort mts_rw
scalar r2_dp_rep_wr_ok = (_rc == 503 & "`mts_rw'" == "V b dfdx mns rules se_dfdx")

* [P2-1] dprobit strips depvar: eq prefix, drops omitted cols from b/V, cluster() -> vce="robust"
dprobit yb x1 x_dup d1
matrix _DB = e(b)
matrix _DV = e(V)
scalar r2_dp_pruned_ok = (colsof(_DB) == 3 & "`: colfullnames _DB'" == "x1 d1 _cons" & "`: colfullnames _DV'" == "x1 d1 _cons")
predict double r2_dp_p
quietly summarize r2_dp_p
scalar r2_dp_pred_mean = r(mean)

dprobit yb x1 d1, cluster(cl)
scalar r2_dp_leg_cl_ok = ("`e(vce)'" == "robust" & "`e(clustvar)'" == "cl")
dprobit yb x1 d1, vce(cluster cl)
scalar r2_dp_vce_cl_ok = ("`e(vce)'" == "cluster" & "`e(clustvar)'" == "cl")

* [P2-2] empty-RHS clogit compact macros & [pw] -> wtype="iweight"
clogit yb, group(id)
local mcs_e0 : e(macros)
local mcs_e0 : list sort mcs_e0
scalar r2_clg_emp_mc_ok = ("`mcs_e0'" == "chi2type cmd cmdline crittype depvar group predict properties")

clogit yb [pw=wp_id], group(id)
local mcs_epw : e(macros)
local mcs_epw : list sort mcs_epw
scalar r2_clg_emp_pw_ok = ("`mcs_epw'" == "chi2type cmd cmdline crittype depvar group predict properties wexp wtype" & "`e(wtype)'" == "iweight" & "`e(crittype)'" == "log pseudolikelihood")

* [P2-3] xtlogit, fe rejects [pw]/[aw]/[fw] with r(101) and empty RHS before r(2000)
capture xtlogit yb x1 x2 [pw=wp_id], fe
scalar rc_r2_xtl_pw = _rc
capture xtlogit yb [pw=wp_id], fe
scalar rc_r2_xtl_emp_pw = _rc
capture xtlogit yb if _n > 999, fe
scalar rc_r2_xtl_emp0 = _rc

* [P2-4] clogit r(504) clears prior regress e(), while r(459) nonest preserves it
quietly regress x1 x2
capture clogit yb x1 x2, group(id) vce(cluster cl1)
scalar r2_clg_504_clr_ok = (_rc == 504 & "`e(cmd)'" != "regress")
quietly regress x1 x2
capture clogit yb x1 x2, group(id) vce(cluster t)
scalar r2_clg_459_keep_ok = (_rc == 459 & "`e(cmd)'" == "regress")

* [P2-5] version 10 suppresses modern Cns / V_modelbased
version 10: mlogit yo x1 x_dup, vce(robust)
local mt_v10m : e(matrices)
local mt_v10m : list sort mt_v10m
scalar r2_v10_ml_ok = ("`mt_v10m'" == "V b out")

version 10: ologit yo x1 x_dup, vce(robust)
local mt_v10o : e(matrices)
local mt_v10o : list sort mt_v10o
matrix _BV10O = e(b)
scalar r2_v10_ol_ok = ("`mt_v10o'" == "V b cat" & e(version) == 2 & "`: colfullnames _BV10O'" == "yo:x1 cut1:_cons cut2:_cons")
scalar r3_v10_ol_cut1 = [cut1]_b[_cons]
predict double r3_v10_p1 r3_v10_p2 r3_v10_p3
quietly summarize r3_v10_p1
scalar r3_v10_ol_pred_mean = r(mean)

version 10: oprobit yo x1 x_dup, vce(robust)
matrix _BV10OP = e(b)
scalar r3_v10_op_ok = (e(version) == 2 & "`: colfullnames _BV10OP'" == "yo:x1 cut1:_cons cut2:_cons")

version 10: clogit yb x1 x_dup, group(id) vce(robust)
matrix _BV10C = e(b)
local mt_v10c : e(matrices)
local mt_v10c : list sort mt_v10c
capture confirm matrix e(Cns)
local has_v10c_cns = (_rc == 0)
capture confirm matrix e(V_modelbased)
local has_v10c_vmb = (_rc == 0)
scalar r3_v10_clg_ok = ("`: colfullnames _BV10C'" == "yb:x1" & e(k) == 1 & `has_v10c_cns' == 0 & `has_v10c_vmb' == 1)

version 10: clogit yb x_zero, group(id) vce(robust)
local sc_v10cz : e(scalars)
local sc_v10cz : list sort sc_v10cz
local mt_v10cz : e(matrices)
local mt_v10cz : list sort mt_v10cz
scalar r3_v10_clg_xz_ok = ("`sc_v10cz'" == "N chi2 df_m ll ll_0 r2_p" & "`mt_v10cz'" == "V b")

* [P3-1] ic = -1 on 0-free-param fits & ml_method = "e2" under robust/cluster/pw
ologit yo x1 x2, vce(robust)
scalar r2_ol_mlm_ok = ("`e(ml_method)'" == "e2")
mlogit yo x_zero, noconstant
scalar r2_ml_ic_neg1_ok = (e(ic) == -1)
clogit yb x_zero, group(id)
scalar r2_clg_ic_neg1_ok = (e(ic) == -1 & "`e(ml_method)'" == "e2")
xtlogit yb x_zero, fe
scalar r2_xtl_ic_neg1_ok = (e(ic) == -1 & "`e(ml_method)'" == "e2")

* ============================================================================
* 5. R3 additions: clogit OPG G == px, rank-deficient V under G-1 >= px and
*    robust discrete singleton dummies, dprobit weight-after-if/in & [w=fw] &
*    cla/nocon, xtlogit weight-after-if, and mlogit q==0 sandwich r(2000)
* ============================================================================
* [R2-P1-1] clogit OPG when G == px (with & without collinear column)
clogit yb x1 x2 if _n <= 36, group(g2) vce(opg)
matrix _VOPG22 = e(V)
scalar r3_clg_opg_g22_ok = (e(rank) == 1 & e(df_m) == 1 & abs(_VOPG22[1,1]) < 1e-12)
scalar r3_clg_opg_g22_v22 = _VOPG22[2,2]
scalar r3_clg_opg_g22_p = e(p)

clogit yb x1 x_dup x2 if _n <= 36, group(g2) vce(opg)
matrix _VOPG22D = e(V)
scalar r3_clg_opg_g22d_ok = (e(rank) == 1 & e(df_m) == 1 & abs(_VOPG22D[1,1]) < 1e-12 & abs(_VOPG22D[3,3] - r3_clg_opg_g22_v22) < 1e-10)

* [R2-P1-2] rank-deficient V with G-1 >= px (clogit) and vce(robust) (ologit/oprobit/mlogit)
clogit yb x1 x2 x_onegrp, group(id) vce(robust)
scalar r3_clg_onegrp_rob_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

clogit yb x1 x2 x_onegrp, group(id) vce(cluster cl5)
scalar r3_clg_onegrp_cl5_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

clogit yb x1 x2 x_onegrp [pw=wp_id], group(id)
scalar r3_clg_onegrp_pw_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

gen byte yo_mid = yo
replace yo_mid = 2 in 2
ologit yo_mid x1 x2 x_midobs, vce(robust)
scalar r3_ol_midobs_ok = (e(rank) == 4 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

oprobit yo_mid x1 x2 x_midobs, vce(robust)
scalar r3_op_midobs_ok = (e(rank) == 4 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

mlogit yo_mid x1 x2 x_midobs, vce(robust)
scalar r3_ml_midobs_ok = (e(rank) == 7 & e(df_m) == 5 & missing(e(chi2)) & missing(e(p)))

mlogit yo_mid x1 x2 x_midobs, noconstant vce(robust)
scalar r3_ml_midobs_nc_ok = (e(rank) == 5 & e(df_m) == 5 & missing(e(chi2)) & missing(e(p)))

* [R2-P1-3] dprobit weight-after-if/in, bare [w=fw], cla..classi, nocon
quietly regress x1 x2
capture dprobit yb x1 d1 if _n <= 80 [iw=w]
scalar r3_dp_if_iw_ok = (_rc == 101 & "`e(cmd)'" == "regress")
capture dprobit yb x1 d1 in 1/80 [iw=w]
scalar rc_r3_dp_in_iw = _rc
capture dprobit yb x1 d1 in 1/80 [aw=w]
scalar rc_r3_dp_in_aw = _rc
dprobit yb x1 d1 [w=fw]
scalar r3_dp_bare_w_ok = ("`e(wtype)'" == "fweight")
scalar r3_dp_bare_w_ll = e(ll)
dprobit yb x1 d1, clas
scalar r3_dp_clas_ok = (colsof(e(dfdx)) == 3)
dprobit, cla
scalar r3_dp_rep_cla_ok = (colsof(e(dfdx)) == 3)
capture dprobit, cl
scalar rc_r3_dp_rep_cl = _rc
capture dprobit yb x1 d1, nocon
scalar rc_r3_dp_nocon = _rc

* [R2-P2-1] xtlogit, fe weight-after-if/in precedence (r(101) before r(102))
capture xtlogit yb if _n > 999 [pw=wp_id], fe
scalar rc_r3_xtl_if_pw = _rc
capture xtlogit yb in 1/80 [aw=wp_id], fe
scalar rc_r3_xtl_in_aw = _rc

* [R2-P2-2] mlogit q==0 under sandwich VCE clears e() & returns r(2000), OIM [fw]/[iw] succeeds
mlogit yo x_zero [fw=fw], noconstant
scalar r3_ml_q0_fw_ok = (e(ic) == -1)
mlogit yo x_zero [iw=w], noconstant
scalar r3_ml_q0_iw_ok = (e(ic) == -1)
quietly regress x1 x2
capture mlogit yo x_zero, noconstant vce(robust)
scalar r3_ml_q0_rob_ok = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress x1 x2
capture mlogit yo x_zero, noconstant vce(cluster cl5)
scalar r3_ml_q0_cl_ok = (_rc == 2000 & "`e(cmd)'" == "")
quietly regress x1 x2
capture mlogit yo x_zero [pw=w], noconstant
scalar r3_ml_q0_pw_ok = (_rc == 2000 & "`e(cmd)'" == "")

* ============================================================================
* 6. R4 addition ([R3-P1-1]): clogit single-group-varying predictor with T=5 / T=6
*    groups where maximize_damped gradient noise exceeds sym_ginv 1e-12 cutoff
* ============================================================================
gen int id5 = ceil(_n / 5)
gen int cl5_t5 = mod(id5, 5) + 1
gen double wp_id5 = 0.5 + mod(id5, 4) * 0.4
gen double z1_t5 = sin(_n * 0.7) + 0.3 * cos(_n * 1.3)
gen double z2_t5 = cos(_n * 1.1) - 0.2 * sin(_n * 0.5)
gen double z3_t5 = sin(_n * 2.3) * cos(_n * 0.9)
gen double x_onegrp5 = (id5 == 1) * z3_t5
gen byte yb_t5 = (0.3 * z1_t5 - 0.4 * z2_t5 + 0.5 * sin(_n * 1.9) > 0)

clogit yb_t5 z1_t5 z2_t5 x_onegrp5, group(id5) vce(robust)
scalar r4_clg_t5_rob_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

clogit yb_t5 z1_t5 z2_t5 x_onegrp5, group(id5) vce(cluster cl5_t5)
scalar r4_clg_t5_cl5_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

clogit yb_t5 z1_t5 z2_t5 x_onegrp5 [pw=wp_id5], group(id5)
scalar r4_clg_t5_pw_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))

gen int id6 = ceil(_n / 6)
gen double wp_id6 = 0.5 + mod(id6, 4) * 0.4
gen double x_onegrp6 = (id6 == 1) * z3_t5
clogit yb_t5 z1_t5 z2_t5 x_onegrp6 [pw=wp_id6], group(id6)
scalar r4_clg_t6_pw_ok = (e(rank) == 3 & e(df_m) == 2 & missing(e(chi2)) & missing(e(p)))
"#;
    let case = DiffCase::new("wave2f_m11_discrete_dprobit_clogit_metadata", script)
        .require_scalars(scalars(&[
            "dp_plain_sc_ok",
            "dp_plain_mc_ok",
            "dp_plain_mt_ok",
            "dp_plain_ll",
            "dp_plain_ll0",
            "dp_plain_pbar",
            "dp_plain_xbar",
            "dp_plain_aic",
            "dp_pw_sc_ok",
            "dp_pw_mt_ok",
            "dp_pw_ll",
            "dp_pw_ll0",
            "dp_pw_r2p",
            "dp_pw_off_at_sc_ok",
            "dp_pw_off_at",
            "dp_pw_off_offbar",
            "dp_pw_off_xbar",
            "dp_pw_off_ll",
            "dp_restore_ok",
            "dp_restore_test_chi2",
            "dp_fw_off_at",
            "dp_fw_off_offbar",
            "dp_fw_off_xbar",
            "dp_sep_pw_N",
            "dp_sep_pw_offbar",
            "dp_sep_pw_ll",
            "dp_cl_sc_ok",
            "dp_cl_nclust",
            "dp_xzero_classic_rc",
            "rc_dp_aw",
            "dp_aw_preserves_e",
            "rc_dp_iw",
            "rc_dp_single",
            "dp_single_preserves_e",
            "rc_dp_fv",
            "rc_dp_nocons",
            "rc_dp_xzero",
            "dp_xzero_state_ok",
            "rc_dp_seponly",
            "ol_rob_sc_ok",
            "ol_rob_meta_ok",
            "ol_xz_meta_ok",
            "ol_cons_sc_ok",
            "ol_cons_meta_ok",
            "ol_cons_rob_sc_ok",
            "ol_cons_cl1_sc_ok",
            "ol_off_sc_ok",
            "ol_off_chi2",
            "ol_cons_off_sc_ok",
            "op_rob_meta_ok",
            "op_cons_sc_ok",
            "op_cons_off_sc_ok",
            "ml_rob_meta_ok",
            "ml_xz_rob_ok",
            "ml_cons_rob_ok",
            "clg_cl2_sc_ok",
            "clg_cl2_meta_ok",
            "clg_cns_meta_ok",
            "clg_pw_meta_ok",
            "clg_empty_sc_ok",
            "clg_empty_ll",
            "clg_empty_off_ok",
            "clg_empty_off_ll",
            "clg_empty_cl1_rc",
            "clg_g1_fw3_ok",
            "rc_clg_cl1",
            "rc_clg_xz_cl1",
            "rc_clg_g1_rob",
            "rc_clg_xz_g1_rob",
            "rc_clg_g1_fw1",
            "xtl_cns_ok",
            "xtl_off_ok",
            "xtl_off_ll",
            "rc_xtl_cl",
            "rc_xtl_empty",
            "r2_clg_opg_g2_ok",
            "r2_clg_opg_g2_p",
            "r2_clg_opg_g1_ok",
            "r2_clg_opg_g1f_ok",
            "r2_clg_rob_g2_ok",
            "r2_clg_rob_g2f_ok",
            "r2_clg_rob_g3_ok",
            "r2_clg_rob_g3_full_chi2",
            "r2_dp_miss1_ok",
            "r2_dp_miss2_ok",
            "r2_dp_miss2_se2",
            "r2_dp_c5_ok",
            "rc_r2_dp_missc",
            "r2_dp_col_ok",
            "r2_dp_wrong_ok",
            "r2_dp_nomat_ok",
            "r2_dp_at_d1",
            "r2_dp_rep_l90_d1",
            "r2_dp_rep_l90_ok",
            "r2_dp_rep_cl_ok",
            "r2_dp_rep_at_ok",
            "rc_r2_dp_rep_rob",
            "r2_dp_rep_wr_ok",
            "r2_dp_pruned_ok",
            "r2_dp_pred_mean",
            "r2_dp_leg_cl_ok",
            "r2_dp_vce_cl_ok",
            "r2_clg_emp_mc_ok",
            "r2_clg_emp_pw_ok",
            "rc_r2_xtl_pw",
            "rc_r2_xtl_emp_pw",
            "rc_r2_xtl_emp0",
            "r2_clg_504_clr_ok",
            "r2_clg_459_keep_ok",
            "r2_v10_ml_ok",
            "r2_v10_ol_ok",
            "r3_v10_ol_cut1",
            "r3_v10_ol_pred_mean",
            "r3_v10_op_ok",
            "r3_v10_clg_ok",
            "r3_v10_clg_xz_ok",
            "r2_ol_mlm_ok",
            "r2_ml_ic_neg1_ok",
            "r2_clg_ic_neg1_ok",
            "r2_xtl_ic_neg1_ok",
            "r3_clg_opg_g22_ok",
            "r3_clg_opg_g22_v22",
            "r3_clg_opg_g22_p",
            "r3_clg_opg_g22d_ok",
            "r3_clg_onegrp_rob_ok",
            "r3_clg_onegrp_cl5_ok",
            "r3_clg_onegrp_pw_ok",
            "r3_ol_midobs_ok",
            "r3_op_midobs_ok",
            "r3_ml_midobs_ok",
            "r3_ml_midobs_nc_ok",
            "r3_dp_if_iw_ok",
            "rc_r3_dp_in_iw",
            "rc_r3_dp_in_aw",
            "r3_dp_bare_w_ok",
            "r3_dp_bare_w_ll",
            "r3_dp_clas_ok",
            "r3_dp_rep_cla_ok",
            "rc_r3_dp_rep_cl",
            "rc_r3_dp_nocon",
            "rc_r3_xtl_if_pw",
            "rc_r3_xtl_in_aw",
            "r3_ml_q0_fw_ok",
            "r3_ml_q0_iw_ok",
            "r3_ml_q0_rob_ok",
            "r3_ml_q0_cl_ok",
            "r3_ml_q0_pw_ok",
            "r4_clg_t5_rob_ok",
            "r4_clg_t5_cl5_ok",
            "r4_clg_t5_pw_ok",
            "r4_clg_t6_pw_ok",
        ]))
        .require_matrices(matrices(&[
            "DP_DFDX",
            "DP_SE",
            "DP_MNS",
            "DP_PW_OFF_DFDX",
            "DP_PW_OFF_SE",
            "DP_FW_OFF_DFDX",
            "DP_XZ_CL_DFDX",
            "DP_XZ_CL_SE",
            "OL_CNS",
            "OL_VMB",
            "OL_XZ_CNS",
            "OL_CONS_VMB",
            "OP_CNS",
            "OP_VMB",
            "ML_CNS",
            "ML_VMB",
            "ML_VMB_B1",
            "CLG_CL2_VMB",
            "CLG_CNS",
            "CLG_VMB",
            "CLG_PW_VMB",
            "XTL_CNS",
        ]));
    run(&case);
}

/// Data and helper of the M12 `xtreg` cases. `m12 tag` saves everything the current estimates post
/// as `tag_s` (scalars, columns named after them), `tag_m` (hashed macros), `tag_b` and `tag_V`.
/// Only the data signature that `fe` posts is left out: Rustata does not post it.
const M12_SETUP: &str = r#"
clear all
set obs 200
gen int id = ceil(_n / 5)
gen int t = mod(_n - 1, 5) + 1
xtset id t
gen double u = sin(id * 2.7)
gen double x1 = cos(_n * 1.3) + 0.3 * u
gen double x2 = sin(_n * 0.9)
gen double e = 1.1 * sin(_n * 3.7) + 0.4 * cos(_n * 5.3)
gen double y = 1 + 0.5 * x1 + u + e
egen double ebar = mean(e), by(id)
gen double y0 = 1 + 0.5 * x1 + e - ebar
gen byte g = mod(id, 4) + 1
gen byte h = mod(_n * 7 + id, 3) + 2
gen byte keepu = !(mod(id, 4) == 0 & t > 3) & !(id == 7 & t > 1)
gen byte cl = mod(id, 8)
gen byte cl3 = mod(id, 3)
gen byte clm = cond(id <= 3, ., cl)
gen byte clmix = cond(t == 1, ., cl)
gen str2 scl = "c" + string(cl)
gen double xc = cond(keepu, 2 * x1, x2)
gen byte g2 = g == 2
gen double w = 1 + mod(id, 3)
gen byte yb = y > 1
gen double yexact = 1 + 2 * x1
gen int yr = 2000 + t
gen double yr2 = yr^2
gen double yr3 = yr^3
gen double inc = 50000 * exp(sin(_n * 0.77))
gen double inc2 = inc^2
gen double z4 = 4000 * x1 + x2
gen double z6 = 1e6 * x1 + x2
gen byte late = id > 20
egen double xm = mean(x1), by(id)
gen double xw = x1 - xm
gen double ysum = x1 + x2
gen double yc = 1e5 / 3
gen byte yt = t == 3
gen double yid = id
gen double ylev = 1e8 + e
gen double ytiny = 1e-6 * y
gen double yhc = 1 + x1 + 8 * u + 0.3 * e
gen byte clm2 = cond(g == 2, ., cl)
gen double iwf = cond(id < 20, 3, 0.25)
gen double iwt = 0.01
gen byte cln = mod(_n, 7)
gen double big = 100 * x1 + u
gen double xlate = x1 + late * e
gen double iwe = cond(late, 1, 1e10)
gen double ylv1 = 2000 + 0.04 * e
gen double ylv2 = 2000 + 0.2 * e
capture program drop m12
program define m12
    args tag
    local skip datasignature datasignaturevars
    foreach kind in scalars macros {
        local names : e(`kind')
        local names : list names - skip
        local names : list sort names
        local k : word count `names'
        matrix M = J(1, `k', .)
        matrix colnames M = `names'
        forvalues i = 1/`k' {
            local n : word `i' of `names'
            if "`kind'" == "scalars" matrix M[1, `i'] = e(`n')
            else {
                mata: st_local("hash", strofreal(hash1(st_global("e(`n')"), 1000003), "%12.0f"))
                matrix M[1, `i'] = `hash'
            }
        }
        matrix `tag'_`=substr("`kind'", 1, 1)' = M
    }
    matrix `tag'_b = e(b)
    matrix `tag'_V = e(V)
end
"#;

/// One M12 case: each `(tag, command)` is estimated and captured, each `rcs` command only posts
/// its return code, and `extra` (a script and the matrices it leaves) runs last.
fn run_m12(name: &str, models: &[(&str, &str)], rcs: &[(&str, &str)], extra: (&str, &[&str])) {
    let _guard = engine_lock();
    let mut script = M12_SETUP.to_string();
    let mut mats = Vec::new();
    for (tag, command) in models {
        script += &format!("{command}\nm12 {tag}\n");
        mats.extend(["s", "m", "b", "V"].map(|part| format!("{tag}_{part}")));
    }
    let mut keys = Vec::new();
    for (tag, command) in rcs {
        script += &format!("capture {command}\nscalar {tag} = _rc\n");
        keys.push(scalar_key::scalar(tag));
    }
    script += extra.0;
    mats.extend(matrices(extra.1));
    run(&DiffCase::new(name, script)
        .require_scalars(keys)
        .require_matrices(mats));
}

#[test]
fn wave2f_m12_xtreg_re_be_metadata_parity() {
    run_m12(
        "wave2f_m12_xtreg_re_be_metadata",
        &[
            ("re1", "xtreg y x1 x2, re"),
            ("re2", "xtreg y x1 x2, re vce(cluster cl)"),
            ("re3", "xtreg y x1 x2 i.h, re vce(robust)"),
            ("re4", "xtreg y x1 x2 if keepu, re theta"),
            ("re5", "xtreg y x1 x2 if keepu, re sa cluster(scl)"),
            ("re6", "xtreg y x1 x2 i.h i.g, re vce(cluster cl3)"),
            ("re7", "xtreg y x1, re vce(cluster clm)"),
            ("re8", "xtreg y, re"),
            // Levels and base come from the data without `if`; collinearity that only the sample
            // has is resolved by norm with `_cons` last.
            ("re9", "xtreg y x1 i.g if g != 2, re"),
            ("re10", "xtreg y x1 ib2.g if g != 3, re"),
            ("re11", "xtreg y x1 xc if keepu, re"),
            ("re12", "xtreg y x1 g2 if g == 2, re"),
            ("re13", "xtreg y x1 g2 x2 if g == 2, re vce(robust)"),
            ("re14", "bysort late (id t): xtreg y x1 i.g, re"),
            // The first check works on raw sums of squares, and tiny variances lower the ranks.
            ("re15", "xtreg y x1 yr yr2, re"),
            ("re16", "xtreg y x1 yr3, re"),
            ("re17", "xtreg y inc inc2, re vce(robust)"),
            ("be1", "xtreg y x1 x2, be"),
            ("be2", "xtreg y x1 x2 if keepu, be"),
            ("be3", "xtreg y x1 x2 if keepu, be wls"),
            ("be4", "xtreg y x1 x2 i.g, be vce(conventional)"),
            ("be5", "xtreg y, be"),
            ("be6", "xtreg y x1 x2 if id <= 3, be"),
            ("be7", "xtreg y x1 yr3 if keepu, be"),
        ],
        &[
            ("rc_re_mix", "xtreg y x1, re vce(cluster clmix)"),
            ("rc_re_one", "xtreg y x1 if id == 1, re"),
            ("rc_be_rob", "xtreg y x1, be vce(robust)"),
        ],
        (
            "xtreg y x1 x2 if keepu, re\nmatrix RE4_TH = e(theta)\nxtreg y x1 x2, be\n\
             predict double be_xb, xb\nmkmat be_xb in 1/5, matrix(BE_XB)\n",
            &["RE4_TH", "BE_XB"],
        ),
    );
}

#[test]
fn wave2f_m12_xtreg_mle_and_estat_ic_parity() {
    run_m12(
        "wave2f_m12_xtreg_mle_estat_ic",
        &[
            ("ml1", "xtreg y x1 x2, mle"),
            ("ml2", "xtreg y x1 x2 if keepu, mle vce(robust)"),
            ("ml3", "xtreg y x1 i.h, mle vce(cluster cl)"),
            ("ml4", "xtreg y x1 x2 i.h i.g, mle vce(cluster cl3)"),
            ("ml5", "xtreg y x1, mle vce(cluster clm)"),
            // A start of `sigma_u = 0` stays there.
            ("ml6", "xtreg y0 x1 x2, mle"),
            ("ml7", "xtreg y0 x1 x2, mle vce(robust)"),
            ("ml8", "xtreg y x1 x2, mle iterate(0)"),
            ("ml9", "xtreg y x1 x2 if keepu, mle iterate(1)"),
            ("ml10", "xtreg y x1 x2 [iw=w], mle"),
            ("ml11", "xtreg y, mle"),
            ("ml12", "xtreg y x1 x2, mle noconstant"),
            ("ml13", "xtreg y x1 g2 xc if keepu, mle"),
            ("ml14", "xtreg y inc inc2, mle"),
        ],
        &[
            ("rc_ml_exact", "xtreg yexact x1, mle"),
            ("rc_ml_empty", "xtreg y, mle noconstant"),
            ("rc_ml_mix", "xtreg y x1, mle vce(cluster clmix)"),
        ],
        (
            "xtreg y x1 x2, mle\nestat ic\nmatrix IC_MLE = r(S)\n\
             clogit yb, group(id)\nestat ic\nmatrix IC_CLG = r(S)\n\
             clogit yb, group(id) vce(cluster cl)\nestat ic, n(10)\nmatrix IC_CLG_CL = r(S)\n\
             clogit yb x1, group(id)\nestat ic\nmatrix IC_CLG_X = r(S)\n",
            &["IC_MLE", "IC_CLG", "IC_CLG_CL", "IC_CLG_X"],
        ),
    );
}

/// Samples and designs at the edge of what is estimable: noise columns, outcomes that the
/// regressors explain exactly, tiny scales, fractional weights and nearly empty samples.
#[test]
fn wave2f_m12_xtreg_edge_cases_parity() {
    run_m12(
        "wave2f_m12_xtreg_edge_cases",
        &[
            // The panel means of a demeaned regressor are rounding noise: no between column.
            ("bw1", "xtreg y xw, be"),
            ("bw2", "xtreg y xw xm x2, be"),
            ("bw3", "xtreg y xw xm x2, re vce(robust)"),
            // `re` screens the regressors behind the outcome.
            ("dep1", "xtreg ysum x1 x2, re"),
            ("dep2", "xtreg x1 x1 x2 i.g, re vce(cluster cl)"),
            ("dep3", "xtreg yt x1 i.t, re"),
            ("dep4", "xtreg yid x1, re"),
            ("dep5", "xtreg yid, re"),
            // No between variation in the outcome: zero `r2_w` and `r2_b`.
            ("nb1", "xtreg yt x1 x2, re"),
            ("lev1", "xtreg ylev x1 x2, be"),
            ("wls1", "xtreg y x1 x2, be wls"),
            ("clm1", "xtreg y x1 i.g, re vce(cluster clm2)"),
            ("one1", "xtreg y yc, re"),
            ("one2", "xtreg y yc, mle"),
            ("hc1", "xtreg yhc x1 x2, mle"),
            ("tiny1", "xtreg ytiny x1 x2, mle"),
            ("iw1", "xtreg y x1 [iw=iwf], mle"),
            ("iw2", "xtreg y x1 [iw=iwf], mle iterate(0)"),
        ],
        &[
            ("rc_be_one", "xtreg y x1 if id == 1, be"),
            ("rc_re_const", "xtreg yc x1, re"),
            ("rc_re_ifconst", "xtreg yt x1 if t != 3, re"),
            ("rc_fe_none", "xtreg y x1 if id > 900, fe"),
            ("rc_re_none", "xtreg y x1 if id > 900, re"),
            ("rc_ml_n1", "xtreg y x1 in 1/1, mle"),
            ("rc_ml_iw", "xtreg y x1 [iw=iwt], mle"),
        ],
        (
            r#"
quietly factor x1 x2 e inc, ml factors(1)
estat ic
matrix IC_FAC = r(S)
capture program drop mypost
program define mypost, eclass
    args name value
    ereturn post
    ereturn local cmd "mycmd"
    ereturn scalar N = 50
    ereturn scalar ll = -100.5
    ereturn scalar `name' = `value'
end
mypost rank 4
estat ic
matrix IC_RANK = r(S)
mypost df_m 4
estat ic
matrix IC_DFM = r(S)
xtreg yexact x1, fe
local names : e(scalars)
local has_ll : list posof "ll" in names
matrix FE_EXACT = (e(rss), e(F), e(p), e(F_f), e(sigma_e), e(rho), `has_ll')
keep if id == 1
foreach model in fe re be mle {
    capture xtreg y x1, `model'
    matrix RC_ONE = (nullmat(RC_ONE), _rc)
}
"#,
            &["IC_FAC", "IC_RANK", "IC_DFM", "FE_EXACT", "RC_ONE"],
        ),
    );
}

/// `mle` counts panels and screens columns in its own way: a first panel that the sample cuts into
/// is not counted when no later panel loses rows, the outcome takes part in an unweighted screen,
/// and every expanded column counts against the sample size.
#[test]
fn wave2f_m12_xtreg_mle_counts_and_screens_parity() {
    run_m12(
        "wave2f_m12_xtreg_mle_screens",
        &[
            ("mp1", "xtreg y x1 x2 in 3/200, mle"),
            ("mp2", "xtreg y x1 x2 if id > 1 | t > 2, mle vce(robust)"),
            ("mp3", "xtreg y in 5/200, mle"),
            // Rows of a later panel are excluded too, or the first panel goes entirely.
            ("mp4", "xtreg y x1 x2 in 3/198, mle"),
            ("mp5", "xtreg y x1 x2 in 6/200, mle"),
            ("mp6", "xtreg y x1 x2 if id > 2 | t == 5, mle"),
            ("con1", "xtreg y, mle vce(cluster cl)"),
            ("con2", "xtreg y yc, mle vce(cluster cl)"),
            ("nc1", "xtreg y x1 i.g, mle noconstant"),
            ("nc2", "xtreg y x1 i.g, mle noconstant vce(cluster cl)"),
            ("nc3", "xtreg y x1 ibn.g, mle noconstant"),
            ("wt1", "xtreg y x1 xlate, mle"),
            ("lv2", "xtreg ylv2 x1, mle"),
        ],
        &[
            ("rc_ysum", "xtreg ysum x1 x2, mle"),
            ("rc_ysum_cl", "xtreg ysum x2 x1, mle vce(cluster cl)"),
            ("rc_ysum_x1", "xtreg ysum x1, mle"),
            ("rc_ylv1", "xtreg ylv1 x1, mle"),
            ("rc_ylv1_c", "xtreg ylv1, mle"),
            ("rc_yc", "xtreg yc, mle"),
            ("rc_yc_cl", "xtreg yc, mle vce(cluster cl)"),
            ("rc_yc_x", "xtreg yc x1, mle"),
            ("rc_n6", "xtreg y x1 x2 i.g in 1/6, mle"),
            ("rc_n8", "xtreg y x1 x2 ib2.h in 1/5, mle"),
            ("rc_wt", "xtreg y x1 xlate [iw=iwe], mle"),
        ],
        ("", &[]),
    );
}

/// `fe` posts and screens in three ways: conventional or clustered on the panel itself, clustered
/// on groups that nest the panels, and with `nonest` or `dfadj`.
#[test]
fn wave2f_m12_xtreg_fe_routines_parity() {
    run_m12(
        "wave2f_m12_xtreg_fe_routines",
        &[
            ("con", "xtreg y x1 x2 i.h if keepu, fe"),
            ("own", "xtreg y x1 x2 i.h if keepu, fe vce(cluster id)"),
            ("rob", "xtreg y x1 x2 i.g [aw=w] if keepu, fe vce(robust)"),
            ("nst", "xtreg y x1 x2 i.h if keepu, fe vce(cluster cl)"),
            ("nstw", "xtreg y x1 x2 [aw=w] if keepu, fe vce(cluster cl)"),
            ("nstp", "xtreg y x1 x2 i.g [pw=w], fe vce(cluster cl)"),
            ("non", "xtreg y x1 x2 if keepu, fe vce(cluster cln) nonest"),
            ("adj", "xtreg y x1 x2 if keepu, fe vce(cluster cl) dfadj"),
            ("ownadj", "xtreg y x1 x2 i.h, fe vce(cluster id) dfadj"),
            // Collinear only within panels: the larger column stays where the panels do not cluster.
            ("big1", "xtreg y x1 big x2, fe"),
            ("big2", "xtreg y x1 big x2, fe vce(cluster id)"),
            ("big3", "xtreg y x1 big x2, fe vce(cluster cl)"),
            ("big4", "xtreg y x1 big x2, fe vce(cluster cln) nonest"),
            ("raw1", "xtreg y x1 z6 x2, fe vce(cluster cl)"),
            ("raw2", "xtreg y x1 z6 x2, fe vce(cluster cl) dfadj"),
        ],
        &[
            ("rc_non0", "xtreg y, fe vce(cluster cl) nonest"),
            ("rc_adj0", "xtreg y, fe vce(cluster id) dfadj"),
            ("rc_cl0", "xtreg y, fe vce(cluster cl)"),
            ("rc_mix", "xtreg y x1, fe vce(cluster cln)"),
        ],
        (
            r#"
local i 0
foreach spec in "x1 x2, fe" "x1 x2, fe vce(cluster id)" "x1 x2, fe vce(cluster cl)" ///
    "x1 x2 [aw=w], fe vce(cluster cl)" "x1 x2, fe vce(cluster cln) nonest" ///
    "x1 x2, fe vce(cluster cl) dfadj" {
    local ++i
    quietly xtreg y `spec'
    foreach m in V_modelbased kabsorb {
        capture matrix `m'`i' = e(`m')
        if _rc matrix `m'`i' = J(1, 1, -1)
        else if colsof(`m'`i') == 0 matrix `m'`i' = J(1, 1, -2)
    }
}
foreach vce in id cl {
    quietly xtreg y, fe vce(cluster `vce')
    local names : e(scalars)
    local has_F : list posof "F" in names
    matrix NOX_`vce' = (`has_F', e(N_g), e(N_clust), e(df_a), e(sigma_u))
}
"#,
            &[
                "V_modelbased1",
                "V_modelbased2",
                "V_modelbased3",
                "V_modelbased4",
                "V_modelbased5",
                "V_modelbased6",
                "kabsorb1",
                "kabsorb2",
                "kabsorb3",
                "kabsorb4",
                "kabsorb5",
                "kabsorb6",
                "NOX_id",
                "NOX_cl",
            ],
        ),
    );
}

/// Rows without a panel, time or cluster value, the panel variable among the regressors, single
/// observation panels, and what `predict` reads back.
#[test]
fn wave2f_m12_xtreg_sample_rules_parity() {
    run_m12(
        "wave2f_m12_xtreg_sample_rules",
        &[
            // One panel of `keepu` has a single observation, which `ksingle` counts.
            ("sg1", "xtreg y x1 x2 if keepu, fe"),
            ("sg2", "xtreg y x1 x2 [aw=w] if keepu, fe"),
            ("sg3", "xtreg y x1 x2 [fw=w] if keepu, fe"),
            ("sg4", "xtreg y x1 x2 if keepu, fe vce(cluster cl)"),
            // The conventional VCE also goes through the third routine, and its pooled regression
            // takes back what is collinear only within panels.
            ("adj1", "xtreg y x1 big x2 g, fe dfadj"),
            // The rank of `e(V)` depends on the units here, but not in the other two routines.
            ("unit1", "xtreg y x1 inc2 x2, fe vce(cluster cl)"),
            ("unit2", "xtreg y x1 inc2 x2, fe vce(cluster id)"),
            ("unit3", "xtreg y x1 inc2 x2, fe vce(cluster cl) dfadj"),
            ("non1", "xtreg y x1 big x2 [aw=w] if keepu, fe nonest"),
            ("sq1", "xtreg y c.id#c.id x1, re"),
            (
                "idm1",
                "replace id = . in 194/197\nxtreg y c.id#c.x1 x2, re",
            ),
            (
                "idm2",
                "xtreg y i.id x1 if id < 9 | id > 30, re vce(robust)",
            ),
            ("idm3", "xtreg y c.id#c.x1 x2, mle"),
            ("idm4", "xtreg y c.id#c.x1 x2, be"),
            // Only the first two of these drop the rows without a time value.
            ("tm1", "replace t = . in 20/22\nxtreg y x1 x2, fe"),
            ("tm2", "xtreg y x1 x2, fe vce(cluster cl)"),
            ("tm3", "xtreg y x1 x2, fe vce(cluster cl) nonest"),
            ("tm4", "xtreg y x1 x2, fe dfadj"),
            ("tm5", "xtreg y x1 x2, re"),
            ("tm6", "xtreg y x1 x2, mle"),
        ],
        &[
            ("rc_id_fe", "xtreg y id x1, fe"),
            ("rc_id_re", "xtreg y x1 c.id, re"),
            ("rc_id_be", "xtreg y id, be"),
            ("rc_id_mle", "xtreg y x1 id, mle"),
            ("rc_dep_fe", "xtreg id x1, fe"),
            ("rc_dep_mle", "xtreg id x1, mle"),
            ("rc_gen", "gen byte clz = ."),
            ("rc_clz_fe", "xtreg y x1, fe vce(cluster clz)"),
            ("rc_clz_re", "xtreg y x1, re vce(cluster clz)"),
            ("rc_clz_mle", "xtreg y x1, mle vce(cluster clz)"),
            ("rc_adj0", "xtreg y, fe dfadj"),
            ("rc_conv", "xtreg y x1, fe vce(conv)"),
            ("rc_oim", "xtreg y x1, mle vce(OIM)"),
            ("rc_pw_conv", "xtreg y x1 [pw=w], fe vce(conventional)"),
        ],
        (
            r#"
local i 0
foreach spec in "be" "be wls" "fe" "re" "mle" {
    local ++i
    quietly xtreg y x1 x2 if keepu & id < 30, `spec'
    foreach stat in xb u e ue xbu stdp {
        predict double `stat'`i', `stat'
    }
    mkmat xb`i' u`i' e`i' ue`i' xbu`i' stdp`i' in 14/40, matrix(PRED`i')
    mkmat ue`i' in 160/170, matrix(OUT`i')
}
"#,
            &[
                "PRED1", "PRED2", "PRED3", "PRED4", "PRED5", "OUT1", "OUT2", "OUT3", "OUT4", "OUT5",
            ],
        ),
    );
}

/// `mle` starts that leave no variance to work with: iweight totals at the number of coefficients,
/// a constant-only model that cannot be fitted, and a sample whose only panel is not counted.
#[test]
fn wave2f_m12_xtreg_mle_degenerate_starts_parity() {
    run_m12(
        "wave2f_m12_xtreg_mle_degenerate",
        &[
            ("ng0", "xtreg y x1 if id == 40 & t > 1, mle"),
            ("ng0c", "xtreg y if id == 40 & t > 2, mle vce(robust)"),
            (
                "iw25c",
                "gen double iw25 = 2.5 / 200\nxtreg y [iw=iw25], mle",
            ),
            (
                "iw105",
                "gen double iw105 = 10.5 / 200\nxtreg y x1 [iw=iw105], mle",
            ),
            (
                "nul0",
                "gen byte z1 = id == 1\ngen double yj = y + 50 * z1\n\
                 gen double iwj = cond(z1, 0.01, 100)\n\
                 xtreg yj z1 x1 [iw=iwj], mle iterate(0)",
            ),
        ],
        &[
            ("rc_iw25", "xtreg y x1 [iw=iw25], mle"),
            (
                "rc_iw25_cl",
                "xtreg y x1 [iw=iw25], mle vce(cluster cl) iterate(0)",
            ),
            ("rc_yc0", "xtreg yc, mle vce(cluster cl) iterate(0)"),
            ("rc_yc0_rob", "xtreg yc, mle vce(robust) iterate(0)"),
            ("rc_nul", "xtreg yj z1 x1 [iw=iwj], mle"),
            ("rc_nul_rob", "xtreg yj z1 x1 in 3/200, mle vce(robust)"),
            ("rc_nul_oim", "xtreg yj z1 x1 in 3/200, mle"),
            ("rc_nul_non", "xtreg yj z1 x1 in 3/200, mle noconstant"),
            ("rc_nul_con", "xtreg yj in 3/200, mle"),
        ],
        // `iterate(0)` posts these starts, with an `e(V)` that Stata itself cannot print.
        (
            "xtreg y x1 [iw=iw25], mle iterate(0)\nm12 iw25\nxtreg yc, mle iterate(0)\nm12 yc0\n",
            &["iw25_s", "iw25_m", "iw25_b", "yc0_s", "yc0_m", "yc0_b"],
        ),
    );
}

#[test]
fn wave2f_m12_xtreg_stripes_and_fe_metadata_parity() {
    let mut script = String::new();
    let mut mats = Vec::new();
    for (tag, spec) in [
        ("ib", "x1 ib3.g"),
        ("ibn", "x1 ibn.h"),
        ("ix", "i.h#c.x1 i.g"),
        ("two", "x1 i.h##i.g"),
        ("sub", "x1 i.g if g != 1"),
        ("one", "x1 g2 if keepu & g == 2"),
        ("lin4", "x1 z4"),
        ("lin6", "x1 z6"),
    ] {
        // `mle` keeps both columns of `lin6`, too ill-conditioned to compare.
        let models = ["fe", "re", "be", "mle"];
        for model in &models[..if tag == "lin6" { 3 } else { 4 }] {
            let m = format!("{tag}_{model}");
            script += &format!("xtreg y {spec}, {model}\nmatrix {m} = e(b)\n");
            script += &format!("matrix {m}_V = e(V)\n");
            mats.extend([format!("{m}_V"), m]);
        }
    }
    for (tag, spec, vce) in [
        ("fe1", "x1 x2 if keepu", ""),
        ("fe2", "x1 x2 if keepu", "vce(robust)"),
        ("fe3", "x1 x2 if keepu [aw=w]", ""),
        ("fe4", "x1 x2 if keepu [pw=w]", ""),
        ("fe5", "x1 x2 if keepu [fw=w]", ""),
        ("fe6", "x1 yr3", ""),
        ("fe7", "inc inc2", "vce(cluster cl)"),
    ] {
        let command = format!("xtreg y {spec}, fe {vce}");
        script += &format!(
            "{command}\nlocal ok = (\"`e(cmdline)'|`e(vceline)'|`e(marginsnotok)'|`e(title)'\" \
             == \"{}|{vce}|E U UE SCore STDP XBU XBD D|\")\n",
            command.trim_end()
        );
        let names = ["ll", "ll_0", "corr", "r2_o", "r2_c", "rank", "df_b", "F"].join("), e(");
        script += &format!("matrix {tag} = (`ok', e({names}))\n");
        mats.push(tag.to_string());
    }
    let mats: Vec<&str> = mats.iter().map(String::as_str).collect();
    run_m12("wave2f_m12_xtreg_stripes_fe", &[], &[], (&script, &mats));
}

/// `row command` adds one row to `S`: return code, `N`, `N_g`, slope and its standard error, then
/// what the command leaves of the `xtset` (hashed names and `delta()`) and how many rows it moved.
/// The time variable has missing values in two panels.
const M12_1_SETUP: &str = r#"
capture program drop row
program define row
    capture `0'
    local rc = _rc
    matrix R = (`rc', ., ., ., .)
    if `rc' == 0 matrix R = (0, e(N), e(N_g), _b[x1], _se[x1])
    foreach c in _TSpanel _TStvar _TSdelta {
        local v : char _dta[`c']
        mata: st_local("hash", strofreal(hash1(st_local("v"), 1000003), "%12.0f"))
        matrix R = (R, `hash')
    }
    quietly count if order0 != _n
    matrix S = (nullmat(S) \ (R, r(N)))
end
replace t = . in 1/2
replace t = . in 41
gen int time_id = t
gen int idu = id + 100
gen int half = ceil(id / 2)
gen int tw = cond(mod(id, 2), t, t + 10)
gen str4 sid = "k" + string(id)
gen int order0 = _n
preserve
"#;

/// Each case: a tag, what is done to the fresh data, and the `xtreg y x1 x2` options to run on it.
fn run_m12_1(name: &str, cases: &[(&str, &str, &[&str])]) {
    let mut script = M12_1_SETUP.to_string();
    let mut mats = Vec::new();
    for (tag, setup, commands) in cases {
        script += "capture matrix drop S\n";
        for command in *commands {
            script += &format!("restore, preserve\n{setup}\nrow xtreg y x1 x2, {command}\n");
        }
        script += &format!("matrix {tag} = S\n");
        mats.push(*tag);
    }
    run_m12(name, &[], &[], (&script, &mats));
}

/// Black-box Stata 19.5: `xtreg` still runs when the `xtset` time variable was dropped or spoiled
/// since (only `be` needs one by that name). `fe` drops rows with a missing time value only while
/// the variable is a valid one, and a name that is gone may abbreviate another variable.
#[test]
fn wave2f_m12_1_xtreg_stale_time_parity() {
    let models: &[&str] = &[
        "fe",
        "fe vce(robust)",
        "fe vce(cluster cl)",
        "fe dfadj",
        "re",
        "be",
        "mle",
    ];
    let two = "rename t time\ndrop time\ngen int time_b = 1";
    let string = "drop t\ngen str1 t = cond(_n > 9, \"a\", \"\")";
    let delta = "replace t = 2 * t\nxtset id t, delta(2)";
    let close = "replace t = 2 * t\nxtset id t, delta(2)\nreplace t = 5 in 12";
    let short = "rename id id_\nxtset id_ t\ndrop id_\ngen int id_n = idu";
    run_m12_1(
        "wave2f_m12_1_xtreg_stale_time",
        &[
            ("missing", "", models),
            ("dropped", "drop t", models),
            ("renamed", "rename t tx", models),
            ("abbrev", "rename t time\ndrop time", models),
            ("ambiguous", two, models),
            ("string", string, models),
            ("fraction", "recast double t\nreplace t = 2.5 in 7", models),
            ("repeated", "replace t = 4 in 13", models),
            ("delta_ok", delta, models),
            ("delta_bad", close, models),
            ("all_missing", "replace t = .", models),
            ("legacy", "char _dta[_TStvar]", &["fe", "re"]),
            ("no_panel", "drop id idu", &["fe", "re"]),
            ("panel_abbr", short, &["fe", "re", "mle"]),
        ],
    );
}

/// Black-box Stata 19.5: `i(panelvar)` declares the panels as `xtset` would, for later commands
/// too. It keeps the time variable and `delta()` when they are valid for the new panels and clears
/// them when they are not; the data keep their order.
#[test]
fn wave2f_m12_1_xtreg_i_option_parity() {
    let commands: &[&str] = &[
        "fe i(id)",
        "fe i(idu)",
        "fe i(half)",
        "fe dfadj i(half)",
        "re i(half)",
        "be i(half)",
        "mle i(half)",
        "fe i(clm)",
        "fe i(sid)",
        "fe i(nosuch)",
    ];
    let delta = "replace tw = 2 * tw\nxtset id tw, delta(2)";
    run_m12_1(
        "wave2f_m12_1_xtreg_i_option",
        &[
            ("plain", "", commands),
            ("dropped", "drop t", commands),
            ("wide", "xtset id tw", commands),
            ("delta", delta, commands),
            ("shuffled", "sort e\nreplace order0 = _n", commands),
            ("panel", "xtset id", commands),
            ("series", "tsset order0", commands),
            ("unset", "xtset, clear", commands),
        ],
    );
}

/// Black-box Stata 19.5: the outcome may carry `c.`, and the names in `vce()` are case-sensitive.
#[test]
fn wave2f_m12_1_xtreg_names_parity() {
    run_m12(
        "wave2f_m12_1_xtreg_names",
        &[
            ("fe", "xtreg c.y x1, fe"),
            ("re", "xtreg c.y x1, re vce(rob)"),
            ("be", "xtreg c.y x1, be"),
            ("mle", "xtreg c.y x1, mle"),
            ("lag", "xtreg c.L.y x1, fe vce(cl cl)"),
        ],
        &[
            ("rc_panel", "xtreg c.id x1, fe"),
            ("rc_factor", "xtreg i.g x1, fe"),
            ("rc_omit", "xtreg o.y x1, fe"),
            ("rc_none", "xtreg c.nosuch x1, fe"),
            ("rc_rob", "xtreg y x1, fe vce(Robust)"),
            ("rc_rob_re", "xtreg y x1, re vce(ROBUST)"),
            ("rc_rob_mle", "xtreg y x1, mle vce(R)"),
            ("rc_cl", "xtreg y x1, fe vce(Cluster id)"),
            ("rc_cl_re", "xtreg y x1, re vce(Cl id)"),
            ("rc_boot", "xtreg y x1, fe vce(Bootstrap)"),
            ("rc_jack", "xtreg y x1, re vce(Jackknife)"),
        ],
        ("", &[]),
    );
}

const M13_SETUP: &str = r#"
set obs 400
gen int id = ceil(_n / 8)
bysort id: gen int t = _n
gen byte g = mod(_n * 7 + id, 3) + 1
gen byte h = mod(floor(_n / 3), 3)
gen byte d = mod(_n, 5) < 2
gen double u = 0.6 * sin(id * 2.3)
gen double x = cos(_n * 1.3) + 0.3 * u
gen double z = sin(_n * 0.9) + 0.2 * cos(_n * 2.1)
gen double zz = cos(_n * 0.77 + 1)
gen double e1 = 1.1 * sin(_n * 3.7) + 0.4 * cos(_n * 5.3)
gen double e2 = 1.2 * cos(_n * 4.1) + 0.5 * sin(_n * 2.9)
gen double en = zz + 0.4 * z + 0.6 * e1
gen double y = 0.8 + 0.7 * x + u + 0.2 * g + 0.4 * en + 0.3 * e1 + e2
gen double y2 = 0.4 * x - 0.8 * z + 0.3 * e2 + e1
gen byte yb = y > 1
gen byte yb2 = y2 > 0
gen byte yo = 1 + (y > 0) + (y > 1.5)
gen int yc = floor(exp(0.3 * y + 0.7 * e2))
gen int yp = floor(exp(0.4 + 0.5 * x + 1.5 * u + 0.5 * e2))
gen double yf = invlogit(y)
gen byte sel = zz + 0.6 * x + 0.5 * e1 > -0.6
gen double ys = y if sel
gen double lo = floor(y)
gen double hi = lo + 1
gen double tt = exp(-0.3 * x + 0.5 * e1)
gen byte dead = mod(_n, 6) > 0
gen byte w = 1 + mod(id, 3)
xtset id t
"#;

/// Every `(tag, commands)` runs on its own; what it leaves in `r()` is then captured as the matrix
/// `r(table)`, a hash of its column names, and the scalars behind it. The equation `/` is written
/// `/name` and `/:name` by the two engines' `colfullnames`, which this milestone leaves alone, so
/// the names are compared without that colon.
const M13_TABLE: &str = r#"
capture program drop tb
program define tb
    args tag
    local got : r(scalars)
    local got : list sort got
    foreach s in level k_eform PT_k_ctitles PT_has_cnotes PT_has_legend is_svysum tdelta mean {
        local val `val' `=cond(missing(r(`s')), -1, r(`s'))'
    }
    capture confirm matrix r(table)
    if _rc matrix `tag'_t = J(1, 1, .)
    else {
        matrix `tag'_t = r(table)
        local names : colfullnames `tag'_t
        local names : subinstr local names "/:" "/", all
        local k = colsof(`tag'_t)
        local cols
        forvalues i = 1/`k' {
            local cols `cols' c`i'
        }
        matrix colnames `tag'_t = `cols'
        matrix coleq `tag'_t = _
    }
    mata: st_local("hash", strofreal(hash1(st_local("names"), 1000003), "%12.0f"))
    local got : word count `got'
    matrix `tag'_i = (`hash', `got')
    foreach v of local val {
        matrix `tag'_i = (`tag'_i, `v')
    }
end
"#;

fn run_m13_tables(name: &str, commands: &[(&str, &str)], tolerance: Option<(f64, f64)>) {
    let _guard = engine_lock();
    let mut script = format!("{M13_SETUP}{M13_TABLE}");
    let mut mats = Vec::new();
    for (tag, command) in commands {
        script += &format!("quietly summarize x\n{command}\ntb {tag}\n");
        mats.extend([format!("{tag}_t"), format!("{tag}_i")]);
    }
    let mut case = DiffCase::new(name, script).require_matrices(mats);
    if let Some((abs, rel)) = tolerance {
        case = case.tolerances(abs, rel);
    }
    run(&case);
}

/// Black-box Stata 19.5: the coefficient table of every estimator leaves `r(table)`, `r(level)` and
/// `r(k_eform)`. Ancillary scale parameters have no test (`.b`), and the functions of ancillary
/// parameters shown below the table are columns of their own.
#[test]
fn wave2f_m13_r_table_parity() {
    run_m13_tables(
        "wave2f_m13_r_table",
        &[
            ("xtfe", "xtreg y x i.g, fe"),
            ("xtfecl", "xtreg y x, fe vce(cluster id)"),
            ("xtre", "xtreg y x, re"),
            ("xtbe", "xtreg y x, be"),
            ("xtmle", "xtreg y x, mle"),
            ("pois", "poisson yc x i.g, vce(robust)"),
            ("nb", "nbreg yc x"),
            ("nbcon", "nbreg yc x, dispersion(constant)"),
            ("olog", "ologit yo x i.g"),
            ("oprob", "oprobit yo x, vce(cluster id)"),
            ("mlog", "mlogit yo x"),
            ("clog", "clogit yb x, group(id)"),
            ("xtlfe", "xtlogit yb x, fe"),
            ("xtlre", "xtlogit yb x, re"),
            ("xtpfe", "xtpoisson yc x, fe"),
            ("xgls", "xtgls y x"),
            ("xpcse", "xtpcse y x"),
            ("xiv", "xtivreg y (en = zz), fe"),
            ("xabond", "xtabond y x"),
            ("xar", "xtregar y x, fe"),
            ("xgee", "xtgee y x"),
            ("tob", "tobit y x, ll(0)"),
            ("intr", "intreg lo hi x"),
            ("etr", "etregress y x, treat(sel = zz)"),
            ("bip", "biprobit yb yb2 x z"),
            ("frac", "fracreg logit yf x"),
            ("ivp", "ivprobit yb x (en = zz)"),
            ("tot", "total y, over(g)"),
            ("anov", "anova y g"),
            ("rega", "regress y x"),
        ],
        // Maximum-likelihood optima agree to about seven digits.
        Some((1e-7, 2e-6)),
    );
    // Flatter likelihoods, whose optima agree to about six.
    run_m13_tables(
        "wave2f_m13_r_table_flat",
        &[
            ("gnb", "gnbreg yc x"),
            ("gnbirr", "gnbreg yc x, irr"),
            ("xtpoi", "xtpoisson yp x, re"),
            ("xpirr", "xtpoisson yp x, re irr"),
            ("xtpre", "xtprobit yb x, re"),
            ("heck", "heckman ys x, select(sel = x zz)"),
            ("trunc", "truncreg y x if y > 0, ll(0)"),
            ("mprob", "mprobit yo x, intpoints(30)"),
        ],
        Some((1e-5, 1e-5)),
    );
}

/// Black-box Stata 19.5: `irr`, `or`, `rrr` and `eform` exponentiate the table but not ancillary
/// equations; `level()` and replays apply to `r()` as they do to the display; `quietly` leaves out
/// the layout scalars, and `notable` the table.
#[test]
fn wave2f_m13_r_table_options_parity() {
    let quiet_replay = "quietly nbreg yc x\nquietly summarize x\nquietly nbreg, irr";
    let restored = "quietly tobit y x, ll(0)\nestimates store m\nquietly regress y z\n\
                    estimates restore m\ntobit";
    run_m13_tables(
        "wave2f_m13_r_table_options",
        &[
            ("irr", "poisson yc x i.g, irr"),
            ("nbirr", "nbreg yc x, irr level(90)"),
            ("or", "ologit yo x, or"),
            ("rrr", "mlogit yo x, rrr"),
            ("xor", "xtlogit yb x, re or"),
            ("clor", "clogit yb x, group(id) or"),
            ("gee", "xtgee yc x, family(poisson) eform"),
            ("fror", "fracreg logit yf x, or"),
            ("quiet", "quietly xtreg y x, fe"),
            ("qrep", quiet_replay),
            ("rep", "quietly ologit yo x\nologit, or level(80)"),
            ("rest", restored),
            ("nt_reg", "regress y x, notable"),
            ("nt_xt", "xtreg y x, fe notable"),
            ("nt_ol", "ologit yo x, notable"),
            ("nt_op", "oprobit yo x, notable"),
            ("nt_ml", "mlogit yo x, notable"),
            ("nt_tot", "total y, notable"),
            ("svset", "quietly svyset id [pw=w]\nsvy: ologit yo x"),
            ("svpoi", "svy: poisson yc x, irr"),
            ("svml", "svy: mlogit yo x"),
            ("svtot", "svy: total y"),
            ("svnt", "svy: logit yb x, notable"),
            ("svntm", "svy: mean y, notable"),
            ("tvc", "quietly stset tt, failure(dead)\nstcox x, tvc(z)"),
            ("lv_fe", "set level 90\nxtreg y x, fe"),
            ("lv_nb", "nbreg yc x"),
            ("lv_svr", "svy: regress y x"),
            ("lv_own", "ologit yo x, level(95)"),
            (
                "lv_rep",
                "quietly tobit y x, ll(0)\nset level 80\nestimates replay",
            ),
        ],
        Some((1e-7, 2e-6)),
    );
}

/// Each form is estimated by each command in turn: coefficients and variances under their names, or
/// the return code.
fn run_m13_forms(name: &str, commands: &[(&str, &str)], forms: &[&str]) {
    let _guard = engine_lock();
    let mut script = M13_SETUP.to_string();
    let mut mats = Vec::new();
    for (tag, command) in commands {
        for (i, form) in forms.iter().enumerate() {
            let m = format!("{tag}{i}");
            script += &format!(
                "capture {}\nlocal rc = _rc\nmatrix {m} = J(1, 1, `rc')\n\
                 if `rc' == 0 matrix {m} = (e(b) \\ vecdiag(e(V)))\n",
                command.replace("{}", form)
            );
            mats.push(m);
        }
    }
    run(&DiffCase::new(name, script).require_matrices(mats));
}

/// Black-box Stata 19.5: `i(numlist).g` is the list of its levels, `2.g 3.g ...`, in ascending
/// order, with an optional base or omitted level, in estimation commands as in `fvexpand`.
#[test]
fn wave2f_m13_level_lists_parity() {
    run_m13_forms(
        "wave2f_m13_level_lists",
        &[("r", "regress y {}")],
        &[
            "i(2/3).g",
            "i(1 3).g x",
            "i(3 1).g x",
            "i(1,3).g",
            "i(1(1)3).g",
            "i(02 2 3).g",
            "I( 2 3 ).g",
            "i(3).g",
            "i(2 9).g",
            "i(9).g",
            "i(1/3)b3.g",
            "i(2 3)b1.g",
            "i(2 3)b9.g",
            "i(1/3)b(last).g",
            "i(2 3)bn.g, noconstant",
            "i(1/3)o2.g",
            "i(2 3)o1.g",
            "i(1 2)o3.g",
            "i(1 2)bno1.g, noconstant",
            "i(1/3)o3.g#co.x",
            "i(1/3)o3.g#c.x x",
            "i(2 3)o1.g#c.x x",
            "Li(1 2).g",
            "i(1 2).(L.g L.h)",
            "i(1/200).g#i(1/200).h",
            "(i(1/200).g)#(i(1/200).h)",
            "1.g#1.h o(1/200).g#o(1/200).h",
            "i(2 3)b(first)o1.g x",
            "i(1 2)b(last)o3.g x",
            "(i(1 2).g)##c.x",
            "(Li(1 2).g)##c.x",
            "(1.g 2.g)##c.x",
            "1.h##(2.g 3.g)",
            "i(1 2).(g h) x",
            "i(1 2).g#c.x",
            "c.x#i(2 3).g",
            "i(1 2).g##c.x",
            "i(1 2).g##i.h",
            "i.h##i(1 2).g",
            "i(1 2).g#i(0 2).h",
            "i(0 1).d##i(2 3).g##c.z",
            "i.h#i(1 2).g#c.x",
            "i(1 2).(g h)##c.x",
            "i(2 3).g i.g",
            "i(2 3).g if g > 1",
            "i(1 2).g* x",
            "i(1.5).g",
            "i(-1).g",
            "i().g",
            "i(2.0 3).g",
            "i(a).g",
            "i(2 3).x",
            "i(2 3).nosuch",
            "x#i(2 3).g",
        ],
    );
}

/// Black-box Stata 19.5: levels typed one by one in an interaction (`0.d#c.x 1.d#c.x`) include the
/// base when the default base is among them, and the cells come in ascending order of their levels.
#[test]
fn wave2f_m13_listed_interaction_levels_parity() {
    run_m13_forms(
        "wave2f_m13_listed_interaction_levels",
        &[
            ("r", "regress y {}"),
            ("a", "areg y {}, absorb(id)"),
            ("f", "xtreg y {}, fe"),
            ("l", "logit yb {}"),
        ],
        &[
            "0.d#c.x 1.d#c.x",
            "1.d#c.x 0.d#c.x x",
            "0.d#i.h 1.d#i.h",
            "i.h#1.d i.h#0.d",
            "i.h#0.d x i.h#1.d",
            "1.d#1.h 1.d#0.h 0.d#1.h",
            "2.g#c.x 3.g#c.x",
            "3.g#c.x 1.g#c.x z",
            "1.g#c.x 2.g#c.x 3.g#c.x 1.g#c.z 2.g#c.z 3.g#c.z",
            "0.d#c.x#c.z 1.d#c.x#c.z i.d#c.x",
            "1.g#i.h#c.x 2.g#i.h#c.x",
            "i.h#i.g#0.d i.h#i.g#1.d",
            "1.g#0.h 2.g#0.h i.g",
            "1.d#c.x 2.g#c.x 3.g#c.x",
            "1.g#c.x 2.g#c.z",
            "i.d#1.g x i.d#2.g",
        ],
    );
}

/// Black-box Stata 19.5: which listed level is the base. Omitted levels count as listed, the default
/// base follows `fvset` and the sample, and a cell is left out when every part of it is typed as
/// omitted.
#[test]
fn wave2f_m13_listed_bases_parity() {
    run_m13_forms(
        "wave2f_m13_listed_bases",
        &[
            ("r", "regress y {}"),
            ("s", "regress y {} if g > 1"),
            (
                "q",
                "fvset base frequent g\ncapture regress y {} if g != 1 | h == 1",
            ),
            ("t", "fvset base last g\ncapture regress y {}"),
        ],
        &[
            "1.g#c.x 2.g#c.x 3o.g#co.x x",
            "1.g#c.x 3o.g#co.x x",
            "1.g#c.x 2.g#c.x 3o.g#c.x x",
            "1o.g#co.x 2.g#c.x 3.g#c.x",
            "1o.g#c.x 2.g#c.x",
            "1o.g#co.x 2o.g#co.x 3.g#c.x x",
            "1b.g#co.x 2.g#c.x",
            "1.g#co.x 2.g#c.x",
            "2.g#c.x 3o.g#co.x x",
            "1.g#c.x 2.g#c.x 3.g#c.x x",
            "i(1/3).g#c.x x",
            "i(1/3).g#i.h",
            "i(1/3)o2.g#c.x x",
            "1.g#1.h 2.g#1.h 3o.g#1o.h",
            "1.g#c.x 2.g#c.x o3.g#c.x x",
            "2.g#c.x o(1 3).g#c.x",
            "2o.g#co.x 2.g#c.x 3.g#c.x",
            "1.g 2.g 2o.g",
            "1.g 2o.g 2b.g",
            "1.g 3o.g 2bn.g",
            "1.g ib3o2.g",
            "2o.g#c.x 2b.g#c.x 3.g#c.x x",
            "1.g#c.x ib1o3.g#c.x x",
            "1.g#i.h 2.g#i.h 3o.g",
        ],
    );
}

/// `xtreg` details left open by M12: `be` looks for its time variable only once it has a sample and
/// brings a legacy one back, and `dfadj`/`nonest` report every regressor as omitted when the
/// outcome is constant within the panels.
#[test]
fn wave2f_m13_xtreg_leftovers_parity() {
    let models: &[&str] = &["fe", "re", "be", "mle"];
    run_m12_1(
        "wave2f_m13_xtreg_time",
        &[
            ("legacy", "char _dta[_TStvar]", models),
            ("empty", "drop t\nreplace y = .", models),
            ("empty_t", "replace y = .", models),
            ("no_rows", "drop t\nquietly keep if 0", models),
            ("invalid", "replace t = 4 in 13", models),
        ],
    );
    run_m12(
        "wave2f_m13_xtreg_constant",
        &[
            ("dfadj", "xtreg yid x1 x2 i.h, fe dfadj"),
            ("nonest", "xtreg late x1 x2 i.h, fe nonest"),
            ("dfadjr", "xtreg yid x1 i.h, fe dfadj vce(robust)"),
            ("nonestcl", "xtreg yid x1 x2, fe nonest vce(cluster cln)"),
        ],
        &[],
        ("", &[]),
    );
}

const M14_SETUP: &str = r#"
set seed 7
set obs 240
gen int area = mod(_n - 1, 8) + 1
gen int b = mod(int((_n - 1) / 8), 12) + 1
gen byte c = mod(int((_n - 1) / 3), 5) + 1
gen byte top = b <= 6
gen int tc = mod(b, 6) + 1
gen str4 sa = "g" + string(area)
gen int am = area if mod(_n, 20)
gen byte w = 1 + mod(b, 2)
gen byte one = 1
gen double x = sin(_n * 0.41) + cos(_n * 1.3)
gen double z = cos(_n * 0.77)
gen double y = 1 + 0.5 * x + sin(area * 2.1) + 0.7 * cos(b * 1.7) * (1 + 0.8 * z) + 0.4 * sin(c * 3.3) + 0.8 * sin(_n * 12.9898)
gen byte d = y > 1
gen byte o = 1 + (y > 0.3) + (y > 1.4)
gen int k = int(exp(0.4 + 0.3 * x + 0.5 * sin(area * 2.1) + 0.6 * cos(b * 1.7) + 0.3 * sin(_n * 12.9898)))
capture program drop hashed
program define hashed
    args matrix text
    mata: st_local("hash", strofreal(hash1(st_local("text"), 1000003), "%12.0f"))
    matrix `matrix' = (nullmat(`matrix'), `hash')
end
capture program drop fit
program define fit
    gettoken tag 0 : 0
    gettoken macros 0 : 0
    capture `0'
    local rc = _rc
    matrix `tag'_i = `rc'
    matrix `tag'_e = `rc'
    if `rc' exit
    mata: st_matrix("SE", sqrt(diagonal(st_matrix("e(V)")))')
    matrix `tag'_e = (e(b), SE, e(ll), e(chi2), e(chi2_c))
    local names : colfullnames e(b)
    local names : subinstr local names "/:" "/", all
    hashed `tag'_i "`names'"
    foreach m in `macros' {
        hashed `tag'_i "`e(`m')'"
    }
    matrix `tag'_i = (`tag'_i, e(N), e(rank), e(k), e(N_g), e(g_min), e(g_max))
    matrix colnames `tag'_e = _
    matrix coleq `tag'_e = _
    matrix colnames `tag'_i = _
    matrix coleq `tag'_i = _
end
capture program drop after
program define after
    * mean, spread and label of every variable that predict leaves
    gettoken tag 0 : 0
    local 0 = strtrim("`0'")
    capture drop q_*
    capture predict double q_`0'
    matrix `tag'_i = _rc
    matrix `tag'_e = _rc
    if _rc exit
    foreach v of varlist q_* {
        quietly summarize `v'
        matrix `tag'_e = (`tag'_e, r(mean), r(sd), r(min), r(max))
        hashed `tag'_i "`: variable label `v''"
        quietly count if `v' < .
        matrix `tag'_i = (`tag'_i, r(N))
    }
end
"#;

/// `lines` are run as they are; every `fit TAG "MACROS" command`, `after TAG rest-of-predict` and
/// `matrix NAME = ...` among them is compared. Stata stops `mixed` about 6e-7 from the exact optimum and the `me*` commands about
/// 1e-5 from it (also in models without `R.varname`), hence `tolerance`.
fn run_m14(name: &str, lines: &[String], tolerance: f64) {
    let _guard = engine_lock();
    let mut script = M14_SETUP.to_string();
    let mut mats = Vec::new();
    for line in lines {
        script += &format!("{line}\n");
        for command in line.lines() {
            let words: Vec<&str> = command.split_whitespace().collect();
            match words[..] {
                ["fit" | "after", tag, ..] => {
                    mats.extend([format!("{tag}_i"), format!("{tag}_e")]);
                }
                ["matrix", "accum" | "vecaccum", name, ..] | ["matrix", name, "=", ..] => {
                    mats.push(name.to_string());
                }
                _ => {}
            }
        }
    }
    mats.dedup();
    let case = DiffCase::new(name, script)
        .require_matrices(mats)
        .tolerances(tolerance, tolerance)
        .timeout_secs(120);
    run(&case);
}

fn m14_fits(tag: &str, macros: &str, commands: &[&str]) -> Vec<String> {
    commands
        .iter()
        .enumerate()
        .map(|(i, command)| format!("fit {tag}{i} \"{macros}\" {command}"))
        .collect()
}

/// Black-box Stata 19.5: `|| level: R.varname` is one variance for the values of a variable within
/// the groups of the level, so its effects can cross those of the later levels. Equations of one
/// level variable, `_all` included, share the first number of `lns#_#_#`.
#[test]
fn wave2f_m14_mixed_crossed_parity() {
    let forms = [
        "mixed y x || _all: R.area",
        "mixed y x || _all: R.area || b:",
        "mixed y x || b: || _all: R.area",
        "mixed y x || _all: R.area || _all: R.b",
        "mixed y x || _all: R.b || _all: R.area || _all: R.c",
        "mixed y x || _all: R.area || b: z, cov(un)",
        "mixed y x || _all: R.area || b: z",
        "mixed y x || tc: R.area",
        "mixed y x || top: R.area || top: R.c || b:",
        "mixed y x || _all: R.area, cov(identity)",
        "mixed y x || _all: R.area, noconstant || b:",
        "mixed y x || _all: R.sa || b:",
        "mixed y x || _all: r.are || b:",
        "mixed y x || _all: R.are* || b:",
        "mixed y x || _all: R.am || b:",
        "mixed y x if z > -0.8 || _all: R.area || b:",
        "mixed y x [fw=w] || _all: R.area || b:",
        "mixed y i.c##c.x || _all: R.area || b:, reml",
        "mixed y || _all: R.area || b:, variance",
        "mixed y x || tc: R.area || b:, vce(cluster tc)",
        "mixed y x || tc: R.area || b:, vce(robust)",
        "xtmixed y x || _all: R.area || b:",
    ];
    let refused = [
        "mixed y x || _all: R.area, cov(un)",
        "mixed y x || _all: R.area, cov(ind) || b:",
        "mixed y x || _all: R.nope",
        "mixed y x || _all: R._all",
        "mixed y x || _all: R.area R.b",
        "mixed y x || _all: R.area z",
        "mixed y x || _all: z R.area",
        "mixed y x || _all: R.area#c.z",
        "mixed y x || _all: R.(area b)",
        "mixed y x R.area || b:",
        "mixed y x || _all: R.area || _all: R.area",
        "mixed y x || _all: R.area || _all: R.b || _all: R.area",
        "mixed y x || _all: R.area || b: || _all: R.c",
        "mixed y x || tc: || c: || tc: z, nocons",
        "mixed y x || _all: R.a*",
        "mixed y x || _all: R.a*a",
        "mixed y x || _all: R.are?",
        "mixed y x || _all: R.area-b",
        "mixed y x || _all: R.area, vce(cluster one)",
        "mixed y x || _all: x, nocons || tc:, vce(robust)",
        "mixed y x || _all: R.area || b:, vce(robust)",
        "mixed y x || _all: R.area || b:, vce(cluster tc)",
    ];
    let mut lines = m14_fits("m", "ivars revars redim vartypes method", &forms);
    lines.extend(m14_fits("bad", "", &refused));
    run_m14("wave2f_m14_mixed_crossed", &lines, 5e-6);
}

/// Black-box Stata 19.5: predictions and `margins` after crossed models. `reffects` and `reses` have
/// one variable for each equation.
#[test]
fn wave2f_m14_mixed_crossed_predict_parity() {
    let mut lines = Vec::new();
    for (i, model) in [
        "y x || _all: R.area || b:",
        "y x || _all: R.area || _all: R.b, reml",
        "y x || tc: R.area || b: z, cov(un)",
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!("quietly mixed {model}"));
        for (tag, options) in [
            ("re", "*, reffects"),
            ("se", "*, reses"),
            ("fit", "1, fitted"),
            ("res", "1, residuals"),
            ("rst", "1, rstandard"),
            ("xb", "1"),
            ("sp", "1, stdp"),
            ("in", "1 if z > 0, fitted"),
        ] {
            lines.push(format!("after {tag}{i} {options}"));
        }
    }
    run_m14("wave2f_m14_mixed_crossed_predict", &lines, 5e-6);
}

/// Black-box Stata 19.5: in the `me*` commands the values of an `R.varname` that comes last nest in
/// the groups of its level (`_cons[_all>a]`, `_cons[b>a]`) and are the clusters of `vce(robust)`;
/// `covariance()` is ignored. `xtmelogit` falls back on the Laplace approximation and predicts with
/// the modes of the estimation sample, for its groups only.
#[test]
fn wave2f_m14_me_factor_level_parity() {
    let forms = [
        "melogit d x || _all: R.area",
        "melogit d x || tc: R.area",
        "melogit d x || _all: R.sa, covariance(unstructured)",
        "melogit d x || tc: R.area, noconstant",
        "melogit d x || _all: R.area, vce(robust)",
        "melogit d x || tc: R.area, vce(robust)",
        "melogit d x || tc: R.area [pw=w]",
        "melogit d x || _all: R.am",
        "melogit d x if z > -0.8 || _all: R.area",
        "mepoisson k x || _all: R.area",
        "meologit o x || _all: R.area",
        "metobit y x || _all: R.area, ll(-1)",
        "xtmelogit d x || _all: R.area",
        "xtmelogit d x || tc: R.area",
        "xtmelogit d x || b: || _all: R.area",
        "xtmelogit d x || tc: R.area, covariance(unstructured)",
        "xtmelogit d x || tc: || c: || tc: z, nocons",
        "melogit d x || area: R.area",
        "melogit d x || area: || tc: R.area",
        "melogit d x || b: || _all: R.area",
        "melogit d x || _all: R.nope",
        "melogit d x || _all: R.area R.b",
        "melogit d x || _all: R.area x",
        "melogit d x R.area || b:",
        "xtmelogit d x || _all: R.area#c.x",
    ];
    let mut lines = m14_fits("m", "ivars", &forms);
    for (i, model) in [
        "melogit d x || tc: R.area",
        "mepoisson k x || _all: R.area",
        "xtmelogit d x || _all: R.area",
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!("quietly {model}"));
        for (tag, options) in [
            ("re", "*, reffects"),
            ("mu", "1"),
            ("xb", "1, xb"),
            ("in", "1 if z > 0"),
        ] {
            lines.push(format!("after {tag}{i} {options}"));
        }
    }
    run_m14("wave2f_m14_me_factor_level", &lines, 2e-5);
    let mut lines = Vec::new();
    for (i, (model, change)) in [
        ("area > 2 || _all: R.area", ""),
        ("_n > 100 || area:", "sort z\ndrop if !e(sample) & x > 0"),
        ("area > 1 || b: || b: R.area", "gsort -x"),
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!("quietly xtmelogit d x if {model}\n{change}"));
        lines.push(format!("after mu{i} 1"));
        lines.push(format!("after in{i} 1 if z > 0"));
        lines.push(format!("after re{i} * if z < 1, reffects"));
    }
    run_m14("wave2f_m14_xtmelogit_predict_sample", &lines, 2e-5);
    // Adaptive quadrature over two levels differs by 5e-5, with `R.varname` or without.
    let nested = m14_fits("m", "ivars", &["melogit d x || c: || top: R.area"]);
    run_m14("wave2f_m14_me_nested_factor_level", &nested, 1e-4);
}

/// Black-box Stata 19.5: crossed `R.varname` in the `me*` commands uses the joint Laplace
/// approximation. Stata's own maximum is good to about 1e-5.
#[test]
fn wave2f_m15_me_crossed_parity() {
    let forms = [
        "xtmelogit d x || _all: R.area || b:",
        "xtmelogit d x || _all: R.area || _all: R.b",
        "xtmelogit d x || _all: R.area || b: z",
        "xtmelogit d x || tc: R.area || b:, laplace",
        "melogit d x || _all: R.area || b:, vce(robust)",
        "melogit d x [pw=w] || _all: R.area || b:",
        "xtmelogit d x || b:, laplace",
    ];
    let mut lines = m14_fits("m", "ivars revars redim vartypes", &forms);
    lines.push("quietly xtmelogit d x || _all: R.area || b:".to_string());
    for (tag, options) in [
        ("re", "*, reffects"),
        ("mu", "1"),
        ("xb", "1, xb"),
        ("in", "1 if z > 0"),
    ] {
        lines.push(format!("after {tag} {options}"));
    }
    run_m14("wave2f_m15_me_crossed", &lines, 1e-4);
}

/// Black-box Stata 19.5: `predict` finds the group variables by the names in the data at that time,
/// not by the abbreviations of the command, and a model without random effects names none.
#[test]
fn wave2f_m15_random_effect_names_parity() {
    let mut lines = Vec::new();
    for (i, model) in ["melogit d x || _all: R.are", "melogit d x || tc: R.are"]
        .iter()
        .enumerate()
    {
        lines.push(format!("quietly {model}\ngen are2 = 1"));
        lines.push(format!("after a{i} 1"));
        lines.push(format!("after re{i} *, reffects"));
        lines.push("rename area area_long\ndrop are2".to_string());
        lines.push(format!("after b{i} 1"));
        lines.push("rename area_long area\nrename area kept".to_string());
        lines.push(format!("after c{i} 1"));
        lines.push("rename kept area".to_string());
    }
    lines.extend(m14_fits(
        "m",
        "ivars revars redim vartypes",
        &[
            "mixed y x || area:, noconstant",
            "mixed y x || area: || b:, noconstant",
            "mixed y x || area:, noconstant || b:",
        ],
    ));
    run_m14("wave2f_m15_random_effect_names", &lines, 2e-5);
}

/// Black-box Stata 19.5: a partly omitted factor (`ib2o3.q`) next to typed levels takes its base
/// from the levels that the main effect lists and else from the sample. That is the base in every
/// term, two different specifications of it are refused, and if no term lists it the first level of
/// the first term is marked `bn`.
#[test]
fn wave2f_m15_partly_omitted_factors_parity() {
    let command = "gen byte q = 1 + mod(_n, 5)\n\
        capture replace q = 3 if inlist(mod(_n, 11), 2, 5)\ncapture regress y {}";
    run_m13_forms(
        "wave2f_m15_partly_omitted_factors",
        &[("r", command)],
        &[
            "2.q 5.q ib(freq)o3.q",
            "2.q 5.q ib(first)o3.q",
            "2.q 5.q ib(last)o3.q",
            "2.q 5.q ib2o3.q",
            "2.q 5.q ib4o3.q",
            "2.q ib(freq)o4.q",
            "ib(freq)o3.q 2.q 5.q",
            "ib2o1.q 3.q 5.q",
            "ib(first)o3.q#1.h",
            "ib(freq)o2.q#1.h",
            "ib2o3.q#1.h",
            "1.q#1.h ib(first)o3.q#1.h",
            "2.q#1.h ib(freq)o1.q#1.h",
            "1.q#1.h#c.x ib3o2.q#1.h#c.x",
            "1.q#c.x ib3o2.q#c.x",
            "3.q#c.x ib3o2.q#c.x",
            "ib3o2.q#c.x",
            "ib(freq)o2.q#c.x",
            "2.q o3.q",
            "ib(none)o3.q 2.q",
            "ib(freq)o2.q 2.q",
            "2.q ib(last)o2.q",
            "2.q ib3o2.q",
            "ib(freq)o2.q 2.q 4.q",
            "1.q#c.x ib3o2.q#c.x 1.q#c.z ib3o2.q#c.z",
            "1b.q#c.x ib3o2.q#c.x",
            "1bn.q#c.x ib3o2.q#c.x",
            "1.q#c.x ib3o2.q#c.x 4.q",
            "2.q ib3o4.q 1.q#c.x ib3o4.q#c.x",
            "2.q ib(freq)o4.q 1.q#c.x ib(freq)o4.q#c.x",
            "2.q 4.q 1.q#c.x ib(first)o4.q#c.x",
            "1.q#c.x ib(last)o4.q#c.x 2.q o4.q",
            "1.q#c.x ib3o4.q#c.x 2.q ib3o4.q",
            "1.q#c.x ib3o4.q#c.x 3.q",
            "2.q ib2o4.q 1.q#c.x ib(freq)o4.q#c.x",
            "2.q ib(first)o4.q 1.q#c.x ib2o4.q#c.x",
            "2b.q ib3o4.q",
            "2bn.q 5.q ib2o4.q",
            "2b.q 5.q ib2o4.q#c.x 1.q#c.x",
            "ib(last).q ib2o4.q#c.x 1.q#c.x",
            "4.q ib3o2.q 3.q#c.x",
            "4.q ib3o2.q 1.q#c.x 3.q#c.x x",
            "4.q ib3o2.q i.q#c.x",
            "1.q#2.h ib2o3.q#ib1o2.h",
            "i(1/200).id#o(1/200).t",
        ],
    );
}

const M15_ML: &str = r#"
gen double y50 = 50 + 3 * y
gen double y1000 = 1000 + 80 * y
gen double t = exp(0.4 * y)
gen double q = invlogit(y - 1)
gen double neg = -t
program define nsig
    version 11
    args lnf mu sigma
    quietly replace `lnf' = ln(normalden($ML_y1, `mu', `sigma'))
end
program define nsd0
    version 11
    args todo b lnf
    tempvar mu
    tempname s
    mleval `mu' = `b', eq(1)
    mleval `s' = `b', eq(2) scalar
    mlsum `lnf' = ln(normalden($ML_y1, `mu', `s'))
end
program define waiting
    version 11
    args lnf mu
    quietly replace `lnf' = -ln(`mu') - $ML_y1 / `mu'
end
program define gam
    version 11
    args lnf a b
    quietly replace `lnf' = `a' * ln(`b') - lngamma(`a') + (`a' - 1) * ln($ML_y1) - `b' * $ML_y1
end
program define bet
    version 11
    args lnf a b
    quietly replace `lnf' = lngamma(`a' + `b') - lngamma(`a') - lngamma(`b') + (`a' - 1) * ln($ML_y1) + (`b' - 1) * ln(1 - $ML_y1)
end
program define never
    version 11
    args lnf mu
    quietly replace `lnf' = .
end
"#;

/// Black-box Stata 19.5: `ml maximize` starts with a search, which finds feasible values for models
/// that have no likelihood at zero (r(491) if there are none) unless `search(off)`.
#[test]
fn wave2f_m15_ml_search_parity() {
    let mut lines = vec![M15_ML.to_string()];
    let maximize = |tag: &str, model: &str, before: &str, options: &str| {
        format!(
            "capture noisily ml model lf {model}\n{before}\nfit {tag} \"\" ml maximize{options}"
        )
    };
    for (i, model) in [
        "nsig (y = x) /sigma",
        "nsig (y50 = x) /sigma",
        "nsig (y1000 = x) /sigma",
        "nsig (y50 = ) /sigma",
        "nsig (y = x) (s: x)",
        "nsig (y = x) (s: x), waldtest(-2)",
        "nsig (y = ) (s: x), waldtest(2)",
        "nsig (y = x) /sigma, waldtest(0)",
        "waiting (t = )",
        "waiting (t = x)",
        "gam (t = ) /b",
        "gam (t = x) /b",
        "bet (q = ) /b",
        "never (y = x)",
    ]
    .iter()
    .enumerate()
    {
        lines.push(maximize(&format!("m{i}"), model, "", ""));
    }
    let model = "nsig (y50 = x) /sigma";
    lines.push(maximize("off", model, "", ", search(off)"));
    lines.push(maximize("nores", model, "", ", search(norescale)"));
    lines.push(maximize("own", model, "capture ml search", ""));
    lines.push(maximize("init", model, "ml init 0 50 -5, copy", ""));
    lines.push("ml model d0 nsd0 (y50 = x) /sigma".to_string());
    lines.push("fit d0 \"\" ml maximize".to_string());
    run_m14("wave2f_m15_ml_search", &lines, 5e-5);
}

/// Black-box Stata 19.5: `logit` and `probit` take analytic weights up to `version 9`, `ologit` and
/// `oprobit` below 19 and `mlogit` below 18. `logit` also converges when its first step overshoots a
/// small group with a high rate, `statsby` has a `level()` of its own, and `graph twoway` plots
/// variables under time-series operators.
#[test]
fn wave2f_m15_dev_unlocks_parity() {
    let mut lines = vec!["gen double wd = 0.5 + abs(z)".to_string()];
    for (i, (version, command)) in [
        ("9", "logit d x z [aw=wd]"),
        ("9", "probit d x [aw=wd] if z > -0.8"),
        ("6", "logit d x [aw=w]"),
        ("9.1", "logit d x [aw=wd]"),
        ("9", "logistic d x [aw=wd]"),
        ("18", "ologit o x [aw=wd]"),
        ("18.5", "oprobit o x [aw=wd]"),
        ("19", "ologit o x [aw=wd]"),
        ("17", "mlogit o x [aw=wd]"),
        ("18", "mlogit o x [aw=wd]"),
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!(
            "matrix w{i} = 0\ncapture version {version}: {command}\nmatrix n{i} = _rc\n\
             if n{i}[1, 1] == 0 matrix w{i} = (e(b) \\ vecdiag(e(V)))\n\
             matrix coleq w{i} = _\nmatrix n{i} = (n{i}, e(N), e(ll))"
        ));
    }
    for (i, statsby) in [
        "level(90): regress y x",
        "level(90): regress y x, level(80)",
        "clear level(90): regress y x",
        "clear level(90): regress y x, level(90) noheader",
        "clear level(90): regress y x, level(80)",
        "clear level(101): regress y x",
        "clear level(): regress y x",
        "clear level(90): version 15: regress y x",
        "clear level(90): quietly version 15: regress y x, level(80)",
        "clear level(90): quietly: regress y x if z > -0.8",
        "clear level(90): mepoisson k x || b:",
        "clear level(90): version 15: mepoisson k x || b:, irr",
        "clear level(90): mepoisson k x, level(90) || b:",
        "clear level(90): mepoisson k x || b:, level(80)",
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!(
            "preserve\ncapture statsby lo=(el(r(table), 5, 1)), by(c) {statsby}\nmatrix s{i} = _rc\n\
             capture mkmat c lo, matrix(v)\nif _rc matrix v = _rc\nmatrix t{i} = v\nrestore"
        ));
    }
    lines.push("gen n = _n\ntsset n".to_string());
    for (i, plot) in [
        "line d.y n",
        "(line L.y n) (scatter F.y n if n > 5)",
        "scatter L(0/1).y",
        "line d.nope n",
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!(
            "capture graph twoway {plot}\nmatrix g{i} = _rc\nquietly describe\nmatrix g{i} = (g{i}, r(k))"
        ));
    }
    lines.push(
        "clear\nset obs 40000\ngen double u = mod(_n * 0.6180339887498949, 1)\n\
         gen double x = sin(_n * 0.41) + cos(_n * 1.3)\ngen byte g = _n > 39867\n\
         gen byte y = u < cond(g, 0.5, 0.0002 * exp(0.5 * x))\ngen double gx = g * x"
            .to_string(),
    );
    for (i, command) in ["logit y x g", "logit y x g gx", "probit y x g"]
        .iter()
        .enumerate()
    {
        lines.push(format!("fit rare{i} \"\" {command}"));
    }
    run_m14("wave2f_m15_dev_unlocks", &lines, 2e-6);
}

/// Black-box Stata 19.5: `matrix accum` and `matrix vecaccum` use probability weights as they are,
/// with their sum in `r(N)`, and rescale only analytic ones.
#[test]
fn wave2f_m15_accum_weights_parity() {
    let mut lines = vec!["gen double wd = 0.5 + abs(z)".to_string()];
    let mut i = 0;
    for weight in [
        "",
        "[pw=wd]",
        "[aw=wd]",
        "[iw=wd]",
        "[fw=w]",
        "[pw=w] if z > 0",
    ] {
        for command in ["accum", "vecaccum"] {
            for options in ["", ", noconstant"] {
                lines.push(format!(
                    "matrix {command} a{i} = y x z {weight}{options}\nmatrix n{i} = r(N)"
                ));
                i += 1;
            }
        }
        lines.push(format!(
            "matrix accum a{i} = x z {weight}, deviations means(b{i})\nmatrix n{i} = r(N)"
        ));
        i += 1;
    }
    run_m14("wave2f_m15_accum_weights", &lines, 1e-9);
}

/// Black-box Stata 19.5: `statsby, level(#)` puts its level among the options of the command
/// after the colon, whose strings, equations and qualifiers behind a comma stay as they are. A
/// second `level()` is an error unless both are the same.
#[test]
fn wave2f_m16_statsby_level_parity() {
    let note = r#"gen str8 note = cond(mod(_n, 5), cond(mod(_n, 7), "ok", "p: q"), "a||b,c")"#;
    let mut lines = vec![note.to_string()];
    let commands = r#"regress y x if note != "a||b,c", robust
        regress y x if note == "ok" | note == "a||b,c"
        regress y x if note != "p: q"
        regress y x if x > 0 | z > 0, robust
        regress y x, robust, if z > -0.5, noconstant
        regress y x, robust, if z > 0, level(80)
        regress y x, robust, if z > 0, level(70)
        regress y x, vce(robust), [aw=w + b]
        regress y x, , robust
        mepoisson k x if note != "a||b,c" || b:
        mepoisson k x if x > -.9 | z > 0 || b:, irr
        mepoisson k x, level(80) || b:, level(70)
        mepoisson k x, irr, if z > -0.5 || b:
        mepoisson k x if _n > 25 || b:
        mepoisson k x if top != 1 || b:
        mepoisson k x || b: if _n > 25, irr
        mepoisson k x if z > 0 || b: if x > 0
        mepoisson k x if z > -0.5 || b: in 1/100
        mepoisson k x || b:if z > -0.5
        regress y x if note != `"a"[fw=b]"'
        regress y x if note != `"a"||b:c"', robust
        quietly: regress y x if note == "p: q" | note == "a||b,c", level(80)"#;
    for (i, command) in commands.lines().map(str::trim).enumerate() {
        lines.push(format!(
            "preserve\ncapture statsby lo=(el(r(table), 5, 1)), by(top) clear level(80): {command}\n\
             matrix s{i} = _rc\ncapture mkmat top lo, matrix(v)\nif _rc matrix v = _rc\n\
             matrix t{i} = v\nrestore"
        ));
    }
    let head = r#"preserve
statsby slope=_b[x] if note != `"a":b,c"', by(top) clear: regress y x
mkmat top slope, matrix(head)
restore"#;
    lines.push(head.to_string());
    run_m14("wave2f_m16_statsby_level", &lines, 2e-6);
}

/// Black-box Stata 19.5: every returned result of `xtunitroot llc`, `ips` and `fisher`. Lags reach
/// before an `if` sample except in `llc`; `fisher` skips a short panel that is not the first.
#[test]
fn wave2f_m16_xtunitroot_parity() {
    let setup = r#"clear
set obs 240
gen int id = ceil(_n / 30) * 10
bysort id: gen int t = _n + 1990
xtset id t
gen double y = 1.7 * sin(_n * _n * 0.37)
replace y = 0.6 * L.y + 0.2 * L2.y + y if t > 1992
gen double g = y if id != 30 | t != 2000
gen double u = y if id != 20 | t > 1994
gen double big = 1e8 * (y + 3)
program define ur
    gettoken tag 0 : 0
    capture xtunitroot `0'
    mat `tag' = _rc
    if _rc exit
    local names : r(scalars)
    local names : list sort names
    foreach s of local names {
        mat `tag' = (`tag', r(`s'))
    }
    local macros : r(macros)
    local macros : list sort macros
    foreach m of local macros {
        local names `names' `m' `r(`m')'
    }
    hashed `tag' "`names'"
end"#;
    let mut lines = vec![setup.to_string()];
    let mut forms: Vec<String> = Vec::new();
    for options in "; , trend; , noconstant; , demean; , lags(2) trend demean; , lags(aic 4)
        ; , l(BIC 3) t; , lags(hqic 3) noconstant; if t > 2000; if t < 1998, trend; if id == 10
        ; , lags(9)"
        .split(';')
    {
        forms.extend(["llc", "ips"].map(|test| format!("{test} y {}", options.trim())));
    }
    let single = "llc y, kernel(parzen 4)
        llc y, ker(qu 3) trend
        llc y, kernel(ba 0)
        llc u
        ips u
        ips u, lags(1)
        ips g, lags(2) demean
        ips y if t != 2000, lags(bic 3) trend
        ips D.y if t > 1995, trend
        fisher y, dfuller lags(1)
        fisher y, dfu l(2) trend demean
        fisher y, dfuller lags(0) drift
        fisher big, dfuller lags(1) trend
        fisher g, pp lags(3) trend
        fisher u if t > 2000, pperron lags(1)
        fisher y if id != 30 | t < 1994, dfuller lags(1)
        fisher y if id != 10 | t < 1994, dfuller lags(1)
        fisher y if id != 30 | t < 1995, dfuller lags(1)
        fisher y, dfuller
        fisher y, dfuller lags(1) drift trend
        ip y
        llc y g
        llc y [aw=t]";
    forms.extend(single.lines().map(|form| form.trim().to_string()));
    let mut plain: Vec<(&str, &str)> = forms.iter().map(|form| ("", form.as_str())).collect();
    let gap = "drop if id == 80 & t == 2005";
    let phase = "replace t = 2 * t + (id > 40)\nxtset id t, delta(2)";
    let flat = "replace y = 5 if id == 20";
    let fine = "replace y = 1e5 + 1e-5 * y";
    let late = "gen double ms = 1e12 + t * 864e5\nxtset id ms";
    let step = "replace y = t >= 1993 if id == 20";
    let last = "replace y = min(t, 2018) if id == 20";
    let outlier = "replace y = 1e8 if t == 1991 & id == 30";
    let short = "keep if t <= 2002";
    let leap = "gen long s = t + 1e7 * (t > 2005)\nxtset id s";
    let float = "gen float f = cond(id == 20, 10 + 0.1 * t, y)\ndrop y\nrename f y";
    let near = "replace y = 0.1 * t + 1e-6 * y if id == 20";
    let decay = "replace y = 100 + 0.7^(t - 1990) if id == 20";
    let weeks = "replace t = 7 * t\nxtset id t, delta(7)\nreplace y = t + 1e-5 * y if id == 20";
    let tiny = "replace y = 1e-12 * y";
    let nobody = "replace id = cond(id == 80, .a, .) if id > 60";
    plain.extend([
        (gap, "llc y if id < 80"),
        (gap, "ips y if t > 2006"),
        (gap, "ips y if t > 2005"),
        (gap, "fisher y, pperron lags(1) trend"),
        ("replace t = . in 100", "ips y if id < 40"),
        ("replace t = . in 100", "fisher y, dfuller lags(1)"),
        ("replace id = . in 100", "ips y"),
        ("expand 2 in 5", "fisher y, dfuller lags(1)"),
        (phase, "llc y"),
        (phase, "ips y, demean"),
        (phase, "fisher y, dfuller lags(1) demean"),
        (flat, "llc y, trend"),
        (flat, "llc y, noconstant"),
        (flat, "llc y, lags(aic 2)"),
        (flat, "ips y"),
        (fine, "ips y, lags(1)"),
        (fine, "fisher y, dfuller lags(1)"),
        (late, "llc y"),
        (late, "fisher y, dfuller lags(1)"),
        ("", "llc y, kernel(qu 0)"),
        ("", "llc y, kernel()"),
        ("", "llc y, lags"),
        ("", "ips y, demean demean"),
        ("", "llc y, trend, if t > 2000"),
        (step, "llc y"),
        (step, "ips y, lags(1)"),
        (step, "ips y, lags(aic 1)"),
        (step, "fisher y, dfuller lags(1)"),
        (last, "ips y, lags(2)"),
        (last, "llc y, lags(bic 3)"),
        (outlier, "fisher y if t > 1996, dfuller lags(1)"),
        (outlier, "fisher y if t > 1996, pperron lags(1)"),
        (short, "llc y, lags(aic 4) trend"),
        (short, "ips y, lags(hqic 5)"),
        ("keep if t <= 1994", "fisher y, pperron lags(1)"),
        (leap, "fisher y, dfuller lags(1) trend"),
        (leap, "fisher y, pperron lags(1) trend"),
        (nobody, "llc y"),
        (nobody, "fisher y, dfuller lags(1)"),
        ("replace t = . if id == 80", "fisher y, dfuller lags(1)"),
        (
            "recast double t\nreplace t = 1991.5 in 2",
            "fisher y, dfuller lags(1)",
        ),
        ("", "llc y, lags(101)"),
        ("", "llc y, TREND"),
        ("", "llc y, kernel(ba nwx)"),
        (float, "ips y, lags(1) trend"),
        (float, "fisher y, pperron lags(1) trend"),
        (near, "llc y, lags(aic 3) trend"),
        (near, "ips y, trend"),
        (near, "ips y, lags(aic 2) trend"),
        (near, "fisher y, dfuller lags(0) trend"),
        (decay, "llc y, lags(0)"),
        (decay, "fisher y, pperron lags(1)"),
        (weeks, "ips y, lags(2) trend"),
        (weeks, "fisher y, dfuller lags(2) trend"),
        ("replace y = (t >= 1993) + 1e-8 * y if id == 20", "llc y"),
        (tiny, "llc y, lags(2) trend"),
        (tiny, "ips y"),
        (tiny, "fisher y, dfuller lags(1)"),
    ]);
    for (i, (change, form)) in plain.iter().enumerate() {
        lines.push(format!(
            "preserve\n{change}\nur u{i} {form}\nrestore\nmatrix u{i} = u{i}"
        ));
    }
    run_m14("wave2f_m16_xtunitroot", &lines, 1e-7);
}

/// Thirty groups `g` with varying slopes. `shown` records, as `s#_i` and `s#_t`, the return code
/// and all of `r()`; `srs` copies the results of `svy: mean` for simple random samples from `e()`.
const M17_SETUP: &str = r#"gen int g = int((_n - 1) / 8) + 1
gen int t = _n
replace y = y + 0.8 * sin(g * 2.1) + (0.7 * cos(g * 1.7) + 0.3 * sin(g * 2.1)) * z
replace d = y > 1
replace o = 1 + (y > 0.3) + (y > 1.4)
program define shown
    gettoken tag 0 : 0
    capture noisily `0'
    mat `tag'_i = _rc
    mat `tag'_t = _rc
    local names : r(scalars)
    local names : list sort names
    foreach s of local names {
        mat `tag'_i = (`tag'_i, r(`s'))
    }
    local names `names' `r(citype)' `e(cmd)' `e(cmd2)' `e(family)' `e(properties)'
    local parts : r(matrices)
    local skip PT
    local parts : list parts - skip
    local parts : list sort parts
    foreach m of local parts {
        mat M = r(`m')
        mat `tag'_t = (`tag'_t, vec(M)')
        local cols : colfullnames M
        local rows : rowfullnames M
        local names `names' `m' | `cols' | `rows'
    }
    local names : subinstr local names "/:" "/", all
    hashed `tag'_i "`names'"
    foreach m in i t {
        mat colnames `tag'_`m' = _
        mat coleq `tag'_`m' = _
    }
end
program define srs, rclass
    foreach m in V_srs V_srssub V_srswr V_srssubwr _N _N_subp {
        capture confirm matrix e(`m')
        if !_rc {
            mat M = e(`m')
            return matrix `m' = M
        }
    }
end"#;

/// For each model the commands, separated by `;`, that are compared after it.
fn run_m17(name: &str, models: &[(&str, &str)], tolerance: f64) {
    let mut lines = vec![M17_SETUP.to_string()];
    let mut i = 0;
    for (model, commands) in models {
        lines.push(format!("quietly {model}"));
        for command in commands.split(';').map(str::trim).filter(|c| !c.is_empty()) {
            lines.push(format!(
                "shown s{i} {command}\nmatrix s{i}_i = s{i}_i\nmatrix s{i}_t = s{i}_t"
            ));
            i += 1;
        }
    }
    run_m14(name, &lines, tolerance);
}

/// Black-box Stata 19.5: `estat sd` transforms the random-effects parameters. After `mixed` it
/// tests correlations with an interval in their own metric, `post` gives them the interval of
/// their arctangent, and `verbose` shows the table of `mixed` itself, which tests none of them.
#[test]
fn wave2f_m17_estat_sd_mixed_parity() {
    let all = "estat sd; estat sd, variance level(90); estat sd, verbose;
        estat sd, variance verbose; mixed; mixed, stddev level(80);
        estat sd, variance post; estat sd";
    let post = "estat sd, post level(80) foo";
    run_m17(
        "wave2f_m17_estat_sd_mixed",
        &[
            ("mixed y x || g: z, cov(un)", all),
            ("mixed y x || g: z, cov(un) reml", post),
            ("mixed y x || g: z, cov(ex)", all),
            ("mixed y x || g:, residuals(ar 1, t(t))", all),
            ("mixed y x || g:, residuals(ar 1, t(t))", post),
            ("mixed y x || _all: R.c || g: z, cov(id)", all),
            ("mixed y x || g:, vce(robust)", all),
            ("mixed y x, stddev", all),
            (
                "xtmixed y x || g: z",
                "xtmixed; xtmixed, variance; estat sd, var",
            ),
            ("set level 90", ""),
            ("mixed y x || g:", "mixed; estat sd; estat sd, post"),
        ],
        5e-6,
    );
}

/// After the `me*` commands only the random-effects columns are in `r(table)`, unless `verbose` or
/// `post` is given, and the interval of a correlation is always that of its arctangent.
#[test]
fn wave2f_m17_estat_sd_me_parity() {
    let all = "estat sd; estat sd, level(90) eform; estat sd, verbose eform; estat sd, notable;
        estat sd, post coeflegend; estat sd";
    run_m17(
        "wave2f_m17_estat_sd_me",
        &[
            ("melogit d x || g: z, cov(un)", all),
            ("melogit d x || g: z, nocons || g:, or", all),
            ("melogit d x || g: ibn.w#c.z, cov(id)", all),
            ("meologit o x || g:", all),
            (
                "meologit o || g:",
                "estat sd, verbose eform; estat sd, eform; estat sd, post eform",
            ),
            ("mepoisson k x || g:, vce(robust)", all),
            ("metobit y x || g:, ll(-1)", all),
            (
                "melogit d x",
                "estat sd; estat sd, foo; estat sd, verbose; estat sd, post",
            ),
            ("metobit y x, ll(-1)", all),
        ],
        2e-5,
    );
    run_m17(
        "wave2f_m17_estat_sd_xtmelogit",
        &[(
            "xtmelogit d x || g: z, cov(un) variance or",
            "xtmelogit; estat sd; estat sd, verbose; estat sd, post",
        )],
        2e-3,
    );
}

/// After `mean` and `svy: mean` `estat sd` gives the standard deviations of the variables, from the
/// variances of their means in a simple random sample. The strata outside the subpopulation count
/// in that sample.
#[test]
fn wave2f_m17_estat_sd_mean_parity() {
    let all = "srs; estat sd; estat sd, variance; estat sd, srs nolegend;
        estat sd, srssubpop var verb";
    let refused = "estat sd, va; estat sd x; estat sd, level(90); estat sd, novar variance;
        estat sd, variance(1); estat sd, no";
    run_m17(
        "wave2f_m17_estat_sd_mean",
        &[
            ("gen h = 1 + mod(g, 3)", ""),
            (
                "gen double p = cond(mod(t, 11), 1 + mod(t * 7, 5) / 3 + h, 0)",
                "",
            ),
            ("gen fp = 40 + h", ""),
            ("replace x = . in 5/9", ""),
            ("mean x y", all),
            ("mean x y, over(h)", refused),
            ("mean x y, over(h)", "estat sd; estat sd, srssubpop"),
            (
                "mean x y [pw=p] if d, vce(cluster g)",
                "estat sd; estat sd, srs",
            ),
            ("version 15: mean x y [pw=p], over(h)", "estat sd"),
            ("version 15: mean x y [fw=h]", "estat sd"),
            ("svyset g [pw=p], strata(h)", ""),
            ("svy: mean x y", all),
            ("svy, subpop(d): mean x, over(h)", all),
            ("svy, subpop(if h == 2): mean x y", all),
            ("svyset g [pw=p], strata(h) fpc(fp)", ""),
            ("svy: mean x, over(d)", all),
            ("svy, subpop(if h == 2): mean x y", all),
            ("svyset t [pw=p], strata(g)", ""),
            ("svy: mean x if t != 1 | g > 1, over(d)", "srs; estat sd"),
            ("replace g = 99 in 1", ""),
            ("svy: mean x, over(d)", "srs; estat sd"),
            ("svy: total x", "estat sd"),
            ("svy: regress y x", "estat sd"),
            ("proportion d", "estat sd, foo"),
        ],
        1e-9,
    );
}

/// `putdocx` takes the table that a mixed model or `estat sd` has on screen. `variance` and
/// `stddeviations` are allowed once each and not together, and options are in lowercase. Effects
/// that share a variance go by names that are unique in the dataset, or two of them by their full
/// names, unless what follows the last operator in the label exceeds 32 characters.
#[test]
fn wave2f_m17_displayed_table_parity() {
    let doc = r#"set level 95
program define doc, rclass
    capture putdocx clear
    putdocx begin
    capture putdocx table t1 = etable
    return scalar rc = _rc
    capture putdocx describe t1
    if !_rc return scalar rows = r(nrows)
    putdocx clear
end
program define code, rclass
    capture `0'
    return scalar rc = _rc
end"#;
    let mixed = "mixed y x || g:; doc; mixed, stddev; doc; estat sd; doc; estat sd, verbose; doc;
        quietly estat sd, verbose; doc; estat sd, post; doc; quietly mixed y x || g:; doc;
        xtmixed y x || g:, variance; doc; mixed y, nocons || g:; doc; estat sd, verbose; doc";
    let me = "melogit d x || g:, or; doc; melogit; doc; estat sd, notable; doc;
        mepoisson k x || g:; doc; metobit y x, ll(-1); doc; estat sd, post; doc";
    let metric = |fit: &str| {
        let shown = [
            "var",
            "stddev",
            "nostddev",
            "novar stddev",
            "variance nostddev",
        ];
        let refused = [
            "va",
            "stdd",
            "variance stddev",
            "stddev(1)",
            "var novar",
            "stddev stddev",
        ];
        let shown = shown.map(|form| format!("{fit} {form}"));
        let refused = refused.map(|form| format!("code {fit} {form}"));
        [shown.join("; "), refused.join("; ")].join("; ")
    };
    let long = "set level 95
gen double long_name_alpha = cos(_n * 0.6)
gen double long_name_beta = sin(_n * 0.9)
gen double v_long0010 = cos(_n * 1.7)
gen double v_long0011 = sin(_n * 1.9)
gen double long_name_gamma = z + 0.2 * cos(_n * 1.7)
gen double v_long0012 = z - 0.3 * sin(_n * 1.9)
gen byte w_long_name_of_a_factor = w";
    let labels = "mixed y x || g: long_name_alpha long_name_beta, cov(id);
        mixed y x || g: v_long0010 v_long0011, cov(ex);
        mixed y x || g: long_name_gamma v_long0012, nocons cov(id); estat sd, verbose;
        mixed y x || g: ibn.w#c.long_name_gamma, nocons cov(id); estat sd, verbose;
        mixed y x || g: 1.w_long_name_of_a_factor, cov(id); estat sd, verbose variance";
    let capitals = "code mixed y x || g:, STD; code mixed y x || g:, std;
        code mixed y x || g:, Reml; code mixed y x, NOCONS || g:; code mixed y x || g: z, COV(id);
        code mixed y x || g: z, cov(ID); code mixed y x || g:, residuals(AR 1, t(t));
        code melogit d x || g:, NOLOG; code melogit d x || g:, Level(90);
        mixed y x || g:, level(); melogit d x || g:, level()";
    run_m17(
        "wave2f_m17_displayed_table",
        &[
            (doc, mixed),
            ("set level 95", me),
            ("set level 95", &metric("mixed y x || g:,")),
            ("set level 95", &metric("xtmixed y x || g:,")),
            (long, labels),
            ("set level 95", capitals),
        ],
        2e-5,
    );
}

/// Black-box Stata 19.5: the table that `putdocx` takes after `estat sd` has the numbers of
/// `r(table)`, also with `eform`, which exponentiates the first parameter of those without effects.
#[test]
fn wave2f_m17_etable_values() {
    let setup = r#"clear
set obs 240
gen int g = int((_n - 1) / 8) + 1
gen double x = sin(_n * 0.4)
gen double z = cos(_n * 0.6)
gen double y = 0.8 * x + 0.8 * sin(g * 2.1) + (0.7 * cos(g * 1.7) + 0.3 * sin(g * 2.1)) * z + sin(_n * _n)
gen byte d = y > 0
gen byte o = 1 + (y > -0.3) + (y > 0.6)
program define cells
    args n
    matrix T = r(table)
    capture putdocx clear
    putdocx begin
    putdocx table t1 = etable
    putdocx save cells`n'.docx, replace
    file open cells using cells`n'.txt, write replace text
    if T[9, 1] == 1 file write cells "exp(b)" _n
    forvalues j = 1/`=colsof(T)' {
        foreach i in 1 2 5 6 {
            if T[`i', `j'] < . file write cells (strtrim(string(T[`i', `j'], "%9.0g"))) _n
        }
    }
    file close cells
end
"#;
    let models = [
        "melogit d x || g: z, cov(un)",
        "meologit o || g:",
        "metobit y x || g:, ll(-1)",
    ];
    let forms = [
        "",
        "eform",
        "verbose eform",
        "post eform",
        "eform level(90)",
    ];
    let mut script = setup.to_string();
    let mut n = 0;
    for model in models {
        for form in forms {
            script += &format!("quietly {model}\nestat sd, {form}\ncells {n}\n");
            n += 1;
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut session = rustata_kernel::session::StataSession::new(dir.path());
    let run = session.run_script(&script).expect("the script runs");
    assert_eq!(run.rc, 0, "{}", run.output);
    for n in 0..n {
        let document = std::fs::File::open(dir.path().join(format!("cells{n}.docx"))).unwrap();
        let mut document = zip::ZipArchive::new(document).unwrap();
        let mut document = document.by_name("word/document.xml").unwrap();
        let document = std::io::read_to_string(&mut document).unwrap();
        let cells = std::fs::read_to_string(dir.path().join(format!("cells{n}.txt"))).unwrap();
        assert!(cells.lines().count() >= 4, "table {n}: {cells}");
        for cell in cells.lines() {
            assert!(document.contains(&format!(">{cell}<")), "table {n}: {cell}");
        }
    }
}

/// The `etable` command shows the estimates as their own command does. `estat sd` changes the level
/// of that display after `mixed`, and after `xtmelogit` with `verbose`. Posted results are shown at
/// the level of the session, after `me*` commands at the one of the time they are shown.
#[test]
fn wave2f_m17_etable_after_estat_sd_parity() {
    let interval = r#"set level 95
program define ci, rclass
    etable, cstat(_r_ci, nformat(%9.4f)) keep(x) export(ci.txt, replace)
    mata: ci = cat("ci.txt")
    mata: st_local("ci", select(ci, strpos(ci, "[") :> 0)[1])
    local ci = subinstr(subinstr("`ci'", "[", "", 1), "]", "", 1)
    return scalar lower = real(word("`ci'", 1))
    return scalar upper = real(word("`ci'", 2))
end"#;
    let all = "ci; estat sd, level(80); ci; quietly estat sd, level(70) verbose; ci;
        estimates store m; ereturn clear; estimates restore m; ci;
        estat sd, post level(80); ci; set level 90; ci; set level 95";
    let me = "ci; estat sd, eform level(80); ci; estat sd, notable level(80); ci;
        summarize x; ci; estat sd, verbose eform; ci; estat sd, post eform level(80); ci;
        set level 90; ci; estimates store p; set level 80; estimates restore p; ci; set level 95";
    run_m17(
        "wave2f_m17_etable_after_estat_sd",
        &[
            (interval, ""),
            ("mixed y x || g:, level(90)", all),
            ("xtmixed y x || g:", all),
            ("melogit d x || g:, or", me),
            ("melogit d x || g:, level(90)", all),
            ("metobit y x || g:, ll(-1)", me),
            ("meologit o x || g:, or level(90)", me),
        ],
        2e-4,
    );
    run_m17(
        "wave2f_m17_etable_after_xtmelogit",
        &[(interval, ""), ("xtmelogit d x || g:, or", all)],
        2e-3,
    );
}

/// The first of several `level()` options counts, and an empty one is the default level. The second
/// one after a `me*` command, or the third one of `mixed` and `xtmelogit`, has to be the default
/// level and the last one. The options in `residuals()` are `t()` and `by()`, with no other names.
#[test]
fn wave2f_m17_repeated_options_parity() {
    let codes = r#"set level 90
program define code
    gettoken row 0 : 0
    capture noisily quietly `0'
    mat CODES[`row', 1] = _rc
    if !CODES[`row', 1] mat CODES[`row', 2] = r(level)
end"#;
    let levels = "level() level()|level() level(80)|level(80) level()|level(80) level(95)|
        level(80) level(90)|level(90) level(80)|level(90) level(90)|level(80) level(5)|
        level(5) level(80)|level( ) level(80)|level(80) level( )|level(80) level() level(70)|
        level() level(80) level(70)|level(80) level(70) level(90)|level(80) level() level()|
        level() level(80) level()|level(80) level(70) level() level()|level() level() level()";
    let residuals = "ar 1, t(t)|ar1, t(t)|ar, t(t)|ar 1, T(t)|ar 1, time(t)|ar 1, foo(t)|ar 1|
        ar 1, t(t) t(t)|ar 1, t(t) foo|ar 1, t(nosuch)|ar 1, t(t x)|ar 0, t(t)|ar x, t(t)|
        ar 1 2, t(t)|ind, t(t)|ind, foo(t)|ind 1|i|bogus|AR 1, t(t)|";
    let mut commands = Vec::new();
    for cmd in ["mixed y", "xtmixed y", "melogit d", "xtmelogit d"] {
        let name = cmd.split(' ').next().unwrap();
        commands.push(format!("{cmd} x || g:"));
        for levels in levels.split('|').map(str::trim) {
            commands.push(format!("{name}, {levels}"));
            commands.push(format!("estat sd, {levels}"));
        }
    }
    for levels in levels.split('|').map(str::trim) {
        commands.push(format!("mixed y x || g:, {levels}"));
        if levels.matches("level").count() == 2 {
            commands.push(format!("melogit d x || g:, {levels}"));
        }
        commands.push(format!("estat sd, post {levels}"));
    }
    for cmd in ["mixed", "xtmixed"] {
        for residuals in residuals.split('|').map(str::trim) {
            commands.push(format!("{cmd} y x || g:, residuals({residuals})"));
        }
    }
    let mut lines = vec![M17_SETUP.to_string(), codes.to_string()];
    lines.push(format!("mat CODES = J({}, 2, 0)", commands.len()));
    for (i, command) in commands.iter().enumerate() {
        lines.push(format!("code {} {command}", i + 1));
    }
    lines.push("matrix CODES = CODES".to_string());
    run_m14("wave2f_m17_repeated_options", &lines, 1e-12);
}

/// `estat` leaves nothing in `r()` when it fails; `level()` takes at most two decimals.
#[test]
fn wave2f_m17_estat_sd_options_parity() {
    let mixed = "estat SD; estat s; estat sd x; estat sd in 1; estat sd, sd; estat sd, Post;
        estat sd, pos; estat sd, verb; estat sd, va; estat sd, eform; estat sd, notable;
        estat sd, coeflegend; estat sd, variance variance; estat sd, variance novariance;
        estat sd, variance, post; estat sd, , variance; estat sd, level(95.123);
        estat sd, level(1e1); estat sd, level(9); estat sd, cformat(abc);
        estat sd, vari level(90) level(80) cformat(%9.3f) nofvlab,; estat sd, cnsr; estat sd, cns;
        estat sd, fvwrapon(wo); estat sd, fvwrapon(w); estat ,; estat; estat , sd;
        estat sd, level(); estat sd, level( ); estat sd, fvwrap(); estat sd, fvwrap( );
        estat sd, cformat( )";
    let melogit = "estat sd, variance; estat sd, nocnsreport; estat sd, level(90) level(80);
        estat sd, post post; estat sd, post foo; estat sd, noverbose cnsreport";
    run_m17(
        "wave2f_m17_estat_sd_options",
        &[
            ("mixed y x || g:", mixed),
            ("melogit d x || g:", melogit),
            ("regress y x", "estat sd; estat; estat foo, x; estat ,"),
            ("mean x", "estat; estat ,; estat foo"),
            ("ereturn clear", "estat sd"),
            ("svyset g", ""),
            ("svy: tabulate w d", "estat sd"),
        ],
        2e-5,
    );
}

/// Black-box Stata 19.5: the regression that gives a panel's variance omits a level whose sum of
/// squares is at most 1e-19, so that a tiny panel keeps errors even if its level explains it. If
/// no level varies, the slope and its standard error are zero.
#[test]
fn wave2f_m17_xtunitroot_tiny_parity() {
    let setup = r#"program define ur
    gettoken tag 0 : 0
    preserve
    clear
    gettoken periods 0 : 0
    quietly set obs `=4 * `periods''
    gen int id = ceil(_n / `periods')
    bysort id: gen int t = _n
    xtset id t
    gen double base = sin(_n * _n * 0.37) + 0.3 * cos(_n * 1.1)
    gettoken y 0 : 0
    gen double y = `y'
    capture noisily xtunitroot llc y, `0'
    mat `tag' = _rc
    restore
    if `tag'[1, 1] exit
    foreach s in tds td p_tds delta se_delta Var_ep sbar N {
        mat `tag' = (`tag', r(`s'))
    }
end"#;
    let forms = "30 \"cond(id == 2, 1e-10 * 0.7^t, base)\" lags(0)
        30 \"cond(id == 2, 1e-10 * 0.7^t, base)\" lags(1) noconstant
        30 \"cond(id == 2, 1e-10 * (t >= 3), 1e-10 * base)\" lags(1)
        30 \"cond(id == 2, 1e-12 * (t >= 3), base)\" lags(0) trend
        30 \"cond(id == 2, 1e-7 * (t >= 3), base)\" lags(0) trend
        30 \"cond(id >= 2, 3e-10 * 0.7^t, base)\" lags(aic 3)
        6 \"1e-12 * base\" lags(3)
        6 \"1e-12 * base\" lags(2) noconstant
        6 \"1e-12 * base\" lags(1) trend
        6 \"base\" lags(4)
        30 \"t == 30\" lags(0)
        30 \"t == 30\" lags(0) trend
        30 \"id == 1 & t == 30\" lags(0)
        30 \"cond(id == 2, t == 30, base)\" lags(0)
        30 \"5\" lags(0)
        30 \"1e-12 * 0.7^t\" lags(0) noconstant";
    let mut lines = vec![setup.to_string()];
    for (i, form) in forms.lines().enumerate() {
        lines.push(format!("ur u{i} {}\nmatrix u{i} = u{i}", form.trim()));
    }
    run_m14("wave2f_m17_xtunitroot_tiny", &lines, 1e-7);
}

/// The data of [`M18_SETUP`] without its programs.
fn m18_data() -> &'static str {
    M18_SETUP.split("program define").next().unwrap()
}

const M18_SETUP: &str = r#"clear
set obs 60
gen int t = _n
tsset t
gen double x = sin(_n * 0.7) + 0.3 * cos(_n * 1.9)
gen double z = cos(_n * 0.31)
gen double e = 0
replace e = 0.6 * L.e + sin(_n * _n) in 2/l
gen double y = 1 + 0.5 * x - 0.3 * z + e
gen int c = ceil(_n / 6)
gen byte f = mod(_n, 3)
gen int g = ceil(_n / 20)
gen int tg = _n - 20 * (g - 1)
gen byte one = 1
gen double five = 5
gen double near = 5 + 1e-7 * y
gen str1 s = "a"
gen double yg = cond(inlist(t, 1, 12, 13, 30), ., y)
gen int cm = cond(inlist(t, 1, 20, 21, 22, 60), ., c)
gen double walk = sum(e)
gen double steep = 1.05^t + 0.01 * e
save base, replace
program define fitted
    * fitted TAG command: the return code and, after prais, every macro, scalar and matrix of e()
    gettoken tag 0 : 0
    capture `0'
    mat `tag' = _rc
    if !inlist(_rc, 0, 430) | "`e(cmd)'" != "prais" exit
    foreach kind in macros scalars matrices {
        local names : e(`kind')
        hashed `tag' "`: list sort names'"
    }
    local names : e(macros)
    local names : list sort names
    local all
    foreach m of local names {
        local all "`all' `m' = `e(`m')';"
    }
    hashed `tag' "`all'"
    hashed `tag' "`: colfullnames e(b)'"
    local names : e(scalars)
    local names : list sort names
    foreach s of local names {
        mat `tag' = (`tag', e(`s'))
    }
    quietly count if e(sample)
    mat `tag' = (`tag', r(N))
    if colsof(e(b)) {
        mata: st_matrix("VV", vech(st_matrix("e(V)"))')
        mat `tag' = (`tag', e(b), VV)
    }
    if "`e(tranmeth)'" == "prais" & "`e(clustvar)'" == "" & abs(e(rho)) < 1 & colsof(e(b)) mat `tag' = (`tag', e(beta))
    if "`e(vcetype)'" != "" & colsof(e(b)) {
        mata: st_matrix("VV", vech(st_matrix("e(V_modelbased)"))')
        mat `tag' = (`tag', VV)
    }
    * eight columns, which need fewer names in the golden file
    mata: VV = st_matrix("`tag'"); VV = (VV, J(1, mod(-cols(VV), 8), 0))
    mata: st_matrix("`tag'", rowshape(VV, cols(VV) / 8))
end
program define rc
    * rc TAG command: append the return code
    gettoken tag 0 : 0
    capture `0'
    mat `tag' = (nullmat(`tag'), _rc)
end"#;

/// Runs `fits`, one command per line, on the data of [`M18_SETUP`]; a line that starts with `>`
/// changes the data for the lines after it and `use` restores them.
fn m18_fits(name: &str, fits: &str) {
    let mut lines = vec![M18_SETUP.to_string()];
    for (i, line) in fits.lines().map(str::trim).enumerate() {
        match line.strip_prefix('>') {
            Some("use") => lines.push("use base, clear".to_string()),
            Some(change) => lines.push(change.trim().to_string()),
            None => lines.push(format!("fitted p{i} {line}\nmatrix p{i} = p{i}")),
        }
    }
    run_m14(name, &lines, 1e-7);
}

/// Compares only the return code of each of `commands`.
fn m18_codes(name: &str, setup: &str, commands: &[String]) {
    let mut lines = vec![M18_SETUP.to_string(), setup.to_string()];
    for (i, chunk) in commands.chunks(20).enumerate() {
        for command in chunk {
            lines.push(format!("rc r{i} {command}"));
        }
        lines.push(format!("matrix r{i} = r{i}"));
    }
    run_m14(name, &lines, 0.0);
}

/// Black-box Stata 19.5: everything that `prais` leaves in `e()`, by option.
#[test]
fn wave2f_m18_prais_options_parity() {
    m18_fits(
        "wave2f_m18_prais_options",
        "prais y x z
        prais y x z, twostep
        prais y x z, corc twostep level(90)
        prais y x z, rhotype(freg)
        prais y x z, rhotype(tscorr)
        prais y x z, rhotype(theil)
        prais y x z, rhotype(nagar)
        prais y x z, vce(robust)
        prais y x z, vce(cluster c)
        prais y x z, vce(hc2)
        prais y x z, hc3 corc
        prais y x z, noconstant vce(robust)
        prais y x z, hascons
        prais y x one, hascons vce(cluster c)
        prais y x z, savespace nodw nolog
        prais y x z, iterate(1) vce(robust)
        prais y x, tolerance(0.1)
        prais y x z, robust rhotype(dw) corc
        prais y
        prais y, noconstant
        prais y, vce(cluster c) corc
        prais y x, corc, if t > 5, robust",
    );
}

/// Black-box Stata 19.5: of columns that span each other only after the transformation, Stata
/// keeps those with the largest remaining sums of squares; the model test leaves out the last
/// column only if it is kept, or the only one. Without variation left there is no `e(ll)`, and
/// a time step is one only if it is exactly `delta()`. A regressor with a sum of squares of at most
/// 1e-19 is omitted from the start, and an outcome may be constant in the regressions if it is not
/// where a cluster is missing.
#[test]
fn wave2f_m18_prais_collinear_parity() {
    m18_fits(
        "wave2f_m18_prais_collinear",
        ">gen int id = cond(_n < 2, 1, cond(_n < 23, 2, cond(_n < 41, 3, 4)))
        >bysort id (t): gen int pt = _n
        >xtset id pt
        >gen double u = 3 * mod(_n, 4) * (id > 1)
        >gen double v = 5 * (id > 1) - u
        >gen double w = 1000 * (id > 1) - x
        >gen double s0 = 0.001 * (id > 1) + 0.0005 * z
        prais y x ib2.id, corc vce(robust)
        prais y x u v, corc
        prais y x u v, corc vce(robust)
        prais y s0 x z, corc vce(cluster c)
        prais y x z s0, corc hc3 twostep
        prais y w x, corc vce(robust)
        prais y x one x, hascons vce(robust)
        prais y one one, hascons vce(robust)
        prais y, hascons hc2
        >use
        prais y x if mod(t, 2), rhotype(dw) vce(robust)
        >gen double tiny = 5e-11 * cos(t * 0.29)
        prais y x tiny, twostep
        prais y tiny x, hascons twostep
        >replace cm = . if inrange(t, 29, 31)
        >replace y = 0 if cm < .
        prais y x, vce(cluster cm) twostep
        >use
        >gen double tc = 1.9e12 + (_n - 1) * 86400000 + 10 * (_n > 30)
        >tsset tc, delta(86400000)
        prais y x
        prais y L.x, corc",
    );
}

/// Black-box Stata 19.5: an observation without its predecessor in the sample is scaled by
/// `sqrt(1 - rho^2)`, and dropped with `corc` or if `|rho| > 1`. One without a cluster stays out
/// of the regressions but is still the predecessor of the next; one without a panel belongs to a
/// panel of its own missing value, and one without a time is left out.
#[test]
fn wave2f_m18_prais_samples_parity() {
    m18_fits(
        "wave2f_m18_prais_samples",
        "prais yg x z
        prais yg x z, corc vce(robust)
        prais yg x z, rhotype(theil) twostep
        prais y x z, vce(cluster cm)
        prais y x z, vce(cluster cm) corc rhotype(tscorr)
        prais yg x z, vce(cluster cm) noconstant
        prais y x if t < 5
        prais y x if mod(t, 3), rhotype(dw)
        prais walk x
        prais walk, corc
        prais steep x
        prais steep x, rhotype(nagar) twostep
        prais y i.f c.x##c.z, vce(robust)
        prais y c.z#i.f 1.f#i.g if mod(t, 7), rhotype(tscorr)
        prais y c.z#c.x#c.x x, corc vce(hc2)
        prais D.y cL.x#c.z, vce(cluster cm)
        prais y x x o.z one
        prais y D.x L(0/2).z
        prais D.y LD.x, corc
        prais near x, noconstant
        by g: prais y x
        >xtset g tg
        prais y x z, corc vce(cluster g)
        prais y x i.g, twostep
        by g: prais y x
        by g: prais y x if tg > 3, corc
        >gsort -t
        prais y x
        >use
        >replace t = 2 * t
        >tsset t, delta(2)
        prais y x z
        >tsset t
        prais y x z, rhotype(tscorr)
        >use
        >replace g = . in 27/29
        >replace g = .a in 30/31
        >xtset g tg
        prais y x z
        prais y x, corc vce(cluster g)
        >replace tg = . in 10/12
        >xtset g tg
        prais y x, rhotype(tscorr)
        >tsset, clear
        prais y x z",
    );
}

/// Black-box Stata 19.5: return codes of the options, the variable lists and the order in which
/// `prais` finds errors.
#[test]
fn wave2f_m18_prais_return_codes_parity() {
    let options = "CORC cor two twos tw rhotype() rhotype(reg) rhotype(re) rhotype(fre) rhotype(tsc) \
        rhotype(ts) rhotype(th) rhotype(t) rhotype(nag) rhotype(na) rhotype(DW) rhotype(foo) rh(dw) \
        nocon has ha h sav nodw dw nolog nol log level(5) level(100) level() l(90) \
        iterate(0) iterate(-1) iterate(2.5) iterate(.) it(20) i(5) tolerance(0) tolerance(-1) \
        tolerance(.) tolerance(2) tolerance(x) to(1) vce() vce(r) vce(ols) vce(o) vce(HC2) vce(hc1) \
        vce(cluster) vce(cluster_nosuch) vce(bootstrap) vce(oim) cluster() cl(c) cluster(nosuch) \
        c(c) ro hc2 noheader nohead nohe notable notab nop beta bet eform(x) or coeflegend \
        coefl cformat(%9.3f) cformat(foo) noomitted vsquish baselevels nofvlabel fvwrap(2) \
        fvwrapon(word) fvwrapon(foo) plus trace detail foo foo(1) post offset(z) maximize \
        omit nocoefl selegend emptyc nobasel noallbase fvlab lstr nolstr cnsr nocnsreport \
        novsquish noci nopv nopvalues noabbrev markdown noh head tab savesp tr nobe notrac nodet \
        nosave nocor notwo nohas norob nohc2 nosse nomse cformat() cformat(%9s) cformat(%td) \
        fvwrap() fvwrapon() fvwrapon(wi) level(95.05) level(_) iterate(1e2) iterate(2147483648) \
        tolerance(1d-4) tolerance(.a) tolerance(inf) cluster(L.c) cluster(1) vce(_) \
        c(%9.2f) cf(%9.2f) cforma(%9.2f) pf(%9.2f) sfor(%9.2f) cf(foo) cf() cf e(x) ef(x) efor(x) \
        de(x) dep(x) depname(nosuch) depname(x_z) depname(L.x) depname() \
        iterate(-2147483648) iterate(-2147483649) tolerance(-1e400)";
    let pairs = [
        "corc corc",
        "twostep twostep",
        "rhotype(dw) rhotype(dw)",
        "level(90) level(95)",
        "level(90) level(5)",
        "noconstant noconstant",
        "noconstant hascons",
        "dw nodw",
        "log nolog",
        "hc2 hc3",
        "robust vce(cluster c)",
        "robust vce(ols)",
        "robust hc2",
        "robust cluster(c)",
        "cluster(c) hc2",
        "cluster(c f)",
        "vce(robust) vce(ols)",
        "vce(cluster c t)",
        "vce(cluster nosuch)",
        "vce(cluster L.c)",
        "beta beta",
        "ssesearch twostep",
        ", corc",
        "noci nopvalues",
        "noci coeflegend",
        "noci noci",
        "vsquish novsquish",
        "omitted noomitted",
        "nobaselevels allbaselevels",
        "cnsreport cnsreport",
        "cformat() cformat(%9.2f)",
        "robust norobust",
        "norobust norobust",
        "norobust vce(cluster c)",
        "hascons nohascons",
        "beta nobeta",
        "nodetail nodetail",
        "vce(robust) cluster(c)",
        "vce(cluster c) cluster(g)",
        "vce(cluster c) cluster(c)",
        "hc2 vce()",
        "level(90) level(95.09)",
        "level(90) level(95) level() level(50)",
        "level(90) level(95) level(50)",
        "level() level() level() level() level()",
        "cf(%9.2f) cformat(%9.3f)",
        "cf(%9.2f) cfo(%9.3f)",
        "ef(x) eform(x)",
        "cluster() cluster(c)",
        "cluster(c) cluster()",
        "cluster(c) vce(cluster c t)",
        "vce(cluster nosuch) hc2",
        "corc, in 5/40, level(90)",
        "corc, if t > 5, corc",
        "corc, [aw=x]",
        "corc, z",
        "corc,",
    ];
    let commands = "prais
        prais nosuch x
        prais y nosuch
        prais y nosuch, foo
        prais i.f x
        prais x##f y
        prais y x [aw=t]
        prais y x [fw=t], foo
        prais y nosuch [aw=t]
        prais y x if t > 100
        prais y x if t > 100, foo
        prais y x if t > 100, vce(cluster nosuch)
        prais y x if t > 100, hc2 vce(robust)
        prais y x if t > 100, vce(cluster c t) hc3
        prais y x if t > 100, dep(x)
        prais y x in 1
        prais y x in 1/2
        prais y x in 60/70
        prais y x if
        prais y x if f == 1
        prais y x if f == 1, corc
        prais y x if f == 1, rhotype(tscorr)
        prais y x if inlist(t, 1, 3, 5, 7, 8)
        prais y x if inlist(t, 1, 3, 5, 7, 8), rhotype(freg)
        prais y x if inlist(t, 1, 3, 5, 7, 8), rhotype(freg) corc
        prais y x if inlist(t, 1, 3, 5, 7, 8), rhotype(nagar)
        prais y x in 1/3, rhotype(nagar)
        prais y x z in 1/4, rhotype(nagar) corc
        prais y x i.f in 1, savespace
        prais y x one, savespace vce(cluster c)
        prais y x z, savespace vce(cluster c)
        prais y L.x, savespace vce(cluster x)
        prais s x
        prais y s
        prais y x, vce(cluster s)
        prais y y
        prais y y, noconstant
        prais five
        prais five x
        prais five x, noconstant
        prais five one, hascons
        prais near
        prais near x
        prais near one, hascons
        prais y i.t
        prais y = x
        prais y 5
        prai y x
        by f: prais y x
        by f, sort: prais y x";
    let mut all: Vec<String> = options
        .split_whitespace()
        .map(|o| format!("prais y x, {}", o.replace('_', " ")))
        .collect();
    all.extend(pairs.iter().map(|o| format!("prais y x, {o}")));
    all.extend(commands.lines().map(|c| c.trim().to_string()));
    all.extend(
        [
            "gsort -t",
            "prais y x",
            "prais y x, foo",
            "prais y y",
            "prais y x if t > 100",
            "tsset, clear",
            "prais y x",
            "prais y x, foo",
            "prais nosuch",
            "tsset t",
            "replace yg = 1e200 * y",
            "prais yg x",
        ]
        .map(String::from),
    );
    m18_codes("wave2f_m18_prais_return_codes", "", &all);
}

/// Black-box Stata 19.5: replays, predictions, tests and stored results after `prais`, and
/// `statsby` of it.
#[test]
fn wave2f_m18_prais_postestimation_parity() {
    let mut lines = vec![M18_SETUP.to_string()];
    lines.push("quietly prais y x z, level(80) vce(robust)\nmatrix t0 = r(table)".to_string());
    let replays = ["", ", level(90)", ", corc", ", nodw coeflegend"];
    for (i, replay) in replays.iter().enumerate() {
        let i = i + 1;
        lines.push(format!("quietly prais{replay}\nmatrix t{i} = r(table)"));
    }
    // `r(table)` holds the coefficients, also with `eform()` and without a table.
    for (i, options) in [
        "eform(x)",
        "notable level(90)",
        "eform(x) notable level(95.05)",
    ]
    .iter()
    .enumerate()
    {
        lines.push(format!(
            "quietly prais y x z, vce(robust) {options}\nmatrix e{i} = r(table)\nmatrix o{i} = (r(level), r(k_eform))"
        ));
    }
    for (i, options) in ["", "xb", "residuals", "stdp"].iter().enumerate() {
        lines.push(format!(
            "predict double q{i}, {options}\nquietly summarize q{i}\nmatrix q{i} = (r(N), r(mean), r(sd), r(min))"
        ));
    }
    lines.push(
        "test x z
matrix w = (r(F), r(p), r(df), r(df_r))
lincom x + z
matrix l = (r(estimate), r(se), r(df))
estimates store a
quietly prais y x, corc
estimates store b
quietly regress y x
estimates restore a
matrix b = e(b)
matrix s = (e(N), e(rho), e(dw), e(r2))
quietly count if e(sample)
matrix n = r(N)
estimates stats a b
matrix ic = r(S)
statsby _b _se rho=e(rho), by(g) clear: prais y x, corc
matrix d = _N
mkmat _all, matrix(m)
matrix colnames m = _
matrix m = m
use base, clear
xtset g tg
statsby, by(g) clear: prais y x, twostep
mkmat _all, matrix(u)
matrix u = u"
            .to_string(),
    );
    run_m14("wave2f_m18_prais_postestimation", &lines, 1e-7);

    let codes = [
        "prais, level(90)",
        "prais, foo",
        "prais, noheader",
        "prais, level(5)",
        "prais, vce(robust)",
        "prais, rhotype(dw)",
        "prais, twostep",
        "prais, corc corc",
        "prais, cformat(%9.2f)",
        "prais, cformat()",
        "prais, noci",
        "prais, notable",
        "prais, nocorc",
        "prais, lstretch",
        "prais, lstretc",
        "prais, level(90) level(95) level()",
        "prais, level(90) level(80)",
        "prais, level() level() level() level()",
        "prais, level(90), noci",
        "prais if t > 3",
        "prais [aw=t]",
        "predict double q5, stdf",
        "predict double q6, cooksd",
        "predict double q7, rstandard",
        "estat ic",
        "estat vce",
        "estat summarize",
        "estat hettest",
        "estat dwatson",
        "estat vif",
        "prais y x, iterate(1)",
        "prais",
        "prais, level(90)",
        "prais, foo",
        "regress y x",
        "prais",
        "prais, foo",
    ]
    .map(String::from);
    m18_codes(
        "wave2f_m18_prais_after_codes",
        "quietly prais y x z",
        &codes,
    );
}

/// Black-box Stata 19.5: `statsby` runs the command on all of the data, `if` in the group, so
/// that the lags at the edges of a group come from the rows around it.
#[test]
fn wave2f_m18_statsby_series_parity() {
    let mut lines = vec![m18_data().to_string()];
    lines.push(
        "gen byte late = t > 25
gen byte top = tg > 9
save base, replace
program define lagged
    syntax varlist(ts) [if] [in]
    marksample touse
    regress `varlist' if `touse'
end"
        .to_string(),
    );
    let fit = "b=_b[L.x] se=_se[L.x] n=e(N)";
    let cases = [
        (
            "xtset g tg",
            format!("{fit} rho=e(rho), by(g) clear: prais y x L.x if tg > 5"),
        ),
        (
            "xtset g tg",
            format!("{fit}, by(g) clear: regress y x L.x if tg > 5 & t != 33"),
        ),
        (
            "xtset g tg",
            format!("{fit}, by(top) total clear: regress y x L.x i.g"),
        ),
        (
            "xtset g tg",
            format!("{fit} if tg > 3, by(g top) clear: regress y x L.x, robust"),
        ),
        (
            "xtset g tg",
            format!("{fit}, by(top) clear: lagged y x L.x"),
        ),
        (
            "xtset g tg",
            "m=r(mean) n=r(N), by(top) clear: summarize D.y".to_string(),
        ),
        (
            "xtset g tg",
            "b=_b[x] n=e(N), by(top) clear: regress y x z".to_string(),
        ),
        (
            "tsset t",
            format!("{fit} rho=e(rho) dw=e(dw), by(late) clear: prais y x L.x, corc"),
        ),
        (
            "tsset t",
            format!("{fit}, by(f) clear: capture regress y x L.x D.z"),
        ),
    ];
    for (i, (set, command)) in cases.iter().enumerate() {
        lines.push(format!(
            "use base, clear\n{set}\nstatsby {command}\nmkmat _all, matrix(s{i})\nmatrix s{i} = s{i}"
        ));
    }
    // Single precision.
    run_m14("wave2f_m18_statsby_series", &lines, 1e-6);
}

/// Black-box Stata 19.5: `statsby` tries the command on all of the data with `in 1/l`, then with
/// an `if`, then without both, looks through `capture`, `quietly`, `noisily` and `version`, and
/// gives a command that takes no qualifier the rows of the group.
#[test]
fn wave2f_m18_statsby_commands_parity() {
    let setup = r#"gen byte late = t > 25
gen byte top = tg > 9
gen byte third = ceil(tg / 7)
gen byte __statsby_0 = 1
save base, replace
program define noqual, rclass
    syntax varlist(ts)
    regress `varlist'
    return scalar b = _b[x]
    return scalar n = e(N)
end
program define onlyin, rclass
    syntax varlist(ts) [in]
    regress `varlist' L.x `in'
    return scalar b = _b[L.x]
    return scalar n = e(N)
end
program define onlyif, rclass
    syntax varlist(ts) [if]
    regress `varlist' L.x `if'
    return scalar b = _b[L.x]
    return scalar n = e(N)
end
program define ignores, rclass
    regress y x L.x
    return scalar b = _b[L.x]
    return scalar n = e(N)
end
program define strict, rclass
    * strict LOW HIGH: refuses samples or data of another size
    syntax anything [if] [in]
    marksample touse, novarlist
    tokenize `anything'
    count if `touse'
    if r(N) < `1' error 459
    if _N > `2' error 198
    regress y x L.x if `touse'
    return scalar b = _b[L.x]
    return scalar n = e(N)
end
program define sorting, rclass
    syntax varlist [if] [in] [, tag(string)]
    marksample touse
    sort g tg
    regress `varlist' L.x if `touse'
    return scalar b = _b[L.x]
    return scalar n = e(N)
end
program define nested, rclass
    syntax [if] [in]
    marksample touse
    preserve
    keep if `touse'
    statsby b=_b[L.x], by(third) clear: prais y x L.x, twostep
    summarize b
    return scalar b = r(mean)
    return scalar n = r(N)
    restore
end
program define both
    * both EXPRESSIONS command: by late and by top, the return code, and b and n of two groups
    gettoken values 0 : 0, parse("|")
    gettoken bar 0 : 0, parse("|")
    local row
    foreach by in late top {
        quietly use base, clear
        quietly xtset g tg
        capture statsby `values', by(`by') clear: `0'
        local rc = _rc
        local row `row' `rc'
        forvalues i = 1/2 {
            foreach v in b n {
                local value .
                if `rc' == 0 local value = `v'[`i']
                local row `row', `value'
            }
        }
        if "`by'" == "late" local row `row',
    }
    mat found = nullmat(found) \ (`row')
end"#;
    let r = "b=r(b) n=r(n)";
    let (lag, own) = ("b=_b[L.x] n=e(N)", "b=_b[x] n=e(N)");
    let commands = [
        (lag, "quietly: version 15, missing: prais y x L.x"),
        (own, "quietly: version 15, missing: glm y x"),
        (
            lag,
            "version 14: capture: version 15, missing: regress y x L.x",
        ),
        (
            lag,
            "quietly: eststo m1, title(a): prais y x L.x if tg > 4, twostep",
        ),
        (lag, "eststo, title(b: reg): regress y x L.x"),
        (own, "prais y x, eform(ratio: mean) twostep"),
        (r, "sorting y x, tag(a: reg)"),
        (r, "noqual y x"),
        (r, "capture noqual y x"),
        (r, "noqual y x if x > -1"),
        (r, "capture onlyin y x"),
        (r, "quietly onlyif y x if t != 44"),
        (r, "ignores"),
        (r, "strict 1 100"),
        (r, "strict 1 50"),
        (r, "strict 50 100"),
        (r, "nested"),
        ("b=r(b) n=r(n) if tg > 3", "ignores"),
        ("b=r(b) n=r(n) in 5/50", "noqual y x"),
        ("b=_b[L.x] n=e(N) in 5/50", "regress y x L.x"),
        ("b=e(k) n=e(N)", "var y x, lags(1)"),
        ("b=_se[L.x] n=e(N)", "newey y x L.x, lag(2) force"),
        ("b=_se[L.x] n=e(N)", "xtreg y x L.x, fe"),
        ("b=r(N) n=r(N)", "describe, short"),
    ];
    let mut script = format!("{}\n{setup}\n", m18_data());
    for (values, command) in commands {
        script += &format!("both {values} | {command}\n");
    }
    script += "matrix list found\n";
    // Single precision.
    let _guard = engine_lock();
    run(&DiffCase::new("wave2f_m18_statsby_commands", script)
        .require_matrices(["found"])
        .tolerances(1e-6, 1e-6)
        .with_reference_ssc_packages(["estout"])
        .timeout_secs(120));
}

/// `prais` options whose rules are not known yet stop with `r(199)`.
#[test]
fn wave2f_m18_prais_fails_closed() {
    for option in ["mse1", "mse1 ssesearch", "constant noconstant"] {
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        let program = format!(
            "clear\nset obs 20\ngen t = _n\ntsset t\ngen x = sin(t)\ngen y = x + cos(t * t)\nprais y x, {option}\n"
        );
        let error = session.run_script(&program).unwrap_err();
        assert_eq!(error.rc(), 199, "{option}");
    }
}

/// Black-box Stata 19.5: `residuals()` takes a whole number as the order of `ar` (`r(7)`) and
/// empty `by()` and `t()`, but no option twice; of repeated `level()` the last one may differ from
/// `c(level)` by a relative 0.001.
// Good test, 2026-12-23: a rewrite of ar() order parsing in mixed returned error 7 instead of
// Stata's 198 for negative orders.
#[test]
fn wave2f_m18_mixed_options_parity() {
    let structures = "ar 1, t(yr)|ar, t(yr)|ar1, t(yr)|ar(1), t(yr)|ar_1, t(yr)|ar +1, t(yr)\
        |ar 01, t(yr)|ar 1.0, t(yr)|ar 1e0, t(yr)|ar 0.5, t(yr)|ar 1.5, t(yr)|ar NaN, t(yr)\
        |ar -1, t(yr)|ar 0, t(yr)|ar ., t(yr)|ar 1 2, t(yr)|ar 1,, t(yr)|ar 1, by() t(yr)\
        |ar 1, by()|ar 1, t()|ar 1, t() t(yr)|ar 1, t(yr) t()|ar 1, by() by() t(yr)|ar 1.0\
        |ind|ind,|ind,,|ind, t()|ind, by()|ind, t() by()|ind, t(nosuch)|ind, foo|ind, t() t()\
        |ind, by() by()|ind 1|ind(1)|ind_1|, t(yr)|,||ar 1, t(yr), t(yr)|ar 1, t(yr),|ar 1, t(yr,)\
        |ind, by(),|ar 100, t(yr)|ar 100, t(nosuch)|ar 100|ar 99999999999999999999, t(yr)\
        |ar 00000000000000000000001, t(yr)|in,,|ar if|ar 1 in 1/9, t(yr)|using a|[aw=x]|ar = 3|=3|in1";
    let mut all = Vec::new();
    for command in ["mixed", "xtmixed"] {
        all.extend(
            structures
                .split('|')
                .map(|r| format!("{command} y x || k:, residuals({r}) nolrtest")),
        );
    }
    let levels = [
        (95, "94.9 94.94 94.98 94.985 95.02 95.06 95.1"),
        (50, "49.9 49.95 50.05"),
        (10, "10 10.01 10.02"),
        (99, "98.9 99.05"),
    ];
    let kinds = [
        (
            "mixed y x || k:",
            "level(80) level(70)",
            ["mixed", "estat sd"].as_slice(),
        ),
        ("melogit d x || k:", "level(80)", &["melogit"]),
    ];
    for (fit, first, replays) in kinds {
        all.push(fit.to_string());
        for (level, last) in levels {
            all.push(format!("set level {level}"));
            for l in last.split_whitespace() {
                let replay = |r: &&str| format!("{r}, {first} level({l})");
                all.extend(replays.iter().map(replay));
            }
        }
        all.push("set level 95".to_string());
    }
    let setup = "gen int k = ceil(_n / 6)
bysort k: gen int yr = _n
gen byte d = y > 1";
    m18_codes("wave2f_m18_mixed_options", setup, &all);
}

/// Black-box Stata 19.5: `prais, ssesearch` looks for the `rho` with the least sum of squares by
/// parabolas and golden sections. It leaves the regression that it tried last, but the best `rho`,
/// and the text of `rhotype()` as it was written.
#[test]
fn wave2f_m19_prais_ssesearch_parity() {
    m18_fits(
        "wave2f_m19_prais_ssesearch",
        "prais y x z, ssesearch
        prais y x z, sse corc
        prais y x z, ssesearch vce(robust) level(90)
        prais y x z, ssesearch vce(cluster c) corc
        prais y x z, ssesearch hc3 noconstant
        prais y x z, ssesearch tolerance(1e-3) rhotype(Any  text)
        prais y x z, ssesearch tolerance(1e-3) rhotype(\" any  text \")
        prais y x z, ssesearch tolerance(2) rhotype(dw)
        prais y x z, ssesearch iterate(0) nodw
        prais y x z, ssesearch iterate(3) savespace
        prais y x z, ssesearch iterate(5)
        prais y x one, ssesearch hascons
        prais y, ssesearch
        prais y, ssesearch noconstant
        prais y L.x i.f c.x#c.z if t > 5, ssesearch
        prais y x if mod(t, 7), ssesearch
        prais y x if inrange(t, 14, 22), ssesearch tolerance(1e-3)
        prais y x if inrange(t, 41, 46), ssesearch tolerance(1e-3) corc
        prais y x if inrange(t, 17, 22), ssesearch tolerance(1e-3) noconstant
        >xtset g tg
        prais y x z, ssesearch vce(cluster g)
        >use
        >replace e = 0
        >replace e = -0.7 * L.e + sin(_n * _n) in 2/l
        >replace y = 1 + 0.5 * x + e
        prais y x, ssesearch
        prais y x z, ssesearch corc iterate(4)
        >replace e = -0.97 * L.e + sin(_n * _n) in 2/l
        >replace y = 1 + 0.5 * x + e
        prais y x, ssesearch tolerance(1e-4)
        >replace y = t + 0.01 * e
        prais y x, ssesearch
        >replace y = (-1.25)^t + 0.01 * e
        prais y x if t < 26, ssesearch tolerance(1e-4)
        >replace y = 1.05^t + 0.01 * e
        prais y x, ssesearch tolerance(1e-4)",
    );
}

/// Black-box Stata 19.5: an outcome whose variation is at most 1e-19, or a share of 1e-9 of its
/// sum of squares, stops `prais` with `r(459)`, but not without regressors. A search that
/// `iterate()` stops gives `r(430)`.
#[test]
fn wave2f_m19_prais_return_codes_parity() {
    let setup = "gen double unit = (x + cos(1.3 * t)) / 10
quietly summarize unit
replace unit = (unit - r(mean)) / sqrt(r(Var) * 59)
gen double own = unit + 0.1
gen double sq = own^2
quietly summarize sq
replace own = own / sqrt(r(sum))
gen double w = .";
    let mut commands = Vec::new();
    for size in ["1e-9", "3.4e-10", "3e-10", "1e-10", "1e-12", "0"] {
        commands.push(format!("replace w = unit * {size}"));
        commands.extend(
            [
                "prais w x",
                "prais w x, corc twostep",
                "prais w x, ssesearch",
                "prais w",
                "prais w x one, hascons",
            ]
            .map(String::from),
        );
        commands.push(format!("replace w = own * {size}"));
        commands.extend(["prais w x, noconstant", "prais w, noconstant"].map(String::from));
    }
    for share in ["1.1e-9", "0.9e-9", "1e-10"] {
        commands.push(format!("replace w = 1 + unit * sqrt(60 * {share})"));
        commands.extend(["prais w x", "prais w x, noconstant"].map(String::from));
    }
    commands.extend(
        [
            "prais y x, ssesearch iterate(1)",
            "prais y x, ssesearch iterate(2)",
            "prais y x, ssesearch iterate(-1)",
            "prais y x, ssesearch tolerance(.)",
            "prais y x, ssesearch tolerance(0)",
            "prais y x z, ssesearch tolerance(0) corc",
            "prais y x, ssesearch rhotype(foo)",
            "prais y x, rhotype(foo)",
            "prais y x, ssesearch twostep",
            "prais y x, ssesearch rhotype(dw) rhotype(dw)",
            "prais y x, ssesearch vce(foo)",
            "prais y x, ssesearch(2)",
            "prais y x, ss",
            "prais y x, s",
            "prais y nope, ssesearch",
            "prais y x if t > 60, ssesearch",
            "prais y x if t > 59, ssesearch",
            "prais y x if mod(t, 2), ssesearch corc",
        ]
        .map(String::from),
    );
    m18_codes("wave2f_m19_prais_return_codes", setup, &commands);
}

/// The groups and programs for the `statsby` cases of [`m19_groups`].
const M19_GROUPS: &str = r#"gen byte late = t > 25
gen byte part = cond(t <= 25, 1, cond(t <= 50, 2, .))
gen byte front = cond(t <= 10, ., cond(t <= 40, 1, 2))
gen byte away = cond(t <= 25, 1, cond(t <= 50, 2, .a))
gen str1 letter = cond(t <= 25, "a", cond(t <= 50, "b", ""))
gen double unit = cond(t > 25, y, 1.02^t + 0.01 * e)
gen double low = cond(t <= 25, ., y)
gen str1 lead = cond(t <= 10, "", letter)
gen byte ext = cond(t <= 15, 1, cond(t <= 30, 2, cond(t <= 45, .a, .b)))
gen byte exu = cond(t <= 30, 1, cond(t <= 45, .a, 1))
save base, replace
program define onlyin, eclass
    syntax varlist(ts) [in]
    prais `varlist' `in', twostep
end
program define both, eclass
    syntax varlist(ts) [if] [in]
    marksample touse
    prais `varlist' if `touse', twostep
    if e(N) < 30 error 459
end
program define words, eclass
    syntax anything(name=arg) [if] [in] [, robust]
    prais y x `if' `in', twostep `robust'
end
program define free, eclass
    prais y x, twostep
end
program define groups
    * groups TAG DATA | statsby ...: the return code and the numbers of the result
    gettoken tag 0 : 0
    gettoken data 0 : 0, parse("|")
    gettoken bar 0 : 0, parse("|")
    quietly use base, clear
    quietly `data'
    capture statsby `0'
    local rc = _rc
    mat `tag' = `rc'
    if `rc' exit
    local order : sortedby
    capture drop letter
    capture drop lead
    mkmat _all, matrix(`tag')
    mat `tag' = (J(rowsof(`tag'), 1, `: list sizeof order'), `tag')
end
program define takesin, eclass
    syntax varlist(ts) [in]
    regress `varlist' L.x `in'
end
program define takesif, eclass
    syntax varlist(ts) [if]
    regress `varlist' L.x `if'
end
program define takesnone, eclass
    syntax varlist(ts)
    regress `varlist' L.x
end
program define eststo2, eclass
    syntax anything(name=arg) [if] [in]
    prais y x `if' `in', twostep
end"#;

/// `statsby` commands, each after a command that prepares the data: the return code, or whether
/// the result counts as sorted and its numbers, in single precision.
fn m19_groups(name: &str, cases: &[String]) {
    let mut lines = vec![m18_data().to_string(), M19_GROUPS.to_string()];
    for (i, case) in cases.iter().enumerate() {
        lines.push(format!("groups h{i} {case}\nmatrix h{i} = h{i}"));
    }
    let _guard = engine_lock();
    let mats = (0..cases.len()).map(|i| format!("h{i}"));
    run(&DiffCase::new(name, lines.join("\n") + "\n")
        .require_matrices(mats)
        .tolerances(1e-6, 1e-6)
        .with_reference_ssc_packages(["estout"])
        .timeout_secs(120));
}

/// Black-box Stata 19.5: the groups of `statsby` get the command without its `capture`, but all of
/// the text behind `eststo:`; with an `in` if they follow each other from the first observation
/// on; the expressions read all of the data; and what follows a colon in the arguments of a
/// program stays behind the qualifiers and a comma.
#[test]
fn wave2f_m19_statsby_groups_parity() {
    let fit = "b=_b[x] rho=e(rho) n=e(N)";
    let mut cases = Vec::new();
    // `capture`, and groups that fail.
    for command in [
        "capture prais unit x, iterate(7)",
        "version 15: capture prais unit x, iterate(7)",
        "quietly: capture: version 15, missing: prais unit x, iterate(7)",
        "capture: eststo m1: prais unit x, iterate(7)",
        "eststo m1: capture prais unit x, iterate(2)",
        "capture both y x",
        "eststo m1: capture both y x",
        "capture prais y x, iterate(1)",
        "capture regress low x",
        "capture regress y x if late",
        "noisily capture prais y nope",
    ] {
        cases.push(format!("tsset t | {fit}, by(late) clear: {command}"));
    }
    cases.push("tsset, clear | b=_b[x], by(late) clear: capture regress low x".to_string());
    // `in` and `if`.
    for by in ["part", "part, missing", "front", "letter", "late", "f"] {
        cases.push(format!("tsset t | {fit}, by({by}) clear: onlyin y x"));
    }
    for (own, last) in [
        (" if t <= 50", ""),
        (" in 1/40", ""),
        ("", " in 1/45"),
        ("", " in 2/45"),
    ] {
        cases.push(format!(
            "tsset t | {fit}{own}, by(part) clear: onlyin y x{last}"
        ));
    }
    for by in ["part", "away, missing"] {
        cases.push(format!("tsset t | {fit}, by({by}) total clear: onlyin y x"));
    }
    // The expressions.
    for expression in [
        "n=_N b=_b[x]",
        "n=(e(N) / _N) b=(_b[x] * x[3])",
        "b=(y) n=(_n)",
        "b=(_b[x] + x[30])",
    ] {
        for command in [
            "prais y x, twostep",
            "regress y x",
            "eststo: prais y x, twostep",
        ] {
            cases.push(format!(
                "xtset g tg | {expression}, by(late) clear: {command}"
            ));
        }
        cases.push(format!(
            "tsset, clear | {expression}, by(late) total clear: regress y x"
        ));
    }
    // The colon.
    for command in [
        "words 1:2",
        "words 1",
        "words (1:2)",
        "words \"1:2\"",
        "words 1:2, robust",
        "words 1, robust: 2",
        "capture free a:b",
        "free a, robust: b",
        "free: b if t < 50",
    ] {
        for by in ["late", "f"] {
            cases.push(format!("tsset t | {fit}, by({by}) clear: {command}"));
        }
        cases.push(format!("tsset t | {fit}, by(late) total clear: {command}"));
    }
    m19_groups("wave2f_m19_statsby_groups", &cases);
}

/// Black-box Stata 19.5: the result of `statsby` is ordered by the `by()` values, the total among
/// them, but does not count as sorted. Groups with missing `by()` values come last where Stata
/// looks whether the groups follow each other. A command that takes no `if` still gets `in a/b` if
/// it had an `in`, and its total the qualifiers that did not work. If only the bare command works,
/// all groups are missing.
#[test]
fn wave2f_m19_statsby_order_parity() {
    let fit = "b=_b[x] n=e(N)";
    let mut cases = Vec::new();
    for data in ["tsset t", "tsset, clear"] {
        for by in [
            "ext exu, missing",
            "exu ext, missing",
            "exu, missing",
            "ext",
            "letter",
            "lead, missing",
        ] {
            for total in ["", " total"] {
                cases.push(format!(
                    "{data} | {fit}, by({by}) clear{total}: regress y x"
                ));
            }
        }
        for command in [
            "regress low x if t <= 25",
            "capture regress low x in 1/25",
            "regress low x if inrange(t, 12, 25)",
            "regress low nope if t <= 25",
            "capture",
            "quietly:",
            "version 15:",
            "capture: version 15: noisily",
        ] {
            for total in ["", " total"] {
                cases.push(format!("{data} | {fit}, by(ext) clear{total}: {command}"));
            }
        }
        cases.push(format!(
            "{data} | {fit}, by(letter) clear total: regress low x if t <= 25"
        ));
    }
    for command in ["regress y x", "regress y x if t > 1", "prais y x, twostep"] {
        cases.push(format!(
            "tsset t | s=(e(sample)) b=_b[x], by(late) clear: {command}"
        ));
    }
    for by in [
        "letter, missing",
        "lead, missing",
        "ext exu, missing",
        "exu ext, missing",
        "part",
    ] {
        cases.push(format!(
            "tsset t | b=_b[L.x] n=e(N), by({by}) clear: takesin y x"
        ));
        cases.push(format!(
            "tsset t | b=_b[L.x] n=e(N) in 1/55, by({by}) clear: takesin y x"
        ));
    }
    for own in ["in 1/50", "in 5/50", "if t <= 50"] {
        for program in ["takesin", "takesif", "takesnone"] {
            for (head, last) in [(own, ""), ("", own)] {
                cases.push(format!(
                    "tsset t | b=_b[L.x] n=e(N) {head}, by(late) total clear: {program} y x {last}"
                ));
            }
        }
    }
    cases.push(format!(
        "tsset t | {fit}, by(late) total clear: eststo2 1:2"
    ));
    m19_groups("wave2f_m19_statsby_order", &cases);
}

/// Black-box Stata 19.5: the file of `saving()` counts as sorted by the `by()` variables.
#[test]
fn wave2f_m19_statsby_saving_parity() {
    let code = format!(
        "{}\n{M19_GROUPS}
statsby b=_b[x] n=e(N), by(ext exu, missing) total saving(kept, replace): regress y x
use kept, clear
local order : sortedby
matrix order = `: list sizeof order'
mkmat ext exu b n, matrix(kept)
by ext exu: gen double k = _n
mkmat k, matrix(k)
",
        m18_data()
    );
    let _guard = engine_lock();
    run(&DiffCase::new("wave2f_m19_statsby_saving", code)
        .require_matrices(["order", "kept", "k"])
        .tolerances(1e-6, 1e-6));
}

const M20_SETUP: &str = r#"clear
set obs 40
gen int t = 1990 + _n
gen byte g = 1 + (_n > 20)
gen double u = sin(_n * 2.3)
gen double x = sin(_n * 0.7) + 0.4 * cos(_n * 1.9)
gen double y = x
replace x = . in 5
replace x = . in 29/30
replace y = . in 9/11
replace y = . in 1
gen double flat = 5
gen str1 s = "a"
tsset t, yearly
save base, replace
program define stores
    * stores TAG command: a row with the return code, everything in r(), the locals A and B, and
    * the order of the data
    gettoken tag 0 : 0
    quietly count if 0
    capture `0'
    mat ROW = _rc
    local order : sortedby
    local all "`A';`B';`order'"
    foreach kind in scalars macros matrices {
        local names : r(`kind')
        local `kind' : list sort names
        local all "`all';``kind''"
    }
    foreach m of local macros {
        local all "`all';`r(`m')'"
    }
    foreach s of local scalars {
        mat ROW = (ROW, r(`s'))
    }
    foreach m of local matrices {
        mat TABLE = r(`m')
        local all "`all';`: rownames TABLE';`: colnames TABLE'"
        mata: TABLE = vec(st_matrix("TABLE"))
        mata: st_matrix("ROW", (st_matrix("ROW"), sum(TABLE :* (1::rows(TABLE))), missing(TABLE)))
    }
    hashed ROW "`all'"
    mata: ROW = st_matrix("ROW")
    mata: ROW = (ROW, J(1, 14 - cols(ROW), 0))
    mata: st_matrix("ROW", ROW)
    mat `tag' = (nullmat(`tag') \ ROW)
end"#;

/// Compares what each of `commands` leaves in `r()`. One that starts with `>` changes the data for
/// those after it, and `>use` restores them.
fn m20_stores(name: &str, commands: &str) {
    let mut lines = vec![M20_SETUP.to_string()];
    let lists: Vec<&str> = commands.split(';').map(str::trim).collect();
    for (i, chunk) in lists.chunks(30).enumerate() {
        for line in chunk {
            lines.push(match line.strip_prefix('>') {
                Some("use") => "use base, clear".to_string(),
                Some(change) => change.trim().to_string(),
                None => format!("stores r{i} {line}"),
            });
        }
        lines.push(format!("matrix r{i} = r{i}"));
    }
    run_m14(name, &lines, 1e-7);
}

/// Black-box Stata 19.5: the Q statistic, its default lags, the order of its refusals, the series
/// of rows without a panel value, and the order of the data after it.
#[test]
fn wave2f_m20_wntestq_parity() {
    m20_stores(
        "wave2f_m20_wntestq",
        "wntestq x; wntestq y, lags(5); wntestq y, l(1); wntestq x, lags(-1);
        wntestq x if t <= 2010; wntestq x in 11/33, lags(4); wntestq x if mod(t, 2), lags(3);
        wntestq L.x; wntestq D2.y, lags(6); wntestq flat; wntestq x in 1/2; wntestq x in 1/3;
        wntestq x in 1/7; wntestq x, lags(36); wntestq x, lags(37); wntestq x, lags(0);
        wntestq x, lags(1.5); wntestq x, lags(2) lags(3); wntestq x, L(3); wntestq x y;
        wntestq; wntestq nosuch; wntestq s; wntestq x, foo; wntestq x if t > 3000, lags(0);
        wntestq x in 1, lags(0); wntestq x if t > 3000, foo; version 8: wntestq x, lags(4);
        > sort u; wntestq x, foo; wntestq x in 1/20, lags(4); > sort u; wntestq x, lags(0);
        > drop in 20/22; > tsset t; wntestq x, lags(4); > replace t = 2 * t;
        > tsset t, delta(2); wntestq x, lags(4); >use; > replace t = . in 37; > tsset t;
        wntestq x, lags(4); > tsset, clear; wntestq x; >use; > xtset g t; wntestq x; > sort u;
        wntestq x, lags(0); wntestq x if g == 1; wntestq x if t > 3000;
        > replace g = . if g == 2; > xtset g t; wntestq x; wntestq x if t > 2010; > drop g;
        wntestq x; >use; > replace x = . if g == 2; > xtset g t; wntestq x; > xtset g;
        wntestq x; >use; > replace g = cond(g == 1, .a, .b); > xtset g t; wntestq x;
        >use; > replace t = 1993.5 in 4; wntestq x, lags(3); > drop t;
        > gen double t = 1e16 + 4 * _n; > tsset t; > sort u; wntestq x, lags(4);
        wntestq x if _n > 1, lags(4)",
    );
}

/// Black-box Stata 19.5: the gaps by variable, over all variables, and by panel; open gaps at the
/// end of a panel; the data in another order; and the command below `version 13`.
#[test]
fn wave2f_m20_tsreport_parity() {
    m20_stores(
        "wave2f_m20_tsreport",
        "tsreport; tsreport x; tsreport x y, detail; tsreport x y, casewise detail;
        tsreport, detail; tsreport L.x D.y; tsreport x if t > 2000 in 3/39, detail;
        tsreport x in 5, detail; tsreport x in 4, detail; tsreport if t > 3000, detail;
        tsreport x, casewise; tsreport x y, casewise panel; tsreport, panel; tsreport, nopanel;
        tsreport x, nodetail; tsreport x, detail detail; tsreport x, foo; tsreport s;
        tsreport nosuch; tsreport i.g; > sort u; tsreport x in 1/10, detail;
        tsreport x if _n < 8, detail; version 12: tsreport in 1/10; > drop in 7/9;
        tsreport, detail; version 12: tsreport, report;
        version 12: tsreport, detail list panel; version 12: tsreport x;
        version 12: tsreport, casewise; version 13: tsreport, report;
        > replace t = 1995 in 3/4; tsreport; version 12: tsreport; > tsset, clear; tsreport;
        version 12: tsreport; >use; > replace t = t - 20 * (g - 1); > xtset g t; tsreport;
        tsreport, panel; tsreport, nopanel; tsreport x y, detail; tsreport x y, detail panel;
        tsreport x y, casewise detail panel; tsreport y if t != 2010, detail;
        tsreport y if t != 2010, detail panel; tsreport if t < 2005 | g == 1, detail;
        tsreport if t < 2005 & g == 2, detail; tsreport x if t > 2000 | g == 2, detail;
        tsreport if t != 2010 | g == 2, detail panel; version 12: tsreport;
        version 12: tsreport, panel; version 12: tsreport if t != 2010 | g == 2, panel;
        version 12: tsreport if t != 2010 | g == 2; > sort u; tsreport x in 5/30, detail;
        version 12: tsreport in 5/30; > replace g = . in 3/9; > xtset g t; tsreport x, detail;
        tsreport, detail panel; version 12: tsreport; version 12: tsreport, panel;
        > replace t = . in 12; > xtset g t; tsreport, detail; version 12: tsreport; > drop g;
        tsreport; >use; > replace t = 2 * t; > tsset t, delta(2); tsreport x, detail;
        > tsset t; tsreport if t < 3995, detail; >use; > replace t = t - 20 * (g - 1);
        > xtset g t; > drop if g == 1 & t > 2005 | g == 2 & inlist(t, 1998, 2010);
        tsreport, detail; tsreport if t < 2005; tsreport if g == 2 & t > 1995, detail;
        tsreport if t < 2005, panel; > replace g = cond(g == 1, .a, .b); > xtset g t; tsreport;
        tsreport, panel; version 12: tsreport; version 12: tsreport, panel; >use;
        > replace t = 1995 in 6/7; tsreport x, casewise; version 12: tsreport;
        > replace t = 1996 + (_n == 7) / 2 in 6/7; tsreport; version 12: tsreport; >use;
        > replace t = 2 * t; > tsset t, delta(2); > replace t = t + 1 if _n > 20; tsreport;
        > replace t = t - 2 in 40; tsreport",
    );
}

/// Black-box Stata 19.5: the locals that `_ts` sets, also where it fails, what `onepanel` leaves in
/// `r()`, and the order of its refusals and of the data.
#[test]
fn wave2f_m20_ts_parity() {
    m20_stores(
        "wave2f_m20_ts",
        "_ts A B; _ts A; _ts; _ts A B, sort; _ts A B, panel; _ts A B, sort onepanel;
        _ts A B if x > 0 in 1/9, s o; _ts A B C; _ts A B, foo; _ts A B if nosuch;
        _ts A B [aw=x]; _ts A B, nosort; _ts A B, sort sort; > sort u; _ts A B; _ts A B, sort;
        > tsset, clear; _ts A B; _ts A B, sort foo; >use; > xtset g t; > sort u; _ts A B;
        _ts A B if g == 1, sort; _ts A B, panel; _ts A B, sort panel; > sort u;
        _ts A B, sort onepanel; > sort u; _ts A B if g == 1, sort onepanel;
        _ts A B if g > 2, onepanel; _ts A B, panel onepanel; _ts A, onepanel; _ts B A, nopanel;
        > replace g = . if g == 2; _ts A B, onepanel; > drop g; _ts A B, panel;
        _ts A B, sort panel; _ts A B, sort; _ts A B; >use; _ts \"A\" `\"B\"', sort;
        _ts \"\" B, sort; _ts A \"\", sort; > gsort -t; _ts A B in 1/9, sort onepanel; > gsort -t;
        _ts A B if _n < 9, sort onepanel",
    );
}

/// Black-box Stata 19.5: `rhotype()` drops the quotes around words and keeps the blanks in them.
#[test]
fn wave2f_m20_prais_rhotype_parity() {
    let types = r#""a" "b";a "b   c" d;"  a   b  ";a   b;"a"b;"dw";tscorr "x";`"a "b c" d"';" ""#;
    let mut lines = vec![M20_SETUP.to_string()];
    for name in types.split(';') {
        lines.push(format!("prais y t, ssesearch rhotype({name})"));
        lines.push("local type `\"`e(rhotype)'\"'\nhashed types `\"`macval(type)'\"'".to_string());
    }
    lines.push("matrix types = types".to_string());
    run_m14("wave2f_m20_prais_rhotype", &lines, 1e-9);
}

/// Like [`m20_stores`] with rows of `width` cells and variables that suit unit-root tests: `z` is a random
/// walk, `w` one with a drift that depends on its changes, `v` stationary.
fn m21_stores(name: &str, width: usize, commands: &str) {
    let mut setup = M20_SETUP.replace("J(1, 14", &format!("J(1, {width}"));
    let variables = "set seed 21
gen double v = rnormal()
gen double z = sum(rnormal())
gen double w = rnormal()
replace w = 0.5 * w[_n-1] + w in 2/l
replace w = sum(w) + 0.1 * t
gen byte k = 1 + mod(_n, 3)
save base, replace";
    setup = setup.replace("save base, replace", variables);
    let mut lines = vec![setup];
    let lists: Vec<&str> = commands.split(';').map(str::trim).collect();
    for (i, chunk) in lists.chunks(30).enumerate() {
        for line in chunk {
            lines.push(match line.strip_prefix('>') {
                Some("use") => "use base, clear".to_string(),
                Some(change) => format!("quietly {}", change.trim()),
                None => format!("stores r{i} {line}"),
            });
        }
        lines.push(format!("matrix r{i} = r{i}"));
    }
    run_m14(name, &lines, 1e-7);
}

/// Black-box Stata 19.5: the statistics and critical values of `dfgls` by lag, its three choices of
/// a lag, the samples, and the order of its refusals.
#[test]
fn wave2f_m21_dfgls_parity() {
    m21_stores(
        "wave2f_m21_dfgls",
        18,
        "dfgls z; dfgls z, notrend; dfgls z, ers; dfgls z, notrend ers; dfgls w; dfgls w, not;
        dfgls w, maxlag(4); dfgls w, m(4) notrend ers; dfgls w, maxlag(1); dfgls w, maxlag(0);
        dfgls w, maxlag(0) notrend; dfgls w, maxlag(0) ers; dfgls w, maxlag(2); dfgls v;
        dfgls v, notrend maxlag(3); dfgls D.w; dfgls D.w, notrend; dfgls L2.w, maxlag(3);
        dfgls F.w in 3/30; dfgls w if t <= 2010; dfgls w in 5/25, maxlag(2); dfgls x;
        dfgls y; dfgls y in 12/40; dfgls w if mod(t, 2); dfgls w if t != 2000;
        dfgls w, maxlag(36); dfgls w, maxlag(37); dfgls w, maxlag(38); dfgls w, maxlag(39);
        dfgls w, maxlag(99); dfgls w, maxlag(100); dfgls w in 1/2, maxlag(0);
        dfgls w in 1/3, maxlag(0); dfgls w in 1/3; dfgls w in 7; dfgls w in 7, maxlag(100);
        dfgls w if t > 3000; dfgls w if t > 3000, foo; dfgls; dfgls w v; dfgls nosuch; dfgls s;
        dfgls w, maxlag(-1); dfgls w, maxlag(1.5); dfgls w, maxlag(1 2); dfgls w, trend;
        dfgls w, foo; dfgls w, lags(2); dfgls w [aw=k]; version 8: dfgls w, maxlag(3);
        > sort u; dfgls w; dfgls L.w in 1/20, maxlag(1); dfgls w, foo; > tsset, clear; dfgls w;
        dfgls nosuch; dfgls w if t > 3000; >use; > replace w = 1e6 * w; dfgls w;
        > replace w = 1e4 * w; dfgls w; dfgls w, maxlag(1); > replace w = 1e-18 * w; dfgls w;
        >use; > replace w = 2 * t + mod(t, 2); dfgls w; dfgls w, maxlag(1) notrend; >use;
        > xtset g t; dfgls w; dfgls w if g == 2; dfgls w if g == 1, maxlag(3) notrend;
        > replace g = . if g == 2; > xtset g t; dfgls w; dfgls w if t <= 2010;
        dfgls w if t > 2010, maxlag(1); > replace g = cond(_n == 1, ., 1); > xtset g t;
        dfgls w, maxlag(1); >use;
        > replace t = 3 * t; > tsset t, delta(3); dfgls w, maxlag(3); > tsset t; dfgls w;
        >use; > replace t = . in 40; > tsset t; dfgls w, maxlag(3); > replace t = . in 20;
        dfgls w, maxlag(3)",
    );
}

/// Black-box Stata 19.5: the critical values of `dfgls` in longer series, and what stays in `e()`
/// after it, also where it fails.
#[test]
fn wave2f_m21_dfgls_long_series_parity() {
    let mut lines = vec![
        "clear\nset seed 5\nset obs 320\ngen int t = _n\ntsset t".to_string(),
        "gen double y = sum(rnormal()) + 0.05 * t\ngen double x = rnormal()".to_string(),
    ];
    let mut copy = |tag: &str, call: &str| {
        let scalars = "N, maxlag, siclag, sicmin, maiclag, maicmin, optlag, optrmse";
        let scalars = scalars.replace(", ", "), r(");
        lines.push(format!("dfgls {call}"));
        lines.push(format!("matrix s{tag} = (r({scalars}))"));
        lines.push(format!("matrix m{tag} = r(results)"));
        lines.push(format!("matrix c{tag} = r(cvalues)"));
        lines.push(format!("matrix e{tag} = (e(N), e(df_r), e(rmse), e(b))"));
        lines.push(format!("matrix colnames e{tag} = a b c d e"));
    };
    for (i, last) in [320, 200, 99, 50, 26].iter().enumerate() {
        copy(&format!("a{i}"), &format!("y in 1/{last}, maxlag(12)"));
        copy(&format!("b{i}"), &format!("y in 1/{last}, notrend ers"));
    }
    copy("c", "y, ers");
    copy("d", "D.y, notrend maxlag(20)");
    for (i, call) in ["y if t > 500", "y in 1/9, maxlag(8)", "y if t != 9", "y"]
        .iter()
        .enumerate()
    {
        lines.push(format!("regress y x\ncapture dfgls {call}"));
        lines.push(format!("matrix f{i} = (_rc, e(N), e(df_r))"));
        lines.push(format!("count if e(sample)\ncapture predict double p{i}"));
        lines.push(format!("matrix p{i} = (r(N), _rc)"));
    }
    run_m14("wave2f_m21_dfgls_long_series", &lines, 1e-8);
}

/// Black-box Stata 19.5: `estat durbinalt` by lag order, with its three kinds of test, over gaps,
/// samples, weights and variance types, and the order of its refusals.
#[test]
fn wave2f_m21_durbinalt_parity() {
    m21_stores(
        "wave2f_m21_durbinalt",
        14,
        "> regress w z v; estat durbinalt; estat durbinalt, lags(1/4); estat durbinalt, l(3 1 2);
        estat durbinalt, lags(2) small; estat durbinalt, lags(1/2) robust; estat durb, r;
        estat durbinalt, nomiss0; estat durbinalt, lags(1/3) nomiss0 small;
        estat durbinalt, lags(1 3) nom robust; estat durbinalt, force; estat dur, lags(37);
        estat durbinalt, lags(38); estat durbinalt, lags(1 38); estat durbinalt, robust small;
        estat durbinalt, lags(0); estat durbinalt, lags(1.5); estat durbinalt, lags(2 2);
        estat durbinalt, foo; estat durbinalt w; estat durbinalt, small small; estat du;
        > regress y x; estat durbinalt; estat durbinalt, lags(1/3); estat durbinalt, lags(3) nom;
        estat durbinalt, lags(25) nomiss0; estat durbinalt, lags(1/3) robust;
        > regress w z if mod(t, 2); estat durbinalt; estat durbinalt, nomiss0;
        estat durbinalt, lags(2) small; > regress w z in 4/22; estat durbinalt, lags(1/2);
        > sort u; > regress w z in 1/25; estat durbinalt, lags(1/2);
        estat durbinalt, lags(1/2) nomiss0 robust; > sort t; > regress w v, noconstant;
        estat durbinalt, lags(1/2); > regress w; estat durbinalt, lags(1/2) small;
        > regress w L.w i.k c.z#c.v; estat durbinalt, lags(1/3); estat durbinalt, robust;
        > regress D.w L(1/2).z; estat durbinalt; > gen double z2 = 2 * z; > regress w z z2;
        estat durbinalt, lags(2); > regress w z [aw=k]; estat durbinalt, lags(2);
        > regress w z [fw=k]; estat durbinalt, lags(2) small; > regress w z [iw=k];
        estat durbinalt; > regress w z [pw=k]; estat durbinalt; estat durbinalt, force;
        > regress w z, vce(robust); estat durbinalt; estat durbinalt, lags(2) force;
        estat durbinalt, robust force; > regress w z, vce(hc3); estat durbinalt;
        estat durbinalt, lags(2) robust; > regress w z, vce(cluster k); estat durbinalt;
        estat durbinalt, force; estat durbinalt, robust small; > newey w z, lag(2);
        estat durbinalt; estat durbinalt, force; > poisson k z; estat durbinalt; > ereturn clear;
        estat durbinalt; > svyset _n; > svy: regress w z; estat durbinalt; > regress w z;
        > replace w = 1e10 * w; > regress w z; estat durbinalt, lags(1/2);
        estat durbinalt, robust; > replace w = 1e-22 * w; > regress w z;
        estat durbinalt, lags(1/2); >use; > regress w z; > tsset, clear; estat durbinalt;
        estat durbinalt, foo; estat durbinalt, lags(99); >use; > regress w z; > xtset g t;
        estat durbinalt; estat durbinalt, lags(99); > regress w z if g == 1; estat durbinalt;
        > replace t = 3 * t; > tsset t, delta(3); > regress w z; estat durbinalt, lags(1/2);
        > tsset t; estat durbinalt; estat durbinalt, nomiss0; > replace t = . in 12; > tsset t;
        > regress w z; estat durbinalt, lags(3); estat durbinalt, lags(36);
        estat durbinalt, lags(37); >use; > regress w L.w z; > sort u; estat durbinalt, lags(1/2);
        estat durbinalt, lags(2) nomiss0 small; > sort t; > newey w L.w D.z if t > 1995, lag(2);
        > sort u;
        estat durbinalt, robust force; > gsort -t; estat durbinalt, force; >use;
        > gen double line = 10 + 0.5 * t; > regress line; estat durbinalt, lags(1/2) nomiss0;
        estat durbinalt, lags(1/2) nomiss0 small; > replace line = (-1)^t;
        > regress line, noconstant; estat durbinalt, nomiss0; estat durbinalt;
        > replace line = t <= 1993; > regress line; estat durbinalt, lags(1/4) nomiss0;
        estat durbinalt, lags(3) nomiss0 small; > regress line L.line;
        estat durbinalt, lags(2) nomiss0; > regress line i.k in 1/7;
        estat durbinalt, lags(2) nomiss0; > regress g i.g x; estat durbinalt;
        > replace g = . if g == 2; > xtset g t; > regress w z; estat durbinalt, lags(1/2);
        estat durbinalt, lags(2) nomiss0; > replace t = t - 20 if g == .; > xtset g t;
        > regress w z; estat durbinalt, lags(1/2); > replace g = cond(g == 1, .a, .b);
        > xtset g t; > regress w z; estat durbinalt, lags(1/2); >use;
        > replace w = cond(_n == 1, 2e5, 1e5 + 0.5 * w[_n-1] + v); > regress w L.w i.k;
        estat durbinalt; estat durbinalt, nomiss0; estat durbinalt, lags(1/3) small;
        > replace w = cond(_n == 1, 2e7, 1e7 + 0.5 * w[_n-1] + v); > regress w L.w i.k;
        estat durbinalt; estat durbinalt, nomiss0 small;
        > replace w = cond(_n == 1, 2e9, 1e9 + 0.5 * w[_n-1] + 1e3 * v); > regress w L.w i.k;
        estat durbinalt; estat durbinalt, nomiss0 small;
        > replace w = v - 5.9e6 * (_n <= 3); > regress w i.k in 1/39;
        estat durbinalt, lags(5) nomiss0 small;
        > replace w = cond(_n == 1, v, 1 + 4e-16 * mod(_n, 5)); > regress z w i.k;
        estat durbinalt, nomiss0 small; estat durbinalt, lags(3) nomiss0",
    );
}

/// `smooth` and `draws` run `tssmooth` and `simulate`, and return a digest of the data they leave.
/// The globals `then` and `also` change the data that `smooth` has just `tsset`.
const M22_PROGRAMS: &str = r#"gen double z = 20 + 3 * sin(t) + u
drop s
gen byte short = t - 1931
gen same = x
save base, replace
program define smooth, rclass
    gettoken panel 0 : 0
    tsset `panel' t
    $then
    $also
    tssmooth `0'
    return add
    return local about "`:type s';`:format s';`:var label s';`:char s[tssmoother]';`=_N';`:type short'"
    gen double at = s * (2 + cos(t)) * g
    summarize at
    return scalar at = r(sum)
    tssmooth ma s = s, window(1) replace
    summarize s
    return scalar again = r(sum)
    return scalar kept = r(N)
end
program define draw, rclass
    drop _all
    set obs `1'
    gen x = rnormal()
    gen y = x + rnormal()
    summarize x
    return scalar mean = r(mean)
    return scalar big = r(max)
    if r(mean) > 0.2 exit 9
    regress y x
end
program define turn
    args v w
    regress z x `v'
    replace `v' = `w'
end
program define draws, rclass
    simulate `0'
    local about "`:char _dta[command]';`:data label';`=_N'"
    foreach v of varlist _all {
        local about "`about';`v';`:type `v'';`:format `v'';`:var label `v'';`:char `v'[expression]'"
        local about "`about';`:char `v'[is_eexp]';`:char `v'[coleq]';`:char `v'[colname]'"
        gen double at_`v' = `v' * _n
        summarize at_`v'
        return scalar at_`v' = r(sum)
    }
    return local about "`about'"
end"#;

fn m22_stores(name: &str, commands: &[String]) {
    series_stores(name, 24, M22_PROGRAMS, commands);
}

fn series_stores(name: &str, width: usize, programs: &str, commands: &[String]) {
    let setup = M20_SETUP.replace("J(1, 14", &format!("J(1, {width}"));
    let mut lines = vec![setup, programs.to_string()];
    for (i, chunk) in commands.chunks(30).enumerate() {
        let run = |command: &String| format!("use base, clear\nstores r{i} {command}");
        lines.extend(chunk.iter().map(run));
        lines.push(format!("matrix r{i} = r{i}"));
    }
    run_m14(name, &lines, 1e-7);
}

/// Black-box Stata 19.5: panels are smoothed one by one and all get the same number of new rows.
#[test]
fn wave2f_m22_tssmooth_parity() {
    let smooths = "ma s = zIF, window(2 1 2);ma s = yIF, window(3);exponential s = zIF
ma double s = xIF, weights(1 2 <3> .5);exponential double s = yIF, parms(.3) forecast(3)
exponential s = ln(u + 2)IF, s0(1);exponential s = xIF, samp0(4) forecast(2)
dexponential double s = zIF;dexponential s = xIF, parms(.4) forecast(2)
hwinters s = zIF, parms(.4 .2) forecast(4);hwinters double s = xIF, parms(.4 .2) diff
hwinters s = zIF, parms(.3 .3) s0(1 2);shwinters double s = zIF, parms(.4 .3 .2) period(4)
shwinters s = zIF, parms(.4 .3 .2) period(5) additive forecast(3)
shwinters s = uIF, parms(.4 .3 .2) period(3) forecast(1)
ma s = sum(z)IF, window(1 0 2);exponential s = z[_n-1]IF, parms(.4)
ma s = zIF;ma s = zIF, window(30);exponential s = zIF, parms(1.5);exponential z = xIF
exponential s = zIF, samp0(2) s0(1)
hwinters s = zIF, parms(.4);shwinters s = zIF, parms(.4 .3 .2) period(30)";
    let mut commands = Vec::new();
    for sample in ["", " if t > 1995", " in 3/30", " if g == 2"] {
        for smooth in smooths.replace("IF", sample).split([';', '\n']) {
            commands.push(format!("smooth g {smooth}"));
            commands.push(format!("smooth \"\" {smooth}"));
        }
    }
    // Repeated and missing times and panels, an integer time variable, and the default type.
    let changed = "global then replace t = 1993 in 5;smooth g ma s = z, window(1)
smooth g exponential s = z if g == 2, parms(.4);smooth \"\" hwinters s = z in 20/40, parms(.4 .2)
global then replace g = . in 31/40;smooth g ma s = z if mod(t, 3), window(1 0 1)
smooth g exponential s = z if t < 2015 | t > 2023, parms(.4)
global also replace t = 2025 in 35;smooth g ma s = z if g < ., window(1);global also
global then replace g = . in 1;smooth g exponential s = z if g < ., parms(.4) forecast(2)
smooth g exponential s = z, parms(.4);global then tsset g short
smooth g exponential s = z, parms(.4) forecast(3);smooth g ma s = z, window(1)
global then set type double;smooth g exponential s = z;smooth g hwinters s = x, parms(.4 .2)
smooth g dexponential double s = z, parms(.4);set type float;global then;smooth g nosuch s = z
smooth g exponential s = z, parms(.4 .3)";
    commands.extend(changed.split([';', '\n']).map(String::from));
    m22_stores("wave2f_m22_tssmooth", &commands);
}

/// Black-box Stata 19.5: a later run that fails leaves a row of missing values.
#[test]
fn wave2f_m22_simulate_parity() {
    let commands = "draws m=r(mean) r(big), reps(8) seed(3) nodots: draw 20
draws _b _se, reps(8) seed(4): draw 20;draws, reps(5) seed(5): regress z x
draws (slopes: b=_b[x] t=(_b[x]/_se[x])) n=e(N), reps(4) seed(3) double: draw 30
draws m=r(mean), reps(3) seed(3) saving(sims, replace double every(2)): draw 10
draws _b _se, reps(3): turn same u;draws _b _se, reps(3): turn u x
draws a=_b[same] b=_se[same], reps(3): turn same u;draws _b, reps(2): mlogit g x same if t > 2000
draws e(r2) _b[x], reps(3) dots(2) seed(9): draw 20;draws m=r(N), reps(3): summarize z if t > 2000
simulate m=r(mean): summarize z;simulate m=r(none), reps(2): summarize z
simulate m=r(mean), reps(2);simulate m=r(mean), reps(0): summarize z
simulate m=r(mean), reps(2) nosuch: summarize z";
    let commands: Vec<String> = commands.split([';', '\n']).map(String::from).collect();
    m22_stores("wave2f_m22_simulate", &commands);
}

/// `norms SEED` runs `drawnorm`, and returns a digest of the data and the place in the stream.
const M23_NORMS: &str = r#"mat M3 = (1, -2, 3)
mat S3 = (1, 2, .5)
mat C3 = (1, .5, .2 \ .5, 1, -.1 \ .2, -.1, 1)
mat V3 = (4, 1, .2 \ 1, 1, -.3 \ .2, -.3, 9)
mat B3 = (1, .9, -.7 \ .9, 1, .8 \ -.7, .8, 1)
mat U3 = (4, 1, .2, 1, -.3, 9)
program define norms, rclass
    gettoken seed 0 : 0
    unab old : _all
    set seed `seed'
    capture drawnorm `0'
    return scalar rc = _rc
    return scalar N = r(N)
    local about "`=_N';`c(k)';`c(changed)';`c(filename)';`:data label'"
    unab new : _all
    local new : list new - old
    gen double at = 0
    foreach v of local new {
        local about "`about';`v';`:type `v'';`:format `v'';`:var label `v''"
        replace at = at * 1.3 + `v' * (2 + cos(_n))
    }
    summarize at
    return scalar at = r(sum)
    return scalar next = runiform()
    return local about "`about'"
end"#;

/// Black-box Stata 19.5: `drawnorm` reads a list of new variables as `syntax newvarlist` does, and
/// draws one variable after the other in the type of the output.
#[test]
fn wave2f_m23_drawnorm_parity() {
    let lists = "b1-b4;b1-b22, n(50) clear;double b1;double b1-b3;double(b1 b2) float(c d) e
float (b1-b4);b08-b11 c;float b1 double b2 c;b1-b2 c1-c3, double;b1-b1;x1-x3 double y1-y2, clear
(b1-b3);int b1 b2;byte b;double b1 b2, float;b3-b1;b1-;b1-c3;b*;double;double x;str5 b;t;b b
b1-b3 b2;b1.c;_n;b if t > 3;b in 1/3;b, nosuch;1b;, clear";
    let options = "means(M3);means(1, -2, 3) clear n(12);sds(S3);corr(C3);corr(C3) sds(S3) means(M3)
cov(V3) double;cov(V3) means(M3) clear n(30);cov(U3) cstorage(upper)
cov(4 1 1 .2 -.3 9) cstorage(lower);corr(B3);corr(B3) forcepsd;cov(B3) forcepsd double;cov(V3) sds(S3)
cov(V3) corr(C3);corr(V3);cov(C3) means(1 2);sds(1, -1, 2);cov(NO);corr(1, .5 \\ .5, 1);n(7);n(99)
n(2.5) clear;n(0) clear;seed(12) clear n(5);seed(abc);cov(V3) cstorage(bad);tol(1e-3) corr(C3)";
    let split = |text: &str| -> Vec<String> { text.split([';', '\n']).map(String::from).collect() };
    let mut commands: Vec<String> = Vec::new();
    for (i, list) in split(lists).iter().enumerate() {
        commands.push(format!("norms {} {list}", i + 1));
    }
    for (i, options) in split(options).iter().enumerate() {
        commands.push(format!("norms {} b1-b3, {options}", i + 50));
    }
    let wide =
        "set type double;norms 3 b1-b3, corr(C3);norms 3 float b1 b2, sds(2 3);set type float";
    commands.extend(split(wide));
    series_stores("wave2f_m23_drawnorm", 8, M23_NORMS, &commands);
}

/// `rc COMMAND` returns only the return code: what `simulate` leaves in `r()` after an error is that
/// of its last call.
const M23_CODES: &str = r"program define rc, rclass
    capture `0'
    return scalar rc = _rc
end";

/// Black-box Stata 19.5: rows without a time or a panel value count for the starting values, and
/// can let a smoother go on. A panel without any value stops some of the smoothers.
#[test]
fn wave2f_m23_tssmooth_parity() {
    // No times, times or panels missing at an end, a panel without values and one with one.
    let changes = [
        ("\"\"", "replace t = . in 25/40", "tsset t"),
        (
            "g",
            "replace t = . if inlist(_n, 18, 19, 20, 39, 40)",
            "tsset g t",
        ),
        ("g", "replace t = . in 21", "tsset g t"),
        ("g", "replace g = . in 27/40", "tsset g t"),
        ("g", "replace g = . in 30/40", "replace t = . in 40"),
        ("g", "replace z = . if g == 2", ""),
        ("g", "replace z = . if g == 2 & t != 2015", ""),
    ];
    let smooths = "ma s = z, window(1 1 2);exponential s = z, parms(.4);exponential s = z
exponential s = z, parms(.4) samp0(2);dexponential s = z, parms(.4);hwinters s = z, parms(.4 .2)
hwinters s = z, parms(.4 .2) samp0(3);hwinters s = z, parms(.4 .2) diff
shwinters s = z, parms(.4 .3 .2) period(4);shwinters s = z, parms(.4 .3 .2) period(4) additive";
    let mut commands = Vec::new();
    for (panel, then, also) in changes {
        commands.push(format!("global then {then}\nglobal also {also}"));
        // Refused: the seasons of panels beside rows without a time, or without the first value.
        let timeless = panel == "g" && (then.contains("t = .") || also.contains("t = ."));
        let refused = |smooth: &str| {
            timeless && smooth.starts_with("shwinters")
                || then.contains("2015") && smooth.ends_with("additive")
        };
        for smooth in smooths.split([';', '\n']).filter(|s| !refused(s)) {
            commands.push(format!("smooth {panel} {smooth}"));
        }
    }
    commands.push("global then replace t = tq(1990q1) + _n\nglobal also tsset t, quarterly".into());
    for length in [1, 4, 5, 9] {
        for option in ["", " additive", " samp0(2)", " samp0(3)"] {
            let smooth = format!("shwinters s = z in 1/{length}, parms(.4 .3 .2){option}");
            commands.push(format!("smooth \"\" {smooth}"));
        }
    }
    series_stores("wave2f_m23_tssmooth", 20, M22_PROGRAMS, &commands);
}

/// Gaps in the time beside rows without a time or a panel, starting seasons that reach into rows
/// without a panel, and `additive` with such rows behind the only panel stop with `r(199)`: Stata
/// counts these periods in ways of its own. So do, beside rows without a time, the seasons of
/// several panels or of one without its first value, and the search of `dexponential` beside both.
#[test]
fn wave2f_m23_tssmooth_fails_closed() {
    let late = "replace z = . in 9\nreplace t = 11 in 9\nreplace t = . in 10/12\ntsset t";
    let apart = "replace g = . in 7/12\nreplace t = _n - 6 in 7/12";
    let gap = format!("{apart}\nreplace t = 9 in 12\ntsset g t");
    let seasons = format!("{apart}\ntsset g t");
    let empty = format!("{seasons}\nreplace z = . in 7/12");
    let panels = "replace g = 2 in 8/12\nreplace t = _n - 7 in 8/12\nreplace t = . in 7\ntsset g t";
    let early = "replace z = . in 1\nreplace t = . in 8/12\ntsset t";
    let few = "replace t = . in 4\ndrop in 5/12\ntsset t";
    for (rows, smooth) in [
        (early, "shwinters s = z, parms(.4 .3 .2) period(4)"),
        (few, "dexponential double s = z"),
        (panels, "dexponential s = z"),
        (&seasons, "dexponential s = z, samp0(2)"),
        (late, "exponential s = z, parms(.4)"),
        (late, "dexponential s = z"),
        (late, "hwinters s = z, parms(.4 .3)"),
        (&gap, "exponential s = z, parms(.4)"),
        (&seasons, "shwinters s = z, parms(.4 .3 .2) period(4)"),
        (
            &seasons,
            "shwinters s = z, parms(.4 .3 .2) period(4) additive",
        ),
        (
            &empty,
            "shwinters s = z, parms(.4 .3 .2) period(4) additive",
        ),
        (
            &empty,
            "shwinters s = z if _n != 6, parms(.4 .3 .2) period(2) additive",
        ),
        (panels, "shwinters s = z, parms(.4 .3 .2) period(2)"),
        (
            panels,
            "shwinters s = z, parms(.4 .3 .2) period(2) additive",
        ),
    ] {
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        let data = "clear\nset obs 12\ngen g = 1\ngen t = _n\ngen z = 10 + _n + sin(_n)";
        let program = format!("{data}\n{rows}\ntssmooth {smooth}\n");
        let error = session.run_script(&program).unwrap_err();
        assert_eq!(error.rc(), 199, "{smooth}: {error}");
    }
}

/// Black-box Stata 19.5: only the first colon ends the prefix, pieces of the list can be in quotes,
/// and `simulate "command" list` is the first form, with names and labels of its own.
#[test]
fn wave2f_m23_simulate_parity() {
    let commands = r#"draws _b[x] _se[x], reps(2): mixed z x || g:
draws _b[x], reps(2) nodots: mixed z x if t > 1995 || g:, reml
draws _b[x], reps(2): mixed z   x [pw=g] in 3/40 || g: , ml
draws a=r(mean), reps(2): version 14: summarize z;draws "a=r(mean)", reps(3) seed(3): draw 20
draws "a=r(mean)" "b=r(big)", reps(3) seed(3): draw 20
draws "a=r(mean) b=r(big)" c=r(mean), reps(3) seed(3): draw 20
draws a="r(mean)" "b"=r(big), reps(3) seed(3): draw 20;draws "_b" "_se", reps(2): regress z x
draws a=r(mean), reps(3) seed(3): "draw" 20;draws a=r(N), reps(2): "summarize" z if t > 2000, detail
draws "draw 20" a=r(mean) b=r(big), reps(4)
draws "draw 20" r(mean) c=(r(big)/2) r(big), reps(4) double dots
draws "draw 20" "a=r(mean)" "r(big)", reps(3);draws "regress z x" _b _se, reps(2)
draws "regress z x i.g" n=e(N) _b, reps(2);draws "regress z x" b=_b[x] t=(_b[x]/_se[x]), reps(2)
draws "quietly summarize   z  if g==1,  detail" m=r(p50) none=r(none), reps(2)
draws "sureg (z x) (u x same)" _b, reps(2);draws "ologit g x" _b, reps(2)
draws "draw 20" a=r(mean), reps(3) saving(first) replace every(1)
draws "xi: regress z x i.g" _b, reps(2);draws "regress z c.x#c.u x u" _b, reps(2)
draws "mlogit g x" _b, reps(2);draws "ologit g x" _se _b, reps(2)
draws "sureg (z x) (u _c)" _b, reps(2)
draws "sureg (z x) (u x same)" e(N) _se, reps(2)
draws g=(length("c, d")) m=r(N), reps(2): summarize z
rc simulate "draw 20" a=r(mean), reps(3) saving(first);rc simulate "summarize z" a=r(mean)
rc simulate "summarize z" a=r(mean), reps(0);rc simulate "summarize z" a=r(mean), reps(2) seed(1)
rc simulate "summarize z" a=r(mean) a=r(N), reps(2);rc simulate "summarize z" a=r(mean)/r(N), reps(2)
rc simulate "summarize z", reps(2)
rc simulate "summarize z" a=r(mean), reps(2): summarize z
rc simulate a=r(mean), reps(2):: summarize z;rc simulate a=r(mean), reps(2): : summarize z
rc simulate "", reps(2): summarize z;rc simulate "a=r(mean)+1", reps(2): summarize z
rc simulate "a=r(mean),b=r(N)", reps(2): summarize z;rc simulate a=r(N), reps(2): "summarize z""#;
    let commands: Vec<String> = commands.split([';', '\n']).map(String::from).collect();
    let more = "use base, clear\ngen _c = cos(3 * t)\nsave base, replace";
    let programs = format!("{M22_PROGRAMS}\n{M23_CODES}\n{more}");
    series_stores("wave2f_m23_simulate", 12, &programs, &commands);
}

/// `perm VERSION` runs `permute` and also returns the place in the stream and a digest of the data;
/// `moved` only that and the counts, and `filed` a digest of the file of `saving()`. `op()` of `dif`
/// changes the data in every run.
const M24_PROGRAMS: &str = r#"gen byte b = mod(_n, 3) == 1
gen byte o = inlist(_n, 4, 25)
gen byte h = 1 + mod(_n, 4)
gen byte w = 1 + mod(_n, 3)
gen r = cond(b, round(x, .1), 9)
gen gm = cond(inlist(_n, 7, 8, 30), ., cond(_n > 35, .a, g))
save base, replace
program define dif, rclass
    syntax varlist [if] [in] [fw] [, op(string asis)]
    gettoken y by : varlist
    global n = $n + 1
    `op'
    count `if' `in'
    return scalar n = r(N)
    summarize `y' `if' `in' [`weight'`exp'], meanonly
    local mean = r(mean)
    gen double at = `y' * `by'
    summarize at `if' `in', meanonly
    return scalar d = r(sum) - `mean'
    drop at
end
program define third
    if $n == 3 exit 9
end
program define empty
    if $n == 3 drop if 1
end
program define perm, rclass
    gettoken old 0 : 0
    global n 0
    version `old': permute `0'
    return add
    return scalar next = runiform()
    gen double at = _n * (t + h + cond(missing(y), 0, y))
    summarize at
    return scalar at = r(sum)
end
program define moved, rclass
    perm `0'
    foreach m in b c_lower c_upper n {
        mat M = r(`m') * (1 \ 2)
        return scalar `m' = M[1,1]
    }
    return scalar next = r(next)
    return scalar at = r(at)
end
program define filed, rclass
    permute `0'
    use perms, clear
    local about "`:data label';`=_N'"
    unab vars : _all
    foreach v in _dta `vars' {
        local names : char `v'[]
        local names : list sort names
        foreach name of local names {
            local about "`about';`name';`:char `v'[`name']'"
        }
    }
    foreach v of local vars {
        local about "`about';`v';`:type `v'';`:format `v'';`:var label `v''"
        gen double at_`v' = `v' * _n
        summarize at_`v'
        return scalar at_`v' = r(sum)
    }
    return local about "`about'"
end"#;

/// Black-box Stata 19.5: the shuffles of `permute` in both of its versions, for variables with one
/// frequent value, two values, missing values and strings, over strata, samples and commands that
/// change the data; its options, its results and its errors.
#[test]
fn wave2f_m24_permute_parity() {
    let mut commands = Vec::new();
    for old in ["19.5", "16"] {
        for var in ["b", "o", "y", "u", "r", "s", "flat"] {
            let nodrop = " strata(gm) nodrop";
            for option in [
                "",
                " strata(g)",
                " strata(h g)",
                " strata(o) double",
                nodrop,
            ] {
                let options = format!("reps(6) seed(3) nowarn{option}: dif y b, op(third)");
                commands.push(format!("moved {old} {var} d=r(d) r(n), {options}"));
            }
        }
        for changed in "b drop in 1;u drop in 1;u gsort t;b replace y = 9 in 5".split(';') {
            let (var, op) = changed.split_once(' ').unwrap();
            let command = format!("d=r(d) r(n), reps(6) seed(4): dif y b, op({op})");
            commands.push(format!("moved {old} {var} {command}"));
        }
    }
    let errors = r#"16 b _b[b], reps(6): regress y b [fw=w];19.5 b d=r(d), reps(5) saving(none/p): dif y b
19.5 b d=r(d), reps(0): dif y b;19.5 b d=r(d), reps(1.5): dif y b;19.5 b d=r(d), reps(2 3): dif y b
19.5 b, reps(5): dif y b;19.5 b d=r(d), reps(5) left: dif y b;19.5 _all d=r(d): dif y b
16 b d=r(d), reps(5) standardize: dif y b;19.5 nosuch d=r(d): dif y b;19.5 b d=r(none): dif y b
19.5 b d=r(d) if g == 1, reps(5): dif y b if h == 1;19.5 b d=r(d), nosuch: dif y b
19.5 b d=r(d) d=r(n), reps(5): dif y b;19.5 b _b[none], reps(5): regress y b
19.5 b d=r(d), reps(5) reject(r(d) < 9): dif y b;19.5 b d=r(d), reps(5) strata(none): dif y b
19.5 b d=r(d), level(90): regress y b, level(80);19.5 b "dif y b" d=r(d), reps(5)
19.5 b d=r(d), reps(4): "dif y b";19.5 b d=r(d) r(n), reps(4) h leg level() dots(0) nodots: dif y b
19.5 b d=r(d), nohead h: dif y b;16 b d=r(d), dots(3) nodots: dif y b
19.5 b d=r(d), nowarn nowarn: dif y b;19.5 b d=r(d), reps(4) nodots nodots: dif y b
19.5 y d=r(d), reps(5): dif y b, op(empty)"#;
    commands.extend(
        errors
            .split([';', '\n'])
            .map(|more| format!("moved {more}")),
    );
    // A do-file with an old version has another generator, and before 9.1 two values only.
    for (version, var) in [("8", "b"), ("12", "y"), ("14", "y")] {
        let tag = commands.len() / 30;
        let permute = format!("{version} {var} d=r(d) r(n), reps(9) strata(g): dif y b");
        let old = format!("version {version}\nset seed 5\nstores r{tag} moved {permute}");
        commands.push(format!("quietly count\n{old}\nversion 19.5"));
    }
    series_stores("wave2f_m24_permute", 12, M24_PROGRAMS, &commands);
}

/// Black-box Stata 19.5: everything in `r()`, and the file of `saving()`.
#[test]
fn wave2f_m24_permute_results_parity() {
    let results = r#"perm 19.5 b d=r(d) if t > 2000, reps(6) strata(h): dif y b
perm 16 b d=r(d) in 3/30, reps(6): dif y b if g == 1;perm 19.5 b _b _se, reps(6): regress u x b
perm 19.5 u _b, reps(6) nodrop level(90): regress y b u if t > 2000 in 3/38, level(90) robust
perm 19.5 b _b[b] n=e(N), reps(6) strata(g): regress y b if g == 1 | h > 2 [aw = w]
perm 19.5 b (one: d=r(d) r(n)) n=(r(n)*2), reps(9) standardize title("A  title"): dif y b
perm 19.5 b d=r(d), reps(9) eps(.5) dots(2): dif y b;perm 16 b d=r(d), reps(9) left: dif y b
perm 16 y d=r(d) r(n), r(9) l(80) right: dif y b;perm 16 b _b[b], reps(6) force: regress y b [fw=w]
perm 19.5 b d=r(d), reps(9) reject(r(d) > .1): dif y b;perm 19.5 o n=e(N), reps(9): logit b o x
perm 19.5 b _b[b], reps(4): mixed y b || h: , reml;perm 19.5 y (_b[b] / _se[b]), reps(4): logit o y b
perm 19.5 b _b[b], reps(4): quietly   regress y b [w=w];perm 16 b "d=r(d)" r(n), reps(4): "dif" y b
filed b n=r(N) (one: m=r(max)), reps(5) saving(perms, replace double) strata(g): summarize h if b
filed t _b e(r2), reps(5) saving(perms, replace) title(""): regress y t if g == 1
filed b _b, reps(5) saving(perms, replace): ologit h b x"#;
    let results: Vec<String> = results.split([';', '\n']).map(String::from).collect();
    series_stores("wave2f_m24_permute_results", 56, M24_PROGRAMS, &results);
}

/// What `permute` does not have, each with a message that says so.
#[test]
fn wave2f_m24_permute_fails_closed() {
    for permute in [
        "permute b d=r(mean), enumerate: summarize y if b",
        "permute using perms",
        "permute b _b, reps(3): bootstrap, reps(3): regress y b",
        "permute b _b, reps(3): xi: regress y i.b",
        "permute b _b, reps(3): mixed y b if y > 0 || g:",
        "permute b _b, reps(3): mixed y b if!missing(y) || g: , reml",
        "permute b _b, reps(3): mixed y b if y|b || g:",
        "permute b _b, reps(3): mixed y b || g: in 2/9",
        "permute b _b, reps(3): mixed y b, noconstant || g: if b != 1, reml",
        "permute b _b, reps(3): regress y b, robust, in 2/9",
        "permute b _b, reps(3): ivregress 2sls y (b = g)if!missing(y)",
        "permute b _b, reps(3): xi, noomit: mixed y i.b || g:",
        "permute b _b, reps(3): svy:regress y b if!(b == 1 & g == 1)",
        "permute b _b, reps(3): quietly:svy:regress y b",
        "permute b _b, reps(3): xi:mixed y i.b || g:",
        "permute b _b, reps(3): version 16:regress y b",
        "permute b _b, reps(3): if b[1] == 1 regress y b",
        "permute b d=r(mean), reps(3): summarize(y)if b",
        "permute b d=r(mean), reps(3): quietly summarize(y)[aw=g]",
        "permute b d=r(mean), reps(3): summarize y [aw=g] [fw=g]",
        "permute b d=r(mean), reps(3): summarize y, detail [aw=g]",
        "permute y d=r(sum), reps(3): grow y",
        "permute y d=r(sum), reps(3) strata(g): turn y",
        "version 16: permute b d=r(sum), reps(3) strata(g): turn y",
        "version 16: permute b \"summarize y if b\" d=r(mean), reps(3)",
        "version 9: permute y d=r(sum), reps(3): turn y",
        "version 16: permute b d=r(mean), reps(3): summarize y if b\nset rng mt64s\nversion 16: permute b d=r(mean), reps(3): summarize y if b",
        "set rng mt64s\nversion 16: permute y d=r(mean), reps(3): summarize y if b",
    ] {
        let data = "clear\nset obs 12\ngen b = _n > 5\ngen g = 1 + mod(_n, 2)\ngen y = sin(_n)";
        let grow = "program define grow\nset obs `=_N + 1'\nsummarize `1'\nend";
        let turn = "program define turn\ngsort -b y\nsummarize `1'\nend";
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        let program = format!("{data}\n{grow}\n{turn}\n{permute}\n");
        let error = session.run_script(&program).unwrap_err();
        assert_eq!(error.rc(), 199, "{permute}: {error}");
        assert!(error.to_string().contains("permute"), "{permute}: {error}");
    }
}

/// `boots SEED` runs `bootstrap` and returns what it leaves in `e()`, `draws` runs `bsample` and
/// returns a digest of the sample; both also return the place in the stream.
const M25_PROGRAMS: &str = r#"gen byte rare = inlist(_n, 8, 23)
gen byte one = _n == 23
gen byte b = u > 0
gen byte h = 1 + mod(_n, 3)
gen byte lvl = 1 + (_n > 14) + rare
gen byte k = ceil(_n / 4)
gen sk = "k" + string(k)
gen hm = h if !inlist(_n, 5, 9, 28)
gen km = k if _n > 5
gen fw = .
gen byte w = 1 + mod(_n, 3)
gen ué = u
save base, replace
program define boots, rclass
    gettoken seed 0 : 0
    set seed `seed'
    capture bootstrap `0'
    return scalar rc = _rc
    if _rc {
        return scalar left = cond(missing(e(N)), 0, e(N))
        exit
    }
    return scalar next = runiform()
    foreach s in N N_reps N_misreps N_clust N_strata rank chi2 df_m {
        return scalar `s' = e(`s')
    }
    foreach m in b_bs se ci_percentile ci_bc ci_bca accel {
        capture mat M = e(`m')
        if _rc == 0 return matrix `m' = M
    }
    return local about "`e(cluster)';`e(clustvar)';`e(strata)';`e(size)'"
end
program define refit, rclass
    regress `0'
    return scalar z = _b[u]
end
program define draws, rclass
    set seed 31
    summarize y
    capture bsample `0'
    return scalar rc = _rc
    local names : r(scalars)
    return local names : list sort names
    return scalar N = r(N)
    return scalar next = runiform()
    return scalar rows = _N
    if return(rc) {
        sort t
        exit
    }
    local clusters = strpos("`0'", "cluster")
    if !`clusters' | !strpos("`0'", "weight") return local sorted "by `: sortedby'"
    gen double at = (_n + 3) * (t - 1990) * (fw != 0)
    summarize at
    if !`clusters' return scalar at = r(sum)
    replace at = sqrt(t - 1990) * (1 + cond(missing(fw), 0, fw))
    summarize at
    return scalar drawn = r(sum)
    sort t
end
program define named, rclass
    set seed 9
    `0'
    use perms, clear
    local i 0
    foreach v of varlist _all {
        summarize `v'
        return scalar m`++i' = r(mean)
        local names "`names' `v'"
    }
    return local names "`names'"
end
program define loose, eclass
    syntax varlist [if] [in] [, *]
    regress `varlist' `if' `in'
end
program define few, rclass
    gettoken n 0 : 0
    gettoken seeds 0 : 0
    forvalues s = 1/`seeds' {
        use base, clear
        keep in 1/`n'
        gen byte pair = ceil(_n / 2)
        gen mm = 1 + mod(_n, 2) if !inlist(_n, 2, 4, 7)
        replace mm = .a in 2
        replace mm = .b in 4
        ereturn clear
        set seed `s'
        capture `0'
        local lot "`lot' `=_rc' `: sortedby'"
        if "`e(prefix)'" == "" {
            forvalues i = 1/`=_N' {
                local lot "`lot' `=t[`i'] - 1990'"
            }
        }
        else local lot "`lot' `e(cluster)' `=e(N_reps)' `: display %9.0g el(e(se), 1, 1)'"
        local lot "`lot' `: display %9.0g runiform()'"
    }
    return local lot "`lot'"
end"#;

fn m25_stores(name: &str, width: usize, commands: &str) {
    let commands: Vec<String> = commands.split([';', '\n']).map(String::from).collect();
    series_stores(name, width, M25_PROGRAMS, &commands);
}

/// Black-box Stata 19.5: a repetition that leaves out other coefficients than the first run is
/// missing in every statistic, also in the jackknife of `bca`; the clusters of the
/// command are those of the prefix; and `size()` counts for each stratum.
#[test]
fn wave2f_m25_bootstrap_parity() {
    m25_stores(
        "wave2f_m25_bootstrap",
        24,
        r#"boots 3 _b, reps(30): regress y rare u
boots 3 b=_b[u] n=e(N) r=e(r2), reps(30): regress y rare u;boots 5 _b, reps(30) mse: regress y rare u
boots 3 _b, reps(30): regress y i.lvl u
boots 3 _b, reps(30) cluster(k): regress y rare u;boots 3 _b, reps(30) strata(g): regress y rare u
boots 3 _b, reps(12) bca: regress y one i.h u;boots 3 b=_b[x], reps(20): logit b rare x
boots 3 b=_b[u], reps(20): areg y rare u, absorb(g)
boots 3 z=r(z), reps(30): refit y rare u;boots 3 z=r(z), reps(30): refit y flat u
boots 1 _b, reps(8): regress y u, vce(cluster k)
boots 1 _b, reps(6): sureg (y u) (x lvl);boots 1 _b, reps(6): glm y u
boots 3 n=e(N) c=_b[u], reps(8) bca: regress y u;boots 4 m=r(max) a=r(p50), reps(12): summarize ué in 1/39, detail
boots 1 _b, reps(8) idcluster(new): areg y u, absorb(g) cluster(k)
boots 1 _b, reps(8) size(h * 4) strata(h): regress y u
boots 1 _b, reps(8) size(3) strata(g) cluster(k): regress y u"#,
    );
}

/// Black-box Stata 19.5, with several seeds each. A sample in place that draws every row once is
/// complete after two batches, and keeps the rows outside `if`. `c(N)` in a size counts all rows.
/// `.`, `.a`, and `.b` are three strata, or clusters. The command's cluster option is the prefix's
/// only as one variable in `cluster()` or as names in `vce(cluster ...)`; an empty option is none,
/// and with `||` only the `vce()` of `mixed` counts. The last rows are errors.
#[test]
fn wave2f_m25_small_samples_parity() {
    m25_stores(
        "wave2f_m25_small",
        4,
        r#"few 4 12 bsample, strata(pair);few 6 12 bsample if _n > 2, strata(pair);few 5 12 bsample in 2/4, strata(h)
few 6 8 bootstrap _b, reps(8) strata(pair): regress y u;few 7 8 bootstrap m=r(mean), reps(5) strata(pair): summarize y
few 6 8 bsample _N, strata(pair);few 6 8 bsample _N - 1 in 1/4, strata(pair)
few 40 3 bsample c(N)/4, strata(g);few 40 3 bsample c(N) - _N - 25, strata(h) weight(fw);few 36 3 bsample h[_N] + c(N)/18, strata(h)
few 40 3 bootstrap _b, reps(6) size(c(N)/4) strata(g): regress y u;few 40 1 bootstrap _b, reps(6) size(c(N)/2) strata(h): regress y u
few 16 6 bsample 3, strata(mm);few 9 6 bsample, strata(mm);few 16 3 bsample 4, cluster(mm)
few 40 1 bootstrap _b, reps(6): loose y u, cluster(h g);few 40 1 bootstrap _b, reps(6): loose y u, vce(cluster h g)
few 40 1 bootstrap _b, reps(6): loose y u, cl(5);few 40 1 bootstrap _b, reps(6): loose y u, vce(cluster h foo)
few 40 1 bootstrap _b, reps(6): loose y u, clust(h);few 40 1 bootstrap _b, reps(6): loose y u, cluster(h) vce()
few 40 1 bootstrap _b, reps(6) cluster(k): loose y u, cluster(h g);few 40 1 bootstrap _b, reps(6) cluster(k): loose y u, cluster(h)
few 40 1 bootstrap _b, reps(6): regress y u, cl() vce(cluster h);few 40 1 bootstrap _b, reps(6) cluster(k): regress y u, cluster(h) vce()
few 40 1 bootstrap _b, reps(6): version 15, missing: regress y u,vce(cluster h);few 40 1 bootstrap _b, reps(6): loose y u || g:, vce(cluster h)
few 40 1 bootstrap _b, reps(4): mixed y u || g:, cluster(g);few 40 1 bootstrap _b, reps(5) cluster(k): mixed y u, cluster(g) || g:
few 40 1 bootstrap _b, reps(4): mixed y u, nolog || g:,vce(cluster g);few 40 1 bootstrap _b, reps(8) size(ceil(_N / 2)) strata(h): regress y u
few 12 2 bsample 2 + L0.one;few 20 1 bootstrap _b, reps(4) size(9 + L0.one): regress y u
few 40 1 bootstrap _b, reps(8): regress y u, robust cl(k);few 40 1 bootstrap b=_b[u], reps(8) size(6): regress y u, vce(cluster k)
few 40 1 bootstrap _b, reps(8): refit y u, cluster(k);few 40 1 bootstrap _b, reps(8) strata(g) cluster(k): regress y u
boots 3 b=_b[u], reps(20): logit b rare x;boots 1 _b, reps(8) cluster(h): regress y u, vce(cluster k)
boots 1 _b, reps(8) size(40) strata(h): regress y u
boots 1 _b, reps(8) size(t) strata(h): regress y u;boots 1 _b, reps(8) size(2.5) strata(h): regress y u
boots 1 _b, reps(8) cluster(km): regress y u;boots 1 _b, reps(8) strata(k) cluster(k): regress y u
boots 1 _b, reps(1): regress y u;boots 1 _b, reps(2.5): regress y u;boots 2 _b, reps(4) size(1): regress y u
boots 1 _b, reps(4) reject(_b[u] < 9): regress y u"#,
    );
}

/// Black-box Stata 19.5: names with letters outside of ASCII, in the list and from the variables.
#[test]
fn wave2f_m25_accented_names_parity() {
    m25_stores(
        "wave2f_m25_accented_names",
        8,
        r#"named bootstrap bé=_b[u] (éq: a=_b[_cons]), reps(4) saving(perms, replace): regress y u
named bootstrap _b, reps(4) saving(perms, replace): regress y ué
named simulate mé = r(mean), reps(3) saving(perms, replace): summarize y
named permute u bé=_b[u], reps(4) saving(perms, replace): regress y u
named statsby bé=_b[u] _b[ué], by(g) saving(perms, replace): regress y u ué
named statsby _b, by(g) saving(perms, replace): regress y ué"#,
    );
}

/// Two cluster options of the command, or one of them twice: no numbers.
#[test]
fn wave2f_m25_bootstrap_two_cluster_options_fail_closed() {
    for options in [
        "cluster(g) vce(cluster g)",
        "cluster(g) vce(robust)",
        "cluster() cluster(g)",
        "vce(cluster g) vce()",
    ] {
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        let data = "set obs 12\ngen g = ceil(_n / 3)\ngen y = sin(_n)";
        let program = format!("{data}\nbootstrap _b, reps(3): regress y g, {options}\n");
        let error = session.run_script(&program).unwrap_err();
        assert_eq!(error.rc(), 199, "{options}: {error}");
        assert!(
            error.to_string().contains("cluster()"),
            "{options}: {error}"
        );
    }
}

/// Black-box Stata 19.5: `bsample exp, strata()` draws `exp` units in each stratum, `r(N)` is the
/// number of rows to draw from, and rows with a missing stratum are left out.
#[test]
fn wave2f_m25_bsample_parity() {
    m25_stores(
        "wave2f_m25_bsample",
        8,
        r#"draws;draws 12;draws 40;draws if t > 2000;draws 9 in 5/30;draws r(N)/2 if t > 2010;draws , weight(fw)
draws 5, strata(h);draws , strata(h);draws 5 if t > 1996, strata(h);draws h, strata(h);draws 2, strata(sk)
draws round(_N/3), strata(h);draws _N, strata(h);draws 1, strata(rare);draws 4, strata(hm);draws , strata(hm)
draws 2, strata(g h);draws 3, strata(g) cluster(k);draws k, strata(k);draws , strata(t);draws 1, strata(t)
draws 5, strata(h) weight(fw);draws 5 if t > 1996, strata(h) weight(fw);draws 2, strata(g) cluster(k) weight(fw)
draws 4, cluster(k);draws 4 if t > 1996, cluster(sk);draws 2, strata(g) cluster(k) idcluster(new)
draws h, strata(h) weight(fw);draws 6, cluster(k) weight(fw);draws 14, strata(h);draws 0, strata(h)
draws 2 in 5/30, strata(h);draws 3 if h != 2 & t > 1996, strata(hm);draws in 3/33, strata(g h)
draws 4 in 5/30, strata(h) weight(fw);draws if t > 1996 & h != 2, strata(hm) weight(fw)
draws 5.5, strata(h);draws 5.5;draws 0;draws h;draws t, strata(h);draws ., strata(h);draws 41;draws 11, cluster(k)
draws 6, strata(g) cluster(k);draws 1, strata(k) cluster(k);draws 1 if t > 3000;draws h - 1, strata(h)"#,
    );
}

/// Black-box Stata 19.5: subscripts, and programs with letters outside of ASCII, behind `permute`.
#[test]
fn wave2f_m25_permute_parity() {
    let commands = r#"b _b[b], reps(6): café_p y b;b _b[b], reps(6): café_p y b if g == 1 | h > 2 [aw=w]
b _b[b], reps(6): café_p y b, op([1]);b s=r(s), reps(6): total y[2];y s=r(s), reps(6): total y[_n - 1]
y s=r(s), reps(6): total y[1] + b[2] if g == 1;y s=r(s), reps(6): total y[1] [fw=w]
y s=r(s), reps(6): total y[g >= 1];y s=r(s), reps(6): total u if y > y[2];y s=r(s), reps(6): total u[g == 1]"#;
    let commands: Vec<String> = commands
        .split([';', '\n'])
        .map(|command| format!("perm 19.5 {command}"))
        .collect();
    let more = "program define café_p, eclass
    syntax varlist [if] [in] [aw fw] [, op(string)]
    regress `varlist' `if' `in' [`weight'`exp']
end
program define total, rclass
    syntax anything [if] [fw]
    tempvar v
    gen double `v' = `anything' `if'
    summarize `v' [`weight'`exp']
    return scalar s = r(sum)
end";
    let programs = format!("{M24_PROGRAMS}\n{more}");
    series_stores("wave2f_m25_permute", 39, &programs, &commands);
}

/// A quote, parenthesis, or bracket that stays open does not hide the sample or the weight.
#[test]
fn wave2f_m25_permute_open_brackets_fail_closed() {
    for command in [
        "summarize y if (b == 1",
        "regress y b, vce([robust), if b",
        "show y \"a if b",
        "summarize y if y[1 [aw=b]",
    ] {
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        let data = "set obs 12\ngen b = _n > 5\ngen y = sin(_n)";
        let program = format!("{data}\npermute b _b, reps(3): {command}\n");
        let error = session.run_script(&program).unwrap_err();
        assert_eq!(error.rc(), 199, "{command}: {error}");
        assert!(error.to_string().contains("permute"), "{command}: {error}");
    }
}

/// More variables beside those of `M14_SETUP`, and a program that shows `e()` in `r()`.
const M26_DATA: &str = r#"
drop if _n > 180
gen byte g = 1 + mod(_n, 3)
gen byte h = 1 + mod(floor(_n / 3), 2)
gen byte s = g == 3
gen double u = y + 0.3 * g
label define gg 1 "low" 2 "mid" 3 "very high"
gen byte gg = g
label values gg gg
svyset b [pw=w]
gen int row = _n
stset row
tsset row
save fit, replace
program define posted, rclass
    foreach m in cmd cmdline title vce predict properties groups1 groups4 groups6 groups7 groups12 groups15 {
        if "`e(`m')'" != "" return local `m' "`e(`m')'"
    }
    foreach m in b V b_vs V_vs L M error error_vs {
        mat E = e(`m')
        return mat `m' = E
    }
    return scalar k_eform = e(k_eform)
end
"#;

/// Black-box Stata 19.5. Each line has a model and what follows it: `>` runs a command, `!` compares
/// what one leaves in `r()`, and other text is that of a `pwcompare`.
#[test]
fn wave2f_m26_pwcompare_parity() {
    // Leave out what belongs to printed tables, and keep the hash and four sums of the numbers.
    let all = "local names : r(`kind')\n";
    let own = "local names = ustrregexra(\"`names'\", \"\\b(PT|put_tables|_collect)\\w*\", \"\")\n";
    let row = "ROW = (ROW, J(1, 14 - cols(ROW), 0))";
    let short = "H = ROW[cols(ROW)]; ROW[cols(ROW)] = 0; \
                 ROW = (H, rowsum(colshape((ROW, J(1, 64 - cols(ROW), 0)), 16))')";
    let programs = M20_SETUP.replace(all, &format!("{all}{own}"));
    let mut lines = vec![M26_DATA.to_string(), programs.replace(row, short)];
    let models = r#"regress u i.g i.h x; g; g h, effects; g, mcompare(bon) groups; g h, sidak; g, mcompare(scheffe) cimargins; g h, mcompare(tukey) groups; h, tukey; g, level(90) sort; g, df(20) mcompare(tukey); g, mcompare(bon adjustall); i(1 3).g; 3.g 1.g; g#h, noestimcheck; h, eform; g, eform(Ratio) cimargins effects; g, nofvlabel; g, asobserved; >pwcompare g h, post; !posted; !test 1.g = 2.g; !lincom 3.g - 1.g
regress u i.g i.h x; ; c; x; 2.g; g if x; g, effects(1); g, or; g, df(-1); g, eq(#2); g, eq(z); g, asobserved asbalanced; g, eform(); g, eform("A b"); g, eform("  "); g, mcompare(tukey) df(1) groups; g, mcompare(tukey adjustall); gg; g|h; g, foo; c.x; r.g; g, eform eform; g, noci cieffects; g, noci nopv effects; h#g g g#h, sort
regress u i.gg##i.h x; gg#h; gg h; h#gg, asobserved; gg, asobserved; 2.gg#h; gg#h, groups mcompare(sidak)
regress u i.gg##i.h i.c#i.h [pw=w]; gg, asobserved; gg, asobserved noestimcheck; c, asobserved noestimcheck
regress u i.gg##i.h x if row > 9; gg, asobserved cimargins; >replace h = 1 if gg == 2; gg, asobserved cimargins; >drop if h == 1; gg, asobserved cimargins
regress u i.g##c.x i.h; g#c.x; c.x#g, effects; g; h#c.x
regress u i.g##c.L.x i.g#c.D.x; g#c.L.x; g#c.L1.x g#cD.x, groups; >pwcompare g#c.L.x, post; !posted
regress u i.g##i.c if row > 9 & !(g == 1 & c == 2), vce(robust); g#c, groups; >margins g#c, pwcompare(groups) post; !posted
regress u i.g if row < 4; g, groups; g, mcompare(scheffe); g, mcompare(tukey) groups
regress u i.g##i.c if !(g == 2 & c == 3); g; g#c; g, noestimcheck; c, mcompare(sidak); g#c, mcompare(tukey); >margins g#c, pwcompare(groups) post; !posted
regress u i.g##i.c; g#c, groups; c g#c, sort; >margins g#c, pwcompare(groups) post; !posted
regress u i.g i.s i.h; g; s, effects; h; g#h, groups; g h, mcompare(bon) groups
regress u i.g i.h [aw=w], vce(cluster b); g h; h, effects; g, asobserved; g, mcompare(tukey)
regress u ib2.g i.h iL.c; g; h, asobserved; L.c
logit d i.g i.h x; g, or; g#h, effects; h, eform(Ratio) cimargins; g, mcompare(tukey); g, mcompare(tukey) df(20); g, irr; g, df(20); >pwcompare g, post effects sidak level(90); !posted; !test 1.g = 2.g
mlogit o i.g x, baseoutcome(1) nrtol(1e-12); g; g, eq(2); g, eq(#3) rrr; g, eq(9)
mlogit o i.g##i.h x if !(g == 2 & h == 2), baseoutcome(1) nrtol(1e-12); g; g#h, eq(1); g, eq(2)
ologit o i.g i.h x, nrtol(1e-12); g; h, or; >pwcompare g, post; !posted
clogit d i.g i.h x, group(b) nrtol(1e-12); g h; g, or
stcox i.g##c.x i.h, nrtol(1e-12); g#c.x, groups; g h; g, eform effects; g, hr
areg u i.g i.h x, absorb(b); g; h
xtreg u i.g i.h x, i(b) fe; g; h, mcompare(bon); g, tukey df(20)
anova u g h g#h; g; g#h, noadjust
ivregress 2sls u i.g (x = z) i.h; g h, effects
qreg u i.g i.h x; g, asobserved
poisson k i.g i.h x, nrtol(1e-12); g, irr effects; g, or
sureg (y i.g x) (u i.g i.h); g; g, eq(u); h, eq(u); h"#;
    for (i, model) in models.lines().enumerate() {
        let mut parts = model.split("; ");
        lines.push(format!("use fit, clear\nquietly {}", parts.next().unwrap()));
        lines.extend(parts.map(|part| match part.split_at_checked(1) {
            Some((">", command)) => format!("quietly {command}"),
            Some(("!", command)) => format!("stores r{i} {command}"),
            _ => format!("stores r{i} pwcompare {part}"),
        }));
        lines.push(format!("matrix r{i} = r{i}"));
    }
    run_m14("wave2f_m26_pwcompare", &lines, 1e-7);
}

#[test]
fn wave2f_m26_pwcompare_printed_parity() {
    let _guard = engine_lock();
    let mut calls = String::new();
    let models = r#"regress u i.gg##i.h x; gg#h, effects; gg, mcompare(tukey) groups cimargins; h; h, groups mcompare(bon); gg h, sort sidak; gg, nofvlabel cformat(%4.2f) pformat(%5.4f)
regress u i.g##c.x i.h; g#c.x; g#c.x, effects asobserved
regress u i.g i.s i.h; g h, groups pveffects
logit d i.g i.h x; g, or; g, cimargins or effects; h, eform(`"  A b "'); h, eform(`""')
mlogit o i.g x, baseoutcome(1); g; g, eq(2) rrr
svy: regress u i.g i.h x; g, mcompare(bon)
qreg u i.g x; g, post"#;
    for model in models.lines() {
        let mut parts = model.split("; ");
        calls += &format!("quietly {}\n", parts.next().unwrap());
        calls.extend(parts.map(|form| format!("display `\"-> {form}\"'\npwcompare {form}\n")));
    }
    let program = format!("{M14_SETUP}{M26_DATA}program show\nset linesize 80\n{calls}end\n");
    let script = "run show.do\nshow\n* @OBSERVE\n";
    let case = DiffCase::new("wave2f_m26_pwcompare_printed", script);
    let case = case.with_input_file("show.do", program.into_bytes());
    run(&case.compare_stdout(true));
}

/// What Stata can do here and Rustata cannot stops with `r(199)`.
#[test]
fn wave2f_m26_pwcompare_fails_closed() {
    let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
    let data = M26_DATA.replace("save fit, replace\n", "");
    session.run_script(&format!("{M14_SETUP}{data}")).unwrap();
    let models = r#"regress u i.g i.h; g, mcompare(snk); g, mcompare(dunnett); g, emptycells(reweight); g, coeflegend; g, atequations; g, eform(`"`" "'"')
ologit o i.g i.h [pw=w]; g, asobserved
regress u i.g i.s; g, mcompare(scheffe)
tobit u i.g, ll(0); g, eq(#2)
regress u i.g; >matrix b = e(b); >matrix V = e(V); >pwcompare g, post; ; g; >ereturn post b V; g"#;
    for steps in models.lines() {
        let mut parts = steps.split("; ");
        session.run_script(parts.next().unwrap()).unwrap();
        for part in parts {
            let run = part.strip_prefix('>').map(str::to_string);
            let rc = if run.is_some() { 0 } else { 199 };
            let done = session.run_script(&run.unwrap_or(format!("pwcompare {part}")));
            assert_eq!(done.map_or_else(|e| e.rc(), |_| 0), rc, "{steps}: {part}");
        }
    }
}

/// Black-box Stata 19.5: `ml init` takes any number of matrices, by name or with `copy` one after
/// the other, between `eq:name=#`, and an error keeps the values from before.
#[test]
fn wave2f_m26_ml_init_parity() {
    let programs = r#"
program define nll
    args lnf mu ls
    quietly replace `lnf' = ln(normalden($ML_y1, `mu', exp(`ls')))
end
program define start
    gettoken tag 0 : 0
    capture ml init `0'
    local rc = _rc
    capture ml maximize, iterate(0) search(off) nolog
    mat ROW = (`rc', _rc, .)
    if !_rc mat ROW = (`rc', _rc, e(b) * (1 \ 10 \ 100 \ 1000))
    mat `tag' = (nullmat(`tag') \ ROW)
end
matrix b0 = (.4, .1, .9, -.1)
matrix col = b0'
matrix gap = (.4, ., .9, -.1)
matrix colnames gap = mu:x mu:z mu:_cons ls:_cons
matrix q = (b0, 3)
matrix colnames q = mu:x mu:z mu:_cons ls:_cons ls:q
matrix square = I(2)
tempname a
mat `a' = (.4, .1, .9)
matrix colnames `a' = mu:x mu:z mu:_cons
matrix A = `a'
matrix B = (-.1)
matrix colnames B = ls:_cons"#;
    let forms = "b0, copy; b0; b0, skip; A B, copy; B A; `a' B; `a' B, copy; A ls:_cons=-.1; A /ls=-.1; \
        col, copy; nosuch; nosuch, copy; nosuch, skip; gap; gap, copy; A, copy; A, copy skip; q, copy; \
        .4 .1 .9 -.1; .4 . .9 -.1, copy; mu:x=.4 /ls=-.1; x=.4 z=.1; q; q, skip; A A B; -.1 A, copy; \
        square, copy; square; A ls:_cons=-.1, copy; .4, .1, .9, -.1, copy; mu:x = .4 mu:z= .1; mu:x=.; \
        mu:x=abc; /mu=.5; mu:q=.4 mu:x=.2, skip; mu:q=.4 mu:x=.2; e(b) /ls=-.1; e(b) -.1, copy; ; \
        A, foo; 4e-1 1e-1 9e-1 -1e-1, copy; A > B; A > mu:z=.7; A > B nosuch; A > gap, copy; gap mu:z=.7; mu:z=.7 gap";
    let mut lines = vec![programs.to_string()];
    for form in forms.split("; ") {
        let (first, form) = form.split_once(" > ").unwrap_or(("1 1 1 1, copy", form));
        lines.push(format!(
            "quietly ml model lf nll (mu: y = x z) (ls:)\nquietly regress y x z\nml init {first}\nstart r {form}"
        ));
    }
    lines.push("matrix r = r".to_string());
    run_m14("wave2f_m26_ml_init", &lines, 1e-7);
}

/// The likelihood of a regression with `ln(sigma)`, as an `lf` program and as one for `d1`, `d2`,
/// `e1` and `e2`. `$HS` is 1 for the negative Hessian; without `$SCO` the score variables stay empty.
const M27_PROGRAMS: &str = r#"
program define nll
    args lnf mu ls
    quietly replace `lnf' = ln(normalden($ML_y1, `mu', exp(`ls')))
end
program define nd
    args todo b lnf g H s1 s2
    tempvar mu ls r
    tempname d11 d12 d22
    mleval `mu' = `b', eq(1)
    mleval `ls' = `b', eq(2)
    quietly gen double `r' = ($ML_y1 - `mu') * exp(-`ls')
    mlsum `lnf' = -.5 * ln(2 * _pi) - `ls' - .5 * `r'^2
    if `todo' == 0 | `lnf' >= . exit
    if "`s1'" != "" & "$SCO" != "" {
        quietly replace `s1' = `r' * exp(-`ls')
        quietly replace `s2' = `r'^2 - 1
    }
    mlvecsum `lnf' `d11' = `r' * exp(-`ls'), eq(1)
    mlvecsum `lnf' `d12' = `r'^2 - 1, eq(2)
    mat `g' = $GF * (`d11', `d12')
    if `todo' == 1 exit
    mlmatsum `lnf' `d11' = $HS * exp(-2 * `ls'), eq(1)
    mlmatsum `lnf' `d12' = $HS * 2 * `r' * exp(-`ls'), eq(1,2)
    mlmatsum `lnf' `d22' = $HS * 2 * `r'^2, eq(2)
    mat `H' = (`d11', `d12' \ `d12'', `d22')
end
global HS -1
global GF 1
global SCO 1
program define fitted
    * a row of ALL: the return code, or a hash of the names and codes of the fit and its values
    local rc = _rc
    capture mat drop row
    if `rc' mat row = J(1, 5, `rc')
    else {
        mat B = e(b)
        mat V = e(V)
        local k = colsof(B)
        local text : colfullnames B
        local text : subinstr local text "/:" "/", all
        local text "`text' `e(ml_method)' `e(vcetype)' `=e(ic)' `=e(converged)' `=e(k_aux)'"
        local text "`text' `=e(rank)' `=e(df_m)'"
        foreach term in _b[/ls] _b[ls:_cons] [ls]_cons {
            capture scalar q = `term'
            local text "`text' `=cond(_rc, "no", string(reldif(q, B[1, `k']) < 1e-12))'"
        }
        capture test [ls]_cons = 0
        local text "`text' `=cond(_rc, "no", string(reldif(r(chi2), B[1, `k']^2 / V[`k', `k']) < 1e-9))'"
        if strpos("`text'", "/ls") == 0 {
            capture drop fit
            capture predict double fit, equation(/ls)
            local text "`text' `=cond(_rc, string(_rc), string(reldif(fit[1], B[1, `k']) < 1e-9))'"
        }
        hashed row "`text'"
        scalar q = B[1, 1] + 2 * B[1, 2] + 4 * B[1, `k']
        mat row = (row, e(ll), e(chi2), q, sqrt(V[`k', `k']))
    }
    mat ALL = (nullmat(ALL) \ row)
    mat colnames ALL = _
    mat coleq ALL = _
    mat rownames ALL = _
end"#;

/// Black-box Stata 19.5: `/ls` in `ml model` is the equation `ls` with only a constant if
/// `c(version)` or `c(userversion)` is below 15; both also decide what `/ls` finds in `ml init` and in
/// constraints. Before `version 11`, the programs of `d1` and `d2` return the negative Hessian and
/// fill score variables for the robust variance.
#[test]
fn wave2f_m27_ml_old_version_parity() {
    let forms = r#"lf nll M /ls, init(ls:_cons=.05)
lf nll M /ls, init(/ls:_cons=.05 mu:x=.2)
lf nll M /ls, init(/ls=.05)
lf nll M /ls, init(/:ls=.05)
lf nll M /ls, init(slashed, skip)
lf nll M /ls, init(/ls=.05 ls:_cons=.1)
lf nll M (ls:), init(/ls=.05)
lf nll M (ls:), init(slashed)
lf nll M (ls:, freeparm), init(/ls=.05)
lf nll M (ls:, freeparm), init(/:ls=.05)
lf nll M (ls:, freeparm), init(slashed, skip)
lf nll M /ls, constraints(1)
lf nll M /ls, constraints(2)
lf nll M (ls:), constraints(2)
lf nll M (ls:), constraints(3)
lf nll M (ls:), constraints(4)
lf nll M (ls:), constraints(5)
lf nll M (ls:, freeparm), constraints(2)
lf nll M (ls:, freeparm), constraints(3)
d1 nd M /ls,
d2 nd M /ls,
d2 nd M (ls:), vce(robust)
e2 nd M /ls,"#;
    let mut lines = vec![M27_PROGRAMS.to_string()];
    lines.push(
        r#"constraint 1 [ls]_cons = .1
constraint 2 _b[/ls] = .1
constraint 3 /ls = .1
constraint 4 [/]ls = .1
constraint 5 _b[/:mu] = .7
matrix slashed = (.4, .9, .1)
matrix colnames slashed = mu:x mu:_cons /:ls"#
            .to_string(),
    );
    let versions = "10.1 19.5|11 19.5|14.2 19.5|14.2 14.2|15 14.2|15 19.5";
    for (at, versions) in versions.split('|').enumerate() {
        let (version, user) = versions.split_once(' ').unwrap();
        let sign = if at == 0 { 1 } else { -1 };
        for (i, form) in forms.lines().enumerate() {
            let is_lf = form.starts_with("lf");
            if at == 1 && is_lf || (at == 3 || at == 4) && !is_lf {
                continue; // nothing new in this pair of versions
            }
            let form = form.replace(" M ", " (mu: y = x) ");
            let start = if form.contains("init") {
                "search(off) iterate(0)"
            } else {
                ""
            };
            lines.push(format!(
                "global HS {sign}\nprogram define run{at}_{i}\nversion {version}\n\
                 ml model {form} maximize nolog {start}\nend\n\
                 version {user}: capture run{at}_{i}\nfitted"
            ));
        }
    }
    lines.push("matrix ALL = ALL".to_string());
    run_m14("wave2f_m27_ml_old_version", &lines, 1e-6);
}

/// Black-box Stata 19.5: `e1` and `e2` are `d1` and `d2` with a score variable for each equation
/// behind `H`. The gradient is the sum of the scores, whatever `g` holds.
#[test]
fn wave2f_m27_ml_e_methods_parity() {
    let forms = ", | , negh | , vce(robust) | , vce(cluster b) | , vce(opg) | , technique(bfgs) \
        | , technique(bhhh) | [pw=w], | [aw=x+3], | [fw=w], vce(robust) | [iw=x+3], \
        | if x > -1, vce(robust) | , constraints(1) | , init(ls=.2) search(off)";
    let mut lines = vec![M27_PROGRAMS.to_string()];
    lines.push("constraint 1 [mu]x = .5".to_string());
    for method in ["e1", "e2"] {
        for form in forms.split(" | ") {
            let (sample, options) = form.split_once(',').unwrap();
            let sign = if form.contains("negh") { 1 } else { -1 };
            lines.push(format!(
                "global HS {sign}\ncapture ml model {method} nd (mu: y = x z) /ls {sample}, maximize nolog {options}\nfitted"
            ));
        }
        for change in ["GF 2", "SCO"] {
            lines.push(format!(
                "global HS -1\nglobal {change}\ncapture ml model {method} nd (mu: y = x z) /ls, maximize nolog\n\
                 fitted\nglobal GF 1\nglobal SCO 1"
            ));
        }
    }
    lines.push("matrix ALL = ALL".to_string());
    run_m14("wave2f_m27_ml_e_methods", &lines, 1e-6);
}

/// Black-box Stata 19.5: a title of `pwcompare, eform()` loses its outer pair of quotes, and only
/// spaces count as blank.
#[test]
fn wave2f_m27_pwcompare_titles_parity() {
    let forms = r#""'" | `"'"' | "'99 Ratio" | "'Odds' " | `"'99 Ratio"' | ' | "$nb" | "$nb x" | `"$vt"' | "" | `"  "' | a, b"#;
    let calls: String = forms
        .split(" | ")
        .map(|form| format!("pwcompare g, eform({form})\n"))
        .collect();
    let program = format!(
        "{M14_SETUP}{M26_DATA}global nb = uchar(160)\nglobal vt = char(11)\n\
         program show\nset linesize 80\nquietly regress u i.g x\n{calls}end\n"
    );
    let script = "run show.do\nshow\n* @OBSERVE\n";
    let case = DiffCase::new("wave2f_m27_pwcompare_titles", script);
    let case = case.with_input_file("show.do", program.into_bytes());
    run(&case.compare_stdout(true));
}

const M28_SETUP: &str = r#"
constraint 1 x = z
constraint 2 x = .2
constraint 3 x = z + .5
constraint 4 3.c = 4.c
constraint 5 2.c = 0
constraint 6 1b.c = 0
constraint 7 _cons = .3
constraint 8 nosuch = 0
constraint 10 x + _cons = 0
gen double aw = 1 + x^2
gen double longname = y
gen byte e1 = c
gen byte d1 = o
gen int t = _n
quietly tsset t
gen int kk = k * mod(_n * 7, 5)
gen byte flat = 1 + (_n < 60)
program define kept
    * a row of ALL: the return code, or a hash of the names, counts and constraints and the values
    local rc = _rc
    capture mat drop row
    if `rc' mat row = J(1, 5, `rc')
    else {
        mat B = e(b)
        mat V = e(V)
        local text : colfullnames B
        local text "`text' `e(cmd)' `e(chi2type)' `e(vce)' `=e(rank)' `=e(df_m)'"
        local text "`text' `=string(e(N), "%9.0g")' `=string(e(df_r), "%9.0g")'"
        local text "`text' `=string(e(p), "%5.3f")' `=string(e(rmse), "%7.5f")'"
        capture confirm matrix e(Cns)
        if !_rc {
            mat C = e(Cns)
            local names : colfullnames C
            local text "`text' `names'"
            forvalues i = 1/`=rowsof(C)' {
                forvalues j = 1/`=colsof(C)' {
                    local text "`text' `=string(C[`i', `j'], "%9.0g")'"
                }
            }
        }
        local text : subinstr local text "/:" "/", all
        hashed row "`text'"
        scalar sumb = 0
        scalar sumse = 0
        forvalues j = 1/`=colsof(B)' {
            scalar sumb = sumb + `j' * B[1, `j']
            scalar sumse = sumse + `j' * sqrt(V[`j', `j']) + V[1, `j']
        }
        mat row = (row, e(ll), cond(e(F) < ., e(F), e(chi2)), sumb, sumse)
    }
    mat ALL = (nullmat(ALL) \ row)
    mat colnames ALL = _
    mat coleq ALL = _
    mat rownames ALL = _
end"#;

fn m28_rows(name: &str, calls: impl IntoIterator<Item = String>) {
    let calls = calls
        .into_iter()
        .map(|call| format!("capture {call}\nkept"));
    let mut lines = vec![M28_SETUP.to_string()];
    lines.extend(calls);
    lines.push("matrix ALL = ALL".to_string());
    run_m14(name, &lines, 1e-5);
}

/// Black-box Stata 19.5: with `constraints()` the maximum-likelihood commands post a Wald test and
/// `e(Cns)`, and no constant-only model. Where no constraint applies, `poisson` still does, and the
/// others do if one is not defined.
#[test]
fn wave2f_m28_constraints_parity() {
    let forms = "x z i.c, constraints(1) | x z i.c, constraints(2) | x z i.c, constraints(4 5) \
        | i.c x z, constraints(6 1) | x z, constraints(8) | x z, constraints(8 99) \
        | x z i.c, constraints(1) vce(robust) | x z i.c, constraints(1 5) vce(cluster b) \
        | x z i.c [pw=w], constraints(1) | x z i.c [fw=w], constraints(1) \
        | x z i.c if x > 0, constraints(1/2) | x z, constraints(1 1) \
        | x z, const(1)";
    let commands = [
        "poisson k",
        "nbreg kk",
        "ologit o",
        "oprobit o",
        "logit d",
        "probit d",
    ];
    let calls = commands.iter().flat_map(|command| {
        forms
            .split(" | ")
            .map(move |form| format!("{command} {form}"))
    });
    let others = "poisson k x z, constraints(7) | logit d x z, constraints(7) | probit d x z, constraints(1) nocons \
        | poisson k x z, constraints(1) exposure(aw) vce(opg) | nbreg kk x z, constraints(1) dispersion(constant) \
        | nbreg kk x z, constraints(1) vce(opg) | poisson k x z, constraints(1) irr | logit d x z x, constraints(1) \
        | logistic d x z i.c, constraints(1) | poisson k x z, constraints(1/3) | logit d x z, constraints() \
        | nbreg kk x z, constraints(1) constraints(2) | oprobit o x z, cons(1) | version 10: ologit o x z, constraints(1) \
        | version 10: probit d x z, constraints(1)";
    let cuts =
        ["/lnalpha = 0", "/lnalpha = _cons", "[/]lnalpha = -.5"].map(|text| (text, "nbreg kk"));
    let points = "/cut2 = 1 | /cut1 = /cut2 - 1 | [/]cut1 = -.5 | /cut1 = 9".split(" | ");
    let points = points.map(|text| (text, "ologit o"));
    // `x` varies more than `z`, so that the model test is that of `x`
    let slopes = [("x = 2*z + 1", "poisson k"), ("x + .5*z = 1", "logit d")];
    let auxiliary = cuts.into_iter().chain(points).chain(slopes);
    let auxiliary = auxiliary.map(|(text, command)| {
        format!("constraint 9 {text}\ncapture {command} x z, constraints(9)")
    });
    // Without overdispersion `/lnalpha` is arbitrary, and is held
    let flat = "nbreg flat x z, constraints(1)\n\
        matrix FLAT = (e(rank), e(df_m), e(chi2), _se[x], _se[/lnalpha])\ncapture nbreg flat x z, constraints(2 7)\n\
        matrix FLAT = (FLAT, e(rank), e(df_m), e(chi2), _se[z])\nconstraint 9 z = 0\n\
        capture nbreg flat x z, constraints(2 7 9)\n\
        matrix FLAT = (FLAT, e(rank), e(df_m), e(chi2), _se[x])\ncapture poisson flat x z";
    // `estat gof` counts the estimated columns, not `e(rank)`
    let gof = "logit d x z i.c, constraints(1)\nestat gof\nmatrix GA = (r(chi2), r(df), r(p))\n\
        quietly probit d x z i.c, vce(cluster top)\nestat gof\nmatrix GB = (r(chi2), r(df), r(p), e(rank))\n\
        capture probit d x z i.c, constraints(1 5)";
    // Before version 15 `/cut1` is `[cut1]_cons`. A name alone is searched in all equations
    let names = "constraint 9 [cut1]_cons = 0\nquietly version 14: oprobit o x z, constraints(9)\n\
        matrix OLD = (e(rank), e(ll))\nconstraint 9 _cons = x\nquietly version 14: ologit o x z, constraints(9)\n\
        matrix OLD = (OLD, e(rank), e(ll))\nquietly sureg (y x z x) (k x top)\nconstraint 9 top = z\n\
        constraint 10 x _cons x\nconstraint 11 _b[top] = 0\nquietly makecns 9/11\nmatrix EQS = e(Cns)\n\
        capture logit d x z, constraints(9/11)";
    let others = others.split(" | ").chain([flat, gof, names]);
    let others = others.map(str::to_string);
    m28_rows(
        "wave2f_m28_constraints",
        calls.chain(others).chain(auxiliary),
    );
}

/// Black-box Stata 19.5: which spellings of a constraint apply (here to `poisson`). An abbreviation is
/// one of the variables of the data (`a` is none, as several begin with it).
#[test]
fn wave2f_m28_constraint_spellings_parity() {
    let texts = "x == z | _coef[x] = 0 | _b[k:x] = _b[k:z] | [k]x = [k]z | [ k ]x = 1 | x z | x | .5 = x \
        | 2*x = z | x/2 = .1 | (x + z) = .3 | c.x = z | o.x = 0 | c.x#3.c = 0 | 3.c#x = 0 | i3.c = 0 | 3bn.c = 0 \
        | k:x = 0 | 2.c#c.z = 0 | x#z = 0";
    let calls = texts.split(" | ").map(|text| {
        format!("constraint 9 {text}\ncapture poisson k x z c.x#i.c i.c, constraints(9 1)")
    });
    let names = "l1.x = 0 | c.L.x#z = 0 | z#L.x | x#z = 0 | S2D.z = .1 | L.x | 2.e1 = 0 | 3.e1+4.e1 = 0 | 2.d1 3.d1 \
        | aw = +.1 | longn = .1 | a = 0 | lon | t | _b[#1:aw] = 0 | _b[#2:aw] = 0 | aw = 1d-1 | aw = 1.e1 | aw = 2/+8 | 2.d = 0 \
        | 2o.e1 = 0 | 2b.e1 = 0 | 1b.d1 | o.aw";
    let names = names.split(" | ").map(|text| {
        format!("constraint 9 {text}\ncapture poisson k aw longname L.x cL.x#c.z DS2.z i.e1 i.d1, constraints(9 7)")
    });
    let columns = "L.2.e1 = 0 | l1.2.e1 | L2.e1 = 0 | L.c.x = 0 | 2.e1#L.c.x = 0 | C.x = 0 | c..L.x | I2.e1 = 0 | 2BN.e1 = 0 \
        | 1BN.e1 | O.x = 0 | _b[O.x] = 0 | ib2.e1 = 0 | i2o.e1 = 0 | i.2.e1 = 0 | 2.i.e1 | 2.i.L0.e1 | c2.e1 = 0 | 2.e1#b.x = 0 | D.2.x = 0 \
        | 2.e1#oc.x = 0 | 2.e1#x | 2.3.e1 | _b[ 2.e1 # c.x ] = 0 | 2.e1 # c.x = 0 | x = 1.e-1 | 1.d-1*x = z \
        | x = 1.e1 | x = 1.e+1 | x = 1.k | _b[#1:x] = 0 | [#1]x = 0 | _b[:x] = 0 | _b[2.e#c.x] = 0 | [#1]lo = 0 | 2.e = 0 | 7 | X = 0 | 2x = 0 | nosuch";
    let columns: Vec<String> = columns
        .split(" | ")
        .map(|text| format!("\"{text}\""))
        .collect();
    let columns = format!(
        "regress y longname x z L.x L2.e1 i.L.e1 i.e1 i.e1#c.x i.e1#cL.x\nlocal all\nmatrix drop row\nforeach text in {} {{\n\
            constraint 9 `text'\nmakecns 9, r\nlocal all \"`all'`r(clist)' `r(cns1)';\"\n}}\n\
            hashed row \"`all'\"\nmatrix ALL = (ALL \\ (row, J(1, 4, 0)))\nregress y x",
        columns.join(" ")
    );
    m28_rows(
        "wave2f_m28_constraint_spellings",
        calls.chain(names).chain([columns]),
    );
}

/// Black-box Stata 19.5: `cnsreg`. It has no F test if a constraint of a slope has a constant, unless
/// the variance is robust, and `e(ll)` with `aweight`s scales them over all rows of the data.
#[test]
fn wave2f_m28_cnsreg_parity() {
    let forms = "x z i.c, constraints(1) | x z i.c, constraints(2) | x z i.c, constraints(3) | x z i.c, constraints(4 5) \
        | i.c x z, constraints(6 1) | x z, constraints(8) | x z, constraints(8 1) | x z, constraints(99) | x z, constraints(7) \
        | x z, constraints(1 7) | x z, constraints(1/3) | x z, constraints(1-2) | x z i.c, constraints(1) vce(robust) \
        | x z i.c, constraints(2) robust | x z i.c, constraints(1 5) vce(cluster b) | x z i.c, constraints(1) cluster(top) \
        | x z i.c [pw=w], constraints(1) | x z i.c [fw=w], constraints(1) vce(robust) | x z i.c [iw=aw], constraints(1) \
        | x z i.c [aw=aw], constraints(1) | x z [aw=aw] if x > 0, constraints(1) | x z [aw=aw] in 1/100, c(1) robust \
        | x z if x > 0, constraints(1) nocons | x z x, constraints(1) | x z | x z, constraints() | , constraints(7) \
        | ibn.c x, constraints(2) nocons | one x z, constraints(1) nocons | x z, constraints(10 7) | x z, constraints(1) nocon \
        | x z [aw=101-_n] in 1/100, constraints(1) | x z sa, constraints(1) | x z if x > 9, constraints(1) | x z, constraints(1) vce(hc3) | x z, constraints(1) level(80)";
    let calls = forms.split(" | ").map(|form| format!("cnsreg y {form}"));
    let after = "cnsreg y x z i.c if x > -1, constraints(1)\ncnsreg, level(90)\ntest x 3.c\n\
        matrix T = (r(F), r(df), r(df_r))\npredict p\npredict r, residuals\npredict s, stdp\n\
        summarize p\nmatrix P = (r(N), r(mean), r(sd))\nsummarize r\nmatrix R = (r(N), r(mean), r(sd))\n\
        summarize s\nmatrix S = (r(mean), r(sd))\nby top (b), sort: cnsreg y x z, constraints(1)";
    m28_rows("wave2f_m28_cnsreg", calls.chain([after.to_string()]));
}

/// Black-box Stata 19.5: `estat gof` and `estat classification` use every estimated coefficient. In a
/// model without the main effects that is also the one of `1b.c#c.x`. Rows that predict perfectly are
/// not in the tables, also with `if`. Whether a row has the value that is kept is decided in `float`, in
/// `predict` too.
#[test]
fn wave2f_m29_binary_fit_parity() {
    let designs = "i.c#c.x | i.c#i.w x | ibn.c#i.top x, nocons | i.top i.top#i.c | i.c#i.top#c.z \
        | i.c##c.x z | x i.c#c.x | 2.c#c.x z | x i.pp | L.x i.pp#c.z \
        | x dm | x c.fa#c.fb | z big | x dm i.area#i.c";
    let tables = designs.split(" | ").flat_map(|design| {
        ["logit", "probit"].map(|command| {
            format!(
                "quietly {command} d {design}\nforeach options in \"\" \", group(6)\" \" if x > 0\" {{\n\
                    quietly estat gof`options'\nmat GOF = (nullmat(GOF) \\ (r(chi2), r(df), r(m), r(p)))\n}}\n\
                foreach options in \"\" \" if x > 0\" {{\nquietly estat classification`options'\n\
                    mat HITS = (nullmat(HITS) \\ (r(P_corr), r(P_p1), r(P_n0), r(P_1p)))\n}}\n\
                foreach kind in pr xb stdp {{\npredict double fitted, `kind'\nquietly summarize fitted\n\
                    mat FITTED = (nullmat(FITTED) \\ (r(N), r(sum)))\ndrop fitted\n}}"
            )
        })
    });
    let setup = "gen byte pp = cond(d & !mod(_n, 5), 4, mod(_n, 3))\ngen int t = _n\nquietly tsset t\n\
        gen double dm = (pp == 4) - .07\ngen float fa = cond(pp == 4, 1, .1)\ngen float fb = .3\n\
        gen long big = cond(pp == 4, 30000000, 20000000 + mod(_n, 2))";
    let kept = ["GOF", "HITS", "FITTED"].map(|name| format!("matrix {name} = {name}"));
    let lines = [setup.to_string()].into_iter().chain(tables).chain(kept);
    run_m14("wave2f_m29_binary_fit", &lines.collect::<Vec<_>>(), 1e-6);
}

/// Black-box Stata 19.5: before version 11 a constraint that is not defined leaves `nbreg` as it is, and
/// `cnsreg` takes `robust` beside `cluster()`. `i2` is a level behind any operator, and in a list `o.x`,
/// omitted in one equation, is `x` in all of them.
#[test]
fn wave2f_m29_constraints_parity() {
    let tests = "version 10: nbreg kk x z, constraints(99) | version 10: nbreg kk x z, constraints(99) vce(robust) \
        | version 10: nbreg kk x z, constraints(1 99) | version 11: nbreg kk x z, constraints(99) \
        | nbreg kk x z, constraints(8) | nbreg kk x z, constraints()";
    let tests = tests.split(" | ").map(|fit| {
        format!(
            "{fit}\nmat TEST = (nullmat(TEST) \\ (e(df_m), e(chi2), e(ll), e(ll_0), e(ll_c), e(chi2_c)))\n\
                capture poisson k x"
        )
    });
    let fits = "cnsreg y x z i.c, constraints(1) robust cluster(b) | cnsreg y x z, constraints(1) cl(b) r \
        | cnsreg y x z, constraints(1) vce(cluster b) cluster(b) | cnsreg y x z, constraints(1) robust cluster() \
        | cnsreg y x z, constraints(1) vce(cluster b) robust | cnsreg y x z, constraints(1) vce(robust) cluster(b) \
        | cnsreg y x z, constraints(1) robust robust | cnsreg y x z, constraints(1) cluster(b) cluster(b) \
        | cnsreg, cluster()";
    let texts = "bni3.c = 0 | 3.bni.c = 0 | 3bni.c = 0 | 3bni3.c = 0 | bn.3i.c | 3i.c = 0 | Li2.c = 0 | 2.Li.c | 3i3.c = 0 \
        | o.x | co.x z | o.z | 2o.c | 2.c | 1b.c | o.x = 0 | oi2.c | L.x | x | 3i2.c | o.longn";
    let texts: Vec<String> = texts
        .split(" | ")
        .map(|text| format!("\"{text}\""))
        .collect();
    let lists = format!(
        "mat B = J(1, 15, 1)\n\
        mat colnames B = p:x p:longname p:o.z p:1b.c p:2.c p:3.c p:2L.c q:o.x q:z q:1b.c q:2o.c q:3.c q:L.x r:x r:o.longname\n\
        posted\nlocal all\nmat drop row\nforeach text in {} {{\nconstraint 9 `text'\nmakecns 9, r\n\
            local all \"`all'`r(clist)' `r(k)' `r(cns1)' `r(cns2)' `r(cns3)';\"\n}}\n\
        hashed row \"`all'\"\nmat ALL = (ALL \\ (row, J(1, 4, 0)))\nmatrix TEST = TEST\npoisson k x",
        texts.join(" ")
    );
    let posted = "poisson k x\nprogram define posted, eclass\ntempname b V\nmat `b' = B\nmat `V' = `b''*`b'\n\
        ereturn post `b' `V'\nend\npoisson k x";
    m28_rows(
        "wave2f_m29_constraints",
        [posted.to_string()]
            .into_iter()
            .chain(tests)
            .chain(fits.split(" | ").map(str::to_string))
            .chain([lists]),
    );
}

/// What Stata runs and Rustata refuses, and the model test that depends in Stata on rounding errors:
/// `x` and `z` cannot both be zero under constraint 3.
#[test]
fn wave2f_m28_constraints_fail_closed() {
    let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
    session
        .run_script(&format!("{M14_SETUP}{M28_SETUP}"))
        .unwrap();
    let refused = "poisson k x, constraints(2 7); nbreg kk x z, constraints(1) from(b); mlogit o x z, constraints(1); \
        cnsreg y x z, constraints(1) mse1; cnsreg y x z, constraints(1) collinear; cnsreg one x z, constraints(1); \
        logit d x z, constraints(1) vce(jackknife)";
    let texts = "x - z; x = +z; x = 2^2; x = z = 1; x = 0, z = 0; x = .; x != z; [k] x = 0; [#1]x; ?; x = 1e400; [#1]L. = 0; x # z";
    let texts = texts
        .split("; ")
        .map(|text| format!("constraint 9 {text}\npoisson k x z i.c, constraints(9)"));
    for call in refused.split("; ").map(str::to_string).chain(texts) {
        assert_eq!(
            session.run_script(&call).map_or_else(|e| e.rc(), |_| 0),
            199,
            "{call}"
        );
    }
    for (call, test) in [("poisson k x z", "chi2"), ("cnsreg y x z", "F")] {
        let call = format!(
            "{call}, constraints(3) vce(robust)\nassert e({test}) == . & e(p) == . & e(df_m) == 1"
        );
        session.run_script(&call).unwrap();
    }
}

/// `leaves BEFORE SEED ...` runs one command, then `bootstrap`, and returns what that leaves behind.
const M30_PROGRAMS: &str = r#"
gen str4 area = cond(g == 1, "a, b", "c: d")
save base, replace
program define panels
    gen int pid = 90 - k
    gen byte time = 1 + mod(_n - 1, 4)
    xtset pid time
end
program define unsorted
    panels
    gsort -y time
end
program define untimed
    panels
    drop time
end
program define unnamed
    panels
    drop pid
end
program define collapsed
    panels
    collapse (mean) y u x (max) time, by(pid k h)
    gsort -y
end
program define twice
    panels
    expand 2 in 7
end
program define holes
    panels
    replace g = . if inlist(_n, 9, 20, 21)
    replace g = .a if inlist(_n, 5, 34)
end
program define gaps
    holes
    xtset, clear
end
program define shuffled
    holes
    gsort -y
end
program define spaced
    panels
    replace time = 6 * time + 3 * mod(k, 2)
    xtset pid time, delta(2)
    gen byte half = ceil(k / 2)
end
program define merged
    panels
    replace time = time + 4 * mod(k, 2)
    gen byte half = ceil(k / 2)
end
program define leaves, rclass
    gettoken before 0 : 0
    gettoken seed 0 : 0
    `before'
    set seed `seed'
    gettoken first : 0
    if inlist("`first'", "xtreg", "regress", "clogit") capture `0'
    else capture bootstrap `0'
    local about "`=_rc'"
    if _rc == 0 {
        capture mat M = r(table)
        scalar others = 0
        foreach m in table b_bs ci_bc ci_bca accel {
            if "`m'" != "table" capture mat M = e(`m')
            if _rc continue
            mata: M = vec(st_matrix("M"))
            mata: st_numscalar("total", sum(M :* (1::rows(M))))
            mata: st_local("lost", strofreal(missing(M)))
            local about "`about' `lost' `: colfullnames M'"
            if "`m'" == "table" return scalar table = total
            else scalar others = 1.7 * others + total
        }
        return scalar others = others
        count if e(sample)
        foreach s in r(N) e(N) e(N_reps) e(N_misreps) e(N_clust) e(rank) runiform() {
            local about "`about' `=`s''"
        }
        * ties are in random order if rows have been left out
        if e(N) == _N & !strpos(`"`0'"', "pid)") & "`first'" != "xtreg" local order : sortedby
        local about "`about';`order';`e(cluster)';`e(clustvar)';`e(size)';`e(command)';`e(ties)'"
    }
    unab all : *
    * after collapse Stata has the name of a temporary variable there
    if "`before'" != "collapsed" local about "`about';`: char _dta[_TSpanel]' `: char _dta[_TStvar]'"
    local about "`about' `=e(N)' `all'"
    capture local about "`about' `: variable label new' `: type new'"
    capture describe using perms
    if _rc == 0 {
        local about "`about' `=r(width)'"
        erase perms.dta
    }
    return local about "`about';`=e(seed) == e(rngstate)'"
    sort t
end
program define rows, rclass
    syntax varlist(ts) [if] [in]
    marksample touse
    regress `varlist' if `touse'
    return scalar b = _b[_cons]
    return scalar rows = _N
end"#;

fn m30_stores(name: &str, calls: impl Iterator<Item = String>) {
    let calls: Vec<String> = calls.map(|call| format!("leaves {call}")).collect();
    let programs = format!("{M25_PROGRAMS}{M30_PROGRAMS}");
    series_stores(name, 4, &programs, &calls);
}

/// Black-box Stata 19.5: the options of `bootstrap` in every short form, those that exclude another
/// one, and those that may be given only once. A missing value in `reject()` is true, `ties` counts a
/// repetition equal to the observed value half, and `or`, `irr`, ... go to the command.
#[test]
fn wave2f_m30_bootstrap_options_parity() {
    let regress = "r(6) | rep(1e1) | reps(8.0) | reps(1) | reps(2.5) | reps() | r(6) r(6) | Reps(6) | r(6) nodots nodots \
        | r(6) nodots dots | r(6) dots(2) | r(6) dots(x) | r(6) noh nol | r(6) noh h | r(6) table notable | r(6) tie | r(6) ti(A) \
        | r(6) ties bca | r(6) doub | r(6) double mse | r(6) sa(perms, replace double) | r(6) noci nopv | r(6) nopv vsquish \
        | r(6) nodrop drop | r(6) nowarn force | r(6) cformat(%5.1f) | r(6) cformat(foo) | r(6) coefl | r(6) level(80) | r(6) l(80) \
        | r(6) seed() si() reject() str() cl() id() group() | r(6) seed(4) si(12) | r(6) cl(k) idc(new) | r(6) cl(k) idc(2w) \
        | r(6) idc(new) | r(6) cl(k) id(new b) | r(6) cl(k) str(g) | r(6) nosuch | r(6) reject(_b[u] > .1) \
        | r(6) reject(e(N)) | r(6) reject(e(N) > 40) | r(6) reject(sqrt(_b[u])) | r(6) reject(nosuch) | r(6) reject(\"a\") \
        | r(6) bca reject(_b[u] < -.2) | r(6) si(r(N) / 2) | r(6) dots() nodots | r(6) saving() | r(6) saving() saving(perms) \
        | r(6) cformat(%5.1f) cformat() | r(6) cformat() cformat(%5.1f) | r(6) dots() dots(2) | r(6) double sa(perms, replace) \
        | r(6) sa(perms, replace) | r(6) ties seed(4) bca | r(6) dots(0) nodots | r(6) level(80) l(80) | r(6) cl(g) bca";
    let regress = regress
        .split(" | ")
        .map(|options| format!("\"\" 3 _b, {options}: regress y u"));
    let others = "_b, r(6) or: logit b x | _b, r(6): logit b x, or | _b, r(6) or: logit b x, or | _b, r(6) ef: logit b x \
        | _b, r(6) eform(OR): logit b x | _b, r(6) or eform: logit b x | _b, r(6) eform: logit b x, or | _b, r(6) irr: poisson lvl x \
        | _b, r(6) or irr: logit b x | b=_b[u], r(6) eform: logit b x, or | u=_b[u], r(6) bca: regress y u | t=_b[u]/_se[u], r(6) bca: regress y u, vce(cluster k) \
        | t=_b[u]/_se[u], r(6) bca: regress y u, cluster(k) | _b, r(6): qui: regress y u | _b, r(6): regress y u, vce(robust) \
        | b=_b[u] n=e(N), r(6) nodrop bca: regress y u | _b, r(6) cl(k) id(g): regress y u g | _b, r(6) cl(k) str(g) id(g): regress y u \
        | _b, r(6) eform() or: logit b x | _b, r(6) irr or: logit b x | _b, r(6) or: logistic b x, coef | _b, r(6) coef: logistic b x \
        | b=_b[x], r(6) eform: logistic b x | b=r(F), r(6): test u | b=_b[u], r(6): summarize y | _b, r(6): summarize y \
        | _b, r(6) cl(k): regress y u if k == 3 | _b, r(6) cl(one): regress y u | _b, r(6) cl(k) str(g) id(new): regress y u \
        | b=_b[u] s=_se[u], r(6) ef: regress y u | (q: b=_b[u] s=_se[u]), r(6) eform: regress y u | _b, r(6) eform: poisson lvl x \
        | _b, r(6) force: regress y u if x > 0 [fw=w] | _b, r(6) force bca: regress y u [fw=w] | _b, r(6) force bca: regress y u [aw=w] \
        | _b, r(6) force bca: tobit y u [w=w], ll(0) | _b, r(6) force bca: logit b x [iw=w] \
        | m=r(mean), r(6) force bca: summarize u [iw=w]";
    let others = others
        .split(" | ")
        .map(|call| format!("\"regress y x\" 3 {call}"));
    m30_stores("wave2f_m30_bootstrap_options", regress.chain(others));
}

/// Black-box Stata 19.5: the first run of `bootstrap` reads all rows and the condition, the repetitions
/// the rows that count in the first run. With `nodrop` they draw from all rows and read the condition
/// again; the jackknife of `bca` does not. Panels that `idcluster()` numbers anew keep every row that the
/// condition picks, which sees the data in their order, and so does `vce(bootstrap)` of the `xt`
/// commands with a time variable. `collapse` that computes the time leaves no panels declared.
#[test]
fn wave2f_m30_bootstrap_rows_parity() {
    let calls = "n=_N b=_b[u], r(6): regress y u if x > 0 | n=_N b=_b[u] if x > 0, r(6): regress y u | n=c(N) m=r(mean), r(6): summarize y in 5/30 \
        | b=r(b) n=r(rows), r(6): rows y u if x > 0 | b=r(b) n=r(rows), r(6) nodrop: rows y u if x > 0 | _b, r(6) nodrop: regress y u if x > 0 \
        | _b if x > 0, r(6) nodrop: regress y u, robust | _b, r(6) nodrop bca: regress y u if x > 0 | b=_b[u] n=e(N), r(6) nodrop bca: regress y u if x > 0 \
        | _b, r(6) nodrop: regress y u in 5/30 | _b, r(6) nodrop: regress y u if _n > 8 | _b, r(6) nodrop: regress y u \
        | _b, r(6) nodrop cl(k): regress y u if x > 0 | _b, r(6) nodrop str(g): regress y u if x > 0 | _b, r(6): regress y u if x > 0 in 5/30 \
        | _b if x > 0, r(6): regress y u in 5/30 | _b if x > 0, r(6): regress y u if u > 0 | _b, r(6) bca: regress y u if x > 0 \
        | _b, r(6): regress y u if area == \"a, b\" | _b if area == \"c: d\", r(6): regress y u | _b, r(6): areg y u if x > 0, absorb(h) \
        | _b, r(6) str(h) cl(k) bca: regress y u | _b, r(6) cl(k) id(new): areg y u if x > 0, absorb(new) | _b, r(6) cl(k) id(new): regress y u new if k > 4 \
        | clogit b x, group(k) vce(bootstrap, r(6) bca)";
    let panels = "_b, r(6) cl(k) id(pid): regress y L.u | _b, r(6) cl(k) id(pid): regress D.y u | b=_b[L.u] n=e(N), r(6) cl(k) id(pid): xtreg y L.u, fe \
        | b=_b[L.u] n=e(N), r(6) cl(k) id(pid): regress y L.u if time > 1 | b=_b[u] n=_N, r(6) cl(k) id(pid): regress y u if L.u > 0 \
        | _b, r(6) cl(k) id(pid) nodrop: regress y L.u if g == 1 | b=_b[L.u] n=e(N), r(6) cl(k) id(pid): regress y L.u in 4/33 \
        | _b, r(6) cl(k) id(pid) str(g): regress y L.u | _b, r(6) cl(k) id(pid) bca: regress y L.u | _b, r(6) cl(k) id(pid) bca: regress y u \
        | _b, r(6): regress y L.u | m=r(mean), r(6): summarize L.u | _b, r(6) cl(h) id(pid): regress y u | _b, r(6): xtreg y u, fe | m=r(b), r(6) cl(k) id(pid): rows y L.u \
        | xtreg y x, re vce(bootstrap, r(6) size(5)) | xtreg y x if u > -.6, fe vce(bootstrap, r(6) size(_N / 8)) | xtreg y L.u, re vce(bootstrap, r(6) bca)";
    let stale = "_b, r(6) cl(k): regress y u | regress y u, vce(bootstrap, r(6) cl(k)) | xtreg y u, fe i(k) vce(bootstrap, r(6)) \
        | _b, r(6) cl(k) id(new): xtreg y u, fe i(new)";
    let collapsed =
        "_b, r(6) cl(k): regress y u | n=_N b=_b[u], r(6) cl(h) id(new): regress y u if _n > 2";
    let twice = "_b, r(6) cl(k) id(pid): regress y u | regress y u, vce(bootstrap, r(6) cl(k))";
    let holes = "xtreg y u, fe vce(bootstrap, r(6) str(g)) | _b, r(6) str(g): regress y u | _b, r(6) str(g) nodrop: regress y u if u > -.8 \
        | _b, r(6) str(g) cl(k) id(pid): regress y u | m=r(mean), r(6) str(g) si(_N / 5): summarize y | regress y u, vce(bootstrap, r(6) str(g) si(4))";
    let gaps = "_b, r(6) str(g) cl(k) bca: regress y u | _b, r(6) str(g h) cl(k) id(new): regress y u if u > -.8 \
        | regress y u if u > -9, vce(bootstrap, r(6) str(g)) | _b, r(6) str(g) cl(t): regress y u | b=_b[u], r(6) str(g) cl(k) si(1): regress y u";
    let shuffled = "xtreg y u, fe vce(bootstrap, r(6) str(g)) | xtreg y u, re vce(bootstrap, r(6) str(g)) \
        | _b, r(6) str(g) force: regress y u [fw=w]";
    let spaced = "_b, r(6) cl(half) id(pid): regress y u | _b, r(6) cl(h) id(pid): regress y u";
    let merged = "_b, r(6) cl(half) id(pid): regress y L.u | _b, r(6) cl(half) id(pid) nodrop: regress y D.u | _b, r(6) cl(h) id(pid): regress y u \
        | regress y u, vce(bootstrap, r(6) cl(h) id(pid))";
    let more = "xtreg y u, re i(h) vce(bootstrap, r(6)) | xtreg y nosuch, fe i(k) vce(bootstrap, r(6)) | xtreg y u, fe i(k) vce(bootstrap, r(6)) \
        | _b, r(6) cl(k) si(1): regress y L.u \
        | regress y u, vce(bootstrap, r(6) cl(k) si(1) id(new)) | regress y new, vce(bootstrap, r(6) cl(k) id(new)) | _b, r(6): regress y oL.u u \
        | _b, r(6) cl(k) bca: regress y L.u | b=_b[u], r(6): xtreg y u, fe i(k) \
        | _b, r(6) cl(k) id(pid): regress y ib2L.h | _b, r(6) cl(k) id(pid): regress y coL.u u \
        | _b, r(6) cl(k) id(pid) bca: regress y u if L.u > 0";
    let unsorted = panels.split(" | ").take(7).collect::<Vec<_>>().join(" | ");
    let sorted = "regress y u in 5/30, vce(bootstrap, r(6) cl(h) si(2)) | regress y u if _n > 8, vce(bootstrap, r(6) cl(k) id(pid)) \
        | regress y u if u > u[_n - 1], vce(bootstrap, r(6) cl(k)) | regress y u in 5/30, vce(bootstrap, r(6))";
    let before = [
        (r#""""#, calls),
        ("panels", panels),
        ("unsorted", &unsorted),
        ("unsorted", sorted),
        ("panels", more),
        ("untimed", stale),
        ("unnamed", stale),
        ("collapsed", collapsed),
        ("twice", twice),
        ("holes", holes),
        ("gaps", gaps),
        ("shuffled", shuffled),
        ("spaced", spaced),
        ("merged", merged),
    ];
    let calls = before.into_iter().flat_map(|(before, calls)| {
        let calls = calls.split(" | ");
        calls.map(move |call| format!("{before} 5 {call}"))
    });
    m30_stores("wave2f_m30_bootstrap_rows", calls);
}

/// What Stata runs and Rustata does not know: how `group()` numbers, the two levels, in which order
/// the rows of drawn clusters stand, and `eform` where it is not for the whole table.
#[test]
fn wave2f_m30_bootstrap_fails_closed() {
    let data =
        "clear\nset obs 40\ngen g = ceil(_n / 4)\ngen z = cos(_n)\ngen y = sin(_n)\nset seed 1";
    for call in [
        "_b, reps(5) cluster(g) idcluster(new) group(g): regress y z",
        "_b, reps(5) level(80) level(90): regress y z",
        "_b, reps(5) level() level(80): regress y z",
        "_b, reps(5) nodrop cluster(g): regress y z if _n > 4",
        "_b, reps(5) nodrop cluster(g): regress y z in 4/30",
        "_b, reps(5) nodrop bca: regress y z if z > z[1]",
        "_b _se, reps(5) eform: regress y z",
        "_b, reps(5) eform: qreg y z",
        "m=r(mean), reps(5) force bca: summarize y [fw=g / (g > 2)]",
    ] {
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        session.run_script(data).unwrap();
        let error = session.run_script(&format!("bootstrap {call}"));
        assert_eq!(error.map_or_else(|error| error.rc(), |_| 0), 199, "{call}");
    }
    let panels = "gen t = mod(_n, 4)\nxtset g t\ngsort -y";
    for (more, call) in [
        ("", "xtreg y z in 4/30, fe vce(bootstrap, reps(5))"),
        (
            "replace t = 2 in 1/9",
            "regress y z if z > z[_n - 1], vce(bootstrap, reps(5) cluster(g))",
        ),
        (
            "gen k = ceil(g / 2)",
            "bootstrap _b, reps(5) nodrop bca cluster(k) idcluster(g): regress y z if L.z > 0",
        ),
        (
            "stset z [fw=g] if z > 0",
            "bootstrap _b, reps(5) force bca: stcox y",
        ),
    ] {
        let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
        session
            .run_script(&format!("{data}\n{panels}\n{more}"))
            .unwrap();
        let error = session.run_script(call);
        assert_eq!(error.map_or_else(|error| error.rc(), |_| 0), 199, "{call}");
    }
}

/// Black-box Stata 19.5: the offset does not make other covariate patterns, and the successes expected
/// in a pattern are the sum over its rows. `predict, equation()` also reaches the rows that a perfect
/// predictor took out of the fit.
#[test]
fn wave2f_m30_offset_fit_parity() {
    let fits = "logit d i.c x, offset(off) | probit d i.c i.w, offset(off) | logistic d i.c if x > 0, offset(rough) \
        | logit d i.c [fw=w], offset(off) | logit d pp z, offset(off) | probit d dm x | probit d i.pp#i.top z";
    let after = "mat FIT = J(1, 6, 0)\nlocal k 0\nlocal texts\n\
        foreach options in \"\" \", all\" \" if x > 0\" \" if c < 3, outsample\" \", group(6)\" {\n\
            quietly estat gof`options'\nlocal ++k\n\
            mat FIT = FIT + `k' * (r(chi2), r(df), r(m), max(r(p), 0), 0, 0)\n}\n\
        foreach test in \"gof if x > 0, all\" \"gof in 1/99, all outsample\" \"gof if c == 1\" \"gof if c < 3\" \"classification if x > 0, all\" {\n\
            capture estat `test'\nlocal texts \"`texts' `=_rc'\"\n}\n\
        foreach options in \"eq(#1)\" \"equation(#1) xb\" \"eq(d) stdp\" \"eq(d) nooffset\" xb pr stdp {\n\
            predict double fitted if z > -.9, `options'\nquietly summarize fitted\nlocal ++k\n\
            local texts \"`texts' `: variable label fitted'\"\nmat FIT = FIT + `k' * (0, 0, 0, 0, r(N), r(sum))\ndrop fitted\n}\n\
        hashed TEXTS \"`texts'\"\nmat FITS = (nullmat(FITS) \\ FIT)";
    let fits = fits
        .split(" | ")
        .map(|fit| format!("quietly {fit}\n{after}"));
    let setup = "gen byte pp = cond(d & !mod(_n, 5), 4, mod(_n, 3)) == 4\ngen float dm = pp - .1\n\
        gen double off = .3 * sin(_n * .7)\ngen double rough = round(off, .2)";
    let kept = ["FITS", "TEXTS"].map(|name| format!("matrix {name} = {name}"));
    let lines = [setup.to_string()].into_iter().chain(fits).chain(kept);
    run_m14("wave2f_m30_offset_fit", &lines.collect::<Vec<_>>(), 1e-6);
}

/// `binom` runs one fit and appends its results to `FITS`, with all names and whole numbers in a hash.
/// `shape` only adds the sample and the names, for fits with an infinite coefficient.
const M31_SETUP: &str = r#"gen byte rare = d & !mod(_n, 5)
gen byte never = !d & !mod(_n, 7)
gen float dm = rare - .1
gen byte c0 = c if !(c == 3 & !d)
gen byte ones = 1
gen byte three = 3
gen byte late = 1 + 2 * (_n > 230)
gen byte early = 1 if _n > 3
gen byte d3 = 3 * d
gen byte zero = 0
gen double off = .2 * sin(_n * .7)
gen double half = cond(_n > 200, .5, d)
gen byte dmiss = d if _n < 239
program define binom
    capture `0'
    local all "`=_rc'"
    mat ROW = J(1, 6, 0)
    if !_rc {
        quietly count if e(sample)
        local names : colfullnames e(b)
        local all "`names';`e(varfunct)';`e(varfuncf)';`e(linkf)';`e(m)';`e(vce)';`e(hac_lag)';`: word count `e(rules)''"
        local all "`all';`e(N)';`r(N)';`e(rank)';`e(df_m)';`e(df)';`e(converged)'"
        mat ROW = (e(ll), e(bic), e(deviance_p))
        mata: st_matrix("ROW", (st_matrix("ROW"), sum(st_matrix("e(b)")), sum(sqrt(diagonal(st_matrix("e(V)"))))))
        predict double fitted
        quietly summarize fitted
        mat ROW = (ROW, r(sum))
        local all "`all';`r(N)'"
        drop fitted
    }
    hashed ROW "`all'"
    mat FITS = (nullmat(FITS) \ ROW)
end
program define shape
    capture `0'
    mat ROW = J(1, 5, 0)
    if !_rc {
        mat ROW = (e(N), e(rank), e(df_m), e(df))
        local names : colfullnames e(b)
        hashed ROW "`names'"
    }
    mat SHAPES = (nullmat(SHAPES) \ (_rc, ROW))
end"#;

/// Three fits per row, since the golden file has a label for every row.
const M31_KEPT: &str =
    "mata: st_matrix(\"FITS\", colshape(st_matrix(\"FITS\"), 21))\nmatrix FITS = FITS";

/// Black-box Stata 19.5: with one trial per row `glm, family(binomial)` leaves out the same terms and
/// rows as `logit`, for every link, but `predict` fills those rows, and the deviance and the Pearson
/// statistic still count them. A variable for the trials counts as one trial only if it is 1 in all
/// the data, and a fraction only if it is in the sample.
#[test]
fn wave2f_m31_glm_perfect_predictors_parity() {
    let links = "|link(logit) irls|link(probit)|link(probit) irls|link(cloglog)|link(cloglog) irls|vce(robust)|vce(cluster b)\
        |link(probit) vce(opg)|link(cloglog) vce(robust) irls|noconstant|offset(off)|link(cloglog) exposure(w)|scale(x2)\
        |irls scale(x2)|link(probit) irls scale(dev)";
    let designs = "x rare never|i.rare z|x i.c0|x dm|z rare [fw=w]|x never [aw=w]|x rare [pw=w]|z rare [iw=w]|x rare never if z > -.8\
        |c.x##i.rare|x rare rare o.z|i.c0##i.never|x z";
    let every = links.split('|').enumerate().flat_map(|(i, link)| {
        let designs = designs.split('|').enumerate();
        // Four of the links meet every design, the others an eighth of them.
        designs
            .filter(move |(j, _)| [0, 1, 2, 4].contains(&i) || (i + j) % 8 == 0)
            .map(move |(_, design)| format!("binom glm d {design}, family(binomial) {link}"))
    });
    let others = "glm d x rare, family(binomial ones)|glm d x rare, family(binomial ones) irls|glm d x z, family(binomial ones) asis\
        |glm half x rare if _n < 200, family(binomial)|glm d x rare never [aw=w], family(binomial) irls scale(x2)\
        |glm zero x, family(binomial)|glm ones x, family(binomial) link(probit) irls|glm d x d, family(binomial)\
        |glm rare x if rare, family(binomial)|glm d x rare, family(bernoulli)|glm d x rare, family(be 1) link(cloglog)\
        |glm d top rare, family(binomial) link(identity)|glm d top rare never, family(binomial) link(log)\
        |glm d x rare, family(binomial) from(x=.1)|glm d rare never, family(binomial)|glm d rare, family(binomial) link(probit)\
        |glm dmiss x rare, family(binomial)|glm d x z, family(binomial) asis|glm d x z, family(binomial) asis irls link(probit)\
        |glm d x rare, family(binomial) vce(eim)|glm d x rare, family(binomial 3) asis|glm d x rare, family(binomial late) asis\
        |glm d x rare, family(gaussian) asis|glm k x rare, family(poisson) asis";
    let shapes = "glm d x rare, family(binomial late)|glm d x rare if _n < 230, family(binomial late)|glm d x rare, family(binomial early)\
        |glm d3 x rare, family(binomial 3)|glm d3 x rare, family(binomial three)|glm d3 x rare, family(bernoulli 3)\
        |glm half x rare, family(binomial)|glm half x rare, family(binomial) asis";
    let others = others.split('|').map(|fit| format!("binom {fit}"));
    let shapes = shapes.split('|').map(|fit| format!("shape {fit}"));
    let kept = [M31_KEPT, "matrix SHAPES = SHAPES"].map(str::to_string);
    let lines = [M31_SETUP.to_string()].into_iter().chain(every);
    let lines = lines.chain(others).chain(shapes).chain(kept);
    run_m14(
        "wave2f_m31_glm_perfect_predictors",
        &lines.collect::<Vec<_>>(),
        1e-6,
    );
}

/// With `asis` a perfect predictor has an infinite coefficient, and the number that Stata posts depends
/// on its last step.
#[test]
fn wave2f_m31_glm_asis_fails_closed() {
    let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
    session
        .run_script(&format!("{M14_SETUP}{M31_SETUP}"))
        .unwrap();
    for fit in [
        "glm d x rare",
        "glm d i.c0",
        "glm zero x",
        "glm d x never [fw=w]",
    ] {
        for options in ["", "link(probit) irls", "link(cloglog)"] {
            let call = format!("{fit}, family(binomial) asis {options}");
            let error = session.run_script(&call).unwrap_err();
            assert_eq!(error.rc(), 199, "{call}");
        }
    }
}

/// Black-box Stata 19.5: `ml` keeps the mean of a binomial row between 1e-8 and the trials less 1e-8,
/// and takes the likelihood, its derivatives and the fit statistics there. One outlying row used to
/// stop the steps of `glm` far from the maximum, with return code 0. `iterate(0)` with `from()` shows
/// single rows at a given predictor. `margins, vce(unconditional)` takes the scores at the same means.
#[test]
fn wave2f_m31_glm_means_at_the_limit_parity() {
    let setup = "gen byte up = d & sum(d) == 1
gen byte down = !d & sum(!d) == 1
gen double x40 = cond(up, 40, cond(down, -40, x))
gen double x90 = cond(up, 90, x)
gen double xa = cond(down, 3, x)
gen byte n = 4
gen byte s = cond(up, 4, cond(down, 0, 1 + 2 * d))
gen byte steep = 3 * x + z + 1.6 * sin(_n * 12.9898) > 0
program define after_glm
    quietly glm `0'
    quietly margins, vce(unconditional)
    mat ROW = (r(b), r(V))
    quietly margins, dydx(z) vce(unconditional)
    mat MARGINS = (nullmat(MARGINS), ROW, r(b), r(V))
end";
    let mut lines = vec![format!("{M31_SETUP}\n{setup}")];
    for link in ["logit", "probit", "cloglog"] {
        let fits = "d x90 z, family(binomial) vce(eim)|d x90 z i.top [aw=w], family(binomial) vce(robust)|s x40 z, family(binomial n) scale(x2)\
            |s x90 z [fw=w], family(binomial 4) vce(opg)|d xa z [pw=w], family(binomial) offset(off)";
        // The contradiction of the limit, on both sides, and a row between them.
        let rows = "s up, from(-30 0, copy) iterate(0)|s down, from(30 0, copy) iterate(0)|s top, from(-30 30, copy) iterate(0)";
        let rows = rows
            .split('|')
            .map(|row| format!("{row} family(binomial n)"));
        let fits = fits.split('|').map(str::to_string).chain(rows);
        lines.extend(fits.map(|fit| format!("binom glm {fit} link({link})")));
    }
    for link in ["logit", "probit"] {
        let fits = "steep x z, vce(robust)|d x90 z i.top [aw=w], vce(robust)|d x90 z [fw=w], vce(cluster b)\
            |d x40 z [pw=w], vce(robust) offset(off)";
        let fits = fits.split('|');
        lines.extend(fits.map(|fit| format!("after_glm {fit} family(binomial) link({link})")));
    }
    lines.push(M31_KEPT.to_string());
    lines.push("matrix colnames MARGINS = _\nmatrix MARGINS = MARGINS".to_string());
    run_m14("wave2f_m31_glm_means_at_the_limit", &lines, 1e-6);
}

/// Black-box Stata 19.5: after `irls` this variance leaves out the rows whose mean rounds to 0 or 1, and
/// with aweights it also depends on the weights of the rows that perfect predictors took out.
#[test]
fn wave2f_m31_unconditional_margins_after_irls_fail_closed() {
    let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
    let setup = "gen double x90 = cond(d & sum(d) == 1, 90, x)";
    let setup = format!("{M14_SETUP}{M31_SETUP}\n{setup}");
    session.run_script(&setup).unwrap();
    for (fit, rc) in [
        ("d x90 z", 199),
        ("d x rare [aw=w]", 199),
        ("d x rare z [pw=w]", 0),
        ("d x z [aw=w]", 0),
        ("d x z x [aw=w]", 0),
    ] {
        let fit = format!("glm {fit}, family(binomial) irls vce(robust)");
        session.run_script(&fit).unwrap();
        let result = session.run_script("margins, vce(unconditional)");
        assert_eq!(result.map_or_else(|error| error.rc(), |_| 0), rc, "{fit}");
    }
}

/// Black-box Stata 19.5: a row against the model can keep `glm` going for ever. It stops after
/// `c(maxiter)` steps with return code 0. A row at the limit adds nothing to `vce(eim)`: r(504).
#[test]
fn wave2f_m31_glm_stops_after_maxiter_steps() {
    let mut session = rustata_kernel::StataSession::new(std::env::temp_dir());
    let setup = "gen double far = cond(_n == 1, 21.5, 0)
gen byte against = d & _n > 1
gen byte first = _n == 1
gen byte n = 4";
    session.run_script(&format!("{M14_SETUP}{setup}")).unwrap();
    for (options, steps) in [
        ("", 300),
        ("link(probit)", 300),
        ("link(cloglog) iterate(7)", 7),
    ] {
        let fit = format!("glm against x z, family(binomial) offset(far) {options}");
        let check = format!("assert e(ic) == {steps} & e(converged) == 0");
        session.run_script(&format!("{fit}\n{check}")).unwrap();
    }
    let short = "set maxiter 20\nglm against x z, family(binomial) offset(far)\nassert e(ic) == 20";
    session.run_script(short).unwrap();
    let fit = "glm d first, family(binomial n) from(40 0, copy) iterate(0)";
    session.run_script(&format!("{fit} vce(oim)")).unwrap();
    let error = session.run_script(&format!("{fit} vce(eim)")).unwrap_err();
    assert_eq!(error.rc(), 504);
    // Every link and family has this limit, and `irls` stops there with r(430).
    let short = "set maxiter 3\nglm d x z, family(binomial) link(log)";
    let check = "assert e(ic) == 3 & e(converged) == 0";
    session.run_script(&format!("{short}\n{check}")).unwrap();
    let irls = "glm d x z, family(binomial) irls";
    let error = session.run_script(irls).unwrap_err();
    assert_eq!(error.rc(), 430);
    session.run_script(&format!("{irls} iterate(20)")).unwrap();
}

/// `ranked` runs one fit and appends its statistics to `RANKED`, with -9 for a missing value and the
/// counts of `e()` or the return code in a hash.
const GLM_FIT_SETUP: &str = r#"gen double gdp = 2e9 * z
gen double level = 3e10 + 1e9 * z
gen double tiny = x / 1e7
gen double bigger = 1e11 * cos(_n * 0.31)
gen double pos = exp(y / 3)
gen double off = .2 * sin(_n * .7)
gen byte five = 5
gen byte s = min(5, k)
gen byte none = 0
gen byte few = 1 + mod(_n, 3)
program define ranked
    capture `0'
    local counts "`=_rc'"
    mat ROW = J(1, 6, 0)
    if !_rc {
        local counts "`e(rank)';`e(df)';`e(df_m)';`e(k_autoCns)';`e(consonly)';`e(converged)'"
        mat ROW = (e(aic), e(dispers), e(phi), e(chi2), e(p))
        mata: st_matrix("ROW", (st_matrix("ROW"), sum(sqrt(diagonal(st_matrix("e(V)"))))))
        mata: st_matrix("ROW", editmissing(st_matrix("ROW"), -9))
    }
    hashed ROW "`counts'"
    mat RANKED = (nullmat(RANKED) \ ROW)
end"#;

fn glm_fit_case(name: &str, setup: &str, fits: impl Iterator<Item = String>) {
    let mut lines = vec![format!("{GLM_FIT_SETUP}\n{setup}")];
    lines.extend(fits.map(|fit| format!("ranked {fit}")));
    lines.push("matrix RANKED = RANKED".to_string());
    run_m14(name, &lines, 1e-6);
}

/// Black-box Stata 19.5: `e(rank)` after `glm` and `poisson` is the numerical rank of `e(V)`, and a
/// regressor in dollars has a variance below its limit. The degrees of freedom, the information
/// criteria and the dispersion follow it. The Wald test then goes missing, the likelihood-ratio test
/// of `poisson` stays. A linear model that starts at its solution also divides by this rank.
#[test]
fn glm_rank_of_large_regressors_parity() {
    let forms = "y,gaussian|pos,gaussian) link(log|pos,gamma) link(log|k,poisson|d,binomial";
    let designs =
        "x gdp|gdp|x level|gdp bigger i.few|x tiny|x gdp, noconstant|gdp [aw=w]|x gdp [pw=w]";
    let options = "|irls|vce(robust)|vce(cluster b)|vce(cluster few)|vce(opg)|vce(eim)|scale(x2)|irls scale(dev)|offset(off)";
    let options: Vec<_> = options.split('|').collect();
    let glm = forms.split('|').enumerate().flat_map(|(i, form)| {
        let (outcome, family) = form.split_once(',').unwrap();
        let options = &options;
        let designs = designs.split('|').enumerate();
        designs.map(move |(j, design)| {
            let (terms, noconstant) = design.split_once(',').unwrap_or((design, ""));
            let option = options[(3 * i + j) % options.len()];
            format!("glm {outcome} {terms}, family({family}) {noconstant} {option}")
        })
    });
    let gaussian = "glm y x gdp, technique(bhhh)|glm y x gdp, scale(dev)|glm y x gdp, scale(2)|glm y x gdp, vce(eim)\
        |glm y x gdp, offset(off)|glm y x gdp, from(_cons=1)|glm y x gdp, iterate(0)|glm y x gdp z [fw=w]";
    let poisson = "poisson k x gdp|poisson k gdp [pw=w]|poisson k x gdp, vce(robust)|poisson k x level, vce(cluster few)|poisson k x gdp, noconstant\
        |poisson k tiny gdp [fw=w]";
    let constant = "glm d none, family(binomial)|glm d none, family(binomial) irls|glm d, family(binomial)|poisson k none|poisson k";
    let others = [gaussian, poisson, constant].map(|fits| fits.split('|').map(str::to_string));
    glm_fit_case(
        "glm_rank_of_large_regressors",
        "",
        glm.chain(others.into_iter().flatten()),
    );
}

/// Black-box Stata 19.5: `vce(eim)` needs information about every term, and gives r(504) for base
/// levels, omitted terms and a singular matrix. Only `irls` takes them. Next to the upper limit of the
/// mean the variance keeps all its digits, however many trials there are.
#[test]
fn glm_information_parity() {
    let setup = "gen double z10 = cond(_n <= 5, 10, z)
gen byte high = 2 * z + x / 2 > 0 | _n <= 5
gen double near = x + (_n == 1) - (_n == 2)
gen byte first = d & sum(d) == 1
gen byte last = !d & sum(!d) == 1
gen double trials = 1e6
gen double wins = cond(first, trials, cond(last, 0, trials * (.2 + .6 * d)))
gen double trials8 = 1e8
gen double wins8 = 100 * wins";
    let links = ["logit", "probit", "cloglog"];
    let designs = "d x z|d x i.few|d x ibn.few, noconstant|d x x|d x i.few, irls|d x ib2.few [pw=w]|high x near z10";
    let binomial = links.into_iter().flat_map(|link| {
        let designs = designs.split('|').map(move |design| {
            let (terms, options) = design.split_once(',').unwrap_or((design, ""));
            format!("glm {terms}, family(binomial) link({link}) vce(eim) {options}")
        });
        let limits = ["", "8"].into_iter().flat_map(move |m| {
            ["first, from(30 0, copy)", "last, from(-30 0, copy)"].map(|start| {
                format!("glm wins{m} {start} iterate(0) family(binomial trials{m}) link({link})")
            })
        });
        designs.chain(limits)
    });
    let others = "y x i.few, family(gaussian)|pos x i.few, family(gamma) link(log)|k x i.few, family(poisson)|k x x, family(poisson) scale(x2)\
        |k x ibn.few, family(poisson) noconstant";
    let others = others.split('|').map(|fit| format!("glm {fit} vce(eim)"));
    glm_fit_case("glm_information", setup, binomial.chain(others));
}

/// Black-box Stata 19.5: `ml` starts after one weighted least-squares step, and goes on as `optimize()`
/// does, also where the likelihood is not concave. `e(V)` of the continuous families is scaled by the
/// dispersion from before the last step, that of the first step if there is no other, and `e(phi)` is
/// the one left for the next. Only a linear model with the literal `link(identity)` takes no step.
#[test]
fn glm_steps_parity() {
    let setup = r"gen double pos = exp(y / 3)
gen double part = pos if z > 0
gen double low = cond(z < -.9, z, pos)
gen byte zero = 0
program define steps
    quietly `0'
    mat ROW = (_b[x], _se[x], e(phi), e(chi2), e(ic), e(ll))
    mat STEPS = (nullmat(STEPS) \ ROW)
end";
    let mut lines = vec![setup.to_string()];
    for model in [
        "pos x z, family(gamma) link(log)",
        "pos x z [aw=w], family(igaussian) link(log)",
        "pos x z [fw=w], family(gaussian) link(log)",
        "pos x z, family(gaussian) link(power .5)",
        "k x z, family(poisson)",
        "k x z [pw=w], family(poisson) link(power .5)",
        "k x i.top, family(nbinomial 1)",
        "d x z, family(binomial) link(cloglog)",
    ] {
        for options in ["", "iterate(1)"] {
            lines.push(format!("steps glm {model} {options}"));
        }
    }
    let options = "vce(robust)|vce(eim)|vce(opg)|technique(nr bhhh)|technique(bfgs)|technique(bfgs 2 nr) iterate(4)\
        |technique(bhhh) iterate(4)|offset(z) iterate(0)|from(x=.1 _cons=1) iterate(0)|ltolerance(1e-9)\
        |technique(bhhh 0 nr) iterate(2)|mu(low) iterate(0)";
    for options in options.split('|') {
        lines.push(format!(
            "steps glm pos x z, family(gamma) link(log) {options}"
        ));
    }
    for options in ["link(power 1)", "technique(nr bhhh)", "mu(part)"] {
        lines.push(format!("steps glm pos x z, {options}"));
    }
    lines.push("steps version 10: glm k x zero, family(poisson) vce(eim)".to_string());
    // Fits that go through a region where the likelihood is not concave. The second one takes 26 steps
    // there, and rounding grows from step to step.
    for (n, seed, last, y, fit) in [
        (
            30,
            70161,
            "",
            "exp(.7 + .2 * x - .1 * z) * rgamma(.5, 2)",
            "x c.x#c.z, family(igaussian) link(identity)",
        ),
        (
            100,
            80009,
            "iterate(12)",
            "exp(1 + .4 * x - .3 * z + .3 * g + 1.2 * rnormal())",
            "x z i.g, family(igaussian) link(identity)",
        ),
        (
            100,
            80014,
            "",
            "exp(1 + .4 * x - .3 * z + .3 * g + 1.2 * rnormal())",
            "i.g##c.x z, family(gaussian) link(log)",
        ),
        // The test for convergence looks at the Hessian and fails, which renews the dispersion
        (
            80,
            808,
            "technique(bhhh)",
            "exp(.5 + .4 * x - .3 * z) * rgamma(1.5, 1)",
            "x z, family(gamma) link(log)",
        ),
        // Outcomes below 0
        (
            60,
            42424,
            "technique(bfgs)",
            "cond(g == 0, -abs(rnormal()), exp(.5 + .3 * x + .2 * g) + .3 * rnormal())",
            "i.g x, family(gaussian) link(log)",
        ),
    ] {
        lines.push(format!(
            "clear
quietly set obs {n}
set seed {seed}
gen double x = rnormal()
gen double z = rnormal()
gen byte g = mod(_n, 3)
gen double y = {y}
steps glm y {fit} iterate(4)
steps glm y {fit} {last}"
        ));
    }
    lines.push("matrix STEPS = STEPS".to_string());
    lines.push(
        "gen byte none = 0
quietly glm y none, noconstant
matrix NONE = (e(ll), e(phi), e(ic), e(rank))
replace y = 2
capture glm y x
matrix NONE = (NONE, _rc)"
            .to_string(),
    );
    run_m14("glm_steps", &lines, 1e-6);
}

const GLM_OPT_SETUP: &str = r#"gen double pos = exp(y / 3)
gen byte none = 0
gen double shifted = 1e6 + x
gen double away = 3e4 + z
gen double far = 2.5 + .2 * z
gen byte five = 5
mata:
void pack(real rowvector row, real matrix b, real matrix V)
{
    row = editmissing((row, sum(b), sum(sqrt(diagonal(V)))), -9)
    st_matrix("ROW", (sum(row[(1, 2)]), sum(row[(3, 4, 5)])))
}
end
program define posted
    capture `0'
    local texts "`=_rc'"
    mat ROW = (0, 0)
    if !_rc {
        local texts "`e(ic)';`e(rank)';`e(converged)';`e(vce)';`e(vcetype)';`e(technique)'"
        mat ROW = (e(ll), e(chi2), e(phi))
        mata: pack(st_matrix("ROW"), st_matrix("e(b)"), st_matrix("e(V)"))
    }
    hashed ROW "`texts'"
    mat POSTED = (nullmat(POSTED) \ ROW)
end"#;

/// Each fit posts a row: the likelihood plus the Wald test, the dispersion plus the sums of the
/// coefficients and standard errors, and a hash of the counts and texts, or of the return code.
fn glm_opt_case(name: &str, setup: &str, fits: &[String]) {
    let mut lines = vec![format!("{GLM_OPT_SETUP}\n{setup}")];
    lines.extend(fits.iter().map(|fit| match fit.strip_prefix('!') {
        Some(line) => line.to_string(),
        None => format!("posted {fit}"),
    }));
    lines.push("matrix POSTED = POSTED".to_string());
    run_m14(name, &lines, 1e-6);
}

/// Black-box Stata 19.5: a fit that stops early posts the dispersion of its last look at the
/// likelihood, and all but a plain `nr` or `bhhh` look once more after the last step.
#[test]
fn glm_early_stop_parity() {
    let options = ["", "vce(eim)", "vce(robust)", "vce(opg)", "vce(oim)"];
    let mut fits = Vec::new();
    // `bhhh` has a failed test for convergence after the second of these steps
    for (seed, family, steps) in [
        (1003, "gaussian", [2, 14, 15]),
        (808, "gamma", [3, 7, 8]),
        (303, "igaussian", [0, 1, 4]),
    ] {
        fits.push(format!(
            "!clear
quietly set obs 80
set seed {seed}
gen double x = rnormal()
gen double z = rnormal()
gen double y = exp(.4 + .5 * x - .4 * z) * rgamma(1.5, 1)
gen double w = .5 + runiform()"
        ));
        let mut add = |technique: &str, option: &str, step: i32| {
            let weight = if step == 14 && option.is_empty() {
                "[pw=w]"
            } else {
                ""
            };
            fits.push(format!(
                "glm y x z {weight}, family({family}) link(log) technique({technique}) {option} iterate({step})"
            ));
        };
        for step in steps {
            let options = &options[..if step == steps[1] { 5 } else { 1 }];
            for option in options {
                add("bhhh", option, step);
                add("bhhh 5", option, step);
            }
            for technique in ["bfgs", "bhhh 2 nr 2", "nr 2 bhhh 2", "bfgs 3 bhhh 2"] {
                add(technique, "", step);
            }
        }
    }
    glm_opt_case("glm_early_stop", "", &fits);
}

/// Black-box Stata 19.5: `mu()` may leave the range of the family, unless the rows without a value of
/// the link turn the sum of the weights in the first step around. A model without terms posts a
/// dispersion of 0, and no degree of freedom left gives r(430). The Wald test needs every slope, but
/// not the constant term.
#[test]
fn glm_start_parity() {
    let mut fits = Vec::new();
    for (model, starts) in [
        ("pos x z, family(igaussian) link(log)", "-.002|-9"),
        ("pos x z, family(igaussian) link(identity)", "-.002"),
        ("pos x z, family(gamma) link(log)", "-9"),
        ("k x z, family(poisson)", "-.5|-900"),
        ("k x z [fw=w], family(nbinomial 1)", "-900"),
        ("d x z, family(binomial)", "1.3|9"),
    ] {
        let outcome = model.split(' ').next().unwrap();
        for start in starts.split('|') {
            fits.push("!capture drop start".to_string());
            fits.push(format!(
                "!gen double start = cond(_n <= 8, {start}, ({outcome} + .5) / 2)"
            ));
            for option in ["", "iterate(0)"] {
                fits.push(format!("glm {model} mu(start) {option}"));
            }
        }
    }
    for terms in ["x shifted", "shifted away"] {
        for (y, family) in [
            ("pos", "gaussian"),
            ("pos", "gamma) link(log"),
            ("k", "poisson"),
        ] {
            for option in ["", "vce(robust)"] {
                fits.push(format!("glm {y} {terms}, family({family}) {option}"));
            }
        }
    }
    let empty = "none none|none none, scale(2)|y none|pos none, family(gamma) offset(far)\
        |pos none, family(igaussian) offset(far)|five none, family(gamma) link(log) offset(z)";
    fits.extend(empty.split('|').map(|fit| {
        let (terms, options) = fit.split_once(',').unwrap_or((fit, ""));
        format!("glm {terms}, noconstant {options}")
    }));
    for (n, size) in [(2, "2e9"), (2, "1"), (3, "1e11")] {
        fits.push(format!(
            "!clear
quietly set obs {n}
gen double x = {size} * _n
gen double z = cos(_n)
gen double y = exp(.5 + .2 * _n + .1 * sin(_n))"
        ));
        let terms = if n == 2 { "x" } else { "x z" };
        for family in [
            "gaussian) link(log",
            "gamma) link(log",
            "igaussian) link(log",
        ] {
            for option in ["", "iterate(0)"] {
                fits.push(format!("glm y {terms}, family({family}) {option}"));
            }
        }
    }
    glm_opt_case("glm_start", "", &fits);
}

/// Black-box Stata 19.5: the number of steps of `dfp` and `bfgs` goes by the last bits of their
/// matrix and of the likelihood, which `optimize()` and `glm` sum in quad precision.
#[test]
fn quasi_newton_steps_parity() {
    let setup = r#"mata:
void gauss(real scalar todo, real rowvector b, real colvector y, real matrix X, real colvector v, real matrix S, real matrix H)
{
    real colvector mu, r
    mu = exp(X * b')
    r = y - mu
    v = -.5 * r:^2 / 11.5 :- .5 * ln(2 * pi() * 11.5)
    if (todo >= 1) S = (r :* mu / 11.5) :* X
    if (todo == 2) H = cross(X, mu :* (r - mu) / 11.5, X)
}
void go(string scalar technique, real scalar steps)
{
    transmorphic s
    real rowvector counts
    s = optimize_init()
    optimize_init_evaluator(s, &gauss())
    optimize_init_evaluatortype(s, "gf2")
    optimize_init_argument(s, 1, st_data(., "y"))
    optimize_init_argument(s, 2, st_data(., "x z one"))
    optimize_init_params(s, (.5, -.25, .375))
    optimize_init_technique(s, technique)
    optimize_init_conv_maxiter(s, steps)
    optimize_init_tracelevel(s, "none")
    optimize_init_conv_warning(s, "off")
    optimize_init_evaluations(s, "on")
    (void) _optimize(s)
    counts = (optimize_result_iterations(s), optimize_result_converged(s))
    // Reading the variance can add a call
    if (cols(tokens(technique)) > 2) counts = (counts, optimize_result_evaluations(s))
    st_local("texts", invtokens(strofreal(counts), ";"))
    pack((optimize_result_value(s), 0, 0), optimize_result_params(s), optimize_result_V(s))
}
end
program define go
    gettoken technique steps : 0, parse(",")
    gettoken comma steps : steps, parse(",")
    mata: go("`technique'", `steps')
    hashed ROW "`texts'"
    mat POSTED = (nullmat(POSTED) \ ROW)
end"#;
    let mut fits = Vec::new();
    for seed in 101..=106 {
        fits.push(format!(
            "!clear
quietly set obs 80
set seed {seed}
gen double x = rnormal()
gen double z = rnormal()
gen byte one = 1
gen double y = exp(.4 + .5 * x - .3 * z) * rgamma(.9, 1.2)"
        ));
        for technique in ["dfp", "bfgs"] {
            fits.push(format!("!go {technique}, 300"));
            fits.push(format!("!go {technique}, 4"));
            fits.push(format!(
                "glm y x z, family(gaussian) link(log) technique({technique}) from(.5 -.25 .375, copy) scale(11.5)"
            ));
        }
        if seed == 101 {
            for technique in ["bhhh 5", "bhhh", "bhhh 3 bhhh 3", "nr 5"] {
                fits.push(format!("!go {technique}, 300"));
            }
            for schedule in ["bhhh 2 nr 2, 2", "nr 2 bhhh 2, 1", "bfgs 2 nr 2, 3"] {
                fits.push(format!("!go {schedule}"));
            }
        }
    }
    glm_opt_case("quasi_newton_steps", setup, &fits);
}

/// Black-box Stata 19.5: `technique()` is posted as it was typed, and the outer products give the
/// variance of `ml` after `bhhh` alone, not after `bhhh 5` or `bhhh bhhh`. `arima` takes them after
/// `bhhh 5`, too.
#[test]
fn optimize_technique_counts_parity() {
    let setup = "gen int t = _n
tsset t
program define counted
    args lnf xb
    quietly replace `lnf' = $ML_y1 * `xb' - exp(`xb') - lnfactorial($ML_y1)
end";
    let mut fits = Vec::new();
    let techniques = "bhhh|bhhh 5|bhhh bhhh|bhhh 3 bhhh 3|nr 5|bfgs 3|dfp 7|bhhh 2 nr";
    for technique in techniques.split('|') {
        for option in ["", "vce(robust)"] {
            fits.push(format!(
                "ml model lf counted (k = x z), technique({technique}) {option} maximize nolog"
            ));
        }
        fits.push(format!("arima y x, ar(1) technique({technique}) nolog"));
        fits.push(format!("glm k x z, family(poisson) technique({technique})"));
    }
    glm_opt_case("optimize_technique_counts", setup, &fits);
}

/// Black-box Stata 19.5: outside the limits of its family `glm` takes the likelihood at the limit, and
/// it starts from the first weighted step also where that leaves the range. A step of `irls` without
/// any usable row is r(459), like a `mu()` without one, also for a model without terms. The Wald test
/// needs slopes that vary beside the constant term, here in the scores of two or three clusters.
#[test]
fn glm_held_means_parity() {
    let mut fits = Vec::new();
    for seed in [501, 503] {
        fits.push(format!(
            "!clear
quietly set obs 40
set seed {seed}
gen double x = rnormal()
gen double z = rnormal()
gen byte g = ceil(_n / 20)
gen byte h = ceil(_n / 14)
gen byte none = 0
gen double low = -2
gen double hole = .
gen double pos = exp(.5 + .6 * x - .2 * z) * rgamma(3, 1/3)
gen k = rpoisson(exp(.5 + .6 * x - .2 * z))
gen byte d = runiform() < invlogit(x - z)
gen double y = rnormal()"
        ));
        for fit in "k x z, family(poisson) link(identity)|k x z, family(poisson) link(identity) vce(robust)\
            |k x z, family(poisson) link(identity) iterate(0)|k x z, family(nbinomial 1) link(identity)\
            |pos x z, family(gamma)|pos x z, family(gamma) link(identity)|pos x z, family(gamma) link(identity) iterate(0)\
            |pos x z, family(igaussian) link(identity)|pos x z, family(igaussian) link(identity) iterate(0)\
            |d x z, family(binomial) link(identity)|d x z, family(binomial) link(log)\
            |k x z, family(nbinomial 1) link(power -3) irls mu(low)|k x z, family(poisson) link(power -2) irls mu(low)\
            |k x z, family(poisson) link(power 2) irls mu(low)|k x z, family(poisson) link(power 3) mu(low)\
            |k none, noconstant family(poisson) mu(low)|k none, noconstant family(poisson) irls mu(none)|pos none, noconstant family(gamma) link(log) mu(hole)\
            |y x, vce(cluster g)|k x, family(poisson) vce(cluster g)|k x z, family(poisson) vce(cluster h)\
            |pos x, family(gamma) link(log) vce(cluster g)"
            .split('|')
        {
            fits.push(format!("glm {fit}"));
        }
    }
    // Steps that Stata takes from very far: a search in vain, a likelihood of 1e21, a dispersion of
    // 1e21 that a macro cuts to 12 digits, rows whose mean rounds to 0, and logit rows below -709
    for seed in [208, 501] {
        fits.push(format!(
            "!clear
quietly set obs 50
set seed {seed}
gen double x = rnormal()
gen double z = rnormal()
gen double pos = exp(.5 + .6 * x - .2 * z) * rgamma(3, 1/3)
gen double y = 1 + .5 * x + rnormal()
gen double off = cond(_n == 1, -300, 0)
gen k = cond(_n == 1, 0, rpoisson(exp(.5 + .6 * x)))
gen double away = cond(_n == 1, -2000, x)
gen byte d = runiform() < invlogit(x - z)"
        ));
        let far = "pos x z, family(igaussian) link(identity)|k x z, family(poisson) from(0 0 50, copy) nonrtolerance\
            |k away, family(poisson) vce(eim)|k away, family(nbinomial 1) vce(eim)\
            |y x, family(gaussian) link(log) offset(off)|d x z, family(binomial) from(900 1 0, copy)\
            |d x z, family(binomial 3) from(900 1 0, copy) iterate(0)";
        fits.extend(far.split('|').map(|fit| format!("glm {fit}")));
    }
    glm_opt_case("glm_held_means", "", &fits);
}

const GLM_ROWS: &str = "gen double x = rnormal()
gen double z = rnormal()
gen byte g = mod(_n, 4)
gen double a = .2 + 2 * runiform()
gen byte f = 1 + floor(3 * runiform())
gen double off = .2 * rnormal()
gen byte m = 8 + 3 * (_n > 30)
gen double y = exp(.4 + .3 * x) * rgamma(3, 1/3)
gen double y0 = cond(mod(_n, 6), y, 0)
gen double yn = y0 - .1
gen c = rpoisson(exp(.4 + .3 * x))
gen byte d = runiform() < invlogit(.2 + .5 * x)
gen byte k = rbinomial(8, invlogit(.2 + .5 * x))
gen double u = .05 + .9 * runiform()";

/// Black-box Stata 19.5: `family(gamma)` fits outcomes of 0 and below, whose deviance is left out of the
/// sum. For zeros `family(igaussian)` has no likelihood, but `irls` runs. Other outcomes outside the
/// range are r(499) and leave the last estimates alone.
#[test]
fn glm_outcomes_outside_the_range_parity() {
    let mut fits = vec![format!(
        "!clear\nquietly set obs 60\nset seed 5\n{GLM_ROWS}"
    )];
    fits.push("!gen double one = cond(_n == 7, -.5, y)\ngen double nil = 0".to_string());
    for y in ["y0", "yn", "one"] {
        for form in "link(log)|link(identity)||link(log) irls|irls|link(log) vce(robust)\
                |link(log) vce(opg)|link(log) scale(dev) irls|link(log) technique(bfgs)\
                |link(log) iterate(0)|noconstant|link(log) vce(cluster g)"
            .split('|')
        {
            fits.push(format!("glm {y} x z, family(gamma) {form}"));
        }
        for weight in ["aw=a", "pw=a"] {
            fits.push(format!("glm {y} i.g x [{weight}], family(gamma) link(log)"));
        }
        for form in "igaussian) link(log|igaussian) link(log) irls iterate(100|igaussian|poisson\
                |poisson) irls iterate(100|nbinomial 1"
            .split('|')
        {
            fits.push(format!("glm {y} x z, family({form})"));
        }
    }
    fits.push("glm nil x, family(gamma) link(log)".to_string());
    fits.push("glm c x if c, family(poisson)".to_string());
    // Which failures keep e(): only a start that fits nothing clears it
    for fit in [
        "yn x, family(poisson)",
        "y0 x, family(igaussian) link(log)",
        "nil x, family(gamma)",
        "nil x, family(nbinomial 1)",
        "y i.g x, family(gamma) link(log) vce(eim)",
        "c i.g x, family(poisson) vce(eim)",
        "yn x, family(gamma) link(logit)",
        "u x, family(gaussian) link(probit) from(40 0, copy)",
    ] {
        fits.push(format!(
            "!quietly regress y x\ncapture glm {fit}\nmat ROW = (_rc, 0)"
        ));
        fits.push("!hashed ROW \"`e(cmd)'\"\nmat POSTED = (POSTED \\ ROW)".to_string());
    }
    for trials in [".5", "-1", "1.5"] {
        fits.push(format!("glm d x z, family(binomial {trials})"));
    }
    glm_opt_case("glm_outcomes_outside_the_range", "", &fits);
}

/// Black-box Stata 19.5: `link(loglog)` is `-ln(-ln(mu / m))`, with the limits of the mean that the
/// other links have.
#[test]
fn glm_loglog_link_parity() {
    let mut fits = vec![format!(
        "!clear\nquietly set obs 60\nset seed 11\n{GLM_ROWS}\ngen byte own = _n == 1"
    )];
    for (outcome, family) in [("d", "binomial"), ("k", "binomial m")] {
        for form in "|irls|vce(robust)|vce(eim)|vce(opg)|iterate(0)|technique(bfgs)|technique(bhhh)\
            |scale(x2)|noconstant|offset(off)|irls vce(oim)|irls vce(robust)"
            .split('|')
        {
            fits.push(format!(
                "glm {outcome} x z, family({family}) link(logl) {form}"
            ));
        }
        fits.push("!mat ROW = (0, 0)".to_string());
        fits.push("!hashed ROW \"`e(link)';`e(linkt)';`e(linkf)';`e(power)'\"".to_string());
        fits.push("!mat POSTED = (POSTED \\ ROW)".to_string());
    }
    for family in ["gaussian", "poisson", "gamma", "igaussian", "nbinomial 1"] {
        for form in ["", "irls"] {
            fits.push(format!("glm u x, family({family}) link(loglog) {form}"));
        }
    }
    for weight in ["aw=a", "fw=f", "pw=a", "iw=a"] {
        fits.push(format!(
            "glm d x z [{weight}], family(binomial) link(loglog)"
        ));
    }
    // Shares in other families: means that reach 0 or 1 at a trial step, at the solution or at the start
    fits.push(
        "!gen double steep = max(min(invlogit(3 * x), 1 - 1e-6), 1e-6)\ngen double step = cond(x > 0, .9999, .0001)"
            .to_string(),
    );
    for link in ["logit", "probit", "cloglog", "loglog"] {
        for fit in "u x, family(gaussian) technique(bfgs)|steep x, family(gamma)|step x, family(poisson) iterate(20)\
            |step x, family(gaussian) irls|u own, family(poisson) from(-720 0, copy) iterate(0)"
            .split('|')
        {
            fits.push(format!("glm {fit} link({link})"));
        }
    }
    // A row at each limit of its mean, and one whose mean overflows
    for start in ["-1000", "-40", "-2.9", "5", "40"] {
        fits.push(format!(
            "glm k own, family(binomial m) link(loglog) from({start} 0, copy) iterate(0)"
        ));
    }
    // `irls` with a row far out: its mean is held, or does not exist, or has no slope
    fits.push(
        "!gen double far = cond(_n == 1, 6, x)\ngen byte miss = cond(_n == 1, 0, d)\ngen byte hit = cond(_n < 3, _n - 1, d)"
            .to_string(),
    );
    for vce in ["", "vce(robust)", "vce(cluster g)", "vce(oim)", "vce(opg)"] {
        fits.push(format!(
            "glm miss far z, family(binomial) link(probit) irls {vce}"
        ));
    }
    fits.push("glm miss far z [pw=a], family(binomial) link(probit) irls".to_string());
    fits.push("!replace far = cond(_n == 1, -900, cond(_n == 2, 900, 3 * x))".to_string());
    for form in ["cloglog) irls", "cloglog) irls vce(robust)", "logit) irls"] {
        fits.push(format!("glm hit far z, family(binomial) link({form}"));
    }
    fits.push("glm step far, family(gaussian) link(logit) irls vce(robust)".to_string());
    glm_opt_case("glm_loglog_link", "", &fits);
}

/// One row of `RESTS` per call, with four statistics, for the rows that `$ROWS` selects.
const RESTS_SETUP: &str = r#"program define rests
    capture matrix drop ROW
    foreach option of local 0 {
        capture drop p_
        capture predict p_ $ROWS, `option'
        local texts "`=_rc'"
        local cells 0, 0
        if !_rc {
            local texts "0;`: type p_';`: variable label p_'"
            quietly count if missing(p_)
            local missing = r(N)
            quietly gen double q_ = cond(missing(p_), 0, p_)
            quietly replace q_ = q_ * _n
            quietly summarize q_
            local cells `r(sum)', `missing'
            drop q_
        }
        mat ROW = (nullmat(ROW), `cells')
        hashed ROW "`texts'"
    }
    mat RESTS = (nullmat(RESTS) \ ROW)
end"#;

/// Black-box Stata 19.5: the hat diagonal after `glm` is computed again over the estimation sample, with
/// the expected weights and a constant, whatever `vce()` was. The likelihood residual needs it. The
/// score divides by `e(phi)`.
#[test]
fn glm_likelihood_and_score_residuals_parity() {
    let mut lines = vec![format!(
        "{RESTS_SETUP}\nclear\nquietly set obs 60\nset seed 11\n{GLM_ROWS}\ngen e = rpoisson(exp(.4 + .3 * x) * rgamma(.8, 1.25))"
    )];
    for fit in "y x z, family(gamma) link(log)|y0 x z, family(gamma) link(log)\
        |yn x z, family(gamma) link(identity)|y x z, family(igaussian) link(log)\
        |c x z, family(nbinomial .7)|e x z, family(nbinomial ml)|d x z, family(binomial)\
        |d x z, family(binomial) link(cloglog)\
        |k x z, family(binomial 8) link(loglog)|k x z, family(binomial m) link(probit)\
        |y x z [aw=a], family(gamma) link(log)\
        |c x z [aw=a], family(poisson) irls|k i.g##c.x [iw=a], family(binomial m)|c x z [pw=a], family(poisson)\
        |c x z, family(poisson) offset(off)|y x z, family(gamma) link(log) vce(eim)\
        |y x z, family(gamma) link(log) scale(2)|y x z, family(gamma) link(log) noconstant\
        |y x z, family(gamma) irls vce(robust)|c x z, family(poisson) vce(cluster g)\
        |y x z, family(gamma) link(identity) from(1 0 0, copy) iterate(0)"
        .split('|')
    {
        lines.push(format!(
            "quietly glm {fit}\nrests likelihood score hat working"
        ));
    }
    // Spellings and options, then data that changed after the fit
    lines.push(
        r#"quietly glm y x z, family(gamma) link(log) offset(off)
rests l li sc scores
rests h w "hat nooffset" "likelihood nooffset"
rests "score nooffset" "likelihood nocooksd" "score nocooksd" "likelihood score"
rests "score mu" "likelihood standardized" "score modified" "likelihood adjusted"
quietly glm c x z, family(poisson) exposure(a)
rests "hat nooffset" "likelihood nooffset" "working nooffset" score
replace a = 0 in 3
rests likelihood score "hat nooffset" working
replace a = 1 in 3
quietly glm y x z, family(gamma) link(log) offset(off) irls
rests "score nooffset" "score nocooksd" "score adjusted" "hat nooffset"
gen byte dd = d
replace x = 40 in 1
replace dd = 1 in 1
quietly glm dd x z, family(binomial) link(probit)
rests working score hat likelihood
replace x = -1 in 1
quietly glm y x z [fw=f], family(gamma) link(log)
recast double f
replace f = 1.5 in 5
rests score likelihood hat working
replace f = -1 in 5
rests score likelihood hat working
global ROWS if _n > 5
rests score likelihood hat working
quietly glm k x z, family(binomial m)
replace m = -2 in 3
rests score likelihood hat working
global ROWS
rests score likelihood hat working
drop m
rests likelihood hat score "likelihood nooffset"
gen byte m = cond(_n == 5, ., 8)
replace k = . in 5
quietly glm k x z, family(binomial m)
rests score hat working "score nooffset"
quietly glm k x z [aw=a] if _n > 5, family(binomial m)
replace k = 9 in 4
rests score hat working likelihood
replace k = 1 in 4
replace k = 1 in 5
replace a = -1 in 5
rests score hat working likelihood
quietly glm y x z, family(gamma) offset(off)
drop off
rests score "hat nooffset" "working nooffset" xb
quietly glm c x z, family(poisson)
drop c
rests score hat mu stdp
replace a = 1 in 5
quietly glm y x z [aw=a], family(gamma)
replace a = 0
replace a = 1 in 1
replace a = -1 in 2
rests working mu score hat
replace a = .5 + z ^ 2
quietly glm y x z [aw=a], family(gamma)
replace a = 3 * a if _n < 20
replace x = 2 * x in 1/10
replace z = . in 5
replace y = . in 4
replace a = 0 in 7
replace a = . in 8
drop in 60
rests likelihood score hat working
quietly glm y x z [pw=a], family(gamma) irls
replace a = . in 9
rests likelihood score hat working
matrix RESTS = RESTS"#
            .to_string(),
    );
    run_m14("glm_likelihood_and_score_residuals", &lines, 1e-6);
}
