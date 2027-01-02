//! Clean-room parity tests on made-up data: the k-class estimators of `ivreg2` and `ivreghdfe`.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Both engines must show the same numbers for `calls`, one call of `see` per line.
#[track_caller]
fn same_numbers(id: &str, calls: &str) {
    let script = format!("{DATA}\n{calls}\nfile close seen\n");
    let case = DiffCase::new(
        format!("k_class_{id}"),
        "quietly run calls.do\ntype seen.txt\n",
    )
    .with_input_file("calls.do", script.into_bytes())
    .require_addons(IV_PACKAGES)
    .compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{id}: Stata and Rustata must give the same: {err}"));
}

const IV_PACKAGES: [&str; 5] = ["ivreghdfe", "reghdfe", "ftools", "ivreg2", "ranktest"];

#[test]
fn k_class_variances() {
    let mut calls = String::new();
    for (estimator, model) in [
        ("liml", "y w (x = z1 z2 z3)"),
        ("fuller(4)", "y w (x x2 = z1 z2 z3 z4)"),
        ("kclass(.5)", "y w (x x2 = z1 z2 z3 z4)"),
        ("liml coviv", "y w (x x2 = z1 z2 z3 z4)"),
    ] {
        for variance in [
            "",
            "small",
            "robust",
            "cluster(g) small",
            "cluster(g h)",
            "cluster(g h) psda",
            "bw(3)",
            "robust bw(3) kernel(qs)",
        ] {
            calls += &format!("see ivreg2 {model}, {estimator} {variance}\n");
        }
    }
    same_numbers("variances", &calls);
}

#[test]
fn k_class_models() {
    same_numbers("models", MODELS);
}

#[test]
fn k_class_option_values() {
    same_numbers("option_values", OPTION_VALUES);
}

#[test]
fn k_class_with_absorbed_effects() {
    same_numbers("absorbed", ABSORBED);
}

/// Regressors next to the absorbed effects that almost equal an instrument, or that differ from one
/// by the effects only.
#[test]
fn k_class_regressors_close_to_an_instrument() {
    same_numbers("close_regressors", CLOSE);
}

/// Residuals, predictions and tests use the estimate, not the 2SLS fit before it.
#[test]
fn k_class_results_in_later_commands() {
    same_numbers("later_commands", LATER);
}

const DATA: &str = r#"
clear all
set obs 120
gen double z1 = mod(_n*7, 11)
gen double z2 = mod(_n*5, 13)
gen double z3 = mod(_n*3, 17)
gen double z4 = mod(_n*13, 19)
gen double w = mod(_n*11, 7)
gen int g = ceil(_n/8)
gen int h = 1 + mod(_n, 9)
gen int t = _n
gen double u = mod(_n*29, 31)/7
gen double x = z1 + z2/3 + u + mod(_n, 3)
gen double x2 = z3 - z2/5 + u/2 + mod(_n*7, 4)
gen double y = 1 + 2*x - x2 + w/2 + 3*u + mod(_n*5, 7) + mod(g*3, 4)
gen int fw = 1 + mod(_n, 3)
gen double aw = 1 + mod(_n, 5)/4
gen double exact = 2*x + w
gen double one = 1
tsset t
scalar n_calls = 0
file open seen using seen.txt, write text

program see
    capture `0'
    local rc = _rc
    scalar n_calls = n_calls + 1
    file write seen (n_calls) " rc " (`rc') _n
    if `rc' == 0 {
        tempname V
        matrix `V' = e(V)
        file write seen "`e(model)': `e(title)'" _n
        foreach k in kclass lambda fuller arubin arubinp arubin_lin j jp cstat estat {
            file write seen " " %9.6g (e(`k'))
        }
        file write seen _n
        foreach k in F rmse r2 ll rankS rankV sargan widstat {
            file write seen " " %9.6g (e(`k'))
        }
        file write seen _n
        foreach c in x x2 w {
            capture local found = _b[`c']
            if _rc == 0 file write seen " " %9.6g (_b[`c']) " " %9.6g (_se[`c'])
        }
        file write seen " " %9.6g (`V'[1,2]) _n
    }
end
"#;

const MODELS: &str = "
see ivreg2 y w (x = z1), liml
see ivreg2 y w (x = z1), fuller(1) robust
see ivreg2 y (x = z1 z2), liml noconstant
see ivreg2 y (x = z1 z2), fuller(2) noconstant robust small
see ivreg2 y w x, liml
see ivreg2 y w x, kclass(.5) cluster(g)
see ivreg2 y w (x = z1 z2 z3) [aw=aw], liml
see ivreg2 y w (x = z1 z2 z3) [aw=aw], fuller(1) robust
see ivreg2 y w (x x2 = z1 z2 z3 z4) [aw=aw], liml bw(3)
see ivreg2 y w (x x2 = z1 z2 z3 z4) [pw=aw], liml robust bw(3)
see ivreg2 y w (x = z1 z2 z3) [fw=fw], liml robust small
see ivreg2 y w (x = z1 z2 z3) [fw=fw], kclass(.9) coviv cluster(g)
see ivreg2 y i.h (x = z1 z2 z3), liml
see ivreg2 y L.w (x = L.z1 z2 z3) if t > 20, fuller(1) small
see ivreg2 y w (x = z1 z2 z3), liml partial(w)
see ivreg2 y w (x = z1 z2 z3), fuller(1) partial(w) cluster(g) small
see ivreg2 y w (x = z1 z2 z3), kclass(.5) partial(_cons) robust
see ivreg2 y w (x x2 = z1 z2 z3 z4), liml endog(x2)
see ivreg2 y w (x x2 = z1 z2 z3 z4), fuller(4) endog(x2) robust
see ivreg2 y w (x x2 = z1 z2 z3 z4), kclass(.5) endog(x2)
see ivreg2 y w (x = z1 z2 z3), liml orthog(z3)
see ivreg2 y w (x = z1 z2 z3), fuller(4) orthog(z2 z3) cluster(g)
see ivreg2 y w (x = z1 z2 z3), kclass(.5) orthog(z3) robust
see ivreg2 y w (x = z1 z2 z3), liml partial(w) endog(x)
see ivreg2 exact w (x = z1 z2 z3), liml
see ivreg2 one w (x = z1 z2 z3), liml robust
see ivreg2 y w (x = z1 z2 z3) if t <= 8, kclass(.5) cluster(g) small
see ivreg2 y w (x = z1 z2 z3) if t <= 8, liml cluster(g)
see ivreg2 y w (x = z1 z2 z3) if t <= 8, fuller(1) cluster(g) small
";

const OPTION_VALUES: &str = "
see ivreg2 y w (x = z1 z2 z3), fuller(115)
see ivreg2 y w (x = z1 z2 z3), fuller(115.5)
see ivreg2 y w (x = z1 z2 z3), fuller(-1)
see ivreg2 y w (x = z1 z2 z3), fuller(0)
see ivreg2 y w (x = z1 z2 z3), fuller(.)
see ivreg2 y w (x = z1 z2 z3), fuller(1/2)
see ivreg2 y w (x = z1 z2 z3), fulle(1)
see ivreg2 y w (x = z1 z2 z3), fuller
see ivreg2 y w (x = z1 z2 z3), fuller(1) fuller(1)
see ivreg2 y w (x = z1 z2 z3), fuller(1) gmm2s robust
see ivreg2 y w x, fuller(1) gmm2s
see ivreg2 y w (x = z1 z2 z3), fuller(1) kclass(1)
see ivreg2 y w (x = z1 z2 z3), liml fuller(1)
see ivreg2 y w (x = z1 z2 z3), liml fuller(-1)
see ivreg2 y w (x = z1 z2 z3), liml gmm2s
see ivreg2 y w (x = z1 z2 z3), liml(1)
see ivreg2 y w (x = z1 z2 z3), LIML
see ivreg2 y w (x = z1 z2 z3), lim
see ivreg2 y w (x = z1 z2 z3), k(1)
see ivreg2 y w (x = z1 z2 z3), kclass(0) robust
see ivreg2 y w (x = z1 z2 z3), kclass(-.5)
see ivreg2 y w (x = z1 z2 z3), kclass(.)
see ivreg2 y w (x = z1 z2 z3), kclass(2.5) robust
see ivreg2 y w (x = z1 z2 z3), coviv
see ivreg2 y w (x = z1 z2 z3), coviv gmm2s robust
";

const ABSORBED: &str = "
see ivreghdfe y w (x = z1 z2 z3), absorb(h) liml
see ivreghdfe y w (x = z1 z2 z3), absorb(g h) fuller(1) robust
see ivreghdfe y w (x = z1 z2 z3), absorb(h) kclass(.5) cluster(g)
see ivreghdfe y w (x = z1 z2 z3), absorb(g h) coviv liml cluster(g)
see ivreghdfe y w (x = z1 z2 z3), absorb(h) liml robust bw(3)
see ivreghdfe y w (x = z1 z2 z3), absorb(h) liml partial(w) cluster(g)
see ivreghdfe y w (x = z1 z2 z3), absorb(h) fuller(2) endog(x) robust
see ivreghdfe y w (x = z1 z2 z3), absorb(g h) liml orthog(z3) cluster(g)
see ivreghdfe y w (x x2 = z1 z2 z3 z4) [aw=aw], absorb(h) fuller(1) robust
see ivreghdfe y w (x x2 = z1 z2 z3 z4) [fw=fw], absorb(h) liml cluster(g)
see ivreghdfe y w (x = z1 z2 z3), noabsorb liml
gen double dup = 2*w
see ivreghdfe y w dup (x = z1 z2 z3), absorb(h) liml
";

const CLOSE: &str = "
foreach size in 1e-6 1e-8 {
    replace x2 = z4 + `size'*mod(_n*7, 4)
    foreach option in \"liml\" \"fuller(1) robust\" \"kclass(.5) cluster(g)\" {
        ivreghdfe y w (x x2 = z1 z2 z3 z4), absorb(h) `option'
        file write seen %9.6g (e(lambda)) %10.6g (e(j)) %10.6g (_b[x]) %10.6g (_se[x]) _n
    }
}
replace x2 = z4 + h
see ivreghdfe y w (x x2 = z1 z2 z3 z4), absorb(h) liml
";

const LATER: &str = "
see ivreg2 y w (x = z1 z2 z3), liml robust
predict double xb
predict double e, residuals
predict double se, stdp
test x = w
file write seen %9.6g (xb[7]) %10.6g (e[7]) %10.6g (se[7]) %10.6g (r(chi2)) _n
lincom x - 2*w
file write seen %9.6g (r(estimate)) %10.6g (r(se)) _n
see ivreghdfe y w (x = z1 z2 z3), absorb(h) fuller(1) resid(r)
file write seen %9.6g (r[7]) %10.6g (r[90]) _n
bootstrap b = _b[x], reps(3) seed(1): ivreg2 y w (x = z1 z2 z3), liml
file write seen %9.6g (_b[b]) _n
";
