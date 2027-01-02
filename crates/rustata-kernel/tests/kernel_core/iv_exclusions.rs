use rustata_kernel::session::StataSession;

fn setup_session() -> StataSession {
    let mut session = StataSession::new(".");
    let res = session
        .run_script(
            r#"
clear all
set obs 20
gen double firm = mod(_n - 1, 4) + 1
gen double year = floor((_n - 1) / 4) + 1
gen double x1 = mod(3 * _n, 7)
gen double z1 = mod(5 * _n, 11)
gen double z2 = mod(7 * _n, 13)
gen double xe = 0.6 * z1 + 0.4 * z2 + 0.1 * _n
gen double y = 1 + 2 * xe - x1 + 0.2 * mod(_n, 5)
gen double w = 1 + mod(_n, 3)
gen float shifted = z1 + firm / 3
gen double tiny = 1e-15 * mod(11 * _n, 17)
xtset firm year
"#,
        )
        .expect("setup should succeed");
    assert_eq!(res.rc, 0);
    session
}

#[test]
fn iv_deferred_workstream2_estimators_and_vce_return_rc_199() {
    let cases = [
        "ivreg2 y x1 (xe = z1 z2), liml kclass(0.5)",
        "ivreg2 y x1 (xe = z1 z2), cue",
        "ivreg2 y x1 (xe = z1 z2), fuller(1) dkraay(2)",
        "ivreg2 y x1 (xe = z1 z2), kclass(0.5) dkraay(2)",
        "ivreg2 y x1 (xe = z1 z2), conley",
        "ivreg2 y x1 (xe = z1 z2) [iw=w]",
        "ivreghdfe y x1 (xe = z1 z2), absorb(firm) liml bw(auto)",
        "ivreghdfe y x1 (firm = z1 z2), absorb(firm) liml",
        "ivreghdfe y x1 z1 shifted (xe = z2), absorb(firm) liml",
        "ivreghdfe y x1 (xe = z1 shifted), absorb(firm) kclass(1)",
        "ivreghdfe y x1 tiny (xe = z1 z2), absorb(firm) liml",
        "ivreghdfe y x1 (xe = z1 z2 tiny), absorb(firm) fuller(1)",
        "ivreghdfe y x1 (xe = z1 z2 firm), absorb(firm) liml partial(x1)",
        "ivreghdfe y x1 (xe = z1 z2), absorb(firm) cue",
        "ivreghdfe y x1 (xe = z1 z2), absorb(firm) conley",
        "ivreghdfe y x1 (xe = z1 z2) [iw=w], absorb(firm)",
    ];

    for cmd in cases {
        let mut session = setup_session();
        let err = session
            .eval(cmd)
            .expect_err(&format!("expected _rc = 199 for `{cmd}`"));
        assert_eq!(
            err.rc(),
            199,
            "expected _rc = 199 (not implemented) for `{cmd}`, got: {err}"
        );
    }
}

/// The community command itself keeps few digits for such columns, so the same model in better
/// units is the reference.
#[test]
fn k_class_fits_do_not_depend_on_the_origin_of_a_column() {
    let mut session = setup_session();
    let script = r#"
gen double late = year + 2000
gen double far = z1 + 500000
foreach option in "liml" "liml robust" "fuller(1) coviv cluster(year)" "kclass(.5)" {
    quietly ivreg2 y x1 c.year##c.year (xe = z1 z2), `option'
    foreach name in b se F j {
        scalar `name' = cond("`name'" == "b", _b[xe], cond("`name'" == "se", _se[xe], e(`name')))
    }
    quietly ivreg2 y x1 c.late##c.late (xe = far z2), `option'
    assert reldif(_b[xe], b) < 1e-7 & reldif(_se[xe], se) < 1e-7
    assert reldif(e(F), F) < 1e-5 & (reldif(e(j), j) < 1e-7 | e(j) == .)
}
"#;
    let result = session.run_script(script).expect("the script should run");
    assert_eq!(result.rc, 0);
}
