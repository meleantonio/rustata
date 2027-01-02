//! The same fits again and again in one session, with changes in between: the session puts the
//! results of a fit back that finds everything as it was, and must see each change.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

const DATA: &str = r#"
clear
set obs 3000
generate long firm = ceil(_n / 10)
generate int year = 2000 + mod(_n, 10)
generate byte g = 1 + mod(_n, 4)
generate double x1 = mod(_n * 7919, 1009) / 1009
generate double x2 = mod(_n * 104729, 997) / 997 + g / 5
generate double z = x1 + mod(_n * 1299709, 991) / 991
generate double y = x1 - x2 + mod(_n * 15485863, 983) / 983 + mod(firm, 5)
generate byte d = mod(_n * 32452843, 977) / 977 < (1 + x1) / 4
generate double keep = x1
label define g 1 "one" 2 "two" 3 "three" 4 "four"
label values g g
sort firm year
xtset firm year
"#;

/// Compares the matrices in which the case collects its results, and the data that it leaves.
fn check(case: DiffCase, results: &[&str]) {
    let case = case
        .compare_dataset(true)
        .require_matrices(results.to_vec());
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

#[test]
fn fits_that_run_again_see_each_change() {
    let script = format!(
        r#"{DATA}
program show
    quietly count if e(sample)
    matrix seen = nullmat(seen) \ (e(N), r(N), _b[x1], _se[x1], _b[_cons], "`e(clustvar)'" == "firm")
end
program block
    quietly regress y x1 x2 i.g, vce(cluster firm)
    show
    quietly testparm i.g
    matrix seen = seen \ (r(F), r(df), r(df_r), r(p), 0, 0)
    quietly areg y x1 x2 i.year, absorb(firm)
    show
    quietly xtreg y x1 x2, fe
    show
    quietly logit d x1 x2 i.g
    show
    matrix seen = seen \ (e(ll), e(chi2), e(df_m), 0, 0, 0)
    quietly margins, dydx(x1)
    matrix b = r(b)
    matrix v = r(V)
    matrix seen = seen \ (b[1, 1], v[1, 1], 0, 0, 0, 0)
    quietly ivregress 2sls y x2 (x1 = z), vce(robust)
    show
    quietly regress y x1 if e(sample) & x2 < 1
    show
end
block
block
replace x1 = 3 in 17
block
replace x1 = keep
block
replace x1 = .a in 40/44
replace firm = 1 in 2000
xtset, clear
xtset firm
block
replace x1 = keep
drop if year == 2004
block
sort z
block
fvset base 3 g
block
keep firm year y x1 z
keep in 1/20
* @OBSERVE
"#
    );
    check(
        DiffCase::new("fits_that_run_again_see_each_change", script),
        &["seen"],
    );
}

#[test]
fn a_program_that_runs_again_from_its_file() {
    let script = format!(
        r#"{DATA}
save again, replace
foreach shift in 1 1 2 1 {{
    clear
    use again
    generate double lx = ln(`shift' + z^2)
    generate byte late = year > 2005
    quietly regress y x1 lx late, vce(cluster firm)
    estimates store ols
    matrix seen = nullmat(seen) \ (_b[lx], _se[lx], e(r2))
    quietly xtreg y x1 lx late, fe
    estimates store within
    matrix seen = seen \ (_b[lx], _se[lx], e(sigma_u))
    quietly logit d x1 lx
    matrix seen = seen \ (_b[lx], _se[lx], e(ll))
    predict double p`shift'
    quietly summarize p`shift'
    matrix seen = seen \ (r(N), r(mean), r(sd))
    quietly estimates restore ols
    predict double r`shift', residuals
    quietly summarize r`shift' if e(sample)
    matrix seen = seen \ (r(N), r(min), r(max))
    quietly test x1 = lx
    matrix seen = seen \ (r(F), r(df_r), r(p))
}}
keep firm year lx late p1 r1
keep in 1/20
* @OBSERVE
"#
    );
    check(
        DiffCase::new("a_program_that_runs_again_from_its_file", script),
        &["seen"],
    );
}

#[test]
fn the_table_of_a_fit_that_runs_again() {
    // `margins` and fits name the first level in different ways, and Stata does not join their rows.
    let script = format!(
        r#"{DATA}
program add_table
    matrix table = r(table)'
    matrix `1' = nullmat(`1') \ table
end
regress y x1 x2 i.g
add_table fits
regress y x1 x2 i.g
add_table fits
regress
add_table fits
set level 90
regress y x1 x2 i.g
add_table fits
quietly margins g
add_table means
set level 95
regress y x1 x2 i.g
quietly margins g
add_table means
quietly margins g
add_table means
regress y x1 x2 i.g, vce(robust)
quietly margins g
add_table means
regress y x1 x2 i.g, vce(robust)
quietly margins g
add_table means
regress, level(80)
add_table fits
keep in 1/20
* @OBSERVE
"#
    );
    check(
        DiffCase::new("the_table_of_a_fit_that_runs_again", script),
        &["fits", "means"],
    );
}
