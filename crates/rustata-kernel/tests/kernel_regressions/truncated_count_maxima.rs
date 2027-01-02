//! `tnbreg` of skewed counts, where the path of Stata 19.5 can run away to a dispersion without
//! limit, and of counts above high limits. The maximum is near the values of the data. The
//! likelihoods are those of Stata where it finds the maximum.

use rustata_kernel::session::StataSession;

fn run(script: &str) {
    let mut session = StataSession::new(std::env::temp_dir());
    session
        .run_script(script)
        .unwrap_or_else(|err| panic!("{err}"));
}

#[test]
fn the_maximum_is_found_when_the_dispersion_runs_away() {
    run(r#"
clear
quietly set obs 500
generate double x = 0
generate c = 0
foreach seed in 1 2 3 4 5 2024 {
    set seed `seed'
    quietly replace x = rnormal()
    quietly replace c = rpoisson(exp(-.5 + 1.5 * x) * rgamma(1, 1))
    quietly replace c = . if c == 0
    quietly tnbreg c x
    assert e(converged) == 1 & e(rank) == 3
    assert abs(_b[x] - 1.5) < 4 * _se[x]
    assert abs(_b[/lnalpha]) < 4 * _se[/lnalpha]
}
* Many ones: here Stata finds the maximum on a way past the same region.
clear
set seed 2024
quietly set obs 500
generate double x = rnormal()
generate c = 1
quietly replace c = 1 + rpoisson(exp(.5 + 1.5 * x) * rgamma(1, 1)) if x > 0
quietly tnbreg c x
assert reldif(e(ll), -740.5270502) < 1e-9
assert reldif(_b[x], 2.774834) < 1e-6 & reldif(_se[_cons], .296025) < 1e-5
"#);
}

#[test]
fn small_samples_above_low_limits() {
    run(r#"
foreach seed in 1001 1002 {
    clear
    set seed `seed'
    quietly set obs 250
    generate double x = rnormal()
    generate double z = rnormal()
    generate c = rpoisson(exp(.3 + .9 * x + .3 * z) * rgamma(.4, 2.5))
    quietly tnbreg c x z if c > 1, ll(1) dispersion(constant)
    assert reldif(e(ll), cond(`seed' == 1001, -182.000777, -200.012646)) < 1e-6
    assert _se[/lndelta] < .
    if `seed' == 1001 {
        assert reldif(e(ll_0), -192.117432) < 1e-6
        quietly tnbreg c x z if c > 3, ll(3) dispersion(constant)
        assert reldif(e(ll), -96.8969637) < 1e-7 & reldif(_b[x], 1.17076) < 1e-5
        quietly tnbreg c x z if c > 3, ll(3)
        assert reldif(e(ll), -98.1823013) < 1e-7
    }
    else {
        quietly tnbreg c x z if c > 1, ll(1)
        assert reldif(e(ll_0), -205.259763) < 1e-6 & e(ll) > -198.35775
    }
}
"#);
}

/// The likelihood rises without an end where one value of `x` has all the mean, and there it is
/// higher than at the maximum that Stata finds.
#[test]
fn a_maximum_is_found_below_an_endless_ridge() {
    run(r#"
clear
set seed 1
quietly set obs 250
generate double x = rnormal()
generate double z = rnormal()
generate double skip = rnormal()
generate c = rpoisson(exp(.7 + .5 * x))
quietly replace c = rpoisson(exp(3.95 + .1 * x))
quietly replace c = rpoisson(exp(.2 + 1.2 * x) * rgamma(.5, 2))
quietly tnbreg c x if c > 0, dispersion(constant)
assert reldif(e(ll), -278.36051871) < 1e-9 & reldif(e(ll_0), -289.08714315) < 1e-7
assert reldif(_b[x], 1.58696) < 1e-5 & reldif(_b[/lndelta], 2.33832) < 1e-5 & e(rank) == 3
* With small weights the likelihood is so flat far out that the tolerances are met there.
quietly set obs 2000
quietly replace c = 0 if missing(c)
quietly replace x = rnormal() if missing(x)
foreach w in 1/_N .0007 {
    foreach kind in pw iw {
        quietly tnbreg c x [`kind' = `w'] if c > 0, dispersion(constant)
        assert reldif(_b[x], 1.58696) < 1e-4 & e(rank) == 3
    }
}
* Here Stata reports r(430).
clear
set seed 135
quietly set obs 250
generate double x = rnormal()
generate double c = rpoisson(exp(.2 + 1.2 * x) * rgamma(.5, 2))
quietly tnbreg c x if c > 0, dispersion(constant)
assert reldif(e(ll), -283.723469) < 1e-8 & reldif(_b[x], 1.56127) < 1e-5
"#);
}

/// Calendar years, and counts of which few are above the limit.
#[test]
fn skewed_counts_above_high_limits() {
    run(r#"
program counts
    args seed obs first years mean
    clear
    set seed `seed'
    quietly set obs `obs'
    generate double x = rnormal()
    generate year = `first' + mod(_n * 7, `years')
    generate c = rpoisson(`mean')
    quietly keep if c > 250
end
counts 7001 400 1998 23 "exp(4.8 + .5 * x + .25 * (year - 2009)) * rgamma(.4, 2.5)"
quietly tnbreg c x year, ll(250) dispersion(constant)
assert reldif(e(ll), -742.0564929) < 1e-8
* The model without regressors has no maximum: its likelihood rises slowly to a limit.
assert e(ll_0) > -751.3622140 & e(ll_0) < -751.35
counts 9104 500 1995 26 "exp(5.2 + .5 * x + .3 * (year - 2008)) * rgamma(.4, 2.5)"
quietly tnbreg c x year, ll(250) dispersion(constant)
assert reldif(e(ll), -1287.0003955) < 1e-8 & reldif(e(ll_0), -1310.8804942) < 1e-8
counts 7001 200 1998 23 "exp(4 + .8 * x + .3 * (year - 2009)) * rgamma(.25, 4)"
quietly replace x = x + 500
quietly tnbreg c x, ll(250) dispersion(constant)
assert reldif(e(ll), -231.7233975) < 1e-8 & reldif(e(ll_0), -231.7789694) < 1e-8
* Here Stata reports r(430), but there is a maximum.
quietly tnbreg c x year, ll(250) dispersion(constant)
assert reldif(e(ll), -227.1556508) < 1e-8 & reldif(e(ll_0), -231.7789694) < 1e-8
"#);
}
