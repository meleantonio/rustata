//! `xtnbreg, re` for overdispersed counts within panels that do not differ. Its likelihood has places far
//! from the maximum where the steps end, so where they begin decides what a user gets.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

#[test]
fn xtnbreg_starts_at_the_model_without_panels() {
    let mut lines = vec![String::from(
        "clear\nset obs 1350\ngenerate int id = ceil(_n / 9)",
    )];
    for (row, seed, slope, shape) in [
        (1, 904_340, ".5", ".7"),
        (2, 904_341, ".5", ".7"),
        (3, 17, ".4", "1"),
        (4, 18, ".2", "2"),
        (5, 20, ".5", ".5"),
    ] {
        lines.push(format!(
            "set seed {seed}
generate double x = 10 * runiform()
generate double mu = min(exp(2.5 + {slope} * x + rnormal() * .6), 3000)
generate long y = rpoisson(mu * rgamma({shape}, 1))
quietly xtnbreg y x, re i(id)
matrix V = vecdiag(e(V))
matrix FIT{row} = (_b[x], _b[_cons], _se[x], _se[_cons], e(ll), e(rank), e(converged))
drop x mu y"
        ));
    }
    let case = DiffCase::new(
        "xtnbreg_starts_at_the_model_without_panels",
        lines.join("\n"),
    )
    .require_matrices(["FIT1", "FIT2", "FIT3", "FIT4", "FIT5"])
    .tolerances(1e-6, 1e-6);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed: {e:?}"));
}
