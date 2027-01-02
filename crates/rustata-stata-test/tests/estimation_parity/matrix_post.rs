//! `matrix post` and `matrix repost`, the old spellings of `ereturn post` and `ereturn repost`.

use rustata_stata_test::{DiffCase, GoldenStore, run_workflow_from_env};
use std::fmt::Write as _;

const DATA: &str = "\
set varabbrev off
set obs 50
generate double x = mod(_n * 7, 11)
generate double y = 1 + x + mod(_n * 5, 7)
generate byte half = _n < 20
foreach what in rc b se N df_r sample left_b left_V repost post {
    generate double r_`what' = .
}
";

/// Each line stands alone in a program.
const COMMANDS: &str = "\
matrix repost b = b
matrix repost b = b V = V
mat repost b=b V=V
matrix repost V = V
matrix repost
matrix repost b
matrix repost b V
matrix repost b = b, esample(half)
matrix repost b = b, rename
matrix repost b = b, nosuch
matrix repost b = nosuch
matrix post b V
matrix post b V, obs(7) dof(5) depname(z)
matrix post b V, esample(half)
matrix post b
matrix post nosuch V
matrix post b = b V = V
matrix post V b
matrix repost = b
matrix post=b
matrix define repost = b
";

#[test]
fn matrix_posts_results_as_ereturn_does() {
    let mut script = DATA.to_string();
    let mut row = 0;
    for command in COMMANDS.lines() {
        for (class, version) in [("eclass", "19"), ("eclass", "7"), ("rclass", "19")] {
            row += 1;
            let _ = write!(
                script,
                "capture program drop show\nprogram define show, {class}\nversion {version}\n\
                 {command}\nend\n\
                 quietly regress y x\ncapture matrix drop repost\ncapture matrix drop post\n\
                 matrix b = e(b) * 2\nmatrix V = e(V) * 3\ncapture show\n\
                 quietly replace r_rc = _rc in {row}\n\
                 capture quietly replace r_b = _b[x] in {row}\n\
                 capture quietly replace r_se = _se[x] in {row}\n\
                 quietly replace r_N = e(N) in {row}\n\
                 quietly replace r_df_r = e(df_r) in {row}\n\
                 quietly count if e(sample)\nquietly replace r_sample = r(N) in {row}\n"
            );
            for (name, column) in [
                ("b", "left_b"),
                ("V", "left_V"),
                ("repost", "repost"),
                ("post", "post"),
            ] {
                let _ = write!(
                    script,
                    "capture confirm matrix {name}\nquietly replace r_{column} = _rc in {row}\n"
                );
            }
        }
    }
    let script = script.replacen("set obs 50", &format!("set obs {row}"), 1);
    let case = DiffCase::workflow("matrix_post_and_repost", format!("{script}* @OBSERVE\n"))
        .compare_dataset(true)
        .tolerances(1e-9, 1e-9);
    run_workflow_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{err:?}"));
}
