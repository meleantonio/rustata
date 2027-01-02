//! What `estimates table` prints: number formats, column widths, names, matched equations, and the
//! return code of an option or a format that Stata doesn't take.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// `line` shows what a command prints, or its return code.
const START: &str = r#"
clear all
set linesize 80
program line
    capture `0'
    if _rc {
        display "r(" _rc ")"
        exit
    }
    `0'
end
"#;

const MODELS: &str = r##"
quietly set obs 200
generate double x = mod(_n * 7, 41) / 10
generate double z = mod(_n * 5, 13) / 3
generate byte d = mod(_n * 11, 17) / 4 < x + .3 * z
generate byte g = mod(_n, 3)
generate byte h = mod(_n, 2) * (g != 2)
generate byte choice = mod(_n * 11, 3)
label variable x "My x"
label define g 0 "none" 1 "a little" 2 "a very long value label"
label values g g
quietly regress d x z
estimates store ols
quietly logit d x z
estimates store lgt
quietly probit d x z
estimates store prb
quietly regress d x i.g i.g#c.x
estimates store fac
quietly mlogit choice x z
estimates store ml
quietly ivregress 2sls d (x = z)
estimates store two
quietly ologit choice x z
estimates store ord
quietly regress d x i.g##i.h
estimates store emp
label variable d "D (a, b)"
quietly regress z x i.d i.choice
estimates store lab
generate double x2 = 2 * x
label variable x2 "Twice x (in USD, 2020)"
label variable choice "Chosen"
quietly regress z i.choice x2 x
estimates store rep
generate byte wave = mod(_n * 7, 3)
label define wave 1 "#1" 2 "Wave #2, much later"
label values wave wave
label variable z "A label that is much longer than thirty-two columns"
quietly regress d x ib1.wave##i.h
estimates store wav
quietly regress d x2 x z
estimates store mid
"##;

fn run(case: &DiffCase) {
    run_case_from_env(case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed for {}: {e:?}", case.case_id));
}

/// Compares what each of the `tables` prints.
fn check(case_id: &str, tables: &str) {
    let tables = tables.lines().map(str::trim);
    let commands: String = tables
        .map(
            |table| match table.starts_with("set ") || table.starts_with("estimates ") {
                true => format!("{table}\n"),
                false => format!("line estimates table {table}\n"),
            },
        )
        .collect();
    let script = format!("quietly {{\n{START}}}\n{MODELS}\n{commands}* @OBSERVE\n");
    run(&DiffCase::new(case_id, script).compare_stdout(true));
}

#[test]
fn estimates_table_formats() {
    check(
        "estimates_table_formats",
        "ols
        ols lgt
        ols lgt, se t p stats(N r2 ll aic)
        ols lgt, b(%9.3g)
        ols lgt, b(%10.4e) se
        ols lgt, b(%7.4f) se(%5.2f) stats(N r2) stfmt(%9.3f)
        ols two, b(%12.2fc) stats(N ll aic cmd)
        ols lgt, stfmt(%16.4f)
        ols, b(%-9.3f)
        ols lgt, stats(N) stfmt(%nonsense)
        ols lgt, b(%nonsense)
        ols lgt, nosuch
        ols lgt, star
        ols lgt, star(.1 .05 .01) b(%7.4f) stats(N r2)
        ols lgt prb, star(.01 .2 .8)
        ord lgt, eform se equations(1)",
    );
}

#[test]
fn estimates_table_layout() {
    check(
        "estimates_table_layout",
        "ols lgt, modelwidth(8) varwidth(20)
        ols lgt, title(My title) style(columns)
        ols lgt, style(noline)
        ols lgt, style(nosuch)
        ols lgt, coded
        ols lgt, coded star
        ols lgt, newpanel newpanel
        ols lgt, star(.1 .1 .05)
        ols lgt, star star(.1 .05 .01)
        ols lgt, star() se
        ols lgt, varlabel(1)
        ols lgt, varlabel
        rep, varlabel
        rep lab, varlabel se
        rep, noomitted
        fac, baselevels
        fac, allbaselevels star varlabel
        fac ml, se
        emp, noemptycells
        estimates restore wav
        wav
        wav, nofvlabel varwidth(9)
        wav mid, coded
        wav, coded style(columns)
        mid, varlabel noomitted
        estimates store a_long_model_name
        a_long_model_name wav, coded
        ols, star(.1,, .05 .01)
        ols, se(\"\") t(\"\") p(\"\") star(\"\")
        ols, star(\"\") se
        ols, b(\" %9.2f \")
        ols, keep(\" x z \")
        ols, keep(\"z\" x)
        ols, drop(\"x\")
        ols, drop(\"\")
        a_long_model_name wav, coded modelwidth(5)
        ols lgt prb, newpanel stats(N)
        set linesize 60
        ols lgt prb fac, b(%7.4f) star",
    );
}

/// `equations()` puts equations of several models into the same rows, on the screen and in
/// `r(coef)`.
#[test]
fn estimates_table_matches_equations() {
    let mut commands = String::new();
    for (number, table) in [
        "ols lgt, equations(1)",
        "ols lgt, equations(main=1:1) keep(main:x)",
        "ols ml, equations(1:2)",
        "ols ml, equations(a=1:2, b=.:3)",
        "lgt ml, equations(1:3) drop(_cons)",
        "lgt prb fac, equations(1) stats(N)",
        "lgt ml, equations(a=1:1, b=.:2,)",
    ]
    .iter()
    .enumerate()
    {
        commands += &format!("line estimates table {table}\nmatrix coef{number} = r(coef)\n");
    }
    let refused = [
        "1:4",
        "foo",
        "1:1:1",
        "2=1:1",
        "1.5",
        "a=1:., a=.:1",
        "d=.:1",
        "1:1,,2:2",
    ];
    for refused in refused {
        commands += &format!("line estimates table lgt ml, equations({refused})\n");
    }
    let script = format!("quietly {{\n{START}}}\n{MODELS}\n{commands}* @OBSERVE\n");
    run(&DiffCase::new("estimates_table_matches_equations", script)
        .compare_stdout(true)
        .require_matrices(
            (0..7)
                .map(|number| format!("coef{number}"))
                .collect::<Vec<_>>(),
        ));
}
