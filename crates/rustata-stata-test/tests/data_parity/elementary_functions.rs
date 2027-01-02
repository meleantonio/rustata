//! `exp()`, `tan()`, `normal()`, `invnormal()` and the distributions made of them have the last
//! digits of Stata, in columns, single expressions and Mata.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

/// Numbers around the places where Stata goes from one formula to the next, with both signs, and
/// ordinary ones. `bits` shows all 64 bits of each number of a variable.
const DATA: &str = r#"
clear
local edges "0 1e-300 1e-17 1e-9 .0009999 .001 .0010001 .0099 .01 .0101 .1 .5 .6744897 .6744898 .9 .925 .9999999999 1 1.0000001 1.2815515 1.2815516 2 5.6568542 5.6568543 8.2 8.3 30 37.5 37.52 38 40 700 709 709.1 745 1e5 1e17 1e18 1.1e18 1e100"
quietly {
    set obs 90
    generate double x = real(word("`edges'", _n)) in 1/40
    replace x = -x[_n - 40] in 41/80
    replace x = (_n - 85.3) / 1.7 in 81/90
    generate double p = cond(x > 0 & x < 1, x, (_n - .5) / 90)
    generate double s = cond(mod(_n, 9) == 0, 1, .3 + mod(_n * 7, 11) / 4)
    generate double g = mod(_n * 5, 13) / 6 - 1
}
program bits
    args name
    forvalues from = 1(10)81 {
        local line
        forvalues i = `from'/`=`from' + 9' {
            local one : display %16H `name'[`i']
            local line `line' `one'
        }
        display "`line'"
    }
end
"#;

const OF_X: &str = "exp sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh normal \
                    lnnormal normalden lnnormalden ln log10 invlogit invcloglog logistic \
                    logistictail logisticden";
const OF_P: &str = "invnormal logit cloglog invlogistic invlogistictail";
/// In several short loops: Stata breaks the line of a longer one, and the harness takes its lines for
/// results.
const OF_MORE: [&str; 4] = [
    r#""normalden(x, g, s)" "lnnormalden(x, g, s)" "exponential(s, abs(x))" "exponentialtail(s, abs(x))" "exponentialden(s, abs(x))" "invexponential(s, p)""#,
    r#""invexponentialtail(s, p)" "logistic(g, s, x)" "logisticden(g, s, x)" "weibull(s, 2, g, x)" "weibulltail(s, 2, g, x)" "weibullden(s, 2, g, x)""#,
    r#""invweibull(s, 2, g, p)" "invweibulltail(s, 2, g, p)" "weibullph(s, .5, g, x)" "weibullphden(s, .5, g, x)" "invweibullph(s, .5, g, p)" "cauchyden(g, s, x)""#,
    r#""lncauchyden(g, s, x)" "invcauchy(g, s, p)" "laplace(g, s, x)" "laplaceden(g, s, x)" "lnlaplaceden(g, s, x)" "invlaplace(g, s, p)""#,
];

/// Loops that hand every call of [`OF_MORE`] to the program `name`.
fn more_calls(name: &str) -> String {
    let each = |calls| format!("foreach call in {calls} {{\n    {name} `call'\n}}\n");
    OF_MORE.map(each).concat()
}

/// Compares what the case shows with Stata.
fn check(case: DiffCase) {
    let case = case.compare_stdout(true).tolerances(0.0, 0.0);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{}: {err}", case.case_id));
}

#[test]
fn elementary_functions_of_columns_have_every_digit() {
    let more = more_calls("column");
    let script = format!(
        r#"{DATA}
program column
    display "`0'"
    capture drop y
    quietly generate double y = `0'
    bits y
end
foreach f in {OF_X} {{
    column `f'(x)
}}
foreach f in {OF_P} {{
    column `f'(p)
}}
{more}clear
* @OBSERVE
"#
    );
    check(DiffCase::new(
        "elementary_functions_of_columns_have_every_digit",
        script,
    ));
}

#[test]
fn elementary_functions_of_single_numbers_have_every_digit() {
    let script = format!(
        r#"{DATA}
forvalues i = 3(3)87 {{
    scalar one = x[`i']
    scalar part = p[`i']
    local line
    foreach call in exp(one) tan(one) asin(one) tanh(one) asinh(one) atanh(one) normal(one) lnnormal(one) lnnormalden(one) log10(one) invnormal(part) invlogistictail(part) {{
        local value : display %16H `call'
        local line `line' `value'
    }}
    display "`line'"
}}
clear
* @OBSERVE
"#
    );
    check(DiffCase::new(
        "elementary_functions_of_single_numbers_have_every_digit",
        script,
    ));
}

/// Whole columns in Mata, and loops over the cells, have the values of `generate`. Only
/// `invlogit()` and `invcloglog()` have other last digits there.
#[test]
fn elementary_functions_of_mata_have_every_digit() {
    let by_cell = "mata:
void by_cell(string scalar name)
{
    real colvector x, p
    real matrix r
    real scalar i
    x = st_data(., \"x\")
    p = st_data(., \"p\")
    r = J(rows(x), 9, .)
    for (i = 1; i <= rows(x); i++) {
        r[i, 1] = normal(x[i])
        r[i, 2] = lnnormal(x[i])
        r[i, 3] = invnormal(p[i])
        r[i, 4] = tan(x[i])
        r[i, 5] = exp(x[i])
        r[i, 6] = tanh(x[i])
        r[i, 7] = lnnormalden(x[i])
        r[i, 8] = log10(x[i])
        r[i, 9] = asinh(x[i])
    }
    st_store(., tokens(name), r)
}
x = st_data(., \"x\")
p = st_data(., \"p\")
s = st_data(., \"s\")
g = st_data(., \"g\")
end
";
    let more = more_calls("both");
    let script = format!(
        r#"{DATA}
quietly do by_cell.do
program both
    capture drop y m
    quietly generate double y = `0'
    quietly generate double m = .
    mata: st_store(., "m", `0')
    quietly count if y != m
    display "`0' " r(N)
    if inlist("`0'", "invlogit(x)", "invcloglog(x)") bits m
end
foreach f in {OF_X} {{
    both `f'(x)
}}
foreach f in {OF_P} {{
    both `f'(p)
}}
{more}forvalues j = 1/9 {{
    quietly generate double cell`j' = .
}}
mata: by_cell("cell1 cell2 cell3 cell4 cell5 cell6 cell7 cell8 cell9")
local j 0
foreach call in normal(x) lnnormal(x) invnormal(p) tan(x) exp(x) tanh(x) lnnormalden(x) log10(x) asinh(x) {{
    local ++j
    quietly count if cell`j' != `call'
    display "cells of `call' " r(N)
}}
clear
* @OBSERVE
"#
    );
    check(
        DiffCase::new("elementary_functions_of_mata_have_every_digit", script)
            .with_input_file("by_cell.do", by_cell.as_bytes().to_vec()),
    );
}
