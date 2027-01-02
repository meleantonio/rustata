//! What `matrix list` and `matlist` print: number formats, column widths, names, and the return
//! code of an option or a format that Stata doesn't take.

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

const DATA: &str = r#"
quietly set obs 200
generate double x = mod(_n * 7, 41) / 10
generate double z = mod(_n * 5, 13) / 3
generate byte d = mod(_n * 11, 17) / 4 < x + .3 * z
"#;

/// Compares what each of the `commands` prints after `setup`.
fn check(case_id: &str, setup: &str, commands: &str) {
    let commands: String = commands
        .lines()
        .map(str::trim)
        .filter(|command| !command.is_empty())
        .map(|command| {
            let quiet = ["matrix ", "set "]
                .iter()
                .any(|word| command.starts_with(word))
                && !command.starts_with("matrix list");
            let line = if quiet { "" } else { "line " };
            format!("{line}{command}\n")
        })
        .collect();
    let script = format!("quietly {{\n{START}}}\n{setup}\n{commands}* @OBSERVE\n");
    let case = DiffCase::new(case_id, script).compare_stdout(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|e| panic!("parity failed for {case_id}: {e:?}"));
}

const NUMBERS: &str =
    "matrix A = (.5975472521604044, 1.413996, 12345.678912345 \\ -.3962824641273668, 1/3, 2)";

#[test]
fn matrix_list_formats_and_options() {
    check(
        "matrix_list_formats_and_options",
        NUMBERS,
        "matrix list A
        matrix list A, format(%9.3f)
        matrix list A, format(%16.0g) title(My title)
        matrix list A, format(%2.1f) noheader
        matrix list A, format(%12.2fc) noblank
        matrix list A, format(%10.4e) nonames
        matrix list A, nosuch
        matrix list A, format(%nonsense)
        matrix list A, format(%9s)
        matrix list A, form(%9.3f)
        matrix list A, format(\"\") title(\"\")
        matrix list A, blank noblank
        matrix list nope
        matrix S = (1, .z \\ .z, 2)
        matrix list S
        matrix list S, nohalf
        matrix list S, nodotz
        matrix M = (0, -0, .a \\ .z, ., 1e-20 \\ 1e10, 123456789012, -1.23456789e-7)
        matrix list M
        matrix W = J(10, 10, 1/3)
        matrix list W
        matrix list W, nohalf format(%20.10f)
        matrix N = (1, 2 \\ 2 + 1e-8, 1)
        matrix list N
        matrix N = (1, 2 \\ 2 + 1e-7, 1)
        matrix list N",
    );
}

#[test]
fn matrix_list_names() {
    check(
        "matrix_list_names",
        "matrix I = (1, 20, 300, 4000 \\ -5, 60, 7, 8)",
        "matrix colnames I = 1b.group verylongname123 L.x 1.g#c.x
        matrix rownames I = one averyverylongrowname
        matrix list I
        matrix list I, format(%5.1f)
        matrix coleq I = a a averyverylongequation /
        matrix roweq I = first second
        matrix list I
        matrix rownames I = 1.g#2.h#c.x _cons
        matrix roweq I = first first
        matrix list I
        matrix S = J(8, 8, 1/3)
        matrix rownames S = a:1.g#2.h#c.x a:x a:y a:z a:v a:w b:x b:y
        matrix list S, format(%-12.4f)
        matrix V = (1 \\ 20 \\ 300)
        matrix rownames V = _cons var(_cons) 1b.group
        matrix list V
        matlist V, underscore",
    );
}

#[test]
fn matlist_formats_and_options() {
    check(
        "matlist_formats_and_options",
        NUMBERS,
        "matlist A
        matlist A, format(%9.3f)
        matlist A, format(%16.0g)
        matlist A, format(%4.2f) title(My title)
        matlist A, format(%nonsense)
        matlist A, nosuch
        matlist A, border(all) lines(cells)
        matlist A, border(top bottom) lines(none)
        matlist A, names(columns)
        matlist A, names(rows) twidth(20)
        matlist A, nonames border(rows)
        matlist A, rowtitle(Rows) left(4) tindent(2) title(Moved)
        matlist A, aligncolnames(left)
        matlist A, cspec(& %10s | %9.4f & %9.2f & %9.0g &) rspec(|-&|)
        matlist A, csp(& b r %10s | r %9.4f & w12 L %9.2f o2 & %9.0g w14 &) rsp(&-&&)
        matlist A, cspec(& %10s | é %9.4f & %9.2f & %9.0g &) rspec(|-&|)
        matlist A, format(\"\") lines(\"\") names(\"\") twidth(\"\") title(\"\")
        matlist A, format(%tdDD! CCYY)
        matlist A, names(\"\") nonames
        matlist A, format() twidth(\"\") lines() left() cspec(& %9s & %9.2f & %9.2f & %9.2f &) rspec(&&&&)
        matlist A, aligncolnames(\" l \") twidth(\" 20 \") names(\" \")
        matlist A, border(top top)
        matlist A, colorcoleq(green)
        matlist A, linesize(40)
        matlist A[1, 1..2]
        matlist nope
        matrix S = (1, .z \\ .z, 3.5)
        matlist S, noh
        matlist S, nohalf nodotz
        matrix W = J(9, 9, 1/3)
        matlist W
        matlist W, nohalf format(%6.3f)",
    );
}

#[test]
fn matlist_names() {
    check(
        "matlist_names",
        &format!("{DATA}\nmatrix B = J(4, 6, 1/3)"),
        "matrix rownames B = one:x one:y two:x averyverylongname
        matrix colnames B = one:x one:y two:x two:1b.group two:1.g#c.x three:_cons
        matlist B
        matlist B, lines(oneline)
        matlist B, showcoleq(combined) format(%6.2f)
        matlist B, roweqonly
        matlist B, roweqonly names(columns)
        matlist B, coleqonly showcoleq(rcombined)
        matrix P = J(2, 2, 1)
        matrix colnames P = a_b c_d
        matlist P, underscore
        quietly regress d x z
        matlist e(b)
        matlist r(table), format(%8.3f)
        matrix list e(V)",
    );
}
