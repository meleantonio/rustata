//! Pointers without a type between the parentheses, and a missing value for all variables, against
//! StataNow/SE 19.5.

use rustata_stata_test::{DiffCase, GoldenStore, run_case_from_env};

fn check(name: &'static str, script: &str) {
    let case = DiffCase::new(name, format!("{script}\n* @OBSERVE\n")).compare_dataset(true);
    run_case_from_env(&case, &GoldenStore::workspace_default())
        .unwrap_or_else(|err| panic!("{name}: {err}"));
}

/// What a declaration gives: whether it compiles, and the type and size of what it declares.
#[test]
fn pointers_without_a_type() {
    check(
        "pointers_without_a_type",
        r#"
clear all
set obs 12
generate str500 line = ""
local row 0
foreach t in "pointer()" "pointer( )" "pointer ()" "pointer(pointer())" "pointer(pointer() vector)" "pointer" "pointer()()" "pointer(())" {
    local ++row
    foreach org in "" "scalar" "vector" "real" {
        capture mata: mata drop f()
        local e ""
        capture mata: void f() { `t' `org' p ; st_local("e", eltype(p) + " " + orgtype(p) + " " + strofreal(rows(p)) + " " + strofreal(cols(p))) ; }
        if _rc == 0 capture mata: f()
        quietly replace line = line + "`t' `org': `=_rc' `e'; " in `row'
    }
}
foreach t in "pointer()" "pointer() scalar" "pointer() vector" "pointer() rowvector" {
    local ++row
    foreach value in "&1" "NULL" "(&1, &2)" "J(2, 2, NULL)" "5" {
        foreach place in argument function {
            if "`value'" == "5" & "`place'" == "argument" continue
            if "`value'" == "J(2, 2, NULL)" & "`place'" == "function" continue
            capture mata: mata drop g()
            local e ""
            if "`place'" == "argument" {
                capture mata: void g(`t' p) st_local("e", eltype(p) + " " + orgtype(p))
                if _rc == 0 capture mata: g(`value')
            }
            else {
                capture mata: `t' g() return(`value')
                if _rc == 0 capture mata: st_local("e", eltype(g()) + " " + orgtype(g()))
            }
            quietly replace line = line + "`t' `place' `value': `=_rc' `e'; " in `row'
        }
    }
}
"#,
    );
}

/// As a member of a structure and of a class, as an argument and as what a function gives.
#[test]
fn pointers_without_a_type_hold_values() {
    check(
        "pointers_without_a_type_hold_values",
        r#"
clear all
set obs 1
generate str200 result = ""
generate rc = .
mata:
struct node {
    pointer() scalar next
    pointer() kids
    real scalar v
}
class box {
    public:
    pointer() scalar held
    pointer() vector get()
    void set()
}
pointer() vector box::get() return((held, held))
void box::set(pointer() scalar p) held = p
struct node scalar chain(real scalar v, pointer() scalar next)
{
    struct node scalar n
    n.v = v
    n.next = next
    return(n)
}
real scalar twice(real scalar x) return(2 * x)
transmorphic apply(pointer() scalar f, x) return((*f)(x))
void go()
{
    struct node scalar a
    class box scalar c
    pointer() scalar p
    pointer(pointer()) scalar pp
    pointer() vector w
    string scalar e
    a = chain(3, &7)
    e = eltype(a.kids) + " " + orgtype(a.kids) + " " + strofreal(*a.next + a.v)
    p = &(9, 8)
    pp = &p
    w = (&1, &"x")
    c.set(&11)
    e = e + "|" + strofreal((**pp)[2]) + " " + orgtype(*p) + " " + eltype(*pp)
    e = e + "|" + orgtype(w) + " " + strofreal(*w[1]) + *w[2]
    e = e + "|" + strofreal(*((c.get())[2])) + "|" + strofreal(apply(&twice(), 4))
    st_sstore(1, "result", e)
}
void look(pointer() scalar p) st_sstore(1, "result", "wrong " + strofreal(*p))
end
mata: go()
capture mata: look(NULL)
replace rc = _rc
"#,
    );
}

/// `st_dropvar(.)` and `st_keepvar(.)`, and what else these functions take.
#[test]
fn a_missing_value_for_all_variables() {
    check(
        "a_missing_value_for_all_variables",
        r#"
clear all
tempname all
tempfile results
postfile `all' str100 line using "`results'"
foreach f in st_dropvar st_keepvar {
    foreach value in "." "((.))" ".a" ".z" "J(1, 1, .)" "(1, .)" "(., .)" "(., 1)" "9" "0" "1" "(1, 3)" "J(1, 0, .)" "@x@" "@.@" "@_all@" "@*@" "(@x@, @nosuch@)" "nothing" "rows" {
        clear
        if !inlist("`value'", "nothing", "rows") {
            quietly set obs 5
            generate x = _n
            generate str3 s = "a"
            generate y = 2 * _n
            sort x
            label data "some data"
            char _dta[note] kept
        }
        if "`value'" == "rows" {
            quietly set obs 4
            label data "some data"
            char _dta[note] kept
        }
        local v = subinstr("`value'", "@", char(34), .)
        if inlist("`value'", "nothing", "rows") local v .
        capture mata: `f'(`v')
        local rc = _rc
        local sorted : sortedby
        local label : data label
        local note : char _dta[note]
        local changed = c(changed)
        post `all' ("`f' `value': `rc' `c(k)' `c(N)' `changed' `sorted' `label' `note'")
    }
}
* New data can follow in the same function.
mata: void start_again() { st_dropvar(.) ; st_addobs(3) ; (void) st_addvar("double", "new") ; }
clear
quietly set obs 5
generate x = _n
mata: start_again()
post `all' ("start_again `c(k)' `c(N)' `c(changed)'")
postclose `all'
use "`results'", clear
"#,
    );
}
