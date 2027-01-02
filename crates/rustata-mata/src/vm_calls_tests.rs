//! Every program runs twice: with kits, and with `call_user` alone as the judge.

use crate::host::MataHost;
use crate::vm::tests::TestHost;
use crate::vm::{MataVm, RunOptions};

/// What a program leaves: for each part its return code and message, and all that it printed; the
/// traced functions; the live variables; how often Break was asked for.
#[derive(Debug, PartialEq)]
struct Left {
    ends: Vec<String>,
    output: String,
    trace: Vec<(String, String)>,
    live: usize,
    polls: usize,
    calls: u64,
}

struct Setup {
    interrupt_after: Option<usize>,
    threads: usize,
    traced: bool,
}

const PLAIN: Setup = Setup {
    interrupt_after: None,
    threads: 0,
    traced: false,
};

/// `text` without the digits of addresses, such as `0x9885fc5b`, which differ from run to run. Their
/// number decides how wide a column is, so several spaces or dashes are one here.
fn without_addresses(text: &str) -> String {
    let mut parts = text.split("0x");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        out.push_str("0x");
        out.push_str(part.trim_start_matches(|c: char| c.is_ascii_hexdigit()));
    }
    let mut last = None;
    out.retain(|c| last.replace(c) != Some(c) || !matches!(c, ' ' | '-'));
    out
}

/// Runs the parts one after another (an error ends its part only). Also returns how many calls
/// went the short way.
fn run_as(parts: &[&str], with_kits: bool, setup: &Setup) -> (Left, u64) {
    let mut vm = MataVm::new();
    vm.set_collect_counters(true);
    vm.call_kits.off = !with_kits;
    let mut host = TestHost {
        interrupt_after: setup.interrupt_after,
        threads: setup.threads,
        ..TestHost::default()
    };
    let options = RunOptions {
        source_sha256: setup.traced.then(|| "abc".into()),
        ..RunOptions::abort()
    };
    let out = "void show(string scalar name, transmorphic matrix x) {
        real scalar i
        printf(\"%s %s %g x %g\", name, eltype(x), rows(x), cols(x))
        for (i = 1; i <= length(x); i++) {
            if (eltype(x) == \"real\") printf(\" %g\", vec(x)[i])
            if (eltype(x) == \"string\") printf(\" <%s>\", vec(x)[i])
        }
        printf(\"\\n\")
    }";
    let mut ends = Vec::new();
    for part in std::iter::once(&out).chain(parts) {
        ends.push(match vm.run(&mut host, part, &options) {
            Ok(()) => "0".to_string(),
            Err(e) => format!("{} {e}", e.stata_rc()),
        });
        if setup.interrupt_after.is_some() && host.is_interrupted() {
            // the next part begins without the Break of this one
            host.interrupt_after = None;
        }
    }
    let left = Left {
        ends,
        output: without_addresses(&host.output),
        trace: host.trace,
        live: vm.slots.len(),
        polls: host.polls.get(),
        calls: vm.exec_counters().bytecode_calls,
    };
    (left, vm.call_kits.short_calls)
}

fn same_under(parts: &[&str], setup: &Setup) -> (Left, u64) {
    let (judge, none) = run_as(parts, false, setup);
    let (left, short) = run_as(parts, true, setup);
    assert_eq!(none, 0);
    assert_eq!(left, judge, "{parts:?}");
    (left, short)
}

/// The output of `parts`, and that it is the one of `call_user`. At least `least` of the calls are
/// short.
fn same(parts: &[&str], least: u64) -> Left {
    let (left, short) = same_under(parts, &PLAIN);
    assert!(
        short >= least,
        "{short} short calls of {}: {left:?}",
        left.calls
    );
    left
}

fn codes(left: &Left) -> Vec<i32> {
    let code = |end: &String| end.split(' ').next().unwrap().parse().unwrap();
    left.ends.iter().skip(1).map(code).collect()
}

#[test]
fn arguments_go_by_reference_and_later_ones_change_earlier_ones() {
    let left = same(
        &[
            "real scalar both(a, b) {\n a = a + 10\n b = b * 2\n return(a * 1000 + b)\n}",
            "struct S {\n real scalar k\n real matrix m\n}",
            "real scalar three(real scalar a, real matrix b, string scalar c) {
                a = a + 1
                b = b \\ b
                c = c + \"!\"
                return(rows(b))
            }",
            "void go() {
                real scalar a, b, i
                real matrix m
                string scalar s
                struct S scalar q
                for (i = 1; i <= 3; i++) {
                    a = i
                    show(\"r1\", both(a, a++))
                    show(\"a1\", a)
                    show(\"r2\", both(a, a = 5))
                    show(\"a2\", a)
                    show(\"r3\", both(a, a))
                    show(\"a3\", a)
                    show(\"r4\", both(a + 1, a))
                    show(\"r5\", both(++a, b = a + 1))
                    show(\"b5\", b)
                    q.k = i
                    show(\"r6\", both(q.k, q.k = 2))
                    show(\"k6\", q.k)
                    show(\"r7\", both(a, both(a, a = 3)))
                    show(\"a7\", a)
                    m = (1, 2)
                    s = \"t\"
                    show(\"r8\", three(a, m, s) + three(a, m, s))
                    show(\"m8\", m)
                    show(\"s8\", s)
                    show(\"r9\", both(a, (a > 2 ? a : b)))
                    show(\"a9\", a)
                }
            }",
            "go()",
        ],
        20,
    );
    assert_eq!(codes(&left), [0; 5]);
}

#[test]
fn arguments_that_are_left_out_begin_like_variables() {
    let left = same(
        &[
            "real scalar f(real scalar a, | real scalar b, string scalar c, real matrix d, transmorphic e) {
                show(\"n\", args())
                show(\"b\", b)
                show(\"c\", c)
                show(\"d\", d)
                show(\"e\", e)
                b = 7
                c = \"left\"
                d = (1, 2)
                e = \"x\"
                return(args())
            }",
            "class K {\n real scalar v\n void new()\n}",
            "void K::new() v = 3",
            "real scalar g(real scalar a, | class K scalar k) {\n k.v = k.v + a\n return(k.v)\n}",
            "void go() {
                real scalar i
                for (i = 1; i <= 2; i++) {
                    f(i)
                    f(i, 2)
                    f(i, 2, \"z\")
                    f(i, 2, \"z\", J(2, 2, 1))
                    f(i, 2, \"z\", J(2, 2, 1), &f())
                    show(\"g\", g(i))
                }
            }",
            "go()",
            "f()",
            "f(1, 2, \"a\", 4, 5, 6)",
            "void few() f()",
            "void many() f(1, 2, \"a\", 4, 5, 6)",
            "few()",
            "many()",
        ],
        8,
    );
    assert_eq!(
        codes(&left),
        [0, 0, 0, 0, 0, 0, 3001, 3001, 0, 0, 3001, 3001]
    );
}

#[test]
fn declared_types_of_arguments_and_results() {
    let mut parts = vec![
        "struct S {\n real scalar k\n}".to_string(),
        "class C {\n real scalar k\n}".to_string(),
        "class D extends C {\n}".to_string(),
        "void call(pointer(function) scalar f, transmorphic matrix x) {\n show(\"before\", x)\n (void) (*f)(x)\n show(\"after\", x)\n}".to_string(),
    ];
    let types = [
        "real scalar",
        "real vector",
        "real rowvector",
        "real colvector",
        "real matrix",
        "string scalar",
        "string matrix",
        "complex scalar",
        "numeric matrix",
        "pointer scalar",
        "pointer(real matrix) scalar",
        "transmorphic matrix",
        "transmorphic scalar",
        "transmorphic",
        "struct S scalar",
        "class C scalar",
        "struct S matrix",
    ];
    let values = [
        "1",
        "J(0, 0, .)",
        "(1, 2)",
        "(1 \\ 2)",
        "J(2, 2, 3)",
        "\"a\"",
        "(\"a\", \"b\")",
        "J(0, 1, \"\")",
        "1i",
        "NULL",
        "&call()",
        "&(3)",
        "S()",
        "C()",
        "D()",
        "S(2)",
    ];
    for (i, ty) in types.iter().enumerate() {
        parts.push(format!("void p{i}({ty} x) x = x"));
        parts.push(format!("{ty} r{i}(x) return(x)"));
        parts.push(format!("void q{i}(x) p{i}(x)"));
        parts.push(format!("void t{i}(x) (void) r{i}(x)"));
        for value in values {
            for name in ["p", "r", "q", "t"] {
                parts.push(format!("{name}{i}({value})"));
            }
            parts.push(format!("x = {value}\nq{i}(x)"));
            parts.push(format!("x = {value}\ncall(&p{i}(), x)"));
            parts.push(format!("x = {value}\ncall(&r{i}(), x)"));
        }
    }
    let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    let left = same(&parts, 500);
    let refused = codes(&left).iter().filter(|&&code| code != 0).count();
    assert!(refused > 500, "{refused} refused");
}

#[test]
fn errors_leave_the_variables_of_the_callers_as_they_are() {
    let left = same(
        &[
            "real scalar half(real scalar a, real matrix m) {
                a = a + 1
                m = m, a
                if (a > 2) _error(3498)
                m = m, 100
                return(a)
            }",
            "real scalar outer(real scalar a, real matrix m) {
                real scalar k
                k = 5
                half(a, m)
                half(k, m)
                return(1)
            }",
            "a = 0\nm = (1, 2)",
            "outer(a, m)",
            "show(\"a\", a)\nshow(\"m\", m)",
            "outer(a, m)",
            "show(\"a\", a)\nshow(\"m\", m)",
            "real scalar leave(real scalar a) {\n a = a + 1\n exit(9)\n}",
            "void leaves(real scalar a) {\n leave(a)\n a = 1000\n}",
            "leaves(a)",
            "show(\"a\", a)",
            "void gone(real scalar a) {\n a = 77\n nowhere(a)\n}",
            "void calls(real scalar a) gone(a)",
            "calls(a)",
            "show(\"a\", a)",
        ],
        3,
    );
    assert!(codes(&left).contains(&3498));
    assert!(codes(&left).contains(&3499));
}

#[test]
fn calls_can_be_as_deep_as_before() {
    let left = same(
        &[
            "real scalar down(real scalar n) {\n if (n <= 0) return(0)\n return(1 + down(n - 1))\n}",
            "class R {\n real scalar n\n real scalar down()\n real scalar all()\n}",
            "real scalar R::down(real scalar k) {\n n = n + 1\n return(k <= 0 ? 0 : 1 + this.down(k - 1))\n}",
            "real scalar R::all(real scalar k) {\n return(k <= 0 ? n : all(k - 1) + down(0))\n}",
            "real scalar again(real scalar n, pointer(function) scalar f) {\n if (n <= 0) return(0)\n return(1 + (*f)(n - 1, f))\n}",
            "void go(real scalar n) {\n class R scalar r\n r.n = 0\n show(\"down\", down(n))\n show(\"again\", again(n, &again()))\n show(\"R\", r.down(n))\n show(\"all\", r.all(n))\n show(\"n\", r.n)\n}",
            "go(3)",
            "go(150)",
            "down(190)",
            "down(195)",
            "down(196)",
            "down(197)",
            "down(198)",
            "down(199)",
            "down(200)",
            "down(201)",
            "down(202)",
            "down(100000)",
            "go(20)",
        ],
        1000,
    );
    assert!(codes(&left).contains(&3003), "{:?}", codes(&left));
}

#[test]
fn a_break_comes_at_the_same_place() {
    let parts = [
        "real scalar add(real scalar a, real scalar b) {\n a = a + b\n return(a)\n}",
        "class T {\n real scalar n\n void step()\n}",
        "void T::step(real scalar x) n = n + x",
        "real scalar rec(real scalar n, real scalar done) {\n done = done + 1\n if (n <= 0) return(0)\n return(rec(n - 1, done) + 1)\n}",
        "void work(real scalar a, real scalar k, real scalar done) {
            real scalar i
            class T scalar t
            t.n = 0
            for (i = 1; i <= 4; i++) {
                add(a, i)
                t.step(add(a, 1))
                k = t.n
                rec(3, done)
            }
        }",
        "a = 0\nk = 0\ndone = 0",
        "work(a, k, done)",
        "show(\"a\", a)\nshow(\"k\", k)\nshow(\"done\", done)",
    ];
    let mut stopped = 0;
    for after in 0..120 {
        let setup = Setup {
            interrupt_after: Some(after),
            ..PLAIN
        };
        let (left, _) = same_under(&parts, &setup);
        stopped += usize::from(codes(&left).contains(&1));
    }
    assert!(stopped > 30, "{stopped}");
}

#[test]
fn functions_that_change_while_they_run() {
    let left = same(
        &[
            "real scalar f(real scalar x) return(x + 1)",
            "real scalar g(real scalar x) {\n x = x + 1\n return(x)\n}",
            "void swapf(real scalar k) {
                if (k == 2) stata(\"mata: real scalar f(real scalar x) return(x + 100)\")
                if (k == 4) stata(`\"mata: string scalar f(| real scalar x, real scalar y) return(\"new\")\"')
            }",
            "real scalar same(x) return(x)",
            "void go() {
                real scalar i, a
                for (i = 1; i <= 5; i++) {
                    swapf(i)
                    show(\"f\", f(i))
                }
            }",
            "void inside() {
                real scalar i, a
                for (i = 1; i <= 3; i++) {
                    a = i
                    show(\"g\", g((i == 2 ? change(a) : a)))
                    show(\"a\", a)
                }
            }",
            "real scalar change(real scalar a) {\n stata(\"mata: real scalar g(real scalar x) return(x * 1000)\")\n return(a)\n}",
            "go()",
            "inside()",
            "real scalar own(real scalar n) {
                if (n == 2) stata(\"mata: mata drop own()\")
                return(n <= 0 ? 0 : 1 + own(n - 1))
            }",
            "own(1)",
            "own(5)",
            "own(5)",
            "real scalar own(real scalar n) {
                if (n == 2) stata(\"mata: real scalar own(real scalar n) return(50)\")
                return(n <= 0 ? 0 : 1 + own(n - 1))
            }",
            "show(\"own\", own(5))",
            "show(\"own\", own(5))",
            "show(\"type\", f(1))",
            "class M {\n real scalar n\n real scalar up()\n real scalar down()\n}",
            "real scalar M::up(real scalar x) {\n n = n + x\n return(n)\n}",
            "real scalar M::down(real scalar x) return(up(-x) + this.up(-x))",
            "real scalar other(real scalar k) {
                if (k == 2) stata(\"mata: real scalar M::up(real scalar x) return(x * 1000 + n)\")
                if (k == 4) stata(\"mata: class M {; real scalar z, n; real scalar up(); real scalar down(); }\")
                return(k)
            }",
            "void methods() {
                class M scalar m
                real scalar i
                m.n = 1
                for (i = 1; i <= 5; i++) {
                    show(\"up\", m.up(other(i)))
                    show(\"down\", m.down(other(i)))
                }
            }",
            "methods()",
            "methods()",
            "mata clear",
            "f(1)",
        ],
        10,
    );
    assert!(left.output.contains("<new>"));
}

#[test]
fn objects_go_when_they_went_before() {
    let left = same(
        &[
            "class O {\n real scalar id\n void new()\n void destroy()\n real scalar see()\n}",
            "void O::new() {\n external real scalar next\n next = next + 1\n id = next\n printf(\"+%g \", id)\n}",
            "void O::destroy() printf(\"-%g \", id)",
            "real scalar O::see(| real scalar x) {\n x = id\n return(id)\n}",
            "next = 0",
            "real scalar one(class O scalar a) return(a.see())",
            "real scalar two(class O scalar a, class O scalar b) {\n class O scalar c, d\n return(a.id + b.id + c.see() + d.see())\n}",
            "class O scalar made() {\n class O scalar o\n return(o)\n}",
            "void fails(class O scalar a) {\n class O scalar c\n a.id = c.nowhere\n}",
            "void go() {
                class O scalar x, y
                real scalar i, s
                for (i = 1; i <= 3; i++) {
                    s = one(x) + two(x, y) + two(y, x)
                    s = s + one(O()) + two(O(), x) + two(x, O())
                    s = s + made().see() + O().see(s)
                    x = y
                    y = made()
                    show(\"s\", s)
                }
            }",
            "go()",
            "go()",
            "fails(O())",
            "void fail() {\n class O scalar z\n fails(z)\n}",
            "fail()",
        ],
        10,
    );
    assert!(left.output.contains("-3"));
}

#[test]
fn variables_of_a_call_outlive_it_when_a_pointer_holds_them() {
    same(
        &[
            "pointer(real scalar) scalar keep(real scalar a) {\n real scalar b\n b = a * 10\n return(&b)\n}",
            "pointer(real scalar) scalar same(real scalar a) return(&a)",
            "pointer(real scalar) scalar bump(pointer(real scalar) scalar p) {\n *p = *p + 1\n return(p)\n}",
            "real scalar of(real scalar x) {\n x = x + .5\n return(x)\n}",
            "void go() {
                real scalar i, a
                pointer(real scalar) scalar p, q, r
                pointer(pointer(real scalar) scalar) scalar pp
                for (i = 1; i <= 4; i++) {
                    a = i
                    p = keep(a)
                    q = keep(a + 1)
                    r = same(a)
                    a = a + 100
                    show(\"p\", *p)
                    show(\"q\", *q)
                    show(\"r\", *r)
                    r = same(i + 0)
                    show(\"r\", *r)
                    *bump(p) = *bump(q) + 1
                    show(\"p\", of(*p) + of(*p))
                    show(\"p\", *p)
                    pp = &p
                    show(\"pp\", of(**pp) + of(*same(3)))
                    p = NULL
                }
            }",
            "go()",
            "go()",
        ],
        40,
    );
}

#[test]
fn methods_of_parents_children_and_of_two_files() {
    let classes = [
        "class P {\n real scalar n\n static real scalar all\n void new()\n real scalar add()\n virtual real scalar kind()\n real scalar both()\n real scalar named()\n}",
        "void P::new() n = 1",
        "real scalar P::add(real scalar x) {\n n = n + x\n all = all + 1\n return(both() + this.both())\n}",
        "real scalar P::kind() return(1)",
        "real scalar P::both(| real scalar x) return(kind() * 100 + n + args())",
        "real scalar P::named(real scalar n) return(n + this.n)",
        "class Q extends P {\n real scalar m\n virtual real scalar kind()\n real scalar up()\n}",
        "real scalar Q::kind() return(super.kind() + 1)",
        "real scalar Q::up(real scalar x) {\n m = super.both(x) + both() + super.named(3)\n n = m\n return(add(x))\n}",
        "struct H {\n class Q scalar q\n class P scalar p\n}",
        "void use(class P scalar p, real scalar x) show(\"use\", p.add(x) + p.kind())",
        "void go() {
            class P scalar p
            class Q scalar q, z
            struct H scalar h
            pointer(class P scalar) scalar pq
            real scalar i
            p.all = 0
            for (i = 1; i <= 3; i++) {
                show(\"p\", p.add(i) + p.named(i))
                show(\"q\", q.add(i) + q.up(i) + q.named(p.n))
                show(\"h\", h.q.add(i) + h.p.add(i) + h.q.up(1))
                pq = (i == 2 ? &p : &q)
                show(\"pq\", pq->add(i) + pq->both(1))
                use(p, i)
                use(q, p.n)
                use(h.q, 1)
                z = q
                show(\"z\", z.up(z.n = i) + z.both())
                show(\"all\", p.all)
            }
        }",
        "go()",
        "go()",
    ];
    same(&classes, 60);
    // The same class name in two files, called in turn.
    let mut left = Vec::new();
    for with_kits in [false, true] {
        let mut vm = MataVm::new();
        vm.call_kits.off = !with_kits;
        let mut host = TestHost::default();
        for (file, step) in [("a.ado", 1), ("b.ado", 10)] {
            let options = RunOptions {
                scope: Some(file.into()),
                ..RunOptions::abort()
            };
            for part in [
                "class N {\n real scalar v\n void up()\n real scalar twice()\n}".to_string(),
                format!("void N::up(real scalar x) v = v + x * {step}"),
                "real scalar N::twice() {\n up(1)\n this.up(2)\n return(v)\n}".to_string(),
                format!(
                    "real scalar in{step}(real scalar k) {{\n class N scalar o\n o.v = k\n o.up(1)\n o.up(o.twice())\n return(o.twice())\n}}"
                ),
            ] {
                vm.run(&mut host, &part, &options).unwrap();
            }
        }
        for turn in 0..6 {
            for (file, step) in [("a.ado", 1), ("b.ado", 10)] {
                let options = RunOptions {
                    scope: Some(file.into()),
                    ..RunOptions::abort()
                };
                let code = format!("printf(\"%g \", in{step}({turn}))");
                vm.run(&mut host, &code, &options).unwrap();
            }
        }
        left.push((host.output, vm.slots.len()));
    }
    assert_eq!(left[0], left[1]);
}

#[test]
fn the_first_calls_are_reported() {
    let parts = [
        "real scalar f(real scalar x) return(x + 1)",
        "class T {\n real scalar n\n void step()\n}",
        "void T::step(real scalar x) n = f(x)",
        "void go(real scalar n) {\n class T scalar t\n real scalar i\n for (i = 1; i <= n; i++) {\n t.step(i)\n f(i)\n }\n show(\"n\", t.n)\n}",
        "go(3)",
        "go(30)",
        "go(3)",
    ];
    let setup = Setup {
        traced: true,
        ..PLAIN
    };
    let (left, short) = same_under(&parts, &setup);
    assert!(short > 30, "{short}");
    assert!(left.trace.len() > 10, "{:?}", left.trace);
}

#[test]
fn loops_on_several_threads() {
    let parts = [
        "real scalar poly(real scalar x, real scalar k) {\n real scalar i, s\n s = 0\n for (i = 1; i <= k; i++) s = s * x + one(i)\n return(s)\n}",
        "real scalar one(real scalar a) {\n a = a + 0\n return(a / 7)\n}",
        "void go(real scalar n) {\n real scalar i\n real colvector y\n y = J(n, 1, .)\n for (i = 1; i <= n; i++) y[i] = poly(i / n, 20)\n show(\"y\", y)\n}",
        "go(3000)",
    ];
    for threads in [0, 4] {
        let (judge, _) = run_as(&parts, false, &Setup { threads, ..PLAIN });
        let (left, _) = run_as(&parts, true, &Setup { threads, ..PLAIN });
        assert_eq!((left.ends, left.output), (judge.ends, judge.output));
    }
}

#[test]
fn few_kits_wait() {
    let mut vm = MataVm::new();
    let mut host = TestHost::default();
    for part in [
        "real scalar down(real scalar n) return(n <= 0 ? 0 : 1 + down(n - 1))",
        "void go(real scalar n) {\n real scalar i\n for (i = 1; i <= n; i++) down(150)\n}",
        "go(20)",
    ] {
        vm.run(&mut host, part, &RunOptions::abort()).unwrap();
    }
    let waiting = vm.call_kits.waiting();
    assert!((1..=super::MAX_KITS + 1).contains(&waiting), "{waiting}");
    vm.run(&mut host, "real scalar f() return(1)", &RunOptions::abort())
        .unwrap();
    assert_eq!(vm.call_kits.waiting(), 0);
}

#[test]
fn new_structures_do_not_share_their_members() {
    let left = same(
        &[
            "struct In {\n real scalar a\n real matrix m\n}",
            "struct S {\n real scalar v\n real matrix m\n string scalar t\n struct In scalar in\n struct In vector more\n pointer(struct S scalar) scalar next\n}",
            "class C {\n real scalar n\n void new()\n}",
            "void C::new() n = 7",
            "struct H {\n class C scalar c\n real scalar x\n}",
            "real scalar sum(pointer(struct S scalar) scalar p) return(p->v + sum(p->m) + p->in.a)",
            "void fill(pointer(struct S scalar) scalar p, real scalar i) {
                p->v = i
                p->m = J(1, 2, i)
                p->m[1, 2] = i * 10
                p->t = p->t + strofreal(i)
                p->in.a = i + .5
                p->in.m = (i, i)
                p->more = In(2)
                p->more[2].a = i
            }",
            "void look(struct S scalar s) {
                show(\"v\", s.v)
                show(\"m\", s.m)
                show(\"t\", s.t)
                show(\"in\", s.in.a)
                show(\"inm\", s.in.m)
                show(\"more\", length(s.more))
                show(\"next\", s.next == NULL)
            }",
            "void go() {
                pointer(struct S scalar) scalar p, first
                struct S scalar s
                struct H scalar h
                real scalar i
                first = NULL
                for (i = 1; i <= 4; i++) {
                    p = &(S())
                    look(*p)
                    fill(p, i)
                    look(*p)
                    p->next = first
                    first = p
                    s = S()
                    look(s)
                    s.v = i
                    s.in.a = i
                    h = H()
                    show(\"c\", h.c.n)
                    h.c.n = h.c.n + i
                    h.x = 3
                }
                for (p = first; p != NULL; p = p->next) look(*p)
                look(S())
            }",
            "go()",
            "struct S {\n real scalar v\n}",
            "void again() {\n struct S scalar s\n s = S()\n show(\"v\", s.v)\n}",
            "again()",
            "go()",
        ],
        10,
    );
    assert_eq!(codes(&left)[..10], [0; 10]);
}

#[test]
fn a_class_of_one_file_hides_a_structure_there_only() {
    let mut left = Vec::new();
    for with_kits in [false, true] {
        let mut vm = MataVm::new();
        vm.call_kits.off = !with_kits;
        let mut host = TestHost::default();
        let options = |scope: Option<&str>| RunOptions {
            scope: scope.map(Into::into),
            ..RunOptions::abort()
        };
        let mut codes = Vec::new();
        for (file, part) in [
            (None, "struct Thing {\n real scalar v\n}"),
            (
                None,
                "void make() {\n transmorphic t\n real scalar i\n for (i = 1; i <= 2; i++) {\n t = Thing()\n printf(\"%s \", eltype(t))\n }\n}",
            ),
            (None, "make()"),
            (Some("a.ado"), "void inside() make()"),
            (Some("a.ado"), "inside()"),
            (Some("a.ado"), "class Thing {\n real scalar w\n}"),
            (Some("a.ado"), "void inside() {\n make()\n Thing()\n}"),
            (Some("a.ado"), "inside()"),
            (None, "make()"),
            (Some("a.ado"), "inside()"),
        ] {
            codes.push(match vm.run(&mut host, part, &options(file)) {
                Ok(()) => 0,
                Err(e) => e.stata_rc(),
            });
        }
        left.push((codes, without_addresses(&host.output), vm.slots.len()));
    }
    assert_eq!(left[0], left[1]);
    assert!(left[0].1.contains("struct"), "{left:?}");
}

#[test]
fn an_object_that_only_the_call_still_needs() {
    let left = same(
        &[
            "class C {\n real scalar n\n real scalar add()\n real scalar twice()\n}",
            "real scalar C::add(real scalar x) {\n n = n + x\n return(n)\n}",
            "real scalar C::twice(real scalar x) return(add(x) + this.add(x))",
            "struct H {\n class C scalar c\n}",
            "real scalar lose(pointer(class C scalar) scalar p) {
                real scalar i
                struct H scalar h
                pointer(class C scalar) scalar q
                p = NULL
                for (i = 1; i <= 300; i++) {
                    q = &(h.c)
                    h = H()
                    q->n = i
                }
                return(q->n)
            }",
            "void go() {
                struct H scalar h
                pointer(class C scalar) scalar p
                real scalar k
                for (k = 1; k <= 4; k++) {
                    p = &(h.c)
                    p->n = k
                    show(\"n\", p->add(1))
                    h = H()
                    show(\"n\", p->add(1))
                    show(\"n\", p->twice(k))
                    show(\"lost\", p->add(lose(p)))
                    p = &(h.c)
                    p->n = k
                    h = H()
                    show(\"lost\", p->twice(lose(p)))
                }
            }",
            "go()",
            "go()",
        ],
        20,
    );
    assert_eq!(codes(&left), [0; 8]);
}

const MEMBERS: [&str; 5] = [
    "struct In {\n real scalar k\n}",
    "struct S {\n real scalar k\n real scalar j\n string scalar t\n real matrix m\n complex scalar z\n struct In scalar in\n struct In vector more\n}",
    "real scalar one(real scalar a) return(a + 1)",
    "real scalar two(a, b) return(a * 100 + b)",
    "void inc(a) a = a + 1",
];

#[test]
fn members_go_as_numbers_where_nothing_can_tell() {
    let parts = [
        "real scalar root(real scalar a) return(sqrt(abs(a)) + max((a, 2)))",
        "real scalar nested(real scalar a) {\n real scalar i, s\n s = 0\n for (i = 1; i <= 3; i++) s = s + one(a) + two(a, i) + root(a)\n return(s)\n}",
        "real scalar fact(real scalar n) return(n <= 1 ? 1 : n * fact(n - 1))",
        "real scalar about(a) return(isfleeting(a) * 1000 + rows(a) * 100 + cols(a) * 10 + (eltype(a) == \"real\") + args())",
        "real scalar most(real scalar a, | real scalar b, real scalar c) return(args() * 100 + (b < . ? b : 7) + a)",
        "real scalar part(struct S scalar s, real scalar a) return(s.k * 10 + a + s.in.k)",
        "class C {\n real scalar n\n real scalar m()\n real scalar own()\n}",
        "real scalar C::m(real scalar x) return(one(n) + one(this.n) + two(n, x))",
        "real scalar C::own() {\n n = n + 1\n return(nested(n) + m(n))\n}",
        "void go() {
            struct S scalar s
            pointer(struct S scalar) scalar p
            pointer(real scalar) scalar x
            class C scalar c
            real scalar i, t
            struct S vector v
            pointer(struct S scalar) vector w
            real rowvector r
            v = S(5)
            w = J(1, 5, NULL)
            r = 5, 4, 3, 2, 1
            p = &s
            s.more = In(2)
            c.n = 3
            for (i = 1; i <= 5; i++) {
                s.k = (i == 3 ? .b : i)
                s.j = -i / 3
                s.in.k = i * 2
                s.more[2].k = i
                t = i
                x = &t
                show(\"1\", one(s.k) + one(s.j) + one(s.in.k) + one(p->k) + one(p->in.k) + one(*x))
                show(\"2\", two(s.k, s.j) + two(s.j + 1, s.in.k) + two(t, s.k) + two(-s.k, 3))
                show(\"3\", root(s.j) + nested(s.j) + nested(p->in.k))
                show(\"4\", fact(s.in.k))
                show(\"5\", about(s.k) + about(p->j))
                show(\"6\", most(s.k) + most(s.k, s.j) + most(s.j, s.k, s.in.k))
                show(\"7\", part(s, s.k) + part(*p, p->in.k))
                show(\"8\", c.own() + c.m(s.k) + one(c.n))
                show(\"9\", one(s.more[2].k) + two(s.more[t > 3 ? 1 : 2].k, s.k))
                v[i].k = i * 7
                w[i] = &(v[i])
                show(\"10\", one(v[i].k) + one(v[1, i].k) + two(v[i].k, v[1].k) + one(w[i]->k) + one((*w[i]).k))
                show(\"11\", two(s.k, r[i]) + two(r[1, i] - 1, v[r[i]].k) + part(v[i], v[i].k))
            }
        }",
        "go()",
        "go()",
    ];
    let left = same(&[&MEMBERS[..], &parts].concat(), 300);
    assert_eq!(codes(&left), [0; 17]);
}

#[test]
fn members_go_by_reference_where_something_can_tell() {
    let parts = [
        "real scalar through(real scalar a) {\n pointer(real scalar) scalar p\n p = &a\n *p = *p + 5\n return(a)\n}",
        "real scalar passes(real scalar a) {\n inc(a)\n return(a)\n}",
        "real scalar deeper(real scalar a) return(passes(a) + a)",
        "real scalar other(struct S scalar s, real scalar a) {\n s.k = s.k + 50\n return(a)\n}",
        "real scalar anew(struct S scalar s, real scalar a) {\n s = S()\n return(a)\n}",
        "real scalar outside(real scalar a) {\n external struct S scalar G\n G.k = 77\n return(a)\n}",
        "real scalar pointed(real scalar a, pointer(struct S scalar) scalar p) {\n p->k = p->k + 9\n return(a)\n}",
        "real scalar called(real scalar a, pointer(function) scalar f) {\n (*f)(a)\n return(a)\n}",
        "real scalar swaps(real scalar a, real scalar b) {\n swap(a, b)\n return(a * 10 + b)\n}",
        "real scalar grows(a) {\n a = a, a\n return(cols(a))\n}",
        "pointer(real scalar) scalar where(real scalar a) return(&a)",
        "void go() {
            external struct S scalar G
            struct S scalar s
            pointer(real scalar) scalar x
            pointer(function) scalar f
            struct S vector v
            real scalar i, n
            v = S(3)
            G = S()
            for (i = 1; i <= 4; i++) {
                s.k = i
                s.j = i + .5
                G.k = i
                inc(s.k)
                show(\"inc\", s.k)
                show(\"1\", two(s.k, s.k = 2))
                show(\"2\", two(s.k, s.k++))
                show(\"3\", two(s.k, --s.k))
                show(\"4\", two(s.k, passes(s.k)))
                show(\"5\", two(passes(s.k), s.k))
                show(\"6\", two(s.k, two(s.k, s.k = 4)))
                show(\"7\", two(s.k, (i > 2 ? s.j : s.k = 8)))
                show(\"8\", one((s.k = 3)) + one(s.k))
                show(\"9\", through(s.k) + deeper(s.k))
                show(\"10\", other(s, s.k))
                show(\"11\", outside(G.k))
                show(\"12\", pointed(s.k, &s))
                show(\"13\", called(s.k, &inc()) + called(s.k, &one()))
                show(\"14\", swaps(s.k, s.j))
                f = &two()
                show(\"17\", two(s.k, s.j) + (*f)(s.k, s.k = 2))
                show(\"18\", two(s.k, s.j) + (*f)(s.k, s.k++))
                v[2].k = i
                show(\"19\", two(v[2].k, v[2].k = 6) + two(v[2].k, v[2].k++))
                show(\"20\", two(v[n = 2].k, v[n].k) + two(v[n].k, n++) + two(v[--n].k, v[2].k))
                show(\"21\", passes(v[2].k) + other(v[2], v[2].k) + two(v[2].k, (v = S(2))[1].k))
                inc(v[1].k)
                show(\"v\", v[1].k)
                x = where(s.k)
                *x = *x + 1
                show(\"k\", s.k)
                show(\"j\", s.j)
                show(\"15\", anew(s, s.k))
                show(\"16\", grows(s.in.k))
                show(\"in\", s.in.k)
                s = S()
            }
        }",
        "go()",
        "go()",
    ];
    let left = same(&[&MEMBERS[..], &parts].concat(), 20);
    assert_eq!(codes(&left)[..16], [0; 16]);
}

#[test]
fn members_of_other_types_and_members_that_do_not_fit() {
    let parts = [
        "struct S scalar made() {\n struct S scalar s\n s.k = 4\n s.t = \"text\"\n s.m = (1, 2 \\ 3, 4)\n s.z = 2i\n return(s)\n}",
        "string scalar text(string scalar a) return(a + \"!\")",
        "real scalar summed(real rowvector a) return(sum(a))",
        "real scalar matrix2(real matrix a) return(sum(a) + rows(a))",
        "real scalar any(a) return(rows(a) * cols(a))",
        "complex scalar complex2(complex scalar a) return(a * 2)",
        "void fine() {\n struct S scalar s\n real scalar i\n s = made()\n for (i = 1; i <= 3; i++) {\n show(\"t\", text(s.t))\n show(\"v\", summed(s.k) + matrix2(s.m) + matrix2(s.k) + any(s.m) + any(s.t) + any(s.k))\n show(\"c\", Re(complex2(s.z)) + Re(complex2(s.k)))\n }\n}",
        "fine()",
        "void t1() {\n struct S scalar s\n s = made()\n one(s.k)\n one(s.t)\n}",
        "void t2() {\n struct S scalar s\n s = made()\n one(s.k)\n one(s.m)\n}",
        "void t3() {\n struct S scalar s\n s = made()\n text(s.t)\n text(s.k)\n}",
        "void t4() {\n struct S scalar s\n s = made()\n one(s.k)\n one(s.nowhere)\n}",
        "void t5() {\n struct S scalar s\n s = made()\n one(s.k)\n one(s.k, s.k)\n}",
        "void t6() {\n struct S scalar s\n s = made()\n two(s.k, s.t)\n}",
        "void t7() {\n pointer(struct S scalar) scalar p\n p = &(made())\n one(p->k)\n p = NULL\n one(p->k)\n}",
        "void t8() {\n struct S scalar s\n s = made()\n summed(s.k)\n summed(s.in)\n}",
        "t1()",
        "t2()",
        "t3()",
        "t4()",
        "t5()",
        "t6()",
        "t7()",
        "t8()",
        "t1()",
        "t2()",
        "t3()",
        "t4()",
        "t5()",
        "t6()",
        "t7()",
        "t8()",
    ];
    let left = same(&[&MEMBERS[..], &parts].concat(), 10);
    assert!(codes(&left)[21..].iter().all(|&code| code != 0), "{left:?}");
}

#[test]
fn a_function_that_only_reads_changes_while_members_are_passed() {
    let parts = [
        "void swap1(real scalar i) {
            if (i == 3) stata(\"mata: real scalar one(real scalar a) return(a = a + 10)\")
            if (i == 5) stata(\"mata: real scalar one(real scalar a) return(a - 1)\")
            if (i == 7) stata(\"mata: void helper(real scalar a) a = a + 100\")
            if (i == 9) stata(\"mata: real scalar helper(real scalar a) return(a + 1)\")
        }",
        "real scalar helper(real scalar a) return(a / 2)",
        "real scalar uses(real scalar a) {\n helper(a)\n return(a + (a > 1000 ? late(a) : 0))\n}",
        "real scalar late(real scalar a) {\n a = 0\n return(5)\n}",
        "real scalar around(real scalar a) {\n helper(a)\n return(a)\n}",
        "void go() {
            struct S scalar s
            real scalar i
            s.k = 1
            for (i = 1; i <= 12; i++) {
                swap1(i)
                show(\"one\", one(s.k))
                show(\"uses\", uses(s.k))
                show(\"around\", around(s.k))
                show(\"k\", s.k)
                if (i == 11) s.k = 2000
            }
        }",
        "go()",
        "go()",
    ];
    let left = same(&[&MEMBERS[..], &parts].concat(), 10);
    assert_eq!(codes(&left)[..12], [0; 12]);
}

/// `call_user` and a kit ask the same list of known method calls, so the values are given here.
#[test]
fn one_call_meets_objects_of_several_classes() {
    let left = same(
        &[
            "class P {\n virtual real scalar kind()\n real scalar twice()\n}",
            "real scalar P::kind() return(1)",
            "real scalar P::twice() return(kind() + this.kind())",
            "class Q extends P {\n virtual real scalar kind()\n}",
            "real scalar Q::kind() return(10)",
            "real scalar of(class P scalar o) return(o.kind() * 100 + o.twice())",
            "void go() {
                class P scalar p
                class Q scalar q
                real scalar i
                for (i = 1; i <= 3; i++) printf(\"%g %g \", of(p), of(q))
            }",
            "go()",
        ],
        5,
    );
    assert_eq!(left.output, "102 1020 102 1020 102 1020 ");
}

/// Both ways run `bc_run`, so the order is given here.
#[test]
fn objects_go_in_the_order_in_which_they_came() {
    let left = same(
        &[
            "class O {\n real scalar id\n void new()\n void destroy()\n}",
            "void O::new() {\n external real scalar next\n next = next + 1\n id = next\n}",
            "void O::destroy() printf(\"-%g \", id)",
            "void two(class O scalar a, class O scalar b) {\n class O scalar c, d\n}",
            "void one(real scalar a) {\n class O scalar c, d\n a = c.id + d.id\n}",
            "next = 0",
            "void go() {
                two(O(), O())
                printf(\"| \")
                one(1)
                printf(\"| \")
                one(2)
            }",
            "go()",
        ],
        1,
    );
    assert_eq!(left.output, "-1 -2 -3 -4 | -5 -6 | -7 -8 ");
}

#[test]
fn declared_variables_begin_anew_in_each_call() {
    let left = same(
        &[
            "void f(real scalar x) {
                real scalar a
                real matrix m
                string scalar s
                real scalar b
                printf(\"%g %g %g <%s> \", a, b, rows(m), s)
                a = x
                b = x
                m = J(2, 2, x)
                s = \"old\"
            }",
            "void go() {\n real scalar i\n for (i = 1; i <= 3; i++) f(i)\n}",
            "go()",
        ],
        2,
    );
    assert_eq!(left.output, ". . 0 <> ".repeat(3));
}

#[test]
fn an_argument_that_only_the_general_way_takes_comes_last() {
    let left = same(
        &[
            "real scalar row(a, b, c, d) {\n real scalar r\n r = a * 1000 + b * 100 + c * 10 + d\n b = b + 1\n d = d + 1\n return(r)\n}",
            "struct S {\n real scalar k\n}",
            "class O {\n real scalar n\n real scalar counted()\n}",
            "real scalar O::counted(a, b, c, d) {\n n = n + 1\n return(row(a, b, c, d) + n * 10000)\n}",
            "void go() {
                real scalar a, i
                real matrix m
                struct S scalar s
                class O scalar o
                pointer(real scalar) scalar p
                pointer(struct S scalar) scalar q
                o.n = 0
                m = (4, 5)
                s.k = 6
                p = &a
                q = &s
                for (i = 1; i <= 2; i++) {
                    a = 3
                    printf(\"%g \", row(1, a, 2, *p))
                    printf(\"%g \", row(1, a, 2, m[2]))
                    printf(\"%g \", row(1, a, 2, s.k))
                    printf(\"%g \", row(1, a, 2, q->k))
                    printf(\"%g \", row(1, a, 2, (*p)[1]))
                    printf(\"%g \", o.counted(1, a, 2, *p))
                    printf(\"%g \", o.counted(1, a, 2, q->k))
                    printf(\"%g %g %g \", a, m[2], s.k)
                }
            }",
            "go()",
        ],
        4,
    );
    assert_eq!(codes(&left), [0; 6]);
}

#[test]
fn a_method_that_another_class_takes_over_meanwhile() {
    let mut left = Vec::new();
    for with_kits in [false, true] {
        let mut vm = MataVm::new();
        vm.call_kits.off = !with_kits;
        let mut host = TestHost::default();
        for (file, part) in [
            (
                None,
                "class Box {\n real scalar more\n real scalar v\n real scalar val()\n real scalar both()\n}",
            ),
            (None, "real scalar Box::val() return(1 + v)"),
            (
                None,
                "real scalar Box::both(real scalar x) {\n v = v + 1\n return(val() * 1000 + x + v)\n}",
            ),
            (
                None,
                "real scalar all(class Box scalar b, real scalar x) return(b.both(x))",
            ),
            (
                Some("a.ado"),
                "class Box {\n real scalar v\n real scalar val()\n real scalar both()\n}",
            ),
            (Some("a.ado"), "real scalar Box::val() return(2 + v)"),
            (
                Some("a.ado"),
                "real scalar other() {\n class Box scalar b\n b.v = 50\n return(b.both(5) + b.both(6))\n}",
            ),
            (
                Some("a.ado"),
                "void mixed(class Box scalar b) {\n real scalar i\n for (i = 1; i <= 5; i++) {\n printf(\"%g \", b.both(i))\n printf(\"%g \", b.both(other()))\n printf(\"%g \", all(b, other()))\n }\n}",
            ),
            (None, "g = Box()\ng.v = 1\ng.more = 7"),
            (Some("a.ado"), "mixed(g)"),
            (None, "printf(\"%g %g \", g.both(1), all(g, 2))"),
            (Some("a.ado"), "mixed(g)"),
        ] {
            let options = RunOptions {
                scope: file.map(Into::into),
                ..RunOptions::abort()
            };
            vm.run(&mut host, part, &options)
                .unwrap_or_else(|e| panic!("{part}: {e}"));
        }
        left.push((host.output, vm.slots.len()));
    }
    assert_eq!(left[0], left[1]);
}
