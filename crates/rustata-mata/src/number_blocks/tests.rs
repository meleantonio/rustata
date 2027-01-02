//! Loops at random, in blocks and one pass after the other.

use crate::host::MataHost;
use crate::number_loops::tests::STARTS_WITH_BLOCKS;
use crate::number_order::tests::PASSES_IN_BLOCKS;
use crate::vm::tests::TestHost;
use crate::vm::{MataEngineMode, MataVm, RunOptions};

/// Writes loops at random. The same number gives the same loop on every machine.
struct Loops {
    number: u64,
    /// Nearly all subscripts have a cell, so that more passes follow each other.
    is_mild: bool,
    /// The loop starts with 13, so that there are cells before it.
    is_late: bool,
    /// For a loop over `k` with short loops over `i` in it, which reads no cell that it writes:
    /// `i` in such a loop, and `k` elsewhere.
    nearest: Option<&'static str>,
}

impl Loops {
    fn below(&mut self, n: usize) -> usize {
        self.number = (self.number)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.number >> 33) as usize % n
    }

    fn pick(&mut self, from: &[&str]) -> String {
        from[self.below(from.len())].to_string()
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn number(&mut self) -> String {
        if self.is_mild && self.chance(90) {
            return self.pick(&["0", "1", "2", ".5", "-1", "1.25", "-.75", "10"]);
        }
        self.pick(&[
            "0", "1", "2", "3", "7", ".5", "-1", "1.25", "-.75", "10", "1e-3", "1e200", "1e308",
            ".", ".b", "-0",
        ])
    }

    fn scalar(&mut self) -> String {
        if let Some(nearest) = self.nearest {
            return self.pick(&["a", "c", "j", "n", "k", "k", nearest, nearest, nearest]);
        }
        self.pick(&["a", "b", "c", "z", "w", "i", "i", "j", "n", "k"])
    }

    fn subscript(&mut self) -> String {
        if let Some(nearest) = self.nearest {
            return match self.is_mild || self.chance(90) {
                true => self.pick(&[nearest, nearest, "k", "g[k]", "n + 1 - k", "3"]),
                false => self.pick(&["k - 1", "i - 1", "k + 2", "j", "a", "k / 2 + 1", "i * k"]),
            };
        }
        if self.is_mild && self.is_late && self.chance(40) {
            return self.pick(&["i - 1", "i - 1", "i - 2", "i - 12", "i - 8", "n + 13 - i"]);
        }
        if self.is_mild {
            return self.pick(&["i", "i", "i", "g[i]", "n + 1 - i", "3", "mod(i, 20) + 1"]);
        }
        match self.below(16) {
            0..=6 => "i".into(),
            7 => "i - 1".into(),
            8 => "i + 1".into(),
            9 => "n + 1 - i".into(),
            10 => "i - 12".into(),
            11 => "g[i]".into(),
            12 => "k".into(),
            13 => "i / 2 + 1".into(),
            14 => "mod(i, 20) + 1".into(),
            _ => self.pick(&["j", "3", "a", "2 * i", "i + 40", "2.5"]),
        }
    }

    /// A cell that gets a number.
    fn target(&mut self) -> String {
        if self.nearest.is_some() {
            let at = self.subscript();
            return match self.chance(50) {
                true => format!("r[{at}]"),
                false => format!("R[{at}, {}]", self.pick(&["1", "2", "i", "i"])),
            };
        }
        self.cell()
    }

    fn cell(&mut self) -> String {
        let at = self.subscript();
        if self.nearest.is_some() {
            return match self.below(8) {
                0..=2 => format!("x[{at}]"),
                3 | 4 => format!("y[{at}]"),
                5 => self.pick(&["h[g[k]]", "h[3]", "h[i]"]),
                6 => format!("A[{at}, {}]", self.pick(&["1", "2", "3"])),
                _ => "g[k]".into(),
            };
        }
        match self.below(8) {
            0..=2 => format!("x[{at}]"),
            3 => format!("y[{at}]"),
            4 if self.is_mild => self.pick(&["h[g[i]]", "h[3]", "h[mod(i, 20) + 1]"]),
            4 => format!("h[{at}]"),
            5 | 6 if self.is_mild => format!("A[{at}, {}]", self.pick(&["1", "2", "3"])),
            5 => format!("A[{at}, {}]", self.pick(&["1", "2", "j", "k"])),
            6 if !self.is_mild => format!("A[{}, {at}]", self.pick(&["1", "2", "j", "k"])),
            _ => "g[i]".into(),
        }
    }

    fn value(&mut self, depth: usize) -> String {
        if depth == 0 || self.chance(15) {
            return match self.below(3) {
                0 => self.number(),
                1 => self.scalar(),
                _ => self.cell(),
            };
        }
        let a = self.value(depth - 1);
        match self.below(14) {
            0..=8 => {
                let how = self.pick(&["+", "-", "*", "+", "-", "*", "/", "^", "<", "&", "|"]);
                format!("({a} {how} {})", self.value(depth - 1))
            }
            9 => format!(
                "{}({a})",
                self.pick(&[
                    "exp",
                    "ln",
                    "sqrt",
                    "abs",
                    "floor",
                    "ceil",
                    "sign",
                    "trunc",
                    "round",
                    "missing",
                    "nonmissing",
                    "sin",
                    "invlogit",
                ])
            ),
            10 if self.chance(40) => format!(
                "{}(({a}{} {}))",
                self.pick(&["min", "max"]),
                self.pick(&[",", " \\", ", 1,", ", i,"]),
                self.value(depth - 1)
            ),
            // Some of these do not fit.
            10 if self.chance(10) => {
                let (b, c) = (self.value(0), self.value(0));
                match self.below(5) {
                    0 => format!("max(({a}, {b} \\ {c}))"),
                    1 => format!("min((({a} \\ {b}), {c}))"),
                    2 => format!("max((({a}, {b}) \\ ({c}, {a})))"),
                    3 => format!("min((({a} \\ {b}), ({c} \\ {a})))"),
                    _ => format!("min(({a}, {b}, {c} \\ {c}, {b}, {a}))"),
                }
            }
            // Where the quotient is rounded up to an integer, the remainder is negative at first.
            10 if self.chance(15) => format!("mod({} / 10, .1)", self.scalar()),
            10 => format!(
                "{}({a}, {})",
                self.pick(&["mod", "round", "reldif", "editmissing"]),
                self.pick(&["3", "2.5", "b", "."])
            ),
            11 => format!("(-{a})"),
            12 => self.pick(&["rows(x)", "cols(A)", "length(h)", "rows(A)"]),
            _ => format!("({} ? {a} : {})", self.condition(), self.value(depth - 1)),
        }
    }

    fn condition(&mut self) -> String {
        let (a, b) = (self.value(1), self.value(1));
        let how = self.pick(&["<", "<=", ">", ">=", "==", "!="]);
        match self.below(10) {
            0..=4 => format!("{a} {how} {b}"),
            8 | 9 => format!(
                "{a} {how} {b} {} {} {} {}",
                self.pick(&["&", "|", "|"]),
                self.value(1),
                self.pick(&["<", ">=", "=="]),
                self.value(0)
            ),
            5 => format!("{a} {how} {b} & {}", self.value(0)),
            6 => format!("{a} {how} {b} {} {}", self.pick(&["&&", "||"]), self.cell()),
            7 => format!("{}missing({a})", self.pick(&["!", "!", ""])),
            _ => format!("!({a} {how} {b})"),
        }
    }

    fn statement(&mut self, depth: usize) -> String {
        let v = match self.nearest.is_some() {
            true => self.pick(&["a", "b", "c", "z", "w", "z"]),
            false => self.pick(&["a", "b", "c", "z", "w", "z", "k"]),
        };
        match self.below(24) {
            0..=2 => format!("{v} = {}", self.value(2)),
            3..=5 => format!("{v} = {v} + {}", self.value(1)),
            6 => format!("{v} = {} - {v} * {}", self.value(1), self.value(0)),
            7 => format!(
                "{v} = {v} {} {}",
                self.pick(&["*", "/", "-"]),
                self.value(1)
            ),
            8 | 9 => format!("{} = {}", self.target(), self.value(2)),
            10 | 11 if self.nearest.is_some() => format!("{} = {}", self.target(), self.value(1)),
            10 | 11 => {
                let cell = self.cell();
                let how = self.pick(&["+", "-", "*"]);
                format!("{cell} = {cell} {how} {}", self.value(1))
            }
            12 => format!("{v}{}", self.pick(&["++", "--"])),
            13 if depth > 0 => format!(
                "if ({}) {}",
                self.condition(),
                self.pick(&["break", "continue", "continue"])
            ),
            14 => format!("if ({}) {v} = {}", self.condition(), self.value(1)),
            15..=18 if depth > 0 => {
                let (condition, then) = (self.condition(), self.block(depth - 1));
                let otherwise = match self.below(3) {
                    0 => String::new(),
                    1 => format!("\nelse {{\n{}\n}}", self.block(depth - 1)),
                    _ => format!(
                        "\nelse if ({}) {{\n{}\n}}",
                        self.condition(),
                        self.block(depth - 1)
                    ),
                };
                format!("if ({condition}) {{\n{then}\n}}{otherwise}")
            }
            // A subscript that changes between two cells.
            19 => {
                let (at, other) = (
                    match self.nearest.is_some() {
                        true => self.pick(&["j", "j", "a"]),
                        false => self.pick(&["k", "k", "j", "a"]),
                    },
                    self.pick(&["x", "y", "h"]),
                );
                let change = self.pick(&["++", "--", " = i", " = g[i]"]);
                format!("{v} = {v} + x[{at}]\n{at}{change}\n{v} = {v} * .5 - {other}[{at}]")
            }
            // The value of a comparison that changes before somebody asks for it.
            20 => {
                let (condition, value) = (self.condition(), self.value(1));
                let (one, two) = if self.chance(50) {
                    (format!("({condition})"), value)
                } else {
                    (value, format!("({condition})"))
                };
                let first = match self.below(2) {
                    0 => format!("c = {one}\nc = {two}"),
                    _ => format!("if ({}) c = {one}\nelse c = {two}", self.condition()),
                };
                format!("{first}\nif (c) {v} = {v} + 1")
            }
            _ => format!("{v} = {}", self.value(1)),
        }
    }

    fn block(&mut self, depth: usize) -> String {
        let count = 1 + self.below(3);
        let lines: Vec<_> = (0..count).map(|_| self.statement(depth)).collect();
        lines.join("\n")
    }

    fn a_loop(&mut self) -> String {
        let body = self.block(2);
        let last = self.pick(&["n", "rows(x)", "rows(x)", "n / 2", "40", "n - 12", "17"]);
        let one = match self.below(12) {
            _ if self.is_late => format!("for (i = 13; i <= {last}; i++) {{\n{body}\n}}"),
            0..=6 => format!("for (i = 1; i <= {last}; i++) {{\n{body}\n}}"),
            7 => format!("for (i = {last}; i > 0; i--) {{\n{body}\n}}"),
            8 => format!(
                "for (i = {}; i < {last}; i = i + {}) {{\n{body}\n}}",
                self.pick(&["1", "13", "0", "1.5", "-2"]),
                self.pick(&["1", "2", ".5", ".1", "1.5", "c"])
            ),
            9 => format!("i = 0\nwhile (i < {last}) {{\ni = i + 1\n{body}\n}}"),
            10 => format!("i = 1\nwhile (i <= {last} & w < 1e6) {{\n{body}\ni++\n}}"),
            _ => format!("i = 0\ndo {{\ni++\n{body}\n}} while (i < {last})"),
        };
        if self.chance(30) {
            let set = self.statement(0);
            return format!("for (j = 1; j <= 4; j++) {{\n{one}\n{set}\n}}");
        }
        one
    }

    /// The loops in it make the same number of passes each time, if nobody writes their limit.
    fn a_nested_loop(&mut self) -> String {
        let mut inner = String::new();
        for _ in 0..1 + self.below(4) / 3 {
            self.nearest = Some("k");
            let before = match self.below(6) {
                0 => self.statement(1),
                1 => "a = 0\nc = x[k]".into(),
                _ => "a = c = 1".into(),
            };
            self.nearest = Some("i");
            let mut body = self.statement(1);
            match self.below(10) {
                0 => {
                    let inner = self.statement(0);
                    body.push_str(&format!("\nfor (j = 1; j <= 2; j++) {{\n{inner}\n}}"));
                }
                1..=4 => {
                    body.push('\n');
                    body.push_str(&self.statement(1));
                }
                _ => {}
            }
            let counts = self.pick(&[
                "i = 1; i <= 5; i++",
                "i = 1; i <= 3; i++",
                "i = 1; i <= cols(A); i++",
                "i = 2; i < n / 50; i++",
                "i = 7; i > 1; i--",
                "i = 1; i <= 1; i++",
                "i = 1; i <= d; i++",
                "i = e; i <= 4; i++",
            ]);
            inner.push_str(&format!("{before}\nfor ({counts}) {{\n{body}\n}}\n"));
        }
        let last = self.pick(&["n", "rows(x)", "40", "17"]);
        self.nearest = Some("k");
        let after = match self.below(2) {
            0 => self.statement(1),
            _ => "z = z + a".into(),
        };
        let one = format!("for (k = 1; k <= {last}; k++) {{\n{inner}{after}\n}}");
        match self.below(3) {
            // The next time, these loops make more passes or fewer.
            0 => format!("for (d = 1; d <= 4; d++) {{\ne = 3 - d\n{one}\n}}"),
            _ => one,
        }
    }
}

const VARIABLES: &str = "
real scalar a, b, c, d, e, i, j, k, n, w, z
real matrix A, R
real colvector x, y, h, g, r
a = c = 1
b = 2
z = w = 0
j = 2
k = 3
d = 4
e = 1
n = 300
x = mod((1::300) :* 7919, 101) :/ 8 :- 5
y = mod((1::300) :* 104729, 13) :- 3
h = (1::20) :/ 3
g = mod((1::300) :* 31, 20) :+ 1
A = J(300, 4, 1) :* mod((1::300) :* 17, 11)
r = x
R = J(300, 8, 1)
i = 1
";

const HOLES: &str = "x[77] = .\nx[90] = .c\nx[250] = .a\ny[30] = .\ny[31] = .z\n";

const HELD: &str = "
st_matrix(\"A\", A)
st_matrix(\"x\", x)
st_matrix(\"y\", y)
st_matrix(\"h\", h)
st_matrix(\"r\", r)
st_matrix(\"R\", R)
st_matrix(\"rest\", (a, b, c, i, j, k, w, z))
";

/// The return code of the loop, and every bit of what it leaves.
fn end_of(engine: MataEngineMode, body: &str) -> String {
    let holes = if body.len().is_multiple_of(3) {
        HOLES
    } else {
        ""
    };
    let mut vm = MataVm::new();
    vm.set_engine_mode(engine);
    let mut host = TestHost {
        // A loop may set its own variable and never end.
        interrupt_after: Some(3_000),
        ..TestHost::default()
    };
    let text = format!("void f() {{{VARIABLES}{holes}{body}{HELD}}}\nf()\n");
    let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
    let rc = end.map_or_else(|e| e.stata_rc(), |_| 0);
    let held = ["A", "x", "y", "h", "r", "R", "rest"].map(|name| match host.st_matrix(name) {
        Ok(Some(m)) => (m.as_slice().iter())
            .map(|x| format!("{:x} ", x.to_stata_double().to_bits()))
            .collect(),
        _ => String::new(),
    });
    format!("r({rc})\n{}", held.join("\n"))
}

/// Each loop also runs one step after the other: see `Plan::check`.
#[test]
fn blocks_of_passes_give_the_numbers_of_single_passes() {
    let in_blocks = loops_at_random(1_000, Loops::a_loop);
    println!("loops with blocks: [{in_blocks}]");
}

/// `if (x[i] > z) z = x[i]` and what only looks like it: with ties, missing values and passes that
/// do not come there. And a cell that all passes read and one of them writes.
#[test]
fn running_extremes_are_those_of_single_passes() {
    // At least so many of 300 passes have to be in blocks.
    const EXTREMES: [(u64, &str); 10] = [
        (200, "if (x[i] @ z) z = x[i]"),
        (200, "if (z @ x[i]) { z = x[i]; k = i; }"),
        (200, "if (y[i] > 0) if (x[i] @ z) { z = x[i]; k = i; }"),
        // Passes that do not come there would have been better ones.
        (
            200,
            "a = x[i] * i; if (y[i] > 0) if (a @ z) { z = a; w = w + i; }",
        ),
        (200, "a = x[i] * y[i]; if (a @ z) { z = a; k = i; }"),
        (0, "if (x[i] @ z) { z = x[i]; k = i; }; w = w + z"),
        (0, "a = x[i]; if (a @ z) { a = a + 1; z = a; }"),
        (0, "if (x[i] @ z | y[i] > 4) z = x[i]"),
        (0, "if (x[i] @ z) { if (y[i] > 0) z = x[i]; }"),
        (0, "if (x[i] @ z) { z = x[i]; if (z > 2) z = 1; }"),
    ];
    const CELLS: [(u64, &str); 7] = [
        (200, "x[i] = i; z = z + x[77]"),
        (200, "z = z + x[77]; x[i] = z"),
        (200, "if (y[i] > 0) x[i] = i; z = z + x[78]"),
        (200, "if (y[i] > 0) x[i] = i; z = z + x[79]"),
        (200, "x[n + 1 - i] = i; z = z + x[77] * i"),
        (100, "if (mod(i, 50) == 0) x[i] = i; z = z + x[100] - x[i]"),
        (200, "A[i, 2] = i; z = z + A[77, 2] + A[78, 1]"),
    ];
    let extremes =
        ["<", "<=", ">", ">="].map(|how| EXTREMES.map(|(n, s)| (n, s.replace('@', how))));
    let cells = CELLS.map(|(n, s)| (n, s.to_string()));
    for (least, statements) in extremes.into_iter().flatten().chain(cells) {
        for start in ["0", "3.5", "1e300", "-1e300", ".", ".b"] {
            // The length decides whether some cells are missing.
            for space in ["", " ", "  "] {
                let body =
                    format!("{space}z = {start}\nfor (i = 1; i <= n; i++) {{ {statements}; }}");
                PASSES_IN_BLOCKS.set(0);
                let run = end_of(MataEngineMode::Bytecode, &body);
                let passes = PASSES_IN_BLOCKS.replace(0);
                assert_eq!(run, end_of(MataEngineMode::Ast, &body), "{body}");
                assert!(passes >= least, "{body}: {passes} passes in blocks");
            }
        }
    }
}

/// The same for loops with those of their inner loops written out.
#[test]
fn passes_with_inner_loops_give_the_numbers_of_single_passes() {
    // One in five runs as usual, which is too short for blocks.
    let in_blocks = loops_at_random(800, Loops::a_nested_loop);
    println!("nested loops with blocks: [{in_blocks}]");
    assert!(in_blocks > 300, "{in_blocks}");
}

/// Run loops in blocks, in single passes and with the tree engine. Returns how many had blocks.
fn loops_at_random(count: u64, write: impl Fn(&mut Loops) -> String) -> u64 {
    let setting = |name, or: u64| std::env::var(name).map_or(or, |n| n.parse().unwrap());
    let (first, count) = (setting("FIRST_LOOP", 0), setting("LOOPS", count));
    let mut ends = [0; 3];
    let mut in_blocks = 0;
    for number in first..first + count {
        let mut loops = Loops {
            number: number.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            is_mild: number % 2 == 1,
            is_late: number % 4 == 1,
            nearest: None,
        };
        let body = write(&mut loops);
        STARTS_WITH_BLOCKS.set(number % 5 != 0);
        let run = std::panic::catch_unwind(|| end_of(MataEngineMode::Bytecode, &body));
        let Ok(run) = run else {
            panic!("loop {number}:\n{body}");
        };
        // The Break key stops a loop somewhere.
        let kind = if run.starts_with("r(1)") {
            2
        } else {
            let tree = end_of(MataEngineMode::Ast, &body);
            let is_same = run == tree || tree.starts_with("r(1)");
            assert!(is_same, "loop {number}:\n{body}\n{tree}\n{run}");
            usize::from(!run.starts_with("r(0)"))
        };
        ends[kind] += 1;
        in_blocks += u64::from(PASSES_IN_BLOCKS.replace(0) > 0);
    }
    println!("ended, refused, without an end: {ends:?}");
    in_blocks
}
