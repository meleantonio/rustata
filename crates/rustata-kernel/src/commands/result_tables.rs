//! The printed tables of tests and summary statistics.
//!
//! Every function here turns results that a command has already computed into the text that
//! Stata 19.5 prints for them. Nothing here reads or changes the data, `r()` or `e()`. The
//! layouts come from black-box runs of Stata over many cases, not from its source.

use crate::commands::inspect::{abbreviated_name, first_columns, screen_width};
use crate::dataset::StataNum;
use crate::runtime::expr_ext::format_display_padded;
use crate::session::{MatrixCell, ReturnStore, StataMatrix, StataMissing, StataScalar};

/// `x` in a display `format`, with the blanks of its width. A missing value is `.`.
pub(crate) fn show(x: f64, format: &str) -> String {
    let number = if x.is_finite() {
        StataNum::Finite(x)
    } else {
        StataNum::Missing(StataMissing::Dot)
    };
    if let Some(text) = format_display_padded(number, format) {
        return text;
    }
    // More decimals than the column has room for: up to eight stand out of the column, else the
    // number as far as it fits.
    let digits = |c: char| c.is_ascii_digit();
    let width: String = (format.chars().skip_while(|c| !digits(*c)))
        .take_while(|c| digits(*c))
        .collect();
    let decimals = (format.trim_end_matches('c').strip_suffix('f'))
        .and_then(|f| f.split_once('.')?.1.parse::<usize>().ok());
    match decimals {
        Some(decimals @ ..=8) if x.abs() < 10.0 => {
            right(&format!("{x:.decimals$}"), width.parse().unwrap_or(0))
        }
        _ => format_display_padded(number, &format!("%{width}.0g")).unwrap_or_default(),
    }
}

/// [`show`] without the blanks.
fn show_trimmed(x: f64, format: &str) -> String {
    show(x, format).trim().to_string()
}

/// `text` right-aligned in `width` columns.
fn right(text: &str, width: usize) -> String {
    format!("{:1$}{text}", "", width.saturating_sub(screen_width(text)))
}

/// `text` left-aligned in `width` columns.
fn left(text: &str, width: usize) -> String {
    format!("{text}{:1$}", "", width.saturating_sub(screen_width(text)))
}

fn rule(width: usize) -> String {
    "-".repeat(width)
}

/// The display format of a variable for its values in a column of `width`: its decimals and
/// commas stay. Dates keep their format, and what is no `f` or `g` format becomes a `g` one.
pub(crate) fn resized_format(format: &str, width: usize) -> String {
    let spec = format.trim_start_matches(['%', '-', '0']);
    if spec.starts_with(['t', 'd']) {
        return format!("%{spec}");
    }
    let (body, commas) = match spec.strip_suffix('c') {
        Some(body) => (body, "c"),
        None => (spec, ""),
    };
    let kind = body.chars().next_back();
    let decimals = body
        .split_once('.')
        .map(|(_, d)| d.trim_end_matches(['f', 'g']));
    match (kind, decimals.and_then(|d| d.parse::<usize>().ok())) {
        (Some(kind @ ('f' | 'g')), Some(decimals)) => format!("%{width}.{decimals}{kind}{commas}"),
        _ => format!("%{width}.0g"),
    }
}

/// The scalar `name` of a result store, a missing value where there is none.
pub(crate) fn scalar_of(store: &ReturnStore, name: &str) -> f64 {
    match store.get_scalar(name) {
        Some(StataScalar::Float(x)) => *x,
        _ => f64::NAN,
    }
}

pub(crate) fn cell_value(cell: &MatrixCell) -> f64 {
    match cell {
        MatrixCell::Finite(x) => *x,
        MatrixCell::Missing(_) => f64::NAN,
    }
}

/// `[95% conf. interval]`, right-aligned in `width` columns.
fn interval_title(level: f64, width: usize) -> String {
    let level = show_trimmed(level, "%9.0g");
    let title = format!("[{level}% conf. interval]");
    if title.len() < width {
        return right(&title, width);
    }
    right(&format!("[{level}% conf.interval]"), width)
}

/// Words of `text` in lines of at most `width` columns. A longer word is cut.
fn wrapped(text: &str, width: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let mut word = word;
        if let Some(line) = lines.last_mut()
            && screen_width(line) + 1 + screen_width(word) <= width
        {
            line.push(' ');
            line.push_str(word);
            continue;
        }
        while screen_width(word) > width {
            let start = first_columns(word, width);
            if start.is_empty() {
                break;
            }
            lines.push(start.to_string());
            word = &word[start.len()..];
        }
        lines.push(word.to_string());
    }
    lines
}

// =============================================================================================
// ttest, ttesti
// =============================================================================================

/// What a t test compares, with the names that stand in its table.
pub(crate) enum TTestForm<'a> {
    /// One variable against the value `null`, as typed.
    One {
        head: &'a str,
        name: &'a str,
        null: &'a str,
    },
    /// Two variables in the same rows.
    Paired { names: [&'a str; 2] },
    /// Two samples. `head` stands above their names.
    Two {
        head: &'a str,
        names: [&'a str; 2],
        unequal: bool,
        welch: bool,
    },
}

/// The table of `ttest` and `ttesti` from their results in `r`.
pub(crate) fn t_test(r: &ReturnStore, form: &TTestForm) -> String {
    let get = |name: &str| scalar_of(r, name);
    let row = |label: &str, n: f64, values: [f64; 5]| {
        let count = match n {
            n if n.is_nan() => String::new(),
            n if n >= 1e7 => format!(" {}", show(n, "%8.0f")),
            n => format!(" {}", show(n, "%7.0fc")),
        };
        let cell = |x: &f64| match x.is_infinite() {
            true => String::new(),
            false => show(*x, "%9.0g"),
        };
        let mut line = format!("{} |{count}", right(label, 8));
        for (i, x) in values.iter().enumerate() {
            line = left(&line, 21 + 12 * i) + &cell(x);
        }
        line + "\n"
    };
    // An infinite value marks a cell without content.
    const NOTHING: f64 = f64::INFINITY;
    let sample = |label: &str, k: &str, se: f64| {
        let [n, mean, sd, lb, ub] = ["N_", "mu_", "sd_", "lb_", "ub_"].map(|s| {
            let name = format!("{s}{k}");
            get(&name)
        });
        row(label, n, [mean, se, sd, lb, ub])
    };
    let name_in_table = |name: &str| abbreviated_name(name, 8);
    let name_in_text = |name: &str| match form {
        TTestForm::Two { head: "Group", .. } => name.to_string(),
        TTestForm::One { .. } => abbreviated_name(name, 32),
        _ => abbreviated_name(name, 16),
    };
    let separator = format!("{}+{}\n", rule(9), rule(68));
    let (title, head) = match form {
        TTestForm::One { head, .. } => ("One-sample t test".to_string(), *head),
        TTestForm::Paired { .. } => ("Paired t test".to_string(), "Variable"),
        TTestForm::Two { head, unequal, .. } => {
            let what = if *unequal { "unequal" } else { "equal" };
            (format!("Two-sample t test with {what} variances"), *head)
        }
    };
    let mut out = format!(
        "\n{title}\n{}\n{} |     Obs        Mean    Std. err.   Std. dev.{}\n{separator}",
        rule(78),
        right(head, 8),
        interval_title(get("level"), 23),
    );
    // The hypothesis, what stands left of `t =`, and the name of the degrees of freedom.
    let (null, about, df_name, shift) = match form {
        TTestForm::One { name, null, .. } => {
            out += &sample(&name_in_table(name), "1", get("se"));
            let null = match null.len() > 8 {
                true => show_trimmed(null.parse().unwrap_or(f64::NAN), "%8.0g"),
                false => (*null).to_string(),
            };
            let about = format!("    mean = mean({})", name_in_text(name));
            (format!("mean = {null}"), about, "Degrees of freedom", "")
        }
        TTestForm::Paired { names } => {
            for (name, k) in names.iter().zip(["1", "2"]) {
                out += &sample(&name_in_table(name), k, get(&format!("se_{k}")));
            }
            out += &separator;
            let diff = ["mu_diff", "se", "sd_diff", "lb_diff", "ub_diff"].map(get);
            out += &row("diff", get("N_1"), diff);
            let [a, b] = names.map(name_in_text);
            let about = format!("     mean(diff) = mean({a} - {b})");
            let null = "mean(diff) = 0".to_string();
            (null, about, "Degrees of freedom", " ")
        }
        TTestForm::Two {
            names,
            unequal,
            welch,
            ..
        } => {
            for (name, k) in names.iter().zip(["1", "2"]) {
                out += &sample(&name_in_table(name), k, get(&format!("se_{k}")));
            }
            let [n, mean, se, sd, lb, ub] = [
                "N_combined",
                "mu_combined",
                "se_combined",
                "sd",
                "lb_combined",
                "ub_combined",
            ]
            .map(get);
            // A group of one leaves only the combined mean.
            let deviations = match [get("N_1"), get("N_2")].contains(&1.0) {
                true => [f64::NAN; 4],
                false => [se, sd, lb, ub],
            };
            let [se, sd, lb, ub] = deviations;
            out += &separator;
            out += &row("Combined", n, [mean, se, sd, lb, ub]);
            out += &separator;
            let [mean, se, lb, ub] = ["mu_diff", "se", "lb_diff", "ub_diff"].map(get);
            out += &row("diff", f64::NAN, [mean, se, NOTHING, lb, ub]);
            let [a, b] = names.map(name_in_text);
            let about = format!("    diff = mean({a}) - mean({b})");
            let df_name = match (unequal, welch) {
                (_, true) => "Welch's degrees of freedom",
                (true, _) => "Satterthwaite's degrees of freedom",
                _ => "Degrees of freedom",
            };
            ("diff = 0".to_string(), about, df_name, "")
        }
    };
    let df = get("df_t");
    let df_format = match form {
        TTestForm::Two { .. } if df >= 1e6 => "%8.6g",
        _ if df_name.starts_with('D') => "%8.0f",
        _ => "%8.0g",
    };
    let df = show(df, df_format);
    let ends = |start: &str, end: &str| {
        let gap = 78usize.saturating_sub(screen_width(start) + screen_width(end));
        format!("{start}{:gap$}{end}\n", "")
    };
    out += &format!("{}\n", rule(78));
    out += &ends(&about, &format!("t = {}", show(get("t"), "%8.4f")));
    out += &ends(&format!("{shift}H0: {null}"), &format!("{df_name} = {df}"));
    // The three alternatives are centred on fixed columns, inside the 78 columns of the table.
    let mut line = String::new();
    for (sign, twice_middle) in [("<", 20), ("!=", 78), (">", 138)] {
        let text = format!("Ha: {}", null.replacen('=', sign, 1));
        let width = screen_width(&text);
        let start =
            ((twice_middle + 1usize).saturating_sub(width) / 2).min(78usize.saturating_sub(width));
        line = left(&line, start) + &text;
    }
    let [below, both, above] = ["p_l", "p", "p_u"].map(|name| show(get(name), "%6.4f"));
    out += &format!(
        "\n{line}\n Pr(T < t) = {below}         Pr(|T| > |t|) = {both}          Pr(T > t) = {above}"
    );
    out
}

// =============================================================================================
// esize, esizei
// =============================================================================================

/// What the mean-comparison effect-size table reports above the estimates.
pub(crate) enum EsizeMeanForm<'a> {
    /// `esize twosample`, with the two group names.
    Groups { names: [&'a str; 2] },
    /// `esize unpaired`.
    Unpaired,
    /// `esizei` with two-sample summaries.
    Immediate,
}

fn esize_row(label: &str, estimate: f64, bounds: Option<(f64, f64)>) -> String {
    let mut line = format!("{} | {}", right(label, 16), show(estimate, "%9.0g"));
    if let Some((lb, ub)) = bounds {
        line += &format!(" {} {}", show(lb, "%9.0g"), show(ub, "%9.0g"));
    }
    line + "\n"
}

/// The table of `esize` and of two-sample `esizei` from their results in `r`.
pub(crate) fn esize_means(r: &ReturnStore, form: &EsizeMeanForm) -> String {
    let get = |name: &str| scalar_of(r, name);
    let mut out = String::from("\nEffect size based on mean comparison\n");
    match form {
        EsizeMeanForm::Groups { names } => {
            out += "Obs per group:\n";
            for (name, n) in names.iter().zip(["N_1", "N_2"]) {
                out += &format!("{} = {}\n", right(name, 16), show_trimmed(get(n), "%9.0g"));
            }
        }
        EsizeMeanForm::Unpaired => {
            out += &format!(
                "{}Number of obs = {}\n",
                " ".repeat(16),
                show_trimmed(get("N_1"), "%9.0g")
            );
        }
        EsizeMeanForm::Immediate => {
            out += "Obs per group:\n";
            out += &format!(
                "{} = {}\n{} = {}\n",
                right("Group 1", 16),
                show_trimmed(get("N_1"), "%9.0g"),
                right("Group 2", 16),
                show_trimmed(get("N_2"), "%9.0g")
            );
        }
    }
    out += &format!("{}\n", rule(78));
    out += &format!(
        "{} |   Estimate{}\n",
        right("Effect Size", 16),
        interval_title(get("level"), 23)
    );
    out += &format!("{}+{}\n", rule(17), rule(60));
    let measures = [
        ("d", "lb_d", "ub_d", "Cohen's d"),
        ("g", "lb_g", "ub_g", "Hedges's g"),
        ("delta1", "lb_delta1", "ub_delta1", "Glass's Delta 1"),
        ("delta2", "lb_delta2", "ub_delta2", "Glass's Delta 2"),
        ("r_pb", "lb_r_pb", "ub_r_pb", "Point-biserial r"),
    ];
    for (est, lb, ub, label) in measures {
        if r.get_scalar(est).is_some() {
            out += &esize_row(label, get(est), Some((get(lb), get(ub))));
        }
    }
    out += &rule(78);
    out
}

/// The table of `esizei` for an F statistic after ANOVA.
pub(crate) fn esize_f(r: &ReturnStore) -> String {
    let get = |name: &str| scalar_of(r, name);
    let mut out = String::from("\nEffect sizes for linear models\n");
    out += &format!("{}\n", rule(78));
    out += &format!(
        "{} |   Estimate{}\n",
        right("Effect Size", 16),
        interval_title(get("level"), 23)
    );
    out += &format!("{}+{}\n", rule(17), rule(60));
    out += &esize_row(
        "Eta-squared",
        get("eta2"),
        Some((get("lb_eta2"), get("ub_eta2"))),
    );
    out += &esize_row("Epsilon-squared", get("epsilon2"), None);
    out += &esize_row("Omega-squared", get("omega2"), None);
    out += &rule(78);
    out
}

// =============================================================================================
// pwcorr
// =============================================================================================

/// The matrices of `pwcorr`, row by row, and what to show of them.
pub(crate) struct Correlations<'a> {
    pub(crate) names: &'a [String],
    pub(crate) corr: &'a [MatrixCell],
    pub(crate) p: &'a [MatrixCell],
    pub(crate) counts: &'a [MatrixCell],
    pub(crate) show_p: bool,
    pub(crate) show_counts: bool,
    /// Significance levels of `star()` and `print()`, as shares.
    pub(crate) star: Option<f64>,
    pub(crate) print: Option<f64>,
}

/// The lower triangle of correlations, seven variables side by side.
pub(crate) fn correlations(c: &Correlations) -> String {
    let k = c.names.len();
    let mut out = String::new();
    for first in (0..k).step_by(7) {
        let columns = first..(first + 7).min(k);
        let heads: String = c.names[columns.clone()]
            .iter()
            .map(|name| format!(" {}", right(&abbreviated_name(name, 8), 8)))
            .collect();
        out += &format!(
            "\n{:13}|{heads}\n{}+{}\n",
            "",
            rule(13),
            rule(9 * columns.len())
        );
        for i in first..k {
            let shown = columns.start..columns.end.min(i + 1);
            let at = |j: usize| i * k + j;
            let p = |j: usize| cell_value(&c.p[at(j)]);
            let above = |j: usize, limit: f64| p(j).is_nan() || p(j) > limit;
            let hidden = |j: usize| i != j && c.print.is_some_and(|limit| above(j, limit));
            let mut line = format!("{} |", right(&abbreviated_name(&c.names[i], 12), 12));
            let mut mark = ' ';
            for j in shown.clone() {
                let text = match hidden(j) {
                    true => " ".repeat(8),
                    false => show(cell_value(&c.corr[at(j)]), "%8.4f"),
                };
                line += &format!("{mark}{text}");
                let starred = i != j && !hidden(j) && c.star.is_some_and(|limit| p(j) <= limit);
                mark = if starred { '*' } else { ' ' };
            }
            line.push(mark);
            out += &line;
            out.push('\n');
            let mut more = |cell: &dyn Fn(usize) -> String| {
                let cells: String = shown.clone().map(cell).collect();
                out += &format!("{:13}|{cells}", "");
                out.push('\n');
            };
            if c.show_p {
                more(&|j| match (i == j, hidden(j)) {
                    (true, _) => String::new(),
                    (_, true) => " ".repeat(9),
                    _ => show(p(j), "%9.4f"),
                });
            }
            if c.show_counts {
                more(&|j| match hidden(j) {
                    true => " ".repeat(9),
                    false => match cell_value(&c.counts[at(j)]) {
                        n if n < 1e5 => format!("  {}", show(n, "%7.0g")),
                        n => format!("   {}", show(n, "%6.0g")),
                    },
                });
            }
            if c.show_p || c.show_counts {
                more(&|_| String::new());
            }
        }
    }
    out.truncate(out.trim_end_matches('\n').len());
    out
}

// =============================================================================================
// cii
// =============================================================================================

/// The one-row table of `cii`: the title above the interval, the heads of the columns, the row.
pub(crate) struct Interval<'a> {
    /// A method over the interval, with the column where it starts.
    pub(crate) method: Option<(usize, &'a str)>,
    pub(crate) count: (&'a str, f64),
    pub(crate) estimate: (&'a str, f64),
    /// `None` for a variance, which has no standard error.
    pub(crate) se: Option<f64>,
    pub(crate) bounds: [f64; 2],
    pub(crate) level: f64,
    /// The interval is one-sided at this level.
    pub(crate) one_sided: Option<f64>,
    pub(crate) notes: Vec<String>,
}

pub(crate) fn interval(t: &Interval) -> String {
    let mut out = String::from("\n");
    if let Some((start, method)) = t.method {
        let after = 20usize.saturating_sub(screen_width(method)).div_ceil(2);
        out += &format!("{:start$}{method}{:after$}\n", "", "");
    }
    // The head of a variance ends one column to the left of its numbers.
    let estimate = match t.se {
        Some(_) => format!("{}    Std. err.", right(t.estimate.0, 12)),
        None => left(&format!("      {}", t.estimate.0), 17),
    };
    let width = match t.se {
        Some(_) => 27,
        None => 24,
    };
    out += &format!(
        "    Variable |{}{estimate}{}\n",
        right(t.count.0, 11),
        interval_title(t.level, width)
    );
    let table = if t.se.is_some() { 63 } else { 52 };
    out += &format!("{}+{}\n", rule(13), rule(table));
    let count = match t.count.0 {
        // The commas go when the number does not fit with them.
        "Obs" if t.count.1 >= 1e8 => show(t.count.1, "%11.0f"),
        "Obs" => show(t.count.1, "%11.0fc"),
        _ => format!("  {}", show(t.count.1, "%9.0g")),
    };
    let number = |x: f64| show(x, "%9.0g");
    let (value, lower) = match t.se {
        Some(se) => (format!("   {}   {}", number(t.estimate.1), number(se)), 7),
        None => (format!("     {}", number(t.estimate.1)), 6),
    };
    let star = if t.one_sided.is_some() { "*" } else { "" };
    out += &format!(
        "{:13}|{count}{value}{:lower$}{}   {}{star}",
        "",
        "",
        number(t.bounds[0]),
        number(t.bounds[1])
    );
    if let Some(level) = t.one_sided {
        let level = show_trimmed(level, "%9.0g");
        out += &format!("\n\n(*) one-sided, {level}% confidence interval");
    }
    for note in &t.notes {
        out += "\n\n";
        out += note;
    }
    out
}

// =============================================================================================
// signrank, ksmirnov, centile
// =============================================================================================

/// The table of `signrank` from its results in `r`. `hypothesis` is `y = x` as typed.
pub(crate) fn signed_ranks(
    r: &ReturnStore,
    unadjusted: f64,
    zeros: f64,
    hypothesis: &str,
    exact: Option<f64>,
    note: bool,
) -> String {
    let get = |name: &str| scalar_of(r, name);
    let n = get("N");
    let (positive, negative) = (get("sum_pos"), get("sum_neg"));
    let half = 0.5 * (positive + negative);
    let all = 0.5 * n * (n + 1.0);
    let ruler = format!("{}+{}\n", rule(13), rule(33));
    let mut out = format!(
        "\nWilcoxon signed-rank test\n\n        Sign |      Obs   Sum ranks    Expected\n{ruler}"
    );
    let ranks = |x: f64| right(&show(x, "%10.0g"), 12);
    let zero_ranks = all - positive - negative;
    for (name, count, sum, expected) in [
        ("Positive", get("N_pos"), positive, half),
        ("Negative", get("N_neg"), negative, half),
        ("Zero", get("N_tie"), zero_ranks, zero_ranks),
        ("All", n, all, all),
    ] {
        if name == "All" {
            out += &ruler;
        }
        let count = show(count, "%9.0f");
        out += &format!("{name:>12} |{count}{}{}\n", ranks(sum), ranks(expected));
    }
    let adjusted = get("Var_a");
    let two = if unadjusted < 1e7 { "%10.2f" } else { "%10.0g" };
    let part = |x: f64| show(if x == 0.0 { 0.0 } else { x }, two);
    out += &format!(
        "\nUnadjusted variance  {}\nAdjustment for ties  {}\nAdjustment for zeros {}\n\
         {:21}----------\nAdjusted variance    {}\n",
        part(unadjusted),
        part(adjusted - unadjusted + zeros),
        part(-zeros),
        "",
        part(adjusted)
    );
    let z = show(get("z"), "%6.3f");
    let width = z.len();
    let p = |x: f64| right(&show(x, "%6.4f"), width);
    out += &format!(
        "\nH0: {hypothesis}\n         z = {z}\nProb > |z| = {}",
        p(get("p"))
    );
    if let Some(exact) = exact {
        out += &format!("\nExact prob = {}", p(exact));
    }
    if note {
        out += "\n\nNote: Exact p-value is not computed by default for sample sizes > 200.\n      \
                Use option exact to compute it.";
    }
    out
}

/// The table of `ksmirnov` from its results in `r`. `theory` is the expression of a one-sample
/// test, `ties` the number of unique values and of observations when some values are equal.
pub(crate) fn kolmogorov_smirnov(
    r: &ReturnStore,
    names: [&str; 2],
    theory: Option<&str>,
    ties: Option<(usize, usize)>,
) -> String {
    let get = |name: &str| scalar_of(r, name);
    let exact = r.get_scalar("p_exact").is_some();
    let mut out = String::new();
    match theory {
        Some(theory) => {
            // Centred with the blanks after it.
            out += "\nOne-sample Kolmogorov\u{2013}Smirnov test against theoretical distribution\n";
            let start = 39usize.saturating_sub(screen_width(theory)).div_ceil(2);
            out += &format!("{:start$}{theory}\n", "");
        }
        None => {
            out += "\nTwo-sample Kolmogorov\u{2013}Smirnov test for equality of distribution \
                    functions\n";
        }
    }
    let (head, width) = if exact {
        ("      Exact", 50)
    } else {
        ("  ", 39)
    };
    out += &format!(
        "\nSmaller group             D     p-value{head}\n{}\n",
        rule(width)
    );
    let names = match theory {
        Some(_) => names.map(|name| abbreviated_name(name, 12)),
        None => names.map(str::to_string),
    };
    for (name, d, p) in [
        (first_columns(&names[0], 16), "D_1", "p_1"),
        (first_columns(&names[1], 16), "D_2", "p_2"),
        ("Combined K-S", "D", "p"),
    ] {
        out += &format!(
            "{}{}{}\n",
            left(name, 17),
            show(get(d), "%10.4f"),
            show(get(p), "%12.3f")
        );
    }
    out.pop();
    if exact {
        out += &show(get("p_exact"), "%11.3f");
    }
    if let Some((unique, n)) = ties {
        let what = if theory.is_some() {
            "dataset; "
        } else {
            "combined dataset;"
        };
        out += &format!(
            "\n\nNote: Ties exist in {what}\n      there are {unique} unique values out \
             of {n} observations."
        );
    }
    out
}

/// One centile with its interval. `held` marks a bound at the end of the sample.
pub(crate) struct CentileRow {
    pub(crate) percent: f64,
    pub(crate) values: [f64; 3],
    pub(crate) held: bool,
}

/// The rows of one variable in the table of `centile`.
pub(crate) struct CentileRows {
    pub(crate) name: String,
    /// Its display format, which counts when it has fixed decimals.
    pub(crate) format: String,
    pub(crate) n: usize,
    pub(crate) rows: Vec<CentileRow>,
}

/// The table of `centile`: the rows of every variable, with its name and number of observations.
pub(crate) fn centiles((start, method): (usize, &str), level: f64, vars: &[CentileRows]) -> String {
    let after = 20usize.saturating_sub(screen_width(method)).div_ceil(2);
    let mut out = format!(
        "\n{:start$}{method}{:after$}\n    Variable |       Obs  Percentile    Centile    {}\n{}+{}\n",
        "",
        "",
        interval_title(level, 28).split_off(4),
        rule(13),
        rule(61)
    );
    let (mut any_held, mut last_held) = (false, false);
    for CentileRows {
        name,
        format,
        n,
        rows,
    } in vars
    {
        let name = right(&abbreviated_name(name, 12), 12);
        let format = match format.trim_end_matches('c').ends_with('f') {
            true => resized_format(format, 9),
            false => "%9.0g".to_string(),
        };
        let mut start = format!("{name} |{}", show(*n as f64, "%10.0fc"));
        for row in rows {
            any_held |= row.held;
            last_held = row.held;
            let [c, lb, ub] = row.values.map(|x| show(x, &format));
            out += &format!(
                "{start}{}   {c}       {lb}   {ub}{}\n",
                right(&show(row.percent, "%7.0g"), 11),
                if row.held { "*" } else { "" }
            );
            start = format!("{:13}|{:10}", "", "");
        }
        if rows.is_empty() {
            out += &format!("{name} |{:>8}\n", 0);
        }
    }
    if any_held {
        // Black-box Stata 19.5: the note has the star of the last row.
        out += if last_held { "\n*" } else { "\n" };
        out += " Lower (upper) confidence limit held at minimum (maximum) of sample\n";
    }
    out.pop();
    out
}

// =============================================================================================
// oneway
// =============================================================================================

/// One group of `oneway`.
#[derive(Clone)]
pub(crate) struct OnewayRow {
    /// Its name in the summary table and in the comparisons.
    pub(crate) names: [String; 2],
    pub(crate) mean: f64,
    pub(crate) sd: f64,
    pub(crate) freq: f64,
    pub(crate) obs: f64,
}

/// The table of `tabulate(), summarize()`: `columns` picks mean, standard deviation, frequency
/// and observations; `stub` is the width of the group names with the blank after them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn summary_by_group(
    title: &str,
    head: &str,
    stub: usize,
    columns: [bool; 4],
    format: &str,
    groups: &[OnewayRow],
    total: &OnewayRow,
) -> String {
    let count = columns.iter().filter(|on| **on).count();
    let width = 12 * count;
    let title = wrapped(&format!("Summary of {title}"), width.saturating_sub(1));
    let names: String = ["Mean", "Std. dev.", "Freq.", "Obs"]
        .iter()
        .zip(columns)
        .filter(|(_, on)| *on)
        .map(|(name, _)| format!("{name:>12}"))
        .collect();
    let mut above: Vec<String> = title
        .iter()
        .map(|line| {
            let start = width.saturating_sub(screen_width(line)).div_ceil(2);
            format!("{:start$}{line}", "")
        })
        .collect();
    above.push(names);
    // The two heads end on the same line.
    let mut heads = wrapped(head, stub - 1);
    let lines = above.len().max(heads.len());
    let pad = |list: &mut Vec<String>| {
        while list.len() < lines {
            list.insert(0, String::new());
        }
    };
    pad(&mut above);
    pad(&mut heads);
    let mut out = String::from("\n");
    for (head, line) in heads.iter().zip(&above) {
        out += format!("{} |{line}", right(head, stub - 1)).trim_end();
        out.push('\n');
    }
    let ruler = format!("{}+{}\n", rule(stub), rule(width));
    out += &ruler;
    let row = |name: &str, g: &OnewayRow| {
        let cells = [
            format!("  {}", show(g.mean, format)),
            format!("  {}", show(g.sd, format)),
            show(g.freq, "%12.0fc"),
            show(g.obs, "%12.0fc"),
        ];
        let cells: String = (cells.into_iter().zip(columns))
            .filter_map(|(cell, on)| on.then_some(cell))
            .collect();
        format!("{} |{cells}\n", right(name, stub - 1))
    };
    for group in groups {
        out += &row(&group.names[0], group);
    }
    out += &ruler;
    out += &row("Total", total);
    out.pop();
    out
}

/// The analysis of variance from the results of `oneway` in `r`.
pub(crate) fn analysis_of_variance(r: &ReturnStore) -> String {
    let get = |name: &str| scalar_of(r, name);
    let (mss, rss, df_m, df_r) = (get("mss"), get("rss"), get("df_m"), get("df_r"));
    let line = |ss: f64, df: f64| {
        format!(
            "     {}{}  {}",
            show(ss, "%11.0g"),
            show(df, "%7.0f"),
            show(ss / df, "%11.0g")
        )
    };
    let mut between = line(mss, df_m);
    let f = get("F");
    if f.is_finite() {
        let p = crate::estimation::ml_common::f_tail(df_m, df_r, f);
        between += &format!("  {}     {}", show(f, "%8.2f"), show(p, "%6.4f"));
    }
    let mut out = format!(
        "\n{:24}Analysis of variance\n    Source              SS         df      MS            F     \
         Prob > F\n{}\nBetween groups{between}\n Within groups{}\n{}\n    Total     {}",
        "",
        rule(72),
        line(rss, df_r),
        rule(72),
        line(mss + rss, df_m + df_r)
    );
    if r.get_scalar("chi2bart").is_some() {
        let (chi2, df) = (get("chi2bart"), get("df_bart"));
        out += &format!(
            "\n\nBartlett's equal-variances test: chi2({df}) = {}    Prob>chi2 = {}",
            show(chi2, "%8.4f"),
            show(crate::estimation::ml_common::chi2_tail(df, chi2), "%5.3f")
        );
    }
    out
}

/// All pairs of group means with their adjusted p-values. `p` gets the t statistic.
pub(crate) fn pairwise_means(
    titles: [&str; 2],
    method: &str,
    groups: &[OnewayRow],
    format: &str,
    variance: f64,
    p: &dyn Fn(f64) -> f64,
) -> String {
    let mut out = String::from("\n");
    // Black-box Stata 19.5: letters outside ASCII count with all their bytes here.
    let centred = |text: &str| {
        let start = 77usize.saturating_sub(text.len()).div_ceil(2);
        format!("{:start$}{text}\n", "")
    };
    let mut line = String::from("Comparison of");
    for part in [titles[0].to_string(), format!("by {}", titles[1])] {
        if screen_width(&line) + 1 + screen_width(&part) < 78 {
            line = format!("{line} {part}");
        } else {
            out += &centred(&line);
            line = part;
        }
    }
    out += &centred(&line);
    out += &match method {
        "Bonferroni" => format!("{:32}(Bonferroni)\n", ""),
        method => centred(&format!("({method})")),
    };
    let k = groups.len();
    for first in (0..k.saturating_sub(1)).step_by(6) {
        let columns = first..(first + 6).min(k - 1);
        let heads: String = groups[columns.clone()]
            .iter()
            .map(|g| format!("   {}", right(&g.names[1], 8)))
            .collect();
        if first > 0 {
            out.push('\n');
        }
        out += &format!(
            "Row Mean-|\nCol Mean |{heads}\n{}+{}\n",
            rule(9),
            rule(11 * columns.len())
        );
        for i in first + 1..k {
            let (mut diffs, mut ps) = (String::new(), String::new());
            for j in columns.start..columns.end.min(i) {
                let diff = groups[i].mean - groups[j].mean;
                let se = (variance * (1.0 / groups[i].obs + 1.0 / groups[j].obs)).sqrt();
                diffs += &format!("   {}", show(diff, format));
                ps += &right(&show(p(diff / se), "%5.3f"), 11);
            }
            let name = right(&groups[i].names[1], 8);
            out += &format!("{name} |{diffs}\n{:9}|{ps}\n", "");
            if i + 1 < k {
                out += &format!("{:9}|\n", "");
            }
        }
    }
    out.pop();
    out
}

// =============================================================================================
// sts test
// =============================================================================================

/// The groups of `sts test`: events, expected events, and the statistic of the test.
pub(crate) struct SurvivorTest<'a> {
    pub(crate) names: &'a [String],
    pub(crate) head: &'a str,
    pub(crate) observed: Vec<f64>,
    pub(crate) expected: Vec<f64>,
    /// The third column: its head, its values and their total.
    pub(crate) third: Option<([&'a str; 2], Vec<f64>, f64)>,
    /// Totals over strata carry a star.
    pub(crate) aggregated: bool,
    pub(crate) chi2: f64,
    pub(crate) df: f64,
    pub(crate) p: f64,
    /// What tests a Cox model: `LR`, or `Wald` with probability weights.
    pub(crate) model_test: Option<&'a str>,
}

pub(crate) fn survivor_test(t: &SurvivorTest) -> String {
    let width = (t.names.iter().map(String::as_str))
        .chain([t.head, "Total"])
        // Black-box Stata 19.5: the column is as wide as the longest name has bytes.
        .map(str::len)
        .max()
        .unwrap_or(5);
    let star = if t.aggregated { "*" } else { "" };
    // A star hangs over the edge of its column.
    let title = |text: &str, columns: usize| match star {
        "" => format!("{} ", right(text, columns - 1)),
        _ => format!("{}*", right(text, columns - 1)),
    };
    let ranks = t
        .third
        .as_ref()
        .is_some_and(|(head, ..)| head[1] == "ranks");
    let mut above = format!("{:width$} |  Observed       Expected", "");
    let mut below = format!("{} |    events{}", left(t.head, width), title("events", 16));
    if let Some((heads, ..)) = &t.third {
        above += &format!("{:>13}", heads[0]);
        below = format!("{}{}", below, title(heads[1], 13));
    }
    let columns = if t.third.is_some() { 38 } else { 25 };
    let ruler = format!("{}+{}\n", rule(width + 1), rule(columns));
    let mut out = format!("\n{above}\n{}\n{ruler}", below.trim_end());
    let events = match t.model_test {
        Some("Wald") => "%10.2f",
        _ => "%10.0g",
    };
    let row = |name: &str, observed: f64, expected: f64, third: Option<f64>| {
        let third = match third {
            Some(x) if ranks => format!("   {}", show(x, "%10.0g")),
            Some(x) => format!("   {}", show(x, "%10.4f")),
            None => String::new(),
        };
        format!(
            "{} |{}{}{third}\n",
            right(name, width),
            show(observed, events),
            show(expected, "%15.2f")
        )
    };
    for (i, name) in t.names.iter().enumerate() {
        let third = t.third.as_ref().map(|(_, values, _)| values[i]);
        out += &row(name, t.observed[i], t.expected[i], third);
    }
    out += &ruler;
    let total = |values: &[f64]| values.iter().sum::<f64>();
    let third = t.third.as_ref().map(|(.., total)| *total);
    out += &row("Total", total(&t.observed), total(&t.expected), third);
    if t.aggregated {
        out += "\n* aggregated over stratum-specific results\n";
    }
    let prefix = t
        .model_test
        .map_or(String::new(), |test| format!("{test} "));
    let name = format!("{prefix}chi2({})", t.df);
    let (chi2, p) = match t.df > 0.0 {
        true => (show(t.chi2, "%6.2f"), show(t.p, "%6.4f")),
        false => (show(0.0, "%4.2f"), show(f64::NAN, "%4.2f")),
    };
    let edge = width + 2 + columns;
    out += &format!(
        "\n{}\n{}",
        right(&format!("{name} = {chi2}"), edge),
        right(&format!("{} = {p}", left("Pr>chi2", name.len())), edge)
    );
    out
}

// =============================================================================================
// estimates stats, estat ic
// =============================================================================================

/// Akaike's and Schwarz's criteria: a row per model with `N ll0 ll df AIC BIC`.
pub(crate) fn information_criteria(models: &[(String, [f64; 6])], own_n: bool) -> String {
    let mut out = format!(
        "\nAkaike's information criterion and Bayesian information criterion\n\n{}\n       Model |          \
         N   ll(null)  ll(model)      df        AIC        BIC\n{}+{}\n",
        rule(77),
        rule(13),
        rule(63)
    );
    for (name, [n, ll0, ll, df, aic, bic]) in models {
        let number = |x: &f64| format!("  {}", show(*x, "%9.0g"));
        out += &format!(
            "{} |{}{}{}{}{}{}\n",
            right(&abbreviated_name(name, 12), 12),
            show(*n, "%11.0fc"),
            number(ll0),
            number(ll),
            show(*df, "%8.0g"),
            number(aic),
            number(bic)
        );
    }
    out += &rule(77);
    if !own_n {
        out += "\nNote: BIC uses N = number of observations. See [R] IC note.";
    }
    out
}

// =============================================================================================
// estat firststage, estat endogenous
// =============================================================================================

/// The first-stage statistics of one endogenous regressor: `r2, adjusted, partial, F, p`.
pub(crate) fn first_stage(
    rows: &[(String, [f64; 5])],
    df: [f64; 2],
    robust: bool,
    clusters: Option<(usize, &str)>,
) -> String {
    let indent = "  ";
    let f_name = format!("F({},{})", df[0], df[1]);
    let mut out = format!(
        "\n{indent}First-stage regression summary statistics\n{indent}{}\n{indent}{:13}|{:12}\
         Adjusted      Partial{}\n{indent}    Variable |   R-sq.       R-sq.        R-sq.{f_name:>14}   \
         Prob > F\n{indent}{}+{}\n",
        rule(74),
        "",
        "",
        if robust { "       Robust" } else { "" },
        rule(13),
        rule(60)
    );
    // A missing share stands one column to the left.
    let share = |x: f64, width: usize| match x.is_nan() {
        true => format!("{:>1$} ", ".", width - 1),
        false => right(&show(x, "%6.4f"), width),
    };
    for (name, [r2, adjusted, partial, f, p]) in rows {
        out += &format!(
            "{indent}{} |{}{}{}{}{}\n",
            right(&abbreviated_name(name, 12), 12),
            share(*r2, 8),
            share(*adjusted, 12),
            show(*partial, "%13.4f"),
            right(&show(*f, "%8.0g"), 14),
            show(*p, "%10.4f")
        );
    }
    out += &format!("{indent}{}", rule(74));
    if let Some((clusters, name)) = clusters {
        let statistics = if rows.len() > 1 {
            "statistics"
        } else {
            "statistic"
        };
        out += &format!("\n{indent}(F {statistics} adjusted for {clusters} clusters in {name})");
    }
    out
}

/// Shea's partial R-squared: a row per endogenous regressor.
pub(crate) fn shea_partial_r2(rows: &[(String, [f64; 2])]) -> String {
    let mut out = format!(
        "\n  Shea's partial R-squared\n  {}\n  {:13}|     Shea's             Shea's\n      Variable |  \
         partial R-sq.   adj. partial R-sq.\n  {}+{}\n",
        rule(50),
        "",
        rule(13),
        rule(36)
    );
    for (name, [partial, adjusted]) in rows {
        out += &format!(
            "  {} |{}{:13}{}\n",
            right(&abbreviated_name(name, 12), 12),
            show(*partial, "%11.4f"),
            "",
            show(*adjusted, "%6.4f")
        );
    }
    out += &format!("  {}", rule(50));
    out
}

/// The minimum eigenvalue statistic with the critical values of Stock and Yogo.
pub(crate) fn weak_instruments(statistic: f64, endogenous: usize, excluded: usize) -> String {
    let [bias, size, liml] = super::weak_instrument_values::lookup(endogenous, excluded);
    let values = |row: Option<[f64; 4]>| match row {
        Some([a, b, c, d]) => format!("{a:7.2} {b:7.2} {c:7.2} {d:7.2}"),
        None => "         (not available)".to_string(),
    };
    format!(
        "\n  Minimum eigenvalue statistic = {:<12}\n\n  Critical Values                      # of \
         endogenous regressors: {endogenous:4}\n  H0: Instruments are weak             # of excluded \
         instruments:  {excluded:4}\n  {}\n  {:35}|    5%     10%     20%     30%\n  2SLS relative \
         bias                 |{}\n  {}+{}\n  {:35}|   10%     15%     20%     25%\n  2SLS size of \
         nominal 5% Wald test  |{}\n  LIML size of nominal 5% Wald test  |{}\n  {}",
        show_trimmed(statistic, "%9.6g"),
        rule(69),
        "",
        values(bias),
        rule(35),
        rule(33),
        "",
        values(size),
        values(liml),
        rule(69)
    )
}

/// The lines of a test under its title: its name, its value and its p-value.
pub(crate) fn test_lines(title: &str, width: usize, tests: &[(String, f64, f64)]) -> String {
    let mut out = format!("\n  {title}\n");
    for (name, value, p) in tests {
        out += &format!(
            "\n  {} = {}  (p = {})",
            left(name, width),
            show(*value, "%8.0g"),
            show(*p, "%6.4f")
        );
    }
    out
}

// =============================================================================================
// estat vce
// =============================================================================================

/// The parts of a coefficient's name that stand below each other: `1.g#c.x` is `1.g#` over `c.x`
/// and `L.x` is `L.` over `x`.
fn name_parts(name: &str) -> Vec<String> {
    if name.contains('(') {
        return vec![name.to_string()];
    }
    let terms: Vec<&str> = name.split('#').collect();
    if let [term] = terms.as_slice() {
        return match term.rsplit_once('.') {
            Some((operator, var)) => vec![format!("{operator}."), var.to_string()],
            None => vec![name.to_string()],
        };
    }
    let last = terms.len() - 1;
    let part = |(i, term): (usize, &&str)| match i == last {
        true => (*term).to_string(),
        false => format!("{term}#"),
    };
    terms.iter().enumerate().map(part).collect()
}

/// Whether the last character of a name part stands in the blank after its column.
fn hangs(part: &str) -> bool {
    part.ends_with(['.', '#', ')'])
}

/// `part` right-aligned so that a hanging character is the one after `width` columns.
fn hung(part: &str, width: usize) -> String {
    match hangs(part) {
        true => right(&fitted_part(part, width + 1), width + 1),
        false => format!("{} ", right(&fitted_part(part, width), width)),
    }
}

/// A variable name that does not fit is abbreviated; its operator stays.
fn fitted_part(part: &str, width: usize) -> String {
    if screen_width(part) <= width {
        return part.to_string();
    }
    let (body, tail) = match part.strip_suffix('#') {
        Some(body) => (body, "#"),
        None => (part, ""),
    };
    let (operator, var) = match body.rsplit_once('.') {
        Some((operator, var)) if !var.is_empty() => (format!("{operator}."), var),
        _ => (String::new(), body),
    };
    let room = width.saturating_sub(screen_width(&operator) + tail.len());
    format!("{operator}{}{tail}", abbreviated_name(var, room))
}

/// How `estat vce` shows a matrix.
#[derive(Clone)]
pub(crate) struct MatrixStyle<'a> {
    /// What stands above the row names, `e(V)`.
    pub(crate) corner: &'a str,
    pub(crate) format: &'a str,
    pub(crate) indent: usize,
    pub(crate) line_size: usize,
    pub(crate) lines_between_equations: bool,
    /// Only the cells below the diagonal, for a symmetric matrix.
    pub(crate) lower: bool,
}

/// A matrix with the names of its rows and columns, with as many columns as fit side by side.
/// Equations stand above and beside their coefficients.
pub(crate) fn named_matrix(m: &StataMatrix, style: &MatrixStyle) -> String {
    let format_width = show(0.0, style.format).len();
    let number_width = format_width + 2;
    let (rows, cols) = (&m.row_stripes, &m.col_stripes);
    // The heads of all panels are as high as the highest one.
    let heads: Vec<Vec<String>> = cols.iter().map(|s| name_parts(&s.1)).collect();
    let height = heads.iter().map(Vec::len).max().unwrap_or(1);
    let equations =
        |stripes: &[(String, String)]| stripes.iter().any(|s| !matches!(s.0.as_str(), "" | "_"));
    let with_equations = equations(rows) || equations(cols);
    let indent = " ".repeat(style.indent);
    let mut out = String::new();
    let mut first = 0;
    while first < m.cols {
        // The columns of this panel: every one takes its width, every new equation a line.
        let mut last = first;
        let mut used = style.indent + 14;
        while last < m.cols {
            let line =
                usize::from(last > first && with_equations && cols[last].0 != cols[last - 1].0);
            if last > first && used + line + number_width > style.line_size + 1 {
                break;
            }
            used += line + number_width;
            last += 1;
        }
        let columns = first..last;
        // Lines without numbers end one column before the numbers of the last column do.
        let room = |j: usize| number_width - usize::from(j + 1 == m.cols);
        let ends_equation = |j: usize| with_equations && j + 1 < last && cols[j + 1].0 != cols[j].0;
        // A line across the panel, built from one text per column.
        let across = |start: &str, cell: &dyn Fn(usize) -> String| {
            let mut line = format!("{indent}{start}|");
            for j in columns.clone() {
                line += &cell(j);
                if ends_equation(j) {
                    line.push('|');
                }
            }
            line + "\n"
        };
        let ruler = {
            let mut line = format!("{indent}{}+", rule(13));
            for j in columns.clone() {
                line += &rule(room(j));
                if ends_equation(j) {
                    line.push('+');
                }
            }
            line + "\n"
        };
        out.push('\n');
        if with_equations {
            let mut line = format!("{indent}{:13}|", "");
            let mut from = first;
            while from < last {
                let mut to = from + 1;
                while to < last && cols[to].0 == cols[from].0 {
                    to += 1;
                }
                let name = abbreviated_name(&cols[from].0, number_width - 2);
                // The head of a single last column keeps its full width.
                let columns = to - from;
                let short = usize::from(to == m.cols && columns > 1);
                line += &left(&format!(" {name}"), number_width * columns - short);
                if to < last {
                    line.push('|');
                }
                from = to;
            }
            out += &line;
            out.push('\n');
        }
        for h in 0..height {
            let corner = if h + 1 == height { style.corner } else { "" };
            out += &across(&format!("{} ", right(corner, 12)), &|j| {
                let parts = &heads[j];
                let part = (h + parts.len())
                    .checked_sub(height)
                    .map(|at| parts[at].as_str());
                format!(" {}", hung(part.unwrap_or(""), number_width - 2))
            });
        }
        out += &ruler;
        let from = if style.lower { first } else { 0 };
        for i in from..m.rows {
            if with_equations && (i == from || rows[i].0 != rows[i - 1].0) {
                if i > from && style.lines_between_equations {
                    out += &ruler;
                }
                let name = left(&abbreviated_name(&rows[i].0, 12), 13);
                out += &across(&name, &|j| " ".repeat(room(j)));
            }
            let name = &rows[i].1;
            let parts = match screen_width(name) <= 12 || !name.contains('#') {
                true => vec![name.clone()],
                false => name_parts(name),
            };
            let (last_part, before) = parts.split_last().expect("a name has a part");
            for part in before {
                out += &across(&hung(part, 12), &|j| " ".repeat(room(j)));
            }
            out += &across(&hung(last_part, 12), &|j| {
                if style.lower && j > i {
                    return " ".repeat(number_width);
                }
                let value = cell_value(&m.values[i * m.cols + j]);
                format!(" {} ", show(value, style.format))
            });
        }
        first = last;
    }
    out.pop();
    out
}

// =============================================================================================
// estat summarize
// =============================================================================================

/// What stands beside a term of `estat summarize`.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum SummaryCells {
    /// Mean, standard deviation, minimum and maximum.
    Values([f64; 4]),
    Omitted,
    Empty,
    /// A base level, which is not shown.
    Base,
}

/// One term of the model in `estat summarize`.
pub(crate) struct SummaryTerm {
    pub(crate) equation: String,
    /// Its name in `e(b)`, such as `1.g#c.x`.
    pub(crate) name: String,
    /// The value labels of its factor levels, in the order of the name.
    pub(crate) level_labels: Vec<Option<String>>,
    pub(crate) cells: SummaryCells,
    /// The label of its variable.
    pub(crate) label: String,
}

/// What stands above the table of `estat summarize`.
pub(crate) struct SummaryHeader<'a> {
    pub(crate) command: &'a str,
    pub(crate) n: f64,
    /// How many clusters there are, and the smallest, the mean and the largest size.
    pub(crate) clusters: Option<[f64; 4]>,
}

/// How the rows of a term look.
#[derive(Clone, Copy, PartialEq)]
enum TermKind {
    Plain,
    /// A time-series operator of a variable.
    Lag,
    Factor,
    /// A product with factor levels.
    Interaction,
    /// A product of continuous variables.
    Product,
}

/// A name in `e(b)`: what its rows have in common, and what tells them apart.
struct ParsedTerm {
    kind: TermKind,
    head: Vec<String>,
    levels: Vec<String>,
    /// `L2` in `L2.x`.
    operator: String,
}

fn parsed_term(name: &str) -> ParsedTerm {
    let mut term = ParsedTerm {
        kind: TermKind::Plain,
        head: Vec::new(),
        levels: Vec::new(),
        operator: String::new(),
    };
    let parts: Vec<&str> = name.split('#').collect();
    for part in &parts {
        let (operators, var) = part.rsplit_once('.').unwrap_or(("", part));
        let after_level = operators.trim_start_matches(|c: char| c.is_ascii_digit());
        let level = &operators[..operators.len() - after_level.len()];
        let continuous = after_level.contains('c');
        // The marks of base, continuous and omitted terms are small letters.
        let series = after_level.trim_start_matches(|c: char| c.is_ascii_lowercase());
        let var = match (continuous, series) {
            (true, series) => format!("c{series}.{var}"),
            (false, "") => var.to_string(),
            (false, _) if level.is_empty() => {
                term.operator = series.to_string();
                var.to_string()
            }
            (false, series) => format!("{series}.{var}"),
        };
        term.head.push(var);
        if !level.is_empty() {
            term.levels.push(level.to_string());
        }
    }
    term.kind = match (parts.len(), term.levels.is_empty()) {
        (1, false) => TermKind::Factor,
        (1, true) if term.operator.is_empty() => TermKind::Plain,
        (1, true) => TermKind::Lag,
        (_, false) => TermKind::Interaction,
        (_, true) => TermKind::Product,
    };
    term
}

/// The name of a product in lines of at most 12 columns, broken behind `#`. A longer variable
/// name is abbreviated, with its `c.` on a line of its own.
fn product_lines(parts: &[String]) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let joined = match lines.last() {
            Some(line) if i > 0 => format!("{line}{part}"),
            _ => part.clone(),
        };
        if screen_width(&joined) <= 12 {
            lines.pop();
            lines.push(joined);
        } else if screen_width(part) <= 12 {
            lines.push(part.clone());
        } else {
            let (operator, var) = part.rsplit_once('.').unwrap_or(("", part));
            if !operator.is_empty() {
                lines.push(format!("{operator}."));
            }
            lines.push(abbreviated_name(var, 12));
        }
        if i + 1 < parts.len()
            && let Some(line) = lines.last_mut()
        {
            line.push('#');
        }
    }
    lines
}

/// The table of `estat summarize`. `by_equation` groups the terms, `labels` adds the variable
/// labels in a column of their own as far as the `line_size` allows, and `weight` is the row of
/// the weights with their expression.
pub(crate) fn estimation_summary(
    header: Option<&SummaryHeader>,
    clustered: bool,
    terms: &[SummaryTerm],
    by_equation: bool,
    labels: bool,
    line_size: usize,
    weight: Option<([f64; 4], &str)>,
) -> String {
    let indent = if labels { "" } else { "  " };
    let parsed: Vec<ParsedTerm> = terms.iter().map(|term| parsed_term(&term.name)).collect();
    let longest = (terms.iter().zip(&parsed))
        .filter(|(_, p)| p.kind == TermKind::Plain)
        .map(|(term, _)| screen_width(&term.label))
        .max()
        .unwrap_or(0);
    let label_width = longest.max(21).min(line_size.saturating_sub(57).max(3));
    let width = if labels { 57 + label_width } else { 67 };
    let ruler = format!("{indent}{}+{}\n", rule(13), rule(width - 14));
    let mut out = String::from("\n");
    if let Some(header) = header {
        let title = format!("{indent}Estimation sample {}", header.command);
        let edge = indent.len() + width;
        let count = |x: f64| show(x, "%11.0fc");
        match header.clusters {
            None => {
                let n = format!("Number of obs ={}", count(header.n));
                let gap = edge.saturating_sub(screen_width(&title) + n.len());
                out += &format!("{title}{:gap$}{n}\n\n", "");
            }
            Some([clusters, min, mean, max]) => {
                let line =
                    |name: &str, value: String| right(&format!("{name:<21}={value}"), edge) + "\n";
                let n = line("Number of obs", count(header.n));
                // Beside the title, if the table is wide enough.
                out += &match labels {
                    true => format!("{title}{}\n", &n[title.len().min(n.len())..]),
                    false => format!("{title}\n{n}\n"),
                };
                out += &line("Number of clusters", count(clusters));
                out += &line("Obs per cluster: min", count(min));
                out += &line("                 avg", show(mean, "%11.1fc"));
                out += &line("                 max", count(max));
                out.push('\n');
            }
        }
    }
    let heads = match labels {
        true => "      Mean   Std. dev.     Min      Max   Label",
        false => "         Mean      Std. dev.         Min          Max",
    };
    out += &format!(
        "{indent}{}\n{indent}    Variable |{heads}\n{ruler}",
        rule(width)
    );

    let blank = format!("{indent}{:13}|\n", "");
    let cells_text = |cells: SummaryCells| match (cells, labels) {
        (SummaryCells::Values([mean, sd, min, max]), false) => format!(
            "    {}     {}    {}    {}",
            show(mean, "%9.0g"),
            show(sd, "%9.0g"),
            show(min, "%9.0g"),
            show(max, "%9.0g")
        ),
        (SummaryCells::Values([mean, sd, min, max]), true) => format!(
            " {}  {} {} {}",
            show(mean, "%9.0g"),
            show(sd, "%9.0g"),
            show(min, "%8.0g"),
            show(max, "%8.0g")
        ),
        (SummaryCells::Empty, _) => "  (empty)".to_string(),
        (SummaryCells::Omitted | SummaryCells::Base, _) => "  (omitted)".to_string(),
    };
    // A line of the table, with the label beside it.
    let line = |name: &str, cells: &str, label: &str| {
        let mut parts = match labels {
            true => wrapped(label, label_width),
            false => Vec::new(),
        };
        if labels && screen_width(label.trim()) <= label_width {
            parts = vec![label.trim().to_string()];
        }
        let mut text = format!("{indent}{}|", hung(name, 12));
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                text += &format!("\n{indent}{:13}|", "");
            }
            let cells = if i == 0 { cells } else { "" };
            let beside = format!("{}   {part}", left(cells, 39));
            text += if cells.is_empty() && i == 0 {
                &beside
            } else {
                beside.trim_end()
            };
        }
        if parts.is_empty() {
            text += cells.trim_end();
        }
        text + "\n"
    };

    // Whether a blank line follows before the next plain variable.
    let mut pending = false;
    let mut first = 0;
    while first < terms.len() {
        let new_equation =
            by_equation && (first == 0 || terms[first].equation != terms[first - 1].equation);
        if new_equation {
            if first > 0 {
                out += &ruler;
            }
            let name = abbreviated_name(&terms[first].equation, 12);
            out += &format!("{indent}{}|\n", left(&name, 13));
            pending = false;
        }
        // Lags of a variable stand below each other, together with the variable itself.
        let alike = |j: usize| {
            let (a, b) = (&parsed[first], &parsed[j]);
            let series = |kind| matches!(kind, TermKind::Plain | TermKind::Lag);
            (!by_equation || terms[j].equation == terms[first].equation)
                && a.head == b.head
                && (a.kind == b.kind || series(a.kind) && series(b.kind))
        };
        let last = (first..terms.len()).take_while(|&j| alike(j)).count() + first;
        let rows: Vec<usize> = (first..last)
            .filter(|&j| terms[j].cells != SummaryCells::Base)
            .collect();
        let mut kind = parsed[first].kind;
        if (first..last).any(|j| parsed[j].kind == TermKind::Lag) {
            kind = TermKind::Lag;
        }
        let at_start = first == 0 || new_equation;
        let group = first..last;
        first = last;
        let Some(&shown) = rows.first() else {
            continue;
        };
        let head = &parsed[shown].head;
        // The only level of a factor without value labels stands in one line.
        let alone = kind == TermKind::Factor
            && rows.len() == 1
            && group.len() <= 2
            && terms[shown].level_labels.iter().all(Option::is_none);
        if kind == TermKind::Plain || alone {
            for &j in &rows {
                if std::mem::take(&mut pending) {
                    out += &blank;
                }
                let name = match alone {
                    true => format!("{}.{}", parsed[j].levels[0], head[0]),
                    false => head[0].clone(),
                };
                let name = abbreviated_name(&name, 12);
                out += &line(&name, &cells_text(terms[j].cells), &terms[j].label);
            }
            continue;
        }
        // The lines above a block.
        let single = matches!(kind, TermKind::Factor | TermKind::Lag);
        let continuous = |part: &String| part.starts_with('c') && part.contains('.');
        let no_blank = match kind {
            _ if labels && single => true,
            TermKind::Lag | TermKind::Product => at_start,
            TermKind::Interaction if head.iter().any(continuous) => at_start,
            _ => at_start && !new_equation,
        };
        if !no_blank {
            out += &blank;
        }
        if single {
            out += &line(&abbreviated_name(&head[0], 12), "", &terms[shown].label);
        }
        match kind {
            TermKind::Lag => {
                for &j in &rows {
                    let operator = &parsed[j].operator;
                    let name = match operator.len() {
                        0 => "--.".to_string(),
                        1 => format!("{operator}1."),
                        _ => format!("{operator}."),
                    };
                    let text = cells_text(terms[j].cells);
                    out += &format!("{indent}{name:>12} |{}\n", text.trim_end());
                }
                pending = true;
            }
            TermKind::Product => {
                let lines = product_lines(head);
                for (i, name) in lines.iter().enumerate() {
                    let last = i + 1 == lines.len();
                    let cells = match last {
                        true => cells_text(terms[shown].cells),
                        false => String::new(),
                    };
                    out += &product_row(indent, name, &cells);
                }
                pending = true;
            }
            _ => {
                if kind == TermKind::Interaction {
                    for name in product_lines(head) {
                        out += &product_row(indent, &name, "");
                    }
                }
                for &j in &rows {
                    let levels = &parsed[j].levels;
                    let labels = &terms[j].level_labels;
                    let label = |i: usize| labels.get(i).and_then(Option::as_deref);
                    let texts: Vec<String> = (0..levels.len())
                        .map(|i| {
                            let text = label(i).unwrap_or(&levels[i]);
                            match screen_width(text) > 11 {
                                true if text.contains(' ') => {
                                    format!("{}..", first_columns(text, 9))
                                }
                                true => abbreviated_name(text, 11),
                                false => text.to_string(),
                            }
                        })
                        .collect();
                    let cells = cells_text(terms[j].cells);
                    // Levels without any value label stand side by side.
                    let mark = if labels.iter().any(Option::is_some) {
                        "#"
                    } else {
                        " "
                    };
                    let joined = texts.join(mark);
                    if screen_width(&joined) <= 11 {
                        out += &format!("{indent}{}  |{cells}\n", right(&joined, 11));
                        continue;
                    }
                    let last = texts.len() - 1;
                    for (i, text) in texts.iter().enumerate() {
                        out += &match i == last {
                            true => format!("{indent}{}  |{cells}\n", right(text, 11)),
                            false => format!("{indent}{} {mark}|\n", right(text, 11)),
                        };
                    }
                }
                pending = kind == TermKind::Interaction || group.end - 1 > shown;
            }
        }
    }
    if let Some((values, expression)) = weight {
        out += &ruler;
        if pending {
            out += &blank;
        }
        let cells = cells_text(SummaryCells::Values(values));
        out += &line("_weight", &cells, expression);
    }
    out += &format!("{indent}{}", rule(width));
    if clustered {
        out += &format!("\n{indent}Std. dev. not adjusted for clustering");
    }
    out
}

/// A line with a part of the name of a product; a `#` stands in the blank before the bar.
fn product_row(indent: &str, name: &str, cells: &str) -> String {
    let name = match name.ends_with('#') {
        true => right(name, 13),
        false => format!("{} ", right(name, 12)),
    };
    format!("{indent}{name}|{}\n", cells.trim_end())
}
